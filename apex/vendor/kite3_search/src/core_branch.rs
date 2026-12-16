//! Research-only single-torsion moves in the receptor frame.
use crate::io::MoleculeTopology;
use crate::manifold::{add3, cross3, dot3, matmul3, matvec3, norm3, scale3, so3_exp_map,
    so3_log_map, sub3, transpose3, TorsionManifold};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};

type Point = [f64; 3];
type Rotation = [Point; 3];
type Cell = (i32, i32, i32);
const CELL: f64 = 4.5;

fn cell(p: Point) -> Cell {
    ((p[0]/CELL).floor() as i32, (p[1]/CELL).floor() as i32, (p[2]/CELL).floor() as i32)
}
fn edge(a: usize, b: usize) -> (usize,usize) { (a.min(b), a.max(b)) }

struct Core {
    atoms: Vec<usize>,
    frame: [usize;3],
    rotors: Vec<usize>,
}
fn core_frame(original: &[Point], atoms: &[usize]) -> Option<[usize;3]> {
    if atoms.len()<3 { return None }
    let a=atoms[0];
    let b=*atoms.iter().max_by(|&&i,&&j| norm3(sub3(original[i],original[a])).total_cmp(&norm3(sub3(original[j],original[a]))))?;
    let ab=sub3(original[b],original[a]);
    let area=|i:usize| norm3(cross3(ab,sub3(original[i],original[a])));
    let c=*atoms.iter().max_by(|&&i,&&j| area(i).total_cmp(&area(j)))?;
    (area(c)>0.25).then_some([a,b,c])
}
fn rigid_cores(lig: &MoleculeTopology) -> Vec<Core> {
    let cut: HashSet<_>=lig.rotatable_bonds.iter().map(|r|edge(r.pivot_u,r.pivot_v)).collect();
    let mut adj=vec![Vec::new(); lig.num_atoms()];
    for &[a,b] in &lig.bond_pairs {
        if !cut.contains(&edge(a,b)) { adj[a].push(b);adj[b].push(a); }
    }
    let mut seen=vec![false;adj.len()];
    let mut cores=Vec::new();
    for start in 0..adj.len() {
        if seen[start] { continue }
        let mut stack=vec![start]; seen[start]=true;
        let mut atoms=Vec::new();
        while let Some(i)=stack.pop() {
            atoms.push(i);
            for &j in &adj[i] {
                if !seen[j] {seen[j]=true; stack.push(j);}
            }
        }
        atoms.sort_unstable();
        let Some(frame)=core_frame(&lig.coords_ref,&atoms) else { continue };
        let rotors:Vec<_>=lig.rotatable_bonds.iter().enumerate().filter_map(|(k,r)| {
            (atoms.binary_search(&r.pivot_u).is_ok() ^ atoms.binary_search(&r.pivot_v).is_ok()).then_some(k)
        }).collect();
        if !rotors.is_empty() { cores.push(Core { atoms, frame, rotors }); }
    }
    cores.sort_by_key(|c|(std::cmp::Reverse(c.atoms.len()),c.atoms[0]));
    cores
}
fn basis(x: &[Point], [a,b,c]: [usize;3]) -> Rotation {
    let ab=sub3(x[b],x[a]);let u=scale3(ab,1.0/norm3(ab));
    let normal=cross3(u,sub3(x[c],x[a]));let w=scale3(normal,1.0/norm3(normal));
    transpose3(&[u,cross3(w,u),w])
}
fn rmsd(indices:&[usize],left:&[Point],right:&[Point])->f64 {
    (indices.iter().map(|&i|{let d=sub3(left[i],right[i]);dot3(d,d)}).sum::<f64>()/indices.len() as f64).sqrt()
}
fn fix_frame(man:&TorsionManifold,q:&mut [f64],frame:[usize;3],before:&[Point],after:&[Point]) {
    let rotation=matmul3(&basis(before,frame),&transpose3(&basis(after,frame)));
    let a=frame[0];
    let center=add3(man.initial_centroid,[q[0],q[1],q[2]]);
    let new_center=add3(before[a],matvec3(&rotation,sub3(center,after[a])));
    let orientation=matmul3(&rotation,&so3_exp_map([q[3],q[4],q[5]]));
    q[..3].copy_from_slice(&sub3(new_center,man.initial_centroid));
    q[3..6].copy_from_slice(&so3_log_map(&orientation));
}
#[derive(Serialize,Default)]
struct Stats {
    offered: usize, applied: usize, accepted: usize,
    raw_core_rmsd_sum: f64, proposed_core_rmsd_sum: f64, max_proposed_core_rmsd: f64,
    relaxed_core_rmsd_sum: f64,
}
pub struct BranchSearch<'a> {
    anchored: bool, trace: bool, cores: Vec<Core>, neighbors: HashMap<Cell,Vec<usize>>,
    lig: &'a MoleculeTopology, rec: &'a MoleculeTopology, stats: Stats,
}
pub struct Move { core:usize, rotor:usize, angle:f64, start_hash:u64 }

impl<'a> BranchSearch<'a> {
    pub fn new(lig:&'a MoleculeTopology,rec:&'a MoleculeTopology) -> Option<Self> {
        let anchored=match std::env::var("KITE3_BRANCH_MODE").as_deref() {
            Ok("core")=>true, Ok("single")=>false, Err(_)=>return None, _=>panic!("Unknown branch mode")
        };
        let mut neighbors:HashMap<Cell,Vec<usize>>=HashMap::new();
        let cores=rigid_cores(lig);
        if !cores.is_empty() {
            for (i,&p) in rec.coords_ref.iter().enumerate() {
                if !(rec.is_donor[i]||rec.is_acceptor[i]||rec.is_hydrophobic[i]) { continue }
                let (a,b,c)=cell(p);
                for x in a-1..=a+1 {for y in b-1..=b+1 {for z in c-1..=c+1 {
                    neighbors.entry((x,y,z)).or_default().push(i);
                }}}
            }
        }
        Some(Self{trace: std::env::var("KITE3_DEBUG_BRANCH").as_deref() == Ok("1"), anchored,cores,neighbors,lig,rec,stats:Stats::default()})
    }

    fn supported(&self,core:&Core,coords:&[Point])->bool {
        // A matching of size two: distinct ligand atoms and distinct receptor partners.
        let mut first: Option<(usize,Option<usize>)>=None;
        for &i in &core.atoms {
            let Some(candidates)=self.neighbors.get(&cell(coords[i])) else {continue};
            let mut partners=[None,None];
            for &j in candidates {
                let delta=sub3(coords[i],self.rec.coords_ref[j]);let d2=dot3(delta,delta);
                let polar=(self.lig.is_donor[i]&&self.rec.is_acceptor[j])||(self.lig.is_acceptor[i]&&self.rec.is_donor[j]);
                let apolar=self.lig.is_hydrophobic[i]&&self.rec.is_hydrophobic[j];
                if !((polar&&(2.5f64.powi(2)..=3.5f64.powi(2)).contains(&d2))||
                     (apolar&&(3.4f64.powi(2)..=CELL*CELL).contains(&d2))) {continue}
                if let Some((prev,other))=first {if prev!=j||other.is_some(){ return true }}
                if partners[0].is_none() {partners[0]=Some(j)} else {partners[1]=Some(j);break}
            }
            if first.is_none() {if let Some(j)=partners[0]{first=Some((j,partners[1]));}}
        }
        false
    }
    pub fn propose(&mut self,man:&TorsionManifold,base:&[f64],before:&[Point],walker:usize,cycle:usize,out:&mut [f64])->Option<Move> {
        self.stats.offered+=1;
        let idx=self.cores.iter().position(|core|self.supported(core,before))?;
        let core=&self.cores[idx]; let slot=walker/4+cycle;
        let rotor=core.rotors[slot%core.rotors.len()];
        let angle=if slot%2==0 {TAU/3.0} else {-TAU/3.0};
        out.copy_from_slice(base);
        out[6+rotor]=(base[6+rotor]+angle+PI).rem_euclid(TAU)-PI;
        let raw=man.forward(out);let drift=rmsd(&core.atoms,before,&raw);
        let proposed=if self.anchored {
            fix_frame(man,out,core.frame,before,&raw);
            rmsd(&core.atoms,before,&man.forward(out))
        } else {drift};
        assert!(proposed.is_finite() && (!self.anchored || proposed<1e-4),"core frame not preserved: {proposed}");
        self.stats.applied+=1;self.stats.raw_core_rmsd_sum+=drift;
        self.stats.proposed_core_rmsd_sum+=proposed;
        self.stats.max_proposed_core_rmsd=self.stats.max_proposed_core_rmsd.max(proposed);
        let start_hash=base.iter().fold(14695981039346656037u64,|h,x|(h^x.to_bits()).wrapping_mul(1099511628211));
        Some(Move{core:idx,rotor,angle,start_hash})
    }
    pub fn observe(&mut self,m:&Move,before:&[Point],after:&[Point],accepted:bool,track:&str,walker:usize,cycle:usize) {
        self.stats.relaxed_core_rmsd_sum+=rmsd(&self.cores[m.core].atoms,before,after);
        self.stats.accepted+=accepted as usize;
        if self.trace && cycle==0 && walker%16==0 {
            eprintln!("BRANCH_PAIR {}",serde_json::json!({"track":track,"walker":walker,"core":m.core,
                "rotor":m.rotor,"angle":m.angle,"start":m.start_hash.to_string(),"after":after}));
        }
    }
    pub fn report(&self,track:&str) {
        if self.trace {
            eprintln!("BRANCH_SUMMARY {}",serde_json::json!({"track":track,"stats":&self.stats}));
        }
    }
}
