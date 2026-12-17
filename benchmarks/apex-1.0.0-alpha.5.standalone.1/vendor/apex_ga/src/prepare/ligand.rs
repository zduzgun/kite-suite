//! Ligand side of the ChemPLP preparation: Korb 2009 Table 1 typing, the torsion tree, ligand-internal clash
//! pairs and the Tripos torsion table. Port of `kitedock.typing.ligand_types`, `ligand.Ligand`,
//! `reference.ReferenceScorer._init_clash` and `torsion.build_table(source="tripos")`.
//!
//! Where the Python reference reads RDKit state, this reads [`Perception`], which `perception_parity.py`
//! shows to agree with RDKit on every atom of the DEV300 ligands.

use apex_math::ReferenceMath;
use super::mol::{cross, dot, norm, sub, Hyb, Mol, Perception, V3};
use super::tripos_table;
use std::collections::VecDeque;

pub const DONOR: i8 = 0;
pub const ACCEPTOR: i8 = 1;
pub const DONACC: i8 = 2;
pub const NONPOLAR: i8 = 3;

/// Result of `ligand_types`.
#[derive(Clone, Debug)]
pub struct LigandTypes {
    /// -1 for hydrogens.
    pub ptype: Vec<i8>,
    pub charge: Vec<i8>,
    pub formal_charged: bool,
    pub donor_h: Vec<[usize; 2]>,
    pub cho_h: Vec<[usize; 2]>,
    pub nb: Vec<Vec<usize>>,
}

fn n_h_neighbours(m: &Mol, i: usize) -> usize {
    m.explicit_h_neighbours(i)
}

fn is_double(m: &Mol, p: &Perception, bi: usize) -> bool {
    m.bonds[bi].order == 2 && !p.aromatic_bond[bi]
}

fn is_single(m: &Mol, p: &Perception, bi: usize) -> bool {
    m.bonds[bi].order == 1 && !p.aromatic_bond[bi]
}

fn is_ester_oxygen(m: &Mol, p: &Perception, atom: usize) -> bool {
    let heavy: Vec<usize> = m.adj[atom].iter().map(|&(j, _)| j).filter(|&j| m.z(j) > 1).collect();
    if heavy.len() != 2 {
        return false;
    }
    for nb in heavy {
        if m.z(nb) != 6 {
            continue;
        }
        for &(other, bi) in &m.adj[nb] {
            if other != atom && m.z(other) == 8 && is_double(m, p, bi) {
                return true;
            }
        }
    }
    false
}

fn amine_lone_pair_accessible(m: &Mol, p: &Perception, atom: usize) -> bool {
    if p.aromatic_atom[atom] || m.atoms[atom].charge > 0 {
        return false;
    }
    if m.adj[atom].iter().any(|&(_, bi)| !is_single(m, p, bi)) {
        return false;
    }
    for &(nb, _) in &m.adj[atom] {
        if m.z(nb) == 1 {
            continue;
        }
        if p.aromatic_atom[nb] || m.adj[nb].iter().any(|&(_, bi)| !is_single(m, p, bi)) {
            return false;
        }
    }
    true
}

/// Nitro group `[N+](=O)[O-]` matches, as (N, O=, O-).
fn nitro_matches(m: &Mol, p: &Perception) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for n in 0..m.len() {
        if m.z(n) != 7 || m.atoms[n].charge != 1 {
            continue;
        }
        for &(o1, b1) in &m.adj[n] {
            if m.z(o1) != 8 || !is_double(m, p, b1) {
                continue;
            }
            for &(o2, b2) in &m.adj[n] {
                if o2 != o1 && m.z(o2) == 8 && m.atoms[o2].charge == -1 && is_single(m, p, b2) {
                    out.push([n, o1, o2]);
                }
            }
        }
    }
    out
}

fn delocalize(m: &Mol, p: &Perception, charge: &mut [i8]) {
    for x in 0..m.len() {
        if !matches!(m.z(x), 6 | 15 | 16) {
            continue;
        }
        let term: Vec<usize> = m.adj[x]
            .iter()
            .map(|&(j, _)| j)
            .filter(|&j| m.z(j) == 8 && m.degree(j) == 1)
            .collect();
        if term.len() >= 2 && term.iter().any(|&o| charge[o] < 0) {
            for &o in &term {
                charge[o] = -1;
            }
        }
    }
    let has_h = |a: usize| m.adj[a].iter().any(|&(j, _)| m.z(j) == 1);
    let cations: Vec<usize> = (0..m.len())
        .filter(|&a| m.z(a) == 7 && charge[a] > 0 && has_h(a))
        .collect();
    for npl in cations {
        for &(c, bi) in &m.adj[npl] {
            if m.z(c) != 6 || !(m.bonds[bi].order == 2 || p.aromatic_bond[bi]) {
                continue;
            }
            for &(nb, _) in &m.adj[c] {
                if m.z(nb) == 7 && nb != npl && charge[nb] == 0 && has_h(nb) {
                    charge[nb] = 1;
                }
            }
        }
    }
}

/// `kitedock.typing.ligand_types` on a molecule whose hydrogens are all explicit.
pub fn ligand_types(m: &Mol, p: &Perception) -> LigandTypes {
    let n = m.len();
    let mut ptype = vec![-1i8; n];
    let mut charge: Vec<i8> = m.atoms.iter().map(|a| a.charge as i8).collect();
    let formal_charged = charge.iter().any(|&q| q != 0);
    for [a, b, c] in nitro_matches(m, p) {
        charge[a] = 0;
        charge[b] = 0;
        charge[c] = 0;
    }
    delocalize(m, p, &mut charge);
    for i in 0..n {
        let z = m.z(i);
        if z == 1 {
            continue;
        }
        let n_h = n_h_neighbours(m, i);
        let n_heavy = m.degree(i) - n_h;
        ptype[i] = match z {
            8 => {
                if n_h > 0 {
                    DONACC
                } else if (n_heavy == 1 || n_heavy == 2) && !is_ester_oxygen(m, p, i) {
                    ACCEPTOR
                } else {
                    NONPOLAR
                }
            }
            7 => {
                if n_h > 0 {
                    if amine_lone_pair_accessible(m, p, i) {
                        DONACC
                    } else {
                        DONOR
                    }
                } else if n_heavy == 1 || n_heavy == 2 {
                    ACCEPTOR
                } else {
                    NONPOLAR
                }
            }
            _ => NONPOLAR,
        };
    }
    let mut donor_h = Vec::new();
    let mut cho_h = Vec::new();
    for a in 0..n {
        if m.z(a) != 1 || m.degree(a) != 1 {
            continue;
        }
        let parent = m.adj[a][0].0;
        if matches!(m.z(parent), 7 | 8) {
            donor_h.push([a, parent]);
        } else if m.z(parent) == 6
            && m.adj[parent].iter().any(|&(nb, _)| {
                m.z(nb) == 7 && p.aromatic_atom[nb] && p.atom_in_ring[nb] && ptype[nb] == ACCEPTOR
            })
        {
            cho_h.push([a, parent]);
        }
    }
    // RDKit `atom.GetNeighbors()` order (bond insertion order): the original `acc_nb` multiplies the beta ramps in this order.
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); m.len()];
    for b in &m.bonds {
        nb[b.a].push(b.b);
        nb[b.b].push(b.a);
    }
    LigandTypes { ptype, charge, formal_charged, donor_h, cho_h, nb }
}

// ---------------- torsion tree ----------------

/// Rotatable bonds, as `Ligand.from_mol` finds them: single, non-ring bonds between two heavy atoms that are
/// neither triple-bonded nor terminal (SMARTS `[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]` on the heavy-atom graph), sorted
/// as (low, high) pairs.
///
/// `hydroxyl_rotors` adds the X-O and X-S bonds of hydroxyl and thiol groups. The SMARTS leaves them out
/// (the O is terminal), but the PDBQT trees the original KITE inputs came from do turn them, and without
/// them a donor hydrogen could never swing towards its partner. They carry no torsion energy
/// (`tors_heavy` is false for them) and no clash fragment boundary, as in `ReferenceScorer`.
pub fn rotatable_bonds(m: &Mol, p: &Perception, hydroxyl_rotors: bool) -> Vec<[usize; 2]> {
    let heavy_degree = |a: usize| m.adj[a].iter().filter(|&&(j, _)| m.z(j) > 1).count();
    let triple = |a: usize| m.adj[a].iter().any(|&(_, bi)| m.bonds[bi].order == 3);
    let mut out = Vec::new();
    for (bi, b) in m.bonds.iter().enumerate() {
        if m.z(b.a) <= 1 || m.z(b.b) <= 1 {
            continue;
        }
        if !is_single(m, p, bi) || p.ring_bonds[bi] {
            continue;
        }
        let ok = |a: usize| !triple(a) && heavy_degree(a) != 1;
        if ok(b.a) && ok(b.b) {
            out.push([b.a.min(b.b), b.a.max(b.b)]);
        } else if hydroxyl_rotors {
            for (x, o) in [(b.a, b.b), (b.b, b.a)] {
                let hydroxyl = matches!(m.z(o), 8 | 16)
                    && heavy_degree(o) == 1
                    && n_h_neighbours(m, o) >= 1
                    && heavy_degree(x) >= 2
                    && !triple(x);
                if hydroxyl {
                    out.push([x.min(o), x.max(o)]);
                    break;
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

const OFF_AXIS_A: f64 = 0.05;

fn off_axis(xyz: &[V3], a: usize, axis: V3, x: usize) -> bool {
    let v = sub(xyz[x], xyz[a]);
    let along = dot(v, axis);
    norm([v[0] - along * axis[0], v[1] - along * axis[1], v[2] - along * axis[2]]) > OFF_AXIS_A
}

/// `Ligand._pick_ref`.
fn pick_ref(
    xyz: &[V3],
    heavy_flag: &[bool],
    a: usize,
    b: usize,
    neighbours: &[usize],
    fallback: &[usize],
) -> Option<usize> {
    let d = sub(xyz[b], xyz[a]);
    let n = norm(d);
    let axis = [d[0] / n, d[1] / n, d[2] / n];
    let mut near: Vec<usize> = neighbours.iter().copied().filter(|&x| heavy_flag[x]).collect();
    near.sort_unstable();
    if let Some(&x) = near.iter().find(|&&x| off_axis(xyz, a, axis, x)) {
        return Some(x);
    }
    let mut fb: Vec<usize> = fallback.to_vec();
    fb.sort_by(|&x, &y| {
        norm(sub(xyz[x], xyz[a]))
            .total_cmp(&norm(sub(xyz[y], xyz[a])))
            .then(x.cmp(&y))
    });
    fb.into_iter().find(|&x| off_axis(xyz, a, axis, x))
}

/// Whether each oriented rotatable bond is defined by heavy atoms (`Ligand.tors_heavy`): both bond atoms
/// heavy and an off-axis heavy reference atom on each side. False for pure hydrogen rotations.
pub fn torsions_heavy(m: &Mol, rot_bonds: &[[usize; 2]], moving: &[Vec<usize>]) -> Vec<bool> {
    let xyz: Vec<V3> = m.atoms.iter().map(|a| a.xyz).collect();
    let heavy_flag: Vec<bool> = m.atoms.iter().map(|a| a.z > 1).collect();
    let heavy: Vec<usize> = (0..m.len()).filter(|&a| heavy_flag[a]).collect();
    rot_bonds
        .iter()
        .zip(moving)
        .map(|(&[j, k], mov)| {
            let in_mov = |a: usize| mov.contains(&a);
            let nj: Vec<usize> = m.adj[j].iter().map(|&(x, _)| x).filter(|&x| x != k).collect();
            let nk: Vec<usize> = m.adj[k].iter().map(|&(x, _)| x).filter(|&x| x != j).collect();
            let fall_i: Vec<usize> =
                heavy.iter().copied().filter(|&a| !in_mov(a) && a != j && a != k).collect();
            let fall_l: Vec<usize> = heavy.iter().copied().filter(|&a| in_mov(a) && a != k).collect();
            let i = pick_ref(&xyz, &heavy_flag, j, k, &nj, &fall_i);
            let l = pick_ref(&xyz, &heavy_flag, k, j, &nk, &fall_l);
            i.is_some() && l.is_some() && heavy_flag[j] && heavy_flag[k]
        })
        .collect()
}

/// `torsion.reference_quads`: for each rotatable bond (j, k), the first neighbour of j other than k and of k
/// other than j, heavy before hydrogen, then lowest index.
pub fn reference_quads(m: &Mol, rot_bonds: &[[usize; 2]]) -> Result<Vec<[usize; 4]>, String> {
    let first = |a: usize, skip: usize| -> Result<usize, String> {
        m.adj[a]
            .iter()
            .map(|&(x, _)| x)
            .filter(|&x| x != skip)
            .map(|x| (m.z(x) == 1, x))
            .min()
            .map(|(_, x)| x)
            .ok_or_else(|| format!("rotatable bond ({a},{skip}) end has no other neighbour"))
    };
    rot_bonds
        .iter()
        .map(|&[j, k]| Ok([first(j, k)?, j, k, first(k, j)?]))
        .collect()
}

/// Dihedral i-j-k-l, radians, in the form `ligand._dihedral` and the scorer use.
pub fn dihedral(p0: V3, p1: V3, p2: V3, p3: V3) -> f64 {
    let b0 = sub(p0, p1);
    let b1 = sub(p2, p1);
    let b2 = sub(p3, p2);
    let n = norm(b1);
    let b1 = [b1[0] / n, b1[1] / n, b1[2] / n];
    let s0 = dot(b0, b1);
    let v = [b0[0] - s0 * b1[0], b0[1] - s0 * b1[1], b0[2] - s0 * b1[2]];
    let s2 = dot(b2, b1);
    let w = [b2[0] - s2 * b1[0], b2[1] - s2 * b1[1], b2[2] - s2 * b1[2]];
    let x = dot(v, w);
    let y = dot(cross(b1, v), w);
    y.reference_atan2(x)
}

// ---------------- ligand-internal clash pairs ----------------

fn clash_rc(elem_a: u8, h_a: bool, elem_b: u8, h_b: bool, n_bonds: usize) -> f64 {
    let class1 = |z: u8| matches!(z, 7 | 8 | 9 | 17 | 35);
    let (c1a, c1b) = (class1(elem_a), class1(elem_b));
    let c2a = c1a && !(matches!(elem_a, 7 | 8) && h_a);
    let c2b = c1b && !(matches!(elem_b, 7 | 8) && h_b);
    // (r_clash for 1-4 pairs, r_clash beyond 1-4), Korb 2009 Table 4.
    let (near, far) = if c1a && c1b {
        (2.50, 2.50)
    } else if (c2a && !c1b) || (c2b && !c1a) {
        (2.50, 2.75)
    } else {
        (2.75, 3.00)
    };
    if n_bonds == 3 {
        near
    } else {
        far
    }
}

/// Heavy-atom pairs in different rigid fragments and at least three bonds apart, with their cut-off.
/// Fragments are cut only at bonds whose torsion is defined by heavy atoms.
pub fn clash_pairs(
    m: &Mol,
    heavy: &[usize],
    rot_bonds: &[[usize; 2]],
    tors_heavy: &[bool],
) -> (Vec<[usize; 2]>, Vec<f64>) {
    let n = m.len();
    let cut: Vec<[usize; 2]> = rot_bonds
        .iter()
        .zip(tors_heavy)
        .filter(|(_, &h)| h)
        .map(|(&[a, b], _)| [a.min(b), a.max(b)])
        .collect();
    let is_cut = |a: usize, b: usize| cut.contains(&[a.min(b), a.max(b)]);
    let mut frag = vec![usize::MAX; n];
    let mut n_frag = 0;
    for s in 0..n {
        if frag[s] != usize::MAX {
            continue;
        }
        frag[s] = n_frag;
        let mut q = VecDeque::from([s]);
        while let Some(a) = q.pop_front() {
            for &(b, _) in &m.adj[a] {
                if frag[b] == usize::MAX && !is_cut(a, b) {
                    frag[b] = n_frag;
                    q.push_back(b);
                }
            }
        }
        n_frag += 1;
    }
    let has_h = |a: usize| n_h_neighbours(m, a) > 0;
    let mut pairs = Vec::new();
    let mut rcs = Vec::new();
    for (x, &a) in heavy.iter().enumerate() {
        // Topological distance from `a` to every atom.
        let mut dist = vec![usize::MAX; n];
        dist[a] = 0;
        let mut q = VecDeque::from([a]);
        while let Some(u) = q.pop_front() {
            for &(v, _) in &m.adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = dist[u] + 1;
                    q.push_back(v);
                }
            }
        }
        for &b in &heavy[x + 1..] {
            if frag[a] == frag[b] || dist[b] < 3 {
                continue;
            }
            rcs.push(clash_rc(m.z(a), has_h(a), m.z(b), has_h(b), dist[b]));
            pairs.push([a, b]);
        }
    }
    (pairs, rcs)
}

// ---------------- Sybyl typing and the Tripos torsion table ----------------

fn is_carbonyl_c(m: &Mol, p: &Perception, a: usize) -> bool {
    m.z(a) == 6 && m.adj[a].iter().any(|&(o, bi)| is_double(m, p, bi) && m.z(o) == 8)
}

fn is_amide_n(m: &Mol, p: &Perception, a: usize) -> bool {
    m.z(a) == 7
        && m.atoms[a].charge == 0
        && !p.aromatic_atom[a]
        && m.degree(a) == 3
        && m.adj[a].iter().all(|&(_, bi)| is_single(m, p, bi))
        && m.adj[a].iter().any(|&(nb, _)| is_carbonyl_c(m, p, nb))
}

fn is_nitro_n(m: &Mol, p: &Perception, a: usize) -> bool {
    if m.z(a) != 7 || m.atoms[a].charge != 1 || p.aromatic_atom[a] || m.degree(a) != 3 {
        return false;
    }
    let (mut dbl, mut sgl) = (0, 0);
    for &(o, bi) in &m.adj[a] {
        if m.z(o) != 8 || m.degree(o) != 1 {
            continue;
        }
        if is_double(m, p, bi) && m.atoms[o].charge == 0 {
            dbl += 1;
        } else if is_single(m, p, bi) && m.atoms[o].charge == -1 {
            sgl += 1;
        }
    }
    dbl == 1 && sgl == 1
}

fn sybyl_type(m: &Mol, p: &Perception, i: usize) -> Result<&'static str, String> {
    let z = m.z(i);
    let q = m.atoms[i].charge;
    let deg = m.degree(i);
    let fail = |why: &str| -> Result<&'static str, String> {
        Err(format!("E_SYBYL_TYPE: atom {} ({}): {why}", i + 1, super::mol::element_symbol(z)))
    };
    let n_double = m.adj[i].iter().filter(|&&(_, bi)| is_double(m, p, bi)).count();
    let n_triple = m.adj[i].iter().filter(|&&(_, bi)| m.bonds[bi].order == 3).count();
    let all_single = m.adj[i].iter().all(|&(_, bi)| is_single(m, p, bi));
    let hyb = p.hyb[i];
    let arom = p.aromatic_atom[i];
    match z {
        1 => {
            if q == 0 && deg == 1 {
                Ok("H")
            } else {
                fail(&format!("charge {q}, degree {deg}"))
            }
        }
        9 | 17 | 35 | 53 => {
            if q == 0 && deg == 1 {
                Ok(match z {
                    9 => "F",
                    17 => "Cl",
                    35 => "Br",
                    _ => "I",
                })
            } else {
                fail(&format!("halogen charge {q}, degree {deg}"))
            }
        }
        6 => {
            if q != 0 {
                return fail(&format!("charged carbon ({q})"));
            }
            if arom {
                return Ok("C.ar");
            }
            match hyb {
                Hyb::Sp => Ok("C.1"),
                Hyb::Sp2 => Ok("C.2"),
                Hyb::Sp3 => Ok("C.3"),
                _ => fail("carbon hybridisation"),
            }
        }
        7 => {
            if q == 1 {
                if !arom && deg == 4 && all_single {
                    return Ok("N.4");
                }
                if arom {
                    return if deg == 2 || deg == 3 { Ok("N.ar") } else { fail("aromatic N+ degree") };
                }
                if is_nitro_n(m, p, i) {
                    return Ok("N.pl3");
                }
                if deg == 3 && n_double == 1 && n_triple == 0 {
                    return Ok("N.pl3");
                }
                return fail("unrecognised N+");
            }
            if q != 0 {
                return fail(&format!("charged nitrogen ({q})"));
            }
            if arom {
                return match deg {
                    2 => Ok("N.ar"),
                    3 => Ok("N.pl3"),
                    _ => fail("aromatic nitrogen degree"),
                };
            }
            if n_triple > 0 {
                return if n_triple == 1 && deg == 1 { Ok("N.1") } else { fail("triple-bonded N is not terminal") };
            }
            if n_double > 0 {
                return if n_double == 1 && deg == 2 { Ok("N.2") } else { fail("double-bonded N is not two-coordinate") };
            }
            if deg != 3 {
                return fail(&format!("single-bonded neutral N of degree {deg}"));
            }
            if is_amide_n(m, p, i) {
                return Ok("N.am");
            }
            match hyb {
                Hyb::Sp2 => Ok("N.pl3"),
                Hyb::Sp3 => Ok("N.3"),
                _ => fail("nitrogen hybridisation"),
            }
        }
        8 => {
            // SOURCE_GAP, an extension of the KITE Tripos typing: a terminal O- (carboxylate, sulfonate,
            // phosphate, N-oxide, nitro) is typed O.2, the Sybyl O.co2 geometry. The KITE reference refuses
            // everything but the nitro case, which failed 112 of the 300 DEV ligands (carboxylates). The
            // parity harness applies the same widening to the reference so both sides are compared on it.
            if q == -1 && deg == 1 && all_single {
                return Ok("O.2");
            }
            if q != 0 {
                return fail(&format!("charged oxygen ({q})"));
            }
            if n_double == 1 && deg == 1 {
                return Ok("O.2");
            }
            if deg == 2 && (arom || all_single) {
                return Ok("O.3");
            }
            fail(&format!("oxygen degree {deg}, double bonds {n_double}"))
        }
        16 => {
            if q != 0 {
                return fail(&format!("charged sulfur ({q})"));
            }
            if arom {
                return if deg == 2 { Ok("S.3") } else { fail("aromatic sulfur degree") };
            }
            if n_triple > 0 {
                return fail("triple-bonded sulfur");
            }
            let d_o = m
                .adj[i]
                .iter()
                .filter(|&&(o, bi)| is_double(m, p, bi) && m.z(o) == 8)
                .count();
            if n_double == 0 && deg == 2 {
                Ok("S.3")
            } else if n_double == 1 && d_o == 0 && deg == 1 {
                Ok("S.2")
            } else if n_double == 1 && d_o == 1 && deg == 3 {
                Ok("S.O")
            } else if n_double == 2 && d_o == 2 && deg == 4 {
                Ok("S.O2")
            } else {
                fail(&format!("sulfur degree {deg}, double bonds {n_double} (to O {d_o})"))
            }
        }
        15 => {
            if q == 0 && !arom && n_triple == 0 && ((deg == 4 && n_double == 1) || (deg == 3 && n_double == 0)) {
                Ok("P.3")
            } else {
                fail(&format!("phosphorus charge {q}, degree {deg}, double bonds {n_double}"))
            }
        }
        _ => fail("element is not in the Tripos Table I type list"),
    }
}

pub fn sybyl_types(m: &Mol, p: &Perception) -> Result<Vec<&'static str>, String> {
    (0..m.len()).map(|i| sybyl_type(m, p, i)).collect()
}

/// Table V bond type of the bond between j and k.
fn bond_type(m: &Mol, p: &Perception, j: usize, k: usize) -> Result<&'static str, String> {
    let bi = m.bond_between(j, k).ok_or_else(|| format!("no bond between {j} and {k}"))?;
    if p.aromatic_bond[bi] {
        return Ok("ar");
    }
    Ok(match m.bonds[bi].order {
        1 => {
            if (is_amide_n(m, p, j) && is_carbonyl_c(m, p, k)) || (is_amide_n(m, p, k) && is_carbonyl_c(m, p, j)) {
                "am"
            } else {
                "1"
            }
        }
        2 => "2",
        3 => "3",
        _ => return Err("E_SYBYL_TYPE: bond type outside Table V".into()),
    })
}

/// (k kcal/mol, s) for a four-atom type pattern, with the KITE precedence rule (see `tripos.py`): candidate
/// rows share the inner pair and bond type in either direction; the row with the most specified outer atoms
/// wins; ties go to i-j-k-l direction, then table order.
fn torsion_params(ti: &str, tj: &str, tk: &str, tl: &str, btype: &str) -> (f64, i32) {
    let mut best: Option<((i32, usize, usize), usize)> = None;
    for (direction, (a, b, c, d)) in [(ti, tj, tk, tl), (tl, tk, tj, ti)].into_iter().enumerate() {
        for (n, row) in tripos_table::ROWS.iter().enumerate() {
            let (ri, rj, rk, rl, rb, _, _) = *row;
            if rj != b || rk != c || rb != btype {
                continue;
            }
            if (ri == "*" || ri == a) && (rl == "*" || rl == d) {
                let rank = (-(((ri != "*") as i32) + ((rl != "*") as i32)), direction, n);
                if best.as_ref().map_or(true, |(r, _)| rank < *r) {
                    best = Some((rank, n));
                }
            }
        }
    }
    match best {
        None => (tripos_table::DEFAULT_K, tripos_table::DEFAULT_S),
        Some((_, n)) => (tripos_table::ROWS[n].5, tripos_table::ROWS[n].6),
    }
}

/// 1-degree torsion energy table per rotatable bond (zero rows for hydrogen-only torsions), indexed by the
/// torsion difference from the input pose. `E = k (1 + sign(s) cos(|s| phi))`, summed over every bonded
/// quadruple around the bond.
pub fn tripos_table(
    m: &Mol,
    p: &Perception,
    rot_bonds: &[[usize; 2]],
    tors_heavy: &[bool],
) -> Result<Vec<f64>, String> {
    // Typing is unconditional, so an unrecognised atom fails whether or not the ligand is flexible.
    let types = sybyl_types(m, p)?;
    let xyz: Vec<V3> = m.atoms.iter().map(|a| a.xyz).collect();
    let mut table = vec![0.0f64; rot_bonds.len() * 360];
    for (t, &[j, k]) in rot_bonds.iter().enumerate() {
        if !tors_heavy[t] {
            continue;
        }
        let btype = bond_type(m, p, j, k)?;
        for &(i, _) in &m.adj[j] {
            if i == k {
                continue;
            }
            for &(l, _) in &m.adj[k] {
                if l == j {
                    continue;
                }
                let (kf, s) = torsion_params(types[i], types[j], types[k], types[l], btype);
                let phi0 = dihedral(xyz[i], xyz[j], xyz[k], xyz[l]);
                for d in 0..360 {
                    let theta = phi0 + (d as f64).to_radians();
                    let sign = if s > 0 { 1.0 } else if s < 0 { -1.0 } else { 0.0 };
                    table[t * 360 + d] += kf * (1.0 + sign * ((s.abs() as f64) * theta).reference_cos());
                }
            }
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::sdf::parse_molecule;

    /// Ethanol heavy atoms C-C-O, built in 3D by hand and given hydrogens.
    fn ethanol() -> (Mol, Perception) {
        let text = "ethanol\n  t\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0\n    1.5200    0.0000    0.0000 C   0  0  0  0  0  0\n    2.0500    1.3500    0.0000 O   0  0  0  0  0  0\n  1  2  1  0\n  2  3  1  0\nM  END\n";
        let m = parse_molecule(text).unwrap().with_explicit_hydrogens().unwrap();
        let p = m.perceive();
        (m, p)
    }

    #[test]
    fn ethanol_types_and_hydroxyl_rotor() {
        let (m, p) = ethanol();
        let t = ligand_types(&m, &p);
        assert_eq!(&t.ptype[..3], &[NONPOLAR, NONPOLAR, DONACC]);
        assert!(t.ptype[3..].iter().all(|&x| x == -1));
        assert_eq!(t.donor_h.len(), 1);
        assert_eq!(t.donor_h[0][1], 2);
        assert!(t.cho_h.is_empty());
        // SMARTS rotors: C-C has a terminal methyl (heavy degree 1) -> none; hydroxyl rotor: C-O.
        assert!(rotatable_bonds(&m, &p, false).is_empty());
        assert_eq!(rotatable_bonds(&m, &p, true), vec![[1, 2]]);
    }

    #[test]
    fn clash_cutoffs_follow_table_4() {
        assert_eq!(clash_rc(8, false, 7, false, 4), 2.50); // class1 - class1
        assert_eq!(clash_rc(8, false, 6, false, 4), 2.75); // class2 - class3, beyond 1-4
        assert_eq!(clash_rc(8, false, 6, false, 3), 2.50); // same, 1-4
        assert_eq!(clash_rc(6, false, 6, false, 4), 3.00); // class3 - class3
        assert_eq!(clash_rc(6, false, 6, false, 3), 2.75);
        // OH donor oxygen is class1 but not class2: with a carbon it is class3-like.
        assert_eq!(clash_rc(8, true, 6, false, 4), 3.00);
    }

    #[test]
    fn tripos_precedence_prefers_the_more_specific_row() {
        // C.3-C.3 single bond: the table has an exact C.3 C.3 row for any outer atoms.
        let (k, s) = torsion_params("C.3", "C.3", "C.3", "C.3", "1");
        assert!(k > 0.0 && s != 0);
        // An inner pair that is not in the table falls back to the default.
        let (k, s) = torsion_params("C.3", "I", "I", "C.3", "1");
        assert_eq!((k, s), (tripos_table::DEFAULT_K, tripos_table::DEFAULT_S));
    }

    #[test]
    fn dihedral_matches_the_geometric_definition() {
        let d = dihedral([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]);
        assert!((d.abs() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let trans = dihedral([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 1.0]);
        assert!((trans.abs() - std::f64::consts::PI).abs() < 1e-12);
    }
}

// ---------------- assembled ligand ----------------

use crate::topology::LigandTopology;

/// Everything the scorer and the GA need from the ligand, in one place.
///
/// Atom order: the input atoms keep their indices `0..n_input`; the hydrogens added for typing follow. A
/// pose is reported for the first `n_input` atoms only, which is the caller's own order.
#[derive(Clone, Debug)]
pub struct PreparedLigand {
    pub n_input: usize,
    pub mol: Mol,
    pub perception: Perception,
    pub types: LigandTypes,
    pub topology: LigandTopology,
    /// Oriented (parent, child), as `topology.rotatable_bonds()`.
    pub rot_bonds: Vec<[usize; 2]>,
    pub tors_heavy: Vec<bool>,
    pub quads: Vec<[usize; 4]>,
    pub phi0: Vec<f64>,
    /// `rot_bonds.len() x 360`, row-major.
    pub torsion_table: Vec<f64>,
    pub clash_pairs: Vec<[usize; 2]>,
    pub clash_rc: Vec<f64>,
}

/// Parses one V2000 ligand, adds hydrogens when the input has none (a mixed input is refused: either every
/// hydrogen is given or none is), and derives every ligand-side ChemPLP array.
/// Compatibility entry point: the original rotor rule (`hydroxyl_rotors`) is replaced by the Meeko torsion tree of
/// the original KITE-GA input; use [`prepare_ligand_with`] to choose.
pub fn prepare_ligand(sdf_text: &str, hydroxyl_rotors: bool) -> Result<PreparedLigand, String> {
    prepare_ligand_with(sdf_text, hydroxyl_rotors, true)
}

pub fn prepare_ligand_with(sdf_text: &str, hydroxyl_rotors: bool, meeko_tree: bool) -> Result<PreparedLigand, String> {
    prepare_ligand_with_table(sdf_text, hydroxyl_rotors, meeko_tree, None, tripos_table)
}

#[cfg(feature = "mmff94")]
pub fn prepare_ligand_mmff94(sdf_text: &str) -> Result<PreparedLigand, String> {
    prepare_ligand_with_table(sdf_text, false, true, None, crate::mmff_energy::build_table)
}

#[cfg(feature = "mmff94")]
pub fn prepare_archived_ligand_mmff94(sdf_text: &str, pdbqt_text: &str) -> Result<PreparedLigand, String> {
    prepare_ligand_with_table(sdf_text, false, true, Some(pdbqt_text), crate::mmff_energy::build_table)
}

fn archived_topology(mol: &Mol, text: &str, coords: Vec<V3>, z: Vec<i32>, bonds: &[[usize; 2]]) -> Result<LigandTopology, String> {
    use std::collections::{BTreeMap, BTreeSet};

    let mut indices = BTreeMap::new();
    for line in text.lines().filter_map(|line| line.strip_prefix("REMARK INDEX MAP")) {
        let numbers = line.split_whitespace().map(str::parse::<usize>).collect::<Result<Vec<_>, _>>()
            .map_err(|_| "invalid ligand PDBQT INDEX MAP")?;
        if numbers.len() % 2 != 0 {
            return Err("ligand PDBQT INDEX MAP has an incomplete pair".into());
        }
        for pair in numbers.chunks_exact(2) {
            let [index, serial] = [pair[0], pair[1]];
            if index == 0 || index > mol.len() || indices.insert(serial, index - 1).is_some() {
                return Err("duplicate serial or invalid SDF index in ligand PDBQT INDEX MAP".into());
            }
        }
    }
    let lookup = |serial: &str| -> Result<usize, String> {
        let serial: usize = serial.trim().parse().map_err(|_| "invalid ligand PDBQT serial")?;
        indices.get(&serial).copied().ok_or_else(|| format!("ligand PDBQT atom {serial} missing from INDEX MAP"))
    };
    let (mut atoms, mut root, mut edges) = (BTreeSet::new(), Vec::new(), Vec::new());
    let mut in_root = false;
    for line in text.lines() {
        if line.starts_with("ROOT") { in_root = true; }
        else if line.starts_with("ENDROOT") { in_root = false; }
        else if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let index = lookup(line.get(6..11).ok_or("truncated ligand PDBQT atom")?)?;
            if !atoms.insert(index) { return Err("repeated ligand atom in PDBQT".into()); }
            let kind = line.get(77..79).ok_or("missing ligand PDBQT atom type")?.trim();
            if kind.starts_with('H') != (mol.z(index) == 1) {
                return Err(format!("ligand PDBQT element mismatch at SDF atom {}", index + 1));
            }
            for axis in 0..3 {
                let start = 30 + 8 * axis;
                let position: f64 = line.get(start..start + 8).ok_or("missing ligand PDBQT coordinate")?
                    .trim().parse().map_err(|_| "invalid ligand PDBQT coordinate")?;
                if !position.is_finite() || (position - coords[index][axis]).abs() > 0.002 {
                    return Err(format!("ligand PDBQT coordinate mismatch at SDF atom {}", index + 1));
                }
            }
            if in_root { root.push(index); }
        } else if let Some(branch) = line.strip_prefix("BRANCH") {
            let fields: Vec<_> = branch.split_whitespace().collect();
            let [parent, child] = fields.as_slice() else { return Err("invalid ligand PDBQT BRANCH row".into()); };
            edges.push([lookup(parent)?, lookup(child)?]);
        }
    }
    if z.iter().enumerate().any(|(index, &element)| element > 1 && !atoms.contains(&index)) {
        return Err("ligand PDBQT is missing heavy atoms".into());
    }
    let topology = LigandTopology::from_oriented(coords, z, bonds, &edges)?;
    if root.iter().any(|i| !topology.root().contains(i)) {
        return Err("ligand PDBQT ROOT conflicts with the branch tree".into());
    }
    Ok(topology)
}

fn prepare_ligand_with_table(
    sdf_text: &str,
    hydroxyl_rotors: bool,
    meeko_tree: bool,
    archived_pdbqt: Option<&str>,
    table: impl FnOnce(&Mol, &Perception, &[[usize; 2]], &[bool]) -> Result<Vec<f64>, String>,
) -> Result<PreparedLigand, String> {
    let input = super::sdf::parse_molecule(sdf_text)?;
    let n_input = input.len();
    let has_h = (0..n_input).any(|i| input.z(i) == 1);
    let mol = if has_h || archived_pdbqt.is_some() {
        let p = input.perceive();
        if p.implicit_h.iter().any(|&h| h > 0) {
            return Err("the ligand lists some hydrogens but not all of them; give all or none".into());
        }
        input
    } else {
        input.with_explicit_hydrogens()?
    };
    let perception = mol.perceive();
    let types = ligand_types(&mol, &perception);
    let bonds: Vec<[usize; 2]> = mol.bonds.iter().map(|b| [b.a, b.b]).collect();
    let coords: Vec<V3> = mol.atoms.iter().map(|a| a.xyz).collect();
    let z: Vec<i32> = mol.atoms.iter().map(|a| a.z as i32).collect();
    let topology = if let Some(pdbqt) = archived_pdbqt {
        archived_topology(&mol, pdbqt, coords, z, &bonds)?
    } else if meeko_tree {
        let oriented = super::meeko_tree::meeko_rot_bonds(&mol, &perception)?;
        LigandTopology::from_oriented(coords, z, &bonds, &oriented)?
    } else {
        let rot_input = rotatable_bonds(&mol, &perception, hydroxyl_rotors);
        LigandTopology::new(coords, z, &bonds, &rot_input)?
    };
    let rot_bonds = topology.rotatable_bonds().to_vec();
    let moving: Vec<Vec<usize>> = (0..rot_bonds.len()).map(|t| topology.moving(t).to_vec()).collect();
    let tors_heavy = torsions_heavy(&mol, &rot_bonds, &moving);
    let quads = reference_quads(&mol, &rot_bonds)?;
    let xyz: Vec<V3> = mol.atoms.iter().map(|a| a.xyz).collect();
    let phi0 = quads
        .iter()
        .map(|&[i, j, k, l]| dihedral(xyz[i], xyz[j], xyz[k], xyz[l]))
        .collect();
    let torsion_table = table(&mol, &perception, &rot_bonds, &tors_heavy)?;
    let (clash_pairs, clash_rc) = clash_pairs(&mol, topology.heavy(), &rot_bonds, &tors_heavy);
    Ok(PreparedLigand {
        n_input,
        mol,
        perception,
        types,
        topology,
        rot_bonds,
        tors_heavy,
        quads,
        phi0,
        torsion_table,
        clash_pairs,
        clash_rc,
    })
}
