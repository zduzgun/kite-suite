//! Receptor model and ChemPLP atom typing (Korb 2009 Table 1), port of `kitedock.receptor.Receptor._type`,
//! `kitedock.metal` and the His CH-donor rule.
//!
//! The reference read `receptor.pdbqt`: polar hydrogens only, an AutoDock type per atom. The product reads
//! the raw `receptor.pdb` instead, so [`Receptor::from_pdb`] first does what the PDBQT preparation did:
//! apolar hydrogens (those on carbon) are dropped, crystallographic waters are dropped (they are bare
//! oxygens here and would type as apolar), alternate locations other than the first are dropped. What is
//! left is exactly what `Receptor._type` was written for, and from there the rules are the reference's.
//!
//! The archive PDBQT path retains polar hydrogens, water and AutoDock types in file order.

use super::mol::{add, cross, dot, norm, scale, sub, unit, V3};
use crate::decode::svd3;
use crate::lapack_svd::lapack_rotation;
use crate::lapack_svd::{dot3_gemm, dot3_gemv};

pub const DONOR: i8 = 0;
pub const ACCEPTOR: i8 = 1;
pub const DONACC: i8 = 2;
pub const NONPOLAR: i8 = 3;
pub const METAL: i8 = 4;

/// Metal ions the reference recognises (`receptor.METALS`).
const METALS: &[&str] = &[
    "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Cd", "Hg", "Al",
    "Cr", "V", "Mo", "W", "Pt", "Pd", "Ag", "Au", "Ga",
];

/// Metal for which a polyhedron is never fitted (`metal.EQ14_ELEMENTS`).
const EQ14: &[&str] = &["Mg", "Ca"];

const METAL_H_CUTOFF: f64 = 1.6;
const BOND_TOL: f64 = 0.45;
const XH_TOL: f64 = 0.2;
const CH_LENGTH: f64 = 1.08;
const COORD_CUTOFF: f64 = 2.8;
const POINT_DIST: f64 = 2.2;
const WATERS: &[&str] = &["HOH", "WAT", "H2O", "DOD", "TIP", "T3P", "SOL"];

/// RDKit 2025.09.4 GetRcovalent, indexed by the canonical element symbol.
/// The archived receptor parser accepts the full RDKit periodic table.
fn rcov(el: &str) -> Option<f64> {
    Some(match el {
        "*" => 0.00,
        "H" => 0.31,
        "He" => 0.28,
        "Li" => 1.28,
        "Be" => 0.96,
        "B" => 0.84,
        "C" => 0.76,
        "N" => 0.71,
        "O" => 0.66,
        "F" => 0.57,
        "Ne" => 0.58,
        "Na" => 1.66,
        "Mg" => 1.41,
        "Al" => 1.21,
        "Si" => 1.11,
        "P" => 1.07,
        "S" => 1.05,
        "Cl" => 1.02,
        "Ar" => 1.06,
        "K" => 2.03,
        "Ca" => 1.76,
        "Sc" => 1.70,
        "Ti" => 1.60,
        "V" => 1.52,
        "Cr" => 1.39,
        "Mn" => 1.39,
        "Fe" => 1.32,
        "Co" => 1.26,
        "Ni" => 1.24,
        "Cu" => 1.32,
        "Zn" => 1.22,
        "Ga" => 1.22,
        "Ge" => 1.20,
        "As" => 1.19,
        "Se" => 1.20,
        "Br" => 1.20,
        "Kr" => 1.16,
        "Rb" => 2.20,
        "Sr" => 1.95,
        "Y" => 1.90,
        "Zr" => 1.75,
        "Nb" => 1.64,
        "Mo" => 1.54,
        "Tc" => 1.47,
        "Ru" => 1.46,
        "Rh" => 1.42,
        "Pd" => 1.39,
        "Ag" => 1.45,
        "Cd" => 1.44,
        "In" => 1.42,
        "Sn" => 1.39,
        "Sb" => 1.39,
        "Te" => 1.38,
        "I" => 1.39,
        "Xe" => 1.40,
        "Cs" => 2.44,
        "Ba" => 2.15,
        "La" => 2.07,
        "Ce" => 2.04,
        "Pr" => 2.03,
        "Nd" => 2.01,
        "Pm" => 1.99,
        "Sm" => 1.98,
        "Eu" => 1.98,
        "Gd" => 1.96,
        "Tb" => 1.94,
        "Dy" => 1.92,
        "Ho" => 1.92,
        "Er" => 1.89,
        "Tm" => 1.90,
        "Yb" => 1.87,
        "Lu" => 1.87,
        "Hf" => 1.75,
        "Ta" => 1.70,
        "W" => 1.62,
        "Re" => 1.51,
        "Os" => 1.44,
        "Ir" => 1.41,
        "Pt" => 1.36,
        "Au" => 1.36,
        "Hg" => 1.32,
        "Tl" => 1.45,
        "Pb" => 1.46,
        "Bi" => 1.48,
        "Po" => 1.40,
        "At" => 1.50,
        "Rn" => 1.50,
        "Fr" => 2.60,
        "Ra" => 2.20,
        "Ac" => 2.15,
        "Th" => 2.06,
        "Pa" => 2.00,
        "U" => 1.96,
        "Np" => 1.90,
        "Pu" => 1.87,
        "Am" => 1.80,
        "Cm" => 1.69,
        "Bk" => 1.90,
        "Cf" => 1.90,
        "Es" => 1.90,
        "Fm" => 1.90,
        "Md" => 1.90,
        "No" => 1.90,
        "Lr" => 1.90,
        "Rf" => 1.90,
        "Db" => 1.90,
        "Sg" => 1.90,
        "Bh" => 1.90,
        "Hs" => 1.90,
        "Mt" => 1.90,
        "Ds" => 1.90,
        "Rg" => 1.90,
        "Cn" => 1.90,
        "Nh" => 1.36,
        "Fl" => 1.43,
        "Mc" => 1.62,
        "Lv" => 1.75,
        "Ts" => 1.65,
        "Og" => 1.57,
        _ => return None,
    })
}

fn xh_ideal(el: &str) -> Option<f64> {
    match el {
        "N" => Some(1.01),
        "O" => Some(0.96),
        "S" => Some(1.34),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct Receptor {
    pub name: Vec<String>,
    pub resname: Vec<String>,
    /// (chain, residue number, insertion code)
    pub resid: Vec<(char, String, char)>,
    pub elem: Vec<String>,
    pub xyz: Vec<V3>,
    pub metals: Vec<usize>,
    pub neighbors: Vec<Vec<usize>>,
    pub n_h: Vec<usize>,
    pub ptype: Vec<i8>,
    pub charge: Vec<i8>,
    pub donor_h: Vec<[usize; 2]>,
    pub cho_h_xyz: Vec<V3>,
    pub cho_c: Vec<usize>,
    pub ignored_h: Vec<usize>,
    pub stats: ReceptorStats,
}

/// What the raw-PDB to PDBQT-like reduction did, so a surprising input shows up in the run record.
#[derive(Clone, Debug, Default)]
pub struct ReceptorStats {
    pub atoms_in_file: usize,
    pub waters_dropped: usize,
    pub apolar_h_dropped: usize,
    pub altloc_dropped: usize,
    pub orphan_h_dropped: usize,
    pub atoms_kept: usize,
}

fn normalise_element(raw: &str, atom_name: &str) -> String {
    let t = raw.trim();
    let base = if t.is_empty() {
        // No element column: the first letters of the atom name, as old PDB files wrote them.
        atom_name
            .trim()
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .take(2)
            .collect::<String>()
    } else {
        t.to_string()
    };
    let mut chars = base.chars();
    match chars.next() {
        Some(first) => first.to_ascii_uppercase().to_string() + &chars.as_str().to_ascii_lowercase(),
        None => String::new(),
    }
}

struct RawAtom {
    name: String,
    resname: String,
    resid: (char, String, char),
    elem: String,
    xyz: V3,
    accepts_with_hydrogen: bool,
}

impl RawAtom {
    fn parse(row: &str, element: &str, accepts_with_hydrogen: bool) -> Result<Self, String> {
        let name = row[12..16].trim();
        let resname = row[17..20].trim();
        if rcov(element).is_none() {
            return Err(format!("unsupported receptor element {element:?} (atom {name} {resname})"));
        }
        let coord = |start| {
            row[start..start + 8].trim().parse::<f64>().ok().filter(|v| v.is_finite())
                .ok_or_else(|| format!("unreadable coordinate in receptor line: {}", row.trim_end()))
        };
        Ok(Self {
            name: name.into(),
            resname: resname.into(),
            resid: (row.as_bytes()[21] as char, row[22..26].trim().into(), row.as_bytes()[26] as char),
            elem: element.into(),
            xyz: [coord(30)?, coord(38)?, coord(46)?],
            accepts_with_hydrogen,
        })
    }
}

impl Receptor {
    /// Read a prepared PDBQT without dropping, moving or regenerating any atoms.
    pub fn from_pdbqt(text: &str) -> Result<Self, String> {
        let mut atoms = Vec::new();
        for line in text.lines().filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM")) {
            if !line.is_ascii() || line.len() < 78 {
                return Err("invalid PDBQT atom record".into());
            }
            let row = format!("{line:<79}");
            let ad = row[77..79].trim();
            let element = match ad {
                "A" => "C",
                "NA" | "NS" => "N",
                "OA" | "OS" => "O",
                "SA" => "S",
                "HD" | "HS" => "H",
                element => element,
            };
            atoms.push(RawAtom::parse(&row, element, ad == "NA")?);
        }
        let n = atoms.len();
        if n == 0 {
            return Err("the PDBQT receptor has no atoms".into());
        }
        Self::typed(atoms, ReceptorStats { atoms_in_file: n, atoms_kept: n, ..ReceptorStats::default() })
    }

    /// Reads a PDB file and builds the typed receptor. `keep_waters` is for experiments; the product keeps
    /// them out.
    pub fn from_pdb(text: &str, keep_waters: bool) -> Result<Self, String> {
        let mut stats = ReceptorStats::default();
        let mut raw: Vec<RawAtom> = Vec::new();
        for line in text.lines() {
            if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
                continue;
            }
            stats.atoms_in_file += 1;
            if !line.is_ascii() {
                return Err("invalid PDB atom record".into());
            }
            let pad = format!("{line:<80}");
            let altloc = pad.as_bytes()[16] as char;
            if !matches!(altloc, ' ' | 'A' | '1') {
                stats.altloc_dropped += 1;
                continue;
            }
            let name = pad[12..16].trim();
            let resname = pad[17..20].trim();
            if !keep_waters && WATERS.contains(&resname) {
                stats.waters_dropped += 1;
                continue;
            }
            let elem = normalise_element(&pad[76..78], name);
            raw.push(RawAtom::parse(&pad, &elem, false)?);
        }
        if raw.is_empty() {
            return Err("the receptor has no atoms".into());
        }
        let kept = Self::drop_apolar_hydrogens(raw, &mut stats);
        stats.atoms_kept = kept.len();
        Self::typed(kept, stats)
    }

    /// Keeps only hydrogens the reference would have had: bonded to N, O or S (nearest heavy atom within
    /// 1.3 A is a polar one) or lying close to a metal-free polar partner at the ideal X-H distance.
    fn drop_apolar_hydrogens(raw: Vec<RawAtom>, stats: &mut ReceptorStats) -> Vec<RawAtom> {
        let heavy: Vec<usize> = (0..raw.len()).filter(|&i| raw[i].elem != "H").collect();
        let cells = CellIndex::new(heavy.iter().map(|&i| (i, raw[i].xyz)).collect(), 2.0);
        let mut keep = vec![true; raw.len()];
        for i in 0..raw.len() {
            if raw[i].elem != "H" {
                continue;
            }
            let mut nearest: Option<(f64, &str)> = None;
            for j in cells.within(raw[i].xyz, 1.54) {
                let d = norm(sub(raw[i].xyz, raw[j].xyz));
                if nearest.map_or(true, |(best, _)| d < best) {
                    nearest = Some((d, raw[j].elem.as_str()));
                }
            }
            match nearest {
                Some((_, el)) if xh_ideal(el).is_some() => {}
                Some((_, "C")) => {
                    keep[i] = false;
                    stats.apolar_h_dropped += 1;
                }
                Some(_) => {
                    keep[i] = false;
                    stats.apolar_h_dropped += 1;
                }
                None => {
                    keep[i] = false;
                    stats.orphan_h_dropped += 1;
                }
            }
        }
        raw.into_iter().zip(keep).filter(|(_, k)| *k).map(|(a, _)| a).collect()
    }

    fn typed(raw: Vec<RawAtom>, stats: ReceptorStats) -> Result<Self, String> {
        let n = raw.len();
        let elem: Vec<String> = raw.iter().map(|a| a.elem.clone()).collect();
        let xyz: Vec<V3> = raw.iter().map(|a| a.xyz).collect();
        let is_h: Vec<bool> = elem.iter().map(|e| e == "H").collect();
        let is_metal: Vec<bool> = elem.iter().map(|e| METALS.contains(&e.as_str())).collect();
        let heavy: Vec<usize> = (0..n).filter(|&i| !is_h[i] && !is_metal[i]).collect();
        let metals: Vec<usize> = (0..n).filter(|&i| is_metal[i]).collect();
        let r = |i: usize| rcov(&elem[i]).unwrap();
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];

        // Covalent bonds between heavy atoms: separation within the sum of covalent radii plus 0.45.
        let r_max = heavy.iter().map(|&i| r(i)).fold(0.0f64, f64::max);
        let cells = CellIndex::new(heavy.iter().map(|&i| (i, xyz[i])).collect(), 2.0 * r_max + BOND_TOL);
        for &i in &heavy {
            for j in cells.within(xyz[i], 2.0 * r_max + BOND_TOL) {
                if j <= i {
                    continue;
                }
                if norm(sub(xyz[i], xyz[j])) <= r(i) + r(j) + BOND_TOL {
                    neighbors[i].push(j);
                    neighbors[j].push(i);
                }
            }
        }

        // Polar H: ignored near a metal, otherwise bound to the N/O/S whose distance is closest to ideal.
        let hs: Vec<usize> = (0..n).filter(|&i| is_h[i]).collect();
        let mut ignored: Vec<usize> = Vec::new();
        for &h in &hs {
            if metals.iter().any(|&m| norm(sub(xyz[h], xyz[m])) < METAL_H_CUTOFF) {
                ignored.push(h);
            }
        }
        let polar: Vec<usize> = heavy.iter().copied().filter(|&i| xh_ideal(&elem[i]).is_some()).collect();
        let pcells = CellIndex::new(polar.iter().map(|&i| (i, xyz[i])).collect(), 1.54);
        for &h in &hs {
            if ignored.contains(&h) {
                continue;
            }
            let mut cand = pcells.within(xyz[h], 1.54);
            cand.sort_unstable();
            let mut best: Option<usize> = None;
            let mut best_dev = XH_TOL;
            for p in cand {
                let dev = (norm(sub(xyz[h], xyz[p])) - xh_ideal(&elem[p]).unwrap()).abs();
                if dev <= best_dev {
                    best = Some(p);
                    best_dev = dev;
                }
            }
            let p = best.ok_or_else(|| {
                format!("polar H {} {} has no N/O/S at a bonding distance", raw[h].name, raw[h].resname)
            })?;
            neighbors[h].push(p);
            neighbors[p].push(h);
        }
        for row in &mut neighbors {
            row.sort_unstable();
        }
        let n_h: Vec<usize> = (0..n).map(|i| neighbors[i].iter().filter(|&&j| is_h[j]).count()).collect();
        let n_heavy: Vec<usize> = (0..n).map(|i| neighbors[i].iter().filter(|&&j| !is_h[j]).count()).collect();

        let ester_oxygen = |i: usize| -> bool {
            if n_heavy[i] != 2 {
                return false;
            }
            for &c in &neighbors[i] {
                if elem[c] != "C" {
                    continue;
                }
                for &o in &neighbors[c] {
                    if o != i && elem[o] == "O" && n_heavy[o] == 1 && n_h[o] == 0 {
                        return true;
                    }
                }
            }
            false
        };
        let mut ptype = vec![-1i8; n];
        for i in 0..n {
            let e = elem[i].as_str();
            ptype[i] = if is_metal[i] {
                METAL
            } else if is_h[i] {
                continue;
            } else if e == "O" {
                if n_h[i] > 0 {
                    DONACC
                } else if (n_heavy[i] == 1 || n_heavy[i] == 2) && !ester_oxygen(i) {
                    ACCEPTOR
                } else {
                    NONPOLAR
                }
            } else if e == "N" {
                if n_h[i] > 0 {
                    if neighbors[i].len() != 4 && raw[i].accepts_with_hydrogen { DONACC } else { DONOR }
                } else if n_heavy[i] == 1 || n_heavy[i] == 2 {
                    ACCEPTOR
                } else {
                    NONPOLAR
                }
            } else {
                NONPOLAR
            };
        }

        let name: Vec<String> = raw.iter().map(|a| a.name.clone()).collect();
        let resname: Vec<String> = raw.iter().map(|a| a.resname.clone()).collect();
        let resid: Vec<(char, String, char)> = raw.iter().map(|a| a.resid.clone()).collect();

        // Charges (DESIGN section 5): ammonium, carboxylate, fully protonated Arg, doubly protonated His.
        let mut charge = vec![0i8; n];
        for i in 0..n {
            if elem[i] == "N" && n_h[i] > 0 && neighbors[i].len() == 4 {
                charge[i] = 1;
            }
        }
        for c in 0..n {
            if elem[c] != "C" {
                continue;
            }
            let term_o: Vec<usize> = neighbors[c]
                .iter()
                .copied()
                .filter(|&o| elem[o] == "O" && n_heavy[o] == 1)
                .collect();
            if term_o.len() == 2 && term_o.iter().all(|&o| n_h[o] == 0) {
                for &o in &term_o {
                    charge[o] = -1;
                }
            }
        }
        let mut residues: Vec<((char, String, char), String, Vec<(String, usize)>)> = Vec::new();
        for i in 0..n {
            match residues.iter_mut().find(|(k, rn, _)| *k == resid[i] && *rn == resname[i]) {
                Some((_, _, atoms)) => {
                    // Later duplicates overwrite earlier ones, as the reference's dict does.
                    if let Some(slot) = atoms.iter_mut().find(|(a, _)| *a == name[i]) {
                        slot.1 = i;
                    } else {
                        atoms.push((name[i].clone(), i));
                    }
                }
                None => residues.push((resid[i].clone(), resname[i].clone(), vec![(name[i].clone(), i)])),
            }
        }
        let find = |atoms: &[(String, usize)], key: &str| atoms.iter().find(|(a, _)| a == key).map(|&(_, i)| i);
        for (_, rn, atoms) in &residues {
            if rn == "ARG" {
                if let (Some(ne), Some(nh1), Some(nh2)) = (find(atoms, "NE"), find(atoms, "NH1"), find(atoms, "NH2")) {
                    if n_h[ne] + n_h[nh1] + n_h[nh2] >= 5 {
                        charge[ne] = 1;
                        charge[nh1] = 1;
                        charge[nh2] = 1;
                    }
                }
            } else if rn == "HIS" {
                if let (Some(nd1), Some(ne2)) = (find(atoms, "ND1"), find(atoms, "NE2")) {
                    if n_h[nd1] > 0 && n_h[ne2] > 0 {
                        charge[nd1] = 1;
                        charge[ne2] = 1;
                    }
                }
            }
        }

        let donor_h: Vec<[usize; 2]> = hs
            .iter()
            .copied()
            .filter(|h| !ignored.contains(h))
            .filter_map(|h| {
                let parent = *neighbors[h].first()?;
                matches!(elem[parent].as_str(), "N" | "O").then_some([h, parent])
            })
            .collect();

        // His CE1 / CD2 CH donors: ring neighbours include an acceptor N; H sits 1.08 A out along the
        // bisector, in the ring plane.
        let mut cho_h_xyz = Vec::new();
        let mut cho_c = Vec::new();
        for c in 0..n {
            if resname[c] != "HIS" || !(name[c] == "CE1" || name[c] == "CD2") {
                continue;
            }
            let ring: Vec<usize> = neighbors[c]
                .iter()
                .copied()
                .filter(|&j| elem[j] == "C" || elem[j] == "N")
                .collect();
            if ring.len() != 2 || !ring.iter().any(|&j| elem[j] == "N" && ptype[j] == ACCEPTOR) {
                continue;
            }
            let mut u = [0.0; 3];
            for &j in &ring {
                u = add(u, direction(sub(xyz[c], xyz[j])));
            }
            let length = norm(u);
            let offset = if length < 1e-12 { scale(unit(u), CH_LENGTH) } else { scale(u, CH_LENGTH).map(|x| x / length) };
            cho_h_xyz.push(add(xyz[c], offset));
            cho_c.push(c);
        }

        Ok(Receptor {
            name,
            resname,
            resid,
            elem,
            xyz,
            metals,
            neighbors,
            n_h,
            ptype,
            charge,
            donor_h,
            cho_h_xyz,
            cho_c,
            ignored_h: ignored,
            stats,
        })
    }

    /// PDBQT-style rendering of the reduced receptor, for the parity harness (the reference reads PDBQT).
    pub fn to_pdbqt_like(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for i in 0..self.xyz.len() {
            let (c, num, icode) = &self.resid[i];
            let ad = if self.elem[i] == "H" { "HD".to_string() } else { self.elem[i].clone() };
            let aname = format!("{:<4}", self.name[i].chars().take(4).collect::<String>());
            writeln!(
                out,
                "ATOM  {:>5} {} {:>3} {}{:>4}{}   {:8.3}{:8.3}{:8.3}  1.00  0.00    {:6.3} {:<2}",
                (i + 1) % 100000,
                aname,
                self.resname[i],
                c,
                num,
                icode,
                self.xyz[i][0],
                self.xyz[i][1],
                self.xyz[i][2],
                0.0,
                ad
            )
            .unwrap();
        }
        out
    }

    // ---------------- metal coordination (`kitedock.metal`) ----------------

    fn coordinating(&self, m: usize) -> Vec<usize> {
        (0..self.xyz.len())
            .filter(|&i| {
                i != m
                    && norm(sub(self.xyz[i], self.xyz[m])) <= COORD_CUTOFF
                    && matches!(self.elem[i].as_str(), "N" | "O" | "S")
            })
            .collect()
    }

    /// `metal.analyze`: `(is_eq14, free vertex points)`.
    pub fn analyze_metal(&self, m: usize) -> (bool, Vec<V3>) {
        if EQ14.contains(&self.elem[m].as_str()) {
            return (true, Vec::new());
        }
        let coord = self.coordinating(m);
        let k = coord.len();
        if k < 2 {
            return (true, Vec::new());
        }
        let dirs: Vec<V3> = coord.iter().map(|&i| direction(sub(self.xyz[i], self.xyz[m]))).collect();
        let tetra: Vec<V3> = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
            .iter()
            .map(|v| scale(*v, 1.0 / 3f64.sqrt()))
            .collect();
        let octa: Vec<V3> = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let mut fits: Vec<(f64, [[f64; 3]; 3], Vec<usize>, &Vec<V3>)> = Vec::new();
        if k <= 4 {
            fits.push(fit_polyhedron(&dirs, &tetra));
        }
        if k <= 6 {
            fits.push(fit_polyhedron(&dirs, &octa));
        }
        if fits.is_empty() {
            return (false, Vec::new());
        }
        let mut best = 0;
        for (idx, f) in fits.iter().enumerate() {
            if f.0 < fits[best].0 {
                best = idx;
            }
        }
        let (_, rot, used, verts) = &fits[best];
        let points = (0..verts.len())
            .filter(|j| !used.contains(j))
            .map(|j| {
                let v = verts[j];
                let rv = rot.map(|row| dot3_gemv(row, v));
                add(self.xyz[m], scale(rv, POINT_DIST))
            })
            .collect();
        (false, points)
    }

    /// Metals scored with equation 14.
    pub fn eq14_metals(&self) -> Vec<usize> {
        self.metals.iter().copied().filter(|&m| self.analyze_metal(m).0).collect()
    }

    /// Free polyhedron vertices of the other metals, as (metal, point).
    pub fn coord_points(&self) -> Vec<(usize, V3)> {
        let mut out = Vec::new();
        for &m in &self.metals {
            let (eq14, pts) = self.analyze_metal(m);
            if !eq14 {
                out.extend(pts.into_iter().map(|p| (m, p)));
            }
        }
        out
    }
}

fn direction(v: V3) -> V3 {
    let length = norm(v);
    if length < 1e-12 { [1.0, 0.0, 0.0] } else { v.map(|x| x / length) }
}

fn ortho_unit(v: V3) -> V3 {
    for axis in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        if dot(v, axis).abs() < 0.9 {
            return unit(sub(axis, scale(v, dot(axis, v))));
        }
    }
    [0.0, 1.0, 0.0]
}

fn complete_so3_frame(u0: V3, u1: V3, s0: f64, s1: f64) -> [V3; 3] {
    if s0 <= 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let e0 = unit(u0);
    let e1 = if s1 > 1e-12 {
        let proj = sub(u1, scale(e0, dot(u1, e0)));
        if norm(proj) > 1e-12 {
            unit(proj)
        } else {
            ortho_unit(e0)
        }
    } else {
        ortho_unit(e0)
    };
    let e2 = cross(e0, e1);
    [e0, e1, e2]
}

/// Rotation-only least squares of polyhedron vertices onto coordination directions, over every injective
/// assignment of directions to vertices in lexicographic order; the first strictly better fit wins.
fn fit_polyhedron<'a>(
    dirs: &[V3],
    verts: &'a Vec<V3>,
) -> (f64, [[f64; 3]; 3], Vec<usize>, &'a Vec<V3>) {
    let mut best: (f64, [[f64; 3]; 3], Vec<usize>) = (f64::INFINITY, [[0.0; 3]; 3], Vec::new());
    let mut perm: Vec<usize> = Vec::new();
    let mut used = vec![false; verts.len()];
    permutations(verts.len(), dirs.len(), &mut perm, &mut used, &mut |p: &[usize]| {
        // H = sum_i v_i (x) dirs_i ; R = V diag(1,1,det) U^T for the SVD H = U S V^T of numpy's convention.
        let mut h = [[0.0f64; 3]; 3];
        for (i, &pi) in p.iter().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    h[a][b] = verts[pi][a].mul_add(dirs[i][b], h[a][b]);
                }
            }
        }
        let rr = lapack_rotation(&h).map(|(r, _)| r).unwrap_or_else(|| {
            let (u, s, v) = svd3(&h);
            let uu = complete_so3_frame(u[0], u[1], s[0], s[1]);
            let vv = complete_so3_frame(v[0], v[1], 1.0, 1.0);
            [0, 1, 2].map(|a| [0, 1, 2].map(|b| (0..3).map(|i| vv[i][a] * uu[i][b]).sum()))
        });
        let mut sum = 0.0;
        for (i, &pi) in p.iter().enumerate() {
            let v = verts[pi];
            let rv = rr.map(|row| dot3_gemm(v, row));
            let d = sub(rv, dirs[i]);
            sum += dot(d, d);
        }
        let rmsd = (sum / p.len() as f64).sqrt();
        if rmsd < best.0 - 1e-12 {
            best = (rmsd, rr, p.to_vec());
        }
    });
    (best.0, best.1, best.2.into_iter().collect::<Vec<_>>(), verts)
}


/// `itertools.permutations(range(n), k)` order.
fn permutations(n: usize, k: usize, cur: &mut Vec<usize>, used: &mut Vec<bool>, f: &mut dyn FnMut(&[usize])) {
    if cur.len() == k {
        f(cur);
        return;
    }
    for i in 0..n {
        if used[i] {
            continue;
        }
        used[i] = true;
        cur.push(i);
        permutations(n, k, cur, used, f);
        cur.pop();
        used[i] = false;
    }
}

/// Uniform cell index for fixed-radius neighbour queries.
pub struct CellIndex {
    cell: f64,
    origin: V3,
    dims: [usize; 3],
    cells: Vec<Vec<(usize, V3)>>,
}

impl CellIndex {
    pub fn new(points: Vec<(usize, V3)>, cell: f64) -> Self {
        let cell = cell.max(0.5);
        if points.is_empty() {
            return Self { cell, origin: [0.0; 3], dims: [1, 1, 1], cells: vec![Vec::new()] };
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (_, p) in &points {
            for d in 0..3 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        let dims = [
            ((hi[0] - lo[0]) / cell).floor() as usize + 1,
            ((hi[1] - lo[1]) / cell).floor() as usize + 1,
            ((hi[2] - lo[2]) / cell).floor() as usize + 1,
        ];
        let mut cells = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        let idx = |p: V3| -> usize {
            let a = ((p[0] - lo[0]) / cell).floor() as usize;
            let b = ((p[1] - lo[1]) / cell).floor() as usize;
            let c = ((p[2] - lo[2]) / cell).floor() as usize;
            (a * dims[1] + b) * dims[2] + c
        };
        for (i, p) in points {
            cells[idx(p)].push((i, p));
        }
        Self { cell, origin: lo, dims, cells }
    }

    /// Indices of the points within `radius` of `p` (distance <= radius), in cell order.
    pub fn within(&self, p: V3, radius: f64) -> Vec<usize> {
        let span = (radius / self.cell).ceil() as isize;
        let base = [
            ((p[0] - self.origin[0]) / self.cell).floor() as isize,
            ((p[1] - self.origin[1]) / self.cell).floor() as isize,
            ((p[2] - self.origin[2]) / self.cell).floor() as isize,
        ];
        let mut out = Vec::new();
        for a in (base[0] - span).max(0)..=(base[0] + span).min(self.dims[0] as isize - 1) {
            for b in (base[1] - span).max(0)..=(base[1] + span).min(self.dims[1] as isize - 1) {
                for c in (base[2] - span).max(0)..=(base[2] + span).min(self.dims[2] as isize - 1) {
                    let cell = &self.cells[((a as usize) * self.dims[1] + b as usize) * self.dims[2] + c as usize];
                    for &(i, q) in cell {
                        if norm(sub(p, q)) <= radius {
                            out.push(i);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pdb_line(serial: usize, name: &str, res: &str, resid: usize, xyz: V3, el: &str) -> String {
        format!(
            "ATOM  {serial:>5} {name:<4} {res:>3} A{resid:>4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {el:>2}",
            xyz[0], xyz[1], xyz[2]
        )
    }

    /// A glycine-like fragment: backbone N-H, CA, C=O with an apolar H on CA that must be dropped.
    fn fragment() -> String {
        [
            pdb_line(1, "N", "GLY", 1, [0.0, 0.0, 0.0], "N"),
            pdb_line(2, "H", "GLY", 1, [-0.9, 0.4, 0.0], "H"),
            pdb_line(3, "CA", "GLY", 1, [1.46, 0.0, 0.0], "C"),
            pdb_line(4, "HA2", "GLY", 1, [1.8, 1.0, 0.0], "H"),
            pdb_line(5, "C", "GLY", 1, [2.0, -1.4, 0.0], "C"),
            pdb_line(6, "O", "GLY", 1, [1.3, -2.4, 0.0], "O"),
            pdb_line(7, "O", "HOH", 2, [8.0, 8.0, 8.0], "O"),
        ]
        .join("\n")
    }

    #[test]
    fn raw_pdb_reduction_drops_apolar_hydrogens_and_waters() {
        let r = Receptor::from_pdb(&fragment(), false).unwrap();
        assert_eq!(r.stats.atoms_in_file, 7);
        assert_eq!(r.stats.waters_dropped, 1);
        assert_eq!(r.stats.apolar_h_dropped, 1);
        assert_eq!(r.xyz.len(), 5);
        assert_eq!(r.elem, vec!["N", "H", "C", "C", "O"]);
        // backbone N bears one H and is a donor; the carbonyl O has one heavy neighbour: acceptor.
        assert_eq!(r.ptype, vec![DONOR, -1, NONPOLAR, NONPOLAR, ACCEPTOR]);
        assert_eq!(r.donor_h, vec![[1, 0]]);
        let kept_water = Receptor::from_pdb(&fragment(), true).unwrap();
        assert_eq!(kept_water.xyz.len(), 6);
        // A bare water oxygen has no neighbours and types as apolar, which is why it is dropped.
        assert_eq!(kept_water.ptype[5], NONPOLAR);
    }

    #[test]
    fn archived_hydrogens_and_acceptor_nitrogen_are_used_as_written() {
        let pdbqt = [
            (pdb_line(1, "N", "GLY", 1, [0.0, 0.0, 0.0], "N"), "NA"),
            (pdb_line(2, "H", "GLY", 1, [0.0, 1.01, 0.0], "H"), "HD"),
            (pdb_line(3, "CA", "GLY", 1, [1.46, 0.0, 0.0], "C"), "C"),
            (pdb_line(4, "O", "HOH", 2, [8.0, 8.0, 8.0], "O"), "OA"),
            (pdb_line(5, "H", "HOH", 2, [8.0, 8.0, 8.96], "H"), "HD"),
        ].iter().map(|(line, ad)| format!("{}{ad:<2}", &line[..77])).collect::<Vec<_>>().join("\n");
        let r = Receptor::from_pdbqt(&pdbqt).unwrap();
        assert_eq!(r.stats.atoms_kept, 5);
        assert_eq!(r.xyz[4], [8.0, 8.0, 8.96]);
        assert_eq!(r.ptype, [DONACC, -1, NONPOLAR, DONACC, -1]);
        assert_eq!(r.donor_h, [[1, 0], [4, 3]]);
    }

    #[test]
    fn ammonium_and_carboxylate_get_their_charges() {
        let mut lines = vec![
            pdb_line(1, "NZ", "LYS", 1, [0.0, 0.0, 0.0], "N"),
            pdb_line(2, "CE", "LYS", 1, [1.48, 0.0, 0.0], "C"),
            pdb_line(3, "HZ1", "LYS", 1, [-0.3, 0.95, 0.0], "H"),
            pdb_line(4, "HZ2", "LYS", 1, [-0.3, -0.5, 0.82], "H"),
            pdb_line(5, "HZ3", "LYS", 1, [-0.3, -0.5, -0.82], "H"),
        ];
        // The fourth neighbour of NZ is a carbon, so NZ has four neighbours: three H and CE.
        lines.extend([
            pdb_line(6, "CG", "ASP", 2, [10.0, 0.0, 0.0], "C"),
            pdb_line(7, "OD1", "ASP", 2, [10.6, 1.0, 0.0], "O"),
            pdb_line(8, "OD2", "ASP", 2, [10.6, -1.0, 0.0], "O"),
        ]);
        let r = Receptor::from_pdb(&lines.join("\n"), false).unwrap();
        assert_eq!(r.charge[0], 1, "ammonium N");
        assert_eq!(r.charge[6], -1);
        assert_eq!(r.charge[7], -1);
    }

    #[test]
    fn cell_index_agrees_with_brute_force() {
        let pts: Vec<(usize, V3)> = (0..200)
            .map(|i| (i, [(i as f64 * 0.37) % 9.0, (i as f64 * 0.91) % 7.0, (i as f64 * 1.3) % 5.0]))
            .collect();
        let idx = CellIndex::new(pts.clone(), 2.0);
        let q = [4.0, 3.0, 2.0];
        let mut got = idx.within(q, 2.5);
        got.sort_unstable();
        let mut want: Vec<usize> = pts.iter().filter(|(_, p)| norm(sub(*p, q)) <= 2.5).map(|(i, _)| *i).collect();
        want.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn permutations_follow_itertools_order() {
        let mut seen = Vec::new();
        let (mut cur, mut used) = (Vec::new(), vec![false; 3]);
        permutations(3, 2, &mut cur, &mut used, &mut |p: &[usize]| seen.push(p.to_vec()));
        assert_eq!(seen, vec![vec![0, 1], vec![0, 2], vec![1, 0], vec![1, 2], vec![2, 0], vec![2, 1]]);
    }

    #[test]
    fn zinc_with_four_ligands_fits_a_tetrahedron_with_no_free_vertex() {
        let mut lines = vec![pdb_line(1, "ZN", "ZN", 1, [0.0, 0.0, 0.0], "Zn")];
        let d = 2.1 / 3f64.sqrt();
        for (i, v) in [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]].iter().enumerate() {
            lines.push(pdb_line(2 + i, "SG", "CYS", 2 + i, [v[0] * d, v[1] * d, v[2] * d], "S"));
        }
        let r = Receptor::from_pdb(&lines.join("\n"), false).unwrap();
        assert_eq!(r.metals, vec![0]);
        assert_eq!(r.ptype[0], METAL);
        let (eq14, pts) = r.analyze_metal(0);
        assert!(!eq14);
        assert!(pts.is_empty(), "four ligands fill the tetrahedron");
        // Three ligands leave one vertex, 2.2 A from the metal.
        let r3 = Receptor::from_pdb(&lines[..4].join("\n"), false).unwrap();
        let (_, pts) = r3.analyze_metal(0);
        assert_eq!(pts.len(), 1);
        assert!((norm(sub(pts[0], r3.xyz[0])) - 2.2).abs() < 1e-9);
    }

    #[test]
    fn calcium_is_always_scored_with_equation_14() {
        let r = Receptor::from_pdb(&pdb_line(1, "CA", "CA", 1, [0.0; 3], "CA"), false).unwrap();
        assert_eq!(r.elem[0], "Ca");
        assert_eq!(r.eq14_metals(), vec![0]);
        assert!(r.coord_points().is_empty());
    }

    #[test]
    fn antipodal_two_ligand_octahedron_keeps_four_unit_distance_free_vertices() {
        // Two antipodal ligands (180 degrees apart) win the octahedral fit on vertices [1,0,0] and [-1,0,0],
        // where H = sum v_i (x) dirs_i has rank 1 (s[1] == s[2] == 0). All four remaining octahedral vertices
        // must still sit 2.2 A from the metal in mutually orthogonal directions, never collapsed onto the metal.
        let lines = [
            pdb_line(1, "NA", "NA", 1, [10.0, -5.0, 3.0], "Na"),
            pdb_line(2, "O", "GLY", 2, [12.3, -5.0, 3.0], "O"),
            pdb_line(3, "O", "GLY", 3, [7.7, -5.0, 3.0], "O"),
        ];
        let r = Receptor::from_pdb(&lines.join("\n"), false).unwrap();
        let (eq14, pts) = r.analyze_metal(0);
        assert!(!eq14);
        assert_eq!(pts.len(), 4);
        for (i, &p) in pts.iter().enumerate() {
            let d = norm(sub(p, r.xyz[0]));
            assert!((d - POINT_DIST).abs() < 1e-9, "vertex {i} distance {d} != {POINT_DIST}");
            for &q in &pts[i + 1..] {
                assert!(norm(sub(p, q)) > 2.5, "free octahedral vertices must remain distinct");
            }
        }
    }
}
