//! Native Molecular I/O, Chemical Typing, Kinematic Torsion Tree, and Symmetry-Aware RMSD.
//!
//! Implements pure-Rust parsers for PDB, PDBQT, V2000/V3000 SDF, and docking box JSON files,
//! alongside Vinardo van der Waals parameterization, Wildman-Crippen atomic logP, Gasteiger
//! partial charges, topological torsion-tree construction, and exact graph-isomorphism
//! symmetry-corrected heavy-atom RMSD.

use apex_math::ReferenceMath;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

/// Vinardo (Quiroga & Villarreal, 2016) van der Waals radius in Angstroms by atomic number.
pub fn vinardo_vdw_radius(z: i32) -> f64 {
    match z {
        1 => 1.00,
        5 => 1.92,
        6 => 1.90,
        7 => 1.80,
        8 => 1.70,
        9 => 1.50,
        11 => 1.30,
        12 => 1.20,
        15 => 2.10,
        16 => 2.00,
        17 => 1.80,
        19 => 1.45,
        20 => 1.35,
        25 => 1.30,
        26 => 1.25,
        27 => 1.25,
        28 => 1.20,
        29 => 1.20,
        30 => 1.20,
        34 => 2.00,
        35 => 2.00,
        48 => 1.25,
        53 => 2.20,
        70 => 1.35,
        _ => 1.90,
    }
}

/// Standard Bondi / RDKit van der Waals radius in Angstroms by atomic number
/// used by official PoseBusters (`posebusters 0.6.5`) relative-vdW clash checks.
pub fn bondi_vdw_radius(z: i32) -> f64 {
    match z {
        1 => 1.20,
        5 => 1.92,
        6 => 1.70,
        7 => 1.60,
        8 => 1.55,
        9 => 1.50,
        11 => 2.27,
        12 => 2.20,
        13 => 1.84,
        14 => 2.10,
        15 => 1.95,
        16 => 1.80,
        17 => 1.80,
        19 => 2.75,
        20 => 2.40,
        25 => 2.05,
        26 => 2.05,
        27 => 2.00,
        28 => 2.00,
        29 => 2.00,
        30 => 2.10,
        33 => 1.85,
        34 => 1.90,
        35 => 1.90,
        48 => 1.58,
        53 => 2.10,
        70 => 2.22,
        _ => 1.70,
    }
}

/// Checks if an atomic number belongs to the bioinorganic metal set.
pub fn is_metal_atomic_number(z: i32) -> bool {
    matches!(z, 11 | 12 | 19 | 20 | 25 | 26 | 27 | 28 | 29 | 30 | 48 | 70)
}

/// Maps uppercase element symbol to atomic number Z.
pub fn element_to_z(sym: &str) -> Option<i32> {
    match sym.trim().to_uppercase().as_str() {
        "H" | "D" => Some(1),
        "B" => Some(5),
        "C" => Some(6),
        "N" => Some(7),
        "O" => Some(8),
        "F" => Some(9),
        "NA" => Some(11),
        "MG" => Some(12),
        "AL" => Some(13),
        "SI" => Some(14),
        "P" => Some(15),
        "S" => Some(16),
        "CL" => Some(17),
        "K" => Some(19),
        "CA" => Some(20),
        "MN" => Some(25),
        "FE" => Some(26),
        "CO" => Some(27),
        "NI" => Some(28),
        "CU" => Some(29),
        "ZN" => Some(30),
        "AS" => Some(33),
        "SE" => Some(34),
        "BR" => Some(35),
        "CD" => Some(48),
        "I" => Some(53),
        "YB" => Some(70),
        _ => None,
    }
}

/// Maps atomic number Z to canonical element symbol.
pub fn z_to_element(z: i32) -> &'static str {
    match z {
        1 => "H",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        11 => "Na",
        12 => "Mg",
        15 => "P",
        16 => "S",
        17 => "Cl",
        19 => "K",
        20 => "Ca",
        25 => "Mn",
        26 => "Fe",
        27 => "Co",
        28 => "Ni",
        29 => "Cu",
        30 => "Zn",
        34 => "Se",
        35 => "Br",
        48 => "Cd",
        53 => "I",
        70 => "Yb",
        _ => "C",
    }
}

/// Topological specification of a single rotatable dihedral bond.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotatableBondSpec {
    pub atom_u: usize,
    pub pivot_u: usize,
    pub pivot_v: usize,
    pub atom_v: usize,
    pub downstream_indices: Vec<usize>,
    pub is_sp2_rotor: bool,
}

/// Planar 5- or 6-membered aromatic ring specification (cyclic atom indices).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AromaticRing {
    pub atom_indices: Vec<usize>,
}

/// Minimum allowed Euclidean distance (`Å`) between non-local (`>= 5` covalent bonds apart)
/// scaffold-locked virtual hydrogens (`< 1.10 Å` corresponds to `< L_CH`, i.e., `< 0.46 * 2 * r_vdW(H)`,
/// where fixed-heavy-atom H-only UFF minimization cannot rotate the colliding C-H/N-H vectors away).
pub const MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM: f64 = 1.10;

/// Minimum topological covalent bond separation (`>= 5` bonds, i.e., `>= 1-6` interaction)
/// for the non-local scaffold-locked virtual hydrogen collision check.
pub const MIN_NONLOCAL_LOCKED_VIRTUAL_HH_TOPO_BONDS: i32 = 5;

/// Deterministic scaffold-locked virtual hydrogen site attached to a `degree >= 2` heavy atom.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScaffoldLockedVirtualHKind {
    /// `sp3` methine (`R3C-H`, `Z == 6`, `hyb == 3`, `deg == 3`, `fc == 0`): 1 tetrahedral H at `1.09 Å`.
    Sp3MethineCH { parent: usize, nbs: [usize; 3] },
    /// `sp3` methylene (`R2CH2`, `Z == 6`, `hyb == 3`, `deg == 2`, `fc == 0`): 2 tetrahedral Hs at `1.09 Å`.
    Sp3MethyleneCH2 { parent: usize, nbs: [usize; 2] },
    /// `sp2` methine (`R2C=H` or aromatic `cH`, `Z == 6`, `hyb == 2`, `deg == 2`, `fc == 0`): 1 planar H at `1.08 Å`.
    Sp2MethineCH { parent: usize, nbs: [usize; 2] },
    /// Divalent protonated nitrogen (`R2N-H`, `Z == 7`, `deg == 2`, `is_donor`, `fc == 0`): 1 planar H at `1.01 Å`.
    DivalentDonorNH { parent: usize, nbs: [usize; 2] },
}

impl ScaffoldLockedVirtualHKind {
    #[inline]
    pub const fn parent_atom(&self) -> usize {
        match *self {
            Self::Sp3MethineCH { parent, .. }
            | Self::Sp3MethyleneCH2 { parent, .. }
            | Self::Sp2MethineCH { parent, .. }
            | Self::DivalentDonorNH { parent, .. } => parent,
        }
    }
}

/// Evaluates the minimum Euclidean distance (`Å`) between non-local scaffold-locked virtual hydrogens
/// for the given heavy-atom coordinates (`coords`) and precomputed site/pair tables.
/// Returns `f64::NAN` fail-closed if `coords` has wrong length or contains any non-finite (`NaN`/`Inf`) value.
pub fn evaluate_nonlocal_scaffold_locked_virtual_hh_dist(
    expected_num_atoms: usize,
    sites: &[ScaffoldLockedVirtualHKind],
    site_pairs: &[[usize; 2]],
    coords: &[[f64; 3]],
) -> f64 {
    if expected_num_atoms == 0 || coords.len() != expected_num_atoms {
        return f64::NAN;
    }
    for p in coords {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return f64::NAN;
        }
    }
    if sites.len() < 2 || site_pairs.is_empty() {
        return 99.0;
    }

    #[inline]
    fn sub3_loc(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    #[inline]
    fn add3_loc(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }
    #[inline]
    fn scale3_loc(a: [f64; 3], s: f64) -> [f64; 3] {
        [a[0] * s, a[1] * s, a[2] * s]
    }
    #[inline]
    fn cross3_loc(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    #[inline]
    fn norm3_loc(a: [f64; 3]) -> f64 {
        (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
    }
    #[inline]
    fn normalize3_loc(a: [f64; 3]) -> ([f64; 3], f64) {
        let n = norm3_loc(a);
        if n < 1e-9 {
            ([0.0, 0.0, 0.0], 0.0)
        } else {
            ([a[0] / n, a[1] / n, a[2] / n], n)
        }
    }

    // Reconstruct up to 2 virtual H coordinates per site: (count: u8, h0: [f64; 3], h1: [f64; 3])
    let cos_half_tet = 1.0_f64 / 3.0_f64.sqrt();
    let sin_half_tet = (2.0_f64 / 3.0_f64).sqrt();
    let mut site_hs: Vec<(u8, [f64; 3], [f64; 3])> = Vec::with_capacity(sites.len());

    for site in sites {
        match *site {
            ScaffoldLockedVirtualHKind::Sp3MethineCH { parent, nbs } => {
                let pi = coords[parent];
                let (u1, _) = normalize3_loc(sub3_loc(coords[nbs[0]], pi));
                let (u2, _) = normalize3_loc(sub3_loc(coords[nbs[1]], pi));
                let (u3, _) = normalize3_loc(sub3_loc(coords[nbs[2]], pi));
                let s = add3_loc(add3_loc(u1, u2), u3);
                let (u_s, n_s) = normalize3_loc(s);
                if n_s > 1e-9 {
                    let h0 = add3_loc(pi, scale3_loc(u_s, -1.09));
                    site_hs.push((1, h0, [0.0; 3]));
                } else {
                    site_hs.push((0, [0.0; 3], [0.0; 3]));
                }
            }
            ScaffoldLockedVirtualHKind::Sp3MethyleneCH2 { parent, nbs } => {
                let pi = coords[parent];
                let (u1, _) = normalize3_loc(sub3_loc(coords[nbs[0]], pi));
                let (u2, _) = normalize3_loc(sub3_loc(coords[nbs[1]], pi));
                let (u_sum, n_sum) = normalize3_loc(add3_loc(u1, u2));
                let (nrm, n_nrm) = normalize3_loc(cross3_loc(u1, u2));
                if n_sum > 1e-9 && n_nrm > 1e-9 {
                    let bis = scale3_loc(u_sum, -1.0);
                    let d1 = add3_loc(scale3_loc(bis, cos_half_tet), scale3_loc(nrm, sin_half_tet));
                    let d2 = sub3_loc(scale3_loc(bis, cos_half_tet), scale3_loc(nrm, sin_half_tet));
                    let (u_d1, _) = normalize3_loc(d1);
                    let (u_d2, _) = normalize3_loc(d2);
                    let h0 = add3_loc(pi, scale3_loc(u_d1, 1.09));
                    let h1 = add3_loc(pi, scale3_loc(u_d2, 1.09));
                    site_hs.push((2, h0, h1));
                } else {
                    site_hs.push((0, [0.0; 3], [0.0; 3]));
                }
            }
            ScaffoldLockedVirtualHKind::Sp2MethineCH { parent, nbs } => {
                let pi = coords[parent];
                let (u1, _) = normalize3_loc(sub3_loc(coords[nbs[0]], pi));
                let (u2, _) = normalize3_loc(sub3_loc(coords[nbs[1]], pi));
                let (u_sum, n_sum) = normalize3_loc(add3_loc(u1, u2));
                if n_sum > 1e-9 {
                    let h0 = add3_loc(pi, scale3_loc(u_sum, -1.08));
                    site_hs.push((1, h0, [0.0; 3]));
                } else {
                    site_hs.push((0, [0.0; 3], [0.0; 3]));
                }
            }
            ScaffoldLockedVirtualHKind::DivalentDonorNH { parent, nbs } => {
                let pi = coords[parent];
                let (u1, _) = normalize3_loc(sub3_loc(coords[nbs[0]], pi));
                let (u2, _) = normalize3_loc(sub3_loc(coords[nbs[1]], pi));
                let (u_sum, n_sum) = normalize3_loc(add3_loc(u1, u2));
                if n_sum > 1e-9 {
                    let h0 = add3_loc(pi, scale3_loc(u_sum, -1.01));
                    site_hs.push((1, h0, [0.0; 3]));
                } else {
                    site_hs.push((0, [0.0; 3], [0.0; 3]));
                }
            }
        }
    }

    let mut min_d2 = 99.0_f64 * 99.0_f64;
    for &[sa, sb] in site_pairs {
        let (ca, ha0, ha1) = site_hs[sa];
        let (cb, hb0, hb1) = site_hs[sb];
        if ca == 0 || cb == 0 {
            continue;
        }
        let a_pts = [ha0, ha1];
        let b_pts = [hb0, hb1];
        for ia in 0..(ca as usize) {
            let pa = a_pts[ia];
            for ib in 0..(cb as usize) {
                let pb = b_pts[ib];
                let dx = pa[0] - pb[0];
                let dy = pa[1] - pb[1];
                let dz = pa[2] - pb[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
    }
    min_d2.sqrt()
}

/// Complete physicochemical and kinematic representation of a ligand or receptor pocket.
#[derive(Debug, Clone)]
pub struct MoleculeTopology {
    pub coords_ref: Vec<[f64; 3]>,
    pub atomic_numbers: Vec<i32>,
    pub vdw_radii: Vec<f64>,
    pub bondi_radii: Vec<f64>,
    pub is_donor: Vec<bool>,
    pub is_acceptor: Vec<bool>,
    pub is_hydrophobic: Vec<bool>,
    pub is_aromatic: Vec<bool>,
    pub is_metal: Vec<bool>,
    pub is_halogen: Vec<bool>,
    pub is_cationic: Vec<bool>,
    pub aromatic_rings: Vec<AromaticRing>,
    pub hybridization: Vec<u8>,
    pub formal_charges: Vec<i32>,
    pub atomic_logp: Vec<f64>,
    pub partial_charges: Vec<f64>,
    pub rotatable_bonds: Vec<RotatableBondSpec>,
    pub nonbonded_pairs: Vec<[usize; 2]>,
    pub bond_pairs: Vec<[usize; 2]>,
    pub bond_orders: Vec<u8>,
    pub chiral_quads: Vec<[usize; 4]>,
    pub topo_dist: Vec<Vec<i32>>,
    pub residue_ids: Vec<usize>,
    pub is_polar_sidechain: Vec<bool>,
    pub orig_atom_indices: Vec<usize>,
    pub orig_bond_pairs: Vec<[usize; 2]>,
    pub orig_bond_orders: Vec<u8>,
    pub orig_formal_charges: Vec<i32>,
    pub outer_coords_ref: Vec<[f64; 3]>,
    pub outer_bondi_radii: Vec<f64>,
    pub outer_is_metal: Vec<bool>,
}

impl MoleculeTopology {
    pub fn num_atoms(&self) -> usize {
        self.coords_ref.len()
    }

    pub fn num_torsions(&self) -> usize {
        self.rotatable_bonds.len()
    }

    pub fn has_catalytic_metal(&self) -> bool {
        self.is_metal
            .iter()
            .zip(self.atomic_numbers.iter())
            .any(|(&is_m, &z)| is_m && z != 11 && z != 19)
    }

    pub fn has_catalytic_metal_near(&self, pocket_center: &[f64; 3], max_dist: f64) -> bool {
        let max_d2 = max_dist * max_dist;
        for i in 0..self.num_atoms() {
            let z = self.atomic_numbers[i];
            if self.is_metal[i] && z != 11 && z != 19 {
                let dx = self.coords_ref[i][0] - pocket_center[0];
                let dy = self.coords_ref[i][1] - pocket_center[1];
                let dz = self.coords_ref[i][2] - pocket_center[2];
                if dx * dx + dy * dy + dz * dz <= max_d2 {
                    return true;
                }
            }
        }
        false
    }

    /// Returns all 1-5+ (`topo_dist >= 4`) atom pairs `[u, v]` connecting an `sp3`-bonded
    /// hydroxyl oxygen (`z == 8 && is_donor`) and a protonated `sp3` carbon (`z == 6 && hyb == 3`)
    /// along an entirely acyclic chain (no ring atoms along the shortest path).
    pub fn acyclic_oh_csp3_pairs(&self) -> Vec<[usize; 2]> {
        let n = self.num_atoms();
        if n == 0 || self.nonbonded_pairs.is_empty() || self.bond_pairs.is_empty() {
            return Vec::new();
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[a, b] in &self.bond_pairs {
            if a < n && b < n {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        let mut in_ring = vec![false; n];
        for &[a, b] in &self.bond_pairs {
            if a >= n || b >= n {
                continue;
            }
            let mut visited = vec![false; n];
            let mut queue = VecDeque::new();
            visited[a] = true;
            queue.push_back(a);
            let mut found = false;
            while let Some(curr) = queue.pop_front() {
                if curr == b {
                    found = true;
                    break;
                }
                for &nb in &adj[curr] {
                    if (curr == a && nb == b) || (curr == b && nb == a) {
                        continue;
                    }
                    if !visited[nb] {
                        visited[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
            if found {
                in_ring[a] = true;
                in_ring[b] = true;
            }
        }

        let is_sp3_oh = |idx: usize| -> bool {
            self.atomic_numbers.get(idx).copied().unwrap_or(0) == 8
                && self.is_donor.get(idx).copied().unwrap_or(false)
                && !in_ring[idx]
                && !adj[idx].is_empty()
                && adj[idx].iter().all(|&nb| {
                    !(self.atomic_numbers.get(nb).copied().unwrap_or(0) == 6
                        && self.hybridization.get(nb).copied().unwrap_or(3) == 2)
                })
        };
        let is_csp3_h = |idx: usize| -> bool {
            self.atomic_numbers.get(idx).copied().unwrap_or(0) == 6
                && self.hybridization.get(idx).copied().unwrap_or(3) == 3
                && !in_ring[idx]
                && adj[idx].len() < 4
        };

        let mut out = Vec::new();
        for &[u, v] in &self.nonbonded_pairs {
            if u >= n || v >= n || self.topo_dist[u][v] < 4 {
                continue;
            }
            if (is_sp3_oh(u) && is_csp3_h(v)) || (is_sp3_oh(v) && is_csp3_h(u)) {
                out.push([u, v]);
            }
        }
        out
    }

    /// Returns all `1-5` (`topo_dist == 4`) atom pairs `([a, e], d_dg_lower)` along paths `a - b - c - d - e`
    /// where one of `(b, c)` or `(c, d)` is a rotatable single bond and the other is a fixed `sp2-sp2`
    /// bond (`hybridization == 2`, e.g. secondary amide `C(=O)-NH` or aromatic/conjugated bond) in a
    /// planar `trans` geometry (`d_ref(1..4) >= 3.35 A`). Reproduces RDKit's `set15bounds=True`
    /// distance-geometry lower bound used by official PoseBusters (`internal_steric_clash`, threshold `0.70 * d_dg_lower`).
    pub fn constrained_15_dg_pairs(&self) -> Vec<([usize; 2], f64)> {
        let n = self.num_atoms();
        if n < 5 || self.rotatable_bonds.is_empty() || self.bond_pairs.is_empty() {
            return Vec::new();
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[u, v] in &self.bond_pairs {
            if u < n && v < n {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        let is_rot = |u: usize, v: usize| -> bool {
            self.rotatable_bonds
                .iter()
                .any(|rb| (rb.pivot_u == u && rb.pivot_v == v) || (rb.pivot_u == v && rb.pivot_v == u))
        };
        let dist3 = |p: &[f64; 3], q: &[f64; 3]| -> f64 {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            let dz = p[2] - q[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let calc15_tt = |a: usize, b: usize, c: usize, d: usize, e: usize| -> f64 {
            let ra = self.coords_ref[a];
            let rb = self.coords_ref[b];
            let rc = self.coords_ref[c];
            let rd = self.coords_ref[d];
            let re = self.coords_ref[e];
            let v_ba = [ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]];
            let v_bc = [rc[0] - rb[0], rc[1] - rb[1], rc[2] - rb[2]];
            let v_cb = [-v_bc[0], -v_bc[1], -v_bc[2]];
            let v_cd = [rd[0] - rc[0], rd[1] - rc[1], rd[2] - rc[2]];
            let v_dc = [-v_cd[0], -v_cd[1], -v_cd[2]];
            let v_de = [re[0] - rd[0], re[1] - rd[1], re[2] - rd[2]];
            let d1 = (v_ba[0] * v_ba[0] + v_ba[1] * v_ba[1] + v_ba[2] * v_ba[2]).sqrt();
            let d2 = (v_bc[0] * v_bc[0] + v_bc[1] * v_bc[1] + v_bc[2] * v_bc[2]).sqrt();
            let d3 = (v_cd[0] * v_cd[0] + v_cd[1] * v_cd[1] + v_cd[2] * v_cd[2]).sqrt();
            let d4 = (v_de[0] * v_de[0] + v_de[1] * v_de[1] + v_de[2] * v_de[2]).sqrt();
            if d1 < 1e-6 || d2 < 1e-6 || d3 < 1e-6 || d4 < 1e-6 {
                return 4.20;
            }
            let cos_12 = ((v_ba[0] * v_bc[0] + v_ba[1] * v_bc[1] + v_ba[2] * v_bc[2]) / (d1 * d2))
                .clamp(-1.0, 1.0);
            let sin_12 = (1.0 - cos_12 * cos_12).max(0.0).sqrt();
            let cos_23 = ((v_cb[0] * v_cd[0] + v_cb[1] * v_cd[1] + v_cb[2] * v_cd[2]) / (d2 * d3))
                .clamp(-1.0, 1.0);
            let sin_23 = (1.0 - cos_23 * cos_23).max(0.0).sqrt();
            let cos_34 = ((v_dc[0] * v_de[0] + v_dc[1] * v_de[1] + v_dc[2] * v_de[2]) / (d3 * d4))
                .clamp(-1.0, 1.0);
            let sin_34 = (1.0 - cos_34 * cos_34).max(0.0).sqrt();
            let x1 = d1 * cos_12 + d2 - d3 * cos_23;
            let y1 = d1 * sin_12 - d3 * sin_23;
            let d14 = (x1 * x1 + y1 * y1).sqrt();
            if d14 < 1e-6 {
                return 4.20;
            }
            let cos_beta = ((d3 - d2 * cos_23 - d1 * (cos_12 * cos_23 - sin_12 * sin_23)) / d14)
                .clamp(-1.0, 1.0);
            let sin_beta = (1.0 - cos_beta * cos_beta).max(0.0).sqrt();
            let x2 = d14 - d4 * (cos_beta * cos_34 - sin_beta * sin_34);
            let y2 = d4 * (cos_beta * sin_34 + sin_beta * cos_34);
            (x2 * x2 + y2 * y2).sqrt().max(4.18)
        };

        let is_ester_co = |u: usize, v: usize| -> bool {
            let check = |o_idx: usize, c_idx: usize| -> bool {
                self.atomic_numbers.get(o_idx).copied().unwrap_or(0) == 8
                    && adj[o_idx].len() == 2
                    && !self.is_donor.get(o_idx).copied().unwrap_or(false)
                    && self.atomic_numbers.get(c_idx).copied().unwrap_or(0) == 6
                    && self.hybridization.get(c_idx).copied().unwrap_or(3) == 2
                    && adj[c_idx].iter().any(|&nb| {
                        nb != o_idx
                            && self.atomic_numbers.get(nb).copied().unwrap_or(0) == 8
                            && adj[nb].len() == 1
                    })
            };
            check(u, v) || check(v, u)
        };

        let is_amide_cn = |u: usize, v: usize| -> bool {
            let check = |n_idx: usize, c_idx: usize| -> bool {
                self.atomic_numbers.get(n_idx).copied().unwrap_or(0) == 7
                    && adj[n_idx].len() == 2
                    && self.atomic_numbers.get(c_idx).copied().unwrap_or(0) == 6
                    && self.hybridization.get(c_idx).copied().unwrap_or(3) == 2
                    && adj[c_idx].iter().any(|&nb| {
                        nb != n_idx
                            && self.atomic_numbers.get(nb).copied().unwrap_or(0) == 8
                            && adj[nb].len() == 1
                    })
            };
            check(u, v) || check(v, u)
        };

        let mut out = Vec::new();
        // 1-4 planar Z-ester / trans-amide lower bounds (RDKit set14Bounds for R-O-C(=O)-R' and R-NH-C(=O)-R')
        for a in 0..n {
            for d in (a + 1)..n {
                if self.topo_dist[a][d] != 3 {
                    continue;
                }
                let d_ref_ad = dist3(&self.coords_ref[a], &self.coords_ref[d]);
                if d_ref_ad < 3.35 {
                    continue;
                }
                let mut is_planar_14 = false;
                for &b in &adj[a] {
                    if self.topo_dist[b][d] != 2 {
                        continue;
                    }
                    for &c in &adj[b] {
                        if c != a && adj[c].contains(&d) && (is_ester_co(b, c) || is_amide_cn(b, c)) {
                            is_planar_14 = true;
                            break;
                        }
                    }
                    if is_planar_14 {
                        break;
                    }
                }
                if is_planar_14 {
                    out.push(([a, d], d_ref_ad.min(3.68)));
                }
            }
        }

        for a in 0..n {
            for e in (a + 1)..n {
                if self.topo_dist[a][e] != 4 {
                    continue;
                }
                let mut best_bound = 0.0_f64;
                for &b in &adj[a] {
                    if self.topo_dist[b][e] != 3 {
                        continue;
                    }
                    for &c in &adj[b] {
                        if c == a || self.topo_dist[c][e] != 2 {
                            continue;
                        }
                        for &d in &adj[c] {
                            if d == b || !adj[d].contains(&e) {
                                continue;
                            }
                            let planar_bc = is_ester_co(b, c) || is_amide_cn(b, c);
                            let planar_cd = is_ester_co(c, d) || is_amide_cn(c, d);
                            let rot_bc = is_rot(b, c) && !planar_bc;
                            let rot_cd = is_rot(c, d) && !planar_cd;
                            if rot_bc == rot_cd {
                                continue;
                            }
                            let hyb_b = if planar_bc {
                                2
                            } else {
                                self.hybridization.get(b).copied().unwrap_or(3)
                            };
                            let hyb_c = self.hybridization.get(c).copied().unwrap_or(3);
                            let hyb_d = if planar_cd {
                                2
                            } else {
                                self.hybridization.get(d).copied().unwrap_or(3)
                            };
                            let fixed_trans_sp2 = if !rot_bc {
                                hyb_b == 2
                                    && hyb_c == 2
                                    && dist3(&self.coords_ref[a], &self.coords_ref[d]) >= 3.35
                            } else {
                                hyb_c == 2
                                    && hyb_d == 2
                                    && dist3(&self.coords_ref[b], &self.coords_ref[e]) >= 3.35
                            };
                            if !fixed_trans_sp2 {
                                continue;
                            }
                            let est = calc15_tt(a, b, c, d, e);
                            if dist3(&self.coords_ref[a], &self.coords_ref[e]) >= 0.85 * est
                                && est > best_bound
                            {
                                best_bound = est;
                            }
                        }
                    }
                }
                if best_bound > 0.0 {
                    out.push(([a, e], best_bound));
                }
            }
        }
        out
    }

    /// Computes the minimum relative intramolecular Bondi vdW distance across all 1-5+ (`topo_dist >= 4`)
    /// heavy-atom pairs and constrained `1-5` distance-geometry pairs for the given coordinate slice.
    pub fn min_rel_intra_vdw(&self, coords: &[[f64; 3]]) -> f64 {
        let n = self.num_atoms().min(coords.len());
        let mut min_rel = 9.99_f64;
        for u in 0..n {
            let ru = self.bondi_radii.get(u).copied().unwrap_or(1.70);
            for v in (u + 1)..n {
                if self.topo_dist[u][v] >= 4 {
                    let rv = self.bondi_radii.get(v).copied().unwrap_or(1.70);
                    let dx = coords[u][0] - coords[v][0];
                    let dy = coords[u][1] - coords[v][1];
                    let dz = coords[u][2] - coords[v][2];
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    let rel = d / (ru + rv).max(1e-6);
                    if rel < min_rel {
                        min_rel = rel;
                    }
                }
            }
        }
        for ([u, v], d_dg_lower) in self.constrained_15_dg_pairs() {
            if u < n && v < n {
                let dx = coords[u][0] - coords[v][0];
                let dy = coords[u][1] - coords[v][1];
                let dz = coords[u][2] - coords[v][2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                let rel = d / d_dg_lower.max(1e-6);
                if rel < min_rel {
                    min_rel = rel;
                }
            }
        }
        min_rel
    }

    /// Extracts all scaffold-locked virtual hydrogen sites (`degree >= 2` heavy atoms whose covalent
    /// neighbor vectors uniquely determine the attached hydrogen positions with zero rotational degrees
    /// of freedom when heavy atoms are fixed).
    pub fn extract_scaffold_locked_virtual_h_sites(&self) -> Vec<ScaffoldLockedVirtualHKind> {
        let n = self.num_atoms();
        if n == 0 || self.bond_pairs.is_empty() {
            return Vec::new();
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[u, v] in &self.bond_pairs {
            if u < n && v < n {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        for nbs in &mut adj {
            nbs.sort_unstable();
            nbs.dedup();
        }

        let mut sites = Vec::new();
        for i in 0..n {
            let z = self.atomic_numbers.get(i).copied().unwrap_or(0);
            let hyb = self.hybridization.get(i).copied().unwrap_or(3);
            let fc = self.formal_charges.get(i).copied().unwrap_or(0);
            let is_don = self.is_donor.get(i).copied().unwrap_or(false);
            let deg = adj[i].len();
            if z == 6 && fc == 0 {
                if hyb == 3 && deg == 3 {
                    sites.push(ScaffoldLockedVirtualHKind::Sp3MethineCH {
                        parent: i,
                        nbs: [adj[i][0], adj[i][1], adj[i][2]],
                    });
                } else if hyb == 3 && deg == 2 {
                    sites.push(ScaffoldLockedVirtualHKind::Sp3MethyleneCH2 {
                        parent: i,
                        nbs: [adj[i][0], adj[i][1]],
                    });
                } else if hyb == 2 && deg == 2 {
                    sites.push(ScaffoldLockedVirtualHKind::Sp2MethineCH {
                        parent: i,
                        nbs: [adj[i][0], adj[i][1]],
                    });
                }
            } else if z == 7 && fc == 0 && deg == 2 && is_don {
                sites.push(ScaffoldLockedVirtualHKind::DivalentDonorNH {
                    parent: i,
                    nbs: [adj[i][0], adj[i][1]],
                });
            }
        }
        sites
    }

    /// Computes the minimum Euclidean distance (`Å`) between any two scaffold-locked virtual hydrogens
    /// attached to non-local heavy atoms (`topo_dist[u][v] >= 5` covalent bonds, i.e., `>= 1-6` separation).
    /// Returns `f64::NAN` fail-closed if `coords` is empty, has fewer than `self.num_atoms()` entries,
    /// or contains any non-finite (`NaN`/`Inf`) coordinate.
    pub fn min_nonlocal_scaffold_locked_virtual_hh_dist(&self, coords: &[[f64; 3]]) -> f64 {
        let n = self.num_atoms();
        if n == 0 || coords.len() != n {
            return f64::NAN;
        }
        let sites = self.extract_scaffold_locked_virtual_h_sites();
        let mut site_pairs = Vec::new();
        for a in 0..sites.len() {
            let pa = sites[a].parent_atom();
            for b in (a + 1)..sites.len() {
                let pb = sites[b].parent_atom();
                if pa < n
                    && pb < n
                    && self.topo_dist[pa][pb] >= MIN_NONLOCAL_LOCKED_VIRTUAL_HH_TOPO_BONDS
                {
                    site_pairs.push([a, b]);
                }
            }
        }
        evaluate_nonlocal_scaffold_locked_virtual_hh_dist(n, &sites, &site_pairs, coords)
    }

    /// Rebuilds the kinematic torsion tree using the Strategy-B Track-2 (`main090`) rotatable bond
    /// definition (ester `C(=O)-O` bonds frozen, secondary amide `C(=O)-NH` bonds rotatable, and
    /// degree-prioritized 1-4 dihedral reference atoms) while preserving the exact canonical atom
    /// ordering `0..n`.
    pub fn rebuild_for_track2(&self) -> Self {
        let mut lig = self.clone();
        let n = lig.num_atoms();
        if n <= 1 || lig.bond_pairs.is_empty() {
            return lig;
        }
        let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
        let mut adj_simple: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut has_triple = vec![false; n];
        for (b_idx, &[u, v]) in lig.bond_pairs.iter().enumerate() {
            let ord = lig.bond_orders.get(b_idx).copied().unwrap_or(1);
            if u < n && v < n {
                adj[u].push((v, ord));
                adj[v].push((u, ord));
                if !adj_simple[u].contains(&v) {
                    adj_simple[u].push(v);
                }
                if !adj_simple[v].contains(&u) {
                    adj_simple[v].push(u);
                }
                if ord >= 3 {
                    has_triple[u] = true;
                    has_triple[v] = true;
                }
            }
        }

        let mut is_ring_bond = vec![false; lig.bond_pairs.len()];
        for (b_idx, &[u, v]) in lig.bond_pairs.iter().enumerate() {
            if u >= n || v >= n {
                continue;
            }
            let mut visited = vec![false; n];
            let mut q = VecDeque::new();
            visited[u] = true;
            q.push_back(u);
            while let Some(curr) = q.pop_front() {
                if curr == v {
                    is_ring_bond[b_idx] = true;
                    break;
                }
                for &nxt in &adj_simple[curr] {
                    if (curr == u && nxt == v) || (curr == v && nxt == u) {
                        continue;
                    }
                    if !visited[nxt] {
                        visited[nxt] = true;
                        q.push_back(nxt);
                    }
                }
            }
        }

        let mut is_c_eq_o = vec![false; n];
        for i in 0..n {
            if lig.atomic_numbers[i] == 6 {
                is_c_eq_o[i] = adj[i]
                    .iter()
                    .any(|&(nb, ord)| ord == 2 && lig.atomic_numbers[nb] == 8);
            }
        }
        let mut is_n_c_eq_o = vec![false; n];
        let mut is_o_c_eq_o = vec![false; n];
        for i in 0..n {
            if lig.atomic_numbers[i] == 7 {
                is_n_c_eq_o[i] = adj[i]
                    .iter()
                    .any(|&(nb, ord)| ord == 1 && is_c_eq_o[nb]);
            } else if lig.atomic_numbers[i] == 8 && adj[i].len() == 2 {
                is_o_c_eq_o[i] = adj[i]
                    .iter()
                    .any(|&(nb, ord)| ord == 1 && is_c_eq_o[nb]);
            }
        }

        let mut candidate_rot_bonds = Vec::new();
        for (b_idx, &[u, v]) in lig.bond_pairs.iter().enumerate() {
            let ord = lig.bond_orders.get(b_idx).copied().unwrap_or(1);
            if ord != 1 || is_ring_bond[b_idx] {
                continue;
            }
            if adj[u].len() <= 1 || adj[v].len() <= 1 || has_triple[u] || has_triple[v] {
                continue;
            }
            let is_ester_bond =
                (is_c_eq_o[u] && is_o_c_eq_o[v]) || (is_c_eq_o[v] && is_o_c_eq_o[u]);
            if is_ester_bond {
                continue;
            }
            let fwd_ok = !is_c_eq_o[u] && !is_n_c_eq_o[v];
            let rev_ok = !is_c_eq_o[v] && !is_n_c_eq_o[u];
            if fwd_ok {
                candidate_rot_bonds.push([u, v]);
            } else if rev_ok {
                candidate_rot_bonds.push([v, u]);
            }
        }

        let (mut rotatable_bonds, nonbonded_pairs, topo_dist) = build_kinematic_torsion_tree(
            n,
            &lig.bond_pairs,
            &candidate_rot_bonds,
            &lig.is_aromatic,
        );
        for spec in &mut rotatable_bonds {
            let u = spec.pivot_u;
            let v = spec.pivot_v;
            spec.atom_u = adj_simple[u]
                .iter()
                .copied()
                .filter(|&nb| nb != v)
                .max_by_key(|&nb| (adj_simple[nb].len(), usize::MAX - nb))
                .unwrap_or(u);
            spec.atom_v = adj_simple[v]
                .iter()
                .copied()
                .filter(|&nb| nb != u)
                .max_by_key(|&nb| (adj_simple[nb].len(), usize::MAX - nb))
                .unwrap_or(v);
        }
        lig.rotatable_bonds = rotatable_bonds;
        lig.nonbonded_pairs = nonbonded_pairs;
        lig.topo_dist = topo_dist;
        lig
    }

    /// Resets every rotatable bond in `self.rotatable_bonds` (in topological tree order)
    /// to its exact analytical `anti`/`trans` dihedral angle (`pi`), removing any input
    /// torsion scrambling while preserving bond lengths, bond angles, and ring geometry.
    pub fn reset_rotatable_torsions_to_canonical_trans(&mut self) {
        let n = self.coords_ref.len();
        if n == 0 || self.rotatable_bonds.is_empty() {
            return;
        }
        for spec in &self.rotatable_bonds {
            let a_pos = self.coords_ref[spec.atom_u];
            let u_pos = self.coords_ref[spec.pivot_u];
            let v_pos = self.coords_ref[spec.pivot_v];
            let d_pos = self.coords_ref[spec.atom_v];

            let b1 = [
                u_pos[0] - a_pos[0],
                u_pos[1] - a_pos[1],
                u_pos[2] - a_pos[2],
            ];
            let b2 = [
                v_pos[0] - u_pos[0],
                v_pos[1] - u_pos[1],
                v_pos[2] - u_pos[2],
            ];
            let b3 = [
                d_pos[0] - v_pos[0],
                d_pos[1] - v_pos[1],
                d_pos[2] - v_pos[2],
            ];
            let norm_b2 = (b2[0] * b2[0] + b2[1] * b2[1] + b2[2] * b2[2]).sqrt();
            if norm_b2 < 1e-8 {
                continue;
            }
            let b2_u = [b2[0] / norm_b2, b2[1] / norm_b2, b2[2] / norm_b2];

            let n1 = [
                b1[1] * b2_u[2] - b1[2] * b2_u[1],
                b1[2] * b2_u[0] - b1[0] * b2_u[2],
                b1[0] * b2_u[1] - b1[1] * b2_u[0],
            ];
            let n2 = [
                b2_u[1] * b3[2] - b2_u[2] * b3[1],
                b2_u[2] * b3[0] - b2_u[0] * b3[2],
                b2_u[0] * b3[1] - b2_u[1] * b3[0],
            ];
            let norm_n1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]).sqrt();
            let norm_n2 = (n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2]).sqrt();
            if norm_n1 < 1e-8 || norm_n2 < 1e-8 {
                continue;
            }
            let m1 = [
                n1[1] * b2_u[2] - n1[2] * b2_u[1],
                n1[2] * b2_u[0] - n1[0] * b2_u[2],
                n1[0] * b2_u[1] - n1[1] * b2_u[0],
            ];
            let x = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];
            let y = m1[0] * n2[0] + m1[1] * n2[1] + m1[2] * n2[2];
            let phi = y.reference_atan2(x);
            let delta = phi - std::f64::consts::PI;
            if delta.abs() < 1e-12 {
                continue;
            }
            let (sin_d, cos_d) = apex_math::kite3_sin_cos(delta);
            for &idx in &spec.downstream_indices {
                let rel = [
                    self.coords_ref[idx][0] - v_pos[0],
                    self.coords_ref[idx][1] - v_pos[1],
                    self.coords_ref[idx][2] - v_pos[2],
                ];
                let dot = b2_u[0] * rel[0] + b2_u[1] * rel[1] + b2_u[2] * rel[2];
                let cr = [
                    b2_u[1] * rel[2] - b2_u[2] * rel[1],
                    b2_u[2] * rel[0] - b2_u[0] * rel[2],
                    b2_u[0] * rel[1] - b2_u[1] * rel[0],
                ];
                self.coords_ref[idx] = [
                    v_pos[0] + rel[0] * cos_d + cr[0] * sin_d + b2_u[0] * dot * (1.0 - cos_d),
                    v_pos[1] + rel[1] * cos_d + cr[1] * sin_d + b2_u[1] * dot * (1.0 - cos_d),
                    v_pos[2] + rel[2] * cos_d + cr[2] * sin_d + b2_u[2] * dot * (1.0 - cos_d),
                ];
            }
        }
    }

    /// Places `self.coords_ref` into a rotation- and translation-invariant Canonical
    /// Principal-Component Frame centered at `(0, 0, 0)` using the double-centered
    /// pairwise distance Gram matrix `G_ij` and right-handed Gram-Schmidt axes.
    pub fn canonicalize_ligand_coords_pca(&mut self) {
        canonicalize_coords_pca(&mut self.coords_ref, &self.atomic_numbers);
    }

    /// Canonicalizes both the internal rotatable torsion angles (to exact analytical `anti`/`trans`)
    /// and the 3D rigid-body coordinate frame (to the origin-centered Gram-Matrix PCA frame).
    pub fn canonicalize_conformation_and_frame(&mut self) {
        self.reset_rotatable_torsions_to_canonical_trans();
        self.canonicalize_ligand_coords_pca();
    }
}

/// Places an arbitrary 3D coordinate slice `coords` into a rotation- and translation-invariant
/// Canonical Principal-Component Frame centered at `(0, 0, 0)` using the double-centered
/// pairwise distance Gram matrix `G_ij` and right-handed Gram-Schmidt axes.
pub fn canonicalize_coords_pca(coords: &mut [[f64; 3]], atomic_numbers: &[i32]) {
    let n = coords.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f64);
    let mut mean = [0.0_f64; 3];
    for p in coords.iter() {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;
    for p in coords.iter_mut() {
        p[0] -= mean[0];
        p[1] -= mean[1];
        p[2] -= mean[2];
    }
    if n == 1 {
        return;
    }

    let mut d2 = vec![vec![0.0_f64; n]; n];
    let mut row_mean = vec![0.0_f64; n];
    let mut total_mean = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = coords[i][0] - coords[j][0];
            let dy = coords[i][1] - coords[j][1];
            let dz = coords[i][2] - coords[j][2];
            let dist_sq = dx * dx + dy * dy + dz * dz;
            d2[i][j] = dist_sq;
            d2[j][i] = dist_sq;
        }
    }
    for i in 0..n {
        let s: f64 = d2[i].iter().sum();
        row_mean[i] = s * inv_n;
        total_mean += row_mean[i];
    }
    total_mean *= inv_n;

    let mut g_mat = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            g_mat[i][j] = -0.5 * (d2[i][j] - row_mean[i] - row_mean[j] + total_mean);
        }
    }

    let weights_m: Vec<f64> = (0..n)
        .map(|i| {
            let z = atomic_numbers.get(i).copied().unwrap_or(6) as f64;
            (1.0 + 0.08 * ((i + 1) as f64) * inv_n + 0.03 * (z / 6.0)) * inv_n
        })
        .collect();
    let alpha: Vec<f64> = (0..n)
        .map(|i| {
            let z = atomic_numbers.get(i).copied().unwrap_or(6) as f64;
            let ang = 2.0 * std::f64::consts::PI * ((i + 1) as f64) / ((n + 1) as f64);
            ang.reference_cos() + 0.23 * ((i + 1) as f64) * inv_n + 0.07 * (z / 6.0)
        })
        .collect();
    let beta: Vec<f64> = (0..n)
        .map(|i| {
            let z = atomic_numbers.get(i).copied().unwrap_or(6) as f64;
            let ang = 2.0 * std::f64::consts::PI * ((i + 1) as f64) / ((n + 1) as f64);
            ang.reference_sin() + 0.19 * (((i * 7 + 3) % (n.max(2))) as f64) * inv_n - 0.05 * (z / 6.0)
        })
        .collect();

    let g_norm = |c: &[f64]| -> f64 {
        let mut s = 0.0_f64;
        for i in 0..n {
            let mut gi = 0.0_f64;
            for j in 0..n {
                gi += g_mat[i][j] * c[j];
            }
            s += c[i] * gi;
        }
        s.max(0.0).sqrt()
    };
    let g_inner = |a: &[f64], b: &[f64]| -> f64 {
        let mut s = 0.0_f64;
        for i in 0..n {
            let mut gi = 0.0_f64;
            for j in 0..n {
                gi += g_mat[i][j] * b[j];
            }
            s += a[i] * gi;
        }
        s
    };

    let mut c1 = alpha.clone();
    let n1_init = g_norm(&c1);
    if n1_init > 1e-10 {
        for v in &mut c1 {
            *v /= n1_init;
        }
    }
    for _ in 0..32 {
        let mut next = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum_j = 0.0_f64;
            for j in 0..n {
                sum_j += g_mat[i][j] * c1[j];
            }
            next[i] = weights_m[i] * sum_j;
        }
        let nm = g_norm(&next);
        if nm < 1e-12 {
            break;
        }
        for i in 0..n {
            c1[i] = next[i] / nm;
        }
    }
    if g_inner(&alpha, &c1) < 0.0 {
        for v in &mut c1 {
            *v = -*v;
        }
    }

    let mut c2 = beta.clone();
    let proj12 = g_inner(&c1, &c2);
    for i in 0..n {
        c2[i] -= proj12 * c1[i];
    }
    let n2_init = g_norm(&c2);
    if n2_init > 1e-10 {
        for v in &mut c2 {
            *v /= n2_init;
        }
    }
    for _ in 0..32 {
        let mut next = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum_j = 0.0_f64;
            for j in 0..n {
                sum_j += g_mat[i][j] * c2[j];
            }
            next[i] = weights_m[i] * sum_j;
        }
        let p1 = g_inner(&c1, &next);
        for i in 0..n {
            next[i] -= p1 * c1[i];
        }
        let nm = g_norm(&next);
        if nm < 1e-12 {
            break;
        }
        for i in 0..n {
            c2[i] = next[i] / nm;
        }
    }
    if g_inner(&beta, &c2) < 0.0 {
        for v in &mut c2 {
            *v = -*v;
        }
    }

    let mut u1 = [0.0_f64; 3];
    let mut u2 = [0.0_f64; 3];
    for i in 0..n {
        u1[0] += c1[i] * coords[i][0];
        u1[1] += c1[i] * coords[i][1];
        u1[2] += c1[i] * coords[i][2];
        u2[0] += c2[i] * coords[i][0];
        u2[1] += c2[i] * coords[i][1];
        u2[2] += c2[i] * coords[i][2];
    }
    let norm_u1 = (u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]).sqrt();
    let e1 = if norm_u1 > 1e-10 {
        [u1[0] / norm_u1, u1[1] / norm_u1, u1[2] / norm_u1]
    } else {
        [1.0, 0.0, 0.0]
    };

    let dot12 = u2[0] * e1[0] + u2[1] * e1[1] + u2[2] * e1[2];
    let mut u2_orth = [
        u2[0] - dot12 * e1[0],
        u2[1] - dot12 * e1[1],
        u2[2] - dot12 * e1[2],
    ];
    let mut norm_u2 =
        (u2_orth[0] * u2_orth[0] + u2_orth[1] * u2_orth[1] + u2_orth[2] * u2_orth[2]).sqrt();
    if norm_u2 <= 1e-10 {
        for i in 0..n {
            let p = coords[i];
            let d = p[0] * e1[0] + p[1] * e1[1] + p[2] * e1[2];
            let cand = [p[0] - d * e1[0], p[1] - d * e1[1], p[2] - d * e1[2]];
            let nc = (cand[0] * cand[0] + cand[1] * cand[1] + cand[2] * cand[2]).sqrt();
            if nc > 1e-6 {
                u2_orth = cand;
                norm_u2 = nc;
                break;
            }
        }
    }
    let e2 = if norm_u2 > 1e-10 {
        [
            u2_orth[0] / norm_u2,
            u2_orth[1] / norm_u2,
            u2_orth[2] / norm_u2,
        ]
    } else if e1[0].abs() < 0.9 {
        let cr = [0.0, e1[2], -e1[1]];
        let ncr = (cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-12);
        [0.0, cr[1] / ncr, cr[2] / ncr]
    } else {
        let cr = [-e1[2], 0.0, e1[0]];
        let ncr = (cr[0] * cr[0] + cr[2] * cr[2]).sqrt().max(1e-12);
        [cr[0] / ncr, 0.0, cr[2] / ncr]
    };
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];

    for p in coords.iter_mut() {
        let x = p[0] * e1[0] + p[1] * e1[1] + p[2] * e1[2];
        let y = p[0] * e2[0] + p[1] * e2[1] + p[2] * e2[2];
        let z = p[0] * e3[0] + p[1] * e3[1] + p[2] * e3[2];
        *p = [x, y, z];
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockingBox {
    pub center: [f64; 3],
    pub size: [f64; 3],
}

/// Loads pocket center and box size from either `box.json` or `result.json` (`{"box": ...}`).
pub fn load_pocket_box_from_json<P: AsRef<Path>>(
    path: P,
) -> Result<([f64; 3], [f64; 3]), String> {
    let b = load_box_json(path)?;
    Ok((b.center, b.size))
}

/// Parses `box.json` (`{"center_A": [...], "size_A": [...]}`) or `result.json` (`{"box": ...}`).
pub fn load_box_json<P: AsRef<Path>>(path: P) -> Result<DockingBox, String> {
    let text = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed to read box file {:?}: {}", path.as_ref(), e))?;
    let val: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid JSON in {:?}: {}", path.as_ref(), e))?;

    let target = if let Some(b) = val.get("box") { b } else { &val };

    let parse_vec3 = |obj: &serde_json::Value, keys: &[&str]| -> Option<[f64; 3]> {
        for &k in keys {
            if let Some(arr) = obj.get(k).and_then(|v| v.as_array()) {
                if arr.len() >= 3 {
                    let x = arr[0].as_f64()?;
                    let y = arr[1].as_f64()?;
                    let z = arr[2].as_f64()?;
                    return Some([x, y, z]);
                }
            }
        }
        None
    };

    let center = parse_vec3(target, &["center_A", "center"])
        .ok_or_else(|| format!("Missing center_A/center in {:?}", path.as_ref()))?;
    let size = parse_vec3(target, &["size_A", "size"])
        .unwrap_or([20.0, 20.0, 20.0]);

    Ok(DockingBox { center, size })
}

/// Computes the maximum pairwise heavy-atom distance (span in Angstroms) of `ligand.coords_ref`.
pub fn compute_ligand_span(ligand: &MoleculeTopology) -> f64 {
    let n = ligand.num_atoms();
    if n <= 1 {
        return 0.0;
    }
    let mut max_d2 = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = ligand.coords_ref[i][0] - ligand.coords_ref[j][0];
            let dy = ligand.coords_ref[i][1] - ligand.coords_ref[j][1];
            let dz = ligand.coords_ref[i][2] - ligand.coords_ref[j][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > max_d2 {
                max_d2 = d2;
            }
        }
    }
    max_d2.sqrt()
}

/// Computes an adaptive receptor pocket cropping cutoff in Angstroms based on the docking box
/// dimensions and optional ligand reference span.
pub fn compute_adaptive_pocket_cutoff(
    box_size: &[f64; 3],
    base_cutoff: f64,
    ligand: Option<&MoleculeTopology>,
) -> f64 {
    let max_box = box_size[0].max(box_size[1]).max(box_size[2]);
    let lig_span = ligand.map(compute_ligand_span).unwrap_or(0.0);
    if max_box >= 25.0 || lig_span >= 18.0 {
        let eff_span = (0.55 * max_box).max(0.65 * lig_span + 4.0);
        base_cutoff.max(eff_span.min(16.0))
    } else {
        base_cutoff
    }
}

/// Computes the effective hotspot scanning radius in Angstroms.
pub fn compute_adaptive_pocket_radius(
    raw_pocket_radius: f64,
    ligand: Option<&MoleculeTopology>,
) -> f64 {
    let lig_span = ligand.map(compute_ligand_span).unwrap_or(0.0);
    if raw_pocket_radius >= 12.5 || lig_span >= 18.0 {
        raw_pocket_radius.max(0.55 * lig_span).min(12.5)
    } else {
        raw_pocket_radius.min(9.5)
    }
}

const BUFFER_AND_SOLVENT_RESIDUES: &[&str] = &[
    "HOH", "WAT", "DOD", "IPA", "GOL", "EDO", "PEG", "DMS", "ACT",
];

const TWO_CHAR_METALS: &[&str] = &[
    "NA", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "YB",
];

/// Parses a receptor `.pdb` or `.pdbqt` file, crops heavy atoms within `pocket_cutoff` Angstroms
/// of `pocket_center`, excludes crystallographic water and active-site buffer additives, and
/// assigns Vinardo/HYDE physicochemical parameters, aromatic rings, and cationic centers.
pub fn load_receptor_pocket_from_pdb<P: AsRef<Path>>(
    pdb_path: P,
    pocket_center: &[f64; 3],
    pocket_cutoff: f64,
    keep_metals_and_cofactors: bool,
) -> Result<MoleculeTopology, String> {
    let content = fs::read_to_string(pdb_path.as_ref())
        .map_err(|e| format!("Failed to read receptor file {:?}: {}", pdb_path.as_ref(), e))?;
    let is_pdbqt = pdb_path
        .as_ref()
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("pdbqt"))
        .unwrap_or(false);

    let mut coords_list: Vec<[f64; 3]> = Vec::new();
    let mut z_list: Vec<i32> = Vec::new();
    let mut donor_list: Vec<bool> = Vec::new();
    let mut acceptor_list: Vec<bool> = Vec::new();
    let mut aromatic_list: Vec<bool> = Vec::new();
    let mut cationic_list: Vec<bool> = Vec::new();
    let mut residue_id_list: Vec<usize> = Vec::new();
    let mut polar_sidechain_list: Vec<bool> = Vec::new();
    let mut res_id_map: HashMap<(String, String, String), usize> = HashMap::new();
    let mut outer_coords_list: Vec<[f64; 3]> = Vec::new();
    let mut outer_bondi_list: Vec<f64> = Vec::new();
    let mut outer_metal_list: Vec<bool> = Vec::new();
    let outer_cutoff = (pocket_cutoff + 8.0).max(20.0);

    // Group aromatic residue atoms by (chain_id, res_seq, res_name) -> HashMap<atom_name, atom_idx>
    let mut res_atom_map: HashMap<(String, String, String), HashMap<String, usize>> =
        HashMap::new();
    let mut res_order: Vec<(String, String, String)> = Vec::new();

    for line in content.lines() {
        if line.len() < 54 {
            continue;
        }
        let rec_type = line[0..6].trim();
        if rec_type != "ATOM" && rec_type != "HETATM" {
            continue;
        }
        let res_name = line[17..20].trim().to_uppercase();
        if matches!(res_name.as_str(), "HOH" | "WAT" | "DOD") {
            continue;
        }
        if rec_type == "HETATM" && !keep_metals_and_cofactors {
            continue;
        }

        let atom_name = line[12..16].trim().to_uppercase();
        let chain_id = line.get(21..22).unwrap_or("A").trim().to_string();
        let res_seq = line.get(22..27).unwrap_or("0").trim().to_string();

        let raw_elem = if line.len() >= 78 {
            line[76..line.len().min(80)].trim()
        } else if is_pdbqt && line.len() > 70 {
            line.split_whitespace().last().unwrap_or("")
        } else {
            ""
        };

        let raw_ad4_type: String = raw_elem
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .collect::<String>()
            .to_uppercase();
        let mut elem_alpha = raw_ad4_type.clone();

        // Map AutoDock4 PDBQT atom types to canonical chemical elements
        if is_pdbqt || matches!(raw_ad4_type.as_str(), "OA" | "SA" | "HD" | "HS" | "A" | "NA") {
            match raw_ad4_type.as_str() {
                "OA" => elem_alpha = "O".to_string(),
                "SA" => elem_alpha = "S".to_string(),
                "HD" | "HS" => elem_alpha = "H".to_string(),
                "A" => elem_alpha = "C".to_string(),
                "NA" => {
                    if rec_type == "HETATM" && matches!(res_name.as_str(), "NA" | "SOD") {
                        elem_alpha = "NA".to_string();
                    } else {
                        elem_alpha = "N".to_string();
                    }
                }
                _ => {}
            }
        }

        if elem_alpha.is_empty() {
            let alpha: String = atom_name
                .chars()
                .filter(|c| c.is_ascii_alphabetic())
                .collect();
            let prefix2 = if alpha.len() >= 2 { &alpha[0..2] } else { alpha.as_str() };
            if TWO_CHAR_METALS.contains(&prefix2)
                && (rec_type == "HETATM" || TWO_CHAR_METALS.contains(&res_name.as_str()))
            {
                elem_alpha = prefix2.to_string();
            } else if matches!(prefix2, "CL" | "BR" | "SE") {
                elem_alpha = prefix2.to_string();
            } else if !alpha.is_empty() {
                elem_alpha = alpha[0..1].to_string();
            }
        }

        if matches!(elem_alpha.as_str(), "H" | "D") {
            continue;
        }

        let z = element_to_z(&elem_alpha).unwrap_or(6);
        let x: f64 = match line[30..38].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let y: f64 = match line[38..46].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let z_coord: f64 = match line[46..54].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        if !x.is_finite() || !y.is_finite() || !z_coord.is_finite() {
            return Err(format!(
                "Non-finite (NaN/Inf) atom coordinate in receptor file {:?}",
                pdb_path.as_ref()
            ));
        }

        let dx = x - pocket_center[0];
        let dy = y - pocket_center[1];
        let dz = z_coord - pocket_center[2];
        let dist_c = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist_c > pocket_cutoff {
            if dist_c <= outer_cutoff
                && !BUFFER_AND_SOLVENT_RESIDUES.contains(&res_name.as_str())
                && !(rec_type == "HETATM"
                    && matches!(res_name.as_str(), "NA" | "K" | "CL" | "BR" | "IOD"))
            {
                outer_coords_list.push([x, y, z_coord]);
                outer_bondi_list.push(bondi_vdw_radius(z));
                outer_metal_list.push(is_metal_atomic_number(z));
            }
            continue;
        }
        if BUFFER_AND_SOLVENT_RESIDUES.contains(&res_name.as_str()) && dist_c < 2.2 {
            continue;
        }
        if rec_type == "HETATM"
            && matches!(res_name.as_str(), "NA" | "K" | "CL" | "BR" | "IOD")
            && dist_c > 7.5
        {
            continue;
        }

        let atom_idx = coords_list.len();
        coords_list.push([x, y, z_coord]);
        z_list.push(z);

        let mut is_don = false;
        let mut is_acc = false;
        if z == 7 {
            if atom_name == "N" && res_name != "PRO" {
                is_don = true;
            } else if matches!(
                atom_name.as_str(),
                "NE" | "NH1" | "NH2" | "NZ" | "ND1" | "NE2" | "ND2" | "NE1"
            ) {
                is_don = true;
            }
            if res_name == "HIS" && matches!(atom_name.as_str(), "ND1" | "NE2") {
                is_acc = true;
            }
            if raw_ad4_type == "NA" {
                is_acc = true;
            }
        } else if z == 8 {
            is_acc = true;
            if matches!(atom_name.as_str(), "OG" | "OG1" | "OH") {
                is_don = true;
            }
        } else if z == 16 && raw_ad4_type == "SA" {
            is_acc = true;
        }
        donor_list.push(is_don);
        acceptor_list.push(is_acc);

        let is_arom_sidechain = match res_name.as_str() {
            "PHE" | "TYR" => matches!(
                atom_name.as_str(),
                "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ"
            ),
            "HIS" => matches!(
                atom_name.as_str(),
                "CG" | "ND1" | "CD2" | "CE1" | "NE2"
            ),
            "TRP" => matches!(
                atom_name.as_str(),
                "CG" | "CD1" | "CD2" | "NE1" | "CE2" | "CE3" | "CZ2" | "CZ3" | "CH2"
            ),
            _ => false,
        };
        let is_arom = raw_ad4_type == "A" || is_arom_sidechain;
        aromatic_list.push(is_arom);

        let is_cat = (res_name == "LYS" && atom_name == "NZ")
            || (res_name == "ARG" && matches!(atom_name.as_str(), "CZ" | "NH1" | "NH2"));
        cationic_list.push(is_cat);

        let res_key = (chain_id.clone(), res_seq.clone(), res_name.clone());
        let next_res_id = res_id_map.len();
        let res_id = *res_id_map.entry(res_key).or_insert(next_res_id);
        residue_id_list.push(res_id);

        let is_pol_sc = (is_don || is_acc)
            && !matches!(atom_name.as_str(), "N" | "CA" | "C" | "O" | "OXT")
            && matches!(
                res_name.as_str(),
                "ASP" | "GLU" | "ARG" | "LYS" | "HIS" | "ASN" | "GLN" | "SER" | "THR" | "TYR" | "TRP" | "CYS"
            );
        polar_sidechain_list.push(is_pol_sc);

        if matches!(res_name.as_str(), "PHE" | "TYR" | "HIS" | "TRP") {
            let key = (chain_id, res_seq, res_name);
            let entry = res_atom_map.entry(key.clone()).or_insert_with(|| {
                res_order.push(key);
                HashMap::new()
            });
            entry.insert(atom_name, atom_idx);
        }
    }

    if coords_list.is_empty() {
        return Err(format!(
            "No receptor heavy atoms found within {} A of {:?} in {:?}",
            pocket_cutoff,
            pocket_center,
            pdb_path.as_ref()
        ));
    }

    let mut topo = parameterize_coordinates(
        coords_list,
        z_list,
        None,
        None,
        Some(donor_list),
        Some(acceptor_list),
    );
    topo.is_aromatic = aromatic_list;
    topo.is_cationic = cationic_list;
    topo.residue_ids = residue_id_list;
    topo.is_polar_sidechain = polar_sidechain_list;
    topo.outer_coords_ref = outer_coords_list;
    topo.outer_bondi_radii = outer_bondi_list;
    topo.outer_is_metal = outer_metal_list;

    // Build receptor aromatic rings from PHE, TYR, HIS, TRP sidechains in cyclic order
    let mut rec_rings: Vec<AromaticRing> = Vec::new();
    for key in &res_order {
        if let Some(amap) = res_atom_map.get(key) {
            let rname = key.2.as_str();
            if rname == "PHE" || rname == "TYR" {
                let names = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"];
                let indices: Vec<usize> = names
                    .iter()
                    .filter_map(|&nm| amap.get(nm).copied())
                    .collect();
                if indices.len() >= 4 {
                    rec_rings.push(AromaticRing {
                        atom_indices: indices,
                    });
                }
            } else if rname == "HIS" {
                let names = ["CG", "ND1", "CE1", "NE2", "CD2"];
                let indices: Vec<usize> = names
                    .iter()
                    .filter_map(|&nm| amap.get(nm).copied())
                    .collect();
                if indices.len() >= 4 {
                    rec_rings.push(AromaticRing {
                        atom_indices: indices,
                    });
                }
            } else if rname == "TRP" {
                let names5 = ["CG", "CD1", "NE1", "CE2", "CD2"];
                let indices5: Vec<usize> = names5
                    .iter()
                    .filter_map(|&nm| amap.get(nm).copied())
                    .collect();
                if indices5.len() >= 4 {
                    rec_rings.push(AromaticRing {
                        atom_indices: indices5,
                    });
                }
                let names6 = ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"];
                let indices6: Vec<usize> = names6
                    .iter()
                    .filter_map(|&nm| amap.get(nm).copied())
                    .collect();
                if indices6.len() >= 4 {
                    rec_rings.push(AromaticRing {
                        atom_indices: indices6,
                    });
                }
            }
        }
    }
    topo.aromatic_rings = rec_rings;

    Ok(topo)
}

/// Parameterizes a molecule or receptor pocket directly from heavy-atom coordinates and atomic numbers.
pub fn parameterize_coordinates(
    coords: Vec<[f64; 3]>,
    atomic_numbers: Vec<i32>,
    bonds: Option<Vec<[usize; 2]>>,
    rotatable_bonds_cand: Option<Vec<[usize; 2]>>,
    is_donor_in: Option<Vec<bool>>,
    is_acceptor_in: Option<Vec<bool>>,
) -> MoleculeTopology {
    let n = coords.len();
    let vdw_radii: Vec<f64> = atomic_numbers.iter().map(|&z| vinardo_vdw_radius(z)).collect();
    let bondi_radii: Vec<f64> = atomic_numbers.iter().map(|&z| bondi_vdw_radius(z)).collect();

    let bond_pairs: Vec<[usize; 2]> = match bonds {
        Some(b) => b,
        None => {
            let mut inferred = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    let dx = coords[i][0] - coords[j][0];
                    let dy = coords[i][1] - coords[j][1];
                    let dz = coords[i][2] - coords[j][2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if (0.64..=3.8025).contains(&d2) {
                        inferred.push([i, j]);
                    }
                }
            }
            inferred
        }
    };

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[u, v] in &bond_pairs {
        adj[u].push(v);
        adj[v].push(u);
    }

    let is_donor = is_donor_in.unwrap_or_else(|| {
        atomic_numbers.iter().map(|&z| z == 7 || z == 8).collect()
    });
    let is_acceptor = is_acceptor_in.unwrap_or_else(|| {
        atomic_numbers
            .iter()
            .map(|&z| z == 7 || z == 8 || z == 9)
            .collect()
    });

    let mut is_hydrophobic = vec![false; n];
    let mut atomic_logp = vec![0.0_f64; n];
    let mut partial_charges = vec![0.0_f64; n];
    let mut is_metal = vec![false; n];
    let mut is_halogen = vec![false; n];

    for i in 0..n {
        let z = atomic_numbers[i];
        is_metal[i] = is_metal_atomic_number(z);
        is_halogen[i] = matches!(z, 9 | 17 | 35 | 53);
        if z == 6 {
            let polar_nb = adj[i]
                .iter()
                .any(|&nb| matches!(atomic_numbers[nb], 7 | 8 | 9 | 15 | 16));
            is_hydrophobic[i] = !polar_nb;
            atomic_logp[i] = if !polar_nb { 0.20 } else { -0.05 };
        } else if matches!(z, 9 | 17 | 35 | 53) {
            is_hydrophobic[i] = true;
            atomic_logp[i] = 0.35;
        } else if z == 7 || z == 8 {
            atomic_logp[i] = -0.35;
            partial_charges[i] = if z == 8 { -0.30 } else { -0.15 };
        } else if is_metal[i] {
            atomic_logp[i] = -0.40;
            partial_charges[i] = if z == 11 || z == 19 {
                0.35
            } else if z == 70 {
                0.85
            } else {
                0.65
            };
        }
    }

    let is_aromatic = vec![false; n];
    let is_cationic = vec![false; n];
    let (rotatable_bonds, nonbonded_pairs, topo_dist) = build_kinematic_torsion_tree(
        n,
        &bond_pairs,
        &rotatable_bonds_cand.unwrap_or_default(),
        &is_aromatic,
    );
    let bond_orders = vec![1_u8; bond_pairs.len()];

    MoleculeTopology {
        coords_ref: coords,
        atomic_numbers,
        vdw_radii,
        bondi_radii,
        is_donor,
        is_acceptor,
        is_hydrophobic,
        is_aromatic,
        is_metal,
        is_halogen,
        is_cationic,
        aromatic_rings: Vec::new(),
        hybridization: vec![3_u8; n],
        formal_charges: vec![0_i32; n],
        atomic_logp,
        partial_charges,
        rotatable_bonds,
        nonbonded_pairs,
        bond_pairs: bond_pairs.clone(),
        bond_orders: bond_orders.clone(),
        chiral_quads: Vec::new(),
        topo_dist,
        residue_ids: vec![0_usize; n],
        is_polar_sidechain: vec![false; n],
        orig_atom_indices: (0..n).collect(),
        orig_bond_pairs: bond_pairs,
        orig_bond_orders: bond_orders,
        orig_formal_charges: vec![0_i32; n],
        outer_coords_ref: Vec::new(),
        outer_bondi_radii: Vec::new(),
        outer_is_metal: Vec::new(),
    }
}

/// Constructs a directed kinematic torsion tree rooted at the most central heavy atom
/// and extracts 1-4+ internal nonbonded atom pairs.
pub fn build_kinematic_torsion_tree(
    num_atoms: usize,
    bonds: &[[usize; 2]],
    candidate_rotatable_bonds: &[[usize; 2]],
    is_aromatic: &[bool],
) -> (Vec<RotatableBondSpec>, Vec<[usize; 2]>, Vec<Vec<i32>>) {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_atoms];
    for &[u, v] in bonds {
        if !adj[u].contains(&v) {
            adj[u].push(v);
        }
        if !adj[v].contains(&u) {
            adj[v].push(u);
        }
    }

    let mut topo_dist = vec![vec![999_i32; num_atoms]; num_atoms];
    for start in 0..num_atoms {
        topo_dist[start][start] = 0;
        let mut queue = VecDeque::new();
        queue.push_back(start);
        while let Some(curr) = queue.pop_front() {
            let d_next = topo_dist[start][curr] + 1;
            for &nxt in &adj[curr] {
                if topo_dist[start][nxt] > d_next {
                    topo_dist[start][nxt] = d_next;
                    queue.push_back(nxt);
                }
            }
        }
    }

    let mut root = 0_usize;
    let mut best_ecc = i32::MAX;
    for i in 0..num_atoms {
        let ecc = topo_dist[i]
            .iter()
            .copied()
            .filter(|&d| d < 999)
            .max()
            .unwrap_or(0);
        if ecc < best_ecc {
            best_ecc = ecc;
            root = i;
        }
    }

    let mut ordered_specs: Vec<(i32, usize, RotatableBondSpec)> = Vec::new();
    for (idx_cand, &[u_raw, v_raw]) in candidate_rotatable_bonds.iter().enumerate() {
        let (u, v) = if topo_dist[root][u_raw] <= topo_dist[root][v_raw] {
            (u_raw, v_raw)
        } else {
            (v_raw, u_raw)
        };

        let mut visited = vec![false; num_atoms];
        visited[u] = true;
        visited[v] = true;
        let mut comp_v = vec![v];
        let mut q = VecDeque::new();
        q.push_back(v);
        let mut is_cycle_edge = false;

        while let Some(curr) = q.pop_front() {
            for &nxt in &adj[curr] {
                if curr == v && nxt == u {
                    continue;
                }
                if nxt == u {
                    is_cycle_edge = true;
                }
                if !visited[nxt] {
                    visited[nxt] = true;
                    comp_v.push(nxt);
                    q.push_back(nxt);
                }
            }
        }

        if is_cycle_edge || comp_v.len() <= 1 || comp_v.len() >= num_atoms.saturating_sub(1) {
            continue;
        }

        comp_v.sort_unstable();
        let atom_u = adj[u].iter().copied().find(|&nb| nb != v).unwrap_or(u);
        let atom_v = adj[v].iter().copied().find(|&nb| nb != u).unwrap_or(v);
        let is_sp2 = is_aromatic.get(u).copied().unwrap_or(false)
            || is_aromatic.get(v).copied().unwrap_or(false);

        ordered_specs.push((
            topo_dist[root][u],
            idx_cand,
            RotatableBondSpec {
                atom_u,
                pivot_u: u,
                pivot_v: v,
                atom_v,
                downstream_indices: comp_v,
                is_sp2_rotor: is_sp2,
            },
        ));
    }

    ordered_specs.sort_by_key(|&(dist_u, idx_cand, _)| (dist_u, idx_cand));
    let specs: Vec<RotatableBondSpec> = ordered_specs.into_iter().map(|(_, _, s)| s).collect();

    let mut nonbonded_pairs = Vec::new();
    for i in 0..num_atoms {
        for j in (i + 1)..num_atoms {
            let d = topo_dist[i][j];
            if (3..999).contains(&d) {
                nonbonded_pairs.push([i, j]);
            }
        }
    }

    (specs, nonbonded_pairs, topo_dist)
}

#[derive(Debug, Clone)]
struct RawSdfAtom {
    #[allow(dead_code)]
    symbol: String,
    z: i32,
    pos: [f64; 3],
    formal_charge: i32,
    chiral_cfg: i32,
}

#[derive(Debug, Clone)]
struct RawSdfBond {
    u: usize, // 0-indexed into RawSdfAtom list
    v: usize,
    order: u8,
    stereo_cfg: i32,
}

fn parse_v2000_charge_code(code: i32) -> i32 {
    match code {
        1 => 3,
        2 => 2,
        3 => 1,
        5 => -1,
        6 => -2,
        7 => -3,
        _ => 0,
    }
}

fn parse_sdf_raw(content: &str) -> Result<(Vec<RawSdfAtom>, Vec<RawSdfBond>), String> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() < 5 {
        return Err("SDF file has fewer than 5 lines".to_string());
    }

    let is_v3000 = lines.iter().take(10).any(|l| l.contains("V3000"));
    if is_v3000 {
        let mut atoms = Vec::new();
        let mut idx_map: HashMap<usize, usize> = HashMap::new();
        let mut bonds = Vec::new();
        let mut in_atom = false;
        let mut in_bond = false;

        for &line in &lines {
            let trimmed = line.trim();
            if trimmed.starts_with("M  V30 BEGIN ATOM") {
                in_atom = true;
                continue;
            } else if trimmed.starts_with("M  V30 END ATOM") {
                in_atom = false;
                continue;
            } else if trimmed.starts_with("M  V30 BEGIN BOND") {
                in_bond = true;
                continue;
            } else if trimmed.starts_with("M  V30 END BOND") {
                in_bond = false;
                continue;
            } else if trimmed == "$$$$" || trimmed == "M  END" {
                break;
            }

            if in_atom && trimmed.starts_with("M  V30 ") {
                let body = &trimmed[7..];
                let tokens: Vec<&str> = body.split_whitespace().collect();
                if tokens.len() < 5 {
                    continue;
                }
                let sdf_idx: usize = tokens[0].parse().unwrap_or(atoms.len() + 1);
                let sym = tokens[1].to_string();
                let x: f64 = tokens[2]
                    .parse()
                    .map_err(|_| format!("Invalid X coordinate '{}' in V3000 SDF", tokens[2]))?;
                let y: f64 = tokens[3]
                    .parse()
                    .map_err(|_| format!("Invalid Y coordinate '{}' in V3000 SDF", tokens[3]))?;
                let z_coord: f64 = tokens[4]
                    .parse()
                    .map_err(|_| format!("Invalid Z coordinate '{}' in V3000 SDF", tokens[4]))?;
                if !x.is_finite() || !y.is_finite() || !z_coord.is_finite() {
                    return Err("Non-finite (NaN/Inf) atom coordinate in V3000 SDF".to_string());
                }
                let mut chg = 0_i32;
                let mut cfg = 0_i32;
                for &tok in &tokens[5..] {
                    if let Some(val) = tok.strip_prefix("CHG=") {
                        chg = val.parse().unwrap_or(0);
                    } else if let Some(val) = tok.strip_prefix("CFG=") {
                        cfg = val.parse().unwrap_or(0);
                    }
                }
                let z = element_to_z(&sym).ok_or_else(|| {
                    format!(
                        "Unsupported or unknown element symbol '{}' in V3000 SDF",
                        sym
                    )
                })?;
                idx_map.insert(sdf_idx, atoms.len());
                atoms.push(RawSdfAtom {
                    symbol: sym,
                    z,
                    pos: [x, y, z_coord],
                    formal_charge: chg,
                    chiral_cfg: cfg,
                });
            } else if in_bond && trimmed.starts_with("M  V30 ") {
                let body = &trimmed[7..];
                let tokens: Vec<&str> = body.split_whitespace().collect();
                if tokens.len() < 4 {
                    continue;
                }
                let order: u8 = tokens[1].parse().unwrap_or(1);
                let u_sdf: usize = tokens[2].parse().unwrap_or(0);
                let v_sdf: usize = tokens[3].parse().unwrap_or(0);
                let mut b_cfg = 0_i32;
                for &tok in &tokens[4..] {
                    if let Some(val) = tok.strip_prefix("CFG=") {
                        b_cfg = val.parse().unwrap_or(0);
                    }
                }
                if let (Some(&u), Some(&v)) = (idx_map.get(&u_sdf), idx_map.get(&v_sdf)) {
                    bonds.push(RawSdfBond {
                        u,
                        v,
                        order,
                        stereo_cfg: b_cfg,
                    });
                }
            }
        }
        Ok((atoms, bonds))
    } else {
        // V2000 format
        let counts_line = lines[3];
        if counts_line.len() < 6 {
            return Err("Invalid V2000 counts line".to_string());
        }
        let n_atoms: usize = counts_line[0..3].trim().parse().unwrap_or(0);
        let n_bonds: usize = counts_line[3..6].trim().parse().unwrap_or(0);
        if lines.len() < 4 + n_atoms + n_bonds {
            return Err("Truncated V2000 SDF file".to_string());
        }

        let mut atoms = Vec::with_capacity(n_atoms);
        for i in 0..n_atoms {
            let l = lines[4 + i];
            let x_str = l
                .get(0..10)
                .ok_or_else(|| "Truncated V2000 atom line (X)".to_string())?
                .trim();
            let y_str = l
                .get(10..20)
                .ok_or_else(|| "Truncated V2000 atom line (Y)".to_string())?
                .trim();
            let z_str = l
                .get(20..30)
                .ok_or_else(|| "Truncated V2000 atom line (Z)".to_string())?
                .trim();
            let x: f64 = x_str
                .parse()
                .map_err(|_| format!("Invalid X coordinate '{}' in V2000 SDF", x_str))?;
            let y: f64 = y_str
                .parse()
                .map_err(|_| format!("Invalid Y coordinate '{}' in V2000 SDF", y_str))?;
            let z_coord: f64 = z_str
                .parse()
                .map_err(|_| format!("Invalid Z coordinate '{}' in V2000 SDF", z_str))?;
            if !x.is_finite() || !y.is_finite() || !z_coord.is_finite() {
                return Err("Non-finite (NaN/Inf) atom coordinate in V2000 SDF".to_string());
            }
            let sym = l.get(31..34).unwrap_or("").trim().to_string();
            if sym.is_empty() {
                return Err("Empty element symbol in V2000 SDF".to_string());
            }
            let chg_code: i32 = l.get(36..39).unwrap_or("0").trim().parse().unwrap_or(0);
            let stereo_code: i32 = l.get(39..42).unwrap_or("0").trim().parse().unwrap_or(0);
            let z = element_to_z(&sym).ok_or_else(|| {
                format!(
                    "Unsupported or unknown element symbol '{}' in V2000 SDF",
                    sym
                )
            })?;
            atoms.push(RawSdfAtom {
                symbol: sym,
                z,
                pos: [x, y, z_coord],
                formal_charge: parse_v2000_charge_code(chg_code),
                chiral_cfg: stereo_code,
            });
        }

        let mut bonds = Vec::with_capacity(n_bonds);
        for i in 0..n_bonds {
            let l = lines[4 + n_atoms + i];
            let u1: usize = l.get(0..3).unwrap_or("0").trim().parse().unwrap_or(0);
            let v1: usize = l.get(3..6).unwrap_or("0").trim().parse().unwrap_or(0);
            let order: u8 = l.get(6..9).unwrap_or("1").trim().parse().unwrap_or(1);
            let stereo: i32 = l.get(9..12).unwrap_or("0").trim().parse().unwrap_or(0);
            if u1 >= 1 && u1 <= n_atoms && v1 >= 1 && v1 <= n_atoms {
                bonds.push(RawSdfBond {
                    u: u1 - 1,
                    v: v1 - 1,
                    order,
                    stereo_cfg: stereo,
                });
            }
        }

        for &l in &lines[(4 + n_atoms + n_bonds)..] {
            if l.starts_with("M  CHG") {
                let parts: Vec<&str> = l[6..].split_whitespace().collect();
                if let Some(cnt_str) = parts.first() {
                    let cnt: usize = cnt_str.parse().unwrap_or(0);
                    for k in 0..cnt {
                        if 1 + 2 * k + 1 < parts.len() {
                            let a_idx: usize = parts[1 + 2 * k].parse().unwrap_or(0);
                            let q_val: i32 = parts[1 + 2 * k + 1].parse().unwrap_or(0);
                            if a_idx >= 1 && a_idx <= atoms.len() {
                                atoms[a_idx - 1].formal_charge = q_val;
                            }
                        }
                    }
                }
            } else if l.starts_with("M  END") || l.starts_with("$$$$") {
                break;
            }
        }
        Ok((atoms, bonds))
    }
}

/// Detects ring edges, aromatic atoms, and 5/6-membered aromatic rings on the heavy-atom molecular graph.
fn detect_rings_and_aromaticity(
    n_heavy: usize,
    atomic_numbers: &[i32],
    total_hs: &[usize],
    formal_charges: &[i32],
    bond_pairs: &[[usize; 2]],
    bond_orders: &[u8],
) -> (Vec<bool>, Vec<bool>, Vec<bool>, Vec<AromaticRing>) {
    let mut adj: Vec<Vec<(usize, usize, u8)>> = vec![Vec::new(); n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        let ord = bond_orders[b_idx];
        adj[u].push((v, b_idx, ord));
        adj[v].push((u, b_idx, ord));
    }

    // 1. Ring bond detection: bond (u, v) is in a ring iff u reaches v without edge b_idx
    let mut is_ring_bond = vec![false; bond_pairs.len()];
    let mut is_ring_atom = vec![false; n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        let mut visited = vec![false; n_heavy];
        visited[u] = true;
        let mut q = VecDeque::new();
        q.push_back(u);
        let mut found = false;
        while let Some(curr) = q.pop_front() {
            if curr == v {
                found = true;
                break;
            }
            for &(nxt, e_idx, _) in &adj[curr] {
                if e_idx == b_idx || visited[nxt] {
                    continue;
                }
                visited[nxt] = true;
                q.push_back(nxt);
            }
        }
        if found {
            is_ring_bond[b_idx] = true;
            is_ring_atom[u] = true;
            is_ring_atom[v] = true;
        }
    }

    // 2. Aromaticity detection on 5- and 6-membered rings
    let mut is_aromatic = vec![false; n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        if bond_orders[b_idx] == 4 {
            is_aromatic[u] = true;
            is_aromatic[v] = true;
        }
    }

    // Determine whether each ring atom can participate in a pi-conjugated ring system
    let mut can_be_pi = vec![false; n_heavy];
    let mut has_unsat = vec![false; n_heavy];
    for i in 0..n_heavy {
        if !is_ring_atom[i] {
            continue;
        }
        let z = atomic_numbers[i];
        let deg_total = adj[i].len() + total_hs[i];
        let any_mult = adj[i].iter().any(|&(_, _, ord)| ord >= 2);
        has_unsat[i] = any_mult;
        if any_mult && deg_total <= 3 {
            can_be_pi[i] = true;
        } else if matches!(z, 7 | 8 | 16) && deg_total <= 3 && formal_charges[i] <= 0 {
            // Lone-pair donor in 5/6-membered heteroaromatic rings (pyrrole, furan, thiophene, purine)
            can_be_pi[i] = true;
        }
    }

    let mut aromatic_rings: Vec<AromaticRing> = Vec::new();
    let mut seen_ring_sets: Vec<Vec<usize>> = Vec::new();

    // Find 5- and 6-membered simple cycles composed of `can_be_pi` atoms with sufficient unsaturation
    for start in 0..n_heavy {
        if !can_be_pi[start] {
            continue;
        }
        let mut stack: Vec<(usize, Vec<usize>)> = vec![(start, vec![start])];
        while let Some((curr, path)) = stack.pop() {
            for &(nxt, e_idx, _) in &adj[curr] {
                if !is_ring_bond[e_idx] || !can_be_pi[nxt] {
                    continue;
                }
                if nxt == start && (path.len() == 5 || path.len() == 6) {
                    let unsat_cnt = path.iter().filter(|&&a| has_unsat[a]).count();
                    let min_req = if path.len() == 5 { 3 } else { 4 };
                    if unsat_cnt >= min_req {
                        for &a in &path {
                            is_aromatic[a] = true;
                        }
                        let mut sorted_set = path.clone();
                        sorted_set.sort_unstable();
                        if !seen_ring_sets.contains(&sorted_set) {
                            seen_ring_sets.push(sorted_set);
                            aromatic_rings.push(AromaticRing {
                                atom_indices: path.clone(),
                            });
                        }
                    }
                } else if path.len() < 6 && !path.contains(&nxt) && nxt > start {
                    let mut next_path = path.clone();
                    next_path.push(nxt);
                    stack.push((nxt, next_path));
                }
            }
        }
    }

    (is_ring_bond, is_ring_atom, is_aromatic, aromatic_rings)
}

/// Computes Wildman-Crippen atomic logP contributions and Gasteiger-Marsili partial charges.
fn compute_crippen_and_gasteiger(
    n_heavy: usize,
    atomic_numbers: &[i32],
    total_hs: &[usize],
    formal_charges: &[i32],
    is_aromatic: &[bool],
    bond_pairs: &[[usize; 2]],
    bond_orders: &[u8],
) -> (Vec<f64>, Vec<f64>) {
    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        adj[u].push((v, bond_orders[b_idx]));
        adj[v].push((u, bond_orders[b_idx]));
    }

    // 1. Wildman-Crippen atomic logP contributions (matching RDKit Crippen._GetAtomContribs on mol_no_h)
    let mut atomic_logp = vec![0.0_f64; n_heavy];
    for i in 0..n_heavy {
        let z = atomic_numbers[i];
        let polar_nb = adj[i]
            .iter()
            .any(|&(nb, _)| matches!(atomic_numbers[nb], 7 | 8 | 9 | 15 | 16 | 17 | 35 | 53));
        atomic_logp[i] = match z {
            6 => {
                if is_aromatic[i] {
                    let has_f = adj[i].iter().any(|&(nb, _)| atomic_numbers[nb] == 9);
                    let has_cl = adj[i].iter().any(|&(nb, _)| atomic_numbers[nb] == 17);
                    let has_br = adj[i].iter().any(|&(nb, _)| atomic_numbers[nb] == 35);
                    let has_i = adj[i].iter().any(|&(nb, _)| atomic_numbers[nb] == 53);
                    let has_exo_dbl = adj[i]
                        .iter()
                        .any(|&(nb, ord)| ord == 2 && !is_aromatic[nb]);
                    let has_non_arom_n = adj[i]
                        .iter()
                        .any(|&(nb, _)| atomic_numbers[nb] == 7 && !is_aromatic[nb]);
                    let has_non_arom_o = adj[i]
                        .iter()
                        .any(|&(nb, _)| atomic_numbers[nb] == 8 && !is_aromatic[nb]);
                    let has_non_arom_s = adj[i]
                        .iter()
                        .any(|&(nb, _)| atomic_numbers[nb] == 16 && !is_aromatic[nb]);
                    let all_arom_nb =
                        adj[i].len() >= 3 && adj[i].iter().all(|&(nb, _)| is_aromatic[nb]);
                    if has_f || has_i {
                        0.0
                    } else if has_cl {
                        0.2450
                    } else if has_br {
                        0.1980
                    } else if total_hs[i] >= 1 || adj[i].len() <= 2 {
                        0.1581
                    } else if has_exo_dbl {
                        -0.8186
                    } else if has_non_arom_n {
                        0.4619
                    } else if has_non_arom_o {
                        0.5437
                    } else if has_non_arom_s {
                        0.1893
                    } else if all_arom_nb {
                        0.2955
                    } else {
                        0.1360
                    }
                } else {
                    let has_triple = adj[i].iter().any(|&(_, ord)| ord == 3);
                    let has_double = adj[i].iter().any(|&(_, ord)| ord == 2);
                    let has_arom_nb = adj[i].iter().any(|&(nb, _)| is_aromatic[nb]);
                    let has_arom_c_nb = adj[i]
                        .iter()
                        .any(|&(nb, _)| is_aromatic[nb] && atomic_numbers[nb] == 6);
                    if has_triple {
                        0.0017
                    } else if has_double {
                        let dbl_hetero = adj[i]
                            .iter()
                            .any(|&(nb, ord)| ord == 2 && atomic_numbers[nb] != 6);
                        if dbl_hetero {
                            -0.2783
                        } else if has_arom_nb {
                            0.2640
                        } else {
                            0.1551
                        }
                    } else if polar_nb {
                        if total_hs[i] >= 2 {
                            -0.2035
                        } else {
                            -0.2051
                        }
                    } else if has_arom_nb {
                        match total_hs[i] {
                            3 => {
                                if has_arom_c_nb {
                                    0.08452
                                } else {
                                    -0.1444
                                }
                            }
                            2 => -0.0516,
                            1 => 0.1193,
                            _ => -0.0967,
                        }
                    } else if total_hs[i] >= 2 {
                        0.1441
                    } else {
                        0.0
                    }
                }
            }
            7 => -0.4806,
            8 => -0.1188,
            9 => 0.4202,
            15 => 0.8612,
            16 => {
                if is_aromatic[i] {
                    0.6237
                } else if polar_nb || formal_charges[i] != 0 {
                    -0.0024
                } else {
                    0.6482
                }
            }
            17 => 0.6895,
            35 => 0.8456,
            53 => 0.8857,
            _ => 0.0,
        };
    }

    // 2. Gasteiger-Marsili PEOE iterative partial charge equilibration
    // Parameters (a, b, c) in eV for orbital electronegativity chi = a + b*q + c*q^2
    let mut a_param = vec![7.17_f64; n_heavy];
    let mut b_param = vec![6.24_f64; n_heavy];
    let mut c_param = vec![-0.56_f64; n_heavy];

    for i in 0..n_heavy {
        let z = atomic_numbers[i];
        let has_mult = adj[i].iter().any(|&(_, ord)| ord >= 2) || is_aromatic[i];
        let (a, b, c) = match z {
            6 => {
                if has_mult {
                    (8.79, 9.32, 1.51)
                } else {
                    (7.98, 9.18, 1.88)
                }
            }
            7 => {
                if has_mult {
                    (12.87, 11.15, 0.85)
                } else {
                    (11.54, 10.82, 1.36)
                }
            }
            8 => {
                if has_mult {
                    (17.07, 13.79, 0.47)
                } else {
                    (14.18, 12.92, 1.39)
                }
            }
            9 => (14.66, 13.85, 2.31),
            15 => (8.90, 8.24, 0.96),
            16 => (10.14, 9.13, 1.38),
            17 => (11.00, 9.69, 1.35),
            35 => (10.08, 8.47, 1.16),
            53 => (9.90, 7.96, 0.96),
            _ => (7.98, 9.18, 1.88),
        };
        a_param[i] = a;
        b_param[i] = b;
        c_param[i] = c;
    }

    let mut q: Vec<f64> = formal_charges.iter().map(|&fc| fc as f64).collect();
    let mut q_h = vec![0.0_f64; n_heavy];

    let mut damp = 0.5_f64;
    for _ in 0..12 {
        let chi: Vec<f64> = (0..n_heavy)
            .map(|i| a_param[i] + b_param[i] * q[i] + c_param[i] * q[i] * q[i])
            .collect();
        let chi_h: Vec<f64> = (0..n_heavy)
            .map(|i| 7.17 + 6.24 * q_h[i] - 0.56 * q_h[i] * q_h[i])
            .collect();
        let mut dq = vec![0.0_f64; n_heavy];
        let mut dqh = vec![0.0_f64; n_heavy];
        for &[u, v] in bond_pairs {
            let diff = chi[v] - chi[u];
            let denom = if diff >= 0.0 {
                (a_param[u] + b_param[u] + c_param[u]).max(1.0)
            } else {
                (a_param[v] + b_param[v] + c_param[v]).max(1.0)
            };
            let transfer = damp * (diff / denom);
            dq[u] += transfer;
            dq[v] -= transfer;
        }
        for i in 0..n_heavy {
            if total_hs[i] > 0 {
                let diff = chi_h[i] - chi[i];
                let denom = if diff >= 0.0 {
                    (a_param[i] + b_param[i] + c_param[i]).max(1.0)
                } else {
                    20.02
                };
                let transfer = damp * (diff / denom);
                dq[i] += (total_hs[i] as f64) * transfer;
                dqh[i] -= transfer;
            }
        }
        for i in 0..n_heavy {
            q[i] += dq[i];
            q_h[i] += dqh[i];
        }
        damp *= 0.5;
    }

    (atomic_logp, q)
}

/// Canonicalizes Kekulé bond orders (`ord == 4` for aromatic ring bonds) and terminal resonance
/// groups (carboxylate, nitro, sulfonate, phosphonate, amidinium/guanidinium) so that atom typing,
/// Gasteiger partial charges, and Crippen logP are invariant to input Kekulé/resonance representation.
fn canonicalize_aromatic_and_resonance_bonds(
    n_heavy: usize,
    atomic_numbers: &[i32],
    total_hs: &[usize],
    formal_charges: &[i32],
    is_ring_bond: &[bool],
    is_aromatic: &[bool],
    bond_pairs: &[[usize; 2]],
    bond_orders: &[u8],
) -> (Vec<u8>, Vec<i32>, Vec<Vec<(usize, usize)>>) {
    let mut canon_bo = bond_orders.to_vec();
    let mut canon_fc = formal_charges.to_vec();

    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        if is_ring_bond[b_idx] && is_aromatic[u] && is_aromatic[v] {
            canon_bo[b_idx] = 4;
        }
    }

    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        adj[u].push((v, b_idx));
        adj[v].push((u, b_idx));
    }

    let mut resonance_groups: Vec<Vec<(usize, usize)>> = Vec::new();
    for center in 0..n_heavy {
        let z_c = atomic_numbers[center];
        if !matches!(z_c, 6 | 7 | 15 | 16) || adj[center].len() < 2 {
            continue;
        }
        let mut by_type: HashMap<(i32, usize), Vec<(usize, usize)>> = HashMap::new();
        for &(nb, b_idx) in &adj[center] {
            if is_ring_bond[b_idx] || adj[nb].len() != 1 {
                continue;
            }
            let z_nb = atomic_numbers[nb];
            if !matches!(z_nb, 7 | 8) {
                continue;
            }
            by_type
                .entry((z_nb, total_hs[nb]))
                .or_default()
                .push((nb, b_idx));
        }

        for ((z_nb, h_nb), mut group) in by_type {
            if group.len() < 2 {
                continue;
            }
            let has_double = group.iter().any(|&(_, b)| canon_bo[b] == 2);
            let has_single_neg = group
                .iter()
                .any(|&(nb, b)| canon_bo[b] == 1 && canon_fc[nb] < 0);
            let has_double_pos = group
                .iter()
                .any(|&(nb, b)| canon_bo[b] == 2 && canon_fc[nb] > 0);
            let is_res = (z_nb == 8 && h_nb == 0 && has_double && (has_single_neg || group.len() >= 2))
                || (z_nb == 7 && has_double && (has_double_pos || group.len() >= 2));
            if !is_res {
                continue;
            }
            group.sort_by_key(|&(nb, _)| nb);
            let mut orders: Vec<u8> = group.iter().map(|&(_, b)| canon_bo[b]).collect();
            orders.sort_unstable_by(|a, b| b.cmp(a));
            let mut charges: Vec<i32> = group.iter().map(|&(nb, _)| canon_fc[nb]).collect();
            if z_nb == 8 {
                charges.sort_unstable_by(|a, b| b.cmp(a));
            } else {
                charges.sort_unstable();
            }
            for (k, &(nb, b_idx)) in group.iter().enumerate() {
                canon_bo[b_idx] = orders[k];
                canon_fc[nb] = charges[k];
            }
            resonance_groups.push(group);
        }
    }

    (canon_bo, canon_fc, resonance_groups)
}

/// Computes a deterministic graph-canonical atom permutation `perm` (`perm[new_canon_idx] = old_idx`)
/// using Weisfeiler-Lehman (WL) color refinement + Individualization-Refinement (IR) with 3D spatial
/// distance/coordinate tie-breaking. Invariant to `Chem.RenumberAtoms`, bond-table ordering, and
/// Kekulé/resonance alternation.
pub fn compute_canonical_atom_permutation(
    atomic_numbers: &[i32],
    total_hs: &[usize],
    formal_charges: &[i32],
    bond_pairs: &[[usize; 2]],
    bond_orders: &[u8],
    coords_ref: &[[f64; 3]],
) -> Vec<usize> {
    let n = atomic_numbers.len();
    if n <= 1 {
        return (0..n).collect();
    }

    let (is_ring_bond, is_ring_atom, is_aromatic, _) = detect_rings_and_aromaticity(
        n,
        atomic_numbers,
        total_hs,
        formal_charges,
        bond_pairs,
        bond_orders,
    );
    let (_, _, resonance_groups) = canonicalize_aromatic_and_resonance_bonds(
        n,
        atomic_numbers,
        total_hs,
        formal_charges,
        &is_ring_bond,
        &is_aromatic,
        bond_pairs,
        bond_orders,
    );

    let mut in_res_group = vec![false; n];
    let mut res_charge_sum = vec![0_i32; n];
    let mut is_res_bond = vec![false; bond_pairs.len()];
    for grp in &resonance_groups {
        let q_sum: i32 = grp.iter().map(|&(nb, _)| formal_charges[nb]).sum();
        for &(nb, b_idx) in grp {
            in_res_group[nb] = true;
            res_charge_sum[nb] = q_sum;
            is_res_bond[b_idx] = true;
        }
    }

    let mut adj_canon: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        let c_bo = if is_ring_bond[b_idx] && is_aromatic[u] && is_aromatic[v] {
            4_u8
        } else if is_res_bond[b_idx] {
            5_u8
        } else {
            bond_orders[b_idx]
        };
        adj_canon[u].push((v, c_bo));
        adj_canon[v].push((u, c_bo));
    }

    // Initial vertex invariants (independent of atom and bond indices)
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct InitVertexKey {
        z: i32,
        deg: usize,
        h_cnt: usize,
        in_ring: u8,
        arom: u8,
        charge_key: i32,
        incident_bo: Vec<u8>,
    }

    let init_keys: Vec<InitVertexKey> = (0..n)
        .map(|i| {
            let mut inc: Vec<u8> = adj_canon[i].iter().map(|&(_, bo)| bo).collect();
            inc.sort_unstable();
            InitVertexKey {
                z: atomic_numbers[i],
                deg: adj_canon[i].len(),
                h_cnt: total_hs[i],
                in_ring: u8::from(is_ring_atom[i]),
                arom: u8::from(is_aromatic[i]),
                charge_key: if in_res_group[i] {
                    res_charge_sum[i]
                } else {
                    formal_charges[i]
                },
                incident_bo: inc,
            }
        })
        .collect();

    let mut unique_init = init_keys.clone();
    unique_init.sort();
    unique_init.dedup();
    let mut colors: Vec<usize> = init_keys
        .iter()
        .map(|k| unique_init.binary_search(k).unwrap_or(0))
        .collect();

    let wl_refine = |colors: &mut Vec<usize>| -> usize {
        let mut prev_num_colors = 0usize;
        for _ in 0..n {
            let sigs: Vec<(usize, Vec<(usize, u8)>)> = (0..n)
                .map(|i| {
                    let mut nbs: Vec<(usize, u8)> = adj_canon[i]
                        .iter()
                        .map(|&(nb, bo)| (colors[nb], bo))
                        .collect();
                    nbs.sort_unstable();
                    (colors[i], nbs)
                })
                .collect();
            let mut unique_sigs = sigs.clone();
            unique_sigs.sort();
            unique_sigs.dedup();
            let num_c = unique_sigs.len();
            for i in 0..n {
                colors[i] = unique_sigs.binary_search(&sigs[i]).unwrap_or(0);
            }
            if num_c == n || num_c == prev_num_colors {
                return num_c;
            }
            prev_num_colors = num_c;
        }
        prev_num_colors
    };

    let mut num_colors = wl_refine(&mut colors);

    // Compute molecular centroid for tie-breaking (sorted by bit pattern so summation is permutation-invariant)
    let mut sorted_pts = coords_ref.to_vec();
    sorted_pts.sort_by_key(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]);
    let mut com = [0.0_f64; 3];
    for p in &sorted_pts {
        com[0] += p[0] / (n as f64);
        com[1] += p[1] / (n as f64);
        com[2] += p[2] / (n as f64);
    }

    // Individualization-Refinement loop to break symmetry ties while preserving graph automorphisms
    // and SE(3) rigid-body invariance (independent of input atom numbering and lab axes).
    while num_colors < n {
        let mut counts = vec![0usize; n + 1];
        for &c in &colors {
            if c < counts.len() {
                counts[c] += 1;
            }
        }
        let Some(c_tie) = counts.iter().position(|&cnt| cnt > 1) else {
            break;
        };
        let tie_verts: Vec<usize> = (0..n).filter(|&v| colors[v] == c_tie).collect();
        if tie_verts.len() <= 1 {
            break;
        }

        let mut singletons: Vec<(usize, usize)> = (0..n)
            .filter(|&u| colors[u] < counts.len() && counts[colors[u]] == 1)
            .map(|u| (colors[u], u))
            .collect();
        singletons.sort_unstable_by_key(|&(sc, _)| sc);

        let dist3 = |a: [f64; 3], b: [f64; 3]| -> f64 {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };

        // Helper: evaluate an SE(3)-invariant scalar function f(v) on tie_verts and return
        // (min_vertex, gap_between_smallest_and_second_smallest).
        let eval_invariant_gap = |vals: &[(f64, usize)]| -> (usize, f64) {
            let mut sorted = vals.to_vec();
            sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let gap = if sorted.len() >= 2 {
                sorted[1].0 - sorted[0].0
            } else {
                0.0
            };
            (sorted[0].1, gap)
        };

        let mut chosen_v: Option<usize> = None;
        let mut best_fallback_v: Option<usize> = None;
        let mut best_fallback_gap = -1.0_f64;

        // 1. Check Euclidean distance to each singleton (in canonical singleton color order).
        // Skip equidistant singletons (e.g. parent atom where gap < 0.05 A due to V2000 1e-4 rounding).
        for &(_sc, su) in &singletons {
            let q = coords_ref[su];
            let vals: Vec<(f64, usize)> = tie_verts
                .iter()
                .map(|&v| (dist3(coords_ref[v], q), v))
                .collect();
            let (vmin, gap) = eval_invariant_gap(&vals);
            if gap > best_fallback_gap {
                best_fallback_gap = gap;
                best_fallback_v = Some(vmin);
            }
            if gap >= 0.05 {
                chosen_v = Some(vmin);
                break;
            }
        }

        // 2. Check Euclidean distance to molecular centroid `com`.
        if chosen_v.is_none() {
            let vals: Vec<(f64, usize)> = tie_verts
                .iter()
                .map(|&v| (dist3(coords_ref[v], com), v))
                .collect();
            let (vmin, gap) = eval_invariant_gap(&vals);
            if gap > best_fallback_gap {
                best_fallback_gap = gap;
                best_fallback_v = Some(vmin);
            }
            if gap >= 0.05 {
                chosen_v = Some(vmin);
            }
        }

        // 3. Construct an SE(3)-invariant chiral frame from singletons + com if needed.
        if chosen_v.is_none() && !singletons.is_empty() {
            let p0 = coords_ref[singletons[0].1];
            let mut ref_pts: Vec<[f64; 3]> = singletons.iter().skip(1).map(|&(_, u)| coords_ref[u]).collect();
            ref_pts.push(com);
            let mut e1 = None;
            for &pt in &ref_pts {
                let d = [pt[0] - p0[0], pt[1] - p0[1], pt[2] - p0[2]];
                let nm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if nm >= 0.10 {
                    e1 = Some([d[0] / nm, d[1] / nm, d[2] / nm]);
                    break;
                }
            }
            if let Some(ax1) = e1 {
                for &pt in &ref_pts {
                    let d = [pt[0] - p0[0], pt[1] - p0[1], pt[2] - p0[2]];
                    let proj = d[0] * ax1[0] + d[1] * ax1[1] + d[2] * ax1[2];
                    let perp = [d[0] - proj * ax1[0], d[1] - proj * ax1[1], d[2] - proj * ax1[2]];
                    let nm2 = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
                    if nm2 >= 0.10 {
                        let ax2 = [perp[0] / nm2, perp[1] / nm2, perp[2] / nm2];
                        let ax3 = [
                            ax1[1] * ax2[2] - ax1[2] * ax2[1],
                            ax1[2] * ax2[0] - ax1[0] * ax2[2],
                            ax1[0] * ax2[1] - ax1[1] * ax2[0],
                        ];
                        for axis in [ax3, ax2, ax1] {
                            let vals: Vec<(f64, usize)> = tie_verts
                                .iter()
                                .map(|&v| {
                                    let rel = [
                                        coords_ref[v][0] - p0[0],
                                        coords_ref[v][1] - p0[1],
                                        coords_ref[v][2] - p0[2],
                                    ];
                                    let dot = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
                                    (dot, v)
                                })
                                .collect();
                            let (vmin, gap) = eval_invariant_gap(&vals);
                            if gap > best_fallback_gap {
                                best_fallback_gap = gap;
                                best_fallback_v = Some(vmin);
                            }
                            if gap >= 0.05 {
                                chosen_v = Some(vmin);
                                break;
                            }
                        }
                        break;
                    }
                }
            }
        }

        let Some(v_star) = chosen_v.or(best_fallback_v).or_else(|| tie_verts.first().copied()) else {
            break;
        };
        for u in 0..n {
            if colors[u] > c_tie || (colors[u] == c_tie && u != v_star) {
                colors[u] += 1;
            }
        }
        num_colors = wl_refine(&mut colors);
    }

    // Build final permutation perm[new_canon_idx] = old_idx
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&old_i| colors[old_i]);
    order
}

/// Loads a ligand from a V2000 or V3000 `.sdf` file and builds its complete `MoleculeTopology`.
pub fn load_ligand_from_sdf<P: AsRef<Path>>(sdf_path: P) -> Result<MoleculeTopology, String> {
    load_ligand_from_sdf_inner(sdf_path, true)
}

fn load_ligand_from_sdf_inner<P: AsRef<Path>>(
    sdf_path: P,
    allow_conformer_relax: bool,
) -> Result<MoleculeTopology, String> {
    let content = fs::read_to_string(sdf_path.as_ref())
        .map_err(|e| format!("Failed to read SDF {:?}: {}", sdf_path.as_ref(), e))?;
    let (raw_atoms, raw_bonds) = parse_sdf_raw(&content)?;

    let mut heavy_map: Vec<Option<usize>> = vec![None; raw_atoms.len()];
    let mut coords_ref = Vec::new();
    let mut atomic_numbers = Vec::new();
    let mut formal_charges = Vec::new();
    let mut chiral_cfgs = Vec::new();

    for (raw_idx, atom) in raw_atoms.iter().enumerate() {
        if atom.z > 1 {
            let h_idx = coords_ref.len();
            heavy_map[raw_idx] = Some(h_idx);
            coords_ref.push(atom.pos);
            atomic_numbers.push(atom.z);
            formal_charges.push(atom.formal_charge);
            chiral_cfgs.push(atom.chiral_cfg);
        }
    }

    let n_heavy = coords_ref.len();
    if n_heavy == 0 {
        return Err(format!("No heavy atoms found in {:?}", sdf_path.as_ref()));
    }

    let mut explicit_hs = vec![0_usize; n_heavy];
    let mut bond_pairs = Vec::new();
    let mut bond_orders = Vec::new();
    let mut has_stereo_bond = vec![false; n_heavy];

    for b in &raw_bonds {
        match (heavy_map[b.u], heavy_map[b.v]) {
            (Some(hu), Some(hv)) => {
                bond_pairs.push([hu, hv]);
                bond_orders.push(b.order);
                if b.stereo_cfg != 0 {
                    has_stereo_bond[hu] = true;
                }
            }
            (Some(hu), None) => {
                explicit_hs[hu] += 1;
                if b.stereo_cfg != 0 {
                    has_stereo_bond[hu] = true;
                }
            }
            (None, Some(hv)) => {
                explicit_hs[hv] += 1;
                if b.stereo_cfg != 0 {
                    has_stereo_bond[hv] = true;
                }
            }
            (None, None) => {}
        }
    }

    let mut adj_init: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        let ord = bond_orders[b_idx];
        adj_init[u].push((v, ord));
        adj_init[v].push((u, ord));
    }

    // Unified per-atom hydrogen count supporting full explicit H, zero explicit H, and partial explicit H
    let mut total_hs = vec![0_usize; n_heavy];
    for i in 0..n_heavy {
        let n_arom = adj_init[i].iter().filter(|&&(_, ord)| ord == 4).count() as i32;
        let non_arom_bo: i32 = adj_init[i]
            .iter()
            .filter(|&&(_, ord)| ord != 4)
            .map(|&(_, ord)| ord as i32)
            .sum();
        let arom_bo = match n_arom {
            0 => 0,
            1 => 2,
            2 => 3,
            _ => 4,
        };
        let bo_sum = non_arom_bo + arom_bo;
        let std_val = match atomic_numbers[i] {
            6 => 4,
            7 => 3,
            8 => 2,
            9 | 17 | 35 | 53 => 1,
            15 => {
                if bo_sum <= 3 {
                    3
                } else {
                    5
                }
            }
            16 => 2,
            _ => 0,
        };
        let implicit_h =
            (std_val + formal_charges[i] - bo_sum - (explicit_hs[i] as i32)).max(0) as usize;
        total_hs[i] = explicit_hs[i] + implicit_h;
    }

    // Preserve original SDF heavy-atom bond table & formal charges for faithful V2000 serialization
    let orig_bond_pairs = bond_pairs.clone();
    let orig_bond_orders = bond_orders.clone();
    let orig_formal_charges = formal_charges.clone();

    // Canonicalize heavy-atom order and bond order so all downstream physics & trees are invariant to Chem.RenumberAtoms
    let orig_atom_indices = compute_canonical_atom_permutation(
        &atomic_numbers,
        &total_hs,
        &formal_charges,
        &bond_pairs,
        &bond_orders,
        &coords_ref,
    );
    let mut inv_perm = vec![0usize; n_heavy];
    for (new_idx, &old_idx) in orig_atom_indices.iter().enumerate() {
        inv_perm[old_idx] = new_idx;
    }

    coords_ref = orig_atom_indices.iter().map(|&i| coords_ref[i]).collect();
    atomic_numbers = orig_atom_indices
        .iter()
        .map(|&i| atomic_numbers[i])
        .collect();
    formal_charges = orig_atom_indices
        .iter()
        .map(|&i| formal_charges[i])
        .collect();
    chiral_cfgs = orig_atom_indices.iter().map(|&i| chiral_cfgs[i]).collect();
    total_hs = orig_atom_indices.iter().map(|&i| total_hs[i]).collect();
    has_stereo_bond = orig_atom_indices
        .iter()
        .map(|&i| has_stereo_bond[i])
        .collect();

    let mut canon_bonds_with_order: Vec<([usize; 2], u8)> = bond_pairs
        .iter()
        .zip(bond_orders.iter())
        .map(|(&[u, v], &ord)| {
            let nu = inv_perm[u];
            let nv = inv_perm[v];
            ([nu.min(nv), nu.max(nv)], ord)
        })
        .collect();
    canon_bonds_with_order.sort_by_key(|&(pair, _)| (pair[0], pair[1]));
    bond_pairs = canon_bonds_with_order.iter().map(|&(p, _)| p).collect();
    bond_orders = canon_bonds_with_order.iter().map(|&(_, o)| o).collect();

    let (is_ring_bond, _is_ring_atom, is_aromatic, mut aromatic_rings) =
        detect_rings_and_aromaticity(
            n_heavy,
            &atomic_numbers,
            &total_hs,
            &formal_charges,
            &bond_pairs,
            &bond_orders,
        );

    // Canonicalize each aromatic ring's cyclic vertex order and sort rings deterministically
    for ring in &mut aromatic_rings {
        let len = ring.atom_indices.len();
        if len >= 3 {
            if let Some((min_pos, _)) = ring
                .atom_indices
                .iter()
                .enumerate()
                .min_by_key(|&(_, &idx)| idx)
            {
                ring.atom_indices.rotate_left(min_pos);
            }
            if ring.atom_indices[1] > ring.atom_indices[len - 1] {
                ring.atom_indices[1..].reverse();
            }
        }
    }
    aromatic_rings.sort_by(|a, b| a.atom_indices.cmp(&b.atom_indices));

    let (canon_bond_orders, canon_formal_charges, resonance_groups) =
        canonicalize_aromatic_and_resonance_bonds(
            n_heavy,
            &atomic_numbers,
            &total_hs,
            &formal_charges,
            &is_ring_bond,
            &is_aromatic,
            &bond_pairs,
            &bond_orders,
        );
    bond_orders = canon_bond_orders;
    formal_charges = canon_formal_charges;

    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_heavy];
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        let ord = bond_orders[b_idx];
        adj[u].push((v, ord));
        adj[v].push((u, ord));
    }
    for nbs in &mut adj {
        nbs.sort_by_key(|&(nb, _)| nb);
    }

    let mut has_triple = vec![false; n_heavy];
    let mut is_c_eq_o = vec![false; n_heavy];
    for i in 0..n_heavy {
        has_triple[i] = adj[i].iter().any(|&(_, ord)| ord == 3);
        if atomic_numbers[i] == 6 {
            is_c_eq_o[i] = adj[i]
                .iter()
                .any(|&(nb, ord)| ord == 2 && atomic_numbers[nb] == 8);
        }
    }
    let mut is_n_c_eq_o = vec![false; n_heavy];
    for i in 0..n_heavy {
        if atomic_numbers[i] == 7 && (adj[i].len() + total_hs[i]) == 3 {
            is_n_c_eq_o[i] = adj[i]
                .iter()
                .any(|&(nb, ord)| (ord == 1 || ord == 4) && is_c_eq_o[nb]);
        }
    }

    let vdw_radii: Vec<f64> = atomic_numbers.iter().map(|&z| vinardo_vdw_radius(z)).collect();
    let bondi_radii: Vec<f64> = atomic_numbers.iter().map(|&z| bondi_vdw_radius(z)).collect();
    let mut is_donor = vec![false; n_heavy];
    let mut is_acceptor = vec![false; n_heavy];
    let mut is_hydrophobic = vec![false; n_heavy];
    let mut is_metal = vec![false; n_heavy];
    let mut is_halogen = vec![false; n_heavy];
    let mut is_cationic = vec![false; n_heavy];
    let mut hybridization = vec![3_u8; n_heavy];

    for i in 0..n_heavy {
        let z = atomic_numbers[i];
        is_metal[i] = is_metal_atomic_number(z);
        is_halogen[i] = matches!(z, 9 | 17 | 35 | 53);
        is_donor[i] = matches!(z, 7 | 8 | 16) && total_hs[i] > 0;

        let is_pyrrole_like_n = z == 7
            && is_aromatic[i]
            && (total_hs[i] > 0 || adj[i].len() >= 3 || formal_charges[i] > 0);
        let is_divalent_s_acc =
            z == 16 && formal_charges[i] <= 0 && (adj[i].len() + total_hs[i]) <= 2 && !is_aromatic[i];

        is_acceptor[i] = if z == 7 {
            formal_charges[i] <= 0
                && !is_n_c_eq_o[i]
                && !is_pyrrole_like_n
                && (adj[i].len() + total_hs[i]) <= 3
        } else if z == 8 {
            formal_charges[i] <= 0
        } else {
            is_divalent_s_acc
        };

        if is_halogen[i] {
            is_hydrophobic[i] = true;
        } else if z == 6 {
            let has_polar_nb = adj[i]
                .iter()
                .any(|&(nb, _)| matches!(atomic_numbers[nb], 7 | 8 | 9 | 15 | 16));
            is_hydrophobic[i] = !has_polar_nb;
        }

        let any_triple = has_triple[i];
        let any_double =
            adj[i].iter().any(|&(_, ord)| ord == 2 || ord == 4) || is_aromatic[i] || is_n_c_eq_o[i];
        hybridization[i] = if any_triple {
            1
        } else if any_double {
            2
        } else {
            3
        };

        let basic_sp3_amine = z == 7
            && formal_charges[i] == 0
            && !is_aromatic[i]
            && hybridization[i] == 3
            && total_hs[i] >= 1
            && !is_n_c_eq_o[i]
            && adj[i]
                .iter()
                .all(|&(nb, _)| atomic_numbers[nb] == 6 && !is_c_eq_o[nb]);
        is_cationic[i] = formal_charges[i] > 0 || basic_sp3_amine;
    }

    let (mut atomic_logp, mut partial_charges) = compute_crippen_and_gasteiger(
        n_heavy,
        &atomic_numbers,
        &total_hs,
        &formal_charges,
        &is_aromatic,
        &bond_pairs,
        &bond_orders,
    );

    // Symmetrize partial charges, logP, and H-bond flags across equivalent terminal resonance atoms
    for group in &resonance_groups {
        let m = group.len() as f64;
        let mean_q: f64 = group.iter().map(|&(nb, _)| partial_charges[nb]).sum::<f64>() / m;
        let mean_logp: f64 = group.iter().map(|&(nb, _)| atomic_logp[nb]).sum::<f64>() / m;
        let any_acc = group.iter().any(|&(nb, _)| is_acceptor[nb]);
        let any_don = group.iter().any(|&(nb, _)| is_donor[nb]);
        let any_cat = group.iter().any(|&(nb, _)| is_cationic[nb]);
        for &(nb, _) in group {
            partial_charges[nb] = mean_q;
            atomic_logp[nb] = mean_logp;
            is_acceptor[nb] = any_acc;
            is_donor[nb] = any_don;
            is_cationic[nb] = any_cat;
        }
    }

    let mut candidate_rot_bonds = Vec::new();
    for (b_idx, &[u, v]) in bond_pairs.iter().enumerate() {
        let ord = bond_orders[b_idx];
        if ord != 1 || is_ring_bond[b_idx] {
            continue;
        }
        if adj[u].len() <= 1 || adj[v].len() <= 1 || has_triple[u] || has_triple[v] {
            continue;
        }
        let is_amide_bond = (is_c_eq_o[u] && is_n_c_eq_o[v]) || (is_c_eq_o[v] && is_n_c_eq_o[u]);
        if is_amide_bond {
            continue;
        }
        candidate_rot_bonds.push([u, v]);
    }

    let (rotatable_bonds, nonbonded_pairs, topo_dist) = build_kinematic_torsion_tree(
        n_heavy,
        &bond_pairs,
        &candidate_rot_bonds,
        &is_aromatic,
    );

    let mut chiral_quads = Vec::new();
    for i in 0..n_heavy {
        if (chiral_cfgs[i] != 0 || has_stereo_bond[i]) && adj[i].len() >= 3 {
            chiral_quads.push([i, adj[i][0].0, adj[i][1].0, adj[i][2].0]);
        }
    }

    let mut topo = MoleculeTopology {
        coords_ref,
        atomic_numbers,
        vdw_radii,
        bondi_radii,
        is_donor,
        is_acceptor,
        is_hydrophobic,
        is_aromatic,
        is_metal,
        is_halogen,
        is_cationic,
        aromatic_rings,
        hybridization,
        formal_charges,
        atomic_logp,
        partial_charges,
        rotatable_bonds,
        nonbonded_pairs,
        bond_pairs,
        bond_orders,
        chiral_quads,
        topo_dist,
        residue_ids: vec![0_usize; n_heavy],
        is_polar_sidechain: vec![false; n_heavy],
        orig_atom_indices,
        orig_bond_pairs,
        orig_bond_orders,
        orig_formal_charges,
        outer_coords_ref: Vec::new(),
        outer_bondi_radii: Vec::new(),
        outer_is_metal: Vec::new(),
    };
    if allow_conformer_relax {
        if topo.min_rel_intra_vdw(&topo.coords_ref) < 0.65 {
            topo.reset_rotatable_torsions_to_canonical_trans();
        }
        topo.canonicalize_ligand_coords_pca();
    }
    Ok(topo)
}

/// Loads a crystal reference ligand from a V2000 or V3000 `.sdf` file while preserving its
/// exact pocket-frame 3D coordinates for in-place heavy-atom RMSD evaluation.
pub fn load_crystal_from_sdf<P: AsRef<Path>>(sdf_path: P) -> Result<MoleculeTopology, String> {
    load_ligand_from_sdf_inner(sdf_path, false)
}

/// Writes ranked ligand poses and scores to a V2000 multi-pose `.sdf` file.
pub fn write_poses_to_sdf<P: AsRef<Path>>(
    path: P,
    ligand: &MoleculeTopology,
    poses: &[Vec<[f64; 3]>],
    energies: &[f64],
) -> Result<(), String> {
    write_poses_to_sdf_with_rerank(path, ligand, poses, energies, None)
}

/// Writes ranked ligand poses, trajectory energies (`KITE3_SCORE`), and pool reranker scores
/// (`KITE3_RERANK_SCORE`) to a V2000 multi-pose `.sdf` file, mapping coordinates back to the
/// original input SDF heavy-atom order and Kekulé bond table.
pub fn write_poses_to_sdf_with_rerank<P: AsRef<Path>>(
    path: P,
    ligand: &MoleculeTopology,
    poses: &[Vec<[f64; 3]>],
    energies: &[f64],
    rerank_scores: Option<&[f64]>,
) -> Result<(), String> {
    write_poses_to_sdf_with_affinity(path, ligand, poses, energies, rerank_scores, None, None)
}

/// Writes ranked ligand poses, trajectory energies (`KITE3_SCORE`), pool reranker scores
/// (`KITE3_RERANK_SCORE`), and physical affinity head predictions (`KITE3_AFFINITY_DG_KCAL`,
/// `KITE3_PREDICTED_PKD`, `KITE3_CONGENERIC_RANK_DG`) to a V2000 multi-pose `.sdf` file.
pub fn write_poses_to_sdf_with_affinity<P: AsRef<Path>>(
    path: P,
    ligand: &MoleculeTopology,
    poses: &[Vec<[f64; 3]>],
    energies: &[f64],
    rerank_scores: Option<&[f64]>,
    affinity_dg_kcal: Option<&[f64]>,
    congeneric_dg_kcal: Option<&[f64]>,
) -> Result<(), String> {
    let mut out = String::new();
    let n_atoms = ligand.num_atoms();

    // Map original SDF atom index -> canonical index in `ligand`/`pose`
    let mut canon_of_orig = vec![0usize; n_atoms];
    if ligand.orig_atom_indices.len() == n_atoms {
        for (canon_i, &orig_i) in ligand.orig_atom_indices.iter().enumerate() {
            if orig_i < n_atoms {
                canon_of_orig[orig_i] = canon_i;
            }
        }
    } else {
        for i in 0..n_atoms {
            canon_of_orig[i] = i;
        }
    }

    let use_orig_bonds = !ligand.orig_bond_pairs.is_empty()
        && ligand.orig_bond_pairs.len() == ligand.orig_bond_orders.len();
    let active_bonds = if use_orig_bonds {
        &ligand.orig_bond_pairs
    } else {
        &ligand.bond_pairs
    };
    let active_orders = if use_orig_bonds {
        &ligand.orig_bond_orders
    } else {
        &ligand.bond_orders
    };
    let n_bonds = active_bonds.len();

    for (pose_idx, pose) in poses.iter().enumerate() {
        let score = energies.get(pose_idx).copied().unwrap_or(0.0);
        let rerank = rerank_scores
            .and_then(|rr| rr.get(pose_idx).copied())
            .unwrap_or(score);
        out.push_str(&format!("KITE3_Pose_{}\n", pose_idx + 1));
        out.push_str("  KITE3_RS          3D\n\n");
        out.push_str(&format!(
            "{:3}{:3}  0  0  0  0  0  0  0  0999 V2000\n",
            n_atoms, n_bonds
        ));
        for orig_i in 0..n_atoms {
            let canon_i = canon_of_orig[orig_i];
            let p = pose[canon_i];
            let sym = z_to_element(ligand.atomic_numbers[canon_i]);
            out.push_str(&format!(
                "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
                p[0], p[1], p[2], sym
            ));
        }
        for (b_idx, &[u, v]) in active_bonds.iter().enumerate() {
            let ord = active_orders.get(b_idx).copied().unwrap_or(1);
            let ord_v2000 = if ord == 4 { 1 } else { ord };
            out.push_str(&format!(
                "{:3}{:3}{:3}  0  0  0  0\n",
                u + 1,
                v + 1,
                ord_v2000
            ));
        }
        let charged: Vec<(usize, i32)> = if ligand.orig_formal_charges.len() == n_atoms {
            ligand
                .orig_formal_charges
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, q)| q != 0)
                .collect()
        } else {
            (0..n_atoms)
                .map(|orig_i| (orig_i, ligand.formal_charges[canon_of_orig[orig_i]]))
                .filter(|&(_, q)| q != 0)
                .collect()
        };
        for chunk in charged.chunks(8) {
            out.push_str(&format!("M  CHG{:3}", chunk.len()));
            for &(idx, q) in chunk {
                out.push_str(&format!(" {:3} {:3}", idx + 1, q));
            }
            out.push('\n');
        }
        out.push_str("M  END\n");
        out.push_str(">  <KITE3_SCORE>\n");
        out.push_str(&format!("{:.4}\n\n", score));
        out.push_str(">  <KITE3_RERANK_SCORE>\n");
        out.push_str(&format!("{:.4}\n\n", rerank));
        if let Some(aff_dg) = affinity_dg_kcal.and_then(|a| a.get(pose_idx).copied()) {
            let pkd = (-aff_dg / 1.364).clamp(0.0, 16.0);
            let cong_dg = congeneric_dg_kcal
                .and_then(|c| c.get(pose_idx).copied())
                .unwrap_or(aff_dg);
            out.push_str(">  <KITE3_AFFINITY_DG_KCAL>\n");
            out.push_str(&format!("{:.4}\n\n", aff_dg));
            out.push_str(">  <KITE3_PREDICTED_PKD>\n");
            out.push_str(&format!("{:.4}\n\n", pkd));
            out.push_str(">  <KITE3_CONGENERIC_RANK_DG>\n");
            out.push_str(&format!("{:.4}\n\n", cong_dg));
        }
        out.push_str("$$$$\n");
    }

    if let Some(parent) = path.as_ref().parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path.as_ref(), out)
        .map_err(|e| format!("Failed to write output SDF {:?}: {}", path.as_ref(), e))
}

/// Writes a complete protein-ligand complex `.pdb` file combining all receptor `ATOM`/`HETATM`
/// lines from `receptor_pdb_path` with the docked ligand `HETATM` (`resName = LIG`, `chain = L`)
/// and `CONECT` records for direct visualization in PyMOL, ChimeraX, Discovery Studio, or VMD.
pub fn write_complex_to_pdb<P1: AsRef<Path>, P2: AsRef<Path>>(
    out_pdb_path: P1,
    receptor_pdb_path: P2,
    ligand: &MoleculeTopology,
    pose_coords: &[[f64; 3]],
    score_kcal: f64,
) -> Result<(), String> {
    let rec_text = fs::read_to_string(receptor_pdb_path.as_ref()).map_err(|e| {
        format!(
            "Failed to read receptor file {:?}: {}",
            receptor_pdb_path.as_ref(),
            e
        )
    })?;

    let mut out = String::with_capacity(rec_text.len() + 4096);
    out.push_str(&format!(
        "REMARK   1 KITE3 DOCKED PROTEIN-LIGAND COMPLEX (TOP-1 SCORE: {:.3} KCAL/MOL)\n",
        score_kcal
    ));

    let mut max_serial: usize = 0;
    for line in rec_text.lines() {
        let trimmed = line.trim_end();
        if trimmed.starts_with("END")
            || trimmed.starts_with("ROOT")
            || trimmed.starts_with("ENDROOT")
            || trimmed.starts_with("BRANCH")
            || trimmed.starts_with("ENDBRANCH")
            || trimmed.starts_with("TORSDOF")
        {
            continue;
        }
        if trimmed.starts_with("ATOM  ") || trimmed.starts_with("HETATM") {
            if trimmed.len() >= 11 {
                if let Ok(s) = trimmed[6..11].trim().parse::<usize>() {
                    if s > max_serial {
                        max_serial = s;
                    }
                }
            }
            let clean_line = if trimmed.len() > 66 {
                &trimmed[..66]
            } else {
                trimmed
            };
            out.push_str(clean_line);
            out.push('\n');
        } else if trimmed.starts_with("TER") {
            out.push_str("TER\n");
        }
    }
    out.push_str("TER\n");

    let n_atoms = pose_coords.len().min(ligand.num_atoms());
    let mut canon_of_orig = vec![0usize; n_atoms];
    if ligand.orig_atom_indices.len() == n_atoms {
        for (canon_i, &orig_i) in ligand.orig_atom_indices.iter().enumerate() {
            if orig_i < n_atoms {
                canon_of_orig[orig_i] = canon_i;
            }
        }
    } else {
        for i in 0..n_atoms {
            canon_of_orig[i] = i;
        }
    }

    let base_serial = max_serial + 1;
    let mut elem_counts = HashMap::<&str, usize>::new();
    for orig_i in 0..n_atoms {
        let canon_i = canon_of_orig[orig_i];
        let p = pose_coords[canon_i];
        let serial = base_serial + orig_i;
        let sym = z_to_element(ligand.atomic_numbers[canon_i]);
        let cnt = elem_counts.entry(sym).or_insert(0);
        *cnt += 1;
        let atom_label = format!("{}{}", sym, *cnt);
        let atom_field = if atom_label.len() < 4 {
            format!(" {:<3}", atom_label)
        } else {
            format!("{:<4}", &atom_label[..4])
        };
        out.push_str(&format!(
            "HETATM{:5} {} LIG L   1    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}\n",
            serial % 100000,
            atom_field,
            p[0],
            p[1],
            p[2],
            sym
        ));
    }

    let active_bonds = if !ligand.orig_bond_pairs.is_empty() {
        &ligand.orig_bond_pairs
    } else {
        &ligand.bond_pairs
    };
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    for &[u, v] in active_bonds {
        if u < n_atoms && v < n_atoms {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    for u in 0..n_atoms {
        if adj[u].is_empty() {
            continue;
        }
        out.push_str(&format!("CONECT{:5}", (base_serial + u) % 100000));
        for &v in adj[u].iter().take(4) {
            out.push_str(&format!("{:5}", (base_serial + v) % 100000));
        }
        out.push('\n');
    }
    out.push_str("END\n");

    if let Some(parent) = out_pdb_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_pdb_path.as_ref(), out)
        .map_err(|e| format!("Failed to write complex PDB {:?}: {}", out_pdb_path.as_ref(), e))
}

/// Explicit machine-readable failure reasons for strict symmetry-corrected heavy-atom RMSD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrictRmsdError {
    EmptyInput,
    NaNCoordinate,
    AtomCountMismatch {
        pred_len: usize,
        ref_len: usize,
        query_atoms: usize,
        ref_atoms: usize,
    },
    BondCountMismatch {
        query_bonds: usize,
        ref_bonds: usize,
    },
    FormalChargeMismatch {
        query_total_charge: i32,
        ref_total_charge: i32,
    },
    NoGraphIsomorphism,
    StereochemistryMismatch,
    MappingCapExceeded {
        visited: usize,
        cap: usize,
    },
}

impl StrictRmsdError {
    pub fn status_code(&self) -> &'static str {
        match self {
            StrictRmsdError::EmptyInput => "ERR_EMPTY_INPUT",
            StrictRmsdError::NaNCoordinate => "ERR_NAN_COORDINATE",
            StrictRmsdError::AtomCountMismatch { .. } => "ERR_ATOM_COUNT_MISMATCH",
            StrictRmsdError::BondCountMismatch { .. } => "ERR_BOND_COUNT_MISMATCH",
            StrictRmsdError::FormalChargeMismatch { .. } => "ERR_FORMAL_CHARGE_MISMATCH",
            StrictRmsdError::NoGraphIsomorphism => "ERR_NO_GRAPH_ISOMORPHISM",
            StrictRmsdError::StereochemistryMismatch => "ERR_STEREOCHEMISTRY_MISMATCH",
            StrictRmsdError::MappingCapExceeded { .. } => "ERR_MAPPING_CAP_EXCEEDED",
        }
    }
}

/// Computes exact in-place heavy-atom RMSD (without superposition!) between `pred_coords`
/// (ordered according to `query_topo`) and `ref_coords` (ordered according to `ref_topo`),
/// accounting for arbitrary atom index permutations and molecular graph automorphisms.
/// Returns `f64::NAN` on graph/atom-count mismatch (never falls back to identity RMSD).
pub fn compute_symmetry_rmsd(
    pred_coords: &[[f64; 3]],
    query_topo: &MoleculeTopology,
    ref_coords: &[[f64; 3]],
    ref_topo: &MoleculeTopology,
) -> f64 {
    compute_symmetry_rmsd_impl(pred_coords, query_topo, ref_coords, ref_topo, false, 1_000_000)
        .unwrap_or(f64::NAN)
}

/// Computes strict in-place symmetry-corrected heavy-atom RMSD enforcing element, connectivity,
/// bond order, aromaticity, formal charge, protonation/donor state, and 3D tetrahedral (R/S),
/// coupled ring cis/trans, and double-bond (E/Z) stereochemistry.
/// Returns `f64::NAN` on any mismatch (never falls back to relaxed or identity RMSD).
pub fn compute_strict_symmetry_rmsd(
    pred_coords: &[[f64; 3]],
    query_topo: &MoleculeTopology,
    ref_coords: &[[f64; 3]],
    ref_topo: &MoleculeTopology,
) -> f64 {
    compute_strict_symmetry_rmsd_checked(pred_coords, query_topo, ref_coords, ref_topo)
        .unwrap_or(f64::NAN)
}

/// Checked version of `compute_strict_symmetry_rmsd` returning an explicit `StrictRmsdError`
/// on atom/bond/charge/graph/stereochemistry mismatch or search cap exhaustion.
pub fn compute_strict_symmetry_rmsd_checked(
    pred_coords: &[[f64; 3]],
    query_topo: &MoleculeTopology,
    ref_coords: &[[f64; 3]],
    ref_topo: &MoleculeTopology,
) -> Result<f64, StrictRmsdError> {
    compute_symmetry_rmsd_impl(pred_coords, query_topo, ref_coords, ref_topo, true, 1_000_000)
}

/// Checked strict symmetry RMSD with a caller-specified branch-and-bound node visit cap.
pub fn compute_strict_symmetry_rmsd_with_cap(
    pred_coords: &[[f64; 3]],
    query_topo: &MoleculeTopology,
    ref_coords: &[[f64; 3]],
    ref_topo: &MoleculeTopology,
    max_nodes: usize,
) -> Result<f64, StrictRmsdError> {
    compute_symmetry_rmsd_impl(pred_coords, query_topo, ref_coords, ref_topo, true, max_nodes)
}

fn build_resonance_aware_bond_matrix(topo: &MoleculeTopology) -> Vec<Vec<u8>> {
    let n = topo.num_atoms();
    let mut mat = vec![vec![0_u8; n]; n];
    let mut deg = vec![0usize; n];
    for &[u, v] in &topo.bond_pairs {
        if u < n && v < n {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    for (b_idx, &[u, v]) in topo.bond_pairs.iter().enumerate() {
        if u >= n || v >= n {
            continue;
        }
        let ord = topo.bond_orders.get(b_idx).copied().unwrap_or(1);
        let c_bo = if topo.is_aromatic.get(u).copied().unwrap_or(false)
            && topo.is_aromatic.get(v).copied().unwrap_or(false)
        {
            4_u8
        } else {
            ord
        };
        mat[u][v] = c_bo;
        mat[v][u] = c_bo;
    }
    // Mark terminal resonance bonds (deprotonated carboxylate, nitro, sulfonate, phosphonate,
    // symmetric amidinium/guanidinium) as type 5 without conflating protonated -COOH with -COO-.
    for c in 0..n {
        let zc = topo.atomic_numbers.get(c).copied().unwrap_or(0);
        if !matches!(zc, 6 | 7 | 15 | 16) || deg[c] < 2 {
            continue;
        }
        for target_z in [7_i32, 8_i32] {
            let mut term_nbs = Vec::new();
            let mut has_dbl = false;
            for nb in 0..n {
                if mat[c][nb] > 0 && deg[nb] == 1 && topo.atomic_numbers[nb] == target_z {
                    let is_don = topo.is_donor.get(nb).copied().unwrap_or(false);
                    // Terminal oxygen in resonance group must be deprotonated (!is_donor)
                    if target_z == 8 && is_don {
                        continue;
                    }
                    if mat[c][nb] >= 2 {
                        has_dbl = true;
                    }
                    term_nbs.push(nb);
                }
            }
            if term_nbs.len() >= 2 && has_dbl {
                if target_z == 7 {
                    let first_don = topo.is_donor.get(term_nbs[0]).copied().unwrap_or(false);
                    if !term_nbs
                        .iter()
                        .all(|&nb| topo.is_donor.get(nb).copied().unwrap_or(false) == first_don)
                    {
                        continue;
                    }
                }
                for nb in term_nbs {
                    mat[c][nb] = 5;
                    mat[nb][c] = 5;
                }
            }
        }
    }
    mat
}

fn exact_leaf_perm_min_cost_with_perm(
    idx: usize,
    k: usize,
    cur_cost: f64,
    best_cost: &mut f64,
    used: &mut [bool; 6],
    cur_perm: &mut [usize; 6],
    best_perm: &mut [usize; 6],
    cost_matrix: &[[f64; 6]; 6],
) {
    if cur_cost >= *best_cost {
        return;
    }
    if idx == k {
        *best_cost = cur_cost;
        *best_perm = *cur_perm;
        return;
    }
    for j in 0..k {
        if !used[j] {
            let c = cost_matrix[idx][j];
            if c.is_finite() && cur_cost + c < *best_cost {
                used[j] = true;
                cur_perm[idx] = j;
                exact_leaf_perm_min_cost_with_perm(
                    idx + 1,
                    k,
                    cur_cost + c,
                    best_cost,
                    used,
                    cur_perm,
                    best_perm,
                    cost_matrix,
                );
                used[j] = false;
            }
        }
    }
}

fn signed_tetrahedral_volume(p_center: [f64; 3], nbs: &[[f64; 3]]) -> f64 {
    let (a, b, c) = if nbs.len() >= 4 {
        (
            [
                nbs[0][0] - nbs[3][0],
                nbs[0][1] - nbs[3][1],
                nbs[0][2] - nbs[3][2],
            ],
            [
                nbs[1][0] - nbs[3][0],
                nbs[1][1] - nbs[3][1],
                nbs[1][2] - nbs[3][2],
            ],
            [
                nbs[2][0] - nbs[3][0],
                nbs[2][1] - nbs[3][1],
                nbs[2][2] - nbs[3][2],
            ],
        )
    } else if nbs.len() == 3 {
        (
            [
                nbs[0][0] - p_center[0],
                nbs[0][1] - p_center[1],
                nbs[0][2] - p_center[2],
            ],
            [
                nbs[1][0] - p_center[0],
                nbs[1][1] - p_center[1],
                nbs[1][2] - p_center[2],
            ],
            [
                nbs[2][0] - p_center[0],
                nbs[2][1] - p_center[1],
                nbs[2][2] - p_center[2],
            ],
        )
    } else {
        return 0.0;
    };
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn double_bond_dihedral_cos(p_a: [f64; 3], p_u: [f64; 3], p_w: [f64; 3], p_d: [f64; 3]) -> f64 {
    let b1 = [p_u[0] - p_a[0], p_u[1] - p_a[1], p_u[2] - p_a[2]];
    let b2 = [p_w[0] - p_u[0], p_w[1] - p_u[1], p_w[2] - p_u[2]];
    let b3 = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
    let n1 = [
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    ];
    let n2 = [
        b2[1] * b3[2] - b2[2] * b3[1],
        b2[2] * b3[0] - b2[0] * b3[2],
        b2[0] * b3[1] - b2[1] * b3[0],
    ];
    let nm1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]).sqrt();
    let nm2 = (n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2]).sqrt();
    if nm1 < 1e-6 || nm2 < 1e-6 {
        return 0.0;
    }
    (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]) / (nm1 * nm2)
}

fn compute_symmetry_rmsd_impl(
    pred_coords: &[[f64; 3]],
    query_topo: &MoleculeTopology,
    ref_coords: &[[f64; 3]],
    ref_topo: &MoleculeTopology,
    strict: bool,
    max_nodes: usize,
) -> Result<f64, StrictRmsdError> {
    if pred_coords.is_empty()
        || ref_coords.is_empty()
        || query_topo.num_atoms() == 0
        || ref_topo.num_atoms() == 0
    {
        return Err(StrictRmsdError::EmptyInput);
    }
    for p in pred_coords.iter().chain(ref_coords.iter()) {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(StrictRmsdError::NaNCoordinate);
        }
    }
    let n = pred_coords.len();
    if ref_coords.len() != n || query_topo.num_atoms() != n || ref_topo.num_atoms() != n {
        return Err(StrictRmsdError::AtomCountMismatch {
            pred_len: n,
            ref_len: ref_coords.len(),
            query_atoms: query_topo.num_atoms(),
            ref_atoms: ref_topo.num_atoms(),
        });
    }

    let mut q_adj = vec![vec![false; n]; n];
    let mut q_nbs = vec![Vec::new(); n];
    let mut q_bond_cnt = 0usize;
    for &[u, v] in &query_topo.bond_pairs {
        if u < n && v < n && !q_adj[u][v] {
            q_adj[u][v] = true;
            q_adj[v][u] = true;
            q_nbs[u].push(v);
            q_nbs[v].push(u);
            q_bond_cnt += 1;
        }
    }

    let mut r_adj = vec![vec![false; n]; n];
    let mut r_nbs = vec![Vec::new(); n];
    let mut r_bond_cnt = 0usize;
    for &[u, v] in &ref_topo.bond_pairs {
        if u < n && v < n && !r_adj[u][v] {
            r_adj[u][v] = true;
            r_adj[v][u] = true;
            r_nbs[u].push(v);
            r_nbs[v].push(u);
            r_bond_cnt += 1;
        }
    }

    if q_bond_cnt != r_bond_cnt {
        return Err(StrictRmsdError::BondCountMismatch {
            query_bonds: q_bond_cnt,
            ref_bonds: r_bond_cnt,
        });
    }

    if strict {
        let q_tot_fc: i32 = query_topo.formal_charges.iter().copied().sum();
        let r_tot_fc: i32 = ref_topo.formal_charges.iter().copied().sum();
        if q_tot_fc != r_tot_fc {
            return Err(StrictRmsdError::FormalChargeMismatch {
                query_total_charge: q_tot_fc,
                ref_total_charge: r_tot_fc,
            });
        }
    }

    let q_bo_mat = if strict {
        build_resonance_aware_bond_matrix(query_topo)
    } else {
        vec![vec![0_u8; n]; n]
    };
    let r_bo_mat = if strict {
        build_resonance_aware_bond_matrix(ref_topo)
    } else {
        vec![vec![0_u8; n]; n]
    };

    let atom_compat = |u: usize, v: usize| -> bool {
        if query_topo.atomic_numbers[u] != ref_topo.atomic_numbers[v] {
            return false;
        }
        if strict {
            let qa = query_topo.is_aromatic.get(u).copied().unwrap_or(false);
            let ra = ref_topo.is_aromatic.get(v).copied().unwrap_or(false);
            if qa != ra {
                return false;
            }
            let qd = query_topo.is_donor.get(u).copied().unwrap_or(false);
            let rd = ref_topo.is_donor.get(v).copied().unwrap_or(false);
            if qd != rd {
                return false;
            }
            let qh = query_topo.hybridization.get(u).copied().unwrap_or(0);
            let rh = ref_topo.hybridization.get(v).copied().unwrap_or(0);
            if qh != rh {
                return false;
            }
            let qp = query_topo.partial_charges.get(u).copied().unwrap_or(0.0);
            let rp = ref_topo.partial_charges.get(v).copied().unwrap_or(0.0);
            if (qp - rp).abs() > 0.35 {
                return false;
            }
        }
        true
    };

    // Separate core atoms (degree > 1) from terminal heavy atoms (degree == 1 attached to a core atom)
    let is_leaf_q: Vec<bool> = (0..n)
        .map(|u| q_nbs[u].len() == 1 && q_nbs[q_nbs[u][0]].len() > 1)
        .collect();
    let is_leaf_r: Vec<bool> = (0..n)
        .map(|v| r_nbs[v].len() == 1 && r_nbs[r_nbs[v][0]].len() > 1)
        .collect();

    // Compute Weisfeiler-Lehman topological colors on query_topo for stereocenter priority checks
    let stereo_wl_colors: Vec<usize> = if strict {
        let mut init_keys: Vec<(i32, u8, bool, bool, usize)> = (0..n)
            .map(|u| {
                (
                    query_topo.atomic_numbers[u],
                    query_topo.hybridization.get(u).copied().unwrap_or(0),
                    query_topo.is_aromatic.get(u).copied().unwrap_or(false),
                    query_topo.is_donor.get(u).copied().unwrap_or(false),
                    q_nbs[u].len(),
                )
            })
            .collect();
        let mut uniq = init_keys.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let mut cols: Vec<usize> = init_keys
            .drain(..)
            .map(|k| uniq.binary_search(&k).unwrap_or(0))
            .collect();
        for _ in 0..6 {
            let mut next_sigs: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
            for u in 0..n {
                let mut nb_s: Vec<(u8, usize)> = q_nbs[u]
                    .iter()
                    .map(|&w| (q_bo_mat[u][w], cols[w]))
                    .collect();
                nb_s.sort_unstable();
                next_sigs.push((cols[u], nb_s));
            }
            let mut u_sigs = next_sigs.clone();
            u_sigs.sort();
            u_sigs.dedup();
            cols = next_sigs
                .into_iter()
                .map(|s| u_sigs.binary_search(&s).unwrap_or(0))
                .collect();
        }
        cols
    } else {
        vec![0; n]
    };

    // Build sorted neighbor-element signature for each atom to prune impossible matches early
    let build_sig = |idx: usize, nbs: &[Vec<usize>], z_arr: &[i32]| -> Vec<(i32, usize)> {
        let mut s: Vec<(i32, usize)> = nbs[idx]
            .iter()
            .map(|&nb| (z_arr[nb], nbs[nb].len()))
            .collect();
        s.sort_unstable();
        s
    };
    let q_sigs: Vec<Vec<(i32, usize)>> = (0..n)
        .map(|u| build_sig(u, &q_nbs, &query_topo.atomic_numbers))
        .collect();
    let r_sigs: Vec<Vec<(i32, usize)>> = (0..n)
        .map(|v| build_sig(v, &r_nbs, &ref_topo.atomic_numbers))
        .collect();

    // Order core atoms greedily by connectivity so every next core atom has >= 1 already-placed neighbor
    let core_q_all: Vec<usize> = (0..n).filter(|&u| !is_leaf_q[u]).collect();
    let mut core_order = Vec::with_capacity(core_q_all.len());
    let mut in_order = vec![false; n];
    while core_order.len() < core_q_all.len() {
        let mut best_next: Option<usize> = None;
        let mut best_priority = (-1_i32, -1_i32);
        for &u in &core_q_all {
            if in_order[u] {
                continue;
            }
            let placed_nbs = q_nbs[u].iter().filter(|&&nb| in_order[nb]).count() as i32;
            let deg = q_nbs[u].len() as i32;
            let prio = (placed_nbs, deg);
            if prio > best_priority {
                best_priority = prio;
                best_next = Some(u);
            }
        }
        if let Some(u) = best_next {
            in_order[u] = true;
            core_order.push(u);
        } else {
            break;
        }
    }

    // Group terminal leaf atoms by their parent core atom
    let mut core_leaves_q: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 0..n {
        if is_leaf_q[u] {
            core_leaves_q[q_nbs[u][0]].push(u);
        }
    }
    let mut core_leaves_r: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v in 0..n {
        if is_leaf_r[v] {
            core_leaves_r[r_nbs[v][0]].push(v);
        }
    }

    // Precompute candidate reference atoms for each core query atom
    let mut candidates: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &core_order {
        for v in 0..n {
            if !is_leaf_r[v]
                && atom_compat(u, v)
                && q_nbs[u].len() == r_nbs[v].len()
                && q_sigs[u] == r_sigs[v]
            {
                candidates[u].push(v);
            }
        }
    }

    let dist_sq = |a: &[f64; 3], b: &[f64; 3]| -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        dx * dx + dy * dy + dz * dz
    };

    // Exact k! optimal assignment of attached leaf atoms of u to attached leaf atoms of v (for k <= 6),
    // returning both the leaf sum-of-squared-distances and the explicit leaf mapping (qu -> rv).
    let match_leaves_with_map = |u: usize, v: usize| -> Option<(f64, Vec<(usize, usize)>)> {
        let lq = &core_leaves_q[u];
        let lr = &core_leaves_r[v];
        if lq.len() != lr.len() {
            return None;
        }
        if lq.is_empty() {
            return Some((0.0, Vec::new()));
        }
        let k = lq.len();
        if k <= 6 {
            let mut cost_mat = [[f64::INFINITY; 6]; 6];
            for i in 0..k {
                let qu = lq[i];
                for j in 0..k {
                    let rv = lr[j];
                    let bo_ok = !strict || (q_bo_mat[u][qu] == r_bo_mat[v][rv]);
                    if atom_compat(qu, rv) && bo_ok {
                        cost_mat[i][j] = dist_sq(&pred_coords[qu], &ref_coords[rv]);
                    }
                }
            }
            let mut best = f64::INFINITY;
            let mut used = [false; 6];
            let mut cur_perm = [0usize; 6];
            let mut best_perm = [0usize; 6];
            exact_leaf_perm_min_cost_with_perm(
                0,
                k,
                0.0,
                &mut best,
                &mut used,
                &mut cur_perm,
                &mut best_perm,
                &cost_mat,
            );
            if best.is_finite() {
                let pairs: Vec<(usize, usize)> = (0..k).map(|i| (lq[i], lr[best_perm[i]])).collect();
                return Some((best, pairs));
            }
            return None;
        }
        let mut total = 0.0;
        let mut used = vec![false; k];
        let mut pairs = Vec::with_capacity(k);
        for &qu in lq {
            let mut best_j = None;
            let mut best_d = f64::INFINITY;
            for (j, &rv) in lr.iter().enumerate() {
                let bo_ok = !strict || (q_bo_mat[u][qu] == r_bo_mat[v][rv]);
                if !used[j] && atom_compat(qu, rv) && bo_ok {
                    let d = dist_sq(&pred_coords[qu], &ref_coords[rv]);
                    if d < best_d {
                        best_d = d;
                        best_j = Some(j);
                    }
                }
            }
            let j = best_j?;
            used[j] = true;
            total += best_d;
            pairs.push((qu, lr[j]));
        }
        Some((total, pairs))
    };

    // Preclassify 3D tetrahedral (R/S + spiro) and biconnected-block coupled ring stereocenters once per query topology.
    let (chiral_or_spiro_centers, coupled_ring_centers_with_block) = if strict {
        classify_3d_stereo_centers_from_wl(
            n,
            &query_topo.atomic_numbers,
            &query_topo.hybridization,
            &q_nbs,
            &is_leaf_q,
            &stereo_wl_colors,
        )
    } else {
        (Vec::new(), Vec::new())
    };

    // 3D stereochemistry validator on a complete query->reference atom mapping `full_map`:
    // 1. Tetrahedral R/S centers (sp3 atoms whose heavy neighbors have pairwise distinct WL colors)
    //    and spiro degree-4 tetrahedral centers joining two rings.
    // 2. Coupled ring stereocenters (sp3 carbons with 1 pair of equal-WL-color non-leaf ring neighbors)
    //    grouped by biconnected (or spiro-coupled) ring block (`ring_block_id`) with >= 2 centers.
    //    Disconnected monosubstituted rings in separate blocks (e.g. 8BI6 atoms 7 and 18) are never coupled.
    // 3. Acyclic/macrocyclic double-bond E/Z isomers.
    let check_3d_stereo = |full_map: &[usize]| -> bool {
        if !strict {
            return true;
        }
        for &u in &chiral_or_spiro_centers {
            let pred_nbs: Vec<[f64; 3]> = q_nbs[u].iter().map(|&w| pred_coords[w]).collect();
            let ref_nbs: Vec<[f64; 3]> = q_nbs[u].iter().map(|&w| ref_coords[full_map[w]]).collect();
            let v_pred = signed_tetrahedral_volume(pred_coords[u], &pred_nbs);
            let v_ref = signed_tetrahedral_volume(ref_coords[full_map[u]], &ref_nbs);
            if v_pred.abs() > 0.05 && v_ref.abs() > 0.05 && v_pred * v_ref < 0.0 {
                return false;
            }
        }
        if !coupled_ring_centers_with_block.is_empty() {
            let mut block_sign: Vec<(usize, i32)> = Vec::new();
            for &(u, block_id) in &coupled_ring_centers_with_block {
                let pred_nbs: Vec<[f64; 3]> = q_nbs[u].iter().map(|&w| pred_coords[w]).collect();
                let ref_nbs: Vec<[f64; 3]> =
                    q_nbs[u].iter().map(|&w| ref_coords[full_map[w]]).collect();
                let v_pred = signed_tetrahedral_volume(pred_coords[u], &pred_nbs);
                let v_ref = signed_tetrahedral_volume(ref_coords[full_map[u]], &ref_nbs);
                if v_pred.abs() > 0.05 && v_ref.abs() > 0.05 {
                    let s = if v_pred * v_ref > 0.0 { 1 } else { -1 };
                    if let Some(&(_, prev_s)) = block_sign.iter().find(|&&(b, _)| b == block_id) {
                        if prev_s != s {
                            return false;
                        }
                    } else {
                        block_sign.push((block_id, s));
                    }
                }
            }
        }

        // Check non-aromatic double-bond E/Z stereochemistry
        for u in 0..n {
            for &w in &q_nbs[u] {
                if u >= w || q_bo_mat[u][w] != 2 {
                    continue;
                }
                // Skip double bonds inside small/medium rings (size <= 7)
                let mut u_other: Vec<usize> = q_nbs[u].iter().copied().filter(|&x| x != w).collect();
                let mut w_other: Vec<usize> = q_nbs[w].iter().copied().filter(|&x| x != u).collect();
                if u_other.is_empty() || w_other.is_empty() {
                    continue;
                }
                // Skip double bonds inside small/medium rings (size <= 7): check if u reaches w
                // within <= 6 steps when the direct edge (u, w) is excluded.
                let mut dist_no_uw = vec![99usize; n];
                let mut q_bfs = VecDeque::new();
                dist_no_uw[u] = 0;
                q_bfs.push_back(u);
                while let Some(cur) = q_bfs.pop_front() {
                    let d_cur = dist_no_uw[cur];
                    if d_cur >= 6 {
                        continue;
                    }
                    for &nxt in &q_nbs[cur] {
                        if (cur == u && nxt == w) || (cur == w && nxt == u) {
                            continue;
                        }
                        if dist_no_uw[nxt] > d_cur + 1 {
                            dist_no_uw[nxt] = d_cur + 1;
                            q_bfs.push_back(nxt);
                        }
                    }
                }
                if dist_no_uw[w] <= 6 {
                    continue;
                }
                if u_other.len() == 2 && stereo_wl_colors[u_other[0]] == stereo_wl_colors[u_other[1]] {
                    continue;
                }
                if w_other.len() == 2 && stereo_wl_colors[w_other[0]] == stereo_wl_colors[w_other[1]] {
                    continue;
                }
                u_other.sort_by_key(|&x| stereo_wl_colors[x]);
                w_other.sort_by_key(|&x| stereo_wl_colors[x]);
                let a = u_other[0];
                let d = w_other[0];
                let cos_p = double_bond_dihedral_cos(
                    pred_coords[a],
                    pred_coords[u],
                    pred_coords[w],
                    pred_coords[d],
                );
                let cos_r = double_bond_dihedral_cos(
                    ref_coords[full_map[a]],
                    ref_coords[full_map[u]],
                    ref_coords[full_map[w]],
                    ref_coords[full_map[d]],
                );
                if cos_p.abs() > 0.5 && cos_r.abs() > 0.5 && cos_p * cos_r < 0.0 {
                    return false;
                }
            }
        }
        true
    };

    struct SearchState {
        map_q2r: Vec<Option<usize>>,
        used_r: Vec<bool>,
        best_sum_sq: f64,
        nodes_visited: usize,
        any_graph_match: bool,
        cap_hit: bool,
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        step: usize,
        cur_sum_sq: f64,
        core_order: &[usize],
        candidates: &[Vec<usize>],
        q_nbs: &[Vec<usize>],
        r_adj: &[Vec<bool>],
        strict: bool,
        q_bo_mat: &[Vec<u8>],
        r_bo_mat: &[Vec<u8>],
        pred_coords: &[[f64; 3]],
        ref_coords: &[[f64; 3]],
        max_nodes: usize,
        match_leaves_with_map: &dyn Fn(usize, usize) -> Option<(f64, Vec<(usize, usize)>)>,
        check_3d_stereo: &dyn Fn(&[usize]) -> bool,
        state: &mut SearchState,
    ) {
        if cur_sum_sq >= state.best_sum_sq {
            return;
        }
        if state.nodes_visited >= max_nodes {
            state.cap_hit = true;
            return;
        }
        if step == core_order.len() {
            let mut full_map = vec![0usize; pred_coords.len()];
            for (qu, &opt_rv) in state.map_q2r.iter().enumerate() {
                let Some(rv) = opt_rv else {
                    return;
                };
                full_map[qu] = rv;
            }
            state.any_graph_match = true;
            if check_3d_stereo(&full_map) {
                state.best_sum_sq = cur_sum_sq;
            }
            return;
        }
        state.nodes_visited += 1;
        let u = core_order[step];

        // Order candidate v's by local distance to pred_coords[u] so branch-and-bound prunes tightly
        let mut local_cands: Vec<(f64, usize, Vec<(usize, usize)>)> = Vec::new();
        for &v in &candidates[u] {
            if state.used_r[v] {
                continue;
            }
            let mut adj_ok = true;
            for &nb_u in &q_nbs[u] {
                if let Some(nb_v) = state.map_q2r[nb_u] {
                    if !r_adj[v][nb_v]
                        || (strict && q_bo_mat[u][nb_u] != r_bo_mat[v][nb_v])
                    {
                        adj_ok = false;
                        break;
                    }
                }
            }
            if !adj_ok {
                continue;
            }
            if let Some((leaf_cost, leaf_pairs)) = match_leaves_with_map(u, v) {
                let dx = pred_coords[u][0] - ref_coords[v][0];
                let dy = pred_coords[u][1] - ref_coords[v][1];
                let dz = pred_coords[u][2] - ref_coords[v][2];
                let step_cost = dx * dx + dy * dy + dz * dz + leaf_cost;
                if cur_sum_sq + step_cost < state.best_sum_sq {
                    local_cands.push((step_cost, v, leaf_pairs));
                }
            }
        }
        local_cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        for (step_cost, v, leaf_pairs) in local_cands {
            if cur_sum_sq + step_cost >= state.best_sum_sq {
                break;
            }
            state.map_q2r[u] = Some(v);
            state.used_r[v] = true;
            for &(qu, rv) in &leaf_pairs {
                state.map_q2r[qu] = Some(rv);
                state.used_r[rv] = true;
            }
            dfs(
                step + 1,
                cur_sum_sq + step_cost,
                core_order,
                candidates,
                q_nbs,
                r_adj,
                strict,
                q_bo_mat,
                r_bo_mat,
                pred_coords,
                ref_coords,
                max_nodes,
                match_leaves_with_map,
                check_3d_stereo,
                state,
            );
            for &(qu, rv) in &leaf_pairs {
                state.map_q2r[qu] = None;
                state.used_r[rv] = false;
            }
            state.map_q2r[u] = None;
            state.used_r[v] = false;
        }
    }

    let mut state = SearchState {
        map_q2r: vec![None; n],
        used_r: vec![false; n],
        best_sum_sq: f64::INFINITY,
        nodes_visited: 0,
        any_graph_match: false,
        cap_hit: false,
    };

    dfs(
        0,
        0.0,
        &core_order,
        &candidates,
        &q_nbs,
        &r_adj,
        strict,
        &q_bo_mat,
        &r_bo_mat,
        pred_coords,
        ref_coords,
        max_nodes,
        &match_leaves_with_map,
        &check_3d_stereo,
        &mut state,
    );

    if state.best_sum_sq.is_finite() {
        return Ok((state.best_sum_sq / (n as f64)).sqrt());
    }
    if state.cap_hit {
        return Err(StrictRmsdError::MappingCapExceeded {
            visited: state.nodes_visited,
            cap: max_nodes,
        });
    }
    if strict && state.any_graph_match {
        return Err(StrictRmsdError::StereochemistryMismatch);
    }
    Err(StrictRmsdError::NoGraphIsomorphism)
}

/// Returns `true` if `start` and `target` are connected in `nbs` when vertex `banned` is removed.
fn are_connected_without_vertex(
    n: usize,
    nbs: &[Vec<usize>],
    start: usize,
    target: usize,
    banned: usize,
) -> bool {
    if start >= n || target >= n || start == banned || target == banned {
        return false;
    }
    if start == target {
        return true;
    }
    let mut visited = vec![false; n];
    visited[banned] = true;
    visited[start] = true;
    let mut q = VecDeque::new();
    q.push_back(start);
    while let Some(cur) = q.pop_front() {
        for &nxt in &nbs[cur] {
            if nxt == target {
                return true;
            }
            if !visited[nxt] {
                visited[nxt] = true;
                q.push_back(nxt);
            }
        }
    }
    false
}

/// Checks if a degree-4 `sp3` atom `u` is a topological spiro ring junction whose 4 neighbors
/// partition in `G \ {u}` into two disconnected 2-neighbor ring pairs `((a1, a2), (b1, b2))`.
fn spiro_ring_neighbor_pairing(
    n: usize,
    nbs: &[Vec<usize>],
    u: usize,
) -> Option<((usize, usize), (usize, usize))> {
    if u >= n || nbs[u].len() != 4 {
        return None;
    }
    let w = &nbs[u];
    let pairings = [
        ((w[0], w[1]), (w[2], w[3])),
        ((w[0], w[2]), (w[1], w[3])),
        ((w[0], w[3]), (w[1], w[2])),
    ];
    for ((a1, a2), (b1, b2)) in pairings {
        if are_connected_without_vertex(n, nbs, a1, a2, u)
            && are_connected_without_vertex(n, nbs, b1, b2, u)
            && !are_connected_without_vertex(n, nbs, a1, b1, u)
            && !are_connected_without_vertex(n, nbs, a1, b2, u)
        {
            return Some(((a1, a2), (b1, b2)));
        }
    }
    None
}

/// Classifies 3D tetrahedral (`R/S` + stereogenic spiro) and biconnected-block coupled-ring stereocenters
/// from 6-round Weisfeiler-Lehman topological colors (`DEV-RMSD-01` & `DEV-RMSD-02-ACHIRAL-SPIRO` fix).
///
/// Returns `(chiral_or_spiro_centers, coupled_ring_centers_with_block_id)`:
/// - `chiral_or_spiro_centers`: atoms `u` where every valid 3D automorphism must preserve
///   `v_pred * v_ref > 0` (true tetrahedral `R/S` centers with `nb_cols.len() == deg`, plus
///   stereogenic spiro degree-4 centers where BOTH rings break reflection symmetry via distinct
///   ortho WL colors or a substituted ring tripod center; achiral unsubstituted spiro compounds
///   such as `C1CCC2(CC1)CCCC2` and `C1CCC2(CC1)CCCCC2` are never marked stereogenic).
/// - `coupled_ring_centers_with_block_id`: pairs `(u, ring_block_id)` for `sp3` ring carbons
///   with `nb_cols.len() == deg - 1` and 1 pair of equal-WL-color non-leaf ring neighbors `(wi, wj)`
///   connected in `G \ {u}`, retained ONLY when their biconnected (or stereogenic-spiro-coupled)
///   ring block contains `>= 2` such centers. Disconnected monosubstituted rings in separate blocks
///   (such as atoms 7 and 18 in `8BI6`) have block size 1 and are never globally coupled.
pub fn classify_3d_stereo_centers_from_wl(
    n: usize,
    atomic_numbers: &[i32],
    hybridization: &[u8],
    nbs: &[Vec<usize>],
    is_leaf: &[bool],
    stereo_wl_colors: &[usize],
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut chiral_or_spiro = Vec::new();
    let mut candidate_spiro: Vec<(usize, (usize, usize), (usize, usize))> = Vec::new();
    let mut raw_ring_tripods: Vec<(usize, [usize; 3])> = Vec::new();

    for u in 0..n {
        let hyb = hybridization.get(u).copied().unwrap_or(0);
        let deg = nbs[u].len();
        let z = atomic_numbers.get(u).copied().unwrap_or(0);
        if hyb == 3 && ((deg == 3 && z == 6) || deg == 4) {
            let mut nb_cols: Vec<usize> = nbs[u].iter().map(|&w| stereo_wl_colors[w]).collect();
            nb_cols.sort_unstable();
            nb_cols.dedup();
            if nb_cols.len() == deg {
                chiral_or_spiro.push(u);
            } else if deg == 4 {
                if let Some((pair_a, pair_b)) = spiro_ring_neighbor_pairing(n, nbs, u) {
                    candidate_spiro.push((u, pair_a, pair_b));
                    continue;
                }
            }
            if nb_cols.len() < deg && z == 6 && nb_cols.len() == deg - 1 {
                let mut eq_ring_pair: Option<(usize, usize)> = None;
                let mut eq_non_leaf_count = 0usize;
                for i in 0..deg {
                    for j in (i + 1)..deg {
                        let wi = nbs[u][i];
                        let wj = nbs[u][j];
                        if stereo_wl_colors[wi] == stereo_wl_colors[wj]
                            && !is_leaf[wi]
                            && !is_leaf[wj]
                        {
                            eq_non_leaf_count += 1;
                            if are_connected_without_vertex(n, nbs, wi, wj, u) {
                                eq_ring_pair = Some((wi, wj));
                            }
                        }
                    }
                }
                if eq_non_leaf_count == 1 {
                    if let Some((wi, wj)) = eq_ring_pair {
                        raw_ring_tripods.push((u, [u, wi, wj]));
                    }
                }
            }
        }
    }

    // A topological spiro junction `u` is stereogenic iff BOTH Ring A and Ring B break symmetry
    // (either via distinct ortho WL colors `color(a1) != color(a2)` or via a substituted ring tripod
    // center in that ring component of `G \ {u}`). Achiral unsubstituted spiro rings are excluded.
    let mut is_spiro_vertex = vec![false; n];
    for (u, (a1, a2), (b1, b2)) in candidate_spiro {
        let ring_a_asym = (stereo_wl_colors[a1] != stereo_wl_colors[a2])
            || raw_ring_tripods
                .iter()
                .any(|&(tu, _)| tu != u && are_connected_without_vertex(n, nbs, a1, tu, u));
        let ring_b_asym = (stereo_wl_colors[b1] != stereo_wl_colors[b2])
            || raw_ring_tripods
                .iter()
                .any(|&(tu, _)| tu != u && are_connected_without_vertex(n, nbs, b1, tu, u));
        if ring_a_asym && ring_b_asym {
            chiral_or_spiro.push(u);
            is_spiro_vertex[u] = true;
        }
    }
    chiral_or_spiro.sort_unstable();

    let m = raw_ring_tripods.len();
    if m < 2 {
        return (chiral_or_spiro, Vec::new());
    }

    let tripods_2connected = |p: usize, q: usize| -> bool {
        let tp = raw_ring_tripods[p].1;
        let tq = raw_ring_tripods[q].1;
        for z in 0..n {
            if is_spiro_vertex[z] {
                continue;
            }
            let mut connected_without_z = false;
            'outer: for &va in &tp {
                if va == z {
                    continue;
                }
                for &vb in &tq {
                    if vb == z {
                        continue;
                    }
                    if are_connected_without_vertex(n, nbs, va, vb, z) {
                        connected_without_z = true;
                        break 'outer;
                    }
                }
            }
            if !connected_without_z {
                return false;
            }
        }
        true
    };

    let mut comp_id: Vec<Option<usize>> = vec![None; m];
    let mut kept_coupled: Vec<(usize, usize)> = Vec::new();
    let mut next_block_id = 0usize;

    for i in 0..m {
        if comp_id[i].is_some() {
            continue;
        }
        let mut members = vec![i];
        comp_id[i] = Some(next_block_id);
        let mut head = 0usize;
        while head < members.len() {
            let cur = members[head];
            head += 1;
            for j in 0..m {
                if comp_id[j].is_none() && tripods_2connected(cur, j) {
                    comp_id[j] = Some(next_block_id);
                    members.push(j);
                }
            }
        }
        if members.len() >= 2 {
            for &idx in &members {
                kept_coupled.push((raw_ring_tripods[idx].0, next_block_id));
            }
            next_block_id += 1;
        }
    }

    (chiral_or_spiro, kept_coupled)
}
