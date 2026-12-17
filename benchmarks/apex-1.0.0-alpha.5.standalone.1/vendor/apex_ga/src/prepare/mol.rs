//! Molecule graph and the chemical perception the ChemPLP ligand typing leans on.
//!
//! `kitedock` got all of this from RDKit (`Chem.MolFromMolBlock` sanitisation, `AddHs(addCoords=True)`,
//! `GetIsAromatic`, `GetHybridization`, `IsInRing`). This module rebuilds the subset those calls were used
//! for, in the order RDKit applies it, so that the typing rules written against RDKit keep their meaning:
//!
//! 1. implicit hydrogens from the default valence (charge-adjusted through the isoelectronic element);
//! 2. rings: shortest cycle through every ring bond, reduced to an independent set smallest first;
//! 3. aromaticity: Hueckel 4n+2 per ring and per pair of fused rings, with RDKit's electron donor rules;
//! 4. conjugation (`markConjAtomBonds`) and hybridisation (`numBondsPlusLonePairs`, then the conjugation
//!    demotion from sp3 to sp2);
//! 5. hydrogens added with coordinates, appended after the heavy atoms like `AddHs` does.
//!
//! Agreement with RDKit is measured, not assumed: `work/claude_apex_ga/parity/perception_parity.py` compares
//! every one of these per atom on the whole DEV300 ligand set.

use apex_math::ReferenceMath;
use std::collections::VecDeque;

pub type V3 = [f64; 3];

#[derive(Clone, Debug)]
pub struct Atom {
    pub z: u8,
    pub charge: i32,
    pub xyz: V3,
}

#[derive(Clone, Copy, Debug)]
pub struct Bond {
    pub a: usize,
    pub b: usize,
    /// Kekule order: 1, 2 or 3. Aromaticity is perceived, never read.
    pub order: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Mol {
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    /// `adj[i]` = (neighbour, bond index), ascending by neighbour.
    pub adj: Vec<Vec<(usize, usize)>>,
}

/// RDKit hybridisation, restricted to what the Sybyl and ChemPLP rules look at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hyb {
    S,
    Sp,
    Sp2,
    Sp3,
    Other,
}

/// Everything perceived once per molecule.
#[derive(Clone, Debug)]
pub struct Perception {
    /// Implicit hydrogens per atom (zero on a molecule whose hydrogens are all explicit).
    pub implicit_h: Vec<usize>,
    pub rings: Vec<Vec<usize>>,
    pub ring_bonds: Vec<bool>,
    pub atom_in_ring: Vec<bool>,
    pub aromatic_atom: Vec<bool>,
    pub aromatic_bond: Vec<bool>,
    pub conjugated_bond: Vec<bool>,
    pub hyb: Vec<Hyb>,
}

pub fn element_symbol(z: u8) -> &'static str {
    match z {
        1 => "H",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        14 => "Si",
        15 => "P",
        16 => "S",
        17 => "Cl",
        34 => "Se",
        35 => "Br",
        53 => "I",
        _ => "?",
    }
}

pub fn atomic_number(symbol: &str) -> Option<u8> {
    Some(match symbol {
        "H" | "D" | "T" => 1,
        "B" => 5,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "Si" => 14,
        "P" => 15,
        "S" => 16,
        "Cl" => 17,
        "Se" => 34,
        "Br" => 35,
        "I" => 53,
        _ => return None,
    })
}

/// Allowed valences of the element with the same electron count as `z - charge` (RDKit's treatment of
/// charged atoms). Empty means "no implicit hydrogens".
fn allowed_valences(z_effective: i32) -> &'static [u32] {
    match z_effective {
        1 => &[1],
        5 => &[3],
        6 => &[4],
        7 => &[3],
        8 => &[2],
        9 => &[1],
        14 => &[4],
        15 => &[3, 5, 7],
        16 => &[2, 4, 6],
        17 => &[1],
        34 => &[2, 4, 6],
        35 => &[1],
        53 => &[1, 3, 5],
        _ => &[],
    }
}

/// Outer-shell electron count, as in RDKit's `getNouterElecs`.
fn outer_electrons(z: u8) -> i32 {
    match z {
        1 => 1,
        5 => 3,
        6 | 14 => 4,
        7 | 15 => 5,
        8 | 16 | 34 => 6,
        9 | 17 | 35 | 53 => 7,
        _ => 4,
    }
}

fn electronegativity(z: u8) -> f64 {
    match z {
        1 => 2.20,
        5 => 2.04,
        6 => 2.55,
        7 => 3.04,
        8 => 3.44,
        9 => 3.98,
        14 => 1.90,
        15 => 2.19,
        16 => 2.58,
        17 => 3.16,
        34 => 2.55,
        35 => 2.96,
        53 => 2.66,
        _ => 2.0,
    }
}

impl Mol {
    pub fn new(atoms: Vec<Atom>, bonds: Vec<Bond>) -> Result<Self, String> {
        let n = atoms.len();
        let mut adj = vec![Vec::new(); n];
        for (bi, b) in bonds.iter().enumerate() {
            if b.a >= n || b.b >= n || b.a == b.b {
                return Err(format!("bond {} ({},{}) is invalid", bi + 1, b.a + 1, b.b + 1));
            }
            if !(1..=3).contains(&b.order) {
                return Err(format!(
                    "bond {} has order {}; Kekule single, double or triple bonds are required",
                    bi + 1,
                    b.order
                ));
            }
            if adj[b.a].iter().any(|&(x, _)| x == b.b) {
                return Err(format!("atoms {} and {} are bonded twice", b.a + 1, b.b + 1));
            }
            adj[b.a].push((b.b, bi));
            adj[b.b].push((b.a, bi));
        }
        for row in &mut adj {
            row.sort_unstable();
        }
        Ok(Self { atoms, bonds, adj })
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    pub fn z(&self, i: usize) -> u8 {
        self.atoms[i].z
    }

    pub fn degree(&self, i: usize) -> usize {
        self.adj[i].len()
    }

    pub fn bond_between(&self, a: usize, b: usize) -> Option<usize> {
        self.adj[a].iter().find(|&&(x, _)| x == b).map(|&(_, bi)| bi)
    }

    pub fn explicit_valence(&self, i: usize) -> u32 {
        self.adj[i].iter().map(|&(_, bi)| self.bonds[bi].order as u32).sum()
    }

    pub fn explicit_h_neighbours(&self, i: usize) -> usize {
        self.adj[i].iter().filter(|&&(j, _)| self.atoms[j].z == 1).count()
    }

    /// Implicit hydrogens from the default valence table.
    pub fn implicit_h_count(&self, i: usize) -> usize {
        let atom = &self.atoms[i];
        if atom.z == 1 {
            return 0;
        }
        let allowed = allowed_valences(atom.z as i32 - atom.charge);
        let v = self.explicit_valence(i);
        allowed
            .iter()
            .find(|&&a| a >= v)
            .map(|&a| (a - v) as usize)
            .unwrap_or(0)
    }

    pub fn perceive(&self) -> Perception {
        let n = self.len();
        let implicit_h: Vec<usize> = (0..n).map(|i| self.implicit_h_count(i)).collect();
        let rings = self.find_rings();
        let mut ring_bonds = vec![false; self.bonds.len()];
        let mut atom_in_ring = vec![false; n];
        for ring in &rings {
            for (p, &a) in ring.iter().enumerate() {
                atom_in_ring[a] = true;
                let b = ring[(p + 1) % ring.len()];
                if let Some(bi) = self.bond_between(a, b) {
                    ring_bonds[bi] = true;
                }
            }
        }
        let (aromatic_atom, aromatic_bond) = self.aromaticity(&rings, &ring_bonds, &implicit_h);
        let conjugated_bond =
            self.conjugation(&aromatic_bond, &implicit_h);
        let hyb = (0..n)
            .map(|i| self.hybridization(i, &implicit_h, &conjugated_bond))
            .collect();
        Perception {
            implicit_h,
            rings,
            ring_bonds,
            atom_in_ring,
            aromatic_atom,
            aromatic_bond,
            conjugated_bond,
            hyb,
        }
    }

    // ---------------- rings ----------------

    /// Independent ring set, smallest first: for every bond, the shortest cycle through it (BFS between its
    /// ends without it), duplicates dropped, then kept only if it adds a new independent cycle (GF(2)).
    fn find_rings(&self) -> Vec<Vec<usize>> {
        let n = self.len();
        let mut candidates: Vec<Vec<usize>> = Vec::new();
        for (bi, bond) in self.bonds.iter().enumerate() {
            let (s, t) = (bond.a, bond.b);
            let mut prev = vec![usize::MAX; n];
            let mut seen = vec![false; n];
            seen[s] = true;
            let mut queue = VecDeque::from([s]);
            'bfs: while let Some(a) = queue.pop_front() {
                for &(b, bj) in &self.adj[a] {
                    if bj == bi || seen[b] {
                        continue;
                    }
                    seen[b] = true;
                    prev[b] = a;
                    if b == t {
                        break 'bfs;
                    }
                    queue.push_back(b);
                }
            }
            if !seen[t] {
                continue;
            }
            let mut ring = vec![t];
            let mut cur = t;
            while cur != s {
                cur = prev[cur];
                ring.push(cur);
            }
            ring.reverse();
            let mut key = ring.clone();
            key.sort_unstable();
            if !candidates.iter().any(|r| {
                let mut k = r.clone();
                k.sort_unstable();
                k == key
            }) {
                candidates.push(ring);
            }
        }
        candidates.sort_by_key(|r| r.len());
        let n_bonds = self.bonds.len();
        let mut basis: Vec<Vec<u64>> = Vec::new();
        let words = (n_bonds + 63) / 64;
        let mut chosen = Vec::new();
        for ring in candidates {
            let mut vector = vec![0u64; words.max(1)];
            for (p, &a) in ring.iter().enumerate() {
                let b = ring[(p + 1) % ring.len()];
                let bi = self.bond_between(a, b).expect("ring bond");
                vector[bi / 64] ^= 1u64 << (bi % 64);
            }
            let mut reduced = vector.clone();
            for row in &basis {
                // `row` is normalised so its lowest set bit is its pivot.
                let pivot = lowest_bit(row);
                if get_bit(&reduced, pivot) {
                    for (x, y) in reduced.iter_mut().zip(row) {
                        *x ^= *y;
                    }
                }
            }
            if reduced.iter().any(|&w| w != 0) {
                basis.push(reduced);
                chosen.push(ring);
            }
        }
        chosen
    }

    // ---------------- aromaticity ----------------

    /// Pi electrons a ring atom brings to a ring, or `None` when it cannot take part in an aromatic ring.
    fn pi_electrons(&self, i: usize, ring_bonds: &[bool], implicit_h: &[usize]) -> Option<u32> {
        let atom = &self.atoms[i];
        let mut cyclic_double = false;
        let mut exocyclic_double: Option<u8> = None;
        for &(j, bi) in &self.adj[i] {
            let bond = &self.bonds[bi];
            if bond.order == 3 {
                return None;
            }
            if bond.order == 2 {
                if ring_bonds[bi] {
                    cyclic_double = true;
                } else {
                    exocyclic_double = Some(self.atoms[j].z);
                }
            }
        }
        if let Some(partner) = exocyclic_double {
            if cyclic_double {
                return None;
            }
            // Double bond out of the ring to a more electronegative atom empties the pi system (C=O of a
            // pyridone); to carbon or anything else it rules the atom out.
            return if electronegativity(partner) > electronegativity(atom.z) {
                Some(0)
            } else {
                None
            };
        }
        if cyclic_double {
            return match atom.z {
                6 | 7 | 15 | 8 | 16 | 34 => Some(1),
                5 => None,
                _ => None,
            };
        }
        // No double bond: a lone pair (or empty p orbital) may complete the sextet.
        let total_connections = self.adj[i].len() + implicit_h[i];
        match (atom.z, atom.charge) {
            (7, 0) if total_connections == 3 => Some(2),
            (7, -1) if total_connections == 2 => Some(2),
            (8, 0) | (16, 0) | (34, 0) if total_connections == 2 => Some(2),
            (6, -1) if total_connections == 3 => Some(2),
            (6, 1) if total_connections == 3 => Some(0),
            (5, 0) if total_connections == 3 => Some(0),
            _ => None,
        }
    }

    fn ring_is_aromatic(&self, atoms: &[usize], ring_bonds: &[bool], implicit_h: &[usize]) -> bool {
        let mut electrons = 0u32;
        for &a in atoms {
            match self.pi_electrons(a, ring_bonds, implicit_h) {
                Some(e) => electrons += e,
                None => return false,
            }
        }
        electrons % 4 == 2
    }

    fn aromaticity(
        &self,
        rings: &[Vec<usize>],
        ring_bonds: &[bool],
        implicit_h: &[usize],
    ) -> (Vec<bool>, Vec<bool>) {
        let n = self.len();
        let mut atom_flag = vec![false; n];
        let mut bond_flag = vec![false; self.bonds.len()];
        let mut mark = |ring_atoms: &[usize], by_ring: &[Vec<usize>]| {
            for ring in by_ring {
                for (p, &a) in ring.iter().enumerate() {
                    let b = ring[(p + 1) % ring.len()];
                    atom_flag[a] = true;
                    if let Some(bi) = self.bond_between(a, b) {
                        bond_flag[bi] = true;
                    }
                }
            }
            let _ = ring_atoms;
        };
        let mut aromatic_rings = vec![false; rings.len()];
        for (ri, ring) in rings.iter().enumerate() {
            if (5..=7).contains(&ring.len()) && self.ring_is_aromatic(ring, ring_bonds, implicit_h) {
                aromatic_rings[ri] = true;
            }
        }
        let alone = aromatic_rings.clone();
        // Fused pairs: two rings sharing a bond are tested together when neither passed alone (azulene).
        for x in 0..rings.len() {
            for y in x + 1..rings.len() {
                if aromatic_rings[x] && aromatic_rings[y] {
                    continue;
                }
                let shared = rings[x]
                    .iter()
                    .filter(|a| rings[y].contains(a))
                    .count();
                if shared < 2 {
                    continue;
                }
                let mut union: Vec<usize> = rings[x].clone();
                for &a in &rings[y] {
                    if !union.contains(&a) {
                        union.push(a);
                    }
                }
                if union.len() <= 14 && self.ring_is_aromatic(&union, ring_bonds, implicit_h) {
                    aromatic_rings[x] = true;
                    aromatic_rings[y] = true;
                }
            }
        }
        let chosen: Vec<Vec<usize>> = rings
            .iter()
            .zip(&aromatic_rings)
            .filter(|(_, &f)| f)
            .map(|(r, _)| r.clone())
            .collect();
        mark(&[], &chosen);
        // A bond shared by two rings that are aromatic only as a pair stays non-aromatic when it is a single
        // bond (a quinoid fusion bond, as in xanthene dyes); RDKit leaves exactly those unmarked.
        for (ri, ring) in rings.iter().enumerate() {
            if !aromatic_rings[ri] || alone[ri] {
                continue;
            }
            for (p, &a) in ring.iter().enumerate() {
                let b = ring[(p + 1) % ring.len()];
                let Some(bi) = self.bond_between(a, b) else { continue };
                let shared_with_pair_only = rings.iter().enumerate().any(|(rj, other)| {
                    rj != ri
                        && aromatic_rings[rj]
                        && !alone[rj]
                        && other.contains(&a)
                        && other.contains(&b)
                });
                let in_alone_ring = rings.iter().enumerate().any(|(rj, other)| {
                    alone[rj] && other.contains(&a) && other.contains(&b)
                });
                if shared_with_pair_only && !in_alone_ring && self.bonds[bi].order == 1 {
                    bond_flag[bi] = false;
                }
            }
        }
        (atom_flag, bond_flag)
    }

    // ---------------- conjugation and hybridisation ----------------

    fn total_degree(&self, i: usize, implicit_h: &[usize]) -> usize {
        self.adj[i].len() + implicit_h[i]
    }

    /// RDKit `isAtomConjugCand`.
    fn conjugation_candidate(&self, i: usize, implicit_h: &[usize]) -> bool {
        let z = self.atoms[i].z;
        let nouter = outer_electrons(z);
        z <= 10 || (nouter != 5 && nouter != 6) || (nouter == 6 && self.total_degree(i, implicit_h) < 2)
    }

    /// RDKit `markConjAtomBonds` for every atom.
    fn conjugation(&self, aromatic_bond: &[bool], implicit_h: &[usize]) -> Vec<bool> {
        let mut conj = vec![false; self.bonds.len()];
        for at in 0..self.len() {
            let sbo = self.adj[at].len() + implicit_h[at];
            if !(2..=3).contains(&sbo) {
                continue;
            }
            for &(_, b1) in &self.adj[at] {
                let contrib = if aromatic_bond[b1] { 1.5 } else { self.bonds[b1].order as f64 };
                if contrib < 1.5 {
                    continue;
                }
                for &(at2, b2) in &self.adj[at] {
                    if b2 == b1 {
                        continue;
                    }
                    let sbo2 = self.adj[at2].len() + implicit_h[at2];
                    if sbo2 > 3 {
                        continue;
                    }
                    if self.conjugation_candidate(at2, implicit_h) {
                        conj[b1] = true;
                        conj[b2] = true;
                    }
                }
            }
        }
        conj
    }

    fn atom_has_conjugated_bond(&self, i: usize, conj: &[bool]) -> bool {
        self.adj[i].iter().any(|&(_, bi)| conj[bi])
    }

    /// Total valence as RDKit sums it (aromatic bonds count 1.5 per bond only in its own bookkeeping; the
    /// Kekule sum is what the electron count below needs).
    fn hybridization(&self, i: usize, implicit_h: &[usize], conj: &[bool]) -> Hyb {
        let atom = &self.atoms[i];
        if atom.z <= 1 {
            return Hyb::S;
        }
        let deg = self.total_degree(i, implicit_h) as i32;
        let nouter = outer_electrons(atom.z);
        let total_valence = (self.explicit_valence(i) as usize + implicit_h[i]) as i32;
        let free = nouter - (total_valence + atom.charge);
        let lone_pairs = if free <= 0 { 0 } else { free / 2 };
        let norbs = deg + lone_pairs;
        match norbs {
            0 | 1 => Hyb::S,
            2 => Hyb::Sp,
            3 => Hyb::Sp2,
            4 => {
                // Measured against RDKit on the DEV300 ligands: a halogen stays sp3 even when its bond
                // to an aromatic carbon is flagged conjugated (104 of 104 halogens on aryl carbons).
                let halogen = matches!(atom.z, 9 | 17 | 35 | 53);
                if halogen || deg > 3 || !self.atom_has_conjugated_bond(i, conj) {
                    Hyb::Sp3
                } else {
                    Hyb::Sp2
                }
            }
            _ => Hyb::Other,
        }
    }
}

fn lowest_bit(words: &[u64]) -> usize {
    for (w, &word) in words.iter().enumerate() {
        if word != 0 {
            return w * 64 + word.trailing_zeros() as usize;
        }
    }
    usize::MAX
}

fn get_bit(words: &[u64], bit: usize) -> bool {
    bit != usize::MAX && (words[bit / 64] >> (bit % 64)) & 1 == 1
}

// ---------------- vector helpers ----------------

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

pub fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n < 1e-12 {
        [1.0, 0.0, 0.0]
    } else {
        scale(a, 1.0 / n)
    }
}

/// Any unit vector perpendicular to `a`.
fn perpendicular(a: V3) -> V3 {
    let helper = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    unit(cross(a, helper))
}

/// RDKit `PeriodicTable::getRb0` (atomic_data.cpp, column 5) for the elements this crate accepts.
fn rb0(z: u8) -> f64 {
    match z {
        1 => 0.33,
        5 => 0.82,
        6 => 0.77,
        7 => 0.70,
        8 => 0.66,
        9 => 0.611,
        14 => 0.937,
        15 => 0.89,
        16 => 1.04,
        17 => 0.997,
        34 => 1.17,
        35 => 1.167,
        53 => 1.387,
        _ => 0.77,
    }
}

// ---- RDGeom::Point3D / Transform3D, operation for operation (Code/Geometry/point.h, Transform3D.cpp) ----

const SQ_DIST_ZERO_TOL: f64 = 1.0e-4;

fn rd_len_sq(a: V3) -> f64 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

fn rd_normalize(a: V3) -> V3 {
    let l = rd_len_sq(a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn rd_cross(a: V3, o: V3) -> V3 {
    [a[1] * o[2] - a[2] * o[1], -a[0] * o[2] + a[2] * o[0], a[0] * o[1] - a[1] * o[0]]
}

fn rd_perpendicular(a: V3) -> V3 {
    let mut res = [0.0f64; 3];
    if a[0] != 0.0 {
        if a[1] != 0.0 {
            res[1] = -1.0 * a[0];
            res[0] = a[1];
        } else if a[2] != 0.0 {
            res[2] = -1.0 * a[0];
            res[0] = a[2];
        } else {
            res[1] = 1.0;
        }
    } else if a[1] != 0.0 {
        if a[2] != 0.0 {
            res[2] = -1.0 * a[1];
            res[1] = a[2];
        } else {
            res[0] = 1.0;
        }
    } else if a[2] != 0.0 {
        res[0] = 1.0;
    }
    let l = rd_len_sq(res).sqrt();
    [res[0] / l, res[1] / l, res[2] / l]
}

/// `Transform3D::SetRotation(angle, axis)` followed by `tform * v`.
fn rd_rotate(angle: f64, axis: V3, v: V3) -> V3 {
    let (s, c) = angle.reference_sin_cos();
    let t = 1.0 - c;
    let (x, y, z) = (axis[0], axis[1], axis[2]);
    let d = [
        t * x * x + c,
        t * x * y - s * z,
        t * x * z + s * y,
        t * x * y + s * z,
        t * y * y + c,
        t * y * z - s * x,
        t * x * z - s * y,
        t * y * z + s * x,
        t * z * z + c,
    ];
    [
        d[0] * v[0] + d[1] * v[1] + d[2] * v[2] + 0.0,
        d[3] * v[0] + d[4] * v[1] + d[5] * v[2] + 0.0,
        d[6] * v[0] + d[7] * v[1] + d[8] * v[2] + 0.0,
    ]
}

impl Mol {
    /// Returns a copy with every implicit hydrogen made explicit, appended after the existing atoms in atom order
    /// like `Chem.AddHs(mol, addCoords=True)` followed by the 4-decimal SDF write/read the reference performs
    /// (`legacy_ga.py` writes `query_h.sdf`, `Ligand.from_files` reads it back).
    ///
    /// The placement is `MolOps::setTerminalAtomCoords` of RDKit 2025.09 for a 3D conformer, hydrogen by hydrogen:
    /// the neighbour lists are in bond order (hydrogens already added to earlier atoms included), the bond length
    /// is `Rb0(H) + Rb0(heavy)`, and the direction follows the heavy atom's RDKit hybridisation.
    /// The chirality correction RDKit applies to near-planar three-neighbour centres of a stereo atom is not ported.
    pub fn with_explicit_hydrogens(&self) -> Result<Mol, String> {
        let perception = self.perceive();
        let n0 = self.len();
        let mut atoms = self.atoms.clone();
        let mut bonds = self.bonds.clone();
        // Neighbour lists in bond insertion order, as RDKit's adjacency iterates them.
        let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n0];
        for b in &self.bonds {
            nbrs[b.a].push(b.b);
            nbrs[b.b].push(b.a);
        }
        let flagged = |a: usize, b: usize| -> bool {
            match self.bond_between(a, b) {
                Some(bi) => perception.aromatic_bond[bi] || self.bonds[bi].order == 2 && !perception.aromatic_bond[bi] || perception.conjugated_bond[bi],
                None => false,
            }
        };
        for other in 0..n0 {
            let n_h = perception.implicit_h[other];
            for _ in 0..n_h {
                let idx = atoms.len();
                atoms.push(Atom { z: 1, charge: 0, xyz: [0.0; 3] });
                nbrs.push(vec![other]);
                nbrs[other].push(idx);
                bonds.push(Bond { a: other, b: idx, order: 1 });
                let pos = |i: usize, atoms: &Vec<Atom>| atoms[i].xyz;
                let other_pos = pos(other, &atoms);
                let bond_length = rb0(1) + rb0(atoms[other].z);
                let degree = nbrs[other].len();
                let hyb = perception.hyb[other];
                let mut dir = [0.0f64; 3];
                let place = |d: V3| -> V3 {
                    [other_pos[0] + d[0] * bond_length, other_pos[1] + d[1] * bond_length, other_pos[2] + d[2] * bond_length]
                };
                let atom_pos: V3 = match degree {
                    1 => {
                        dir[2] = 1.0;
                        place(dir)
                    }
                    2 => {
                        let nbr1 = *nbrs[other].iter().find(|&&j| j != idx).ok_or("no neighbour")?;
                        let nbr1_pos = pos(nbr1, &atoms);
                        let mut v = sub(nbr1_pos, other_pos);
                        if rd_len_sq(v) < SQ_DIST_ZERO_TOL {
                            other_pos
                        } else {
                            v = rd_normalize(v);
                            v = [v[0] * -1.0, v[1] * -1.0, v[2] * -1.0];
                            match hyb {
                                Hyb::Sp3 => {
                                    let perp = rd_perpendicular(v);
                                    let angle = (180.0 - 109.471) * std::f64::consts::PI / 180.0;
                                    place(rd_rotate(angle, perp, v))
                                }
                                Hyb::Sp2 => {
                                    let mut perp = rd_perpendicular(v);
                                    if nbrs[nbr1].len() > 1 && flagged(other, nbr1) {
                                        let nbr2 = *nbrs[nbr1].iter().find(|&&j| j != other).ok_or("no neighbour")?;
                                        let d2 = sub(pos(nbr2, &atoms), nbr1_pos);
                                        let nbr2_vect = rd_normalize(d2);
                                        let cp = rd_cross(nbr2_vect, v);
                                        if rd_len_sq(cp) >= SQ_DIST_ZERO_TOL {
                                            perp = cp;
                                        }
                                    }
                                    perp = rd_normalize(perp);
                                    let angle = 60.0 * std::f64::consts::PI / 180.0;
                                    place(rd_rotate(angle, perp, v))
                                }
                                _ => place(v),
                            }
                        }
                    }
                    3 => {
                        let others: Vec<usize> = nbrs[other].iter().copied().filter(|&j| j != idx).collect();
                        let (n1, n2) = (others[0], others[1]);
                        let v1 = sub(other_pos, pos(n1, &atoms));
                        let v2 = sub(other_pos, pos(n2, &atoms));
                        if rd_len_sq(v1) < SQ_DIST_ZERO_TOL || rd_len_sq(v2) < SQ_DIST_ZERO_TOL {
                            other_pos
                        } else {
                            let (v1, v2) = (rd_normalize(v1), rd_normalize(v2));
                            let mut d = add(v1, v2);
                            if rd_len_sq(d) < SQ_DIST_ZERO_TOL {
                                return Err(format!("cannot place hydrogen on atom {}", other + 1));
                            }
                            d = rd_normalize(d);
                            match hyb {
                                Hyb::Sp3 => {
                                    let nbr_perp = rd_cross(v1, v2);
                                    let mut axis = rd_cross(nbr_perp, d);
                                    axis = rd_normalize(axis);
                                    let angle = (109.471 / 2.0) * std::f64::consts::PI / 180.0;
                                    d = rd_rotate(angle, axis, d);
                                    place(d)
                                }
                                _ => place(d),
                            }
                        }
                    }
                    4 => {
                        let others: Vec<usize> = nbrs[other].iter().copied().filter(|&j| j != idx).collect();
                        let v1 = sub(other_pos, pos(others[0], &atoms));
                        let v2 = sub(other_pos, pos(others[1], &atoms));
                        let v3 = sub(other_pos, pos(others[2], &atoms));
                        if rd_len_sq(v1) < SQ_DIST_ZERO_TOL || rd_len_sq(v2) < SQ_DIST_ZERO_TOL || rd_len_sq(v3) < SQ_DIST_ZERO_TOL {
                            other_pos
                        } else {
                            let (v1, v2, v3) = (rd_normalize(v1), rd_normalize(v2), rd_normalize(v3));
                            let mut d;
                            if dot(v3, rd_cross(v1, v2)).abs() < 0.1 {
                                d = rd_cross(v1, v2);
                                if rd_len_sq(d) < SQ_DIST_ZERO_TOL {
                                    d = rd_cross(v1, v3);
                                    d = [d[0] * -1.0, d[1] * -1.0, d[2] * -1.0];
                                }
                                if rd_len_sq(d) < SQ_DIST_ZERO_TOL {
                                    d = rd_cross(v2, v3);
                                }
                                if rd_len_sq(d) < SQ_DIST_ZERO_TOL {
                                    return Err(format!("cannot place hydrogen on atom {}", other + 1));
                                }
                            } else {
                                d = add(add(v1, v2), v3);
                            }
                            d = rd_normalize(d);
                            place(d)
                        }
                    }
                    _ => return Err(format!("cannot place hydrogen on atom {} (degree {degree})", other + 1)),
                };
                atoms[idx].xyz = atom_pos;
            }
        }
        // The reference writes the hydrogenated molecule as an SDF (4 decimals, C printf rounding) and reads it back.
        for a in atoms.iter_mut() {
            for c in a.xyz.iter_mut() {
                *c = format!("{:.4}", *c).parse::<f64>().map_err(|e| e.to_string())?;
            }
        }
        Mol::new(atoms, bonds)
    }
}


/// Unit vectors from the atom towards `n_h` new hydrogens, given the unit vectors to its `neigh`.
pub fn hydrogen_directions(
    neigh: &[V3],
    n_h: usize,
    planar: bool,
    linear: bool,
    reference: Option<V3>,
) -> Option<Vec<V3>> {
    let k = neigh.len();
    let cos_t = -1.0 / 3.0; // tetrahedral
    match (k, n_h) {
        (0, _) => {
            // Isolated heavy atom: spread along fixed tetrahedral axes.
            let axes = [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ];
            Some(axes.iter().take(n_h).map(|a| unit(*a)).collect())
        }
        (1, 1) => {
            let u = neigh[0];
            let p = reference
                .map(|r| unit(sub(r, scale(u, dot(r, u)))))
                .filter(|p| norm(*p) > 0.5)
                .unwrap_or_else(|| perpendicular(u));
            if linear {
                return Some(vec![scale(u, -1.0)]);
            }
            // Anti to the reference: the H leans away from it.
            let cos: f64 = if planar { -0.5 } else { cos_t };
            let sin = (1.0 - cos * cos).sqrt();
            Some(vec![unit(add(scale(u, cos), scale(p, -sin)))])
        }
        (1, 2) if planar => {
            let u = neigh[0];
            let p = reference
                .map(|r| unit(sub(r, scale(u, dot(r, u)))))
                .filter(|p| norm(*p) > 0.5)
                .unwrap_or_else(|| perpendicular(u));
            let (cos, sin) = (-0.5, 0.75f64.sqrt());
            Some(vec![
                unit(add(scale(u, cos), scale(p, sin))),
                unit(add(scale(u, cos), scale(p, -sin))),
            ])
        }
        (1, 2) => {
            // Pyramidal NH2: two of the three staggered positions, the lone pair takes the one anti to
            // the reference.
            let u = neigh[0];
            let p = reference
                .map(|r| unit(sub(r, scale(u, dot(r, u)))))
                .filter(|p| norm(*p) > 0.5)
                .unwrap_or_else(|| perpendicular(u));
            let q = cross(u, p);
            let sin = (1.0 - cos_t * cos_t).sqrt();
            let mut out = Vec::new();
            for m in 1..3 {
                let phi = std::f64::consts::PI + m as f64 * 2.0 * std::f64::consts::PI / 3.0;
                let radial = add(scale(p, phi.reference_cos()), scale(q, phi.reference_sin()));
                out.push(unit(add(scale(u, cos_t), scale(radial, sin))));
            }
            Some(out)
        }
        (1, 3) => {
            let u = neigh[0];
            let p = reference
                .map(|r| unit(sub(r, scale(u, dot(r, u)))))
                .filter(|p| norm(*p) > 0.5)
                .unwrap_or_else(|| perpendicular(u));
            let q = cross(u, p);
            let sin = (1.0 - cos_t * cos_t).sqrt();
            let mut out = Vec::new();
            for m in 0..3 {
                let phi = std::f64::consts::PI + m as f64 * 2.0 * std::f64::consts::PI / 3.0;
                let radial = add(scale(p, phi.reference_cos()), scale(q, phi.reference_sin()));
                out.push(unit(add(scale(u, cos_t), scale(radial, sin))));
            }
            Some(out)
        }
        (2, 1) => {
            let s = add(neigh[0], neigh[1]);
            if norm(s) < 1e-6 {
                // Linear arrangement with one hydrogen to add: perpendicular.
                return Some(vec![perpendicular(neigh[0])]);
            }
            Some(vec![unit(scale(s, -1.0))])
        }
        (2, 2) => {
            let bis = unit(scale(add(neigh[0], neigh[1]), -1.0));
            let mut normal = cross(neigh[0], neigh[1]);
            if norm(normal) < 1e-6 {
                normal = perpendicular(neigh[0]);
            }
            let normal = unit(normal);
            let (c, s) = (54.735_f64.to_radians().reference_cos(), 54.735_f64.to_radians().reference_sin());
            Some(vec![
                unit(add(scale(bis, c), scale(normal, s))),
                unit(add(scale(bis, c), scale(normal, -s))),
            ])
        }
        (3, 1) => Some(vec![unit(scale(add(add(neigh[0], neigh[1]), neigh[2]), -1.0))]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a molecule from heavy atoms and Kekule bonds, coordinates all zero (perception only).
    pub fn mol(z: &[u8], charges: &[i32], bonds: &[(usize, usize, u8)]) -> Mol {
        let atoms = z
            .iter()
            .zip(charges)
            .map(|(&z, &charge)| Atom { z, charge, xyz: [0.0; 3] })
            .collect();
        let bonds = bonds.iter().map(|&(a, b, order)| Bond { a, b, order }).collect();
        Mol::new(atoms, bonds).unwrap()
    }

    fn ring_bonds(n: usize, orders: &[u8]) -> Vec<(usize, usize, u8)> {
        (0..n).map(|i| (i, (i + 1) % n, orders[i])).collect()
    }

    #[test]
    fn benzene_is_aromatic_and_cyclohexane_is_not() {
        let b = mol(&[6; 6], &[0; 6], &ring_bonds(6, &[2, 1, 2, 1, 2, 1]));
        let p = b.perceive();
        assert!(p.aromatic_atom.iter().all(|&x| x));
        assert!(p.aromatic_bond.iter().all(|&x| x));
        assert!(p.hyb.iter().all(|&h| h == Hyb::Sp2));
        assert_eq!(p.implicit_h, vec![1; 6]);
        let c = mol(&[6; 6], &[0; 6], &ring_bonds(6, &[1; 6]));
        let p = c.perceive();
        assert!(p.aromatic_atom.iter().all(|&x| !x));
        assert!(p.hyb.iter().all(|&h| h == Hyb::Sp3));
        assert_eq!(p.implicit_h, vec![2; 6]);
    }

    #[test]
    fn pyrrole_pyridine_and_pyridone_are_aromatic() {
        // pyrrole: N1 C C C C with two C=C
        let pyrrole = mol(&[7, 6, 6, 6, 6], &[0; 5], &ring_bonds(5, &[1, 2, 1, 2, 1]));
        assert!(pyrrole.perceive().aromatic_atom.iter().all(|&x| x));
        // pyridone: ring N, C(=O), C=C, C=C with exocyclic C=O
        let mut b = ring_bonds(6, &[1, 1, 2, 1, 2, 1]);
        b.push((1, 6, 2));
        let pyridone = mol(&[7, 6, 6, 6, 6, 6, 8], &[0; 7], &b);
        let p = pyridone.perceive();
        assert!(p.aromatic_atom[..6].iter().all(|&x| x), "pyridone ring: {:?}", p.aromatic_atom);
        // quinone ring is not aromatic
        let mut q = ring_bonds(6, &[1, 2, 1, 1, 2, 1]);
        q.push((0, 6, 2));
        q.push((3, 7, 2));
        let quinone = mol(&[6, 6, 6, 6, 6, 6, 8, 8], &[0; 8], &q);
        assert!(quinone.perceive().aromatic_atom[..6].iter().all(|&x| !x));
    }

    #[test]
    fn fused_ring_systems_are_perceived_as_a_whole() {
        // indole, Kekule form with the pyrrole C2=C3 double and the benzene alternation:
        // atoms: 0 N1, 1 C2, 2 C3, 3 C3a, 4 C4, 5 C5, 6 C6, 7 C7, 8 C7a
        let bonds = [
            (0, 1, 1),
            (1, 2, 2),
            (2, 3, 1),
            (3, 4, 2),
            (4, 5, 1),
            (5, 6, 2),
            (6, 7, 1),
            (7, 8, 2),
            (8, 3, 1),
            (8, 0, 1),
        ];
        let indole = mol(&[7, 6, 6, 6, 6, 6, 6, 6, 6], &[0; 9], &bonds);
        let p = indole.perceive();
        assert!(p.aromatic_atom.iter().all(|&x| x), "indole: {:?}", p.aromatic_atom);
        // The ring-fusion bond is aromatic.
        assert!(p.aromatic_bond[8]);
        assert_eq!(p.rings.len(), 2);
    }

    #[test]
    fn amide_and_aniline_nitrogens_are_sp2_but_an_amine_is_sp3() {
        // CH3-C(=O)-NH2 : atoms C0 C1 O2 N3
        let amide = mol(&[6, 6, 8, 7], &[0; 4], &[(0, 1, 1), (1, 2, 2), (1, 3, 1)]);
        let p = amide.perceive();
        assert_eq!(p.hyb[3], Hyb::Sp2);
        assert_eq!(p.hyb[1], Hyb::Sp2);
        assert_eq!(p.hyb[0], Hyb::Sp3);
        // methylamine
        let amine = mol(&[6, 7], &[0; 2], &[(0, 1, 1)]);
        assert_eq!(amine.perceive().hyb[1], Hyb::Sp3);
        // sulfonamide N stays sp3: the S is not a conjugation candidate
        let sulfonamide = mol(&[6, 16, 8, 8, 7], &[0; 5], &[(0, 1, 1), (1, 2, 2), (1, 3, 2), (1, 4, 1)]);
        assert_eq!(sulfonamide.perceive().hyb[4], Hyb::Sp3);
        // nitrile carbon is sp
        let nitrile = mol(&[6, 6, 7], &[0; 3], &[(0, 1, 1), (1, 2, 3)]);
        assert_eq!(nitrile.perceive().hyb[1], Hyb::Sp);
    }

    #[test]
    fn charged_atoms_use_the_isoelectronic_valence() {
        // NH4+: N with charge +1 and no bonds gets four hydrogens; carboxylate O- gets none.
        let ammonium = mol(&[7, 6], &[1, 0], &[(0, 1, 1)]);
        assert_eq!(ammonium.implicit_h_count(0), 3);
        let carboxylate = mol(&[6, 6, 8, 8], &[0, 0, 0, -1], &[(0, 1, 1), (1, 2, 2), (1, 3, 1)]);
        assert_eq!(carboxylate.implicit_h_count(3), 0);
        assert_eq!(carboxylate.implicit_h_count(0), 3);
    }

    #[test]
    fn added_hydrogens_have_ideal_geometry_and_come_after_the_heavy_atoms() {
        let atoms = vec![
            Atom { z: 6, charge: 0, xyz: [0.0, 0.0, 0.0] },
            Atom { z: 6, charge: 0, xyz: [1.52, 0.0, 0.0] },
            Atom { z: 8, charge: 0, xyz: [2.2, 1.2, 0.0] },
        ];
        let bonds = vec![Bond { a: 0, b: 1, order: 1 }, Bond { a: 1, b: 2, order: 1 }];
        let m = Mol::new(atoms, bonds).unwrap();
        let h = m.with_explicit_hydrogens().unwrap();
        // CH3 (3 H) + CH2 (2 H) + OH (1 H)
        assert_eq!(h.len(), 3 + 6);
        for (i, atom) in h.atoms.iter().enumerate() {
            assert_eq!(atom.z == 1, i >= 3, "atom {i}");
        }
        for i in 0..3 {
            let p = h.perceive();
            assert_eq!(p.implicit_h[i], 0);
        }
        for bond in h.bonds.iter().filter(|b| h.atoms[b.b].z == 1) {
            let d = norm(sub(h.atoms[bond.a].xyz, h.atoms[bond.b].xyz));
            assert!((0.9..1.15).contains(&d), "X-H length {d}");
        }
        // Tetrahedral: the H-C-H angle on the methyl carbon is close to 109.5 degrees.
        let hs: Vec<usize> = h.adj[0].iter().map(|&(j, _)| j).filter(|&j| h.atoms[j].z == 1).collect();
        assert_eq!(hs.len(), 3);
        let u = |j: usize| unit(sub(h.atoms[j].xyz, h.atoms[0].xyz));
        let angle = dot(u(hs[0]), u(hs[1])).reference_acos().to_degrees();
        assert!((angle - 109.47).abs() < 0.5, "H-C-H {angle}");
    }
}
