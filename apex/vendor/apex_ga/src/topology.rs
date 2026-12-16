//! Ligand torsion topology in the caller's own atom order.
//!
//! This is the pure-Rust replacement for `kitedock.ligand.Ligand` plus `kitedock.fastpose.PoseBuilder`,
//! which needed RDKit. The rules are the ones those modules apply, in the same order:
//!
//! * rotatable bonds are oriented outward from the root fragment (`ligand._orient`): cut every rotatable
//!   bond, take the fragment with the most heavy atoms as the root (ties go to the lowest fragment index),
//!   then walk outward, so every bond is stored as (parent, child);
//! * the moving set of a bond is everything reachable from the child without crossing back over the bond;
//!   reaching the parent means the bond is inside a ring and is refused;
//! * moving sets must be nested or disjoint, which is what makes the parent-before-child order valid;
//! * the root fragment is whatever no torsion moves, and the pose centre is the mean of its heavy atoms
//!   (all of its atoms when it has none);
//! * torsions are applied longest moving set first, ties in input order (Python's stable sort, mirrored
//!   here by a stable sort).
//!
//! Atom indices are the caller's throughout: index `i` of `coords` is index `i` of every pose this crate
//! returns. Mapping to and from a canonical search order is the caller's business, so a pose never has to
//! be permuted on the way out.

use crate::pose::PoseArrays;

/// Everything the pose builder needs about one ligand.
#[derive(Clone, Debug)]
pub struct LigandTopology {
    coords: Vec<[f64; 3]>,
    atomic_numbers: Vec<i32>,
    rot_bonds: Vec<[usize; 2]>,
    moving: Vec<Vec<usize>>,
    order: Vec<usize>,
    root: Vec<usize>,
    root_heavy: Vec<usize>,
    heavy: Vec<usize>,
    center: [f64; 3],
}

impl LigandTopology {
    /// `bonds` is the full connectivity, `rotatable_bonds` the subset to turn into torsions; both are
    /// unordered pairs of indices into `coords`. Orientation, moving sets and the root fragment are derived
    /// here, so the caller does not have to agree with us on any of them.
    pub fn new(
        coords: Vec<[f64; 3]>,
        atomic_numbers: Vec<i32>,
        bonds: &[[usize; 2]],
        rotatable_bonds: &[[usize; 2]],
    ) -> Result<Self, String> {
        let n = coords.len();
        if n == 0 {
            return Err("ligand has no atoms".into());
        }
        if atomic_numbers.len() != n {
            return Err(format!(
                "atomic numbers ({}) and coordinates ({n}) disagree",
                atomic_numbers.len()
            ));
        }
        if coords.iter().flatten().any(|v| !v.is_finite()) {
            return Err("ligand coordinates must all be finite".into());
        }
        let mut adj = vec![Vec::new(); n];
        for &[a, b] in bonds {
            if a >= n || b >= n {
                return Err(format!("bond ({a},{b}) is outside the ligand"));
            }
            if a == b {
                return Err(format!("atom {a} is bonded to itself"));
            }
            if !adj[a].contains(&b) {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for row in &mut adj {
            row.sort_unstable();
        }
        for &[a, b] in rotatable_bonds {
            if a >= n || b >= n {
                return Err(format!("rotatable bond ({a},{b}) is outside the ligand"));
            }
            if !adj[a].contains(&b) {
                return Err(format!("rotatable bond ({a},{b}) is not a bond"));
            }
        }
        let rot_bonds = orient(n, &adj, &atomic_numbers, rotatable_bonds)?;
        Self::assemble(coords, atomic_numbers, adj, rot_bonds)
    }

    /// Like [`LigandTopology::new`] but the torsions are already oriented (parent, child) and in their final order,
    /// as the BRANCH lines of a PDBQT torsion tree give them (`Ligand.from_files`). Nothing is re-oriented or
    /// re-ordered, so the chromosome layout follows the caller's tree exactly.
    pub fn from_oriented(
        coords: Vec<[f64; 3]>,
        atomic_numbers: Vec<i32>,
        bonds: &[[usize; 2]],
        oriented: &[[usize; 2]],
    ) -> Result<Self, String> {
        let n = coords.len();
        if n == 0 || atomic_numbers.len() != n {
            return Err("ligand has no atoms or its atomic numbers disagree".into());
        }
        let mut adj = vec![Vec::new(); n];
        for &[a, b] in bonds {
            if a >= n || b >= n || a == b {
                return Err(format!("bond ({a},{b}) is invalid"));
            }
            if !adj[a].contains(&b) {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for row in &mut adj {
            row.sort_unstable();
        }
        for &[a, b] in oriented {
            if a >= n || b >= n || !adj[a].contains(&b) {
                return Err(format!("rotatable bond ({a},{b}) is not a bond"));
            }
        }
        Self::assemble(coords, atomic_numbers, adj, oriented.to_vec())
    }

    fn assemble(
        coords: Vec<[f64; 3]>,
        atomic_numbers: Vec<i32>,
        adj: Vec<Vec<usize>>,
        rot_bonds: Vec<[usize; 2]>,
    ) -> Result<Self, String> {
        let n = coords.len();
        let mut moving = Vec::with_capacity(rot_bonds.len());
        for &[j, k] in &rot_bonds {
            moving.push(moving_set(&adj, j, k)?);
        }
        for x in 0..moving.len() {
            for y in x + 1..moving.len() {
                if overlap(&moving[x], &moving[y])
                    && !subset(&moving[x], &moving[y])
                    && !subset(&moving[y], &moving[x])
                {
                    return Err("torsion tree is not nested".into());
                }
            }
        }
        let mut in_moving = vec![false; n];
        for set in &moving {
            for &a in set {
                in_moving[a] = true;
            }
        }
        let root: Vec<usize> = (0..n).filter(|&a| !in_moving[a]).collect();
        if root.is_empty() {
            return Err("root fragment is empty".into());
        }
        let heavy: Vec<usize> = (0..n).filter(|&a| atomic_numbers[a] > 1).collect();
        let root_heavy: Vec<usize> = root
            .iter()
            .copied()
            .filter(|&a| atomic_numbers[a] > 1)
            .collect();
        let centre_of = if root_heavy.is_empty() { &root } else { &root_heavy };
        let mut center = [0.0f64; 3];
        for &a in centre_of {
            for d in 0..3 {
                center[d] += coords[a][d];
            }
        }
        for value in &mut center {
            *value /= centre_of.len() as f64;
        }
        // Parent before child: the ancestor's moving set strictly contains its descendants'.
        let mut order: Vec<usize> = (0..rot_bonds.len()).collect();
        order.sort_by_key(|&t| std::cmp::Reverse(moving[t].len()));
        Ok(Self {
            coords,
            atomic_numbers,
            rot_bonds,
            moving,
            order,
            root,
            root_heavy,
            heavy,
            center,
        })
    }

    pub fn num_atoms(&self) -> usize {
        self.coords.len()
    }

    pub fn num_torsions(&self) -> usize {
        self.rot_bonds.len()
    }

    /// Input coordinates: the pose that zero torsions, zero rotation and zero translation reproduce.
    pub fn coords(&self) -> &[[f64; 3]] {
        &self.coords
    }

    pub fn atomic_numbers(&self) -> &[i32] {
        &self.atomic_numbers
    }

    /// Heavy atoms in the caller's order; RMSD and clustering run over these.
    pub fn heavy(&self) -> &[usize] {
        &self.heavy
    }

    pub fn root(&self) -> &[usize] {
        &self.root
    }

    pub fn root_heavy(&self) -> &[usize] {
        &self.root_heavy
    }

    pub fn center(&self) -> [f64; 3] {
        self.center
    }

    /// Rotatable bonds as (parent, child), oriented outward from the root fragment.
    pub fn rotatable_bonds(&self) -> &[[usize; 2]] {
        &self.rot_bonds
    }

    /// Atoms that torsion `t` moves, ascending.
    pub fn moving(&self, t: usize) -> &[usize] {
        &self.moving[t]
    }

    /// The arrays `pose::build_xyz` and `decode::decode` take.
    pub fn pose_arrays(&self) -> PoseArrays {
        let mut mv_ptr = Vec::with_capacity(self.moving.len() + 1);
        let mut mv_idx = Vec::new();
        mv_ptr.push(0usize);
        for set in &self.moving {
            mv_idx.extend_from_slice(set);
            mv_ptr.push(mv_idx.len());
        }
        PoseArrays {
            xyz0: self.coords.clone(),
            center: self.center,
            order: self.order.clone(),
            bond_j: self.rot_bonds.iter().map(|b| b[0]).collect(),
            bond_k: self.rot_bonds.iter().map(|b| b[1]).collect(),
            mv_ptr,
            mv_idx,
        }
    }
}

/// `ligand._orient`: rotatable bonds pointed away from the heaviest rigid fragment.
fn orient(
    n: usize,
    adj: &[Vec<usize>],
    atomic_numbers: &[i32],
    rotatable_bonds: &[[usize; 2]],
) -> Result<Vec<[usize; 2]>, String> {
    let cut: Vec<[usize; 2]> = rotatable_bonds
        .iter()
        .map(|&[a, b]| if a <= b { [a, b] } else { [b, a] })
        .collect();
    let is_cut = |a: usize, b: usize| {
        let pair = if a <= b { [a, b] } else { [b, a] };
        cut.contains(&pair)
    };
    let mut frag = vec![usize::MAX; n];
    let mut n_frag = 0usize;
    for start in 0..n {
        if frag[start] != usize::MAX {
            continue;
        }
        frag[start] = n_frag;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(a) = queue.pop_front() {
            for &b in &adj[a] {
                if frag[b] == usize::MAX && !is_cut(a, b) {
                    frag[b] = n_frag;
                    queue.push_back(b);
                }
            }
        }
        n_frag += 1;
    }
    let mut heavy_count = vec![0usize; n_frag];
    for a in 0..n {
        if atomic_numbers[a] > 1 {
            heavy_count[frag[a]] += 1;
        }
    }
    // max(range(nf), key=lambda f: (heavy_count[f], -f)): most heavy atoms, ties to the lowest index.
    let root_frag = (0..n_frag)
        .max_by_key(|&f| (heavy_count[f], std::cmp::Reverse(f)))
        .ok_or("ligand has no fragments")?;
    let mut seen = vec![false; n_frag];
    seen[root_frag] = true;
    let mut queue = std::collections::VecDeque::from([root_frag]);
    let mut oriented = Vec::with_capacity(rotatable_bonds.len());
    while let Some(f) = queue.pop_front() {
        for &[j, k] in rotatable_bonds {
            for (a, b) in [(j, k), (k, j)] {
                if frag[a] == f && !seen[frag[b]] {
                    seen[frag[b]] = true;
                    queue.push_back(frag[b]);
                    oriented.push([a, b]);
                }
            }
        }
    }
    if oriented.len() != rotatable_bonds.len() {
        return Err("rotatable bonds do not form a tree".into());
    }
    Ok(oriented)
}

/// Everything on the child side of (j, k); an in-ring bond is refused, as in `Ligand.__init__`.
fn moving_set(adj: &[Vec<usize>], j: usize, k: usize) -> Result<Vec<usize>, String> {
    let mut seen = vec![false; adj.len()];
    seen[k] = true;
    let mut queue = std::collections::VecDeque::from([k]);
    let mut out = vec![k];
    while let Some(a) = queue.pop_front() {
        for &b in &adj[a] {
            if a == k && b == j {
                continue;
            }
            if b == j {
                return Err(format!("rotatable bond ({j},{k}) is inside a ring"));
            }
            if !seen[b] {
                seen[b] = true;
                out.push(b);
                queue.push_back(b);
            }
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn overlap(a: &[usize], b: &[usize]) -> bool {
    a.iter().any(|x| b.contains(x))
}

fn subset(a: &[usize], b: &[usize]) -> bool {
    a.iter().all(|x| b.contains(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::build_xyz;

    /// C0-C1-C2-C3 with an H on C3: two rotatable bonds, the longer arm first.
    fn chain() -> LigandTopology {
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.3, 1.2, 0.0],
            [3.8, 1.2, 0.0],
            [4.2, 2.2, 0.0],
        ];
        let z = vec![6, 6, 6, 6, 1];
        let bonds = [[0, 1], [1, 2], [2, 3], [3, 4]];
        LigandTopology::new(coords, z, &bonds, &[[1, 2], [2, 3]]).unwrap()
    }

    #[test]
    fn root_is_the_heaviest_fragment_and_bonds_point_outward() {
        let t = chain();
        // Fragments after cutting (1,2) and (2,3): {0,1} two heavy, {2} one, {3,4} one heavy.
        assert_eq!(t.root(), &[0, 1]);
        assert_eq!(t.rotatable_bonds(), &[[1, 2], [2, 3]]);
        assert_eq!(t.moving(0), &[2, 3, 4]);
        assert_eq!(t.moving(1), &[3, 4]);
        // Longest moving set first.
        assert_eq!(t.pose_arrays().order, vec![0, 1]);
        assert_eq!(t.center(), [0.75, 0.0, 0.0]);
        assert_eq!(t.heavy(), &[0, 1, 2, 3]);
    }

    #[test]
    fn zero_parameters_reproduce_the_input_coordinates_in_input_order() {
        let t = chain();
        let p = t.pose_arrays();
        let mut out = vec![[0.0; 3]; t.num_atoms()];
        build_xyz(&p, &[0.0; 3], &[0.0; 3], &vec![0.0; t.num_torsions()], &mut out);
        assert_eq!(out, t.coords());
    }

    #[test]
    fn a_torsion_moves_only_its_own_side() {
        let t = chain();
        let p = t.pose_arrays();
        let mut out = vec![[0.0; 3]; t.num_atoms()];
        build_xyz(&p, &[0.0; 3], &[0.0; 3], &[0.0, 0.7], &mut out);
        for a in [0usize, 1, 2] {
            assert_eq!(out[a], t.coords()[a], "atom {a} must not move");
        }
        assert_eq!(out[3], t.coords()[3], "the bond axis atom must not move");
        assert!(
            (0..3).any(|d| (out[4][d] - t.coords()[4][d]).abs() > 1e-9),
            "the downstream atom must move"
        );
    }

    #[test]
    fn ring_bonds_and_broken_input_are_refused() {
        // Triangle: every bond is in the ring.
        let coords = vec![[0.0; 3], [1.5, 0.0, 0.0], [0.7, 1.3, 0.0]];
        let z = vec![6, 6, 6];
        let bonds = [[0, 1], [1, 2], [0, 2]];
        // Cutting a ring bond leaves the ligand in one piece, so the bond can never be oriented outward.
        let err = LigandTopology::new(coords.clone(), z.clone(), &bonds, &[[0, 1]]).unwrap_err();
        assert!(err.contains("do not form a tree"), "{err}");

        let err = LigandTopology::new(coords.clone(), z.clone(), &bonds, &[[0, 2], [1, 2]]).unwrap_err();
        assert!(err.contains("do not form a tree"), "{err}");

        let err = LigandTopology::new(coords.clone(), z.clone(), &bonds[..2], &[[0, 2]]).unwrap_err();
        assert!(err.contains("is not a bond"), "{err}");

        let err = LigandTopology::new(coords, vec![6, 6], &bonds, &[]).unwrap_err();
        assert!(err.contains("disagree"), "{err}");
    }

    #[test]
    fn a_rigid_ligand_has_no_torsions_and_centres_on_its_heavy_atoms() {
        let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 1.0]];
        let t = LigandTopology::new(coords, vec![6, 8, 1], &[[0, 1], [0, 2]], &[]).unwrap();
        assert_eq!(t.num_torsions(), 0);
        assert_eq!(t.root(), &[0, 1, 2]);
        assert_eq!(t.center(), [1.0, 0.0, 0.0]);
    }
}
