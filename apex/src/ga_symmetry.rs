//! Exact graph automorphisms used to cluster KITE-GA candidates in the input SDF order.
use apex_ga::prepare::mol::{cross, dot, sub, Mol};
use kite3_search::io::MoleculeTopology;

const UNMAPPED: usize = usize::MAX;
const MAX_MAPS: usize = 4096;
const MAX_NODES: usize = 200_000;

pub(crate) fn ligand_maps(
    sdf: &str,
    topology: &MoleculeTopology,
    hydrogenated_sdf: Option<&str>,
) -> Result<Vec<Vec<usize>>, String> {
    let mol = apex_ga::prepare::sdf::parse_molecule(sdf)?;
    let n = mol.len();
    if n != topology.orig_atom_indices.len() {
        return Err("ligand atom order and topology have different lengths".into());
    }
    let hydrogen_counts = if let Some(sdf) = hydrogenated_sdf {
        let prepared = apex_ga::prepare::sdf::parse_molecule(sdf)?;
        let heavy = prepared.atoms.iter().enumerate().filter(|(_, atom)| atom.z != 1);
        let mut counts = Vec::with_capacity(n);
        for (atom, (i, source)) in mol.atoms.iter().zip(heavy.clone()) {
            if atom.z != source.z || atom.charge != source.charge {
                return Err("KITE-GA preparation changed heavy-atom order or charges".into());
            }
            counts.push(prepared.adj[i].iter().filter(|&&(j, _)| prepared.atoms[j].z == 1).count());
        }
        if counts.len() != n || heavy.count() != n {
            return Err("KITE-GA preparation changed the heavy-atom count".into());
        }
        counts
    } else {
        vec![0; n]
    };
    let chiral: Vec<[usize; 4]> = topology
        .chiral_quads
        .iter()
        .map(|q| q.map(|i| topology.orig_atom_indices[i]))
        .collect();
    let mut labels = Vec::with_capacity(n);
    let mut edges = vec![vec![0; n]; n];
    let perception = mol.perceive();
    for (i, atom) in mol.atoms.iter().enumerate() {
        labels.push((
            atom.z,
            atom.charge,
            mol.degree(i),
            hydrogen_counts[i],
            chiral.iter().any(|q| q[0] == i),
        ));
    }
    for (idx, b) in mol.bonds.iter().enumerate() {
        let kind = if perception.aromatic_bond[idx] {
            4
        } else {
            b.order
        };
        edges[b.a][b.b] = kind;
        edges[b.b][b.a] = kind;
    }
    let mut colors = color_indices(&labels);
    loop {
        let signatures: Vec<_> = mol
            .adj
            .iter()
            .enumerate()
            .map(|(i, adj)| {
                let mut neighbors: Vec<_> =
                    adj.iter().map(|&(j, _)| (edges[i][j], colors[j])).collect();
                neighbors.sort_unstable();
                (colors[i], neighbors)
            })
            .collect();
        let refined = color_indices(&signatures);
        if colors == refined {
            break;
        }
        colors = refined;
    }

    let options: Vec<Vec<usize>> = colors
        .iter()
        .map(|&color| (0..n).filter(|&i| colors[i] == color).collect())
        .collect();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by_key(|&i| (options[i].len(), std::cmp::Reverse(mol.degree(i)), i));
    let mut state = MappingSearch {
        mol: &mol,
        chiral: &chiral,
        edges: &edges,
        options: &options,
        order: &order,
        map: vec![UNMAPPED; n],
        used: vec![false; n],
        results: Vec::new(),
        remaining: MAX_NODES,
    };
    if !state.visit(0) {
        // Use the identity when the symmetry enumeration is impractically large.
        return Ok(vec![(0..n).collect()]);
    }
    state.results.sort_unstable();
    Ok(state.results)
}

fn color_indices<T: Ord + Clone>(labels: &[T]) -> Vec<usize> {
    let mut unique = labels.to_vec();
    unique.sort_unstable();
    unique.dedup();
    labels
        .iter()
        .map(|label| unique.binary_search(label).unwrap())
        .collect()
}

struct MappingSearch<'a> {
    mol: &'a Mol,
    chiral: &'a [[usize; 4]],
    edges: &'a [Vec<u8>],
    options: &'a [Vec<usize>],
    order: &'a [usize],
    map: Vec<usize>,
    used: Vec<bool>,
    results: Vec<Vec<usize>>,
    remaining: usize,
}

impl MappingSearch<'_> {
    fn visit(&mut self, depth: usize) -> bool {
        if self.remaining == 0 || self.results.len() >= MAX_MAPS {
            return false;
        }
        self.remaining -= 1;
        if depth == self.order.len() {
            if self.chiral.iter().all(|&quad| {
                let mapped = quad.map(|i| self.map[i]);
                handedness(self.mol, quad) == handedness(self.mol, mapped)
            }) {
                self.results.push(self.map.clone());
            }
            return true;
        }
        let src = self.order[depth];
        for &dest in &self.options[src] {
            if self.used[dest]
                || self.order[..depth]
                    .iter()
                    .any(|&other| self.edges[src][other] != self.edges[dest][self.map[other]])
            {
                continue;
            }
            self.used[dest] = true;
            self.map[src] = dest;
            if !self.visit(depth + 1) {
                return false;
            }
            self.used[dest] = false;
            self.map[src] = UNMAPPED;
        }
        true
    }
}

fn handedness(mol: &Mol, quad: [usize; 4]) -> i8 {
    let [c, a, b, d] = quad.map(|i| mol.atoms[i].xyz);
    let triple = dot(sub(a, c), cross(sub(b, c), sub(d, c)));
    if triple > 1e-10 {
        1
    } else if triple < -1e-10 {
        -1
    } else {
        0
    }
}
