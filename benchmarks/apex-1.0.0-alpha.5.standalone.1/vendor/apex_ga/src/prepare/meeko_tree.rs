//! Adapted from Meeko 0.8.0 (Forli Lab). See LICENSE-MEEKO.txt for LGPL 2.1 terms.
//! The Rust translation and KITE-GA integration modify the upstream preparation logic.
//! Torsion tree of the original KITE-GA ligand input, derived from the molecule the way Meeko 0.8.0 derives it for
//! `MoleculePreparation(rigid_macrocycles=True)` followed by `Ligand.from_files` (which reads the BRANCH lines):
//!
//! 1. hydrogens that are not bonded to N, O, F, P or S are merged into their heavy atom (AutoDock type `H`, ignored);
//! 2. every non-aromatic single bond is rotatable, except amide bonds `[NX3]-[CX3]=[O,N,S]` (a tertiary amide whose two
//!    other substituents are not topologically equivalent may rotate), bonds beside a triple bond (`[*]-[*]#[*]-[*]`,
//!    nitriles) and every ring bond (rigid macrocycles); a triple bond between two single bonds is rotatable;
//! 3. the molecule is cut at the rotatable bonds into rigid groups by a recursive walk from the first non-ignored atom;
//! 4. the root group is the centre of the group tree (leaves stripped until one or two groups remain, the larger one wins
//!    a tie of two);
//! 5. single-atom groups hanging on one edge (the H of a hydroxyl, a methyl carbon, a halogen) are merged into their
//!    neighbour, which removes their bond from the rotatable set;
//! 6. the BRANCH order is the depth-first walk of the group graph from the root, each branch oriented (parent, child).
//!
//! The result is `(begin, child)` per BRANCH line, in line order, as `Ligand.rot_bonds`.

use super::mol::{Mol, Perception};
use std::collections::HashMap;

struct Walk {
    visited: Vec<bool>,
    count: usize,
    group_of: Vec<usize>,
    members: Vec<Vec<usize>>,
    connectivity: HashMap<(usize, usize), (usize, usize)>,
    graph: Vec<Vec<usize>>,
}

/// Topological equivalence classes by colour refinement (stand-in for `CanonicalRankAtoms(breakTies=False)`).
fn equivalence_classes(m: &Mol, p: &Perception) -> Vec<usize> {
    let n = m.len();
    let mut colour: Vec<u64> = (0..n)
        .map(|i| ((m.z(i) as u64) << 32) | (((m.atoms[i].charge + 8) as u64) << 16) | ((m.degree(i) as u64) << 8) | p.aromatic_atom[i] as u64)
        .collect();
    for _ in 0..n.max(1) {
        let mut next = Vec::with_capacity(n);
        for i in 0..n {
            let mut sig: Vec<(u64, u8, bool)> = m.adj[i]
                .iter()
                .map(|&(j, bi)| (colour[j], m.bonds[bi].order, p.aromatic_bond[bi]))
                .collect();
            sig.sort_unstable();
            let mut h: u64 = colour[i].wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for (c, o, a) in sig {
                h = (h ^ c).wrapping_mul(0x1000_0000_01B3).rotate_left(13) ^ ((o as u64) << 1 | a as u64);
            }
            next.push(h);
        }
        let distinct = |v: &Vec<u64>| {
            let mut s = v.clone();
            s.sort_unstable();
            s.dedup();
            s.len()
        };
        let stable = distinct(&next) == distinct(&colour);
        colour = next;
        if stable {
            break;
        }
    }
    let mut ids: Vec<u64> = colour.clone();
    ids.sort_unstable();
    ids.dedup();
    colour.iter().map(|c| ids.binary_search(c).unwrap()).collect()
}

fn is_single(m: &Mol, p: &Perception, bi: usize) -> bool {
    m.bonds[bi].order == 1 && !p.aromatic_bond[bi]
}

fn is_double(m: &Mol, p: &Perception, bi: usize) -> bool {
    m.bonds[bi].order == 2 && !p.aromatic_bond[bi]
}

/// `BranchOrder`: the oriented rotatable bonds of the Meeko torsion tree, in PDBQT BRANCH order.
pub fn meeko_rot_bonds(m: &Mol, p: &Perception) -> Result<Vec<[usize; 2]>, String> {
    let n = m.len();
    // Neighbour lists in bond order, as `RDKitMoleculeSetup.init_bond` builds `atom.graph`.
    let mut graph: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &m.bonds {
        graph[b.a].push(b.b);
        graph[b.b].push(b.a);
    }
    // 1. merged (ignored) hydrogens
    let mut ignore = vec![false; n];
    for i in 0..n {
        if m.z(i) == 1 {
            if graph[i].len() != 1 {
                return Err(format!("hydrogen {} has {} neighbours; Meeko merges only terminal hydrogens", i + 1, graph[i].len()));
            }
            ignore[i] = !matches!(m.z(graph[i][0]), 7 | 8 | 9 | 15 | 16);
        }
    }
    // 2. rotatable bonds
    let nb = m.bonds.len();
    let key = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
    let mut amide: Vec<(usize, usize)> = Vec::new();
    let sp2_x = |c: usize| -> Vec<usize> {
        m.adj[c]
            .iter()
            .filter(|&&(x, bi)| is_double(m, p, bi) && !p.aromatic_atom[x] && matches!(m.z(x), 7 | 8 | 16))
            .map(|&(x, _)| x)
            .collect()
    };
    let mut amide_pat: Vec<(usize, usize, usize)> = Vec::new(); // (N, C, X) in match order
    for nn in 0..n {
        if m.z(nn) != 7 || p.aromatic_atom[nn] || m.degree(nn) != 3 {
            continue;
        }
        for &(c, bi) in &m.adj[nn] {
            if m.z(c) != 6 || p.aromatic_atom[c] || m.degree(c) != 3 || !is_single(m, p, bi) {
                continue;
            }
            for x in sp2_x(c) {
                if x != nn {
                    amide.push(key(nn, c));
                    amide_pat.push((nn, c, x));
                }
            }
        }
    }
    let eq = equivalence_classes(m, p);
    let n_amide0 = amide.len();
    let mut removed = 0;
    let mut seen_sets: Vec<Vec<usize>> = Vec::new();
    for &(nn, c, x) in &amide_pat {
        let others: Vec<usize> = graph[nn].iter().copied().filter(|&j| j != c && m.z(j) != 1).collect();
        if others.len() != 2 {
            continue;
        }
        let mut set = vec![nn, others[0], others[1], c, x];
        set.sort_unstable();
        if seen_sets.contains(&set) {
            continue; // uniquify=True keeps one match per atom set
        }
        seen_sets.push(set);
        if eq[others[0]] != eq[others[1]] {
            if let Some(pos) = amide.iter().position(|&k| k == key(nn, c)) {
                amide.remove(pos);
                removed += 1;
            }
        }
    }
    debug_assert_eq!(n_amide0, removed + amide.len());
    let mut single_to_rigidify: Vec<(usize, usize)> = Vec::new();
    let mut triple_to_rotate: Vec<(usize, usize)> = Vec::new();
    for bi in 0..nb {
        let b = m.bonds[bi];
        if b.order != 3 || p.aromatic_bond[bi] {
            continue;
        }
        for (j, k) in [(b.a, b.b), (b.b, b.a)] {
            for &(i, bij) in &m.adj[j] {
                if i == k || !is_single(m, p, bij) {
                    continue;
                }
                // [*]-[*]#[*X1]: nitrile and alike
                if m.degree(k) == 1 {
                    single_to_rigidify.push(key(i, j));
                }
                for &(mm, bkm) in &m.adj[k] {
                    if mm == j || mm == i || !is_single(m, p, bkm) {
                        continue;
                    }
                    triple_to_rotate.push(key(j, k));
                    single_to_rigidify.push(key(i, j));
                    single_to_rigidify.push(key(k, mm));
                }
            }
        }
    }
    let mut rotatable = vec![false; nb];
    let mut ring_bond = vec![false; nb];
    for bi in 0..nb {
        let b = m.bonds[bi];
        let k = key(b.a, b.b);
        let mut r = is_single(m, p, bi);
        if amide.contains(&k) {
            r = false;
        }
        if single_to_rigidify.contains(&k) {
            r = false;
        }
        if triple_to_rotate.contains(&k) {
            r = true;
        }
        ring_bond[bi] = p.ring_bonds[bi];
        if ring_bond[bi] {
            r = false; // rigid macrocycles: every ring bond rigid
        }
        rotatable[bi] = r;
    }
    let bond_of = |a: usize, b: usize| m.bond_between(a, b).expect("bond");
    // 3. rigid group walk
    let start = (0..n).find(|&i| !ignore[i]).ok_or("molecule has only merged atoms")?;
    let mut w = Walk {
        visited: vec![false; n],
        count: 0,
        group_of: vec![usize::MAX; n],
        members: Vec::new(),
        connectivity: HashMap::new(),
        graph: Vec::new(),
    };
    fn walk(m: &Mol, graph: &[Vec<usize>], ignore: &[bool], rotatable: &[bool], w: &mut Walk, start: usize, bond_of: &dyn Fn(usize, usize) -> usize) -> Result<(), String> {
        w.visited[start] = true;
        w.group_of[start] = w.count;
        let rigid_index = w.count;
        let mut sprouts: Vec<(usize, usize)> = Vec::new();
        let mut members = vec![start];
        let mut idx = 0;
        while idx < members.len() {
            let current = members[idx];
            if ignore[current] {
                idx += 1;
                continue;
            }
            for &neigh in &graph[current] {
                if ignore[neigh] {
                    continue;
                }
                let bi = bond_of(current, neigh);
                if w.visited[neigh] {
                    if !rotatable[bi] && rigid_index != w.group_of[neigh] {
                        return Err("flexible bonds within rigid group".into());
                    }
                    continue;
                }
                if rotatable[bi] {
                    sprouts.push((current, neigh));
                } else {
                    members.push(neigh);
                    w.group_of[neigh] = rigid_index;
                    w.visited[neigh] = true;
                }
            }
            idx += 1;
        }
        let _ = m;
        while w.members.len() <= rigid_index {
            w.members.push(Vec::new());
            w.graph.push(Vec::new());
        }
        w.members[rigid_index] = members;
        for (current, neigh) in sprouts {
            if w.visited[neigh] {
                continue;
            }
            w.count += 1;
            let next = w.count;
            w.connectivity.insert((rigid_index, next), (current, neigh));
            w.connectivity.insert((next, rigid_index), (neigh, current));
            while w.members.len() <= next {
                w.members.push(Vec::new());
                w.graph.push(Vec::new());
            }
            w.graph[rigid_index].push(next);
            w.graph[next].push(rigid_index);
            walk(m, graph, ignore, rotatable, w, neigh, bond_of)?;
        }
        Ok(())
    }
    walk(m, &graph, &ignore, &rotatable, &mut w, start, &bond_of)?;
    let n_visible = (0..n).filter(|&i| !ignore[i]).count();
    if w.visited.iter().filter(|&&v| v).count() != n_visible {
        return Err("flexibility model does not visit every atom".into());
    }
    // 4. root group: strip leaves
    let mut alive: Vec<bool> = vec![true; w.graph.len()];
    let mut g: Vec<Vec<usize>> = w.graph.clone();
    while alive.iter().filter(|&&a| a).count() > 2 {
        let leaves: Vec<usize> = (0..g.len()).filter(|&v| alive[v] && g[v].len() == 1).collect();
        if leaves.is_empty() {
            break;
        }
        for leaf in leaves {
            for v in 0..g.len() {
                if alive[v] {
                    g[v].retain(|&x| x != leaf);
                }
            }
            alive[leaf] = false;
        }
    }
    let remaining: Vec<usize> = (0..g.len()).filter(|&v| alive[v]).collect();
    let root = match remaining.len() {
        0 => 0,
        1 => remaining[0],
        _ => {
            let (r1, r2) = (remaining[0], remaining[1]);
            if w.members[r1].len() >= w.members[r2].len() { r1 } else { r2 }
        }
    };
    // 5. merge single-atom terminal groups into their host
    let mut remove: Vec<(usize, usize)> = Vec::new();
    for (gi, members) in w.members.iter().enumerate() {
        if members.len() == 1 && w.graph[gi].len() == 1 && gi != root {
            remove.push((gi, members[0]));
        }
    }
    let mut gone = vec![false; w.graph.len()];
    for (gi, atom) in remove {
        let host = w.graph[gi][0];
        gone[gi] = true;
        w.members[host].push(atom);
        w.graph[host].retain(|&x| x != gi);
        w.graph[gi].clear();
        w.connectivity.remove(&(host, gi));
        w.connectivity.remove(&(gi, host));
    }
    // 6. depth-first branch order from the root
    let mut out: Vec<[usize; 2]> = Vec::new();
    let mut seen = vec![false; w.graph.len()];
    fn branches(node: usize, w: &Walk, seen: &mut Vec<bool>, out: &mut Vec<[usize; 2]>) {
        seen[node] = true;
        for &neigh in &w.graph[node] {
            if seen[neigh] {
                continue;
            }
            let (begin, next) = w.connectivity[&(node, neigh)];
            out.push([begin, next]);
            branches(neigh, w, seen, out);
        }
    }
    branches(root, &w, &mut seen, &mut out);
    let _ = gone;
    Ok(out)
}
