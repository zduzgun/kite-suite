//! Deterministic 3D->2D ligand projection, covalent/ring perception, interaction typing,
//! collision-free pocket layout, and chain sequence ribbon clustering for 2D diagrams.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;

use kite_proto::{
    fnv1a32, DiagramBondOrder, DiagramContactEdge, DiagramInteractionKind, DiagramLigandAtom,
    DiagramLigandBond, DiagramLigandRing, DiagramResidueClass, DiagramResidueLink,
    DiagramResidueNode, DiagramRibbonSegment, DiagramSequenceGap, DiagramSidechainAtom,
    DiagramSidechainBond, DiagramWaterBridge, DiagramWaterLigandLink, DiagramWaterProteinLink,
    InteractionDiagram2dReport,
};

use crate::{analysis, formats, CoreError, ParsedAtom, StudioCore};

const IDEAL_BOND_LEN: f64 = 1.48;
const MAX_DIAGRAM_RESIDUES: usize = 8;

fn covalent_radius(elem: &str) -> f64 {
    match elem.trim().to_ascii_uppercase().as_str() {
        "H" | "D" => 0.31,
        "C" => 0.76,
        "N" => 0.71,
        "O" => 0.66,
        "F" => 0.57,
        "P" => 1.07,
        "S" => 1.05,
        "CL" => 1.02,
        "BR" => 1.20,
        "I" => 1.39,
        _ => 0.77,
    }
}

fn max_covalent_valence(elem: &str) -> usize {
    match elem.trim().to_ascii_uppercase().as_str() {
        "H" | "D" | "F" | "CL" | "BR" | "I" => 1,
        "O" => 2,
        "N" => 4,
        "C" => 4,
        "P" => 5,
        "S" => 6,
        _ => 4,
    }
}

fn format_element_symbol(elem: &str) -> String {
    let up = elem.trim().to_ascii_uppercase();
    match up.as_str() {
        "CL" => "Cl".to_string(),
        "BR" => "Br".to_string(),
        "FE" => "Fe".to_string(),
        "ZN" => "Zn".to_string(),
        "MG" => "Mg".to_string(),
        "CA" => "Ca".to_string(),
        "MN" => "Mn".to_string(),
        "" => "C".to_string(),
        other => other.to_string(),
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn perceive_ligand_bonds(
    atoms: &[ParsedAtom],
    xyz: &[[f64; 3]],
) -> Vec<(usize, usize, f64)> {
    let n = atoms.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        let ri = covalent_radius(&atoms[i].elem);
        for j in (i + 1)..n {
            let rj = covalent_radius(&atoms[j].elem);
            let d = dist3(xyz[i], xyz[j]);
            if d >= 0.45 && d <= ri + rj + 0.44 {
                adj[i].push((j, d));
                adj[j].push((i, d));
            }
        }
    }

    // Prune excess contacts beyond element valence by retaining shortest bonds.
    let mut allowed: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (i, nbrs) in adj.iter().enumerate() {
        let mut sorted = nbrs.clone();
        sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let cap = max_covalent_valence(&atoms[i].elem);
        for (j, _) in sorted.into_iter().take(cap) {
            let edge = if i < j { (i, j) } else { (j, i) };
            allowed.insert(edge);
        }
    }

    // Keep edge only if within valence of both endpoints (symmetric check).
    let mut degree = vec![0usize; n];
    let mut candidates: Vec<(usize, usize, f64)> = allowed
        .into_iter()
        .map(|(u, v)| (u, v, dist3(xyz[u], xyz[v])))
        .collect();
    candidates.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| (a.0, a.1).cmp(&(b.0, b.1))));

    let mut final_edges = Vec::new();
    for (u, v, d) in candidates {
        if degree[u] < max_covalent_valence(&atoms[u].elem)
            && degree[v] < max_covalent_valence(&atoms[v].elem)
        {
            degree[u] += 1;
            degree[v] += 1;
            final_edges.push((u, v, d));
        }
    }
    final_edges.sort_by_key(|&(u, v, _)| (u, v));
    final_edges
}

fn aromatic_bond_ref(e1: &str, e2: &str) -> f64 {
    let (a, b) = if e1 <= e2 { (e1, e2) } else { (e2, e1) };
    match (a, b) {
        ("C", "C") => 1.40,
        ("C", "N") | ("N", "N") => 1.35,
        ("C", "O") | ("N", "O") => 1.37,
        ("C", "S") | ("N", "S") => 1.73,
        _ => 1.42,
    }
}

fn find_chordless_rings(
    atoms: &[ParsedAtom],
    edges: &[(usize, usize, f64)],
    xyz: &[[f64; 3]],
) -> Vec<(Vec<usize>, bool)> {
    let n = atoms.len();
    let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut adj_dist: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for &(u, v, d) in edges {
        edge_set.insert((u.min(v), u.max(v)));
        adj[u].push(v);
        adj[v].push(u);
        adj_dist[u].push((v, d));
        adj_dist[v].push((u, d));
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    // Exocyclic C=O or C=S marks a ring carbon non-aromatic (pyridone, lactam, quinone).
    let mut has_exo_double_chalcogen = vec![false; n];
    for c in 0..n {
        if atoms[c].elem != "C" {
            continue;
        }
        if adj_dist[c].iter().any(|&(o, d)| {
            adj[o].len() == 1
                && ((atoms[o].elem == "O" && d <= 1.30) || (atoms[o].elem == "S" && d <= 1.66))
        }) {
            has_exo_double_chalcogen[c] = true;
        }
    }

    let has_edge = |a: usize, b: usize| -> bool { edge_set.contains(&(a.min(b), a.max(b))) };

    let mut raw_rings: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut seen_sets: BTreeSet<Vec<usize>> = BTreeSet::new();

    for start in 0..n {
        for target_len in 3usize..=8usize {
            let mut path = vec![start];
            let mut used = vec![false; n];
            used[start] = true;
            find_ring_dfs(
                start,
                target_len,
                &adj,
                &has_edge,
                &mut used,
                &mut path,
                &mut seen_sets,
                &mut raw_rings,
            );
        }
    }

    let mut covered_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for ring in &raw_rings {
        for k in 0..ring.len() {
            let u = ring[k];
            let v = ring[(k + 1) % ring.len()];
            covered_edges.insert((u.min(v), u.max(v)));
        }
    }

    // Detect macrocycles (9..=40 atoms) containing non-bridge edges outside 3..=8 rings.
    let mut macrocycles: Vec<Vec<usize>> = Vec::new();
    let mut macro_sets: Vec<BTreeSet<usize>> = Vec::new();
    for &(eu, ev, _) in edges {
        let ek = (eu.min(ev), eu.max(ev));
        if covered_edges.contains(&ek) {
            continue;
        }
        let mut dist = vec![usize::MAX; n];
        let mut parent = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[eu] = 0;
        q.push_back(eu);
        while let Some(cur) = q.pop_front() {
            if cur == ev || dist[cur] >= 40 {
                continue;
            }
            for &nb in &adj[cur] {
                if (cur == eu && nb == ev) || (cur == ev && nb == eu) {
                    continue;
                }
                if dist[nb] == usize::MAX {
                    dist[nb] = dist[cur] + 1;
                    parent[nb] = cur;
                    q.push_back(nb);
                }
            }
        }
        if dist[ev] != usize::MAX && (8..=39).contains(&dist[ev]) {
            let mut cyc = Vec::new();
            let mut cur = ev;
            while cur != usize::MAX {
                cyc.push(cur);
                if cur == eu {
                    break;
                }
                cur = parent[cur];
            }
            cyc.reverse();
            let cset: BTreeSet<usize> = cyc.iter().copied().collect();
            let dup = macro_sets.iter().any(|existing| {
                let inter = existing.intersection(&cset).count();
                inter * 4 >= existing.len().min(cset.len()) * 3
            });
            if !dup && cyc.len() >= 9 {
                for k in 0..cyc.len() {
                    let a = cyc[k];
                    let b = cyc[(k + 1) % cyc.len()];
                    covered_edges.insert((a.min(b), a.max(b)));
                }
                macro_sets.push(cset);
                macrocycles.push(cyc);
            }
        }
    }

    let mut out: Vec<(Vec<usize>, bool)> = raw_rings
        .into_iter()
        .map(|ring| {
            let mut center = [0.0_f64; 3];
            let mut sum_ratio = 0.0_f64;
            let mut max_ratio = 0.0_f64;
            let mut outliers = 0usize;
            for k in 0..ring.len() {
                let u = ring[k];
                let v = ring[(k + 1) % ring.len()];
                let d = dist3(xyz[u], xyz[v]);
                let ratio = d / aromatic_bond_ref(&atoms[u].elem, &atoms[v].elem);
                sum_ratio += ratio;
                max_ratio = max_ratio.max(ratio);
                if ratio > 1.07 {
                    outliers += 1;
                }
                center[0] += xyz[u][0];
                center[1] += xyz[u][1];
                center[2] += xyz[u][2];
            }
            let rlen = ring.len() as f64;
            let mean_ratio = sum_ratio / rlen;
            center[0] /= rlen;
            center[1] /= rlen;
            center[2] /= rlen;

            // Compute Newell normal to measure planarity in 3D.
            let mut normal = [0.0_f64; 3];
            for k in 0..ring.len() {
                let a = xyz[ring[k]];
                let b = xyz[ring[(k + 1) % ring.len()]];
                normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
                normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
                normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
            }
            let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            let max_dev = if nlen > 1e-6 {
                let nx = normal[0] / nlen;
                let ny = normal[1] / nlen;
                let nz = normal[2] / nlen;
                ring.iter()
                    .map(|&idx| {
                        let p = xyz[idx];
                        ((p[0] - center[0]) * nx
                            + (p[1] - center[1]) * ny
                            + (p[2] - center[2]) * nz)
                            .abs()
                    })
                    .fold(0.0_f64, f64::max)
            } else {
                99.0
            };

            let all_sp2_deg = ring.iter().all(|&idx| adj[idx].len() <= 3);
            let no_ketone = !ring.iter().any(|&idx| has_exo_double_chalcogen[idx]);
            let is_aromatic = (ring.len() == 5 || ring.len() == 6)
                && max_dev <= 0.14
                && all_sp2_deg
                && no_ketone
                && outliers <= 1
                && max_ratio <= 1.13
                && mean_ratio <= 1.04;
            (ring, is_aromatic)
        })
        .collect();

    for mc in macrocycles {
        out.push((mc, false));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn find_ring_dfs<F>(
    start: usize,
    target_len: usize,
    adj: &[Vec<usize>],
    has_edge: &F,
    used: &mut [bool],
    path: &mut Vec<usize>,
    seen_sets: &mut BTreeSet<Vec<usize>>,
    out: &mut BTreeSet<Vec<usize>>,
) where
    F: Fn(usize, usize) -> bool,
{
    let cur = *path.last().expect("path non-empty");
    if path.len() == target_len {
        if has_edge(cur, start) && path[1] < path[target_len - 1] {
            // Chordless verification: no non-adjacent vertices may share an edge.
            let mut chordless = true;
            for i in 0..target_len {
                for j in (i + 2)..target_len {
                    if i == 0 && j == target_len - 1 {
                        continue;
                    }
                    if has_edge(path[i], path[j]) {
                        chordless = false;
                        break;
                    }
                }
                if !chordless {
                    break;
                }
            }
            if chordless {
                let mut sorted_set = path.clone();
                sorted_set.sort_unstable();
                if seen_sets.insert(sorted_set) {
                    out.insert(path.clone());
                }
            }
        }
        return;
    }

    for &next in &adj[cur] {
        if next <= start || used[next] {
            continue;
        }
        used[next] = true;
        path.push(next);
        find_ring_dfs(
            start,
            target_len,
            adj,
            has_edge,
            used,
            path,
            seen_sets,
            out,
        );
        path.pop();
        used[next] = false;
    }
}

/// Deterministic 3x3 symmetric Jacobi eigensolver sorted descending by eigenvalue.
fn pca_3d_basis(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    if pts.is_empty() {
        return ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    }
    let nf = pts.len() as f64;
    let mut mean = [0.0_f64; 3];
    for p in pts {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    mean[0] /= nf;
    mean[1] /= nf;
    mean[2] /= nf;

    let mut a = [[0.0_f64; 3]; 3];
    for p in pts {
        let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += d[r] * d[c];
            }
        }
    }

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        for p in 0..3 {
            for q in (p + 1)..3 {
                let apq = a[p][q];
                if apq.abs() < 1e-12 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..3 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut cols = [
        (a[0][0], [v[0][0], v[1][0], v[2][0]]),
        (a[1][1], [v[0][1], v[1][1], v[2][1]]),
        (a[2][2], [v[0][2], v[1][2], v[2][2]]),
    ];
    cols.sort_by(|x, y| y.0.total_cmp(&x.0));

    let normalize_sign = |mut vec: [f64; 3]| -> [f64; 3] {
        let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
        if len > 1e-9 {
            vec[0] /= len;
            vec[1] /= len;
            vec[2] /= len;
        }
        // Canonical deterministic sign from dominant coordinate component.
        let mut best_i = 0;
        for k in 1..3 {
            if vec[k].abs() > vec[best_i].abs() {
                best_i = k;
            }
        }
        if vec[best_i] < 0.0 {
            vec[0] = -vec[0];
            vec[1] = -vec[1];
            vec[2] = -vec[2];
        }
        vec
    };

    let e0 = normalize_sign(cols[0].1);
    let e1 = normalize_sign(cols[1].1);
    // Keep right-handed orthonormal triad.
    let e2 = [
        e0[1] * e1[2] - e0[2] * e1[1],
        e0[2] * e1[0] - e0[0] * e1[2],
        e0[0] * e1[1] - e0[1] * e1[0],
    ];
    (e0, e1, e2)
}

fn wrap_pi(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a <= -PI {
        a += 2.0 * PI;
    }
    a
}

fn seg_crosses(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> bool {
    let min_ax = a1[0].min(a2[0]);
    let max_ax = a1[0].max(a2[0]);
    let min_bx = b1[0].min(b2[0]);
    let max_bx = b1[0].max(b2[0]);
    if max_ax < min_bx - 1e-6 || max_bx < min_ax - 1e-6 {
        return false;
    }
    let min_ay = a1[1].min(a2[1]);
    let max_ay = a1[1].max(a2[1]);
    let min_by = b1[1].min(b2[1]);
    let max_by = b1[1].max(b2[1]);
    if max_ay < min_by - 1e-6 || max_by < min_ay - 1e-6 {
        return false;
    }
    let cross = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| -> f64 {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let d1 = cross(a1, a2, b1);
    let d2 = cross(a1, a2, b2);
    let d3 = cross(b1, b2, a1);
    let d4 = cross(b1, b2, a2);
    ((d1 > 1e-6 && d2 < -1e-6) || (d1 < -1e-6 && d2 > 1e-6))
        && ((d3 > 1e-6 && d4 < -1e-6) || (d3 < -1e-6 && d4 > 1e-6))
}

fn layout_bridged_ring_system_3d(
    rs_atoms: &[usize],
    rs_edges: &[(usize, usize)],
    lig_xyz: &[[f64; 3]],
) -> BTreeMap<usize, [f64; 2]> {
    let mut local: BTreeMap<usize, [f64; 2]> = BTreeMap::new();
    let m = rs_atoms.len();
    if m == 0 {
        return local;
    }
    let pts3: Vec<[f64; 3]> = rs_atoms.iter().map(|&i| lig_xyz[i]).collect();
    let mut mean = [0.0_f64; 3];
    for p in &pts3 {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    mean[0] /= m as f64;
    mean[1] /= m as f64;
    mean[2] /= m as f64;

    let (e0, e1, e2) = pca_3d_basis(&pts3);
    let idx_map: BTreeMap<usize, usize> = rs_atoms.iter().enumerate().map(|(k, &a)| (a, k)).collect();
    let edge_pairs: Vec<(usize, usize)> = rs_edges
        .iter()
        .filter_map(|&(u, v)| Some((*idx_map.get(&u)?, *idx_map.get(&v)?)))
        .collect();
    let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(u, v) in &edge_pairs {
        edge_set.insert((u.min(v), u.max(v)));
    }

    let mut best_pts = vec![[0.0_f64; 2]; m];
    let mut best_score = f64::NEG_INFINITY;
    for pitch_deg in [24.0_f64, -24.0, 38.0, -38.0, 12.0, -12.0] {
        let pr = pitch_deg.to_radians();
        let (sp, cp) = pr.sin_cos();
        for yaw_deg in [0.0_f64, 30.0, -30.0, 60.0] {
            let yr = yaw_deg.to_radians();
            let (sy, cy) = yr.sin_cos();
            let mut proj: Vec<[f64; 2]> = pts3
                .iter()
                .map(|p| {
                    let dx = p[0] - mean[0];
                    let dy = p[1] - mean[1];
                    let dz = p[2] - mean[2];
                    let x0 = dx * e0[0] + dy * e0[1] + dz * e0[2];
                    let y0 = dx * e1[0] + dy * e1[1] + dz * e1[2];
                    let z0 = dx * e2[0] + dy * e2[1] + dz * e2[2];
                    let x1 = x0 * cy + z0 * sy;
                    let z1 = -x0 * sy + z0 * cy;
                    let y2 = y0 * cp - z1 * sp;
                    [x1, y2]
                })
                .collect();

            let mut mean_len = 0.0_f64;
            for &(u, v) in &edge_pairs {
                mean_len += (proj[u][0] - proj[v][0]).hypot(proj[u][1] - proj[v][1]);
            }
            if !edge_pairs.is_empty() && mean_len > 1e-4 {
                let scale = IDEAL_BOND_LEN / (mean_len / edge_pairs.len() as f64);
                for p in &mut proj {
                    p[0] *= scale;
                    p[1] *= scale;
                }
            }

            let mut crossings = 0usize;
            for i in 0..edge_pairs.len() {
                let (u1, v1) = edge_pairs[i];
                for &(u2, v2) in edge_pairs.iter().skip(i + 1) {
                    if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                        continue;
                    }
                    if seg_crosses(proj[u1], proj[v1], proj[u2], proj[v2]) {
                        crossings += 1;
                    }
                }
            }
            let mut min_nb = 99.0_f64;
            for i in 0..m {
                for j in (i + 1)..m {
                    if edge_set.contains(&(i, j)) {
                        continue;
                    }
                    min_nb = min_nb.min((proj[i][0] - proj[j][0]).hypot(proj[i][1] - proj[j][1]));
                }
            }
            let mut min_b = 99.0_f64;
            for &(u, v) in &edge_pairs {
                min_b = min_b.min((proj[u][0] - proj[v][0]).hypot(proj[u][1] - proj[v][1]));
            }
            let score = -(crossings as f64) * 500.0 + min_nb.min(1.6) * 20.0 + min_b.min(1.3) * 10.0;
            if score > best_score {
                best_score = score;
                best_pts = proj;
            }
        }
    }

    // Gentle deterministic Hooke + repulsion relaxation preserving 3D perspective cleanly.
    let rep_cut = IDEAL_BOND_LEN * 1.05;
    for _step in 0..120 {
        let mut forces = vec![[0.0_f64; 2]; m];
        for &(u, v) in &edge_pairs {
            let dx = best_pts[v][0] - best_pts[u][0];
            let dy = best_pts[v][1] - best_pts[u][1];
            let d = dx.hypot(dy).max(1e-4);
            let f = (d - IDEAL_BOND_LEN) * 0.28;
            let fx = (dx / d) * f;
            let fy = (dy / d) * f;
            forces[u][0] += fx;
            forces[u][1] += fy;
            forces[v][0] -= fx;
            forces[v][1] -= fy;
        }
        for i in 0..m {
            for j in (i + 1)..m {
                if edge_set.contains(&(i, j)) {
                    continue;
                }
                let dx = best_pts[j][0] - best_pts[i][0];
                let dy = best_pts[j][1] - best_pts[i][1];
                let d = dx.hypot(dy).max(1e-4);
                if d < rep_cut {
                    let push = (rep_cut - d) * 0.35;
                    let fx = (dx / d) * push;
                    let fy = (dy / d) * push;
                    forces[i][0] -= fx;
                    forces[i][1] -= fy;
                    forces[j][0] += fx;
                    forces[j][1] += fy;
                }
            }
        }
        for i in 0..m {
            best_pts[i][0] += forces[i][0].clamp(-0.18, 0.18);
            best_pts[i][1] += forces[i][1].clamp(-0.18, 0.18);
        }
    }

    for (k, &atom_idx) in rs_atoms.iter().enumerate() {
        local.insert(atom_idx, best_pts[k]);
    }
    local
}

/// Aligns a ring system locally with regular polygon geometry (bridged cages projected via 3D PCA + relaxation).
fn place_ring_system_local(
    rs_rings: &[usize],
    rings: &[(Vec<usize>, bool)],
    edges: &[(usize, usize, f64)],
    pca_xy: &[[f64; 2]],
    lig_xyz: &[[f64; 3]],
) -> BTreeMap<usize, [f64; 2]> {
    let mut local: BTreeMap<usize, [f64; 2]> = BTreeMap::new();
    if rs_rings.is_empty() {
        return local;
    }

    let all_atoms: Vec<usize> = {
        let s: BTreeSet<usize> = rs_rings
            .iter()
            .flat_map(|&r| rings[r].0.iter().copied())
            .collect();
        s.into_iter().collect()
    };
    let atom_set: BTreeSet<usize> = all_atoms.iter().copied().collect();
    let rs_edges: Vec<(usize, usize)> = edges
        .iter()
        .filter(|&&(u, v, _)| atom_set.contains(&u) && atom_set.contains(&v))
        .map(|&(u, v, _)| (u, v))
        .collect();

    // Detect bridged/cage ring systems (e.g. Huperzine A bicyclo[3.3.1]nonene): >=3 shared vertices between rings
    // without a macrocycle, or an atom shared by >=3 small rings.
    let has_macrocycle = rs_rings.iter().any(|&r| rings[r].0.len() >= 9);
    let mut atom_ring_mult: BTreeMap<usize, usize> = BTreeMap::new();
    for &r in rs_rings {
        for &a in &rings[r].0 {
            *atom_ring_mult.entry(a).or_insert(0) += 1;
        }
    }
    let mut is_bridged = !has_macrocycle && atom_ring_mult.values().any(|&c| c >= 3);
    if !is_bridged && !has_macrocycle {
        for i in 0..rs_rings.len() {
            let s1: BTreeSet<usize> = rings[rs_rings[i]].0.iter().copied().collect();
            for j in (i + 1)..rs_rings.len() {
                let shared = rings[rs_rings[j]]
                    .0
                    .iter()
                    .filter(|a| s1.contains(a))
                    .count();
                if shared >= 3 {
                    is_bridged = true;
                    break;
                }
            }
            if is_bridged {
                break;
            }
        }
    }
    if is_bridged {
        return layout_bridged_ring_system_3d(&all_atoms, &rs_edges, lig_xyz);
    }

    let mut ordered_rings = rs_rings.to_vec();
    ordered_rings.sort_by(|&a, &b| {
        rings[b]
            .0
            .len()
            .cmp(&rings[a].0.len())
            .then_with(|| a.cmp(&b))
    });

    let seed_r = ordered_rings[0];
    let mut placed_rings: BTreeSet<usize> = BTreeSet::new();
    let mut ring_centers: BTreeMap<usize, [f64; 2]> = BTreeMap::new();

    // Place seed regular polygon centered at (0, 0).
    let seed_verts = &rings[seed_r].0;
    let sk = seed_verts.len() as f64;
    let seed_rad = IDEAL_BOND_LEN / (2.0 * (PI / sk).sin());
    for (step, &atom_idx) in seed_verts.iter().enumerate() {
        let ang = (step as f64) * 2.0 * PI / sk;
        local.insert(atom_idx, [seed_rad * ang.cos(), seed_rad * ang.sin()]);
    }
    placed_rings.insert(seed_r);
    ring_centers.insert(seed_r, [0.0, 0.0]);

    // Iteratively attach fused (edge-sharing) or spiro (vertex-sharing) rings cleanly outward.
    for _ in 0..ordered_rings.len() {
        let mut progress = false;
        for &r_idx in &ordered_rings {
            if placed_rings.contains(&r_idx) {
                continue;
            }
            let r_verts = &rings[r_idx].0;
            let rk = r_verts.len();
            let rkf = rk as f64;

            // Find a placed consecutive edge (u, v) in r_verts (preferring edge whose midpoint has minimal extra placed overlaps).
            let mut fused_edge: Option<(usize, usize, usize)> = None;
            for step in 0..rk {
                let u = r_verts[step];
                let v = r_verts[(step + 1) % rk];
                if local.contains_key(&u) && local.contains_key(&v) {
                    fused_edge = Some((step, u, v));
                    break;
                }
            }

            if let Some((j, u, v)) = fused_edge {
                let pu = local[&u];
                let pv = local[&v];
                let uvx = pv[0] - pu[0];
                let uvy = pv[1] - pu[1];
                let edge_len = uvx.hypot(uvy).max(1e-4);
                let mx = (pu[0] + pv[0]) * 0.5;
                let my = (pu[1] + pv[1]) * 0.5;

                // Determine outward side away from placed ring sharing edge (u, v).
                let mut ref_c = [0.0, 0.0];
                let mut ref_cnt = 0usize;
                for (&pr, &rc) in &ring_centers {
                    if rings[pr].0.contains(&u) && rings[pr].0.contains(&v) {
                        ref_c[0] += rc[0];
                        ref_c[1] += rc[1];
                        ref_cnt += 1;
                    }
                }
                if ref_cnt > 0 {
                    ref_c[0] /= ref_cnt as f64;
                    ref_c[1] /= ref_cnt as f64;
                }
                let mut nx = -uvy / edge_len;
                let mut ny = uvx / edge_len;
                if (mx - ref_c[0]) * nx + (my - ref_c[1]) * ny < 0.0 {
                    nx = -nx;
                    ny = -ny;
                }

                let rad = (edge_len * 0.5) / (PI / rkf).sin();
                let apothem = (edge_len * 0.5) / (PI / rkf).tan();
                let c_new = [mx + nx * apothem, my + ny * apothem];

                let ang_u = (pu[1] - c_new[1]).atan2(pu[0] - c_new[0]);
                let ang_v = (pv[1] - c_new[1]).atan2(pv[0] - c_new[0]);
                let da = wrap_pi(ang_v - ang_u);
                let step_ang = if da >= 0.0 { 2.0 * PI / rkf } else { -2.0 * PI / rkf };

                for offset in 0..rk {
                    let atom_idx = r_verts[(j + offset) % rk];
                    local.entry(atom_idx).or_insert_with(|| {
                        let a = ang_u + (offset as f64) * step_ang;
                        [c_new[0] + rad * a.cos(), c_new[1] + rad * a.sin()]
                    });
                }
                placed_rings.insert(r_idx);
                ring_centers.insert(r_idx, c_new);
                progress = true;
                break;
            }
        }
        if !progress {
            // Spiro fallback (single shared vertex)
            for &r_idx in &ordered_rings {
                if placed_rings.contains(&r_idx) {
                    continue;
                }
                let r_verts = &rings[r_idx].0;
                let rk = r_verts.len();
                let rkf = rk as f64;
                if let Some((j, &u)) = r_verts
                    .iter()
                    .enumerate()
                    .find(|(_, a)| local.contains_key(a))
                {
                    let pu = local[&u];
                    let mut ref_c = [0.0, 0.0];
                    let mut cnt = 0usize;
                    for (&pr, &rc) in &ring_centers {
                        if rings[pr].0.contains(&u) {
                            ref_c[0] += rc[0];
                            ref_c[1] += rc[1];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        ref_c[0] /= cnt as f64;
                        ref_c[1] /= cnt as f64;
                    }
                    let mut dx = pu[0] - ref_c[0];
                    let mut dy = pu[1] - ref_c[1];
                    let dl = dx.hypot(dy);
                    if dl < 1e-4 {
                        dx = 1.0;
                        dy = 0.0;
                    } else {
                        dx /= dl;
                        dy /= dl;
                    }
                    let rad = IDEAL_BOND_LEN / (2.0 * (PI / rkf).sin());
                    let c_new = [pu[0] + dx * rad, pu[1] + dy * rad];
                    let ang_u = (pu[1] - c_new[1]).atan2(pu[0] - c_new[0]);
                    for offset in 0..rk {
                        let atom_idx = r_verts[(j + offset) % rk];
                        local.entry(atom_idx).or_insert_with(|| {
                            let a = ang_u + (offset as f64) * 2.0 * PI / rkf;
                            [c_new[0] + rad * a.cos(), c_new[1] + rad * a.sin()]
                        });
                    }
                    placed_rings.insert(r_idx);
                    ring_centers.insert(r_idx, c_new);
                    progress = true;
                    break;
                }
            }
        }
        if !progress {
            break;
        }
    }

    for &a in &all_atoms {
        local.entry(a).or_insert_with(|| pca_xy[a]);
    }

    // If a macrocycle + attached small ring caused bond distortion or crossings, lightly relax non-seed atoms
    if has_macrocycle && rs_rings.len() > 1 {
        let seed_set: BTreeSet<usize> = rings[seed_r].0.iter().copied().collect();
        let has_distortion = rs_edges.iter().any(|&(u, v)| {
            let d = (local[&u][0] - local[&v][0]).hypot(local[&u][1] - local[&v][1]);
            !(0.95..=2.05).contains(&d)
        });
        if has_distortion {
            let rep_cut = IDEAL_BOND_LEN * 0.95;
            for _step in 0..60 {
                let mut disp: BTreeMap<usize, [f64; 2]> =
                    all_atoms.iter().map(|&a| (a, [0.0, 0.0])).collect();
                for &(u, v) in &rs_edges {
                    let pu = local[&u];
                    let pv = local[&v];
                    let dx = pv[0] - pu[0];
                    let dy = pv[1] - pu[1];
                    let d = dx.hypot(dy).max(1e-4);
                    let f = (d - IDEAL_BOND_LEN) * 0.25;
                    let fx = (dx / d) * f;
                    let fy = (dy / d) * f;
                    if let Some(du) = disp.get_mut(&u) {
                        du[0] += fx;
                        du[1] += fy;
                    }
                    if let Some(dv) = disp.get_mut(&v) {
                        dv[0] -= fx;
                        dv[1] -= fy;
                    }
                }
                for i in 0..all_atoms.len() {
                    let ai = all_atoms[i];
                    for &aj in all_atoms.iter().skip(i + 1) {
                        if rs_edges.contains(&(ai, aj)) || rs_edges.contains(&(aj, ai)) {
                            continue;
                        }
                        let dx = local[&aj][0] - local[&ai][0];
                        let dy = local[&aj][1] - local[&ai][1];
                        let d = dx.hypot(dy).max(1e-4);
                        if d < rep_cut {
                            let push = (rep_cut - d) * 0.30;
                            let fx = (dx / d) * push;
                            let fy = (dy / d) * push;
                            if let Some(di) = disp.get_mut(&ai) {
                                di[0] -= fx;
                                di[1] -= fy;
                            }
                            if let Some(dj) = disp.get_mut(&aj) {
                                dj[0] += fx;
                                dj[1] += fy;
                            }
                        }
                    }
                }
                for (&a, &dxy) in &disp {
                    let scale = if seed_set.contains(&a) { 0.25 } else { 1.0 };
                    if let Some(p) = local.get_mut(&a) {
                        p[0] += (dxy[0] * scale).clamp(-0.14, 0.14);
                        p[1] += (dxy[1] * scale).clamp(-0.14, 0.14);
                    }
                }
            }
        }
    }

    local
}

/// Generates a clean, unfolded 2D chemical lattice depiction (exact regular rings,
/// 120 deg zigzags, 90 deg quaternary crosses, and deterministic subtree uncrossing).
fn layout_2d_ligand_lattice(
    n: usize,
    pca_xy: &[[f64; 2]],
    lig_xyz: &[[f64; 3]],
    edges: &[(usize, usize, f64)],
    rings: &[(Vec<usize>, bool)],
) -> Vec<[f64; 2]> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![[0.0, 0.0]];
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v, _) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    let mut ring_edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut atom_rings: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (r_idx, (ring, _)) in rings.iter().enumerate() {
        for k in 0..ring.len() {
            let u = ring[k];
            let v = ring[(k + 1) % ring.len()];
            ring_edge_set.insert((u.min(v), u.max(v)));
            atom_rings[u].push(r_idx);
        }
    }

    let m_rings = rings.len();
    let mut ring_sys_id = vec![usize::MAX; m_rings];
    let mut ring_systems: Vec<Vec<usize>> = Vec::new();
    for r in 0..m_rings {
        if ring_sys_id[r] != usize::MAX {
            continue;
        }
        let sid = ring_systems.len();
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        ring_sys_id[r] = sid;
        q.push_back(r);
        while let Some(cur) = q.pop_front() {
            comp.push(cur);
            for &atom in &rings[cur].0 {
                for &other in &atom_rings[atom] {
                    if ring_sys_id[other] == usize::MAX {
                        ring_sys_id[other] = sid;
                        q.push_back(other);
                    }
                }
            }
        }
        ring_systems.push(comp);
    }

    let mut atom_ring_sys: Vec<Option<usize>> = vec![None; n];
    for (r_idx, (ring, _)) in rings.iter().enumerate() {
        let sid = ring_sys_id[r_idx];
        for &a in ring {
            atom_ring_sys[a] = Some(sid);
        }
    }

    // Topological diameter spine via all-pairs shortest path.
    let mut best_dist = 0usize;
    let mut spine_start = 0usize;
    let mut spine_end = 0usize;
    let mut best_parent = vec![usize::MAX; n];
    for s in 0..n {
        let mut dist = vec![usize::MAX; n];
        let mut par = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[s] = 0;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            for &v in &adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = dist[u] + 1;
                    par[v] = u;
                    q.push_back(v);
                    if dist[v] > best_dist {
                        best_dist = dist[v];
                        spine_start = s;
                        spine_end = v;
                        best_parent = par.clone();
                    }
                }
            }
        }
    }
    let mut on_spine = vec![false; n];
    if best_dist > 0 {
        let mut cur = spine_end;
        while cur != usize::MAX {
            on_spine[cur] = true;
            if cur == spine_start {
                break;
            }
            cur = best_parent[cur];
        }
    } else {
        on_spine[0] = true;
    }

    let rs_locals: Vec<BTreeMap<usize, [f64; 2]>> = ring_systems
        .iter()
        .map(|rs| place_ring_system_local(rs, rings, edges, pca_xy, lig_xyz))
        .collect();

    let rs_outward_dir = |rs_id: usize, anchor_atom: usize, coords: &BTreeMap<usize, [f64; 2]>| -> f64 {
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cnt = 0usize;
        for &r_idx in &ring_systems[rs_id] {
            if rings[r_idx].0.contains(&anchor_atom) {
                let rk = rings[r_idx].0.len() as f64;
                for &idx in &rings[r_idx].0 {
                    if let Some(p) = coords.get(&idx) {
                        cx += p[0] / rk;
                        cy += p[1] / rk;
                    }
                }
                cnt += 1;
            }
        }
        if cnt == 0 {
            return 0.0;
        }
        cx /= cnt as f64;
        cy /= cnt as f64;
        let p = coords[&anchor_atom];
        (p[1] - cy).atan2(p[0] - cx)
    };

    let mut pos = vec![[0.0_f64; 2]; n];
    let mut placed = vec![false; n];
    let mut parent_of: Vec<Option<usize>> = vec![None; n];
    let mut zig_sign = vec![1.0_f64; n];

    let mut root_order: Vec<usize> = (0..n).collect();
    if let Some(idx) = root_order.iter().position(|&x| x == spine_start) {
        root_order.remove(idx);
        root_order.insert(0, spine_start);
    }

    let mut placed_count = 0usize;
    for root in root_order {
        if placed[root] {
            continue;
        }
        let mut queue = VecDeque::new();
        let comp_offset_y = (placed_count as f64) * 0.25;
        if let Some(rs_id) = atom_ring_sys[root] {
            let loc = &rs_locals[rs_id];
            let mut exit_atom = root;
            for &a in loc.keys() {
                if adj[a]
                    .iter()
                    .any(|&nb| !loc.contains_key(&nb) && on_spine[nb])
                {
                    exit_atom = a;
                    break;
                }
            }
            let out_local = rs_outward_dir(rs_id, exit_atom, loc);
            let rot = -out_local;
            let cr = rot.cos();
            let sr = rot.sin();
            let anchor_l = loc[&exit_atom];
            for (&a, p) in loc {
                let dx = p[0] - anchor_l[0];
                let dy = p[1] - anchor_l[1];
                pos[a] = [
                    dx * cr - dy * sr,
                    comp_offset_y + dx * sr + dy * cr,
                ];
                placed[a] = true;
                placed_count += 1;
            }
            let mut rs_atoms: Vec<usize> = loc.keys().copied().collect();
            rs_atoms.sort_by(|a, b| {
                let a_has_ext = adj[*a].iter().any(|nb| !placed[*nb]);
                let b_has_ext = adj[*b].iter().any(|nb| !placed[*nb]);
                b_has_ext
                    .cmp(&a_has_ext)
                    .then_with(|| on_spine[*b].cmp(&on_spine[*a]))
                    .then_with(|| a.cmp(b))
            });
            for a in rs_atoms {
                queue.push_back(a);
            }
        } else {
            pos[root] = [0.0, comp_offset_y];
            placed[root] = true;
            zig_sign[root] = 1.0;
            placed_count += 1;
            queue.push_back(root);
        }

        while let Some(u) = queue.pop_front() {
            let mut children: Vec<usize> = adj[u]
                .iter()
                .copied()
                .filter(|&v| !placed[v])
                .collect();
            if children.is_empty() {
                continue;
            }
            children.sort_by(|&a, &b| {
                on_spine[b]
                    .cmp(&on_spine[a])
                    .then_with(|| atom_ring_sys[b].is_some().cmp(&atom_ring_sys[a].is_some()))
                    .then_with(|| adj[b].len().cmp(&adj[a].len()))
                    .then_with(|| a.cmp(&b))
            });

            let mut target_angles: Vec<f64> = Vec::with_capacity(children.len());
            if let Some(rs_u) = atom_ring_sys[u] {
                let mut r_cx = 0.0;
                let mut r_cy = 0.0;
                let mut r_cnt = 0usize;
                for &r_idx in &ring_systems[rs_u] {
                    if rings[r_idx].0.contains(&u) {
                        let rk = rings[r_idx].0.len() as f64;
                        for &idx in &rings[r_idx].0 {
                            r_cx += pos[idx][0] / rk;
                            r_cy += pos[idx][1] / rk;
                        }
                        r_cnt += 1;
                    }
                }
                let out_ang = if r_cnt > 0 {
                    r_cx /= r_cnt as f64;
                    r_cy /= r_cnt as f64;
                    (pos[u][1] - r_cy).atan2(pos[u][0] - r_cx)
                } else {
                    0.0
                };
                match children.len() {
                    1 => target_angles.push(out_ang),
                    2 => {
                        target_angles.push(out_ang + 0.54);
                        target_angles.push(out_ang - 0.54);
                    }
                    k => {
                        let span = 2.1;
                        for idx in 0..k {
                            let frac = (idx as f64) / ((k - 1) as f64) - 0.5;
                            target_angles.push(out_ang + frac * span);
                        }
                    }
                }
            } else {
                let (in_dir, has_par) = if let Some(p) = parent_of[u] {
                    ((pos[u][1] - pos[p][1]).atan2(pos[u][0] - pos[p][0]), true)
                } else {
                    (0.0, false)
                };
                match children.len() {
                    1 => {
                        let ang = if !has_par {
                            PI / 6.0
                        } else {
                            in_dir + zig_sign[u] * (PI / 3.0)
                        };
                        target_angles.push(ang);
                    }
                    2 => {
                        let a_pref = in_dir + zig_sign[u] * (PI / 3.0);
                        let a_alt = in_dir - zig_sign[u] * (PI / 3.0);
                        target_angles.push(a_pref);
                        target_angles.push(a_alt);
                    }
                    3 => {
                        target_angles.push(in_dir);
                        target_angles.push(in_dir + PI * 0.5);
                        target_angles.push(in_dir - PI * 0.5);
                    }
                    4 if !has_par => {
                        target_angles.push(0.0);
                        target_angles.push(PI * 0.5);
                        target_angles.push(PI);
                        target_angles.push(-PI * 0.5);
                    }
                    k => {
                        for idx in 0..k {
                            target_angles.push(in_dir + ((idx as f64) - 1.5) * (PI / 3.0));
                        }
                    }
                }
            }

            for (c_pos, (&v, &ang)) in children.iter().zip(target_angles.iter()).enumerate() {
                if placed[v] {
                    continue;
                }
                let vx = pos[u][0] + IDEAL_BOND_LEN * ang.cos();
                let vy = pos[u][1] + IDEAL_BOND_LEN * ang.sin();

                if let Some(rs_v) = atom_ring_sys[v] {
                    let loc = &rs_locals[rs_v];
                    let anchor_l = loc[&v];
                    let out_l = rs_outward_dir(rs_v, v, loc);
                    let desired_out = ang + PI;

                    let mut best_flip = 1.0_f64;
                    let mut best_score = f64::NEG_INFINITY;
                    let axis_ux = ang.cos();
                    let axis_uy = ang.sin();

                    for flip in [1.0_f64, -1.0_f64] {
                        let rot = desired_out - out_l;
                        let cr = rot.cos();
                        let sr = rot.sin();
                        let mut cand_pts: Vec<[f64; 2]> = Vec::with_capacity(loc.len());
                        let mut cx_w = 0.0;
                        for p in loc.values() {
                            let lx = p[0] - anchor_l[0];
                            let ly = p[1] - anchor_l[1];
                            let rx = lx * cr - ly * sr;
                            let ry = lx * sr + ly * cr;
                            let proj = rx * axis_ux + ry * axis_uy;
                            let perp = -rx * axis_uy + ry * axis_ux;
                            let wx = vx + proj * axis_ux - flip * perp * axis_uy;
                            let wy = vy + proj * axis_uy + flip * perp * axis_ux;
                            cand_pts.push([wx, wy]);
                            cx_w += wx;
                        }
                        let mut min_clear = 99.0_f64;
                        for (idx_p, placed_flag) in placed.iter().enumerate() {
                            if !*placed_flag {
                                continue;
                            }
                            for cp in &cand_pts {
                                min_clear = min_clear
                                    .min((cp[0] - pos[idx_p][0]).hypot(cp[1] - pos[idx_p][1]));
                            }
                        }
                        let score =
                            min_clear.min(2.5) * 10.0 + (cx_w / cand_pts.len() as f64) * 0.05;
                        if score > best_score {
                            best_score = score;
                            best_flip = flip;
                        }
                    }

                    let rot = desired_out - out_l;
                    let cr = rot.cos();
                    let sr = rot.sin();
                    for (&a, p) in loc {
                        let lx = p[0] - anchor_l[0];
                        let ly = p[1] - anchor_l[1];
                        let rx = lx * cr - ly * sr;
                        let ry = lx * sr + ly * cr;
                        let proj = rx * axis_ux + ry * axis_uy;
                        let perp = -rx * axis_uy + ry * axis_ux;
                        pos[a] = [
                            vx + proj * axis_ux - best_flip * perp * axis_uy,
                            vy + proj * axis_uy + best_flip * perp * axis_ux,
                        ];
                        placed[a] = true;
                        placed_count += 1;
                    }
                    parent_of[v] = Some(u);
                    let mut rs_atoms: Vec<usize> = loc.keys().copied().collect();
                    rs_atoms.sort_by(|a, b| {
                        let a_ext = adj[*a].iter().any(|nb| !placed[*nb]);
                        let b_ext = adj[*b].iter().any(|nb| !placed[*nb]);
                        b_ext
                            .cmp(&a_ext)
                            .then_with(|| on_spine[*b].cmp(&on_spine[*a]))
                            .then_with(|| a.cmp(b))
                    });
                    for a in rs_atoms {
                        queue.push_back(a);
                    }
                } else {
                    pos[v] = [vx, vy];
                    placed[v] = true;
                    placed_count += 1;
                    parent_of[v] = Some(u);
                    zig_sign[v] = if c_pos == 0 {
                        -zig_sign[u]
                    } else {
                        zig_sign[u]
                    };
                    queue.push_back(v);
                }
            }
        }
    }

    // Deterministic subtree uncrossing & overlap cleanup across rotatable single-bond bridges.
    let count_crossings = |pts: &[[f64; 2]]| -> usize {
        let mut crossings = 0usize;
        for i in 0..edges.len() {
            let (u1, v1, _) = edges[i];
            for &(u2, v2, _) in edges.iter().skip(i + 1) {
                if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                    continue;
                }
                if seg_crosses(pts[u1], pts[v1], pts[u2], pts[v2]) {
                    crossings += 1;
                }
            }
        }
        crossings
    };

    let layout_energy = |pts: &[[f64; 2]]| -> f64 {
        let crossings = count_crossings(pts);
        let mut overlap = 0.0_f64;
        let min_sep = IDEAL_BOND_LEN * 0.90;
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            min_x = min_x.min(pts[i][0]);
            max_x = max_x.max(pts[i][0]);
            min_y = min_y.min(pts[i][1]);
            max_y = max_y.max(pts[i][1]);
            for j in (i + 1)..n {
                if adj[i].contains(&j) {
                    continue;
                }
                let d = (pts[i][0] - pts[j][0]).hypot(pts[i][1] - pts[j][1]);
                if d < min_sep {
                    let deficit = min_sep - d;
                    overlap += deficit * deficit * 60.0;
                }
            }
        }
        let aspect_bias = -0.02 * (max_x - min_x) + 0.02 * (max_y - min_y);
        (crossings as f64) * 1000.0 + overlap + aspect_bias
    };

    let mut bridges: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for &(eu, ev, _) in edges {
        let ek = (eu.min(ev), eu.max(ev));
        if ring_edge_set.contains(&ek) {
            continue;
        }
        let mut vis = vec![false; n];
        let mut stack = vec![ev];
        vis[ev] = true;
        let mut reaches_eu = false;
        while let Some(cur) = stack.pop() {
            if cur == eu {
                reaches_eu = true;
                break;
            }
            for &nb in &adj[cur] {
                if (cur == ev && nb == eu) || (cur == eu && nb == ev) {
                    continue;
                }
                if !vis[nb] {
                    vis[nb] = true;
                    stack.push(nb);
                }
            }
        }
        if !reaches_eu {
            let side_v: Vec<usize> = (0..n).filter(|&i| vis[i]).collect();
            let comp_size = side_v.len();
            if comp_size <= n / 2 && comp_size >= 1 {
                bridges.push((eu, ev, side_v));
            } else {
                let side_u: Vec<usize> = (0..n).filter(|&i| !vis[i]).collect();
                if !side_u.is_empty() && side_u.len() < n {
                    bridges.push((ev, eu, side_u));
                }
            }
        }
    }
    bridges.sort_by(|a, b| b.2.len().cmp(&a.2.len()).then_with(|| a.0.cmp(&b.0)));

    let mut cur_energy = layout_energy(&pos);
    for _pass in 0..2 {
        for (anchor, pivot, subtree) in &bridges {
            let ax = pos[*anchor][0];
            let ay = pos[*anchor][1];
            let bx = pos[*pivot][0] - ax;
            let by = pos[*pivot][1] - ay;
            let blen = bx.hypot(by).max(1e-6);
            let ux = bx / blen;
            let uy = by / blen;

            let mut best_pos = pos.clone();
            let mut mirrored = pos.clone();
            for &idx in subtree {
                let dx = pos[idx][0] - ax;
                let dy = pos[idx][1] - ay;
                let proj = dx * ux + dy * uy;
                let perp = -dx * uy + dy * ux;
                mirrored[idx] = [ax + proj * ux + perp * uy, ay + proj * uy - perp * ux];
            }
            let e_mir = layout_energy(&mirrored);
            if e_mir + 1e-6 < cur_energy {
                cur_energy = e_mir;
                best_pos = mirrored;
            }

            let is_ring_anchor = !atom_rings[*anchor].is_empty();
            let is_complex_ring_anchor = atom_rings[*anchor].len() >= 2
                || atom_rings[*anchor].iter().any(|&ri| rings[ri].0.len() > 8)
                || adj[*anchor].len() >= 4;
            let allow_rotation = !is_ring_anchor
                || cur_energy >= 900.0
                || (is_complex_ring_anchor && cur_energy > 2.0);
            if allow_rotation {
                let angles: &[f64] = if is_ring_anchor {
                    &[180.0, 150.0, -150.0, 120.0, -120.0, 60.0, -60.0, 30.0, -30.0]
                } else {
                    &[120.0, -120.0, 60.0, -60.0, 30.0, -30.0]
                };
                for &deg in angles {
                    let penalty = if is_ring_anchor && !is_complex_ring_anchor {
                        200.0
                    } else if is_complex_ring_anchor {
                        3.5
                    } else if (deg.abs() - 120.0).abs() < 1e-3 {
                        0.5
                    } else if (deg.abs() - 60.0).abs() < 1e-3 {
                        1.5
                    } else {
                        2.5
                    };
                    let rad = deg.to_radians();
                    let cr = rad.cos();
                    let sr = rad.sin();
                    let mut rotated = pos.clone();
                    for &idx in subtree {
                        let dx = pos[idx][0] - ax;
                        let dy = pos[idx][1] - ay;
                        rotated[idx] = [ax + dx * cr - dy * sr, ay + dx * sr + dy * cr];
                    }
                    let raw_e = layout_energy(&rotated);
                    if raw_e + penalty + 1e-6 < cur_energy {
                        cur_energy = raw_e;
                        best_pos = rotated;
                    }
                }
            }
            pos = best_pos;
        }
    }

    // Gentle local clash resolver on non-ring substituents/flexible atoms while keeping rings rigid.
    let mut has_any_clash = false;
    let clash_sep = IDEAL_BOND_LEN * 0.65;
    for i in 0..n {
        for j in (i + 1)..n {
            if !adj[i].contains(&j) && (pos[i][0] - pos[j][0]).hypot(pos[i][1] - pos[j][1]) < clash_sep {
                has_any_clash = true;
                break;
            }
        }
        if has_any_clash {
            break;
        }
    }
    if has_any_clash {
        let base_cross = count_crossings(&pos);
        let mut relaxed = pos.clone();
        let rep_cut = IDEAL_BOND_LEN * 0.90;
        for _step in 0..45 {
            let mut disp = vec![[0.0_f64; 2]; n];
            for &(u, v, _) in edges {
                let dx = relaxed[v][0] - relaxed[u][0];
                let dy = relaxed[v][1] - relaxed[u][1];
                let d = dx.hypot(dy).max(1e-4);
                let f = (d - IDEAL_BOND_LEN) * 0.24;
                let fx = (dx / d) * f;
                let fy = (dy / d) * f;
                disp[u][0] += fx;
                disp[u][1] += fy;
                disp[v][0] -= fx;
                disp[v][1] -= fy;
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    if adj[i].contains(&j) {
                        continue;
                    }
                    let dx = relaxed[j][0] - relaxed[i][0];
                    let dy = relaxed[j][1] - relaxed[i][1];
                    let d = dx.hypot(dy).max(1e-4);
                    if d < rep_cut {
                        let push = (rep_cut - d) * 0.42;
                        let fx = (dx / d) * push;
                        let fy = (dy / d) * push;
                        disp[i][0] -= fx;
                        disp[i][1] -= fy;
                        disp[j][0] += fx;
                        disp[j][1] += fy;
                    }
                }
            }
            for i in 0..n {
                let scale = if atom_ring_sys[i].is_some() { 0.12 } else { 0.85 };
                relaxed[i][0] += (disp[i][0] * scale).clamp(-0.14, 0.14);
                relaxed[i][1] += (disp[i][1] * scale).clamp(-0.14, 0.14);
            }
        }
        if count_crossings(&relaxed) <= base_cross {
            pos = relaxed;
        }
    }

    // Center at origin and orient longest 2D principal axis horizontally.
    let nf = n as f64;
    let mx = pos.iter().map(|p| p[0]).sum::<f64>() / nf;
    let my = pos.iter().map(|p| p[1]).sum::<f64>() / nf;
    for p in &mut pos {
        p[0] -= mx;
        p[1] -= my;
    }

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cyy = 0.0;
    for p in &pos {
        cxx += p[0] * p[0];
        cxy += p[0] * p[1];
        cyy += p[1] * p[1];
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let mut ct = theta.cos();
    let mut st = theta.sin();
    let mut dir_weight = 0.0;
    for (idx, p) in pos.iter().enumerate() {
        let rx = p[0] * ct + p[1] * st;
        dir_weight += rx * ((idx as f64) - (nf - 1.0) * 0.5);
    }
    if dir_weight < 0.0 {
        ct = -ct;
        st = -st;
    }
    for p in &mut pos {
        let x = p[0];
        let y = p[1];
        p[0] = x * ct + y * st;
        p[1] = -x * st + y * ct;
    }
    pos
}

struct ScTplBuilder {
    atoms: Vec<(String, String, String, f64, f64, i8)>,
    bonds: Vec<(usize, usize, DiagramBondOrder, bool)>,
    rings: Vec<(Vec<usize>, bool)>,
}

impl ScTplBuilder {
    fn new() -> Self {
        Self {
            atoms: Vec::new(),
            bonds: Vec::new(),
            rings: Vec::new(),
        }
    }

    fn add(&mut self, name: &str, elem: &str, label: &str, x: f64, y: f64, charge: i8) -> usize {
        let idx = self.atoms.len();
        self.atoms.push((
            name.to_string(),
            elem.to_string(),
            label.to_string(),
            x,
            y,
            charge,
        ));
        idx
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        from: usize,
        len: f64,
        ang: f64,
        name: &str,
        elem: &str,
        label: &str,
        order: DiagramBondOrder,
        charge: i8,
    ) -> usize {
        let p = (self.atoms[from].3, self.atoms[from].4);
        let idx = self.add(
            name,
            elem,
            label,
            p.0 + len * ang.cos(),
            p.1 + len * ang.sin(),
            charge,
        );
        self.bonds.push((from, idx, order, false));
        idx
    }

    fn add_ring(
        &mut self,
        attach_idx: usize,
        r_len: usize,
        bond_len: f64,
        forward_ang: f64,
        specs: &[(&str, &str, &str, i8)],
        is_arom: bool,
    ) -> Vec<usize> {
        let kf = r_len as f64;
        let rad = bond_len / (2.0 * (PI / kf).sin());
        let ax = self.atoms[attach_idx].3;
        let ay = self.atoms[attach_idx].4;
        let cx = ax + rad * forward_ang.cos();
        let cy = ay + rad * forward_ang.sin();
        let mut indices = vec![attach_idx];
        for (step, spec) in specs.iter().enumerate().skip(1).take(r_len - 1) {
            let ang = forward_ang + PI + (step as f64) * 2.0 * PI / kf;
            let (nm, el, lb, chg) = *spec;
            let idx = self.add(nm, el, lb, cx + rad * ang.cos(), cy + rad * ang.sin(), chg);
            indices.push(idx);
        }
        let b_order = if is_arom {
            DiagramBondOrder::Aromatic
        } else {
            DiagramBondOrder::Single
        };
        for s in 0..r_len {
            self.bonds
                .push((indices[s], indices[(s + 1) % r_len], b_order, true));
        }
        self.rings.push((indices.clone(), is_arom));
        indices
    }
}

/// Returns template reach distance in Angstrom so pocket ellipse scales cleanly without collisions.
fn sidechain_template_reach(res_name: &str) -> f64 {
    match res_name.trim().to_ascii_uppercase().as_str() {
        "ARG" | "LYS" | "LYN" | "TRP" => 3.1,
        "PHE" | "TYR" | "PTR" | "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "GLN" | "GLU" | "GLH" | "MET" | "MSE" => 2.55,
        "ZN" | "MG" | "FE" | "CU" | "CA" | "MN" | "CO" | "NI" | "FE2" | "CU1" => 0.35,
        _ => 2.05,
    }
}

#[derive(Clone)]
struct CandidateContact {
    kind: DiagramInteractionKind,
    res_key: String,
    chain: String,
    res_seq: i32,
    ins_code: String,
    res_name: String,
    protein_atom: String,
    protein_elem: String,
    ligand_atom: String,
    ligand_atom_idx: Option<usize>,
    ligand_ring_idx: Option<usize>,
    target_x: f32,
    target_y: f32,
    donor_is_ligand: Option<bool>,
    distance: f64,
    dg: f32,
    is_backbone: bool,
    protein_coords_3d: Option<[f32; 3]>,
    ligand_coords_3d: Option<[f32; 3]>,
}

struct SidechainLattice {
    atoms: Vec<DiagramSidechainAtom>,
    bonds: Vec<DiagramSidechainBond>,
    rings: Vec<DiagramLigandRing>,
    tip_x: f64,
    tip_y: f64,
}

/// Builds a true 2D chemical R-group skeleton (all 20 standard amino acids + metals + backbone carbonyl),
/// oriented cleanly from `ca` toward `target`, placing the contacted atom closest to its ligand partner.
fn build_residue_sidechain_lattice(
    res_name: &str,
    res_class: DiagramResidueClass,
    contacts: &[CandidateContact],
    ca_x: f64,
    ca_y: f64,
) -> SidechainLattice {
    let rn = res_name.trim().to_ascii_uppercase();
    let p0 = &contacts[0];
    let has_bb = contacts.iter().any(|c| c.is_backbone);
    let primary_pa = p0.protein_atom.trim().to_ascii_uppercase();

    if res_class == DiagramResidueClass::Metal
        || matches!(
            rn.as_str(),
            "ZN" | "MG" | "FE" | "CU" | "CA" | "MN" | "CO" | "NI" | "FE2" | "CU1"
        )
    {
        let elem = format_element_symbol(&p0.protein_elem);
        let atom = DiagramSidechainAtom {
            name: p0.protein_atom.clone(),
            elem: elem.clone(),
            label: elem,
            x: ((ca_x * 1000.0).round() / 1000.0) as f32,
            y: ((ca_y * 1000.0).round() / 1000.0) as f32,
            formal_charge: 2,
            is_contact_atom: true,
        };
        return SidechainLattice {
            atoms: vec![atom],
            bonds: Vec::new(),
            rings: Vec::new(),
            tip_x: ca_x,
            tip_y: ca_y,
        };
    }

    let mut b = ScTplBuilder::new();
    let ca = b.add("CA", "C", "", 0.0, 0.0, 0);
    let a30 = PI / 6.0;
    let a90 = PI / 2.0;

    let l = match rn.as_str() {
        "ARG" | "LYS" | "LYN" | "TRP" => 0.64,
        "PHE" | "TYR" | "PTR" | "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "GLN" | "GLU" | "GLH" | "MET" | "MSE" => 0.72,
        _ => 0.78,
    };

    let backbone_only_polar = p0.is_backbone
        && !contacts.iter().any(|c| {
            !is_backbone_atom_name(&c.protein_atom)
                && c.kind != DiagramInteractionKind::Hydrophobic
        });

    if backbone_only_polar && rn != "GLY" {
        let needs_n = contacts
            .iter()
            .any(|c| c.protein_atom.trim().eq_ignore_ascii_case("N"));
        let needs_co = contacts.iter().any(|c| {
            let nm = c.protein_atom.trim().to_ascii_uppercase();
            nm == "O"
                || nm == "OXT"
                || (nm == "C" && c.kind != DiagramInteractionKind::Hydrophobic)
        });
        if needs_n && !needs_co {
            b.step(ca, l, 0.0, "N", "N", "NH", DiagramBondOrder::Single, 0);
        } else if needs_co && !needs_n {
            let c_bb = b.step(ca, l, a30, "C", "C", "", DiagramBondOrder::Single, 0);
            b.step(c_bb, l, -a30, "O", "O", "O", DiagramBondOrder::Double, 0);
        } else {
            let c_bb = b.step(ca, l, a30, "C", "C", "", DiagramBondOrder::Single, 0);
            b.step(c_bb, l, -a30, "O", "O", "O", DiagramBondOrder::Double, 0);
            b.step(ca, l, PI - a30, "N", "N", "NH", DiagramBondOrder::Single, 0);
        }
    } else if rn == "GLY" {
        let c = b.step(ca, l, a30, "C", "C", "", DiagramBondOrder::Single, 0);
        b.step(c, l, -a30, "O", "O", "O", DiagramBondOrder::Double, 0);
        b.step(ca, l, PI - a30, "N", "N", "NH", DiagramBondOrder::Single, 0);
    } else if rn == "ALA" {
        b.step(ca, l, 0.0, "CB", "C", "CH₃", DiagramBondOrder::Single, 0);
    } else if rn == "VAL" {
        let cb = b.step(ca, l, 0.0, "CB", "C", "", DiagramBondOrder::Single, 0);
        b.step(cb, l, PI / 3.0, "CG1", "C", "", DiagramBondOrder::Single, 0);
        b.step(cb, l, -PI / 3.0, "CG2", "C", "", DiagramBondOrder::Single, 0);
    } else if rn == "LEU" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        b.step(cg, l, a30, "CD1", "C", "", DiagramBondOrder::Single, 0);
        b.step(cg, l, -a90, "CD2", "C", "", DiagramBondOrder::Single, 0);
    } else if rn == "ILE" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        b.step(cb, l, a90, "CG2", "C", "", DiagramBondOrder::Single, 0);
        let cg1 = b.step(cb, l, -a30, "CG1", "C", "", DiagramBondOrder::Single, 0);
        b.step(cg1, l, a30, "CD1", "C", "", DiagramBondOrder::Single, 0);
    } else if rn == "SER" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        b.step(cb, l, -a30, "OG", "O", "OH", DiagramBondOrder::Single, 0);
    } else if rn == "THR" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        b.step(cb, l, -a30, "OG1", "O", "OH", DiagramBondOrder::Single, 0);
        b.step(cb, l, a90, "CG2", "C", "CH₃", DiagramBondOrder::Single, 0);
    } else if rn == "CYS" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        b.step(cb, l, -a30, "SG", "S", "SH", DiagramBondOrder::Single, 0);
    } else if rn == "MET" || rn == "MSE" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let sd = b.step(cg, l, a30, "SD", "S", "S", DiagramBondOrder::Single, 0);
        b.step(sd, l, -a30, "CE", "C", "CH₃", DiagramBondOrder::Single, 0);
    } else if rn == "ASP" || rn == "ASH" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        b.step(cg, l, a30, "OD1", "O", "O", DiagramBondOrder::Double, 0);
        b.step(cg, l, -a90, "OD2", "O", "O⁻", DiagramBondOrder::Single, -1);
    } else if rn == "ASN" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        b.step(cg, l, a30, "OD1", "O", "O", DiagramBondOrder::Double, 0);
        b.step(cg, l, -a90, "ND2", "N", "NH₂", DiagramBondOrder::Single, 0);
    } else if rn == "GLU" || rn == "GLH" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let cd = b.step(cg, l, a30, "CD", "C", "", DiagramBondOrder::Single, 0);
        b.step(cd, l, -a30, "OE1", "O", "O", DiagramBondOrder::Double, 0);
        b.step(cd, l, a90, "OE2", "O", "O⁻", DiagramBondOrder::Single, -1);
    } else if rn == "GLN" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let cd = b.step(cg, l, a30, "CD", "C", "", DiagramBondOrder::Single, 0);
        b.step(cd, l, -a30, "OE1", "O", "O", DiagramBondOrder::Double, 0);
        b.step(cd, l, a90, "NE2", "N", "NH₂", DiagramBondOrder::Single, 0);
    } else if rn == "LYS" || rn == "LYN" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let cd = b.step(cg, l, a30, "CD", "C", "", DiagramBondOrder::Single, 0);
        let ce = b.step(cd, l, -a30, "CE", "C", "", DiagramBondOrder::Single, 0);
        b.step(ce, l, a30, "NZ", "N", "NH₃⁺", DiagramBondOrder::Single, 1);
    } else if rn == "ARG" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let cd = b.step(cg, l, a30, "CD", "C", "", DiagramBondOrder::Single, 0);
        let ne = b.step(cd, l, -a30, "NE", "N", "NH", DiagramBondOrder::Single, 0);
        let cz = b.step(ne, l, a30, "CZ", "C", "", DiagramBondOrder::Single, 0);
        b.step(cz, 0.88, -a30, "NH1", "N", "NH₂⁺", DiagramBondOrder::Double, 1);
        b.step(cz, 0.88, a90, "NH2", "N", "NH₂", DiagramBondOrder::Single, 0);
    } else if rn == "HIS" || rn == "HID" || rn == "HIE" || rn == "HIP" || rn == "HSD" || rn == "HSE" || rn == "HSP" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        b.add_ring(
            cg,
            5,
            l,
            0.0,
            &[
                ("CG", "C", "", 0),
                ("ND1", "N", "NH", 0),
                ("CE1", "C", "", 0),
                ("NE2", "N", "N", 0),
                ("CD2", "C", "", 0),
            ],
            true,
        );
    } else if rn == "PHE" || rn == "TYR" || rn == "PTR" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let ring = b.add_ring(
            cg,
            6,
            l,
            0.0,
            &[
                ("CG", "C", "", 0),
                ("CD1", "C", "", 0),
                ("CE1", "C", "", 0),
                ("CZ", "C", "", 0),
                ("CE2", "C", "", 0),
                ("CD2", "C", "", 0),
            ],
            true,
        );
        if rn == "TYR" || rn == "PTR" {
            b.step(ring[3], l, 0.0, "OH", "O", "OH", DiagramBondOrder::Single, 0);
        }
    } else if rn == "TRP" {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        let cg = b.step(cb, l, -a30, "CG", "C", "", DiagramBondOrder::Single, 0);
        let r5 = b.add_ring(
            cg,
            5,
            l,
            0.0,
            &[
                ("CG", "C", "", 0),
                ("CD1", "C", "", 0),
                ("NE1", "N", "NH", 0),
                ("CE2", "C", "", 0),
                ("CD2", "C", "", 0),
            ],
            true,
        );
        let p_ce2 = (b.atoms[r5[3]].3, b.atoms[r5[3]].4);
        let p_cd2 = (b.atoms[r5[4]].3, b.atoms[r5[4]].4);
        let p5_cx = r5.iter().map(|&i| b.atoms[i].3).sum::<f64>() / 5.0;
        let p5_cy = r5.iter().map(|&i| b.atoms[i].4).sum::<f64>() / 5.0;
        let mx = (p_ce2.0 + p_cd2.0) * 0.5;
        let my = (p_ce2.1 + p_cd2.1) * 0.5;
        let uvx = p_cd2.0 - p_ce2.0;
        let uvy = p_cd2.1 - p_ce2.1;
        let elen = uvx.hypot(uvy).max(1e-4);
        let mut nx = -uvy / elen;
        let mut ny = uvx / elen;
        if (mx - p5_cx) * nx + (my - p5_cy) * ny < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        let apothem = (elen * 0.5) / (PI / 6.0).tan();
        let rad6 = (elen * 0.5) / (PI / 6.0).sin();
        let c6 = (mx + nx * apothem, my + ny * apothem);
        let ang0 = (p_ce2.1 - c6.1).atan2(p_ce2.0 - c6.0);
        let ang1 = (p_cd2.1 - c6.1).atan2(p_cd2.0 - c6.0);
        let step_a = if wrap_pi(ang1 - ang0) >= 0.0 {
            PI / 3.0
        } else {
            -PI / 3.0
        };
        let specs6 = [
            ("CZ2", "C", ""),
            ("CH2", "C", ""),
            ("CZ3", "C", ""),
            ("CE3", "C", ""),
        ];
        let mut r6 = vec![r5[3], r5[4]];
        for (k, (nm, el, lb)) in specs6.iter().enumerate() {
            let a = ang0 + ((k + 2) as f64) * step_a;
            let idx = b.add(nm, el, lb, c6.0 + rad6 * a.cos(), c6.1 + rad6 * a.sin(), 0);
            r6.push(idx);
        }
        for k in 1..6 {
            b.bonds
                .push((r6[k], r6[(k + 1) % 6], DiagramBondOrder::Aromatic, true));
        }
        b.rings.push((r6, true));
    } else if rn == "PRO" {
        b.add_ring(
            ca,
            5,
            l,
            0.0,
            &[
                ("CA", "C", "", 0),
                ("CB", "C", "", 0),
                ("CG", "C", "", 0),
                ("CD", "C", "", 0),
                ("N", "N", "NH", 0),
            ],
            false,
        );
    } else {
        let cb = b.step(ca, l, a30, "CB", "C", "", DiagramBondOrder::Single, 0);
        b.step(
            cb,
            l,
            -a30,
            &p0.protein_atom,
            &p0.protein_elem,
            &format_protein_tip_label(&rn, &p0.protein_atom, &p0.protein_elem),
            DiagramBondOrder::Single,
            0,
        );
    }

    if has_bb && rn != "GLY" && rn != "PRO" && !backbone_only_polar {
        if contacts.iter().any(|c| c.is_backbone && c.protein_atom != "N") {
            let c_bb = b.step(ca, l, -a90, "C", "C", "", DiagramBondOrder::Single, 0);
            b.step(c_bb, l, -a90 - PI / 3.0, "O", "O", "O", DiagramBondOrder::Double, 0);
        }
        if contacts.iter().any(|c| c.protein_atom == "N") {
            b.step(ca, l, PI - a30, "N", "N", "NH", DiagramBondOrder::Single, 0);
        }
    }

    let find_atom_idx = |pname: &str| -> usize {
        let pu = pname.trim().to_ascii_uppercase();
        if let Some(pos_i) = b.atoms.iter().position(|a| a.0.eq_ignore_ascii_case(&pu)) {
            return pos_i;
        }
        if pu == "C" {
            return 0;
        }
        if !b.rings.is_empty() && pu.starts_with('C') {
            return b.rings[0]
                .0
                .last()
                .copied()
                .unwrap_or(b.atoms.len().saturating_sub(1));
        }
        b.atoms
            .iter()
            .enumerate()
            .skip(1)
            .max_by(|(ia, a), (ib, b_at)| {
                let ha = a.1 != "C";
                let hb = b_at.1 != "C";
                ha.cmp(&hb).then_with(|| {
                    a.3.hypot(a.4)
                        .total_cmp(&b_at.3.hypot(b_at.4))
                        .then_with(|| ia.cmp(ib))
                })
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let anchor_idx = find_atom_idx(&primary_pa);
    let contacted_indices: BTreeSet<usize> =
        contacts.iter().map(|c| find_atom_idx(&c.protein_atom)).collect();

    let anchor_local = (b.atoms[anchor_idx].3, b.atoms[anchor_idx].4);
    let anchor_ang = if anchor_local.0.hypot(anchor_local.1) > 1e-4 {
        anchor_local.1.atan2(anchor_local.0)
    } else {
        0.0
    };
    let desired_ang = (f64::from(p0.target_y) - ca_y).atan2(f64::from(p0.target_x) - ca_x);

    let transform_pts = |flip_y: f64| -> Vec<[f64; 2]> {
        let fl_ang = if anchor_local.0.hypot(anchor_local.1) > 1e-4 {
            (anchor_local.1 * flip_y).atan2(anchor_local.0)
        } else {
            anchor_ang
        };
        let rot = desired_ang - fl_ang;
        let cr = rot.cos();
        let sr = rot.sin();
        b.atoms
            .iter()
            .map(|a| {
                let lx = a.3;
                let ly = a.4 * flip_y;
                [ca_x + lx * cr - ly * sr, ca_y + lx * sr + ly * cr]
            })
            .collect()
    };

    let world_pts = if contacts.len() > 1 {
        let c1 = &contacts[1];
        let sec_idx = find_atom_idx(&c1.protein_atom);
        let pts_pos = transform_pts(1.0);
        let pts_neg = transform_pts(-1.0);
        let d_pos = (pts_pos[sec_idx][0] - f64::from(c1.target_x))
            .hypot(pts_pos[sec_idx][1] - f64::from(c1.target_y));
        let d_neg = (pts_neg[sec_idx][0] - f64::from(c1.target_x))
            .hypot(pts_neg[sec_idx][1] - f64::from(c1.target_y));
        if d_neg + 1e-4 < d_pos {
            pts_neg
        } else {
            pts_pos
        }
    } else {
        transform_pts(1.0)
    };

    let atoms: Vec<DiagramSidechainAtom> = b
        .atoms
        .iter()
        .enumerate()
        .map(|(idx, a)| DiagramSidechainAtom {
            name: a.0.clone(),
            elem: a.1.clone(),
            label: a.2.clone(),
            x: ((world_pts[idx][0] * 1000.0).round() / 1000.0) as f32,
            y: ((world_pts[idx][1] * 1000.0).round() / 1000.0) as f32,
            formal_charge: a.5,
            is_contact_atom: contacted_indices.contains(&idx),
        })
        .collect();

    let bonds: Vec<DiagramSidechainBond> = b
        .bonds
        .iter()
        .map(|&(u, v, order, in_ring)| DiagramSidechainBond {
            a: u,
            b: v,
            order,
            in_ring,
        })
        .collect();

    let rings: Vec<DiagramLigandRing> = b
        .rings
        .iter()
        .map(|(idxs, is_arom)| {
            let rf = idxs.len() as f64;
            let cx = idxs.iter().map(|&i| world_pts[i][0]).sum::<f64>() / rf;
            let cy = idxs.iter().map(|&i| world_pts[i][1]).sum::<f64>() / rf;
            let rad = idxs
                .iter()
                .map(|&i| (world_pts[i][0] - cx).hypot(world_pts[i][1] - cy))
                .sum::<f64>()
                / rf;
            DiagramLigandRing {
                atom_indices: idxs.clone(),
                cx: ((cx * 1000.0).round() / 1000.0) as f32,
                cy: ((cy * 1000.0).round() / 1000.0) as f32,
                radius: ((rad * 1000.0).round() / 1000.0) as f32,
                is_aromatic: *is_arom,
            }
        })
        .collect();

    SidechainLattice {
        atoms,
        bonds,
        rings,
        tip_x: world_pts[anchor_idx][0],
        tip_y: world_pts[anchor_idx][1],
    }
}

fn classify_residue(res_name: &str) -> DiagramResidueClass {
    match res_name.trim().to_ascii_uppercase().as_str() {
        "ASP" | "GLU" | "ASH" | "GLH" => DiagramResidueClass::Acidic,
        "ARG" | "LYS" | "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "LYN" => {
            DiagramResidueClass::Basic
        }
        "ALA" | "VAL" | "LEU" | "ILE" | "MET" | "PHE" | "TRP" | "PRO" | "GLY" | "MSE" => {
            DiagramResidueClass::Hydrophobic
        }
        "ZN" | "MG" | "FE" | "CU" | "CA" | "MN" | "CO" | "NI" | "FE2" | "CU1" => {
            DiagramResidueClass::Metal
        }
        _ => DiagramResidueClass::Polar,
    }
}

fn residue_sidechain_ring_centroids(atoms: &[&ParsedAtom]) -> Option<[f64; 3]> {
    residue_sidechain_ring_planes(atoms)
        .into_iter()
        .next()
        .map(|(_, c, _)| c)
}

fn residue_sidechain_ring_planes(atoms: &[&ParsedAtom]) -> Vec<(&'static str, [f64; 3], [f64; 3])> {
    let Some(first) = atoms.first() else {
        return Vec::new();
    };
    let rn = first.id.res_name.trim().to_ascii_uppercase();
    let specs: &[(&[&str], &str)] = match rn.as_str() {
        "PHE" | "TYR" | "PTR" => &[(&["CG", "CD1", "CE1", "CZ", "CE2", "CD2"], "CG")],
        "TRP" => &[
            (&["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"], "CE2"),
            (&["CG", "CD1", "NE1", "CE2", "CD2"], "CG"),
        ],
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => {
            &[(&["CG", "ND1", "CE1", "NE2", "CD2"], "CG")]
        }
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for &(ring_atom_names, anchor) in specs {
        let mut pts = Vec::new();
        for nm in ring_atom_names {
            if let Some(a) = atoms.iter().find(|a| a.id.atom_name == *nm) {
                pts.push([f64::from(a.x), f64::from(a.y), f64::from(a.z)]);
            }
        }
        if let Some((center, unit, max_dev)) = crate::newell_ring_plane(&pts) {
            if max_dev <= 0.25 {
                out.push((anchor, center, unit));
            }
        }
    }
    out
}

fn infer_protein_atom_charge(res_name: &str, atom_name: &str) -> i8 {
    match (
        res_name.trim().to_ascii_uppercase().as_str(),
        atom_name.trim().to_ascii_uppercase().as_str(),
    ) {
        ("ASP" | "GLU", "OD1" | "OD2" | "OE1" | "OE2") => -1,
        ("ARG", "NH1" | "NH2" | "NE") | ("LYS", "NZ") | ("HIP", "ND1" | "NE2") => 1,
        _ => 0,
    }
}

fn format_protein_tip_label(res_name: &str, atom_name: &str, elem: &str) -> String {
    let an = atom_name.trim().to_ascii_uppercase();
    let rn = res_name.trim().to_ascii_uppercase();
    if an == "N" {
        return "NH".to_string();
    }
    match (rn.as_str(), an.as_str()) {
        ("ARG", "NH1" | "NH2") | ("LYS", "NZ") => "NH₂".to_string(),
        ("ARG", "NE") | ("TRP", "NE1") | ("GLN", "NE2") | ("ASN", "ND2") | ("HIS" | "HID" | "HIE" | "HIP", "ND1" | "NE2") => {
            "NH".to_string()
        }
        ("SER" | "THR" | "TYR", "OG" | "OG1" | "OH") => "OH".to_string(),
        ("CYS", "SG") => "SH".to_string(),
        ("MET", "SD") => "S".to_string(),
        _ => format_element_symbol(elem),
    }
}

fn is_ligand_donor_atom(elem: &str, label: &str) -> Option<bool> {
    if matches!(label, "OH" | "NH" | "NH⁺" | "NH₂" | "NH₂⁺" | "NH₃⁺" | "SH") {
        return Some(true);
    }
    if matches!(label, "O" | "O⁻" | "N" | "N⁺") || elem == "O" {
        return Some(false);
    }
    None
}

fn interaction_priority_rank(kind: DiagramInteractionKind) -> u8 {
    match kind {
        DiagramInteractionKind::MetalCoordination => 0,
        DiagramInteractionKind::SaltBridge => 1,
        DiagramInteractionKind::HydrogenBond => 2,
        DiagramInteractionKind::HalogenBond => 3,
        DiagramInteractionKind::Disulfide => 4,
        DiagramInteractionKind::CationPi => 5,
        DiagramInteractionKind::PiPi => 6,
        DiagramInteractionKind::Hydrophobic => 7,
    }
}

fn segment_intersects_rect(ax: f64, ay: f64, bx: f64, by: f64, rect: [f64; 4]) -> bool {
    let [min_x, min_y, max_x, max_y] = rect;
    let dx = bx - ax;
    let dy = by - ay;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    for &(p, q) in &[
        (-dx, ax - min_x),
        (dx, max_x - ax),
        (-dy, ay - min_y),
        (dy, max_y - ay),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return false;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    t0 <= t1
}

fn ring_newell_max_dev(ring: &[usize], xyz: &[[f64; 3]]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let rf = ring.len() as f64;
    let mut center = [0.0_f64; 3];
    for &idx in ring {
        center[0] += xyz[idx][0];
        center[1] += xyz[idx][1];
        center[2] += xyz[idx][2];
    }
    center[0] /= rf;
    center[1] /= rf;
    center[2] /= rf;
    let mut normal = [0.0_f64; 3];
    for k in 0..ring.len() {
        let a = xyz[ring[k]];
        let b = xyz[ring[(k + 1) % ring.len()]];
        normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
        normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
        normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if nlen <= 1e-6 {
        return 99.0;
    }
    let nx = normal[0] / nlen;
    let ny = normal[1] / nlen;
    let nz = normal[2] / nlen;
    ring.iter()
        .map(|&idx| {
            let p = xyz[idx];
            ((p[0] - center[0]) * nx + (p[1] - center[1]) * ny + (p[2] - center[2]) * nz).abs()
        })
        .fold(0.0_f64, f64::max)
}

fn estimate_contact_dg(kind: DiagramInteractionKind, dist: f64) -> f32 {
    let raw = match kind {
        DiagramInteractionKind::HydrogenBond => -(3.4 - (dist - 2.5).max(0.0) * 1.3).clamp(0.8, 3.3),
        DiagramInteractionKind::SaltBridge => -(3.6 - (dist - 2.6).max(0.0) * 0.9).clamp(1.2, 3.6),
        DiagramInteractionKind::HalogenBond => -(2.2 - (dist - 3.0).max(0.0) * 1.1).clamp(0.6, 2.2),
        DiagramInteractionKind::MetalCoordination => -3.2,
        DiagramInteractionKind::CationPi => -(2.6 - (dist - 3.4).max(0.0) * 0.7).clamp(0.8, 2.6),
        DiagramInteractionKind::PiPi => -(2.1 - (dist - 3.5).max(0.0) * 0.5).clamp(0.6, 2.1),
        DiagramInteractionKind::Hydrophobic => -(1.4 - (dist - 3.3).max(0.0) * 0.45).clamp(0.4, 1.4),
        DiagramInteractionKind::Disulfide => -2.5,
    };
    ((raw * 10.0).round() / 10.0) as f32
}

struct ResidueLinkMeta {
    key: String,
    chain: String,
    res_seq: i32,
    ins_code: char,
    res_name: String,
}

fn is_backbone_atom_name(name: &str) -> bool {
    matches!(name.trim().to_ascii_uppercase().as_str(), "N" | "CA" | "C" | "O" | "OXT")
}

fn res_link_kind_rank(kind: DiagramInteractionKind) -> u8 {
    match kind {
        DiagramInteractionKind::Disulfide => 0,
        DiagramInteractionKind::SaltBridge => 1,
        DiagramInteractionKind::HydrogenBond => 2,
        DiagramInteractionKind::CationPi => 3,
        DiagramInteractionKind::PiPi => 4,
        _ => 5,
    }
}

/// Detects real 3D non-covalent / disulfide interactions among selected pocket residues.
fn detect_residue_links(
    complex_id: &str,
    metas: &[ResidueLinkMeta],
    res_atoms_map: &BTreeMap<(String, i32, char), Vec<&ParsedAtom>>,
) -> Vec<DiagramResidueLink> {
    let mut links: Vec<(u8, DiagramResidueLink)> = Vec::new();
    for i in 0..metas.len() {
        let mi = &metas[i];
        let Some(atoms_i) = res_atoms_map.get(&(mi.chain.clone(), mi.res_seq, mi.ins_code)) else {
            continue;
        };
        let rn_i = mi.res_name.trim().to_ascii_uppercase();
        for mj in metas.iter().skip(i + 1) {
            let Some(atoms_j) = res_atoms_map.get(&(mj.chain.clone(), mj.res_seq, mj.ins_code)) else {
                continue;
            };
            let rn_j = mj.res_name.trim().to_ascii_uppercase();
            let seq_adj = mi.chain == mj.chain && (mi.res_seq - mj.res_seq).abs() <= 1;

            let mut best: Option<(u8, f64, String, String, bool)> = None;
            let mut consider = |kind: DiagramInteractionKind, d: f64, a_name: String, b_name: String, is_bb: bool| {
                let rk = res_link_kind_rank(kind);
                let replace = match &best {
                    None => true,
                    Some((bk, bd, _, _, _)) => rk < *bk || (rk == *bk && d < *bd),
                };
                if replace {
                    best = Some((rk, d, a_name, b_name, is_bb));
                }
            };

            for &pa in atoms_i {
                let pa_xyz = [f64::from(pa.x), f64::from(pa.y), f64::from(pa.z)];
                let pa_bb = is_backbone_atom_name(&pa.id.atom_name);
                let pa_acid = matches!(rn_i.as_str(), "ASP" | "GLU" | "ASH" | "GLH")
                    && (pa.id.atom_name.starts_with("OD") || pa.id.atom_name.starts_with("OE"));
                let pa_base = matches!(rn_i.as_str(), "ARG" | "LYS" | "HIP" | "HID" | "HIE")
                    && (pa.id.atom_name.starts_with("NH")
                        || pa.id.atom_name == "NZ"
                        || pa.id.atom_name == "NE");

                for &pb in atoms_j {
                    let pb_bb = is_backbone_atom_name(&pb.id.atom_name);
                    if pa_bb && pb_bb && (seq_adj || (mi.chain == mj.chain && (mi.res_seq - mj.res_seq).abs() <= 4)) {
                        continue;
                    }
                    let d = dist3(pa_xyz, [f64::from(pb.x), f64::from(pb.y), f64::from(pb.z)]);
                    if d > 4.1 {
                        continue;
                    }
                    let pb_acid = matches!(rn_j.as_str(), "ASP" | "GLU" | "ASH" | "GLH")
                        && (pb.id.atom_name.starts_with("OD") || pb.id.atom_name.starts_with("OE"));
                    let pb_base = matches!(rn_j.as_str(), "ARG" | "LYS" | "HIP" | "HID" | "HIE")
                        && (pb.id.atom_name.starts_with("NH")
                            || pb.id.atom_name == "NZ"
                            || pb.id.atom_name == "NE");

                    if d <= 2.35 && pa.elem == "S" && pb.elem == "S" {
                        consider(
                            DiagramInteractionKind::Disulfide,
                            d,
                            pa.id.atom_name.clone(),
                            pb.id.atom_name.clone(),
                            false,
                        );
                    } else if d <= 4.0 && ((pa_acid && pb_base) || (pb_acid && pa_base)) {
                        consider(
                            DiagramInteractionKind::SaltBridge,
                            d,
                            pa.id.atom_name.clone(),
                            pb.id.atom_name.clone(),
                            false,
                        );
                    } else if (2.35..=3.5).contains(&d)
                        && matches!(pa.elem.as_str(), "N" | "O")
                        && matches!(pb.elem.as_str(), "N" | "O")
                    {
                        consider(
                            DiagramInteractionKind::HydrogenBond,
                            d,
                            pa.id.atom_name.clone(),
                            pb.id.atom_name.clone(),
                            pa_bb && pb_bb,
                        );
                    }
                }
            }

            if let (Some(ri), Some(rj)) = (
                residue_sidechain_ring_centroids(atoms_i),
                residue_sidechain_ring_centroids(atoms_j),
            ) {
                let d_pi = dist3(ri, rj);
                if (2.8..=5.0).contains(&d_pi) {
                    consider(
                        DiagramInteractionKind::PiPi,
                        d_pi,
                        "CG".to_string(),
                        "CG".to_string(),
                        false,
                    );
                }
            }

            let mut check_cat_pi = |cation_atoms: &[&ParsedAtom], cation_rn: &str, ring_atoms: &[&ParsedAtom], rev: bool| {
                if let Some(rc) = residue_sidechain_ring_centroids(ring_atoms) {
                    for &ca in cation_atoms {
                        let is_cat = (cation_rn == "ARG"
                            && matches!(ca.id.atom_name.as_str(), "NH1" | "NH2" | "CZ"))
                            || (cation_rn == "LYS" && ca.id.atom_name == "NZ");
                        if !is_cat {
                            continue;
                        }
                        let d = dist3([f64::from(ca.x), f64::from(ca.y), f64::from(ca.z)], rc);
                        if (2.6..=4.8).contains(&d) {
                            let (a_nm, b_nm) = if rev {
                                ("CG".to_string(), ca.id.atom_name.clone())
                            } else {
                                (ca.id.atom_name.clone(), "CG".to_string())
                            };
                            consider(DiagramInteractionKind::CationPi, d, a_nm, b_nm, false);
                        }
                    }
                }
            };
            check_cat_pi(atoms_i, &rn_i, atoms_j, false);
            check_cat_pi(atoms_j, &rn_j, atoms_i, true);

            if let Some((rk, d, fa, tb, is_bb)) = best {
                let kind = match rk {
                    0 => DiagramInteractionKind::Disulfide,
                    1 => DiagramInteractionKind::SaltBridge,
                    2 => DiagramInteractionKind::HydrogenBond,
                    3 => DiagramInteractionKind::CationPi,
                    _ => DiagramInteractionKind::PiPi,
                };
                let lid = format!(
                    "rl_{:08x}",
                    fnv1a32(format!("{complex_id}:{}:{}:{fa}:{tb}", mi.key, mj.key).as_bytes())
                );
                links.push((
                    rk,
                    DiagramResidueLink {
                        id: lid,
                        kind,
                        from_residue_key: mi.key.clone(),
                        to_residue_key: mj.key.clone(),
                        from_atom: fa,
                        to_atom: tb,
                        distance_angstrom: ((d * 100.0).round() / 100.0) as f32,
                        is_backbone: is_bb,
                    },
                ));
            }
        }
    }

    links.sort_by(|a, b| {
        a.1.is_backbone
            .cmp(&b.1.is_backbone)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.distance_angstrom.total_cmp(&b.1.distance_angstrom))
            .then_with(|| a.1.from_residue_key.cmp(&b.1.from_residue_key))
            .then_with(|| a.1.to_residue_key.cmp(&b.1.to_residue_key))
    });
    links.into_iter().take(6).map(|(_, l)| l).collect()
}

/// Generates a deterministic, pixel-free 2D interaction diagram layout for `id` (crystal or docked/uploaded ligand).
pub fn generate_interaction_diagram_2d(
    core: &StudioCore,
    id: &str,
    ligand_id: Option<&str>,
    centered_ligand_coords: Option<&[f32]>,
) -> Result<InteractionDiagram2dReport, CoreError> {
    let bundle = core.load_receptor_bundle(id)?;
    let complex = bundle.complex;
    let metals = formats::aux_metals_to_parsed_atoms(&bundle.aux);
    let mut active_lig_atoms =
        analysis::resolve_active_ligand(core, &complex, ligand_id, centered_ligand_coords)?;
    if active_lig_atoms.is_empty() {
        return Err(CoreError::NoLigandAtoms(complex.summary.id));
    }
    if ligand_id.map(str::trim).filter(|s| !s.is_empty()).is_none()
        && centered_ligand_coords.is_none()
    {
        let distinct_instances: BTreeSet<(u16, &str, i32, char, &str)> = active_lig_atoms
            .iter()
            .map(|a| {
                (
                    a.id.model,
                    a.id.chain.as_str(),
                    a.id.res_seq,
                    a.id.ins_code,
                    a.id.res_name.as_str(),
                )
            })
            .collect();
        if distinct_instances.len() > 1 {
            let prot_pts: Vec<(u16, f64, f64, f64)> = complex
                .protein_atoms
                .iter()
                .map(|p| (p.id.model, f64::from(p.x), f64::from(p.y), f64::from(p.z)))
                .collect();
            let cands: Vec<crate::PrimaryLigandCandidate<'_>> = active_lig_atoms
                .iter()
                .map(|a| {
                    (
                        a.id.model,
                        a.id.chain.as_str(),
                        a.id.res_seq,
                        a.id.ins_code,
                        a.id.res_name.as_str(),
                        a.elem.as_str(),
                        f64::from(a.x),
                        f64::from(a.y),
                        f64::from(a.z),
                    )
                })
                .collect();
            if let Some((m, ch, rs, ic, rn)) =
                crate::pick_primary_ligand_instance(&prot_pts, &cands, None)
            {
                active_lig_atoms.retain(|a| {
                    a.id.model == m
                        && a.id.chain == ch
                        && a.id.res_seq == rs
                        && a.id.ins_code == ic
                        && a.id.res_name == rn
                });
            }
        }
    }

    // Center active ligand coordinates cleanly if custom library ligand was unshifted,
    // wait: resolve_active_ligand already shifts into complex-centroid coordinates!
    // Re-center 3D working frame around the active ligand's own geometric center so docked poses project cleanly.
    let lig_n = active_lig_atoms.len();
    let lig_xyz: Vec<[f64; 3]> = active_lig_atoms
        .iter()
        .map(|a| [f64::from(a.x), f64::from(a.y), f64::from(a.z)])
        .collect();
    let mut lig_center3 = [0.0_f64; 3];
    for p in &lig_xyz {
        lig_center3[0] += p[0];
        lig_center3[1] += p[1];
        lig_center3[2] += p[2];
    }
    lig_center3[0] /= lig_n as f64;
    lig_center3[1] /= lig_n as f64;
    lig_center3[2] /= lig_n as f64;

    // 1. Ligand bond & ring perception in real 3D Angstrom geometry
    let bonds_raw = perceive_ligand_bonds(&active_lig_atoms, &lig_xyz);
    let rings_raw = find_chordless_rings(&active_lig_atoms, &bonds_raw, &lig_xyz);

    let mut ring_atom_flags = vec![false; lig_n];
    let mut aromatic_atom_flags = vec![false; lig_n];
    let mut ring_edge_map: BTreeMap<(usize, usize), bool> = BTreeMap::new();
    for (ring, is_arom) in &rings_raw {
        for k in 0..ring.len() {
            let u = ring[k];
            let v = ring[(k + 1) % ring.len()];
            ring_atom_flags[u] = true;
            if *is_arom {
                aromatic_atom_flags[u] = true;
            }
            let ek = (u.min(v), u.max(v));
            let prev = ring_edge_map.get(&ek).copied().unwrap_or(false);
            ring_edge_map.insert(ek, prev || *is_arom);
        }
    }

    let mut degree = vec![0u8; lig_n];
    let mut lig_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lig_n];
    for &(u, v, d) in &bonds_raw {
        degree[u] = degree[u].saturating_add(1);
        degree[v] = degree[v].saturating_add(1);
        lig_adj[u].push((v, d));
        lig_adj[v].push((u, d));
    }

    // 2. PCA 3D -> 2D + Ring-Preserving Relaxation
    let (ax_u, ax_v, ax_w) = pca_3d_basis(&lig_xyz);
    let dot3 = |p: [f64; 3], axis: [f64; 3]| -> f64 {
        (p[0] - lig_center3[0]) * axis[0]
            + (p[1] - lig_center3[1]) * axis[1]
            + (p[2] - lig_center3[2]) * axis[2]
    };

    let pca_xy: Vec<[f64; 2]> = lig_xyz.iter().map(|&p| [dot3(p, ax_u), dot3(p, ax_v)]).collect();
    let z_depths: Vec<f32> = lig_xyz.iter().map(|&p| dot3(p, ax_w) as f32).collect();
    let pos2d = layout_2d_ligand_lattice(lig_n, &pca_xy, &lig_xyz, &bonds_raw, &rings_raw);

    // 3. Classify bond orders, formal charges & chemical atom labels
    let mut orders: Vec<DiagramBondOrder> = vec![DiagramBondOrder::Single; bonds_raw.len()];
    let mut formal_charges: Vec<i8> = vec![0; lig_n];
    let mut bond_edge_idx: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (e_idx, &(u, v, _)) in bonds_raw.iter().enumerate() {
        let ek = (u.min(v), u.max(v));
        bond_edge_idx.insert(ek, e_idx);
        if ring_edge_map.get(&ek).copied().unwrap_or(false) {
            orders[e_idx] = DiagramBondOrder::Aromatic;
        }
    }

    // 3a. Carboxylates (COO-) and carbonyls (C=O)
    let mut carbonyl_c_atoms = vec![false; lig_n];
    for (c_idx, atom) in active_lig_atoms.iter().enumerate() {
        if atom.elem != "C" {
            continue;
        }
        let mut term_o: Vec<(usize, f64)> = lig_adj[c_idx]
            .iter()
            .copied()
            .filter(|&(o_idx, d)| {
                active_lig_atoms[o_idx].elem == "O" && degree[o_idx] == 1 && d <= 1.44
            })
            .collect();
        term_o.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        if term_o.len() >= 2 && degree[c_idx] <= 3 && term_o[0].1 <= 1.38 {
            let ek = (c_idx.min(term_o[0].0), c_idx.max(term_o[0].0));
            if let Some(&e_idx) = bond_edge_idx.get(&ek) {
                orders[e_idx] = DiagramBondOrder::Double;
            }
            carbonyl_c_atoms[c_idx] = true;
            for &(o_idx, _) in term_o.iter().skip(1) {
                formal_charges[o_idx] = -1;
            }
        } else if let Some(&(o_idx, d)) = term_o.first() {
            if d <= 1.30 {
                let ek = (c_idx.min(o_idx), c_idx.max(o_idx));
                if let Some(&e_idx) = bond_edge_idx.get(&ek) {
                    orders[e_idx] = DiagramBondOrder::Double;
                }
                carbonyl_c_atoms[c_idx] = true;
            }
        }
    }

    // 3b. Sulfoxides / Sulfones / Sulfonamides / Sulfates (S=O, S-O-)
    for (s_idx, atom) in active_lig_atoms.iter().enumerate() {
        if atom.elem != "S" || degree[s_idx] < 3 {
            continue;
        }
        let mut term_o: Vec<(usize, f64)> = lig_adj[s_idx]
            .iter()
            .copied()
            .filter(|&(o_idx, d)| {
                active_lig_atoms[o_idx].elem == "O" && degree[o_idx] == 1 && d <= 1.62
            })
            .collect();
        term_o.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let max_doubles = if degree[s_idx] == 3 { 1 } else { 2 };
        let mut doubled = 0usize;
        for &(o_idx, d) in &term_o {
            if doubled < max_doubles && d <= 1.56 {
                let ek = (s_idx.min(o_idx), s_idx.max(o_idx));
                if let Some(&e_idx) = bond_edge_idx.get(&ek) {
                    orders[e_idx] = DiagramBondOrder::Double;
                }
                doubled += 1;
            } else {
                formal_charges[o_idx] = -1;
            }
        }
    }

    // 3c. Phosphoryl / Phosphates / Phosphonates (P=O, P-O-)
    for (p_idx, atom) in active_lig_atoms.iter().enumerate() {
        if atom.elem != "P" || degree[p_idx] < 3 {
            continue;
        }
        let mut term_o: Vec<(usize, f64)> = lig_adj[p_idx]
            .iter()
            .copied()
            .filter(|&(o_idx, d)| {
                active_lig_atoms[o_idx].elem == "O" && degree[o_idx] == 1 && d <= 1.66
            })
            .collect();
        term_o.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        if let Some((&(o0, d0), rest)) = term_o.split_first() {
            if d0 <= 1.62 {
                let ek = (p_idx.min(o0), p_idx.max(o0));
                if let Some(&e_idx) = bond_edge_idx.get(&ek) {
                    orders[e_idx] = DiagramBondOrder::Double;
                }
                for &(o_idx, _) in rest {
                    formal_charges[o_idx] = -1;
                }
            } else {
                for &(o_idx, _) in &term_o {
                    formal_charges[o_idx] = -1;
                }
            }
        }
    }

    // 3d. Nitro groups (-N+(=O)-O-), N-oxides, and quaternary N+
    for (n_idx, atom) in active_lig_atoms.iter().enumerate() {
        if atom.elem != "N" {
            continue;
        }
        let mut term_o: Vec<(usize, f64)> = lig_adj[n_idx]
            .iter()
            .copied()
            .filter(|&(o_idx, d)| {
                active_lig_atoms[o_idx].elem == "O" && degree[o_idx] == 1 && d <= 1.44
            })
            .collect();
        term_o.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        if degree[n_idx] == 3 && term_o.len() == 2 && term_o[1].1 <= 1.35 {
            let ek = (n_idx.min(term_o[0].0), n_idx.max(term_o[0].0));
            if let Some(&e_idx) = bond_edge_idx.get(&ek) {
                orders[e_idx] = DiagramBondOrder::Double;
            }
            formal_charges[n_idx] = 1;
            formal_charges[term_o[1].0] = -1;
        } else if degree[n_idx] >= 4 {
            formal_charges[n_idx] = 1;
            if term_o.len() == 1 {
                formal_charges[term_o[0].0] = -1;
            }
        }
    }

    let order_half_val = |o: DiagramBondOrder| -> usize {
        match o {
            DiagramBondOrder::Single => 2,
            DiagramBondOrder::Aromatic => 3,
            DiagramBondOrder::Double => 4,
            DiagramBondOrder::Triple => 6,
        }
    };
    let mut used_half_val = vec![0usize; lig_n];
    for (e_idx, &(u, v, _)) in bonds_raw.iter().enumerate() {
        let hv = order_half_val(orders[e_idx]);
        used_half_val[u] += hv;
        used_half_val[v] += hv;
    }
    let max_half_val = |idx: usize| -> usize {
        match active_lig_atoms[idx].elem.as_str() {
            "C" => 8,
            "N" => {
                if formal_charges[idx] > 0 {
                    8
                } else {
                    6
                }
            }
            "O" => 4,
            "S" => 12,
            "P" => 10,
            _ => 8,
        }
    };

    // 3e. Linear sp triple bonds (C#C, C#N)
    let is_sp_linear_end = |idx: usize, partner: usize| -> bool {
        if degree[idx] <= 1 {
            return true;
        }
        if degree[idx] > 2 {
            return false;
        }
        let Some(&(other, _)) = lig_adj[idx].iter().find(|&&(nb, _)| nb != partner) else {
            return false;
        };
        let p0 = lig_xyz[idx];
        let a = [
            lig_xyz[other][0] - p0[0],
            lig_xyz[other][1] - p0[1],
            lig_xyz[other][2] - p0[2],
        ];
        let b = [
            lig_xyz[partner][0] - p0[0],
            lig_xyz[partner][1] - p0[1],
            lig_xyz[partner][2] - p0[2],
        ];
        let la = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let lb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
        if la <= 1e-4 || lb <= 1e-4 {
            return false;
        }
        let cos_ang = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb);
        cos_ang <= -0.82
    };
    for (e_idx, &(u, v, d)) in bonds_raw.iter().enumerate() {
        if orders[e_idx] != DiagramBondOrder::Single
            || aromatic_atom_flags[u]
            || aromatic_atom_flags[v]
            || degree[u] > 2
            || degree[v] > 2
        {
            continue;
        }
        let eu = active_lig_atoms[u].elem.as_str();
        let ev = active_lig_atoms[v].elem.as_str();
        let is_cc_triple = eu == "C" && ev == "C" && d <= 1.24;
        let is_cn_triple = ((eu == "C" && ev == "N" && degree[v] == 1)
            || (ev == "C" && eu == "N" && degree[u] == 1))
            && d <= 1.20;
        if (is_cc_triple || is_cn_triple)
            && is_sp_linear_end(u, v)
            && is_sp_linear_end(v, u)
            && used_half_val[u] + 4 <= max_half_val(u)
            && used_half_val[v] + 4 <= max_half_val(v)
        {
            orders[e_idx] = DiagramBondOrder::Triple;
            used_half_val[u] += 4;
            used_half_val[v] += 4;
        }
    }

    // 3f. Valence-tracked non-aromatic double bonds (C=C, C=N, N=N), including planar carbonyl 5/6-rings
    let mut planar_carbonyl_ring_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (ring, is_arom) in &rings_raw {
        if *is_arom || !(5..=6).contains(&ring.len()) {
            continue;
        }
        let has_ring_carbonyl = ring.iter().any(|&idx| carbonyl_c_atoms[idx]);
        if has_ring_carbonyl && ring_newell_max_dev(ring, &lig_xyz) <= 0.14 {
            for k in 0..ring.len() {
                let u = ring[k];
                let v = ring[(k + 1) % ring.len()];
                planar_carbonyl_ring_edges.insert((u.min(v), u.max(v)));
            }
        }
    }
    let mut double_cands: Vec<(f64, usize, usize, usize)> = bonds_raw
        .iter()
        .enumerate()
        .filter_map(|(e_idx, &(u, v, d))| {
            if orders[e_idx] != DiagramBondOrder::Single
                || aromatic_atom_flags[u]
                || aromatic_atom_flags[v]
            {
                return None;
            }
            let eu = active_lig_atoms[u].elem.as_str();
            let ev = active_lig_atoms[v].elem.as_str();
            if matches!((eu, ev), ("C", "C") | ("C", "N") | ("N", "C") | ("N", "N")) {
                Some((d, e_idx, u, v))
            } else {
                None
            }
        })
        .collect();
    double_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (d, e_idx, u, v) in double_cands {
        let eu = active_lig_atoms[u].elem.as_str();
        let ev = active_lig_atoms[v].elem.as_str();
        let ek = (u.min(v), u.max(v));
        let limit = if eu == "C" && ev == "C" {
            if planar_carbonyl_ring_edges.contains(&ek) {
                1.405
            } else {
                1.375
            }
        } else {
            1.32
        };
        if d <= limit
            && used_half_val[u] + 2 <= max_half_val(u)
            && used_half_val[v] + 2 <= max_half_val(v)
        {
            orders[e_idx] = DiagramBondOrder::Double;
            used_half_val[u] += 2;
            used_half_val[v] += 2;
        }
    }

    // Pyrrole/indole-like NH detection: an unsubstituted aromatic 5-ring with no O/S and no deg>=3 N
    let mut pyrrole_nh_atoms = vec![false; lig_n];
    for (ring, is_arom) in &rings_raw {
        if !*is_arom || ring.len() != 5 {
            continue;
        }
        let has_chalcogen_or_sub_n = ring.iter().any(|&idx| {
            let el = active_lig_atoms[idx].elem.as_str();
            el == "O" || el == "S" || (el == "N" && degree[idx] >= 3)
        });
        if !has_chalcogen_or_sub_n {
            if let Some(&n_idx) = ring
                .iter()
                .find(|&&idx| active_lig_atoms[idx].elem == "N" && degree[idx] == 2)
            {
                pyrrole_nh_atoms[n_idx] = true;
            }
        }
    }

    let mut ligand_bonds = Vec::with_capacity(bonds_raw.len());
    for (e_idx, &(u, v, _)) in bonds_raw.iter().enumerate() {
        let ek = (u.min(v), u.max(v));
        let in_ring = ring_edge_map.contains_key(&ek);
        let order = orders[e_idx];

        let is_wedge = order == DiagramBondOrder::Single
            && !in_ring
            && ((active_lig_atoms[u].elem == "C"
                && !aromatic_atom_flags[u]
                && degree[u] >= 3
                && degree[v] == 1)
                || (active_lig_atoms[v].elem == "C"
                    && !aromatic_atom_flags[v]
                    && degree[v] >= 3
                    && degree[u] == 1))
            && (z_depths[u] - z_depths[v]).abs() > 0.35;

        ligand_bonds.push(DiagramLigandBond {
            a: u,
            b: v,
            order,
            in_ring,
            is_wedge,
        });
    }

    let mut is_amide_n = vec![false; lig_n];
    for (n_idx, atom) in active_lig_atoms.iter().enumerate() {
        if atom.elem != "N" {
            continue;
        }
        for &(nbr_c, _) in &lig_adj[n_idx] {
            if active_lig_atoms[nbr_c].elem == "C"
                && lig_adj[nbr_c].iter().any(|&(o_idx, _)| {
                    let ek = (nbr_c.min(o_idx), nbr_c.max(o_idx));
                    active_lig_atoms[o_idx].elem == "O"
                        && ligand_bonds.iter().any(|b| {
                            b.a.min(b.b) == ek.0
                                && b.a.max(b.b) == ek.1
                                && b.order == DiagramBondOrder::Double
                        })
                })
            {
                is_amide_n[n_idx] = true;
                break;
            }
        }
    }

    // 3g. Physiological protonation (NH+) for basic tertiary sp3 aliphatic amines near acceptors / anions
    let primary_model = complex.protein_atoms.first().map(|a| a.id.model).unwrap_or(1);
    let has_only_single_bonds = |atom_idx: usize| -> bool {
        ligand_bonds
            .iter()
            .filter(|b| b.a == atom_idx || b.b == atom_idx)
            .all(|b| b.order == DiagramBondOrder::Single)
    };
    let mut amine_cands: Vec<(f64, usize)> = Vec::new();
    for (n_idx, atom) in active_lig_atoms.iter().enumerate() {
        if atom.elem != "N"
            || degree[n_idx] != 3
            || formal_charges[n_idx] != 0
            || aromatic_atom_flags[n_idx]
            || is_amide_n[n_idx]
            || !has_only_single_bonds(n_idx)
        {
            continue;
        }
        let all_sp3_carbon = lig_adj[n_idx].iter().all(|&(nb, _)| {
            active_lig_atoms[nb].elem == "C"
                && !aromatic_atom_flags[nb]
                && !carbonyl_c_atoms[nb]
                && has_only_single_bonds(nb)
        });
        if !all_sp3_carbon {
            continue;
        }
        let mut best_d = f64::INFINITY;
        let nxyz = lig_xyz[n_idx];
        for pa in &complex.protein_atoms {
            if pa.id.model != primary_model {
                continue;
            }
            let is_acc = pa.elem == "O"
                || infer_protein_atom_charge(&pa.id.res_name, &pa.id.atom_name) < 0;
            if !is_acc {
                continue;
            }
            let dx = f64::from(pa.x) - nxyz[0];
            if dx.abs() > 3.95 {
                continue;
            }
            let dy = f64::from(pa.y) - nxyz[1];
            if dy.abs() > 3.95 {
                continue;
            }
            let dz = f64::from(pa.z) - nxyz[2];
            if dz.abs() > 3.95 {
                continue;
            }
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if (pa.elem == "O" && d <= 3.5)
                || (infer_protein_atom_charge(&pa.id.res_name, &pa.id.atom_name) < 0 && d <= 3.95)
            {
                best_d = best_d.min(d);
            }
        }
        if best_d.is_finite() {
            amine_cands.push((best_d, n_idx));
        }
    }
    amine_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut protonated_small_rings: BTreeSet<usize> = BTreeSet::new();
    for (_d, n_idx) in amine_cands {
        let small_rings: Vec<usize> = rings_raw
            .iter()
            .enumerate()
            .filter_map(|(r_idx, (ring, _))| {
                if ring.len() <= 8 && ring.contains(&n_idx) {
                    Some(r_idx)
                } else {
                    None
                }
            })
            .collect();
        if small_rings
            .iter()
            .any(|r_idx| protonated_small_rings.contains(r_idx))
        {
            continue;
        }
        formal_charges[n_idx] = 1;
        for r_idx in small_rings {
            protonated_small_rings.insert(r_idx);
        }
    }

    // Solvent exposure (normalized count of nearby receptor atoms within 5.5 A)
    let mut ligand_atoms = Vec::with_capacity(lig_n);
    for (idx, atom) in active_lig_atoms.iter_mut().enumerate() {
        let ax = lig_xyz[idx][0];
        let ay = lig_xyz[idx][1];
        let az = lig_xyz[idx][2];
        let mut nearby = 0usize;
        for pa in &complex.protein_atoms {
            let dx = f64::from(pa.x) - ax;
            if dx.abs() > 5.5 {
                continue;
            }
            let dy = f64::from(pa.y) - ay;
            if dy.abs() > 5.5 {
                continue;
            }
            let dz = f64::from(pa.z) - az;
            if dz.abs() <= 5.5 && (dx * dx + dy * dy + dz * dz) <= 30.25 {
                nearby += 1;
            }
        }
        let solvent_exposure = ((1.0 - (nearby as f64 / 18.0)).clamp(0.0, 1.0)) as f32;

        let deg = degree[idx];
        let has_triple = ligand_bonds
            .iter()
            .any(|b| (b.a == idx || b.b == idx) && b.order == DiagramBondOrder::Triple);
        let has_double_or_arom = ligand_bonds.iter().any(|b| {
            (b.a == idx || b.b == idx)
                && matches!(
                    b.order,
                    DiagramBondOrder::Double | DiagramBondOrder::Triple | DiagramBondOrder::Aromatic
                )
        });
        let formal_charge = formal_charges[idx];
        let label = match atom.elem.as_str() {
            "C" => String::new(),
            "O" => {
                if formal_charge < 0 {
                    "O⁻".to_string()
                } else if deg >= 2 || has_double_or_arom {
                    "O".to_string()
                } else {
                    "OH".to_string()
                }
            }
            "N" => {
                if formal_charge > 0 {
                    if deg <= 1 && !has_double_or_arom {
                        "NH₃⁺".to_string()
                    } else if deg == 2 && !has_double_or_arom {
                        "NH₂⁺".to_string()
                    } else if deg == 3 && !has_double_or_arom {
                        "NH⁺".to_string()
                    } else {
                        "N⁺".to_string()
                    }
                } else if has_triple {
                    "N".to_string()
                } else if pyrrole_nh_atoms[idx] {
                    "NH".to_string()
                } else if aromatic_atom_flags[idx] || deg >= 3 || (has_double_or_arom && deg >= 2) {
                    "N".to_string()
                } else if deg == 2 {
                    "NH".to_string()
                } else if deg <= 1 && !has_double_or_arom {
                    "NH₂".to_string()
                } else {
                    "NH".to_string()
                }
            }
            "S" => {
                if deg <= 1 && !has_double_or_arom {
                    "SH".to_string()
                } else {
                    "S".to_string()
                }
            }
            other => format_element_symbol(other),
        };

        ligand_atoms.push(DiagramLigandAtom {
            index: idx,
            atom_name: atom.id.atom_name.clone(),
            elem: atom.elem.clone(),
            label,
            x: ((pos2d[idx][0] * 1000.0).round() / 1000.0) as f32,
            y: ((pos2d[idx][1] * 1000.0).round() / 1000.0) as f32,
            z_depth: z_depths[idx],
            formal_charge,
            solvent_exposure,
            in_ring: ring_atom_flags[idx],
            is_aromatic: aromatic_atom_flags[idx],
            degree: deg,
        });
    }

    let mut ligand_rings = Vec::with_capacity(rings_raw.len());
    for (ring, is_arom) in &rings_raw {
        let rf = ring.len() as f64;
        let cx = ring.iter().map(|&idx| f64::from(ligand_atoms[idx].x)).sum::<f64>() / rf;
        let cy = ring.iter().map(|&idx| f64::from(ligand_atoms[idx].y)).sum::<f64>() / rf;
        let radius = ring
            .iter()
            .map(|&idx| (f64::from(ligand_atoms[idx].x) - cx).hypot(f64::from(ligand_atoms[idx].y) - cy))
            .sum::<f64>()
            / rf;
        ligand_rings.push(DiagramLigandRing {
            atom_indices: ring.clone(),
            cx: ((cx * 1000.0).round() / 1000.0) as f32,
            cy: ((cy * 1000.0).round() / 1000.0) as f32,
            radius: ((radius * 1000.0).round() / 1000.0) as f32,
            is_aromatic: *is_arom,
        });
    }

    // 4. Ligand 2D bounding box
    let mut min_lx = f64::INFINITY;
    let mut min_ly = f64::INFINITY;
    let mut max_lx = f64::NEG_INFINITY;
    let mut max_ly = f64::NEG_INFINITY;
    for a in &ligand_atoms {
        min_lx = min_lx.min(f64::from(a.x));
        min_ly = min_ly.min(f64::from(a.y));
        max_lx = max_lx.max(f64::from(a.x));
        max_ly = max_ly.max(f64::from(a.y));
    }
    let lig_bounds = [min_lx as f32, min_ly as f32, max_lx as f32, max_ly as f32];
    let lcx = (min_lx + max_lx) * 0.5;
    let lcy = (min_ly + max_ly) * 0.5;
    let hx = ((max_lx - min_lx) * 0.5).max(1.8);
    let hy = ((max_ly - min_ly) * 0.5).max(1.6);

    // 5. Group protein residues in primary model & detect rich 3D interactions
    let mut res_atoms_map: BTreeMap<(String, i32, char), Vec<&ParsedAtom>> = BTreeMap::new();
    for p in &complex.protein_atoms {
        if p.id.model != primary_model {
            continue;
        }
        res_atoms_map
            .entry((p.id.chain.clone(), p.id.res_seq, p.id.ins_code))
            .or_default()
            .push(p);
    }

    let world_pt = |p: [f64; 3]| -> [f32; 3] {
        [
            (p[0] + complex.centroid[0]) as f32,
            (p[1] + complex.centroid[1]) as f32,
            (p[2] + complex.centroid[2]) as f32,
        ]
    };

    let mut all_contacts: Vec<CandidateContact> = Vec::new();

    // Metal contacts
    for m in &metals {
        let mxyz = [f64::from(m.x), f64::from(m.y), f64::from(m.z)];
        let rkey = format!("{}:{}", m.id.chain, m.id.res_seq);
        for (lidx, la) in active_lig_atoms.iter().enumerate() {
            if !matches!(la.elem.as_str(), "N" | "O" | "S" | "P") {
                continue;
            }
            let d = dist3(mxyz, lig_xyz[lidx]);
            if (0.5..=2.85).contains(&d) {
                all_contacts.push(CandidateContact {
                    kind: DiagramInteractionKind::MetalCoordination,
                    res_key: rkey.clone(),
                    chain: m.id.chain.clone(),
                    res_seq: m.id.res_seq,
                    ins_code: String::new(),
                    res_name: m.id.res_name.clone(),
                    protein_atom: m.id.atom_name.clone(),
                    protein_elem: m.elem.clone(),
                    ligand_atom: la.id.atom_name.clone(),
                    ligand_atom_idx: Some(lidx),
                    ligand_ring_idx: None,
                    target_x: ligand_atoms[lidx].x,
                    target_y: ligand_atoms[lidx].y,
                    donor_is_ligand: None,
                    distance: d,
                    dg: estimate_contact_dg(DiagramInteractionKind::MetalCoordination, d),
                    is_backbone: false,
                    protein_coords_3d: Some(world_pt(mxyz)),
                    ligand_coords_3d: Some(world_pt(lig_xyz[lidx])),
                });
            }
        }
    }

    for ((chain, res_seq, ins_code), p_atoms) in &res_atoms_map {
        let res_name = p_atoms
            .first()
            .map(|a| a.id.res_name.clone())
            .unwrap_or_default();
        let res_key = if *ins_code == ' ' {
            format!("{chain}:{res_seq}")
        } else {
            format!("{chain}:{res_seq}{ins_code}")
        };
        let ins_str = if *ins_code == ' ' {
            String::new()
        } else {
            ins_code.to_string()
        };

        let mut best_hydro: Option<CandidateContact> = None;

        for &pa in p_atoms {
            let pxyz = [f64::from(pa.x), f64::from(pa.y), f64::from(pa.z)];
            let charge = infer_protein_atom_charge(&res_name, &pa.id.atom_name);

            for (lidx, la) in active_lig_atoms.iter().enumerate() {
                let d = dist3(pxyz, lig_xyz[lidx]);
                if d > 4.2 {
                    continue;
                }

                let is_salt = (charge < 0
                    && la.elem == "N"
                    && !aromatic_atom_flags[lidx]
                    && !is_amide_n[lidx]
                    && degree[lidx] <= 3)
                    || (charge > 0 && ligand_atoms[lidx].formal_charge < 0);

                if is_salt && (2.0..=3.95).contains(&d) {
                    all_contacts.push(CandidateContact {
                        kind: DiagramInteractionKind::SaltBridge,
                        res_key: res_key.clone(),
                        chain: chain.clone(),
                        res_seq: *res_seq,
                        ins_code: ins_str.clone(),
                        res_name: res_name.clone(),
                        protein_atom: pa.id.atom_name.clone(),
                        protein_elem: pa.elem.clone(),
                        ligand_atom: la.id.atom_name.clone(),
                        ligand_atom_idx: Some(lidx),
                        ligand_ring_idx: None,
                        target_x: ligand_atoms[lidx].x,
                        target_y: ligand_atoms[lidx].y,
                        donor_is_ligand: None,
                        distance: d,
                        dg: estimate_contact_dg(DiagramInteractionKind::SaltBridge, d),
                        is_backbone: false,
                        protein_coords_3d: Some(world_pt(pxyz)),
                        ligand_coords_3d: Some(world_pt(lig_xyz[lidx])),
                    });
                } else if (2.4..=3.5).contains(&d)
                    && matches!(pa.elem.as_str(), "N" | "O")
                    && matches!(la.elem.as_str(), "N" | "O")
                    && ligand_atoms[lidx].label != "N⁺"
                {
                    let pa_name = pa.id.atom_name.as_str();
                    let is_bb = matches!(pa_name, "N" | "O" | "OXT");
                    let prot_can_donate = !matches!(
                        pa_name,
                        "O" | "OXT" | "OD1" | "OD2" | "OE1" | "OE2"
                    ) && !(pa_name == "N" && res_name == "PRO");
                    let lig_donor =
                        is_ligand_donor_atom(&la.elem, &ligand_atoms[lidx].label);
                    if !prot_can_donate && lig_donor == Some(false) {
                        continue;
                    }
                    let donor_is_ligand = if !prot_can_donate {
                        Some(true)
                    } else if lig_donor == Some(false)
                        || charge > 0
                        || matches!(
                            pa_name,
                            "N" | "NE" | "NH1" | "NH2" | "NZ" | "NE1" | "NE2" | "ND2"
                        )
                    {
                        Some(false)
                    } else {
                        lig_donor
                    };
                    all_contacts.push(CandidateContact {
                        kind: DiagramInteractionKind::HydrogenBond,
                        res_key: res_key.clone(),
                        chain: chain.clone(),
                        res_seq: *res_seq,
                        ins_code: ins_str.clone(),
                        res_name: res_name.clone(),
                        protein_atom: pa.id.atom_name.clone(),
                        protein_elem: pa.elem.clone(),
                        ligand_atom: la.id.atom_name.clone(),
                        ligand_atom_idx: Some(lidx),
                        ligand_ring_idx: None,
                        target_x: ligand_atoms[lidx].x,
                        target_y: ligand_atoms[lidx].y,
                        donor_is_ligand,
                        distance: d,
                        dg: estimate_contact_dg(DiagramInteractionKind::HydrogenBond, d),
                        is_backbone: is_bb,
                        protein_coords_3d: Some(world_pt(pxyz)),
                        ligand_coords_3d: Some(world_pt(lig_xyz[lidx])),
                    });
                } else if matches!(la.elem.as_str(), "CL" | "BR" | "I")
                    && lig_adj[lidx].len() == 1
                    && (matches!(pa.elem.as_str(), "O")
                        || (pa.elem == "N" && pa.id.atom_name != "N")
                        || (pa.elem == "S" && matches!(res_name.as_str(), "CYS" | "MET")))
                {
                    let c_idx = lig_adj[lidx][0].0;
                    let max_d = match la.elem.as_str() {
                        "CL" => 3.65,
                        "BR" => 3.80,
                        _ => 4.00,
                    };
                    if active_lig_atoms[c_idx].elem == "C" && (2.75..=max_d).contains(&d) {
                        let x_to_c = [
                            lig_xyz[c_idx][0] - lig_xyz[lidx][0],
                            lig_xyz[c_idx][1] - lig_xyz[lidx][1],
                            lig_xyz[c_idx][2] - lig_xyz[lidx][2],
                        ];
                        let x_to_a = [
                            pxyz[0] - lig_xyz[lidx][0],
                            pxyz[1] - lig_xyz[lidx][1],
                            pxyz[2] - lig_xyz[lidx][2],
                        ];
                        if crate::vec3_dot_unit(x_to_c, x_to_a)
                            .is_some_and(|cos_a| cos_a <= -0.7660444)
                        {
                            all_contacts.push(CandidateContact {
                                kind: DiagramInteractionKind::HalogenBond,
                                res_key: res_key.clone(),
                                chain: chain.clone(),
                                res_seq: *res_seq,
                                ins_code: ins_str.clone(),
                                res_name: res_name.clone(),
                                protein_atom: pa.id.atom_name.clone(),
                                protein_elem: pa.elem.clone(),
                                ligand_atom: la.id.atom_name.clone(),
                                ligand_atom_idx: Some(lidx),
                                ligand_ring_idx: None,
                                target_x: ligand_atoms[lidx].x,
                                target_y: ligand_atoms[lidx].y,
                                donor_is_ligand: None,
                                distance: d,
                                dg: estimate_contact_dg(DiagramInteractionKind::HalogenBond, d),
                                is_backbone: matches!(pa.id.atom_name.as_str(), "O" | "OXT"),
                                protein_coords_3d: Some(world_pt(pxyz)),
                                ligand_coords_3d: Some(world_pt(lig_xyz[lidx])),
                            });
                        }
                    }
                } else if (3.2..=4.1).contains(&d) && pa.elem == "C" && la.elem == "C" {
                    let cand = CandidateContact {
                        kind: DiagramInteractionKind::Hydrophobic,
                        res_key: res_key.clone(),
                        chain: chain.clone(),
                        res_seq: *res_seq,
                        ins_code: ins_str.clone(),
                        res_name: res_name.clone(),
                        protein_atom: pa.id.atom_name.clone(),
                        protein_elem: pa.elem.clone(),
                        ligand_atom: la.id.atom_name.clone(),
                        ligand_atom_idx: Some(lidx),
                        ligand_ring_idx: None,
                        target_x: ligand_atoms[lidx].x,
                        target_y: ligand_atoms[lidx].y,
                        donor_is_ligand: None,
                        distance: d,
                        dg: estimate_contact_dg(DiagramInteractionKind::Hydrophobic, d),
                        is_backbone: false,
                        protein_coords_3d: Some(world_pt(pxyz)),
                        ligand_coords_3d: Some(world_pt(lig_xyz[lidx])),
                    };
                    if best_hydro.as_ref().is_none_or(|b| cand.distance < b.distance) {
                        best_hydro = Some(cand);
                    }
                }
            }

            // Cation-Pi (protein cationic N/CZ to ligand aromatic ring centroid in 3D <= 5.0 A)
            if (res_name == "ARG" && matches!(pa.id.atom_name.as_str(), "CZ" | "NH1" | "NH2"))
                || (res_name == "LYS" && pa.id.atom_name == "NZ")
            {
                for (r_idx, (ring_atoms, is_arom)) in rings_raw.iter().enumerate() {
                    if !*is_arom || ring_atoms.is_empty() {
                        continue;
                    }
                    let rf = ring_atoms.len() as f64;
                    let r3 = [
                        ring_atoms.iter().map(|&i| lig_xyz[i][0]).sum::<f64>() / rf,
                        ring_atoms.iter().map(|&i| lig_xyz[i][1]).sum::<f64>() / rf,
                        ring_atoms.iter().map(|&i| lig_xyz[i][2]).sum::<f64>() / rf,
                    ];
                    let d = dist3(pxyz, r3);
                    if (2.5..=5.0).contains(&d) {
                        all_contacts.push(CandidateContact {
                            kind: DiagramInteractionKind::CationPi,
                            res_key: res_key.clone(),
                            chain: chain.clone(),
                            res_seq: *res_seq,
                            ins_code: ins_str.clone(),
                            res_name: res_name.clone(),
                            protein_atom: if res_name == "ARG" {
                                "NH2".to_string()
                            } else {
                                pa.id.atom_name.clone()
                            },
                            protein_elem: "N".to_string(),
                            ligand_atom: format!("Ring{}", r_idx + 1),
                            ligand_atom_idx: None,
                            ligand_ring_idx: Some(r_idx),
                            target_x: ligand_rings[r_idx].cx,
                            target_y: ligand_rings[r_idx].cy,
                            donor_is_ligand: None,
                            distance: d,
                            dg: estimate_contact_dg(DiagramInteractionKind::CationPi, d),
                            is_backbone: false,
                            protein_coords_3d: Some(world_pt(pxyz)),
                            ligand_coords_3d: Some(world_pt(r3)),
                        });
                    }
                }
            }
        }

        // Pi-Pi stacking (protein aromatic ring plane to ligand aromatic ring plane: parallel or T-shaped)
        for (anchor_atom, p_ring3, p_unit) in residue_sidechain_ring_planes(p_atoms) {
            for (r_idx, (ring_atoms, is_arom)) in rings_raw.iter().enumerate() {
                if !*is_arom || ring_atoms.is_empty() {
                    continue;
                }
                let lig_pts: Vec<[f64; 3]> = ring_atoms.iter().map(|&i| lig_xyz[i]).collect();
                let Some((r3, l_unit, _)) = crate::newell_ring_plane(&lig_pts) else {
                    continue;
                };
                let dvec = [r3[0] - p_ring3[0], r3[1] - p_ring3[1], r3[2] - p_ring3[2]];
                let d = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
                if !(3.0..=5.5).contains(&d) {
                    continue;
                }
                let cos_gamma = (p_unit[0] * l_unit[0]
                    + p_unit[1] * l_unit[1]
                    + p_unit[2] * l_unit[2])
                    .abs()
                    .clamp(0.0, 1.0);
                let gamma_deg = cos_gamma.acos().to_degrees();
                let proj = dvec[0] * p_unit[0] + dvec[1] * p_unit[1] + dvec[2] * p_unit[2];
                let lat_offset = (d * d - proj * proj).max(0.0).sqrt();
                let is_parallel = d <= 4.8 && gamma_deg <= 30.0 && lat_offset <= 2.2;
                let is_t_shaped = d >= 3.4 && gamma_deg >= 55.0;
                if is_parallel || is_t_shaped {
                    all_contacts.push(CandidateContact {
                        kind: DiagramInteractionKind::PiPi,
                        res_key: res_key.clone(),
                        chain: chain.clone(),
                        res_seq: *res_seq,
                        ins_code: ins_str.clone(),
                        res_name: res_name.clone(),
                        protein_atom: anchor_atom.to_string(),
                        protein_elem: "C".to_string(),
                        ligand_atom: format!("Ring{}", r_idx + 1),
                        ligand_atom_idx: None,
                        ligand_ring_idx: Some(r_idx),
                        target_x: ligand_rings[r_idx].cx,
                        target_y: ligand_rings[r_idx].cy,
                        donor_is_ligand: None,
                        distance: d,
                        dg: estimate_contact_dg(DiagramInteractionKind::PiPi, d),
                        is_backbone: false,
                        protein_coords_3d: Some(world_pt(p_ring3)),
                        ligand_coords_3d: Some(world_pt(r3)),
                    });
                }
            }
        }

        if let Some(hc) = best_hydro {
            all_contacts.push(hc);
        }
    }

    // Group & deduplicate contacts per residue: keep strongest interaction per (residue, kind, ring/atom)
    // prioritizing polar/ionic/metal/pi contacts before adding hydrophobic up to MAX_DIAGRAM_RESIDUES.
    all_contacts.sort_by(|a, b| {
        interaction_priority_rank(a.kind)
            .cmp(&interaction_priority_rank(b.kind))
            .then_with(|| a.distance.total_cmp(&b.distance))
            .then_with(|| a.chain.cmp(&b.chain))
            .then_with(|| a.res_seq.cmp(&b.res_seq))
            .then_with(|| a.protein_atom.cmp(&b.protein_atom))
    });

    let mut per_res: BTreeMap<String, Vec<CandidateContact>> = BTreeMap::new();
    for c in all_contacts {
        let entry = per_res.entry(c.res_key.clone()).or_default();
        let dup_kind = entry.iter().any(|x| x.kind == c.kind);
        if !dup_kind && entry.len() < 2 {
            entry.push(c);
        }
    }

    // Rank residues: strongest interaction priority (metal/salt/H-bond/pi first, then hydrophobic)
    let mut ranked_res: Vec<(String, Vec<CandidateContact>)> = per_res.into_iter().collect();
    ranked_res.sort_by(|a, b| {
        let a_polar = a
            .1
            .iter()
            .any(|c| c.kind != DiagramInteractionKind::Hydrophobic);
        let b_polar = b
            .1
            .iter()
            .any(|c| c.kind != DiagramInteractionKind::Hydrophobic);
        b_polar
            .cmp(&a_polar)
            .then_with(|| {
                interaction_priority_rank(a.1[0].kind)
                    .cmp(&interaction_priority_rank(b.1[0].kind))
            })
            .then_with(|| a.1[0].distance.total_cmp(&b.1[0].distance))
            .then_with(|| a.0.cmp(&b.0))
    });
    let total_contacting_res = ranked_res.len();
    ranked_res.truncate(MAX_DIAGRAM_RESIDUES);
    let hidden_partner_count = total_contacting_res.saturating_sub(ranked_res.len()) as u32;

    // 6. Collision-free radial residue layout around unfolded 2D ligand lattice + real R-group templates
    struct PlacedRes {
        key: String,
        chain: String,
        res_seq: i32,
        ins_code: String,
        res_name: String,
        res_class: DiagramResidueClass,
        contacts: Vec<CandidateContact>,
        angle: f64,
        ca_x: f64,
        ca_y: f64,
        tip_x: f64,
        tip_y: f64,
        sidechain_atoms: Vec<DiagramSidechainAtom>,
        sidechain_bonds: Vec<DiagramSidechainBond>,
        sidechain_rings: Vec<DiagramLigandRing>,
    }

    let max_sc_reach = ranked_res
        .iter()
        .map(|(_, c)| sidechain_template_reach(&c[0].res_name))
        .fold(2.1_f64, f64::max);

    let mut placed: Vec<PlacedRes> = ranked_res
        .into_iter()
        .map(|(key, contacts)| {
            let p0 = &contacts[0];
            let res_class = if p0.kind == DiagramInteractionKind::MetalCoordination {
                DiagramResidueClass::Metal
            } else {
                classify_residue(&p0.res_name)
            };
            // Seed angle directly from unfolded 2D ligand target's outward clearance vector.
            let tx = f64::from(p0.target_x);
            let ty = f64::from(p0.target_y);
            let mut ox = tx - lcx;
            let mut oy = ty - lcy;
            let o_len = ox.hypot(oy);
            if o_len > 0.35 {
                ox /= o_len;
                oy /= o_len;
            } else {
                ox = 0.0;
                oy = if ty >= lcy { 1.0 } else { -1.0 };
            }
            // Local repulsive push away from nearby unfolded ligand atoms within 4.2 A.
            let mut lx_push = 0.0_f64;
            let mut ly_push = 0.0_f64;
            for la in &ligand_atoms {
                let dx = tx - f64::from(la.x);
                let dy = ty - f64::from(la.y);
                let d2 = dx * dx + dy * dy;
                if d2 > 0.01 && d2 <= 17.64 {
                    let w = 1.0 / d2;
                    lx_push += dx * w;
                    ly_push += dy * w;
                }
            }
            let lp_len = lx_push.hypot(ly_push);
            let vx = if lp_len > 1e-4 {
                ox * 0.62 + (lx_push / lp_len) * 0.38
            } else {
                ox
            };
            let vy = if lp_len > 1e-4 {
                oy * 0.62 + (ly_push / lp_len) * 0.38
            } else {
                oy
            };
            let chain_bias = if p0.chain == "B" { 0.14 } else if p0.chain == "A" { -0.14 } else { 0.0 };
            let angle = wrap_pi(vy.atan2(vx) + chain_bias);
            PlacedRes {
                key,
                chain: p0.chain.clone(),
                res_seq: p0.res_seq,
                ins_code: p0.ins_code.clone(),
                res_name: p0.res_name.clone(),
                res_class,
                contacts,
                angle,
                ca_x: 0.0,
                ca_y: 0.0,
                tip_x: 0.0,
                tip_y: 0.0,
                sidechain_atoms: Vec::new(),
                sidechain_bonds: Vec::new(),
                sidechain_rings: Vec::new(),
            }
        })
        .collect();

    let link_metas: Vec<ResidueLinkMeta> = placed
        .iter()
        .map(|p| {
            let ic = if p.ins_code.is_empty() {
                ' '
            } else {
                p.ins_code.chars().next().unwrap_or(' ')
            };
            ResidueLinkMeta {
                key: p.key.clone(),
                chain: p.chain.clone(),
                res_seq: p.res_seq,
                ins_code: ic,
                res_name: p.res_name.clone(),
            }
        })
        .collect();
    let residue_links = detect_residue_links(&complex.summary.id, &link_metas, &res_atoms_map);

    // 6b. Detect crystallographic bridging waters (HOH connecting ligand N/O to pocket N/O)
    struct RawWaterBridge {
        key: String,
        chain: String,
        res_seq: i32,
        coords_3d: [f32; 3],
        lig_contacts: Vec<DiagramWaterLigandLink>,
        prot_contacts: Vec<DiagramWaterProteinLink>,
        seed_angle: f64,
        angle: f64,
        x: f64,
        y: f64,
        dual_sym: bool,
        total_links: usize,
        min_dist_sum: f64,
    }
    let mut raw_water_bridges: Vec<RawWaterBridge> = Vec::new();
    for w in &bundle.aux.waters {
        if w.model != primary_model {
            continue;
        }
        let wxyz = [w.x, w.y, w.z];
        let mut lig_hits: Vec<(f64, DiagramWaterLigandLink)> = Vec::new();
        for (lidx, la) in active_lig_atoms.iter().enumerate() {
            if !matches!(la.elem.as_str(), "N" | "O") {
                continue;
            }
            let d = dist3(wxyz, lig_xyz[lidx]);
            if (2.3..=3.35).contains(&d) {
                lig_hits.push((
                    d,
                    DiagramWaterLigandLink {
                        ligand_atom: la.id.atom_name.clone(),
                        ligand_atom_index: lidx,
                        target_x: ligand_atoms[lidx].x,
                        target_y: ligand_atoms[lidx].y,
                        distance_angstrom: ((d * 100.0).round() / 100.0) as f32,
                    },
                ));
            }
        }
        if lig_hits.is_empty() {
            continue;
        }
        lig_hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.ligand_atom_index.cmp(&b.1.ligand_atom_index)));
        lig_hits.truncate(2);

        let mut prot_hits: Vec<(f64, DiagramWaterProteinLink)> = Vec::new();
        for ((pchain, pres_seq, pins_code), p_atoms) in &res_atoms_map {
            let mut best_p: Option<(f64, String, String)> = None;
            for &pa in p_atoms {
                if !matches!(pa.elem.as_str(), "N" | "O") {
                    continue;
                }
                let d = dist3(wxyz, [f64::from(pa.x), f64::from(pa.y), f64::from(pa.z)]);
                if (2.3..=3.35).contains(&d)
                    && best_p.as_ref().is_none_or(|(bd, _, _)| d < *bd)
                {
                    best_p = Some((d, pa.id.res_name.clone(), pa.id.atom_name.clone()));
                }
            }
            if let Some((d, rn, an)) = best_p {
                let rkey = if *pins_code == ' ' {
                    format!("{pchain}:{pres_seq}")
                } else {
                    format!("{pchain}:{pres_seq}{pins_code}")
                };
                prot_hits.push((
                    d,
                    DiagramWaterProteinLink {
                        residue_key: rkey,
                        chain: pchain.clone(),
                        res_seq: *pres_seq,
                        res_name: rn,
                        protein_atom: an,
                        distance_angstrom: ((d * 100.0).round() / 100.0) as f32,
                    },
                ));
            }
        }
        if prot_hits.is_empty() {
            continue;
        }
        prot_hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.residue_key.cmp(&b.1.residue_key)));
        prot_hits.truncate(3);

        let tx_avg = lig_hits.iter().map(|h| f64::from(h.1.target_x)).sum::<f64>()
            / (lig_hits.len() as f64);
        let ty_avg = lig_hits.iter().map(|h| f64::from(h.1.target_y)).sum::<f64>()
            / (lig_hits.len() as f64);
        let mut ox = tx_avg - lcx;
        let mut oy = ty_avg - lcy;
        let olen = ox.hypot(oy);
        if olen > 0.35 {
            ox /= olen;
            oy /= olen;
        } else {
            ox = 0.0;
            oy = -1.0;
        }
        let mut lx_push = 0.0_f64;
        let mut ly_push = 0.0_f64;
        for la in &ligand_atoms {
            let dx = tx_avg - f64::from(la.x);
            let dy = ty_avg - f64::from(la.y);
            let d2 = dx * dx + dy * dy;
            if d2 > 0.01 && d2 <= 17.64 {
                let wt = 1.0 / d2;
                lx_push += dx * wt;
                ly_push += dy * wt;
            }
        }
        let lplen = lx_push.hypot(ly_push);
        let vx = if lplen > 1e-4 {
            ox * 0.62 + (lx_push / lplen) * 0.38
        } else {
            ox
        };
        let vy = if lplen > 1e-4 {
            oy * 0.62 + (ly_push / lplen) * 0.38
        } else {
            oy
        };
        let seed_angle = wrap_pi(vy.atan2(vx));
        let dual_sym = lig_hits.len() >= 2 && prot_hits.len() >= 2;
        let total_links = lig_hits.len() + prot_hits.len();
        let min_dist_sum = lig_hits[0].0 + prot_hits[0].0;
        let wkey = if w.ins_code == ' ' {
            format!("{}:{}", w.chain, w.res_seq)
        } else {
            format!("{}:{}{}", w.chain, w.res_seq, w.ins_code)
        };
        raw_water_bridges.push(RawWaterBridge {
            key: wkey,
            chain: w.chain.clone(),
            res_seq: w.res_seq,
            coords_3d: world_pt(wxyz),
            lig_contacts: lig_hits.into_iter().map(|(_, l)| l).collect(),
            prot_contacts: prot_hits.into_iter().map(|(_, p)| p).collect(),
            seed_angle,
            angle: seed_angle,
            x: 0.0,
            y: 0.0,
            dual_sym,
            total_links,
            min_dist_sum,
        });
    }
    raw_water_bridges.sort_by(|a, b| {
        b.dual_sym
            .cmp(&a.dual_sym)
            .then_with(|| b.total_links.cmp(&a.total_links))
            .then_with(|| a.min_dist_sum.total_cmp(&b.min_dist_sum))
            .then_with(|| a.key.cmp(&b.key))
    });
    raw_water_bridges.truncate(2);

    let mut rx = (hx + max_sc_reach + 2.25).max(8.8);
    let ry = (hy + max_sc_reach + 2.05).max(5.05);
    rx = rx.max(ry * 1.62);

    if !placed.is_empty() {
        placed.sort_by(|a, b| a.angle.total_cmp(&b.angle).then_with(|| a.key.cmp(&b.key)));
        let m = placed.len();
        if m > 1 {
            let min_sep = ((2.0 * PI) / (m.max(8) as f64)) * 0.88;
            for pass in 0..45 {
                if pass < 18 {
                    for rl in &residue_links {
                        if let (Some(ia), Some(ib)) = (
                            placed.iter().position(|p| p.key == rl.from_residue_key),
                            placed.iter().position(|p| p.key == rl.to_residue_key),
                        ) {
                            let delta = wrap_pi(placed[ib].angle - placed[ia].angle);
                            let pull = if rl.is_backbone { 0.04 } else { 0.075 };
                            placed[ia].angle = wrap_pi(placed[ia].angle + delta * pull);
                            placed[ib].angle = wrap_pi(placed[ib].angle - delta * pull);
                        }
                    }
                    for i in 0..m {
                        for j in (i + 1)..m {
                            if placed[i].res_class != DiagramResidueClass::Metal
                                && placed[j].res_class != DiagramResidueClass::Metal
                                && placed[i].chain == placed[j].chain
                                && (placed[i].res_seq - placed[j].res_seq).abs() <= 4
                            {
                                let delta = wrap_pi(placed[j].angle - placed[i].angle);
                                if delta.abs() <= 1.25 {
                                    placed[i].angle = wrap_pi(placed[i].angle + delta * 0.03);
                                    placed[j].angle = wrap_pi(placed[j].angle - delta * 0.03);
                                }
                            }
                        }
                    }
                    placed.sort_by(|a, b| a.angle.total_cmp(&b.angle).then_with(|| a.key.cmp(&b.key)));
                }

                for i in 0..m {
                    let j = (i + 1) % m;
                    let mut diff = placed[j].angle - placed[i].angle;
                    if j == 0 {
                        diff += 2.0 * PI;
                    }
                    if diff < min_sep {
                        let push = (min_sep - diff) * 0.45;
                        placed[i].angle -= push;
                        placed[j].angle += push;
                    }
                }
                for item in &mut placed {
                    item.angle = wrap_pi(item.angle);
                }
                placed.sort_by(|a, b| a.angle.total_cmp(&b.angle).then_with(|| a.key.cmp(&b.key)));
            }

            // Reorder adjacent same-chain non-metal perimeter clusters monotonically (minimum total angular shift)
            // so ribbons never backtrack or hairpin within contiguous slot groups.
            if m >= 2 {
                let mut max_gap = -1.0_f64;
                let mut start_pos = 0usize;
                for i in 0..m {
                    let j = (i + 1) % m;
                    let mut g = placed[j].angle - placed[i].angle;
                    if j == 0 {
                        g += 2.0 * PI;
                    }
                    if g > max_gap {
                        max_gap = g;
                        start_pos = j;
                    }
                }
                let circ_order: Vec<usize> = (0..m).map(|k| (start_pos + k) % m).collect();
                let mut run_start = 0usize;
                while run_start < m {
                    let i0 = circ_order[run_start];
                    if placed[i0].res_class == DiagramResidueClass::Metal {
                        run_start += 1;
                        continue;
                    }
                    let mut run_end = run_start + 1;
                    while run_end < m {
                        let prev_idx = circ_order[run_end - 1];
                        let cur_idx = circ_order[run_end];
                        let ang_gap = wrap_pi(placed[cur_idx].angle - placed[prev_idx].angle).abs();
                        if placed[cur_idx].res_class != DiagramResidueClass::Metal
                            && placed[cur_idx].chain == placed[i0].chain
                            && (placed[cur_idx].res_seq - placed[prev_idx].res_seq).abs() <= 8
                            && ang_gap <= 1.35
                        {
                            run_end += 1;
                        } else {
                            break;
                        }
                    }
                    if run_end - run_start >= 2 {
                        // Sub-split into runs whose sorted res_seq steps are all <= 4
                        let run_indices: Vec<usize> = circ_order[run_start..run_end].to_vec();
                        let slot_angles: Vec<f64> =
                            run_indices.iter().map(|&idx| placed[idx].angle).collect();
                        let mut by_seq = run_indices.clone();
                        by_seq.sort_by(|&a, &b| {
                            placed[a]
                                .res_seq
                                .cmp(&placed[b].res_seq)
                                .then_with(|| placed[a].ins_code.cmp(&placed[b].ins_code))
                        });
                        let contiguous_seq = by_seq.windows(2).all(|w| {
                            (placed[w[1]].res_seq - placed[w[0]].res_seq).abs() <= 4
                        });
                        if contiguous_seq {
                            let mut cost_ccw = 0.0_f64;
                            let mut cost_cw = 0.0_f64;
                            let klen = by_seq.len();
                            for (pos, &idx) in by_seq.iter().enumerate() {
                                cost_ccw += wrap_pi(slot_angles[pos] - placed[idx].angle).abs();
                                cost_cw +=
                                    wrap_pi(slot_angles[klen - 1 - pos] - placed[idx].angle).abs();
                            }
                            if cost_ccw <= cost_cw {
                                for (pos, &idx) in by_seq.iter().enumerate() {
                                    placed[idx].angle = slot_angles[pos];
                                }
                            } else {
                                for (pos, &idx) in by_seq.iter().enumerate() {
                                    placed[idx].angle = slot_angles[klen - 1 - pos];
                                }
                            }
                        }
                    }
                    run_start = run_end;
                }
                placed.sort_by(|a, b| a.angle.total_cmp(&b.angle).then_with(|| a.key.cmp(&b.key)));
            }
        }

        // Repel bridging waters away from settled residue angles cleanly around the perimeter.
        if !raw_water_bridges.is_empty() {
            let total_slots = (placed.len() + raw_water_bridges.len()).max(8);
            let w_sep = ((2.0 * PI) / (total_slots as f64)) * 0.42;
            for w_idx in 0..raw_water_bridges.len() {
                let mut sum_sin = 0.0_f64;
                let mut sum_cos = 0.0_f64;
                let mut prot_hits_in_pocket = 0usize;
                for pc in &raw_water_bridges[w_idx].prot_contacts {
                    if let Some(p_res) = placed.iter().find(|p| p.key == pc.residue_key) {
                        sum_sin += p_res.angle.sin();
                        sum_cos += p_res.angle.cos();
                        prot_hits_in_pocket += 1;
                    }
                }
                let base_ang = if prot_hits_in_pocket > 0 && sum_sin.hypot(sum_cos) > 1e-4 {
                    let prot_ang = sum_sin.atan2(sum_cos);
                    let lig_ang = raw_water_bridges[w_idx].seed_angle;
                    wrap_pi(lig_ang + wrap_pi(prot_ang - lig_ang) * 0.65)
                } else {
                    raw_water_bridges[w_idx].seed_angle
                };

                let mut best_ang = base_ang;
                let mut best_clear = -1.0_f64;
                for k in 0..13 {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    let step = ((k + 1) / 2) as f64 * 0.14;
                    let cand = wrap_pi(base_ang + sign * step);
                    let mut min_d = PI;
                    for p in &placed {
                        min_d = min_d.min(wrap_pi(cand - p.angle).abs());
                    }
                    for prev_w in &raw_water_bridges[..w_idx] {
                        min_d = min_d.min(wrap_pi(cand - prev_w.angle).abs());
                    }
                    if min_d >= w_sep {
                        best_ang = cand;
                        break;
                    }
                    if min_d > best_clear {
                        best_clear = min_d;
                        best_ang = cand;
                    }
                }
                raw_water_bridges[w_idx].angle = best_ang;
                raw_water_bridges[w_idx].x = lcx + rx * 0.72 * best_ang.cos();
                raw_water_bridges[w_idx].y = lcy + ry * 0.72 * best_ang.sin();
            }
        }

        for p in &mut placed {
            p.ca_x = lcx + rx * p.angle.cos();
            p.ca_y = lcy + ry * p.angle.sin();
            let sc = build_residue_sidechain_lattice(
                &p.res_name,
                p.res_class,
                &p.contacts,
                p.ca_x,
                p.ca_y,
            );
            p.sidechain_atoms = sc.atoms;
            p.sidechain_bonds = sc.bonds;
            p.sidechain_rings = sc.rings;
            p.tip_x = sc.tip_x;
            p.tip_y = sc.tip_y;
        }
    }

    let water_bridges: Vec<DiagramWaterBridge> = raw_water_bridges
        .into_iter()
        .map(|wb| DiagramWaterBridge {
            key: wb.key,
            chain: wb.chain,
            res_seq: wb.res_seq,
            x: ((wb.x * 1000.0).round() / 1000.0) as f32,
            y: ((wb.y * 1000.0).round() / 1000.0) as f32,
            angle_rad: ((wb.angle * 1000.0).round() / 1000.0) as f32,
            ligand_contacts: wb.lig_contacts,
            protein_contacts: wb.prot_contacts,
            coords_3d: Some(wb.coords_3d),
        })
        .collect();

    // 7. Contiguous Chain Sequence Ribbons & Sequence Gap Chips (excluding standalone metal ions)
    let mut by_chain: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, p) in placed.iter().enumerate() {
        if p.res_class == DiagramResidueClass::Metal {
            continue;
        }
        by_chain.entry(p.chain.clone()).or_default().push(idx);
    }

    let pad_min_lx = min_lx - 0.85;
    let pad_min_ly = min_ly - 0.85;
    let pad_max_lx = max_lx + 0.85;
    let pad_max_ly = max_ly + 0.85;

    let mut ribbon_segments = Vec::new();
    let mut sequence_gaps = Vec::new();
    for (chain_idx, (chain_id, mut indices)) in by_chain.into_iter().enumerate() {
        indices.sort_by(|&a, &b| {
            placed[a]
                .res_seq
                .cmp(&placed[b].res_seq)
                .then_with(|| placed[a].ins_code.cmp(&placed[b].ins_code))
        });
        if indices.is_empty() {
            continue;
        }
        let mut current_seg: Vec<usize> = vec![indices[0]];
        let mut prev_seg_d_ang: Option<f64> = None;
        for &next_i in indices.iter().skip(1) {
            let prev_i = *current_seg.last().expect("seg non-empty");
            let seq_jump = (placed[next_i].res_seq - placed[prev_i].res_seq).abs();
            let d_ang = wrap_pi(placed[next_i].angle - placed[prev_i].angle);
            let same_direction = prev_seg_d_ang
                .map(|prev_d| prev_d * d_ang > 0.0)
                .unwrap_or(true);
            let has_intervening_res = (0..placed.len()).any(|other_i| {
                if other_i == prev_i || other_i == next_i {
                    return false;
                }
                let u = wrap_pi(placed[other_i].angle - placed[prev_i].angle);
                if d_ang > 0.0 {
                    u > 1e-4 && u < d_ang - 1e-4
                } else {
                    u < -1e-4 && u > d_ang + 1e-4
                }
            });
            let crosses_ligand = segment_intersects_rect(
                placed[prev_i].ca_x,
                placed[prev_i].ca_y,
                placed[next_i].ca_x,
                placed[next_i].ca_y,
                [pad_min_lx, pad_min_ly, pad_max_lx, pad_max_ly],
            );
            if seq_jump <= 4
                && d_ang.abs() >= 0.05
                && d_ang.abs() <= 1.35
                && same_direction
                && !has_intervening_res
                && !crosses_ligand
            {
                current_seg.push(next_i);
                prev_seg_d_ang = Some(d_ang);
            } else {
                let first_s = placed[current_seg[0]].res_seq;
                let last_s = placed[prev_i].res_seq;
                ribbon_segments.push(DiagramRibbonSegment {
                    chain: chain_id.clone(),
                    chain_index: chain_idx,
                    residue_keys: current_seg.iter().map(|&i| placed[i].key.clone()).collect(),
                    start_res_seq: first_s,
                    end_res_seq: last_s,
                });
                let a_ang = placed[prev_i].angle;
                let delta = d_ang;
                if seq_jump > 1 && delta.abs() <= 1.45 && !has_intervening_res && !crosses_ligand {
                    let mid_ang = a_ang + delta * 0.5;
                    let gx = lcx + rx * 1.14 * mid_ang.cos();
                    let gy = lcy + ry * 1.14 * mid_ang.sin();
                    sequence_gaps.push(DiagramSequenceGap {
                        chain: chain_id.clone(),
                        from_res_seq: last_s,
                        to_res_seq: placed[next_i].res_seq,
                        skipped_count: (seq_jump - 1).max(0),
                        x: ((gx * 100.0).round() / 100.0) as f32,
                        y: ((gy * 100.0).round() / 100.0) as f32,
                        label: format!("{} ⋯ {}", last_s, placed[next_i].res_seq),
                    });
                }
                current_seg = vec![next_i];
                prev_seg_d_ang = None;
            }
        }
        let first_s = placed[current_seg[0]].res_seq;
        let last_s = placed[*current_seg.last().expect("seg non-empty")].res_seq;
        ribbon_segments.push(DiagramRibbonSegment {
            chain: chain_id,
            chain_index: chain_idx,
            residue_keys: current_seg.iter().map(|&i| placed[i].key.clone()).collect(),
            start_res_seq: first_s,
            end_res_seq: last_s,
        });
    }

    // 8. Final Diagram Residue Nodes, Contacts & Overall Diagram Bounds
    let mut residues = Vec::with_capacity(placed.len());
    let mut contacts = Vec::new();
    let mut min_dx = f64::from(lig_bounds[0]);
    let mut min_dy = f64::from(lig_bounds[1]);
    let mut max_dx = f64::from(lig_bounds[2]);
    let mut max_dy = f64::from(lig_bounds[3]);
    let mut total_dg = 0.0_f64;

    for p in &placed {
        min_dx = min_dx.min(p.ca_x - 1.2);
        min_dy = min_dy.min(p.ca_y - 0.9);
        max_dx = max_dx.max(p.ca_x + 1.2);
        max_dy = max_dy.max(p.ca_y + 0.9);
        for sa in &p.sidechain_atoms {
            min_dx = min_dx.min(f64::from(sa.x) - 0.45);
            min_dy = min_dy.min(f64::from(sa.y) - 0.45);
            max_dx = max_dx.max(f64::from(sa.x) + 0.45);
            max_dy = max_dy.max(f64::from(sa.y) + 0.45);
        }

        let primary = &p.contacts[0];
        let res_dg = p.contacts.iter().map(|c| f64::from(c.dg)).sum::<f64>();
        total_dg += res_dg;
        let min_dist = p
            .contacts
            .iter()
            .map(|c| c.distance)
            .fold(f64::INFINITY, f64::min);
        let tip_charge = infer_protein_atom_charge(&p.res_name, &primary.protein_atom);
        let tip_label = format_protein_tip_label(
            &p.res_name,
            &primary.protein_atom,
            &primary.protein_elem,
        );

        residues.push(DiagramResidueNode {
            key: p.key.clone(),
            chain: p.chain.clone(),
            res_seq: p.res_seq,
            ins_code: p.ins_code.clone(),
            res_name: p.res_name.clone(),
            code1: analysis::res3_to_code1(&p.res_name).to_string(),
            res_class: p.res_class,
            is_backbone_contact: p.contacts.iter().any(|c| c.is_backbone),
            ca_x: ((p.ca_x * 1000.0).round() / 1000.0) as f32,
            ca_y: ((p.ca_y * 1000.0).round() / 1000.0) as f32,
            tip_x: ((p.tip_x * 1000.0).round() / 1000.0) as f32,
            tip_y: ((p.tip_y * 1000.0).round() / 1000.0) as f32,
            tip_label,
            tip_elem: primary.protein_elem.clone(),
            tip_charge,
            angle_rad: ((p.angle * 1000.0).round() / 1000.0) as f32,
            estimated_dg_kcal: ((res_dg * 10.0).round() / 10.0) as f32,
            min_distance_angstrom: ((min_dist * 100.0).round() / 100.0) as f32,
            sidechain_atoms: p.sidechain_atoms.clone(),
            sidechain_bonds: p.sidechain_bonds.clone(),
            sidechain_rings: p.sidechain_rings.clone(),
        });

        for (cidx, c) in p.contacts.iter().enumerate() {
            let cid = format!(
                "c_{:08x}",
                fnv1a32(
                    format!(
                        "{}:{}:{}:{}:{}:{cidx}",
                        complex.summary.id, c.res_key, c.protein_atom, c.ligand_atom, cidx
                    )
                    .as_bytes()
                )
            );
            contacts.push(DiagramContactEdge {
                id: cid,
                kind: c.kind,
                residue_key: c.res_key.clone(),
                chain: c.chain.clone(),
                res_seq: c.res_seq,
                res_name: c.res_name.clone(),
                protein_atom: c.protein_atom.clone(),
                ligand_atom: c.ligand_atom.clone(),
                ligand_atom_index: c.ligand_atom_idx,
                ligand_ring_index: c.ligand_ring_idx,
                target_x: c.target_x,
                target_y: c.target_y,
                donor_is_ligand: c.donor_is_ligand,
                distance_angstrom: ((c.distance * 100.0).round() / 100.0) as f32,
                estimated_dg_kcal: c.dg,
                protein_coords_3d: c.protein_coords_3d,
                ligand_coords_3d: c.ligand_coords_3d,
            });
        }
    }

    for wb in &water_bridges {
        min_dx = min_dx.min(f64::from(wb.x) - 1.4);
        min_dy = min_dy.min(f64::from(wb.y) - 1.1);
        max_dx = max_dx.max(f64::from(wb.x) + 1.4);
        max_dy = max_dy.max(f64::from(wb.y) + 1.1);
    }

    if placed.is_empty() {
        min_dx -= 2.0;
        min_dy -= 2.0;
        max_dx += 2.0;
        max_dy += 2.0;
    }

    Ok(InteractionDiagram2dReport {
        complex_id: complex.summary.id,
        ligand_res: complex.summary.ligand_res,
        ligand_name: complex.summary.title,
        total_estimated_dg_kcal: ((total_dg * 10.0).round() / 10.0) as f32,
        ligand_bounds: lig_bounds,
        diagram_bounds: [
            min_dx as f32,
            min_dy as f32,
            max_dx as f32,
            max_dy as f32,
        ],
        ligand_atoms,
        ligand_bonds,
        ligand_rings,
        residues,
        contacts,
        ribbon_segments,
        sequence_gaps,
        residue_links,
        hidden_partner_count,
        water_bridges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn workspace_fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
    }

    #[test]
    fn generates_deterministic_2d_diagram_on_real_2hyy_4dfr_and_3htb() {
        let core = StudioCore::new(workspace_fixtures_dir());

        let rep_2hyy_a = core
            .generate_interaction_diagram_2d("2HYY", None, None)
            .expect("2HYY 2D diagram");
        let rep_2hyy_b = core
            .generate_interaction_diagram_2d("2HYY", None, None)
            .expect("2HYY 2D diagram repeat");
        assert_eq!(rep_2hyy_a, rep_2hyy_b, "2D diagram must be 100% deterministic");
        assert_eq!(rep_2hyy_a.complex_id, "2HYY");
        assert_eq!(rep_2hyy_a.ligand_res, "STI");
        assert_eq!(rep_2hyy_a.ligand_atoms.len(), 37);
        assert!(
            rep_2hyy_a.ligand_rings.iter().filter(|r| r.is_aromatic).count() >= 4,
            "STI (Imatinib) should perceive 4 aromatic rings, got {}",
            rep_2hyy_a.ligand_rings.len()
        );
        assert!(
            rep_2hyy_a
                .contacts
                .iter()
                .any(|c| c.kind == DiagramInteractionKind::HydrogenBond && c.res_seq == 318),
            "2HYY diagram must include hinge Met318 H-bond"
        );
        assert!(
            rep_2hyy_a
                .contacts
                .iter()
                .any(|c| c.kind == DiagramInteractionKind::HydrogenBond && c.res_seq == 315),
            "2HYY diagram must include gatekeeper Thr315 H-bond"
        );
        for a in &rep_2hyy_a.ligand_atoms {
            assert!(a.x.is_finite() && a.y.is_finite() && a.solvent_exposure.is_finite());
        }
        // Assert unfolded 2D lattice avoids collapsed atom clashes on real STI.
        let bond_pairs: BTreeSet<(usize, usize)> = rep_2hyy_a
            .ligand_bonds
            .iter()
            .map(|b| (b.a.min(b.b), b.a.max(b.b)))
            .collect();
        for b in &rep_2hyy_a.ligand_bonds {
            let p1 = &rep_2hyy_a.ligand_atoms[b.a];
            let p2 = &rep_2hyy_a.ligand_atoms[b.b];
            let bl = f64::from(p2.x - p1.x).hypot(f64::from(p2.y - p1.y));
            assert!(
                (1.1..=1.85).contains(&bl),
                "Unfolded lattice bond {}-{} len {:.2} out of expected range",
                p1.atom_name,
                p2.atom_name,
                bl
            );
        }
        for i in 0..rep_2hyy_a.ligand_atoms.len() {
            for j in (i + 1)..rep_2hyy_a.ligand_atoms.len() {
                if bond_pairs.contains(&(i, j)) {
                    continue;
                }
                let a = &rep_2hyy_a.ligand_atoms[i];
                let b = &rep_2hyy_a.ligand_atoms[j];
                let sep = f64::from(b.x - a.x).hypot(f64::from(b.y - a.y));
                assert!(
                    sep >= 0.70,
                    "Non-bonded atoms {} and {} collapsed at {:.2} A",
                    a.atom_name,
                    b.atom_name,
                    sep
                );
            }
        }
        // Verify real amino acid R-group skeletons on 2HYY pocket residues.
        let glu286 = rep_2hyy_a
            .residues
            .iter()
            .find(|r| r.res_name == "GLU" && r.res_seq == 286)
            .expect("2HYY Glu286 node");
        assert!(glu286.sidechain_atoms.len() >= 6);
        assert!(glu286
            .sidechain_bonds
            .iter()
            .any(|b| b.order == DiagramBondOrder::Double));
        assert!(
            rep_2hyy_a.hidden_partner_count > 0,
            "2HYY has >8 contacting residues so hidden_partner_count must be positive"
        );
        assert!(
            !rep_2hyy_a.contacts.iter().any(|c| {
                c.residue_key == "A:286"
                    && c.ligand_atom == "N21"
                    && c.kind == DiagramInteractionKind::SaltBridge
            }),
            "Neutral amide N21 must not be typed as SaltBridge"
        );
        assert!(
            rep_2hyy_a.contacts.iter().all(|c| {
                c.protein_coords_3d.is_some() && c.ligand_coords_3d.is_some()
            }),
            "All 2D contact edges must carry 3D crystal coordinates for Mol* focus"
        );

        // Verify 4DFR (E. coli DHFR + Methotrexate MTX) real pocket invariants & R-groups.
        let rep_4dfr = core
            .generate_interaction_diagram_2d("4DFR", None, None)
            .expect("4DFR 2D diagram");
        assert_eq!(rep_4dfr.complex_id, "4DFR");
        assert_eq!(rep_4dfr.ligand_res, "MTX");
        assert_eq!(rep_4dfr.ligand_atoms.len(), 33);
        assert!(
            rep_4dfr.ligand_rings.iter().filter(|r| r.is_aromatic).count() >= 3,
            "MTX should perceive >= 3 aromatic rings (pteridine bicycle + phenyl), got {}",
            rep_4dfr.ligand_rings.len()
        );
        let asp27 = rep_4dfr
            .residues
            .iter()
            .find(|r| r.res_name == "ASP" && r.res_seq == 27)
            .expect("4DFR Asp27 node");
        assert!(asp27.sidechain_atoms.len() >= 5);
        assert!(asp27
            .sidechain_bonds
            .iter()
            .any(|b| b.order == DiagramBondOrder::Double));
        let arg57 = rep_4dfr
            .residues
            .iter()
            .find(|r| r.res_name == "ARG" && r.res_seq == 57)
            .expect("4DFR Arg57 node");
        assert!(arg57.sidechain_atoms.len() >= 8);
        assert!(
            rep_4dfr.hidden_partner_count > 0,
            "4DFR has >8 contacting residues so hidden_partner_count must be positive"
        );

        // Synthetic 2-chain dimer verifying multi-chain pocket, crystallographic water bridge,
        // and inter-chain H-bond + salt bridge residue links.
        let mut dimer_lines = Vec::new();
        let mut s = 1u32;
        // Compact polar ligand spanning x in [-1.5, 1.5]
        dimer_lines.push(pdb_atom_line("HETATM", s, "C1", "LIG", 'A', 500, -0.70, 0.0, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("HETATM", s, "C2", "LIG", 'A', 500, 0.70, 0.0, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("HETATM", s, "O1", "LIG", 'A', 500, -1.45, 0.90, 0.0, "O"));
        s += 1;
        dimer_lines.push(pdb_atom_line("HETATM", s, "O3", "LIG", 'A', 500, 1.45, 0.90, 0.0, "O"));
        s += 1;
        dimer_lines.push(pdb_atom_line("HETATM", s, "N1", "LIG", 'A', 500, -1.45, -0.90, 0.0, "N"));
        s += 1;
        dimer_lines.push(pdb_atom_line("HETATM", s, "N2", "LIG", 'A', 500, 1.45, -0.90, 0.0, "N"));
        s += 1;
        // Chain A & B SER 140 bridged to ligand O1 & O3 via water HOH W:501 at (0.0, 2.70, 0.0)
        dimer_lines.push(pdb_atom_line("HETATM", s, "O", "HOH", 'B', 308, 0.0, 2.70, 0.0, "O"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "N", "ILE", 'A', 140, -1.70, 4.90, 0.0, "N"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "CA", "ILE", 'A', 140, -3.10, 5.20, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "N", "ILE", 'B', 140, 1.70, 4.90, 0.0, "N"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "CA", "ILE", 'B', 140, 3.10, 5.20, 0.0, "C"));
        s += 1;
        // Inter-chain dyad H-bond: GLU A:120 OE1 <-> GLN B:120 NE2 (2.80 A), both H-bonding ligand N1/N2
        dimer_lines.push(pdb_atom_line("ATOM", s, "CA", "GLU", 'A', 120, -2.60, -5.00, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "OE1", "GLU", 'A', 120, -1.40, -3.60, 0.0, "O"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "CA", "GLN", 'B', 120, 2.60, -5.00, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "NE2", "GLN", 'B', 120, 1.40, -3.60, 0.0, "N"));
        s += 1;
        // Inter-chain salt bridge: ASP B:130 OD1 <-> LYS A:110 NZ (3.32 A), both H-bonding ligand O1/N1
        dimer_lines.push(pdb_atom_line("ATOM", s, "CA", "LYS", 'A', 110, -5.00, 3.30, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "NZ", "LYS", 'A', 110, -3.55, 2.80, 0.0, "N"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "CA", "ASP", 'B', 130, -5.40, -0.50, 0.0, "C"));
        s += 1;
        dimer_lines.push(pdb_atom_line("ATOM", s, "OD1", "ASP", 'B', 130, -3.95, -0.50, 0.0, "O"));
        dimer_lines.push("END".to_string());

        let rep_dimer = generate_diagram_from_pdb("synth_dimer", &dimer_lines.join("\n"));
        assert!(
            rep_dimer.residues.iter().any(|r| r.chain == "A")
                && rep_dimer.residues.iter().any(|r| r.chain == "B"),
            "Synthetic dimer pocket should include both A and B chains"
        );
        let hoh = rep_dimer
            .water_bridges
            .iter()
            .find(|w| w.key == "B:308")
            .expect("Dimer must detect bridging water HOH B:308");
        assert!(
            hoh.ligand_contacts.iter().any(|l| l.ligand_atom == "O1")
                && hoh.ligand_contacts.iter().any(|l| l.ligand_atom == "O3"),
            "HOH B:308 must bridge ligand O1 and O3"
        );
        assert!(
            hoh.protein_contacts.iter().any(|p| p.residue_key == "A:140")
                && hoh.protein_contacts.iter().any(|p| p.residue_key == "B:140"),
            "HOH B:308 must bridge Ile140 (A) and Ile140 (B)"
        );
        assert!(
            rep_dimer.residue_links.iter().any(|l| {
                ((l.from_residue_key == "A:120" && l.to_residue_key == "B:120")
                    || (l.from_residue_key == "B:120" && l.to_residue_key == "A:120"))
                    && l.kind == DiagramInteractionKind::HydrogenBond
            }),
            "Dimer must detect A:120 <-> B:120 inter-chain H-bond"
        );
        assert!(
            rep_dimer.residue_links.iter().any(|l| {
                ((l.from_residue_key == "B:130" && l.to_residue_key == "A:110")
                    || (l.from_residue_key == "A:110" && l.to_residue_key == "B:130"))
                    && l.kind == DiagramInteractionKind::SaltBridge
            }),
            "Dimer must detect B:130 <-> A:110 inter-chain salt bridge"
        );

        let rep_3htb = core
            .generate_interaction_diagram_2d("3HTB", None, None)
            .expect("3HTB 2D diagram");
        assert_eq!(rep_3htb.complex_id, "3HTB");
        assert_eq!(rep_3htb.ligand_res, "JZ4");
        assert_eq!(rep_3htb.ligand_atoms.len(), 10);
        assert!(rep_3htb.ligand_rings.iter().any(|r| r.is_aromatic));
        assert!(!rep_3htb.contacts.is_empty());
        assert!(!rep_3htb.residues.is_empty());
        let phe = rep_3htb
            .residues
            .iter()
            .find(|r| r.res_name == "PHE")
            .expect("3HTB Phe pocket residue");
        assert!(phe.sidechain_rings.iter().any(|r| r.is_aromatic));
        let gln102 = rep_3htb
            .residues
            .iter()
            .find(|r| r.res_name == "GLN" && r.res_seq == 102)
            .expect("3HTB Gln102 pocket residue");
        assert!(gln102.sidechain_atoms.len() >= 6);
        assert!(gln102
            .sidechain_bonds
            .iter()
            .any(|b| b.order == DiagramBondOrder::Double));
        assert!(
            !rep_3htb.residue_links.iter().any(|l| {
                l.is_backbone && l.from_residue_key.split(':').next() == l.to_residue_key.split(':').next()
            }),
            "3HTB must exclude local same-chain alpha-helix i..i+4 backbone H-bonds from pocket links"
        );
        assert!(
            !rep_3htb.sequence_gaps.iter().any(|g| g.skipped_count == 0),
            "Adjacent residues with skipped_count == 0 must not emit sequence gaps"
        );
    }

    #[test]
    fn supports_shifted_docked_pose_coords_in_2d_diagram() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let base = core.load_complex("3HTB").expect("load 3HTB");
        let mut shifted: Vec<f32> = Vec::with_capacity(base.ligand_atoms.len() * 3);
        for a in &base.ligand_atoms {
            shifted.push(a.x + 0.55);
            shifted.push(a.y - 0.35);
            shifted.push(a.z + 0.2);
        }
        let rep = core
            .generate_interaction_diagram_2d("3HTB", None, Some(&shifted))
            .expect("shifted 2D diagram");
        assert_eq!(rep.complex_id, "3HTB");
        assert_eq!(rep.ligand_atoms.len(), 10);
    }

    struct TempFixtureDir {
        dir: PathBuf,
    }

    impl Drop for TempFixtureDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pdb_atom_line(
        rec: &str,
        serial: u32,
        name: &str,
        res: &str,
        chain: char,
        seq: i32,
        x: f64,
        y: f64,
        z: f64,
        elem: &str,
    ) -> String {
        let aname = if name.len() >= 4 {
            format!("{:<4}", &name[..4])
        } else {
            format!(" {:<3}", name)
        };
        format!(
            "{:<6}{:5} {} {:>3} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00          {:>2}",
            rec, serial, aname, res, chain, seq, x, y, z, elem
        )
    }

    fn generate_diagram_from_pdb(tag: &str, pdb_text: &str) -> InteractionDiagram2dReport {
        let dir = std::env::temp_dir().join(format!("kite_d2_test_{}_{}", std::process::id(), tag));
        let _ = std::fs::create_dir_all(&dir);
        let guard = TempFixtureDir { dir: dir.clone() };
        std::fs::write(guard.dir.join("TEST.pdb"), pdb_text).expect("write temp TEST.pdb");
        StudioCore::new(guard.dir.clone())
            .generate_interaction_diagram_2d("TEST", None, None)
            .expect("generate 2D diagram from temp PDB")
    }

    fn bond_order_between(
        rep: &InteractionDiagram2dReport,
        n1: &str,
        n2: &str,
    ) -> DiagramBondOrder {
        let i1 = rep
            .ligand_atoms
            .iter()
            .position(|a| a.atom_name == n1)
            .unwrap_or_else(|| panic!("missing atom {n1}"));
        let i2 = rep
            .ligand_atoms
            .iter()
            .position(|a| a.atom_name == n2)
            .unwrap_or_else(|| panic!("missing atom {n2}"));
        rep.ligand_bonds
            .iter()
            .find(|b| (b.a == i1 && b.b == i2) || (b.a == i2 && b.b == i1))
            .unwrap_or_else(|| panic!("missing bond {n1}-{n2}"))
            .order
    }

    #[test]
    fn isolates_single_primary_ligand_from_dimer_cofactor_and_detergent() {
        let mut lines = Vec::new();
        // Receptor contacts around (0, 0, 0)
        for (idx, (nm, x, y, z, el)) in [
            ("N", -1.2, 0.0, 0.0, "N"),
            ("CA", 0.0, 0.0, 0.0, "C"),
            ("C", 1.2, 0.2, 0.0, "C"),
            ("O", 2.0, -0.5, 0.0, "O"),
            ("CB", 0.1, 1.3, 0.4, "C"),
        ]
        .iter()
        .enumerate()
        {
            lines.push(pdb_atom_line("ATOM", (idx + 1) as u32, nm, "ALA", 'A', 10, *x, *y, *z, el));
        }
        let mut s = 10u32;
        // Copy 1 of 6-atom benzene ligand near protein (Chain A)
        for i in 0..6 {
            let ang = (i as f64) * PI / 3.0;
            lines.push(pdb_atom_line(
                "HETATM",
                s,
                &format!("C{}", i + 1),
                "LIG",
                'A',
                200,
                1.4 * ang.cos(),
                3.6 + 1.4 * ang.sin(),
                0.2,
                "C",
            ));
            s += 1;
        }
        // Copy 2 of LIG far away (Chain B)
        for i in 0..6 {
            let ang = (i as f64) * PI / 3.0;
            lines.push(pdb_atom_line(
                "HETATM",
                s,
                &format!("C{}", i + 1),
                "LIG",
                'B',
                200,
                30.0 + 1.4 * ang.cos(),
                3.6 + 1.4 * ang.sin(),
                0.2,
                "C",
            ));
            s += 1;
        }
        // Detergent BOG (8 atoms) & cofactor HEM (8 atoms) & metal ZN
        for i in 0..8 {
            lines.push(pdb_atom_line(
                "HETATM",
                s,
                &format!("C{}", i + 1),
                "BOG",
                'A',
                301,
                (i as f64) * 1.4,
                -5.0,
                0.0,
                "C",
            ));
            s += 1;
        }
        for i in 0..8 {
            lines.push(pdb_atom_line(
                "HETATM",
                s,
                &format!("C{}", i + 1),
                "HEM",
                'A',
                302,
                20.0 + (i as f64) * 1.4,
                0.0,
                0.0,
                "C",
            ));
            s += 1;
        }
        lines.push(pdb_atom_line("HETATM", s, "ZN", "ZN", 'A', 303, 0.0, 3.6, 2.5, "ZN"));
        lines.push("END".to_string());

        let rep = generate_diagram_from_pdb("iso", &lines.join("\n"));
        assert_eq!(rep.ligand_res, "LIG");
        assert_eq!(
            rep.ligand_atoms.len(),
            6,
            "Must isolate single primary LIG instance and exclude Chain B copy, BOG, HEM, ZN"
        );
    }

    #[test]
    fn perceives_sulfonyl_phosphoryl_carboxylate_triple_bonds_and_pyridone_accurately() {
        let prot_hdr = [
            pdb_atom_line("ATOM", 1, "N", "ALA", 'A', 5, 0.0, 0.0, 6.0, "N"),
            pdb_atom_line("ATOM", 2, "CA", "ALA", 'A', 5, 1.4, 0.0, 6.0, "C"),
            pdb_atom_line("ATOM", 3, "C", "ALA", 'A', 5, 2.2, 1.2, 6.0, "C"),
            pdb_atom_line("ATOM", 4, "O", "ALA", 'A', 5, 3.4, 1.1, 6.0, "O"),
        ];

        // (i) Sulfonamide + S-aromatic thiadiazole 5-ring
        let mut s_lines = prot_hdr.to_vec();
        let azm_atoms = [
            ("S1", 0.000, -1.250, 0.0, "S"),
            ("C1", 1.380, -0.200, 0.0, "C"),
            ("N1", 0.850, 0.980, 0.0, "N"),
            ("N2", -0.520, 1.010, 0.0, "N"),
            ("C2", -1.160, -0.140, 0.0, "C"),
            ("S2", 2.950, -0.500, 0.0, "S"),
            ("O1", 3.400, -1.300, 1.100, "O"),
            ("O2", 3.400, -1.300, -1.100, "O"),
            ("N3", 3.550, 1.000, 0.0, "N"),
        ];
        for (i, (nm, x, y, z, el)) in azm_atoms.iter().enumerate() {
            s_lines.push(pdb_atom_line("HETATM", (10 + i) as u32, nm, "AZM", 'A', 100, *x, *y, *z, el));
        }
        s_lines.push("END".to_string());
        let rep_azm = generate_diagram_from_pdb("azm", &s_lines.join("\n"));
        assert!(
            rep_azm.ligand_rings.iter().any(|r| r.atom_indices.len() == 5 && r.is_aromatic),
            "Thiadiazole 5-ring must be perceived aromatic"
        );
        assert_eq!(bond_order_between(&rep_azm, "S2", "O1"), DiagramBondOrder::Double);
        assert_eq!(bond_order_between(&rep_azm, "S2", "O2"), DiagramBondOrder::Double);
        assert_eq!(
            rep_azm.ligand_atoms.iter().find(|a| a.atom_name == "N1").unwrap().label,
            "N"
        );

        // (ii) Phosphate (P=O + P-O-) + distorted carboxylate (1.345 / 1.379 A)
        let mut p_lines = prot_hdr.to_vec();
        let pho_atoms = [
            ("P1", 0.000, 0.000, 0.0, "P"),
            ("O1", 0.000, 0.000, 1.460, "O"),
            ("O2", 1.240, 0.860, 0.0, "O"),
            ("O3", -1.250, 0.870, 0.0, "O"),
            ("O4", 0.000, -1.320, -0.920, "O"),
            ("C1", 0.000, -2.520, -0.100, "C"),
            ("CD", 0.000, -3.780, -0.950, "C"),
            ("OE1", 1.160, -4.460, -0.950, "O"),
            ("OE2", -1.190, -4.480, -0.950, "O"),
        ];
        for (i, (nm, x, y, z, el)) in pho_atoms.iter().enumerate() {
            p_lines.push(pdb_atom_line("HETATM", (10 + i) as u32, nm, "PHO", 'A', 100, *x, *y, *z, el));
        }
        p_lines.push("END".to_string());
        let rep_pho = generate_diagram_from_pdb("pho", &p_lines.join("\n"));
        assert_eq!(bond_order_between(&rep_pho, "P1", "O1"), DiagramBondOrder::Double);
        assert_eq!(
            rep_pho.ligand_atoms.iter().find(|a| a.atom_name == "O2").unwrap().formal_charge,
            -1
        );
        assert_eq!(
            rep_pho.ligand_atoms.iter().find(|a| a.atom_name == "O3").unwrap().label,
            "O⁻"
        );
        assert_eq!(bond_order_between(&rep_pho, "CD", "OE1"), DiagramBondOrder::Double);
        let oe2 = rep_pho.ligand_atoms.iter().find(|a| a.atom_name == "OE2").unwrap();
        assert_eq!(oe2.formal_charge, -1);
        assert_eq!(oe2.label, "O⁻");

        // (iii) Planar 2-pyridone (C=O + conjugated C=C) + linear C#C and C#N triple bonds
        let mut py_lines = prot_hdr.to_vec();
        let hup_atoms = [
            ("C1", 1.210, 0.690, 0.0, "C"),
            ("O1", 2.290, 1.330, 0.0, "O"),
            ("C2", 0.000, 1.400, 0.0, "C"),
            ("C3", -1.175, 0.720, 0.0, "C"),
            ("C4", -1.210, -0.706, 0.0, "C"),
            ("C5", 0.000, -1.390, 0.0, "C"),
            ("N1", 1.210, -0.690, 0.0, "N"),
            ("C6", -2.500, -1.450, 0.0, "C"),
            ("C7", -3.540, -2.050, 0.0, "C"),
            ("C8", 0.000, 2.860, 0.0, "C"),
            ("N2", 0.000, 4.020, 0.0, "N"),
        ];
        for (i, (nm, x, y, z, el)) in hup_atoms.iter().enumerate() {
            py_lines.push(pdb_atom_line("HETATM", (10 + i) as u32, nm, "PYR", 'A', 100, *x, *y, *z, el));
        }
        py_lines.push("END".to_string());
        let rep_pyr = generate_diagram_from_pdb("pyr", &py_lines.join("\n"));
        assert!(
            rep_pyr.ligand_rings.iter().all(|r| !r.is_aromatic),
            "2-pyridone must be non-aromatic"
        );
        assert_eq!(bond_order_between(&rep_pyr, "C1", "O1"), DiagramBondOrder::Double);
        assert_eq!(bond_order_between(&rep_pyr, "C2", "C3"), DiagramBondOrder::Double);
        assert_eq!(bond_order_between(&rep_pyr, "C4", "C5"), DiagramBondOrder::Double);
        assert_eq!(bond_order_between(&rep_pyr, "C6", "C7"), DiagramBondOrder::Triple);
        assert_eq!(bond_order_between(&rep_pyr, "C8", "N2"), DiagramBondOrder::Triple);
        assert_eq!(
            rep_pyr.ligand_atoms.iter().find(|a| a.atom_name == "N2").unwrap().label,
            "N"
        );
    }

    #[test]
    fn enforces_monotonic_non_hairpin_ribbons_metal_priority_and_donor_hbond_rules() {
        // Part A: Real 2HYY & 4DFR invariants (aromatic rings & monotonic non-hairpin/non-crossing ribbons)
        let core = StudioCore::new(workspace_fixtures_dir());
        let rep_2hyy = core
            .generate_interaction_diagram_2d("2HYY", None, None)
            .expect("2HYY 2D diagram");
        assert_eq!(
            rep_2hyy.ligand_rings.iter().filter(|r| r.is_aromatic).count(),
            4,
            "2HYY STI (Imatinib) must detect all 4 aromatic rings (pyridine, pyrimidine, toluene, benzamide)"
        );
        for rep in [&rep_2hyy, &core.generate_interaction_diagram_2d("4DFR", None, None).expect("4DFR 2D diagram")] {
            let pad_min_x = f64::from(rep.ligand_bounds[0]) - 0.85;
            let pad_min_y = f64::from(rep.ligand_bounds[1]) - 0.85;
            let pad_max_x = f64::from(rep.ligand_bounds[2]) + 0.85;
            let pad_max_y = f64::from(rep.ligand_bounds[3]) + 0.85;
            let res_by_key: BTreeMap<&str, &DiagramResidueNode> = rep
                .residues
                .iter()
                .map(|r| (r.key.as_str(), r))
                .collect();
            for seg in &rep.ribbon_segments {
                if seg.residue_keys.len() < 2 {
                    continue;
                }
                let mut prev_d: Option<f64> = None;
                for w in seg.residue_keys.windows(2) {
                    let ra = res_by_key[w[0].as_str()];
                    let rb = res_by_key[w[1].as_str()];
                    assert!(rb.res_seq >= ra.res_seq, "Ribbon sequence must be ascending");
                    let d_ang = wrap_pi(f64::from(rb.angle_rad - ra.angle_rad));
                    assert!(d_ang.abs() >= 0.05 && d_ang.abs() <= 1.35);
                    if let Some(pd) = prev_d {
                        assert!(pd * d_ang > 0.0, "Ribbon hairpin detected in {}", seg.chain);
                    }
                    prev_d = Some(d_ang);
                    assert!(
                        !rep.residues.iter().any(|ro| {
                            ro.key != ra.key && ro.key != rb.key && {
                                let u = wrap_pi(f64::from(ro.angle_rad) - f64::from(ra.angle_rad));
                                if d_ang > 0.0 {
                                    u > 1e-4 && u < d_ang - 1e-4
                                } else {
                                    u < -1e-4 && u > d_ang + 1e-4
                                }
                            }
                        }),
                        "Ribbon jumped over an intervening residue"
                    );
                    assert!(
                        !segment_intersects_rect(
                            f64::from(ra.ca_x),
                            f64::from(ra.ca_y),
                            f64::from(rb.ca_x),
                            f64::from(rb.ca_y),
                            [pad_min_x, pad_min_y, pad_max_x, pad_max_y]
                        ),
                        "Ribbon chord crossed ligand bounding box"
                    );
                }
            }
        }

        // Part B: Metal coordination priority over hydrophobic, ribbon exclusion, and acceptor-acceptor filter
        let mut lines = Vec::new();
        let mut s = 1u32;
        // Carbonyl oxygen ligand
        lines.push(pdb_atom_line("HETATM", s, "C1", "TST", 'A', 500, 0.0, 0.0, 0.0, "C"));
        s += 1;
        lines.push(pdb_atom_line("HETATM", s, "O1", "TST", 'A', 500, 1.23, 0.0, 0.0, "O"));
        s += 1;
        lines.push(pdb_atom_line("HETATM", s, "N1", "TST", 'A', 500, -1.35, 0.0, 0.0, "N"));
        s += 1;
        lines.push(pdb_atom_line("HETATM", s, "C2", "TST", 'A', 500, 0.0, -1.45, 0.0, "C"));
        s += 1;
        // Metal ZN in same chain A coordinating N1 at 2.00 A
        lines.push(pdb_atom_line("HETATM", s, "ZN", "ZN", 'A', 262, -3.35, 0.0, 0.0, "ZN"));
        s += 1;
        // ASP A 25 OD1 at 2.90 A from ligand carbonyl O1 (acceptor-acceptor: must NOT H-bond!)
        lines.push(pdb_atom_line("ATOM", s, "N", "ASP", 'A', 25, 5.2, 4.0, 0.0, "N"));
        s += 1;
        lines.push(pdb_atom_line("ATOM", s, "CA", "ASP", 'A', 25, 4.8, 3.0, 0.0, "C"));
        s += 1;
        lines.push(pdb_atom_line("ATOM", s, "OD1", "ASP", 'A', 25, 4.10, 0.0, 0.0, "O"));
        s += 1;
        // 8 hydrophobic VAL contacts in Chain A at 3.5-3.9 A around C2 to test Metal priority
        for k in 0i32..8 {
            let ang = (k as f64) * 0.5;
            let cx = 3.6 * ang.cos();
            let cy = -1.45 + 3.6 * ang.sin();
            lines.push(pdb_atom_line("ATOM", s, "CA", "VAL", 'A', 260 + k, cx, cy, 1.5, "C"));
            s += 1;
            lines.push(pdb_atom_line("ATOM", s + 1, "CB", "VAL", 'A', 260 + k, cx, cy, 0.0, "C"));
            s += 2;
        }
        lines.push("END".to_string());

        let rep_m = generate_diagram_from_pdb("metal_hb", &lines.join("\n"));
        assert!(
            rep_m.residues.iter().any(|r| r.res_class == DiagramResidueClass::Metal && r.res_name == "ZN"),
            "Metal coordination must outrank hydrophobic contacts when >8 residues exist"
        );
        assert!(
            !rep_m.ribbon_segments.iter().any(|seg| seg.residue_keys.iter().any(|k| k == "A:262")),
            "Metal ions must never be included in chain backbone ribbon segments"
        );
        assert!(
            !rep_m.contacts.iter().any(|c| {
                c.residue_key == "A:25" && c.kind == DiagramInteractionKind::HydrogenBond
            }),
            "Acceptor-acceptor ASP OD1 ... carbonyl =O must not form a false HydrogenBond"
        );
    }

    #[test]
    fn preserves_radial_ring_exits_protonates_tertiary_amines_and_uses_clean_backbone_stubs() {
        let mut lines = Vec::new();
        let mut s = 1u32;
        // Ring 1 (benzene C1..C6)
        let r1_center = (0.0_f64, 0.0_f64);
        let mut add_lig = |nm: &str, x: f64, y: f64, z: f64, el: &str| {
            lines.push(pdb_atom_line("HETATM", s, nm, "IMI", 'A', 400, x, y, z, el));
            s += 1;
        };
        for k in 0..6 {
            let ang = (k as f64) * PI / 3.0;
            add_lig(
                &format!("C{}", k + 1),
                r1_center.0 + 1.39 * ang.cos(),
                r1_center.1 + 1.39 * ang.sin(),
                0.0,
                "C",
            );
        }
        // NH linker bent +60 deg into Ring 2
        add_lig("N1", 2.740, 0.000, 0.0, "N");
        let c7 = (3.415_f64, 1.169_f64);
        let r2_center = (c7.0 + 0.695, c7.1 + 1.204);
        for k in 0..6 {
            let ang = -2.0 * PI / 3.0 + (k as f64) * PI / 3.0;
            add_lig(
                &format!("C{}", k + 7),
                r2_center.0 + 1.39 * ang.cos(),
                r2_center.1 + 1.39 * ang.sin(),
                0.0,
                "C",
            );
        }
        // Para amide C(=O) attached to C10 (k=3) -> C13(=O1) -> Ring 3 (C14..C19)
        let c10 = (r2_center.0 + 0.695, r2_center.1 + 1.204);
        let c13 = (c10.0 + 0.740, c10.1 + 1.282);
        add_lig("C13", c13.0, c13.1, 0.0, "C");
        add_lig("O1", c13.0 - 0.615, c13.1 + 1.065, 0.2, "O");
        let r3_center = (c13.0 + 2.870, c13.1);
        for k in 0..6 {
            let ang = PI - (k as f64) * PI / 3.0;
            add_lig(
                &format!("C{}", k + 14),
                r3_center.0 + 1.39 * ang.cos(),
                r3_center.1 + 1.39 * ang.sin(),
                0.0,
                "C",
            );
        }
        // Para CH2 (C20) attached to C17 (k=3) -> piperazine N48..C53 + N51-C54 (CH3)
        let c17 = (r3_center.0 + 1.39, r3_center.1);
        let c20 = (c17.0 + 1.485, c17.1);
        add_lig("C20", c20.0, c20.1, 0.0, "C");
        let n48 = (c20.0 + 0.735, c20.1 + 1.273);
        let pip_c = (n48.0 + 0.735, n48.1 + 1.273);
        let pip_names = ["N48", "C49", "C50", "N51", "C52", "C53"];
        let mut n51_xyz = [0.0_f64; 3];
        for (k, nm) in pip_names.iter().enumerate() {
            let ang = -2.0 * PI / 3.0 + (k as f64) * PI / 3.0;
            let pz = if k % 2 == 0 { 0.25 } else { -0.25 };
            let px = pip_c.0 + 1.47 * ang.cos();
            let py = pip_c.1 + 1.47 * ang.sin();
            if *nm == "N51" {
                n51_xyz = [px, py, pz];
            }
            add_lig(nm, px, py, pz, if nm.starts_with('N') { "N" } else { "C" });
        }
        add_lig("C54", n51_xyz[0] + 0.735, n51_xyz[1] + 1.273, n51_xyz[2] - 0.20, "C");

        // ILE A 360 with backbone O at 2.72 A from N51 (sidechain > 4.5 A away so backbone-only polar!)
        lines.push(pdb_atom_line("ATOM", s, "O", "ILE", 'A', 360, n51_xyz[0], n51_xyz[1], n51_xyz[2] + 2.720, "O"));
        lines.push(pdb_atom_line("ATOM", s + 1, "C", "ILE", 'A', 360, n51_xyz[0] + 1.23, n51_xyz[1], n51_xyz[2] + 2.720, "C"));
        lines.push(pdb_atom_line("ATOM", s + 2, "CA", "ILE", 'A', 360, n51_xyz[0] + 2.0, n51_xyz[1] + 1.2, n51_xyz[2] + 3.2, "C"));
        lines.push(pdb_atom_line("ATOM", s + 3, "N", "ILE", 'A', 360, n51_xyz[0] + 3.2, n51_xyz[1] + 1.2, n51_xyz[2] + 3.8, "N"));
        lines.push(pdb_atom_line("ATOM", s + 4, "CB", "ILE", 'A', 360, n51_xyz[0] + 2.2, n51_xyz[1] + 2.5, n51_xyz[2] + 4.1, "C"));
        // Hydrophobic anchor ALA A 310 near Ring 1
        lines.push(pdb_atom_line("ATOM", s + 5, "CA", "ALA", 'A', 310, 0.0, 0.0, 4.4, "C"));
        lines.push(pdb_atom_line("ATOM", s + 6, "CB", "ALA", 'A', 310, 0.0, 0.0, 3.6, "C"));
        lines.push("END".to_string());

        let rep = generate_diagram_from_pdb("imi_check", &lines.join("\n"));

        // Verify ALL ring-substituent exit angles are ~120 deg (no 60/180 deg tangent distortion)
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); rep.ligand_atoms.len()];
        for b in &rep.ligand_bonds {
            adj[b.a].push(b.b);
            adj[b.b].push(b.a);
        }
        let mut checked_exits = 0usize;
        for ring in &rep.ligand_rings {
            let rset: BTreeSet<usize> = ring.atom_indices.iter().copied().collect();
            for &idx in &ring.atom_indices {
                let r_nbrs: Vec<usize> = adj[idx].iter().copied().filter(|n| rset.contains(n)).collect();
                for &ex in adj[idx].iter().filter(|n| !rset.contains(n)) {
                    let p = &rep.ligand_atoms[idx];
                    let pe = &rep.ligand_atoms[ex];
                    let vx = f64::from(pe.x - p.x);
                    let vy = f64::from(pe.y - p.y);
                    let len_e = vx.hypot(vy).max(1e-6);
                    for &rn in &r_nbrs {
                        let pr = &rep.ligand_atoms[rn];
                        let rx_v = f64::from(pr.x - p.x);
                        let ry_v = f64::from(pr.y - p.y);
                        let cos_a = ((vx * rx_v + vy * ry_v) / (len_e * rx_v.hypot(ry_v))).clamp(-1.0, 1.0);
                        let deg = cos_a.acos().to_degrees();
                        assert!(
                            (118.0..=122.0).contains(&deg),
                            "Ring exit {}-{} distorted to {:.1} deg",
                            p.atom_name,
                            pe.atom_name,
                            deg
                        );
                    }
                    checked_exits += 1;
                }
            }
        }
        assert_eq!(checked_exits, 7);

        let n51 = rep.ligand_atoms.iter().find(|a| a.atom_name == "N51").expect("N51");
        let n48 = rep.ligand_atoms.iter().find(|a| a.atom_name == "N48").expect("N48");
        assert_eq!(n51.formal_charge, 1);
        assert_eq!(n51.label, "NH⁺");
        assert_eq!(n48.formal_charge, 0);
        assert_eq!(n48.label, "N");

        assert!(
            rep.contacts.iter().any(|c| {
                c.residue_key == "A:360"
                    && c.protein_atom == "O"
                    && c.ligand_atom == "N51"
                    && c.kind == DiagramInteractionKind::HydrogenBond
                    && c.donor_is_ligand == Some(true)
            }),
            "Protonated N51 NH+ must H-bond as donor to Ile360 backbone carbonyl O"
        );
        let ile360 = rep.residues.iter().find(|r| r.key == "A:360").expect("Ile360 residue");
        assert_eq!(
            ile360.sidechain_atoms.len(),
            3,
            "Backbone-only Ile360 carbonyl contact should draw compact CA-C=O stub"
        );
    }
}
