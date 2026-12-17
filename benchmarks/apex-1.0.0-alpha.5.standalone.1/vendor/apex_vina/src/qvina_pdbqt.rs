//! QVina 2.1 PDBQT torsion-tree preparation. The query graph is retained for output.
use crate::box_json::DockingBox;
use crate::prep::{
    dist_sq3, sub3, IntraPair, LigandHeavyAtom, PreparedLigand, ReceptorAtom, RigidSegment,
    SdfOutputAtom,
};
use crate::xs::{covalent_radius_z, AtomXs};
use std::collections::HashMap;

struct Atom<'a> {
    serial: usize,
    xyz: [f64; 3],
    ad: &'a str,
    z: u8,
}

#[derive(Default)]
struct Segment {
    parent: Option<usize>,
    from: usize,
    pivot: usize,
    atoms: Vec<usize>,
}

fn atom_number(s: &str) -> Result<usize, String> {
    s.trim().parse().map_err(|_| format!("invalid atom index {s:?}"))
}

fn parse_atom(row: &str) -> Result<Atom<'_>, String> {
    let end = row.len().min(79);
    let ad = row.get(77..end).ok_or("short PDBQT atom type")?.trim();
    let z = match ad {
        "H" | "HD" => 1, "C" | "A" => 6, "N" | "NA" => 7, "O" | "OA" => 8,
        "F" => 9, "P" => 15, "S" | "SA" | "Se" => 16, "Cl" => 17,
        "Br" => 35, "I" => 53, "Mg" => 12, "Mn" => 25, "Zn" => 30,
        "Ca" => 20, "Fe" => 26,
        // Upstream non_ad_metal_names have generic metal radii.
        "Cu" | "Na" | "K" | "Hg" | "Co" | "U" | "Cd" | "Ni" => 0,
        _ => return Err(format!("{ad:?} is not a valid AutoDock type")),
    };
    let mut xyz = [0.0; 3];
    for axis in 0..3 {
        let start = 30 + axis * 8;
        xyz[axis] = row.get(start..start + 8).ok_or("short PDBQT atom")?.trim()
            .parse().map_err(|_| "invalid PDBQT coordinate")?;
    }
    Ok(Atom { serial: atom_number(&row[6..11])?, xyz, z, ad })
}

fn ordered_atoms(
    segments: &[Segment],
    segment: usize,
    segment_order: &mut Vec<usize>,
    out: &mut Vec<(usize, usize)>,
) {
    let position = segment_order.len();
    segment_order.push(segment);
    for &a in &segments[segment].atoms {
        if segments[segment].parent.is_none() || a != segments[segment].pivot {
            out.push((a, position));
        }
        for child in segments.iter().filter(|s| s.parent == Some(segment) && s.from == a) {
            out.push((child.pivot, position));
        }
    }
    for &a in &segments[segment].atoms {
        for (i, _) in segments.iter().enumerate().filter(|(_, s)| s.parent == Some(segment) && s.from == a) {
            ordered_atoms(segments, i, segment_order, out);
        }
    }
}

fn assign_xs(atom: &Atom, neighbors: &[usize], atoms: &[&Atom]) -> AtomXs {
    use AtomXs::*;
    let hd = neighbors.iter().any(|&i| atoms[i].ad == "HD");
    let polar_carbon = neighbors.iter().any(|&i| !matches!(atoms[i].z, 1 | 6));
    match (atom.ad, hd) {
        ("C" | "A", _) if polar_carbon => CP, ("C" | "A", _) => CH,
        ("N", true) => ND, ("N", false) => NP, ("NA", true) => NDA, ("NA", false) => NA,
        ("O", true) => OD, ("O", false) => OP, ("OA", true) => ODA, ("OA", false) => OA,
        ("F", _) => FH, ("P", _) => P, ("S" | "SA" | "Se", _) => SP, ("Cl", _) => ClH,
        ("Br", _) => BrH, ("I", _) => IH,
        _ => MetD,
    }
}

/// Parse case-sensitive AD types and infer fixed-receptor bonds as QVina's model does.
pub fn receptor(pdbqt: &str, bounds: &DockingBox) -> Result<Vec<ReceptorAtom>, String> {
    let owned = pdbqt.lines().filter(|line| line.starts_with("ATOM  ") || line.starts_with("HETATM"))
        .map(parse_atom).collect::<Result<Vec<_>, _>>()?;
    if owned.is_empty() {
        return Err("no atoms in QVina receptor".into());
    }
    let atoms: Vec<_> = owned.iter().collect();
    let cell = |p: [f64; 3]| p.map(|a| (a / 4.0).floor() as i32);
    let mut bins = HashMap::<[i32; 3], Vec<usize>>::new();
    for (i, atom) in atoms.iter().enumerate() {
        bins.entry(cell(atom.xyz)).or_default().push(i);
    }
    let mut bonds = vec![Vec::new(); atoms.len()];
    let mut close = Vec::new();
    for (i, atom) in atoms.iter().enumerate() {
        close.clear();
        let [x, y, z] = cell(atom.xyz);
        let r = covalent_radius_z(atom.z);
        let broad = 1.1 * (r + 1.75);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(group) = bins.get(&[x+dx,y+dy,z+dz]) {
                        close.extend(group.iter().copied().filter(|&j| j != i && dist_sq3(atom.xyz, atoms[j].xyz) < broad * broad));
                    }
                }
            }
        }
        for &j in &close {
            if j <= i { continue; }
            let candidate = atoms[j];
            let distance = dist_sq3(atom.xyz, candidate.xyz);
            let cutoff = 1.1 * (r + covalent_radius_z(candidate.z));
            if distance >= cutoff * cutoff { continue; }
            // Both polar and nonpolar H can lie between two potential bond partners.
            if close.iter().any(|&k| k != j && dist_sq3(atom.xyz, atoms[k].xyz) < distance
                                   && dist_sq3(candidate.xyz, atoms[k].xyz) < distance) {
                continue;
            }
            bonds[i].push(j);
            bonds[j].push(i);
        }
    }
    let lo = bounds.min_corner();
    let hi = bounds.max_corner();
    let receptor: Vec<_> = atoms.iter().enumerate().filter_map(|(i, a)| {
        if a.z == 1 || (0..3).any(|d| a.xyz[d] < lo[d] - 11.0 || a.xyz[d] > hi[d] + 11.0) {
            return None;
        }
        Some(ReceptorAtom { xyz: a.xyz, xs: assign_xs(a, &bonds[i], &atoms) })
    }).collect();
    if receptor.is_empty() { return Err("no heavy atoms near QVina box".into()); }
    Ok(receptor)
}

pub fn ligand(pdbqt: &str, template: &str) -> Result<(PreparedLigand, usize, f64), String> {
    let mut segments = vec![Segment::default()];
    let mut atoms = Vec::new();
    let mut serial_to_sdf = HashMap::new();
    let mut segment = 0;
    for line in pdbqt.lines() {
        if let Some(value) = line.strip_prefix("BRANCH ") {
            let ends = value.split_whitespace().map(atom_number).collect::<Result<Vec<_>, _>>()?;
            let &[from, pivot] = ends.as_slice() else { return Err("invalid PDBQT BRANCH".into()) };
            segments.push(Segment { parent: Some(segment), from, pivot, atoms: Vec::new() });
            segment = segments.len() - 1;
        } else if line.starts_with("ENDBRANCH ") {
            segment = segments[segment].parent.ok_or("unbalanced PDBQT BRANCH")?;
        } else if let Some(value) = line.strip_prefix("REMARK INDEX MAP") {
            let nums = value.split_whitespace().map(atom_number).collect::<Result<Vec<_>, _>>()?;
            for pair in nums.chunks_exact(2) {
                serial_to_sdf.insert(pair[1], pair[0].checked_sub(1).ok_or("invalid SDF INDEX MAP")?);
            }
        } else if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let atom = parse_atom(line)?;
            segments[segment].atoms.push(atom.serial);
            atoms.push(atom);
        }
    }
    if segment != 0 || segments[0].atoms.is_empty() { return Err("invalid PDBQT root or branch".into()); }
    let mut order = Vec::new();
    let mut segment_order = Vec::with_capacity(segments.len());
    ordered_atoms(&segments, 0, &mut segment_order, &mut order);
    if order.len() != atoms.len() || segment_order.len() != segments.len() {
        return Err("PDBQT torsion tree does not account for all atoms and branches".into());
    }
    // Native postprocess_branch visits children in the order of their anchors
    // in the parent segment. File order is kept only within one anchor.
    let mut remapped = vec![0; segments.len()];
    let segments: Vec<_> = segment_order.into_iter().enumerate().map(|(position, index)| {
        remapped[index] = position;
        let mut segment = std::mem::take(&mut segments[index]);
        segment.parent = segment.parent.map(|parent| remapped[parent]);
        segment
    }).collect();
    let input: HashMap<_, _> = atoms.into_iter().map(|a| (a.serial, a)).collect();
    let atoms: Vec<_> = order.iter().map(|(serial, _)| input.get(serial).ok_or("unknown branch atom"))
        .collect::<Result<_, _>>()?;
    let position: HashMap<_, _> = order.iter().enumerate().map(|(i, &(a, _))| (a, i)).collect();
    let stable = |i: usize, j: usize| {
        let (x, a) = order[i];
        let (y, b) = order[j];
        a == b || [segments[a].from, segments[a].pivot].contains(&y)
            || [segments[b].from, segments[b].pivot].contains(&x)
    };
    let mut bonded = vec![Vec::new(); atoms.len()];
    for i in 0..atoms.len() {
        for j in i + 1..atoms.len() {
            if !stable(i, j) { continue; }
            let r2 = dist_sq3(atoms[i].xyz, atoms[j].xyz);
            let cutoff = 1.1 * (covalent_radius_z(atoms[i].z) + covalent_radius_z(atoms[j].z));
            if r2 >= cutoff * cutoff { continue; }
            if (0..atoms.len()).any(|k| k != i && k != j && stable(i, k) && stable(j, k)
                && dist_sq3(atoms[i].xyz, atoms[k].xyz) < r2 && dist_sq3(atoms[j].xyz, atoms[k].xyz) < r2) {
                continue;
            }
            bonded[i].push(j);
            bonded[j].push(i);
        }
    }
    let count: usize = template.lines().nth(3).and_then(|s| s.get(..3)).ok_or("missing SDF count")?
        .trim().parse().map_err(|_| "invalid SDF count")?;
    let root = atoms[0].xyz;
    let mut tree: Vec<_> = segments.iter().enumerate().map(|(i, s)| RigidSegment {
        parent: s.parent,
        axis_from_heavy: 0, pivot_heavy: 0,
        ref_origin: if i == 0 { root } else { atoms[position[&s.pivot]].xyz },
        heavy_atoms: Vec::new(),
    }).collect();
    let mut heavy_atoms = Vec::new();
    let mut to_heavy = vec![None; atoms.len()];
    let mut output_atoms = vec![None; count];
    for (i, &atom) in atoms.iter().enumerate() {
        if atom.z == 1 { continue; }
        let sdf_index = *serial_to_sdf.get(&atom.serial).ok_or("missing heavy atom INDEX MAP")?;
        let output = output_atoms.get_mut(sdf_index).ok_or("heavy atom INDEX MAP outside SDF")?;
        let segment = order[i].1;
        let rel = sub3(atom.xyz, tree[segment].ref_origin);
        if output.replace(SdfOutputAtom { segment, rel_xyz: rel }).is_some() {
            return Err("duplicate heavy atom INDEX MAP".into());
        }
        to_heavy[i] = Some(heavy_atoms.len());
        tree[segment].heavy_atoms.push(heavy_atoms.len());
        heavy_atoms.push(LigandHeavyAtom {
            sdf_index, element: atom.z, ref_xyz: atom.xyz, xs: assign_xs(atom, &bonded[i], &atoms),
            segment, rel_xyz: rel,
        });
    }
    for (i, s) in segments.iter().enumerate().skip(1) {
        tree[i].axis_from_heavy = to_heavy[position[&s.from]].ok_or("PDBQT hydrogen branch anchor")?;
        tree[i].pivot_heavy = to_heavy[position[&s.pivot]].ok_or("PDBQT hydrogen branch pivot")?;
    }
    let symmetric_torsion_term = (0..atoms.len()).fold(0.0, |total, i| {
        if to_heavy[i].is_none() { return total; }
        let neighbors = bonded[i].iter().filter(|&&j| to_heavy[j].is_some()).count();
        if neighbors <= 1 { return total; }
        total + 0.5 * segments.iter().skip(1).filter(|s| s.from == atoms[i].serial || s.pivot == atoms[i].serial).count() as f64
    });
    let mut intra_pairs = Vec::new();
    for i in 0..atoms.len() {
        let Some(a) = to_heavy[i] else { continue };
        let mut close = vec![false; atoms.len()];
        let mut frontier = vec![i];
        for _ in 0..=3 {
            let mut next = Vec::new();
            for k in frontier {
                if close[k] { continue; }
                close[k] = true;
                next.extend_from_slice(&bonded[k]);
            }
            frontier = next;
        }
        for j in i + 1..atoms.len() {
            if close[j] || stable(i, j) { continue; }
            if let Some(b) = to_heavy[j] { intra_pairs.push(IntraPair { a, b }); }
        }
    }
    let output_atoms = output_atoms.into_iter().collect::<Option<Vec<_>>>().ok_or("incomplete PDBQT to SDF heavy map")?;
    let gyration_radius = (heavy_atoms.iter().map(|a| dist_sq3(a.ref_xyz, root)).sum::<f64>() / heavy_atoms.len() as f64).sqrt();
    Ok((PreparedLigand {
        name: template.lines().next().unwrap_or_default().into(), num_sdf_atoms: count,
        heavy_atoms, sdf_output_atoms: output_atoms, segments: tree, intra_pairs,
        num_active_torsions: segments.len() - 1, root_origin_ref: root, gyration_radius,
    }, atoms.len(), symmetric_torsion_term))
}

#[cfg(test)]
mod tests {
    use super::{ordered_atoms, Segment};

    #[test]
    fn branches_follow_their_parent_atoms_before_file_order() {
        let segments = [
            Segment { atoms: vec![1], ..Segment::default() },
            Segment { parent: Some(0), from: 1, pivot: 2, atoms: vec![2, 3] },
            Segment { parent: Some(1), from: 3, pivot: 4, atoms: vec![4, 5] },
            Segment { parent: Some(1), from: 2, pivot: 6, atoms: vec![6, 7] },
        ];
        let (mut segments_in_search_order, mut atoms_in_search_order) = (Vec::new(), Vec::new());
        ordered_atoms(&segments, 0, &mut segments_in_search_order, &mut atoms_in_search_order);
        assert_eq!(segments_in_search_order, [0, 1, 3, 2]);
        assert_eq!(atoms_in_search_order, [(1, 0), (2, 0), (6, 1), (3, 1), (4, 1), (7, 2), (5, 3)]);
    }
}
