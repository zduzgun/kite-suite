use kite3_sdf_typing::Ligand;
use kite3_voxel::GridAtom;

/// Read-pose ordering and FP32 coordinate center used by GNINA before CNN inference.
pub(crate) fn prepare(ligand: &Ligand) -> Result<(Vec<GridAtom>, [f32; 3]), String> {
    let prepared = ligand.prepare()?;
    let input_atoms: Vec<_> = ligand.atoms.iter().map(|a| (a.element, a.xyz, a.charge)).collect();
    let bonds: Vec<_> = ligand.bonds.iter().map(|b| (b.a, b.b, b.order)).collect();
    let frames = gnina_cpu::scoring_frames(&input_atoms, &bonds)?;
    let mut heavy = vec![None; input_atoms.len()];
    let mut frame_index = vec![None; input_atoms.len()];
    let mut hydrogens = Vec::new();
    for atom in &prepared.atoms {
        if atom.is_hydrogen {
            hydrogens.push(atom);
        } else {
            heavy[atom.parent] = Some(atom);
        }
    }
    for (index, frame) in frames.iter().enumerate() {
        for &(parent, _) in &frame.heavy_atoms {
            frame_index[parent] = Some(index);
        }
    }
    // A rotor's endpoint is stored in the parent frame. Its polar H belongs to the child.
    for (index, frame) in frames.iter().enumerate() {
        if let Some(pivot) = frame.pivot {
            frame_index[pivot] = Some(index);
        }
    }
    hydrogens.sort_by_key(|atom| atom.atom_index);
    let mut hydrogens_by_frame = vec![Vec::new(); frames.len()];
    for atom in hydrogens {
        let index = frame_index[atom.parent].ok_or("polar H has no heavy-atom frame")?;
        hydrogens_by_frame[index].push(atom);
    }

    let mut atoms = Vec::with_capacity(prepared.atoms.len());
    let mut center = [0.0f32; 3];
    let mut push = |xyz: [f32; 3], channel, radius| {
        atoms.push(GridAtom { xyz, channel, radius });
        for (sum, value) in center.iter_mut().zip(xyz) {
            *sum += value;
        }
    };
    for (frame, h_group) in frames.iter().zip(hydrogens_by_frame) {
        for &(parent, xyz) in &frame.heavy_atoms {
            let atom = heavy[parent].ok_or("search and CNN heavy-atom sets differ")?;
            push(xyz, atom.channel, atom.radius);
        }
        for atom in h_group {
            let xyz = std::array::from_fn(|k| {
                let offset = atom.xyz[k] as f32 - frame.source_origin[k];
                frame.world_origin[k] + offset
            });
            push(xyz, atom.channel, atom.radius);
        }
    }
    if atoms.len() != prepared.atoms.len() {
        return Err("search and CNN atom counts differ".into());
    }
    let center = center.map(|sum| sum / atoms.len() as f32);
    Ok((atoms, center))
}
