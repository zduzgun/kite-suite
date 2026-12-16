use std::{collections::HashSet, fmt::Write as _};

pub(crate) fn render(receptor: &str, top_pose: &str) -> Result<String, String> {
    let ligands = kite3_sdf_typing::parse_sdf(top_pose)?;
    let ligand = ligands.first().ok_or("Top1 has no ligand atoms")?;
    let mut pdb = String::from("REMARK   1 KITE APEX RECEPTOR AND CNN-RANKED POSE 1\n");
    let mut atom_serials = HashSet::new();
    let mut reserved_serials = HashSet::new();
    let mut chains = HashSet::new();
    let mut residues = HashSet::new();
    for line in receptor.lines() {
        if line.starts_with("ENDMDL") || line.trim_end() == "END" {
            break;
        }
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let serial = line.get(6..11).ok_or("Short receptor PDB atom record")?;
            atom_serials.insert(serial);
            reserved_serials.insert(serial);
            if let Some(residue) = line.get(21..27) {
                chains.insert(residue.as_bytes()[0]);
                residues.insert(residue);
            }
        } else if line.starts_with("TER") {
            if let Some(serial) = line.get(6..11) {
                reserved_serials.insert(serial);
            }
        } else if !["CRYST1", "HELIX ", "SHEET "].iter().any(|tag| line.starts_with(tag)) {
            continue;
        }
        writeln!(pdb, "{line}").unwrap();
    }

    let chain = b"LZYXWVUTSRQPONMKJIHGFEDCBA0123456789abcdefghijklmnopqrstuvwxyz"
        .iter()
        .copied()
        .find(|id| !chains.contains(id))
        .unwrap_or(b'L') as char;
    let residue = (1..=9999)
        .find(|id| !residues.contains(format!("{chain}{id:4} ").as_str()))
        .ok_or("No residue number available for the Top1 ligand")?;

    let serials: Vec<String> = (1..=99_999)
        .map(|index| format!("{index:5}"))
        .filter(|id| !reserved_serials.contains(id.as_str()))
        .take(ligand.atoms.len())
        .collect();
    if serials.len() != ligand.atoms.len() {
        return Err("PDB atom serial limit exceeded for the Top1 complex".into());
    }
    // Atom names are unique within LIG. Explicit bonds come from the same SDF as rank 1.
    for (index, (atom, serial)) in ligand.atoms.iter().zip(&serials).enumerate() {
        let element = atom.symbol.to_ascii_uppercase();
        let name = if element.len() == 1 {
            format!(" {element}{:<2}", index + 1)
        } else if index < 99 {
            format!("{element}{:<2}", index + 1)
        } else {
            format!("X{:03}", index + 1)
        };
        let name = if name.len() == 4 { name } else { format!("{element}{:03}", index + 1) };
        let [x, y, z] = atom.xyz;
        let xyz = format!("{x:8.3}{y:8.3}{z:8.3}");
        if xyz.len() != 24 || atom.xyz.iter().any(|value| !value.is_finite()) {
            return Err("Top1 pose coordinates exceed PDB field width".into());
        }
        let charge = match atom.charge {
            -9..=-1 => format!("{}-", -atom.charge),
            1..=9 => format!("{}+", atom.charge),
            _ => "  ".into(),
        };
        writeln!(
            pdb,
            "HETATM{serial} {name} LIG {chain}{residue:4}    {xyz}  1.00  0.00          {element:>2}{charge}"
        )
        .unwrap();
    }

    for line in receptor.lines().filter_map(|line| line.strip_prefix("CONECT")) {
        let fields = line.trim_end().as_bytes().chunks_exact(5);
        if !fields.clone().remainder().is_empty()
            || !fields.clone().all(|field| {
                std::str::from_utf8(field).is_ok_and(|serial| atom_serials.contains(serial))
            })
        {
            continue;
        }
        writeln!(pdb, "CONECT{line}").unwrap();
    }
    let mut neighbors = vec![Vec::new(); serials.len()];
    for bond in &ligand.bonds {
        let repeats = if matches!(bond.order, 2 | 3) { bond.order } else { 1 };
        for _ in 0..repeats {
            neighbors[bond.a].push(&serials[bond.b]);
            neighbors[bond.b].push(&serials[bond.a]);
        }
    }
    for (serial, adjacent) in serials.iter().zip(neighbors) {
        for row in adjacent.chunks(4) {
            write!(pdb, "CONECT{serial}").unwrap();
            for target in row {
                pdb.push_str(target);
            }
            pdb.push('\n');
        }
    }
    pdb.push_str("END\n");
    Ok(pdb)
}
