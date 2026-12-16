//! Pure-Rust Tripos MOL2 (`.mol2`) ligand library parser.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use kite_proto::LigandFormat;

use super::{
    compute_formula_and_mw, fnv1a_hex_bytes, has_non_planar_3d_coords, normalize_element_symbol,
    sanitize_identifier, ParsedLigand,
};
use crate::{CanonicalAtomId, CoreError, ParsedAtom};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mol2Section {
    Molecule,
    Atom,
    Bond,
    Other,
}

fn parse_mol2_atom_fields(parts: &[&str]) -> Option<(i64, Option<String>, f64, f64, f64, String)> {
    if parts.len() >= 6 {
        if let (Ok(id), Ok(x), Ok(y), Ok(z)) = (
            parts[0].parse::<i64>(),
            parts[2].parse::<f64>(),
            parts[3].parse::<f64>(),
            parts[4].parse::<f64>(),
        ) {
            return Some((
                id,
                Some(parts[1].trim().to_string()),
                x,
                y,
                z,
                parts[5].trim().to_string(),
            ));
        }
    }
    if parts.len() >= 5 {
        if let (Ok(id), Ok(x), Ok(y), Ok(z)) = (
            parts[0].parse::<i64>(),
            parts[1].parse::<f64>(),
            parts[2].parse::<f64>(),
            parts[3].parse::<f64>(),
        ) {
            return Some((id, None, x, y, z, parts[4].trim().to_string()));
        }
    }
    None
}

fn parse_single_mol2_block(
    lines: &[&str],
    record_idx: usize,
    stem: &str,
) -> Result<ParsedLigand, String> {
    let mut section = Mol2Section::Molecule;
    let mut mol_name: Option<String> = None;
    let mut seen_mol_header_line = false;

    let mut atoms: Vec<ParsedAtom> = Vec::new();
    let mut explicit_h: Vec<[f64; 3]> = Vec::new();
    let mut id_to_heavy: BTreeMap<i64, Option<usize>> = BTreeMap::new();
    let mut elem_counters: BTreeMap<String, usize> = BTreeMap::new();
    let mut used_atom_names: BTreeSet<String> = BTreeSet::new();
    let mut bond_map: BTreeMap<(usize, usize), u8> = BTreeMap::new();

    for &raw_line in lines.iter().skip(1) {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            if section == Mol2Section::Molecule && !seen_mol_header_line && trimmed.is_empty() {
                seen_mol_header_line = true;
            }
            continue;
        }

        if let Some(tag) = trimmed.strip_prefix("@<TRIPOS>") {
            section = match tag.trim().to_ascii_uppercase().as_str() {
                "MOLECULE" => Mol2Section::Molecule,
                "ATOM" => Mol2Section::Atom,
                "BOND" => Mol2Section::Bond,
                _ => Mol2Section::Other,
            };
            continue;
        }

        match section {
            Mol2Section::Molecule => {
                if !seen_mol_header_line {
                    seen_mol_header_line = true;
                    if trimmed != "****" {
                        mol_name = Some(trimmed.to_string());
                    }
                }
            }
            Mol2Section::Atom => {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                let Some((atom_id, raw_name, x, y, z, atom_type)) = parse_mol2_atom_fields(&parts)
                else {
                    return Err(format!("malformed @<TRIPOS>ATOM line: {trimmed:?}"));
                };
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err(format!("non-finite coordinates for MOL2 atom {atom_id}"));
                }
                if id_to_heavy.contains_key(&atom_id) {
                    return Err(format!("duplicate MOL2 atom ID {atom_id}"));
                }

                let base_type = atom_type.split('.').next().unwrap_or("").trim();
                if base_type.is_empty() {
                    return Err(format!("missing SYBYL atom_type for MOL2 atom {atom_id}"));
                }
                if base_type.eq_ignore_ascii_case("DU") || base_type.eq_ignore_ascii_case("LP") {
                    id_to_heavy.insert(atom_id, None);
                    continue;
                }
                if base_type.eq_ignore_ascii_case("H") || base_type.eq_ignore_ascii_case("D") {
                    explicit_h.push([x, y, z]);
                    id_to_heavy.insert(atom_id, None);
                    continue;
                }

                let elem = normalize_element_symbol(base_type);
                let count = elem_counters.entry(elem.clone()).or_insert(0);
                *count += 1;

                let candidate_name = raw_name
                    .filter(|s| !s.is_empty() && s != "*" && !used_atom_names.contains(s))
                    .unwrap_or_else(|| {
                        let mut c = *count;
                        loop {
                            let name = format!("{elem}{c}");
                            if !used_atom_names.contains(&name) {
                                return name;
                            }
                            c += 1;
                        }
                    });
                used_atom_names.insert(candidate_name.clone());

                let heavy_idx = atoms.len();
                atoms.push(ParsedAtom {
                    id: CanonicalAtomId {
                        model: 1,
                        chain: "L".to_string(),
                        res_seq: 1,
                        ins_code: ' ',
                        res_name: "LIG".to_string(),
                        atom_name: candidate_name,
                        alt_loc: ' ',
                    },
                    serial: (heavy_idx + 1) as i32,
                    x: x as f32,
                    y: y as f32,
                    z: z as f32,
                    elem,
                    is_hetatm: true,
                });
                id_to_heavy.insert(atom_id, Some(heavy_idx));
            }
            Mol2Section::Bond => {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() < 4 {
                    return Err(format!("malformed @<TRIPOS>BOND line: {trimmed:?}"));
                }
                let origin_id = parts[1]
                    .parse::<i64>()
                    .map_err(|_| format!("invalid origin atom ID in MOL2 bond: {trimmed:?}"))?;
                let target_id = parts[2]
                    .parse::<i64>()
                    .map_err(|_| format!("invalid target atom ID in MOL2 bond: {trimmed:?}"))?;
                let bond_type = parts[3].trim();
                if bond_type.eq_ignore_ascii_case("nc") {
                    continue;
                }
                let ord = if bond_type == "2" {
                    2
                } else if bond_type == "3" {
                    3
                } else if bond_type.eq_ignore_ascii_case("ar") {
                    4
                } else {
                    1
                };

                let Some(&u_opt) = id_to_heavy.get(&origin_id) else {
                    return Err(format!(
                        "MOL2 bond references unknown origin atom ID {origin_id}"
                    ));
                };
                let Some(&v_opt) = id_to_heavy.get(&target_id) else {
                    return Err(format!(
                        "MOL2 bond references unknown target atom ID {target_id}"
                    ));
                };
                if let (Some(u), Some(v)) = (u_opt, v_opt) {
                    if u != v {
                        let key = (u.min(v), u.max(v));
                        bond_map
                            .entry(key)
                            .and_modify(|prev| *prev = (*prev).max(ord))
                            .or_insert(ord);
                    }
                }
            }
            Mol2Section::Other => {}
        }
    }

    if atoms.is_empty() {
        return Err("MOL2 molecule contains no heavy atoms".to_string());
    }

    let (bonds, raw_orders): (Vec<(usize, usize)>, Vec<u8>) = if bond_map.is_empty() && atoms.len() > 1
    {
        let inferred = crate::apex::prep::build_ligand_bonds(&atoms);
        let len = inferred.len();
        (inferred, vec![1u8; len])
    } else {
        bond_map.into_iter().unzip()
    };
    let bond_orders = super::kekulize_bond_orders(&atoms, &bonds, &raw_orders);

    let name = mol_name.unwrap_or_else(|| format!("{stem}_{record_idx}"));
    let rotatable_bonds = crate::apex::prep::count_rotatable_bonds(&atoms, &bonds);
    let (formula, molecular_weight) = compute_formula_and_mw(&atoms, explicit_h.len());
    let has_3d_coords = has_non_planar_3d_coords(&atoms);
    let total_atom_count = atoms.len() + explicit_h.len();
    let fnv1a_hex = fnv1a_hex_bytes(lines.join("\n").as_bytes());

    Ok(ParsedLigand {
        name,
        format: LigandFormat::Mol2,
        atoms,
        bonds,
        bond_orders,
        explicit_h,
        total_atom_count,
        rotatable_bonds,
        molecular_weight,
        formula,
        has_3d_coords,
        fnv1a_hex,
        properties: BTreeMap::new(),
    })
}

/// Parses one or more Tripos MOL2 molecules from `content`.
pub fn parse_mol2_library(
    source_file: &str,
    content: &str,
) -> Result<(Vec<ParsedLigand>, Vec<String>), CoreError> {
    let raw_stem = Path::new(source_file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lig");
    let stem = sanitize_identifier(raw_stem, "lig", 32);

    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut current: Option<Vec<&str>> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().eq_ignore_ascii_case("@<TRIPOS>MOLECULE") {
            if let Some(prev) = current.take() {
                blocks.push(prev);
            }
            current = Some(vec![line]);
        } else if let Some(ref mut buf) = current {
            buf.push(line);
        }
    }
    if let Some(last) = current {
        blocks.push(last);
    }

    if blocks.is_empty() {
        return Err(CoreError::Parse {
            id: source_file.to_string(),
            reason: "MOL2 input contains no @<TRIPOS>MOLECULE sections".to_string(),
        });
    }

    let mut ligands = Vec::new();
    let mut skipped = Vec::new();

    for (idx, block) in blocks.iter().enumerate() {
        let rec_num = idx + 1;
        match parse_single_mol2_block(block, rec_num, &stem) {
            Ok(lig) => ligands.push(lig),
            Err(reason) => {
                let label = block
                    .iter()
                    .skip(1)
                    .map(|l| l.trim())
                    .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("@<TRIPOS>"))
                    .unwrap_or("unnamed");
                skipped.push(format!("MOL2 record #{rec_num} ({label}): {reason}"));
            }
        }
    }

    if ligands.is_empty() {
        return Err(CoreError::Parse {
            id: source_file.to_string(),
            reason: format!("no valid MOL2 ligands found ({})", skipped.join("; ")),
        });
    }

    Ok((ligands, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_dummy_and_lone_pair_atoms_and_remaps_arbitrary_atom_ids() {
        let mol2 = "\
@<TRIPOS>MOLECULE
RemapTest
 4 3 1
SMALL
NO_CHARGES

@<TRIPOS>ATOM
 10 C1 0.0 0.0 0.0 C.ar 1 LIG 0.0
 25 N1 1.35 0.1 0.4 N.am 1 LIG 0.0
 30 LP1 1.80 0.1 0.4 LP 1 LIG 0.0
 42 H1 -0.6 0.8 0.2 H 1 LIG 0.0
@<TRIPOS>BOND
 1 10 25 am
 2 25 30 1
 3 10 42 1
";
        let (ligs, skipped) = parse_mol2_library("test.mol2", mol2).unwrap();
        assert!(skipped.is_empty());
        assert_eq!(ligs.len(), 1);
        assert_eq!(ligs[0].name, "RemapTest");
        assert_eq!(ligs[0].atoms.len(), 2);
        assert_eq!(ligs[0].explicit_h.len(), 1);
        assert_eq!(ligs[0].bonds, vec![(0, 1)]);
        assert_eq!(ligs[0].formula, "CHN");
    }
}
