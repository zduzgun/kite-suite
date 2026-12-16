//! Pure-Rust MDL SDfile (`.sdf` / `.mol`, V2000 and V3000) ligand library parser.

use std::collections::BTreeMap;
use std::path::Path;

use kite_proto::LigandFormat;

use super::{
    compute_formula_and_mw, fnv1a_hex_bytes, has_non_planar_3d_coords, normalize_element_symbol,
    sanitize_identifier, ParsedLigand,
};
use crate::{CanonicalAtomId, CoreError, ParsedAtom};

struct RawSdfAtom {
    x: f64,
    y: f64,
    z: f64,
    elem: String,
}

fn parse_v2000_counts(line: &str) -> Result<(usize, usize), String> {
    if let (Some(a_slice), Some(b_slice)) = (line.get(0..3), line.get(3..6)) {
        if let (Ok(na), Ok(nb)) = (
            a_slice.trim().parse::<usize>(),
            b_slice.trim().parse::<usize>(),
        ) {
            return Ok((na, nb));
        }
    }

    let mut parts = line.split_whitespace();
    let na = parts
        .next()
        .ok_or_else(|| "missing atom count in V2000 counts line".to_string())?
        .parse::<usize>()
        .map_err(|_| format!("invalid atom count in V2000 counts line: {line:?}"))?;
    let nb = parts
        .next()
        .ok_or_else(|| "missing bond count in V2000 counts line".to_string())?
        .parse::<usize>()
        .map_err(|_| format!("invalid bond count in V2000 counts line: {line:?}"))?;
    Ok((na, nb))
}

fn parse_v2000_atom_line(line: &str, idx: usize) -> Result<RawSdfAtom, String> {
    if let (Some(xs), Some(ys), Some(zs), Some(es)) = (
        line.get(0..10),
        line.get(10..20),
        line.get(20..30),
        line.get(31..34),
    ) {
        if let (Ok(x), Ok(y), Ok(z)) = (
            xs.trim().parse::<f64>(),
            ys.trim().parse::<f64>(),
            zs.trim().parse::<f64>(),
        ) {
            let raw_elem = es.trim();
            if !raw_elem.is_empty() {
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err(format!("non-finite coordinates at V2000 atom {}", idx + 1));
                }
                return Ok(RawSdfAtom {
                    x,
                    y,
                    z,
                    elem: normalize_element_symbol(raw_elem),
                });
            }
        }
    }

    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 4 {
        return Err(format!("malformed V2000 atom line {}: {line:?}", idx + 1));
    }
    let x = parts[0]
        .parse::<f64>()
        .map_err(|_| format!("invalid X coordinate at V2000 atom {}", idx + 1))?;
    let y = parts[1]
        .parse::<f64>()
        .map_err(|_| format!("invalid Y coordinate at V2000 atom {}", idx + 1))?;
    let z = parts[2]
        .parse::<f64>()
        .map_err(|_| format!("invalid Z coordinate at V2000 atom {}", idx + 1))?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(format!("non-finite coordinates at V2000 atom {}", idx + 1));
    }
    let raw_elem = parts[3].trim();
    if raw_elem.is_empty() {
        return Err(format!("missing element symbol at V2000 atom {}", idx + 1));
    }
    Ok(RawSdfAtom {
        x,
        y,
        z,
        elem: normalize_element_symbol(raw_elem),
    })
}

fn parse_v2000_bond_line(line: &str, atom_count: usize, idx: usize) -> Result<(usize, usize, u8), String> {
    let parsed = if let (Some(s1), Some(s2)) = (line.get(0..3), line.get(3..6)) {
        match (s1.trim().parse::<usize>(), s2.trim().parse::<usize>()) {
            (Ok(a1), Ok(a2)) => Some((
                a1,
                a2,
                line.get(6..9)
                    .and_then(|s| s.trim().parse::<u8>().ok())
                    .unwrap_or(1),
            )),
            _ => None,
        }
    } else {
        None
    };

    let (a1, a2, order) = if let Some(triple) = parsed {
        triple
    } else {
        let mut parts = line.split_whitespace();
        let a1 = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| format!("malformed V2000 bond line {}", idx + 1))?;
        let a2 = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| format!("malformed V2000 bond line {}", idx + 1))?;
        let order = parts
            .next()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(1);
        (a1, a2, order)
    };

    if a1 == 0 || a1 > atom_count || a2 == 0 || a2 > atom_count {
        return Err(format!(
            "V2000 bond {} references out-of-range atom ({a1}, {a2}) for {atom_count} atoms",
            idx + 1
        ));
    }
    let clean_order = match order {
        1..=4 => order,
        _ => 1,
    };
    Ok((a1 - 1, a2 - 1, clean_order))
}

type ParsedSdfBlock = (Vec<RawSdfAtom>, Vec<(usize, usize, u8)>, usize);

fn parse_v2000_block(lines: &[&str]) -> Result<ParsedSdfBlock, String> {
    let (atom_count, bond_count) = parse_v2000_counts(lines[3])?;
    if atom_count == 0 {
        return Err("V2000 record has 0 atoms".to_string());
    }
    let needed = 4 + atom_count + bond_count;
    if lines.len() < needed {
        return Err(format!(
            "truncated V2000 block: expected at least {needed} lines, got {}",
            lines.len()
        ));
    }

    let mut raw_atoms = Vec::with_capacity(atom_count);
    for i in 0..atom_count {
        raw_atoms.push(parse_v2000_atom_line(lines[4 + i], i)?);
    }

    let mut raw_bonds = Vec::with_capacity(bond_count);
    for i in 0..bond_count {
        raw_bonds.push(parse_v2000_bond_line(lines[4 + atom_count + i], atom_count, i)?);
    }

    let mut prop_start = needed;
    while prop_start < lines.len() {
        let t = lines[prop_start].trim_start();
        if t.starts_with('>') {
            break;
        }
        if t.starts_with("M  END") {
            prop_start += 1;
            break;
        }
        prop_start += 1;
    }

    Ok((raw_atoms, raw_bonds, prop_start))
}

fn parse_v3000_block(lines: &[&str]) -> Result<ParsedSdfBlock, String> {
    let mut logical_lines: Vec<String> = Vec::new();
    let mut pending = String::new();
    let mut prop_start = lines.len();

    for (idx, &raw_line) in lines.iter().enumerate().skip(4) {
        let trimmed_start = raw_line.trim_start();
        if trimmed_start.starts_with("M  END") {
            prop_start = idx + 1;
            break;
        }
        if trimmed_start.starts_with('>') {
            prop_start = idx;
            break;
        }
        if let Some(rest) = raw_line.strip_prefix("M  V30 ") {
            let trimmed_end = rest.trim_end();
            if let Some(without_hyphen) = trimmed_end.strip_suffix('-') {
                pending.push_str(without_hyphen);
            } else {
                pending.push_str(trimmed_end);
                logical_lines.push(std::mem::take(&mut pending));
            }
        }
    }
    if !pending.is_empty() {
        logical_lines.push(pending);
    }

    let mut in_atom = false;
    let mut in_bond = false;
    let mut raw_atoms: Vec<RawSdfAtom> = Vec::new();
    let mut id_to_orig: BTreeMap<i64, usize> = BTreeMap::new();
    let mut raw_bonds: Vec<(usize, usize, u8)> = Vec::new();

    for stmt in &logical_lines {
        let s = stmt.trim();
        if s.is_empty() {
            continue;
        }
        if s.eq_ignore_ascii_case("BEGIN ATOM") {
            in_atom = true;
            in_bond = false;
            continue;
        }
        if s.eq_ignore_ascii_case("END ATOM") {
            in_atom = false;
            continue;
        }
        if s.eq_ignore_ascii_case("BEGIN BOND") {
            in_bond = true;
            in_atom = false;
            continue;
        }
        if s.eq_ignore_ascii_case("END BOND") {
            in_bond = false;
            continue;
        }

        if in_atom {
            let parts: Vec<&str> = s.split_whitespace().collect();
            if parts.len() < 5 {
                return Err(format!("malformed V3000 atom entry: {s:?}"));
            }
            let atom_id = parts[0]
                .parse::<i64>()
                .map_err(|_| format!("invalid V3000 atom ID in: {s:?}"))?;
            let raw_elem = parts[1].trim_matches('"').trim();
            if raw_elem.is_empty() {
                return Err(format!("missing V3000 element symbol in: {s:?}"));
            }
            let x = parts[2]
                .parse::<f64>()
                .map_err(|_| format!("invalid V3000 X coordinate in: {s:?}"))?;
            let y = parts[3]
                .parse::<f64>()
                .map_err(|_| format!("invalid V3000 Y coordinate in: {s:?}"))?;
            let z = parts[4]
                .parse::<f64>()
                .map_err(|_| format!("invalid V3000 Z coordinate in: {s:?}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(format!("non-finite V3000 coordinates for atom {atom_id}"));
            }
            let orig_idx = raw_atoms.len();
            if id_to_orig.insert(atom_id, orig_idx).is_some() {
                return Err(format!("duplicate V3000 atom ID {atom_id}"));
            }
            raw_atoms.push(RawSdfAtom {
                x,
                y,
                z,
                elem: normalize_element_symbol(raw_elem),
            });
        } else if in_bond {
            let parts: Vec<&str> = s.split_whitespace().collect();
            if parts.len() < 4 {
                return Err(format!("malformed V3000 bond entry: {s:?}"));
            }
            let bond_type = parts[1].parse::<u8>().unwrap_or(1);
            let clean_order = match bond_type {
                1..=4 => bond_type,
                _ => 1,
            };
            let a1_id = parts[2]
                .parse::<i64>()
                .map_err(|_| format!("invalid V3000 bond origin atom in: {s:?}"))?;
            let a2_id = parts[3]
                .parse::<i64>()
                .map_err(|_| format!("invalid V3000 bond target atom in: {s:?}"))?;
            let Some(&u) = id_to_orig.get(&a1_id) else {
                return Err(format!("V3000 bond references unknown atom ID {a1_id}"));
            };
            let Some(&v) = id_to_orig.get(&a2_id) else {
                return Err(format!("V3000 bond references unknown atom ID {a2_id}"));
            };
            raw_bonds.push((u, v, clean_order));
        }
    }

    if raw_atoms.is_empty() {
        return Err("V3000 record has 0 atoms".to_string());
    }

    Ok((raw_atoms, raw_bonds, prop_start))
}

fn parse_sd_tag_name(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix('>')?;
    let start = rest.find('<')?;
    let after = &rest[start + 1..];
    let end = after.find('>')?;
    let tag = after[..end].trim();
    if tag.is_empty() {
        None
    } else {
        Some(tag.to_string())
    }
}

fn parse_sd_properties(lines: &[&str]) -> BTreeMap<String, String> {
    let mut props = BTreeMap::new();
    let mut i = 0usize;
    while i < lines.len() {
        if let Some(tag) = parse_sd_tag_name(lines[i]) {
            i += 1;
            let mut value_lines = Vec::new();
            while i < lines.len() {
                let l = lines[i];
                if l.trim().is_empty() || parse_sd_tag_name(l).is_some() {
                    break;
                }
                value_lines.push(l.trim_end());
                i += 1;
            }
            props.insert(tag, value_lines.join("\n").trim().to_string());
        } else {
            i += 1;
        }
    }
    props
}

fn build_parsed_ligand_from_raw(
    name: String,
    format: LigandFormat,
    raw_atoms: Vec<RawSdfAtom>,
    raw_bonds: Vec<(usize, usize, u8)>,
    properties: BTreeMap<String, String>,
    fnv1a_hex: String,
) -> Result<ParsedLigand, String> {
    let mut orig_to_heavy: Vec<Option<usize>> = Vec::with_capacity(raw_atoms.len());
    let mut atoms: Vec<ParsedAtom> = Vec::new();
    let mut explicit_h: Vec<[f64; 3]> = Vec::new();
    let mut elem_counters: BTreeMap<String, usize> = BTreeMap::new();

    for raw in raw_atoms {
        if raw.elem == "H" || raw.elem == "D" {
            explicit_h.push([raw.x, raw.y, raw.z]);
            orig_to_heavy.push(None);
        } else {
            let count = elem_counters.entry(raw.elem.clone()).or_insert(0);
            *count += 1;
            let atom_name = format!("{}{}", raw.elem, *count);
            let heavy_idx = atoms.len();
            atoms.push(ParsedAtom {
                id: CanonicalAtomId {
                    model: 1,
                    chain: "L".to_string(),
                    res_seq: 1,
                    ins_code: ' ',
                    res_name: "LIG".to_string(),
                    atom_name,
                    alt_loc: ' ',
                },
                serial: (heavy_idx + 1) as i32,
                x: raw.x as f32,
                y: raw.y as f32,
                z: raw.z as f32,
                elem: raw.elem,
                is_hetatm: true,
            });
            orig_to_heavy.push(Some(heavy_idx));
        }
    }

    if atoms.is_empty() {
        return Err("ligand contains no heavy atoms".to_string());
    }

    let mut bond_map: BTreeMap<(usize, usize), u8> = BTreeMap::new();
    for (a1, a2, ord) in raw_bonds {
        if let (Some(u), Some(v)) = (
            orig_to_heavy.get(a1).copied().flatten(),
            orig_to_heavy.get(a2).copied().flatten(),
        ) {
            if u != v {
                let key = (u.min(v), u.max(v));
                bond_map
                    .entry(key)
                    .and_modify(|prev| *prev = (*prev).max(ord))
                    .or_insert(ord);
            }
        }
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

    let rotatable_bonds = crate::apex::prep::count_rotatable_bonds(&atoms, &bonds);
    let (formula, molecular_weight) = compute_formula_and_mw(&atoms, explicit_h.len());
    let has_3d_coords = has_non_planar_3d_coords(&atoms);
    let total_atom_count = atoms.len() + explicit_h.len();

    Ok(ParsedLigand {
        name,
        format,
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
        properties,
    })
}

fn parse_single_sdf_record(
    lines: &[&str],
    record_idx: usize,
    stem: &str,
) -> Result<ParsedLigand, String> {
    if lines.len() < 4 {
        return Err(format!(
            "record has fewer than 4 header/counts lines (got {})",
            lines.len()
        ));
    }

    let raw_name = lines[0].trim();
    let name = if raw_name.is_empty() {
        format!("{stem}_{record_idx}")
    } else {
        raw_name.to_string()
    };

    let is_v3000 = lines[3].to_ascii_uppercase().contains("V3000");
    let (raw_atoms, raw_bonds, prop_start) = if is_v3000 {
        parse_v3000_block(lines)?
    } else {
        parse_v2000_block(lines)?
    };

    let properties = if prop_start < lines.len() {
        parse_sd_properties(&lines[prop_start..])
    } else {
        BTreeMap::new()
    };

    let record_text = lines.join("\n");
    let fnv1a_hex = fnv1a_hex_bytes(record_text.as_bytes());

    build_parsed_ligand_from_raw(
        name,
        LigandFormat::Sdf,
        raw_atoms,
        raw_bonds,
        properties,
        fnv1a_hex,
    )
}

/// Parses one or more SDF V2000/V3000 records from `content`.
pub fn parse_sdf_library(
    source_file: &str,
    content: &str,
) -> Result<(Vec<ParsedLigand>, Vec<String>), CoreError> {
    let raw_stem = Path::new(source_file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lig");
    let stem = sanitize_identifier(raw_stem, "lig", 32);

    let mut record_chunks: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim() == "$$$$" {
            if !current.iter().all(|l| l.trim().is_empty()) {
                record_chunks.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        } else {
            current.push(line);
        }
    }
    if !current.iter().all(|l| l.trim().is_empty()) {
        record_chunks.push(current);
    }

    let mut ligands = Vec::new();
    let mut skipped = Vec::new();

    for (idx, chunk) in record_chunks.iter().enumerate() {
        let rec_num = idx + 1;
        match parse_single_sdf_record(chunk, rec_num, &stem) {
            Ok(lig) => ligands.push(lig),
            Err(reason) => {
                let label = chunk
                    .first()
                    .map(|l| l.trim())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("unnamed");
                skipped.push(format!("SDF record #{rec_num} ({label}): {reason}"));
            }
        }
    }

    if ligands.is_empty() {
        let detail = if skipped.is_empty() {
            "SDF input contains no molecule records".to_string()
        } else {
            skipped.join("; ")
        };
        return Err(CoreError::Parse {
            id: source_file.to_string(),
            reason: format!("no valid SDF ligands found ({detail})"),
        });
    }

    Ok((ligands, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_v2000_fixed_width_100_plus_atoms() {
        let mut sdf = String::from("BigMol\n  KITE\n\n100 99  0  0  0  0  0  0  0  0999 V2000\n");
        for i in 0..100 {
            let x = (i as f64) * 1.5;
            let y = if i % 2 == 0 { 0.0 } else { 0.5 };
            let z = if i % 3 == 0 { 0.3 } else { -0.2 };
            sdf.push_str(&format!(
                "{x:10.4}{y:10.4}{z:10.4} C   0  0  0  0  0  0  0  0  0  0  0  0\n"
            ));
        }
        for i in 1..100 {
            sdf.push_str(&format!("{i:3}{:3}  1  0  0  0  0\n", i + 1));
        }
        sdf.push_str("M  END\n$$$$\n");

        let (ligs, skipped) = parse_sdf_library("big.sdf", &sdf).unwrap();
        assert!(skipped.is_empty());
        assert_eq!(ligs.len(), 1);
        assert_eq!(ligs[0].atoms.len(), 100);
        assert_eq!(ligs[0].bonds.len(), 99);
        assert_eq!(ligs[0].formula, "C100");
        assert!(ligs[0].has_3d_coords);
    }

    #[test]
    fn parses_v3000_with_line_continuation() {
        let sdf = "\
ContMol
  KITE

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 3 2 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0.0000 0.0000 -
M  V30 0.0000 0
M  V30 2 O 1.4000 0.2000 0.5000 0
M  V30 3 H -0.5000 0.8000 0.1000 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";
        let (ligs, skipped) = parse_sdf_library("cont.mol", sdf).unwrap();
        assert!(skipped.is_empty());
        assert_eq!(ligs.len(), 1);
        assert_eq!(ligs[0].atoms.len(), 2);
        assert_eq!(ligs[0].explicit_h.len(), 1);
        assert_eq!(ligs[0].bonds, vec![(0, 1)]);
        assert_eq!(ligs[0].formula, "CHO");
    }
}
