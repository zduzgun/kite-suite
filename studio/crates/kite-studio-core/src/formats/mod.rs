//! Pure-Rust molecular file format detection and parsing (`.pdb`, `.cif`, `.sdf`, `.mol2`).

pub mod cif;
pub mod mol2;
pub mod sdf;

use std::collections::{BTreeMap, BTreeSet};

use kite_proto::{LigandFormat, ReceptorFormat};
use serde::{Deserialize, Serialize};

use crate::{
    byte_char_or_space, detect_cofactor_symbol, fnv1a32, is_metal_element,
    is_solvent_or_buffer_res, parse_pdb_text, slice_ascii, CanonicalAtomId, CoreError, ParsedAtom,
    ParsedComplex,
};

/// Crystallographic water atom in receptor-centered coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuxWaterAtom {
    pub model: u16,
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: char,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub atom_name: String,
}

/// Non-polymer HETATM (metal or cofactor) in receptor-centered coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuxHetAtom {
    pub model: u16,
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: char,
    pub serial: i32,
    pub res_name: String,
    pub atom_name: String,
    pub elem: String,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// Auxiliary receptor records needed for prep, metal coordination, and interaction checks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReceptorAuxData {
    pub waters: Vec<AuxWaterAtom>,
    pub cofactor_atoms: Vec<AuxHetAtom>,
    pub metal_atoms: Vec<AuxHetAtom>,
    pub metal_cofactor_labels: Vec<String>,
    pub explicit_ligand_h: Vec<[f64; 3]>,
}

/// Parsed small-molecule ligand entry from `.sdf` or `.mol2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedLigand {
    pub name: String,
    pub format: LigandFormat,
    pub atoms: Vec<ParsedAtom>,
    pub bonds: Vec<(usize, usize)>,
    #[serde(default)]
    pub bond_orders: Vec<u8>,
    pub explicit_h: Vec<[f64; 3]>,
    pub total_atom_count: usize,
    pub rotatable_bonds: usize,
    pub molecular_weight: f32,
    pub formula: String,
    pub has_3d_coords: bool,
    pub fnv1a_hex: String,
    pub properties: BTreeMap<String, String>,
}

/// Converts raw bond orders (`1..=3` explicit, `4` aromatic) into valid Kekule `1..=3` bond orders.
pub fn kekulize_bond_orders(
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
    raw_orders: &[u8],
) -> Vec<u8> {
    let n = atoms.len();
    let mut deg = vec![0i32; n];
    for &(u, v) in bonds {
        if u < n && v < n {
            deg[u] += 1;
            deg[v] += 1;
        }
    }

    let mut orders = vec![1u8; bonds.len()];
    let mut aromatic_edges = Vec::new();
    for (bi, &(u, v)) in bonds.iter().enumerate() {
        let raw = raw_orders.get(bi).copied().unwrap_or(1);
        if raw == 4 {
            orders[bi] = 1;
            if u < n && v < n && u != v {
                aromatic_edges.push((bi, u, v));
            }
        } else {
            orders[bi] = raw.clamp(1, 3);
        }
    }

    if aromatic_edges.is_empty() {
        return orders;
    }

    let mut max_val = vec![4i32; n];
    for (i, atom) in atoms.iter().enumerate() {
        max_val[i] = match atom.elem.as_str() {
            "C" => 4,
            "N" => 3,
            "O" => 2,
            "S" => if deg[i] > 2 { 6 } else { 2 },
            "P" => if deg[i] > 3 { 5 } else { 3 },
            "F" | "CL" | "BR" | "I" => 1,
            _ => 4,
        };
    }

    let mut used_val = vec![0i32; n];
    for (bi, &(u, v)) in bonds.iter().enumerate() {
        if u < n && v < n {
            let ord = i32::from(orders[bi]);
            used_val[u] += ord;
            used_val[v] += ord;
        }
    }

    // Build adjacency over aromatic candidate vertices that still have spare valence >= 1.
    let mut eligible: Vec<bool> = (0..n).map(|i| used_val[i] < max_val[i]).collect();
    // Prefer carbon-carbon / C-N aromatic bonds first via greedy + augmenting-path matching.
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for &(bi, u, v) in &aromatic_edges {
        if eligible[u] && eligible[v] {
            adj[u].push((v, bi));
            adj[v].push((u, bi));
        }
    }

    let mut mate: Vec<Option<(usize, usize)>> = vec![None; n];
    for u in 0..n {
        if !eligible[u] || mate[u].is_some() {
            continue;
        }
        // BFS/DFS alternating path to maximize matched aromatic double bonds (handles odd cycles cleanly too via simple alternating paths).
        let mut visited = vec![false; n];
        fn try_augment(
            u: usize,
            adj: &[Vec<(usize, usize)>],
            mate: &mut [Option<(usize, usize)>],
            visited: &mut [bool],
        ) -> bool {
            visited[u] = true;
            for &(v, bi) in &adj[u] {
                if let Some((w, _)) = mate[v] {
                    if !visited[w] && try_augment(w, adj, mate, visited) {
                        mate[u] = Some((v, bi));
                        mate[v] = Some((u, bi));
                        return true;
                    }
                } else {
                    mate[u] = Some((v, bi));
                    mate[v] = Some((u, bi));
                    return true;
                }
            }
            false
        }
        let _ = try_augment(u, &adj, &mut mate, &mut visited);
        if mate[u].is_none() {
            eligible[u] = false;
        }
    }

    for &(bi, u, v) in &aromatic_edges {
        if matches!(mate[u], Some((mv, mbi)) if mv == v && mbi == bi)
            && used_val[u] < max_val[u]
            && used_val[v] < max_val[v]
        {
            orders[bi] = 2;
            used_val[u] += 1;
            used_val[v] += 1;
        }
    }

    orders
}

/// Converts [`ReceptorAuxData`] metal atoms into [`ParsedAtom`] entries for interaction analysis.
pub fn aux_metals_to_parsed_atoms(aux: &ReceptorAuxData) -> Vec<ParsedAtom> {
    aux.metal_atoms
        .iter()
        .map(|m| ParsedAtom {
            id: CanonicalAtomId {
                model: m.model,
                chain: m.chain.clone(),
                res_seq: m.res_seq,
                ins_code: m.ins_code,
                res_name: m.res_name.clone(),
                atom_name: m.atom_name.clone(),
                alt_loc: ' ',
            },
            serial: m.serial,
            x: m.x as f32,
            y: m.y as f32,
            z: m.z as f32,
            elem: m.elem.clone(),
            is_hetatm: true,
        })
        .collect()
}

/// Detects receptor format from filename extension or text markers.
pub fn detect_receptor_format(
    filename: &str,
    content: &str,
    explicit: Option<ReceptorFormat>,
) -> Result<ReceptorFormat, CoreError> {
    if let Some(fmt) = explicit {
        return Ok(fmt);
    }
    let lower = filename.trim().to_ascii_lowercase();
    if lower.ends_with(".cif") || lower.ends_with(".mmcif") {
        return Ok(ReceptorFormat::Mmcif);
    }
    if lower.ends_with(".pdb") || lower.ends_with(".ent") {
        return Ok(ReceptorFormat::Pdb);
    }
    if let Some((_, ext)) = lower.rsplit_once('.') {
        if !ext.is_empty() && !matches!(ext, "txt") {
            return Err(CoreError::UnsupportedFormat(format!(
                "unsupported receptor file extension '.{ext}' in {filename:?}; expected .pdb, .cif, or .mmcif"
            )));
        }
    }
    let trimmed = content.trim_start();
    if trimmed.starts_with("data_") || content.contains("_atom_site.") {
        return Ok(ReceptorFormat::Mmcif);
    }
    if content.lines().any(|l| {
        let rec = l.get(0..6).unwrap_or("").trim();
        matches!(rec, "ATOM" | "HETATM" | "HEADER" | "TITLE")
    }) {
        return Ok(ReceptorFormat::Pdb);
    }
    Err(CoreError::UnsupportedFormat(format!(
        "could not determine receptor format for {filename:?}; expected .pdb or .cif/.mmcif"
    )))
}

/// Detects ligand library format from filename extension or content markers.
pub fn detect_ligand_format(
    filename: &str,
    content: &str,
    explicit: Option<LigandFormat>,
) -> Result<LigandFormat, CoreError> {
    if let Some(fmt) = explicit {
        return Ok(fmt);
    }
    let lower = filename.trim().to_ascii_lowercase();
    if lower.ends_with(".sdf") || lower.ends_with(".sd") || lower.ends_with(".mol") {
        return Ok(LigandFormat::Sdf);
    }
    if lower.ends_with(".mol2") {
        return Ok(LigandFormat::Mol2);
    }
    if let Some((_, ext)) = lower.rsplit_once('.') {
        if !ext.is_empty() && !matches!(ext, "txt") {
            return Err(CoreError::UnsupportedFormat(format!(
                "unsupported ligand file extension '.{ext}' in {filename:?}; expected .sdf or .mol2"
            )));
        }
    }
    if content.contains("@<TRIPOS>MOLECULE") {
        return Ok(LigandFormat::Mol2);
    }
    if content.contains("V2000") || content.contains("V3000") || content.contains("$$$$") {
        return Ok(LigandFormat::Sdf);
    }
    Err(CoreError::UnsupportedFormat(format!(
        "could not determine ligand format for {filename:?}; expected .sdf or .mol2"
    )))
}

/// Extracts [`ReceptorAuxData`] from raw PDB text centered at `centroid`.
pub fn parse_pdb_aux_records(
    pdb_text: &str,
    ligand_res: &str,
    centroid: [f64; 3],
) -> ReceptorAuxData {
    let mut current_model: u16 = 1;
    let mut waters = Vec::new();
    let mut cofactor_atoms = Vec::new();
    let mut metal_atoms = Vec::new();
    let mut cofactors_map: BTreeMap<(String, i32, String), String> = BTreeMap::new();
    let mut explicit_ligand_h = Vec::new();

    for line in pdb_text.lines() {
        let bytes = line.as_bytes();
        let rec = slice_ascii(bytes, 0, 6).trim();
        match rec {
            "MODEL" => {
                if let Ok(m) = slice_ascii(bytes, 6, 14).trim().parse::<u16>() {
                    current_model = m;
                }
            }
            "HETATM" => {
                let alt_loc = byte_char_or_space(bytes, 16);
                if alt_loc != ' ' && alt_loc != 'A' {
                    continue;
                }
                let serial = slice_ascii(bytes, 6, 11).trim().parse::<i32>().unwrap_or(0);
                let atom_name = slice_ascii(bytes, 12, 16).trim().to_string();
                let res_name = slice_ascii(bytes, 17, 20).trim().to_ascii_uppercase();
                let chain_raw = slice_ascii(bytes, 21, 22).trim();
                let chain = if chain_raw.is_empty() {
                    "A".to_string()
                } else {
                    chain_raw.to_string()
                };
                let Ok(res_seq) = slice_ascii(bytes, 22, 26).trim().parse::<i32>() else {
                    continue;
                };
                let ins_code = byte_char_or_space(bytes, 26);
                let (Ok(rx), Ok(ry), Ok(rz)) = (
                    slice_ascii(bytes, 30, 38).trim().parse::<f64>(),
                    slice_ascii(bytes, 38, 46).trim().parse::<f64>(),
                    slice_ascii(bytes, 46, 54).trim().parse::<f64>(),
                ) else {
                    continue;
                };
                let x = rx - centroid[0];
                let y = ry - centroid[1];
                let z = rz - centroid[2];

                let raw_elem = slice_ascii(bytes, 76, 78).trim().to_ascii_uppercase();
                let elem = if !raw_elem.is_empty() {
                    raw_elem
                } else {
                    atom_name
                        .chars()
                        .find(|c| c.is_ascii_alphabetic())
                        .map(|c| c.to_ascii_uppercase().to_string())
                        .unwrap_or_else(|| "C".to_string())
                };

                if !ligand_res.is_empty() && res_name == ligand_res {
                    if elem == "H" || elem == "D" {
                        explicit_ligand_h.push([x, y, z]);
                    }
                    continue;
                }

                if matches!(res_name.as_str(), "HOH" | "WAT" | "DOD") {
                    if elem != "H" && elem != "D" {
                        waters.push(AuxWaterAtom {
                            model: current_model,
                            chain,
                            res_seq,
                            ins_code,
                            x,
                            y,
                            z,
                            atom_name,
                        });
                    }
                    continue;
                }

                if let Some(sym) = detect_cofactor_symbol(&res_name, &elem) {
                    let label = format!("{sym} {chain}:{res_seq}");
                    cofactors_map.insert((chain.clone(), res_seq, sym.to_string()), label);
                }

                if elem == "H" || elem == "D" {
                    continue;
                }

                let is_metal = is_metal_element(&elem)
                    || is_metal_element(&res_name)
                    || (matches!(res_name.as_str(), "HEM" | "HEC")
                        && atom_name.eq_ignore_ascii_case("FE"));

                let norm_elem = if is_metal && !is_metal_element(&elem) {
                    if matches!(res_name.as_str(), "HEM" | "HEC" | "FE2") {
                        "FE".to_string()
                    } else if res_name == "CU1" {
                        "CU".to_string()
                    } else {
                        res_name.clone()
                    }
                } else {
                    elem
                };

                let rec_atom = AuxHetAtom {
                    model: current_model,
                    chain,
                    res_seq,
                    ins_code,
                    serial,
                    res_name: res_name.clone(),
                    atom_name,
                    elem: norm_elem,
                    x,
                    y,
                    z,
                };

                if is_metal {
                    metal_atoms.push(rec_atom);
                } else if matches!(res_name.as_str(), "HEM" | "HEC")
                    || !is_solvent_or_buffer_res(&res_name)
                {
                    cofactor_atoms.push(rec_atom);
                }
            }
            _ => {}
        }
    }

    ReceptorAuxData {
        waters,
        cofactor_atoms,
        metal_atoms,
        metal_cofactor_labels: cofactors_map.into_values().collect(),
        explicit_ligand_h,
    }
}

/// Parses PDB or mmCIF receptor text into [`ParsedComplex`] and [`ReceptorAuxData`].
pub fn parse_receptor_text(
    id: &str,
    content: &str,
    format: ReceptorFormat,
    fnv1a_hex: String,
) -> Result<(ParsedComplex, ReceptorAuxData), CoreError> {
    match format {
        ReceptorFormat::Pdb => {
            let complex = parse_pdb_text(id, content, fnv1a_hex)?;
            if complex.protein_atoms.is_empty() && complex.ligand_atoms.is_empty() {
                return Err(CoreError::Parse {
                    id: id.to_ascii_uppercase(),
                    reason: "PDB file contains no ATOM or HETATM coordinates".to_string(),
                });
            }
            let aux = parse_pdb_aux_records(content, &complex.summary.ligand_res, complex.centroid);
            Ok((complex, aux))
        }
        ReceptorFormat::Mmcif => cif::parse_cif_text(id, content, fnv1a_hex),
    }
}

/// Parses one or more small-molecule ligands from `.sdf` or `.mol2` content.
pub fn parse_ligands_text(
    source_file: &str,
    content: &str,
    format: LigandFormat,
) -> Result<(Vec<ParsedLigand>, Vec<String>), CoreError> {
    match format {
        LigandFormat::Sdf => sdf::parse_sdf_library(source_file, content),
        LigandFormat::Mol2 => mol2::parse_mol2_library(source_file, content),
    }
}

/// Standard IUPAC atomic weights (g/mol) for common organic/cofactor elements.
pub fn atomic_weight(elem: &str) -> f64 {
    match elem.to_ascii_uppercase().as_str() {
        "H" | "D" => 1.008,
        "B" => 10.81,
        "C" => 12.011,
        "N" => 14.007,
        "O" => 15.999,
        "F" => 18.998,
        "NA" => 22.99,
        "MG" => 24.305,
        "P" => 30.974,
        "S" => 32.06,
        "CL" => 35.45,
        "K" => 39.098,
        "CA" => 40.078,
        "MN" => 54.938,
        "FE" => 55.845,
        "CU" => 63.546,
        "ZN" => 65.38,
        "BR" => 79.904,
        "I" => 126.904,
        _ => 12.011,
    }
}

/// Normalizes an element symbol (`C`, `N`, `CL`, `BR`, ...).
pub fn normalize_element_symbol(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "C".to_string();
    }
    let up = trimmed.to_ascii_uppercase();
    if matches!(
        up.as_str(),
        "H" | "D" | "C" | "N" | "O" | "S" | "P" | "F" | "CL" | "BR" | "I" | "B" | "ZN" | "MG"
            | "FE" | "CU" | "CA" | "MN" | "NA" | "K" | "SI" | "SE" | "CO" | "NI" | "AS" | "CD"
            | "HG" | "PT" | "AU" | "PB" | "LI" | "AL" | "SR" | "BA" | "SN" | "SB" | "TE"
    ) {
        if up == "D" {
            return "H".to_string();
        }
        return up;
    }
    // Check two-letter halogens/metals first
    let alpha: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase();
    if alpha.starts_with("CL") {
        "CL".to_string()
    } else if alpha.starts_with("BR") {
        "BR".to_string()
    } else if let Some(ch) = alpha.chars().next() {
        ch.to_string()
    } else {
        "C".to_string()
    }
}

/// Formats an element symbol into canonical IUPAC / MDL SDF / PDBQT TitleCase (`"CL"` -> `"Cl"`).
pub fn titlecase_element_symbol(raw: &str) -> String {
    let sym = normalize_element_symbol(raw);
    match sym.len() {
        0 => "C".to_string(),
        1 => sym,
        _ => {
            let mut chars = sym.chars();
            let first = chars.next().unwrap_or('C');
            let rest: String = chars.map(|c| c.to_ascii_lowercase()).collect();
            format!("{first}{rest}")
        }
    }
}

/// Computes Hill-system molecular formula and molecular weight from heavy atoms + explicit H count.
pub fn compute_formula_and_mw(heavy_atoms: &[ParsedAtom], explicit_h_count: usize) -> (String, f32) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut mw = (explicit_h_count as f64) * atomic_weight("H");
    if explicit_h_count > 0 {
        counts.insert("H".to_string(), explicit_h_count);
    }

    for atom in heavy_atoms {
        let sym = normalize_element_symbol(&atom.elem);
        mw += atomic_weight(&sym);
        let title_case = titlecase_element_symbol(&sym);
        *counts.entry(title_case).or_insert(0) += 1;
    }

    let mut formula = String::new();
    let mut append_el = |sym: &str, cnt: usize| {
        formula.push_str(sym);
        if cnt > 1 {
            formula.push_str(&cnt.to_string());
        }
    };

    let has_c = counts.contains_key("C");
    if let Some(c) = counts.remove("C") {
        append_el("C", c);
        if let Some(h) = counts.remove("H") {
            append_el("H", h);
        }
    } else if !has_c {
        // Without carbon, Hill order is purely alphabetical (including H)
    }

    let mut keys: Vec<String> = counts.keys().cloned().collect();
    keys.sort();
    for k in keys {
        if let Some(cnt) = counts.get(&k).copied() {
            append_el(&k, cnt);
        }
    }

    let mw_rounded = ((mw * 100.0).round() / 100.0) as f32;
    (formula, mw_rounded)
}

/// Checks whether coordinates contain non-zero 3D spread (at least two non-coincident atoms or non-zero Z).
pub fn has_non_planar_3d_coords(atoms: &[ParsedAtom]) -> bool {
    if atoms.is_empty() {
        return false;
    }
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut spread = 0.0_f32;
    let p0 = [atoms[0].x, atoms[0].y, atoms[0].z];
    for a in atoms {
        if !a.x.is_finite() || !a.y.is_finite() || !a.z.is_finite() {
            return false;
        }
        min_z = min_z.min(a.z);
        max_z = max_z.max(a.z);
        spread = spread.max((a.x - p0[0]).abs() + (a.y - p0[1]).abs() + (a.z - p0[2]).abs());
    }
    let has_z = (max_z - min_z) > 1e-3 || atoms.iter().any(|a| a.z.abs() > 1e-3);
    atoms.len() == 1 || (spread > 1e-3 && has_z)
}

/// Computes deterministic FNV-1a hex digest for arbitrary bytes.
pub fn fnv1a_hex_bytes(bytes: &[u8]) -> String {
    format!("{:08x}", fnv1a32(bytes))
}

/// Normalizes a raw file stem into a valid alphanumeric/underscore/hyphen ID.
pub fn sanitize_identifier(raw: &str, fallback: &str, max_len: usize) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
        if out.len() >= max_len {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        let mut set_check: BTreeSet<char> = BTreeSet::new();
        set_check.insert('_');
        fallback.to_string()
    } else {
        trimmed
    }
}
