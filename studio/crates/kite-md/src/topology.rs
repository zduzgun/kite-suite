use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use kite_proto::MdFormat;

use crate::error::MdError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomRole {
    Protein,
    Nucleic,
    Ligand,
    Metal,
    Solvent,
}

#[derive(Debug, Clone)]
pub struct TopologyAtom {
    pub raw_index: usize,
    pub serial: usize,
    pub name: String,
    pub res_name: String,
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: char,
    pub elem: String,
    pub is_hetatm: bool,
    pub ref_xyz: [f32; 3],
    pub role: AtomRole,
}

#[derive(Debug, Clone)]
pub struct ResidueMeta {
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: char,
    pub res_name: String,
    pub code1: String,
    pub ca_solute_idx: Option<usize>,
    pub atom_solute_indices: Vec<usize>,
    pub is_pocket: bool,
}

#[derive(Debug, Clone)]
pub struct SecondaryStructureRecord {
    pub kind: char, // 'H' | 'E'
    pub chain: String,
    pub start_seq: i32,
    pub end_seq: i32,
}

/// Canonical topology metadata mapping raw trajectory atom indices to retained solute atoms.
#[derive(Debug, Clone)]
pub struct MdTopology {
    pub title: String,
    pub format: MdFormat,
    pub total_atoms: usize,
    pub solvent_stripped: bool,
    pub solute_atoms: Vec<TopologyAtom>,
    pub solute_to_raw: Vec<usize>,
    pub ca_indices: Vec<usize>,
    pub backbone_indices: Vec<usize>,
    pub protein_indices: Vec<usize>,
    pub ligand_indices: Vec<usize>,
    pub metal_indices: Vec<usize>,
    pub protein_polar_indices: Vec<usize>,
    pub ligand_polar_indices: Vec<usize>,
    pub residues: Vec<ResidueMeta>,
    pub chain_ids: Vec<String>,
    pub ligand_res: Option<String>,
    pub metal_labels: Vec<String>,
    pub ss_records: Vec<SecondaryStructureRecord>,
    pub raw_box_angstrom: Option<[f32; 9]>,
    pub source_filename: String,
    pub raw_text: std::sync::Arc<String>,
}

impl MdTopology {
    /// Parses a `.gro`, `.pdb`, or `.cif`/`.mmcif` topology file from text.
    pub fn from_text(
        filename_hint: &str,
        text: &str,
        strip_solvent: bool,
        ligand_res_override: Option<&str>,
    ) -> Result<Self, MdError> {
        let format = detect_topology_format(filename_hint, text)?;
        let (title, raw_atoms, ss_records, raw_box) = match format {
            MdFormat::Gro => parse_gro_topology(filename_hint, text)?,
            MdFormat::Pdb => {
                if is_cif_input(filename_hint, text) {
                    parse_cif_topology(filename_hint, text)?
                } else {
                    parse_pdb_topology(filename_hint, text)?
                }
            }
            MdFormat::Xtc | MdFormat::Dcd => {
                return Err(MdError::InvalidInput(format!(
                    "expected topology format (.gro/.pdb/.cif), got {format:?}"
                )));
            }
        };

        if raw_atoms.is_empty() {
            return Err(MdError::InvalidInput(format!(
                "no atoms parsed from topology {filename_hint:?}"
            )));
        }

        let mut topo = build_topology(
            title,
            format,
            raw_atoms,
            ss_records,
            raw_box,
            strip_solvent,
            ligand_res_override,
        )?;
        topo.source_filename = filename_hint.to_string();
        topo.raw_text = std::sync::Arc::new(text.to_string());
        Ok(topo)
    }

    /// Parses topology from disk (supporting `.gro`, `.pdb`, and `.cif`/`.mmcif`).
    pub fn from_file(
        path: &Path,
        strip_solvent: bool,
        ligand_res_override: Option<&str>,
    ) -> Result<Self, MdError> {
        let text = std::fs::read_to_string(path).map_err(|source| MdError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let hint = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("topology.pdb");
        Self::from_text(hint, &text, strip_solvent, ligand_res_override)
    }

    /// Emits canonical PDB records matching `0..solute_atoms.len()` for 1:1 Mol* coordinate updates.
    pub fn emit_solute_pdb(&self, coords_angstrom: &[f32]) -> Result<String, MdError> {
        let expected = self.solute_atoms.len() * 3;
        if coords_angstrom.len() != expected {
            return Err(MdError::InvalidInput(format!(
                "solute coord length mismatch: expected {expected}, got {}",
                coords_angstrom.len()
            )));
        }
        let mut out = String::with_capacity(self.solute_atoms.len() * 82 + 256);
        let _ = writeln!(out, "TITLE     {}", self.title);
        for (idx, ss) in self.ss_records.iter().enumerate() {
            let chain_ch = ss.chain.chars().next().unwrap_or('A');
            if ss.kind == 'H' {
                let _ = writeln!(
                    out,
                    "HELIX  {:>3} H{:<2} SER {:1}{:>4}  SER {:1}{:>4}  1{:>36}",
                    idx + 1,
                    (idx + 1) % 100,
                    chain_ch,
                    ss.start_seq.clamp(-999, 9999),
                    chain_ch,
                    ss.end_seq.clamp(-999, 9999),
                    (ss.end_seq - ss.start_seq + 1).max(1),
                );
            } else {
                let _ = writeln!(
                    out,
                    "SHEET  {:>3} S{:<2} 1 SER {:1}{:>4}  SER {:1}{:>4}  0",
                    idx + 1,
                    (idx + 1) % 100,
                    chain_ch,
                    ss.start_seq.clamp(-999, 9999),
                    chain_ch,
                    ss.end_seq.clamp(-999, 9999),
                );
            }
        }
        for (i, atom) in self.solute_atoms.iter().enumerate() {
            let x = coords_angstrom[i * 3];
            let y = coords_angstrom[i * 3 + 1];
            let z = coords_angstrom[i * 3 + 2];
            let rec = if atom.is_hetatm || matches!(atom.role, AtomRole::Ligand | AtomRole::Metal | AtomRole::Solvent) {
                "HETATM"
            } else {
                "ATOM  "
            };
            let atom_fmt = format_pdb_atom_name(&atom.name, &atom.elem);
            let res3: String = atom.res_name.chars().take(3).collect();
            let chain_ch = atom.chain.chars().next().unwrap_or('A');
            let elem2: String = atom.elem.chars().take(2).collect();
            let _ = writeln!(
                out,
                "{rec}{serial:>5} {atom_fmt} {res3:>3} {chain_ch}{rseq:>4}{ins}   {x:>8.3}{y:>8.3}{z:>8.3}  1.00  0.00          {elem2:>2}",
                serial = (i + 1) % 100_000,
                rseq = atom.res_seq.clamp(-999, 9999),
                ins = atom.ins_code,
            );
        }
        out.push_str("END\n");
        Ok(out)
    }

    /// Slices a raw trajectory coordinate buffer `[total_atoms * 3]` into solute coordinates `[solute_atoms * 3]`.
    pub fn slice_solute_coords(&self, raw_coords: &[f32]) -> Result<Vec<f32>, MdError> {
        let min_len = self.total_atoms * 3;
        if raw_coords.len() < min_len {
            return Err(MdError::InvalidInput(format!(
                "trajectory frame atom count {} is smaller than topology atom count {}",
                raw_coords.len() / 3,
                self.total_atoms
            )));
        }
        if !self.solvent_stripped && self.solute_to_raw.len() == self.total_atoms {
            return Ok(raw_coords[..min_len].to_vec());
        }
        let mut out = Vec::with_capacity(self.solute_to_raw.len() * 3);
        for &raw_idx in &self.solute_to_raw {
            let off = raw_idx * 3;
            out.push(raw_coords[off]);
            out.push(raw_coords[off + 1]);
            out.push(raw_coords[off + 2]);
        }
        Ok(out)
    }

    pub fn reference_solute_coords(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.solute_atoms.len() * 3);
        for a in &self.solute_atoms {
            out.extend_from_slice(&a.ref_xyz);
        }
        out
    }
}

fn format_pdb_atom_name(name: &str, elem: &str) -> String {
    let trimmed = name.trim();
    if trimmed.len() >= 4 {
        trimmed.chars().take(4).collect()
    } else if elem.trim().len() == 2 && trimmed.to_ascii_uppercase().starts_with(elem.trim()) {
        format!("{trimmed:<4}")
    } else {
        format!(" {trimmed:<3}")
    }
}

pub fn detect_topology_format(filename_hint: &str, text: &str) -> Result<MdFormat, MdError> {
    let lower = filename_hint.trim().to_ascii_lowercase();
    if lower.ends_with(".gro") {
        return Ok(MdFormat::Gro);
    }
    if lower.ends_with(".pdb")
        || lower.ends_with(".ent")
        || lower.ends_with(".cif")
        || lower.ends_with(".mmcif")
    {
        return Ok(MdFormat::Pdb);
    }
    // Sniff content if filename had no clear extension
    let trimmed = text.trim_start();
    if trimmed.starts_with("data_")
        || trimmed.contains("_atom_site.")
        || trimmed.starts_with("ATOM")
        || trimmed.starts_with("HETATM")
        || trimmed.starts_with("HEADER")
        || trimmed.starts_with("TITLE")
        || trimmed.starts_with("REMARK")
        || trimmed.starts_with("MODEL")
        || trimmed.starts_with("CRYST1")
    {
        return Ok(MdFormat::Pdb);
    }
    let mut lines = text.lines();
    let _title = lines.next();
    if let Some(count_line) = lines.next() {
        if count_line.trim().parse::<usize>().is_ok() {
            return Ok(MdFormat::Gro);
        }
    }
    Err(MdError::InvalidInput(format!(
        "unsupported MD topology format for {filename_hint:?}; supported: .gro, .pdb, .cif"
    )))
}

#[derive(Debug, Clone)]
struct RawAtom {
    serial: usize,
    name: String,
    res_name: String,
    chain: String,
    res_seq: i32,
    ins_code: char,
    elem: String,
    is_hetatm: bool,
    xyz: [f32; 3],
}

fn is_protein_res(res: &str) -> bool {
    matches!(
        res,
        "ALA" | "ARG" | "ASN" | "ASP" | "CYS" | "GLN" | "GLU" | "GLY" | "HIS" | "ILE" | "LEU"
            | "LYS" | "MET" | "PHE" | "PRO" | "SER" | "THR" | "TRP" | "TYR" | "VAL" | "MSE"
            | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "CYX" | "CYM" | "CSO" | "ASH"
            | "GLH" | "LYN" | "ACE" | "NME" | "NH2" | "SEP" | "TPO" | "PTR"
    )
}

fn is_nucleic_res(res: &str) -> bool {
    matches!(
        res,
        "DA" | "DC" | "DG" | "DT" | "DU" | "A" | "C" | "G" | "U" | "ADE" | "CYT" | "GUA" | "THY"
            | "URA"
    )
}

fn is_solvent_or_monovalent_ion(res: &str) -> bool {
    matches!(
        res,
        "HOH" | "DOD" | "WAT" | "SOL" | "TIP" | "TIP3" | "TIP4" | "SPC" | "SPCE" | "OPC" | "H2O"
            | "NA" | "SOD" | "NA+" | "CL" | "CLA" | "CL-" | "K" | "POT" | "K+" | "CS" | "RB"
            | "LI" | "BR" | "IOD" | "F"
    )
}

fn is_metal_atom(res: &str, elem: &str) -> bool {
    if is_protein_res(res) || is_nucleic_res(res) {
        return false;
    }
    let e = elem.to_ascii_uppercase();
    if matches!(e.as_str(), "ZN" | "MG" | "FE" | "MN" | "CU" | "CO" | "NI") {
        return true;
    }
    e == "CA" && matches!(res, "CA" | "CA2" | "CAL" | "C2+")
}

pub fn res3_to_code1(res_name: &str) -> &'static str {
    match res_name.trim().to_ascii_uppercase().as_str() {
        "ALA" => "A",
        "ARG" => "R",
        "ASN" => "N",
        "ASP" => "D",
        "CYS" => "C",
        "GLN" => "Q",
        "GLU" => "E",
        "GLY" => "G",
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => "H",
        "ILE" => "I",
        "LEU" => "L",
        "LYS" | "LYN" => "K",
        "MET" | "MSE" => "M",
        "PHE" => "F",
        "PRO" => "P",
        "SER" | "SEP" => "S",
        "THR" | "TPO" => "T",
        "TRP" => "W",
        "TYR" | "PTR" => "Y",
        "VAL" => "V",
        "CYX" | "CYM" | "CSO" => "C",
        "ASH" => "D",
        "GLH" => "E",
        "DA" | "A" => "A",
        "DT" | "T" => "T",
        "DU" | "U" => "U",
        "DG" | "G" => "G",
        "DC" | "C" => "C",
        _ => "X",
    }
}

fn infer_element(atom_name: &str, res_name: &str, explicit: &str) -> String {
    let exp = explicit.trim().to_ascii_uppercase();
    if !exp.is_empty() && exp.chars().all(|c| c.is_ascii_alphabetic()) {
        return exp;
    }
    let upper = atom_name.trim().to_ascii_uppercase();
    let res_up = res_name.trim().to_ascii_uppercase();
    if matches!(res_up.as_str(), "ZN" | "MG" | "FE" | "MN" | "CU" | "CO" | "NI" | "CL" | "NA" | "BR" | "K") {
        return res_up;
    }
    if matches!(res_up.as_str(), "CA" | "CA2" | "CAL") && upper.starts_with("CA") {
        return "CA".to_string();
    }
    if res_up == "CLA" {
        return "CL".to_string();
    }
    if res_up == "SOD" {
        return "NA".to_string();
    }
    if res_up == "POT" {
        return "K".to_string();
    }
    // Check explicit 2-letter organic halogens in ligands/heterogens before first-letter heuristic
    if !is_protein_res(&res_up) && !is_nucleic_res(&res_up) {
        if upper.starts_with("CL") {
            return "CL".to_string();
        }
        if upper.starts_with("BR") {
            return "BR".to_string();
        }
    }
    let clean: String = upper.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if let Some(first) = clean.chars().next() {
        if first.is_ascii_digit() {
            return "H".to_string();
        }
        return first.to_string();
    }
    if upper.chars().next().is_some_and(|c| c.is_ascii_digit()) && upper.contains('H') {
        return "H".to_string();
    }
    "C".to_string()
}

type ParsedRawTopology = (String, Vec<RawAtom>, Vec<SecondaryStructureRecord>, Option<[f32; 9]>);

fn parse_gro_topology(
    filename_hint: &str,
    text: &str,
) -> Result<ParsedRawTopology, MdError> {
    let mut lines = text.lines();
    let title_line = lines.next().unwrap_or(filename_hint).trim();
    let title = if title_line.is_empty() {
        filename_hint.to_string()
    } else {
        title_line.to_string()
    };
    let count_line = lines
        .next()
        .ok_or_else(|| MdError::InvalidInput("GRO file missing atom count line".to_string()))?;
    let expected_atoms: usize = count_line.trim().parse().map_err(|_| {
        MdError::InvalidInput(format!("invalid GRO atom count: {:?}", count_line.trim()))
    })?;

    let mut raw_atoms = Vec::with_capacity(expected_atoms);
    let mut chain_index = 0usize;
    let mut prev_res_seq: Option<i32> = None;
    let mut prev_was_protein = false;
    const CHAIN_LETTERS: [char; 26] = [
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
        'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    ];

    for i in 0..expected_atoms {
        let line = lines.next().ok_or_else(|| {
            MdError::InvalidInput(format!(
                "GRO truncated at atom {i} of {expected_atoms}"
            ))
        })?;
        if line.len() < 44 {
            return Err(MdError::InvalidInput(format!(
                "GRO atom line {i} too short ({} chars): {line:?}",
                line.len()
            )));
        }
        let res_seq: i32 = line[0..5].trim().parse().unwrap_or(1);
        let res_name = line[5..10].trim().to_ascii_uppercase();
        let atom_name = line[10..15].trim().to_string();
        let serial: usize = line[15..20].trim().parse().unwrap_or(i + 1);

        // Support both standard 8-char width (3 decimals) and arbitrary n+5 fixed width by parsing whitespace tokens from col 20
        let coord_slice = &line[20..];
        let nums: Vec<f32> = coord_slice
            .split_whitespace()
            .take(3)
            .filter_map(|t| t.parse::<f32>().ok())
            .collect();
        let (x_nm, y_nm, z_nm) = if nums.len() == 3 {
            (nums[0], nums[1], nums[2])
        } else if line.len() >= 44 {
            (
                line[20..28].trim().parse::<f32>().unwrap_or(0.0),
                line[28..36].trim().parse::<f32>().unwrap_or(0.0),
                line[36..44].trim().parse::<f32>().unwrap_or(0.0),
            )
        } else {
            return Err(MdError::InvalidInput(format!(
                "invalid GRO coordinates at atom {i}"
            )));
        };

        let is_prot = is_protein_res(&res_name);
        if is_prot {
            if prev_was_protein {
                if let Some(prev_seq) = prev_res_seq {
                    // Chain break heuristic: residue numbering resets downward
                    if res_seq < prev_seq && prev_seq - res_seq > 5 {
                        chain_index = (chain_index + 1) % CHAIN_LETTERS.len();
                    }
                }
            }
            prev_res_seq = Some(res_seq);
            prev_was_protein = true;
        } else {
            prev_was_protein = false;
        }

        let elem = infer_element(&atom_name, &res_name, "");
        let chain = if is_prot || is_nucleic_res(&res_name) {
            CHAIN_LETTERS[chain_index].to_string()
        } else {
            "L".to_string()
        };

        raw_atoms.push(RawAtom {
            serial,
            name: atom_name,
            res_name,
            chain,
            res_seq,
            ins_code: ' ',
            elem,
            is_hetatm: !is_prot && !is_nucleic_res(&line[5..10].trim().to_ascii_uppercase()),
            xyz: [x_nm * 10.0, y_nm * 10.0, z_nm * 10.0],
        });
    }

    let box_ang = lines.next().and_then(parse_gro_box_line);
    Ok((title, raw_atoms, Vec::new(), box_ang))
}

fn parse_gro_box_line(line: &str) -> Option<[f32; 9]> {
    let vals: Vec<f32> = line
        .split_whitespace()
        .filter_map(|s| s.parse::<f32>().ok())
        .collect();
    if vals.len() >= 9 {
        // GROMACS gro box order: v1x v2y v3z v1y v1z v2x v2z v3x v3y (nm -> A)
        Some([
            vals[0] * 10.0,
            vals[3] * 10.0,
            vals[4] * 10.0,
            vals[5] * 10.0,
            vals[1] * 10.0,
            vals[6] * 10.0,
            vals[7] * 10.0,
            vals[8] * 10.0,
            vals[2] * 10.0,
        ])
    } else if vals.len() >= 3 {
        Some([
            vals[0] * 10.0,
            0.0,
            0.0,
            0.0,
            vals[1] * 10.0,
            0.0,
            0.0,
            0.0,
            vals[2] * 10.0,
        ])
    } else {
        None
    }
}

fn parse_pdb_topology(
    filename_hint: &str,
    text: &str,
) -> Result<ParsedRawTopology, MdError> {
    let mut title = String::new();
    let mut raw_atoms = Vec::new();
    let mut ss_records = Vec::new();
    let mut box_ang: Option<[f32; 9]> = None;
    let mut in_first_model = true;
    let mut saw_any_atom = false;

    for line in text.lines() {
        let rec = line.get(0..6).map(str::trim).unwrap_or("");
        if rec == "ENDMDL" {
            if saw_any_atom {
                break;
            }
            in_first_model = false;
            continue;
        }
        if rec == "MODEL" {
            if saw_any_atom {
                break;
            }
            in_first_model = true;
            continue;
        }
        if !in_first_model {
            continue;
        }
        if rec == "TITLE" && title.is_empty() {
            if let Some(t) = line.get(10..) {
                title = t.trim().to_string();
            }
            continue;
        }
        if rec == "CRYST1" && line.len() >= 54 {
            let a = line.get(6..15).and_then(|s| s.trim().parse::<f32>().ok());
            let b = line.get(15..24).and_then(|s| s.trim().parse::<f32>().ok());
            let c = line.get(24..33).and_then(|s| s.trim().parse::<f32>().ok());
            let alpha = line
                .get(33..40)
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(90.0);
            let beta = line
                .get(40..47)
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(90.0);
            let gamma = line
                .get(47..54)
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(90.0);
            if let (Some(a), Some(b), Some(c)) = (a, b, c) {
                if a > 1.0 && b > 1.0 && c > 1.0 {
                    box_ang = Some(cell_params_to_matrix(a, b, c, alpha, beta, gamma));
                }
            }
            continue;
        }
        if rec == "HELIX" && line.len() >= 38 {
            let chain = line.get(19..20).unwrap_or("A").trim();
            let start = line.get(21..25).and_then(|s| s.trim().parse::<i32>().ok());
            let end = line.get(33..37).and_then(|s| s.trim().parse::<i32>().ok());
            if let (Some(s), Some(e)) = (start, end) {
                ss_records.push(SecondaryStructureRecord {
                    kind: 'H',
                    chain: if chain.is_empty() { "A".into() } else { chain.into() },
                    start_seq: s,
                    end_seq: e,
                });
            }
            continue;
        }
        if rec == "SHEET" && line.len() >= 38 {
            let chain = line.get(21..22).unwrap_or("A").trim();
            let start = line.get(22..26).and_then(|s| s.trim().parse::<i32>().ok());
            let end = line.get(33..37).and_then(|s| s.trim().parse::<i32>().ok());
            if let (Some(s), Some(e)) = (start, end) {
                ss_records.push(SecondaryStructureRecord {
                    kind: 'E',
                    chain: if chain.is_empty() { "A".into() } else { chain.into() },
                    start_seq: s,
                    end_seq: e,
                });
            }
            continue;
        }
        if rec != "ATOM" && rec != "HETATM" {
            continue;
        }
        let alt = line.as_bytes().get(16).copied().unwrap_or(b' ') as char;
        if alt != ' ' && alt != 'A' && alt != '1' {
            continue;
        }
        if line.len() < 54 {
            continue;
        }
        let serial = line
            .get(6..11)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(raw_atoms.len() + 1);
        let name = line.get(12..16).unwrap_or("CA").trim().to_string();
        let res_name = line.get(17..20).unwrap_or("UNK").trim().to_ascii_uppercase();
        let chain_raw = line.get(21..22).unwrap_or("A").trim();
        let chain = if chain_raw.is_empty() {
            "A".to_string()
        } else {
            chain_raw.to_string()
        };
        let res_seq = line
            .get(22..26)
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(1);
        let ins_code = line.as_bytes().get(26).copied().unwrap_or(b' ') as char;
        let x = line.get(30..38).and_then(|s| s.trim().parse::<f32>().ok());
        let y = line.get(38..46).and_then(|s| s.trim().parse::<f32>().ok());
        let z = line.get(46..54).and_then(|s| s.trim().parse::<f32>().ok());
        let (Some(x), Some(y), Some(z)) = (x, y, z) else {
            continue;
        };
        let explicit_elem = line.get(76..78).unwrap_or("");
        let elem = infer_element(&name, &res_name, explicit_elem);
        saw_any_atom = true;

        raw_atoms.push(RawAtom {
            serial,
            name,
            res_name,
            chain,
            res_seq,
            ins_code,
            elem,
            is_hetatm: rec == "HETATM",
            xyz: [x, y, z],
        });
    }

    if title.is_empty() {
        title = filename_hint.to_string();
    }
    Ok((title, raw_atoms, ss_records, box_ang))
}

fn is_cif_input(filename_hint: &str, text: &str) -> bool {
    let lower = filename_hint.trim().to_ascii_lowercase();
    lower.ends_with(".cif")
        || lower.ends_with(".mmcif")
        || text.trim_start().starts_with("data_")
        || text.contains("_atom_site.")
}

fn tokenize_cif_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            out.push(line[start..i].to_string());
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(line[start..i].to_string());
        }
    }
    out
}

fn parse_cif_topology(
    filename_hint: &str,
    text: &str,
) -> Result<ParsedRawTopology, MdError> {
    let mut headers: Vec<String> = Vec::new();
    let mut in_atom_loop = false;
    let mut col_idx = BTreeMap::<String, usize>::new();
    let mut raw_atoms = Vec::new();
    let mut first_model_num: Option<String> = None;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "loop_" {
            headers.clear();
            col_idx.clear();
            in_atom_loop = false;
            continue;
        }
        if trimmed.starts_with("_atom_site.") {
            let col_name = trimmed
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_start_matches("_atom_site.")
                .to_ascii_lowercase();
            col_idx.insert(col_name, headers.len());
            headers.push(trimmed.to_string());
            in_atom_loop = true;
            continue;
        }
        if trimmed.starts_with('_') {
            in_atom_loop = false;
            continue;
        }
        if !in_atom_loop {
            continue;
        }

        let tokens = tokenize_cif_line(trimmed);
        if tokens.len() < headers.len() {
            continue;
        }
        let get = |k: &str| -> &str {
            col_idx
                .get(k)
                .and_then(|&idx| tokens.get(idx))
                .map(String::as_str)
                .unwrap_or("")
        };
        let model_num = get("pdbx_pdb_model_num");
        if !model_num.is_empty() && model_num != "." && model_num != "?" {
            if let Some(ref first) = first_model_num {
                if first != model_num {
                    break;
                }
            } else {
                first_model_num = Some(model_num.to_string());
            }
        }
        let group = get("group_pdb").to_ascii_uppercase();
        if !group.is_empty() && group != "ATOM" && group != "HETATM" {
            continue;
        }
        let alt = get("label_alt_id");
        if !alt.is_empty() && alt != "." && alt != "?" && alt != "A" && alt != "1" {
            continue;
        }
        let x = get("cartn_x").parse::<f32>().ok();
        let y = get("cartn_y").parse::<f32>().ok();
        let z = get("cartn_z").parse::<f32>().ok();
        let (Some(x), Some(y), Some(z)) = (x, y, z) else {
            continue;
        };
        let serial = get("id")
            .parse::<usize>()
            .unwrap_or(raw_atoms.len() + 1);
        let name = get("auth_atom_id");
        let name = if name.is_empty() || name == "." || name == "?" {
            get("label_atom_id")
        } else {
            name
        }
        .to_string();
        let res_name = get("auth_comp_id");
        let res_name = if res_name.is_empty() || res_name == "." || res_name == "?" {
            get("label_comp_id")
        } else {
            res_name
        }
        .to_ascii_uppercase();
        let chain = {
            let c = get("auth_asym_id");
            let c = if c.is_empty() || c == "." || c == "?" {
                get("label_asym_id")
            } else {
                c
            };
            if c.is_empty() || c == "." || c == "?" {
                "A".to_string()
            } else {
                c.to_string()
            }
        };
        let res_seq = get("auth_seq_id")
            .parse::<i32>()
            .or_else(|_| get("label_seq_id").parse::<i32>())
            .unwrap_or(1);
        let ins_raw = get("pdbx_pdb_ins_code");
        let ins_code = if ins_raw.is_empty() || ins_raw == "." || ins_raw == "?" {
            ' '
        } else {
            ins_raw.chars().next().unwrap_or(' ')
        };
        let explicit_elem = {
            let e = get("type_symbol");
            if e == "." || e == "?" { "" } else { e }
        };
        let elem = infer_element(&name, &res_name, explicit_elem);

        raw_atoms.push(RawAtom {
            serial,
            name,
            res_name,
            chain,
            res_seq,
            ins_code,
            elem,
            is_hetatm: group == "HETATM",
            xyz: [x, y, z],
        });
    }

    Ok((filename_hint.to_string(), raw_atoms, Vec::new(), None))
}

pub fn cell_params_to_matrix(
    a: f32,
    b: f32,
    c: f32,
    alpha_deg: f32,
    beta_deg: f32,
    gamma_deg: f32,
) -> [f32; 9] {
    let al = f64::from(alpha_deg).to_radians();
    let be = f64::from(beta_deg).to_radians();
    let ga = f64::from(gamma_deg).to_radians();
    let a64 = f64::from(a);
    let b64 = f64::from(b);
    let c64 = f64::from(c);

    let cos_al = al.cos();
    let cos_be = be.cos();
    let cos_ga = ga.cos();
    let sin_ga = ga.sin().max(1.0e-6);

    let ax = a64;
    let bx = b64 * cos_ga;
    let by = b64 * sin_ga;
    let cx = c64 * cos_be;
    let cy = c64 * (cos_al - cos_be * cos_ga) / sin_ga;
    let cz_sq = (c64 * c64 - cx * cx - cy * cy).max(0.0);
    let cz = cz_sq.sqrt();

    [
        ax as f32,
        0.0,
        0.0,
        bx as f32,
        by as f32,
        0.0,
        cx as f32,
        cy as f32,
        cz as f32,
    ]
}

fn build_topology(
    title: String,
    format: MdFormat,
    raw_atoms: Vec<RawAtom>,
    ss_records: Vec<SecondaryStructureRecord>,
    raw_box_angstrom: Option<[f32; 9]>,
    strip_solvent: bool,
    ligand_res_override: Option<&str>,
) -> Result<MdTopology, MdError> {
    let total_atoms = raw_atoms.len();
    let lig_override = ligand_res_override
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());

    // Identify primary non-solvent organic ligand residue if no explicit override was provided
    let mut het_counts: BTreeMap<String, usize> = BTreeMap::new();
    for a in &raw_atoms {
        let res_up = a.res_name.as_str();
        if !is_protein_res(res_up)
            && !is_nucleic_res(res_up)
            && !is_solvent_or_monovalent_ion(res_up)
            && !is_metal_atom(res_up, &a.elem)
        {
            *het_counts.entry(a.res_name.clone()).or_insert(0) += 1;
        }
    }
    let detected_ligand_res = lig_override.or_else(|| {
        het_counts
            .into_iter()
            .filter(|(_, count)| *count >= 4)
            .max_by_key(|(_, count)| *count)
            .map(|(res, _)| res)
    });

    let mut solute_atoms = Vec::with_capacity(raw_atoms.len());
    let mut solute_to_raw = Vec::with_capacity(raw_atoms.len());

    let mut ca_indices = Vec::new();
    let mut backbone_indices = Vec::new();
    let mut protein_indices = Vec::new();
    let mut ligand_indices = Vec::new();
    let mut metal_indices = Vec::new();
    let mut protein_polar_indices = Vec::new();
    let mut ligand_polar_indices = Vec::new();
    let mut chain_set = BTreeSet::new();
    let mut metal_label_set = BTreeSet::new();

    for (raw_idx, a) in raw_atoms.into_iter().enumerate() {
        let role = if detected_ligand_res
            .as_deref()
            .is_some_and(|lr| lr == a.res_name)
        {
            AtomRole::Ligand
        } else if is_metal_atom(&a.res_name, &a.elem) {
            AtomRole::Metal
        } else if is_protein_res(&a.res_name) {
            AtomRole::Protein
        } else if is_nucleic_res(&a.res_name) {
            AtomRole::Nucleic
        } else if is_solvent_or_monovalent_ion(&a.res_name) || a.is_hetatm {
            AtomRole::Solvent
        } else {
            AtomRole::Protein
        };

        if strip_solvent && role == AtomRole::Solvent {
            continue;
        }

        let s_idx = solute_atoms.len();
        let name_up = a.name.trim().to_ascii_uppercase();
        let elem_up = a.elem.trim().to_ascii_uppercase();
        let is_heavy = elem_up != "H" && elem_up != "D";

        match role {
            AtomRole::Protein => {
                chain_set.insert(a.chain.clone());
                if is_heavy {
                    protein_indices.push(s_idx);
                    if name_up == "CA" {
                        ca_indices.push(s_idx);
                    }
                    if matches!(name_up.as_str(), "N" | "CA" | "C" | "O") {
                        backbone_indices.push(s_idx);
                    }
                    if matches!(elem_up.as_str(), "N" | "O") {
                        protein_polar_indices.push(s_idx);
                    }
                }
            }
            AtomRole::Nucleic => {
                chain_set.insert(a.chain.clone());
                if is_heavy {
                    protein_indices.push(s_idx);
                    if matches!(elem_up.as_str(), "N" | "O") {
                        protein_polar_indices.push(s_idx);
                    }
                }
            }
            AtomRole::Ligand => {
                if is_heavy {
                    ligand_indices.push(s_idx);
                    if matches!(elem_up.as_str(), "N" | "O" | "S") {
                        ligand_polar_indices.push(s_idx);
                    }
                }
            }
            AtomRole::Metal => {
                metal_indices.push(s_idx);
                metal_label_set.insert(format!("{}:{}:{}", a.res_name, a.chain, a.res_seq));
            }
            AtomRole::Solvent => {}
        }

        solute_atoms.push(TopologyAtom {
            raw_index: raw_idx,
            serial: a.serial,
            name: a.name,
            res_name: a.res_name,
            chain: a.chain,
            res_seq: a.res_seq,
            ins_code: a.ins_code,
            elem: a.elem,
            is_hetatm: a.is_hetatm,
            ref_xyz: a.xyz,
            role,
        });
        solute_to_raw.push(raw_idx);
    }

    if solute_atoms.is_empty() {
        return Err(MdError::InvalidInput(
            "all atoms were stripped as solvent; disable Strip Solvent or provide solute atoms"
                .to_string(),
        ));
    }

    // Build residue table and mark 5 A pocket residues from reference coordinates
    let mut residue_map: BTreeMap<(String, i32, char), ResidueMeta> = BTreeMap::new();
    for (s_idx, atom) in solute_atoms.iter().enumerate() {
        if !matches!(atom.role, AtomRole::Protein | AtomRole::Nucleic) {
            continue;
        }
        let key = (atom.chain.clone(), atom.res_seq, atom.ins_code);
        let entry = residue_map.entry(key).or_insert_with(|| ResidueMeta {
            chain: atom.chain.clone(),
            res_seq: atom.res_seq,
            ins_code: atom.ins_code,
            res_name: atom.res_name.clone(),
            code1: res3_to_code1(&atom.res_name).to_string(),
            ca_solute_idx: None,
            atom_solute_indices: Vec::new(),
            is_pocket: false,
        });
        if atom.name.eq_ignore_ascii_case("CA") {
            entry.ca_solute_idx = Some(s_idx);
        }
        entry.atom_solute_indices.push(s_idx);
    }

    let residues: Vec<ResidueMeta> = residue_map
        .into_values()
        .map(|mut r| {
            if !ligand_indices.is_empty() {
                'outer: for &p_idx in &r.atom_solute_indices {
                    let pa = &solute_atoms[p_idx];
                    for &l_idx in &ligand_indices {
                        let la = &solute_atoms[l_idx];
                        let dx = pa.ref_xyz[0] - la.ref_xyz[0];
                        let dy = pa.ref_xyz[1] - la.ref_xyz[1];
                        let dz = pa.ref_xyz[2] - la.ref_xyz[2];
                        if dx * dx + dy * dy + dz * dz <= 25.0 {
                            r.is_pocket = true;
                            break 'outer;
                        }
                    }
                }
            }
            r
        })
        .collect();

    Ok(MdTopology {
        title,
        format,
        total_atoms,
        solvent_stripped: strip_solvent && solute_atoms.len() < total_atoms,
        solute_atoms,
        solute_to_raw,
        ca_indices,
        backbone_indices,
        protein_indices,
        ligand_indices,
        metal_indices,
        protein_polar_indices,
        ligand_polar_indices,
        residues,
        chain_ids: chain_set.into_iter().collect(),
        ligand_res: detected_ligand_res,
        metal_labels: metal_label_set.into_iter().collect(),
        ss_records,
        raw_box_angstrom,
        source_filename: String::new(),
        raw_text: std::sync::Arc::new(String::new()),
    })
}
