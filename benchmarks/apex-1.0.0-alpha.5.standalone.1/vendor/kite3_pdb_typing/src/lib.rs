//! Pure-Rust (`std`-only) raw PDB receptor atom typer for `GNINA v1.3.3`.
//!
//! Maps raw PDB receptor records (`ATOM` and `HETATM`) to the 14 canonical
//! `defaultGninaReceptorTyper` channels (`0..=13`) and AutoDock4/X-Score van der Waals
//! radii (`xs_radius`), reproducing `GNINA v1.3.3`'s internal receptor pipeline:
//! `PDB read -> ARG NH1 formal-charge fix -> AddHydrogens(true) -> PDBQT ->`
//! `parse_receptor_pdbqt -> model::assign_bonds -> model::assign_types -> make_coordset`.

use std::collections::HashMap;

/// A receptor atom assigned to a `GNINA v1.3.3` receptor channel (`0..=13`) and VdW radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypedAtom {
    pub xyz: [f32; 3],
    pub channel: usize,
    pub radius: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Elem {
    H,
    C,
    N,
    O,
    F,
    P,
    S,
    Cl,
    Br,
    I,
    B,
    Ca,
    Zn,
    Mg,
    Mn,
    Fe,
    OtherMetal,
}

impl Elem {
    /// Covalent radius from `gnina/src/lib/atom_constants.h` used in `model::assign_bonds`.
    #[inline]
    fn covalent_radius(self) -> f32 {
        match self {
            Elem::H => 0.37,
            Elem::C => 0.77,
            Elem::N => 0.75,
            Elem::O => 0.73,
            Elem::F => 0.71,
            Elem::P => 1.06,
            Elem::S => 1.02,
            Elem::Cl => 0.99,
            Elem::Br => 1.14,
            Elem::I => 1.33,
            Elem::B => 0.90,
            Elem::Mg => 1.30,
            Elem::Mn => 1.39,
            Elem::Zn => 1.31,
            Elem::Ca => 1.74,
            Elem::Fe => 1.25,
            Elem::OtherMetal => 1.75,
        }
    }

    /// `ad_is_heteroatom` flag from `gnina/src/lib/atom_constants.h`.
    /// Note that Boron (`B`) has `ad_heteroatom = false` in `atom_constants.h`.
    #[inline]
    fn is_ad_heteroatom(self) -> bool {
        !matches!(self, Elem::H | Elem::C | Elem::B)
    }

    #[inline]
    fn is_hydrogen(self) -> bool {
        matches!(self, Elem::H)
    }
}

#[derive(Clone, Debug)]
struct RawAtom {
    xyz: [f32; 3],
    elem: Elem,
    formal_charge: i8,
    is_hetatm: bool,
    atom_name: String,
    res_name: String,
    res_idx: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ResKey {
    is_hetatm: bool,
    chain_id: char,
    res_seq: i32,
    i_code: char,
    res_name: String,
}

const BOND_ALLOWANCE_FACTOR: f32 = 1.1;
const SPATIAL_CELL_SIZE: f32 = 4.2; // > 1.1 * (1.75 + 1.75) = 3.85 A

/// Types a raw receptor PDB string into `GNINA v1.3.3` receptor channels (`0..=13`).
///
/// Receptor hydrogens are used for covalent bond and polar-hydrogen (`HD`) donor
/// perception and excluded from the returned `Vec<TypedAtom>`, matching
/// `make_coordset(..., is_ligand = false)` in `gnina/gninasrc/lib/torch_model.cpp`.
pub fn type_receptor_pdb(pdb: &str) -> Result<Vec<TypedAtom>, String> {
    let raw_atoms = parse_pdb_atoms(pdb)?;
    if raw_atoms.is_empty() {
        return Ok(Vec::new());
    }

    let adj = assign_covalent_bonds(&raw_atoms);
    let res_has_explicit_h = compute_residue_explicit_h(&raw_atoms);
    let aromatic_c = detect_aromatic_carbons(&raw_atoms, &adj);

    let mut out = Vec::with_capacity(raw_atoms.len());
    for (i, atom) in raw_atoms.iter().enumerate() {
        if atom.elem.is_hydrogen() {
            continue;
        }
        let (channel, radius) = classify_heavy_atom(
            atom,
            &raw_atoms,
            &adj[i],
            &adj,
            aromatic_c[i],
            res_has_explicit_h[atom.res_idx],
        );
        out.push(TypedAtom {
            xyz: atom.xyz,
            channel,
            radius,
        });
    }

    Ok(out)
}

/// Types a prepared receptor PDBQT the way `GNINA v1.3.3` reads it when it is given `--receptor *.pdbqt`:
/// the AutoDock4 type of every atom comes from the file (without chemical perception or residue templates),
/// bonds come from `model::assign_bonds`, a nitrogen or oxygen is a donor when it is bonded to a polar
/// hydrogen (`HD`) and a carbon is non-hydrophobic when it is bonded to a heteroatom. Hydrogens are
/// used for perception and left out of the result, as in `make_coordset(..., is_ligand = false)`.
pub fn type_receptor_pdbqt(pdbqt: &str) -> Result<Vec<TypedAtom>, String> {
    let mut atoms: Vec<RawAtom> = Vec::new();
    let mut aromatic: Vec<bool> = Vec::new();
    for (index, line) in pdbqt.lines().enumerate() {
        if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
            continue;
        }
        let number = index + 1;
        let field = |from: usize, to: usize| line.get(from..to.min(line.len())).unwrap_or("").trim();
        let xyz = [
            parse_coord(field(30, 38), number, "x")?,
            parse_coord(field(38, 46), number, "y")?,
            parse_coord(field(46, 54), number, "z")?,
        ];
        let ad = line
            .split_whitespace()
            .last()
            .ok_or_else(|| format!("PDBQT line {number}: missing AutoDock atom type"))?;
        let (elem, is_aromatic) = match ad {
            "C" => (Elem::C, false),
            "A" => (Elem::C, true),
            "N" | "NA" => (Elem::N, false),
            "O" | "OA" => (Elem::O, false),
            "S" | "SA" => (Elem::S, false),
            "H" | "HD" => (Elem::H, false),
            "P" => (Elem::P, false),
            "F" => (Elem::F, false),
            "Cl" => (Elem::Cl, false),
            "Br" => (Elem::Br, false),
            "I" => (Elem::I, false),
            "B" => (Elem::B, false),
            "Ca" => (Elem::Ca, false),
            "Zn" => (Elem::Zn, false),
            "Mg" => (Elem::Mg, false),
            "Mn" => (Elem::Mn, false),
            "Fe" => (Elem::Fe, false),
            other => match symbol_to_elem(&other.to_ascii_uppercase()) {
                Some(elem) => (elem, false),
                None => return Err(format!("PDBQT line {number}: unsupported AutoDock type {other:?}")),
            },
        };
        atoms.push(RawAtom {
            xyz,
            elem,
            formal_charge: 0,
            is_hetatm: line.starts_with("HETATM"),
            atom_name: String::new(),
            res_name: String::new(),
            res_idx: 0,
        });
        aromatic.push(is_aromatic);
    }
    let adj = assign_covalent_bonds(&atoms);
    let mut out = Vec::with_capacity(atoms.len());
    for (i, atom) in atoms.iter().enumerate() {
        if atom.elem.is_hydrogen() {
            continue;
        }
        let nbrs = &adj[i];
        let donor = nbrs.iter().any(|&j| atoms[j].elem.is_hydrogen());
        let (channel, radius) = match atom.elem {
            Elem::C => {
                let hetero = nbrs.iter().any(|&j| atoms[j].elem.is_ad_heteroatom());
                (
                    match (aromatic[i], hetero) {
                        (false, false) => 0,
                        (false, true) => 1,
                        (true, false) => 2,
                        (true, true) => 3,
                    },
                    1.90,
                )
            }
            Elem::F => (4, 1.50),
            Elem::Cl => (4, 1.80),
            Elem::Br => (4, 2.00),
            Elem::I => (4, 2.20),
            Elem::N => (if donor { 6 } else { 5 }, 1.80),
            Elem::O => (if donor { 8 } else { 7 }, 1.70),
            Elem::S => (9, 2.00),
            Elem::P => (10, 2.10),
            Elem::Ca => (11, 1.20),
            Elem::Zn => (12, 1.20),
            Elem::Mg | Elem::Mn | Elem::Fe | Elem::OtherMetal => (13, 1.20),
            Elem::B => (13, 1.92),
            Elem::H => unreachable!(),
        };
        out.push(TypedAtom { xyz: atom.xyz, channel, radius });
    }
    Ok(out)
}

fn parse_pdb_atoms(pdb: &str) -> Result<Vec<RawAtom>, String> {
    let mut atoms = Vec::new();
    let mut in_model = false;
    let mut saw_model = false;

    let mut res_map: HashMap<ResKey, usize> = HashMap::new();
    let mut res_selected_alt: Vec<Option<char>> = Vec::new();
    let mut res_seen_atom_names: Vec<Vec<String>> = Vec::new();
    let mut last_res_key: Option<(ResKey, usize)> = None;

    for (line_no, raw_line) in pdb.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.starts_with("MODEL")
            && (line.len() == 5 || line.as_bytes()[5].is_ascii_whitespace())
        {
            if saw_model && !atoms.is_empty() {
                break;
            }
            in_model = true;
            saw_model = true;
            continue;
        }
        if line.starts_with("ENDMDL") {
            if in_model {
                break;
            }
            continue;
        }
        if line == "END" || line.starts_with("END   ") {
            if !atoms.is_empty() {
                break;
            }
            continue;
        }

        let is_atom = line.starts_with("ATOM  ");
        let is_hetatm = !is_atom && line.starts_with("HETATM");
        if !is_atom && !is_hetatm {
            continue;
        }

        if line.len() < 54 {
            return Err(format!(
                "PDB line {} is too short for coordinates ({} chars): {}",
                line_no + 1,
                line.len(),
                line
            ));
        }

        if !line.is_ascii() {
            return Err(format!(
                "PDB line {} contains non-ASCII characters",
                line_no + 1
            ));
        }

        let atom_name_raw = &line[12..16];
        let atom_name = atom_name_raw.trim().to_ascii_uppercase();
        let alt_loc = line.as_bytes()[16] as char;
        let res_name = line[17..20].trim().to_ascii_uppercase();
        let chain_id = line.as_bytes()[21] as char;
        let res_seq_str = line[22..26].trim();
        let res_seq = res_seq_str.parse::<i32>().unwrap_or(0);
        let i_code = line.as_bytes()[26] as char;

        let key = ResKey {
            is_hetatm,
            chain_id,
            res_seq,
            i_code,
            res_name: res_name.clone(),
        };

        let res_idx = match &last_res_key {
            Some((k, idx)) if k == &key => *idx,
            _ => {
                let idx = if let Some(&existing) = res_map.get(&key) {
                    existing
                } else {
                    let next = res_selected_alt.len();
                    res_map.insert(key.clone(), next);
                    res_selected_alt.push(None);
                    res_seen_atom_names.push(Vec::new());
                    next
                };
                last_res_key = Some((key, idx));
                idx
            }
        };

        // AltLoc selection: always keep ' '; lock onto first non-space conformer per residue.
        if alt_loc != ' ' {
            match res_selected_alt[res_idx] {
                None => res_selected_alt[res_idx] = Some(alt_loc),
                Some(sel) if sel == alt_loc => {}
                Some(_) => continue,
            }
            if res_seen_atom_names[res_idx].iter().any(|n| n == &atom_name) {
                continue;
            }
        } else if res_selected_alt[res_idx].is_some()
            && res_seen_atom_names[res_idx].iter().any(|n| n == &atom_name)
        {
            continue;
        }
        if !atom_name.is_empty() {
            res_seen_atom_names[res_idx].push(atom_name.clone());
        }

        let x = parse_coord(&line[30..38], line_no + 1, "X")?;
        let y = parse_coord(&line[38..46], line_no + 1, "Y")?;
        let z = parse_coord(&line[46..54], line_no + 1, "Z")?;

        let elem_col = if line.len() >= 78 {
            line[76..78].trim()
        } else if line.len() > 76 {
            line[76..].trim()
        } else {
            ""
        };

        let chg_col = if line.len() >= 80 {
            line[78..80].trim()
        } else if line.len() > 78 {
            line[78..].trim()
        } else {
            ""
        };

        let formal_charge = parse_formal_charge(chg_col, elem_col);
        let Some(elem) = resolve_element(elem_col, atom_name_raw, &res_name, is_hetatm) else {
            // Unknown/lone-pair pseudo-atoms (e.g. LP/EP/X) are ignored by the reference PDBQT preparation.
            continue;
        };

        atoms.push(RawAtom {
            xyz: [x, y, z],
            elem,
            formal_charge,
            is_hetatm,
            atom_name,
            res_name,
            res_idx,
        });
    }

    Ok(atoms)
}

#[inline]
fn parse_coord(field: &str, line_no: usize, axis: &str) -> Result<f32, String> {
    field.trim().parse::<f32>().map_err(|_| {
        format!(
            "Invalid {} coordinate '{}' on PDB line {}",
            axis, field, line_no
        )
    })
}

fn parse_formal_charge(chg_col: &str, elem_col: &str) -> i8 {
    let s = chg_col.trim();
    if !s.is_empty() {
        let bytes = s.as_bytes();
        if bytes.len() == 2 {
            if bytes[1] == b'-' && bytes[0].is_ascii_digit() {
                return -((bytes[0] - b'0') as i8);
            }
            if bytes[1] == b'+' && bytes[0].is_ascii_digit() {
                return (bytes[0] - b'0') as i8;
            }
            if bytes[0] == b'-' && bytes[1].is_ascii_digit() {
                return -((bytes[1] - b'0') as i8);
            }
            if bytes[0] == b'+' && bytes[1].is_ascii_digit() {
                return (bytes[1] - b'0') as i8;
            }
        } else if bytes.len() == 1 {
            if bytes[0] == b'-' {
                return -1;
            }
            if bytes[0] == b'+' {
                return 1;
            }
        }
    }
    // Handle shifted charge like "O-" in cols 77..78 if chg_col was empty.
    if elem_col.ends_with('-') {
        return -1;
    }
    if elem_col.ends_with('+') {
        return 1;
    }
    0
}

fn resolve_element(
    elem_col: &str,
    atom_name_raw: &str,
    res_name: &str,
    is_hetatm: bool,
) -> Option<Elem> {
    if !elem_col.is_empty() {
        let mut sym = String::with_capacity(2);
        for ch in elem_col.chars() {
            if ch.is_ascii_alphabetic() {
                sym.push(ch.to_ascii_uppercase());
            }
        }
        if !sym.is_empty() {
            if let Some(e) = symbol_to_elem(&sym) {
                return Some(e);
            }
        }
    }

    // Fallback when cols 77-78 are blank: use PDB 4-char atom name alignment + residue context.
    let trimmed = atom_name_raw.trim().to_ascii_uppercase();
    if trimmed.is_empty() {
        return None;
    }
    if matches!(
        trimmed.as_str(),
        "LP" | "EP" | "XX" | "X" | "Q" | "DU" | "M"
    ) {
        return None;
    }

    let b = atom_name_raw.as_bytes();
    let first = b[0] as char;

    if is_hetatm {
        // Check if residue name + atom name clearly indicate a 2-letter ion/metal/halogen.
        let alpha: String = trimmed
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect();
        if alpha == res_name && alpha.len() == 2 {
            if let Some(e) = symbol_to_elem(&alpha) {
                return Some(e);
            }
        }
        if res_name == "MSE" && alpha == "SE" {
            return Some(Elem::S);
        }
    }

    if first == ' ' || first.is_ascii_digit() {
        // Right-aligned in col 14 (e.g. " CA ", " N  ", " OD1", "1HG2") -> 1-char element at b[1].
        let c1 = (b[1] as char).to_ascii_uppercase();
        let mut s = String::with_capacity(1);
        s.push(c1);
        return symbol_to_elem(&s);
    }

    // Left-aligned in col 13 (b[0] is alphabetic).
    // In standard amino/nucleic acids, wrapped hydrogen names like "HG12", "HD21", "HH11" start with H/D.
    let c0 = first.to_ascii_uppercase();
    if (c0 == 'H' || c0 == 'D') && is_standard_biomolecule_res(res_name) {
        return Some(Elem::H);
    }

    let two: String = atom_name_raw
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .take(2)
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if two.len() == 2 {
        if let Some(e) = symbol_to_elem(&two) {
            return Some(e);
        }
    }
    let mut one = String::with_capacity(1);
    one.push(c0);
    symbol_to_elem(&one)
}

fn symbol_to_elem(sym: &str) -> Option<Elem> {
    match sym {
        "H" | "D" | "T" => Some(Elem::H),
        "C" => Some(Elem::C),
        "N" => Some(Elem::N),
        "O" => Some(Elem::O),
        "F" => Some(Elem::F),
        "P" => Some(Elem::P),
        "S" | "SE" => Some(Elem::S),
        "CL" => Some(Elem::Cl),
        "BR" => Some(Elem::Br),
        "I" => Some(Elem::I),
        "B" => Some(Elem::B),
        "CA" => Some(Elem::Ca),
        "ZN" => Some(Elem::Zn),
        "MG" => Some(Elem::Mg),
        "MN" => Some(Elem::Mn),
        "FE" => Some(Elem::Fe),
        // Alkali, alkaline earth, transition, lanthanide, and post-transition metals -> GenericMetal (ch 13)
        "LI" | "NA" | "K" | "RB" | "CS" | "BE" | "SR" | "BA" | "SC" | "TI" | "V" | "CR" | "CO"
        | "NI" | "CU" | "GA" | "GE" | "AS" | "Y" | "ZR" | "NB" | "MO" | "TC" | "RU" | "RH"
        | "PD" | "AG" | "CD" | "IN" | "SN" | "SB" | "LA" | "CE" | "PR" | "ND" | "SM" | "EU"
        | "GD" | "TB" | "DY" | "HO" | "ER" | "TM" | "YB" | "LU" | "HF" | "TA" | "W" | "RE"
        | "OS" | "IR" | "PT" | "AU" | "HG" | "TL" | "PB" | "BI" | "U" => Some(Elem::OtherMetal),
        _ => None,
    }
}

fn is_standard_biomolecule_res(res: &str) -> bool {
    matches!(
        res,
        "ALA"
            | "ARG"
            | "ASN"
            | "ASP"
            | "ASH"
            | "CYS"
            | "CYX"
            | "CYM"
            | "GLN"
            | "GLU"
            | "GLH"
            | "GLY"
            | "HIS"
            | "HID"
            | "HIE"
            | "HIP"
            | "HSD"
            | "HSE"
            | "HSP"
            | "ILE"
            | "LEU"
            | "LYS"
            | "LYN"
            | "MET"
            | "MSE"
            | "PHE"
            | "PRO"
            | "SER"
            | "THR"
            | "TRP"
            | "TYR"
            | "VAL"
            | "PTR"
            | "SEP"
            | "TPO"
            | "ACE"
            | "NME"
            | "HOH"
            | "WAT"
            | "DOD"
            | "A"
            | "C"
            | "G"
            | "U"
            | "DA"
            | "DC"
            | "DG"
            | "DT"
    )
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Exact reproduction of `model::assign_bonds` + `atom_exists_between` in `gnina/src/lib/model.cpp`.
fn assign_covalent_bonds(atoms: &[RawAtom]) -> Vec<Vec<usize>> {
    let n = atoms.len();
    let mut adj = vec![Vec::new(); n];
    let inv_cell = 1.0_f32 / SPATIAL_CELL_SIZE;

    let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n / 4 + 1);
    let mut atom_cells = Vec::with_capacity(n);
    for (idx, a) in atoms.iter().enumerate() {
        let cx = (a.xyz[0] * inv_cell).floor() as i32;
        let cy = (a.xyz[1] * inv_cell).floor() as i32;
        let cz = (a.xyz[2] * inv_cell).floor() as i32;
        atom_cells.push((cx, cy, cz));
        cells.entry((cx, cy, cz)).or_default().push(idx);
    }

    let mut candidate_heavy = Vec::with_capacity(32);

    for i in 0..n {
        let (cx, cy, cz) = atom_cells[i];
        let ri = atoms[i].elem.covalent_radius();

        // Collect nearby non-hydrogen atoms once for the `atom_exists_between` check.
        candidate_heavy.clear();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &k in bucket {
                            if !atoms[k].elem.is_hydrogen() {
                                candidate_heavy.push(k);
                            }
                        }
                    }
                }
            }
        }

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = cells.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &j in bucket {
                        if j <= i {
                            continue;
                        }
                        let cutoff = BOND_ALLOWANCE_FACTOR * (ri + atoms[j].elem.covalent_radius());
                        let d2_ij = dist_sq(atoms[i].xyz, atoms[j].xyz);
                        if d2_ij >= cutoff * cutoff {
                            continue;
                        }

                        // `atom_exists_between`: no non-H atom c has dist_sq(i, c) < d2_ij && dist_sq(j, c) < d2_ij.
                        let mut blocked = false;
                        for &c in &candidate_heavy {
                            if c == i || c == j {
                                continue;
                            }
                            if dist_sq(atoms[i].xyz, atoms[c].xyz) < d2_ij
                                && dist_sq(atoms[j].xyz, atoms[c].xyz) < d2_ij
                            {
                                blocked = true;
                                break;
                            }
                        }

                        if !blocked {
                            adj[i].push(j);
                            adj[j].push(i);
                        }
                    }
                }
            }
        }
    }

    adj
}

fn compute_residue_explicit_h(atoms: &[RawAtom]) -> Vec<bool> {
    let max_res = atoms.iter().map(|a| a.res_idx + 1).max().unwrap_or(0);
    let mut has_h = vec![false; max_res];
    for a in atoms {
        if a.elem.is_hydrogen() {
            has_h[a.res_idx] = true;
        }
    }
    has_h
}

/// Detects aromatic carbons (`A` in AutoDock4/PDBQT -> channels 2 and 3).
fn detect_aromatic_carbons(atoms: &[RawAtom], adj: &[Vec<usize>]) -> Vec<bool> {
    let n = atoms.len();
    let mut is_arom = vec![false; n];
    let mut his_ne2_h = vec![false; n];
    for (i, atom) in atoms.iter().enumerate() {
        if atom.res_name == "HIS" && atom.atom_name == "NE2" {
            his_ne2_h[atom.res_idx] = adj[i].iter().any(|&j| atoms[j].elem == Elem::H);
        }
    }

    // 1. Exact standard amino acid, modified amino acid, and nucleic acid aromatic ring carbons.
    for (i, a) in atoms.iter().enumerate() {
        if a.elem != Elem::C {
            continue;
        }
        // An explicit NE2 proton on the HIS template conflicts with its CE1=NE2
        // bond. GNINA's PDB preparation then emits the ring carbons as C.
        if !his_ne2_h[a.res_idx] && is_template_aromatic_carbon(&a.res_name, &a.atom_name) {
            is_arom[i] = true;
        }
    }

    // 2. Planar sp2 5- and 6-membered covalent rings for general HETATM cofactors / non-standard residues.
    let mut heavy_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        if atoms[i].elem.is_hydrogen() {
            continue;
        }
        for &j in &adj[i] {
            if matches!(atoms[j].elem, Elem::C | Elem::N | Elem::O | Elem::S) {
                heavy_adj[i].push(j);
            }
        }
    }

    for start in 0..n {
        if !matches!(atoms[start].elem, Elem::C | Elem::N | Elem::O | Elem::S) {
            continue;
        }
        // Only run ring search if this atom or a neighbor might belong to a non-template residue.
        if his_ne2_h[atoms[start].res_idx] || is_standard_non_aromatic_res(&atoms[start].res_name) {
            continue;
        }
        find_planar_sp2_rings_from(start, atoms, adj, &heavy_adj, &mut is_arom);
    }

    is_arom
}

fn is_template_aromatic_carbon(res: &str, atom: &str) -> bool {
    match res {
        "PHE" | "TYR" | "PTR" | "TYS" => {
            matches!(atom, "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ")
        }
        "TRP" => {
            matches!(
                atom,
                "CG" | "CD1" | "CD2" | "CE2" | "CE3" | "CZ2" | "CZ3" | "CH2"
            )
        }
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => {
            matches!(atom, "CG" | "CD2" | "CE1")
        }
        "A" | "DA" | "ADE" | "AMP" | "ADP" | "ATP" | "G" | "DG" | "GUA" | "GMP" | "GDP" | "GTP" => {
            matches!(atom, "C2" | "C4" | "C5" | "C6" | "C8")
        }
        "C" | "DC" | "CYT" | "CMP" | "CDP" | "CTP" | "U" | "DU" | "URA" | "UMP" | "UDP" | "UTP"
        | "T" | "DT" | "THY" | "TMP" | "TDP" | "TTP" => {
            matches!(atom, "C2" | "C4" | "C5" | "C6")
        }
        _ => false,
    }
}

fn is_standard_non_aromatic_res(res: &str) -> bool {
    matches!(
        res,
        "ALA"
            | "ARG"
            | "ASN"
            | "ASP"
            | "ASH"
            | "CYS"
            | "CYX"
            | "CYM"
            | "GLN"
            | "GLU"
            | "GLH"
            | "GLY"
            | "ILE"
            | "LEU"
            | "LYS"
            | "LYN"
            | "MET"
            | "MSE"
            | "PRO"
            | "SER"
            | "THR"
            | "VAL"
            | "SEP"
            | "TPO"
            | "HOH"
            | "WAT"
    )
}

fn find_planar_sp2_rings_from(
    start: usize,
    atoms: &[RawAtom],
    full_adj: &[Vec<usize>],
    heavy_adj: &[Vec<usize>],
    is_arom: &mut [bool],
) {
    // Simple DFS up to length 6 starting at canonical minimum index `start`.
    let mut stack: Vec<(usize, [usize; 6], usize)> = Vec::new();
    for &n1 in &heavy_adj[start] {
        if n1 > start {
            stack.push((n1, [start, n1, 0, 0, 0, 0], 2));
        }
    }

    while let Some((curr, path, len)) = stack.pop() {
        for &nxt in &heavy_adj[curr] {
            if nxt == start && (len == 5 || len == 6) {
                // Ensure canonical direction (`path[1] < path[len - 1]`) and chordless/valid planar sp2 ring.
                if path[1] < path[len - 1] && is_planar_sp2_ring(&path[..len], atoms, full_adj) {
                    for &v in &path[..len] {
                        if atoms[v].elem == Elem::C {
                            is_arom[v] = true;
                        }
                    }
                }
                continue;
            }
            if nxt <= start || len >= 6 {
                continue;
            }
            if path[..len].contains(&nxt) {
                continue;
            }
            let mut next_path = path;
            next_path[len] = nxt;
            stack.push((nxt, next_path, len + 1));
        }
    }
}

fn is_planar_sp2_ring(ring: &[usize], atoms: &[RawAtom], full_adj: &[Vec<usize>]) -> bool {
    // Every carbon or nitrogen in an aromatic ring must have <= 3 total covalent bonds (no tetrahedral sp3)
    // and interior/substituent geometry consistent with trigonal/planar hybridization.
    for &idx in ring {
        let deg = full_adj[idx].len();
        match atoms[idx].elem {
            Elem::C => {
                if deg > 3 {
                    return false;
                }
                // If 3 covalent neighbors exist, check sum of bond angles around C is near 360 deg (sp2 >= 348 deg, sp3 ~328 deg).
                if deg == 3 && bond_angle_sum_deg(atoms[idx].xyz, &full_adj[idx], atoms) < 348.0 {
                    return false;
                }
            }
            Elem::N => {
                if deg > 3 {
                    return false;
                }
            }
            Elem::O | Elem::S => {
                if deg > 2 {
                    return false;
                }
            }
            _ => return false,
        }
    }

    // Check ring coplanarity via all consecutive torsions < 12 degrees.
    let m = ring.len();
    for k in 0..m {
        let p0 = atoms[ring[k]].xyz;
        let p1 = atoms[ring[(k + 1) % m]].xyz;
        let p2 = atoms[ring[(k + 2) % m]].xyz;
        let p3 = atoms[ring[(k + 3) % m]].xyz;
        let dih = abs_dihedral_deg(p0, p1, p2, p3);
        if dih > 12.0 && (180.0 - dih).abs() > 12.0 {
            return false;
        }
    }

    true
}

fn bond_angle_sum_deg(center: [f32; 3], nbrs: &[usize], atoms: &[RawAtom]) -> f32 {
    let v0 = unit_vec(center, atoms[nbrs[0]].xyz);
    let v1 = unit_vec(center, atoms[nbrs[1]].xyz);
    let v2 = unit_vec(center, atoms[nbrs[2]].xyz);
    angle_deg(v0, v1) + angle_deg(v1, v2) + angle_deg(v2, v0)
}

fn unit_vec(from: [f32; 3], to: [f32; 3]) -> [f32; 3] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-8);
    [dx / len, dy / len, dz / len]
}

fn angle_deg(u: [f32; 3], v: [f32; 3]) -> f32 {
    let dot = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

fn abs_dihedral_deg(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> f32 {
    let b1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let b2 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let b3 = [p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]];
    let n1 = cross(b1, b2);
    let n2 = cross(b2, b3);
    let b2_len = (b2[0] * b2[0] + b2[1] * b2[1] + b2[2] * b2[2])
        .sqrt()
        .max(1.0e-8);
    let b2_u = [b2[0] / b2_len, b2[1] / b2_len, b2[2] / b2_len];
    let m1 = cross(n1, b2_u);
    let x = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2];
    let y = m1[0] * n2[0] + m1[1] * n2[1] + m1[2] * n2[2];
    y.atan2(x).to_degrees().abs()
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn classify_heavy_atom(
    atom: &RawAtom,
    atoms: &[RawAtom],
    nbrs: &[usize],
    adj: &[Vec<usize>],
    is_aromatic_c: bool,
    res_has_explicit_h: bool,
) -> (usize, f32) {
    match atom.elem {
        Elem::C => {
            let hetero_bonded = nbrs.iter().any(|&j| atoms[j].elem.is_ad_heteroatom());
            let ch = match (is_aromatic_c, hetero_bonded) {
                (false, false) => 0, // AliphaticCarbonXSHydrophobe
                (false, true) => 1,  // AliphaticCarbonXSNonHydrophobe
                (true, false) => 2,  // AromaticCarbonXSHydrophobe
                (true, true) => 3,   // AromaticCarbonXSNonHydrophobe
            };
            (ch, 1.90)
        }
        Elem::F => (4, 1.50),
        Elem::Cl => (4, 1.80),
        Elem::Br => (4, 2.00),
        Elem::I => (4, 2.20),
        Elem::N => {
            let h_bonded = nitrogen_is_h_donor(atom, atoms, nbrs, res_has_explicit_h);
            (if h_bonded { 6 } else { 5 }, 1.80)
        }
        Elem::O => {
            let h_bonded = oxygen_is_h_donor(atom, atoms, nbrs, adj);
            (if h_bonded { 8 } else { 7 }, 1.70)
        }
        Elem::S => (9, 2.00),
        Elem::P => (10, 2.10),
        Elem::Ca => (11, 1.20),
        Elem::Zn => (12, 1.20),
        Elem::Mg | Elem::Mn | Elem::Fe | Elem::OtherMetal => (13, 1.20),
        Elem::B => (13, 1.92),
        Elem::H => unreachable!(),
    }
}

/// Determines whether Nitrogen has a covalently attached polar hydrogen (`HD`) after
/// `gnina v1.3.3` `MolGetter` (`ARG NH1` charge fix + `AddHydrogens(true)`).
fn nitrogen_is_h_donor(
    atom: &RawAtom,
    atoms: &[RawAtom],
    nbrs: &[usize],
    res_has_explicit_h: bool,
) -> bool {
    // Explicit covalent N-H bond in PDB.
    if nbrs.iter().any(|&j| atoms[j].elem == Elem::H) {
        return true;
    }

    let heavy_deg = nbrs
        .iter()
        .filter(|&&j| !atoms[j].elem.is_hydrogen())
        .count();
    let res = atom.res_name.as_str();
    let name = atom.atom_name.as_str();

    // Peptide main-chain N.
    if !atom.is_hetatm && name == "N" {
        if res == "PRO" && heavy_deg >= 3 {
            return false;
        }
        return true;
    }

    // Standard amino-acid sidechains when explicit hydrogens were omitted.
    if !atom.is_hetatm {
        match (res, name) {
            ("LYS", "NZ")
            | ("ARG", "NE")
            | ("ARG", "NH1")
            | ("ARG", "NH2")
            | ("ASN", "ND2")
            | ("GLN", "NE2")
            | ("TRP", "NE1") => return true,
            ("HIS" | "HID" | "HIP" | "HSD" | "HSP", "ND1")
            | ("HIE" | "HIP" | "HSE" | "HSP", "NE2") => return true,
            ("HIE" | "HSE", "ND1") | ("HIS" | "HID" | "HSD", "NE2") => return false,
            _ => {}
        }
    }

    // Nucleic acid bases when explicit H is omitted.
    match (res, name) {
        ("A" | "DA" | "ADE", "N6")
        | ("G" | "DG" | "GUA", "N1" | "N2")
        | ("C" | "DC" | "CYT", "N4")
        | ("U" | "DU" | "URA" | "T" | "DT" | "THY", "N3") => return true,
        (
            "A" | "DA" | "ADE" | "G" | "DG" | "GUA" | "C" | "DC" | "CYT" | "U" | "DU" | "URA" | "T"
            | "DT" | "THY",
            _,
        ) => return false,
        _ => {}
    }

    // General HETATM / cofactor nitrogen without explicit H:
    // Primary amine / ammonia (`heavy_deg <= 1`, excluding sp nitrile C#N d < 1.21 A).
    if atom.formal_charge < 0 || res_has_explicit_h {
        return false;
    }
    if heavy_deg == 0 {
        return true;
    }
    if heavy_deg == 1 {
        let j = *nbrs
            .iter()
            .find(|&&k| !atoms[k].elem.is_hydrogen())
            .unwrap();
        let d = dist_sq(atom.xyz, atoms[j].xyz).sqrt();
        return d >= 1.22;
    }
    false
}

/// Default donor status for common protein oxygens lacking explicit H.
pub fn standard_residue_oxygen_donor(residue: &str, atom: &str) -> Option<bool> {
    match (residue, atom) {
        ("SER", "OG") | ("THR", "OG1") | ("TYR", "OH") => Some(true),
        ("ASP", "OD1" | "OD2") | ("GLU", "OE1" | "OE2") | ("ASN", "OD1")
        | ("GLN", "OE1") | (_, "O" | "OXT") => Some(false),
        _ => None,
    }
}

/// The other oxygen in an explicitly named neutral acid side chain (PDB2PQR naming).
pub fn neutral_acid_partner(residue: &str, atom: &str) -> Option<&'static str> {
    match (residue, atom) {
        ("ASH", "OD1") => Some("OD2"),
        ("ASH", "OD2") => Some("OD1"),
        ("GLH", "OE1") => Some("OE2"),
        ("GLH", "OE2") => Some("OE1"),
        _ => None,
    }
}

/// Infer a missing hydroxyl hydrogen only when both C–O bonds resolve the single bond.
pub fn inferred_acid_hydroxyl(
    squared_bond: f64,
    squared_partner_bond: f64,
    partner_has_hydrogen: bool,
    partner_is_anionic: bool,
) -> bool {
    // Retain explicit protonation. Near-symmetric bond lengths leave the site unassigned.
    !partner_has_hydrogen && !partner_is_anionic
        && squared_bond.sqrt() >= 1.31
        && squared_bond.sqrt() - squared_partner_bond.sqrt() >= 0.05
}

fn oxygen_is_h_donor(atom: &RawAtom, atoms: &[RawAtom], nbrs: &[usize], adj: &[Vec<usize>]) -> bool {
    // 1. Explicit covalent O-H bond in PDB (`d < 1.21 A` via `assign_bonds`).
    if nbrs.iter().any(|&j| atoms[j].elem == Elem::H) {
        return true;
    }

    // Anionic oxygen is an acceptor in the absence of an explicit O-H bond.
    if atom.formal_charge < 0 {
        return false;
    }
    // A metal-coordinated crystal water retains its polar hydrogens in GNINA.
    if matches!(atom.res_name.as_str(), "HOH" | "WAT" | "DOD") {
        return true;
    }

    let default = (!atom.is_hetatm)
        .then(|| standard_residue_oxygen_donor(&atom.res_name, &atom.atom_name))
        .flatten();
    if default == Some(false) {
        return false;
    }
    let neutral_pair = (!atom.is_hetatm)
        .then(|| neutral_acid_partner(&atom.res_name, &atom.atom_name))
        .flatten();

    let heavy_nbrs: Vec<usize> = nbrs
        .iter()
        .copied()
        .filter(|&j| !atoms[j].elem.is_hydrogen())
        .collect();
    let heavy_deg = heavy_nbrs.len();

    // 3. Water / isolated neutral oxygen (`HOH`, `WAT`, `DOD`, `heavy_deg == 0`) gets 2 implicit HD.
    if heavy_deg == 0 {
        return neutral_pair.is_none();
    }

    // 4. Bridging oxygen (ether, ester, phosphodiester: `heavy_deg >= 2`) has satisfied neutral valence (2).
    if heavy_deg >= 2 {
        return false;
    }

    if default == Some(true) {
        return true;
    }
    let carbon_idx = heavy_nbrs[0];
    let partner = &atoms[carbon_idx];
    if let Some(other_name) = neutral_pair {
        if partner.elem != Elem::C || partner.res_idx != atom.res_idx {
            return false;
        }
        return adj[carbon_idx].iter().copied().find(|&j| {
            let other = &atoms[j];
            other.elem == Elem::O && other.res_idx == atom.res_idx && other.atom_name == other_name
        }).is_some_and(|j| {
            inferred_acid_hydroxyl(
                dist_sq(atom.xyz, partner.xyz) as f64,
                dist_sq(atoms[j].xyz, partner.xyz) as f64,
                adj[j].iter().any(|&k| atoms[k].elem == Elem::H),
                atoms[j].formal_charge < 0,
            )
        });
    }

    // Modified residues and HETATM: distinguish single and double bonds geometrically.
    let d = dist_sq(atom.xyz, partner.xyz).sqrt();
    match partner.elem {
        // C-OH single bond (>= 1.31 A) vs C=O carbonyl (< 1.31 A).
        Elem::C => d >= 1.31,
        // P-OH single bond vs P=O phosphoryl oxygen:
        // Note: in PDB without explicit H, P=O (~1.48 A) is double-bonded while neutral P-OH (~1.54+ A) is single.
        Elem::P => d >= 1.53,
        Elem::S => d >= 1.52,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_acid_respects_group_charge_and_explicit_hydrogen() {
        // Geometry alone identifies OD2 as a hydroxyl candidate.
        assert!(inferred_acid_hydroxyl(1.34_f64.powi(2), 1.22_f64.powi(2), false, false));
        assert!(!inferred_acid_hydroxyl(1.34_f64.powi(2), 1.22_f64.powi(2), true, false));
        assert!(!inferred_acid_hydroxyl(1.34_f64.powi(2), 1.22_f64.powi(2), false, true));
        assert!(!inferred_acid_hydroxyl(1.32_f64.powi(2), 1.30_f64.powi(2), false, false));
    }

    #[test]
    fn missing_carbon_does_not_turn_carboxyl_oxygen_into_a_donor() {
        let pdb = concat!(
            "ATOM      1  OD1 ASP A  14       1.010   2.000   3.000  1.00 20.00           O  \n",
            "ATOM      2  OE1 GLH A  20       7.000   2.000   3.000  1.00 20.00           O  \n",
            "ATOM      3  OXT GLY A  21      12.000   2.000   3.000  1.00 20.00           O  \n",
            "HETATM    4  O   HOH A  31      17.000   2.000   3.000  1.00 20.00           O  \n",
        );
        let typed = type_receptor_pdb(pdb).expect("PDB typing");
        let channels: Vec<usize> = typed.iter().map(|atom| atom.channel).collect();
        assert_eq!(channels, [7, 7, 7, 8]);
    }

    #[test]
    fn test_5avf_carboxylates_respect_explicit_protonation() {
        // Exact coordinates and records from 5avf receptor.pdb:
        // ASP 157: OD1 (O, acceptor) -> ch 7, OD2 (O1-) -> ch 7
        // ASP 201: OD1 (acceptor) -> ch 7, OD2 (explicit HD2) -> ch 8
        // GLU 129: OE1 (O, neutral, with non-bonded TYR 155 HH at 1.518 A) -> ch 7, OE2 (O1-) -> ch 7
        let pdb = "\
ATOM   1164  CD  GLU A 129      17.441 155.146 144.370  1.00 18.67           C  \n\
ATOM   1165  OE1 GLU A 129      16.632 155.815 145.062  1.00 17.81           O  \n\
ATOM   1166  OE2 GLU A 129      18.681 155.199 144.496  1.00 16.58           O1-\n\
ATOM   1562  OH  TYR A 155      15.276 156.929 146.942  1.00 16.51           O  \n\
ATOM   1570  HH  TYR A 155      15.839 156.453 146.259  1.00  0.00           H  \n\
ATOM   1610  CG  ASP A 157      14.948 145.630 137.943  1.00 19.65           C  \n\
ATOM   1611  OD1 ASP A 157      14.181 144.816 138.502  1.00 19.69           O  \n\
ATOM   1612  OD2 ASP A 157      16.197 145.654 138.019  1.00 17.75           O1-\n\
ATOM   2241  CG  ASP A 201      22.843 139.046 146.849  1.00 15.83           C  \n\
ATOM   2242  OD1 ASP A 201      23.898 138.654 147.388  1.00 15.33           O  \n\
ATOM   2243  OD2 ASP A 201      22.815 139.776 145.752  1.00 16.34           O  \n\
ATOM   2248  HD2 ASP A 201      23.729 139.969 145.451  1.00  0.00           H  \n";

        let typed = type_receptor_pdb(pdb).expect("typing must succeed");
        // Expect 10 heavy atoms (2 explicit H excluded).
        assert_eq!(typed.len(), 10);

        // GLU 129: CD(1), OE1(7), OE2(7)
        assert_eq!(typed[0].channel, 1);
        assert_eq!(typed[1].channel, 7); // OE1 stays acceptor (ch 7) despite TYR HH H-bond at 1.518 A!
        assert_eq!(typed[2].channel, 7); // OE2 has O1- -> ch 7

        // TYR 155 OH with explicit HH -> ch 8
        assert_eq!(typed[3].channel, 8);

        // ASP 157: CG(1), OD1(7), OD2(7)
        assert_eq!(typed[4].channel, 1);
        assert_eq!(typed[5].channel, 7); // Standard carboxylate without an explicit proton
        assert_eq!(typed[6].channel, 7); // OD2 O1- -> ch 7

        // ASP 201: CG(1), OD1(7), OD2(8 via explicit HD2)
        assert_eq!(typed[7].channel, 1);
        assert_eq!(typed[8].channel, 7);
        assert_eq!(typed[9].channel, 8);
    }

    #[test]
    fn test_metals_halogens_boron_and_ca_disambiguation() {
        let pdb = "\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 10.00           C  \n\
HETATM    2 CA    CA A 401      10.000   0.000   0.000  1.00 10.00          CA  \n\
HETATM    3 ZN    ZN A 402      20.000   0.000   0.000  1.00 10.00          ZN  \n\
HETATM    4 MN    MN A 403      30.000   0.000   0.000  1.00 10.00          MN  \n\
HETATM    5  NA   NA A 404      40.000   0.000   0.000  1.00 10.00          NA  \n\
HETATM    6  B   lig A 405      50.000   0.000   0.000  1.00 10.00           B  \n\
HETATM    7  F   lig A 405      55.000   0.000   0.000  1.00 10.00           F  \n\
HETATM    8  CL  lig A 405      60.000   0.000   0.000  1.00 10.00          CL  \n\
HETATM    9  BR  lig A 405      65.000   0.000   0.000  1.00 10.00          BR  \n\
HETATM   10  I   lig A 405      70.000   0.000   0.000  1.00 10.00           I  \n";

        let typed = type_receptor_pdb(pdb).expect("typing must succeed");
        assert_eq!(typed.len(), 10);
        assert_eq!((typed[0].channel, typed[0].radius), (0, 1.90)); // ALA CA carbon
        assert_eq!((typed[1].channel, typed[1].radius), (11, 1.20)); // Calcium
        assert_eq!((typed[2].channel, typed[2].radius), (12, 1.20)); // Zinc
        assert_eq!((typed[3].channel, typed[3].radius), (13, 1.20)); // Manganese -> GenericMetal
        assert_eq!((typed[4].channel, typed[4].radius), (13, 1.20)); // Sodium -> GenericMetal
        assert_eq!((typed[5].channel, typed[5].radius), (13, 1.92)); // Boron -> ch 13, r=1.92
        assert_eq!((typed[6].channel, typed[6].radius), (4, 1.50)); // F
        assert_eq!((typed[7].channel, typed[7].radius), (4, 1.80)); // Cl
        assert_eq!((typed[8].channel, typed[8].radius), (4, 2.00)); // Br
        assert_eq!((typed[9].channel, typed[9].radius), (4, 2.20)); // I
    }

    #[test]
    fn test_altloc_selection_and_aromatic_carbon_hetero() {
        let pdb = "\
ATOM      1  CG  TYR A  10       0.000   0.000   0.000  1.00 10.00           C  \n\
ATOM      2  CZ  TYR A  10       2.800   0.000   0.000  1.00 10.00           C  \n\
ATOM      3  OH ATYR A  10       4.170   0.000   0.000  0.60 10.00           O  \n\
ATOM      4  OH BTYR A  10       4.170   0.500   0.000  0.40 10.00           O  \n";

        let typed = type_receptor_pdb(pdb).expect("typing must succeed");
        assert_eq!(typed.len(), 3);
        assert_eq!(typed[0].channel, 2); // TYR CG: aromatic C, not bonded to heteroatom
        assert_eq!(typed[1].channel, 3); // TYR CZ: aromatic C, bonded to OH
        assert_eq!(typed[2].channel, 8); // TYR OH altloc A: neutral hydroxyl -> ch 8
        assert_eq!(typed[2].xyz, [4.170, 0.000, 0.000]);
    }
}

#[cfg(test)]
mod pdbqt_tests {
    use super::*;

    fn line(serial: usize, name: &str, x: f32, y: f32, z: f32, ad: &str) -> String {
        format!(
            "ATOM  {serial:>5} {name:<4} GLY A   1    {x:>8.3}{y:>8.3}{z:>8.3}  0.00  0.00    +0.000 {ad:<2}"
        )
    }

    #[test]
    fn autodock_types_drive_the_channels() {
        // N with a polar hydrogen (donor), a carbon next to the nitrogen (non-hydrophobic), an
        // aromatic carbon, an acceptor oxygen and a lone acceptor nitrogen far away.
        let text = [
            line(1, "N", 0.0, 0.0, 0.0, "N"),
            line(2, "HN", 1.0, 0.0, 0.0, "HD"),
            line(3, "CA", -1.45, 0.0, 0.0, "C"),
            line(4, "CB", -2.95, 0.0, 0.0, "A"),
            line(5, "O", 20.0, 0.0, 0.0, "OA"),
            line(6, "ND", 30.0, 0.0, 0.0, "NA"),
        ]
        .join("
");
        let atoms = type_receptor_pdbqt(&text).unwrap();
        let channels: Vec<usize> = atoms.iter().map(|a| a.channel).collect();
        // N donor 6, C bonded to N 1, aromatic C bonded only to carbon 2, O acceptor 7, N acceptor 5
        assert_eq!(channels, vec![6, 1, 2, 7, 5]);
        assert!(type_receptor_pdbqt("ATOM      1  X   GLY A   1       0.000   0.000   0.000  0.00  0.00    +0.000 Qq").is_err());
    }
}
