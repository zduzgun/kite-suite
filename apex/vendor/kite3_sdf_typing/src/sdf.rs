//! Minimal, strict-enough MDL V2000 SDF reader (std only).
//!
//! Reads every molecule of a multi-molecule SDF. It keeps what the GNINA reference preparation consumes for a
//! ligand: element, coordinates, formal charge (atom block and `M  CHG`), bond list and bond order.
//! Stereo flags, 2D/3D flag, data items and everything after `M  END` are ignored.

/// Atom exactly as written in the file.
#[derive(Clone, Debug)]
pub struct InAtom {
    pub element: u8,
    pub symbol: String,
    pub xyz: [f64; 3],
    pub charge: i32,
}

/// Bond exactly as written in the file (0-based atom indices).
#[derive(Clone, Debug)]
pub struct InBond {
    pub a: usize,
    pub b: usize,
    pub order: u8,
}

/// One ligand read from an SDF.
#[derive(Clone, Debug)]
pub struct Ligand {
    /// First line of the molecule block (often empty).
    pub name: String,
    pub atoms: Vec<InAtom>,
    pub bonds: Vec<InBond>,
}

const SYMBOLS: [&str; 87] = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce",
    "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir",
    "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
];

/// Atomic number for an element symbol (`D` and `T` are hydrogen isotopes).
pub fn atomic_number(sym: &str) -> Option<u8> {
    match sym {
        "D" | "T" => return Some(1),
        _ => {}
    }
    SYMBOLS.iter().position(|s| *s == sym).filter(|&z| z > 0).map(|z| z as u8)
}

fn field<'a>(line: &'a str, from: usize, to: usize) -> &'a str {
    let end = to.min(line.len());
    if from >= end {
        ""
    } else {
        line.get(from..end).unwrap_or("")
    }
}

fn parse_f(s: &str, what: &str, mol: usize) -> Result<f64, String> {
    s.trim().parse::<f64>().map_err(|_| format!("molecule {}: bad {} field {:?}", mol + 1, what, s))
}

fn parse_u(s: &str, what: &str, mol: usize) -> Result<usize, String> {
    s.trim().parse::<usize>().map_err(|_| format!("molecule {}: bad {} field {:?}", mol + 1, what, s))
}

/// Read a V3000 connection table (the lines after the counts line, up to and including `M  END`).
/// Coordinates keep full `f64` precision, explicit hydrogens are kept, `CHG=` sets the formal charge.
fn parse_v3000_block<'a, I: Iterator<Item = &'a str>>(lines: &mut I, mol: usize) -> Result<(Vec<InAtom>, Vec<InBond>), String> {
    let mut records: Vec<String> = Vec::new();
    let mut carry = String::new();
    let mut saw_end = false;
    for l in lines.by_ref() {
        if l.trim_end() == "M  END" {
            saw_end = true;
            break;
        }
        let Some(body) = l.strip_prefix("M  V30 ") else { continue };
        let body = body.trim_end();
        if let Some(head) = body.strip_suffix('-') {
            carry.push_str(head);
            continue;
        }
        carry.push_str(body);
        records.push(std::mem::take(&mut carry));
    }
    if !saw_end {
        return Err(format!("molecule {}: V3000 block lacks M  END", mol + 1));
    }
    let mut atoms: Vec<InAtom> = Vec::new();
    let mut bonds: Vec<InBond> = Vec::new();
    let mut counts: Option<(usize, usize)> = None;
    let mut block = "";
    for rec in &records {
        let t: Vec<&str> = rec.split_whitespace().collect();
        match t.as_slice() {
            ["BEGIN", "CTAB"] | ["END", "CTAB"] => {}
            ["BEGIN", "ATOM"] => block = "atom",
            ["BEGIN", "BOND"] => block = "bond",
            ["END", "ATOM"] | ["END", "BOND"] => block = "",
            ["BEGIN", other] => return Err(format!("molecule {}: unsupported V3000 block {other}", mol + 1)),
            ["COUNTS", na, nb, ..] => counts = Some((parse_u(na, "V3000 atom count", mol)?, parse_u(nb, "V3000 bond count", mol)?)),
            [index, kind, x, y, z, _aamap, props @ ..] if block == "atom" => {
                let k = atoms.len() + 1;
                if parse_u(index, "V3000 atom index", mol)? != k {
                    return Err(format!("molecule {}: V3000 atom index {index} out of order", mol + 1));
                }
                let symbol = kind.trim_matches('"').to_string();
                let element = atomic_number(&symbol)
                    .ok_or_else(|| format!("molecule {}: unsupported atom symbol {:?} (atom {})", mol + 1, symbol, k))?;
                let mut charge = 0;
                for prop in props {
                    if let Some(v) = prop.strip_prefix("CHG=") {
                        charge = v.parse::<i32>().map_err(|_| format!("molecule {}: bad CHG on atom {k}", mol + 1))?;
                    }
                }
                atoms.push(InAtom {
                    element,
                    symbol,
                    xyz: [parse_f(x, "x", mol)?, parse_f(y, "y", mol)?, parse_f(z, "z", mol)?],
                    charge,
                });
            }
            [index, kind, a, b, ..] if block == "bond" => {
                let k = bonds.len() + 1;
                if parse_u(index, "V3000 bond index", mol)? != k {
                    return Err(format!("molecule {}: V3000 bond index {index} out of order", mol + 1));
                }
                let (a, b, t) = (parse_u(a, "bond atom 1", mol)?, parse_u(b, "bond atom 2", mol)?, parse_u(kind, "bond order", mol)?);
                if a == 0 || b == 0 || a > atoms.len() || b > atoms.len() || a == b {
                    return Err(format!("molecule {}: bond references atom outside 1..{}", mol + 1, atoms.len()));
                }
                if !(1..=3).contains(&t) {
                    return Err(format!("molecule {}: bond order {} (aromatic/query bond types) is not supported; kekulize the input", mol + 1, t));
                }
                bonds.push(InBond { a: a - 1, b: b - 1, order: t as u8 });
            }
            _ => {}
        }
    }
    let (na, nb) = counts.ok_or_else(|| format!("molecule {}: V3000 block lacks COUNTS", mol + 1))?;
    if atoms.len() != na || bonds.len() != nb {
        return Err(format!("molecule {}: V3000 counts {na}/{nb} do not match the blocks", mol + 1));
    }
    Ok((atoms, bonds))
}

/// Parse a (multi-molecule) V2000 SDF text.
pub fn parse_sdf(text: &str) -> Result<Vec<Ligand>, String> {
    let text = text.replace("\r\n", "\n");
    let mut out = Vec::new();
    let mut lines = text.split('\n').peekable();
    let mut mol_index = 0usize;
    loop {
        // skip blank lines between records (but a molecule block starts with its title line, possibly empty)
        // A record is: title, program line, comment line, counts line.
        let title = match lines.next() {
            Some(t) => t,
            None => break,
        };
        // trailing empty string at the end of the text
        if title.trim().is_empty() && lines.peek().is_none() {
            break;
        }
        let _prog = lines.next().ok_or_else(|| format!("molecule {}: truncated header", mol_index + 1))?;
        let _comment = lines.next().ok_or_else(|| format!("molecule {}: truncated header", mol_index + 1))?;
        let counts = lines.next().ok_or_else(|| format!("molecule {}: missing counts line", mol_index + 1))?;
        if counts.contains("V3000") {
            let (atoms, bonds) = parse_v3000_block(&mut lines, mol_index)?;
            for l in lines.by_ref() {
                if l.trim_end() == "$$$$" {
                    break;
                }
            }
            out.push(Ligand { name: title.trim().to_string(), atoms, bonds });
            mol_index += 1;
            continue;
        }
        let na = parse_u(field(counts, 0, 3), "atom count", mol_index)?;
        let nb = parse_u(field(counts, 3, 6), "bond count", mol_index)?;
        let mut atoms = Vec::with_capacity(na);
        for k in 0..na {
            let l = lines.next().ok_or_else(|| format!("molecule {}: truncated atom block", mol_index + 1))?;
            let (x, y, z, sym, chg_code) = if l.len() >= 34 && l.is_char_boundary(31) && l.is_char_boundary(34) {
                (
                    parse_f(field(l, 0, 10), "x", mol_index)?,
                    parse_f(field(l, 10, 20), "y", mol_index)?,
                    parse_f(field(l, 20, 30), "z", mol_index)?,
                    field(l, 31, 34).trim().to_string(),
                    field(l, 36, 39).trim().parse::<i32>().unwrap_or(0),
                )
            } else {
                let t: Vec<&str> = l.split_whitespace().collect();
                if t.len() < 4 {
                    return Err(format!("molecule {}: atom line {} too short", mol_index + 1, k + 1));
                }
                (
                    parse_f(t[0], "x", mol_index)?,
                    parse_f(t[1], "y", mol_index)?,
                    parse_f(t[2], "z", mol_index)?,
                    t[3].to_string(),
                    0,
                )
            };
            let element = atomic_number(&sym)
                .ok_or_else(|| format!("molecule {}: unsupported atom symbol {:?} (atom {})", mol_index + 1, sym, k + 1))?;
            // MDL charge code: 1=+3 2=+2 3=+1 4=doublet radical 5=-1 6=-2 7=-3
            let charge = match chg_code {
                1 => 3,
                2 => 2,
                3 => 1,
                5 => -1,
                6 => -2,
                7 => -3,
                _ => 0,
            };
            atoms.push(InAtom { element, symbol: sym, xyz: [x, y, z], charge });
        }
        let mut bonds = Vec::with_capacity(nb);
        for _ in 0..nb {
            let l = lines.next().ok_or_else(|| format!("molecule {}: truncated bond block", mol_index + 1))?;
            let (a, b, t) = if l.len() >= 9 {
                (
                    parse_u(field(l, 0, 3), "bond atom 1", mol_index)?,
                    parse_u(field(l, 3, 6), "bond atom 2", mol_index)?,
                    parse_u(field(l, 6, 9), "bond order", mol_index)?,
                )
            } else {
                let t: Vec<&str> = l.split_whitespace().collect();
                if t.len() < 3 {
                    return Err(format!("molecule {}: bond line too short", mol_index + 1));
                }
                (parse_u(t[0], "bond atom 1", mol_index)?, parse_u(t[1], "bond atom 2", mol_index)?, parse_u(t[2], "bond order", mol_index)?)
            };
            if a == 0 || b == 0 || a > na || b > na || a == b {
                return Err(format!("molecule {}: bond references atom outside 1..{}", mol_index + 1, na));
            }
            if !(1..=3).contains(&t) {
                return Err(format!(
                    "molecule {}: bond order {} (aromatic/query bond types) is not supported; kekulize the input",
                    mol_index + 1,
                    t
                ));
            }
            bonds.push(InBond { a: a - 1, b: b - 1, order: t as u8 });
        }
        // properties block until M  END, then skip data items up to $$$$
        for l in lines.by_ref() {
            if l.starts_with("M  CHG") {
                let t: Vec<&str> = l.split_whitespace().collect();
                // M CHG n a1 v1 a2 v2 ...
                if t.len() >= 3 {
                    let n: usize = t[2].parse().map_err(|_| format!("molecule {}: bad M  CHG line", mol_index + 1))?;
                    for p in 0..n {
                        let ia = t.get(3 + 2 * p).and_then(|s| s.parse::<usize>().ok());
                        let iv = t.get(4 + 2 * p).and_then(|s| s.parse::<i32>().ok());
                        match (ia, iv) {
                            (Some(ia), Some(iv)) if ia >= 1 && ia <= na => atoms[ia - 1].charge = iv,
                            _ => return Err(format!("molecule {}: bad M  CHG entry", mol_index + 1)),
                        }
                    }
                }
            } else if l.trim_end() == "$$$$" {
                break;
            }
        }
        out.push(Ligand { name: title.trim().to_string(), atoms, bonds });
        mol_index += 1;
    }
    if out.is_empty() {
        return Err("no molecule found in SDF text".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAURINE: &str = "taurine\n  KITE3_RS          3D\n\n  7  6  0  0  0  0  0  0  0  0999 V2000\n   25.4161  141.5403  146.8726 N   0  0  0  0  0  0  0  0  0  0  0  0\n   24.1631  141.5294  146.0540 C   0  0  0  0  0  0  0  0  0  0  0  0\n   23.8638  142.9235  145.5705 C   0  0  0  0  0  0  0  0  0  0  0  0\n   25.1007  143.3493  144.3991 S   0  0  0  0  0  0  0  0  0  0  0  0\n   24.6308  144.6560  143.9538 O   0  0  0  0  0  0  0  0  0  0  0  0\n   26.3089  143.3380  145.2090 O   0  0  0  0  0  0  0  0  0  0  0  0\n   24.9586  142.2674  143.4316 O   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\n  2  3  1  0  0  0  0\n  3  4  1  0  0  0  0\n  4  5  2  0  0  0  0\n  4  6  2  0  0  0  0\n  4  7  1  0  0  0  0\nM  CHG  2   1   1   7  -1\nM  END\n>  <X>\n1\n\n$$$$\n";

    #[test]
    fn parses_taurine_block() {
        let l = parse_sdf(TAURINE).unwrap();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].atoms.len(), 7);
        assert_eq!(l[0].bonds.len(), 6);
        assert_eq!(l[0].atoms[0].element, 7);
        assert_eq!(l[0].atoms[0].charge, 1);
        assert_eq!(l[0].atoms[6].charge, -1);
        assert_eq!(l[0].bonds[3].order, 2);
    }

    #[test]
    fn two_molecules_and_empty_title() {
        let two = format!("{}{}", TAURINE, TAURINE.replacen("taurine", "", 1));
        let l = parse_sdf(&two).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l[1].name, "");
    }

    #[test]
    fn rejects_v3000_and_aromatic_bond_type() {
        assert!(parse_sdf("a\nb\nc\n  0  0  0  0  0  0  0  0  0  0999 V3000\n").is_err());
        let bad = TAURINE.replace("  1  2  1  0  0  0  0", "  1  2  4  0  0  0  0");
        assert!(parse_sdf(&bad).is_err());
    }
}

#[cfg(test)]
mod v3000_tests {
    use super::*;

    const V3000: &str = "taurine
  test

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 3 2 0 0 0
M  V30 BEGIN ATOM
M  V30 1 N 25.41612345 141.5403 146.8726 0 CHG=1
M  V30 2 C 24.1631 141.5294 146.054 0
M  V30 3 H 25.9 141.6 147.5 0
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 1 1 3
M  V30 END BOND
M  V30 END CTAB
M  END
> <X>
1

$$$$
";

    #[test]
    fn v3000_is_read_with_full_precision_charge_and_hydrogens() {
        let l = parse_sdf(V3000).unwrap();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].atoms.len(), 3);
        assert_eq!(l[0].bonds.len(), 2);
        assert_eq!(l[0].atoms[0].xyz[0], 25.41612345);
        assert_eq!(l[0].atoms[0].charge, 1);
        assert_eq!(l[0].atoms[2].element, 1);
    }
}
