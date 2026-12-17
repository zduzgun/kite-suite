//! Minimal MDL V2000 reader: one molecule in, a [`Mol`] out, atom order untouched.
//!
//! Only what ligand preparation needs: element, coordinates, formal charge (atom block charge code, then
//! `M  CHG` which overrides it, as RDKit does) and bond order. Aromatic bond type 4 is refused because the
//! product input is Kekule; query bond types, 3D flags and stereo parities are ignored.

use super::mol::{atomic_number, Atom, Bond, Mol};

pub fn parse_molecule(text: &str) -> Result<Mol, String> {
    let lines: Vec<&str> = text.lines().collect();
    let counts = lines
        .get(3)
        .filter(|l| l.contains("V2000"))
        .ok_or("an SDF V2000 molecule is required")?;
    let field = |s: &str, from: usize, to: usize| -> Result<usize, String> {
        s.get(from..to)
            .map(str::trim)
            .and_then(|t| t.parse::<usize>().ok())
            .ok_or_else(|| "malformed counts line".to_string())
    };
    let n_atoms = field(counts, 0, 3)?;
    let n_bonds = field(counts, 3, 6)?;
    if n_atoms == 0 {
        return Err("the molecule has no atoms".into());
    }
    let atom_lines = lines
        .get(4..4 + n_atoms)
        .ok_or("truncated atom block")?;
    let mut atoms = Vec::with_capacity(n_atoms);
    for (i, line) in atom_lines.iter().enumerate() {
        let coord = |from: usize| -> Result<f64, String> {
            line.get(from..from + 10)
                .map(str::trim)
                .and_then(|t| t.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("atom {}: unreadable coordinate", i + 1))
        };
        let symbol = line
            .get(31..34)
            .map(str::trim)
            .ok_or_else(|| format!("atom {}: short line", i + 1))?;
        let z = atomic_number(symbol)
            .ok_or_else(|| format!("atom {}: element {symbol:?} is not supported", i + 1))?;
        let code = line
            .get(36..39)
            .map(str::trim)
            .and_then(|t| t.parse::<i32>().ok())
            .unwrap_or(0);
        let charge = match code {
            1 => 3,
            2 => 2,
            3 => 1,
            5 => -1,
            6 => -2,
            7 => -3,
            _ => 0,
        };
        atoms.push(Atom {
            z,
            charge,
            xyz: [coord(0)?, coord(10)?, coord(20)?],
        });
    }
    let bond_lines = lines
        .get(4 + n_atoms..4 + n_atoms + n_bonds)
        .ok_or("truncated bond block")?;
    let mut bonds = Vec::with_capacity(n_bonds);
    for (i, line) in bond_lines.iter().enumerate() {
        let a = field(line, 0, 3)?;
        let b = field(line, 3, 6)?;
        let order = field(line, 6, 9)? as u8;
        if a == 0 || b == 0 || a > n_atoms || b > n_atoms {
            return Err(format!("bond {}: atom index out of range", i + 1));
        }
        if order == 4 {
            return Err(format!(
                "bond {}: aromatic bond type 4; the ligand must be written in Kekule form",
                i + 1
            ));
        }
        bonds.push(Bond { a: a - 1, b: b - 1, order });
    }
    // M  CHG overrides the atom block charges.
    let tail = &lines[4 + n_atoms + n_bonds..];
    let mut overridden = false;
    for line in tail {
        if line.trim_end() == "M  END" {
            break;
        }
        if let Some(rest) = line.strip_prefix("M  CHG") {
            let mut parts = rest.split_whitespace();
            let count: usize = parts
                .next()
                .and_then(|t| t.parse().ok())
                .ok_or("malformed M  CHG line")?;
            if !overridden {
                for atom in &mut atoms {
                    atom.charge = 0;
                }
                overridden = true;
            }
            for _ in 0..count {
                let idx: usize = parts
                    .next()
                    .and_then(|t| t.parse().ok())
                    .ok_or("malformed M  CHG line")?;
                let q: i32 = parts
                    .next()
                    .and_then(|t| t.parse().ok())
                    .ok_or("malformed M  CHG line")?;
                let atom = atoms
                    .get_mut(idx.wrapping_sub(1))
                    .ok_or("M  CHG atom index out of range")?;
                atom.charge = q;
            }
        }
    }
    Mol::new(atoms, bonds)
}

/// Writes a V2000 block (no properties), element and bond orders only; used to hand a prepared ligand to
/// the Python reference in the parity harness.
pub fn write_molecule(mol: &Mol, title: &str) -> String {
    use super::mol::element_symbol;
    use std::fmt::Write as _;
    let mut out = String::new();
    writeln!(out, "{title}\n  apex_ga\n").unwrap();
    writeln!(out, "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000", mol.len(), mol.bonds.len()).unwrap();
    for a in &mol.atoms {
        let code = match a.charge {
            3 => 1,
            2 => 2,
            1 => 3,
            -1 => 5,
            -2 => 6,
            -3 => 7,
            _ => 0,
        };
        writeln!(
            out,
            "{:10.4}{:10.4}{:10.4} {:<3} 0{:>3}  0  0  0  0  0  0  0  0  0  0",
            a.xyz[0],
            a.xyz[1],
            a.xyz[2],
            element_symbol(a.z),
            code
        )
        .unwrap();
    }
    for b in &mol.bonds {
        writeln!(out, "{:>3}{:>3}{:>3}  0", b.a + 1, b.b + 1, b.order).unwrap();
    }
    let charged: Vec<(usize, i32)> = mol
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.charge != 0)
        .map(|(i, a)| (i + 1, a.charge))
        .collect();
    for chunk in charged.chunks(8) {
        write!(out, "M  CHG{:>3}", chunk.len()).unwrap();
        for (i, q) in chunk {
            write!(out, " {:>3} {:>3}", i, q).unwrap();
        }
        writeln!(out).unwrap();
    }
    writeln!(out, "M  END").unwrap();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACETATE: &str = "acetate\n  test\n\n  4  3  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0\n    1.5000    0.0000    0.0000 C   0  0  0  0  0  0\n    2.2000    1.1000    0.0000 O   0  0  0  0  0  0\n    2.2000   -1.1000    0.0000 O   0  5  0  0  0  0\n  1  2  1  0\n  2  3  2  0\n  2  4  1  0\nM  END\n$$$$\n";

    #[test]
    fn reads_atoms_charges_and_bonds_in_file_order() {
        let m = parse_molecule(ACETATE).unwrap();
        assert_eq!(m.len(), 4);
        assert_eq!(m.atoms[3].charge, -1);
        assert_eq!(m.atoms[2].z, 8);
        assert_eq!(m.bonds.len(), 3);
        assert_eq!(m.bonds[1].order, 2);
        assert_eq!(m.atoms[1].xyz, [1.5, 0.0, 0.0]);
    }

    #[test]
    fn m_chg_overrides_the_atom_block_and_round_trips() {
        let text = ACETATE.replace("M  END", "M  CHG  1   3  -1\nM  END");
        let m = parse_molecule(&text).unwrap();
        assert_eq!(m.atoms[3].charge, 0, "M  CHG replaces the atom block charges");
        assert_eq!(m.atoms[2].charge, -1);
        let again = parse_molecule(&write_molecule(&m, "t")).unwrap();
        assert_eq!(again.len(), m.len());
        for (a, b) in again.atoms.iter().zip(&m.atoms) {
            assert_eq!((a.z, a.charge), (b.z, b.charge));
            for d in 0..3 {
                assert!((a.xyz[d] - b.xyz[d]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn refuses_what_it_cannot_represent() {
        assert!(parse_molecule(&ACETATE.replace("  2  4  1  0", "  2  4  4  0"))
            .unwrap_err()
            .contains("Kekule"));
        assert!(parse_molecule(&ACETATE.replace(" O   0  5", " Xx  0  5"))
            .unwrap_err()
            .contains("not supported"));
        assert!(parse_molecule("a\nb\n\n  1  0  0\n").is_err());
    }
}
