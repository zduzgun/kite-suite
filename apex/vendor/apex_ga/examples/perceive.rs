//! Dev tool for the parity harness: perceives each SDF given on the command line and prints one JSON line per
//! molecule with the per-atom values the Python reference is compared against.
//!   perceive [--with-h] FILE.sdf...
//! `--with-h` first adds hydrogens (the molecule the typing actually sees) and also writes `FILE.h.sdf`
//! next to a copy placed in the directory given by APEX_GA_H_DIR, so the Python side can load the same
//! explicit-hydrogen molecule.
use apex_ga::prepare::{mol::Hyb, sdf};
use std::{env, fs};

fn main() {
    let mut with_h = false;
    let mut out = String::new();
    for arg in env::args().skip(1) {
        if arg == "--with-h" {
            with_h = true;
            continue;
        }
        let text = fs::read_to_string(&arg).expect("read sdf");
        let mut mol = match sdf::parse_molecule(&text) {
            Ok(m) => m,
            Err(e) => {
                out.push_str(&format!("{{\"file\":{arg:?},\"error\":{e:?}}}\n"));
                continue;
            }
        };
        if with_h {
            mol = mol.with_explicit_hydrogens().expect("hydrogens");
            if let Ok(dir) = env::var("APEX_GA_H_DIR") {
                let name = std::path::Path::new(&arg)
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "mol".into());
                fs::create_dir_all(&dir).expect("dir");
                fs::write(format!("{dir}/{name}.sdf"), sdf::write_molecule(&mol, &name)).expect("write");
            }
        }
        let p = mol.perceive();
        out.push_str(&format!("{{\"file\":{arg:?},\"atoms\":["));
        for i in 0..mol.len() {
            let hyb = match p.hyb[i] {
                Hyb::S => 1,
                Hyb::Sp => 2,
                Hyb::Sp2 => 3,
                Hyb::Sp3 => 4,
                Hyb::Other => 0,
            };
            out.push_str(&format!(
                "{}[{},{},{},{},{}]",
                if i == 0 { "" } else { "," },
                mol.atoms[i].z,
                p.aromatic_atom[i] as u8,
                hyb,
                p.implicit_h[i],
                p.atom_in_ring[i] as u8
            ));
        }
        out.push_str("],\"aromatic_bonds\":[");
        let ab: Vec<String> = (0..mol.bonds.len())
            .filter(|&b| p.aromatic_bond[b])
            .map(|b| b.to_string())
            .collect();
        out.push_str(&ab.join(","));
        out.push_str("]}\n");
    }
    print!("{out}");
}
