//! Dev tool for the parity harness: prepares each SDF and prints one JSON line with every ligand-side array,
//! and writes the explicit-hydrogen molecule to APEX_GA_H_DIR/<case>.sdf for the Python reference.
//!   ligand_dump FILE.sdf...        (case name = parent directory name)
use apex_ga::prepare::{ligand, sdf};
use std::{env, fs, path::Path};

fn list<T: std::fmt::Display>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn main() {
    let dir = env::var("APEX_GA_H_DIR").expect("APEX_GA_H_DIR");
    fs::create_dir_all(&dir).unwrap();
    let mut out = String::new();
    for arg in env::args().skip(1) {
        let case = Path::new(&arg)
            .parent()
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap();
        let text = fs::read_to_string(&arg).unwrap();
        match ligand::prepare_ligand(&text, true) {
            Err(e) => out.push_str(&format!("{{\"case\":{case:?},\"error\":{e:?}}}\n")),
            Ok(l) => {
                fs::write(format!("{dir}/{case}.sdf"), sdf::write_molecule(&l.mol, &case)).unwrap();
                let smarts = ligand::rotatable_bonds(&l.mol, &l.perception, false);
                let pairs = |v: &[[usize; 2]]| {
                    v.iter().map(|p| format!("[{},{}]", p[0], p[1])).collect::<Vec<_>>().join(",")
                };
                let t = &l.topology;
                out.push_str(&format!(
                    "{{\"case\":{case:?},\"n_input\":{},\"ptype\":[{}],\"charge\":[{}],\"donor_h\":[{}],\"cho_h\":[{}],\
\"smarts_rot\":[{}],\"rot\":[{}],\"tors_heavy\":[{}],\"root\":[{}],\"center\":[{}],\"order\":[{}],\
\"moving\":[{}],\"quads\":[{}],\"phi0\":[{}],\"clash_pairs\":[{}],\"clash_rc\":[{}],\"table\":[{}]}}\n",
                    l.n_input,
                    list(&l.types.ptype),
                    list(&l.types.charge),
                    pairs(&l.types.donor_h),
                    pairs(&l.types.cho_h),
                    pairs(&smarts),
                    pairs(&l.rot_bonds),
                    l.tors_heavy.iter().map(|&b| (b as u8).to_string()).collect::<Vec<_>>().join(","),
                    list(t.root()),
                    t.center().iter().map(|v| format!("{v:.12}")).collect::<Vec<_>>().join(","),
                    list(&t.pose_arrays().order),
                    (0..l.rot_bonds.len())
                        .map(|i| format!("[{}]", list(t.moving(i))))
                        .collect::<Vec<_>>()
                        .join(","),
                    l.quads.iter().map(|q| format!("[{},{},{},{}]", q[0], q[1], q[2], q[3])).collect::<Vec<_>>().join(","),
                    l.phi0.iter().map(|v| format!("{v:.12}")).collect::<Vec<_>>().join(","),
                    pairs(&l.clash_pairs),
                    l.clash_rc.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(","),
                    l.torsion_table.iter().map(|v| format!("{v:.10}")).collect::<Vec<_>>().join(","),
                ));
            }
        }
    }
    print!("{out}");
}
