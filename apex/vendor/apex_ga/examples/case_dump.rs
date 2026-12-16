//! Dev tool for the parity harness: prepares one case from raw files, runs a short GA, and writes
//!   OUT/case.json     every scorer and decoder array except the grids, the reduced receptor as PDBQT-like text
//!                     is OUT/receptor.pdbqt, the explicit-hydrogen ligand is OUT/ligand_h.sdf
//!   OUT/grids.f64     the four PLP grids, little-endian f64
//!   OUT/poses.json    candidate poses (all atoms) with the Rust grid terms, for the Python scorers
//!   case_dump RECEPTOR.pdb LIGAND.sdf BOX.json OUT
use apex_ga::prepare::{case, sdf};
use std::{env, fs};

fn f(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(",")
}
fn u<T: std::fmt::Display>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}
fn p2(v: &[[usize; 2]]) -> String {
    v.iter().map(|p| format!("[{},{}]", p[0], p[1])).collect::<Vec<_>>().join(",")
}
fn v3(v: &[[f64; 3]]) -> String {
    v.iter().map(|p| format!("[{:?},{:?},{:?}]", p[0], p[1], p[2])).collect::<Vec<_>>().join(",")
}

fn number_list(text: &str, key: &str) -> Vec<f64> {
    let start = text.find(&format!("\"{key}\"")).expect("key");
    let open = text[start..].find('[').unwrap() + start;
    let close = text[open..].find(']').unwrap() + open;
    text[open + 1..close].split(',').map(|t| t.trim().parse().unwrap()).collect()
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let (rec, lig, bx, out) = (&a[1], &a[2], &a[3], &a[4]);
    fs::create_dir_all(out).unwrap();
    let boxtext = fs::read_to_string(bx).unwrap();
    let center = number_list(&boxtext, "center_A");
    let size = number_list(&boxtext, "size_A");
    let spec = case::BoxSpec { center: [center[0], center[1], center[2]], size: [size[0], size[1], size[2]] };
    let c = case::prepare_case(
        &fs::read_to_string(rec).unwrap(),
        &fs::read_to_string(lig).unwrap(),
        &spec,
        &case::PrepOptions::default(),
    )
    .expect("prepare");
    fs::write(format!("{out}/receptor.pdbqt"), c.receptor.to_pdbqt_like()).unwrap();
    fs::write(format!("{out}/ligand_h.sdf"), sdf::write_molecule(&c.ligand.mol, "case")).unwrap();
    let s = &c.problem.scorer;
    let d = &c.problem.decode;
    let rot = c.ligand.rot_bonds.clone();
    let json = format!(
        "{{\"heavy\":[{}],\"cls\":[{}],\"gdim\":[{}],\"origin\":[{}],\"h\":{:?},\"shape\":[{}],\"cov_lo\":[{}],\"cov_hi\":[{}],\
\"lo\":[{}],\"hi\":[{}],\"root_heavy\":[{}],\"l_acc\":[{}],\"l_acc_o\":[{}],\"l_charge\":[{}],\"l_nb_ptr\":[{}],\"l_nb_idx\":[{}],\
\"l_don\":[{}],\"l_cho\":[{}],\"p_xyz\":[{}],\"p_charge\":[{}],\"p_nb_ptr\":[{}],\"p_nb_idx\":[{}],\"p_don\":[{}],\"p_acc\":[{}],\
\"p_acc_o\":[{}],\"p_cho_xyz\":[{}],\"p_cho_c\":[{}],\"eq14\":[{}],\"cp_m\":[{}],\"cp_xyz\":[{}],\"clash_pairs\":[{}],\
\"clash_rc\":[{}],\"tq\":[{}],\"phi0\":[{}],\"w\":[{}],\"rot\":[{}],\"n_tors\":{},\"o_acc\":{},\"n_acc\":{},\"o_don\":{},\"n_don\":{},\
\"o_hyd\":{},\"n_hyd\":{},\"acc_idx\":[{}],\"don_h\":[{}],\"apolar_idx\":[{}],\"don_pts\":[{}],\"acc_pts\":[{}],\"hyd_pts\":[{}],\
\"niche\":[{}],\"chrom_len\":{},\"stats\":{{\"waters\":{},\"apolar_h\":{},\"kept\":{},\"grid_s\":{:.3}}}}}",
        u(&s.heavy), u(&s.cls), u(&s.gdim), f(&s.origin), s.h, u(&s.shape), f(&s.cov_lo), f(&s.cov_hi), f(&s.lo), f(&s.hi),
        u(&s.root_heavy), u(&s.l_acc), u(&s.l_acc_o), u(&s.l_charge), u(&s.l_nb_ptr), u(&s.l_nb_idx), p2(&s.l_don),
        p2(&s.l_cho), v3(&s.p_xyz), u(&s.p_charge), u(&s.p_nb_ptr), u(&s.p_nb_idx), p2(&s.p_don), u(&s.p_acc), u(&s.p_acc_o),
        v3(&s.p_cho_xyz), u(&s.p_cho_c), u(&s.eq14), u(&s.cp_m), v3(&s.cp_xyz), p2(&s.clash_pairs), f(&s.clash_rc),
        s.tq.iter().map(|q| format!("[{},{},{},{}]", q[0], q[1], q[2], q[3])).collect::<Vec<_>>().join(","), f(&s.phi0), f(&s.w),
        p2(&rot), d.n_tors, d.o_acc, d.n_acc, d.o_don, d.n_don, d.o_hyd, d.n_hyd, u(&d.acc_idx), p2(&d.don_h), u(&d.apolar_idx),
        v3(&d.don_pts), v3(&d.acc_pts), v3(&d.hyd_pts), u(c.problem.niche_atoms()), c.problem.chromosome_length(),
        c.stats.receptor.waters_dropped, c.stats.receptor.apolar_h_dropped, c.stats.receptor.atoms_kept, c.stats.grid_seconds
    );
    fs::write(format!("{out}/case.json"), json).unwrap();
    let bytes: Vec<u8> = s.grids.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(format!("{out}/grids.f64"), bytes).unwrap();
    fs::write(format!("{out}/ttab.f64"), s.ttab.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();

    let settings = apex_ga::GaSettings { n_runs: 2, n_ops: 3000, polish_evals: 300, threads: 2, ..Default::default() };
    let t = std::time::Instant::now();
    let outcome = apex_ga::run(&c.problem, &settings, 20261119).expect("ga");
    let secs = t.elapsed().as_secs_f64();
    let mut poses = String::from("[");
    for (i, cand) in outcome.candidates.iter().take(40).enumerate() {
        let terms = s.terms(&cand.coords);
        poses.push_str(&format!(
            "{}{{\"run\":{},\"score\":{:?},\"coords\":[{}],\"terms\":[{}]}}",
            if i == 0 { "" } else { "," },
            cand.run,
            cand.score,
            v3(&cand.coords),
            f(&terms)
        ));
    }
    poses.push(']');
    fs::write(format!("{out}/poses.json"), format!("{{\"ga_seconds\":{secs:.3},\"n_candidates\":{},\"poses\":{poses}}}", outcome.candidates.len())).unwrap();
    eprintln!("candidates {} in {secs:.2}s", outcome.candidates.len());
}
