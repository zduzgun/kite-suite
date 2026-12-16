use apex_ga::{parse_box_json, prepare::case::prepare_case_archived_mmff94};
use std::{fs, io::{BufWriter, Write}, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [receptor, ligand, ligand_tree, bounds, output] = args.as_slice() else {
        return Err("expected receptor.pdbqt ligand.sdf ligand.pdbqt box.json output".into());
    };
    let bounds = parse_box_json(&fs::read_to_string(bounds)?)?;
    let mut case = prepare_case_archived_mmff94(&fs::read_to_string(receptor)?, &fs::read_to_string(ligand)?,
                                               &fs::read_to_string(ligand_tree)?, &bounds)?;
    fs::create_dir_all(output)?;
    let grids = std::mem::take(&mut case.problem.scorer.grids);
    let mut grid = BufWriter::new(fs::File::create(output.join("grid.f64"))?);
    for value in grids { grid.write_all(&value.to_le_bytes())?; }
    grid.flush()?;
    let record = serde_json::json!({"decode": case.problem.decode, "scorer": case.problem.scorer,
                                   "rot_bonds": case.ligand.rot_bonds});
    serde_json::to_writer(fs::File::create(output.join("prepared.json"))?, &record)?;
    Ok(())
}
