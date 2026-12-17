use apex_ga::{parse_box_json, search_archived_mmff94, GaSettings};
use std::{fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [receptor, ligand, ligand_tree, bounds, symmetry, output] = args.as_slice() else {
        return Err(
            "expected receptor.pdbqt ligand.sdf ligand.pdbqt box.json symmetry.json output.json"
                .into(),
        );
    };
    let settings = GaSettings {
        n_runs: 10,
        ..GaSettings::default()
    };
    let bounds = parse_box_json(&fs::read_to_string(bounds)?)?;
    let symmetry_maps: Vec<Vec<usize>> = serde_json::from_str(&fs::read_to_string(symmetry)?)?;
    let result = search_archived_mmff94(
        &fs::read_to_string(receptor)?,
        &fs::read_to_string(ligand)?,
        &fs::read_to_string(ligand_tree)?,
        &bounds,
        20261201,
        &settings,
        &symmetry_maps,
    )?;
    let poses: Vec<_> = result
        .poses
        .iter()
        .map(|pose| serde_json::json!({"xyz": pose.coordinates, "score": pose.native_score}))
        .collect();
    let record = serde_json::json!({
        "poses": poses,
        "candidate_count": result.candidate_count,
        "grid_seconds": result.grid_seconds,
        "ga_seconds": result.ga_seconds,
        "elapsed_seconds": result.elapsed_seconds
    });
    serde_json::to_writer(fs::File::create(output)?, &record)?;
    Ok(())
}
