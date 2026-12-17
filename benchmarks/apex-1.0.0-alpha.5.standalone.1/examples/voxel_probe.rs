#[path = "../src/score_layout.rs"]
mod score_layout;
use kite3_voxel::GridAtom;
use std::{fs, io::{BufWriter, Write}, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).map(PathBuf::from).collect::<Vec<_>>();
    let [receptor, ligand, grid_file] = args.as_slice() else {
        return Err("expected receptor.pdb ligand.sdf grid.f32".into());
    };
    let receptor = kite3_pdb_typing::type_receptor_pdb(&fs::read_to_string(receptor)?)?;
    let parsed = kite3_sdf_typing::parse_sdf(&fs::read_to_string(ligand)?)?;
    let [ligand] = parsed.as_slice() else {
        return Err("expected one ligand record".into());
    };
    let (types, center) = score_layout::prepare(ligand)?;
    let atoms = receptor.into_iter().map(|a| GridAtom { xyz: a.xyz, channel: a.channel, radius: a.radius })
        .chain(types)
        .collect::<Vec<_>>();
    let grid = kite3_voxel::voxelize(&atoms, center)?;
    let mut out = BufWriter::new(fs::File::create(grid_file)?);
    for value in grid {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    println!("{center:?}");
    Ok(())
}
