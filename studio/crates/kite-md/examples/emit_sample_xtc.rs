use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};

use kite_md::write_xtc_frame;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_path = env::args()
        .nth(1)
        .ok_or("usage: emit_sample_xtc <output-path.xtc>")?;

    let natoms = 12usize;
    let box_angstrom = [42.5_f32, 0.0, 0.0, 0.0, 38.0, 0.0, 0.0, 0.0, 45.2];
    let steps = [0_i32, 500, 1000];
    let times_ps = [0.0_f32, 10.0, 20.0];

    let mut frames_coords: Vec<Vec<f32>> = Vec::with_capacity(steps.len());
    let file = File::create(&out_path)?;
    let mut writer = BufWriter::new(file);

    for (frame_idx, (&step, &time_ps)) in steps.iter().zip(times_ps.iter()).enumerate() {
        let mut coords = Vec::with_capacity(natoms * 3);
        let shift = f32::from(u8::try_from(frame_idx)?) * 0.35;
        for atom_idx in 0..natoms {
            let a = f32::from(u8::try_from(atom_idx)?);
            let x = 2.0 + a * 1.45 + shift + (a * 0.4).sin() * 0.6;
            let y = 5.0 + a * 0.95 - shift * 0.5 + (a * 0.7).cos() * 0.8;
            let z = 8.0 + a * 1.25 + shift * 0.8;
            coords.extend_from_slice(&[x, y, z]);
        }
        write_xtc_frame(
            &mut writer,
            step,
            time_ps,
            box_angstrom,
            &coords,
            1000.0,
        )?;
        frames_coords.push(coords);
    }
    writer.flush()?;

    let summary = json!({
        "natoms": natoms,
        "times_ps": times_ps,
        "box_angstrom": box_angstrom,
        "frames": frames_coords,
    });
    println!("{summary}");
    Ok(())
}
