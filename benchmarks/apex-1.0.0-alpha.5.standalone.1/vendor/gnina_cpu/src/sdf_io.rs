//! Exact template-preserving SDF V2000 multi-pose writer.
//!
//! Holds the original `query.sdf` atom order, element symbols, chiral parity flags,
//! bond table, and `M  CHG` / `M  ...` property block strictly invariant while updating
//! only the `[0..30]` `x, y, z` columns of each atom (`0..N_sdf`).

use std::fs;
use std::path::Path;

pub struct SdfTemplate {
    pub header_lines: [String; 4],
    pub atom_tails: Vec<String>,
    pub body_after_atoms: Vec<String>,
}

pub struct PoseRecord {
    pub coordinates: Vec<[f32; 3]>,
    pub minimized_affinity: f64,
    pub minimized_intramol: f64,
}

impl SdfTemplate {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read SDF template {}: {e}", path.display()))?;
        let text = raw
            .strip_prefix('\u{feff}')
            .unwrap_or(&raw)
            .replace("\r\n", "\n");
        let all_lines: Vec<&str> = text.split('\n').collect();
        let rec_end = all_lines
            .iter()
            .position(|l| l.trim_end() == "$$$$")
            .unwrap_or(all_lines.len());
        let lines = &all_lines[..rec_end];
        if lines.len() < 4 {
            return Err("truncated SDF template header".to_string());
        }
        let counts = lines[3];
        let na: usize = counts
            .get(0..3)
            .ok_or("short SDF counts line")?
            .trim()
            .parse()
            .map_err(|_| "bad SDF atom count")?;
        let nb: usize = counts
            .get(3..6)
            .ok_or("short SDF counts line")?
            .trim()
            .parse()
            .map_err(|_| "bad SDF bond count")?;
        if lines.len() < 4 + na + nb {
            return Err("truncated SDF template body".to_string());
        }

        let header_lines = [
            lines[0].to_string(),
            lines[1].to_string(),
            lines[2].to_string(),
            lines[3].to_string(),
        ];

        let mut atom_tails = Vec::with_capacity(na);
        for k in 0..na {
            let l = lines[4 + k];
            if l.len() < 31 {
                return Err(format!("SDF atom line {} shorter than 31 chars", k + 1));
            }
            atom_tails.push(l[30..].to_string());
        }

        let mut body_after_atoms = Vec::new();
        for &l in &lines[4 + na..] {
            body_after_atoms.push(l.to_string());
            if l.trim_end() == "M  END" {
                break;
            }
        }

        Ok(Self {
            header_lines,
            atom_tails,
            body_after_atoms,
        })
    }

    pub fn write_poses(&self, out_path: &Path, poses: &[PoseRecord]) -> Result<(), String> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let mut buf = String::with_capacity(poses.len() * (self.atom_tails.len() * 80 + 256));
        for pose in poses {
            if pose.coordinates.len() != self.atom_tails.len() {
                return Err(format!(
                    "pose coordinate count {} != SDF atom count {}",
                    pose.coordinates.len(),
                    self.atom_tails.len()
                ));
            }
            for h in &self.header_lines {
                buf.push_str(h);
                buf.push('\n');
            }
            for (xyz, tail) in pose.coordinates.iter().zip(&self.atom_tails) {
                buf.push_str(&format!(
                    "{:10.4}{:10.4}{:10.4}{}\n",
                    xyz[0], xyz[1], xyz[2], tail
                ));
            }
            for b in &self.body_after_atoms {
                buf.push_str(b);
                buf.push('\n');
            }
            buf.push_str(&format!(
                "> <minimizedAffinity>\n{:.5}\n\n> <intramolEnergy>\n{:.5}\n\n$$$$\n",
                pose.minimized_affinity, pose.minimized_intramol
            ));
        }
        fs::write(out_path, buf)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))
    }
}
