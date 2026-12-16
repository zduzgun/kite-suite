use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

use crate::error::MdError;

#[derive(Debug, Clone)]
pub struct PdbModelFrameIndex {
    pub start_offset: u64,
    pub end_offset: u64,
    pub step: i32,
    pub time_ps: f32,
}

#[derive(Debug, Clone)]
pub struct PdbTrajectoryIndex {
    pub natoms: usize,
    pub frames: Vec<PdbModelFrameIndex>,
}

/// Indexes multi-MODEL `.pdb` files by scanning byte boundaries once in constant memory.
pub fn index_pdb_trajectory<R: Read + Seek>(
    reader: &mut R,
    path_label: &str,
) -> Result<PdbTrajectoryIndex, MdError> {
    let total_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;

    let mut br = BufReader::new(reader);
    let mut frames: Vec<PdbModelFrameIndex> = Vec::new();
    let mut line = String::new();
    let mut cur_start: Option<u64> = None;
    let mut cur_step: i32 = 0;
    let mut cur_atoms: usize = 0;
    let mut expected_atoms: Option<usize> = None;

    loop {
        let pos = br.stream_position().map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        line.clear();
        let read_bytes = br.read_line(&mut line).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if read_bytes == 0 {
            break;
        }
        let rec = line.get(0..6).map(str::trim).unwrap_or("");
        if rec == "MODEL" {
            cur_start = Some(pos);
            cur_atoms = 0;
            cur_step = line
                .get(6..)
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(frames.len() as i32 + 1);
        } else if rec == "ENDMDL" {
            if let Some(start) = cur_start.take() {
                if cur_atoms > 0 {
                    if let Some(exp) = expected_atoms {
                        if exp != cur_atoms {
                            return Err(MdError::InvalidInput(format!(
                                "PDB trajectory model atom count mismatch: expected {exp}, got {cur_atoms}"
                            )));
                        }
                    } else {
                        expected_atoms = Some(cur_atoms);
                    }
                    let idx = frames.len();
                    frames.push(PdbModelFrameIndex {
                        start_offset: start,
                        end_offset: pos + read_bytes as u64,
                        step: cur_step,
                        time_ps: idx as f32,
                    });
                }
            }
        } else if rec == "ATOM" || rec == "HETATM" {
            let alt = line.as_bytes().get(16).copied().unwrap_or(b' ') as char;
            if alt == ' ' || alt == 'A' || alt == '1' {
                cur_atoms += 1;
            }
        }
    }

    // Flush trailing open MODEL or single-model PDB without MODEL/ENDMDL markers
    if let Some(start) = cur_start.take() {
        if cur_atoms > 0 {
            if expected_atoms.is_none() {
                expected_atoms = Some(cur_atoms);
            }
            let idx = frames.len();
            frames.push(PdbModelFrameIndex {
                start_offset: start,
                end_offset: total_len,
                step: cur_step,
                time_ps: idx as f32,
            });
        }
    } else if frames.is_empty() && cur_atoms > 0 {
        expected_atoms = Some(cur_atoms);
        frames.push(PdbModelFrameIndex {
            start_offset: 0,
            end_offset: total_len,
            step: 0,
            time_ps: 0.0,
        });
    }

    if frames.is_empty() {
        return Err(MdError::InvalidInput(format!(
            "no atoms/models found in PDB trajectory {path_label}"
        )));
    }

    Ok(PdbTrajectoryIndex {
        natoms: expected_atoms.unwrap_or(0),
        frames,
    })
}

/// Reads coordinates `[x,y,z]` (Å) for one indexed PDB `MODEL` slice.
pub fn read_pdb_trajectory_frame<R: Read + Seek>(
    reader: &mut R,
    meta: &PdbModelFrameIndex,
    expected_atoms: usize,
    path_label: &str,
) -> Result<Vec<f32>, MdError> {
    reader
        .seek(SeekFrom::Start(meta.start_offset))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    let span = meta.end_offset.saturating_sub(meta.start_offset) as usize;
    let mut raw = vec![0u8; span];
    reader
        .read_exact(&mut raw)
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    let text = String::from_utf8_lossy(&raw);
    let mut coords = Vec::with_capacity(expected_atoms * 3);
    for line in text.lines() {
        let rec = line.get(0..6).map(str::trim).unwrap_or("");
        if rec != "ATOM" && rec != "HETATM" {
            continue;
        }
        let alt = line.as_bytes().get(16).copied().unwrap_or(b' ') as char;
        if alt != ' ' && alt != 'A' && alt != '1' {
            continue;
        }
        if line.len() < 54 {
            continue;
        }
        let x = line.get(30..38).and_then(|s| s.trim().parse::<f32>().ok());
        let y = line.get(38..46).and_then(|s| s.trim().parse::<f32>().ok());
        let z = line.get(46..54).and_then(|s| s.trim().parse::<f32>().ok());
        if let (Some(x), Some(y), Some(z)) = (x, y, z) {
            coords.push(x);
            coords.push(y);
            coords.push(z);
        }
    }
    if coords.len() != expected_atoms * 3 {
        return Err(MdError::InvalidInput(format!(
            "PDB model atom count mismatch: expected {expected_atoms}, got {}",
            coords.len() / 3
        )));
    }
    Ok(coords)
}
