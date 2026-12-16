use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::MdError;
use crate::topology::cell_params_to_matrix;

#[derive(Debug, Clone)]
pub struct DcdIndex {
    pub natoms: usize,
    pub nframes: usize,
    pub istart: i32,
    pub nsavc: i32,
    pub delta: f64,
    pub little_endian: bool,
    pub has_extra_block: bool,
    pub four_dims: bool,
    pub frames_start_offset: u64,
    pub frame_offsets: Vec<u64>,
}

fn read_i32_endian<R: Read>(r: &mut R, le: bool) -> Result<i32, std::io::Error> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(if le {
        i32::from_le_bytes(b)
    } else {
        i32::from_be_bytes(b)
    })
}

fn read_f64_endian<R: Read>(r: &mut R, le: bool) -> Result<f64, std::io::Error> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(if le {
        f64::from_le_bytes(b)
    } else {
        f64::from_be_bytes(b)
    })
}

/// Indexes a CHARMM / NAMD / OpenMM `.dcd` trajectory in constant memory (`O(1)` seek per frame).
pub fn index_dcd<R: Read + Seek>(reader: &mut R, path_label: &str) -> Result<DcdIndex, MdError> {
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

    if total_len < 104 {
        return Err(MdError::InvalidInput(format!(
            "DCD file {path_label} too short ({total_len} bytes)"
        )));
    }

    let mut hdr = [0u8; 92];
    reader.read_exact(&mut hdr).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;

    let little_endian = if i32::from_le_bytes(hdr[0..4].try_into().unwrap()) == 84 {
        true
    } else if i32::from_be_bytes(hdr[0..4].try_into().unwrap()) == 84 {
        false
    } else {
        return Err(MdError::InvalidInput(format!(
            "invalid DCD header marker in {path_label}"
        )));
    };

    if &hdr[4..8] != b"CORD" {
        return Err(MdError::InvalidInput(format!(
            "invalid DCD magic {:?} in {path_label} (expected CORD)",
            &hdr[4..8]
        )));
    }

    let get_i32 = |byte_off: usize| -> i32 {
        let arr: [u8; 4] = hdr[byte_off..byte_off + 4].try_into().unwrap();
        if little_endian {
            i32::from_le_bytes(arr)
        } else {
            i32::from_be_bytes(arr)
        }
    };

    if get_i32(88) != 84 {
        return Err(MdError::InvalidInput(format!(
            "corrupted DCD header end marker in {path_label}"
        )));
    }

    let header_nset = get_i32(8);
    let istart = get_i32(12);
    let nsavc = get_i32(16).max(1);
    let namnf = get_i32(40);
    if namnf > 0 {
        return Err(MdError::InvalidInput(format!(
            "DCD trajectories with fixed atoms (NAMNF={namnf}) are not supported"
        )));
    }

    let charmm_ver = get_i32(84);
    let is_charmm = charmm_ver != 0;
    let has_extra_block = is_charmm && get_i32(48) != 0;
    let four_dims = is_charmm && get_i32(52) != 0;

    let delta = if is_charmm {
        let bits = get_i32(44) as u32;
        f64::from(f32::from_bits(bits))
    } else {
        let arr: [u8; 8] = hdr[44..52].try_into().unwrap();
        if little_endian {
            f64::from_le_bytes(arr)
        } else {
            f64::from_be_bytes(arr)
        }
    };

    // Title Fortran record
    let title_len = read_i32_endian(reader, little_endian).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;
    if !(4..=1_048_576).contains(&title_len) {
        return Err(MdError::InvalidInput(format!(
            "invalid DCD title record length {title_len}"
        )));
    }
    reader
        .seek(SeekFrom::Current(i64::from(title_len)))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    let title_end = read_i32_endian(reader, little_endian).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;
    if title_end != title_len {
        return Err(MdError::InvalidInput(format!(
            "mismatched DCD title record markers ({title_len} vs {title_end})"
        )));
    }

    // Atom count Fortran record
    let natom_rec_start =
        read_i32_endian(reader, little_endian).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
    if natom_rec_start != 4 {
        return Err(MdError::InvalidInput(format!(
            "unexpected DCD natom marker {natom_rec_start}"
        )));
    }
    let natom_i32 = read_i32_endian(reader, little_endian).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;
    if natom_i32 <= 0 {
        return Err(MdError::InvalidInput(format!(
            "invalid DCD atom count {natom_i32}"
        )));
    }
    let natoms = natom_i32 as usize;
    let natom_rec_end = read_i32_endian(reader, little_endian).map_err(|source| MdError::Io {
        path: path_label.to_string(),
        source,
    })?;
    if natom_rec_end != 4 {
        return Err(MdError::InvalidInput(format!(
            "unexpected DCD natom end marker {natom_rec_end}"
        )));
    }

    let frames_start_offset = reader
        .stream_position()
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;

    let extra_bytes: u64 = if has_extra_block { 56 } else { 0 };
    let coord_rec_bytes = 8u64 + (natoms as u64) * 4;
    let xyz_bytes = coord_rec_bytes * 3;

    let mut frame_offsets = Vec::new();
    let max_from_file = if !four_dims && total_len > frames_start_offset {
        let stride = extra_bytes + xyz_bytes;
        let est = ((total_len - frames_start_offset) / stride) as usize;
        if header_nset > 0 {
            (header_nset as usize).min(est)
        } else {
            est
        }
    } else if header_nset > 0 {
        header_nset as usize
    } else {
        0
    };

    if !four_dims {
        let stride = extra_bytes + xyz_bytes;
        frame_offsets.reserve(max_from_file);
        for i in 0..max_from_file {
            frame_offsets.push(frames_start_offset + (i as u64) * stride);
        }
    } else {
        // Walk frames sequentially when optional 4D trailing record exists
        let mut cursor = frames_start_offset;
        let limit = if header_nset > 0 {
            header_nset as usize
        } else {
            usize::MAX
        };
        while frame_offsets.len() < limit && cursor + extra_bytes + xyz_bytes <= total_len {
            frame_offsets.push(cursor);
            cursor += extra_bytes + xyz_bytes;
            reader
                .seek(SeekFrom::Start(cursor))
                .map_err(|source| MdError::Io {
                    path: path_label.to_string(),
                    source,
                })?;
            let dim4_len =
                read_i32_endian(reader, little_endian).map_err(|source| MdError::Io {
                    path: path_label.to_string(),
                    source,
                })?;
            cursor += 8 + dim4_len.max(0) as u64;
        }
    }

    if frame_offsets.is_empty() {
        return Err(MdError::InvalidInput(format!(
            "DCD file {path_label} contains zero complete frames"
        )));
    }

    Ok(DcdIndex {
        natoms,
        nframes: frame_offsets.len(),
        istart,
        nsavc,
        delta: if delta.is_finite() && delta > 0.0 {
            delta
        } else {
            1.0
        },
        little_endian,
        has_extra_block,
        four_dims,
        frames_start_offset,
        frame_offsets,
    })
}

fn dcd_angle_to_deg(v: f64) -> f32 {
    if v.abs() <= 1.0 + 1.0e-6 {
        v.clamp(-1.0, 1.0).acos().to_degrees() as f32
    } else {
        v as f32
    }
}

/// Reads a single `.dcd` frame's coordinates (interleaved `[x,y,z]` Å) + optional unit cell.
pub fn read_dcd_frame<R: Read + Seek>(
    reader: &mut R,
    index: &DcdIndex,
    frame_idx: usize,
    path_label: &str,
) -> Result<(Vec<f32>, Option<[f32; 9]>), MdError> {
    let offset = *index
        .frame_offsets
        .get(frame_idx)
        .ok_or_else(|| MdError::InvalidInput(format!("DCD frame index {frame_idx} out of range")))?;

    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;

    let le = index.little_endian;
    let box_angstrom = if index.has_extra_block {
        let start_marker = read_i32_endian(reader, le).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if start_marker != 48 {
            return Err(MdError::InvalidInput(format!(
                "invalid DCD unitcell block start {start_marker} at frame {frame_idx}"
            )));
        }
        let mut cell6 = [0.0f64; 6];
        for v in &mut cell6 {
            *v = read_f64_endian(reader, le).map_err(|source| MdError::Io {
                path: path_label.to_string(),
                source,
            })?;
        }
        let end_marker = read_i32_endian(reader, le).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if end_marker != 48 {
            return Err(MdError::InvalidInput(format!(
                "invalid DCD unitcell block end {end_marker} at frame {frame_idx}"
            )));
        }
        // DCD CHARMM order: [A, gamma, B, beta, alpha, C]
        let a = cell6[0] as f32;
        let gamma = dcd_angle_to_deg(cell6[1]);
        let b = cell6[2] as f32;
        let beta = dcd_angle_to_deg(cell6[3]);
        let alpha = dcd_angle_to_deg(cell6[4]);
        let c = cell6[5] as f32;
        if a > 1.0 && b > 1.0 && c > 1.0 {
            Some(cell_params_to_matrix(a, b, c, alpha, beta, gamma))
        } else {
            None
        }
    } else {
        None
    };

    let n = index.natoms;
    let expected_bytes = (n * 4) as i32;
    let mut coords = vec![0.0f32; n * 3];

    for axis in 0..3 {
        let rec_start = read_i32_endian(reader, le).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if rec_start != expected_bytes {
            return Err(MdError::InvalidInput(format!(
                "DCD coord block start mismatch on axis {axis}: {rec_start} != {expected_bytes}"
            )));
        }
        let mut raw = vec![0u8; n * 4];
        reader.read_exact(&mut raw).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        for (i, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            coords[i * 3 + axis] = if le {
                f32::from_le_bytes(*chunk)
            } else {
                f32::from_be_bytes(*chunk)
            };
        }
        let rec_end = read_i32_endian(reader, le).map_err(|source| MdError::Io {
            path: path_label.to_string(),
            source,
        })?;
        if rec_end != expected_bytes {
            return Err(MdError::InvalidInput(format!(
                "DCD coord block end mismatch on axis {axis}: {rec_end} != {expected_bytes}"
            )));
        }
    }

    Ok((coords, box_angstrom))
}

/// Writes a valid CHARMM-compatible `.dcd` trajectory (LE or BE) for round-trip & fixture tests.
pub fn write_dcd<W: Write>(
    writer: &mut W,
    little_endian: bool,
    dt_ps: f32,
    frames_coords: &[&[f32]],
    boxes: &[Option<[f32; 6]>], // [a, gamma_deg, b, beta_deg, alpha_deg, c]
) -> Result<(), MdError> {
    if frames_coords.is_empty() {
        return Err(MdError::InvalidInput(
            "cannot write DCD with zero frames".to_string(),
        ));
    }
    let natoms = frames_coords[0].len() / 3;
    let has_box = !boxes.is_empty() && boxes.iter().all(Option::is_some);

    let write_i32 = |w: &mut W, v: i32| -> Result<(), MdError> {
        let bytes = if little_endian {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        w.write_all(&bytes).map_err(|source| MdError::Io {
            path: "dcd-write".into(),
            source,
        })
    };
    let write_f32 = |w: &mut W, v: f32| -> Result<(), MdError> {
        let bytes = if little_endian {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        w.write_all(&bytes).map_err(|source| MdError::Io {
            path: "dcd-write".into(),
            source,
        })
    };
    let write_f64 = |w: &mut W, v: f64| -> Result<(), MdError> {
        let bytes = if little_endian {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        };
        w.write_all(&bytes).map_err(|source| MdError::Io {
            path: "dcd-write".into(),
            source,
        })
    };

    // Header record (84 bytes)
    write_i32(writer, 84)?;
    writer.write_all(b"CORD").map_err(|source| MdError::Io {
        path: "dcd-write".into(),
        source,
    })?;
    let mut icntrl = [0i32; 20];
    icntrl[0] = frames_coords.len() as i32; // nset
    icntrl[1] = 0; // istart
    icntrl[2] = 1; // nsavc
    icntrl[3] = frames_coords.len() as i32;
    icntrl[9] = dt_ps.to_bits() as i32;
    icntrl[10] = if has_box { 1 } else { 0 };
    icntrl[19] = 24; // CHARMM v24
    for v in icntrl {
        write_i32(writer, v)?;
    }
    write_i32(writer, 84)?;

    // Title record
    let title_rec_len = 84;
    write_i32(writer, title_rec_len)?;
    write_i32(writer, 1)?;
    let mut title = [b' '; 80];
    let msg = b"KITE STUDIO DCD TRAJECTORY";
    title[..msg.len()].copy_from_slice(msg);
    writer.write_all(&title).map_err(|source| MdError::Io {
        path: "dcd-write".into(),
        source,
    })?;
    write_i32(writer, title_rec_len)?;

    // Natom record
    write_i32(writer, 4)?;
    write_i32(writer, natoms as i32)?;
    write_i32(writer, 4)?;

    let coord_bytes = (natoms * 4) as i32;
    for (idx, &coords) in frames_coords.iter().enumerate() {
        if coords.len() != natoms * 3 {
            return Err(MdError::InvalidInput(format!(
                "DCD write frame {idx} atom count mismatch"
            )));
        }
        if has_box {
            let cell = boxes[idx].unwrap();
            write_i32(writer, 48)?;
            write_f64(writer, f64::from(cell[0]))?;
            write_f64(writer, f64::from(cell[1]).to_radians().cos())?;
            write_f64(writer, f64::from(cell[2]))?;
            write_f64(writer, f64::from(cell[3]).to_radians().cos())?;
            write_f64(writer, f64::from(cell[4]).to_radians().cos())?;
            write_f64(writer, f64::from(cell[5]))?;
            write_i32(writer, 48)?;
        }
        for axis in 0..3 {
            write_i32(writer, coord_bytes)?;
            for atom_i in 0..natoms {
                write_f32(writer, coords[atom_i * 3 + axis])?;
            }
            write_i32(writer, coord_bytes)?;
        }
    }

    Ok(())
}
