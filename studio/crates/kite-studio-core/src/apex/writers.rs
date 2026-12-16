//! Temporary sandbox directories, PDB/PDBQT/SDF writers, pocket config writers, and MSA staging.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use kite_proto::{AffinityConfig, AffinityMsaMode, DockingPoseRow, GridBox, InlineFilePayload, PocketFormat};

use crate::apex::prep::{covalent_radius, PreppedDockingInputs};
use crate::formats::kekulize_bond_orders;
use crate::{decode_base64_standard, CoreError, ParsedAtom};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TempDirGuard {
    pub path: PathBuf,
}

impl TempDirGuard {
    pub fn create(prefix: &str) -> Result<Self, CoreError> {
        let pid = std::process::id();
        let base = std::env::temp_dir();
        for _ in 0..32 {
            let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() & 0xffff_ffff)
                .unwrap_or(0);
            let dir = base.join(format!("{prefix}_{pid}_{nanos:08x}_{seq}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(source) => {
                    return Err(CoreError::Io {
                        path: dir.display().to_string(),
                        source,
                    });
                }
            }
        }
        Err(CoreError::Io {
            path: base.join(prefix).display().to_string(),
            source: std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to allocate unique temporary working directory",
            ),
        })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn write_filtered_receptor_pdb(
    path: &Path,
    inputs: &PreppedDockingInputs,
    centroid: [f64; 3],
) -> Result<(), CoreError> {
    let mut out = String::with_capacity(inputs.receptor_atoms.len() * 82 + 16);
    for (idx, atom) in inputs.receptor_atoms.iter().enumerate() {
        let serial = ((idx + 1) % 100_000).max(1);
        let rec = if atom.is_metal || atom.res_name == "HOH" {
            "HETATM"
        } else {
            "ATOM  "
        };
        let x = atom.x + centroid[0];
        let y = atom.y + centroid[1];
        let z = atom.z + centroid[2];
        let chain = atom.residue_key.0.chars().next().unwrap_or('A');
        let ins = atom.residue_key.2;
        let name_field = if atom.atom_name.len() >= 4 {
            format!("{:<4.4}", atom.atom_name)
        } else {
            format!(" {:<3}", atom.atom_name)
        };
        let _ = writeln!(
            out,
            "{rec}{serial:>5} {name_field} {:>3} {chain}{:>4}{ins}   {x:8.3}{y:8.3}{z:8.3}  1.00  0.00          {:>2}",
            atom.res_name,
            atom.residue_key.1,
            atom.elem
        );
    }
    out.push_str("END\n");
    fs::write(path, out).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })
}

pub(crate) fn write_auto_receptor_pdbqt(
    path: &Path,
    inputs: &PreppedDockingInputs,
    centroid: [f64; 3],
) -> Result<(), CoreError> {
    crate::apex::vina::write_vina_receptor_pdbqt(path, inputs, centroid)
}

pub(crate) fn infer_kekule_bond_orders_from_3d(
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
) -> Vec<u8> {
    let n = atoms.len();
    let mut max_val = vec![4i32; n];
    let mut deg = vec![0i32; n];
    for &(u, v) in bonds {
        if u < n && v < n {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    for (i, atom) in atoms.iter().enumerate() {
        max_val[i] = match atom.elem.as_str() {
            "C" => 4,
            "N" => 3,
            "O" => 2,
            "S" => {
                if deg[i] > 2 {
                    6
                } else {
                    2
                }
            }
            "P" => {
                if deg[i] > 3 {
                    5
                } else {
                    3
                }
            }
            "F" | "CL" | "BR" | "I" => 1,
            _ => 4,
        };
    }

    let mut orders = vec![1u8; bonds.len()];
    let mut used_val = deg;

    let mut indexed: Vec<(usize, f64)> = bonds
        .iter()
        .enumerate()
        .map(|(bi, &(u, v))| {
            let dx = f64::from(atoms[u].x - atoms[v].x);
            let dy = f64::from(atoms[u].y - atoms[v].y);
            let dz = f64::from(atoms[u].z - atoms[v].z);
            (bi, (dx * dx + dy * dy + dz * dz).sqrt())
        })
        .collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));

    for (bi, d) in indexed {
        let (u, v) = bonds[bi];
        let (ea, eb) = (atoms[u].elem.as_str(), atoms[v].elem.as_str());
        let expected_single = covalent_radius(ea) + covalent_radius(eb);
        if d <= expected_single * 0.82 && used_val[u] + 2 <= max_val[u] && used_val[v] + 2 <= max_val[v]
        {
            orders[bi] = 3;
            used_val[u] += 2;
            used_val[v] += 2;
        } else if d <= expected_single * 0.93
            && used_val[u] < max_val[u]
            && used_val[v] < max_val[v]
        {
            orders[bi] = 2;
            used_val[u] += 1;
            used_val[v] += 1;
        }
    }

    orders
}

pub(crate) fn format_single_sdf_record(
    mol_name: &str,
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
    orders: &[u8],
    centroid: [f64; 3],
    centered_override: Option<&[f32]>,
    tags: &[(&str, String)],
) -> String {
    let clean_name = if mol_name.trim().is_empty() {
        "LIG"
    } else {
        mol_name.trim()
    };
    let mut out = String::with_capacity(atoms.len() * 72 + bonds.len() * 24 + 128);
    let _ = writeln!(out, "{clean_name}");
    let _ = writeln!(out, "  KITE-Studio");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000",
        atoms.len(),
        bonds.len()
    );

    for (idx, atom) in atoms.iter().enumerate() {
        let (ax, ay, az) = if let Some(ov) = centered_override {
            (
                f64::from(ov[idx * 3]),
                f64::from(ov[idx * 3 + 1]),
                f64::from(ov[idx * 3 + 2]),
            )
        } else {
            (
                f64::from(atom.x),
                f64::from(atom.y),
                f64::from(atom.z),
            )
        };
        let x = ax + centroid[0];
        let y = ay + centroid[1];
        let z = az + centroid[2];
        let sym = crate::formats::titlecase_element_symbol(&atom.elem);
        let _ = writeln!(
            out,
            "{x:10.4}{y:10.4}{z:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0",
            sym
        );
    }

    for (idx, &(u, v)) in bonds.iter().enumerate() {
        let ord = orders[idx].clamp(1, 3);
        let _ = writeln!(out, "{:>3}{:>3}{:>3}  0  0  0  0", u + 1, v + 1, ord);
    }
    out.push_str("M  END\n");
    for (k, v) in tags {
        if !v.trim().is_empty() {
            let _ = writeln!(out, ">  <{k}>\n{v}\n");
        }
    }
    out.push_str("$$$$\n");
    out
}

/// Writes a single heavy-atom Kekule V2000 SDF preserving exact `0..atoms.len()` atom ordering.
pub(crate) fn write_ligand_kekule_sdf(
    path: &Path,
    mol_name: &str,
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
    explicit_orders: Option<&[u8]>,
    centroid: [f64; 3],
    centered_override: Option<&[f32]>,
) -> Result<(), CoreError> {
    let orders = match explicit_orders {
        Some(raw) if raw.len() == bonds.len() && !raw.is_empty() => {
            kekulize_bond_orders(atoms, bonds, raw)
        }
        _ => infer_kekule_bond_orders_from_3d(atoms, bonds),
    };
    let out = format_single_sdf_record(
        mol_name,
        atoms,
        bonds,
        &orders,
        centroid,
        centered_override,
        &[],
    );
    fs::write(path, out).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Serializes multiple docked `DockingPoseRow`s (e.g. from Vina, GNINA, or Apex) into one
/// multi-record Kekule V2000 `.sdf` suitable for universal or batch Boltz-2 GPU rescoring.
#[allow(dead_code)]
pub(crate) fn write_multi_pose_kekule_sdf(
    path: &Path,
    mol_name: &str,
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
    explicit_orders: Option<&[u8]>,
    centroid: [f64; 3],
    poses: &[DockingPoseRow],
) -> Result<(), CoreError> {
    let orders = match explicit_orders {
        Some(raw) if raw.len() == bonds.len() && !raw.is_empty() => {
            kekulize_bond_orders(atoms, bonds, raw)
        }
        _ => infer_kekule_bond_orders_from_3d(atoms, bonds),
    };
    let expected = atoms.len() * 3;
    let mut combined = String::with_capacity(poses.len() * (atoms.len() * 72 + 128));
    let clean_stem = if mol_name.trim().is_empty() {
        "LIG"
    } else {
        mol_name.trim()
    };
    for pose in poses {
        if pose.coords_centered.len() != expected {
            return Err(CoreError::InvalidLigandCoords {
                id: clean_stem.to_string(),
                atoms: atoms.len(),
                expected,
                actual: pose.coords_centered.len(),
            });
        }
        let eng = if pose.source_engine.trim().is_empty() {
            "dock"
        } else {
            pose.source_engine.trim()
        };
        let title = format!("{clean_stem}_pose_{}_{}", pose.pose_id, eng);
        let mut tags: Vec<(&str, String)> = vec![
            ("KITE3_SOURCE_ENGINE", eng.to_string()),
            ("KITE3_ENGINE_RANK", pose.engine_rank.to_string()),
        ];
        if let Some(native) = pose.native_score.filter(|v| v.is_finite()) {
            tags.push(("KITE3_NATIVE_SCORE", format!("{native:.4}")));
        }
        if let Some(cr) = pose.cnn_rank {
            tags.push(("KITE3_CNN_RANK", cr.to_string()));
        }
        if let Some(cs) = pose.cnn_score {
            tags.push(("CNNscore", format!("{cs:.5}")));
        }
        if let Some(pk) = pose.cnn_affinity_pk {
            tags.push(("CNNaffinity", format!("{pk:.5}")));
        }
        combined.push_str(&format_single_sdf_record(
            &title,
            atoms,
            bonds,
            &orders,
            centroid,
            Some(&pose.coords_centered),
            &tags,
        ));
    }
    fs::write(path, combined).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })
}

pub(crate) fn write_pocket_file(
    dir: &Path,
    grid_box: &GridBox,
    format: PocketFormat,
) -> Result<(PathBuf, String), CoreError> {
    match format {
        PocketFormat::ConfigTxt => {
            let p = dir.join("config.txt");
            let text = format!(
                "center_x = {:.4}\ncenter_y = {:.4}\ncenter_z = {:.4}\nsize_x = {:.4}\nsize_y = {:.4}\nsize_z = {:.4}\n",
                grid_box.center[0],
                grid_box.center[1],
                grid_box.center[2],
                grid_box.size[0],
                grid_box.size[1],
                grid_box.size[2]
            );
            fs::write(&p, &text).map_err(|source| CoreError::Io {
                path: p.display().to_string(),
                source,
            })?;
            Ok((p, text))
        }
        PocketFormat::BoxJson => {
            let p = dir.join("box.json");
            let obj = serde_json::json!({
                "center_A": [
                    grid_box.center[0],
                    grid_box.center[1],
                    grid_box.center[2],
                ],
                "size_A": [
                    grid_box.size[0],
                    grid_box.size[1],
                    grid_box.size[2],
                ],
            });
            let text = serde_json::to_string_pretty(&obj)?;
            fs::write(&p, &text).map_err(|source| CoreError::Io {
                path: p.display().to_string(),
                source,
            })?;
            Ok((p, text))
        }
    }
}

pub(crate) fn write_inline_payload(
    dir: &Path,
    default_name: &str,
    payload: &InlineFilePayload,
) -> Result<PathBuf, CoreError> {
    let fname = Path::new(&payload.filename)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(default_name);
    let path = dir.join(fname);
    fs::write(&path, &payload.content).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(path)
}

/// Splits an optional `CHAIN:` prefix without misclassifying Windows drive letters (`C:\...`).
pub(crate) fn split_optional_msa_chain_prefix(raw: &str) -> (Option<&str>, &str) {
    let trimmed = raw.trim();
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let is_windows_drive = prefix.len() == 1
            && prefix.chars().all(|ch| ch.is_ascii_alphabetic())
            && !rest.starts_with(r"\\?\")
            && (rest.starts_with('\\') || rest.starts_with('/'));
        if !is_windows_drive
            && !prefix.is_empty()
            && prefix.len() <= 4
            && prefix.chars().all(|ch| ch.is_ascii_alphanumeric())
        {
            return (Some(prefix), rest);
        }
    }
    (None, trimmed)
}

/// Validates and stages `CHAIN:aln.a3m[.gz]` inline payloads and filesystem paths into `dir`,
/// returning CLI `--msa` string specs.
#[allow(dead_code)]
pub(crate) fn stage_msa_inputs(
    dir: &Path,
    cfg: &AffinityConfig,
) -> Result<Vec<String>, CoreError> {
    if cfg.msa_mode != AffinityMsaMode::LocalA3m {
        return Ok(Vec::new());
    }
    let msa_dir = dir.join("msa_inputs");
    let mut specs = Vec::new();

    for (idx, payload) in cfg.msa_files.iter().enumerate() {
        fs::create_dir_all(&msa_dir).map_err(|source| CoreError::Io {
            path: msa_dir.display().to_string(),
            source,
        })?;
        let raw_name = payload.filename.trim();
        let (chain_prefix_ref, file_part) = split_optional_msa_chain_prefix(raw_name);
        let chain_prefix = chain_prefix_ref.map(str::to_string);
        let fname = Path::new(file_part)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("msa_{idx}.a3m"));
        let dest = msa_dir.join(format!("{idx:02}_{fname}"));
        let bytes = if let Some(b64) = payload.content.strip_prefix("base64:") {
            decode_base64_standard(b64)?
        } else {
            payload.content.as_bytes().to_vec()
        };
        fs::write(&dest, &bytes).map_err(|source| CoreError::Io {
            path: dest.display().to_string(),
            source,
        })?;
        match chain_prefix {
            Some(c) => specs.push(format!("{c}:{}", dest.display())),
            None => specs.push(dest.display().to_string()),
        }
    }

    for path_spec in &cfg.msa_paths {
        let trimmed = path_spec.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (_, path_part) = split_optional_msa_chain_prefix(trimmed);
        let check_path = Path::new(path_part);
        if !check_path.is_file() {
            return Err(CoreError::InvalidDockingConfig {
                field: "affinity.msa_paths".to_string(),
                reason: format!("MSA file not found: {}", check_path.display()),
            });
        }
        specs.push(trimmed.to_string());
    }

    if specs.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "affinity.msa_mode".to_string(),
            reason: "local_a3m MSA mode requires at least one `.a3m` / `.a3m.gz` file".to_string(),
        });
    }

    Ok(specs)
}

#[cfg(test)]
mod tests {
    use super::split_optional_msa_chain_prefix;

    #[test]
    fn windows_drive_letter_is_not_treated_as_msa_chain_prefix() {
        assert_eq!(
            split_optional_msa_chain_prefix(r"C:\msa\receptor.a3m.gz"),
            (None, r"C:\msa\receptor.a3m.gz")
        );
        assert_eq!(
            split_optional_msa_chain_prefix("D:/data/chain_a.a3m"),
            (None, "D:/data/chain_a.a3m")
        );
        assert_eq!(
            split_optional_msa_chain_prefix(r"A:C:\msa\chain_a.a3m"),
            (Some("A"), r"C:\msa\chain_a.a3m")
        );
        assert_eq!(
            split_optional_msa_chain_prefix("B:chain_b.a3m.gz"),
            (Some("B"), "chain_b.a3m.gz")
        );
        assert_eq!(
            split_optional_msa_chain_prefix(r"A:\\?\D:\data\chain_a.a3m"),
            (Some("A"), r"\\?\D:\data\chain_a.a3m")
        );
    }
}
