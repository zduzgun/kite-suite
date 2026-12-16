//! Publication-ready multi-protein campaign output folder builder.
//!
//! Writes deterministic scientific artifacts (Top-1 merged PDB complexes, Top-1 & multi-pose
//! Kekule SDF ligands, selectivity CSV/XLSX tables, per-protein tables, pocket `box.json`/
//! `config.txt`, non-covalent interaction CSVs, 2D layout JSON, PyMOL `.pml` / ChimeraX `.cxc`
//! scripts, optional `.kiteproj` archive, and SHA-256 `bundle_manifest.json`) while returning
//! ordered `CampaignVisualTarget` records for optional frontend 2D/3D/GLB/HTML rendering.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};

use kite_proto::{
    BatchExportFormat, BatchItemStatus, CampaignBundleArtifactWriteRequest,
    CampaignBundleExportReport, CampaignBundleExportRequest, CampaignBundleFileEntry,
    CampaignVisualTarget, MultiProteinBatchReport, PocketFormat, ProjectSaveRequest,
};

use crate::apex::writers::{
    format_single_sdf_record, infer_kekule_bond_orders_from_3d, write_multi_pose_kekule_sdf,
    write_pocket_file,
};
use crate::export::{export_batch_affinity_csv, export_batch_csv, export_multi_protein_csv, export_multi_protein_xlsx};
use crate::formats::kekulize_bond_orders;
use crate::sha256::sha256_hex;
use crate::{decode_base64_standard, CoreError, ParsedAtom, StudioCore};

const ALLOWED_VISUAL_EXTS: &[&str] = &["svg", "png", "json", "glb", "html"];

fn sanitize_bundle_stem(raw: &str, fallback: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    let mut prev_us = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '.' {
            out.push(ch);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    let trimmed = out.trim_matches(|c| c == '_' || c == '.' || c == '-');
    let candidate = if trimmed.is_empty() { fallback } else { trimmed };
    let upper = candidate.to_ascii_uppercase();
    let is_reserved = matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    );
    if is_reserved {
        format!("kite_{candidate}")
    } else {
        candidate.to_string()
    }
}

fn default_campaigns_base_dir() -> PathBuf {
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let docs = PathBuf::from(&profile).join("Documents");
        if docs.is_dir() {
            return docs.join("KITE-Campaigns");
        }
        return PathBuf::from(profile).join("KITE-Campaigns");
    }
    if let Ok(home) = std::env::var("HOME") {
        let docs = PathBuf::from(&home).join("Documents");
        if docs.is_dir() {
            return docs.join("KITE-Campaigns");
        }
        return PathBuf::from(home).join("KITE-Campaigns");
    }
    std::env::temp_dir().join("KITE-Campaigns")
}

fn utc_compact_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Civil date from Unix epoch seconds (Howard Hinnant algorithm)
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}{m:02}{d:02}_{hh:02}{mm:02}{ss:02}")
}

fn allocate_unique_bundle_dir(base_dir: &Path, desired_name: &str) -> Result<PathBuf, CoreError> {
    fs::create_dir_all(base_dir).map_err(|source| CoreError::Io {
        path: base_dir.display().to_string(),
        source,
    })?;
    let stem = sanitize_bundle_stem(desired_name, "kite_campaign", 64);
    let first = base_dir.join(&stem);
    if !first.exists() {
        fs::create_dir_all(&first).map_err(|source| CoreError::Io {
            path: first.display().to_string(),
            source,
        })?;
        return Ok(first);
    }
    for idx in 2..=999usize {
        let candidate = base_dir.join(format!("{stem}_{idx}"));
        if !candidate.exists() {
            fs::create_dir_all(&candidate).map_err(|source| CoreError::Io {
                path: candidate.display().to_string(),
                source,
            })?;
            return Ok(candidate);
        }
    }
    Err(CoreError::Io {
        path: base_dir.display().to_string(),
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate unique campaign output folder",
        ),
    })
}

fn write_tracked_file(
    bundle_root: &Path,
    rel_path: &str,
    category: &str,
    bytes: &[u8],
    written: &mut Vec<CampaignBundleFileEntry>,
) -> Result<(), CoreError> {
    let norm_rel = rel_path.replace('\\', "/");
    let full = bundle_root.join(&norm_rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(&full, bytes).map_err(|source| CoreError::Io {
        path: full.display().to_string(),
        source,
    })?;
    written.push(CampaignBundleFileEntry {
        rel_path: norm_rel,
        category: category.to_string(),
        bytes: bytes.len(),
        sha256: sha256_hex(bytes),
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn format_merged_complex_pdb(
    complex_id: &str,
    ligand_name: &str,
    engine_mode: &str,
    affinity_kcal: Option<f32>,
    cnn_score: Option<f32>,
    boltz2_pk: Option<f32>,
    campaign_sha256: Option<&str>,
    receptor_atoms: &[ParsedAtom],
    ligand_atoms: &[ParsedAtom],
    ligand_bonds: &[(usize, usize)],
    centroid: [f64; 3],
    centered_pose_coords: &[f32],
) -> String {
    let mut out = String::with_capacity((receptor_atoms.len() + ligand_atoms.len()) * 84 + 512);
    let _ = writeln!(out, "REMARK   1 KITE STUDIO TOP-1 DOCKED COMPLEX");
    let _ = writeln!(out, "REMARK   2 RECEPTOR: {complex_id}  LIGAND: {ligand_name}");
    let _ = writeln!(out, "REMARK   3 ENGINE: {engine_mode}");
    if let Some(aff) = affinity_kcal.filter(|v| v.is_finite()) {
        let _ = writeln!(out, "REMARK   4 AFFINITY_KCAL_MOL: {aff:.4}");
    }
    if let Some(cs) = cnn_score.filter(|v| v.is_finite()) {
        let _ = writeln!(out, "REMARK   5 CNN_SCORE: {cs:.5}");
    }
    if let Some(pk) = boltz2_pk.filter(|v| v.is_finite()) {
        let _ = writeln!(out, "REMARK   6 BOLTZ2_HYBRID_PK: {pk:.4}");
    }
    if let Some(hash) = campaign_sha256 {
        let _ = writeln!(out, "REMARK   7 CAMPAIGN_SHA256: {hash}");
    }

    let mut serial = 0usize;
    for atom in receptor_atoms {
        serial += 1;
        let serial_col = ((serial - 1) % 99_999) + 1;
        let rec = if atom.is_hetatm || atom.id.res_name == "HOH" {
            "HETATM"
        } else {
            "ATOM  "
        };
        let x = f64::from(atom.x) + centroid[0];
        let y = f64::from(atom.y) + centroid[1];
        let z = f64::from(atom.z) + centroid[2];
        let chain = atom.id.chain.chars().next().unwrap_or('A');
        let name_field = if atom.id.atom_name.len() >= 4 {
            format!("{:<4.4}", atom.id.atom_name)
        } else {
            format!(" {:<3}", atom.id.atom_name)
        };
        let _ = writeln!(
            out,
            "{rec}{serial_col:>5} {name_field} {:>3.3} {chain}{:>4}    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00          {:>2.2}",
            atom.id.res_name,
            atom.id.res_seq,
            atom.elem
        );
    }
    out.push_str("TER\n");

    let lig_serial_base = serial + 1;
    let mut lig_serials = Vec::with_capacity(ligand_atoms.len());
    for (idx, atom) in ligand_atoms.iter().enumerate() {
        let cur_serial = lig_serial_base + idx;
        let serial_col = ((cur_serial - 1) % 99_999) + 1;
        lig_serials.push(serial_col);
        let x = f64::from(centered_pose_coords[idx * 3]) + centroid[0];
        let y = f64::from(centered_pose_coords[idx * 3 + 1]) + centroid[1];
        let z = f64::from(centered_pose_coords[idx * 3 + 2]) + centroid[2];
        let raw_name = if atom.id.atom_name.trim().is_empty() {
            format!("{}{}", atom.elem, idx + 1)
        } else {
            atom.id.atom_name.clone()
        };
        let name_field = if raw_name.len() >= 4 {
            format!("{:<4.4}", raw_name)
        } else {
            format!(" {:<3}", raw_name)
        };
        let _ = writeln!(
            out,
            "HETATM{serial_col:>5} {name_field} LIG Z   1    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00          {:>2.2}",
            atom.elem
        );
    }

    // Write CONECT records for ligand bonds so PyMOL, ChimeraX, and Mol* show exact bonding.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); ligand_atoms.len()];
    for &(u, v) in ligand_bonds {
        if u < ligand_atoms.len() && v < ligand_atoms.len() && u != v {
            adj[u].push(lig_serials[v]);
            adj[v].push(lig_serials[u]);
        }
    }
    for (i, nbrs) in adj.iter().enumerate() {
        if nbrs.is_empty() {
            continue;
        }
        let s = lig_serials[i];
        for chunk in nbrs.chunks(4) {
            let _ = write!(out, "CONECT{s:>5}");
            for &nb in chunk {
                let _ = write!(out, "{nb:>5}");
            }
            out.push('\n');
        }
    }
    out.push_str("END\n");
    out
}

fn resolve_sss_script_color(preset_id: &str) -> (&'static str, &'static str) {
    match preset_id.trim().to_ascii_lowercase().as_str() {
        "glazed-ivory-porcelain" => ("#f2eadc", "[0.949, 0.918, 0.863]"),
        "bisque-matte-porcelain" => ("#eee4d4", "[0.933, 0.894, 0.831]"),
        "translucent-honey-gel" => ("#f7ebd8", "[0.969, 0.922, 0.847]"),
        "milky-bio-hydrogel" => ("#f4ede2", "[0.957, 0.929, 0.886]"),
        "alabaster-marble" => ("#f5f2ed", "[0.961, 0.949, 0.929]"),
        "opalescent-pearl" => ("#f2ebe4", "[0.949, 0.922, 0.894]"),
        "frosted-glacier-gel" => ("#ebf2f7", "[0.922, 0.949, 0.969]"),
        "celadon-jade-porcelain" => ("#e5eee8", "[0.898, 0.933, 0.910]"),
        "rose-quartz-gel" => ("#f6e8e2", "[0.965, 0.910, 0.886]"),
        _ => ("#ebd8be", "[0.922, 0.847, 0.745]"), // warm-beeswax default (#5)
    }
}

fn format_pymol_script(
    complex_id: &str,
    ligand_name: &str,
    stem: &str,
    clay_surface: bool,
    contact_labels: bool,
    sss_preset: &str,
) -> String {
    let (_, rgb_str) = resolve_sss_script_color(sss_preset);
    let surface_block = if clay_surface {
        format!(
            "show surface, polymer\n\
             set_color kite_sss_surface, {rgb_str}\n\
             set surface_color, kite_sss_surface, polymer\n\
             set transparency, 0.0, polymer\n\
             set spec_reflect, 0.22\n\
             set spec_power, 28\n\
             set ambient, 0.22\n\
             set direct, 0.72\n\
             set ambient_occlusion_mode, 1\n\
             set ambient_occlusion_scale, 18.0\n\
             set ambient_occlusion_smooth, 12\n\
             set ray_shadows, 1\n\
             set ray_shadow_decay_factor, 0.25\n\
             set ray_trace_mode, 0\n"
        )
    } else {
        "show cartoon, polymer\n\
         color slate, polymer\n\
         set cartoon_transparency, 0.2\n\
         set ray_shadows, 1\n"
            .to_string()
    };
    let label_block = if contact_labels {
        "set label_font_id, 7\n\
         set label_size, 14\n\
         set label_color, gray20\n\
         set label_outline_color, white\n\
         label (pocket and name CA), \"%s%s\" % (resn.capitalize(), resi)\n"
    } else {
        ""
    };
    format!(
        "# KITE Studio PyMOL Publication Script — {complex_id} + {ligand_name}\n\
         reinitialize\n\
         load ../../01_top1_complexes/{stem}_top1.pdb, complex\n\
         bg_color white\n\
         hide everything\n\
         {surface_block}\
         select lig, resn LIG and chain Z\n\
         show sticks, lig\n\
         util.cbac lig\n\
         set stick_radius, 0.20, lig\n\
         select pocket, byres (polymer within 4.5 of lig)\n\
         show sticks, pocket and not hydro\n\
         color gray45, pocket and elem C\n\
         distance hbonds, lig, pocket, mode=2, cutoff=3.5\n\
         color tv_blue, hbonds\n\
         set dash_gap, 0.25\n\
         {label_block}\
         set antialias, 2\n\
         zoom lig, 9\n"
    )
}

fn format_chimerax_script(
    complex_id: &str,
    ligand_name: &str,
    stem: &str,
    clay_surface: bool,
    contact_labels: bool,
    sss_preset: &str,
) -> String {
    let (hex_str, _) = resolve_sss_script_color(sss_preset);
    let surface_block = if clay_surface {
        format!(
            "surface protein\n\
             color protein {hex_str} target s\n\
             transparency protein 0 target s\n\
             lighting soft shadows true multishadow 64\n\
             material dull\n"
        )
    } else {
        "cartoon\n\
         color protein #7c8da6 target c\n\
         lighting soft\n"
            .to_string()
    };
    let label_block = if contact_labels {
        "label (/Z:LIG :<4.5 & protein) residues text \"{0.name}{0.number}\" color #16202e bgColor #ffffffe8 height 0.7\n"
    } else {
        ""
    };
    format!(
        "# KITE Studio ChimeraX Publication Script — {complex_id} + {ligand_name}\n\
         open ../../01_top1_complexes/{stem}_top1.pdb\n\
         set bgColor white\n\
         graphics silhouettes true\n\
         hide atoms\n\
         {surface_block}\
         show /Z:LIG atoms\n\
         style /Z:LIG stick\n\
         color /Z:LIG & C #0ea5e9\n\
         show (/Z:LIG :<4.5 & protein) atoms\n\
         style (/Z:LIG :<4.5 & protein) stick\n\
         color (/Z:LIG :<4.5 & protein) & C #475569\n\
         hbonds /Z:LIG restrict both color #0b63ce dashes 6\n\
         {label_block}\
         view /Z:LIG pad 0.45\n"
    )
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn validate_visual_artifact_rel_path(rel_path: &str) -> Result<String, CoreError> {
    let trimmed = rel_path.trim();
    if trimmed.is_empty() || trimmed.contains('\\') || trimmed.contains('\0') {
        return Err(CoreError::InvalidDockingConfig {
            field: "rel_path".to_string(),
            reason: "invalid relative artifact path".to_string(),
        });
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(CoreError::InvalidDockingConfig {
            field: "rel_path".to_string(),
            reason: "artifact path must be relative".to_string(),
        });
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(CoreError::InvalidDockingConfig {
                    field: "rel_path".to_string(),
                    reason: "path traversal is forbidden in bundle artifact path".to_string(),
                });
            }
        }
    }
    let allowed_prefix = trimmed.starts_with("04_diagrams_2d/")
        || trimmed.starts_with("05_renders_3d/")
        || trimmed == "00_summary/REPORT.html";
    if !allowed_prefix {
        return Err(CoreError::InvalidDockingConfig {
            field: "rel_path".to_string(),
            reason: "artifact rel_path must be under 04_diagrams_2d/, 05_renders_3d/, or 00_summary/REPORT.html".to_string(),
        });
    }
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !ALLOWED_VISUAL_EXTS.contains(&ext.as_str()) {
        return Err(CoreError::InvalidDockingConfig {
            field: "rel_path".to_string(),
            reason: format!("disallowed visual artifact extension '.{ext}'"),
        });
    }
    Ok(trimmed.to_string())
}

pub(crate) fn export_multi_protein_bundle_impl(
    core: &StudioCore,
    req: &CampaignBundleExportRequest,
) -> Result<CampaignBundleExportReport, CoreError> {
    let report: MultiProteinBatchReport = core.get_multi_protein_report(&req.matrix_id)?;
    let cfg = &req.output;

    let base_dir = if cfg.output_dir.trim().is_empty() {
        default_campaigns_base_dir()
    } else {
        PathBuf::from(cfg.output_dir.trim())
    };
    let desired_folder = if !cfg.folder_name.trim().is_empty() {
        cfg.folder_name.trim().to_string()
    } else if let Some(name) = req
        .campaign
        .as_ref()
        .map(|c| c.name.trim())
        .filter(|n| !n.is_empty())
        .or_else(|| {
            report
                .campaign_snapshot
                .as_ref()
                .map(|c| c.name.trim())
                .filter(|n| !n.is_empty())
        })
    {
        format!("{}_{}", sanitize_bundle_stem(name, "campaign", 40), utc_compact_stamp())
    } else {
        format!("{}_{}", sanitize_bundle_stem(&report.matrix_id, "campaign", 32), utc_compact_stamp())
    };

    let bundle_root = allocate_unique_bundle_dir(&base_dir, &desired_folder)?;
    let mut written: Vec<CampaignBundleFileEntry> = Vec::new();
    let mut visual_targets: Vec<CampaignVisualTarget> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // 1) Selectivity matrix CSV + 3-sheet XLSX
    if cfg.matrix_tables {
        let csv_bytes = export_multi_protein_csv(&report);
        write_tracked_file(
            &bundle_root,
            "00_summary/selectivity_matrix.csv",
            "data_table",
            &csv_bytes,
            &mut written,
        )?;
        let xlsx_bytes = export_multi_protein_xlsx(&report);
        write_tracked_file(
            &bundle_root,
            "00_summary/selectivity_matrix.xlsx",
            "data_table",
            &xlsx_bytes,
            &mut written,
        )?;
    }

    // Unified interactions CSV accumulator
    let mut interactions_csv = String::from(
        "protein,ligand_id,ligand_name,rank,interaction_kind,chain,res_name,res_seq,protein_atom,ligand_atom,distance_A\n",
    );
    let mut interactions_rows = 0usize;

    let mut used_stems: HashSet<String> = HashSet::new();

    for target in &report.targets {
        let safe_complex = sanitize_bundle_stem(&target.complex_id, "PROTEIN", 32);

        // 2) Per-protein pocket configs (box.json + config.txt)
        if cfg.pocket_configs {
            let p_dir = bundle_root.join("03_pockets_and_tables");
            fs::create_dir_all(&p_dir).map_err(|source| CoreError::Io {
                path: p_dir.display().to_string(),
                source,
            })?;
            if let Ok((tmp_p, txt)) = write_pocket_file(&p_dir, &target.grid_box, PocketFormat::BoxJson) {
                let _ = fs::remove_file(&tmp_p);
                write_tracked_file(
                    &bundle_root,
                    &format!("03_pockets_and_tables/{safe_complex}_box.json"),
                    "pocket_config",
                    txt.as_bytes(),
                    &mut written,
                )?;
            }
            if let Ok((tmp_p, txt)) = write_pocket_file(&p_dir, &target.grid_box, PocketFormat::ConfigTxt) {
                let _ = fs::remove_file(&tmp_p);
                write_tracked_file(
                    &bundle_root,
                    &format!("03_pockets_and_tables/{safe_complex}_config.txt"),
                    "pocket_config",
                    txt.as_bytes(),
                    &mut written,
                )?;
            }
        }

        // 3) Per-protein screening tables (+ Boltz-2 Affinity CSV when enabled)
        if cfg.per_protein_tables && !target.batch_id.is_empty() {
            if let Ok(inner_batch) = core.get_batch_report(&target.batch_id) {
                let b_csv = export_batch_csv(&inner_batch);
                write_tracked_file(
                    &bundle_root,
                    &format!("03_pockets_and_tables/{safe_complex}_results.csv"),
                    "data_table",
                    &b_csv,
                    &mut written,
                )?;
                if inner_batch.boltz2_affinity_enabled {
                    let aff_csv = export_batch_affinity_csv(&inner_batch);
                    write_tracked_file(
                        &bundle_root,
                        &format!("03_pockets_and_tables/{safe_complex}_affinity.csv"),
                        "data_table",
                        &aff_csv,
                        &mut written,
                    )?;
                }
            }
        }

        let loaded_rec = match core.load_receptor_bundle(&target.complex_id) {
            Ok(b) => b,
            Err(err) => {
                warnings.push(format!(
                    "Skipped structure export for '{}': {}",
                    target.complex_id, err
                ));
                continue;
            }
        };

        let mut completed_items: Vec<&kite_proto::BatchLigandResult> = target
            .results
            .iter()
            .filter(|r| r.status == BatchItemStatus::Completed && !r.poses.is_empty())
            .collect();
        completed_items.sort_by_key(|r| (r.rank, r.ligand_id.as_str()));

        let mut visual_count_for_target = 0usize;

        for item in completed_items {
            let Some(top1) = item.poses.first() else {
                continue;
            };
            let stored_lig = core
                .registry
                .read()
                .ok()
                .and_then(|reg| reg.get_ligand(&item.ligand_id).cloned());
            let Some(stored_lig) = stored_lig else {
                warnings.push(format!(
                    "Ligand '{}' no longer in session library; skipped PDB/SDF export for '{}'.",
                    item.ligand_id, target.complex_id
                ));
                continue;
            };

            let expected_coords = stored_lig.parsed.atoms.len() * 3;
            if top1.coords_centered.len() != expected_coords {
                warnings.push(format!(
                    "Coordinate count mismatch for '{}' in '{}' ({} vs {}).",
                    item.ligand_name,
                    target.complex_id,
                    top1.coords_centered.len(),
                    expected_coords
                ));
                continue;
            }

            let safe_lig = sanitize_bundle_stem(&item.ligand_name, &item.ligand_id, 36);
            let mut stem = format!("{safe_complex}__r{:02}_{safe_lig}", item.rank.max(1));
            if !used_stems.insert(stem.clone()) {
                stem = format!("{stem}_{}", sanitize_bundle_stem(&item.ligand_id, "lig", 12));
                used_stems.insert(stem.clone());
            }

            // 4) Top-1 merged complex PDB
            if cfg.top1_complexes_pdb {
                let pdb_text = format_merged_complex_pdb(
                    &target.complex_id,
                    &item.ligand_name,
                    &report.engine_mode,
                    item.best_affinity_kcal,
                    item.best_cnn_score,
                    item.boltz2_hybrid_pk,
                    report.campaign_sha256.as_deref(),
                    &loaded_rec.complex.protein_atoms,
                    &stored_lig.parsed.atoms,
                    &stored_lig.parsed.bonds,
                    loaded_rec.complex.centroid,
                    &top1.coords_centered,
                );
                write_tracked_file(
                    &bundle_root,
                    &format!("01_top1_complexes/{stem}_top1.pdb"),
                    "top1_complex_pdb",
                    pdb_text.as_bytes(),
                    &mut written,
                )?;
            }

            // 5) Top-1 single ligand SDF (with Kekule bond orders + score tags)
            if cfg.top1_ligands_sdf {
                let orders = if stored_lig.parsed.bond_orders.len() == stored_lig.parsed.bonds.len()
                    && !stored_lig.parsed.bonds.is_empty()
                {
                    kekulize_bond_orders(
                        &stored_lig.parsed.atoms,
                        &stored_lig.parsed.bonds,
                        &stored_lig.parsed.bond_orders,
                    )
                } else {
                    infer_kekule_bond_orders_from_3d(
                        &stored_lig.parsed.atoms,
                        &stored_lig.parsed.bonds,
                    )
                };
                let mut tags: Vec<(&str, String)> = vec![
                    ("KITE_PROTEIN", target.complex_id.clone()),
                    ("KITE_LIGAND_ID", item.ligand_id.clone()),
                    ("KITE_RANK", item.rank.to_string()),
                    ("KITE_SOURCE_ENGINE", top1.source_engine.clone()),
                    ("KITE_HBONDS", item.best_hbond_count.to_string()),
                ];
                if let Some(aff) = item.best_affinity_kcal.filter(|v| v.is_finite()) {
                    tags.push(("KITE_AFFINITY_KCAL", format!("{aff:.4}")));
                }
                if let Some(cs) = item.best_cnn_score.filter(|v| v.is_finite()) {
                    tags.push(("CNNscore", format!("{cs:.5}")));
                }
                if let Some(pk) = item.best_cnn_affinity_pk.filter(|v| v.is_finite()) {
                    tags.push(("CNNaffinity", format!("{pk:.5}")));
                }
                if let Some(bpk) = item.boltz2_hybrid_pk.filter(|v| v.is_finite()) {
                    tags.push(("KITE_BOLTZ2_HYBRID_PK", format!("{bpk:.4}")));
                }
                let sdf_text = format_single_sdf_record(
                    &format!("{}_{}_top1", item.ligand_name, target.complex_id),
                    &stored_lig.parsed.atoms,
                    &stored_lig.parsed.bonds,
                    &orders,
                    loaded_rec.complex.centroid,
                    Some(&top1.coords_centered),
                    &tags,
                );
                write_tracked_file(
                    &bundle_root,
                    &format!("02_ligands/top1_sdf/{stem}_top1.sdf"),
                    "top1_ligand_sdf",
                    sdf_text.as_bytes(),
                    &mut written,
                )?;
            }

            // 6) All docked poses SDF
            if cfg.all_poses_sdf {
                let all_rel = format!("02_ligands/all_poses_sdf/{stem}_all.sdf");
                let all_full = bundle_root.join(&all_rel);
                if let Some(parent) = all_full.parent() {
                    fs::create_dir_all(parent).map_err(|source| CoreError::Io {
                        path: parent.display().to_string(),
                        source,
                    })?;
                }
                let explicit = if stored_lig.parsed.bond_orders.len() == stored_lig.parsed.bonds.len()
                    && !stored_lig.parsed.bonds.is_empty()
                {
                    Some(stored_lig.parsed.bond_orders.as_slice())
                } else {
                    None
                };
                if let Err(err) = write_multi_pose_kekule_sdf(
                    &all_full,
                    &item.ligand_name,
                    &stored_lig.parsed.atoms,
                    &stored_lig.parsed.bonds,
                    explicit,
                    loaded_rec.complex.centroid,
                    &item.poses,
                ) {
                    warnings.push(format!("Skipped multi-pose SDF for '{stem}': {err}"));
                } else if let Ok(bytes) = fs::read(&all_full) {
                    written.push(CampaignBundleFileEntry {
                        rel_path: all_rel,
                        category: "all_poses_sdf".to_string(),
                        bytes: bytes.len(),
                        sha256: sha256_hex(&bytes),
                    });
                }
            }

            // 7) Deterministic Rust non-covalent interactions CSV row extraction
            if cfg.interactions_csv {
                if let Ok(rows) = core.analyze_ligand_interactions(
                    &target.complex_id,
                    Some(&item.ligand_id),
                    Some(&top1.coords_centered),
                ) {
                    for row in rows {
                        let _ = writeln!(
                            interactions_csv,
                            "{},{},{},{},{:?},{},{},{},{},{},{:.3}",
                            csv_escape(&target.complex_id),
                            csv_escape(&item.ligand_id),
                            csv_escape(&item.ligand_name),
                            item.rank,
                            row.kind,
                            csv_escape(&row.chain),
                            csv_escape(&row.res_name),
                            row.res_seq,
                            csv_escape(&row.protein_atom),
                            csv_escape(&row.ligand_atom),
                            row.distance_angstrom,
                        );
                        interactions_rows += 1;
                    }
                }
            }

            // 8) Visual deliverables slice (visual_top_k == 0 means ALL completed pairs)
            let within_visual_cap =
                cfg.visual_top_k == 0 || visual_count_for_target < cfg.visual_top_k;
            if within_visual_cap {
                visual_count_for_target += 1;

                if cfg.diagrams_2d_json {
                    match core.generate_interaction_diagram_2d(
                        &target.complex_id,
                        Some(&item.ligand_id),
                        Some(&top1.coords_centered),
                    ) {
                        Ok(d2) => {
                            let d2_json = serde_json::to_vec_pretty(&d2)?;
                            write_tracked_file(
                                &bundle_root,
                                &format!("04_diagrams_2d/{stem}_2d.json"),
                                "diagram_2d_json",
                                &d2_json,
                                &mut written,
                            )?;
                        }
                        Err(err) => warnings.push(format!("2D layout skipped for '{stem}': {err}")),
                    }
                }

                if cfg.viewer_scripts {
                    let pml = format_pymol_script(
                        &target.complex_id,
                        &item.ligand_name,
                        &stem,
                        cfg.renders_3d_clay_surface,
                        cfg.renders_3d_contact_labels,
                        &cfg.renders_3d_sss_preset,
                    );
                    write_tracked_file(
                        &bundle_root,
                        &format!("05_renders_3d/scripts/{stem}.pml"),
                        "viewer_script",
                        pml.as_bytes(),
                        &mut written,
                    )?;
                    let cxc = format_chimerax_script(
                        &target.complex_id,
                        &item.ligand_name,
                        &stem,
                        cfg.renders_3d_clay_surface,
                        cfg.renders_3d_contact_labels,
                        &cfg.renders_3d_sss_preset,
                    );
                    write_tracked_file(
                        &bundle_root,
                        &format!("05_renders_3d/scripts/{stem}.cxc"),
                        "viewer_script",
                        cxc.as_bytes(),
                        &mut written,
                    )?;
                }

                visual_targets.push(CampaignVisualTarget {
                    complex_id: target.complex_id.clone(),
                    ligand_id: item.ligand_id.clone(),
                    ligand_name: item.ligand_name.clone(),
                    safe_stem: stem,
                    rank_in_target: item.rank,
                    affinity_kcal: item.best_affinity_kcal,
                    cnn_score: item.best_cnn_score,
                    boltz2_hybrid_pk: item.boltz2_hybrid_pk,
                    hbond_count: item.best_hbond_count,
                    pose_coords_centered: top1.coords_centered.clone(),
                });
            }
        }
    }

    if cfg.interactions_csv && interactions_rows > 0 {
        write_tracked_file(
            &bundle_root,
            "00_summary/interactions_summary.csv",
            "interactions_csv",
            interactions_csv.as_bytes(),
            &mut written,
        )?;
    }

    // 9) Optional full reproducible .kiteproj archive
    if cfg.project_archive_kiteproj {
        let save_req = ProjectSaveRequest {
            title: req
                .campaign
                .as_ref()
                .map(|c| c.name.clone())
                .filter(|s| !s.trim().is_empty())
                .or_else(|| Some(format!("Campaign {}", report.matrix_id))),
            campaign: req.campaign.clone().or_else(|| report.campaign_snapshot.clone()),
            ..Default::default()
        };
        match core.save_project(save_req) {
            Ok((zip_bytes, _summary)) => {
                write_tracked_file(
                    &bundle_root,
                    "project_archive.kiteproj",
                    "project_archive",
                    &zip_bytes,
                    &mut written,
                )?;
            }
            Err(err) => warnings.push(format!("Could not embed .kiteproj archive: {err}")),
        }
    }

    // 10) Campaign template JSON + SHA-256 bundle_manifest.json
    let campaign_to_save = req.campaign.as_ref().or(report.campaign_snapshot.as_ref());
    if cfg.campaign_manifest {
        if let Some(camp) = campaign_to_save {
            let camp_bytes = serde_json::to_vec_pretty(camp)?;
            write_tracked_file(
                &bundle_root,
                "00_summary/campaign_spec.kitecampaign.json",
                "campaign_spec",
                &camp_bytes,
                &mut written,
            )?;
        }
        let manifest_obj = serde_json::json!({
            "schema_version": 1,
            "matrix_id": report.matrix_id,
            "engine_mode": report.engine_mode,
            "campaign_sha256": report.campaign_sha256,
            "total_targets": report.total_targets,
            "total_ligands": report.total_ligands,
            "total_pairs": report.total_pairs,
            "completed_pairs": report.completed_pairs,
            "failed_pairs": report.failed_pairs,
            "files": written,
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest_obj)?;
        write_tracked_file(
            &bundle_root,
            "00_summary/bundle_manifest.json",
            "manifest",
            &manifest_bytes,
            &mut written,
        )?;
    }

    let total_bytes: u64 = written.iter().map(|f| f.bytes as u64).sum();
    let _ = BatchExportFormat::Csv; // keep import cleanly referenced

    Ok(CampaignBundleExportReport {
        matrix_id: report.matrix_id,
        bundle_dir: bundle_root.display().to_string(),
        campaign_sha256: report.campaign_sha256,
        total_files: written.len(),
        total_bytes,
        written_files: written,
        visual_targets,
        warnings,
    })
}

pub(crate) fn write_bundle_visual_artifact_impl(
    req: &CampaignBundleArtifactWriteRequest,
) -> Result<CampaignBundleFileEntry, CoreError> {
    let rel_path = validate_visual_artifact_rel_path(&req.rel_path)?;
    let bundle_root = PathBuf::from(req.bundle_dir.trim());
    if !bundle_root.is_dir() {
        return Err(CoreError::InvalidDockingConfig {
            field: "bundle_dir".to_string(),
            reason: format!("campaign bundle directory '{}' does not exist", bundle_root.display()),
        });
    }
    let bytes = decode_base64_standard(&req.content_base64)?;
    let full = bundle_root.join(&rel_path);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(&full, &bytes).map_err(|source| CoreError::Io {
        path: full.display().to_string(),
        source,
    })?;
    let entry = CampaignBundleFileEntry {
        rel_path: rel_path.clone(),
        category: if req.category.trim().is_empty() {
            "visual_artifact".to_string()
        } else {
            req.category.trim().to_string()
        },
        bytes: bytes.len(),
        sha256: sha256_hex(&bytes),
    };

    // Append/update entry in 00_summary/bundle_manifest.json if it exists.
    let manifest_path = bundle_root.join("00_summary/bundle_manifest.json");
    if manifest_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&manifest_path) {
            if let Ok(mut doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(arr) = doc.get_mut("files").and_then(|v| v.as_array_mut()) {
                    arr.retain(|it| it.get("rel_path").and_then(|v| v.as_str()) != Some(&rel_path));
                    if let Ok(val) = serde_json::to_value(&entry) {
                        arr.push(val);
                    }
                    if let Ok(updated) = serde_json::to_vec_pretty(&doc) {
                        let _ = fs::write(&manifest_path, updated);
                    }
                }
            }
        }
    }

    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_proto::{
        BatchJobStatus, BatchLigandResult, CampaignOutputConfig, DockingPoseRow, GridBox,
        LigandFormat, MultiProteinBatchReport, MultiProteinTargetReport,
    };

    #[test]
    fn campaign_bundle_writes_top1_pdb_sdf_tables_scripts_and_blocks_traversal() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures");
        let core = StudioCore::new(fixtures);

        // Upload a real 3-atom ligand into the session library
        let sdf = "TESTLIG\n  KITE\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n    1.4000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n    2.1000    1.2000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\n  2  3  2  0  0  0  0\nM  END\n$$$$\n";
        let up = core
            .register_ligands(kite_proto::UploadLigandsRequest {
                filename: "panel.sdf".to_string(),
                content: sdf.to_string(),
                format: Some(LigandFormat::Sdf),
            })
            .expect("upload ligand");
        let lig_id = up.added[0].ligand_id.clone();

        let report = MultiProteinBatchReport {
            matrix_id: "matrix_bundle_test".to_string(),
            status: BatchJobStatus::Completed,
            engine_mode: "kite3:dock-native".to_string(),
            total_targets: 1,
            completed_targets: 1,
            total_ligands: 1,
            total_pairs: 1,
            completed_pairs: 1,
            failed_pairs: 0,
            campaign_sha256: Some("deadbeef".to_string()),
            targets: vec![MultiProteinTargetReport {
                complex_id: "2HYY".to_string(),
                title: "Human ABL1 Kinase".to_string(),
                batch_id: String::new(),
                status: BatchJobStatus::Completed,
                grid_box: GridBox::default(),
                box_source: "auto_ligand".to_string(),
                total_ligands: 1,
                completed_ligands: 1,
                results: vec![BatchLigandResult {
                    rank: 1,
                    ligand_id: lig_id.clone(),
                    ligand_name: "TESTLIG".to_string(),
                    source_file: "panel.sdf".to_string(),
                    format: LigandFormat::Sdf,
                    status: BatchItemStatus::Completed,
                    heavy_atom_count: 3,
                    best_affinity_kcal: Some(-8.75),
                    best_cnn_score: Some(0.91),
                    best_hbond_count: 2,
                    pose_count: 1,
                    poses: vec![DockingPoseRow {
                        pose_id: 1,
                        affinity_kcal: -8.75,
                        cnn_score: Some(0.91),
                        source_engine: "kite3".to_string(),
                        coords_centered: vec![0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 2.1, 1.2, 0.0],
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        core.batch_state.store_matrix_report(report);

        let tmp = crate::apex::writers::TempDirGuard::create("kite_bundle_test").expect("tmp dir");
        let req = CampaignBundleExportRequest {
            matrix_id: "matrix_bundle_test".to_string(),
            output: CampaignOutputConfig {
                enabled: true,
                output_dir: tmp.path.display().to_string(),
                folder_name: "run_out".to_string(),
                visual_top_k: 3,
                top1_complexes_pdb: true,
                top1_ligands_sdf: true,
                all_poses_sdf: true,
                pocket_configs: true,
                matrix_tables: true,
                interactions_csv: true,
                diagrams_2d_json: true,
                viewer_scripts: true,
                campaign_manifest: true,
                ..CampaignOutputConfig::default()
            },
            campaign: None,
        };

        let out = core.export_multi_protein_bundle(&req).expect("export bundle");
        assert_eq!(out.visual_targets.len(), 1);
        let bdir = PathBuf::from(&out.bundle_dir);
        assert!(bdir.join("00_summary/selectivity_matrix.csv").is_file());
        assert!(bdir.join("00_summary/selectivity_matrix.xlsx").is_file());
        assert!(bdir.join("00_summary/bundle_manifest.json").is_file());
        assert!(bdir.join("03_pockets_and_tables/2HYY_box.json").is_file());
        assert!(bdir.join("03_pockets_and_tables/2HYY_config.txt").is_file());
        let stem = &out.visual_targets[0].safe_stem;
        let pdb_path = bdir.join(format!("01_top1_complexes/{stem}_top1.pdb"));
        let sdf_path = bdir.join(format!("02_ligands/top1_sdf/{stem}_top1.sdf"));
        let all_sdf = bdir.join(format!("02_ligands/all_poses_sdf/{stem}_all.sdf"));
        let pml_path = bdir.join(format!("05_renders_3d/scripts/{stem}.pml"));
        let cxc_path = bdir.join(format!("05_renders_3d/scripts/{stem}.cxc"));
        assert!(pdb_path.is_file());
        assert!(sdf_path.is_file());
        assert!(all_sdf.is_file());
        assert!(pml_path.is_file());
        assert!(cxc_path.is_file());
        let pdb_str = fs::read_to_string(&pdb_path).expect("read pdb");
        assert!(pdb_str.contains("HETATM") && pdb_str.contains("LIG Z   1") && pdb_str.contains("CONECT"));
        let sdf_str = fs::read_to_string(&sdf_path).expect("read sdf");
        assert!(sdf_str.contains("KITE_AFFINITY_KCAL") && sdf_str.contains("-8.7500"));
        let pml_str = fs::read_to_string(&pml_path).expect("read pml");
        assert!(pml_str.contains("kite_sss_surface") && pml_str.contains("label (pocket and name CA)"));
        let cxc_str = fs::read_to_string(&cxc_path).expect("read cxc");
        assert!(cxc_str.contains("color protein #ebd8be target s") && cxc_str.contains("label (/Z:LIG :<4.5 & protein)"));

        // Safe visual artifact write works and updates bundle_manifest.json
        let art = core
            .write_bundle_visual_artifact(&CampaignBundleArtifactWriteRequest {
                bundle_dir: out.bundle_dir.clone(),
                rel_path: format!("04_diagrams_2d/{stem}_2d.svg"),
                category: "diagram_2d_svg".to_string(),
                content_base64: "PHN2Zz48L3N2Zz4=".to_string(),
            })
            .expect("write svg artifact");
        assert_eq!(art.bytes, 11);
        assert!(bdir.join(format!("04_diagrams_2d/{stem}_2d.svg")).is_file());

        // Path traversal is strictly rejected
        let bad = core.write_bundle_visual_artifact(&CampaignBundleArtifactWriteRequest {
            bundle_dir: out.bundle_dir,
            rel_path: "04_diagrams_2d/../../escape.svg".to_string(),
            category: "diagram_2d_svg".to_string(),
            content_base64: "PHN2Zz48L3N2Zz4=".to_string(),
        });
        assert!(bad.is_err());
    }
}
