//! Deterministic workflow provenance verifier (`kite-cli replay <recipe.kite.jsonl> --verify [--strict]`).

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use kite_proto::{
    GridBox, MolecularSurfaceRequest, PoseComparisonRequest, ProvenanceEntry, SuperposeMode,
    SuperposeRequest, SurfaceCarveMode, SurfaceMode,
};
use kite_studio_core::{sha256::sha256_hex, StudioCore};
use serde_json::{json, Value};

use crate::client::resolve_fixtures_dir;

pub fn cmd_replay(args: &[String]) -> Result<(), String> {
    let mut recipe_path: Option<PathBuf> = None;
    let mut verify = false;
    let mut strict = false;
    let mut fixtures_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--verify" => verify = true,
            "--strict" => strict = true,
            "--fixtures" => {
                i += 1;
                let dir = args
                    .get(i)
                    .ok_or_else(|| "--fixtures requires a directory path".to_string())?;
                fixtures_dir = Some(PathBuf::from(dir));
            }
            other if !other.starts_with('-') && recipe_path.is_none() => {
                recipe_path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected replay argument '{other}'")),
        }
        i += 1;
    }

    let recipe = recipe_path.ok_or_else(|| {
        "usage: kite-cli replay <recipe.kite.jsonl> [--verify] [--strict] [--fixtures <dir>]"
            .to_string()
    })?;
    let file = File::open(&recipe)
        .map_err(|e| format!("failed opening recipe '{}': {e}", recipe.display()))?;
    let reader = BufReader::new(file);

    let mut entries = Vec::<ProvenanceEntry>::new();
    let mut prev_seq = 0u64;
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("failed reading line {}: {e}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: ProvenanceEntry = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid ProvenanceEntry JSON at line {}: {e}", idx + 1))?;
        if entry.seq <= prev_seq {
            return Err(format!(
                "non-monotonic sequence {} after {} at line {}",
                entry.seq,
                prev_seq,
                idx + 1
            ));
        }
        prev_seq = entry.seq;
        if let Some(ref s) = entry.input_sha256 {
            validate_sha256_hex(s, idx + 1, "input_sha256")?;
        }
        if let Some(ref s) = entry.output_sha256 {
            validate_sha256_hex(s, idx + 1, "output_sha256")?;
        }
        entries.push(entry);
    }

    if entries.is_empty() {
        return Err("recipe file contains zero provenance entries".to_string());
    }

    let resolved_fixtures = resolve_fixtures_dir(fixtures_dir.as_deref());
    let core = StudioCore::new(resolved_fixtures.clone());

    let mut verified_entries = 0usize;
    let mut matched_digests = 0usize;
    let mut skipped_external = 0usize;
    let mut mismatches = Vec::<Value>::new();

    for entry in &entries {
        match entry.action.as_str() {
            "kite_load_structure" => {
                let cid = entry
                    .params
                    .get("complex_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let uploaded = entry
                    .params
                    .get("uploaded")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if uploaded {
                    skipped_external += 1;
                    continue;
                }
                match core.load_complex(cid) {
                    Ok(frame) => {
                        verified_entries += 1;
                        if let Some(expected_sha) = entry.input_sha256.as_deref() {
                            let pdb = resolved_fixtures.join(format!("{}.pdb", frame.summary.id));
                            if let Ok(bytes) = std::fs::read(&pdb) {
                                let actual = sha256_hex(&bytes);
                                if actual == expected_sha {
                                    matched_digests += 1;
                                } else {
                                    mismatches.push(json!({
                                        "seq": entry.seq,
                                        "action": entry.action,
                                        "reason": "input_sha256 mismatch",
                                        "expected": expected_sha,
                                        "actual": actual,
                                    }));
                                }
                            }
                        }
                    }
                    Err(err) => {
                        mismatches.push(json!({
                            "seq": entry.seq,
                            "action": entry.action,
                            "reason": err.to_string(),
                        }));
                    }
                }
            }
            "kite_set_box" => {
                let cid = entry
                    .params
                    .get("complex_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let mode = entry
                    .params
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto");
                let recorded_box: Option<GridBox> = entry
                    .params
                    .get("grid_box")
                    .and_then(|v| serde_json::from_value(v.clone()).ok());
                let pad = recorded_box
                    .as_ref()
                    .map(|b| b.padding_angstrom)
                    .unwrap_or(4.0);
                let computed = match mode {
                    "auto" => core.auto_grid_box(cid, pad),
                    "blind" => core.whole_receptor_grid_box(cid, pad),
                    "manual" => {
                        if let Some(b) = recorded_box.clone() {
                            Ok(b)
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                match computed {
                    Ok(gbox) => {
                        core.set_cached_grid_box(cid, &gbox);
                        verified_entries += 1;
                        if let Some(exp) = recorded_box {
                            let diff_c = max_abs_diff3(gbox.center, exp.center);
                            let diff_s = max_abs_diff3(gbox.size, exp.size);
                            if diff_c > 1e-3 || diff_s > 1e-3 {
                                mismatches.push(json!({
                                    "seq": entry.seq,
                                    "action": entry.action,
                                    "reason": "grid_box geometry mismatch",
                                    "center_diff": diff_c,
                                    "size_diff": diff_s,
                                }));
                            }
                        }
                    }
                    Err(err) => {
                        mismatches.push(json!({
                            "seq": entry.seq,
                            "action": entry.action,
                            "reason": err.to_string(),
                        }));
                    }
                }
            }
            "kite_superpose" => {
                let reference_id = entry
                    .params
                    .get("reference_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let mobile_id = entry
                    .params
                    .get("mobile_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let mode = match entry.params.get("mode").and_then(|v| v.as_str()).unwrap_or("ca_sequence") {
                    "backbone" => SuperposeMode::Backbone,
                    "pocket_5a" => SuperposeMode::Pocket5A,
                    _ => SuperposeMode::CaSequence,
                };
                let req = SuperposeRequest {
                    reference_id,
                    mobile_id,
                    reference_chain: None,
                    mobile_chain: None,
                    mode,
                    iterative_prune: true,
                    prune_cutoff_angstrom: 2.0,
                    reference_ligand_id: None,
                    reference_centered_ligand_coords: None,
                };
                match core.superpose_complexes(&req) {
                    Ok(res) => {
                        verified_entries += 1;
                        if let Some(metrics) = &entry.verification {
                            if let Some(exp_rmsd) = metrics.get("rmsd_angstrom").and_then(|v| v.as_f64()) {
                                if (f64::from(res.rmsd_angstrom) - exp_rmsd).abs() > 1e-2 {
                                    mismatches.push(json!({
                                        "seq": entry.seq,
                                        "action": entry.action,
                                        "reason": "superpose rmsd mismatch",
                                        "expected": exp_rmsd,
                                        "actual": res.rmsd_angstrom,
                                    }));
                                }
                            }
                        }
                    }
                    Err(err) => {
                        mismatches.push(json!({
                            "seq": entry.seq,
                            "action": entry.action,
                            "reason": err.to_string(),
                        }));
                    }
                }
            }
            "kite_surface" => {
                let cid = entry
                    .params
                    .get("complex_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let mode = match entry.params.get("mode").and_then(|v| v.as_str()).unwrap_or("ses") {
                    "sas" => SurfaceMode::Sas,
                    "vdw" => SurfaceMode::Vdw,
                    _ => SurfaceMode::Ses,
                };
                let resolution = entry
                    .params
                    .get("resolution")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.35) as f32;
                let smooth_passes = entry
                    .params
                    .get("smooth_passes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(6) as u8;
                let req = MolecularSurfaceRequest {
                    complex_id: cid,
                    scope: kite_proto::SurfaceScope::Receptor,
                    mode,
                    probe_radius: 1.4,
                    resolution,
                    chains: None,
                    carve_mode: SurfaceCarveMode::None,
                    centered_ligand_coords: None,
                    ligand_id: None,
                    smooth_passes,
                    ..Default::default()
                };
                match core.compute_molecular_surface(&req, 1) {
                    Ok((_, metrics)) => {
                        verified_entries += 1;
                        if let Some(m) = &entry.verification {
                            if let Some(exp_sasa) = m.get("total_sasa_angstrom2").and_then(|v| v.as_f64()) {
                                if (f64::from(metrics.total_sasa_angstrom2) - exp_sasa).abs() > 0.5 {
                                    mismatches.push(json!({
                                        "seq": entry.seq,
                                        "action": entry.action,
                                        "reason": "surface SASA mismatch",
                                        "expected": exp_sasa,
                                        "actual": metrics.total_sasa_angstrom2,
                                    }));
                                }
                            }
                        }
                    }
                    Err(err) => {
                        mismatches.push(json!({
                            "seq": entry.seq,
                            "action": entry.action,
                            "reason": err.to_string(),
                        }));
                    }
                }
            }
            "kite_export" => {
                let kind = entry
                    .params
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cid = entry.params.get("complex_id").and_then(|v| v.as_str());
                let run_id = entry
                    .params
                    .get("run_id")
                    .and_then(|v| v.as_u64())
                    .and_then(|n| u32::try_from(n).ok());

                let replayed_bytes: Option<Vec<u8>> = match kind {
                    "box_json" | "config_txt" => {
                        let Some(complex_id) = cid else {
                            skipped_external += 1;
                            continue;
                        };
                        let gbox = match core.get_cached_grid_box(complex_id) {
                            Some(b) => Ok(b),
                            None => core.auto_grid_box(complex_id, 4.0),
                        };
                        match gbox {
                            Ok(b) if kind == "box_json" => {
                                let txt = serde_json::to_string_pretty(&json!({
                                    "center_A": b.center,
                                    "size_A": b.size,
                                }))
                                .unwrap_or_default();
                                Some(txt.into_bytes())
                            }
                            Ok(b) => {
                                let txt = format!(
                                    "center_x = {:.3}\ncenter_y = {:.3}\ncenter_z = {:.3}\nsize_x = {:.3}\nsize_y = {:.3}\nsize_z = {:.3}\n",
                                    b.center[0], b.center[1], b.center[2],
                                    b.size[0], b.size[1], b.size[2]
                                );
                                Some(txt.into_bytes())
                            }
                            Err(err) => {
                                mismatches.push(json!({
                                    "seq": entry.seq,
                                    "action": entry.action,
                                    "reason": err.to_string(),
                                }));
                                None
                            }
                        }
                    }
                    "diagram_2d_json" => {
                        let Some(complex_id) = cid else {
                            skipped_external += 1;
                            continue;
                        };
                        if run_id.is_some() {
                            skipped_external += 1;
                            continue;
                        }
                        match core.interaction_diagram_2d_for_run_pose(complex_id, None, None) {
                            Ok(report) => {
                                let txt = serde_json::to_string_pretty(&report).unwrap_or_default();
                                Some(txt.into_bytes())
                            }
                            Err(err) => {
                                mismatches.push(json!({
                                    "seq": entry.seq,
                                    "action": entry.action,
                                    "reason": err.to_string(),
                                }));
                                None
                            }
                        }
                    }
                    _ => {
                        skipped_external += 1;
                        continue;
                    }
                };

                if let Some(bytes) = replayed_bytes {
                    verified_entries += 1;
                    if let Some(expected_sha) = entry.output_sha256.as_deref() {
                        let actual_sha = sha256_hex(&bytes);
                        if actual_sha == expected_sha {
                            matched_digests += 1;
                        } else {
                            mismatches.push(json!({
                                "seq": entry.seq,
                                "action": entry.action,
                                "kind": kind,
                                "reason": "output_sha256 mismatch",
                                "expected": expected_sha,
                                "actual": actual_sha,
                            }));
                        }
                    }
                }
            }
            "kite_interactions" => {
                let cid = entry
                    .params
                    .get("complex_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if entry.params.get("run_id").is_some_and(|v| !v.is_null()) {
                    skipped_external += 1;
                    continue;
                }
                match core.analyze_interactions(cid, None) {
                    Ok(rows) => {
                        verified_entries += 1;
                        if let Some(m) = &entry.verification {
                            if let Some(exp_total) = m.get("total_contacts").and_then(|v| v.as_u64())
                            {
                                if rows.len() as u64 != exp_total {
                                    mismatches.push(json!({
                                        "seq": entry.seq,
                                        "action": entry.action,
                                        "reason": "interactions total_contacts mismatch",
                                        "expected": exp_total,
                                        "actual": rows.len(),
                                    }));
                                }
                            }
                        }
                    }
                    Err(err) => {
                        mismatches.push(json!({
                            "seq": entry.seq,
                            "action": entry.action,
                            "reason": err.to_string(),
                        }));
                    }
                }
            }
            "kite_compare_poses" => {
                let cid = entry
                    .params
                    .get("complex_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if entry.params.get("run_id").is_some_and(|v| !v.is_null()) {
                    skipped_external += 1;
                    continue;
                }
                match core.compare_poses(PoseComparisonRequest {
                    complex_id: cid,
                    run_id: None,
                    ligand_id: entry
                        .params
                        .get("ligand_id")
                        .and_then(|v| v.as_str())
                        .map(ToString::to_string),
                    candidates: Vec::new(),
                }) {
                    Ok(_) => {
                        verified_entries += 1;
                    }
                    Err(err) => {
                        mismatches.push(json!({
                            "seq": entry.seq,
                            "action": entry.action,
                            "reason": err.to_string(),
                        }));
                    }
                }
            }
            _ => {
                skipped_external += 1;
            }
        }
    }

    let status = if !mismatches.is_empty() || (strict && skipped_external > 0) {
        "FAILED"
    } else if !verify || verified_entries == 0 {
        "UNVERIFIED"
    } else if skipped_external > 0 {
        "PARTIALLY_VERIFIED"
    } else {
        "FULLY_VERIFIED"
    };
    let ok = mismatches.is_empty()
        && (!strict || skipped_external == 0)
        && (!verify || verified_entries > 0 || entries.is_empty());
    let report = json!({
        "ok": ok,
        "status": status,
        "verify": verify,
        "strict": strict,
        "total_entries": entries.len(),
        "verified_entries": verified_entries,
        "matched_digests": matched_digests,
        "skipped_external": skipped_external,
        "mismatches": mismatches,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| report.to_string())
    );

    if verify && !ok {
        let mismatch_count = report
            .get("mismatches")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if strict && skipped_external > 0 && mismatch_count == 0 {
            return Err(format!(
                "strict provenance verification failed: {skipped_external} external/non-replayable step(s) skipped"
            ));
        }
        return Err(format!(
            "provenance verification failed ({status}, {mismatch_count} mismatch(es), {skipped_external} skipped)"
        ));
    }
    Ok(())
}

fn validate_sha256_hex(s: &str, line: usize, field: &str) -> Result<(), String> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid {field} SHA-256 digest '{s}' at recipe line {line}"
        ));
    }
    Ok(())
}

fn max_abs_diff3(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}
