//! Structure loading, ligands, prep, GridBox, contacts, sequence, measurement, superpose, surface, and IFP comparison tools.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::http::StatusCode;
use kite_proto::{
    AtomSelector, AtomSourceKind, CofactorRetention, GridBox, InteractionRow, KiteErrorCode,
    MeasureGeometryRequest, MetalRetention, MolecularSurfaceRequest, PoseComparisonCandidateInput,
    PoseComparisonRequest, PrepConfig, ProvenanceActor, SecondaryStructureKind, StructuredError,
    SuperposeMode, SuperposeRequest, SurfaceCarveMode, SurfaceMode, SurfaceScope,
    UploadLigandsRequest, UploadReceptorRequest, WaterRetention,
};
use kite_studio_core::sha256::sha256_hex;
use serde_json::{json, Value};

use crate::agent::{
    arg_str, bad_req, core_err_pair, req_str, strip_windows_verbatim_local_drive,
    validate_allowed_dir_path, validate_allowed_read_path, AgentBroker, MAX_AGENT_TEXT_FILE_BYTES,
};

pub(crate) async fn tool_load_structure(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let core = Arc::clone(&broker.core);
    let select_in_ui = args
        .get("select_in_ui")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let roots = broker.allowed_roots();

    let (summary, metals_count, waters_count, digest, uploaded) =
        tokio::task::spawn_blocking(move || {
            let inline_obj = args.get("inline").and_then(|v| v.as_object());
            let inline_content = args
                .get("content")
                .and_then(|v| v.as_str())
                .or_else(|| {
                    inline_obj
                        .and_then(|o| o.get("content"))
                        .and_then(|v| v.as_str())
                });
            let inline_filename = arg_str(&args, "filename").or_else(|| {
                inline_obj
                    .and_then(|o| o.get("filename"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });

            if let Some(content) = inline_content {
                let filename = inline_filename.unwrap_or("receptor.pdb");
                let actual_sha = sha256_hex(content.as_bytes());
                if let Some(expected_sha) = arg_str(&args, "sha256") {
                    if !expected_sha.eq_ignore_ascii_case(&actual_sha) {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            StructuredError {
                                code: KiteErrorCode::ParseError,
                                message: "Uploaded structure content SHA-256 mismatch."
                                    .to_string(),
                                field: Some("sha256".to_string()),
                                detail: None,
                            },
                        ));
                    }
                }
                let uploaded = core
                    .register_receptor(UploadReceptorRequest {
                        filename: filename.to_string(),
                        content: content.to_string(),
                        id: arg_str(&args, "id").map(|s| s.to_string()),
                        format: None,
                    })
                    .map_err(core_err_pair)?;
                return Ok((
                    uploaded.summary,
                    uploaded.prep_report.metal_cofactors.len(),
                    uploaded.prep_report.water_count,
                    actual_sha,
                    true,
                ));
            }

            if let Some(raw_path) = arg_str(&args, "path") {
                let canon = validate_allowed_read_path(
                    raw_path,
                    &["pdb", "cif", "mmcif"],
                    MAX_AGENT_TEXT_FILE_BYTES,
                    &roots,
                )
                .map_err(|e| (StatusCode::FORBIDDEN, e))?;
                let bytes = fs::read(&canon).map_err(|err| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        StructuredError {
                            code: KiteErrorCode::IoError,
                            message: format!("Failed reading receptor file: {err}"),
                            field: Some("path".to_string()),
                            detail: None,
                        },
                    )
                })?;
                let actual_sha = sha256_hex(&bytes);
                let content = String::from_utf8(bytes).map_err(|_| {
                    (
                        StatusCode::BAD_REQUEST,
                        StructuredError {
                            code: KiteErrorCode::ParseError,
                            message: "Structure file must be valid UTF-8 text.".to_string(),
                            field: Some("path".to_string()),
                            detail: None,
                        },
                    )
                })?;
                let filename = canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("receptor.pdb")
                    .to_string();
                let uploaded = core
                    .register_receptor(UploadReceptorRequest {
                        filename,
                        content,
                        id: arg_str(&args, "id").map(|s| s.to_string()),
                        format: None,
                    })
                    .map_err(core_err_pair)?;
                return Ok((
                    uploaded.summary,
                    uploaded.prep_report.metal_cofactors.len(),
                    uploaded.prep_report.water_count,
                    actual_sha,
                    true,
                ));
            }

            if let Some(fid) = arg_str(&args, "fixture_id").or_else(|| arg_str(&args, "complex_id")) {
                let clean = fid.to_ascii_uppercase();
                let complex = core.load_complex(&clean).map_err(core_err_pair)?;
                let prep = core
                    .inspect_receptor_prep(&complex.summary.id)
                    .map_err(core_err_pair)?;
                let fixture_pdb = core.fixtures_dir().join(format!("{}.pdb", complex.summary.id));
                let digest = if let Ok(bytes) = fs::read(&fixture_pdb) {
                    sha256_hex(&bytes)
                } else {
                    sha256_hex(complex.summary.fnv1a_hex.as_bytes())
                };
                return Ok((
                    complex.summary,
                    prep.metal_cofactors.len(),
                    prep.water_count,
                    digest,
                    false,
                ));
            }

            Err(bad_req(
                "fixture_id|path",
                "Provide 'fixture_id' (or 'complex_id', e.g. '2HYY'), 'path', or uploaded 'content'.",
            ))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("load_structure join error: {e}"),
                    field: None,
                    detail: None,
                },
            )
        })??;

    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_load_structure",
        json!({ "complex_id": summary.id, "uploaded": uploaded }),
        Some(digest.clone()),
        None,
        Some(json!({ "protein_atoms": summary.protein_atom_count, "ligand_atoms": summary.ligand_atom_count })),
    );

    let mut synced = false;
    if select_in_ui && broker.ui_relay.is_connected() {
        synced = broker.ui_relay.notify_ui(
            "sync_complex",
            json!({ "complex_id": summary.id, "select": true }),
        );
    }

    Ok(json!({
        "complex_id": summary.id,
        "title": summary.title,
        "ligand_res": summary.ligand_res,
        "protein_atoms": summary.protein_atom_count,
        "ligand_atoms": summary.ligand_atom_count,
        "chains": summary.chain_ids,
        "metals_count": metals_count,
        "waters_count": waters_count,
        "sha256": digest,
        "synced_to_ui": synced,
    }))
}

const MAX_DIR_SCAN_ENTRIES: usize = 500;
const MAX_DIR_LIGAND_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Default)]
struct ScannedDirInventory {
    ligand_files: Vec<PathBuf>,
    structure_files: Vec<String>,
    table_files: Vec<String>,
    md_files: Vec<String>,
    project_files: Vec<String>,
}

fn scan_directory_contents(
    raw_dir: &str,
    roots: &[PathBuf],
) -> Result<(PathBuf, ScannedDirInventory), (StatusCode, StructuredError)> {
    let canon_dir = validate_allowed_dir_path(raw_dir, roots).map_err(|e| (StatusCode::FORBIDDEN, e))?;
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    let rd = fs::read_dir(&canon_dir).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StructuredError {
                code: KiteErrorCode::IoError,
                message: format!("Failed reading directory: {err}"),
                field: Some("directory".to_string()),
                detail: None,
            },
        )
    })?;
    for entry in rd.flatten().take(MAX_DIR_SCAN_ENTRIES) {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let Ok(canon_file) = fs::canonicalize(entry.path()) else {
            continue;
        };
        if !canon_file.starts_with(&canon_dir) || !canon_file.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
        entries.push((fname, canon_file));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut inv = ScannedDirInventory::default();
    for (_lower_name, canon_file) in entries {
        let ext = canon_file
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let display = strip_windows_verbatim_local_drive(&canon_file.to_string_lossy());
        match ext.as_str() {
            "sdf" | "mol2" => inv.ligand_files.push(canon_file),
            "pdb" | "cif" | "mmcif" => inv.structure_files.push(display),
            "csv" | "tsv" => inv.table_files.push(display),
            "gro" | "xtc" | "dcd" => inv.md_files.push(display),
            "kiteproj" => inv.project_files.push(display),
            _ => {}
        }
    }
    Ok((canon_dir, inv))
}

pub(crate) async fn tool_add_ligands(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let core = Arc::clone(&broker.core);
    let roots = broker.allowed_roots();

    enum AddLigandsOutcome {
        ScanOnly {
            scanned_directory: String,
            ligand_files: Vec<String>,
            structure_files: Vec<String>,
            table_files: Vec<String>,
            md_files: Vec<String>,
            project_files: Vec<String>,
        },
        Added {
            added_items: Vec<kite_proto::LigandLibraryItem>,
            skipped_count: usize,
            digests: Vec<String>,
            scanned_directory: Option<String>,
            source_file_count: usize,
            companion_structures: Vec<String>,
            companion_tables: Vec<String>,
        },
    }

    let outcome = tokio::task::spawn_blocking(move || {
        let mut reqs = Vec::new();
        let mut digests = Vec::new();
        let mut skipped = 0usize;
        let clear_existing = args
            .get("clear_existing")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let scan_only = args
            .get("scan_only")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut dir_inputs: Vec<String> = Vec::new();
        if let Some(dir_arg) = arg_str(&args, "directory") {
            dir_inputs.push(dir_arg.to_string());
        }

        if let Some(files) = args.get("files").and_then(|v| v.as_array()) {
            for f in files {
                let filename = f
                    .get("filename")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ligands.sdf")
                    .to_string();
                let content = f
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| bad_req("files.content", "Missing ligand file content"))?
                    .to_string();
                digests.push(sha256_hex(content.as_bytes()));
                reqs.push(UploadLigandsRequest {
                    filename,
                    content,
                    format: None,
                });
            }
        }
        if let Some(single_content) = args.get("content").and_then(|v| v.as_str()) {
            let filename = arg_str(&args, "filename").unwrap_or("ligands.sdf").to_string();
            digests.push(sha256_hex(single_content.as_bytes()));
            reqs.push(UploadLigandsRequest {
                filename,
                content: single_content.to_string(),
                format: None,
            });
        }
        let mut path_list: Vec<String> = Vec::new();
        if let Some(paths) = args.get("paths").and_then(|v| v.as_array()) {
            for p in paths {
                let raw = p
                    .as_str()
                    .ok_or_else(|| bad_req("paths", "Each ligand path must be a string"))?;
                path_list.push(raw.to_string());
            }
        }
        if let Some(single_path) = arg_str(&args, "path") {
            path_list.push(single_path.to_string());
        }

        let mut file_paths: Vec<String> = Vec::new();
        for raw in path_list {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let is_existing_dir = fs::symlink_metadata(Path::new(trimmed))
                .map(|m| m.is_dir())
                .unwrap_or(false);
            if is_existing_dir || (scan_only && dir_inputs.is_empty()) {
                dir_inputs.push(trimmed.to_string());
            } else {
                file_paths.push(trimmed.to_string());
            }
        }

        let mut scanned_dir_label: Option<String> = None;
        let mut companion_structures: Vec<String> = Vec::new();
        let mut companion_tables: Vec<String> = Vec::new();
        let mut md_files: Vec<String> = Vec::new();
        let mut project_files: Vec<String> = Vec::new();
        let mut dir_ligand_paths: Vec<PathBuf> = Vec::new();

        for raw_dir in dir_inputs {
            let (canon_dir, inv) = scan_directory_contents(&raw_dir, &roots)?;
            if scanned_dir_label.is_none() {
                scanned_dir_label = Some(strip_windows_verbatim_local_drive(
                    &canon_dir.to_string_lossy(),
                ));
            }
            companion_structures.extend(inv.structure_files);
            companion_tables.extend(inv.table_files);
            md_files.extend(inv.md_files);
            project_files.extend(inv.project_files);
            dir_ligand_paths.extend(inv.ligand_files);
        }

        if scan_only
            || (scanned_dir_label.is_some()
                && dir_ligand_paths.is_empty()
                && reqs.is_empty()
                && file_paths.is_empty())
        {
            let lig_display: Vec<String> = dir_ligand_paths
                .iter()
                .take(40)
                .map(|p| strip_windows_verbatim_local_drive(&p.to_string_lossy()))
                .collect();
            return Ok(AddLigandsOutcome::ScanOnly {
                scanned_directory: scanned_dir_label.unwrap_or_default(),
                ligand_files: lig_display,
                structure_files: companion_structures.into_iter().take(20).collect(),
                table_files: companion_tables.into_iter().take(20).collect(),
                md_files: md_files.into_iter().take(20).collect(),
                project_files: project_files.into_iter().take(20).collect(),
            });
        }

        let mut cumulative_bytes: u64 = 0;
        let mut source_file_count = 0usize;
        for canon in dir_ligand_paths {
            let meta = match fs::metadata(&canon) {
                Ok(m) => m,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            if meta.len() > MAX_AGENT_TEXT_FILE_BYTES
                || cumulative_bytes.saturating_add(meta.len()) > MAX_DIR_LIGAND_TOTAL_BYTES
            {
                skipped += 1;
                continue;
            }
            let Ok(bytes) = fs::read(&canon) else {
                skipped += 1;
                continue;
            };
            cumulative_bytes = cumulative_bytes.saturating_add(bytes.len() as u64);
            let Ok(content) = String::from_utf8(bytes.clone()) else {
                skipped += 1;
                continue;
            };
            digests.push(sha256_hex(&bytes));
            let filename = canon
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ligands.sdf")
                .to_string();
            source_file_count += 1;
            reqs.push(UploadLigandsRequest {
                filename,
                content,
                format: None,
            });
        }

        for raw in file_paths {
            let canon = validate_allowed_read_path(
                &raw,
                &["sdf", "mol2"],
                MAX_AGENT_TEXT_FILE_BYTES,
                &roots,
            )
            .map_err(|e| (StatusCode::FORBIDDEN, e))?;
            let bytes = fs::read(&canon).map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    StructuredError {
                        code: KiteErrorCode::IoError,
                        message: format!("Failed reading ligand file: {err}"),
                        field: Some("paths".to_string()),
                        detail: None,
                    },
                )
            })?;
            digests.push(sha256_hex(&bytes));
            let content = String::from_utf8(bytes).map_err(|_| {
                (
                    StatusCode::BAD_REQUEST,
                    StructuredError {
                        code: KiteErrorCode::ParseError,
                        message: "Ligand file must be valid UTF-8.".to_string(),
                        field: Some("paths".to_string()),
                        detail: None,
                    },
                )
            })?;
            let filename = canon
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ligands.sdf")
                .to_string();
            source_file_count += 1;
            reqs.push(UploadLigandsRequest {
                filename,
                content,
                format: None,
            });
        }

        if reqs.is_empty() {
            return Err(bad_req(
                "directory|paths|files",
                "Provide 'directory', 'paths', 'path', 'files', or 'content' with .sdf/.mol2 ligands.",
            ));
        }

        if clear_existing {
            core.clear_ligands();
        }
        let mut added = Vec::new();
        for r in reqs {
            let resp = core.register_ligands(r).map_err(core_err_pair)?;
            skipped += resp.skipped.len();
            added.extend(resp.added);
        }
        Ok(AddLigandsOutcome::Added {
            added_items: added,
            skipped_count: skipped,
            digests,
            scanned_directory: scanned_dir_label,
            source_file_count,
            companion_structures: companion_structures.into_iter().take(12).collect(),
            companion_tables: companion_tables.into_iter().take(12).collect(),
        })
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StructuredError {
                code: KiteErrorCode::InternalError,
                message: format!("add_ligands join error: {e}"),
                field: None,
                detail: None,
            },
        )
    })??;

    match outcome {
        AddLigandsOutcome::ScanOnly {
            scanned_directory,
            ligand_files,
            structure_files,
            table_files,
            md_files,
            project_files,
        } => Ok(json!({
            "scanned_directory": scanned_directory,
            "scan_only": true,
            "ligand_file_count": ligand_files.len(),
            "ligand_files": ligand_files,
            "structure_files": structure_files,
            "table_files": table_files,
            "md_files": md_files,
            "project_files": project_files,
            "added_count": 0,
        })),
        AddLigandsOutcome::Added {
            added_items,
            skipped_count,
            digests,
            scanned_directory,
            source_file_count,
            companion_structures,
            companion_tables,
        } => {
            let total_library = broker.core.list_ligands().len();
            let added_count = added_items.len();
            let ligands: Vec<Value> = added_items
                .into_iter()
                .take(20)
                .map(|l| {
                    json!({
                        "ligand_id": l.ligand_id,
                        "name": l.name,
                        "heavy_atoms": l.heavy_atom_count,
                        "rotatable_bonds": l.rotatable_bonds,
                        "mw": (l.molecular_weight * 100.0).round() / 100.0,
                    })
                })
                .collect();
            broker.core.append_provenance(
                ProvenanceActor::Agent,
                "kite_add_ligands",
                json!({
                    "added_count": added_count,
                    "total_library": total_library,
                    "scanned_directory": scanned_directory,
                }),
                digests.first().cloned(),
                None,
                None,
            );
            broker
                .ui_relay
                .notify_ui("sync_ligands", json!({ "total": total_library }));

            Ok(json!({
                "added_count": added_count,
                "skipped_count": skipped_count,
                "total_library_count": total_library,
                "scanned_directory": scanned_directory,
                "source_file_count": source_file_count,
                "companion_structures": companion_structures,
                "companion_tables": companion_tables,
                "truncated": added_count > ligands.len(),
                "ligands": ligands,
            }))
        }
    }
}

pub(crate) async fn tool_inspect_prep(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let complex_id = req_str(&args, "complex_id")?.to_string();
    let mut prep = PrepConfig::default();
    if let Some(wr) = arg_str(&args, "water_retention").or_else(|| arg_str(&args, "water_handling"))
    {
        prep.water_retention = match wr {
            "strip_bulk" | "remove_all" => WaterRetention::StripBulk,
            "retain_bridging" | "retain_pocket" => WaterRetention::RetainBridging,
            "retain_all" => WaterRetention::RetainAll,
            _ => {
                return Err(bad_req(
                    "water_retention",
                    format!("Unsupported water_retention '{wr}'"),
                ))
            }
        };
    }
    if let Some(mr) = arg_str(&args, "metal_retention") {
        prep.metal_retention = match mr {
            "retain_and_coordinate" => MetalRetention::RetainAndCoordinate,
            "retain_passive" => MetalRetention::RetainPassive,
            "strip_all" => MetalRetention::StripAll,
            _ => {
                return Err(bad_req(
                    "metal_retention",
                    format!("Unsupported metal_retention '{mr}'"),
                ))
            }
        };
    } else if let Some(km) = args.get("keep_metals").and_then(|v| v.as_bool()) {
        prep.metal_retention = if km {
            MetalRetention::RetainAndCoordinate
        } else {
            MetalRetention::StripAll
        };
    }
    if let Some(cr) = arg_str(&args, "cofactor_retention") {
        prep.cofactor_retention = match cr {
            "retain_all" => CofactorRetention::RetainAll,
            "retain_pocket_only" => CofactorRetention::RetainPocketOnly,
            "strip_all" => CofactorRetention::StripAll,
            _ => {
                return Err(bad_req(
                    "cofactor_retention",
                    format!("Unsupported cofactor_retention '{cr}'"),
                ))
            }
        };
    } else if let Some(kc) = args.get("keep_cofactors").and_then(|v| v.as_bool()) {
        prep.cofactor_retention = if kc {
            CofactorRetention::RetainAll
        } else {
            CofactorRetention::StripAll
        };
    }
    let core = Arc::clone(&broker.core);
    let cid = complex_id.clone();
    let report =
        tokio::task::spawn_blocking(move || core.inspect_receptor_prep_with_config(&cid, &prep))
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("inspect_prep join error: {e}"),
                        field: None,
                        detail: None,
                    },
                )
            })?
            .map_err(core_err_pair)?;

    let metals: Vec<String> = report.metal_cofactors.iter().take(12).cloned().collect();
    let cofactors: Vec<String> = report.retained_cofactors.iter().take(12).cloned().collect();
    let warnings: Vec<String> = report.warnings.iter().take(8).cloned().collect();
    Ok(json!({
        "complex_id": report.complex_id,
        "protein_atoms": report.protein_atoms,
        "ligand_atoms": report.ligand_atoms,
        "water_count": report.water_count,
        "retained_waters": report.retained_waters,
        "metals_count": report.metal_cofactors.len(),
        "metals": metals,
        "cofactors_count": report.retained_cofactors.len(),
        "cofactors": cofactors,
        "flexible_residues": report.flexible_residues,
        "ligand_rotatable_bonds": report.ligand_rotatable_bonds,
        "warnings": warnings,
    }))
}

pub(crate) async fn tool_set_box(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let complex_id = req_str(&args, "complex_id")?.to_string();
    let mode = arg_str(&args, "mode").unwrap_or("auto").to_string();
    let padding = args
        .get("padding_angstrom")
        .and_then(|v| v.as_f64())
        .unwrap_or(4.0) as f32;

    let core = Arc::clone(&broker.core);
    let cid = complex_id.clone();
    let args_clone = args.clone();
    let mode_clone = mode.clone();
    let gbox =
        tokio::task::spawn_blocking(move || -> Result<GridBox, (StatusCode, StructuredError)> {
            match mode_clone.as_str() {
                "auto" => core.auto_grid_box(&cid, padding).map_err(core_err_pair),
                "blind" => core
                    .whole_receptor_grid_box(&cid, padding)
                    .map_err(core_err_pair),
                "manual" => {
                    let nested_box = args_clone.get("grid_box");
                    let c_arr = args_clone
                        .get("center")
                        .or_else(|| nested_box.and_then(|b| b.get("center")))
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() == 3)
                        .ok_or_else(|| bad_req("center", "Manual mode requires 3D center [x,y,z]"))?;
                    let s_arr = args_clone
                        .get("size")
                        .or_else(|| nested_box.and_then(|b| b.get("size")))
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() == 3)
                        .ok_or_else(|| bad_req("size", "Manual mode requires 3D size [sx,sy,sz]"))?;
                    let parse3 = |arr: &[Value], field: &str| -> Result<[f32; 3], (StatusCode, StructuredError)> {
                        let mut out = [0.0f32; 3];
                        for i in 0..3 {
                            let v = arr[i]
                                .as_f64()
                                .ok_or_else(|| bad_req(field, "Expected numeric coordinate"))?;
                            if !v.is_finite() {
                                return Err(bad_req(field, "Coordinates must be finite"));
                            }
                            out[i] = v as f32;
                        }
                        Ok(out)
                    };
                    let center = parse3(c_arr, "center")?;
                    let size = parse3(s_arr, "size")?;
                    if size.iter().any(|&d| d <= 0.0 || d > 200.0) {
                        return Err(bad_req(
                            "size",
                            "Box dimensions must be in (0, 200] Angstrom",
                        ));
                    }
                    Ok(GridBox {
                        center,
                        size,
                        padding_angstrom: padding,
                    })
                }
                other => Err(bad_req("mode", format!("Unsupported box mode '{other}'"))),
            }
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("set_box join error: {e}"),
                    field: None,
                    detail: None,
                },
            )
        })??;

    broker.core.set_cached_grid_box(&complex_id, &gbox);
    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_set_box",
        json!({ "complex_id": complex_id, "mode": mode, "grid_box": gbox }),
        None,
        None,
        None,
    );
    let synced = broker.ui_relay.notify_ui(
        "sync_grid_box",
        json!({ "complex_id": complex_id, "grid_box": gbox }),
    );
    Ok(json!({
        "complex_id": complex_id,
        "mode": mode,
        "grid_box": gbox,
        "synced_to_ui": synced,
    }))
}

pub(crate) async fn tool_interactions(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let complex_id = req_str(&args, "complex_id")?.to_string();
    let run_id = args
        .get("run_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let pose_id = args
        .get("pose_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let limit = (args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as usize).clamp(1, 30);

    let core = Arc::clone(&broker.core);
    let cid = complex_id.clone();
    let rows: Vec<InteractionRow> = tokio::task::spawn_blocking(move || {
        core.analyze_stored_pose_interactions(&cid, run_id, pose_id)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StructuredError {
                code: KiteErrorCode::InternalError,
                message: format!("interactions join error: {e}"),
                field: None,
                detail: None,
            },
        )
    })?
    .map_err(core_err_pair)?;

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for r in &rows {
        let k = serde_json::to_string(&r.kind)
            .unwrap_or_default()
            .trim_matches('"')
            .to_string();
        *counts.entry(k).or_insert(0) += 1;
    }
    let total = rows.len();
    let page: Vec<Value> = rows
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|r| {
            json!({
                "kind": r.kind,
                "residue": format!("{} {}:{}", r.res_name, r.chain, r.res_seq),
                "chain": r.chain,
                "res_seq": r.res_seq,
                "res_name": r.res_name,
                "protein_atom": r.protein_atom,
                "ligand_atom": r.ligand_atom,
                "dist_a": (r.distance_angstrom * 100.0).round() / 100.0,
            })
        })
        .collect();
    let next_offset = if offset + page.len() < total {
        Some(offset + page.len())
    } else {
        None
    };

    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_interactions",
        json!({ "complex_id": complex_id, "run_id": run_id, "pose_id": pose_id }),
        None,
        None,
        Some(json!({ "total_contacts": total })),
    );

    Ok(json!({
        "complex_id": complex_id,
        "run_id": run_id,
        "pose_id": pose_id,
        "total": total,
        "truncated": next_offset.is_some(),
        "next_offset": next_offset,
        "counts_by_kind": counts,
        "interactions": page,
    }))
}

pub(crate) async fn tool_compare_poses(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let complex_id = req_str(&args, "complex_id")?.to_string();
    let run_id = args
        .get("run_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let ligand_id = arg_str(&args, "ligand_id").map(|s| s.to_string());
    let candidates: Vec<PoseComparisonCandidateInput> =
        if let Some(val) = args.get("candidates").filter(|v| !v.is_null()) {
            serde_json::from_value(val.clone())
                .map_err(|e| bad_req("candidates", format!("Invalid candidates array: {e}")))?
        } else {
            Vec::new()
        };

    let req = PoseComparisonRequest {
        complex_id: complex_id.clone(),
        run_id,
        ligand_id,
        candidates,
    };
    let core = Arc::clone(&broker.core);
    let report = tokio::task::spawn_blocking(move || core.compare_poses(req))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("compare_poses join error: {e}"),
                    field: None,
                    detail: None,
                },
            )
        })?
        .map_err(core_err_pair)?;

    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_compare_poses",
        json!({ "complex_id": report.complex_id, "run_id": report.run_id }),
        None,
        None,
        Some(json!({
            "candidates": report.candidates.len(),
            "conserved_residues": report.residue_matrix.iter().filter(|r| r.is_conserved).count(),
        })),
    );

    serde_json::to_value(report).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StructuredError {
                code: KiteErrorCode::InternalError,
                message: format!("Failed serializing compare_poses report: {e}"),
                field: None,
                detail: None,
            },
        )
    })
}

type RunPoseLigand = (Option<String>, Option<Vec<f32>>);

fn resolve_run_pose_ligand(
    broker: &AgentBroker,
    args: &Value,
) -> Result<RunPoseLigand, (StatusCode, StructuredError)> {
    let run_id = args
        .get("run_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let pose_id = args
        .get("pose_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());

    if let Some(rid) = run_id {
        let run = broker
            .core
            .get_docking_run(rid)
            .ok_or_else(|| bad_req("run_id", "Run not found"))?;
        let pose = match pose_id {
            Some(pid) => run.result.poses.iter().find(|p| p.pose_id == pid),
            None => run.result.poses.first(),
        }
        .ok_or_else(|| bad_req("pose_id", "Pose not found in run"))?;
        return Ok((run.result.ligand_id, Some(pose.coords_centered.clone())));
    }
    Ok((arg_str(args, "ligand_id").map(str::to_string), None))
}

pub(crate) async fn tool_analyze(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let action = req_str(&args, "action")?.to_string();
    let complex_id = req_str(&args, "complex_id")?.to_string();
    let (lig_id, pose_coords) = resolve_run_pose_ligand(broker, &args)?;

    match action.as_str() {
        "sequence" => {
            let core = Arc::clone(&broker.core);
            let cid = complex_id.clone();
            let report = tokio::task::spawn_blocking(move || {
                core.get_complex_sequence(&cid, lig_id.as_deref(), pose_coords.as_deref())
            })
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("sequence join error: {e}"),
                        field: None,
                        detail: None,
                    },
                )
            })?
            .map_err(core_err_pair)?;

            let target_chain = arg_str(&args, "chain");
            let chain_obj = match target_chain {
                Some(ch) => report
                    .chains
                    .iter()
                    .find(|c| c.chain_id.eq_ignore_ascii_case(ch))
                    .ok_or_else(|| bad_req("chain", format!("Chain '{ch}' not found")))?,
                None => report
                    .chains
                    .first()
                    .ok_or_else(|| bad_req("chain", "No polymer chains in complex"))?,
            };
            let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let limit =
                (args.get("limit").and_then(|v| v.as_u64()).unwrap_or(80) as usize).clamp(1, 120);
            let total_res = chain_obj.residues.len();
            let slice_res: Vec<Value> = chain_obj
                .residues
                .iter()
                .skip(offset)
                .take(limit)
                .map(|r| {
                    let ss = match r.ss {
                        SecondaryStructureKind::Helix => "H",
                        SecondaryStructureKind::Sheet => "E",
                        SecondaryStructureKind::Coil => "C",
                    };
                    json!({
                        "res_seq": r.res_seq,
                        "res_name": r.res_name,
                        "code1": r.code1,
                        "ss": ss,
                        "in_pocket": r.is_pocket,
                    })
                })
                .collect();
            let pocket_residues: Vec<String> = chain_obj
                .residues
                .iter()
                .filter(|r| r.is_pocket)
                .take(30)
                .map(|r| format!("{}{}", r.res_name, r.res_seq))
                .collect();
            let next_offset = if offset + slice_res.len() < total_res {
                Some(offset + slice_res.len())
            } else {
                None
            };
            let ligand_atom_names: Vec<String> = report
                .selectable_atoms
                .iter()
                .filter(|a| a.source == AtomSourceKind::Ligand)
                .take(36)
                .map(|a| a.atom_name.clone())
                .collect();
            let ligand_res = report
                .selectable_atoms
                .iter()
                .find(|a| a.source == AtomSourceKind::Ligand)
                .map(|a| format!("{} {}:{}", a.res_name, a.chain, a.res_seq));
            let metal_atoms: Vec<String> = report
                .selectable_atoms
                .iter()
                .filter(|a| a.source == AtomSourceKind::Metal)
                .take(12)
                .map(|a| format!("{} {}:{} .{}", a.res_name, a.chain, a.res_seq, a.atom_name))
                .collect();
            Ok(json!({
                "complex_id": report.complex_id,
                "chains": report.chains.iter().map(|c| c.chain_id.clone()).collect::<Vec<_>>(),
                "chain": chain_obj.chain_id,
                "total_residues": total_res,
                "pocket_residue_count": report.pocket_residue_count,
                "pocket_residues": pocket_residues,
                "ligand_res": ligand_res,
                "ligand_atoms": ligand_atom_names,
                "metal_atoms": metal_atoms,
                "truncated": next_offset.is_some(),
                "next_offset": next_offset,
                "residues": slice_res,
            }))
        }
        "measure" => {
            let kind_str = arg_str(&args, "measure_kind")
                .or_else(|| arg_str(&args, "kind"))
                .unwrap_or("distance");
            let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
                "distance" => kite_proto::MeasurementKind::Distance,
                "angle" => kite_proto::MeasurementKind::Angle,
                other => return Err(bad_req("measure_kind", format!("Unsupported kind '{other}'"))),
            };
            let atoms_val = args
                .get("atoms")
                .cloned()
                .ok_or_else(|| bad_req("atoms", "Missing 'atoms' selector array"))?;
            let normalized_atoms_val = match atoms_val {
                Value::Array(arr) => Value::Array(
                    arr.into_iter()
                        .map(normalize_atom_selector_json)
                        .collect(),
                ),
                other => other,
            };
            let atoms: Vec<AtomSelector> = serde_json::from_value(normalized_atoms_val)
                .map_err(|e| bad_req("atoms", format!("Invalid AtomSelector array: {e}")))?;
            let req = MeasureGeometryRequest {
                complex_id: complex_id.clone(),
                kind,
                atoms,
                ligand_id: lig_id,
                centered_ligand_coords: pose_coords,
            };
            let core = Arc::clone(&broker.core);
            let res = tokio::task::spawn_blocking(move || core.measure_geometry(req))
                .await
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        StructuredError {
                            code: KiteErrorCode::InternalError,
                            message: format!("measure join error: {e}"),
                            field: None,
                            detail: None,
                        },
                    )
                })?
                .map_err(core_err_pair)?;

            broker.core.append_provenance(
                ProvenanceActor::Agent,
                "kite_measure",
                json!({ "complex_id": complex_id, "label": res.label }),
                None,
                None,
                Some(json!({ "value": res.value, "unit": res.unit })),
            );
            broker
                .ui_relay
                .notify_ui("sync_measurement", json!({ "measurement": res }));
            Ok(serde_json::to_value(res).unwrap_or_else(|_| json!({})))
        }
        other => Err(bad_req(
            "action",
            format!("Unsupported analyze action '{other}'"),
        )),
    }
}

pub(crate) async fn tool_superpose(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let reference_id = req_str(&args, "reference_id")?.to_string();
    let mobile_id = req_str(&args, "mobile_id")?.to_string();
    let mode = match arg_str(&args, "mode").unwrap_or("ca_sequence") {
        "ca_sequence" => SuperposeMode::CaSequence,
        "backbone" => SuperposeMode::Backbone,
        "pocket_5a" => SuperposeMode::Pocket5A,
        other => return Err(bad_req("mode", format!("Unsupported superpose mode '{other}'"))),
    };
    let apply_to_view = args
        .get("apply_to_view")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let req = SuperposeRequest {
        reference_id: reference_id.clone(),
        mobile_id: mobile_id.clone(),
        reference_chain: arg_str(&args, "reference_chain").map(|s| s.to_string()),
        mobile_chain: arg_str(&args, "mobile_chain").map(|s| s.to_string()),
        mode,
        iterative_prune: args
            .get("iterative_prune")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        prune_cutoff_angstrom: args
            .get("prune_cutoff_angstrom")
            .and_then(|v| v.as_f64())
            .unwrap_or(2.0) as f32,
        reference_ligand_id: None,
        reference_centered_ligand_coords: None,
    };

    let core = Arc::clone(&broker.core);
    let res = tokio::task::spawn_blocking(move || core.superpose_complexes(&req))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("superpose join error: {e}"),
                    field: None,
                    detail: None,
                },
            )
        })?
        .map_err(core_err_pair)?;

    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_superpose",
        json!({ "reference_id": reference_id, "mobile_id": mobile_id, "mode": mode }),
        None,
        None,
        Some(json!({ "rmsd_angstrom": res.rmsd_angstrom, "aligned_residues": res.aligned_residues })),
    );
    if apply_to_view {
        broker
            .ui_relay
            .notify_ui("apply_superpose", json!({ "result": res }));
    }

    Ok(json!({
        "reference_id": res.reference_id,
        "mobile_id": res.mobile_id,
        "reference_chain": res.reference_chain,
        "mobile_chain": res.mobile_chain,
        "mode": res.mode,
        "rmsd_angstrom": res.rmsd_angstrom,
        "all_pairs_rmsd_angstrom": res.all_pairs_rmsd_angstrom,
        "tm_score": res.tm_score,
        "seq_identity_pct": res.seq_identity_pct,
        "aligned_residues": res.aligned_residues,
        "pruned_residues": res.pruned_residues,
        "fitted_atom_pairs": res.fitted_atom_pairs,
        "rotation": res.rotation,
        "translation": res.translation,
    }))
}

pub(crate) async fn tool_surface(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let complex_id = req_str(&args, "complex_id")?.to_string();
    let scope = match arg_str(&args, "scope").unwrap_or("receptor") {
        "receptor" => SurfaceScope::Receptor,
        "ligand" => SurfaceScope::Ligand,
        other => return Err(bad_req("scope", format!("Unsupported surface scope '{other}'"))),
    };
    let mode = match arg_str(&args, "mode").unwrap_or("ses") {
        "ses" => SurfaceMode::Ses,
        "sas" => SurfaceMode::Sas,
        "vdw" => SurfaceMode::Vdw,
        other => return Err(bad_req("mode", format!("Unsupported surface mode '{other}'"))),
    };
    let carve_mode = match arg_str(&args, "carve_mode").unwrap_or("none") {
        "none" => SurfaceCarveMode::None,
        "preset" => SurfaceCarveMode::Preset,
        other => return Err(bad_req("carve_mode", format!("Unsupported carve_mode '{other}'"))),
    };
    let (lig_id, pose_coords) = resolve_run_pose_ligand(broker, &args)?;
    let surface_coords = pose_coords.map(|flat| flat.as_chunks::<3>().0.to_vec());
    let req = MolecularSurfaceRequest {
        complex_id: complex_id.clone(),
        scope,
        mode,
        probe_radius: args
            .get("probe_radius")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.4) as f32,
        resolution: args
            .get("resolution")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.35) as f32,
        chains: None,
        carve_mode,
        centered_ligand_coords: surface_coords,
        ligand_id: lig_id,
        smooth_passes: args
            .get("smooth_passes")
            .and_then(|v| v.as_u64())
            .unwrap_or(6)
            .min(10) as u8,
        ..Default::default()
    };
    let apply_to_view = args
        .get("apply_to_view")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let core = Arc::clone(&broker.core);
    let req_clone = req.clone();
    let (_, metrics) =
        tokio::task::spawn_blocking(move || core.compute_molecular_surface(&req_clone, 1))
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("surface join error: {e}"),
                        field: None,
                        detail: None,
                    },
                )
            })?
            .map_err(core_err_pair)?;

    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_surface",
        json!({ "complex_id": complex_id, "mode": mode, "resolution": req.resolution, "smooth_passes": req.smooth_passes }),
        None,
        None,
        Some(json!({ "total_sasa_angstrom2": metrics.total_sasa_angstrom2, "buried_sasa_angstrom2": metrics.buried_sasa_angstrom2 })),
    );
    if apply_to_view {
        broker
            .ui_relay
            .notify_ui("sync_surface", json!({ "request": req }));
    }

    Ok(serde_json::to_value(metrics).unwrap_or_else(|_| json!({})))
}

fn parse_residue_hint(raw: &str) -> (Option<String>, Option<i32>, Option<String>) {
    let text = raw.trim();
    if text.is_empty() {
        return (None, None, None);
    }
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() == 2 {
        // e.g. "MET A:318" or "STI A:600"
        let (ch, seq, _) = parse_residue_hint(parts[1]);
        return (ch, seq, Some(parts[0].to_string()));
    }
    if let Some((left, right)) = text.split_once(':') {
        let chain = left.trim().to_string();
        let right = right.trim();
        if let Ok(seq) = right.parse::<i32>() {
            return (
                if chain.is_empty() { None } else { Some(chain) },
                Some(seq),
                None,
            );
        }
        // e.g. "A:ASP25" -> chain="A", res_name="ASP", res_seq=25
        let digit_idx = right.find(|c: char| c.is_ascii_digit() || c == '-');
        if let Some(idx) = digit_idx {
            let rn = right[..idx].trim();
            if let Ok(seq) = right[idx..].trim().parse::<i32>() {
                return (
                    if chain.is_empty() { None } else { Some(chain) },
                    Some(seq),
                    if rn.is_empty() { None } else { Some(rn.to_string()) },
                );
            }
        }
        return (
            if chain.is_empty() { None } else { Some(chain) },
            None,
            None,
        );
    }
    if let Ok(seq) = text.parse::<i32>() {
        return (None, Some(seq), None);
    }
    let digit_idx = text.find(|c: char| c.is_ascii_digit() || c == '-');
    if let Some(idx) = digit_idx {
        let rn = text[..idx].trim();
        if let Ok(seq) = text[idx..].trim().parse::<i32>() {
            return (
                None,
                Some(seq),
                if rn.is_empty() { None } else { Some(rn.to_string()) },
            );
        }
    }
    (None, None, None)
}

fn normalize_atom_selector_json(val: Value) -> Value {
    let Value::Object(mut obj) = val else {
        return val;
    };
    if let Some(res_raw) = obj
        .get("residue")
        .and_then(|v| v.as_str())
        .map(str::to_string)
    {
        let (parsed_chain, parsed_seq, parsed_name) = parse_residue_hint(&res_raw);
        if !obj.contains_key("chain") {
            if let Some(ch) = parsed_chain {
                obj.insert("chain".to_string(), Value::String(ch));
            }
        }
        if !obj.contains_key("res_seq") {
            if let Some(seq) = parsed_seq {
                obj.insert("res_seq".to_string(), json!(seq));
            }
        }
        if !obj.contains_key("res_name") {
            if let Some(rn) = parsed_name {
                obj.insert("res_name".to_string(), Value::String(rn));
            }
        }
    }
    Value::Object(obj)
}
