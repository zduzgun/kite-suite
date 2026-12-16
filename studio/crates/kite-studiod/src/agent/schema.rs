//! Canonical JSON Schema definitions for the 24-tool KITE Studio MCP / CLI contract.

use serde_json::{json, Value};

fn affinity_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "enabled": { "type": "boolean", "default": true },
            "mode": { "type": "string", "enum": ["hybrid", "standard"], "default": "hybrid" },
            "top_k": { "type": ["integer", "null"], "minimum": 1, "maximum": 500, "default": 3 },
            "top_n_ligands": { "type": ["integer", "null"], "minimum": 1, "maximum": 10000 },
            "msa_mode": { "type": "string", "enum": ["query_only", "local_a3m", "auto_mmseqs2"], "default": "query_only" },
            "msa_paths": { "type": "array", "items": { "type": "string" } },
            "weights_path": { "type": "string" },
            "affinity_seed": { "type": "integer", "minimum": 0 },
            "msa_cache_dir": { "type": "string" },
            "max_msa_seqs": { "type": "integer", "minimum": 1, "maximum": 16384 },
            "ligand_resname": { "type": "string" },
            "ignore_hetatm": { "type": "boolean", "default": false },
            "no_augment": { "type": "boolean", "default": false }
        }
    })
}

fn view_optics_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "projection": { "type": "string", "enum": ["perspective", "orthographic"] },
            "fovDeg": { "type": "number", "minimum": 10, "maximum": 120 },
            "orthoScale": { "type": "number", "minimum": 6, "maximum": 240 },
            "slabEnabled": { "type": "boolean" },
            "slabNearOffset": { "type": "number" },
            "slabFarOffset": { "type": "number" },
            "slabLockThickness": { "type": "boolean" },
            "fogEnabled": { "type": "boolean" },
            "fogFrontIntensity": { "type": "number", "minimum": 0, "maximum": 1 },
            "fogBackIntensity": { "type": "number", "minimum": 0, "maximum": 1 },
            "fogClearHalfWidth": { "type": "number", "minimum": 0.5, "maximum": 80 },
            "focusOffset": { "type": "number" },
            "dofEnabled": { "type": "boolean" },
            "dofFStop": { "type": "number", "minimum": 0.7, "maximum": 16 },
            "sliceMode": { "type": "string", "enum": ["none", "view-plane", "view-slab", "plane-x", "plane-y", "plane-z", "pocket-sphere"] },
            "sliceOffset": { "type": "number" },
            "sliceThickness": { "type": "number", "minimum": 2, "maximum": 120 },
            "sliceInvert": { "type": "boolean" },
            "sliceAffectAtoms": { "type": "boolean" }
        }
    })
}

/// Canonical 24-tool JSON Schema definitions shared by `kite-cli mcp` and `kite-cli ctl tools`.
pub fn agent_tool_definitions() -> Value {
    Value::Array(vec![
        json!({
            "name": "kite_status",
            "description": "Return KITE Studio session mode, capabilities (Vina, KITE Apex, Apex+, Boltz-2 GPU Affinity, Blender, live UI window), loaded complexes, stored RunStore runs, active MD sessions, and artifact directory.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kite_ui_state",
            "description": "Read the connected live workbench window state, including active tab, selected complex/pose, human-clicked residue, measurements count, MD frame, and camera.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "kite_load_structure",
            "description": "Load a built-in complex fixture (fixture_id/complex_id, e.g. 2HYY, 3HTB, or 4DFR) or import a validated local receptor (.pdb, .cif, .mmcif) and return its complex handle and SHA-256.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "fixture_id": { "type": "string" },
                    "complex_id": { "type": "string" },
                    "path": { "type": "string" },
                    "filename": { "type": "string" },
                    "content": { "type": "string" },
                    "id": { "type": "string" },
                    "sha256": { "type": "string" },
                    "select_in_ui": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "kite_add_ligands",
            "description": "Import one or more .sdf or .mol2 ligand files—or an entire local folder—into the session screening library, or inspect folder contents when scan_only=true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directory": { "type": "string", "description": "Local folder path containing .sdf/.mol2 ligand files (imports all valid ligand files in the folder, or lists folder contents when scan_only=true)." },
                    "scan_only": { "type": "boolean", "default": false, "description": "When true with directory/path, lists discovered receptors (.pdb/.cif), ligands (.sdf/.mol2), activity tables (.csv/.tsv), and MD files (.gro/.xtc/.dcd) without modifying the library." },
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "filename": { "type": "string" },
                    "content": { "type": "string" },
                    "clear_existing": { "type": "boolean", "default": false },
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "filename": { "type": "string" },
                                "content": { "type": "string" },
                                "sha256": { "type": "string" }
                            },
                            "required": ["filename", "content"]
                        }
                    }
                }
            }
        }),
        json!({
            "name": "kite_inspect_prep",
            "description": "Inspect receptor preparation status (crystallographic waters, catalytic/structural metals, cofactors, non-standard residues, and retention warnings).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "water_retention": { "type": "string", "enum": ["strip_bulk", "retain_bridging", "retain_all"] },
                    "metal_retention": { "type": "string", "enum": ["retain_and_coordinate", "retain_passive", "strip_all"] },
                    "cofactor_retention": { "type": "string", "enum": ["retain_all", "retain_pocket_only", "strip_all"] }
                },
                "required": ["complex_id"]
            }
        }),
        json!({
            "name": "kite_set_box",
            "description": "Compute and set the 3D docking GridBox using ligand auto-box (with per-side padding in Angstrom), whole-receptor blind mode, or explicit manual center/size.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "mode": { "type": "string", "enum": ["auto", "blind", "manual"], "default": "auto" },
                    "padding_angstrom": { "type": "number", "default": 4.0 },
                    "center": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "size": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                },
                "required": ["complex_id"]
            }
        }),
        json!({
            "name": "kite_dock",
            "description": "Run deterministic single-ligand, single-protein batch, or multi-protein matrix (M proteins × N ligands, each in its own pocket via `targets` or `complex_ids`) virtual screening using built-in AutoDock Vina v1.2.7 or configured external kite / Apex+ CLI (with optional Boltz-2 GPU Affinity).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "complex_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Shortcut list of loaded receptor complex_ids for multi-protein matrix docking (each protein uses its cached GridBox, crystal auto-box, or blind fallback)."
                    },
                    "targets": {
                        "type": "array",
                        "description": "Detailed per-protein pocket targets for multi-protein matrix docking.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "complex_id": { "type": "string" },
                                "box_mode": { "type": "string", "enum": ["auto", "blind", "custom"] },
                                "padding_angstrom": { "type": "number" },
                                "grid_box": {
                                    "type": "object",
                                    "properties": {
                                        "center": { "type": "array", "items": { "type": "number" } },
                                        "size": { "type": "array", "items": { "type": "number" } },
                                        "padding_angstrom": { "type": "number" }
                                    },
                                    "required": ["center", "size"]
                                },
                                "ligand_ids": {
                                    "type": "array",
                                    "items": { "type": "string" },
                                    "description": "Optional per-protein ligand_id subset override (inherits top-level ligand_ids when omitted)."
                                }
                            },
                            "required": ["complex_id"]
                        }
                    },
                    "ligand_id": { "type": "string" },
                    "ligand_ids": { "type": "array", "items": { "type": "string" } },
                    "batch": { "type": "boolean" },
                    "pipeline": { "type": "string", "enum": ["vina", "dock", "dock_native", "gnina_original"], "default": "vina" },
                    "scoring": { "type": "string", "enum": ["vina", "vinardo", "apex_consensus", "chem_plp"], "default": "vinardo" },
                    "profile": { "type": "string", "enum": ["hop", "cruise", "soar", "apex", "apex+", "apex_plus"], "default": "apex" },
                    "affinity": affinity_schema(),
                    "exhaustiveness": { "type": "integer", "minimum": 1, "maximum": 64, "default": 8 },
                    "num_modes": { "type": "integer", "minimum": 1, "maximum": 500, "default": 10 },
                    "seed": { "type": "integer", "default": 42 },
                    "parallel_jobs": { "type": "integer", "minimum": 1, "maximum": 64 },
                    "grid_box": {
                        "type": "object",
                        "properties": {
                            "center": { "type": "array", "items": { "type": "number" } },
                            "size": { "type": "array", "items": { "type": "number" } },
                            "padding_angstrom": { "type": "number" }
                        },
                        "required": ["center", "size"]
                    },
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 60, "default": 15 },
                    "idempotency_key": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "kite_rescore",
            "description": "Run universal fixed-pose Boltz-2 GPU Affinity rescoring on any stored docking run_id (Vina/GNINA/Native/Apex) or validated pose file (.sdf/.pdbqt/.mol2/.pdb).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "run_id": { "type": "integer", "minimum": 1 },
                    "ligand_id": { "type": "string" },
                    "poses_path": { "type": "string" },
                    "affinity": affinity_schema(),
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 25, "default": 20 }
                },
                "required": ["complex_id"]
            }
        }),
        json!({
            "name": "kite_batch_rescore",
            "description": "Run Stage B warm-GPU Boltz-2 Affinity rescoring over Top-N hits from a completed batch_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "batch_id": { "type": "string" },
                    "top_n_ligands": { "type": ["integer", "null"], "minimum": 1, "maximum": 10000, "default": 10 },
                    "affinity": affinity_schema(),
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 25, "default": 20 }
                },
                "required": ["batch_id"]
            }
        }),
        json!({
            "name": "kite_affinity",
            "description": "Execute Tab 5 Affinity workflows: experimental pK/Ki/Kd/IC50 statistical benchmark validation (validate), warm-GPU multi-format pose batch rescoring (score_batch), standalone kite2 RePaint AtomDiffusion pose generation (apex_support), safe preset external docker + GPU rescore (run_docker), or GPU/weights doctor check (doctor).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["validate", "score_batch", "apex_support", "run_docker", "doctor"] },
                    "complex_id": { "type": "string" },
                    "batch_id": { "type": "string" },
                    "run_ids": { "type": "array", "items": { "type": "integer", "minimum": 1 } },
                    "ligand_id": { "type": "string" },
                    "poses_paths": { "type": "array", "items": { "type": "string" } },
                    "ligand_resname": { "type": "string" },
                    "experimental_csv": { "type": "string" },
                    "experimental_csv_path": { "type": "string" },
                    "experimental_sdf": { "type": "string" },
                    "experimental_sdf_path": { "type": "string" },
                    "default_unit": { "type": "string", "enum": ["pk", "ki_nm", "kd_nm", "ic50_nm", "ki_um", "kd_um", "ic50_um", "delta_g_kcal_mol"], "default": "pk" },
                    "active_cutoff_pk": { "type": "number", "default": 7.0 },
                    "driver": { "type": "string", "enum": ["vina", "qvina2", "smina", "gnina", "kite"], "default": "vina" },
                    "seed": { "type": "integer", "minimum": 0 },
                    "rescore_with_affinity": { "type": "boolean", "default": true },
                    "weights_path": { "type": "string" },
                    "affinity": affinity_schema(),
                    "grid_box": {
                        "type": "object",
                        "properties": {
                            "center": { "type": "array", "items": { "type": "number" } },
                            "size": { "type": "array", "items": { "type": "number" } },
                            "padding_angstrom": { "type": "number" }
                        },
                        "required": ["center", "size"]
                    },
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 25, "default": 20 }
                },
                "required": ["action"]
            }
        }),
        json!({
            "name": "kite_job",
            "description": "Poll, wait up to 60 s, cancel, or page summary results for a running or completed background job (docking, batch screening, rescore, MD analysis, render).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": { "type": "string" },
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 60, "default": 0 },
                    "cancel": { "type": "boolean", "default": false },
                    "offset": { "type": "integer", "minimum": 0, "default": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 10 }
                },
                "required": ["job_id"]
            }
        }),
        json!({
            "name": "kite_poses",
            "description": "Page compact pose scores and Boltz-2 GPU metrics from a stored docking run_id in Rust RunStore (coordinates remain in Rust/binary transport).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "integer", "minimum": 1 },
                    "offset": { "type": "integer", "minimum": 0, "default": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 10 }
                },
                "required": ["run_id"]
            }
        }),
        json!({
            "name": "kite_compare_poses",
            "description": "Compare docked poses and crystal reference with graph-symmetry RMSD, per-residue IFP sets (kite-ifp-v2), pairwise IFP Tanimoto, and conserved contacts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "run_id": { "type": "integer", "minimum": 1 },
                    "ligand_id": { "type": "string" },
                    "candidates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": { "type": "string" },
                                "role": { "type": "string" },
                                "pose_id": { "type": "integer" },
                                "is_crystal": { "type": "boolean" }
                            }
                        }
                    }
                },
                "required": ["complex_id"]
            }
        }),
        json!({
            "name": "kite_interactions",
            "description": "Compute deterministic Rust 3D interactions (H-bonds, hydrophobic, salt bridges, pi-pi, cation-pi, metal coordination) for crystal ligand or stored (run_id, pose_id).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "run_id": { "type": "integer" },
                    "pose_id": { "type": "integer" },
                    "offset": { "type": "integer", "minimum": 0, "default": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 20 }
                },
                "required": ["complex_id"]
            }
        }),
        json!({
            "name": "kite_analyze",
            "description": "Extract sequence/pocket residue flags (plus ligand atom names & metals) or measure 2-atom Euclidean distance (Angstrom) or 3-atom angle (degrees). Example receptor selector: {\"source\":\"receptor\",\"chain\":\"A\",\"res_seq\":25,\"atom_name\":\"OD1\"}; ligand selector: {\"source\":\"ligand\",\"atom_name\":\"O2\"}.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["sequence", "measure"] },
                    "complex_id": { "type": "string" },
                    "chain": { "type": "string" },
                    "offset": { "type": "integer", "minimum": 0, "default": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 120, "default": 80 },
                    "measure_kind": { "type": "string", "enum": ["distance", "angle"], "default": "distance" },
                    "atoms": {
                        "type": "array",
                        "description": "2 atoms for distance or 3 atoms [arm1, vertex, arm2] for angle.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {
                                    "type": "string",
                                    "enum": ["receptor", "ligand", "crystal-ligand", "metal"],
                                    "default": "receptor"
                                },
                                "chain": { "type": "string", "description": "Chain ID (e.g. 'A' or 'B')." },
                                "res_seq": { "type": "integer", "description": "Residue sequence number (e.g. 318)." },
                                "res_name": { "type": "string", "description": "Optional residue name (e.g. 'MET', 'STI', 'ZN')." },
                                "atom_name": { "type": "string", "description": "PDB/ligand atom name (e.g. 'N', 'CA', 'N3')." },
                                "residue": { "type": "string", "description": "Optional shorthand residue key like 'MET A:318' or 'A:318'." },
                                "atom_index": { "type": "integer", "description": "Optional 0-based atom index." },
                                "coords_override": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                            },
                            "required": ["atom_name"]
                        }
                    },
                    "run_id": { "type": "integer" },
                    "pose_id": { "type": "integer" }
                },
                "required": ["action", "complex_id"]
            }
        }),
        json!({
            "name": "kite_superpose",
            "description": "Align mobile complex onto reference complex using BLOSUM62 Needleman-Wunsch + Horn/Kabsch rigid-body superposition.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "reference_id": { "type": "string" },
                    "mobile_id": { "type": "string" },
                    "reference_chain": { "type": "string" },
                    "mobile_chain": { "type": "string" },
                    "mode": { "type": "string", "enum": ["ca_sequence", "backbone", "pocket_5a"], "default": "ca_sequence" },
                    "iterative_prune": { "type": "boolean", "default": true },
                    "prune_cutoff_angstrom": { "type": "number", "default": 2.0 },
                    "apply_to_view": { "type": "boolean", "default": false }
                },
                "required": ["reference_id", "mobile_id"]
            }
        }),
        json!({
            "name": "kite_surface",
            "description": "Compute watertight 3D EDT molecular surface (SES, SAS, or vdW) plus 92-point Shrake-Rupley SASA and buried SASA in A^2. Set apply_to_view=true to display the surface in the live 3D viewport.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "scope": { "type": "string", "enum": ["receptor", "ligand"], "default": "receptor" },
                    "mode": { "type": "string", "enum": ["ses", "sas", "vdw"], "default": "ses" },
                    "resolution": { "type": "number", "default": 0.35 },
                    "probe_radius": { "type": "number", "default": 1.4 },
                    "smooth_passes": { "type": "integer", "minimum": 0, "maximum": 10, "default": 6 },
                    "carve_mode": { "type": "string", "enum": ["none", "preset"], "default": "none" },
                    "run_id": { "type": "integer" },
                    "pose_id": { "type": "integer" },
                    "apply_to_view": { "type": "boolean", "default": false }
                },
                "required": ["complex_id"]
            }
        }),
        json!({
            "name": "kite_md",
            "description": "Open, analyze, seek, snapshot, or close a streaming .xtc/.dcd/multi-MODEL .pdb trajectory via Rust kite-md.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["open", "analyze", "seek", "snapshot", "close"] },
                    "session_id": { "type": "string" },
                    "topology_path": { "type": "string" },
                    "trajectory_path": { "type": "string" },
                    "strip_solvent": { "type": "boolean", "default": true },
                    "ligand_res": { "type": "string" },
                    "align_mode": { "type": "string", "enum": ["ca", "backbone", "none"], "default": "backbone" },
                    "reference_frame": { "type": "integer", "minimum": 0, "default": 0 },
                    "stride": { "type": "integer", "minimum": 1, "default": 1 },
                    "start_frame": { "type": "integer", "minimum": 0, "default": 0 },
                    "end_frame": { "type": "integer", "minimum": 0 },
                    "compute_sasa": { "type": "boolean", "default": true },
                    "sasa_max_samples": { "type": "integer", "minimum": 5, "maximum": 500, "default": 40 },
                    "hbond_cutoff_angstrom": { "type": "number", "default": 3.5 },
                    "metal_cutoff_angstrom": { "type": "number", "default": 2.8 },
                    "frame_index": { "type": "integer", "minimum": 0 },
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 60, "default": 15 }
                },
                "required": ["action"]
            }
        }),
        json!({
            "name": "kite_view",
            "description": "Apply one idempotent scene patch (tab, complex_id, run_id, pose_id, view_shortcut, analyze_ligand_target, crystal_overlay_visible, focus_ligand, focus_residue, selected_residues, residue_overrides, representations, residue_label_config, studio_preset, md_frame, view_optics, auto_pocket_slab, side_view) to the live workbench window.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "window_id": { "type": "string" },
                    "expected_revision": { "type": "integer" },
                    "tab": { "type": "string", "enum": ["docking", "analyze", "studio", "md", "affinity"] },
                    "complex_id": { "type": "string" },
                    "run_id": { "type": "integer" },
                    "pose_id": { "type": "integer" },
                    "view_shortcut": { "type": "string", "enum": ["pocket-focus", "full-complex", "surface-pocket"] },
                    "analyze_ligand_target": { "type": "string", "enum": ["pose", "crystal"] },
                    "crystal_overlay_visible": { "type": "boolean" },
                    "focus_ligand": { "type": "boolean" },
                    "focus_residue": {
                        "type": "object",
                        "properties": {
                            "chain": { "type": "string" },
                            "res_seq": { "type": "integer" }
                        },
                        "required": ["chain", "res_seq"]
                    },
                    "selected_residues": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "residue_overrides": {
                        "type": "object",
                        "properties": {
                            "hidden": { "type": "array", "items": { "type": "string" } },
                            "sticks": { "type": "array", "items": { "type": "string" } },
                            "hidden_sticks": { "type": "array", "items": { "type": "string" } },
                            "colors": { "type": "object", "additionalProperties": { "type": "string" } }
                        }
                    },
                    "representations": {
                        "type": "object",
                        "properties": {
                            "cartoon": { "type": "boolean" },
                            "surface": { "type": "boolean" },
                            "pocketSticks": { "type": "boolean" },
                            "ligand": { "type": "boolean" },
                            "hbonds": { "type": "boolean" },
                            "metals": { "type": "boolean" },
                            "ligandStyle": { "type": "string", "enum": ["sticks", "ball-and-stick", "spacefill", "surface", "wire"] },
                            "crystalOverlay": { "type": "boolean" }
                        }
                    },
                    "residue_label_config": {
                        "type": "object",
                        "properties": {
                            "scope": { "type": "string", "enum": ["off", "interacting", "pocket", "all"] },
                            "style": { "type": "string" },
                            "fontSize": { "type": "number" },
                            "color": { "type": "string" },
                            "showInStudio": { "type": "boolean" }
                        }
                    },
                    "studio_preset": { "type": "string" },
                    "md_frame": { "type": "integer" },
                    "auto_pocket_slab": { "type": "boolean" },
                    "side_view": { "type": "boolean" },
                    "sync_camera_from_molstar": { "type": "boolean" },
                    "view_optics": view_optics_schema()
                }
            }
        }),
        json!({
            "name": "kite_render",
            "description": "Render an accepted scene via WebGPU+OIDN Studio, Blender Cycles/EEVEE, or Workbench capture in the connected live window and write PNG safely to artifact_dir.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "complex_id": { "type": "string" },
                    "backend": { "type": "string", "enum": ["studio_webgpu", "workbench_capture", "blender_cycles", "blender_eevee"], "default": "studio_webgpu" },
                    "preset": { "type": "string" },
                    "width": { "type": "integer", "minimum": 256, "maximum": 3840, "default": 1440 },
                    "height": { "type": "integer", "minimum": 256, "maximum": 2160, "default": 1080 },
                    "samples": { "type": "integer", "minimum": 1, "maximum": 512, "default": 96 },
                    "name": { "type": "string" },
                    "wait_secs": { "type": "integer", "minimum": 0, "maximum": 25, "default": 20 }
                }
            }
        }),
        json!({
            "name": "kite_export",
            "description": "Export managed artifacts (diagram_2d_json, diagram_2d_svg [live], poses_sdf, poses_pdbqt, batch_csv, affinity_csv, batch_xlsx, matrix_csv, matrix_xlsx, box_json, config_txt, md_timeseries_csv, md_rmsf_csv, md_contacts_csv, recipe_jsonl) safely into artifact_dir with SHA-256.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "diagram_2d_json",
                            "diagram_2d_svg",
                            "poses_sdf",
                            "poses_pdbqt",
                            "batch_csv",
                            "affinity_csv",
                            "batch_xlsx",
                            "matrix_csv",
                            "matrix_xlsx",
                            "box_json",
                            "config_txt",
                            "md_timeseries_csv",
                            "md_rmsf_csv",
                            "md_contacts_csv",
                            "recipe_jsonl"
                        ]
                    },
                    "name": { "type": "string" },
                    "complex_id": { "type": "string" },
                    "run_id": { "type": "integer" },
                    "pose_id": { "type": "integer" },
                    "batch_id": { "type": "string" },
                    "matrix_id": { "type": "string" },
                    "session_id": { "type": "string" },
                    "theme": { "type": "string" }
                },
                "required": ["kind"]
            }
        }),
        json!({
            "name": "kite_project_save",
            "description": "Save a content-addressed SHA-256 `.kiteproj` reproducibility bundle (uploaded structures, ligands, boxes, RunManifests, batch reports, MD topology/trajectories, provenance) into artifact_dir.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "notes": { "type": "string" },
                    "md_policy": { "type": "string", "enum": ["auto_threshold", "always_embed", "external_ref_only"], "default": "auto_threshold" },
                    "name": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "kite_project_inspect",
            "description": "Cryptographically verify a `.kiteproj` bundle (manifest SHA-256, blob SHA-256s, host fixture/binary drift, external trajectory availability) without mutating active session state.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content_base64": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "kite_project_load",
            "description": "Verify SHA-256 digests and atomically restore a `.kiteproj` bundle into KITE Studio (syncing a connected live UI window when present).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content_base64": { "type": "string" }
                }
            }
        }),
    ])
}
