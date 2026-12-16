// SPDX-License-Identifier: Apache-2.0
//! Deterministic multi-protein campaign resolution, preflight validation, and SHA-256 provenance.

use std::collections::{BTreeMap, HashMap, HashSet};

use kite_proto::{
    CampaignDiagnostic, CampaignDiagnosticSeverity, CampaignSpec, GridBox, LigandLibraryItem,
    MultiProteinBatchSpec, MultiProteinTargetSpec, PrepConfig, ResolvedMatrixPlan,
    ResolvedTargetPlan, TargetSelector,
};

use crate::sha256::sha256_hex;
use crate::{validate_complex_id, CoreError, StudioCore};

const OVERSIZED_BOX_VOLUME_A3: f32 = 27_000.0;

fn box_volume_a3(gb: &GridBox) -> f32 {
    (gb.size[0].max(0.0)) * (gb.size[1].max(0.0)) * (gb.size[2].max(0.0))
}

fn validate_box_bounds(complex_id: &str, gb: &GridBox) -> Result<(), String> {
    let finite_all = gb.center.iter().all(|v| v.is_finite())
        && gb.size.iter().all(|v| v.is_finite())
        && gb.padding_angstrom.is_finite();
    if !finite_all || gb.size.iter().any(|&s| s <= 0.5 || s > 200.0) {
        return Err(format!(
            "Invalid GridBox for target '{complex_id}': size axes must be within (0.5, 200.0] Å."
        ));
    }
    Ok(())
}

/// Computes a deterministic SHA-256 hex digest over the campaign specification or resolved targets.
pub fn compute_campaign_sha256(
    spec: &MultiProteinBatchSpec,
    targets: &[ResolvedTargetPlan],
) -> String {
    #[derive(serde::Serialize)]
    struct CanonicalDigestPayload<'a> {
        campaign: Option<&'a CampaignSpec>,
        targets: &'a [ResolvedTargetPlan],
        pipeline: kite_proto::ApexPipeline,
        profile: kite_proto::KiteProfile,
        seed: u64,
        exhaustiveness: u32,
        num_modes: u32,
    }
    let payload = CanonicalDigestPayload {
        campaign: spec.campaign.as_ref(),
        targets,
        pipeline: spec.pipeline,
        profile: spec.profile,
        seed: spec.seed,
        exhaustiveness: spec.exhaustiveness,
        num_modes: spec.num_modes,
    };
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    sha256_hex(&bytes)
}

/// Deterministically resolves a [`MultiProteinBatchSpec`] (with or without [`CampaignSpec`])
/// into a [`ResolvedMatrixPlan`] used identically for live UI dry-run previews and job execution.
pub fn resolve_campaign_impl(
    core: &StudioCore,
    spec: &MultiProteinBatchSpec,
) -> Result<ResolvedMatrixPlan, CoreError> {
    let all_ligands: Vec<LigandLibraryItem> = core.list_ligands();
    let valid_ligand_ids: HashSet<String> =
        all_ligands.iter().map(|l| l.ligand_id.clone()).collect();
    let ligand_order_index: HashMap<String, usize> = all_ligands
        .iter()
        .enumerate()
        .map(|(i, l)| (l.ligand_id.clone(), i))
        .collect();

    let enforce_explicit_apo = spec
        .campaign
        .as_ref()
        .map(|c| c.enforce_explicit_apo_box)
        .unwrap_or(false);

    let mut errors: Vec<CampaignDiagnostic> = Vec::new();
    let mut warnings: Vec<CampaignDiagnostic> = Vec::new();

    if spec.targets.is_empty() {
        errors.push(CampaignDiagnostic {
            code: "INVALID_DOCKING_CONFIG".to_string(),
            severity: CampaignDiagnosticSeverity::Error,
            complex_id: None,
            set_id: None,
            message: "Select at least one target protein to build a screening plan.".to_string(),
        });
    }

    // Deduplicate targets in input order.
    let mut dedup_targets: Vec<&MultiProteinTargetSpec> = Vec::with_capacity(spec.targets.len());
    let mut seen_targets: HashSet<String> = HashSet::new();
    for t in &spec.targets {
        let norm = t.complex_id.trim().to_ascii_uppercase();
        if norm.is_empty() || !seen_targets.insert(norm) {
            continue;
        }
        dedup_targets.push(t);
    }

    // Build campaign assignment lookup per target complex_id (uppercase -> ordered Vec<ligand_id>).
    let mut campaign_assigned: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut duplicate_assignments_removed = 0usize;
    let mut unused_set_ids: Vec<String> = Vec::new();

    if let Some(camp) = &spec.campaign {
        let mut set_map: HashMap<&str, &kite_proto::LigandSet> = HashMap::new();
        for ls in &camp.ligand_sets {
            let sid = ls.set_id.trim();
            if !sid.is_empty() {
                set_map.insert(sid, ls);
            }
        }
        let mut group_map: HashMap<&str, &kite_proto::ProteinGroup> = HashMap::new();
        for grp in &camp.protein_groups {
            let gid = grp.group_id.trim();
            if !gid.is_empty() {
                group_map.insert(gid, grp);
            }
        }

        let target_id_set: HashSet<String> = dedup_targets
            .iter()
            .map(|t| t.complex_id.trim().to_ascii_uppercase())
            .collect();

        let mut used_sets: HashSet<String> = HashSet::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        for assign in &camp.assignments {
            let sid = assign.set_id.trim();
            let Some(lset) = set_map.get(sid).copied() else {
                errors.push(CampaignDiagnostic {
                    code: "CAMPAIGN_UNRESOLVED_SET".to_string(),
                    severity: CampaignDiagnosticSeverity::Error,
                    complex_id: None,
                    set_id: Some(sid.to_string()),
                    message: format!("Assignment references unknown ligand set '{sid}'."),
                });
                continue;
            };

            let target_norms: Vec<String> = match &assign.targets {
                TargetSelector::AllTargets => dedup_targets
                    .iter()
                    .map(|t| t.complex_id.trim().to_ascii_uppercase())
                    .collect(),
                TargetSelector::ProteinGroup { group_id } => {
                    let gid = group_id.trim();
                    if let Some(grp) = group_map.get(gid) {
                        grp.complex_ids
                            .iter()
                            .map(|c| c.trim().to_ascii_uppercase())
                            .filter(|c| target_id_set.contains(c))
                            .collect()
                    } else {
                        errors.push(CampaignDiagnostic {
                            code: "CAMPAIGN_UNRESOLVED_SET".to_string(),
                            severity: CampaignDiagnosticSeverity::Error,
                            complex_id: None,
                            set_id: Some(sid.to_string()),
                            message: format!(
                                "Assignment for set '{}' references unknown protein group '{gid}'.",
                                lset.name
                            ),
                        });
                        Vec::new()
                    }
                }
                TargetSelector::ComplexIds { complex_ids } => complex_ids
                    .iter()
                    .map(|c| c.trim().to_ascii_uppercase())
                    .filter(|c| target_id_set.contains(c))
                    .collect(),
            };

            if !target_norms.is_empty() {
                used_sets.insert(sid.to_string());
            }

            for t_norm in target_norms {
                let entry = campaign_assigned.entry(t_norm.clone()).or_default();
                for raw_lid in &lset.ligand_ids {
                    let lid = raw_lid.trim();
                    if lid.is_empty() {
                        continue;
                    }
                    if !valid_ligand_ids.contains(lid) {
                        errors.push(CampaignDiagnostic {
                            code: "LIGAND_NOT_FOUND".to_string(),
                            severity: CampaignDiagnosticSeverity::Error,
                            complex_id: Some(t_norm.clone()),
                            set_id: Some(sid.to_string()),
                            message: format!(
                                "Ligand '{lid}' in set '{}' is no longer in the session library.",
                                lset.name
                            ),
                        });
                        continue;
                    }
                    if seen_pairs.insert((t_norm.clone(), lid.to_string())) {
                        entry.push(lid.to_string());
                    } else {
                        duplicate_assignments_removed += 1;
                    }
                }
            }
        }

        // Report unused library sets as non-blocking informational warnings.
        for ls in &camp.ligand_sets {
            let sid = ls.set_id.trim();
            if !sid.is_empty() && !used_sets.contains(sid) {
                unused_set_ids.push(sid.to_string());
                warnings.push(CampaignDiagnostic {
                    code: "CAMPAIGN_UNUSED_SET".to_string(),
                    severity: CampaignDiagnosticSeverity::Warning,
                    complex_id: None,
                    set_id: Some(sid.to_string()),
                    message: format!(
                        "Ligand set '{}' ({} ligands) is not assigned to any target in this run.",
                        ls.name,
                        ls.ligand_ids.len()
                    ),
                });
            }
        }
    }

    // Shared fallback ligand list (used when campaign is None or when campaign has no assignments at all).
    let has_campaign_assignments = spec
        .campaign
        .as_ref()
        .is_some_and(|c| !c.assignments.is_empty() || !c.ligand_sets.is_empty());

    let shared_fallback_ligands: Vec<String> = if !spec.ligand_ids.is_empty() {
        let mut out = Vec::with_capacity(spec.ligand_ids.len());
        let mut seen = HashSet::new();
        for raw in &spec.ligand_ids {
            let lid = raw.trim();
            if lid.is_empty() || !seen.insert(lid.to_string()) {
                continue;
            }
            if !valid_ligand_ids.contains(lid) {
                errors.push(CampaignDiagnostic {
                    code: "LIGAND_NOT_FOUND".to_string(),
                    severity: CampaignDiagnosticSeverity::Error,
                    complex_id: None,
                    set_id: None,
                    message: format!("Shared ligand '{lid}' was not found in the session library."),
                });
            } else {
                out.push(lid.to_string());
            }
        }
        out
    } else if !has_campaign_assignments {
        all_ligands.iter().map(|l| l.ligand_id.clone()).collect()
    } else {
        Vec::new()
    };

    let complexes_meta = core.list_complexes();
    let global_prep_json = serde_json::to_string(&spec.prep).unwrap_or_default();

    let mut resolved_targets: Vec<ResolvedTargetPlan> = Vec::with_capacity(dedup_targets.len());
    let mut union_lig_set: HashSet<String> = HashSet::new();

    for target in dedup_targets {
        let cid = target.complex_id.trim();
        if let Err(err) = validate_complex_id(cid) {
            errors.push(CampaignDiagnostic {
                code: "INVALID_COMPLEX_ID".to_string(),
                severity: CampaignDiagnosticSeverity::Error,
                complex_id: Some(cid.to_string()),
                set_id: None,
                message: err.to_string(),
            });
            continue;
        }
        let bundle = match core.load_receptor_bundle(cid) {
            Ok(b) => b,
            Err(err) => {
                errors.push(CampaignDiagnostic {
                    code: "COMPLEX_NOT_FOUND".to_string(),
                    severity: CampaignDiagnosticSeverity::Error,
                    complex_id: Some(cid.to_string()),
                    set_id: None,
                    message: err.to_string(),
                });
                continue;
            }
        };

        let canonical_id = bundle.complex.summary.id.clone();
        let norm_id = canonical_id.to_ascii_uppercase();
        let title = complexes_meta
            .iter()
            .find(|c| c.id.eq_ignore_ascii_case(&canonical_id))
            .map(|c| c.title.clone())
            .unwrap_or_else(|| canonical_id.clone());

        let has_crystal_ligand = !bundle.complex.ligand_atoms.is_empty();
        let padding = target
            .padding_angstrom
            .filter(|p| p.is_finite() && *p >= 0.0 && *p <= 30.0)
            .unwrap_or(4.0);
        let mode_raw = target
            .box_mode
            .as_deref()
            .unwrap_or("auto")
            .trim()
            .to_ascii_lowercase();

        let mut review_reasons: Vec<String> = Vec::new();
        let (grid_box, box_mode, box_source) = if let Some(gb) = target.grid_box.clone() {
            if let Err(msg) = validate_box_bounds(&canonical_id, &gb) {
                errors.push(CampaignDiagnostic {
                    code: "INVALID_GRID_BOX".to_string(),
                    severity: CampaignDiagnosticSeverity::Error,
                    complex_id: Some(canonical_id.clone()),
                    set_id: None,
                    message: msg.clone(),
                });
                review_reasons.push(msg);
            }
            (gb, "custom".to_string(), "custom".to_string())
        } else if mode_raw == "blind" {
            let gb = core
                .whole_receptor_grid_box(&canonical_id, padding)
                .unwrap_or_default();
            if spec.exhaustiveness < 16 {
                let msg = format!(
                    "Blind docking on '{canonical_id}' with exhaustiveness {} (< 16 recommended).",
                    spec.exhaustiveness
                );
                review_reasons.push("Blind box: consider exhaustiveness >= 16".to_string());
                warnings.push(CampaignDiagnostic {
                    code: "CAMPAIGN_BLIND_LOW_EXHAUSTIVENESS".to_string(),
                    severity: CampaignDiagnosticSeverity::Warning,
                    complex_id: Some(canonical_id.clone()),
                    set_id: None,
                    message: msg,
                });
            }
            (gb, "blind".to_string(), "blind".to_string())
        } else if !has_crystal_ligand {
            let gb = core
                .whole_receptor_grid_box(&canonical_id, padding)
                .unwrap_or_default();
            if enforce_explicit_apo {
                let msg = format!(
                    "Apo protein '{canonical_id}' has no bound crystal ligand. Draw a Custom 3D Box or explicitly switch its Pocket mode to Blind."
                );
                review_reasons
                    .push("Apo protein: confirm Custom 3D Box or Blind mode".to_string());
                errors.push(CampaignDiagnostic {
                    code: "CAMPAIGN_APO_BLIND_UNCONFIRMED".to_string(),
                    severity: CampaignDiagnosticSeverity::Error,
                    complex_id: Some(canonical_id.clone()),
                    set_id: None,
                    message: msg,
                });
                (gb, "auto".to_string(), "apo_unconfirmed".to_string())
            } else {
                let msg = format!(
                    "Apo protein '{canonical_id}' fell back to whole-receptor Blind box."
                );
                review_reasons.push("Apo fallback to blind box".to_string());
                warnings.push(CampaignDiagnostic {
                    code: "CAMPAIGN_APO_BLIND_FALLBACK".to_string(),
                    severity: CampaignDiagnosticSeverity::Warning,
                    complex_id: Some(canonical_id.clone()),
                    set_id: None,
                    message: msg,
                });
                (gb, "auto".to_string(), "blind_fallback".to_string())
            }
        } else {
            match core.auto_grid_box(&canonical_id, padding) {
                Ok(gb) => (gb, "auto".to_string(), "auto_ligand".to_string()),
                Err(_) => {
                    let gb = core
                        .whole_receptor_grid_box(&canonical_id, padding)
                        .unwrap_or_default();
                    (gb, "auto".to_string(), "blind_fallback".to_string())
                }
            }
        };

        let vol = box_volume_a3(&grid_box);
        if vol > OVERSIZED_BOX_VOLUME_A3 && box_source != "apo_unconfirmed" {
            let msg = format!(
                "Large search box on '{canonical_id}' ({:.0} Å³ > 27,000 Å³).",
                vol
            );
            review_reasons.push(format!("Large box ({:.0} Å³)", vol));
            warnings.push(CampaignDiagnostic {
                code: "CAMPAIGN_LARGE_BOX".to_string(),
                severity: CampaignDiagnosticSeverity::Warning,
                complex_id: Some(canonical_id.clone()),
                set_id: None,
                message: msg,
            });
        }

        // Prep heterogeneity notice
        let prep_differs_from_global = target
            .prep
            .as_ref()
            .is_some_and(|p: &PrepConfig| serde_json::to_string(p).unwrap_or_default() != global_prep_json);
        if prep_differs_from_global {
            let msg = format!(
                "Target '{canonical_id}' overrides global receptor prep settings."
            );
            review_reasons.push("Custom prep override".to_string());
            warnings.push(CampaignDiagnostic {
                code: "CAMPAIGN_PREP_OVERRIDE".to_string(),
                severity: CampaignDiagnosticSeverity::Warning,
                complex_id: Some(canonical_id.clone()),
                set_id: None,
                message: msg,
            });
        }

        // Resolve exact ligand list for this target:
        // 1) Explicit per-target `target.ligand_ids` (if non-empty)
        // 2) Campaign assignment expansion (when campaign has assignments/sets)
        // 3) Shared fallback `spec.ligand_ids` (or all library ligands when campaign is None)
        let mut target_ligands: Vec<String> = Vec::new();
        let mut seen_target_ligs: HashSet<String> = HashSet::new();

        if let Some(explicit) = &target.ligand_ids {
            if !explicit.is_empty() {
                for raw in explicit {
                    let lid = raw.trim();
                    if lid.is_empty() {
                        continue;
                    }
                    if !valid_ligand_ids.contains(lid) {
                        errors.push(CampaignDiagnostic {
                            code: "LIGAND_NOT_FOUND".to_string(),
                            severity: CampaignDiagnosticSeverity::Error,
                            complex_id: Some(canonical_id.clone()),
                            set_id: None,
                            message: format!(
                                "Assigned ligand '{lid}' for target '{canonical_id}' not found."
                            ),
                        });
                    } else if seen_target_ligs.insert(lid.to_string()) {
                        target_ligands.push(lid.to_string());
                    } else {
                        duplicate_assignments_removed += 1;
                    }
                }
            }
        }

        if target_ligands.is_empty() {
            if has_campaign_assignments {
                if let Some(from_camp) = campaign_assigned.get(&norm_id) {
                    for lid in from_camp {
                        if seen_target_ligs.insert(lid.clone()) {
                            target_ligands.push(lid.clone());
                        }
                    }
                }
            } else {
                for lid in &shared_fallback_ligands {
                    if seen_target_ligs.insert(lid.clone()) {
                        target_ligands.push(lid.clone());
                    }
                }
            }
        }

        if target_ligands.is_empty() {
            let msg = format!(
                "Target protein '{canonical_id}' has 0 assigned ligands. Assign a ligand set or uncheck this protein."
            );
            review_reasons.push("0 assigned ligands".to_string());
            errors.push(CampaignDiagnostic {
                code: "CAMPAIGN_EMPTY_TARGET".to_string(),
                severity: CampaignDiagnosticSeverity::Error,
                complex_id: Some(canonical_id.clone()),
                set_id: None,
                message: msg,
            });
        }

        for lid in &target_ligands {
            union_lig_set.insert(lid.clone());
        }

        let needs_review = !review_reasons.is_empty();
        resolved_targets.push(ResolvedTargetPlan {
            complex_id: canonical_id,
            title,
            has_crystal_ligand,
            box_mode,
            box_source,
            grid_box,
            box_volume_a3: vol,
            ligand_ids: target_ligands,
            prep_differs_from_global,
            needs_review,
            review_reasons,
        });
    }

    if duplicate_assignments_removed > 0 {
        warnings.push(CampaignDiagnostic {
            code: "CAMPAIGN_DUPLICATE_PAIR_DEDUPED".to_string(),
            severity: CampaignDiagnosticSeverity::Info,
            complex_id: None,
            set_id: None,
            message: format!(
                "{duplicate_assignments_removed} duplicate (protein, ligand) assignment(s) merged cleanly."
            ),
        });
    }

    let mut unique_ligand_ids: Vec<String> = union_lig_set.into_iter().collect();
    unique_ligand_ids.sort_by_key(|lid| {
        ligand_order_index
            .get(lid)
            .copied()
            .unwrap_or(usize::MAX)
    });

    let total_targets = resolved_targets.len();
    let total_unique_ligands = unique_ligand_ids.len();
    let total_pairs: usize = resolved_targets.iter().map(|t| t.ligand_ids.len()).sum();
    let review_target_count = resolved_targets.iter().filter(|t| t.needs_review).count();
    let campaign_id = spec
        .campaign
        .as_ref()
        .map(|c| c.campaign_id.clone())
        .unwrap_or_default();
    let campaign_sha256 = compute_campaign_sha256(spec, &resolved_targets);
    let ready = errors.is_empty() && total_targets > 0 && total_pairs > 0;

    Ok(ResolvedMatrixPlan {
        campaign_id,
        campaign_sha256,
        targets: resolved_targets,
        unique_ligand_ids,
        total_targets,
        total_unique_ligands,
        total_pairs,
        duplicate_assignments_removed,
        unused_set_ids,
        review_target_count,
        errors,
        warnings,
        ready,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use kite_proto::{
        CampaignAssignment, CampaignSpec, GridBox, LigandFormat, LigandSet, LigandSetOrigin,
        MultiProteinBatchSpec, MultiProteinTargetSpec, ProteinGroup, TargetSelector,
        UploadLigandsRequest, UploadReceptorRequest,
    };

    use super::*;

    fn test_core() -> StudioCore {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures");
        StudioCore::new(fixtures)
    }

    const TWO_LIGS_SDF: &str = "\
LigAlpha
  KITE

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
LigBeta
  KITE

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4500    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
";

    const APO_PDB: &str = "\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00 20.00           C
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00 20.00           C
ATOM      4  O   ALA A   1      11.251  12.390  10.000  1.00 20.00           O
END
";

    #[test]
    fn resolve_campaign_expands_groups_deduplicates_pairs_and_enforces_apo_and_empty_gates() {
        let core = test_core();
        let uploaded_ligs = core
            .register_ligands(UploadLigandsRequest {
                filename: "panel.sdf".to_string(),
                content: TWO_LIGS_SDF.to_string(),
                format: Some(LigandFormat::Sdf),
            })
            .expect("upload 2 ligands");
        let l1 = uploaded_ligs.added[0].ligand_id.clone();
        let l2 = uploaded_ligs.added[1].ligand_id.clone();

        let apo = core
            .register_receptor(UploadReceptorRequest {
                id: Some("APO_TEST".to_string()),
                filename: "apo.pdb".to_string(),
                content: APO_PDB.to_string(),
                format: None,
            })
            .expect("upload apo");
        assert_eq!(apo.summary.id, "APO_TEST");

        // 1) Group expansion + duplicate pair merge + unused set warning (non-blocking)
        let campaign = CampaignSpec {
            campaign_id: "camp_test_1".to_string(),
            name: "Two Holo Targets".to_string(),
            protein_groups: vec![ProteinGroup {
                group_id: "grp_holo".to_string(),
                name: "Holo Panel".to_string(),
                complex_ids: vec!["2HYY".to_string(), "3HTB".to_string()],
                color_hex: None,
            }],
            ligand_sets: vec![
                LigandSet {
                    set_id: "set_main".to_string(),
                    name: "Main Set".to_string(),
                    origin: LigandSetOrigin::File {
                        source_file: "panel.sdf".to_string(),
                    },
                    ligand_ids: vec![l1.clone(), l2.clone()],
                },
                LigandSet {
                    set_id: "set_overlap".to_string(),
                    name: "Overlap".to_string(),
                    origin: LigandSetOrigin::Manual,
                    ligand_ids: vec![l1.clone()],
                },
                LigandSet {
                    set_id: "set_unused".to_string(),
                    name: "Unused Set".to_string(),
                    origin: LigandSetOrigin::Manual,
                    ligand_ids: vec![l2.clone()],
                },
            ],
            assignments: vec![
                CampaignAssignment {
                    set_id: "set_main".to_string(),
                    targets: TargetSelector::ProteinGroup {
                        group_id: "grp_holo".to_string(),
                    },
                },
                // Overlaps (2HYY, l1) -> must be deduplicated cleanly!
                CampaignAssignment {
                    set_id: "set_overlap".to_string(),
                    targets: TargetSelector::ComplexIds {
                        complex_ids: vec!["2HYY".to_string()],
                    },
                },
            ],
            enforce_explicit_apo_box: true,
            ..Default::default()
        };

        let spec = MultiProteinBatchSpec {
            targets: vec![
                MultiProteinTargetSpec {
                    complex_id: "2HYY".to_string(),
                    box_mode: Some("auto".to_string()),
                    ..Default::default()
                },
                MultiProteinTargetSpec {
                    complex_id: "3HTB".to_string(),
                    box_mode: Some("auto".to_string()),
                    ..Default::default()
                },
            ],
            campaign: Some(campaign.clone()),
            ..Default::default()
        };

        let plan = core.resolve_campaign(&spec).expect("resolve valid campaign");
        assert!(plan.ready, "errors: {:?}", plan.errors);
        assert_eq!(plan.total_targets, 2);
        assert_eq!(plan.total_unique_ligands, 2);
        assert_eq!(plan.total_pairs, 4);
        assert_eq!(plan.duplicate_assignments_removed, 1);
        assert_eq!(plan.unused_set_ids, vec!["set_unused".to_string()]);
        assert_eq!(plan.campaign_sha256.len(), 64);

        // Deterministic hash parity
        let plan_again = core.resolve_campaign(&spec).expect("resolve again");
        assert_eq!(plan.campaign_sha256, plan_again.campaign_sha256);

        // 2) Apo protein on `auto` without custom box triggers hard CAMPAIGN_APO_BLIND_UNCONFIRMED error
        let apo_blocked_spec = MultiProteinBatchSpec {
            targets: vec![MultiProteinTargetSpec {
                complex_id: "APO_TEST".to_string(),
                box_mode: Some("auto".to_string()),
                ..Default::default()
            }],
            campaign: Some(CampaignSpec {
                ligand_sets: vec![LigandSet {
                    set_id: "set_main".to_string(),
                    name: "Main".to_string(),
                    ligand_ids: vec![l1.clone()],
                    ..Default::default()
                }],
                assignments: vec![CampaignAssignment {
                    set_id: "set_main".to_string(),
                    targets: TargetSelector::AllTargets,
                }],
                enforce_explicit_apo_box: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let apo_blocked = core.resolve_campaign(&apo_blocked_spec).expect("apo dry-run");
        assert!(!apo_blocked.ready);
        assert!(apo_blocked
            .errors
            .iter()
            .any(|e| e.code == "CAMPAIGN_APO_BLIND_UNCONFIRMED"));
        assert_eq!(apo_blocked.review_target_count, 1);

        // Explicit custom box on Apo protein passes cleanly!
        let mut apo_custom_spec = apo_blocked_spec.clone();
        apo_custom_spec.targets[0].box_mode = Some("custom".to_string());
        apo_custom_spec.targets[0].grid_box = Some(GridBox {
            center: [11.0, 10.5, 10.0],
            size: [18.0, 18.0, 18.0],
            padding_angstrom: 4.0,
        });
        let apo_ok = core.resolve_campaign(&apo_custom_spec).expect("apo custom ok");
        assert!(apo_ok.ready, "errors: {:?}", apo_ok.errors);

        // 3) Selected target with 0 assigned ligands triggers CAMPAIGN_EMPTY_TARGET
        let empty_target_spec = MultiProteinBatchSpec {
            targets: vec![
                MultiProteinTargetSpec {
                    complex_id: "2HYY".to_string(),
                    box_mode: Some("auto".to_string()),
                    ..Default::default()
                },
                MultiProteinTargetSpec {
                    complex_id: "3HTB".to_string(),
                    box_mode: Some("auto".to_string()),
                    ..Default::default()
                },
            ],
            campaign: Some(CampaignSpec {
                ligand_sets: vec![LigandSet {
                    set_id: "set_main".to_string(),
                    name: "Main".to_string(),
                    ligand_ids: vec![l1],
                    ..Default::default()
                }],
                assignments: vec![CampaignAssignment {
                    set_id: "set_main".to_string(),
                    targets: TargetSelector::ComplexIds {
                        complex_ids: vec!["2HYY".to_string()],
                    },
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let empty_plan = core.resolve_campaign(&empty_target_spec).expect("empty target dry-run");
        assert!(!empty_plan.ready);
        assert!(empty_plan
            .errors
            .iter()
            .any(|e| e.code == "CAMPAIGN_EMPTY_TARGET" && e.complex_id.as_deref() == Some("3HTB")));
    }
}
