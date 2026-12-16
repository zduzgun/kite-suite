//! Deterministic Comparative Pose & Residue Interaction Fingerprint (IFP) Explorer.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use kite_proto::{
    ComparedPoseSummary, DockingPoseRow, GridBox, InteractionKind, InteractionRow,
    PoseComparisonCandidateInput, PoseComparisonReport, PosePairComparison, PrepConfig,
    ResidueIfpRow,
};

use crate::apex::external::{resolve_single_dock_target, ResolvedDockTarget};
use crate::{
    analyze_interactions_on_parsed, compute_crystal_redocking_rmsd,
    compute_crystal_redocking_rmsd_with_cap, extract_centered_ligand_coords, CoreError,
    DockingJobResult, ParsedAtom, StudioCore,
};

const CUTOFF_SCHEMA: &str = "kite-ifp-v2";

type ResKey = (String, i32, String);
type IfpBitKey = (String, i32, String, InteractionKind);

#[derive(Clone)]
struct AssembledCandidate {
    label: String,
    roles: Vec<String>,
    pose_id: Option<u32>,
    is_crystal: bool,
    source_engine: String,
    cnn_rank: Option<u32>,
    cnn_score: Option<f32>,
    affinity_rank: Option<u32>,
    s_rank: Option<f32>,
    est_pk: Option<f32>,
    p_bind: Option<f32>,
    crystal_rmsd_angstrom: Option<f32>,
    coords_centered: Vec<f32>,
}

impl AssembledCandidate {
    fn from_pose(pose: &DockingPoseRow, label: String, role: String) -> Self {
        let aff = pose.boltz2_affinity.as_ref();
        Self {
            label,
            roles: vec![role],
            pose_id: Some(pose.pose_id),
            is_crystal: false,
            source_engine: pose.source_engine.clone(),
            cnn_rank: pose.cnn_rank,
            cnn_score: pose.cnn_score,
            affinity_rank: aff.map(|a| a.affinity_rank),
            s_rank: aff.map(|a| a.s_rank),
            est_pk: aff.map(|a| a.est_pk),
            p_bind: aff.map(|a| a.p_bind),
            crystal_rmsd_angstrom: pose.crystal_rmsd_angstrom,
            coords_centered: pose.coords_centered.clone(),
        }
    }
}

fn push_or_merge_candidate(out: &mut Vec<AssembledCandidate>, cand: AssembledCandidate) {
    let existing = out.iter_mut().find(|cur| {
        if cand.is_crystal && cur.is_crystal {
            return true;
        }
        if cand.pose_id.is_some() && cur.pose_id == cand.pose_id {
            return true;
        }
        if !cand.is_crystal
            && !cur.is_crystal
            && cur.coords_centered.len() == cand.coords_centered.len()
            && !cur.coords_centered.is_empty()
        {
            let max_delta = cur
                .coords_centered
                .iter()
                .zip(cand.coords_centered.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            return max_delta < 1e-4;
        }
        false
    });

    if let Some(cur) = existing {
        for role in cand.roles {
            if !role.is_empty() && !cur.roles.iter().any(|r| r == &role) {
                cur.roles.push(role);
            }
        }
        if cur.affinity_rank.is_none() {
            cur.affinity_rank = cand.affinity_rank;
            cur.s_rank = cand.s_rank;
            cur.est_pk = cand.est_pk;
            cur.p_bind = cand.p_bind;
        }
        if cur.cnn_rank.is_none() {
            cur.cnn_rank = cand.cnn_rank;
            cur.cnn_score = cand.cnn_score;
        }
    } else {
        out.push(cand);
    }
}

fn format_role_for_pose(pose: &DockingPoseRow, fallback_label: &str) -> String {
    if let Some(ref role) = pose.hybrid_role {
        let lower = role.to_ascii_lowercase();
        if lower.contains("physical") || lower.contains("anchor") {
            return "Physical Anchor".to_string();
        }
    }
    fallback_label.to_string()
}

fn auto_assemble_candidates(
    run_result: &DockingJobResult,
    crystal_coords: Option<&[f32]>,
) -> Result<Vec<AssembledCandidate>, CoreError> {
    if run_result.poses.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "run_id".to_string(),
            reason: format!(
                "docking run {} ({}) has zero poses to compare",
                run_result.run_id, run_result.complex_id
            ),
        });
    }

    let mut out = Vec::new();
    if let Some(c_coords) = crystal_coords {
        out.push(AssembledCandidate {
            label: "Crystal Reference".to_string(),
            roles: vec!["Crystal Reference".to_string()],
            pose_id: None,
            is_crystal: true,
            source_engine: "crystal".to_string(),
            cnn_rank: None,
            cnn_score: None,
            affinity_rank: None,
            s_rank: None,
            est_pk: None,
            p_bind: None,
            crystal_rmsd_angstrom: Some(0.0),
            coords_centered: c_coords.to_vec(),
        });
    }

    // 1. CNN Top-1 (or native top pose when no CNN rank exists)
    let cnn_top1 = run_result
        .poses
        .iter()
        .find(|p| p.cnn_rank == Some(1))
        .or_else(|| run_result.poses.first());
    if let Some(pose) = cnn_top1 {
        let has_cnn = pose.cnn_rank.is_some() || pose.cnn_score.is_some();
        let (label, role) = if has_cnn {
            (
                format!("CNN #{} (Pose #{})", pose.cnn_rank.unwrap_or(1), pose.pose_id),
                "CNN Top-1".to_string(),
            )
        } else {
            (
                format!("Docked #1 (Pose #{})", pose.pose_id),
                format_role_for_pose(pose, "Top-1"),
            )
        };
        push_or_merge_candidate(
            &mut out,
            AssembledCandidate::from_pose(pose, label, role),
        );
    }

    // 2. Physical Anchor (explicit hybrid role or lowest native/physical score)
    let physical_anchor = run_result
        .poses
        .iter()
        .find(|p| {
            p.hybrid_role
                .as_deref()
                .is_some_and(|r| r.to_ascii_lowercase().contains("physical") || r.to_ascii_lowercase().contains("anchor"))
        })
        .or_else(|| {
            run_result
                .poses
                .iter()
                .min_by(|a, b| {
                    let sa = a.native_score.unwrap_or(a.affinity_kcal);
                    let sb = b.native_score.unwrap_or(b.affinity_kcal);
                    sa.total_cmp(&sb).then_with(|| a.pose_id.cmp(&b.pose_id))
                })
        });
    if let Some(pose) = physical_anchor {
        push_or_merge_candidate(
            &mut out,
            AssembledCandidate::from_pose(
                pose,
                format!("Physical Anchor (Pose #{})", pose.pose_id),
                format_role_for_pose(pose, "Physical Anchor"),
            ),
        );
    }

    // 3. Boltz-2 #1
    if let Some(pose) = run_result
        .poses
        .iter()
        .find(|p| p.boltz2_affinity.as_ref().is_some_and(|a| a.affinity_rank == 1))
    {
        push_or_merge_candidate(
            &mut out,
            AssembledCandidate::from_pose(
                pose,
                format!("Boltz-2 #1 (Pose #{})", pose.pose_id),
                "Boltz-2 #1".to_string(),
            ),
        );
    }

    // 4. Apex+ kite2 diffusion candidate
    if let Some(pose) = run_result
        .poses
        .iter()
        .find(|p| p.source_engine.eq_ignore_ascii_case("kite2"))
    {
        push_or_merge_candidate(
            &mut out,
            AssembledCandidate::from_pose(
                pose,
                format!("Apex+ kite2 (Pose #{})", pose.pose_id),
                "Apex+ (kite2)".to_string(),
            ),
        );
    }

    // 5. Fallback Pose #2 if fewer than 2 distinct conformations were selected so far
    if out.len() < 2 {
        if let Some(pose) = run_result.poses.get(1) {
            push_or_merge_candidate(
                &mut out,
                AssembledCandidate::from_pose(
                    pose,
                    format!("Pose #{}", pose.pose_id),
                    format!("Rank #{}", pose.pose_id),
                ),
            );
        }
    }

    Ok(out)
}

fn resolve_explicit_candidates(
    inputs: &[PoseComparisonCandidateInput],
    run_result: Option<&DockingJobResult>,
    crystal_coords: Option<&[f32]>,
    expected_atoms: usize,
    complex_id: &str,
) -> Result<Vec<AssembledCandidate>, CoreError> {
    let expected_floats = expected_atoms * 3;
    let mut out = Vec::with_capacity(inputs.len());

    for (idx, item) in inputs.iter().enumerate() {
        let custom_label = item
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        let custom_role = item
            .role
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());

        if item.is_crystal {
            let coords = if let Some(ref ov) = item.centered_coords {
                if ov.len() != expected_floats || !ov.iter().all(|v| v.is_finite()) {
                    return Err(CoreError::InvalidLigandCoords {
                        id: complex_id.to_string(),
                        atoms: expected_atoms,
                        expected: expected_floats,
                        actual: ov.len(),
                    });
                }
                ov.clone()
            } else if let Some(c) = crystal_coords {
                c.to_vec()
            } else {
                return Err(CoreError::NoLigandAtoms(complex_id.to_string()));
            };
            push_or_merge_candidate(
                &mut out,
                AssembledCandidate {
                    label: custom_label.unwrap_or_else(|| "Crystal Reference".to_string()),
                    roles: vec![custom_role.unwrap_or_else(|| "Crystal Reference".to_string())],
                    pose_id: None,
                    is_crystal: true,
                    source_engine: "crystal".to_string(),
                    cnn_rank: None,
                    cnn_score: None,
                    affinity_rank: None,
                    s_rank: None,
                    est_pk: None,
                    p_bind: None,
                    crystal_rmsd_angstrom: Some(0.0),
                    coords_centered: coords,
                },
            );
            continue;
        }

        if let Some(pid) = item.pose_id {
            let run = run_result.ok_or_else(|| CoreError::InvalidDockingConfig {
                field: "run_id".to_string(),
                reason: format!("pose_id {pid} requested but no docking run was found"),
            })?;
            let pose = run
                .poses
                .iter()
                .find(|p| p.pose_id == pid)
                .ok_or_else(|| CoreError::InvalidDockingConfig {
                    field: "pose_id".to_string(),
                    reason: format!("pose_id {pid} not found in run {}", run.run_id),
                })?;
            if pose.coords_centered.len() != expected_floats {
                return Err(CoreError::InvalidLigandCoords {
                    id: complex_id.to_string(),
                    atoms: expected_atoms,
                    expected: expected_floats,
                    actual: pose.coords_centered.len(),
                });
            }
            push_or_merge_candidate(
                &mut out,
                AssembledCandidate::from_pose(
                    pose,
                    custom_label.unwrap_or_else(|| format!("Pose #{}", pose.pose_id)),
                    custom_role.unwrap_or_else(|| format!("Pose #{}", pose.pose_id)),
                ),
            );
            continue;
        }

        if let Some(ref coords) = item.centered_coords {
            if coords.len() != expected_floats || !coords.iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidLigandCoords {
                    id: complex_id.to_string(),
                    atoms: expected_atoms,
                    expected: expected_floats,
                    actual: coords.len(),
                });
            }
            let lbl = custom_label.unwrap_or_else(|| format!("Candidate #{}", idx + 1));
            let role = custom_role.unwrap_or_else(|| lbl.clone());
            push_or_merge_candidate(
                &mut out,
                AssembledCandidate {
                    label: lbl,
                    roles: vec![role],
                    pose_id: None,
                    is_crystal: false,
                    source_engine: "custom".to_string(),
                    cnn_rank: None,
                    cnn_score: None,
                    affinity_rank: None,
                    s_rank: None,
                    est_pk: None,
                    p_bind: None,
                    crystal_rmsd_angstrom: None,
                    coords_centered: coords.clone(),
                },
            );
            continue;
        }

        return Err(CoreError::InvalidDockingConfig {
            field: format!("candidates[{idx}]"),
            reason: "candidate must set is_crystal=true, pose_id, or centered_coords".to_string(),
        });
    }

    Ok(out)
}

fn build_ins_code_lookup(
    protein_atoms: &[ParsedAtom],
    metals: &[ParsedAtom],
) -> HashMap<(String, i32, String), Option<String>> {
    let mut map: HashMap<(String, i32, String), Option<String>> = HashMap::new();
    for atom in protein_atoms.iter().chain(metals.iter()) {
        let key = (
            atom.id.chain.clone(),
            atom.id.res_seq,
            atom.id.res_name.clone(),
        );
        let ins = if atom.id.ins_code == ' ' {
            String::new()
        } else {
            atom.id.ins_code.to_string()
        };
        map.entry(key)
            .and_modify(|existing| {
                if existing.as_deref() != Some(ins.as_str()) {
                    *existing = None;
                }
            })
            .or_insert(Some(ins));
    }
    map
}

#[allow(clippy::type_complexity)]
fn compute_candidate_contacts(
    rows: &[InteractionRow],
    ins_lookup: &HashMap<(String, i32, String), Option<String>>,
) -> (
    BTreeSet<IfpBitKey>,
    BTreeMap<ResKey, String>,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) {
    let mut bits = BTreeSet::new();
    let mut res_names = BTreeMap::new();
    let mut hbonds = 0usize;
    let mut hydrophobics = 0usize;
    let mut salt_bridges = 0usize;
    let mut metals = 0usize;
    let mut halogen_bonds = 0usize;
    let mut pi_stackings = 0usize;

    for r in rows {
        match r.kind {
            InteractionKind::HydrogenBond => hbonds += 1,
            InteractionKind::Hydrophobic => hydrophobics += 1,
            InteractionKind::SaltBridge => salt_bridges += 1,
            InteractionKind::MetalCoordination => metals += 1,
            InteractionKind::HalogenBond => halogen_bonds += 1,
            InteractionKind::PiStacking => pi_stackings += 1,
        }
        let ins_code = if !r.ins_code.is_empty() {
            r.ins_code.clone()
        } else {
            ins_lookup
                .get(&(r.chain.clone(), r.res_seq, r.res_name.clone()))
                .and_then(|opt| opt.clone())
                .unwrap_or_default()
        };
        bits.insert((r.chain.clone(), r.res_seq, ins_code.clone(), r.kind));
        res_names
            .entry((r.chain.clone(), r.res_seq, ins_code))
            .or_insert_with(|| r.res_name.clone());
    }

    (
        bits,
        res_names,
        hbonds,
        hydrophobics,
        salt_bridges,
        metals,
        halogen_bonds,
        pi_stackings,
    )
}

/// Deterministic Comparative Pose & Residue Interaction Fingerprint (IFP) Explorer (`cutoff_schema = "kite-ifp-v2"`).
pub(crate) fn compare_poses_impl(
    core: &StudioCore,
    req: kite_proto::PoseComparisonRequest,
) -> Result<PoseComparisonReport, CoreError> {
    let req_ligand_id = req
        .ligand_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let stored_run = if let Some(rid) = req.run_id {
        let r = core.get_docking_run(rid).ok_or_else(|| CoreError::InvalidDockingConfig {
            field: "run_id".to_string(),
            reason: format!("docking run {rid} not found in RunStore"),
        })?;
        if let Some(req_lid) = req_ligand_id {
            if r.result.ligand_id.as_deref() != Some(req_lid) {
                return Err(CoreError::InvalidDockingConfig {
                    field: "ligand_id".to_string(),
                    reason: format!(
                        "ligand_id '{}' does not match docking run {} ({:?})",
                        req_lid, rid, r.result.ligand_id
                    ),
                });
            }
        }
        Some(r)
    } else {
        core.list_docking_runs().into_iter().rev().find(|r| {
            r.result.complex_id.eq_ignore_ascii_case(req.complex_id.trim())
                && req_ligand_id.is_none_or(|lid| r.result.ligand_id.as_deref() == Some(lid))
        })
    };

    let effective_complex_id = stored_run
        .as_ref()
        .map(|r| r.result.complex_id.as_str())
        .unwrap_or_else(|| req.complex_id.trim());
    let effective_ligand_id = if let Some(ref sr) = stored_run {
        sr.result
            .ligand_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    } else {
        req_ligand_id
    };

    let ResolvedDockTarget {
        complex,
        metals,
        inputs,
        ..
    } = resolve_single_dock_target(
        core,
        effective_complex_id,
        effective_ligand_id,
        &PrepConfig::default(),
        &GridBox::default(),
    )?;

    let expected_atoms = complex.ligand_atoms.len();
    let expected_floats = expected_atoms * 3;
    let crystal_coords = (effective_ligand_id.is_none() && expected_atoms > 0)
        .then(|| extract_centered_ligand_coords(&complex.ligand_atoms));

    let assembled = if req.candidates.is_empty() {
        let run = stored_run.as_ref().ok_or_else(|| CoreError::InvalidDockingConfig {
            field: "run_id".to_string(),
            reason: format!(
                "no stored docking run found for {:?}; run docking first or provide explicit candidates",
                effective_complex_id
            ),
        })?;
        for pose in &run.result.poses {
            if pose.coords_centered.len() != expected_floats {
                return Err(CoreError::InvalidLigandCoords {
                    id: complex.summary.id.clone(),
                    atoms: expected_atoms,
                    expected: expected_floats,
                    actual: pose.coords_centered.len(),
                });
            }
        }
        auto_assemble_candidates(&run.result, crystal_coords.as_deref())?
    } else {
        resolve_explicit_candidates(
            &req.candidates,
            stored_run.as_ref().map(|r| &r.result),
            crystal_coords.as_deref(),
            expected_atoms,
            &complex.summary.id,
        )?
    };

    if assembled.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "candidates".to_string(),
            reason: "no valid candidate conformations resolved for comparison".to_string(),
        });
    }

    let ins_lookup = build_ins_code_lookup(&complex.protein_atoms, &metals);
    let mut candidate_ifps: Vec<BTreeSet<IfpBitKey>> = Vec::with_capacity(assembled.len());
    let mut all_residues: BTreeMap<ResKey, String> = BTreeMap::new();
    let mut summaries: Vec<ComparedPoseSummary> = Vec::with_capacity(assembled.len());

    for (idx, cand) in assembled.iter().enumerate() {
        let rows = analyze_interactions_on_parsed(&complex, &metals, Some(&cand.coords_centered));
        let (
            bits,
            res_names,
            hbond_count,
            hydrophobic_count,
            salt_bridge_count,
            metal_count,
            halogen_bond_count,
            pi_stacking_count,
        ) = compute_candidate_contacts(&rows, &ins_lookup);
        for (rk, rn) in res_names {
            all_residues.entry(rk).or_insert(rn);
        }
        candidate_ifps.push(bits);

        let crystal_rmsd_angstrom = if cand.is_crystal {
            Some(0.0)
        } else {
            cand.crystal_rmsd_angstrom.or_else(|| {
                crystal_coords.as_deref().map(|cc| {
                    let (sym, _) = compute_crystal_redocking_rmsd(
                        cc,
                        &cand.coords_centered,
                        &complex.ligand_atoms,
                        &inputs.ligand_bonds,
                    );
                    sym
                })
            })
        };

        summaries.push(ComparedPoseSummary {
            candidate_index: idx,
            label: cand.label.clone(),
            roles: cand.roles.clone(),
            pose_id: cand.pose_id,
            is_crystal: cand.is_crystal,
            source_engine: cand.source_engine.clone(),
            cnn_rank: cand.cnn_rank,
            cnn_score: cand.cnn_score,
            affinity_rank: cand.affinity_rank,
            s_rank: cand.s_rank,
            est_pk: cand.est_pk,
            p_bind: cand.p_bind,
            crystal_rmsd_angstrom,
            total_contacts: rows.len(),
            hbond_count,
            hydrophobic_count,
            salt_bridge_count,
            metal_count,
            halogen_bond_count,
            pi_stacking_count,
        });
    }

    let mut pairwise = Vec::new();
    for a in 0..assembled.len() {
        for b in (a + 1)..assembled.len() {
            let (sym_rmsd_angstrom, raw_rmsd_angstrom, symmetry_search_capped) =
                compute_crystal_redocking_rmsd_with_cap(
                    &assembled[a].coords_centered,
                    &assembled[b].coords_centered,
                    &complex.ligand_atoms,
                    &inputs.ligand_bonds,
                );
            let set_a = &candidate_ifps[a];
            let set_b = &candidate_ifps[b];
            let shared_contacts = set_a.intersection(set_b).count();
            let unique_a = set_a.len().saturating_sub(shared_contacts);
            let unique_b = set_b.len().saturating_sub(shared_contacts);
            let union = shared_contacts + unique_a + unique_b;
            let ifp_tanimoto = if union == 0 {
                None
            } else {
                Some(((shared_contacts as f32 / union as f32) * 10_000.0).round() / 10_000.0)
            };
            pairwise.push(PosePairComparison {
                cand_a: a,
                cand_b: b,
                sym_rmsd_angstrom,
                raw_rmsd_angstrom,
                ifp_tanimoto,
                shared_contacts,
                unique_a,
                unique_b,
                symmetry_search_capped,
            });
        }
    }

    let cand_count = assembled.len();
    let mut residue_matrix = Vec::with_capacity(all_residues.len());
    for ((chain, res_seq, ins_code), res_name) in all_residues {
        let mut cells = Vec::with_capacity(cand_count);
        for bitset in &candidate_ifps {
            let mut kinds = Vec::new();
            for &(ref c, seq, ref ins, kind) in bitset {
                if c == &chain && seq == res_seq && ins == &ins_code {
                    kinds.push(kind);
                }
            }
            cells.push(kinds);
        }
        let is_conserved = cand_count >= 2 && cells.iter().all(|k| !k.is_empty());
        residue_matrix.push(ResidueIfpRow {
            chain,
            res_seq,
            ins_code,
            res_name,
            cells,
            is_conserved,
        });
    }

    Ok(PoseComparisonReport {
        complex_id: complex.summary.id,
        run_id: stored_run.map(|r| r.run_id),
        cutoff_schema: CUTOFF_SCHEMA.to_string(),
        candidates: summaries,
        pairwise,
        residue_matrix,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use kite_proto::{
        ApexPipeline, DockingJobSpec, DockingPoseRow, KiteProfile, PoseAffinityMetrics,
        PoseComparisonRequest,
    };

    use super::*;

    fn workspace_fixtures() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
    }

    #[test]
    fn compare_poses_merges_role_badges_computes_ifp_tanimoto_and_identifies_conserved_residues() {
        let core = StudioCore::new(workspace_fixtures());
        let bundle = core.load_receptor_bundle("2HYY").expect("load 2HYY");
        let crystal_coords = extract_centered_ligand_coords(&bundle.complex.ligand_atoms);
        let far_shifted_coords: Vec<f32> = crystal_coords
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|xyz| [xyz[0] + 500.0, xyz[1] + 500.0, xyz[2] + 500.0])
            .collect();

        // Pose #1 shares both CNN Top-1 AND Boltz-2 #1 -> must deduplicate with merged role badges!
        let pose1 = DockingPoseRow {
            pose_id: 1,
            affinity_kcal: -9.8,
            coords_centered: crystal_coords.clone(),
            source_engine: "kite3".to_string(),
            engine_rank: 1,
            cnn_rank: Some(1),
            cnn_score: Some(0.94),
            native_score: Some(-9.8),
            hybrid_role: Some("physical_anchor".to_string()),
            boltz2_affinity: Some(PoseAffinityMetrics {
                affinity_rank: 1,
                input_pose_rank: 1,
                s_rank: 1.72,
                y_hat_log10_um: -1.65,
                est_pk: 7.65,
                p_bind: 0.99,
                ..Default::default()
            }),
            ..Default::default()
        };
        let pose2 = DockingPoseRow {
            pose_id: 2,
            affinity_kcal: -6.1,
            coords_centered: far_shifted_coords,
            source_engine: "kite2".to_string(),
            engine_rank: 1,
            cnn_rank: Some(2),
            cnn_score: Some(0.71),
            native_score: Some(-6.1),
            ..Default::default()
        };

        let stored = core.store_docking_run(
            DockingJobSpec {
                complex_id: "2HYY".to_string(),
                grid_box: core.auto_grid_box("2HYY", 4.0).unwrap(),
                pipeline: ApexPipeline::Dock,
                profile: KiteProfile::ApexPlus,
                ..Default::default()
            },
            DockingJobResult {
                complex_id: "2HYY".to_string(),
                poses: vec![pose1, pose2],
                ..Default::default()
            },
        );

        let report = core
            .compare_poses(PoseComparisonRequest {
                complex_id: "2HYY".to_string(),
                run_id: Some(stored.run_id),
                ligand_id: None,
                candidates: Vec::new(),
            })
            .expect("auto-assemble pose comparison");

        assert_eq!(report.cutoff_schema, "kite-ifp-v2");
        // Crystal Reference + Pose #1 (CNN Top-1 + Physical Anchor + Boltz-2 #1) + Pose #2 (kite2)
        assert_eq!(report.candidates.len(), 3);
        assert!(report.candidates[0].is_crystal);
        assert_eq!(report.candidates[1].pose_id, Some(1));
        assert!(report.candidates[1].roles.contains(&"CNN Top-1".to_string()));
        assert!(report.candidates[1].roles.contains(&"Physical Anchor".to_string()));
        assert!(report.candidates[1].roles.contains(&"Boltz-2 #1".to_string()));
        assert_eq!(report.candidates[2].pose_id, Some(2));
        assert!(report.candidates[2].roles.contains(&"Apex+ (kite2)".to_string()));

        // Pair (0, 1): crystal vs identical pose -> RMSD 0.0, IFP Tanimoto 1.0
        let pair_01 = report
            .pairwise
            .iter()
            .find(|p| p.cand_a == 0 && p.cand_b == 1)
            .expect("pair 0-1");
        assert!(pair_01.sym_rmsd_angstrom < 1e-4);
        assert_eq!(pair_01.ifp_tanimoto, Some(1.0));
        assert_eq!(pair_01.unique_a, 0);
        assert_eq!(pair_01.unique_b, 0);

        // Pair (0, 2): far shifted pose (>18 A outside pocket -> 0 contacts) -> low Tanimoto
        let pair_02 = report
            .pairwise
            .iter()
            .find(|p| p.cand_a == 0 && p.cand_b == 2)
            .expect("pair 0-2");
        assert!(pair_02.sym_rmsd_angstrom > 10.0);
        assert_eq!(pair_02.ifp_tanimoto, Some(0.0));

        // Explicit comparison of two empty-contact poses -> ifp_tanimoto must be None (not 1.0!)
        let empty_pair = core
            .compare_poses(PoseComparisonRequest {
                complex_id: "2HYY".to_string(),
                run_id: Some(stored.run_id),
                ligand_id: None,
                candidates: vec![
                    PoseComparisonCandidateInput {
                        label: Some("Far A".to_string()),
                        pose_id: Some(2),
                        ..Default::default()
                    },
                    PoseComparisonCandidateInput {
                        label: Some("Far B".to_string()),
                        centered_coords: Some(
                            crystal_coords
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .flat_map(|xyz| [xyz[0] + 600.0, xyz[1] + 600.0, xyz[2] + 600.0])
                                .collect(),
                        ),
                        ..Default::default()
                    },
                ],
            })
            .expect("empty IFP comparison");
        assert_eq!(empty_pair.pairwise[0].ifp_tanimoto, None);

        // Conserved check on identical Crystal vs Pose #1
        let identical_cmp = core
            .compare_poses(PoseComparisonRequest {
                complex_id: "2HYY".to_string(),
                run_id: Some(stored.run_id),
                ligand_id: None,
                candidates: vec![
                    PoseComparisonCandidateInput {
                        is_crystal: true,
                        ..Default::default()
                    },
                    PoseComparisonCandidateInput {
                        pose_id: Some(1),
                        ..Default::default()
                    },
                ],
            })
            .expect("crystal vs identical pose 1");
        assert!(!identical_cmp.residue_matrix.is_empty());
        assert!(identical_cmp.residue_matrix.iter().all(|r| r.is_conserved));

        // Explicit ligand_id mismatch against stored run_id must be rejected instead of silent topology mismatch
        let mismatch_err = core
            .compare_poses(PoseComparisonRequest {
                complex_id: "2HYY".to_string(),
                run_id: Some(stored.run_id),
                ligand_id: Some("WRONG_LIGAND".to_string()),
                candidates: vec![],
            })
            .expect_err("mismatched ligand_id must fail");
        assert!(mismatch_err.to_string().contains("WRONG_LIGAND"));

        // Distinct insertion codes (A:100 vs A:100A) must remain separate in residue matrix
        let mut ins_map = HashMap::new();
        ins_map.insert(("A".to_string(), 100, "TRP".to_string()), None);
        let ins_rows = vec![
            InteractionRow {
                kind: InteractionKind::HydrogenBond,
                chain: "A".to_string(),
                res_seq: 100,
                ins_code: String::new(),
                res_name: "TRP".to_string(),
                protein_atom: "NE1".to_string(),
                ligand_atom: "O1".to_string(),
                distance_angstrom: 2.9,
            },
            InteractionRow {
                kind: InteractionKind::Hydrophobic,
                chain: "A".to_string(),
                res_seq: 100,
                ins_code: "A".to_string(),
                res_name: "TRP".to_string(),
                protein_atom: "CZ2".to_string(),
                ligand_atom: "C2".to_string(),
                distance_angstrom: 3.7,
            },
        ];
        let (bits, res_names, ..) = compute_candidate_contacts(&ins_rows, &ins_map);
        assert_eq!(bits.len(), 2);
        assert_eq!(res_names.len(), 2);
    }
}
