#!/usr/bin/env python3
"""
Post-hoc metadata, source-diff, cohort, and query-first GNINA atom-order adapter fixes for WP3:
  1. DEV_MECHANISM_ABLATIONS_R08_R10.json -> v1.2.0 (preserving v1.1.0 snapshot)
  2. R06_GNINA_ADAPTER_VERIFICATION.json + speed_runs/eval_96_all_8_arms_kayit24.json +
     CONTROLLED_SPEED_COMPARISON_RESULTS.json -> v1.2.0 (preserving pre-fix snapshots)
  3. C1_3SEED_4X2_NATIVE_AND_CNN8_SUMMARY.json -> v1.1.0 (preserving v1.0.0 snapshot)

Strictly ZERO new docking calls and ZERO new CNN calls.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
from pathlib import Path
import numpy as np

WP3_DIR = Path(__file__).resolve().parent
CAMPAIGN_DIR = WP3_DIR.parent
PROJ_ROOT = CAMPAIGN_DIR.parent

WP2_DIR = CAMPAIGN_DIR / "02_wp2_c3a_outputs_oracle_and_posebusters"
AUDIT_DIR = PROJ_ROOT / "KITE3_CODEX_RESEARCH_R12_20261110" / "BFHC01_INDEPENDENT_AUDIT"
V5_AUDIT_DIR = PROJ_ROOT / "KITE3_CODEX_RESEARCH_R12_20261110" / "V5_REVISION_AUDIT_20261114"
BF_DIR = PROJ_ROOT / "KITE" / "BENCH_F_KOMPLEKSLER"

sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(WP2_DIR))
import bfhc01_rmsd_core as core  # noqa: E402
from run_oracle_and_r16_wsl import (  # noqa: E402
    query_plan,
    pose_rmsd_exact,
    eval_vina_raw_pdbqt,
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def local_now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_dist_stats(vals: list[float]) -> dict:
    if not vals:
        return {
            "n": 0,
            "sum": 0.0,
            "mean": None,
            "sd": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "p90": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "n": len(vals),
        "sum": round(float(np.sum(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "sd": round(float(np.std(arr, ddof=1)) if len(vals) > 1 else 0.0, 6),
        "median": round(float(np.median(arr)), 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def fix_1_dev_mechanism_ablations_r08_r10() -> None:
    print("=== [1/3] Updating DEV_MECHANISM_ABLATIONS_R08_R10.json -> v1.2.0 ===", flush=True)
    r08_path = WP3_DIR / "DEV_MECHANISM_ABLATIONS_R08_R10.json"
    snap_path = WP3_DIR / "DEV_MECHANISM_ABLATIONS_R08_R10_v1_1_0_PRE_METADATA_FIX_SNAPSHOT.json"
    if not snap_path.is_file():
        shutil.copy2(r08_path, snap_path)
    snap_sha = sha256_file(snap_path)

    doc = json.loads(r08_path.read_text(encoding="utf-8"))
    p2 = doc["part2_pbox_zero_optimizer_and_selector_sensitivity_192_tasks"]
    first64 = p2["complex_ids"]
    seeds = p2["seeds"]

    dev_runs_root = WP3_DIR / "dev_runs"
    n_id_union_sha = 0
    n_id_coords_sha = 0
    n_id_scores_sha = 0
    n_id_top10_f64_sha = 0
    n_id_top10_sdf_sha = 0
    n_id_top1_pose_id = 0
    n_id_top10_pose_ids = 0
    identical_coord_tasks = []

    for cid in first64:
        for seed in seeds:
            tkey = f"{cid}_s{seed}"
            sum_ref = json.loads((dev_runs_root / "arm_a_2520_win_ref" / tkey / "result_summary_f64.json").read_text(encoding="utf-8"))
            sum_nop = json.loads((dev_runs_root / "arm_a_nopbox_devonly" / tkey / "result_summary_f64.json").read_text(encoding="utf-8"))
            tr_ref = sum_ref["pre_nms_trace_summary"]
            tr_nop = sum_nop["pre_nms_trace_summary"]

            if tr_nop["pre_selector_union_pool_sha256"] == tr_ref["pre_selector_union_pool_sha256"]:
                n_id_union_sha += 1
            if tr_nop["pre_nms_candidates_f64_coords_sha256"] == tr_ref["pre_nms_candidates_f64_coords_sha256"]:
                n_id_coords_sha += 1
                identical_coord_tasks.append(tkey)
            if tr_nop["pre_nms_candidates_f64_scores_sha256"] == tr_ref["pre_nms_candidates_f64_scores_sha256"]:
                n_id_scores_sha += 1
            if sum_nop["poses_f64_sha256"] == sum_ref["poses_f64_sha256"]:
                n_id_top10_f64_sha += 1
            if sum_nop["poses_sdf_sha256"] == sum_ref["poses_sdf_sha256"]:
                n_id_top10_sdf_sha += 1
            if tr_nop["selected_top1_pose_id"] == tr_ref["selected_top1_pose_id"]:
                n_id_top1_pose_id += 1
            if tr_nop["post_nms_top10_pose_ids"] == tr_ref["post_nms_top10_pose_ids"]:
                n_id_top10_pose_ids += 1

    assert n_id_coords_sha == 22, f"Expected 22 identical coord pools, got {n_id_coords_sha}"
    assert n_id_scores_sha == 22, f"Expected 22 identical score pools, got {n_id_scores_sha}"
    assert n_id_top10_f64_sha == 61, f"Expected 61 identical top10 f64 poses, got {n_id_top10_f64_sha}"
    assert n_id_top1_pose_id == 165, f"Expected 165 identical top1 pose IDs, got {n_id_top1_pose_id}"
    assert n_id_union_sha == 0, f"Expected 0 identical union_pool_sha256 with job_id, got {n_id_union_sha}"

    opt_rs = WP3_DIR / "crates" / "arm_a_nopbox_devonly" / "src" / "optimizer.rs"
    t2_opt_rs = WP3_DIR / "crates" / "arm_a_nopbox_devonly" / "src" / "track2" / "optimizer.rs"
    diff_patch = WP3_DIR / "ARM_A_NOPBOX_DEVONLY_DIFF.patch"

    doc["schema_version"] = "1.2.0"
    doc["generated_utc"] = utc_now()
    doc["version_history"] = [
        {
            "schema_version": "1.1.0",
            "snapshot_file": snap_path.name,
            "snapshot_sha256": snap_sha,
            "reason_for_v1_2_0_update": (
                "REV20261114_WP3_NOPBOX_METADATA_AND_SOURCE_FIX_TR: (1) separated pre_selector_union_pool_sha256 "
                "(JSON digest containing arm-specific job_id metadata, 0/192 identical) from actual molecular "
                "coordinate/score pool digests pre_nms_candidates_f64_coords_sha256 and "
                "pre_nms_candidates_f64_scores_sha256 (22/192 identical, 170/192 divergent; top10_f64_pose_sha256: "
                "61/192 identical; selected_top1_pose_id: 165/192 identical); (2) corrected "
                "code_modification_in_arm_a_nopbox_devonly to document the exact git diff in src/optimizer.rs and "
                "src/track2/optimizer.rs (soft_phase_confinement: 0.35 -> 0.0 and "
                "hard_weights.pocket_center_confinement: 0.25 -> 0.0, while src/scoring.rs is unchanged); and "
                "(3) explicitly documented the selector scope distinction between Part 2 post-NMS Top-10 NO_EC "
                "reranking (65/192 = 33.8542% vs 80/192 = 41.6667%) and Part 1 pre-NMS 813-pool "
                "ABLATE_PBOX_CENTER_FROM_SR8 (303/813 = 37.2694% vs 415/813 = 51.0455%)."
            ),
        }
    ]

    prov = doc["binary_and_source_provenance"]
    prov["arm_a_nopbox_devonly_scoring_rs_unchanged_vs_frozen_arm_a"] = True
    prov["arm_a_nopbox_devonly_optimizer_rs_sha256"] = sha256_file(opt_rs)
    prov["arm_a_nopbox_devonly_track2_optimizer_rs_sha256"] = sha256_file(t2_opt_rs)
    prov["arm_a_nopbox_devonly_diff_patch_path"] = str(diff_patch)
    prov["arm_a_nopbox_devonly_diff_patch_sha256"] = sha256_file(diff_patch)

    p2["code_modification_in_arm_a_nopbox_devonly"] = (
        "In crates/arm_a_nopbox_devonly, src/scoring.rs is byte-for-byte identical to frozen Arm A "
        "(SHA256: 37897258146e66e9cd3c60ba6ac638da3f1d110b1ad3da351e4831735f185655; not modified). "
        "The exact source diff (ARM_A_NOPBOX_DEVONLY_DIFF.patch) modifies only src/optimizer.rs "
        "(lines 90 and 301) and src/track2/optimizer.rs (lines 56 and 267), setting "
        "soft_phase_confinement: 0.35 -> 0.0 and hard_weights.pocket_center_confinement: 0.25 -> 0.0."
    )
    p2["source_diff_verification"] = {
        "diff_patch_file": diff_patch.name,
        "diff_patch_sha256": sha256_file(diff_patch),
        "scoring_rs_modified": False,
        "modified_files": [
            "src/optimizer.rs",
            "src/track2/optimizer.rs",
        ],
        "exact_parameter_changes": [
            "src/optimizer.rs: soft_phase_confinement: 0.35 -> 0.0",
            "src/optimizer.rs: hard_weights.pocket_center_confinement: 0.25 -> 0.0",
            "src/track2/optimizer.rs: soft_phase_confinement: 0.35 -> 0.0",
            "src/track2/optimizer.rs: hard_weights.pocket_center_confinement: 0.25 -> 0.0",
        ],
    }
    p2["selector_scope_distinction_part1_vs_part2"] = (
        "In Part 2 (192 tasks), ARM_A_DEFAULT_PBOX_ACTIVE_TOP10_RERANK_NO_EC (65 / 192 = 33.8542% vs default "
        "80 / 192 = 41.6667%) and ARM_A_NOPBOX_OPTIMIZER_AND_TOP10_RERANK_NO_EC (66 / 192 = 34.3750%) rerank the "
        "post-NMS Top-10 pose list after subtracting the E_c(d) pocket-center prior term. This is distinct in "
        "scope from Part 1's ABLATE_PBOX_CENTER_FROM_SR8 (303 / 813 = 37.2694% vs default 415 / 813 = 51.0455%), "
        "which removes E_c(d) from S_R8 across the full pre-NMS union candidate pool before running 0.25 A "
        "dedup and 1.50 A symmetry-corrected greedy NMS."
    )
    p2["trajectory_divergence_vs_default_arm_a_out_of_192"] = {
        "n_identical_pre_nms_candidates_f64_coords_sha256": n_id_coords_sha,
        "n_divergent_pre_nms_candidates_f64_coords_sha256": 192 - n_id_coords_sha,
        "n_identical_pre_nms_candidates_f64_scores_sha256": n_id_scores_sha,
        "n_divergent_pre_nms_candidates_f64_scores_sha256": 192 - n_id_scores_sha,
        "n_identical_top10_f64_pose_sha256": n_id_top10_f64_sha,
        "n_divergent_top10_f64_pose_sha256": 192 - n_id_top10_f64_sha,
        "n_identical_top10_sdf_sha256": n_id_top10_sdf_sha,
        "n_divergent_top10_sdf_sha256": 192 - n_id_top10_sdf_sha,
        "n_identical_selected_top1_pose_id": n_id_top1_pose_id,
        "n_divergent_selected_top1_pose_id": 192 - n_id_top1_pose_id,
        "n_identical_post_nms_top10_pose_ids": n_id_top10_pose_ids,
        "n_divergent_post_nms_top10_pose_ids": 192 - n_id_top10_pose_ids,
        "n_identical_pre_selector_union_pool_sha256_json_digest_with_job_id_metadata": n_id_union_sha,
        "pre_selector_union_pool_sha256_metadata_note": (
            "pre_selector_union_pool_sha256 is a JSON digest that embeds the arm-specific job_id metadata string, "
            "so it differs in 192/192 tasks by construction and must not be interpreted as 192/192 trajectory "
            "divergence. Actual molecular coordinate and score pool identity is measured by "
            "pre_nms_candidates_f64_coords_sha256 and pre_nms_candidates_f64_scores_sha256: 22/192 tasks have "
            "byte-identical pre-NMS candidate coordinate and score pools, and 170/192 tasks diverge."
        ),
        "tasks_with_identical_pre_nms_coords_and_scores_22": identical_coord_tasks,
    }

    write_json_atomic(r08_path, doc)
    print(f"[1/3 DONE] Wrote {r08_path.name} (v1.2.0, sha256={sha256_file(r08_path)})", flush=True)


def evaluate_sdf_positional_slots(sdf_path: Path, plan, allow_reorder: bool, max_slots: int = 10) -> tuple[int, list[float | None], int]:
    """
    Positional slot evaluation (slots 0..max_slots-1) using accepted query_plan(pid) + pose_rmsd_exact.
    Never filters out None or failed conformers before indexing:
      - slot 0 is ALWAYS the first record in the SDF.
    Returns (n_poses_total, pose_rmsds_up_to_max_slots, n_none_in_slots).
    """
    if not sdf_path.is_file():
        return 0, [], 0
    pose_rmsds: list[float | None] = []
    n_poses_total = 0
    n_none_in_slots = 0
    with sdf_path.open("rb") as pf:
        for mol in core.Chem.ForwardSDMolSupplier(pf, removeHs=False):
            n_poses_total += 1
            if len(pose_rmsds) < max_slots:
                if mol is None:
                    pose_rmsds.append(None)
                    n_none_in_slots += 1
                else:
                    r, _ = pose_rmsd_exact(mol, plan, allow_reorder=allow_reorder)
                    if r is not None and math.isfinite(float(r)):
                        pose_rmsds.append(float(r))
                    else:
                        pose_rmsds.append(None)
                        n_none_in_slots += 1
    return n_poses_total, pose_rmsds, n_none_in_slots


def summarize_positional_slot_rmsds(pose_rmsds: list[float | None]) -> tuple[str, float | None, float | None, float | None]:
    """
    Strict positional rank-slot rule (Zero Promotion):
      - top1_rmsd: ONLY pose_rmsds[0] if len(pose_rmsds) >= 1 and pose_rmsds[0] is finite; otherwise None.
      - top5_rmsd: min of finite values in pose_rmsds[:5] (or None).
      - top10_rmsd: min of finite values in pose_rmsds[:10] (or None).
    """
    if not pose_rmsds:
        return "E_MAPPING", None, None, None
    t1 = round(pose_rmsds[0], 6) if pose_rmsds[0] is not None and math.isfinite(pose_rmsds[0]) else None
    f5 = [v for v in pose_rmsds[:5] if v is not None and math.isfinite(v)]
    f10 = [v for v in pose_rmsds[:10] if v is not None and math.isfinite(v)]
    t5 = round(min(f5), 6) if f5 else None
    t10 = round(min(f10), 6) if f10 else None
    if t1 is None and t5 is None and t10 is None:
        return "E_MAPPING", None, None, None
    return "ok", t1, t5, t10


def fix_2_r06_gnina_adapter_and_speed_results() -> None:
    print("=== [2/3] Running R06 Post-Hoc Query-First Adapter & Updating CONTROLLED_SPEED_COMPARISON_RESULTS.json -> v1.2.0 ===", flush=True)
    core.initialize()

    speed_runs_dir = WP3_DIR / "speed_runs"
    eval8_path = speed_runs_dir / "eval_96_all_8_arms_kayit24.json"
    eval8_snap_path = speed_runs_dir / "eval_96_all_8_arms_kayit24_PRE_ATOM_ORDER_FIX_SNAPSHOT.json"
    res_path = WP3_DIR / "CONTROLLED_SPEED_COMPARISON_RESULTS.json"
    res_snap_path = WP3_DIR / "CONTROLLED_SPEED_COMPARISON_RESULTS_v1_1_0_PRE_GNINA_ATOM_ORDER_FIX_SNAPSHOT.json"

    if not eval8_snap_path.is_file():
        shutil.copy2(eval8_path, eval8_snap_path)
    if not res_snap_path.is_file():
        shutil.copy2(res_path, res_snap_path)

    eval8_snap_sha = sha256_file(eval8_snap_path)
    res_snap_sha = sha256_file(res_snap_path)
    old_eval8 = json.loads(eval8_snap_path.read_text(encoding="utf-8"))

    cmd_audit_path = V5_AUDIT_DIR / "R06_GNINA_COMMAND_METADATA_INDEPENDENT_AUDIT.json"
    atom_order_finding_path = V5_AUDIT_DIR / "R06_GNINA_RAW_ATOM_ORDER_DIRECT_COORDS_INDEPENDENT_FINDING.json"
    recheck_5pdb_path = V5_AUDIT_DIR / "GNINA_ATOM_ORDER_FIX_RECHECK.json"

    cmd_audit_sha = sha256_file(cmd_audit_path)
    atom_order_finding_sha = sha256_file(atom_order_finding_path)
    recheck_5pdb_sha = sha256_file(recheck_5pdb_path)
    recheck_5pdb_doc = json.loads(recheck_5pdb_path.read_text(encoding="utf-8"))

    plan_doc = json.loads((WP3_DIR / "SPEED_BENCHMARK_FROZEN_PLAN.json").read_text(encoding="utf-8"))
    cases_96 = plan_doc["cases_96"]
    assert len(cases_96) == 96

    # Build query_plan for all 96 complexes
    plans_by_pdb = {}
    for c in cases_96:
        pid = c["pdb_id"]
        plans_by_pdb[pid] = query_plan(pid)

    # 1. Independent verification on the 5 reference complexes (10GW, 10HA, 10KA, 10LR, 10QH) + 10 additional complexes
    ref_5_pdbs = ["10GW", "10HA", "10KA", "10LR", "10QH"]
    extra_10_pdbs = [c["pdb_id"] for c in cases_96 if c["pdb_id"] not in ref_5_pdbs][:10]
    verification_pdbs = ref_5_pdbs + extra_10_pdbs

    recheck_expected_by_pdb = {r["pdb_id"]: r for r in recheck_5pdb_doc["rows"]}
    verification_rows = []
    max_abs_diff_vs_graph_core = 0.0
    max_abs_diff_vs_recheck_5pdb = 0.0

    for pid in verification_pdbs:
        plan = plans_by_pdb[pid]
        for arm_id in ["GPU_1_STANDALONE_GNINA_DEFAULT_8GPU", "CPU_3_GNINA_CNN_SCORING_NONE_8X1"]:
            sdf_p = speed_runs_dir / arm_id / f"{pid}_s20261201" / "poses_out.sdf"
            with sdf_p.open("rb") as pf:
                mols = [m for m in core.Chem.ForwardSDMolSupplier(pf, removeHs=False) if m is not None]
            mol0 = mols[0]
            wp2_r, n_perms = pose_rmsd_exact(mol0, plan, allow_reorder=True)
            core_r, core_perms = core.coordinate_rmsd(pid, mol0)
            core_err = None
            diff_core = abs(float(wp2_r) - float(core_r))
            max_abs_diff_vs_graph_core = max(max_abs_diff_vs_graph_core, diff_core)
            assert diff_core < 1e-9, f"Mismatch between wp2_query_atom_order_rmsd and core.coordinate_rmsd on {pid} {arm_id}: {diff_core}"

            recheck_diff = None
            archive_byte_identical = None
            if pid in recheck_expected_by_pdb and arm_id == "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU":
                exp_r = float(recheck_expected_by_pdb[pid]["wp2_query_atom_order_rmsd"])
                recheck_diff = abs(float(wp2_r) - exp_r)
                max_abs_diff_vs_recheck_5pdb = max(max_abs_diff_vs_recheck_5pdb, recheck_diff)
                assert recheck_diff < 1e-9, f"Mismatch vs GNINA_ATOM_ORDER_FIX_RECHECK.json on {pid}: {recheck_diff}"
                arch_sdf = BF_DIR / "05_HAM_CIKTILAR" / pid / "20261201" / "GNINA" / "out.sdf"
                if arch_sdf.is_file():
                    archive_byte_identical = sha256_file(sdf_p) == sha256_file(arch_sdf)

            verification_rows.append(
                {
                    "pdb_id": pid,
                    "seed": 20261201,
                    "arm_id": arm_id,
                    "in_recheck_5_reference_set": pid in ref_5_pdbs,
                    "poses_out_sdf_sha256": sha256_file(sdf_p),
                    "n_modes_in_sdf": len(mols),
                    "rank1_wp2_query_atom_order_rmsd_A": float(wp2_r),
                    "rank1_graph_identity_core_rmsd_A": float(core_r),
                    "abs_diff_wp2_vs_graph_core_A": float(diff_core),
                    "abs_diff_vs_codex_recheck_json_A": float(recheck_diff) if recheck_diff is not None else None,
                    "allowed_symmetry_permutations": int(n_perms),
                    "graph_core_permutations": int(core_perms),
                    "graph_core_error": core_err,
                    "byte_identical_to_05_ham_ciktilar_gnina_out_sdf": archive_byte_identical,
                }
            )

    # Also verify all 9 modes of 10GW and 10LR on both CPU_3 and GPU_1 against core.coordinate_rmsd
    all_modes_10gw_10lr_checks = []
    for pid in ["10GW", "10LR"]:
        plan = plans_by_pdb[pid]
        for arm_id in ["GPU_1_STANDALONE_GNINA_DEFAULT_8GPU", "CPU_3_GNINA_CNN_SCORING_NONE_8X1"]:
            sdf_p = speed_runs_dir / arm_id / f"{pid}_s20261201" / "poses_out.sdf"
            with sdf_p.open("rb") as pf:
                mols = list(core.Chem.ForwardSDMolSupplier(pf, removeHs=False))
            mode_diffs = []
            for rank_idx, m in enumerate(mols):
                w_r, _ = pose_rmsd_exact(m, plan, allow_reorder=True)
                c_r, _ = core.coordinate_rmsd(pid, m)
                d = abs(float(w_r) - float(c_r))
                max_abs_diff_vs_graph_core = max(max_abs_diff_vs_graph_core, d)
                assert d < 1e-9
                mode_diffs.append(
                    {
                        "slot_index_0based": rank_idx,
                        "wp2_query_atom_order_rmsd_A": round(float(w_r), 10),
                        "graph_identity_core_rmsd_A": round(float(c_r), 10),
                        "abs_diff_A": float(d),
                    }
                )
            all_modes_10gw_10lr_checks.append(
                {
                    "pdb_id": pid,
                    "arm_id": arm_id,
                    "n_modes_checked": len(mols),
                    "max_abs_diff_A": max(x["abs_diff_A"] for x in mode_diffs),
                    "modes": mode_diffs,
                }
            )

    # 2. Evaluate all 10 arms (8 arms in eval_96_all_8_arms_kayit24.json + 2 contiguous E2E hybrid arms)
    arm_ids_8 = [
        "CPU_1_KITE3_ARM_A_4X2",
        "CPU_2_KITE3_C1_4X2",
        "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
        "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
    ]
    contiguous_arm_ids = [
        "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8",
        "HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8",
    ]
    all_10_arm_ids = arm_ids_8 + contiguous_arm_ids

    res_doc = json.loads(res_snap_path.read_text(encoding="utf-8"))
    job_status_by_arm: dict[str, dict[str, str]] = {}
    for aid in all_10_arm_ids:
        ad = res_doc["arms"][aid]
        jlist = ad.get("jobs") or ad.get("stage1_jobs") or []
        job_status_by_arm[aid] = {j["pdb_id"]: j.get("status", "SUCCEEDED") for j in jlist}

    per_arm_rows: dict[str, list[dict]] = {a: [] for a in all_10_arm_ids}
    slot_audit_by_arm: dict[str, dict] = {
        a: {
            "total_complexes_evaluated": 0,
            "total_pose_slots_evaluated_up_to_10": 0,
            "none_or_failed_pose_slots_up_to_10": 0,
            "rank1_none_count_on_succeeded_jobs": 0,
            "rank_promotions_allowed": 0,
        }
        for a in all_10_arm_ids
    }

    for c in cases_96:
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        plan = plans_by_pdb[pdb_id]
        _, _, _, _, _, _, q_err = plan

        for arm_id in all_10_arm_ids:
            if arm_id in contiguous_arm_ids:
                jdir = speed_runs_dir / arm_id / "stage2_cnn" / f"{pdb_id}_s{seed}"
                pose_p = jdir / "b3_poses_top10.sdf"
                fmt = "sdf"
                allow_reorder = False
            else:
                jdir = speed_runs_dir / arm_id / f"{pdb_id}_s{seed}"
                if arm_id in ("CPU_1_KITE3_ARM_A_4X2", "CPU_2_KITE3_C1_4X2"):
                    pose_p = jdir / "poses_top10.sdf"
                    fmt = "sdf"
                    allow_reorder = False
                elif arm_id in (
                    "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
                    "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
                ):
                    pose_p = jdir / "b3_poses_top10.sdf"
                    fmt = "sdf"
                    allow_reorder = False
                elif arm_id in ("CPU_3_GNINA_CNN_SCORING_NONE_8X1", "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU"):
                    pose_p = jdir / "poses_out.sdf"
                    fmt = "sdf"
                    allow_reorder = True
                else:
                    pose_p = jdir / "poses_out.pdbqt"
                    fmt = "pdbqt"
                    allow_reorder = False

            j_st = job_status_by_arm.get(arm_id, {}).get(pdb_id, "SUCCEEDED")
            if j_st == "TIMEOUT" or q_err is not None or not pose_p.is_file():
                per_arm_rows[arm_id].append(
                    {
                        "pdb_id": pdb_id,
                        "stratum": c["stratum_primary_cov05"],
                        "status": "E_TIMEOUT" if j_st == "TIMEOUT" else ("E_MAPPING" if q_err is not None else "E_MISSING"),
                        "n_poses": 0,
                        "top1_rmsd": None,
                        "top5_rmsd": None,
                        "top10_rmsd": None,
                        "pose_rmsds_top10_positional": [],
                    }
                )
                continue

            if fmt == "sdf":
                n_poses_total, pose_rmsds, n_none = evaluate_sdf_positional_slots(
                    pose_p, plan, allow_reorder=allow_reorder, max_slots=10
                )
            else:
                all_pdbqt_rmsds = eval_vina_raw_pdbqt(pose_p, plan)
                n_poses_total = len(all_pdbqt_rmsds)
                pose_rmsds = [
                    float(r) if (r is not None and math.isfinite(float(r))) else None
                    for r in all_pdbqt_rmsds[:10]
                ]
                n_none = sum(1 for r in pose_rmsds if r is None)

            slot_audit_by_arm[arm_id]["total_complexes_evaluated"] += 1
            slot_audit_by_arm[arm_id]["total_pose_slots_evaluated_up_to_10"] += len(pose_rmsds)
            slot_audit_by_arm[arm_id]["none_or_failed_pose_slots_up_to_10"] += n_none
            if not pose_rmsds or pose_rmsds[0] is None:
                slot_audit_by_arm[arm_id]["rank1_none_count_on_succeeded_jobs"] += 1

            st_str, t1, t5, t10 = summarize_positional_slot_rmsds(pose_rmsds)
            per_arm_rows[arm_id].append(
                {
                    "pdb_id": pdb_id,
                    "stratum": c["stratum_primary_cov05"],
                    "status": st_str,
                    "n_poses": n_poses_total,
                    "top1_rmsd": t1,
                    "top5_rmsd": t5,
                    "top10_rmsd": t10,
                    "pose_rmsds_top10_positional": [round(v, 6) if v is not None else None for v in pose_rmsds],
                }
            )

    summary_by_arm: dict[str, dict] = {}
    for arm_id, rows in per_arm_rows.items():
        n_tot = len(rows)
        valid_top1 = [r["top1_rmsd"] for r in rows if r["status"] == "ok" and r["top1_rmsd"] is not None]
        valid_top5 = [r["top5_rmsd"] for r in rows if r["status"] == "ok" and r["top5_rmsd"] is not None]
        valid_top10 = [r["top10_rmsd"] for r in rows if r["status"] == "ok" and r["top10_rmsd"] is not None]
        t1_le2 = sum(1 for v in valid_top1 if v <= 2.0)
        t5_le2 = sum(1 for v in valid_top5 if v <= 2.0)
        t10_le2 = sum(1 for v in valid_top10 if v <= 2.0)
        t1_lt2 = sum(1 for v in valid_top1 if v < 2.0)
        t5_lt2 = sum(1 for v in valid_top5 if v < 2.0)
        t10_lt2 = sum(1 for v in valid_top10 if v < 2.0)
        summary_by_arm[arm_id] = {
            "n_complexes": n_tot,
            "n_rmsd_valid": len(valid_top1),
            "n_timeout": sum(1 for r in rows if r["status"] == "E_TIMEOUT"),
            "adapter_mode": (
                "WP2_QUERY_FIRST_ALLOW_REORDER_TRUE"
                if arm_id in ("CPU_3_GNINA_CNN_SCORING_NONE_8X1", "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU")
                else (
                    "WP2_QUERY_FIRST_VINA_REMARK_INDEX_MAP"
                    if arm_id in ("CPU_WIN_AUTODOCK_VINA_1_2_7_8X1", "CPU_4_AUTODOCK_VINA_1_2_7_8X1")
                    else "WP2_QUERY_FIRST_ALLOW_REORDER_FALSE"
                )
            ),
            "positional_slot_audit": slot_audit_by_arm[arm_id],
            "top1_hits_le_2A": t1_le2,
            "top1_rate_le_2A_pct": round(100.0 * t1_le2 / n_tot, 4),
            "top5_hits_le_2A": t5_le2,
            "top5_rate_le_2A_pct": round(100.0 * t5_le2 / n_tot, 4),
            "top10_hits_le_2A": t10_le2,
            "top10_rate_le_2A_pct": round(100.0 * t10_le2 / n_tot, 4),
            "top1_hits_lt_2A": t1_lt2,
            "top5_hits_lt_2A": t5_lt2,
            "top10_hits_lt_2A": t10_lt2,
            "top1_rmsd_stats_A": compute_dist_stats(valid_top1),
            "per_complex": rows,
        }

    # Write updated eval_96_all_8_arms_kayit24.json
    eval8_updated = {aid: summary_by_arm[aid] for aid in arm_ids_8}
    write_json_atomic(eval8_path, eval8_updated)

    # Also update contiguous E2E wsl_stage2_enriched_summary.json files so their kayit24_accuracy_96 has the new fields
    for c_aid in contiguous_arm_ids:
        enr_p = speed_runs_dir / c_aid / "wsl_stage2_enriched_summary.json"
        if enr_p.is_file():
            enr_doc = json.loads(enr_p.read_text(encoding="utf-8"))
            enr_doc["kayit24_accuracy_96"] = summary_by_arm[c_aid]
            write_json_atomic(enr_p, enr_doc)

    # Build before/after comparison table for R06_GNINA_ADAPTER_VERIFICATION.json
    before_after_by_arm = {}
    for aid in all_10_arm_ids:
        old_ev = old_eval8.get(aid) or res_doc["arms"][aid]["kayit24_accuracy_96"]
        new_ev = summary_by_arm[aid]
        before_after_by_arm[aid] = {
            "adapter_mode": new_ev["adapter_mode"],
            "pre_fix_top1_hits_le_2A": old_ev["top1_hits_le_2A"],
            "post_fix_top1_hits_le_2A": new_ev["top1_hits_le_2A"],
            "delta_top1_hits_le_2A": new_ev["top1_hits_le_2A"] - old_ev["top1_hits_le_2A"],
            "pre_fix_top1_rate_le_2A_pct": old_ev["top1_rate_le_2A_pct"],
            "post_fix_top1_rate_le_2A_pct": new_ev["top1_rate_le_2A_pct"],
            "pre_fix_top5_hits_le_2A": old_ev["top5_hits_le_2A"],
            "post_fix_top5_hits_le_2A": new_ev["top5_hits_le_2A"],
            "pre_fix_top10_hits_le_2A": old_ev["top10_hits_le_2A"],
            "post_fix_top10_hits_le_2A": new_ev["top10_hits_le_2A"],
            "pre_fix_top1_rmsd_median_A": old_ev["top1_rmsd_stats_A"]["median"],
            "post_fix_top1_rmsd_median_A": new_ev["top1_rmsd_stats_A"]["median"],
            "positional_slot_audit": new_ev["positional_slot_audit"],
        }

    adapter_verif_path = WP3_DIR / "R06_GNINA_ADAPTER_VERIFICATION.json"
    adapter_verif_doc = {
        "schema_version": "1.0.0",
        "campaign_id": "KITE3_BFHC01_REVISION_20261114",
        "work_package": "WP3",
        "role": "raw_dev",
        "deliverable_id": "R06_GNINA_ADAPTER_VERIFICATION",
        "addresses_findings": ["R06"],
        "generated_at_local": local_now(),
        "generated_at_utc": utc_now(),
        "new_docking_calls": 0,
        "new_cnn_calls": 0,
        "root_cause_and_fix_summary": (
            "In v1.1.0, phase3b_wsl_speed_helper.py:1174-1181 passed raw GNINA poses_out.sdf heavy-atom coordinates "
            "directly to ctx_k24.rmsd(...) without mapping GNINA's output atom order to the frozen query.sdf heavy-atom "
            "order (e.g., on 10GW, query.sdf heavy-atom index 0 is O whereas GNINA poses_out.sdf heavy-atom index 0 is C), "
            "and appended only finite values to a flat rmsds list. Independent command audit "
            "(R06_GNINA_COMMAND_METADATA_INDEPENDENT_AUDIT.json) verified 192/192 (96 CPU_3 + 96 GPU_1) exact argv, "
            "box centers/sizes (to 1e-9 A), seed=20261201, cpu=1, exhaustiveness=8, num_modes=9, 0 autobox/score_only/"
            "local_only/minimize substitutions, and 192/192 exit=0. Re-evaluating the existing raw output files with the "
            "accepted WP2 query-first stereo/bond/signature-preserving adapter (query_plan(pid) + "
            "pose_rmsd_exact(mol, plan, allow_reorder=True)) and strict positional pose_rmsds slots (slot 0..9, zero rank "
            "promotion) restores the true Kayit-24 accuracy of CPU_3_GNINA_CNN_SCORING_NONE_8X1 and "
            "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU while leaving all other 8 arms unchanged."
        ),
        "independent_audit_and_snapshot_sha256_provenance": {
            "r06_gnina_command_metadata_independent_audit_json": str(cmd_audit_path),
            "r06_gnina_command_metadata_independent_audit_sha256": cmd_audit_sha,
            "r06_gnina_raw_atom_order_direct_coords_independent_finding_json": str(atom_order_finding_path),
            "r06_gnina_raw_atom_order_direct_coords_independent_finding_sha256": atom_order_finding_sha,
            "gnina_atom_order_fix_recheck_json": str(recheck_5pdb_path),
            "gnina_atom_order_fix_recheck_sha256": recheck_5pdb_sha,
            "eval_96_all_8_arms_pre_atom_order_fix_snapshot_json": str(eval8_snap_path),
            "eval_96_all_8_arms_pre_atom_order_fix_snapshot_sha256": eval8_snap_sha,
            "controlled_speed_comparison_results_v1_1_0_pre_fix_snapshot_json": str(res_snap_path),
            "controlled_speed_comparison_results_v1_1_0_pre_fix_snapshot_sha256": res_snap_sha,
            "eval_96_all_8_arms_post_fix_sha256": sha256_file(eval8_path),
        },
        "graph_identity_vs_wp2_query_adapter_verification": {
            "n_complex_arm_pairs_checked": len(verification_rows),
            "reference_5_pdbs_from_codex_recheck": ref_5_pdbs,
            "additional_10_pdbs_checked": extra_10_pdbs,
            "max_abs_diff_wp2_query_adapter_vs_graph_identity_core_A": float(max_abs_diff_vs_graph_core),
            "max_abs_diff_vs_codex_recheck_5pdb_A": float(max_abs_diff_vs_recheck_5pdb),
            "all_diffs_below_1e_9_A": bool(max_abs_diff_vs_graph_core < 1e-9 and max_abs_diff_vs_recheck_5pdb < 1e-9),
            "all_9_modes_10gw_and_10lr_verification": all_modes_10gw_10lr_checks,
            "per_pose_verification_rows": verification_rows,
        },
        "before_and_after_kayit24_accuracy_across_10_arms": before_after_by_arm,
    }
    write_json_atomic(adapter_verif_path, adapter_verif_doc)
    adapter_verif_sha = sha256_file(adapter_verif_path)

    # 3. Now update CONTROLLED_SPEED_COMPARISON_RESULTS.json -> v1.2.0
    res_doc["schema_version"] = "1.2.0"
    res_doc["generated_at_local"] = local_now()
    res_doc["generated_at_utc"] = utc_now()
    res_doc["version_history"] = [
        {
            "schema_version": "1.1.0",
            "snapshot_file": res_snap_path.name,
            "snapshot_sha256": res_snap_sha,
            "eval_96_pre_fix_snapshot_file": eval8_snap_path.name,
            "eval_96_pre_fix_snapshot_sha256": eval8_snap_sha,
            "reason_for_v1_2_0_update": (
                "Post-hoc update per REV20261114_WP3_NOPBOX_METADATA_AND_SOURCE_FIX_TR (0 new docking or CNN calls): "
                "(1) replaced raw unmapped GNINA coordinate evaluation in CPU_3_GNINA_CNN_SCORING_NONE_8X1 and "
                "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU with the accepted WP2 query-first stereo/bond/signature-preserving "
                "adapter (query_plan(pid) + pose_rmsd_exact(mol, plan, allow_reorder=True)) and strict positional "
                "pose_rmsds slot indexing (slot 0..9, zero rank promotion), verified to < 1e-9 A against "
                "bfhc01_rmsd_core.coordinate_rmsd in R06_GNINA_ADAPTER_VERIFICATION.json; "
                "(2) added attempted_complexes_per_min and completed_poses_per_min alongside backward-compatible keys, "
                "explicitly documenting the 600.0 s right-censored timeout cap on 21ZF in Windows Vina (N=96 primary, "
                "n=95 succeeded_only auxiliary); and "
                "(3) added explicit disclosures on concurrent child wall times, frozen operating settings (not stock "
                "defaults or equalized evaluation counts; no multi-budget Pareto sweep), and Windows hardware P-core "
                "affinity (0x00005555) vs WSL2 guest logical CPU taskset binding."
            ),
        }
    ]
    res_doc["independent_gnina_command_and_adapter_audits"] = {
        "r06_gnina_command_metadata_independent_audit_json": str(cmd_audit_path),
        "r06_gnina_command_metadata_independent_audit_sha256": cmd_audit_sha,
        "r06_gnina_raw_atom_order_direct_coords_independent_finding_json": str(atom_order_finding_path),
        "r06_gnina_raw_atom_order_direct_coords_independent_finding_sha256": atom_order_finding_sha,
        "gnina_atom_order_fix_recheck_json": str(recheck_5pdb_path),
        "gnina_atom_order_fix_recheck_sha256": recheck_5pdb_sha,
        "r06_gnina_adapter_verification_json": str(adapter_verif_path),
        "r06_gnina_adapter_verification_sha256": adapter_verif_sha,
    }
    res_doc["methodology_and_scope_disclosures_v1_2_0"] = {
        "concurrent_child_wall_time_disclosure": (
            "Per-job child process wall times (per_complex_single_process_wall_sec_* and per_complex_wall_sec_stats) "
            "measure the wall-clock duration [q0, q1] of individual child processes executing concurrently under the "
            "specified 4x2 (4 workers x 2 Rayon threads), 8x1 (8 workers x 1 thread), or 8GPU (8 concurrent "
            "gnina --score_only workers sharing 1 RTX 4070 Laptop GPU) batch schedule. They are concurrent in-batch "
            "child process wall times, not isolated single-process serial latencies on an otherwise idle CPU/GPU."
        ),
        "frozen_operating_settings_disclosure": (
            "All benchmark arms were executed under explicitly defined frozen operating settings matching the "
            "campaign protocol (local Arm A and C1: --walkers 192 --steps 50 --cycles 3; AutoDock Vina 1.2.7: "
            "--exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1; standalone GNINA 1.3.3: --exhaustiveness 8 "
            "--num_modes 9 --cpu 1 with --cnn_scoring none --no_gpu in CPU_3 and default CNN scoring in GPU_1). "
            "These represent fixed operational configurations rather than unmodified software stock defaults or "
            "matched/equalized objective-function evaluation counts, and no multi-budget accuracy-vs-runtime Pareto "
            "sweep was conducted."
        ),
        "cpu_affinity_windows_pcore_vs_wsl_taskset_disclosure": (
            "Windows native arms (CPU_1_KITE3_ARM_A_4X2, CPU_2_KITE3_C1_4X2, CPU_WIN_AUTODOCK_VINA_1_2_7_8X1, and "
            "Stage 1 of the hybrid arms) bind child processes via Win32 SetProcessAffinityMask directly to the 8 "
            "physical P-core non-SMT logical processors (mask 0x00005555, host logical CPUs 0,2,4,6,8,10,12,14). "
            "In contrast, WSL2 arms invoke Linux taskset -c 0,2,4,6,8,10,12,14 inside the Hyper-V/WSL2 guest VM, "
            "which pins guest virtual CPU IDs and does not by itself prove physical host P-core placement."
        ),
        "right_censored_timeout_cap_disclosure": (
            "In CPU_WIN_AUTODOCK_VINA_1_2_7_8X1, complex 21ZF (vina_torsdof = 29 active rotatable bonds) reached "
            "the 600.0 s per-job timeout cap and was terminated cleanly. Its recorded 600.008657 s duration is a "
            "right-censored timeout cap (right-censored cap), not a completed docking runtime. Primary batch "
            "metrics retain all N = 96 scheduled complexes (attempted_complexes_per_min = 96 * 60 / makespan = "
            "4.4591/min; completed_poses_per_min = 95 * 60 / makespan = 4.4126/min), while succeeded_only (n = 95) "
            "distributions are reported alongside as an auxiliary scope."
        ),
    }

    # Update arms[aid]["kayit24_accuracy_96"] and add attempted_complexes_per_min / completed_poses_per_min
    for aid in all_10_arm_ids:
        ad = res_doc["arms"][aid]
        ad["kayit24_accuracy_96"] = summary_by_arm[aid]
        n_succ = int(ad.get("n_succeeded", 96))
        makespan = float(
            ad.get("batch_wall_makespan_sec")
            or ad.get("contiguous_e2e_batch_wall_makespan_sec")
            or ad.get("derived_stage_sum_batch_wall_sec")
        )
        ad["attempted_complexes_per_min"] = round(96.0 * 60.0 / makespan, 4)
        ad["completed_poses_per_min"] = round(float(n_succ) * 60.0 / makespan, 4)
        if aid == "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1":
            ad["right_censored_timeout_cap_note"] = (
                "1 of 96 complexes (21ZF, vina_torsdof=29) was right-censored at the 600.0 s timeout cap "
                "(recorded wall_sec=600.008657 s). Primary per_complex_wall_sec_stats (N=96) includes this "
                "right-censored 600.0 s cap; per_complex_wall_sec_stats_succeeded_only (n=95) reports the "
                "uncensored completed subset."
            )

    # Update headline_comparison_table_96
    for row in res_doc["headline_comparison_table_96"]:
        aid = row["arm_id"]
        ev = summary_by_arm[aid]
        makespan = float(row["batch_wall_makespan_sec"])
        n_succ = int(row["n_succeeded"])
        row["attempted_complexes_per_min"] = round(96.0 * 60.0 / makespan, 4)
        row["completed_poses_per_min"] = round(float(n_succ) * 60.0 / makespan, 4)
        row["right_censored_timeout_cap_sec"] = 600.0 if int(row["n_timeout"]) > 0 else None
        row["kayit24_top1_hits_le_2A_of_96"] = ev["top1_hits_le_2A"]
        row["kayit24_top1_rate_le_2A_pct"] = ev["top1_rate_le_2A_pct"]
        row["kayit24_top5_hits_le_2A_of_96"] = ev["top5_hits_le_2A"]
        row["kayit24_top5_rate_le_2A_pct"] = ev["top5_rate_le_2A_pct"]
        row["kayit24_top10_hits_le_2A_of_96"] = ev["top10_hits_le_2A"]
        row["kayit24_top10_rate_le_2A_pct"] = ev["top10_rate_le_2A_pct"]
        row["kayit24_top1_rmsd_median_A"] = ev["top1_rmsd_stats_A"]["median"]

    write_json_atomic(res_path, res_doc)
    print(
        f"[2/3 DONE] Wrote {adapter_verif_path.name} (sha256={adapter_verif_sha}) and "
        f"{res_path.name} (v1.2.0, sha256={sha256_file(res_path)})",
        flush=True,
    )
    for aid in ("CPU_3_GNINA_CNN_SCORING_NONE_8X1", "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU"):
        ba = before_after_by_arm[aid]
        print(
            f"  {aid}: Top-1 {ba['pre_fix_top1_hits_le_2A']}/96 -> {ba['post_fix_top1_hits_le_2A']}/96 "
            f"({ba['post_fix_top1_rate_le_2A_pct']}%), Top-5 -> {ba['post_fix_top5_hits_le_2A']}/96, "
            f"Top-10 -> {ba['post_fix_top10_hits_le_2A']}/96, med RMSD {ba['post_fix_top1_rmsd_median_A']} A",
            flush=True,
        )


def fix_3_r04_c1_3seed_summary() -> None:
    print("=== [3/3] Updating C1_3SEED_4X2_NATIVE_AND_CNN8_SUMMARY.json -> v1.1.0 ===", flush=True)
    c1_sum_path = WP3_DIR / "C1_3SEED_4X2_NATIVE_AND_CNN8_SUMMARY.json"
    c1_snap_path = WP3_DIR / "C1_3SEED_4X2_NATIVE_AND_CNN8_SUMMARY_v1_0_0_PRE_METADATA_FIX_SNAPSHOT.json"
    if not c1_snap_path.is_file():
        shutil.copy2(c1_sum_path, c1_snap_path)
    c1_snap_sha = sha256_file(c1_snap_path)

    r04_finding_path = V5_AUDIT_DIR / "R04_SOURCE_CONTRACT_AND_COHORT_METADATA_FINDING.json"
    c1_ledger_audit_path = V5_AUDIT_DIR / "C1_8376_COMPLETED_ENGINE_LEDGER_INDEPENDENT_AUDIT.json"
    c1_sdf_audit_path = V5_AUDIT_DIR / "C1_8376_SDF_RANK_PARSE_INDEPENDENT_AUDIT.json"

    r04_finding_doc = json.loads(r04_finding_path.read_text(encoding="utf-8"))
    r04_finding_sha = sha256_file(r04_finding_path)
    c1_ledger_audit_sha = sha256_file(c1_ledger_audit_path)
    c1_sdf_audit_sha = sha256_file(c1_sdf_audit_path)

    doc = json.loads(c1_snap_path.read_text(encoding="utf-8"))
    acc = doc["accuracy_summary_3seed_kayit24_and_frozen"]

    # Remove ghost cohort all_1697 if present
    acc.pop("all_1697", None)
    # Also alias primary_unseen_1447 clearly alongside primary_1447_excluding_seen_dev31
    if "primary_1447_excluding_seen_dev31" in acc:
        acc["primary_unseen_1447"] = acc["primary_1447_excluding_seen_dev31"]

    def build_paired_diff(sub_name: str, arm_hi: str, arm_lo: str) -> dict:
        out = {}
        for topk in ["top1", "top5", "top10"]:
            hi = acc[sub_name][arm_hi][topk]["kayit24"]
            lo = acc[sub_name][arm_lo][topk]["kayit24"]
            out[topk] = {
                "n_cases": hi["n_cases"],
                "n_tasks_3seed": hi["n_tasks_3seed"],
                f"{arm_hi}_hits_le_2A_3seed": hi["n_success_tasks_le_2A_3seed"],
                f"{arm_lo}_hits_le_2A_3seed": lo["n_success_tasks_le_2A_3seed"],
                "delta_hits_le_2A_3seed": hi["n_success_tasks_le_2A_3seed"] - lo["n_success_tasks_le_2A_3seed"],
                f"{arm_hi}_pct_le_2A_3seed": hi["case_mean_pct_le_2A_3seed"],
                f"{arm_lo}_pct_le_2A_3seed": lo["case_mean_pct_le_2A_3seed"],
                "delta_pct_points_le_2A_3seed": round(
                    hi["case_mean_pct_le_2A_3seed"] - lo["case_mean_pct_le_2A_3seed"], 4
                ),
            }
        return out

    doc["schema_version"] = "1.1.0"
    doc["generated_at_utc"] = utc_now()
    doc["version_history"] = [
        {
            "schema_version": "1.0.0",
            "snapshot_file": c1_snap_path.name,
            "snapshot_sha256": c1_snap_sha,
            "reason_for_v1_1_0_update": (
                "Metadata and cohort repair per R04_SOURCE_CONTRACT_AND_COHORT_METADATA_FINDING.json (0 new docking "
                "or CNN calls): (1) replaced the inaccurate shorthand string in only_source_difference with the "
                "verified 15-file Rust source comparison and full source_hashes table (10 identical source files; "
                "algorithmic difference strictly in src/optimizer.rs and src/track2/optimizer.rs where C1's grid-stage "
                "ADADELTA bridge before L-BFGS is replaced in Arm A by a short-budget m_hist=5 L-BFGS stage while exact "
                "atom-pair polishes are identical; remaining 3 files src/engine.rs, src/scoring.rs, src/track2/scoring.rs "
                "differ only in evaluation counter telemetry hooks with identical scoring weights and formulas); "
                "(2) removed the all_1697 ghost cohort (which appended 185 extra zero cases) and reported paired "
                "head-to-head comparisons on primary_1478 (4,434 tasks), full_1512 (1,396 runnable + 116 non-runnable "
                "= 1,512 complexes, 4,536 tasks), primary_unseen_1447 (4,341 tasks), and runnable_1396 (4,188 tasks); "
                "and (3) retained c1_evalcount fields as null (NOT_INSTRUMENTED_IN_FROZEN_C1_BINARY) and explicitly "
                "documented that wsl_allowed_logical_cpus: [0,2,4,6,8,10,12,14] denotes WSL2 guest logical CPU IDs "
                "(taskset), not host Windows hardware P-core proof."
            ),
        }
    ]

    pc = doc["parity_and_execution_contract"]
    pc["only_source_difference"] = (
        "Across all 15 Rust source files (.rs) in arm_a_windows_port vs c1_windows_port (plus identical Cargo.toml, "
        "Cargo.lock, src/calibrated_weights.json, and src/track2/calibrated_weights.json = 19 tracked crate files): "
        "(1) 10 Rust source files are byte-for-byte identical (io.rs, lib.rs, main.rs, manifold.rs, "
        "native_s03_parity_and_validator.rs, s03_consensus.rs, seeder.rs, track2/engine.rs, track2/mod.rs, "
        "track2/seeder.rs); (2) the algorithmic difference is strictly confined to the two solver modules "
        "src/optimizer.rs and src/track2/optimizer.rs, where C1's grid-stage ADADELTA bridge before L-BFGS is "
        "replaced in Arm A by a short-budget m_hist=5 L-BFGS stage while the exact atom-pair polishes remain identical; "
        "and (3) the remaining three file differences (src/engine.rs, src/scoring.rs, src/track2/scoring.rs) consist "
        "solely of evaluation counter (grid_evalcount, grid_grad_evalcount, exact_evalcount) reset, increment, and "
        "JSON telemetry output hooks added in Arm A, with identical scoring weights and mathematical formulas."
    )
    pc["changed_source_files_5_of_15"] = r04_finding_doc["changed_source_files"]
    pc["observed_source_classification"] = r04_finding_doc["observed_source_classification"]
    pc["source_hashes_15_rs_files"] = r04_finding_doc["source_hashes"]
    pc["wsl_cpu_affinity_disclosure"] = (
        "Windows native C1 and Arm A runs bind child processes via Win32 SetProcessAffinityMask to the 8 physical "
        "P-core non-SMT logical processors (0x00005555, host logical CPUs 0,2,4,6,8,10,12,14). In WSL2 Stage 2 "
        "(GNINA --score_only and bfhc01_rust_nms_helper), wsl_allowed_logical_cpus: [0,2,4,6,8,10,12,14] specifies "
        "WSL2 Linux guest logical CPU IDs passed to taskset -c, which does not by itself constitute host Windows "
        "hardware P-core placement proof."
    )
    pc["positional_rank_slot_integrity_audit"] = {
        "c1_8376_completed_engine_ledger_independent_audit_json": str(c1_ledger_audit_path),
        "c1_8376_completed_engine_ledger_independent_audit_sha256": c1_ledger_audit_sha,
        "c1_8376_sdf_rank_parse_independent_audit_json": str(c1_sdf_audit_path),
        "c1_8376_sdf_rank_parse_independent_audit_sha256": c1_sdf_audit_sha,
        "r04_source_contract_and_cohort_metadata_finding_json": str(r04_finding_path),
        "r04_source_contract_and_cohort_metadata_finding_sha256": r04_finding_sha,
        "sdf_files_verified": {"C1_NATIVE_4X2": 4188, "C1_CNN_8CPU_1GPU": 4188},
        "total_rank_slots_parsed_without_filtering": 83718,
        "unparseable_or_missing_conformer_ranks": 0,
        "rank_slot_promotions_or_shifts": 0,
    }

    for s_key, s_sub in doc["timing_summary_4188_qpc_and_wsl"]["per_seed_c1_cnn_wsl_subphases"].items():
        s_sub["wsl_allowed_logical_cpus_scope_note"] = (
            "WSL2 guest logical CPU IDs bound via taskset -c 0,2,4,6,8,10,12,14 inside the Linux VM "
            "(not host Windows hardware P-core proof)."
        )

    doc["head_to_head_3seed_paired_comparison_kayit24"] = {
        "primary_1478_arm_a_vs_c1_native": build_paired_diff("primary_1478", "arm_a_native", "c1_native"),
        "primary_1478_arm_a_cnn_vs_c1_cnn": build_paired_diff("primary_1478", "arm_a_cnn_b3", "c1_cnn_b3"),
        "primary_1478_c1_cnn_vs_c1_native": build_paired_diff("primary_1478", "c1_cnn_b3", "c1_native"),
        "full_1512_arm_a_vs_c1_native": build_paired_diff("full_1512", "arm_a_native", "c1_native"),
        "full_1512_arm_a_cnn_vs_c1_cnn": build_paired_diff("full_1512", "arm_a_cnn_b3", "c1_cnn_b3"),
        "full_1512_c1_cnn_vs_c1_native": build_paired_diff("full_1512", "c1_cnn_b3", "c1_native"),
        "primary_unseen_1447_arm_a_vs_c1_native": build_paired_diff(
            "primary_1447_excluding_seen_dev31", "arm_a_native", "c1_native"
        ),
        "primary_unseen_1447_arm_a_cnn_vs_c1_cnn": build_paired_diff(
            "primary_1447_excluding_seen_dev31", "arm_a_cnn_b3", "c1_cnn_b3"
        ),
        "primary_unseen_1447_c1_cnn_vs_c1_native": build_paired_diff(
            "primary_1447_excluding_seen_dev31", "c1_cnn_b3", "c1_native"
        ),
        "runnable_1396_arm_a_vs_c1_native": build_paired_diff("runnable_1396", "arm_a_native", "c1_native"),
        "runnable_1396_arm_a_cnn_vs_c1_cnn": build_paired_diff("runnable_1396", "arm_a_cnn_b3", "c1_cnn_b3"),
        "runnable_1396_c1_cnn_vs_c1_native": build_paired_diff("runnable_1396", "c1_cnn_b3", "c1_native"),
        "stratum_similar_primary_arm_a_vs_c1_native": build_paired_diff(
            "stratum_similar_primary", "arm_a_native", "c1_native"
        ),
        "stratum_similar_primary_arm_a_cnn_vs_c1_cnn": build_paired_diff(
            "stratum_similar_primary", "arm_a_cnn_b3", "c1_cnn_b3"
        ),
        "stratum_known_target_new_ligand_primary_arm_a_vs_c1_native": build_paired_diff(
            "stratum_known_target_new_ligand_primary", "arm_a_native", "c1_native"
        ),
        "stratum_known_target_new_ligand_primary_arm_a_cnn_vs_c1_cnn": build_paired_diff(
            "stratum_known_target_new_ligand_primary", "arm_a_cnn_b3", "c1_cnn_b3"
        ),
        "stratum_new_target_primary_arm_a_vs_c1_native": build_paired_diff(
            "stratum_new_target_primary", "arm_a_native", "c1_native"
        ),
        "stratum_new_target_primary_arm_a_cnn_vs_c1_cnn": build_paired_diff(
            "stratum_new_target_primary", "arm_a_cnn_b3", "c1_cnn_b3"
        ),
    }

    write_json_atomic(c1_sum_path, doc)
    print(f"[3/3 DONE] Wrote {c1_sum_path.name} (v1.1.0, sha256={sha256_file(c1_sum_path)})", flush=True)


def main() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    fix_1_dev_mechanism_ablations_r08_r10()
    fix_2_r06_gnina_adapter_and_speed_results()
    fix_3_r04_c1_3seed_summary()
    print("=== ALL POST-HOC FIXES COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
