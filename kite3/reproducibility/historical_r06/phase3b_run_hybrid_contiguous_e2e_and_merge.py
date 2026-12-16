#!/usr/bin/env python3
"""
WP3 (`raw_dev`) Stage 3B Complementary Step (`REV20261114_WP3_HYBRID_CONTIGUOUS_E2E_AND_STAGE_SUM_LABELS_TR.md`):
1. Runs two true contiguous end-to-end 96-complex hybrid runs under the same quiet-machine lock
   (`0x00005555` 8 P-cores + 8 GPU, seed `20261201`):
   - `HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8`
   - `HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8`
   each measured with a single unbroken outer Windows QPC timer `[qpc_e2e_start, qpc_e2e_end]`
   spanning Stage 1 (`96` native `4x2`) -> WSL `prepare-and-verify` -> `8 GPU` `gnina --score_only` -> `select-b3`
   (`96/96` `b3_poses_top10.sdf` written to disk).
2. Logs all `192` native + `192` `gnina --score_only` calls in `attempt_ledger_stage3b_hybrid_contiguous_e2e.jsonl`.
3. Relabels `HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU` and `HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU`
   honestly as `DERIVED_SUM_OF_SEPARATELY_TIMED_STAGES` (`derived_stage_sum_batch_wall_sec`,
   `derived_per_complex_native_plus_gnina_wall_sec_excluding_pool_prep_and_b3`) and merges everything into
   `CONTROLLED_SPEED_COMPARISON_RESULTS.json` (`schema_version = "1.1.0"`).
"""
from __future__ import annotations

import concurrent.futures
import ctypes
from ctypes import wintypes
import datetime as dt
import hashlib
import json
import math
import os
import queue
import statistics
import subprocess
import threading
import time
from pathlib import Path

WP3_DIR = Path(__file__).resolve().parent
CAMPAIGN_DIR = WP3_DIR.parent
REPO_DIR = CAMPAIGN_DIR.parent

SPEED_PLAN_JSON = WP3_DIR / "SPEED_BENCHMARK_FROZEN_PLAN.json"
QUIET_VERIFY_JSON = WP3_DIR / "QUIET_MACHINE_VERIFICATION_STAGE3B.json"
RESULTS_JSON = WP3_DIR / "CONTROLLED_SPEED_COMPARISON_RESULTS.json"
SPEED_RUNS_DIR = WP3_DIR / "speed_runs"
CONTIGUOUS_LEDGER_JSONL = WP3_DIR / "attempt_ledger_stage3b_hybrid_contiguous_e2e.jsonl"

WSL_E2E_HELPER_WIN = WP3_DIR / "phase3b_wsl_hybrid_contiguous_e2e_helper.py"
WSL_E2E_HELPER_WSL = (
    "/opt/projects/DOCKING_ALGORITHM_PROJECT/"
    "KITE3_BFHC01_REVISION_20261114/03_wp3_raw_dev_numerical_c1a_and_speed/phase3b_wsl_hybrid_contiguous_e2e_helper.py"
)

PCORE_UNION_MASK = 0x00005555
LANES_4X2 = [
    ("lane0_cpu0_2", 0x0005, [0, 2]),
    ("lane1_cpu4_6", 0x0050, [4, 6]),
    ("lane2_cpu8_10", 0x0500, [8, 10]),
    ("lane3_cpu12_14", 0x5000, [12, 14]),
]

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.GetProcessAffinityMask.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_size_t),
]
kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
kernel32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
kernel32.SetThreadExecutionState.restype = wintypes.DWORD
kernel32.QueryPerformanceCounter.argtypes = [ctypes.POINTER(ctypes.c_int64)]
kernel32.QueryPerformanceCounter.restype = wintypes.BOOL
kernel32.QueryPerformanceFrequency.argtypes = [ctypes.POINTER(ctypes.c_int64)]
kernel32.QueryPerformanceFrequency.restype = wintypes.BOOL


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


kernel32.GetProcessTimes.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(FILETIME),
    ctypes.POINTER(FILETIME),
    ctypes.POINTER(FILETIME),
    ctypes.POINTER(FILETIME),
]
kernel32.GetProcessTimes.restype = wintypes.BOOL


def filetime_to_sec(ft: FILETIME) -> float:
    return ((int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)) * 1e-7


def get_process_cpu_times(handle: int) -> tuple[float, float, float]:
    c_ft = FILETIME()
    e_ft = FILETIME()
    k_ft = FILETIME()
    u_ft = FILETIME()
    if not kernel32.GetProcessTimes(
        wintypes.HANDLE(handle),
        ctypes.byref(c_ft),
        ctypes.byref(e_ft),
        ctypes.byref(k_ft),
        ctypes.byref(u_ft),
    ):
        return 0.0, 0.0, 0.0
    u_s = filetime_to_sec(u_ft)
    k_s = filetime_to_sec(k_ft)
    return round(u_s, 6), round(k_s, 6), round(u_s + k_s, 6)


def qpc_ticks() -> int:
    val = ctypes.c_int64()
    kernel32.QueryPerformanceCounter(ctypes.byref(val))
    return int(val.value)


def qpc_freq() -> int:
    val = ctypes.c_int64()
    kernel32.QueryPerformanceFrequency(ctypes.byref(val))
    return int(val.value)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def local_now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def win_to_wsl_path(p: Path | str) -> str:
    s = str(p).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def write_json_atomic(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def percentile_linear(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_dist_stats(vals: list[float]) -> dict:
    s = sorted(float(x) for x in vals)
    n = len(s)
    if n == 0:
        return {
            "n": 0,
            "sum": 0.0,
            "mean": 0.0,
            "sd": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "iqr": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    q25 = percentile_linear(s, 25.0)
    q75 = percentile_linear(s, 75.0)
    return {
        "n": n,
        "sum": round(sum(s), 6),
        "mean": round(statistics.mean(s), 6),
        "sd": round(statistics.stdev(s), 6) if n > 1 else 0.0,
        "median": round(percentile_linear(s, 50.0), 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
        "p90": round(percentile_linear(s, 90.0), 6),
        "p95": round(percentile_linear(s, 95.0), 6),
        "min": round(s[0], 6),
        "max": round(s[-1], 6),
    }


def precreate_contiguous_hybrid_dirs_and_spec(hybrid_arm: str, cases_96: list[dict]) -> Path:
    out_hybrid_dir = SPEED_RUNS_DIR / hybrid_arm
    s1_dir = out_hybrid_dir / "stage1_native"
    s2_dir = out_hybrid_dir / "stage2_cnn"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    job_specs = []
    for c in cases_96:
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        j1 = s1_dir / f"{pdb_id}_s{seed}"
        j2 = s2_dir / f"{pdb_id}_s{seed}"
        j1.mkdir(parents=True, exist_ok=True)
        j2.mkdir(parents=True, exist_ok=True)
        job_specs.append(
            {
                "job_id": f"{pdb_id}_s{seed}",
                "benchmark_index_1based": c["benchmark_index_1based"],
                "complex_id": pdb_id,
                "stratum_primary_cov05": c["stratum_primary_cov05"],
                "seed": seed,
                "arm_id": hybrid_arm,
                "receptor_pdb_wsl": c["inputs_wsl"]["receptor_pdb"],
                "query_sdf_path": c["inputs_wsl"]["query_sdf"],
                "trace_json_path": win_to_wsl_path(j1 / "pre_nms_trace.json"),
                "native_top10_sdf_path": win_to_wsl_path(j1 / "poses_top10.sdf"),
                "out_job_dir": win_to_wsl_path(j2),
            }
        )
    jobs_spec_path = out_hybrid_dir / "jobs_spec_96.json"
    write_json_atomic(jobs_spec_path, job_specs)
    return out_hybrid_dir


def run_contiguous_hybrid_e2e(
    hybrid_arm: str,
    candidate_id: str,
    binary_win: Path,
    expected_sha: str,
    cases_96: list[dict],
) -> tuple[dict, list[dict]]:
    actual_sha = sha256_file(binary_win)
    if actual_sha != expected_sha:
        raise RuntimeError(f"{hybrid_arm} SHA-256 mismatch: {actual_sha} != {expected_sha}")

    out_hybrid_dir = precreate_contiguous_hybrid_dirs_and_spec(hybrid_arm, cases_96)
    s1_dir = out_hybrid_dir / "stage1_native"

    lane_q: queue.Queue[tuple[str, int, list[int]]] = queue.Queue()
    for lane in LANES_4X2:
        lane_q.put(lane)

    freq = qpc_freq()

    # =========================================================================
    # OPEN UNBROKEN OUTER WINDOWS QPC TIMER `[qpc_e2e_start, qpc_e2e_end]`
    # =========================================================================
    qpc_e2e_start = qpc_ticks()
    e2e_started_utc = utc_now()
    qpc_s1_start = qpc_e2e_start

    def run_one_native(c: dict) -> dict:
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        job_dir = s1_dir / f"{pdb_id}_s{seed}"
        sdf_p = job_dir / "poses_top10.sdf"
        res_f64_p = job_dir / "docking_result.json"
        trace_p = job_dir / "pre_nms_trace.json"
        stdout_p = job_dir / "raw_stdout.txt"
        stderr_p = job_dir / "raw_stderr.txt"

        lane_name, lane_mask, lane_cpus = lane_q.get()
        try:
            env = os.environ.copy()
            env["RAYON_NUM_THREADS"] = "2"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"

            cmd = [
                str(binary_win),
                "--receptor",
                c["inputs_win"]["receptor_pdb"],
                "--ligand",
                c["inputs_win"]["query_sdf"],
                "--box",
                c["inputs_win"]["box_json"],
                "--out",
                str(sdf_p),
                "--json",
                str(res_f64_p),
                "--trace-out",
                str(trace_p),
                "--seed",
                str(seed),
                "--ensemble-mode",
                "strategy-b",
                "--selector-mode",
                "r8_tor_minus3_eclipsed_brake_trace",
                "--tor-prior-alpha",
                "-3.0",
                "--eclipsed-rotor-beta",
                "6.0",
                "--eclipsed-rotor-tau",
                "1.0",
                "--s03-beta",
                "0.0",
                "--s03-delta",
                "1.50",
                "--walkers",
                "192",
                "--steps",
                "50",
                "--cycles",
                "3",
            ]

            q0 = qpc_ticks()
            j_start_utc = utc_now()
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            set_ok = bool(
                kernel32.SetProcessAffinityMask(wintypes.HANDLE(int(proc._handle)), ctypes.c_size_t(lane_mask))
            )
            p_mask = ctypes.c_size_t(0)
            s_mask = ctypes.c_size_t(0)
            kernel32.GetProcessAffinityMask(
                wintypes.HANDLE(int(proc._handle)), ctypes.byref(p_mask), ctypes.byref(s_mask)
            )
            obs_mask = int(p_mask.value)
            timed_out = False
            try:
                stdout_txt, stderr_txt = proc.communicate(timeout=600)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                stdout_txt, stderr_txt = proc.communicate()
            u_sec, k_sec, cpu_tot = get_process_cpu_times(int(proc._handle))
            q1 = qpc_ticks()
            j_end_utc = utc_now()
            wall_sec = round((q1 - q0) / float(freq), 6)

            stdout_p.write_text(stdout_txt or "", encoding="utf-8")
            stderr_p.write_text(stderr_txt or "", encoding="utf-8")

            status = (
                "TIMEOUT"
                if timed_out
                else (
                    "SUCCEEDED"
                    if (proc.returncode == 0 and sdf_p.is_file() and res_f64_p.is_file() and trace_p.is_file())
                    else "FAILED"
                )
            )
            return {
                "benchmark_index_1based": c["benchmark_index_1based"],
                "pdb_id": pdb_id,
                "stratum_primary_cov05": c["stratum_primary_cov05"],
                "seed": seed,
                "lane_name": lane_name,
                "lane_affinity_mask_hex": f"0x{lane_mask:04x}",
                "observed_child_affinity_mask_hex": f"0x{obs_mask:04x}",
                "child_affinity_verified": set_ok and (obs_mask == lane_mask),
                "lane_logical_cpus": lane_cpus,
                "status": status,
                "exit_code": proc.returncode,
                "timed_out": timed_out,
                "started_utc": j_start_utc,
                "finished_utc": j_end_utc,
                "wall_sec": wall_sec,
                "cpu_user_sec": u_sec,
                "cpu_kernel_sec": k_sec,
                "cpu_total_sec": cpu_tot,
                "cmd": cmd,
                "error_tail": (stderr_txt or stdout_txt or "")[-300:] if status != "SUCCEEDED" else None,
            }
        finally:
            lane_q.put((lane_name, lane_mask, lane_cpus))

    s1_raw_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one_native, c) for c in cases_96]
        for fut in concurrent.futures.as_completed(futs):
            s1_raw_jobs.append(fut.result())

    qpc_s1_end = qpc_ticks()
    s1_finished_utc = utc_now()

    failed_s1 = [r for r in s1_raw_jobs if r["status"] != "SUCCEEDED"]
    if failed_s1:
        with CONTIGUOUS_LEDGER_JSONL.open("a", encoding="utf-8") as lf:
            for r in s1_raw_jobs:
                lf.write(
                    json.dumps(
                        {"stage": "STAGE3B_HYBRID_CONTIGUOUS_E2E_STAGE1_NATIVE", "arm_id": hybrid_arm, **r},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        raise RuntimeError(f"Stage 1 failed in {hybrid_arm}: {failed_s1[0]}")

    # Immediately launch WSL Stage 2 (`prepare-and-verify` -> 8 GPU `gnina --score_only` -> `select-b3`)
    qpc_s2_start = qpc_ticks()
    s2_outer_started_utc = utc_now()
    wsl_cmd = [
        "wsl",
        "-e",
        "/home/user/kite2_wsl/eval_venv/bin/python",
        WSL_E2E_HELPER_WSL,
        "run-contiguous-stage2",
        "--hybrid-arm",
        hybrid_arm,
    ]
    s2_proc = subprocess.run(wsl_cmd, check=False)
    qpc_e2e_end = qpc_ticks()
    qpc_s2_end = qpc_e2e_end
    e2e_finished_utc = utc_now()
    # =========================================================================
    # CLOSE UNBROKEN OUTER WINDOWS QPC TIMER `[qpc_e2e_start, qpc_e2e_end]`
    # =========================================================================

    if s2_proc.returncode != 0:
        raise RuntimeError(f"WSL contiguous Stage 2 failed on {hybrid_arm} (rc={s2_proc.returncode})")

    contiguous_e2e_sec = round((qpc_e2e_end - qpc_e2e_start) / float(freq), 6)
    stage1_native_qpc_sec = round((qpc_s1_end - qpc_s1_start) / float(freq), 6)
    stage2_outer_qpc_sec = round((qpc_s2_end - qpc_s2_start) / float(freq), 6)

    # Post-timer parsing & SHA-256 enrichment of Stage 1 native jobs
    s1_raw_jobs.sort(key=lambda r: r["benchmark_index_1based"])
    for r in s1_raw_jobs:
        pdb_id = r["pdb_id"]
        seed = int(r["seed"])
        job_dir = s1_dir / f"{pdb_id}_s{seed}"
        sdf_p = job_dir / "poses_top10.sdf"
        res_f64_p = job_dir / "docking_result.json"
        trace_p = job_dir / "pre_nms_trace.json"
        res_f64 = json.loads(res_f64_p.read_text(encoding="utf-8"))
        diag_obj = res_f64.get("diagnostics") or {}
        st_ms = res_f64.get("stage_timings_ms") or diag_obj.get("stage_timings_ms") or {}
        tr_doc = json.loads(trace_p.read_text(encoding="utf-8"))
        cands_list = tr_doc.get("pre_nms_candidates") or []
        r["internal_elapsed_sec"] = round(float(res_f64.get("elapsed_seconds", 0.0)), 6)
        if candidate_id == "C1":
            r["evalcount_availability"] = "NOT_INSTRUMENTED_IN_FROZEN_C1_BINARY"
            r["grid_evalcount"] = None
            r["grid_grad_evalcount"] = None
            r["exact_evalcount"] = None
        else:
            r["evalcount_availability"] = "INSTRUMENTED_AND_MEASURED"
            r["grid_evalcount"] = int(res_f64.get("grid_evalcount", st_ms.get("grid_evalcount", 0)))
            r["grid_grad_evalcount"] = int(res_f64.get("grid_grad_evalcount", st_ms.get("grid_grad_evalcount", 0)))
            r["exact_evalcount"] = int(res_f64.get("exact_evalcount", st_ms.get("exact_evalcount", 0)))
        r["pre_nms_candidate_count"] = len(cands_list)
        r["poses_top10_sdf_win"] = str(sdf_p)
        r["poses_top10_sdf_sha256"] = sha256_file(sdf_p)
        r["pre_nms_trace_json_win"] = str(trace_p)
        r["pre_nms_trace_json_sha256"] = sha256_file(trace_p)
        r["pre_selector_union_pool_sha256"] = tr_doc.get("pre_selector_union_pool_sha256")

    e2e_header = {
        "arm_id": hybrid_arm,
        "candidate_id": candidate_id,
        "measurement_scope": "CONTIGUOUS_END_TO_END_BATCH_OBSERVATION",
        "binary_path_win": str(binary_win),
        "binary_sha256": actual_sha,
        "schedule": "4x2_PCORES_0x00005555_THEN_WSL_PREP_8GPU_GNINA_SCORE_ONLY_AND_B3_SELECT",
        "e2e_started_utc": e2e_started_utc,
        "e2e_finished_utc": e2e_finished_utc,
        "stage1_finished_utc": s1_finished_utc,
        "stage2_outer_started_utc": s2_outer_started_utc,
        "qpc_e2e_start_ticks": qpc_e2e_start,
        "qpc_s1_end_ticks": qpc_s1_end,
        "qpc_s2_start_ticks": qpc_s2_start,
        "qpc_e2e_end_ticks": qpc_e2e_end,
        "qpc_freq_hz": freq,
        "contiguous_e2e_batch_wall_makespan_sec": contiguous_e2e_sec,
        "batch_wall_makespan_sec": contiguous_e2e_sec,
        "amortized_sec_per_complex": round(contiguous_e2e_sec / 96.0, 6),
        "throughput_complexes_per_min": round(96.0 * 60.0 / contiguous_e2e_sec, 4),
        "stage1_native_qpc_sec": stage1_native_qpc_sec,
        "stage2_outer_qpc_sec": stage2_outer_qpc_sec,
    }
    write_json_atomic(out_hybrid_dir / "contiguous_e2e_stage1_and_outer_qpc.json", {**e2e_header, "stage1_jobs": s1_raw_jobs})
    print(
        f"[{hybrid_arm} CONTIGUOUS E2E DONE] e2e_makespan={contiguous_e2e_sec:.2f}s "
        f"(amortized={contiguous_e2e_sec/96.0:.3f}s/complex, {96.0*60.0/contiguous_e2e_sec:.2f}/min) | "
        f"stage1_qpc={stage1_native_qpc_sec:.2f}s, stage2_outer_qpc={stage2_outer_qpc_sec:.2f}s",
        flush=True,
    )
    return e2e_header, s1_raw_jobs


def main() -> None:
    raw_helper = WSL_E2E_HELPER_WIN.read_bytes().replace(b"\r\n", b"\n")
    WSL_E2E_HELPER_WIN.write_bytes(raw_helper)

    plan = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
    cases_96 = plan["cases_96"]
    assert len(cases_96) == 96

    # Preserve Attempt 1 of HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8 (where Stage 1 ran before /tmp wipe)
    att1_hyb1_src = SPEED_RUNS_DIR / "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8"
    att1_hyb1_dst = SPEED_RUNS_DIR / "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8_attempt1_stage1_only"
    if att1_hyb1_src.exists() and not (att1_hyb1_src / "wsl_stage2_enriched_summary.json").is_file():
        if not att1_hyb1_dst.exists():
            att1_hyb1_src.rename(att1_hyb1_dst)
            print(f"Preserved Attempt 1 Stage 1 dir as {att1_hyb1_dst.name}", flush=True)

    # Stage WSL Rust helper onto persistent ext4 path before any contiguous timer starts
    subprocess.run(
        [
            "wsl",
            "-e",
            "/home/user/kite2_wsl/eval_venv/bin/python",
            WSL_E2E_HELPER_WSL,
            "stage-binaries",
        ],
        check=True,
    )

    h_proc = kernel32.GetCurrentProcess()
    orig_p_mask = ctypes.c_size_t(0)
    orig_s_mask = ctypes.c_size_t(0)
    kernel32.GetProcessAffinityMask(h_proc, ctypes.byref(orig_p_mask), ctypes.byref(orig_s_mask))

    kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    kernel32.SetProcessAffinityMask(h_proc, ctypes.c_size_t(PCORE_UNION_MASK))
    obs_p_mask = ctypes.c_size_t(0)
    kernel32.GetProcessAffinityMask(h_proc, ctypes.byref(obs_p_mask), ctypes.byref(orig_s_mask))
    if int(obs_p_mask.value) != PCORE_UNION_MASK:
        raise RuntimeError(f"Failed to pin parent process to 0x00005555: got 0x{int(obs_p_mask.value):08x}")

    try:
        arm_a_bin = Path(plan["benchmark_arms"]["CPU_1_KITE3_ARM_A_4X2"]["binary_path_win"])
        arm_a_sha = plan["benchmark_arms"]["CPU_1_KITE3_ARM_A_4X2"]["binary_sha256"]
        c1_bin = Path(plan["benchmark_arms"]["CPU_2_KITE3_C1_4X2"]["binary_path_win"])
        c1_sha = plan["benchmark_arms"]["CPU_2_KITE3_C1_4X2"]["binary_sha256"]

        print("=== [CONTIGUOUS E2E 1/2] Running HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8 ===", flush=True)
        e2e_hyb1_hdr, s1_hyb1_jobs = run_contiguous_hybrid_e2e(
            "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8",
            "Arm_A",
            arm_a_bin,
            arm_a_sha,
            cases_96,
        )

        print("=== [CONTIGUOUS E2E 2/2] Running HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8 ===", flush=True)
        e2e_hyb2_hdr, s1_hyb2_jobs = run_contiguous_hybrid_e2e(
            "HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8",
            "C1",
            c1_bin,
            c1_sha,
            cases_96,
        )
    finally:
        kernel32.SetProcessAffinityMask(h_proc, orig_p_mask)
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)

    # Post-timer evaluation in WSL
    print("=== Running Post-Timer Kayit-24 & Parity Evaluation for Contiguous Hybrids ===", flush=True)
    subprocess.run(
        [
            "wsl",
            "-e",
            "/home/user/kite2_wsl/eval_venv/bin/python",
            WSL_E2E_HELPER_WSL,
            "post-evaluate-contiguous-hybrids",
        ],
        check=True,
    )

    s2_hyb1_enr = json.loads(
        (SPEED_RUNS_DIR / "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8" / "wsl_stage2_enriched_summary.json").read_text(
            encoding="utf-8"
        )
    )
    s2_hyb2_enr = json.loads(
        (SPEED_RUNS_DIR / "HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8" / "wsl_stage2_enriched_summary.json").read_text(
            encoding="utf-8"
        )
    )

    # Write `attempt_ledger_stage3b_hybrid_contiguous_e2e.jsonl` (including Attempt 1 Stage 1 + final 192 native + 192 gnina calls)
    ledger_rows = []
    if att1_hyb1_dst.is_dir():
        for c in cases_96:
            pid = c["pdb_id"]
            jd = att1_hyb1_dst / "stage1_native" / f"{pid}_s20261201"
            sdf_f = jd / "poses_top10.sdf"
            if sdf_f.is_file():
                ledger_rows.append(
                    {
                        "stage": "STAGE3B_HYBRID_CONTIGUOUS_E2E_ATTEMPT1_STAGE1_BEFORE_WSL_TMPFS_FIX",
                        "arm_id": "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8",
                        "attempt_index": 1,
                        "benchmark_index_1based": c["benchmark_index_1based"],
                        "pdb_id": pid,
                        "seed": 20261201,
                        "status": "SUCCEEDED",
                        "exit_code": 0,
                        "poses_top10_sdf_win": str(sdf_f),
                        "poses_top10_sdf_sha256": sha256_file(sdf_f),
                        "note": "Stage 1 native succeeded in task-3495 Attempt 1 before WSL /tmp/wp3_speed_bfhc01_rust_nms_helper was wiped by WSL idle shutdown; fixed by staging helper to /home/user/kite2_wsl/bin/bfhc01_rust_nms_helper.",
                    }
                )
    for arm_name, s1_jobs, s2_enr in [
        ("HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8", s1_hyb1_jobs, s2_hyb1_enr),
        ("HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8", s1_hyb2_jobs, s2_hyb2_enr),
    ]:
        for j in s1_jobs:
            ledger_rows.append(
                {
                    "stage": "STAGE3B_HYBRID_CONTIGUOUS_E2E_STAGE1_NATIVE",
                    "arm_id": arm_name,
                    **j,
                }
            )
        for j in s2_enr["jobs"]:
            ledger_rows.append(
                {
                    "stage": "STAGE3B_HYBRID_CONTIGUOUS_E2E_STAGE2_GNINA_SCORE_ONLY",
                    "arm_id": arm_name,
                    **j,
                }
            )
    with CONTIGUOUS_LEDGER_JSONL.open("w", encoding="utf-8") as lf:
        for r in ledger_rows:
            lf.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[LEDGER WRITTEN] {len(ledger_rows)} calls logged to {CONTIGUOUS_LEDGER_JSONL.name}", flush=True)

    # Now merge into `CONTROLLED_SPEED_COMPARISON_RESULTS.json` (`schema_version = "1.1.0"`)
    base_res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    arms = base_res["arms"]

    # 1. Update `quiet_machine_precheck` with honest provenance note
    qv_doc = json.loads(QUIET_VERIFY_JSON.read_text(encoding="utf-8"))
    qv_doc["quiet_lock_provenance_note"] = (
        "QUIET_MACHINE_VERIFICATION_STAGE3B.json (verified_at_local = '2026-11-14T03:55:39.798724+03:00', "
        "verified_at_utc = '2026-11-14T00:55:39.798724+00:00') verified zero competing scientific docking, "
        "CNN, PoseBusters, or compiler processes on Windows and WSL, with instantaneous GPU utilization 24% "
        "(4.71 W, 2341/8188 MiB VRAM; machine_certified_quiet indicates absence of competing scientific "
        "workloads rather than absolute OS/display hardware-idle certification). At 03:55:39+03:00, "
        "QUIET_BENCHMARK_LOCK.json held the prior PHASE1_SHARED_NON_TIMING snapshot before being updated "
        "to PHASE3B_EXCLUSIVE_WALLCLOCK_TIMING at 2026-11-14T04:04:00+03:00 without backdating."
    )
    write_json_atomic(QUIET_VERIFY_JSON, qv_doc)
    base_res["quiet_machine_precheck"] = qv_doc

    # 2. Relabel `HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU` and `HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU`
    for sep_hyb_id in (
        "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
    ):
        d = arms[sep_hyb_id]
        d["measurement_scope"] = "DERIVED_SUM_OF_SEPARATELY_TIMED_STAGES"
        d["measurement_scope_note"] = (
            "Derived stage-budget sum combining Stage 1 native 4x2 batch makespan and separately timed Stage 2 "
            "WSL batch makespan. Per-complex derived native+gnina wall/CPU stats sum per-complex Stage 1 native "
            "and Stage 2 gnina --score_only process durations and exclude batch-level prepare-and-verify and "
            "select-b3 stages; they are NOT single-process latencies or contiguous end-to-end observations."
        )
        d["derived_stage_sum_batch_wall_sec"] = d.pop("batch_wall_makespan_sec")
        d["derived_stage_sum_outer_qpc_wall_sec"] = d.pop("batch_wall_makespan_outer_qpc_sec")
        d["derived_throughput_complexes_per_min"] = d.pop("throughput_complexes_per_min")
        d["derived_throughput_complexes_per_min_outer_qpc"] = d.pop("throughput_complexes_per_min_outer_qpc")
        d["derived_amortized_sec_per_complex_stage_sum"] = round(d["derived_stage_sum_batch_wall_sec"] / 96.0, 6)
        d["derived_amortized_sec_per_complex_outer_qpc_sum"] = round(
            d["derived_stage_sum_outer_qpc_wall_sec"] / 96.0, 6
        )
        d["derived_per_complex_native_plus_gnina_wall_sec_excluding_pool_prep_and_b3"] = d.pop(
            "per_complex_wall_sec_stats"
        )
        d["derived_per_complex_native_plus_gnina_cpu_sec_excluding_pool_prep_and_b3"] = d.pop(
            "per_complex_cpu_total_sec_stats"
        )

    # 3. Build complete contiguous E2E hybrid arm objects
    def build_contiguous_arm_obj(e2e_hdr: dict, s1_jobs: list[dict], s2_enr: dict) -> dict:
        s1_by_pdb = {r["pdb_id"]: r for r in s1_jobs}
        s2_by_pdb = {r["pdb_id"]: r for r in s2_enr["jobs"]}
        comb_wall = [
            float(s1_by_pdb[c["pdb_id"]]["wall_sec"]) + float(s2_by_pdb[c["pdb_id"]]["gnina_wall_sec"])
            for c in cases_96
        ]
        comb_cpu = [
            float(s1_by_pdb[c["pdb_id"]]["cpu_total_sec"]) + float(s2_by_pdb[c["pdb_id"]]["cpu_total_sec"])
            for c in cases_96
        ]
        return {
            **e2e_hdr,
            "stage2_wsl_monotonic_total_sec": s2_enr["wsl_stage2_total_wall_sec"],
            "stage2_wsl_prep_sec": s2_enr["subphases_wall_sec"]["pool_export_and_b1_verify_wall_sec"],
            "stage2_wsl_gnina_sec": s2_enr["subphases_wall_sec"]["gnina_score_only_batch_wall_sec"],
            "stage2_wsl_b3_sec": s2_enr["subphases_wall_sec"]["b3_nms_select_wall_sec"],
            "stage2_subphases_utc": s2_enr["subphases_utc"],
            "stage1_per_complex_native_wall_sec_stats": compute_dist_stats([r["wall_sec"] for r in s1_jobs]),
            "stage1_per_complex_native_cpu_sec_stats": compute_dist_stats([r["cpu_total_sec"] for r in s1_jobs]),
            "stage2_per_complex_gnina_wall_sec_stats": s2_enr["per_complex_gnina_wall_stats_wsl"],
            "stage2_per_complex_gnina_cpu_sec_stats": s2_enr["per_complex_gnina_cpu_total_stats"],
            "derived_per_complex_native_plus_gnina_wall_sec_excluding_pool_prep_and_b3": compute_dist_stats(comb_wall),
            "derived_per_complex_native_plus_gnina_cpu_sec_excluding_pool_prep_and_b3": compute_dist_stats(comb_cpu),
            "stage2_total_pool_poses_scored": s2_enr["total_pool_poses_scored"],
            "stage2_poses_scored_per_complex_stats": s2_enr["poses_scored_per_complex_stats"],
            "stage2_b1_verify_summary": s2_enr["b1_verify_summary"],
            "stage2_b3_select_summary": s2_enr["b3_select_summary"],
            "stage1_native_sdf_byte_identical_vs_separately_timed_96": s2_enr[
                "stage1_native_sdf_byte_identical_vs_separately_timed_96"
            ],
            "stage2_b3_sdf_byte_identical_vs_separately_timed_96": s2_enr[
                "stage2_b3_sdf_byte_identical_vs_separately_timed_96"
            ],
            "kayit24_accuracy_96": s2_enr["kayit24_accuracy_96"],
            "stage1_jobs": s1_jobs,
            "stage2_jobs": s2_enr["jobs"],
        }

    arms["HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8"] = build_contiguous_arm_obj(
        e2e_hyb1_hdr, s1_hyb1_jobs, s2_hyb1_enr
    )
    arms["HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8"] = build_contiguous_arm_obj(
        e2e_hyb2_hdr, s1_hyb2_jobs, s2_hyb2_enr
    )

    # Mark single-engine arms with explicit measurement_scope
    for single_id in (
        "CPU_1_KITE3_ARM_A_4X2",
        "CPU_2_KITE3_C1_4X2",
        "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
        "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
    ):
        arms[single_id]["measurement_scope"] = "SINGLE_PROCESS_PER_COMPLEX_AND_CONTIGUOUS_BATCH_OBSERVATION"
        arms[single_id]["amortized_sec_per_complex"] = round(
            float(arms[single_id]["batch_wall_makespan_sec"]) / 96.0, 6
        )

    # 4. Rebuild `headline_comparison_table_96` with explicit single-process vs multi-stage batch distinction
    ordered_arm_ids = [
        "CPU_1_KITE3_ARM_A_4X2",
        "CPU_2_KITE3_C1_4X2",
        "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
        "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8",
        "HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8",
        "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
    ]
    new_table = []
    for aid in ordered_arm_ids:
        ad = arms[aid]
        ev = ad["kayit24_accuracy_96"]
        m_scope = ad["measurement_scope"]
        if m_scope == "SINGLE_PROCESS_PER_COMPLEX_AND_CONTIGUOUS_BATCH_OBSERVATION":
            w_stats = ad.get("per_complex_wall_sec_stats") or ad.get("per_complex_wall_stats_wsl")
            w_succ_stats = (
                ad.get("per_complex_wall_sec_stats_succeeded_only")
                or ad.get("per_complex_wall_stats_wsl_succeeded_only")
                or w_stats
            )
            c_stats = ad.get("per_complex_cpu_total_sec_stats") or ad.get("per_complex_cpu_total_stats")
            makespan = float(ad["batch_wall_makespan_sec"])
            tput = float(ad["throughput_complexes_per_min"])
            amort = round(makespan / 96.0, 6)
            new_table.append(
                {
                    "arm_id": aid,
                    "measurement_scope": m_scope,
                    "pipeline_architecture": "SINGLE_PROCESS_PER_COMPLEX",
                    "n_complexes": 96,
                    "n_succeeded": int(ad.get("n_succeeded", 96)),
                    "n_timeout": int(ad.get("n_timeout", 0)),
                    "batch_wall_makespan_sec": makespan,
                    "amortized_sec_per_complex": amort,
                    "throughput_complexes_per_min": tput,
                    "per_complex_single_process_wall_sec_mean": w_stats["mean"],
                    "per_complex_single_process_wall_sec_sd": w_stats["sd"],
                    "per_complex_single_process_wall_sec_median": w_stats["median"],
                    "per_complex_single_process_wall_sec_median_succeeded_only": w_succ_stats["median"],
                    "per_complex_single_process_wall_sec_iqr": w_stats["iqr"],
                    "per_complex_single_process_wall_sec_p90": w_stats["p90"],
                    "per_complex_single_process_wall_sec_p95": w_stats["p95"],
                    "per_complex_single_process_cpu_sec_mean": c_stats["mean"],
                    "per_complex_single_process_cpu_sec_median": c_stats["median"],
                    "derived_per_complex_native_plus_gnina_wall_sec_median_excluding_prep_and_b3": None,
                    "kayit24_top1_hits_le_2A_of_96": ev["top1_hits_le_2A"],
                    "kayit24_top1_rate_le_2A_pct": ev["top1_rate_le_2A_pct"],
                    "kayit24_top5_rate_le_2A_pct": ev["top5_rate_le_2A_pct"],
                    "kayit24_top10_rate_le_2A_pct": ev["top10_rate_le_2A_pct"],
                    "kayit24_top1_rmsd_median_A": ev["top1_rmsd_stats_A"]["median"],
                }
            )
        elif m_scope == "CONTIGUOUS_END_TO_END_BATCH_OBSERVATION":
            der_w = ad["derived_per_complex_native_plus_gnina_wall_sec_excluding_pool_prep_and_b3"]
            makespan = float(ad["contiguous_e2e_batch_wall_makespan_sec"])
            tput = float(ad["throughput_complexes_per_min"])
            amort = float(ad["amortized_sec_per_complex"])
            new_table.append(
                {
                    "arm_id": aid,
                    "measurement_scope": m_scope,
                    "pipeline_architecture": "MULTI_STAGE_BATCH_HYBRID_PIPELINE_CONTIGUOUS_E2E",
                    "n_complexes": 96,
                    "n_succeeded": 96,
                    "n_timeout": 0,
                    "batch_wall_makespan_sec": makespan,
                    "amortized_sec_per_complex": amort,
                    "throughput_complexes_per_min": tput,
                    "per_complex_single_process_wall_sec_mean": None,
                    "per_complex_single_process_wall_sec_sd": None,
                    "per_complex_single_process_wall_sec_median": None,
                    "per_complex_single_process_wall_sec_median_succeeded_only": None,
                    "per_complex_single_process_wall_sec_iqr": None,
                    "per_complex_single_process_wall_sec_p90": None,
                    "per_complex_single_process_wall_sec_p95": None,
                    "per_complex_single_process_cpu_sec_mean": None,
                    "per_complex_single_process_cpu_sec_median": None,
                    "derived_per_complex_native_plus_gnina_wall_sec_median_excluding_prep_and_b3": der_w["median"],
                    "kayit24_top1_hits_le_2A_of_96": ev["top1_hits_le_2A"],
                    "kayit24_top1_rate_le_2A_pct": ev["top1_rate_le_2A_pct"],
                    "kayit24_top5_rate_le_2A_pct": ev["top5_rate_le_2A_pct"],
                    "kayit24_top10_rate_le_2A_pct": ev["top10_rate_le_2A_pct"],
                    "kayit24_top1_rmsd_median_A": ev["top1_rmsd_stats_A"]["median"],
                }
            )
        else:
            der_w = ad["derived_per_complex_native_plus_gnina_wall_sec_excluding_pool_prep_and_b3"]
            makespan = float(ad["derived_stage_sum_batch_wall_sec"])
            tput = float(ad["derived_throughput_complexes_per_min"])
            amort = float(ad["derived_amortized_sec_per_complex_stage_sum"])
            new_table.append(
                {
                    "arm_id": aid,
                    "measurement_scope": m_scope,
                    "pipeline_architecture": "MULTI_STAGE_BATCH_HYBRID_PIPELINE_DERIVED_STAGE_SUM",
                    "n_complexes": 96,
                    "n_succeeded": 96,
                    "n_timeout": 0,
                    "batch_wall_makespan_sec": makespan,
                    "amortized_sec_per_complex": amort,
                    "throughput_complexes_per_min": tput,
                    "per_complex_single_process_wall_sec_mean": None,
                    "per_complex_single_process_wall_sec_sd": None,
                    "per_complex_single_process_wall_sec_median": None,
                    "per_complex_single_process_wall_sec_median_succeeded_only": None,
                    "per_complex_single_process_wall_sec_iqr": None,
                    "per_complex_single_process_wall_sec_p90": None,
                    "per_complex_single_process_wall_sec_p95": None,
                    "per_complex_single_process_cpu_sec_mean": None,
                    "per_complex_single_process_cpu_sec_median": None,
                    "derived_per_complex_native_plus_gnina_wall_sec_median_excluding_prep_and_b3": der_w["median"],
                    "kayit24_top1_hits_le_2A_of_96": ev["top1_hits_le_2A"],
                    "kayit24_top1_rate_le_2A_pct": ev["top1_rate_le_2A_pct"],
                    "kayit24_top5_rate_le_2A_pct": ev["top5_rate_le_2A_pct"],
                    "kayit24_top10_rate_le_2A_pct": ev["top10_rate_le_2A_pct"],
                    "kayit24_top1_rmsd_median_A": ev["top1_rmsd_stats_A"]["median"],
                }
            )

    res_cpu1 = arms["CPU_1_KITE3_ARM_A_4X2"]
    res_cpu2 = arms["CPU_2_KITE3_C1_4X2"]
    res_cpu_win_vina = arms["CPU_WIN_AUTODOCK_VINA_1_2_7_8X1"]
    wsl_cpu4 = arms["CPU_4_AUTODOCK_VINA_1_2_7_8X1"]
    wsl_gpu1 = arms["GPU_1_STANDALONE_GNINA_DEFAULT_8GPU"]
    res_hyb1_e2e = arms["HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8"]
    res_hyb2_e2e = arms["HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8"]
    res_hyb1_der = arms["HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU"]
    res_hyb2_der = arms["HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU"]

    base_res["schema_version"] = "1.1.0"
    base_res["generated_at_local"] = local_now()
    base_res["generated_at_utc"] = utc_now()
    base_res["timer_boundary_and_attempt_ledger_contract"] = {
        "per_job_qpc_timer_boundaries": (
            "[q0, q1] wraps ONLY the child process execution (subprocess.Popen -> proc.communicate(), "
            "including native SDF/JSON/trace file writes). All Python JSON parsing, SHA-256 hashing, and "
            "Kayit-24 RMSD evaluation occur strictly after q1."
        ),
        "contiguous_hybrid_e2e_timer_boundaries": (
            "[qpc_e2e_start, qpc_e2e_end] is a single unbroken outer Windows QPC timer opened immediately before "
            "Stage 1 96-complex 4x2 native docking and closed immediately after WSL select-b3 writes all 96/96 "
            "b3_poses_top10.sdf files to disk."
        ),
        "timeout_cleanup_policy": (
            "Windows native runners catch subprocess.TimeoutExpired and execute proc.kill() + proc.communicate(); "
            "WSL runners spawn process groups with start_new_session=True and execute os.killpg(os.getpgid(proc.pid), "
            "signal.SIGKILL) + proc.communicate()."
        ),
        "attempt_ledger_paths": [
            "03_wp3_raw_dev_numerical_c1a_and_speed/attempt_ledger_stage3b_speed.jsonl",
            "03_wp3_raw_dev_numerical_c1a_and_speed/attempt_ledger_stage3b_hybrid_contiguous_e2e.jsonl",
        ],
    }
    base_res["headline_comparison_table_96"] = new_table
    base_res["pairwise_speed_ratios"] = {
        "cpu_arm_a_vs_win_vina_127_makespan_ratio": round(
            res_cpu1["batch_wall_makespan_sec"] / res_cpu_win_vina["batch_wall_makespan_sec"], 4
        ),
        "cpu_win_vina_127_vs_arm_a_speedup_factor": round(
            res_cpu_win_vina["batch_wall_makespan_sec"] / res_cpu1["batch_wall_makespan_sec"], 4
        ),
        "cpu_arm_a_vs_wsl_vina_127_makespan_ratio": round(
            res_cpu1["batch_wall_makespan_sec"] / wsl_cpu4["batch_wall_makespan_sec"], 4
        ),
        "cpu_c1_vs_arm_a_makespan_ratio": round(
            res_cpu2["batch_wall_makespan_sec"] / res_cpu1["batch_wall_makespan_sec"], 4
        ),
        "contiguous_e2e_hybrid_arm_a_cnn_vs_standalone_gnina_default_speedup_factor": round(
            wsl_gpu1["batch_wall_makespan_sec"] / res_hyb1_e2e["contiguous_e2e_batch_wall_makespan_sec"], 4
        ),
        "contiguous_e2e_hybrid_c1_cnn_vs_standalone_gnina_default_speedup_factor": round(
            wsl_gpu1["batch_wall_makespan_sec"] / res_hyb2_e2e["contiguous_e2e_batch_wall_makespan_sec"], 4
        ),
        "contiguous_e2e_hybrid_arm_a_cnn_vs_standalone_gnina_default_outer_qpc_speedup_factor": round(
            wsl_gpu1["windows_qpc_outer_batch_wall_sec"] / res_hyb1_e2e["contiguous_e2e_batch_wall_makespan_sec"], 4
        ),
        "contiguous_e2e_hybrid_c1_cnn_vs_standalone_gnina_default_outer_qpc_speedup_factor": round(
            wsl_gpu1["windows_qpc_outer_batch_wall_sec"] / res_hyb2_e2e["contiguous_e2e_batch_wall_makespan_sec"], 4
        ),
        "derived_stage_sum_hybrid_arm_a_cnn_vs_standalone_gnina_default_speedup_factor": round(
            wsl_gpu1["batch_wall_makespan_sec"] / res_hyb1_der["derived_stage_sum_batch_wall_sec"], 4
        ),
        "derived_stage_sum_hybrid_c1_cnn_vs_standalone_gnina_default_speedup_factor": round(
            wsl_gpu1["batch_wall_makespan_sec"] / res_hyb2_der["derived_stage_sum_batch_wall_sec"], 4
        ),
    }

    write_json_atomic(RESULTS_JSON, base_res)
    print("=== CONTROLLED_SPEED_COMPARISON_RESULTS.json (v1.1.0) UPDATED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
