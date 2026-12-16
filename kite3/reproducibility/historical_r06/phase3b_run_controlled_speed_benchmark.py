#!/usr/bin/env python3
"""
WP3 (`raw_dev`) Stage 3B Part 1: Quiet-Machine Controlled Speed Comparison (`R06`)
Produces:
  - `QUIET_MACHINE_VERIFICATION_STAGE3B.json`
  - `CONTROLLED_SPEED_COMPARISON_RESULTS.json`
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
WSL_HELPER_PY_WIN = WP3_DIR / "phase3b_wsl_speed_helper.py"
WSL_HELPER_PY_WSL = (
    "/opt/projects/DOCKING_ALGORITHM_PROJECT/"
    "KITE3_BFHC01_REVISION_20261114/03_wp3_raw_dev_numerical_c1a_and_speed/phase3b_wsl_speed_helper.py"
)

HEAVY_COMPUTE_DONE_JSON = (
    CAMPAIGN_DIR / "02_wp2_c3a_outputs_oracle_and_posebusters" / "HEAVY_COMPUTE_DONE.json"
)
QUIET_LOCK_JSON = CAMPAIGN_DIR / "00_coordination" / "QUIET_BENCHMARK_LOCK.json"

PCORE_UNION_MASK = 0x00005555
LANES_4X2 = [
    ("lane0_cpu0_2", 0x0005, [0, 2]),
    ("lane1_cpu4_6", 0x0050, [4, 6]),
    ("lane2_cpu8_10", 0x0500, [8, 10]),
    ("lane3_cpu12_14", 0x5000, [12, 14]),
]
LANES_8X1 = [
    ("lane0_cpu0", 0x0001, 0),
    ("lane1_cpu2", 0x0004, 2),
    ("lane2_cpu4", 0x0010, 4),
    ("lane3_cpu6", 0x0040, 6),
    ("lane4_cpu8", 0x0100, 8),
    ("lane5_cpu10", 0x0400, 10),
    ("lane6_cpu12", 0x1000, 12),
    ("lane7_cpu14", 0x4000, 14),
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
kernel32.QueryPerformanceCounter.argtypes = [ctypes.POINTER( ctypes.c_int64)]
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
    ticks_100ns = (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)
    return ticks_100ns * 1e-7


def get_process_cpu_times(handle: int) -> tuple[float, float, float]:
    c_ft = FILETIME()
    e_ft = FILETIME()
    k_ft = FILETIME()
    u_ft = FILETIME()
    ok = kernel32.GetProcessTimes(
        wintypes.HANDLE(handle),
        ctypes.byref(c_ft),
        ctypes.byref(e_ft),
        ctypes.byref(k_ft),
        ctypes.byref(u_ft),
    )
    if not ok:
        return 0.0, 0.0, 0.0
    k_s = filetime_to_sec(k_ft)
    u_s = filetime_to_sec(u_ft)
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


def verify_quiet_machine() -> dict:
    if not HEAVY_COMPUTE_DONE_JSON.is_file():
        raise RuntimeError(f"Missing {HEAVY_COMPUTE_DONE_JSON}; cannot start Stage 3B speed benchmark")
    hc_doc = json.loads(HEAVY_COMPUTE_DONE_JSON.read_text(encoding="utf-8"))
    if hc_doc.get("status") != "HEAVY_COMPUTE_DONE":
        raise RuntimeError(f"HEAVY_COMPUTE_DONE status is {hc_doc.get('status')}")

    ql_doc = json.loads(QUIET_LOCK_JSON.read_text(encoding="utf-8")) if QUIET_LOCK_JSON.is_file() else {}

    # Check Windows processes for any competing docking/compiler binaries
    win_procs_out = subprocess.check_output(
        ["tasklist", "/FO", "CSV", "/NH"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    competing_win = []
    for line in win_procs_out.splitlines():
        low = line.lower()
        for kw in ("kite3", "vina", "gnina", "cargo.exe", "rustc.exe"):
            if kw in low:
                competing_win.append(line.strip())

    # Check WSL processes
    wsl_procs_out = subprocess.check_output(
        ["wsl", "-e", "ps", "-eo", "pid,pcpu,comm"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    competing_wsl = []
    for line in wsl_procs_out.splitlines()[1:]:
        low = line.lower()
        for kw in ("kite3", "vina", "gnina", "posebusters", "bfhc01_rust"):
            if kw in low:
                competing_wsl.append(line.strip())

    # Check GPU compute processes / utilization
    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip()

    if competing_win or competing_wsl:
        raise RuntimeError(
            f"Competing processes detected! win={competing_win}, wsl={competing_wsl}"
        )

    if QUIET_VERIFY_JSON.is_file():
        existing_doc = json.loads(QUIET_VERIFY_JSON.read_text(encoding="utf-8"))
        print(
            f"[QUIET PRECHECK] Preserving initial QUIET_MACHINE_VERIFICATION_STAGE3B.json "
            f"(verified_at_local={existing_doc.get('verified_at_local')}); live recheck clean.",
            flush=True,
        )
        return existing_doc

    doc = {
        "verified_at_local": local_now(),
        "verified_at_utc": utc_now(),
        "wp2_heavy_compute_done_file": str(HEAVY_COMPUTE_DONE_JSON),
        "wp2_heavy_compute_done_sha256": sha256_file(HEAVY_COMPUTE_DONE_JSON),
        "wp2_heavy_compute_done_status": hc_doc.get("status"),
        "wp2_heavy_compute_completed_at_utc": hc_doc.get("completed_at_utc"),
        "quiet_benchmark_lock_file": str(QUIET_LOCK_JSON),
        "quiet_benchmark_lock_sha256": sha256_file(QUIET_LOCK_JSON) if QUIET_LOCK_JSON.is_file() else None,
        "quiet_benchmark_lock_snapshot": ql_doc,
        "competing_windows_docking_processes": competing_win,
        "competing_wsl_docking_processes": competing_wsl,
        "gpu_precheck_csv": gpu_info,
        "machine_certified_quiet": True,
    }
    write_json_atomic(QUIET_VERIFY_JSON, doc)
    return doc


def run_windows_kite3_4x2(arm_id: str, binary_win: Path, expected_sha: str, cases_96: list[dict]) -> dict:
    actual_sha = sha256_file(binary_win)
    if actual_sha != expected_sha:
        raise RuntimeError(f"{arm_id} SHA-256 mismatch: {actual_sha} != {expected_sha}")

    out_arm_dir = SPEED_RUNS_DIR / arm_id
    summary_p = out_arm_dir / "win_batch_summary.json"
    if summary_p.is_file():
        ex_sum = json.loads(summary_p.read_text(encoding="utf-8"))
        if int(ex_sum.get("n_succeeded", 0)) == 96:
            print(
                f"[{arm_id}] Reusing completed checkpoint {summary_p.name} "
                f"(makespan={ex_sum['batch_wall_makespan_sec']:.2f}s, 96/96 succeeded)",
                flush=True,
            )
            return ex_sum
    out_arm_dir.mkdir(parents=True, exist_ok=True)
    for c in cases_96:
        (out_arm_dir / f"{c['pdb_id']}_s{c['seed']}").mkdir(parents=True, exist_ok=True)

    lane_q: queue.Queue[tuple[str, int, list[int]]] = queue.Queue()
    for lane in LANES_4X2:
        lane_q.put(lane)

    progress_lock = threading.Lock()
    completed_count = 0

    freq = qpc_freq()
    qpc_start = qpc_ticks()
    t_batch0 = time.perf_counter()
    started_utc = utc_now()

    def run_one(c: dict) -> dict:
        nonlocal completed_count
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        job_dir = out_arm_dir / f"{pdb_id}_s{seed}"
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
            set_ok = bool(kernel32.SetProcessAffinityMask(wintypes.HANDLE(int(proc._handle)), ctypes.c_size_t(lane_mask)))
            p_mask = ctypes.c_size_t(0)
            s_mask = ctypes.c_size_t(0)
            kernel32.GetProcessAffinityMask(
                wintypes.HANDLE(int(proc._handle)), ctypes.byref(p_mask), ctypes.byref(s_mask)
            )
            obs_mask = int(p_mask.value)
            stdout_txt, stderr_txt = proc.communicate(timeout=600)
            u_sec, k_sec, cpu_tot = get_process_cpu_times(int(proc._handle))
            q1 = qpc_ticks()
            j_end_utc = utc_now()
            wall_sec = round((q1 - q0) / float(freq), 6)

            stdout_p.write_text(stdout_txt or "", encoding="utf-8")
            stderr_p.write_text(stderr_txt or "", encoding="utf-8")

            if proc.returncode != 0 or not res_f64_p.is_file() or not sdf_p.is_file() or not trace_p.is_file():
                raise RuntimeError(
                    f"{arm_id} failed on {pdb_id} (rc={proc.returncode}): {(stderr_txt or stdout_txt)[-400:]}"
                )

            res_f64 = json.loads(res_f64_p.read_text(encoding="utf-8"))
            diag_obj = res_f64.get("diagnostics") or {}
            st_ms = res_f64.get("stage_timings_ms") or diag_obj.get("stage_timings_ms") or {}
            tr_doc = json.loads(trace_p.read_text(encoding="utf-8"))
            cands_list = tr_doc.get("pre_nms_candidates") or []

            with progress_lock:
                completed_count += 1
                if completed_count <= 4 or completed_count % 16 == 0 or completed_count == 96:
                    el = time.perf_counter() - t_batch0
                    print(
                        f"[{arm_id}] {completed_count}/96 done ({el:.2f}s, {completed_count*60.0/el:.1f}/min)",
                        flush=True,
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
                "status": "SUCCEEDED",
                "exit_code": proc.returncode,
                "started_utc": j_start_utc,
                "finished_utc": j_end_utc,
                "wall_sec": wall_sec,
                "internal_elapsed_sec": round(float(res_f64.get("elapsed_seconds", 0.0)), 6),
                "cpu_user_sec": u_sec,
                "cpu_kernel_sec": k_sec,
                "cpu_total_sec": cpu_tot,
                "grid_evalcount": int(res_f64.get("grid_evalcount", st_ms.get("grid_evalcount", 0))),
                "grid_grad_evalcount": int(res_f64.get("grid_grad_evalcount", st_ms.get("grid_grad_evalcount", 0))),
                "exact_evalcount": int(res_f64.get("exact_evalcount", st_ms.get("exact_evalcount", 0))),
                "pre_nms_candidate_count": len(cands_list),
                "t2_clash_polish_candidate_count": int(st_ms.get("t2_clash_polish_candidate_count", 0)),
                "stage_timings_ms": {
                    "receptor_load_ms": float(st_ms.get("receptor_load_ms", 0.0)),
                    "ligand_load_and_tree_ms": float(st_ms.get("ligand_load_and_tree_ms", 0.0)),
                    "grid_and_hotspot_ms": float(st_ms.get("grid_and_hotspot_ms", 0.0)),
                    "seeding_and_conformer_ms": float(st_ms.get("seeding_and_conformer_ms", 0.0)),
                    "manifold_opt_ms": float(st_ms.get("manifold_opt_ms", 0.0)),
                    "rerank_nms_affinity_ms": float(st_ms.get("rerank_nms_affinity_ms", 0.0)),
                    "s03_selector_ms": float(st_ms.get("s03_selector_ms", 0.0)),
                    "t2_clash_polish_ms": float(st_ms.get("t2_clash_polish_ms", 0.0)),
                    "output_write_ms": float(st_ms.get("output_write_ms", 0.0)),
                },
                "poses_top10_sdf_win": str(sdf_p),
                "poses_top10_sdf_sha256": sha256_file(sdf_p),
                "pre_nms_trace_json_win": str(trace_p),
                "pre_nms_trace_json_sha256": sha256_file(trace_p),
                "pre_selector_union_pool_sha256": tr_doc.get("pre_selector_union_pool_sha256"),
                "raw_stdout_sha256": sha256_file(stdout_p),
                "raw_stderr_sha256": sha256_file(stderr_p),
                "cmd": cmd,
            }
        finally:
            lane_q.put((lane_name, lane_mask, lane_cpus))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, c) for c in cases_96]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    qpc_end = qpc_ticks()
    finished_utc = utc_now()
    batch_wall_sec = round((qpc_end - qpc_start) / float(freq), 6)
    results.sort(key=lambda r: r["benchmark_index_1based"])

    stage_keys = [
        "receptor_load_ms",
        "ligand_load_and_tree_ms",
        "grid_and_hotspot_ms",
        "seeding_and_conformer_ms",
        "manifold_opt_ms",
        "rerank_nms_affinity_ms",
        "s03_selector_ms",
        "t2_clash_polish_ms",
        "output_write_ms",
    ]
    stage_stats = {
        k: compute_dist_stats([r["stage_timings_ms"][k] for r in results]) for k in stage_keys
    }

    summary = {
        "arm_id": arm_id,
        "binary_path_win": str(binary_win),
        "binary_sha256": actual_sha,
        "schedule": "4x2_PCORES_0x00005555",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "qpc_start_ticks": qpc_start,
        "qpc_end_ticks": qpc_end,
        "qpc_freq_hz": freq,
        "batch_wall_makespan_sec": batch_wall_sec,
        "throughput_complexes_per_min": round(96.0 * 60.0 / batch_wall_sec, 4),
        "n_complexes": len(results),
        "n_succeeded": sum(1 for r in results if r["status"] == "SUCCEEDED"),
        "n_child_affinity_verified": sum(1 for r in results if r["child_affinity_verified"]),
        "per_complex_wall_sec_stats": compute_dist_stats([r["wall_sec"] for r in results]),
        "per_complex_cpu_total_sec_stats": compute_dist_stats([r["cpu_total_sec"] for r in results]),
        "realized_evaluation_counts": {
            "configured_walkers_per_complex": 192,
            "configured_steps_per_cycle": 50,
            "configured_cycles": 3,
            "grid_evalcount_total_96": sum(r["grid_evalcount"] for r in results),
            "grid_evalcount_per_complex_stats": compute_dist_stats([float(r["grid_evalcount"]) for r in results]),
            "grid_grad_evalcount_total_96": sum(r["grid_grad_evalcount"] for r in results),
            "grid_grad_evalcount_per_complex_stats": compute_dist_stats(
                [float(r["grid_grad_evalcount"]) for r in results]
            ),
            "exact_evalcount_total_96": sum(r["exact_evalcount"] for r in results),
            "exact_evalcount_per_complex_stats": compute_dist_stats([float(r["exact_evalcount"]) for r in results]),
            "pre_nms_candidates_total_96": sum(r["pre_nms_candidate_count"] for r in results),
            "pre_nms_candidates_per_complex_stats": compute_dist_stats(
                [float(r["pre_nms_candidate_count"]) for r in results]
            ),
        },
        "internal_stage_timings_ms_stats": stage_stats,
        "jobs": results,
    }
    write_json_atomic(out_arm_dir / "win_batch_summary.json", summary)
    return summary


def run_windows_vina_8x1(cases_96: list[dict]) -> dict:
    arm_id = "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1"
    binary_win = WP3_DIR / "bin" / "vina_1.2.7_win.exe"
    expected_sha = "e0c4b2715e0c1a74f6e92d0f3be0328ac97542eafbc111e6b1efad897a73cce5"
    actual_sha = sha256_file(binary_win)
    if actual_sha != expected_sha:
        raise RuntimeError(f"{arm_id} SHA-256 mismatch: {actual_sha} != {expected_sha}")

    out_arm_dir = SPEED_RUNS_DIR / arm_id
    summary_p = out_arm_dir / "win_batch_summary.json"
    if summary_p.is_file():
        ex_sum = json.loads(summary_p.read_text(encoding="utf-8"))
        if int(ex_sum.get("n_complexes", 0)) == 96:
            print(
                f"[{arm_id}] Reusing completed checkpoint {summary_p.name} "
                f"(makespan={ex_sum['batch_wall_makespan_sec']:.2f}s, "
                f"n_succeeded={ex_sum.get('n_succeeded')}, n_timeout={ex_sum.get('n_timeout')})",
                flush=True,
            )
            return ex_sum

    out_arm_dir.mkdir(parents=True, exist_ok=True)
    for c in cases_96:
        (out_arm_dir / f"{c['pdb_id']}_s{c['seed']}").mkdir(parents=True, exist_ok=True)

    lane_q: queue.Queue[tuple[str, int, int]] = queue.Queue()
    for lane in LANES_8X1:
        lane_q.put(lane)

    progress_lock = threading.Lock()
    completed_count = 0

    freq = qpc_freq()
    qpc_start = qpc_ticks()
    t_batch0 = time.perf_counter()
    started_utc = utc_now()

    def run_one(c: dict) -> dict:
        nonlocal completed_count
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        job_dir = out_arm_dir / f"{pdb_id}_s{seed}"
        out_pose_p = job_dir / "poses_out.pdbqt"
        stdout_p = job_dir / "raw_stdout.txt"
        stderr_p = job_dir / "raw_stderr.txt"
        meta_p = job_dir / "job_meta.json"
        cx, cy, cz = [repr(float(x)) for x in c["box"]["center_A"]]
        sx, sy, sz = [repr(float(x)) for x in c["box"]["size_A"]]

        lane_name, lane_mask, lane_cpu = lane_q.get()
        try:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            cmd = [
                str(binary_win),
                "--receptor",
                c["inputs_win"]["receptor_pdbqt"],
                "--ligand",
                c["inputs_win"]["query_pdbqt"],
                "--center_x",
                cx,
                "--center_y",
                cy,
                "--center_z",
                cz,
                "--size_x",
                sx,
                "--size_y",
                sy,
                "--size_z",
                sz,
                "--exhaustiveness",
                "8",
                "--num_modes",
                "20",
                "--energy_range",
                "5",
                "--seed",
                str(seed),
                "--cpu",
                "1",
                "--out",
                str(out_pose_p),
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

            if timed_out:
                rec = {
                    "benchmark_index_1based": c["benchmark_index_1based"],
                    "pdb_id": pdb_id,
                    "stratum_primary_cov05": c["stratum_primary_cov05"],
                    "seed": seed,
                    "attempt_index": 2,
                    "lane_name": lane_name,
                    "lane_logical_cpu": lane_cpu,
                    "lane_affinity_mask_hex": f"0x{lane_mask:04x}",
                    "observed_child_affinity_mask_hex": f"0x{obs_mask:04x}",
                    "child_affinity_verified": set_ok and (obs_mask == lane_mask),
                    "status": "TIMEOUT",
                    "timed_out": True,
                    "timeout_cap_sec": 600.0,
                    "exit_code": proc.returncode,
                    "started_utc": j_start_utc,
                    "finished_utc": j_end_utc,
                    "wall_sec": wall_sec,
                    "cpu_user_sec": u_sec,
                    "cpu_kernel_sec": k_sec,
                    "cpu_total_sec": cpu_tot,
                    "output_pose_file_win": None,
                    "output_pose_sha256": None,
                    "raw_stdout_sha256": sha256_file(stdout_p),
                    "raw_stderr_sha256": sha256_file(stderr_p),
                    "cmd": cmd,
                }
                write_json_atomic(meta_p, rec)
                with progress_lock:
                    completed_count += 1
                    el = time.perf_counter() - t_batch0
                    print(
                        f"[{arm_id}] {completed_count}/96 done (TIMEOUT 600s on {pdb_id}; {el:.2f}s, {completed_count*60.0/el:.1f}/min)",
                        flush=True,
                    )
                return rec

            if proc.returncode != 0 or not out_pose_p.is_file():
                raise RuntimeError(
                    f"{arm_id} failed on {pdb_id} (rc={proc.returncode}): {(stderr_txt or stdout_txt)[-400:]}"
                )

            rec = {
                "benchmark_index_1based": c["benchmark_index_1based"],
                "pdb_id": pdb_id,
                "stratum_primary_cov05": c["stratum_primary_cov05"],
                "seed": seed,
                "attempt_index": 2,
                "lane_name": lane_name,
                "lane_logical_cpu": lane_cpu,
                "lane_affinity_mask_hex": f"0x{lane_mask:04x}",
                "observed_child_affinity_mask_hex": f"0x{obs_mask:04x}",
                "child_affinity_verified": set_ok and (obs_mask == lane_mask),
                "status": "SUCCEEDED",
                "timed_out": False,
                "exit_code": proc.returncode,
                "started_utc": j_start_utc,
                "finished_utc": j_end_utc,
                "wall_sec": wall_sec,
                "cpu_user_sec": u_sec,
                "cpu_kernel_sec": k_sec,
                "cpu_total_sec": cpu_tot,
                "output_pose_file_win": str(out_pose_p),
                "output_pose_sha256": sha256_file(out_pose_p),
                "raw_stdout_sha256": sha256_file(stdout_p),
                "raw_stderr_sha256": sha256_file(stderr_p),
                "cmd": cmd,
            }
            write_json_atomic(meta_p, rec)

            with progress_lock:
                completed_count += 1
                if completed_count <= 4 or completed_count % 16 == 0 or completed_count == 96:
                    el = time.perf_counter() - t_batch0
                    print(
                        f"[{arm_id}] {completed_count}/96 done ({el:.2f}s, {completed_count*60.0/el:.1f}/min)",
                        flush=True,
                    )

            return rec
        finally:
            lane_q.put((lane_name, lane_mask, lane_cpu))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, c) for c in cases_96]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    qpc_end = qpc_ticks()
    finished_utc = utc_now()
    batch_wall_sec = round((qpc_end - qpc_start) / float(freq), 6)
    results.sort(key=lambda r: r["benchmark_index_1based"])

    succ_results = [r for r in results if r["status"] == "SUCCEEDED"]
    timeout_results = [r for r in results if r["status"] == "TIMEOUT"]

    summary = {
        "arm_id": arm_id,
        "attempt_index": 2,
        "attempt_1_provenance_note": (
            "Attempt 1 in task-3392 completed 95/96 complexes (03:58:38 to 04:17:27+03:00) before complex #80 "
            "21ZF (vina_torsdof=29, heavy_atoms=48) exceeded the 600s per-job timeout and raised an uncaught "
            "subprocess.TimeoutExpired prior to batch summary write. Attempt 1 outputs are preserved in "
            "speed_runs/CPU_WIN_AUTODOCK_VINA_1_2_7_8X1_attempt1_partial and logged in attempt_ledger_stage3b_speed.jsonl."
        ),
        "binary_path_win": str(binary_win),
        "binary_sha256": actual_sha,
        "schedule": "8x1_PCORES_0x00005555",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "qpc_start_ticks": qpc_start,
        "qpc_end_ticks": qpc_end,
        "qpc_freq_hz": freq,
        "batch_wall_makespan_sec": batch_wall_sec,
        "throughput_complexes_per_min": round(96.0 * 60.0 / batch_wall_sec, 4),
        "n_complexes": len(results),
        "n_succeeded": len(succ_results),
        "n_timeout": len(timeout_results),
        "timed_out_pdb_ids": [r["pdb_id"] for r in timeout_results],
        "n_child_affinity_verified": sum(1 for r in results if r["child_affinity_verified"]),
        "per_complex_wall_sec_stats": compute_dist_stats([r["wall_sec"] for r in results]),
        "per_complex_wall_sec_stats_succeeded_only": compute_dist_stats([r["wall_sec"] for r in succ_results]),
        "per_complex_cpu_total_sec_stats": compute_dist_stats([r["cpu_total_sec"] for r in results]),
        "per_complex_cpu_total_sec_stats_succeeded_only": compute_dist_stats([r["cpu_total_sec"] for r in succ_results]),
        "configured_search_budget": {
            "exhaustiveness": 8,
            "num_modes": 20,
            "energy_range_kcal_mol": 5,
            "cpu_threads_per_worker": 1,
            "per_job_timeout_cap_sec": 600.0,
            "dynamic_evalcount_stdout_note": "AutoDock Vina v1.2.7 stdout does not emit a per-step function evaluation counter; search effort is governed by --exhaustiveness 8 MC trajectories and BFGS local refinement.",
        },
        "jobs": results,
    }
    write_json_atomic(summary_p, summary)
    return summary


def run_wsl_subcommand_timed(args_list: list[str]) -> tuple[float, int, int]:
    freq = qpc_freq()
    q0 = qpc_ticks()
    cmd = [
        "wsl",
        "-e",
        "/home/user/kite2_wsl/eval_venv/bin/python",
        WSL_HELPER_PY_WSL,
        *args_list,
    ]
    proc = subprocess.run(cmd, check=False)
    q1 = qpc_ticks()
    if proc.returncode != 0:
        raise RuntimeError(f"WSL helper failed (rc={proc.returncode}) on {args_list}")
    return round((q1 - q0) / float(freq), 6), q0, q1


def main() -> None:
    # Normalize WSL helper to LF
    raw_helper = WSL_HELPER_PY_WIN.read_bytes().replace(b"\r\n", b"\n")
    WSL_HELPER_PY_WIN.write_bytes(raw_helper)

    plan = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
    cases_96 = plan["cases_96"]
    assert len(cases_96) == 96

    quiet_precheck = verify_quiet_machine()

    h_proc = kernel32.GetCurrentProcess()
    orig_p_mask = ctypes.c_size_t(0)
    orig_s_mask = ctypes.c_size_t(0)
    kernel32.GetProcessAffinityMask(h_proc, ctypes.byref(orig_p_mask), ctypes.byref(orig_s_mask))

    prev_es = kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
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

        print("=== [1/8] Running CPU_1_KITE3_ARM_A_4X2 (96 complexes, 4x2 P-cores) ===", flush=True)
        res_cpu1 = run_windows_kite3_4x2("CPU_1_KITE3_ARM_A_4X2", arm_a_bin, arm_a_sha, cases_96)

        print("=== [2/8] Running CPU_2_KITE3_C1_4X2 (96 complexes, 4x2 P-cores) ===", flush=True)
        res_cpu2 = run_windows_kite3_4x2("CPU_2_KITE3_C1_4X2", c1_bin, c1_sha, cases_96)

        print("=== [3/8] Running CPU_WIN_AUTODOCK_VINA_1_2_7_8X1 (96 complexes, 8x1 P-cores) ===", flush=True)
        res_cpu_win_vina = run_windows_vina_8x1(cases_96)

        def run_or_reuse_wsl_arm(label: str, arm_name: str) -> dict:
            sum_p = SPEED_RUNS_DIR / arm_name / "wsl_batch_summary.json"
            if sum_p.is_file():
                ex = json.loads(sum_p.read_text(encoding="utf-8"))
                if int(ex.get("n_complexes", 0)) == 96 and "windows_qpc_outer_batch_wall_sec" in ex:
                    print(
                        f"[{arm_name}] Reusing completed checkpoint {sum_p.name} "
                        f"(wsl_makespan={ex['batch_wall_makespan_sec']:.2f}s, "
                        f"n_succeeded={ex.get('n_succeeded')}, n_timeout={ex.get('n_timeout')})",
                        flush=True,
                    )
                    return ex
            print(f"=== {label} ===", flush=True)
            qpc_val, _, _ = run_wsl_subcommand_timed(["run-wsl-arm", "--arm", arm_name])
            doc = json.loads(sum_p.read_text(encoding="utf-8"))
            doc["windows_qpc_outer_batch_wall_sec"] = qpc_val
            doc["batch_wall_makespan_sec"] = doc["wsl_monotonic_batch_wall_sec"]
            doc["throughput_complexes_per_min"] = round(
                96.0 * 60.0 / doc["wsl_monotonic_batch_wall_sec"], 4
            )
            doc["throughput_complexes_per_min_outer_qpc"] = round(96.0 * 60.0 / qpc_val, 4)
            write_json_atomic(sum_p, doc)
            return doc

        def run_or_reuse_hybrid_stage2(label: str, s1_arm: str, hyb_arm: str) -> tuple[dict, float]:
            sum_p = SPEED_RUNS_DIR / hyb_arm / "wsl_stage2_summary.json"
            if sum_p.is_file():
                ex = json.loads(sum_p.read_text(encoding="utf-8"))
                if "windows_qpc_outer_stage2_wall_sec" in ex:
                    print(
                        f"[{hyb_arm}] Reusing completed checkpoint {sum_p.name} "
                        f"(wsl_stage2={ex['wsl_stage2_total_wall_sec']:.2f}s)",
                        flush=True,
                    )
                    return ex, float(ex["windows_qpc_outer_stage2_wall_sec"])
            print(f"=== {label} ===", flush=True)
            qpc_val, _, _ = run_wsl_subcommand_timed(
                [
                    "run-hybrid-stage2",
                    "--stage1-arm",
                    s1_arm,
                    "--hybrid-arm",
                    hyb_arm,
                ]
            )
            doc = json.loads(sum_p.read_text(encoding="utf-8"))
            doc["windows_qpc_outer_stage2_wall_sec"] = qpc_val
            write_json_atomic(sum_p, doc)
            return doc, qpc_val

        wsl_cpu4 = run_or_reuse_wsl_arm(
            "[4/8] Running CPU_4_AUTODOCK_VINA_1_2_7_8X1 (WSL2 Linux x86_64, 8x1 P-cores)",
            "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
        )
        wsl_cpu3 = run_or_reuse_wsl_arm(
            "[5/8] Running CPU_3_GNINA_CNN_SCORING_NONE_8X1 (WSL2, 8x1 P-cores)",
            "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
        )
        hyb1_s2, qpc_hyb1_s2 = run_or_reuse_hybrid_stage2(
            "[6/8] Running HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU Stage 2",
            "CPU_1_KITE3_ARM_A_4X2",
            "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        )
        hyb2_s2, qpc_hyb2_s2 = run_or_reuse_hybrid_stage2(
            "[7/8] Running HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU Stage 2",
            "CPU_2_KITE3_C1_4X2",
            "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        )
        wsl_gpu1 = run_or_reuse_wsl_arm(
            "[8/8] Running GPU_1_STANDALONE_GNINA_DEFAULT_8GPU (8 GPU workers)",
            "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
        )

    finally:
        kernel32.SetProcessAffinityMask(h_proc, orig_p_mask)
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)

    print("=== Running Post-Timing Kayit-24 RMSD Evaluation across all 8 arms ===", flush=True)
    subprocess.run(
        [
            "wsl",
            "-e",
            "/home/user/kite2_wsl/eval_venv/bin/python",
            WSL_HELPER_PY_WSL,
            "evaluate-all-8-arms",
        ],
        check=True,
    )
    eval_96 = json.loads((SPEED_RUNS_DIR / "eval_96_all_8_arms_kayit24.json").read_text(encoding="utf-8"))

    def build_hybrid_summary(stage1_res: dict, stage2_res: dict, qpc_s2: float, hyb_id: str) -> dict:
        s1_wall = float(stage1_res["batch_wall_makespan_sec"])
        s2_wsl_wall = float(stage2_res["wsl_stage2_total_wall_sec"])
        comb_wsl_wall = round(s1_wall + s2_wsl_wall, 6)
        comb_qpc_wall = round(s1_wall + qpc_s2, 6)

        s1_by_pdb = {r["pdb_id"]: r for r in stage1_res["jobs"]}
        s2_by_pdb = {r["pdb_id"]: r for r in stage2_res["jobs"]}
        comb_wall_vals = []
        comb_cpu_vals = []
        for c in cases_96:
            pid = c["pdb_id"]
            r1 = s1_by_pdb[pid]
            r2 = s2_by_pdb[pid]
            comb_wall_vals.append(float(r1["wall_sec"]) + float(r2["gnina_wall_sec"]))
            comb_cpu_vals.append(float(r1["cpu_total_sec"]) + float(r2["cpu_total_sec"]))

        return {
            "arm_id": hyb_id,
            "stage1_arm_id": stage1_res["arm_id"],
            "stage1_batch_wall_sec": s1_wall,
            "stage2_wsl_total_wall_sec": s2_wsl_wall,
            "stage2_windows_qpc_outer_wall_sec": qpc_s2,
            "stage2_subphases_wall_sec": stage2_res["subphases_wall_sec"],
            "batch_wall_makespan_sec": comb_wsl_wall,
            "batch_wall_makespan_outer_qpc_sec": comb_qpc_wall,
            "throughput_complexes_per_min": round(96.0 * 60.0 / comb_wsl_wall, 4),
            "throughput_complexes_per_min_outer_qpc": round(96.0 * 60.0 / comb_qpc_wall, 4),
            "per_complex_wall_sec_stats": compute_dist_stats(comb_wall_vals),
            "per_complex_cpu_total_sec_stats": compute_dist_stats(comb_cpu_vals),
            "stage1_realized_evaluation_counts": stage1_res["realized_evaluation_counts"],
            "stage2_total_pool_poses_scored": stage2_res["total_pool_poses_scored"],
            "stage2_poses_scored_per_complex_stats": stage2_res["poses_scored_per_complex_stats"],
            "stage2_gpu_telemetry": stage2_res["gpu_telemetry"],
            "stage2_b1_verify_summary": stage2_res["b1_verify_summary"],
            "stage2_b3_select_summary": stage2_res["b3_select_summary"],
            "stage2_jobs": stage2_res["jobs"],
        }

    res_hyb1 = build_hybrid_summary(
        res_cpu1, hyb1_s2, qpc_hyb1_s2, "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU"
    )
    res_hyb2 = build_hybrid_summary(
        res_cpu2, hyb2_s2, qpc_hyb2_s2, "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU"
    )

    all_arms_dict = {
        "CPU_1_KITE3_ARM_A_4X2": res_cpu1,
        "CPU_2_KITE3_C1_4X2": res_cpu2,
        "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1": res_cpu_win_vina,
        "CPU_4_AUTODOCK_VINA_1_2_7_8X1": wsl_cpu4,
        "CPU_3_GNINA_CNN_SCORING_NONE_8X1": wsl_cpu3,
        "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU": res_hyb1,
        "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU": res_hyb2,
        "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU": wsl_gpu1,
    }

    # Attach Kayit-24 accuracy to each arm and build compact comparison table
    comparison_table = []
    for arm_id, arm_data in all_arms_dict.items():
        ev = eval_96[arm_id]
        arm_data["kayit24_accuracy_96"] = {
            k: v for k, v in ev.items() if k != "per_complex"
        }
        w_stats = arm_data.get("per_complex_wall_sec_stats") or arm_data.get("per_complex_wall_stats_wsl")
        c_stats = arm_data.get("per_complex_cpu_total_sec_stats") or arm_data.get("per_complex_cpu_total_stats")
        comparison_table.append(
            {
                "arm_id": arm_id,
                "batch_wall_makespan_sec": arm_data["batch_wall_makespan_sec"],
                "throughput_complexes_per_min": arm_data["throughput_complexes_per_min"],
                "per_complex_wall_sec_mean": w_stats["mean"],
                "per_complex_wall_sec_sd": w_stats["sd"],
                "per_complex_wall_sec_median": w_stats["median"],
                "per_complex_wall_sec_iqr": w_stats["iqr"],
                "per_complex_wall_sec_p90": w_stats["p90"],
                "per_complex_wall_sec_p95": w_stats["p95"],
                "per_complex_cpu_sec_mean": c_stats["mean"],
                "per_complex_cpu_sec_median": c_stats["median"],
                "kayit24_top1_hits_le_2A_of_96": ev["top1_hits_le_2A"],
                "kayit24_top1_rate_le_2A_pct": ev["top1_rate_le_2A_pct"],
                "kayit24_top5_rate_le_2A_pct": ev["top5_rate_le_2A_pct"],
                "kayit24_top10_rate_le_2A_pct": ev["top10_rate_le_2A_pct"],
                "kayit24_top1_rmsd_median_A": ev["top1_rmsd_stats_A"]["median"],
            }
        )

    final_doc = {
        "schema_version": "1.0.0",
        "campaign_id": "KITE3_BFHC01_REVISION_20261114",
        "work_package": "WP3",
        "role": "raw_dev",
        "deliverable_id": "CONTROLLED_SPEED_COMPARISON_RESULTS",
        "addresses_findings": ["R06"],
        "generated_at_local": local_now(),
        "generated_at_utc": utc_now(),
        "frozen_plan_reference": {
            "speed_benchmark_frozen_plan_path": str(SPEED_PLAN_JSON),
            "speed_benchmark_frozen_plan_sha256": sha256_file(SPEED_PLAN_JSON),
            "total_complexes": 96,
            "complexes_per_stratum": 32,
            "fixed_seed": 20261201,
            "cpu_affinity_mask_hex": "0x00005555",
            "logical_p_cores": [0, 2, 4, 6, 8, 10, 12, 14],
        },
        "quiet_machine_precheck": quiet_precheck,
        "stage_boundary_accounting_contract": plan["stage_boundary_accounting_contract"],
        "headline_comparison_table_96": comparison_table,
        "pairwise_speed_ratios": {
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
            "hybrid_arm_a_cnn_vs_standalone_gnina_default_speedup_factor": round(
                wsl_gpu1["batch_wall_makespan_sec"] / res_hyb1["batch_wall_makespan_sec"], 4
            ),
            "hybrid_c1_cnn_vs_standalone_gnina_default_speedup_factor": round(
                wsl_gpu1["batch_wall_makespan_sec"] / res_hyb2["batch_wall_makespan_sec"], 4
            ),
            "hybrid_arm_a_cnn_vs_standalone_gnina_default_outer_qpc_speedup_factor": round(
                wsl_gpu1["windows_qpc_outer_batch_wall_sec"] / res_hyb1["batch_wall_makespan_outer_qpc_sec"], 4
            ),
        },
        "arms": all_arms_dict,
    }
    write_json_atomic(RESULTS_JSON, final_doc)
    print("=== CONTROLLED_SPEED_COMPARISON_RESULTS.json WRITTEN SUCCESSFULLY ===", flush=True)
    for row in comparison_table:
        print(
            f"  {row['arm_id']}: makespan={row['batch_wall_makespan_sec']:.2f}s "
            f"({row['throughput_complexes_per_min']:.2f}/min), "
            f"median_wall={row['per_complex_wall_sec_median']:.3f}s, "
            f"Top1={row['kayit24_top1_hits_le_2A_of_96']}/96 ({row['kayit24_top1_rate_le_2A_pct']:.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
