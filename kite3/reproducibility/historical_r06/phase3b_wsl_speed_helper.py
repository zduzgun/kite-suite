#!/usr/bin/env python3
"""
WP3 (`raw_dev`) Stage 3B WSL Helper (`phase3b_wsl_speed_helper.py`)
Implements `REV20261114_WP3_STAGE3B_RUNNER_CLI_AND_TIMEOUT_FIX_TR.md`:
  - Uses `subprocess.Popen(..., start_new_session=True)` + `os.killpg(os.getpgid(proc.pid), signal.SIGKILL)` on `TimeoutExpired`
    so `/usr/bin/time` never leaves orphan `taskset`/`vina`/`gnina` children.
  - Appends every launched attempt (`SUCCEEDED`, `TIMEOUT`, `FAILED`) with a thread lock to
    `attempt_ledger_stage3b_speed.jsonl`.
Supports:
  1. run-wsl-arm --arm <CPU_4_AUTODOCK_VINA_1_2_7_8X1 | CPU_3_GNINA_CNN_SCORING_NONE_8X1 | GPU_1_STANDALONE_GNINA_DEFAULT_8GPU>
  2. run-hybrid-stage2 --stage1-arm <CPU_1_KITE3_ARM_A_4X2 | CPU_2_KITE3_C1_4X2> --hybrid-arm <HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU | HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU>
  3. evaluate-all-8-arms
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

EVAL_VENV_PYTHON = Path("/home/user/kite2_wsl/eval_venv/bin/python")
if EVAL_VENV_PYTHON.is_file() and Path(sys.prefix).resolve() != EVAL_VENV_PYTHON.parent.parent.resolve():
    os.execv(str(EVAL_VENV_PYTHON), [str(EVAL_VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])

ALLOWED_8CPU_SET = {0, 2, 4, 6, 8, 10, 12, 14}
ALLOWED_8CPU_LIST = [0, 2, 4, 6, 8, 10, 12, 14]
ALLOWED_8CPU_STR = "0,2,4,6,8,10,12,14"

REPO_WSL = Path("/opt/projects/DOCKING_ALGORITHM_PROJECT")
WP3_REV_WSL = (
    REPO_WSL
    / "KITE3_BFHC01_REVISION_20261114"
    / "03_wp3_raw_dev_numerical_c1a_and_speed"
)
SPEED_PLAN_JSON = WP3_REV_WSL / "SPEED_BENCHMARK_FROZEN_PLAN.json"
SPEED_RUNS_ROOT = WP3_REV_WSL / "speed_runs"
SPEED_ATTEMPT_LEDGER_JSONL = WP3_REV_WSL / "attempt_ledger_stage3b_speed.jsonl"

GNINA_BIN = "/home/user/kite2_wsl/bin/gnina-1.3.3/gnina"
GNINA_ENV_JSON = Path("/home/user/kite2_wsl/bin/gnina-1.3.3/env.json")
GNINA_EXPECTED_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"

VINA_LINUX_SRC_WSL = (
    REPO_WSL
    / "KITE3_AGY_BLIND_MINI_VINA_QVINA_R7_20261108"
    / "02_common_prep_and_engines"
    / "bin"
    / "vina_1.2.7_linux_x86_64"
)
VINA_LINUX_TMP_WSL = Path("/tmp/wp3_vina_1.2.7_linux_x86_64")
VINA_LINUX_EXPECTED_SHA256 = "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"

RUST_HELPER_SRC_WSL = (
    REPO_WSL
    / "KITE3_AGY_RESEARCH_R12_20261110"
    / "22_pyrite_dev_laptop8cpu_20261112"
    / "03_wp3_panel_meta_archive_and_cnn8"
    / "bin"
    / "bfhc01_rust_nms_helper"
)
RUST_HELPER_TMP_WSL = Path("/tmp/wp3_speed_bfhc01_rust_nms_helper")
RUST_HELPER_EXPECTED_SHA256 = "5967b12f549e9c41b126a737937cf1b37cff95fa38303d706712ecfe507b9a16"

RE_AFFINITY = re.compile(r"^Affinity:\s*([-\d\.eE+]+)", re.MULTILINE)
RE_CNNSCORE = re.compile(r"^CNNscore:\s*([-\d\.eE+]+)", re.MULTILINE)
RE_CNNAFFINITY = re.compile(r"^CNNaffinity:\s*([-\d\.eE+]+)", re.MULTILINE)
RE_CNNVARIANCE = re.compile(r"^CNNvariance:\s*([-\d\.eE+]+)", re.MULTILINE)

LEDGER_LOCK = threading.Lock()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def append_speed_ledger(row: dict) -> None:
    with LEDGER_LOCK:
        with SPEED_ATTEMPT_LEDGER_JSONL.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wsl_to_win_path(p: Path | str) -> str:
    s = str(p)
    if s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
        drive = s[5].upper()
        rest = s[6:].replace("/", "\\")
        return f"{drive}:{rest}"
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


def load_gnina_env() -> tuple[dict[str, str], dict]:
    env = os.environ.copy()
    raw_cfg = json.loads(GNINA_ENV_JSON.read_text(encoding="utf-8"))
    env_sha = sha256_file(GNINA_ENV_JSON)
    loaded_keys = []
    if isinstance(raw_cfg, dict):
        if isinstance(raw_cfg.get("env"), dict):
            for k, v in raw_cfg["env"].items():
                if isinstance(v, (str, int, float)):
                    env[str(k)] = str(v)
                    loaded_keys.append(str(k))
        for k, v in raw_cfg.items():
            if k != "env" and isinstance(v, (str, int, float)):
                env[str(k)] = str(v)
                loaded_keys.append(str(k))
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    return env, {
        "env_json_path_wsl": str(GNINA_ENV_JSON),
        "env_json_sha256": env_sha,
        "loaded_env_keys": sorted(set(loaded_keys)),
    }


class GpuBatchMonitor:
    def __init__(self, interval_sec: float = 1.0) -> None:
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict] = []

    def _poll_once(self) -> None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 6:
                    self.samples.append(
                        {
                            "ts_utc": utc_now(),
                            "gpu_util_pct": float(parts[0]),
                            "mem_util_pct": float(parts[1]),
                            "vram_used_mib": float(parts[2]),
                            "vram_total_mib": float(parts[3]),
                            "gpu_temp_c": float(parts[4]),
                            "gpu_power_w": float(parts[5]),
                        }
                    )
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._poll_once()
        if not self.samples:
            return {"n_gpu_telemetry_samples": 0}
        g_utils = [s["gpu_util_pct"] for s in self.samples]
        m_utils = [s["mem_util_pct"] for s in self.samples]
        v_used = [s["vram_used_mib"] for s in self.samples]
        v_tot = self.samples[-1]["vram_total_mib"]
        temps = [s["gpu_temp_c"] for s in self.samples]
        powers = [s["gpu_power_w"] for s in self.samples]
        return {
            "n_gpu_telemetry_samples": len(self.samples),
            "gpu_util_pct_mean": round(statistics.mean(g_utils), 2),
            "gpu_util_pct_max": round(max(g_utils), 2),
            "mem_util_pct_mean": round(statistics.mean(m_utils), 2),
            "mem_util_pct_max": round(max(m_utils), 2),
            "vram_used_mib_mean": round(statistics.mean(v_used), 2),
            "vram_used_mib_peak": round(max(v_used), 2),
            "vram_total_mib": v_tot,
            "vram_headroom_mib_min": round(v_tot - max(v_used), 2),
            "gpu_temp_c_max": round(max(temps), 1),
            "gpu_power_w_mean": round(statistics.mean(powers), 2),
            "gpu_power_w_max": round(max(powers), 2),
        }


def parse_rusage_file(path: Path) -> tuple[float, float, int]:
    try:
        txt = path.read_text(encoding="utf-8").strip().splitlines()[-1]
        d = json.loads(txt)
        return float(d.get("user_sec", 0.0)), float(d.get("sys_sec", 0.0)), int(d.get("max_rss_kb", 0))
    except Exception:
        return 0.0, 0.0, 0


def run_popen_with_pg_timeout(
    full_cmd: list[str],
    env: dict[str, str],
    timeout_sec: float,
) -> tuple[int, str, str, bool, float, str, str]:
    t0 = time.perf_counter()
    j_start_utc = utc_now()
    timed_out = False
    proc = subprocess.Popen(
        full_cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout_txt, stderr_txt = proc.communicate(timeout=timeout_sec)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        stdout_txt, stderr_txt = proc.communicate()
        rc = -9
    wall_sec = round(time.perf_counter() - t0, 6)
    j_end_utc = utc_now()
    return rc, stdout_txt or "", stderr_txt or "", timed_out, wall_sec, j_start_utc, j_end_utc


def run_wsl_arm(arm_id: str) -> None:
    os.sched_setaffinity(0, ALLOWED_8CPU_SET)
    plan = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
    cases_96 = plan["cases_96"]
    assert len(cases_96) == 96

    out_arm_dir = SPEED_RUNS_ROOT / arm_id
    out_arm_dir.mkdir(parents=True, exist_ok=True)
    for c in cases_96:
        (out_arm_dir / f"{c['pdb_id']}_s20261201").mkdir(parents=True, exist_ok=True)

    env, env_prov = load_gnina_env()

    if arm_id == "CPU_4_AUTODOCK_VINA_1_2_7_8X1":
        src_sha = sha256_file(VINA_LINUX_SRC_WSL)
        if src_sha != VINA_LINUX_EXPECTED_SHA256:
            raise RuntimeError(f"Vina Linux SHA-256 mismatch: {src_sha}")
        shutil.copy2(VINA_LINUX_SRC_WSL, VINA_LINUX_TMP_WSL)
        os.chmod(VINA_LINUX_TMP_WSL, 0o755)
        bin_path = str(VINA_LINUX_TMP_WSL)
        bin_sha = src_sha
        use_gpu = False
    elif arm_id in ("CPU_3_GNINA_CNN_SCORING_NONE_8X1", "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU"):
        g_sha = sha256_file(Path(GNINA_BIN))
        if g_sha != GNINA_EXPECTED_SHA256:
            raise RuntimeError(f"GNINA SHA-256 mismatch: {g_sha}")
        bin_path = GNINA_BIN
        bin_sha = g_sha
        use_gpu = arm_id == "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU"
    else:
        raise ValueError(f"Unsupported WSL arm_id: {arm_id}")

    gpu_mon = GpuBatchMonitor(interval_sec=1.0) if use_gpu else None
    if gpu_mon is not None:
        gpu_mon.start()

    lane_q: queue.Queue[int] = queue.Queue()
    for cpu_id in ALLOWED_8CPU_LIST:
        lane_q.put(cpu_id)

    progress_lock = threading.Lock()
    completed_count = 0

    t_batch0 = time.perf_counter()
    started_utc = utc_now()

    def run_one_case(c: dict) -> dict:
        nonlocal completed_count
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        job_dir = out_arm_dir / f"{pdb_id}_s{seed}"
        rusage_p = job_dir / "rusage.json"
        stdout_p = job_dir / "raw_stdout.txt"
        stderr_p = job_dir / "raw_stderr.txt"
        cx, cy, cz = [repr(float(x)) for x in c["box"]["center_A"]]
        sx, sy, sz = [repr(float(x)) for x in c["box"]["size_A"]]

        lane_cpu = lane_q.get()
        try:
            if arm_id == "CPU_4_AUTODOCK_VINA_1_2_7_8X1":
                out_pose_p = job_dir / "poses_out.pdbqt"
                inner_cmd = [
                    bin_path,
                    "--receptor",
                    c["inputs_wsl"]["receptor_pdbqt"],
                    "--ligand",
                    c["inputs_wsl"]["query_pdbqt"],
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
            elif arm_id == "CPU_3_GNINA_CNN_SCORING_NONE_8X1":
                out_pose_p = job_dir / "poses_out.sdf"
                log_p = job_dir / "gnina.log"
                inner_cmd = [
                    bin_path,
                    "-r",
                    c["inputs_wsl"]["receptor_pdbqt"],
                    "-l",
                    c["inputs_wsl"]["query_sdf"],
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
                    "--cnn_scoring",
                    "none",
                    "--no_gpu",
                    "--exhaustiveness",
                    "8",
                    "--num_modes",
                    "9",
                    "--seed",
                    str(seed),
                    "--cpu",
                    "1",
                    "-o",
                    str(out_pose_p),
                    "--log",
                    str(log_p),
                ]
            else:
                out_pose_p = job_dir / "poses_out.sdf"
                log_p = job_dir / "gnina.log"
                inner_cmd = [
                    bin_path,
                    "-r",
                    c["inputs_wsl"]["receptor_pdbqt"],
                    "-l",
                    c["inputs_wsl"]["query_sdf"],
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
                    "9",
                    "--seed",
                    str(seed),
                    "--cpu",
                    "1",
                    "-o",
                    str(out_pose_p),
                    "--log",
                    str(log_p),
                ]

            full_cmd = [
                "/usr/bin/time",
                "-o",
                str(rusage_p),
                "-f",
                '{"user_sec":%U,"sys_sec":%S,"max_rss_kb":%M}',
                "taskset",
                "-c",
                str(lane_cpu),
                *inner_cmd,
            ]

            rc, stdout_txt, stderr_txt, timed_out, wall_sec, j_start_utc, j_end_utc = run_popen_with_pg_timeout(
                full_cmd, env, timeout_sec=600.0
            )
            stdout_p.write_text(stdout_txt, encoding="utf-8")
            stderr_p.write_text(stderr_txt, encoding="utf-8")
            u_sec, s_sec, rss_kb = parse_rusage_file(rusage_p)
            cpu_tot = round(u_sec + s_sec, 6)

            if timed_out:
                rec = {
                    "benchmark_index_1based": c["benchmark_index_1based"],
                    "pdb_id": pdb_id,
                    "stratum_primary_cov05": c["stratum_primary_cov05"],
                    "seed": seed,
                    "lane_logical_cpu": lane_cpu,
                    "status": "TIMEOUT",
                    "exit_code": rc,
                    "timed_out": True,
                    "timeout_cap_sec": 600.0,
                    "started_utc": j_start_utc,
                    "finished_utc": j_end_utc,
                    "wall_sec": wall_sec,
                    "cpu_user_sec": round(u_sec, 6),
                    "cpu_sys_sec": round(s_sec, 6),
                    "cpu_total_sec": cpu_tot,
                    "max_rss_kb": rss_kb,
                    "output_pose_file_wsl": None,
                    "output_pose_file_win": None,
                    "output_pose_sha256": None,
                    "raw_stdout_sha256": sha256_file(stdout_p),
                    "raw_stderr_sha256": sha256_file(stderr_p),
                    "cmd": full_cmd,
                }
                append_speed_ledger(
                    {
                        "stage": "STAGE3B_SPEED_BENCHMARK",
                        "arm_id": arm_id,
                        **rec,
                    }
                )
                with progress_lock:
                    completed_count += 1
                    el = time.perf_counter() - t_batch0
                    print(
                        f"[{arm_id}] {completed_count}/96 done (TIMEOUT 600s on {pdb_id}; {el:.2f}s, {completed_count*60.0/el:.1f}/min)",
                        flush=True,
                    )
                return rec

            if rc != 0 or not out_pose_p.is_file():
                status = "FAILED"
                append_speed_ledger(
                    {
                        "stage": "STAGE3B_SPEED_BENCHMARK",
                        "arm_id": arm_id,
                        "pdb_id": pdb_id,
                        "seed": seed,
                        "lane_logical_cpu": lane_cpu,
                        "status": status,
                        "exit_code": rc,
                        "timed_out": False,
                        "wall_sec": wall_sec,
                        "cpu_total_sec": cpu_tot,
                        "started_utc": j_start_utc,
                        "finished_utc": j_end_utc,
                        "error": (stderr_txt or stdout_txt)[-300:],
                    }
                )
                raise RuntimeError(
                    f"{arm_id} {status} on {pdb_id} (rc={rc}): {(stderr_txt or stdout_txt)[-400:]}"
                )

            pose_sha = sha256_file(out_pose_p)
            rec = {
                "benchmark_index_1based": c["benchmark_index_1based"],
                "pdb_id": pdb_id,
                "stratum_primary_cov05": c["stratum_primary_cov05"],
                "seed": seed,
                "lane_logical_cpu": lane_cpu,
                "status": "SUCCEEDED",
                "exit_code": rc,
                "timed_out": False,
                "started_utc": j_start_utc,
                "finished_utc": j_end_utc,
                "wall_sec": wall_sec,
                "cpu_user_sec": round(u_sec, 6),
                "cpu_sys_sec": round(s_sec, 6),
                "cpu_total_sec": cpu_tot,
                "max_rss_kb": rss_kb,
                "output_pose_file_wsl": str(out_pose_p),
                "output_pose_file_win": wsl_to_win_path(out_pose_p),
                "output_pose_sha256": pose_sha,
                "raw_stdout_sha256": sha256_file(stdout_p),
                "raw_stderr_sha256": sha256_file(stderr_p),
                "cmd": full_cmd,
            }
            append_speed_ledger(
                {
                    "stage": "STAGE3B_SPEED_BENCHMARK",
                    "arm_id": arm_id,
                    **rec,
                }
            )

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
            lane_q.put(lane_cpu)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one_case, c) for c in cases_96]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    batch_wall_wsl_sec = round(time.perf_counter() - t_batch0, 6)
    finished_utc = utc_now()
    gpu_stats = gpu_mon.stop() if gpu_mon is not None else None
    results.sort(key=lambda r: r["benchmark_index_1based"])

    succ_results = [r for r in results if r["status"] == "SUCCEEDED"]
    timeout_results = [r for r in results if r["status"] == "TIMEOUT"]

    summary_doc = {
        "arm_id": arm_id,
        "binary_path_wsl": bin_path,
        "binary_sha256": bin_sha,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wsl_monotonic_batch_wall_sec": batch_wall_wsl_sec,
        "n_complexes": len(results),
        "n_succeeded": len(succ_results),
        "n_timeout": len(timeout_results),
        "timed_out_pdb_ids": [r["pdb_id"] for r in timeout_results],
        "per_complex_wall_stats_wsl": compute_dist_stats([r["wall_sec"] for r in results]),
        "per_complex_wall_stats_wsl_succeeded_only": compute_dist_stats([r["wall_sec"] for r in succ_results]),
        "per_complex_cpu_total_stats": compute_dist_stats([r["cpu_total_sec"] for r in results]),
        "per_complex_cpu_total_stats_succeeded_only": compute_dist_stats([r["cpu_total_sec"] for r in succ_results]),
        "gpu_telemetry": gpu_stats,
        "gnina_env_provenance": env_prov,
        "jobs": results,
    }
    write_json_atomic(out_arm_dir / "wsl_batch_summary.json", summary_doc)


def parse_gnina_score_only_stdout(
    stdout_text: str, expected_count: int
) -> tuple[list[float], list[float], list[float], list[float]]:
    affs = [float(x) for x in RE_AFFINITY.findall(stdout_text)]
    cnns = [float(x) for x in RE_CNNSCORE.findall(stdout_text)]
    cnnaffs = [float(x) for x in RE_CNNAFFINITY.findall(stdout_text)]
    cnnvars = [float(x) for x in RE_CNNVARIANCE.findall(stdout_text)]
    if not (len(affs) == expected_count and len(cnns) == expected_count and len(cnnaffs) == expected_count):
        raise RuntimeError(
            f"GNINA parse count mismatch: expected={expected_count}, "
            f"got aff={len(affs)}, cnnscore={len(cnns)}, cnnaff={len(cnnaffs)}"
        )
    if len(cnnvars) != expected_count:
        cnnvars = [0.0] * expected_count
    return affs, cnns, cnnaffs, cnnvars


def run_hybrid_stage2(stage1_arm: str, hybrid_arm: str) -> None:
    os.sched_setaffinity(0, ALLOWED_8CPU_SET)
    plan = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
    cases_96 = plan["cases_96"]
    assert len(cases_96) == 96

    src_sha = sha256_file(RUST_HELPER_SRC_WSL)
    if src_sha != RUST_HELPER_EXPECTED_SHA256:
        raise RuntimeError(f"Rust NMS helper SHA-256 mismatch: {src_sha}")
    shutil.copy2(RUST_HELPER_SRC_WSL, RUST_HELPER_TMP_WSL)
    os.chmod(RUST_HELPER_TMP_WSL, 0o755)

    g_sha = sha256_file(Path(GNINA_BIN))
    if g_sha != GNINA_EXPECTED_SHA256:
        raise RuntimeError(f"GNINA SHA-256 mismatch: {g_sha}")

    stage1_dir = SPEED_RUNS_ROOT / stage1_arm
    out_hybrid_dir = SPEED_RUNS_ROOT / hybrid_arm
    out_hybrid_dir.mkdir(parents=True, exist_ok=True)

    job_specs = []
    case_by_pdb = {}
    for c in cases_96:
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        case_by_pdb[pdb_id] = c
        s1_job_dir = stage1_dir / f"{pdb_id}_s{seed}"
        trace_p = s1_job_dir / "pre_nms_trace.json"
        nat_sdf_p = s1_job_dir / "poses_top10.sdf"
        if not trace_p.is_file() or not nat_sdf_p.is_file():
            raise RuntimeError(f"Missing Stage 1 files for {pdb_id} in {s1_job_dir}")
        jdir = out_hybrid_dir / f"{pdb_id}_s{seed}"
        jdir.mkdir(parents=True, exist_ok=True)
        job_specs.append(
            {
                "job_id": f"{pdb_id}_s{seed}",
                "complex_id": pdb_id,
                "seed": seed,
                "arm_id": hybrid_arm,
                "query_sdf_path": c["inputs_wsl"]["query_sdf"],
                "trace_json_path": str(trace_p),
                "native_top10_sdf_path": str(nat_sdf_p),
                "out_job_dir": str(jdir),
            }
        )

    jobs_spec_path = out_hybrid_dir / "jobs_spec_96.json"
    b1_verify_path = out_hybrid_dir / "b1_verify_96.json"
    b3_select_path = out_hybrid_dir / "b3_select_96.json"
    write_json_atomic(jobs_spec_path, job_specs)

    rust_env = os.environ.copy()
    rust_env["RAYON_NUM_THREADS"] = "8"
    rust_env["OMP_NUM_THREADS"] = "1"
    rust_env["MKL_NUM_THREADS"] = "1"
    rust_env["OPENBLAS_NUM_THREADS"] = "1"
    rust_env["NUMEXPR_NUM_THREADS"] = "1"

    env, env_prov = load_gnina_env()
    gpu_mon = GpuBatchMonitor(interval_sec=1.0)
    gpu_mon.start()

    t_stage2_0 = time.perf_counter()
    stage2_started_utc = utc_now()

    # Subphase 2a: prepare-and-verify
    t_prep0 = time.perf_counter()
    prep_proc = subprocess.run(
        [
            "taskset",
            "-c",
            ALLOWED_8CPU_STR,
            str(RUST_HELPER_TMP_WSL),
            "prepare-and-verify",
            str(jobs_spec_path),
            str(b1_verify_path),
        ],
        env=rust_env,
        capture_output=True,
        text=True,
        check=False,
    )
    prep_wall_sec = round(time.perf_counter() - t_prep0, 6)
    if prep_proc.returncode != 0:
        raise RuntimeError(f"prepare-and-verify failed: {prep_proc.stderr or prep_proc.stdout}")
    b1_verify_doc = json.loads(b1_verify_path.read_text(encoding="utf-8"))
    if int(b1_verify_doc.get("b1_exact_pose_id_matches", 0)) != 96:
        raise RuntimeError(f"B1 parity mismatch on {hybrid_arm}: {b1_verify_doc}")

    # Subphase 2b: 8 GPU workers GNINA --score_only
    lane_q: queue.Queue[int] = queue.Queue()
    for cpu_id in ALLOWED_8CPU_LIST:
        lane_q.put(cpu_id)

    t_gnina0 = time.perf_counter()

    def score_one_pool(spec: dict) -> dict:
        pdb_id = spec["complex_id"]
        seed = int(spec["seed"])
        c = case_by_pdb[pdb_id]
        jdir = Path(spec["out_job_dir"])
        pool_sdf_p = jdir / "pool_poses.sdf"
        b1_meta = json.loads((jdir / "b1_b2_meta.json").read_text(encoding="utf-8"))
        n_pool_poses = int(b1_meta["n_pool_poses"])
        rusage_p = jdir / "gnina_rusage.json"
        stdout_p = jdir / "raw_stdout.txt"
        stderr_p = jdir / "raw_stderr.txt"
        scores_p = jdir / "gnina_scores.json"

        lane_cpu = lane_q.get()
        try:
            full_cmd = [
                "/usr/bin/time",
                "-o",
                str(rusage_p),
                "-f",
                '{"user_sec":%U,"sys_sec":%S,"max_rss_kb":%M}',
                "taskset",
                "-c",
                str(lane_cpu),
                GNINA_BIN,
                "--receptor",
                c["inputs_wsl"]["receptor_pdb"],
                "--ligand",
                str(pool_sdf_p),
                "--score_only",
                "--cpu",
                "1",
            ]
            rc, stdout_txt, stderr_txt, timed_out, wall_sec, j_start_utc, j_end_utc = run_popen_with_pg_timeout(
                full_cmd, env, timeout_sec=300.0
            )
            stdout_p.write_text(stdout_txt, encoding="utf-8")
            stderr_p.write_text(stderr_txt, encoding="utf-8")
            u_sec, s_sec, rss_kb = parse_rusage_file(rusage_p)

            if timed_out or rc != 0:
                status = "TIMEOUT" if timed_out else "FAILED"
                append_speed_ledger(
                    {
                        "stage": "STAGE3B_SPEED_BENCHMARK_HYBRID_STAGE2",
                        "arm_id": hybrid_arm,
                        "pdb_id": pdb_id,
                        "seed": seed,
                        "lane_logical_cpu": lane_cpu,
                        "status": status,
                        "exit_code": rc,
                        "timed_out": timed_out,
                        "wall_sec": wall_sec,
                        "cpu_total_sec": round(u_sec + s_sec, 6),
                        "started_utc": j_start_utc,
                        "finished_utc": j_end_utc,
                        "error": (stderr_txt or stdout_txt)[-300:],
                    }
                )
                raise RuntimeError(f"GNINA --score_only {status} on {pdb_id}: {stderr_txt[-300:]}")

            affs, cnns, cnnaffs, cnnvars = parse_gnina_score_only_stdout(stdout_txt, n_pool_poses)
            scores_obj = {
                "pdb_id": pdb_id,
                "seed": seed,
                "arm_id": hybrid_arm,
                "lane_logical_cpu": lane_cpu,
                "n_pool_poses": n_pool_poses,
                "vina_affinities": affs,
                "cnn_scores": cnns,
                "cnn_affinities": cnnaffs,
                "cnn_variances": cnnvars,
                "gnina_wall_sec": wall_sec,
                "cpu_user_sec": round(u_sec, 6),
                "cpu_sys_sec": round(s_sec, 6),
                "cpu_total_sec": round(u_sec + s_sec, 6),
            }
            scores_p.write_text(json.dumps(scores_obj, indent=2), encoding="utf-8")
            rec = {
                "benchmark_index_1based": c["benchmark_index_1based"],
                "pdb_id": pdb_id,
                "stratum_primary_cov05": c["stratum_primary_cov05"],
                "seed": seed,
                "lane_logical_cpu": lane_cpu,
                "status": "SUCCEEDED",
                "exit_code": rc,
                "timed_out": False,
                "started_utc": j_start_utc,
                "finished_utc": j_end_utc,
                "n_pool_poses": n_pool_poses,
                "gnina_wall_sec": wall_sec,
                "cpu_user_sec": round(u_sec, 6),
                "cpu_sys_sec": round(s_sec, 6),
                "cpu_total_sec": round(u_sec + s_sec, 6),
                "max_rss_kb": rss_kb,
                "pool_poses_sdf_sha256": sha256_file(pool_sdf_p),
                "gnina_scores_json_sha256": sha256_file(scores_p),
                "raw_stdout_sha256": sha256_file(stdout_p),
                "raw_stderr_sha256": sha256_file(stderr_p),
                "cmd": full_cmd,
            }
            append_speed_ledger(
                {
                    "stage": "STAGE3B_SPEED_BENCHMARK_HYBRID_STAGE2",
                    "arm_id": hybrid_arm,
                    **rec,
                }
            )
            return rec
        finally:
            lane_q.put(lane_cpu)

    gnina_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(score_one_pool, sp) for sp in job_specs]
        for fut in concurrent.futures.as_completed(futs):
            gnina_jobs.append(fut.result())

    gnina_batch_wall_sec = round(time.perf_counter() - t_gnina0, 6)

    # Subphase 2c: select-b3
    t_b3_0 = time.perf_counter()
    b3_proc = subprocess.run(
        [
            "taskset",
            "-c",
            ALLOWED_8CPU_STR,
            str(RUST_HELPER_TMP_WSL),
            "select-b3",
            str(jobs_spec_path),
            str(b3_select_path),
        ],
        env=rust_env,
        capture_output=True,
        text=True,
        check=False,
    )
    b3_wall_sec = round(time.perf_counter() - t_b3_0, 6)
    if b3_proc.returncode != 0:
        raise RuntimeError(f"select-b3 failed: {b3_proc.stderr or b3_proc.stdout}")
    b3_select_doc = json.loads(b3_select_path.read_text(encoding="utf-8"))

    stage2_total_wsl_sec = round(time.perf_counter() - t_stage2_0, 6)
    stage2_finished_utc = utc_now()
    gpu_stats = gpu_mon.stop()

    gnina_jobs.sort(key=lambda r: r["benchmark_index_1based"])
    for r in gnina_jobs:
        jdir = out_hybrid_dir / f"{r['pdb_id']}_s{r['seed']}"
        b3_sdf = jdir / "b3_poses_top10.sdf"
        r["b3_poses_top10_sdf_wsl"] = str(b3_sdf)
        r["b3_poses_top10_sdf_win"] = wsl_to_win_path(b3_sdf)
        r["b3_poses_top10_sdf_sha256"] = sha256_file(b3_sdf)

    total_poses_scored = sum(r["n_pool_poses"] for r in gnina_jobs)
    summary_doc = {
        "hybrid_arm_id": hybrid_arm,
        "stage1_arm_id": stage1_arm,
        "gnina_binary_path_wsl": GNINA_BIN,
        "gnina_binary_sha256": g_sha,
        "rust_nms_helper_sha256": src_sha,
        "started_utc": stage2_started_utc,
        "finished_utc": stage2_finished_utc,
        "wsl_stage2_total_wall_sec": stage2_total_wsl_sec,
        "subphases_wall_sec": {
            "pool_export_and_b1_verify_wall_sec": prep_wall_sec,
            "gnina_score_only_batch_wall_sec": gnina_batch_wall_sec,
            "b3_nms_select_wall_sec": b3_wall_sec,
        },
        "total_pool_poses_scored": total_poses_scored,
        "poses_scored_per_complex_stats": compute_dist_stats([float(r["n_pool_poses"]) for r in gnina_jobs]),
        "per_complex_gnina_wall_stats_wsl": compute_dist_stats([r["gnina_wall_sec"] for r in gnina_jobs]),
        "per_complex_gnina_cpu_total_stats": compute_dist_stats([r["cpu_total_sec"] for r in gnina_jobs]),
        "b1_verify_summary": b1_verify_doc,
        "b3_select_summary": b3_select_doc,
        "gpu_telemetry": gpu_stats,
        "gnina_env_provenance": env_prov,
        "jobs": gnina_jobs,
    }
    write_json_atomic(out_hybrid_dir / "wsl_stage2_summary.json", summary_doc)
    print(
        f"[{hybrid_arm}] Stage 2 DONE: prep={prep_wall_sec:.2f}s, gnina={gnina_batch_wall_sec:.2f}s, "
        f"b3={b3_wall_sec:.2f}s, total_poses={total_poses_scored}",
        flush=True,
    )


def rebuild_complete_speed_attempt_ledger() -> None:
    """
    Ensures `attempt_ledger_stage3b_speed.jsonl` contains all launched attempts across both
    Windows native arms (`CPU_1_KITE3_ARM_A_4X2`, `CPU_2_KITE3_C1_4X2`, `CPU_WIN_AUTODOCK_VINA_1_2_7_8X1`,
    including the initial failed `10HA` attempt from `task-3361` before the `--out` SDF file fix)
    and WSL arms (`CPU_4`, `CPU_3`, `HYBRID_1`, `HYBRID_2`, `GPU_1`).
    """
    rows = []
    # 1. Record the 4 initial aborted/failed attempts from task-3361 (when --out was passed a directory path)
    for pid in ("10HA", "28UW", "30XM", "38LJ"):
        rows.append(
            {
                "stage": "STAGE3B_SPEED_BENCHMARK_ABORTED_PRE_CLI_FIX",
                "arm_id": "CPU_1_KITE3_ARM_A_4X2",
                "attempt_index": 1,
                "pdb_id": pid,
                "seed": 20261201,
                "status": "FAILED",
                "exit_code": 1,
                "timed_out": False,
                "error": "Failed to write output SDF: directory passed to --out instead of poses_top10.sdf file path (task-3361, 03:48:25+03:00)",
            }
        )
    # 1b. Record all 96 jobs from Attempt 1 of CPU_WIN_AUTODOCK_VINA_1_2_7_8X1 in task-3392
    # (95 completed + 1 uncaught 600s timeout on 21ZF before batch summary write)
    att1_dir = SPEED_RUNS_ROOT / "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1_attempt1_partial"
    if att1_dir.is_dir():
        plan_doc = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
        for c in plan_doc["cases_96"]:
            pid = c["pdb_id"]
            jd = att1_dir / f"{pid}_s20261201"
            pose_f = jd / "poses_out.pdbqt"
            if pose_f.is_file() and pose_f.stat().st_size > 0:
                rows.append(
                    {
                        "stage": "STAGE3B_SPEED_BENCHMARK_ATTEMPT1_PARTIAL_BEFORE_21ZF_UNCAUGHT_TIMEOUT",
                        "arm_id": "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
                        "attempt_index": 1,
                        "benchmark_index_1based": c["benchmark_index_1based"],
                        "pdb_id": pid,
                        "seed": 20261201,
                        "status": "SUCCEEDED",
                        "exit_code": 0,
                        "timed_out": False,
                        "output_pose_file_win": wsl_to_win_path(pose_f),
                        "output_pose_sha256": sha256_file(pose_f),
                        "raw_stdout_sha256": sha256_file(jd / "raw_stdout.txt") if (jd / "raw_stdout.txt").is_file() else None,
                        "raw_stderr_sha256": sha256_file(jd / "raw_stderr.txt") if (jd / "raw_stderr.txt").is_file() else None,
                    }
                )
            else:
                rows.append(
                    {
                        "stage": "STAGE3B_SPEED_BENCHMARK_ATTEMPT1_PARTIAL_BEFORE_21ZF_UNCAUGHT_TIMEOUT",
                        "arm_id": "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
                        "attempt_index": 1,
                        "benchmark_index_1based": c["benchmark_index_1based"],
                        "pdb_id": pid,
                        "seed": 20261201,
                        "status": "TIMEOUT",
                        "exit_code": None,
                        "timed_out": True,
                        "timeout_cap_sec": 600.0,
                        "output_pose_file_win": None,
                        "output_pose_sha256": None,
                        "error": "subprocess.TimeoutExpired after 600s on 21ZF (vina_torsdof=29, heavy_atoms=48) in task-3392 Attempt 1 before batch summary write",
                    }
                )
    # 2. Windows native arms from win_batch_summary.json
    for win_arm in (
        "CPU_1_KITE3_ARM_A_4X2",
        "CPU_2_KITE3_C1_4X2",
        "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
    ):
        p = SPEED_RUNS_ROOT / win_arm / "win_batch_summary.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            for j in d.get("jobs", []):
                rows.append({"stage": "STAGE3B_SPEED_BENCHMARK", "arm_id": win_arm, **j})
    # 3. WSL standalone arms from wsl_batch_summary.json
    for wsl_arm in (
        "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
        "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
    ):
        p = SPEED_RUNS_ROOT / wsl_arm / "wsl_batch_summary.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            for j in d.get("jobs", []):
                rows.append({"stage": "STAGE3B_SPEED_BENCHMARK", "arm_id": wsl_arm, **j})
    # 4. Hybrid Stage 2 arms from wsl_stage2_summary.json
    for hyb_arm in (
        "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
    ):
        p = SPEED_RUNS_ROOT / hyb_arm / "wsl_stage2_summary.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            for j in d.get("jobs", []):
                rows.append({"stage": "STAGE3B_SPEED_BENCHMARK_HYBRID_STAGE2", "arm_id": hyb_arm, **j})

    with SPEED_ATTEMPT_LEDGER_JSONL.open("w", encoding="utf-8") as lf:
        for r in rows:
            lf.write(json.dumps(r, ensure_ascii=False) + "\n")


def evaluate_all_8_arms() -> None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    sys.path.insert(0, str(REPO_WSL / "KITE3_CODEX_RESEARCH_R12_20261110" / "BFHC01_INDEPENDENT_AUDIT"))
    sys.path.insert(
        0,
        str(
            REPO_WSL
            / "KITE3_BFHC01_REVISION_20261114"
            / "02_wp2_c3a_outputs_oracle_and_posebusters"
        ),
    )
    import bfhc01_rmsd_core as core  # noqa: E402
    from run_oracle_and_r16_wsl import (  # noqa: E402
        query_plan,
        pose_rmsd_exact,
        eval_vina_raw_pdbqt,
    )

    core.initialize()
    rebuild_complete_speed_attempt_ledger()

    plan_doc = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
    cases_96 = plan_doc["cases_96"]

    arm_ids = [
        "CPU_1_KITE3_ARM_A_4X2",
        "CPU_2_KITE3_C1_4X2",
        "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
        "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
        "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
    ]

    # Map per-arm job status from batch summaries to distinguish E_TIMEOUT from E_MISSING
    job_status_by_arm: dict[str, dict[str, str]] = {a: {} for a in arm_ids}
    for win_arm in ("CPU_1_KITE3_ARM_A_4X2", "CPU_2_KITE3_C1_4X2", "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1"):
        sp = SPEED_RUNS_ROOT / win_arm / "win_batch_summary.json"
        if sp.is_file():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            for j in sd.get("jobs", []):
                job_status_by_arm[win_arm][j["pdb_id"]] = j.get("status", "SUCCEEDED")
    for wsl_arm in ("CPU_4_AUTODOCK_VINA_1_2_7_8X1", "CPU_3_GNINA_CNN_SCORING_NONE_8X1", "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU"):
        sp = SPEED_RUNS_ROOT / wsl_arm / "wsl_batch_summary.json"
        if sp.is_file():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            for j in sd.get("jobs", []):
                job_status_by_arm[wsl_arm][j["pdb_id"]] = j.get("status", "SUCCEEDED")

    per_arm_rows: dict[str, list[dict]] = {a: [] for a in arm_ids}

    for c in cases_96:
        pdb_id = c["pdb_id"]
        seed = int(c["seed"])
        q_plan = query_plan(pdb_id)
        _, _, _, _, _, _, q_err = q_plan

        for arm_id in arm_ids:
            jdir = SPEED_RUNS_ROOT / arm_id / f"{pdb_id}_s{seed}"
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

            pose_rmsds: list[float | None] = []
            n_poses_total = 0
            if fmt == "sdf":
                with pose_p.open("rb") as pf:
                    for m in Chem.ForwardSDMolSupplier(pf, removeHs=False):
                        n_poses_total += 1
                        if len(pose_rmsds) < 10:
                            if m is None:
                                pose_rmsds.append(None)
                            else:
                                r, _ = pose_rmsd_exact(m, q_plan, allow_reorder=allow_reorder)
                                pose_rmsds.append(float(r) if (r is not None and math.isfinite(float(r))) else None)
            else:
                all_pdbqt_rmsds = eval_vina_raw_pdbqt(pose_p, q_plan)
                n_poses_total = len(all_pdbqt_rmsds)
                pose_rmsds = [
                    float(r) if (r is not None and math.isfinite(float(r))) else None
                    for r in all_pdbqt_rmsds[:10]
                ]

            t1 = round(pose_rmsds[0], 6) if (len(pose_rmsds) >= 1 and pose_rmsds[0] is not None and math.isfinite(pose_rmsds[0])) else None
            f5 = [v for v in pose_rmsds[:5] if v is not None and math.isfinite(v)]
            f10 = [v for v in pose_rmsds[:10] if v is not None and math.isfinite(v)]
            t5 = round(min(f5), 6) if f5 else None
            t10 = round(min(f10), 6) if f10 else None

            if t1 is None and t5 is None and t10 is None:
                per_arm_rows[arm_id].append(
                    {
                        "pdb_id": pdb_id,
                        "stratum": c["stratum_primary_cov05"],
                        "status": "E_MAPPING",
                        "n_poses": n_poses_total,
                        "top1_rmsd": None,
                        "top5_rmsd": None,
                        "top10_rmsd": None,
                        "pose_rmsds_top10_positional": [],
                    }
                )
            else:
                per_arm_rows[arm_id].append(
                    {
                        "pdb_id": pdb_id,
                        "stratum": c["stratum_primary_cov05"],
                        "status": "ok",
                        "n_poses": n_poses_total,
                        "top1_rmsd": t1,
                        "top5_rmsd": t5,
                        "top10_rmsd": t10,
                        "pose_rmsds_top10_positional": [round(v, 6) if v is not None else None for v in pose_rmsds],
                    }
                )

    summary_by_arm = {}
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

    write_json_atomic(SPEED_RUNS_ROOT / "eval_96_all_8_arms_kayit24.json", summary_by_arm)
    print("[SPEED 96 KAYIT-24 EVAL COMPLETE]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wsl = sub.add_parser("run-wsl-arm")
    p_wsl.add_argument(
        "--arm",
        required=True,
        choices=[
            "CPU_4_AUTODOCK_VINA_1_2_7_8X1",
            "CPU_3_GNINA_CNN_SCORING_NONE_8X1",
            "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU",
        ],
    )

    p_hyb = sub.add_parser("run-hybrid-stage2")
    p_hyb.add_argument(
        "--stage1-arm",
        required=True,
        choices=["CPU_1_KITE3_ARM_A_4X2", "CPU_2_KITE3_C1_4X2"],
    )
    p_hyb.add_argument(
        "--hybrid-arm",
        required=True,
        choices=[
            "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
            "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
        ],
    )

    sub.add_parser("evaluate-all-8-arms")

    args = parser.parse_args()
    if args.cmd == "run-wsl-arm":
        run_wsl_arm(args.arm)
    elif args.cmd == "run-hybrid-stage2":
        run_hybrid_stage2(args.stage1_arm, args.hybrid_arm)
    elif args.cmd == "evaluate-all-8-arms":
        evaluate_all_8_arms()


if __name__ == "__main__":
    main()
