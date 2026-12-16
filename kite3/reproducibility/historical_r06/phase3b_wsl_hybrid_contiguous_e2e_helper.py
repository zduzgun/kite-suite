#!/usr/bin/env python3
"""
WP3 (`raw_dev`) Stage 3B WSL Contiguous Hybrid E2E Helper (`phase3b_wsl_hybrid_contiguous_e2e_helper.py`)
Implements `REV20261114_WP3_HYBRID_CONTIGUOUS_E2E_AND_STAGE_SUM_LABELS_TR.md`:
  - `stage-binaries`: copies `bfhc01_rust_nms_helper` to `/tmp/wp3_speed_bfhc01_rust_nms_helper` and verifies SHA-256 before the outer QPC timer starts.
  - `run-contiguous-stage2 --hybrid-arm <HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8 | HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8>`:
    executes `prepare-and-verify` -> 8-worker GPU `gnina --score_only` -> `select-b3` (`96/96` `b3_poses_top10.sdf` written to disk) with minimal overhead inside the contiguous E2E timer.
  - `post-evaluate-contiguous-hybrids`: runs Kayit-24 RMSD evaluation and SHA-256 verification after the outer QPC timer closes.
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

GNINA_BIN = "/home/user/kite2_wsl/bin/gnina-1.3.3/gnina"
GNINA_ENV_JSON = Path("/home/user/kite2_wsl/bin/gnina-1.3.3/env.json")
GNINA_EXPECTED_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"

RUST_HELPER_SRC_WSL = (
    REPO_WSL
    / "KITE3_AGY_RESEARCH_R12_20261110"
    / "22_pyrite_dev_laptop8cpu_20261112"
    / "03_wp3_panel_meta_archive_and_cnn8"
    / "bin"
    / "bfhc01_rust_nms_helper"
)
RUST_HELPER_TMP_WSL = Path("/home/user/kite2_wsl/bin/bfhc01_rust_nms_helper")
RUST_HELPER_EXPECTED_SHA256 = "5967b12f549e9c41b126a737937cf1b37cff95fa38303d706712ecfe507b9a16"

RE_AFFINITY = re.compile(r"^Affinity:\s*([-\d\.eE+]+)", re.MULTILINE)
RE_CNNSCORE = re.compile(r"^CNNscore:\s*([-\d\.eE+]+)", re.MULTILINE)
RE_CNNAFFINITY = re.compile(r"^CNNaffinity:\s*([-\d\.eE+]+)", re.MULTILINE)
RE_CNNVARIANCE = re.compile(r"^CNNvariance:\s*([-\d\.eE+]+)", re.MULTILINE)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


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


def stage_binaries() -> None:
    src_sha = sha256_file(RUST_HELPER_SRC_WSL)
    if src_sha != RUST_HELPER_EXPECTED_SHA256:
        raise RuntimeError(f"Rust NMS helper SHA-256 mismatch: {src_sha}")
    RUST_HELPER_TMP_WSL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RUST_HELPER_SRC_WSL, RUST_HELPER_TMP_WSL)
    os.chmod(RUST_HELPER_TMP_WSL, 0o755)
    dst_sha = sha256_file(RUST_HELPER_TMP_WSL)
    if dst_sha != RUST_HELPER_EXPECTED_SHA256:
        raise RuntimeError(f"Staged Rust NMS helper SHA-256 mismatch: {dst_sha}")
    g_sha = sha256_file(Path(GNINA_BIN))
    if g_sha != GNINA_EXPECTED_SHA256:
        raise RuntimeError(f"GNINA SHA-256 mismatch: {g_sha}")
    print(f"[WSL STAGE BINARIES OK] rust_helper={dst_sha[:12]}... at {RUST_HELPER_TMP_WSL}, gnina={g_sha[:12]}...", flush=True)


def run_contiguous_stage2(hybrid_arm: str) -> None:
    """
    Runs inside the outer Windows QPC contiguous E2E timer:
      1. `prepare-and-verify` (`96` pools)
      2. `8` GPU workers `gnina --score_only` (`96` pools)
      3. `select-b3` (`96/96` `b3_poses_top10.sdf` written to disk)
    Exits immediately after `select-b3` finishes and writes `stage2_raw_timing.json`.
    """
    os.sched_setaffinity(0, ALLOWED_8CPU_SET)
    out_hybrid_dir = SPEED_RUNS_ROOT / hybrid_arm
    jobs_spec_path = out_hybrid_dir / "jobs_spec_96.json"
    b1_verify_path = out_hybrid_dir / "b1_verify_96.json"
    b3_select_path = out_hybrid_dir / "b3_select_96.json"

    job_specs = json.loads(jobs_spec_path.read_text(encoding="utf-8"))
    env, env_prov = load_gnina_env()

    rust_env = os.environ.copy()
    rust_env["RAYON_NUM_THREADS"] = "8"
    rust_env["OMP_NUM_THREADS"] = "1"
    rust_env["MKL_NUM_THREADS"] = "1"
    rust_env["OPENBLAS_NUM_THREADS"] = "1"
    rust_env["NUMEXPR_NUM_THREADS"] = "1"

    t_stage2_0 = time.perf_counter()
    stage2_started_utc = utc_now()

    # Subphase 2a: prepare-and-verify
    t_prep0 = time.perf_counter()
    prep_started_utc = utc_now()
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
    prep_finished_utc = utc_now()
    if prep_proc.returncode != 0:
        raise RuntimeError(f"prepare-and-verify failed on {hybrid_arm}: {prep_proc.stderr or prep_proc.stdout}")

    # Subphase 2b: 8 GPU workers GNINA --score_only
    lane_q: queue.Queue[int] = queue.Queue()
    for cpu_id in ALLOWED_8CPU_LIST:
        lane_q.put(cpu_id)

    t_gnina0 = time.perf_counter()
    gnina_started_utc = utc_now()

    def score_one_pool(spec: dict) -> dict:
        pdb_id = spec["complex_id"]
        seed = int(spec["seed"])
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
                spec["receptor_pdb_wsl"],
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

            if timed_out or rc != 0:
                status = "TIMEOUT" if timed_out else "FAILED"
                return {
                    "benchmark_index_1based": spec["benchmark_index_1based"],
                    "pdb_id": pdb_id,
                    "stratum_primary_cov05": spec["stratum_primary_cov05"],
                    "seed": seed,
                    "lane_logical_cpu": lane_cpu,
                    "status": status,
                    "exit_code": rc,
                    "timed_out": timed_out,
                    "started_utc": j_start_utc,
                    "finished_utc": j_end_utc,
                    "n_pool_poses": n_pool_poses,
                    "gnina_wall_sec": wall_sec,
                    "cmd": full_cmd,
                    "error": (stderr_txt or stdout_txt)[-300:],
                }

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
            }
            scores_p.write_text(json.dumps(scores_obj), encoding="utf-8")
            return {
                "benchmark_index_1based": spec["benchmark_index_1based"],
                "pdb_id": pdb_id,
                "stratum_primary_cov05": spec["stratum_primary_cov05"],
                "seed": seed,
                "lane_logical_cpu": lane_cpu,
                "status": "SUCCEEDED",
                "exit_code": rc,
                "timed_out": False,
                "started_utc": j_start_utc,
                "finished_utc": j_end_utc,
                "n_pool_poses": n_pool_poses,
                "gnina_wall_sec": wall_sec,
                "cmd": full_cmd,
            }
        finally:
            lane_q.put(lane_cpu)

    gnina_jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(score_one_pool, sp) for sp in job_specs]
        for fut in concurrent.futures.as_completed(futs):
            gnina_jobs.append(fut.result())

    gnina_batch_wall_sec = round(time.perf_counter() - t_gnina0, 6)
    gnina_finished_utc = utc_now()

    failed_gnina = [r for r in gnina_jobs if r["status"] != "SUCCEEDED"]
    if failed_gnina:
        write_json_atomic(out_hybrid_dir / "stage2_raw_timing.json", {"failed_gnina": failed_gnina})
        with (WP3_REV_WSL / "attempt_ledger_stage3b_hybrid_contiguous_e2e.jsonl").open("a", encoding="utf-8") as lf:
            for r in gnina_jobs:
                lf.write(
                    json.dumps(
                        {"stage": "STAGE3B_HYBRID_CONTIGUOUS_E2E_STAGE2_GNINA_SCORE_ONLY", "arm_id": hybrid_arm, **r},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        raise RuntimeError(f"GNINA --score_only failed in contiguous Stage 2: {failed_gnina[0]}")

    # Subphase 2c: select-b3 (writes all 96/96 b3_poses_top10.sdf files to disk)
    t_b3_0 = time.perf_counter()
    b3_started_utc = utc_now()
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
    b3_finished_utc = utc_now()
    if b3_proc.returncode != 0:
        raise RuntimeError(f"select-b3 failed on {hybrid_arm}: {b3_proc.stderr or b3_proc.stdout}")

    stage2_total_wsl_sec = round(time.perf_counter() - t_stage2_0, 6)
    stage2_finished_utc = utc_now()

    raw_timing_doc = {
        "hybrid_arm_id": hybrid_arm,
        "started_utc": stage2_started_utc,
        "finished_utc": stage2_finished_utc,
        "wsl_stage2_total_wall_sec": stage2_total_wsl_sec,
        "subphases_wall_sec": {
            "pool_export_and_b1_verify_wall_sec": prep_wall_sec,
            "gnina_score_only_batch_wall_sec": gnina_batch_wall_sec,
            "b3_nms_select_wall_sec": b3_wall_sec,
        },
        "subphases_utc": {
            "prep_started_utc": prep_started_utc,
            "prep_finished_utc": prep_finished_utc,
            "gnina_started_utc": gnina_started_utc,
            "gnina_finished_utc": gnina_finished_utc,
            "b3_started_utc": b3_started_utc,
            "b3_finished_utc": b3_finished_utc,
        },
        "gnina_env_provenance": env_prov,
        "jobs_raw": gnina_jobs,
    }
    write_json_atomic(out_hybrid_dir / "stage2_raw_timing.json", raw_timing_doc)


def post_evaluate_contiguous_hybrids() -> None:
    """
    Runs strictly AFTER both contiguous E2E timers have closed:
      - Enriches Stage 2 job records with rusage CPU times and SHA-256 hashes.
      - Verifies 96/96 byte-identical `b3_poses_top10.sdf` parity with the separately timed hybrid arms.
      - Evaluates Kayit-24 RMSD accuracy across all 96 complexes for both contiguous E2E hybrid arms.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    sys.path.insert(0, str(REPO_WSL / "KITE" / "src"))
    sys.path.insert(0, str(REPO_WSL / "KITE" / "tools"))
    from kitedock import evalkit  # noqa: E402
    from bench_f.f3_mapping import strip_hydrogens  # noqa: E402
    from bench_f.f3_record24 import mapping_targets_noh_p  # noqa: E402

    plan = json.loads(SPEED_PLAN_JSON.read_text(encoding="utf-8"))
    cases_96 = plan["cases_96"]
    exp21_ledger_wsl = (
        REPO_WSL
        / "KITE3_AGY_RESEARCH_R12_20261110"
        / "21_benchf_c1_a_cnn_windows_20261111"
        / "03_independent_producer_eval_synthesis"
        / "benchf_1512_complex_archive_seed20261201_and_3seed_ledger.json"
    )
    exp21_ledger = json.loads(exp21_ledger_wsl.read_text(encoding="utf-8"))
    exp21_by_pdb = {r["pdb_id"]: r for r in exp21_ledger["rows"]}

    pairs = [
        (
            "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8",
            "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
            "CPU_1_KITE3_ARM_A_4X2",
        ),
        (
            "HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8",
            "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
            "CPU_2_KITE3_C1_4X2",
        ),
    ]

    out_eval = {}
    for e2e_arm, sep_hyb_arm, sep_s1_arm in pairs:
        out_hybrid_dir = SPEED_RUNS_ROOT / e2e_arm
        raw_doc = json.loads((out_hybrid_dir / "stage2_raw_timing.json").read_text(encoding="utf-8"))
        b1_verify_doc = json.loads((out_hybrid_dir / "b1_verify_96.json").read_text(encoding="utf-8"))
        b3_select_doc = json.loads((out_hybrid_dir / "b3_select_96.json").read_text(encoding="utf-8"))

        jobs_raw = raw_doc["jobs_raw"]
        jobs_raw.sort(key=lambda r: r["benchmark_index_1based"])

        s1_byte_identical = 0
        b3_byte_identical = 0
        for r in jobs_raw:
            pdb_id = r["pdb_id"]
            seed = int(r["seed"])
            jdir = out_hybrid_dir / "stage2_cnn" / f"{pdb_id}_s{seed}"
            s1_jdir = out_hybrid_dir / "stage1_native" / f"{pdb_id}_s{seed}"
            u_sec, s_sec, rss_kb = parse_rusage_file(jdir / "gnina_rusage.json")
            r["cpu_user_sec"] = round(u_sec, 6)
            r["cpu_sys_sec"] = round(s_sec, 6)
            r["cpu_total_sec"] = round(u_sec + s_sec, 6)
            r["max_rss_kb"] = rss_kb
            r["pool_poses_sdf_sha256"] = sha256_file(jdir / "pool_poses.sdf")
            r["gnina_scores_json_sha256"] = sha256_file(jdir / "gnina_scores.json")
            r["raw_stdout_sha256"] = sha256_file(jdir / "raw_stdout.txt")
            r["raw_stderr_sha256"] = sha256_file(jdir / "raw_stderr.txt")
            b3_sdf = jdir / "b3_poses_top10.sdf"
            r["b3_poses_top10_sdf_wsl"] = str(b3_sdf)
            r["b3_poses_top10_sdf_win"] = wsl_to_win_path(b3_sdf)
            r["b3_poses_top10_sdf_sha256"] = sha256_file(b3_sdf)

            sep_s1_sdf = SPEED_RUNS_ROOT / sep_s1_arm / f"{pdb_id}_s{seed}" / "poses_top10.sdf"
            e2e_s1_sdf = s1_jdir / "poses_top10.sdf"
            if sep_s1_sdf.is_file() and e2e_s1_sdf.is_file() and sha256_file(sep_s1_sdf) == sha256_file(e2e_s1_sdf):
                s1_byte_identical += 1

            sep_b3_sdf = SPEED_RUNS_ROOT / sep_hyb_arm / f"{pdb_id}_s{seed}" / "b3_poses_top10.sdf"
            if sep_b3_sdf.is_file() and b3_sdf.is_file() and sha256_file(sep_b3_sdf) == r["b3_poses_top10_sdf_sha256"]:
                b3_byte_identical += 1

        # Kayit-24 RMSD evaluation across 96 complexes
        rows_k24 = []
        for c in cases_96:
            pdb_id = c["pdb_id"]
            seed = int(c["seed"])
            e21 = exp21_by_pdb[pdb_id]
            ref_sdf_wsl = REPO_WSL / Path(e21["reference_crystal_sdf_relpath_win"].replace("\\", "/"))
            q_sdf_wsl = Path(c["inputs_wsl"]["query_sdf"])
            with q_sdf_wsl.open("rb") as f:
                q_mol = next(Chem.ForwardSDMolSupplier(f, removeHs=False))
            q_noh = strip_hydrogens(q_mol)

            targets = mapping_targets_noh_p(q_noh, ref_sdf_wsl)
            ctx_k24 = object.__new__(evalkit.Context)
            ctx_k24.targets = targets

            b3_sdf = out_hybrid_dir / "stage2_cnn" / f"{pdb_id}_s{seed}" / "b3_poses_top10.sdf"
            rmsds = []
            n_poses_total = 0
            with b3_sdf.open("rb") as pf:
                for m in Chem.ForwardSDMolSupplier(pf, removeHs=False):
                    if m is not None:
                        n_poses_total += 1
                        if len(rmsds) < 10:
                            m_noh = strip_hydrogens(m)
                            rm = float(ctx_k24.rmsd(m_noh.GetConformer().GetPositions()))
                            if math.isfinite(rm):
                                rmsds.append(rm)
            rows_k24.append(
                {
                    "pdb_id": pdb_id,
                    "stratum": c["stratum_primary_cov05"],
                    "status": "ok" if rmsds else "E_MAPPING",
                    "n_poses": n_poses_total,
                    "top1_rmsd": round(rmsds[0], 6) if rmsds else None,
                    "top5_rmsd": round(min(rmsds[:5]), 6) if rmsds else None,
                    "top10_rmsd": round(min(rmsds[:10]), 6) if rmsds else None,
                }
            )

        valid_top1 = [r["top1_rmsd"] for r in rows_k24 if r["status"] == "ok" and r["top1_rmsd"] is not None]
        valid_top5 = [r["top5_rmsd"] for r in rows_k24 if r["status"] == "ok" and r["top5_rmsd"] is not None]
        valid_top10 = [r["top10_rmsd"] for r in rows_k24 if r["status"] == "ok" and r["top10_rmsd"] is not None]
        n_tot = len(rows_k24)
        t1_le2 = sum(1 for v in valid_top1 if v <= 2.0)
        t5_le2 = sum(1 for v in valid_top5 if v <= 2.0)
        t10_le2 = sum(1 for v in valid_top10 if v <= 2.0)
        t1_lt2 = sum(1 for v in valid_top1 if v < 2.0)
        t5_lt2 = sum(1 for v in valid_top5 if v < 2.0)
        t10_lt2 = sum(1 for v in valid_top10 if v < 2.0)

        total_poses_scored = sum(r["n_pool_poses"] for r in jobs_raw)
        enriched_stage2 = {
            "hybrid_arm_id": e2e_arm,
            "gnina_binary_path_wsl": GNINA_BIN,
            "gnina_binary_sha256": GNINA_EXPECTED_SHA256,
            "rust_nms_helper_sha256": RUST_HELPER_EXPECTED_SHA256,
            "started_utc": raw_doc["started_utc"],
            "finished_utc": raw_doc["finished_utc"],
            "wsl_stage2_total_wall_sec": raw_doc["wsl_stage2_total_wall_sec"],
            "subphases_wall_sec": raw_doc["subphases_wall_sec"],
            "subphases_utc": raw_doc["subphases_utc"],
            "total_pool_poses_scored": total_poses_scored,
            "poses_scored_per_complex_stats": compute_dist_stats([float(r["n_pool_poses"]) for r in jobs_raw]),
            "per_complex_gnina_wall_stats_wsl": compute_dist_stats([r["gnina_wall_sec"] for r in jobs_raw]),
            "per_complex_gnina_cpu_total_stats": compute_dist_stats([r["cpu_total_sec"] for r in jobs_raw]),
            "b1_verify_summary": b1_verify_doc,
            "b3_select_summary": b3_select_doc,
            "stage1_native_sdf_byte_identical_vs_separately_timed_96": s1_byte_identical,
            "stage2_b3_sdf_byte_identical_vs_separately_timed_96": b3_byte_identical,
            "gnina_env_provenance": raw_doc["gnina_env_provenance"],
            "kayit24_accuracy_96": {
                "n_complexes": n_tot,
                "n_rmsd_valid": len(valid_top1),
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
            },
            "jobs": jobs_raw,
        }
        write_json_atomic(out_hybrid_dir / "wsl_stage2_enriched_summary.json", enriched_stage2)
        out_eval[e2e_arm] = enriched_stage2
        print(
            f"[POST-EVAL {e2e_arm}] s1_identical={s1_byte_identical}/96, b3_identical={b3_byte_identical}/96, "
            f"Top1={t1_le2}/96 ({100.0*t1_le2/n_tot:.2f}%)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage-binaries")
    p_run = sub.add_parser("run-contiguous-stage2")
    p_run.add_argument(
        "--hybrid-arm",
        required=True,
        choices=[
            "HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8",
            "HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8",
        ],
    )
    sub.add_parser("post-evaluate-contiguous-hybrids")

    args = parser.parse_args()
    if args.cmd == "stage-binaries":
        stage_binaries()
    elif args.cmd == "run-contiguous-stage2":
        run_contiguous_stage2(args.hybrid_arm)
    elif args.cmd == "post-evaluate-contiguous-hybrids":
        post_evaluate_contiguous_hybrids()


if __name__ == "__main__":
    main()
