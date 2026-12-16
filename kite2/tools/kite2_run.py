"""KITE2 dev koşucusu (Plan 2 Görev 8; boltz_venv). Adil hız v2 ve E3 düzeni.

Her görev ayrı bir süreç (`python -m kite2.engine.cli dock`), sırayla, GPU'da tek işçi. `wall_s` süreç
başlatmadan çıkışa (model yükleme dahil; DESIGN G-HIZ tanımını kapsar). Zaman aşımı 900 s; aşan görevin süreç
grubu öldürülür, `result.json` durumu `E_TIMEOUT`. Başlangıçta 1 dk yük > 2 ise başlamaz; her 30 s yük kaydı.
Yalnız `splits/dev_ids.txt` vakaları; başka kimlik `E_NOT_DEV`. Girdisi olmayan vaka da koşulur (CLI
`E_INPUT_MISSING` yazar), satırda `no_input` işaretlenir; zamanlamaya girmez, doğrulukta paydada kalır.

  kite2_run.py --ids FILE --config C.json --seed 20261201 --out artifacts/<damga>_<ad>
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import boltz_profile as bp

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_S = 900
QUERY = "docking_girdileri/query.sdf"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dock_cmd(case_dir: Path, config: Path, seed: int, out: Path) -> list[str]:
    return [sys.executable, "-m", "kite2.engine.cli", "dock", "--receptor", str(case_dir / "reseptor_hazirlanmis.pdb"),
            "--box", str(case_dir / "docking_girdileri/box.json"), "--ligand", str(case_dir / QUERY),
            "--config", str(config), "--seed", str(seed), "--out", str(out)]


def run_task(cmd: list[str], out: Path, env: dict, timeout: float = TIMEOUT_S) -> dict:
    """Komutu kendi süreç grubunda koşar; zaman aşımında grubu öldürür ve `result.json`'a `E_TIMEOUT` yazar."""
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with (out / "stdout.log").open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            rc = proc.wait()
            timed_out = True
    wall = time.perf_counter() - t
    res_path = out / "result.json"
    if timed_out:
        (out / "poses.sdf").unlink(missing_ok=True)
        res_path.write_text(json.dumps({"status": "E_TIMEOUT", "exit_code": 5, "timeout_s": timeout}), "utf-8")
    elif not res_path.is_file():  # süreç result.json yazamadan çöktü
        (out / "poses.sdf").unlink(missing_ok=True)
        res_path.write_text(json.dumps({"status": "E_NO_RESULT", "exit_code": rc}), "utf-8")
    status = json.loads(res_path.read_text(encoding="utf-8")).get("status") if res_path.is_file() else "E_NO_RESULT"
    return {"rc": rc, "wall_s": round(wall, 3), "status": status, "timed_out": timed_out}


def _monitor(stop, log):
    while not stop.is_set():
        try:
            la = open("/proc/loadavg").read().split()[:3]
            top = subprocess.run(["ps", "-eo", "pcpu,comm", "--sort=-pcpu"], capture_output=True,
                                 text=True).stdout.splitlines()[1:8]
            log.append({"t": round(time.time(), 1), "load": la, "top": [x.strip() for x in top]})
        except Exception:  # noqa: BLE001
            pass
        stop.wait(30)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ids", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=TIMEOUT_S)
    p.add_argument("--max-load", type=float, default=2.0)
    a = p.parse_args(argv)
    ids = Path(a.ids).read_text(encoding="utf-8").split()
    if not ids or not set(ids) <= set(bp.dev_ids()):
        raise SystemExit("E_NOT_DEV: kimlik listesi dev dışı kimlik içeriyor")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    work = bp.ENVROOT / "work" / out.name
    env = dict(os.environ, **bp.CHILD_ENV, PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'tools'}")
    for d in bp.CHILD_ENV.values():
        Path(d).mkdir(parents=True, exist_ok=True)

    la1 = float(open("/proc/loadavg").read().split()[0])
    pre = subprocess.run(["ps", "-eo", "pcpu,etime,cmd", "--sort=-pcpu"], capture_output=True,
                         text=True).stdout.splitlines()[:15]
    run_info = {"ids_file": a.ids, "ids_sha256": sha256(Path(a.ids)), "n": len(ids), "config": a.config,
                "config_sha256": sha256(Path(a.config)), "seed": a.seed, "timeout_s": a.timeout, "load1_start": la1,
                "ps_start": pre, "python": sys.executable, "work": str(work),
                "engine_sha256": {str(f.relative_to(ROOT)): sha256(f) for f in sorted((ROOT / "src/kite2/engine")
                                                                                     .glob("*.py"))},
                "harness_sha256": sha256(Path(__file__))}
    (out / "run.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    if la1 > a.max_load:
        raise SystemExit(f"E_MAKINE_MESGUL: yük {la1}")
    check = subprocess.run([sys.executable, "-c", "from kite2.engine import fastload; fastload.verify_weight_cache()"],
                           env=env, capture_output=True, text=True)
    if check.returncode != 0:
        raise SystemExit(f"E_WEIGHT_CACHE: {check.stderr[-500:]}")

    load_log, stop = [], threading.Event()
    th = threading.Thread(target=_monitor, args=(stop, load_log), daemon=True)
    th.start()
    t0 = time.time()
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for ident in ids:
            case = bp.INPUTS / ident
            dest = work / f"{ident}_{a.seed}"
            row = {"pdb_id": ident, "seed": a.seed, "no_input": not (case / QUERY).is_file(), "run_dir": str(dest)}
            row.update(run_task(dock_cmd(case, Path(a.config), a.seed, dest), dest, env, a.timeout))
            res = json.loads((dest / "result.json").read_text(encoding="utf-8"))
            row.update(n_valid=res.get("n_valid"), timings_s=res.get("timings_s"),
                       wall_s_in_process=res.get("wall_s_in_process"),
                       tokens=(res.get("crop") or {}).get("tokens_after"))
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps({k: row[k] for k in ("pdb_id", "status", "rc", "wall_s")}), flush=True)
    stop.set()
    th.join(timeout=5)
    (out / "load_log.json").write_text(json.dumps(load_log), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"total_s": round(time.time() - t0, 1)}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
