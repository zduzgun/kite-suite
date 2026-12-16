"""Yerel Boltz-2 2.2.1 uçtan uca süre ölçümü, KITE2 dev koşucusuyla aynı düzen (boltz_venv, yalnız dizüstü).

Amaç: "KITE2, Boltz-2'den hızlı" iddiası için eşleşik süre. KITE2 satırları `tools/kite2_run.py` ile aynı kurallar:
her vaka ayrı süreç, sırayla, GPU'da tek işçi; `wall_s` süreç başlatmadan çıkışa (model yükleme dahil); zaman aşımı
900 s (süreç grubu öldürülür, `E_TIMEOUT`, süre sansürlü); başlangıçta 1 dk yük > 2 ise başlamaz; 30 s yük kaydı.

Boltz-2 ayarı: dondurulmuş kol varsayılanları (`boltz predict`, örnekleme ve geri dönüş varsayılan, 1 örnek), tohum
20261201. MSA kullanılmaz (`msa: empty`, `boltz_profile.make_yaml`): MSA üretim süresi ölçüme girmez, bu yüzden
sonuç Boltz-2 süresinin alt sınırıdır. Çekirdekler öntanımlı açık (`kite2_v1` gibi); `--no-kernels` ile kapatılır.
Poz kalitesi değerlendirilmez. Kesilen koşu aynı `--out` ile sürdürülür (yazılmış vakalar atlanır).

  boltz2_timing.py --ids splits/dev_ids.txt --out artifacts/<damga>_boltz2_timing
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

import boltz_profile as bp
from kite2_run import TIMEOUT_S, _monitor

ROOT = Path(__file__).resolve().parents[1]


def run_case(pdb_id: str, work: Path, kernels: bool, timeout: float) -> dict:
    case = bp.INPUTS / pdb_id
    if not (case / "boltz_girdi.yaml").is_file():
        return {"pdb_id": pdb_id, "status": "E_NO_BOLTZ_INPUT", "no_input": True}
    cw = work / pdb_id
    cw.mkdir(parents=True, exist_ok=True)
    yml = bp.make_yaml(case, cw / f"{pdb_id}.yaml")
    tokens = bp.token_count(yaml.safe_load(yml.read_text(encoding="utf-8")))
    cmd = [str(bp.BOLTZ), "predict", str(yml), "--out_dir", str(cw / "out"), "--cache", str(bp.CACHE),
           "--seed", str(bp.SEED), "--override"] + ([] if kernels else ["--no_kernels"])
    sampler = bp.GpuSampler()
    sampler.start()
    t = time.perf_counter()
    with (cw / "boltz.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, **bp.CHILD_ENV))
        try:
            rc, timed_out = proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            rc, timed_out = proc.wait(), True
    wall = time.perf_counter() - t
    peak = sampler.stop()
    models = sorted((cw / "out").rglob("*_model_0.cif"))
    log_text = (cw / "boltz.log").read_text(errors="replace")
    if timed_out:
        status = "E_TIMEOUT"
    elif rc == 0 and models:
        status = "ok"
    elif "out of memory" in log_text.lower():
        status = "E_OOM"
    else:
        status = "E_NO_MODEL"
    return {"pdb_id": pdb_id, "status": status, "no_input": False, "tokens": tokens, "wall_s": round(wall, 3),
            "rc": rc, "peak_gpu_mib": peak, "kernels": kernels,
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "error": None if status == "ok" else " | ".join(log_text.splitlines()[-3:])}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=TIMEOUT_S)
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--no-kernels", action="store_true")
    a = p.parse_args(argv)
    ids = Path(a.ids).read_text(encoding="utf-8").split()
    if not ids or not set(ids) <= set(bp.dev_ids()):
        raise SystemExit("E_NOT_DEV: kimlik listesi dev dışı kimlik içeriyor")
    bp.require_cuda()
    for d in bp.CHILD_ENV.values():
        Path(d).mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = bp.ENVROOT / "work" / out.name
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.is_file():
        done = {json.loads(x)["pdb_id"] for x in rows_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    la1 = float(open("/proc/loadavg").read().split()[0])
    info = {"ids_file": a.ids, "n": len(ids), "resume_skipped": len(done), "load1_start": la1,
            "timeout_s": a.timeout, "kernels": not a.no_kernels, "seed": bp.SEED, "boltz": str(bp.BOLTZ),
            "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip(),
            "utc_start": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with (out / "run_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    if la1 > a.max_load:
        raise SystemExit(f"E_MAKINE_MESGUL: yük {la1}")
    load_log, stop = [], threading.Event()
    th = threading.Thread(target=_monitor, args=(stop, load_log), daemon=True)
    th.start()
    t0 = time.time()
    with rows_path.open("a", encoding="utf-8") as f:
        for pdb_id in ids:
            if pdb_id in done:
                continue
            row = run_case(pdb_id, work, not a.no_kernels, a.timeout)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(json.dumps({k: row.get(k) for k in ("pdb_id", "status", "tokens", "wall_s")}), flush=True)
    stop.set()
    th.join(timeout=5)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"load_log_{stamp}.json").write_text(json.dumps(load_log), encoding="utf-8")
    (out / "done.json").write_text(json.dumps({"total_s": round(time.time() - t0, 1), "utc_end": stamp}), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
