"""E3: GNINA GPU yeniden zamanlama (Plan 1 Görev 7; yalnız rapor, kapı değil).

Adil hız v2 (`baselines/fair_timing_v2/timing_bench.py`) ikinci evresiyle aynı düzen: aynı 60 vaka,
GNINA GPU açık, tek işçi, sırayla; başlangıçta 1 dk yük > 2 ise durur; her 30 s /proc/loadavg ve en çok
CPU kullanan süreçler kaydedilir; p90 = sıralı listede int(0,9 (n-1)). Girdiler BENCH_F docking girdileri.
Poz kalitesi değerlendirilmez.
"""
import argparse
import json
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/bench_f/inputs"
LEGACY = ROOT / "baselines/fair_timing_v2"
SEED = 20261201
OLD_GPU = dict(median=25.7, mean=41.4, p90=115.2)


def gnina_cmd(case_dir, gnina, out_dir, seed=SEED):
    case_dir, out_dir = Path(case_dir), Path(out_dir)
    box = json.loads((case_dir / "box.json").read_text())
    cmd = [str(gnina), "-r", str(case_dir / "receptor.pdbqt"), "-l", str(case_dir / "query.sdf")]
    for lab, key in (("center", "center_A"), ("size", "size_A")):
        for ax, v in zip("xyz", box[key]):
            cmd += [f"--{lab}_{ax}", str(v)]
    cmd += ["--exhaustiveness", "8", "--num_modes", "9", "--seed", str(seed), "--cpu", "1"]
    return cmd + ["-o", str(out_dir / "out.sdf"), "--log", str(out_dir / "gnina.log")]


def summary_stats(values):
    v = sorted(values)
    return dict(n=len(v), median=round(st.median(v), 1), mean=round(st.mean(v), 1), p90=round(v[int(0.9 * (len(v) - 1))], 1))


def _sample(stop, log):
    while not stop.is_set():
        try:
            la = open("/proc/loadavg").read().split()[:3]
            top = subprocess.run(["ps", "-eo", "pcpu,comm", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[1:8]
            log.append(dict(t=round(time.time(), 1), load=la, top=[x.strip() for x in top]))
        except Exception:
            pass
        stop.wait(30)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gnina", required=True)
    p.add_argument("--out", required=True, help="artifacts/<damga>_e3_gnina")
    p.add_argument("--env-json", default=None, help="GNINA için ek ortam değişkenleri (ör. LD_LIBRARY_PATH)")
    a = p.parse_args(argv)
    import os
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    work = Path.home() / "kite2_wsl/work" / out.name
    env = dict(os.environ)
    if a.env_json:
        env.update(json.loads(Path(a.env_json).read_text()))
    ids = [r["pdb_id"] for r in json.loads((LEGACY / "timing_rows.json").read_text())]
    la1 = float(open("/proc/loadavg").read().split()[0])
    pre = subprocess.run(["ps", "-eo", "pcpu,etime,cmd", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[:15]
    (out / "baslangic_yuk.json").write_text(json.dumps(dict(load1=la1, ps=pre), indent=1))
    if la1 > 2.0:
        raise SystemExit(f"E_MAKINE_MESGUL: yuk {la1}")
    load_log, stop = [], threading.Event()
    th = threading.Thread(target=_sample, args=(stop, load_log), daemon=True)
    th.start()
    rows = []
    t0 = time.time()
    for ident in ids:
        dest = work / ident
        dest.mkdir(parents=True, exist_ok=False)
        cmd = gnina_cmd(INPUTS / ident / "docking_girdileri", a.gnina, dest)
        t = time.perf_counter()
        with open(dest / "stdout.log", "w") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        rows.append(dict(pdb_id=ident, rc=rc, wall_s=round(time.perf_counter() - t, 2)))
        print(json.dumps(rows[-1]), flush=True)
    stop.set()
    th.join()
    ok = [r["wall_s"] for r in rows if r["rc"] == 0]
    loads = [float(x["load"][0]) for x in load_log]
    summ = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), n_cases=len(ids), seed=SEED,
                total_s=round(time.time() - t0, 1), gnina=a.gnina, GNINA_GPU_yeni=summary_stats(ok) if ok else None,
                GNINA_GPU_eski_v2=OLD_GPU, hatalar=sum(r["rc"] != 0 for r in rows),
                yuk_1dk=dict(n=len(loads), median=round(st.median(loads), 2) if loads else None,
                             max=max(loads) if loads else None))
    (out / "timing_rows.json").write_text(json.dumps(rows, indent=1))
    (out / "yuk_izleme.json").write_text(json.dumps(load_log, indent=1))
    (out / "timing_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    return 3 if summ["hatalar"] else 0


if __name__ == "__main__":
    sys.exit(main())
