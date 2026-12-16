"""Plan 7 Görev 4: A1 kapısı (DESIGN_E 2.1). Eşikler koşudan önce `protocol_freeze.json`'a yazılır; sonuca göre değişmez.

(a) Vina çekirdek bağımsızlığı: 372 tune vaka-tohumunun hepsinde `--cpu 8` ve `--cpu 16` çıktısı R05 (`--cpu 1`) havuz
    metniyle bayt düzeyinde aynı.
(b) 124 tune vakası, tohum 20260926: kite-judge 1.1.0 `--threads 16` ile 1.0.0 `--threads 1`; KITE ve Vina poz dosyaları
    bayt düzeyinde aynı, 34 öznitelik farkı 0 (NaN yalnız NaN'a eşit), sıralama (`order`) aynı, iki çıkış 0.
(c) 1.1.0 imajının R0 ve R1 raporları geçti.

Kullanım (KITE kökünden, WSL): a1_gate.py freeze | invariance --study S | identity --study S | analyze --study S --r0 D --r1 D"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package", ROOT / "package/tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import r1  # noqa: E402

SEED = 20260926
CPUS = (8, 16)
OLD, NEW = "1.0.0", "1.1.0"
THREADS = {OLD: 1, NEW: 16}
WORK = Path.home() / "kite_wsl/package/a1"
THRESHOLDS = dict(
    a="372/372 vaka-tohum; --cpu 8 ve --cpu 16 çıktısı R05 havuz metniyle bayt düzeyinde aynı, Vina çıkışı 0",
    b="124/124 tune vakası, tohum 20260926; 1.1.0 --threads 16 ile 1.0.0 --threads 1: KITE ve Vina poz dosyaları bayt "
      "düzeyinde aynı, 34 öznitelikte en büyük mutlak fark 0 (NaN yalnız NaN'a eşit), order aynı, çıkış kodları 0 ve 0",
    c="1.1.0 imajı için R0 selftest.json passed ve R1 analysis.json passed")


def _now():
    return datetime.now(timezone.utc)


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _image(version):
    d = r1.image_dir(version)
    return dict(record=str(d.relative_to(ROOT)), image_id=(d / "image_id.txt").read_text(encoding="utf-8").split()[0],
                image_tar_sha256=(d / "image_tar.sha256").read_text(encoding="utf-8").split()[0])


def freeze(out_root=None):
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_pkg_a1"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_a1", design="docs/DESIGN_E_SPEED.md 2.1", plan="docs/PLAN7_SPEED_A.md Görev 4",
              created_utc=_now().isoformat(), thresholds=THRESHOLDS, seed=SEED, cpus=list(CPUS),
              case_seeds=[[i, int(s)] for i in ids for s in TUNE_SEEDS], identity_ids=ids, threads=THREADS,
              images={OLD: _image(OLD), NEW: _image(NEW)})
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def _done_keys(path, keys):
    if not path.exists():
        return set()
    return {tuple(json.loads(l)[k] for k in keys) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def vina_invariance(study, cpus=CPUS, parallel_cores=32):
    """Her vaka-tohum için `fast.vina_command(..., cpu=c)`; çıktı R05 metniyle bayt düzeyinde karşılaştırılır.
    Satırlar `invariance.jsonl`: id, seed, cpu, rc, equal, wall_s. Yarıda kalırsa kaldığı yerden sürer."""
    import kite_dev
    import kite_judge_pool as P
    from kite_judge import fast
    from kitedock import evalkit
    study = Path(study)
    fz = _read(study / "protocol_freeze.json")
    pairs = [tuple(x) for x in fz["case_seeds"]]
    ids = sorted({i for i, _ in pairs})
    texts = kite_dev._vina_texts(ids, sorted({s for _, s in pairs}))
    cases = {i: evalkit.load_case(i) for i in ids}
    rows_path = study / "invariance.jsonl"
    done = _done_keys(rows_path, ("id", "seed", "cpu"))
    work = WORK / study.name / "vina"

    def one(i, s, c):
        out = work / f"cpu{c}" / i / f"s{s}.pdbqt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)
        t0 = time.perf_counter()
        p = subprocess.run(fast.vina_command(cases[i], s, out, c), capture_output=True, text=True, timeout=P.VINA_TIMEOUT_S)
        ref = texts.get((i, s))
        equal = p.returncode == 0 and out.exists() and ref is not None and out.read_bytes() == ref.encode("utf-8")
        return dict(id=i, seed=s, cpu=c, rc=p.returncode, equal=equal, ref_found=ref is not None,
                    wall_s=round(time.perf_counter() - t0, 3))

    with open(rows_path, "a", encoding="utf-8") as fh:
        for c in cpus:
            todo = [(i, s) for i, s in pairs if (i, s, c) not in done]
            with ThreadPoolExecutor(max(1, parallel_cores // c)) as ex:
                for row in ex.map(lambda t: one(t[0], t[1], c), todo):
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(dict(n=len(rows), n_equal=sum(r["equal"] for r in rows))))
    return rows


def judge_identity(out_old, out_new, ids):
    """`r1.compare` ve ek koşullar: öznitelik farkı tam 0 ve `order` aynı."""
    cmp = r1.compare(out_old, out_new, ids)
    for r in cmp["per_case"]:
        r["identical"] = (not r["error"] and r["exit_codes"] == [0, 0] and r["kite_poses_equal"] and r["vina_poses_equal"]
                          and r["feature_max_abs"] == 0.0 and bool(r.get("order_equal")))
    cmp["passed"] = bool(cmp["per_case"]) and all(r["identical"] for r in cmp["per_case"])
    cmp["n_identical"] = sum(r["identical"] for r in cmp["per_case"])
    return cmp


def _docker_dock(version, base, ident, threads):
    t0 = time.perf_counter()
    cmd = ["docker", "run", "--rm", "--network", "none", "-v", f"{base / 'prepared'}:/prep:ro", "-v", f"{base / version}:/out",
           f"kite-judge:{version}", "dock", "--prepared", f"/prep/{ident}", "--out", f"/out/{ident}", "--seed", str(SEED),
           "--threads", str(threads)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (base / "logs").mkdir(exist_ok=True)
    (base / "logs" / f"{version}_{ident}.log").write_text((p.stdout or "") + (p.stderr or ""), encoding="utf-8")
    return dict(version=version, id=ident, threads=threads, rc=p.returncode, wall_s=round(time.perf_counter() - t0, 3))


def identity(study, old_concurrency=24):
    """1.0.0 `--threads 1` (eşzamanlı `old_concurrency` konteyner) ve 1.1.0 `--threads 16` (sırayla); `identity.json`."""
    import prepared_from_pb1
    study = Path(study)
    fz = _read(study / "protocol_freeze.json")
    ids, base = fz["identity_ids"], WORK / study.name / "identity"
    for i in ids:
        if not (base / "prepared" / i / "prep.json").exists():
            prepared_from_pb1.convert(i, base / "prepared" / i)
    (base / OLD).mkdir(parents=True, exist_ok=True)
    (base / NEW).mkdir(parents=True, exist_ok=True)
    runs_path = study / "identity_runs.jsonl"
    with open(runs_path, "a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(old_concurrency) as ex:
            for row in ex.map(lambda i: _docker_dock(OLD, base, i, fz["threads"][OLD]), ids):
                fh.write(json.dumps(row) + "\n")
                fh.flush()
        for i in ids:
            fh.write(json.dumps(_docker_dock(NEW, base, i, fz["threads"][NEW])) + "\n")
            fh.flush()
    out = judge_identity(base / OLD, base / NEW, ids)
    out.update(old=str(base / OLD), new=str(base / NEW))
    (study / "identity.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=out["passed"], n=out["n"], n_identical=out["n_identical"])))
    return out


def analyze(study, r0_dir, r1_dir):
    """Tek seferlik. passed = (a) 372 x 2 satırın hepsi eşit ve (b) identity geçti ve (c) R0 ve R1 geçti."""
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = _read(study / "protocol_freeze.json")
    want = {(i, int(s), int(c)) for i, s in fz["case_seeds"] for c in fz["cpus"]}
    rows = {}
    if (study / "invariance.jsonl").exists():
        for l in (study / "invariance.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                rows[(r["id"], int(r["seed"]), int(r["cpu"]))] = r
    missing = sorted(want - set(rows))
    unequal = sorted(k for k in want & set(rows) if not (rows[k]["equal"] and rows[k]["rc"] == 0))
    a_ok = not missing and not unequal
    idn = _read(study / "identity.json") if (study / "identity.json").exists() else dict(passed=False, n=0, n_identical=0)
    ids_ok = sorted(r["id"] for r in idn.get("per_case", [])) == sorted(fz["identity_ids"])
    b_ok = bool(idn.get("passed")) and ids_ok
    r0_ok = (Path(r0_dir) / "selftest.json").exists() and bool(_read(Path(r0_dir) / "selftest.json").get("passed"))
    r1_ok = (Path(r1_dir) / "analysis.json").exists() and bool(_read(Path(r1_dir) / "analysis.json").get("passed"))
    out = dict(passed=a_ok and b_ok and r0_ok and r1_ok,
               a=dict(passed=a_ok, n_expected=len(want), n_rows=len(rows), n_missing=len(missing), n_unequal=len(unequal),
                      missing=[list(k) for k in missing[:20]], unequal=[list(k) for k in unequal[:20]]),
               b=dict(passed=b_ok, ids_complete=ids_ok, n=idn.get("n", 0), n_identical=idn.get("n_identical", 0)),
               c=dict(r0=str(r0_dir), r0_passed=r0_ok, r1=str(r1_dir), r1_passed=r1_ok),
               thresholds=fz["thresholds"], analyzed_utc=_now().isoformat())
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("passed", "a", "b", "c")}, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    for name in ("invariance", "identity", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--study", required=True)
        if name == "analyze":
            s.add_argument("--r0", required=True)
            s.add_argument("--r1", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze()
        return 0
    if ns.cmd == "invariance":
        rows = vina_invariance(ns.study)
        return 0 if rows and all(r["equal"] for r in rows) else 4
    if ns.cmd == "identity":
        return 0 if identity(ns.study)["passed"] else 4
    return 0 if analyze(ns.study, ns.r0, ns.r1)["passed"] else 4


if __name__ == "__main__":
    sys.exit(main())
