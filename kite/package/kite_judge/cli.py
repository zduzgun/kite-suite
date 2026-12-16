"""kite-judge komut satırı (DESIGN_D 2): prepare, dock, reproduce-test, train.

Çıkış kodları: 0 başarılı; 2 kullanım hatası (eksik ya da çelişen girdi, var olan çıktı klasörü); 3 vaka düzeyi hata
(kayda geçti, çıktılar yazıldı); 4 doğrulama hatası (SHA, manifest, R2)."""
import argparse
import os
import sys
from pathlib import Path

from . import __version__

DEFAULT_SEED = 20260926


def build_parser():
    ap = argparse.ArgumentParser(prog="kite-judge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"kite-judge {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", required=True, help="yeni ya da boş çıktı klasörü")
        p.add_argument("--runtime", help="çalışma zamanı json (öntanımlı: KITE_JUDGE_RUNTIME, /opt/kite/runtime.json, package/runtime.wsl.json)")
        return p

    p = common(sub.add_parser("prepare", help="ham PDB + SDF -> hazırlanmış vaka"))
    p.add_argument("--protein", required=True)
    p.add_argument("--ligand", required=True)
    p.add_argument("--box-ligand", help="kutu ve cep bu ligandın ağır atomlarından (doğrulanmış yol)")
    p.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    p.add_argument("--size", nargs=3, type=float, metavar=("A", "B", "C"))
    d = common(sub.add_parser("dock", help="hazırlanmış vaka -> sıralı pozlar (Kapı T akışı)"))
    d.add_argument("--prepared", required=True)
    d.add_argument("--seed", type=int, default=DEFAULT_SEED)
    d.add_argument("--threads", type=int, default=1, help="KITE koşuları, Vina --cpu ve öznitelik Vina çağrıları paralel (sonuç değişmez)")
    d.add_argument("--engine", choices=("numba", "rust"), default="rust",
                   help="KITE motoru: rust (2.0 varsayılanı, B2 kapısı) ya da numba (dondurulmuş başvuru); rust yüklenemezse çıkış 4")
    d.add_argument("--arm", choices=("h2", "h1"), default="h2")
    r = common(sub.add_parser("reproduce-test", help="Kapı T'yi PoseBusters zip'inden yeniden üret (R2)"))
    r.add_argument("--posebusters-zip", required=True)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    t = common(sub.add_parser("train", help="hakemi PDBbind'den yeniden eğit (R3)"))
    t.add_argument("--pdbbind", required=True)
    t.add_argument("--posebusters-zip", required=True)
    t.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    t.add_argument("--steps", default="data,prep,pool,feat,train")
    t.add_argument("--resume", action="store_true")
    return ap


def _usage(msg):
    print(f"kite-judge: hata: {msg}", file=sys.stderr)
    return 2


def _not_ready(ns):
    return _usage(f"'{ns.cmd}' alt komutu bu yapıda hazır değil")


PREP_TIMEOUT_S = 900          # kite_judge_prep.CASE_TIMEOUT_S ile aynı (vaka başına hazırlık zaman aşımı)


def _abs(p):
    return Path(p).expanduser().resolve()


def _prepare(ns):
    import json
    import time
    from .runinfo import write_run_json
    from .runtime import Runtime
    from .workspace import make_workspace
    files = dict(protein=ns.protein, ligand=ns.ligand, **({"box_ligand": ns.box_ligand} if ns.box_ligand else {}))
    for k, v in files.items():
        if not Path(v).is_file():
            return _usage(f"--{k.replace('_', '-')} dosyası yok: {v}")
    explicit = ns.center is not None or ns.size is not None
    if bool(ns.box_ligand) == explicit:
        return _usage("kutu için tam olarak biri gerekir: --box-ligand ya da --center X Y Z ile --size A B C")
    if explicit and (ns.center is None or ns.size is None):
        return _usage("--center ve --size birlikte verilir")
    if explicit and min(ns.size) <= 0:
        return _usage("--size değerleri pozitif olmalı")
    t0 = time.time()
    out = _abs(ns.out)
    rt = Runtime.load(ns.runtime)
    ws = make_workspace(out, rt)
    folder = out / "prepared"
    args = ["-m", "kite_judge.prep_user", "--protein", _abs(ns.protein), "--ligand", _abs(ns.ligand), "--folder", folder,
            "--ccd-cache", ws.home / "kite_wsl/judge/ccd_cache"]
    args += ["--box-ligand", _abs(ns.box_ligand)] if ns.box_ligand else ["--center", *ns.center, "--size", *ns.size]
    rc = ws.run(ws.prep_python, args, log=out / "_ws/logs/prepare.log", timeout=PREP_TIMEOUT_S)
    pj = folder / "prep.json"
    if pj.exists():
        prep = json.loads(pj.read_text(encoding="utf-8"))
    else:
        prep = dict(status="failed", reason=f"hazırlık çocuğu çıkış {rc} (zaman aşımı {PREP_TIMEOUT_S} s ise 124); günlük _ws/logs/prepare.log")
        folder.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(prep, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = str(prep.get("status", "")).startswith("prepared_")
    code = 0 if ok else 3
    write_run_json(out, command="prepare", argv=ns.argv, rt=rt, inputs={k: _abs(v) for k, v in files.items()},
                   seed=None, exit_code=code, errors=[] if ok else [prep.get("reason", "")],
                   extra=dict(status=prep.get("status"), box_mode=prep.get("box_mode"), validated=prep.get("validated")), started=t0)
    print(f"prepare: {prep.get('status')} ({prep.get('reason', 'tamam')}) -> {folder}")
    return code


def _dock(ns):
    import json
    import time
    from .runinfo import write_run_json
    from .runtime import Runtime
    from .workspace import make_workspace
    prepared = _abs(ns.prepared)
    if not prepared.is_dir():
        return _usage(f"--prepared klasörü yok: {ns.prepared}")
    if ns.threads < 1:
        return _usage("--threads en az 1")
    if ns.engine == "rust":
        from .rust_engine import load_core
        load_core()                                   # yüklenemezse PackageError("E_ENGINE"): çıkış 4, numba'ya geçilmez
    t0 = time.time()
    out = _abs(ns.out)
    rt = Runtime.load(ns.runtime)
    ws = make_workspace(out, rt)
    rc = ws.run(ws.kite_python, ["-m", "kite_judge.dock_pipeline", "--prepared", prepared, "--out", out, "--seed", ns.seed,
                                 "--threads", ns.threads, "--arm", ns.arm, "--work", out / "_ws/run",
                                 "--cache-dir", ws.home / "kite_wsl/cache", "--engine", ns.engine], log=out / "_ws/logs/dock.log")
    rj = out / "dock_result.json"
    res = json.loads(rj.read_text(encoding="utf-8")) if rj.exists() else dict(errors=[f"dock çocuğu çıkış {rc}; günlük _ws/logs/dock.log"])
    code = rc if rc in (0, 3, 4) else 3
    inputs = {n: prepared / n for n in ("receptor.pdbqt", "query.sdf", "query.pdbqt", "prep.json", "box.json")}
    write_run_json(out, command="dock", argv=ns.argv, rt=rt, inputs=inputs, seed=ns.seed, exit_code=code, errors=res.get("errors", []),
                   extra=dict(arm=ns.arm, threads=ns.threads, engine=res.get("engine") or ns.engine, kite_core_version=res.get("kite_core_version"), vina_backend=res.get("vina_backend"),
                              n_cache_miss=res.get("n_cache_miss"), degraded=res.get("degraded"), n_kite=res.get("n_kite"),
                              n_vina=res.get("n_vina"), timings=res.get("timings")), started=t0)
    print(f"dock: çıkış {code}; havuz KITE {res.get('n_kite')} + Vina {res.get('n_vina')}; {out / 'ranked_poses.sdf'}")
    return code


def _reproduce(ns):
    import json
    import time
    from .errors import PackageError
    from .reproduce import check_zip, extract_cases, prepare_all, run_gate, test_ids
    from .runinfo import write_run_json
    from .runtime import Runtime
    from .workspace import make_workspace
    pb = _abs(ns.posebusters_zip)
    if not pb.is_file():
        return _usage(f"--posebusters-zip yok: {ns.posebusters_zip}")
    if ns.workers < 1:
        return _usage("--workers en az 1")
    t0 = time.time()
    out = _abs(ns.out)
    rt = Runtime.load(ns.runtime)

    def done(code, errors, **extra):
        write_run_json(out, command="reproduce-test", argv=ns.argv, rt=rt, inputs=dict(posebusters_zip=pb), seed=None,
                       exit_code=code, errors=errors, extra=extra, started=t0)
        return code
    try:
        check_zip(pb)
    except PackageError as e:
        print(f"kite-judge: {e}", file=sys.stderr)
        return done(4, [str(e)])
    ws = make_workspace(out, rt)
    ids = test_ids(ws.root)
    extract_cases(pb, ids, out / "_ws/pb_src")
    rows = prepare_all(ws, ids, out / "_ws/pb_src", ns.workers, cases_dir=ws.root / "data/prepared_pb1/cases", log_dir=out / "_ws/logs/prep")
    (out / "_ws/prep_cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    n_prep = sum(str(r["status"]).startswith("prepared_") for r in rows)
    print(f"reproduce-test: hazırlık {n_prep}/{len(ids)}", flush=True)
    approval = json.loads((rt.assets_dir / "test_gate_approval.json").read_text(encoding="utf-8"))["user_approval"]
    try:
        study = run_gate(ws, ns.workers, approval, log=out / "_ws/logs/gate.log")
    except PackageError as e:
        return done(3, [str(e)], n_prepared=n_prep)
    rc = ws.run(ws.kite_python, ["-m", "kite_judge.reproduce", "compare", "--ws-root", ws.root, "--ws-home", ws.home, "--study", study,
                                 "--assets", rt.assets_dir, "--out", out], log=out / "_ws/logs/compare.log")
    code = rc if rc in (0, 4) else 3
    rj = out / "reproduction.json"
    verdict = json.loads(rj.read_text(encoding="utf-8"))["verdict"] if rj.exists() else None
    print(f"reproduce-test: çıkış {code}; R2 {'GEÇTİ' if verdict and verdict['passed'] else 'KALDI ya da hesaplanamadı'}; {rj}")
    return done(code, [] if code == 0 else ["R2 kaldı" if code == 4 else f"karşılaştırma çıkış {rc}"], n_prepared=n_prep, study=str(study), verdict=verdict)


def _train(ns):
    import json
    import time
    from .compare import r3_report
    from .errors import PackageError
    from .runinfo import write_run_json
    from .runtime import Runtime
    from .train import parse_steps, run_train
    from .workspace import make_workspace, open_workspace
    for k in ("pdbbind", "posebusters_zip"):
        if not Path(getattr(ns, k)).exists():
            return _usage(f"--{k.replace('_', '-')} yok: {getattr(ns, k)}")
    try:
        steps = parse_steps(ns.steps)
    except PackageError as e:
        return _usage(str(e))
    t0 = time.time()
    out = _abs(ns.out)
    rt = Runtime.load(ns.runtime)
    ws = open_workspace(out, rt) if ns.resume and (out / "_ws").exists() else make_workspace(out, rt)
    errors, extra = [], {}
    try:
        st = run_train(ws, pdbbind=_abs(ns.pdbbind), pb_zip=_abs(ns.posebusters_zip), steps=steps, workers=ns.workers,
                       state_path=out / "train_state.json")
        extra["state"] = st
        if "train" in st:
            tr = Path(st["train"])
            rep = r3_report(json.loads((tr / "cv.json").read_text(encoding="utf-8")), json.loads((rt.assets_dir / "train_cv.json").read_text(encoding="utf-8")),
                            json.loads((tr / "importance.json").read_text(encoding="utf-8")), json.loads((rt.assets_dir / "train_importance.json").read_text(encoding="utf-8")))
            (out / "train_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            extra["r3"] = rep
        code = 0
    except PackageError as e:
        errors, code = [str(e)], 3
    write_run_json(out, command="train", argv=ns.argv, rt=rt, inputs=dict(posebusters_zip=_abs(ns.posebusters_zip)), seed=None,
                   exit_code=code, errors=errors, extra=extra, started=t0)
    print(f"train: çıkış {code}; {out / 'train_state.json'}")
    return code


HANDLERS = {"prepare": _prepare, "dock": _dock, "reproduce-test": _reproduce, "train": _train}


def main(argv=None):
    try:
        ns = build_parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    ns.argv = list(argv) if argv is not None else sys.argv[1:]
    out = Path(ns.out)
    if out.exists() and not out.is_dir():
        return _usage(f"{out} bir klasör değil")
    if out.exists() and any(out.iterdir()) and not getattr(ns, "resume", False):
        return _usage(f"{out} boş değil (çıktılar yeni klasöre yazılır)")
    from .errors import PackageError
    try:
        return HANDLERS.get(ns.cmd, _not_ready)(ns)
    except PackageError as e:                      # belgelenen çıkış kodları: doğrulama 4, kullanım 2, diğer vaka hatası 3
        print(f"kite-judge: hata: {e}", file=sys.stderr)
        return 4 if e.code in ("E_ASSET", "E_SHA", "E_ENGINE") else 2 if e.code in ("E_EXISTS", "E_INPUT") else 3
    except OSError as e:                           # okunamayan çalışma zamanı dosyası, yazılamayan çıktı klasörü
        print(f"kite-judge: hata: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
