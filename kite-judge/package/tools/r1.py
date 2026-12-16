"""Plan 6 Görev 9: R1 duman eşdeğerliği (DESIGN_D 3). 5 tune vakası, tohum 20260926; `kite-judge dock` konteyner dışında
(WSL, aynı kod) ve içinde. Geçme: KITE ve Vina poz dosyaları bayt düzeyinde aynı, 34 öznitelikte en büyük mutlak fark
<= 1e-6 (NaN yalnız NaN'a eşit), seçilen poz 5/5 aynı, iki tarafta da çıkış 0. Eşikler koşudan önce dondurulur.

Kullanım: r1.py freeze [--version V] | r1.py analyze --study S --wsl DIR --ctr DIR"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FEATURE_TOL = 1e-6
SEED = 20260926
IMAGE_DIR_1_0 = ROOT / "artifacts/20261009T001959Z_kite_judge_image"   # 1.0.0 kaydı (sürüm ekli ad Plan 7'de geldi)


def image_dir(version):
    """Sürümün imaj kaydı: 1.0.0 için Plan 6 klasörü, sonrası için en son `artifacts/<UTC>_kite_judge_image_<sürüm>/`."""
    if version == "1.0.0":
        return IMAGE_DIR_1_0
    found = sorted((ROOT / "artifacts").glob(f"*_kite_judge_image_{version}"))
    if not found:
        raise SystemExit(f"imaj kaydı yok: kite-judge {version}")
    return found[-1]


def _feat_diff(a, b):
    worst = 0.0
    for pa, pb in zip(a, b):
        if len(pa["features"]) != len(pb["features"]) or (pa["src"], pa["rank"]) != (pb["src"], pb["rank"]):
            return float("inf")
        for x, y in zip(pa["features"], pb["features"]):
            if math.isnan(x) and math.isnan(y):
                continue
            if math.isnan(x) or math.isnan(y):
                return float("inf")
            worst = max(worst, abs(x - y))
    return worst if len(a) == len(b) else float("inf")


def compare(out_a, out_b, ids):
    rows = []
    for i in ids:
        a, b = Path(out_a) / i, Path(out_b) / i
        try:
            ra = json.loads((a / "dock_result.json").read_text(encoding="utf-8"))
            rb = json.loads((b / "dock_result.json").read_text(encoding="utf-8"))
            same = lambda rel: (a / rel).read_bytes() == (b / rel).read_bytes()  # noqa: E731
            rows.append(dict(id=i, error=None, exit_codes=[ra.get("exit_code"), rb.get("exit_code")],
                             kite_poses_equal=same("_ws/run/kite/poses.pdbqt"), vina_poses_equal=same("_ws/run/vina/poses.pdbqt"),
                             feature_max_abs=_feat_diff(ra["poses"], rb["poses"]),
                             pick_equal=bool(ra.get("order")) and ra["order"][:1] == rb.get("order", [])[:1],
                             order_equal=ra.get("order") == rb.get("order")))
        except (OSError, ValueError, KeyError) as e:
            rows.append(dict(id=i, error=f"{type(e).__name__}: {e}", kite_poses_equal=False, vina_poses_equal=False,
                             feature_max_abs=float("inf"), pick_equal=False, exit_codes=[None, None]))
    ok = lambda r: (not r["error"] and r["exit_codes"] == [0, 0] and r["kite_poses_equal"] and r["vina_poses_equal"]  # noqa: E731
                    and r["feature_max_abs"] <= FEATURE_TOL and r["pick_equal"])
    return dict(passed=bool(rows) and all(ok(r) for r in rows), n=len(rows), n_pick_equal=sum(r["pick_equal"] for r in rows),
                feature_tol=FEATURE_TOL, per_case=rows)


def freeze(version="1.0.0"):
    from kite_judge import manifest
    from kitedock import evalkit
    study = ROOT / "artifacts" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_pkg_r1"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_r1", design="docs/DESIGN_D_PACKAGE.md 3 R1", created_utc=datetime.now(timezone.utc).isoformat(),
              ids=sorted(evalkit.load_ids("tune"))[:5], seed=SEED,
              thresholds=dict(pose_files="bayt düzeyinde aynı", feature_max_abs=FEATURE_TOL, picks="5/5", exit_codes="0 ve 0"),
              version=version, image_record=str(image_dir(version).relative_to(ROOT)),
              image_id=(image_dir(version) / "image_id.txt").read_text(encoding="utf-8").split()[0],
              image_tar_sha256=(image_dir(version) / "image_tar.sha256").read_text(encoding="utf-8").split()[0],
              algo_freeze_sha256=manifest.sha256_file(ROOT / "package/ALGO_FREEZE.json"),
              runs=dict(wsl="python -m kite_judge dock --runtime package/runtime.wsl.json --threads 10",
                        container=f"docker run --network none kite-judge:{version} dock --threads 10"))
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def analyze(study, wsl, ctr):
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    out = compare(wsl, ctr, fz["ids"])
    out.update(study=str(study), wsl=str(wsl), container=str(ctr))
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=out["passed"], n_pick_equal=out["n_pick_equal"],
                          per_case=[{k: r[k] for k in ("id", "kite_poses_equal", "vina_poses_equal", "feature_max_abs", "pick_equal", "exit_codes")} for r in out["per_case"]]),
                     indent=1, default=str))
    return 0 if out["passed"] else 4


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--version", default="1.0.0")
    a = sub.add_parser("analyze")
    a.add_argument("--study", required=True)
    a.add_argument("--wsl", required=True)
    a.add_argument("--ctr", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.version)
        return 0
    return analyze(ns.study, ns.wsl, ns.ctr)


if __name__ == "__main__":
    sys.exit(main())
