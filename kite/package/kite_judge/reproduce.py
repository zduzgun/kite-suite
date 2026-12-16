"""kite-judge reproduce-test (DESIGN_D 2 ve 3 R2): Kapı T'yi PoseBusters zip'inden yeniden üretir.

Sıra: zip SHA256; 222 test vakasının girdileri; dondurulmuş `prepare_judge_case` (hazırlık ortamı, vaka başına 900 s);
`kite_judge_test freeze/run/analyze` (test kapısı gömülü onay dosyasıyla açılır, val açılmaz); `compare` alt komutu
(kite ortamında): hazırlık SHA eşleşmesi, seçilen poz uyumu, top-1 farkları, R2 kararı -> reproduction.json."""
import argparse
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import compare, manifest
from .errors import PackageError

ZIP_SHA = "495a8f432ee5612c0dfa3cc582829f112bfca3c29dddc2db2c3a8dc7609e721c"
CASE_TIMEOUT_S = 900
TEST_TOOL = "tools/kite_judge_test.py"


def test_ids(root):
    return (Path(root) / "data/posebusters_v1/test_ids.txt").read_text(encoding="utf-8").split()


def tune_ids(root):
    return (Path(root) / "splits/motorB/tune_ids.txt").read_text(encoding="utf-8").split()


def check_zip(zip_path):
    if manifest.sha256_file(zip_path) != ZIP_SHA:
        raise PackageError("E_SHA", f"{zip_path}: PoseBusters zip SHA256 beklenen {ZIP_SHA[:12]}... değil")


def extract_cases(zip_path, ids, dest):
    check_zip(zip_path)
    dest = Path(dest)
    with zipfile.ZipFile(zip_path) as z:
        for i in ids:
            d = dest / i
            d.mkdir(parents=True, exist_ok=True)
            for suf in ("protein.pdb", "ligand.sdf"):
                (d / f"{i}_{suf}").write_bytes(z.read(f"posebusters_benchmark_set/{i}/{i}_{suf}"))


def prepare_all(ws, ids, src, workers, *, cases_dir, log_dir):
    def one(i):
        folder = Path(cases_dir) / i
        rc = ws.run(ws.prep_python, ["-m", "kite_judge.prep_child", "--src", Path(src) / i, "--id", i, "--folder", folder,
                                     "--ccd-cache", ws.home / "kite_wsl/judge/ccd_cache"], log=Path(log_dir) / f"{i}.log", timeout=CASE_TIMEOUT_S)
        rj = folder / "result.json"
        st = json.loads(rj.read_text(encoding="utf-8")).get("status") if rj.exists() else f"cocuk_cikis_{rc}"
        return dict(id=i, status=st, rc=rc)
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        return list(ex.map(one, ids))


def run_gate(ws, workers, approval, *, log):
    rc = ws.run(ws.kite_python, [TEST_TOOL, "freeze", "--name", "reproduce", "--user-approval", approval], log=log)
    if rc:
        raise PackageError("E_GATE", f"kite_judge_test freeze çıkış {rc}")
    studies = sorted((ws.root / "artifacts").glob("*_judge_reproduce"))
    if len(studies) != 1:
        raise PackageError("E_GATE", f"beklenen tek dondurma, bulunan {len(studies)}")
    study = studies[0]
    for args in (["run", "--study", study, "--workers", workers], ["analyze", "--study", study]):
        rc = ws.run(ws.kite_python, [TEST_TOOL, *args], log=log)
        if rc:
            raise PackageError("E_GATE", f"kite_judge_test {args[0]} çıkış {rc}")
    return study


def compare_main(ws_root, ws_home, study, assets, out):
    """kite ortamında: reproduction.json; çıkış 0 (R2 geçti) ya da 4."""
    import lightgbm as lgb
    from . import picks
    ws_root, ws_home, study, assets, out = map(Path, (ws_root, ws_home, study, assets, out))
    ids = test_ids(ws_root)
    ref_prep = json.loads((assets / "prep_reference.json").read_text(encoding="utf-8"))["cases"]
    prep = compare.prep_match(ws_root / "data/prepared_pb1/cases", ref_prep, ids)
    rows_path = ws_home / "kite_wsl/judge" / study.name / "rows.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    boosters = {}
    for arm, m in fz["models"].items():
        if manifest.sha256_file(m["path"]) != m["sha256"]:
            raise PackageError("E_ASSET", f"model {arm}")
        boosters[arm] = lgb.Booster(model_file=m["path"])
    new_picks = picks.reference_picks(rows, boosters)
    ref_picks = [json.loads(l) for l in (assets / "test_reference_picks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pc = compare.picks_match(new_picks, ref_picks)
    new_an = json.loads((study / "analysis.json").read_text(encoding="utf-8"))
    ref_an = json.loads((assets / "test_analysis.json").read_text(encoding="utf-8"))
    verdict = compare.r2_verdict(prep, pc, new_an, ref_an)
    doc = dict(design="docs/DESIGN_D_PACKAGE.md 3 R2 (bilinen sonucun yeniden üretimi; yeni karar değil)", study=str(study),
               rows_sha256=manifest.sha256_file(rows_path), prep=prep, picks=pc,
               top1_new=new_an["top1"], top1_ref=ref_an["top1"], top1_diff={a: round(new_an["top1"][a] - ref_an["top1"][a], 5) for a in compare.ARMS},
               h2_vina_new=new_an["paired"]["h2-vina"], h2_vina_ref=ref_an["paired"]["h2-vina"], n_error_new=new_an.get("n_error"),
               verdict=verdict)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reproduction.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=verdict["passed"], checks=verdict["checks"]), ensure_ascii=False))
    return 0 if verdict["passed"] else 4


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    for k in ("--ws-root", "--ws-home", "--study", "--assets", "--out"):
        c.add_argument(k, required=True)
    ns = ap.parse_args(argv)
    return compare_main(ns.ws_root, ns.ws_home, ns.study, ns.assets, ns.out)


if __name__ == "__main__":
    sys.exit(main())
