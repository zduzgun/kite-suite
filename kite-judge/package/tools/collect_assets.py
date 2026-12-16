"""Plan 6 Görev 3: package/assets/ (metin varlıkları, git içinde) ve ~/kite_wsl/package/blobs/ (ikililer, CCD arşivi).

kite ortamında, WSL'de koşar (tek seferlik). Varlıklar: modeller, K3 dondurması, PB2 analizi, Kapı T dondurması ve analizi,
referans seçimler (Kapı T rows.jsonl ve dondurulmuş modellerden; RMSD'ler Kapı T picks.jsonl ile birebir denetlenir),
408 dev ve test vakasının hazırlık SHA listesi ve kutuları, yeniden üretim onay dosyası. Hiçbir koordinat yazılmaz."""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package"):
    sys.path.insert(0, str(p))

from kite_judge import blobs, manifest, picks  # noqa: E402
from kite_judge.errors import PackageError  # noqa: E402

TRAIN = "artifacts/20261008T133348Z_judge_train_full"
K3 = "artifacts/20261004T202817Z_k3"
GATE = "artifacts/20261008T140821Z_judge_test_gate"
ROWS_SHA = "ca02253e0b058fc7c38b5e2999b93a009aaeed98c886a425c9a5853bd68bece5"
PREP_FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "reference_ligand.sdf")
ASSETS = ROOT / "package/assets"
BLOBS = Path.home() / "kite_wsl/package/blobs"
# (ad, kaynak, place)
COPY = [("model_h1.txt", f"{TRAIN}/model_h1.txt", f"{TRAIN}/model_h1.txt"),
        ("model_h2.txt", f"{TRAIN}/model_h2.txt", f"{TRAIN}/model_h2.txt"),
        ("train_cv.json", f"{TRAIN}/cv.json", None),
        ("train_importance.json", f"{TRAIN}/importance.json", None),
        ("k3_protocol_freeze.json", f"{K3}/protocol_freeze.json", f"{K3}/protocol_freeze.json"),
        ("pb2_analysis_runs.json", "baselines/pb2_compare/analysis_runs.json", "baselines/pb2_compare/analysis_runs.json"),
        ("test_gate_freeze.json", f"{GATE}/protocol_freeze.json", None),
        ("test_analysis.json", f"{GATE}/analysis.json", None)]


def main():
    import lightgbm as lgb
    import kite_judge_common as C
    import kite_judge_prep as KP
    import kite_k0
    from kitedock import evalkit
    for d in (ASSETS, BLOBS):
        if d.exists():
            raise SystemExit(f"{d} var")
    ASSETS.mkdir(parents=True)
    BLOBS.mkdir(parents=True)
    entries = []

    def add(name, store, place, source):
        base = ASSETS if store == "assets" else BLOBS
        entries.append(dict(path=name, sha256=manifest.sha256_file(base / name), store=store, place=place, source=source))

    for name, src, place in COPY:
        shutil.copyfile(ROOT / src, ASSETS / name)
        add(name, "assets", place, src)
    # referans seçimler
    rows_path = C.JUDGE_ROOT / Path(GATE).name / "rows.jsonl"
    if manifest.sha256_file(rows_path) != ROWS_SHA:
        raise PackageError("E_SHA", f"{rows_path}")
    rows = C.read_jsonl(rows_path)
    boosters = {a: lgb.Booster(model_file=str(ROOT / TRAIN / f"model_{a}.txt")) for a in ("h1", "h2")}
    ref = picks.reference_picks(rows, boosters)
    study_picks = {(r["id"], int(r["seed"])): r for r in C.read_jsonl(ROOT / GATE / "picks.jsonl")}
    for r in ref:
        sp = study_picks[(r["id"], r["seed"])]
        for a in ("h0", "vina", "oracle", "h1", "h2"):
            got = r[a]["rmsd"] if isinstance(r[a], dict) else r[a]
            if got != sp[a] or bool(r["error"]) != bool(sp["error"]):
                raise PackageError("E_SHA", f"referans seçim uyuşmuyor {r['id']} {r['seed']} {a}: {got} != {sp[a]}")
    (ASSETS / "test_reference_picks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(ref, key=lambda r: (r["id"], r["seed"]))), encoding="utf-8")
    add("test_reference_picks.jsonl", "assets", None, f"picks.reference_picks({rows_path}, {TRAIN}/model_*.txt)")
    # hazırlık SHA listesi
    files = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))["files"]
    cases = {}
    for ident in sorted(evalkit.load_ids("dev") + evalkit.load_ids("test")):
        res = json.loads((evalkit.CASES / ident / "result.json").read_text(encoding="utf-8"))
        cases[ident] = dict(status=res["status"], box=res["box"],
                            files={n: files[f"data/prepared_pb1/cases/{ident}/{n}"] for n in PREP_FILES})
    (ASSETS / "prep_reference.json").write_text(json.dumps(dict(source="MANIFEST_SHA256.json ve data/prepared_pb1/cases/<id>/result.json", cases=cases), indent=1) + "\n", encoding="utf-8")
    add("prep_reference.json", "assets", None, "MANIFEST_SHA256.json")
    fz = json.loads((ROOT / GATE / "protocol_freeze.json").read_text(encoding="utf-8"))
    (ASSETS / "test_gate_approval.json").write_text(json.dumps(dict(
        kind="judge_test_gate_reproduction",
        user_approval=f"Kapı T yeniden üretimi (DESIGN_D 3 R2; yeni karar değil). Özgün onay: {fz['user_approval']}",
        source_freeze_sha256=manifest.sha256_file(ROOT / GATE / "protocol_freeze.json")), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    add("test_gate_approval.json", "assets", None, f"{GATE}/protocol_freeze.json")
    # blob'lar
    for name, src, place in (("vina", kite_k0.VINA, "home:lipdock_wsl/bin/vina"),
                             ("mmseqs", Path.home() / "kite_wsl/bin/mmseqs", "home:kite_wsl/bin/mmseqs")):
        shutil.copyfile(src, BLOBS / name)
        os.chmod(BLOBS / name, 0o755)
        add(name, "blobs", place, str(src))
    n = blobs.pack_union([KP.CCD_SEED, KP.CCD_CACHE], BLOBS / "ccd_cache.tar")
    add("ccd_cache.tar", "blobs", "home:kite_wsl/judge/ccd_cache", f"{KP.CCD_SEED} + {KP.CCD_CACHE} ({len(n)} dosya)")
    manifest.write(ASSETS / "MANIFEST.json", entries, note="Plan 6 Görev 3; store=blobs dosyaları git dışında ~/kite_wsl/package/blobs")
    print(len(entries), "varlık;", len(n), "CCD dosyası")


if __name__ == "__main__":
    main()
