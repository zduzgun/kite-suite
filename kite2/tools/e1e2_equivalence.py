"""E1 (RMSD) ve E2 (PoseBusters) eşdeğerlik kapıları (Plan 1 Görev 4, DESIGN bölüm 6).

Yeni ortamdaki değerlendirici, BENCH_F docking kollarının (h2, vina, gnina) seçilmiş pozlarında
dondurulmuş RMSD ve PoseBusters değerlerini üretmeli. Pozlar:
../KITE/BENCH_F_KOMPLEKSLER/01_DOCKED_LIGANDLAR/<PDB>/<PDB>_<kol>_<tohum>.sdf (salt okunur).

  freeze --out DIR      kuralları, E2 örneklemini ve dosya SHA256'larını dondurur (DIR yeni olmalı)
  run --study DIR       dondurmayı doğrular, koşar, e1_rows.jsonl, e2_rows.jsonl, summary.json yazar
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSES = ROOT.parent / "KITE/BENCH_F_KOMPLEKSLER/01_DOCKED_LIGANDLAR"
INPUTS = ROOT / "data/bench_f/inputs"
TSV = ROOT / "baselines/bench_f/results/tum_gorevler.tsv"
SELECTED = ROOT / "data/bench_f/selection/selected.jsonl"
ARMS = ("h2", "vina", "gnina")
TOL = 1e-3
E2_N, E2_SEED = 300, 20261020
HASHED = ["tools/e1e2_equivalence.py", "src/kite2/eval/rmsd.py", "src/kite2/eval/pb.py",
          "src/kite2/eval/baselines.py", "src/legacy_eval/__init__.py", "src/legacy_eval/errors.py",
          "src/legacy_eval/evalkit.py", "src/legacy_eval/f3_mapping.py"]
PACKAGES = ["numpy", "scipy", "rdkit", "gemmi", "PyYAML", "posebusters", "pandas"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify_e1(frozen_status, frozen_rmsd, new_rmsd, new_error):
    if frozen_status == "ok":
        if frozen_rmsd is None:
            raise ValueError("E_FROZEN_RMSD: ok satırında dondurulmuş RMSD yok")
        if new_error is not None:
            return "MAPPING_LOST"
        return "match" if abs(new_rmsd - frozen_rmsd) <= TOL else "MISMATCH"
    if frozen_status == "E_MAPPING":
        return "mapping_failed_same" if new_error is not None else "MAPPING_GAINED"
    return "other_status"


def parse_name(name):
    pdb_id, arm, seed = Path(name).stem.split("_")
    return pdb_id, arm, int(seed)


def e2_sample(rows):
    keys = sorted(k for k, r in rows.items() if r.arm in ARMS and r.status == "ok")
    return sorted(random.Random(E2_SEED).sample(keys, E2_N))


def read_pose(path):
    from rdkit import Chem
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    mol = supplier[0] if len(supplier) else None
    if mol is None:
        raise ValueError("E_SDF_READ")
    return mol


def e1_task(path):
    from kite2.eval.rmsd import mapped_rmsd
    pdb_id, arm, seed = parse_name(path.name)
    mol = read_pose(path)
    status = mol.GetProp("DURUM")
    frozen = mol.GetProp("RMSD_DONDURULMUS")
    frozen = float(frozen) if frozen else None
    try:
        new, err = mapped_rmsd(mol, INPUTS / pdb_id / "kristal_ligand.sdf"), None
    except Exception as e:
        new, err = None, f"{type(e).__name__}: {e}"
    return dict(pdb_id=pdb_id, arm=arm, seed=seed, sdf_status=status, sdf_pb=mol.GetProp("PB_GECERLI"),
                frozen_rmsd=frozen, new_rmsd=new, error=err, cls=classify_e1(status, frozen, new, err))


_PB = None


def e2_init():
    global _PB
    from kite2.eval.pb import PBChecker
    _PB = PBChecker()


def e2_task(key):
    pdb_id, arm, seed = key
    mol = read_pose(POSES / pdb_id / f"{pdb_id}_{arm}_{seed}.sdf")
    t = time.perf_counter()
    valid = _PB.valid(mol, INPUTS / pdb_id / "reseptor_hazirlanmis.pdb")
    return dict(pdb_id=pdb_id, arm=arm, seed=seed, new_pb=valid, sdf_pb=mol.GetProp("PB_GECERLI"),
                seconds=round(time.perf_counter() - t, 3))


def freeze(out):
    from kite2.eval.baselines import load_rows
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = load_rows(TSV)
    spec = dict(
        id="KITE2-P1-T4", purpose="E1 RMSD ve E2 PoseBusters eşdeğerliği (DESIGN bölüm 6)",
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        poses=str(POSES), arms=list(ARMS),
        e1_rule=dict(tolerance_A=TOL, pass_if="bütün 'ok' SDF'lerde match; MISMATCH, MAPPING_LOST, MAPPING_GAINED 0; "
                     "tum_gorevler.tsv'deki her 'ok' docking satırının SDF'i var"),
        e2_rule=dict(n=E2_N, seed=E2_SEED, population="tum_gorevler.tsv h2/vina/gnina 'ok' satırları, sıralı anahtar",
                     pass_if="300/300 yeni PB kararı dondurulmuş pb_gecerli ile aynı"),
        e2_sample=[list(k) for k in e2_sample(rows)],
        files={p: sha256(ROOT / p) for p in HASHED},
        inputs=dict(tum_gorevler_tsv=sha256(TSV), selected_jsonl=sha256(SELECTED)),
        environment=dict(python=platform.python_version(), executable=sys.executable,
                         packages={p: md.version(p) for p in PACKAGES}))
    (out / "protocol_freeze.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONDURULDU {out / 'protocol_freeze.json'}")


def run(study, workers):
    from kite2.eval.baselines import load_rows
    study = Path(study)
    spec = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    changed = [p for p, h in spec["files"].items() if sha256(ROOT / p) != h]
    changed += [k for k, p in (("tum_gorevler_tsv", TSV), ("selected_jsonl", SELECTED)) if sha256(p) != spec["inputs"][k]]
    if changed:
        raise RuntimeError(f"E_FREEZE_HASH: {changed}")
    if (study / "summary.json").exists():
        raise FileExistsError("E_ALREADY_RUN")
    rows = load_rows(TSV)
    t0 = time.time()
    paths = sorted(p for p in POSES.glob("*/*.sdf") if parse_name(p.name)[1] in ARMS)
    ctx = get_context("fork")
    with ctx.Pool(workers) as pool:
        e1 = pool.map(e1_task, paths, chunksize=16)
    t1 = time.time()
    with ctx.Pool(workers, initializer=e2_init) as pool:
        e2 = pool.map(e2_task, [tuple(k) for k in spec["e2_sample"]], chunksize=4)
    t2 = time.time()

    with (study / "e1_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in e1:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (study / "e2_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in e2:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Çapraz denetimler (rapor): SDF ile TSV durum/RMSD uyumu, eksik ok SDF'ler, katman uyumu.
    seen = {(r["pdb_id"], r["arm"], r["seed"]): r for r in e1}
    status_mismatch = [k for k, r in seen.items() if r["sdf_status"] != rows[k].status]
    tsv_rmsd_far = [k for k, r in seen.items() if r["frozen_rmsd"] is not None and rows[k].rmsd is not None
                    and abs(r["frozen_rmsd"] - rows[k].rmsd) > 5e-5]
    missing_ok = sorted(k for k, r in rows.items() if r.arm in ARMS and r.status == "ok" and k not in seen)
    sel = {json.loads(l)["pdb_id"]: json.loads(l)["stratum"] for l in SELECTED.read_text(encoding="utf-8").splitlines()}
    stratum_mismatch = sorted({k[0] for k, r in rows.items() if sel.get(k[0]) != r.stratum})
    e2_vs_tsv = [r for r in e2 if r["new_pb"] != rows[(r["pdb_id"], r["arm"], r["seed"])].pb_valid]
    e2_vs_sdf = [r for r in e2 if str(r["new_pb"]) != r["sdf_pb"]]

    classes = Counter(r["cls"] for r in e1)
    per_arm = defaultdict(Counter)
    for r in e1:
        per_arm[r["arm"]][r["cls"]] += 1
    n_ok = sum(1 for r in e1 if r["sdf_status"] == "ok")
    e1_pass = (classes["match"] == n_ok and not missing_ok and
               all(classes[c] == 0 for c in ("MISMATCH", "MAPPING_LOST", "MAPPING_GAINED")))
    e2_pass = len(e2) == E2_N and not e2_vs_tsv
    worst = max((abs(r["new_rmsd"] - r["frozen_rmsd"]) for r in e1 if r["cls"] in ("match", "MISMATCH")), default=None)
    summary = dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), workers=workers,
        seconds=dict(e1=round(t1 - t0, 1), e2=round(t2 - t1, 1)),
        e1=dict(decision="GEÇTİ" if e1_pass else "KALDI", files=len(e1), ok_files=n_ok, classes=dict(classes),
                per_arm={a: dict(c) for a, c in sorted(per_arm.items())}, max_abs_diff_A=worst,
                missing_ok_sdf=len(missing_ok), missing_ok_examples=[list(k) for k in missing_ok[:20]]),
        e2=dict(decision="GEÇTİ" if e2_pass else "KALDI", n=len(e2), agree_with_tsv=len(e2) - len(e2_vs_tsv),
                disagree=[{k: r[k] for k in ("pdb_id", "arm", "seed", "new_pb", "sdf_pb")} for r in e2_vs_tsv],
                agree_with_sdf_field=len(e2) - len(e2_vs_sdf),
                pb_true=sum(r["new_pb"] for r in e2)),
        cross_checks=dict(sdf_vs_tsv_status_mismatch=len(status_mismatch),
                          sdf_vs_tsv_rmsd_diff_over_5e_5=len(tsv_rmsd_far),
                          selected_vs_tsv_stratum_mismatch=stratum_mismatch[:20],
                          n_stratum_mismatch=len(stratum_mismatch)))
    (study / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0 if (e1_pass and e2_pass) else 4


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--study", required=True)
    r.add_argument("--workers", type=int, default=16)
    a = p.parse_args(argv)
    if a.cmd == "freeze":
        freeze(a.out)
        return 0
    return run(a.study, a.workers)


if __name__ == "__main__":
    sys.exit(main())
