"""Plan 5 Görev 5: poz öznitelikleri (docs/DESIGN_C.md 5), eğitim havuzu ve tune havuzu için aynı kod.

Poz başına FEATURE_NAMES sırasında 34 değer (hesaplanamayan NaN, adı errors'a):
- KITE kesin ChemPLP (ExactFastScorer; motor A ağırlıkları M5, torsiyon mmff): toplam ve TERM_KEYS.
- Vina 1.2.7 --score_only: toplam (inter+intra), inter, intra, torsiyon serbest enerjisi, tahmini bağlanma enerjisi (efe).
  Sapma (07.10.2026): DESIGN_C 5 "gauss1, gauss2, repulsion, hydrophobic, hbond" terimlerini sayar; 1.2.7 ikilisi --score_only
  çıktısında (verbosity 2 dahil) terim dökümü yazmaz (iş 027_judge_vina_fmt2), yalnız yukarıdaki bileşenler alınır.
  --local_only: toplam, düşüş (score_only toplam eksi local toplam), kayma (girdi poza ağır atom RMSD, fit yok).
- Küresel gerilim MMFF94 (extra_terms.strain), AD4 desolvasyon (extra_terms.Desolvation).
- Temas: 4,0 Å içinde reseptör ağır atomu (toplam, ligand ağır atomu başına), kutu dışı ağır atom sayısı.
- Havuz bağlamı: kendi motorundaki sıra, motor içi skor z-değeri, öbür motorun en yakın pozuna RMSD, 2 Å içindeki havuz komşusu, kaynak.
- Ligand: ağır atom, dönebilen bağ, formal yük, halka sayısı.
Eğitim: ~/kite_wsl/judge/<pool>/pools.jsonl satırları. Tune: K3 KITE pozları (ilk 9) + R05 Vina (ilk 5), 3 tohum, kite_rmsdpred ile
aynı havuz. Çıktı ~/kite_wsl/judge/<çalışma>/features.jsonl; özet artifacts/<UTC>_judge_feat_*/.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import kite_judge_common as C  # noqa: E402
import kite_k0  # noqa: E402
from kitedock import evalkit  # noqa: E402
from kitedock.reference import TERM_KEYS  # noqa: E402

K3_STUDY = ROOT / "artifacts/20261004T202817Z_k3"
RMSDPRED_STUDY = ROOT / "artifacts/20261006T171409Z_rmsdpred_tune"
CONTACT_A = 4.0
NEIGHBOR_A = 2.0
NAN = float("nan")
FEATURE_NAMES = ("chemplp_total",) + tuple(f"chemplp_{k}" for k in TERM_KEYS) + (
    "vina_total", "vina_inter", "vina_intra", "vina_tors", "vina_efe",
    "vina_local_total", "vina_local_drop", "vina_local_shift",
    "strain_mmff", "desolv",
    "contacts_total", "contacts_per_atom", "out_of_box",
    "own_rank", "own_z", "rmsd_other_nearest", "neighbors_2A", "src_vina",
    "lig_heavy", "lig_rotb", "lig_charge", "lig_rings")
assert len(FEATURE_NAMES) == 34
VINA_TORS_RE = r"\(3\) Torsional Free Energy\s*:\s*(-?\d+(?:\.\d+)?)"


# ---------------- yardımcılar ----------------
def parse_vina_terms(text):
    """--score_only çıktısından bileşenler: total (inter+intra), inter, intra, tors, efe (yoksa ValueError)."""
    d = kite_k0.parse_vina_stdout(text)
    m = re.search(VINA_TORS_RE, text)
    if not m:
        raise ValueError("Vina çıktısında '(3) Torsional Free Energy' yok")
    return dict(vina_total=d["total"], vina_inter=d["inter"], vina_intra=d["intra"], vina_tors=float(m.group(1)), vina_efe=d["efe"])


def vina_raw(case, ligand, mode, out=None):
    cmd = [str(kite_k0.VINA), "--receptor", str(case["receptor"]), "--ligand", str(ligand), "--cpu", "1",
           *evalkit.vina_box_args(case)] + (["--local_only", "--out", str(out)] if mode == "local_only" else ["--score_only"])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=kite_k0.VINA_TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f"vina --{mode} çıkış {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return p.stdout


def receptor_heavy_xyz(receptor_pdbqt):
    lines = Path(receptor_pdbqt).read_text(encoding="utf-8").splitlines()
    return np.array([evalkit.xyz_of(l) for l in evalkit.pdbqt_atoms(lines) if l[77:79].strip() not in ("H", "HD", "HS")])


def contacts(rec_tree, lig_heavy_xyz, box):
    """(toplam temas, ligand ağır atomu başına, kutu dışı ağır atom)."""
    x = np.asarray(lig_heavy_xyz, dtype=np.float64)
    n = sum(len(v) for v in rec_tree.query_ball_point(x, CONTACT_A))
    c, s = np.asarray(box["center_A"]), np.asarray(box["size_A"])
    out = int(np.sum(np.any((x < c - s / 2) | (x > c + s / 2), axis=1)))
    return int(n), float(n / len(x)), out


def ligand_descriptors(mol):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    heavy = Chem.RemoveHs(mol)
    return dict(lig_heavy=float(heavy.GetNumHeavyAtoms()), lig_rotb=float(rdMolDescriptors.CalcNumRotatableBonds(heavy)),
                lig_charge=float(Chem.GetFormalCharge(heavy)), lig_rings=float(rdMolDescriptors.CalcNumRings(heavy)))


def pool_context(poses):
    """poses: dict(src, rank, score, xyz (ağır, sorgu sırası)). Döner: poz başına dict(own_rank, own_z, rmsd_other_nearest,
    neighbors_2A, src_vina). Eşleme simetrisiz, fit yok."""
    xyz = [np.asarray(p["xyz"], dtype=np.float64) for p in poses]
    n = len(poses)
    d = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i != j and xyz[i].shape == xyz[j].shape:
                d[i, j] = float(np.sqrt(np.mean(np.sum((xyz[i] - xyz[j]) ** 2, axis=1))))
    out = []
    for i, p in enumerate(poses):
        same = [k for k, q in enumerate(poses) if q["src"] == p["src"]]
        sc = np.array([poses[k]["score"] if poses[k]["score"] is not None else np.nan for k in same], dtype=np.float64)
        z = 0.0
        if p["score"] is not None and len(sc) > 1 and np.isfinite(sc).all() and np.std(sc) > 0:
            z = float((p["score"] - sc.mean()) / sc.std())
        other = [d[i, k] for k, q in enumerate(poses) if q["src"] != p["src"]]
        out.append(dict(own_rank=float(p["rank"]), own_z=z, rmsd_other_nearest=float(min(other)) if other else NAN,
                        neighbors_2A=float(np.sum(d[i] <= NEIGHBOR_A)), src_vina=1.0 if p["src"] == "vina" else 0.0))
    return out


# ---------------- vaka bağlamı ----------------
class CaseScorers:
    """Vaka başına bir kez: ligand, reseptör, kesin ChemPLP, ek terimler, reseptör ağacı."""

    def __init__(self, case, cache_dir):
        from kitedock import extra_terms
        from kitedock.fastexact import ExactFastScorer
        from kitedock.ligand import Ligand
        from kitedock.receptor import Receptor
        self.case = case
        self.ctx = evalkit.Context(case)
        self.lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
        self.rec = Receptor.from_pdbqt(case["receptor"])
        self.exact = ExactFastScorer(self.rec, self.lig, case["box"])
        self.ectx = extra_terms.Context.from_case(case, self.lig, cache_dir=Path(cache_dir) / "strain")
        self.rec_tree = cKDTree(receptor_heavy_xyz(case["receptor"]))
        self.ligdesc = ligand_descriptors(self.ctx.mol)


def pose_features(cs, blk, work, stem):
    """Havuz bağlamı hariç öznitelikler; (dict ad -> değer, errors)."""
    import kite_lib
    from kitedock import extra_terms
    f, errors = {k: NAN for k in FEATURE_NAMES}, []
    f.update(cs.ligdesc)
    atoms = evalkit.pdbqt_atoms(blk)
    heavy = np.array([evalkit.xyz_of(atoms[i]) for i in cs.ctx.heavy_pos])
    try:
        n, per, out = contacts(cs.rec_tree, heavy, cs.case["box"])
        f.update(contacts_total=float(n), contacts_per_atom=per, out_of_box=float(out))
    except Exception:  # noqa: BLE001
        errors.append("contacts")
    xyz = None
    try:
        _, _, _, xyz, fit, hdev = kite_lib.model_params(cs.lig, cs.ctx, blk)
        if fit > kite_lib.FIT_MAX_A or hdev > kite_lib.H_BOND_TOL:
            raise ValueError(f"uydurma {fit:.4f} / H sapması {hdev:.4f}")
        t = cs.exact.terms(xyz)
        f.update({f"chemplp_{k}": float(v) for k, v in t.items()})
        f["chemplp_total"] = cs.exact.score(xyz)
    except Exception:  # noqa: BLE001
        errors.append("chemplp")
    if xyz is not None:
        for name in ("strain_mmff", "desolv"):
            try:
                f[name] = float(extra_terms.compute((name,), cs.ectx, xyz)[name])
            except Exception:  # noqa: BLE001
                errors.append(name)
    work = Path(work)
    vin = work / f"{stem}_in.pdbqt"
    vin.write_text("\n".join(l for l in blk if not l.startswith("REMARK")) + "\n", encoding="utf-8")
    try:
        txt = vina_raw(cs.case, vin, "score_only")
        f.update(parse_vina_terms(txt))
    except Exception:  # noqa: BLE001
        errors.append("vina_score")
    try:
        vout = work / f"{stem}_out.pdbqt"
        txt = vina_raw(cs.case, vin, "local_only", vout)
        f["vina_local_total"] = kite_k0.parse_vina_stdout(txt)["total"]
        f["vina_local_drop"] = f["vina_total"] - f["vina_local_total"]
        ob = evalkit.pdbqt_models(vout.read_text(encoding="utf-8"))[0]
        oa = evalkit.pdbqt_atoms(ob)
        oh = np.array([evalkit.xyz_of(oa[i]) for i in cs.ctx.heavy_pos])
        f["vina_local_shift"] = float(np.sqrt(np.mean(np.sum((oh - heavy) ** 2, axis=1))))
    except Exception:  # noqa: BLE001
        errors.append("vina_local")
    return f, errors


def _row_features(cs, entries, work, ident_seed):
    """entries: list of dict(src, rank, rmsd, score, blk, xyz). Döner poz listesi (features sırayla)."""
    ctxs = pool_context([dict(src=e["src"], rank=e["rank"], score=e["score"], xyz=e["xyz"]) for e in entries])
    poses = []
    for k, (e, pc) in enumerate(zip(entries, ctxs)):
        f, errors = pose_features(cs, e["blk"], work, f"{ident_seed}_{k}")
        f.update(pc)
        poses.append(dict(src=e["src"], rank=e["rank"], rmsd=e["rmsd"], features=[float(f[n]) for n in FEATURE_NAMES], errors=errors))
    return poses


def _heavy(ctx, blk):
    atoms = evalkit.pdbqt_atoms(blk)
    return [evalkit.xyz_of(atoms[i]) for i in ctx.heavy_pos]


def case_job(ident, study, pool_row):
    """Eğitim: pools.jsonl satırından (pozlar runs/<id>/{kite,vina}/poses.pdbqt içinden yeniden okunur)."""
    evalkit.refuse_locked(ident)
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    rec = dict(id=ident, seed=int(pool_row["seed"]), has_positive=bool(pool_row["has_positive"]), status="ok", poses=[])
    try:
        if pool_row.get("status") != "ok":
            raise ValueError("havuz satırı hatalı")
        case = C.load_judge_case(C.rehome(fz["cases_dir"], fz.get("home", "")), ident)
        cs = CaseScorers(case, C.judge_dir(study) / "cache")
        runs = C.rehome(fz["pool_runs"], fz.get("home", "")) / ident
        texts = {src: (runs / src / "poses.pdbqt").read_text(encoding="utf-8") for src in ("kite", "vina")}
        blocks = {src: evalkit.pdbqt_models(t) for src, t in texts.items()}
        entries = []
        for p in pool_row["poses"]:
            blk = blocks[p["src"]][p["rank"] - 1]
            entries.append(dict(src=p["src"], rank=p["rank"], rmsd=p["rmsd"], score=p["score"], blk=blk, xyz=p["xyz"]))
        with tempfile.TemporaryDirectory(prefix="kjf_") as work:
            rec["poses"] = _row_features(cs, entries, work, f"{ident}_{pool_row['seed']}")
    except Exception:  # noqa: BLE001
        rec.update(status="error", error=traceback.format_exc()[-1500:])
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    return rec


def tune_case_job(ident, seeds, study, vina_texts=None):
    """Tune: K3 KITE (ilk 9) + R05 Vina (ilk 5), tohum başına satır; kite_rmsdpred.case_job ile aynı havuz."""
    evalkit.refuse_locked(ident)
    import kite_dev as KD
    study = Path(study)
    case = evalkit.load_case(ident)
    if vina_texts is None:
        vina_texts = KD._vina_texts([ident], seeds)
    recs = []
    cs = None
    for s in seeds:
        t0 = time.perf_counter()
        rec = dict(id=ident, seed=int(s), status="ok", poses=[])
        try:
            if cs is None:
                cs = CaseScorers(case, C.judge_dir(study) / "cache")
            entries = []
            d = K3_STUDY / "runs" / ident / f"s{s}"
            try:
                kt = (d / "poses.pdbqt").read_text(encoding="utf-8")
                kex = [p["exact"] for p in json.loads((d / "run.json").read_text(encoding="utf-8"))["poses"]]
                krms = [q["rmsd_A"] for q in evalkit.poses_rmsd(kt, cs.ctx)]
                for k, blk in enumerate(evalkit.pdbqt_models(kt)[:C.N_KITE]):
                    entries.append(dict(src="kite", rank=k + 1, rmsd=float(krms[k]), score=float(kex[k]), blk=blk, xyz=_heavy(cs.ctx, blk)))
            except Exception:  # noqa: BLE001  (K3'te başarısız: KITE pozu yok; kite_rmsdpred ile aynı)
                rec["kite_error"] = traceback.format_exc()[-500:]
            vt = vina_texts[(ident, s)]
            vrms = [q["rmsd_A"] for q in evalkit.poses_rmsd(vt, cs.ctx)]
            for k, blk in enumerate(evalkit.pdbqt_models(vt)[:C.N_VINA]):
                entries.append(dict(src="vina", rank=k + 1, rmsd=float(vrms[k]), score=kite_k0.vina_total(blk), blk=blk, xyz=_heavy(cs.ctx, blk)))
            rec["has_positive"] = any(e["rmsd"] <= C.SUCCESS_A for e in entries)
            with tempfile.TemporaryDirectory(prefix="kjf_") as work:
                rec["poses"] = _row_features(cs, entries, work, f"{ident}_{s}")
        except Exception:  # noqa: BLE001  (paydada başarısız)
            rec.update(status="error", error=traceback.format_exc()[-1500:], has_positive=False)
        rec["wall_s"] = round(time.perf_counter() - t0, 1)
        recs.append(rec)
    return recs


# ---------------- çalışma ----------------
def _identity():
    import kite_dev as KD
    from kite_dock import git_state
    head, dirty = git_state()
    return dict(tool_sha256=C.sha256_file(Path(__file__).resolve()), versions=KD._versions(), git_head=head, git_dirty=dirty,
                vina_sha256=evalkit.sha256(kite_k0.VINA), source_digest=KD.SOURCE_DIGEST if hasattr(KD, "SOURCE_DIGEST") else None)


def freeze(name, pool_study=None, tune=False):
    study = C.new_study(name)
    fz = dict(kind="judge_feat", created_utc=datetime.now(timezone.utc).isoformat(), identity=_identity(), tune=bool(tune), home=str(Path.home()),
              feature_names=list(FEATURE_NAMES), contact_A=CONTACT_A, neighbor_A=NEIGHBOR_A, n_kite=C.N_KITE, n_vina=C.N_VINA,
              success_A=C.SUCCESS_A)
    if tune:
        ids = evalkit.load_ids("tune")
        fz.update(ids=ids, seeds=list(C.TUNE_SEEDS), k3_study=str(K3_STUDY), k3_freeze_sha256=evalkit.sha256(K3_STUDY / "protocol_freeze.json"),
                  pool_archive_sha256=evalkit.sha256(kite_k0.POOL_ARCHIVE), tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]),
                  reference=dict(rmsdpred_study=str(RMSDPRED_STUDY)))
    else:
        pool_study = Path(pool_study).resolve()
        pfz = json.loads((pool_study / "protocol_freeze.json").read_text(encoding="utf-8"))
        # cases_dir havuz dondurmasından gelir; o dondurma başka makinede (ev dizini farklı) yapılmış olabilir:
        # havuz dondurmasının kendi home'u ile bu makineye taşınır (TRUBA'da 08.10.2026 hatası: yol yerel kaldı).
        fz.update(pool_study=str(pool_study), pools_jsonl=str(C.JUDGE_ROOT / pool_study.name / "pools.jsonl"),
                  pools_sha256=C.sha256_file(C.JUDGE_ROOT / pool_study.name / "pools.jsonl"),
                  pool_runs=str(C.JUDGE_ROOT / pool_study.name / "runs"),
                  cases_dir=str(C.rehome(pfz["cases_dir"], pfz.get("home", ""))))
    (study / "feature_names.json").write_text(json.dumps(list(FEATURE_NAMES), indent=1), encoding="utf-8")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def _worker(args):
    kind, ident, study, payload = args
    if kind == "tune":
        return tune_case_job(ident, payload["seeds"], study, payload["vina_texts"])
    return [case_job(ident, study, payload)]


def out_path(study, suffix=None):
    return C.judge_dir(study) / (f"features.{suffix}.jsonl" if suffix else "features.jsonl")


def merge(study):
    study = Path(study).resolve()
    parts = sorted(C.judge_dir(study).glob("features.*.jsonl"))
    n = C.merge_jsonl(parts, out_path(study))
    print(f"{len(parts)} parça -> features.jsonl ({n} satır)")
    return n


def run(study, workers=8, ids=None, out_suffix=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    study = Path(study).resolve()
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if fz["identity"]["tool_sha256"] != C.sha256_file(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    out = out_path(study, out_suffix)
    done = C.done_ids(out)
    if fz["tune"]:
        import kite_dev as KD
        todo = [i for i in fz["ids"] if i not in done and (not ids or i in set(ids))]
        vt = KD._vina_texts(todo, fz["seeds"])
        jobs = [("tune", i, str(study), dict(seeds=fz["seeds"], vina_texts={k: v for k, v in vt.items() if k[0] == i})) for i in todo]
    else:
        rows = {r["id"]: r for r in C.read_jsonl(C.rehome(fz["pools_jsonl"], fz.get("home", "")))}
        todo = [i for i in rows if i not in done and (not ids or i in set(ids))]
        jobs = [("train", i, str(study), rows[i]) for i in todo]
    print(f"{len(jobs)} vaka ({len(done)} bitmiş); {workers} işçi", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        for n, recs in enumerate(ex.map(_worker, jobs), 1):
            for rec in recs:
                C.append_jsonl(out, rec)
            r = recs[0]
            ne = sum(len(p["errors"]) for q in recs for p in q["poses"])
            print(f"{n}/{len(jobs)} {r['id']} {' '.join(q['status'] for q in recs)} npos={sum(len(q['poses']) for q in recs)} "
                  f"term_err={ne} {sum(q['wall_s'] for q in recs):.0f}s [{time.perf_counter() - t0:.0f}s]", flush=True)


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    X = np.array([p["features"] for r in ok for p in r["poses"]], dtype=np.float64) if ok else np.zeros((0, len(FEATURE_NAMES)))
    from collections import Counter
    errs = Counter(e for r in ok for p in r["poses"] for e in p["errors"])
    out = dict(n_rows=len(rows), n_ok=len(ok), n_error=len(rows) - len(ok), n_poses=int(X.shape[0]),
               nan_frac={n: round(float(np.mean(np.isnan(X[:, i]))), 4) for i, n in enumerate(FEATURE_NAMES)} if len(X) else {},
               term_errors=dict(errs), wall_s=dict(median=float(np.median([r["wall_s"] for r in ok])) if ok else None,
                                                   total=round(sum(r["wall_s"] for r in rows), 1)))
    if ok:
        def rate(pick):
            v = []
            for r in ok:
                sel = pick(r["poses"])
                v.append(sel is not None and sel["rmsd"] <= C.SUCCESS_A)
            return round(float(np.mean(v)), 4)
        first = lambda src: (lambda poses: next((p for p in poses if p["src"] == src and p["rank"] == 1), None))
        out["top1"] = dict(kite=rate(first("kite")), vina=rate(first("vina")))
        out["oracle"] = rate(lambda poses: min(poses, key=lambda p: p["rmsd"]) if poses else None)
    return out


def analyze(study):
    study = Path(study).resolve()
    if (study / "summary.json").exists():
        raise RuntimeError("summary.json var; analiz bir kez")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    rows = C.read_jsonl(C.judge_dir(study) / "features.jsonl")
    out = summarize(rows)
    if fz["tune"]:
        ref = json.loads((RMSDPRED_STUDY / "analysis.json").read_text(encoding="utf-8"))
        out["reference_rmsdpred"] = dict(top1=ref.get("top1"), n_case_seeds=ref.get("n_case_seeds"))
        out["expected_n_rows"] = len(fz["ids"]) * len(fz["seeds"])
    out["features_sha256"] = C.sha256_file(C.judge_dir(study) / "features.jsonl")
    (study / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "nan_frac"}, indent=1, ensure_ascii=False))
    print("NaN oranı > 0:", {k: v for k, v in out.get("nan_frac", {}).items() if v > 0})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", required=True); f.add_argument("--pool"); f.add_argument("--tune", action="store_true")
    r = sub.add_parser("run"); r.add_argument("--study", required=True); r.add_argument("--workers", type=int, default=8); r.add_argument("--ids", nargs="*")
    r.add_argument("--ids-file"); r.add_argument("--out-suffix")
    m = sub.add_parser("merge"); m.add_argument("--study", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        if not ns.tune and not ns.pool:
            ap.error("--pool ya da --tune gerekir")
        freeze(ns.name, ns.pool, ns.tune)
    elif ns.cmd == "run":
        ids = ns.ids or (Path(ns.ids_file).read_text(encoding="utf-8").split() if ns.ids_file else None)
        run(ns.study, ns.workers, ids, ns.out_suffix)
    elif ns.cmd == "merge":
        merge(ns.study)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
