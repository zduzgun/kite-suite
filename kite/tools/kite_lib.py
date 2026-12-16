"""Plan 4 Görev 6 ve 8: tune poz kütüphanesi, işleme yapılandırmaları, menü dondurma, koşu ve motor B seçimi.

Kütüphane (yalnız tune; kristal koordinat hiçbir pozun başlangıcı değildir): her tune vaka-tohumu için K3'ün 9 KITE
pozu (poses.pdbqt) ve R05 havuzunun ilk 5 Vina pozu (dosya sırası). Her poz lig.fit ile ligand parametrelerine çevrilir
(ağır atomlar uydurulur, polar H'ler dosyadan; kite_k4.vina_full_model ile aynı yol). İşleme yapılandırması (torsiyon
kaynağı, cila türü ve bütçesi, ek terimler) her poza baştan uygulanır; cila pozu oynattığı için RMSD cila sonrası
yeniden hesaplanır (evalkit, fitsiz, graf/stereo eşlemeli). Değişkenler (DESIGN_B bölüm 4, PLAN4 Görev 8) bu kayıtlar
üzerinde sıralama kuralıdır; ağırlık ayarlı olanlar tools/kite_fit.py ile kat dışı değerlendirilir.

  build    --out artifacts [--workers 4]                    kütüphane (bir kez)
  freeze   --out artifacts --lib artifacts/<UTC>_poselib    menü ve seçim kuralı (kullanıcı onayından sonra)
  run      --study artifacts/<UTC>_menu [--workers 4]       işleme yapılandırmaları ve değişken sonuçları (sürdürülebilir)
  choose   --study artifacts/<UTC>_menu                     seçim kuralı (bir kez)
Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_lib.py <alt komut> ...
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_dev as KD  # noqa: E402
from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402
from kitedock.errors import KiteError  # noqa: E402

SEEDS = (20260926, 20260927, 20260928)
K3_STUDY = ROOT / "artifacts/20261004T202817Z_k3"
N_KITE, N_VINA = 9, 5
SUCCESS_A = 2.0
FIT_MAX_A = 0.05
H_BOND_TOL = 0.1
POLISH_EVALS = 5000                       # Görev 4b kalibrasyonu (kesin cila) ve motor A (ızgara cila) ile aynı
TERM_KEYS = ("plp", "hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch", "clash", "tors", "site")

# İşleme yapılandırmaları: (torsiyon, cila, ek terimler). Değişkenler bunların kayıtlarını paylaşır.
CONFIGS = {
    "C_mmff_grid": dict(torsion="mmff", polish="grid", extra=()),          # V0 ikincil (Vina pozları motor A yolu)
    "C_tripos_grid": dict(torsion="tripos", polish="grid", extra=()),      # V1
    "C_mmff_exact": dict(torsion="mmff", polish="exact", extra=()),        # V2
    "C_tripos_exact": dict(torsion="tripos", polish="exact", extra=("strain_mmff", "desolv")),   # V3, V4, V5, V7-V9
}
# Menü (DESIGN_B bölüm 4; V6, V10, V11 çıkarıldı, STATE 05.10.2026). fit: None = M5 toplamı (ayar yok);
# "extra" = ChemPLP M5 sabit, yalnız ek terim ağırlıkları; "plp" = ChemPLP oranları; "all" = ikisi birden.
MENU = (
    dict(code="V0", config=None, fit=None, extra=(), n_interv=0),
    dict(code="V1", config="C_tripos_grid", fit=None, extra=(), n_interv=1),
    dict(code="V2", config="C_mmff_exact", fit=None, extra=(), n_interv=1),
    dict(code="V3", config="C_tripos_exact", fit=None, extra=(), n_interv=2),
    dict(code="V4", config="C_tripos_exact", fit="extra", extra=("strain_mmff",), n_interv=4),
    dict(code="V5", config="C_tripos_exact", fit="extra", extra=("desolv",), n_interv=4),
    dict(code="V7", config="C_tripos_exact", fit="extra", extra=("strain_mmff", "desolv"), n_interv=5),
    dict(code="V8", config="C_tripos_exact", fit="plp", extra=(), n_interv=3),
    dict(code="V9", config="C_tripos_exact", fit="all", extra=("strain_mmff", "desolv"), n_interv=5),
)
SELECTION_RULE = ("birincil ölçüt: tune'da yalnız 9 KITE pozu içinden seçilen top-1 pozun başarısı (RMSD <= 2 Å; "
                  "ağırlık ayarlı değişkenlerde kat dışı değer); en yüksek değişken motor B olur; eşitlikte daha az "
                  "müdahale (torsiyon, cila, ağırlık ayarı ve her ek terim birer sayılır); o da eşitse menü sırası. "
                  "V0 seçilirse motor B yoktur: dur ve tartış. Hata (poz işlenemedi, ek terim hesaplanamadı) olan "
                  "vaka-tohum o değişkende başarısız sayılır (paydada).")


# ---------------- kütüphane ----------------
def model_params(lig, ctx, blk):
    """PDBQT modelinden (rotvec, trans, tors, tam xyz, uydurma RMSD'si, polar H bağ sapması); kite_k4.vina_full_model
    ile aynı kurgu (ağır atomlara lig.fit, polar H'ler dosyadan)."""
    atoms = evalkit.pdbqt_atoms(blk)
    if len(atoms) != len(lig.pdbqt_order):
        raise ValueError("model atom sayısı sorgu PDBQT'siyle uyuşmuyor")
    h = np.array([evalkit.xyz_of(atoms[j]) for j in ctx.heavy_pos])
    rv, tr, to, fit = lig.fit(h)
    xyz = lig.build(rv, tr, to)
    hdev = 0.0
    for n, idx in enumerate(lig.pdbqt_order):
        a = lig.mol.GetAtomWithIdx(int(idx))
        if a.GetAtomicNum() != 1:
            continue
        nb = a.GetNeighbors()[0].GetIdx()
        q = np.array(evalkit.xyz_of(atoms[n]))
        d0 = float(np.linalg.norm(lig.xyz0[idx] - lig.xyz0[nb]))
        hdev = max(hdev, abs(float(np.linalg.norm(q - xyz[nb])) - d0))
        xyz[idx] = q
    return rv, tr, to, xyz, fit, hdev


def build_case(case, vina_texts, seeds=SEEDS, k3_study=K3_STUDY):
    """Bir tune vakasının kütüphane satırları (vaka-tohum başına)."""
    from kitedock.ligand import Ligand
    evalkit.refuse_locked(case["id"])
    ident = case["id"]
    ctx = evalkit.Context(case)
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    rows = []
    for s in seeds:
        row = dict(id=ident, seed=int(s), poses=[])
        try:
            d = Path(k3_study) / "runs" / ident / f"s{s}"
            kt = (d / "poses.pdbqt").read_text(encoding="utf-8")
            kex = [p["exact"] for p in KD._read(d / "run.json")["poses"]]
            for src, text, n in (("kite", kt, N_KITE), ("vina", vina_texts[s], N_VINA)):
                blocks = evalkit.pdbqt_models(text)
                rm = [p["rmsd_A"] for p in evalkit.poses_rmsd(text, ctx)]
                for k, blk in enumerate(blocks[:n]):
                    rv, tr, to, xyz, fit, hdev = model_params(lig, ctx, blk)
                    if fit > FIT_MAX_A or hdev > H_BOND_TOL:
                        raise ValueError(f"{src} {k + 1}: uydurma {fit:.4f} / H sapması {hdev:.4f}")
                    row["poses"].append(dict(src=src, rank=k + 1, rv=rv.tolist(), tr=tr.tolist(), to=to.tolist(),
                                             xyz=np.round(xyz, 5).tolist(), fit=fit, rmsd_file=rm[k],
                                             k3_exact=float(kex[k]) if src == "kite" else None))
            row["status"] = "ok"
        except Exception:  # noqa: BLE001  (kayda geçer; bu vaka-tohum her değişkende başarısız)
            row.update(status="error", error=traceback.format_exc()[-1500:])
        rows.append(row)
    return rows


def _identity():
    from kite_dock import git_state
    head, dirty = git_state()
    return dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                fit_tool_sha256=evalkit.sha256(ROOT / "tools/kite_fit.py"), versions=KD._versions(),
                git_head=head, git_dirty=dirty)


def _pool(fn, jobs, workers):
    from kitedock.dock import _single_thread_env
    with _single_thread_env(), ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        for f in as_completed(futs):
            yield f.result()


def _append(path, rows):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))


def build(out, workers=4):
    ids = evalkit.load_ids("tune")
    study = KD.new_study(out, "poselib")
    k3 = K3_STUDY
    k3_files = {f"runs/{i}/s{s}/{f}": evalkit.sha256(k3 / "runs" / i / f"s{s}" / f)
                for i in ids for s in SEEDS for f in ("poses.pdbqt", "run.json")}
    KD._write(study / "protocol.json", dict(kind="poselib", ids=ids, seeds=list(SEEDS), n_kite=N_KITE, n_vina=N_VINA,
                                            k3_study=KD._rel(k3), k3_files_sha256=k3_files,
                                            pool_archive_sha256=evalkit.sha256(KD.POOL_ARCHIVE),
                                            tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]),
                                            identity=_identity()))
    texts = KD._vina_texts(ids, SEEDS)
    jobs = [(evalkit.load_case(i), {s: texts[(i, s)] for s in SEEDS}) for i in ids]
    n = 0
    for rows in _pool(build_case, jobs, workers):
        _append(study / "library.jsonl", rows)
        n += 1
        print(f"[{n}/{len(jobs)}] {rows[0]['id']}: {[r['status'] for r in rows]}", flush=True)
    return study


def load_library(lib):
    rows = KD._read_jsonl(Path(lib) / "library.jsonl")
    return {(r["id"], int(r["seed"])): r for r in rows}


# ---------------- işleme ----------------
def eval_case(case, lib_rows, config, polish_evals=POLISH_EVALS):
    """Bir vakanın kütüphane pozlarına işleme yapılandırmasını uygular: cila (ızgara ya da kesin; bütçe
    polish_evals), cila sonrası RMSD, kesin ChemPLP terimleri (yapılandırmanın torsiyon kaynağıyla) ve ek terimler."""
    from kitedock import dock as D
    from kitedock import extra_terms
    evalkit.refuse_locked(case["id"])
    out = []
    t0 = time.perf_counter()
    try:
        problem = D.DockProblem.from_case(case, torsion=config["torsion"])
        ctx = evalkit.Context(case)
        ectx = extra_terms.Context.from_case(case, problem.lig) if config["extra"] else None
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()[-1500:]
        return [dict(id=r["id"], seed=r["seed"], status="error", error=tb) for r in lib_rows]
    lig = problem.lig
    for r in lib_rows:
        rec = dict(id=r["id"], seed=r["seed"], status=r["status"], poses=[])
        if r["status"] != "ok":
            rec["error"] = "kütüphane satırı hatalı"
            out.append(rec)
            continue
        for p in r["poses"]:
            q = dict(src=p["src"], rank=p["rank"])
            try:
                c = D.finish_candidate(problem, np.array(p["rv"]), np.array(p["tr"]), np.array(p["to"]),
                                       polish_evals, config["polish"])
                xyz = c["xyz"]
                q.update(rmsd=float(ctx.rmsd(xyz[lig.heavy])), polish_evals=c["polish_evals"],
                         hit_budget=c["hit_budget"], terms={k: float(v) for k, v in
                                                            problem.exact_fast.terms(xyz).items()})
                if config["extra"]:
                    q["extra"] = {}
                    for name in config["extra"]:
                        try:
                            q["extra"][name] = float(extra_terms.compute((name,), ectx, xyz)[name])
                        except KiteError as e:
                            q.setdefault("extra_errors", {})[name] = f"{e.code}: {e}"
            except Exception:  # noqa: BLE001
                q["error"] = traceback.format_exc()[-800:]
            rec["poses"].append(q)
        out.append(rec)
    for rec in out:
        rec["case_s"] = time.perf_counter() - t0
    return out


# ---------------- sıralama ve ölçütler ----------------
def pose_score(q, weights=None):
    """weights None: ChemPLP terimlerinin toplamı (kesin skor). Değilse Σ_k r_k term_k + Σ_e w_e extra_e (anahtarı
    olmayan terim r = 1). Hesaplanamayan pozda (hata ya da gereken ek terim yok) None."""
    if "error" in q or "terms" not in q:
        return None
    if weights is None:
        return float(sum(q["terms"].values()))
    s = 0.0
    for k, v in q["terms"].items():
        s += weights.get(k, 1.0) * v
    for k, w in weights.items():
        if k in TERM_KEYS:
            continue
        v = q.get("extra", {}).get(k)
        if v is None:
            return None
        s += w * v
    return s


def top1(rec, weights=None, pool=("kite",)):
    """Vaka-tohumun top-1 başarısı (bool); seçim havuzdaki pozlardan en düşük puan, eşitlikte havuz sırası.
    Havuzda puanlanamayan poz varsa vaka-tohum başarısız (paydada)."""
    if rec.get("status") != "ok":
        return False
    cand = [q for q in rec["poses"] if q["src"] in pool]
    sc = [pose_score(q, weights) for q in cand]
    if not cand or any(v is None for v in sc):
        return False
    i = min(range(len(cand)), key=lambda j: (sc[j], j))
    return bool(cand[i]["rmsd"] <= SUCCESS_A)


def v0_top1(lib_row, grid_rec=None, pool=("kite",)):
    """V0 (motor A olduğu gibi): KITE pozları K3 sırası ve dosya RMSD'si; ikincil havuzda Vina pozları motor A
    yoluyla (ızgara cila, M5 kesin skor) C_mmff_grid kayıtlarından."""
    if lib_row.get("status") != "ok":
        return False
    cand = [(p["k3_exact"], p["rmsd_file"]) for p in lib_row["poses"] if p["src"] == "kite"]
    if "vina" in pool:
        if grid_rec is None or grid_rec.get("status") != "ok":
            return False
        for q in grid_rec["poses"]:
            if q["src"] == "vina":
                if "terms" not in q:
                    return False
                cand.append((float(sum(q["terms"].values())), q["rmsd"]))
    i = min(range(len(cand)), key=lambda j: (cand[j][0], j))
    return bool(cand[i][1] <= SUCCESS_A)


def choose(results, menu=MENU):
    """Seçim kuralı (SELECTION_RULE). results[code] = birincil oran. Dönüş: seçilen kod (V0 ise motor B yok)."""
    order = {m["code"]: i for i, m in enumerate(menu)}
    inter = {m["code"]: m["n_interv"] for m in menu}
    avail = [c for c in results if results[c] is not None]
    return min(avail, key=lambda c: (-results[c], inter[c], order[c]))


# ---------------- dondurma, koşu, seçim ----------------
def freeze(out, lib):
    lib = Path(lib).resolve()
    ident = _identity()
    if ident["git_dirty"] is not False:
        raise RuntimeError("Menü yalnız temiz git ağacında dondurulur")
    study = KD.new_study(out, "menu")
    KD._write(study / "protocol_freeze.json", dict(
        kind="menu", lib=KD._rel(lib), lib_sha256=evalkit.sha256(lib / "library.jsonl"), configs=CONFIGS,
        menu=list(MENU), selection_rule=SELECTION_RULE, polish_evals=POLISH_EVALS, success_A=SUCCESS_A,
        fit=dict(seed=20261007, k=5, lams=[0.01, 0.1, 1.0, 10.0]), identity=ident))
    return study


def _verify(fz):
    now = _identity()
    for k in ("source_digest", "tool_sha256", "fit_tool_sha256", "versions"):
        if now[k] != fz["identity"][k]:
            raise RuntimeError(f"{k} dondurmadakiyle uyuşmuyor")
    if evalkit.sha256(KD._abs(fz["lib"]) / "library.jsonl") != fz["lib_sha256"]:
        raise RuntimeError("kütüphane dondurmadakiyle uyuşmuyor")


def run(study, workers=4):
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    _verify(fz)
    lib = load_library(KD._abs(fz["lib"]))
    by_case = {}
    for (i, s), r in lib.items():
        by_case.setdefault(i, []).append(r)
    (study / "eval").mkdir(exist_ok=True)
    for name, cfg in fz["configs"].items():
        path = study / "eval" / f"{name}.jsonl"
        done = {r["id"] for r in KD._read_jsonl(path)}
        jobs = [(evalkit.load_case(i), sorted(rows, key=lambda r: r["seed"]), cfg, fz["polish_evals"])
                for i, rows in sorted(by_case.items()) if i not in done]
        print(f"{name}: {len(done)} vaka tamam, {len(jobs)} kaldı", flush=True)
        n = 0
        for rows in _pool(eval_case, jobs, workers):
            _append(path, rows)
            n += 1
            if n % 20 == 0:
                print(f"  {name} [{n}/{len(jobs)}]", flush=True)
    return study


def summarize(study):
    """Bütün değişkenlerin birincil ve ikincil oranları (kat dışı ayar kite_fit ile)."""
    import kite_fit
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    lib = load_library(KD._abs(fz["lib"]))
    keys = sorted(lib)
    ev = {n: {(r["id"], int(r["seed"])): r for r in KD._read_jsonl(study / "eval" / f"{n}.jsonl")}
          for n in fz["configs"]}
    missing = {n: sum(k not in ev[n] for k in keys) for n in ev}
    res, sec, detail = {}, {}, {}
    for m in fz["menu"]:
        c = m["code"]
        if c == "V0":
            res[c] = float(np.mean([v0_top1(lib[k]) for k in keys]))
            sec[c] = float(np.mean([v0_top1(lib[k], ev["C_mmff_grid"].get(k), ("kite", "vina")) for k in keys]))
            continue
        recs = [ev[m["config"]].get(k, dict(status="missing")) for k in keys]
        if m["fit"] is None:
            res[c] = float(np.mean([top1(r) for r in recs]))
            sec[c] = float(np.mean([top1(r, pool=("kite", "vina")) for r in recs]))
        else:
            cv = kite_fit.cv(recs, kite_fit.feature_names(m["fit"], m["extra"]), seed=fz["fit"]["seed"],
                             k=fz["fit"]["k"], lams=tuple(fz["fit"]["lams"]))
            res[c] = cv["oof_top1"]
            sec[c] = float(np.mean([top1(r, cv["final_weights"], ("kite", "vina")) for r in recs]))
            detail[c] = cv
    return dict(n_case_seeds=len(keys), primary=res, secondary=sec, missing=missing, fits=detail)


def choose_once(study):
    study = Path(study).resolve()
    if (study / "choice.json").exists():
        raise RuntimeError("choice.json zaten var; seçim bir kez yapılır")
    fz = KD._read(study / "protocol_freeze.json")
    _verify(fz)
    summ = summarize(study)
    pick = choose(summ["primary"], fz["menu"])
    out = dict(summ, choice=pick, motor_b=None if pick == "V0" else pick)
    KD._write(study / "choice.json", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=4)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    f.add_argument("--lib", required=True)
    r = sub.add_parser("run")
    r.add_argument("--study", required=True)
    r.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("choose")
    c.add_argument("--study", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(build(a.out, a.workers))
    elif a.cmd == "freeze":
        print(freeze(a.out, a.lib))
    elif a.cmd == "run":
        run(a.study, a.workers)
    else:
        out = choose_once(a.study)
        print(json.dumps({k: v for k, v in out.items() if k != "fits"}, indent=1, ensure_ascii=False))
        for c, d in out["fits"].items():
            print(c, "kat dışı", round(d["oof_top1"], 4), "kendi uyumu", round(d["self_top1"], 4),
                  "ağırlıklar", {k: round(v, 3) for k, v in d["final_weights"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
