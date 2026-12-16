"""KITE Plan 1, Görev 8: K0 (skor kristal pozu tanıyor mu) ve K1 (ızgara eşdeğerliği) ölçüm aracı.

Alt komutlar:
  freeze  --out artifacts [--nm-max-evals 20000]   -> artifacts/<UTC>_k0/protocol_freeze.json (kapılar koşudan önce donar)
  run     --study <klasör> [--ids ...] [--workers N]  (devam ettirilebilir; vaka başına cases/<id>.json)
  analyze --study <klasör>                          -> analysis.json ve ekrana özet
Yalnız dev kimlikleri (data/posebusters_v1/dev_ids.txt) kabul edilir; test kümesi okunmaz.
Adaylar: R05 dev havuzunun üç tohumundaki Vina pozları ve etiketli kristal aday (kristal kimlikli tek istisna, AGENTS).
"""
import argparse
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from kitedock import __version__, evalkit, local  # noqa: E402
from kitedock import params as P  # noqa: E402

SEEDS = (20260926, 20260927, 20260928)
POOL_ARCHIVE = ROOT / "baselines/r05_dev_pool/r05_pool.tar.gz"
POOL_FREEZE = ROOT / "baselines/r05_dev_pool/protocol_freeze.json"
PB2_FREEZE = ROOT / "baselines/pb2_compare/protocol_freeze.json"
R05_ANALYSIS = ROOT / "baselines/r05_dev_pool/analysis.json"
VINA = Path.home() / "lipdock_wsl/bin/vina"
SUCCESS_A = 2.0
FIT_WARN_A = 0.05
VINA_TIMEOUT_S = 300
# Kullanıcı kararı (04.10.2026): 2000 değerlendirmede MMFF torsiyon gevşemesi yarım kalıyordu (5SIS_JSM 57/61 aday
# bütçeye takıldı; 2000 ile 10000 arasında skor farkı 10 birime kadar); 20000'de 2 vakada 0/122 takılma.
# SOURCE_GAP: Korb 2009 NMS değerlendirme sınırını vermez.
NM_MAX_EVALS = 20000


def _now():
    return dt.datetime.now(dt.timezone.utc)


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, p)


def gate_spec():
    """Koşudan önce dondurulan kapı eşikleri, geçerlilik koşulları ve sayım kuralları (DESIGN bölüm 7; kullanıcı
    kararları 03.10.2026)."""
    return dict(
        gates=dict(
            K0=dict(kite_rate_min="vina_rate - 0.10", rescue_min=0.10, success_rmsd_A=SUCCESS_A, inclusive=True,
                    integer_form="10*kite_ok >= 10*vina_ok - n ve 10*rescued >= vina_missed (vina_missed > 0)"),
            K1=dict(median_spearman_min=0.99, p95_abs_err_max=1.0, inclusive=True)),
        validity=dict(
            error_frac_max=0.05, budget_hit_frac_max=0.20, scale_fail_frac_max=0.05, anchor_mismatch_max=0,
            complete_required=True, tool_verified_required=True, full_pool_required=True,
            meaning=("koşullardan biri sağlanmazsa K0 ve K1 kararı SONUÇSUZ; hiçbir ayar değiştirilmez, kullanıcıyla "
                     "konuşulur")),
        rules=dict(
            selection=("her kolda en düşük skorlu aday; eşitlikte aday listesindeki ilk aday. Aday sırası: havuz "
                       "tohum 20260926, 20260927, 20260928 ve dosyadaki poz sırası; kristal aday en sonda"),
            kite_arm=("her aday ızgaralı ChemPLP (M5, MMFF94 torsiyonlu; SOURCE_GAP) ile Nelder-Mead (yeniden başlatmalı, "
                      "aday başına en çok nm.max_evals değerlendirme) iyileştirilir; son pozun RMSD'si ve skoru kullanılır"),
            vina_arm=("simetrik yerel küçültme (kullanıcı kararı 04.10.2026): her aday (havuz pozları ve kristal) aynı "
                      "başlangıç pozundan vina --local_only --cpu 1 ile küçültülür; Vina skoru ekran çıktısında (1)+(2) "
                      "(INTER + INTRA, kcal/mol, normalize edilmemiş), Vina RMSD'si çıktı pozundan. Dosyadaki INTER + INTRA, "
                      "VINA RESULT ve dosya pozu RMSD'si yalnız betimleyici; tek bir havuz pozunda Vina hatası vakayı iki "
                      "kolda da hata yapar"),
            crystal_candidate=("etiketli kristal aday: sorgu konformeri tüm graf/stereo eşlemelerine uydurulur, en küçük "
                               "uydurma RMSD'li eşleme seçilir (eşitlikte ilk); iki kola aynı başlangıç pozu verilir"),
            scale_check=("havuz S0 tohumunun 1. pozu: --score_only (1)+(2) ile dosyadaki INTER + INTRA farkı <= 0,05 "
                         "(ayrıştırma ve ölçek denetimi); sağlanmazsa vaka ölçek başarısız. --local_only ile dosya farkı "
                         "betimleyicidir (ön denetimde 5/5 vakada +0,04 ile +0,24)"),
            pool_checks="her tohum dosyasında UNBOUND sabit ve VINA RESULT ile INTER + INTRA sıralaması tutarlı (betimleyici)",
            anchor=("havuz S0 tohumunun 1. pozunun dosya RMSD'si R05 analysis.json S0 değeriyle 1e-6 içinde aynı olmalı "
                    "(boru hattı denetimi)"),
            pool_per_seed=("her tohum dosyasındaki tüm pozlar; sınırlı havuz (pool_per_seed dolu) yalnız öz-sınamadır ve "
                           "geçerliliği bozar"),
            error_case=("KITE kolu hata verirse kite_ok yanlış, Vina kolu yine değerlendirilir (kristal yapılamazsa yalnız "
                        "havuz); bağlam/havuz hatası iki kolda da başarısız; eksik vaka iki kolda da başarısız; hepsi "
                        "paydada ve hata sayılır; hata kayıtları yeniden denenmez"),
            rescue="|kite_ok ve değil vina_ok| / |değil vina_ok|; payda 0 ise rescue 0",
            k0p=("K0-P: kristal aday iki koldan da çıkarılarak aynı ölçütler; raporlanır, kapı değildir (kullanıcı kararı). "
                 "Okuma kuralı: yalnız kristal seçimleriyle taşınan bir K0 geçişi kurtarma kanıtı sayılmaz"),
            limitations=("tuzak kümesi yanlılığı: havuz pozları Vina'nın kendi minimumlarıdır, ChemPLP'nin yanlış "
                         "minimumları değildir; K0 geçişi K3 için gerekli, yeterli değil. Kristal aday sorgu konformerinin "
                         "bağ geometrisini ve halka büzülmesini taşır (crystal start_rmsd raporlanır)"),
            k1_spearman=("status ok vakalarda ızgaralı son skor ile aynı pozdaki referans skor arasında Spearman; aday < 3 "
                         "veya skorlardan biri sabitse 0 sayılır; vakalar üzerinde ortanca"),
            k1_abs_err="status ok vakaların tüm adaylarında |ızgaralı - referans|; 95. yüzdelik (numpy doğrusal)",
            descriptives=("K0-P; kurtarmaların KITE seçiminin kaynağına ve havuzda <=2 Å poz olup olmamasına göre dökümü; "
                          "başlangıçtan sona 2 Å eşiği geçişleri (kaynağa göre); referans skorla seçimde KITE oranı; ızgara "
                          "ve referansın ilk seçim uyumu; eşleşik bootstrap %95 aralıkları (10000, tohum 20261003); "
                          "eşit en iyi skor sayıları; bütçeye takılan iyileştirme oranı; VINA RESULT ile havuz-yalnız seçim "
                          "(dosya pozu RMSD'si); Vina yerel küçültmesinin dosyaya göre skor farkı, RMSD kayması ve 2 Å "
                          "eşik geçişleri; KITE f_tors teriminin başlangıç ve son ortancası (kaynağa göre)"),
            rmsd="evalkit: reseptör çerçevesi, fit yok, graf/stereo eşlemeli, simetri dahil, ağır atomlar"))


def _source_hashes():
    out = {f"kitedock/{p.name}": evalkit.sha256(p) for p in sorted((ROOT / "src/kitedock").glob("*.py"))}
    out["tools/kite_k0.py"] = evalkit.sha256(Path(__file__).resolve())
    return out


def _versions():
    import numba
    import rdkit
    import scipy
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, rdkit=rdkit.__version__,
                numba=numba.__version__, kitedock=__version__)


def _case_inputs(ident):
    c = evalkit.load_case(ident)
    files = dict(receptor=c["receptor"], query_sdf=c["query_sdf"], query_pdbqt=c["query_pdbqt"], reference=c["reference"],
                 result_json=Path(c["dir"]) / "result.json")
    return {k: evalkit.sha256(v) for k, v in files.items()}


def freeze(out_parent, ids=None, nm_max_evals=NM_MAX_EVALS, name="k0", pool_per_seed=None):
    dev = evalkit.load_ids("dev")
    ids = list(ids) if ids is not None else dev
    if not set(ids) <= set(dev):
        raise ValueError("Yalnız dev kimlikleri kullanılabilir (test kümesi kilitli)")
    vina_sha = _read(PB2_FREEZE)["binaries"]["vina"]["sha256"]
    if _read(POOL_FREEZE)["vina"]["sha256"] != vina_sha:
        raise ValueError("R05 havuzunu üreten Vina ile PB2 Vina SHA256'sı farklı")
    study = Path(out_parent) / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_{name}"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(
        id="KITE-P1-K0K1", frozen_utc=_now().isoformat(), kite_version=__version__, ids=ids,
        ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        dev_ids_file_sha256=evalkit.sha256(evalkit.IDS["dev"]),
        pool_archive=str(POOL_ARCHIVE.relative_to(ROOT)), pool_archive_sha256=evalkit.sha256(POOL_ARCHIVE),
        pool_freeze_sha256=evalkit.sha256(POOL_FREEZE), r05_analysis_sha256=evalkit.sha256(R05_ANALYSIS),
        seeds=list(SEEDS), pool_per_seed=pool_per_seed, source_sha256=_source_hashes(), versions=_versions(),
        case_inputs={i: _case_inputs(i) for i in ids}, weights=dict(P.M5),
        grid=dict(spacing=P.GRID_SPACING, pad=P.GRID_PAD),
        nm=dict(max_evals=int(nm_max_evals), tol=local.NM_TOL, restarts=True,
                steps=dict(trans_A=local.STEP_TRANS, rotvec_rad=local.STEP_ROT, tors_rad=local.STEP_TORS),
                coefficients=dict(alpha=local.ALPHA, gamma=local.GAMMA, rho=local.RHO, sigma=local.SIGMA)),
        vina=dict(path=str(VINA), sha256=vina_sha), **gate_spec())
    _write(study / "protocol_freeze.json", fz)
    return study


def _verify(fz, ids):
    for key, expected in fz["source_sha256"].items():
        path = (ROOT / "src" / key) if key.startswith("kitedock/") else (ROOT / key)
        if not path.exists() or evalkit.sha256(path) != expected:
            raise RuntimeError(f"{key} dondurmadan sonra değişti; yeni bir dondurma gerekir")
    if _versions() != fz["versions"]:
        raise RuntimeError(f"Kütüphane sürümleri dondurmadakiyle uyuşmuyor (dondurma): {_versions()}")
    if not VINA.exists() or evalkit.sha256(VINA) != fz["vina"]["sha256"]:
        raise RuntimeError("Vina ikilisi dondurmadakiyle uyuşmuyor (dondurma)")
    for path, key in ((POOL_ARCHIVE, "pool_archive_sha256"), (POOL_FREEZE, "pool_freeze_sha256"),
                      (R05_ANALYSIS, "r05_analysis_sha256"), (evalkit.IDS["dev"], "dev_ids_file_sha256")):
        if evalkit.sha256(path) != fz[key]:
            raise RuntimeError(f"{path.name} dondurmadakiyle uyuşmuyor (dondurma)")
    for i in ids:
        if _case_inputs(i) != fz["case_inputs"][i]:
            raise RuntimeError(f"{i} girdi dosyaları dondurmadan sonra değişti (dondurma)")


# ---------------- Vina ----------------
def _remark(block, prefix):
    for l in block:
        if l.startswith(prefix):
            return float(l[len(prefix):].split()[0])
    raise ValueError(f"'{prefix}' satırı yok")


def vina_total(block):
    """Havuz pozunun INTER + INTRA değeri (kcal/mol)."""
    return _remark(block, "REMARK INTER + INTRA:")


def check_pool_models(blocks):
    unb = [_remark(b, "REMARK UNBOUND:") for b in blocks]
    vr = [_remark(b, "REMARK VINA RESULT:") for b in blocks]
    tot = [vina_total(b) for b in blocks]
    consistent = all((vr[i] - vr[j]) * (tot[i] - tot[j]) >= 0.0
                     for i in range(len(blocks)) for j in range(i + 1, len(blocks)))
    return dict(unbound_constant=bool(len(set(unb)) <= 1), order_consistent=bool(consistent))


def parse_vina_stdout(text):
    def grab(label):
        m = re.search(label + r"\s*:\s*(-?\d+(?:\.\d+)?)", text)
        if not m:
            raise ValueError(f"Vina çıktısında '{label}' yok")
        return float(m.group(1))
    inter = grab(r"\(1\) Final Intermolecular Energy")
    intra = grab(r"\(2\) Final Total Internal Energy")
    return dict(inter=inter, intra=intra, total=inter + intra, efe=grab("Estimated Free Energy of Binding"))


def _vina(case, ligand, mode, out=None):
    cmd = [str(VINA), "--receptor", str(case["receptor"]), "--ligand", str(ligand), "--cpu", "1",
           *evalkit.vina_box_args(case)] + (["--local_only", "--out", str(out)] if mode == "local_only" else ["--score_only"])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=VINA_TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f"vina --{mode} çıkış {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return parse_vina_stdout(p.stdout)


def _vina_local_pose(case, ctx, lines, work, stem):
    """Pozu (REMARK satırları atılmış) vina --local_only ile küçültür; (ekran değerleri, çıktı pozunun RMSD'si)."""
    vin, vout = work / f"{stem}_in.pdbqt", work / f"{stem}_out.pdbqt"
    vin.write_text("\n".join(l for l in lines if not l.startswith("REMARK")) + "\n", encoding="utf-8")
    vres = _vina(case, vin, "local_only", vout)
    return vres, float(evalkit.poses_rmsd(vout.read_text(encoding="utf-8"), ctx)[0]["rmsd_A"])


# ---------------- KITE ----------------
def best_crystal_fit(lig, ctx):
    """Sorgu konformerini tüm eşlemelere uydurur; en küçük uydurma RMSD'li eşleme (eşitlikte ilk)."""
    best = None
    for k, target in enumerate(ctx.targets):
        rotvec, trans, tors, rmsd = lig.fit(target)
        if best is None or rmsd < best[2]:
            best = ((rotvec, trans, tors), k, rmsd)
    return best


def _kite(lig, scorer, ctx, rotvec, trans, tors, nm):
    start_xyz = lig.build(rotvec, trans, tors)
    start = scorer.score(start_xyz)
    out = local.refine_pose(lig, scorer, rotvec, trans, tors, max_evals=nm["max_evals"], tol=nm["tol"],
                            restarts=nm.get("restarts", True))
    return dict(kite_start=start, kite_start_rmsd=ctx.rmsd(start_xyz[lig.heavy]), kite_final=out["score"],
                kite_start_tors=float(scorer.terms(start_xyz)["tors"]), kite_final_tors=float(scorer.terms(out["xyz"])["tors"]),
                n_evals=out["n_evals"], hit_budget=out["hit_budget"], restarts=out["restarts"],
                kite_rmsd=ctx.rmsd(out["xyz"][lig.heavy]), ref_final=scorer.ref.score(out["xyz"]))


_KITE_NONE = dict(kite_start=None, kite_start_rmsd=None, kite_final=None, kite_start_tors=None, kite_final_tors=None,
                  n_evals=None, hit_budget=None, restarts=None,
                  kite_rmsd=None, ref_final=None)


def process_case(study, fz, ident, pool_root, loader=None):
    from kitedock.fastscore import GridScorer
    from kitedock.ligand import Ligand
    from kitedock.receptor import Receptor
    loader = loader or evalkit.load_case
    t0 = time.perf_counter()
    rec = dict(id=ident, started_utc=_now().isoformat(), versions=_versions())
    errors = {}
    try:
        c = loader(ident)
        ctx = evalkit.Context(c)
        work = evalkit.WORK / "k0" / Path(study).name / ident
        work.mkdir(parents=True, exist_ok=True)
        # Vina havuz kolu (yalnız dosyalar)
        pool, checks, s0_first = [], {}, None
        for s in SEEDS:
            folder = Path(pool_root) / "pool" / ident / f"s{s}"
            run = _read(folder / "run.json")
            if run.get("status") != "completed":
                raise ValueError(f"havuz tohumu {s} durumu {run.get('status')}")
            text = (folder / "poses.pdbqt").read_text(encoding="utf-8")
            blocks = evalkit.pdbqt_models(text)
            checks[str(s)] = check_pool_models(blocks)
            if s == SEEDS[0]:
                s0_first = blocks[0]
            limit = fz.get("pool_per_seed")
            for block, vp in list(zip(blocks, evalkit.poses_rmsd(text, ctx)))[:limit]:
                atoms = evalkit.pdbqt_atoms(block)
                vres, vrmsd = _vina_local_pose(c, ctx, block, work, f"pool_s{s}_r{vp['rank']}")
                pool.append(dict(source="pool", seed=s, rank=vp["rank"], vina_score=vres["total"], vina_rmsd=vrmsd,
                                 vina_inter=vres["inter"], vina_intra=vres["intra"], vina_file_total=vina_total(block),
                                 vina_result=float(vp["score"]), vina_file_rmsd=float(vp["rmsd_A"]),
                                 _heavy=np.array([evalkit.xyz_of(atoms[i]) for i in ctx.heavy_pos])))
        rec["pool_checks"] = dict(per_seed=checks,
                                  unbound_constant_all=all(v["unbound_constant"] for v in checks.values()),
                                  order_consistent_all=all(v["order_consistent"] for v in checks.values()))
    except Exception as e:
        rec.update(status="error", error=repr(e)[:500], wall_seconds=round(time.perf_counter() - t0, 2))
        _write(Path(study) / "cases" / f"{ident}.json", rec)
        return ident, rec["status"], rec["wall_seconds"]

    # KITE kolu hazırlığı
    lig = scorer = None
    try:
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        scorer = GridScorer(Receptor.from_pdbqt(c["receptor"]), lig, c["box"], cache_dir=evalkit.CACHE / "grids")
    except Exception as e:
        errors["kite"] = repr(e)[:500]
    # Kristal aday (iki kola aynı başlangıç pozu)
    crystal, crystal_params = None, None
    try:
        if lig is None:
            raise RuntimeError("ligand modeli yok")
        crystal_params, k, fit_rmsd = best_crystal_fit(lig, ctx)
        xyz0 = lig.build(*crystal_params)
        crystal_lines = lig.to_pdbqt(xyz0, Path(c["query_pdbqt"]).read_text(encoding="utf-8")).splitlines()
        vres, vrmsd = _vina_local_pose(c, ctx, crystal_lines, work, "crystal")
        crystal = dict(source="crystal", seed=None, rank=None, fit_rmsd=float(fit_rmsd), vina_score=vres["total"],
                       vina_rmsd=vrmsd, vina_inter=vres["inter"], vina_intra=vres["intra"], vina_file_total=None,
                       vina_result=None, vina_file_rmsd=None)
        rec["crystal"] = dict(map_index=int(k), fit_rmsd=float(fit_rmsd), start_rmsd=ctx.rmsd(xyz0[lig.heavy]),
                              vina_inter=vres["inter"], vina_intra=vres["intra"], vina_efe=vres["efe"])
    except Exception as e:
        errors["vina_crystal"] = repr(e)[:500]
    # KITE iyileştirmeleri
    cands = []
    for p_ in pool:
        cd = {k: v for k, v in p_.items() if k != "_heavy"}
        if scorer is not None and "kite" not in errors:
            try:
                rotvec, trans, tors, fit_rmsd = lig.fit(p_["_heavy"])
                cd.update(fit_rmsd=float(fit_rmsd), **_kite(lig, scorer, ctx, rotvec, trans, tors, fz["nm"]))
            except Exception as e:
                errors["kite"] = repr(e)[:500]
        cands.append(cd)
    if crystal is not None:
        if scorer is not None and "kite" not in errors:
            try:
                crystal.update(_kite(lig, scorer, ctx, *crystal_params, fz["nm"]))
            except Exception as e:
                errors["kite"] = repr(e)[:500]
        cands.append(crystal)
    if "kite" in errors:  # KITE kolu bütünüyle geçersiz: kısmi KITE sonuçları kullanılmaz
        for cd in cands:
            cd.update(_KITE_NONE)
    # Ölçek denetimi
    try:
        s0_file = vina_total(s0_first)
        s0_path = work / "s0_top1.pdbqt"
        s0_path.write_text("\n".join(l for l in s0_first if not l.startswith("REMARK")) + "\n", encoding="utf-8")
        so = _vina(c, s0_path, "score_only")
        lo = next(x for x in pool if x["seed"] == SEEDS[0] and x["rank"] == 1)["vina_score"]
        rec["scale_check"] = dict(file_total=s0_file, score_only_total=so["total"], score_only_diff=so["total"] - s0_file,
                                  local_only_total=lo, local_only_diff=lo - s0_file,
                                  ok=bool(abs(so["total"] - s0_file) <= 0.05))
    except Exception as e:
        rec["scale_check"] = dict(ok=False, error=repr(e)[:300])
    rec.update(candidates=cands, n_pool=sum(x["source"] == "pool" for x in cands),
               fit_warn=int(sum((x.get("fit_rmsd") or 0.0) > FIT_WARN_A for x in cands if x["source"] == "pool")))
    rec["status"] = "kite_error" if "kite" in errors else ("vina_error" if "vina_crystal" in errors else "ok")
    if errors:
        rec["error"] = "; ".join(f"{k}: {v}" for k, v in errors.items())
    rec["wall_seconds"] = round(time.perf_counter() - t0, 2)
    try:
        json.dumps(rec, allow_nan=False)
    except ValueError as e:
        rec = dict(id=ident, status="error", error=f"sonlu olmayan değer: {e}", wall_seconds=rec["wall_seconds"])
    _write(Path(study) / "cases" / f"{ident}.json", rec)
    return ident, rec["status"], rec["wall_seconds"]


def _worker(args):
    study, ident, pool_root = args
    return process_case(study, _read(Path(study) / "protocol_freeze.json"), ident, pool_root)


def _acquire_lock(study):
    lock = Path(study) / "run.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip())
                os.kill(pid, 0)
                raise RuntimeError(f"Başka bir koşucu çalışıyor (pid {pid}); ikinci koşucu başlatılmaz")
            except (ValueError, ProcessLookupError):
                lock.unlink(missing_ok=True)  # bayat kilit
    raise RuntimeError("Kilit alınamadı")


def run(study, ids=None, workers=1, loader=None):
    study = Path(study)
    fz = _read(study / "protocol_freeze.json")
    todo = [i for i in (ids or fz["ids"]) if i in fz["ids"] and not (study / "cases" / f"{i}.json").exists()]
    _verify(fz, todo)
    pool_root = evalkit.extract_archive(POOL_ARCHIVE, evalkit.WORK / "k0" / study.name / "pool")
    lock = _acquire_lock(study)
    try:
        if workers > 1 and loader is None and todo:
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futs = [ex.submit(_worker, (str(study), i, str(pool_root))) for i in todo]
                for n, fut in enumerate(futs, 1):
                    ident, status, wall = fut.result()
                    print(f"{n}/{len(todo)} {ident} {status} {wall} s", flush=True)
        else:
            for n, ident in enumerate(todo, 1):
                ident, status, wall = process_case(study, fz, ident, pool_root, loader)
                print(f"{n}/{len(todo)} {ident} {status} {wall} s", flush=True)
    finally:
        lock.unlink(missing_ok=True)


# ---------------- analiz ----------------
def k0_pass(nk, nv, n, rescued, missed):
    return bool(n > 0 and missed > 0 and 10 * nk >= 10 * nv - n and 10 * rescued >= missed)


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return 0.0
    from scipy.stats import spearmanr
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else 0.0


def _pick(cands, key, crystal=True):
    idx = [i for i, x in enumerate(cands) if x.get(key) is not None and (crystal or x["source"] != "crystal")]
    if not idx:
        return None
    return min(idx, key=lambda i: cands[i][key])


def _ok(cands, i, rkey, thr):
    return bool(i is not None and cands[i][rkey] <= thr)


def _file_rmsd(x):
    """Havuz adayının dosya pozu RMSD'si (yerel küçültme öncesi); alanı olmayan sentetik kayıtlarda vina_rmsd."""
    v = x.get("vina_file_rmsd")
    return x["vina_rmsd"] if v is None else v


def _r05_s0():
    try:
        return {r["case"]: r["S0"] for r in _read(R05_ANALYSIS)["rows"]}
    except Exception:
        return {}


def _bootstrap(kite, vina, n_boot=10000, seed=20261003):
    kite, vina = np.asarray(kite, float), np.asarray(vina, float)
    if len(kite) == 0:
        return None
    idx = np.random.default_rng(seed).integers(0, len(kite), (n_boot, len(kite)))
    k, v = kite[idx], vina[idx]
    diff = (k - v).mean(axis=1)
    missed = (1.0 - v).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rescue = (k * (1.0 - v)).sum(axis=1) / missed
    return dict(rate_diff=[float(np.mean(kite - vina)), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                rescue_ci=[float(np.nanpercentile(rescue, 2.5)), float(np.nanpercentile(rescue, 97.5))])


def analyze(study):
    study = Path(study)
    fz = _read(study / "protocol_freeze.json")
    g0, g1, gv = fz["gates"]["K0"], fz["gates"]["K1"], fz["validity"]
    thr = g0["success_rmsd_A"]
    s0_ref = _r05_s0()
    rows, rho, errs = [], [], []
    n_ref_refine = n_budget = scale_fail = anchor_mismatch = 0
    local_shift, rmsd_shift, vina_cross = [], [], {"in": 0, "out": 0}
    tors_vals = {"pool": {"start": [], "final": []}, "crystal": {"start": [], "final": []}}
    trans = {"pool": {"in": 0, "out": 0}, "crystal": {"in": 0, "out": 0}}
    for ident in fz["ids"]:
        f = study / "cases" / f"{ident}.json"
        rec = _read(f) if f.exists() else dict(id=ident, status="missing")
        row = dict(id=ident, status=rec["status"], kite_ok=False, vina_ok=False, kite_ok_p=False, vina_ok_p=False)
        cands = rec.get("candidates") or []
        if cands:
            ki, vi = _pick(cands, "kite_final"), _pick(cands, "vina_score")
            kp, vp = _pick(cands, "kite_final", False), _pick(cands, "vina_score", False)
            row.update(kite_ok=_ok(cands, ki, "kite_rmsd", thr), vina_ok=_ok(cands, vi, "vina_rmsd", thr),
                       kite_ok_p=_ok(cands, kp, "kite_rmsd", thr), vina_ok_p=_ok(cands, vp, "vina_rmsd", thr),
                       kite_pick_source=cands[ki]["source"] if ki is not None else None,
                       pool_has_native=any(x["source"] == "pool" and _file_rmsd(x) <= thr for x in cands))
            if ki is not None:
                kmin = cands[ki]["kite_final"]
                row["kite_tie"] = sum(x.get("kite_final") == kmin for x in cands) > 1
                ri = _pick(cands, "ref_final")
                row["ref_pick_ok"] = _ok(cands, ri, "kite_rmsd", thr)
                row["grid_ref_top1_agree"] = bool(ri == ki)
                for x in cands:
                    if x.get("kite_start_rmsd") is None:
                        continue
                    a, b = x["kite_start_rmsd"] <= thr, x["kite_rmsd"] <= thr
                    if a != b:
                        trans[x["source"]]["in" if b else "out"] += 1
                    n_ref_refine += 1
                    n_budget += bool(x.get("hit_budget"))
            if vi is not None:
                vmin = cands[vi]["vina_score"]
                row["vina_tie"] = sum(x.get("vina_score") == vmin for x in cands) > 1
            cr = [i for i, x in enumerate(cands) if x["source"] == "crystal"]
            if cr and ki is not None and vi is not None:
                row["crystal_rank_kite"] = 1 + sum(x["kite_final"] < cands[cr[0]]["kite_final"] for x in cands
                                                   if x.get("kite_final") is not None)
                row["crystal_rank_vina"] = 1 + sum(x["vina_score"] < cands[cr[0]]["vina_score"] for x in cands
                                                   if x.get("vina_score") is not None)
            vr = [i for i, x in enumerate(cands) if x["source"] == "pool" and x.get("vina_result") is not None]
            if vr:
                j = min(vr, key=lambda i: cands[i]["vina_result"])
                row["vina_result_pool_ok"] = bool(_file_rmsd(cands[j]) <= thr)
            for x in cands:
                if x.get("kite_start_tors") is not None:
                    tors_vals[x["source"]]["start"].append(x["kite_start_tors"])
                    tors_vals[x["source"]]["final"].append(x["kite_final_tors"])
                if x["source"] == "pool" and x.get("vina_file_total") is not None and x.get("vina_score") is not None:
                    local_shift.append(x["vina_score"] - x["vina_file_total"])
                    rmsd_shift.append(x["vina_rmsd"] - x["vina_file_rmsd"])
                    if (x["vina_file_rmsd"] <= thr) != (x["vina_rmsd"] <= thr):
                        vina_cross["in" if x["vina_rmsd"] <= thr else "out"] += 1
            s0 = [x for x in cands if x.get("seed") == SEEDS[0] and x.get("rank") == 1]
            if s0 and ident in s0_ref and abs(s0[0]["vina_file_rmsd"] - s0_ref[ident]) > 1e-6:
                anchor_mismatch += 1
            if rec["status"] == "ok":
                r = _spearman([x["kite_final"] for x in cands], [x["ref_final"] for x in cands])
                row["spearman"] = r
                rho.append(r)
                errs.extend(abs(x["kite_final"] - x["ref_final"]) for x in cands)
        if rec["status"] in ("ok", "kite_error", "vina_error") and not (rec.get("scale_check") or {}).get("ok", False):
            scale_fail += 1
        if rec["status"] != "ok":
            row["error"] = rec.get("error", rec["status"])
        rows.append(row)

    def k0_block(kkey, vkey):
        nk, nv = sum(r[kkey] for r in rows), sum(r[vkey] for r in rows)
        missed = [r for r in rows if not r[vkey]]
        resc = sum(r[kkey] for r in missed)
        n = len(rows)
        return dict(n=n, kite_ok=nk, vina_ok=nv, kite_rate=nk / n if n else 0.0, vina_rate=nv / n if n else 0.0,
                    n_vina_missed=len(missed), n_rescued=resc, rescue=resc / len(missed) if missed else 0.0,
                    pass_=k0_pass(nk, nv, n, resc, len(missed)))
    k0, k0p = k0_block("kite_ok", "vina_ok"), k0_block("kite_ok_p", "vina_ok_p")
    k0["pass"], k0p["pass"] = k0.pop("pass_"), k0p.pop("pass_")
    k1 = dict(n_cases=len(rho), n_candidates=len(errs), median_spearman=float(np.median(rho)) if rho else None,
              p95_abs_err=float(np.percentile(errs, 95)) if errs else None)
    k1["pass"] = bool(rho and k1["median_spearman"] >= g1["median_spearman_min"] and k1["p95_abs_err"] <= g1["p95_abs_err_max"])
    n = len(rows)
    n_err = sum(r["status"] not in ("ok", "missing") for r in rows)
    n_miss = sum(r["status"] == "missing" for r in rows)
    tool_ok = fz.get("source_sha256", {}).get("tools/kite_k0.py") == evalkit.sha256(Path(__file__).resolve())
    budget_frac = n_budget / n_ref_refine if n_ref_refine else 0.0
    reasons = []
    if n_miss:
        reasons.append(f"eksik vaka {n_miss}")
    if (n_err + n_miss) * 1.0 > gv["error_frac_max"] * n:
        reasons.append(f"hata oranı {(n_err + n_miss)}/{n}")
    if budget_frac > gv["budget_hit_frac_max"]:
        reasons.append(f"bütçeye takılan iyileştirme oranı {budget_frac:.3f}")
    if scale_fail * 1.0 > gv["scale_fail_frac_max"] * n:
        reasons.append(f"ölçek denetimi başarısız {scale_fail}/{n}")
    if anchor_mismatch > gv["anchor_mismatch_max"]:
        reasons.append(f"R05 S0 çapa uyuşmazlığı {anchor_mismatch}")
    if not tool_ok:
        reasons.append("araç dondurmadan sonra değişti veya doğrulanamadı")
    if fz.get("pool_per_seed") is not None:
        reasons.append(f"havuz sınırlı (pool_per_seed {fz['pool_per_seed']}; yalnız öz-sınama)")
    validity = dict(ok=not reasons, reasons=reasons, complete=n_miss == 0, error_frac=(n_err + n_miss) / n if n else 0.0,
                    budget_hit_frac=budget_frac, scale_fail=scale_fail, anchor_mismatch=anchor_mismatch,
                    tool_verified=bool(tool_ok))
    resc_rows = [r for r in rows if r["kite_ok"] and not r["vina_ok"]]
    desc = dict(
        rescue_by_kite_pick_source={"pool": sum(r.get("kite_pick_source") == "pool" for r in resc_rows),
                                    "crystal": sum(r.get("kite_pick_source") == "crystal" for r in resc_rows)},
        rescue_by_pool_native={"pool_has_native": sum(bool(r.get("pool_has_native")) for r in resc_rows),
                               "pool_lacks_native": sum(not r.get("pool_has_native") for r in resc_rows)},
        threshold_crossings=trans,
        kite_ref_selection_rate=sum(bool(r.get("ref_pick_ok")) for r in rows) / n if n else 0.0,
        grid_ref_top1_agreement=(sum(bool(r.get("grid_ref_top1_agree")) for r in rows if "grid_ref_top1_agree" in r)
                                 / max(1, sum("grid_ref_top1_agree" in r for r in rows))),
        ties_top_pick={"kite": sum(bool(r.get("kite_tie")) for r in rows), "vina": sum(bool(r.get("vina_tie")) for r in rows)},
        vina_result_pool_rate=sum(bool(r.get("vina_result_pool_ok")) for r in rows) / n if n else 0.0,
        crystal_top1={"kite": sum(r.get("crystal_rank_kite") == 1 for r in rows),
                      "vina": sum(r.get("crystal_rank_vina") == 1 for r in rows)},
        vina_local_vs_file=dict(
            n=len(local_shift),
            score_diff_median=float(np.median(local_shift)) if local_shift else None,
            score_diff_p95=float(np.percentile(local_shift, 95)) if local_shift else None,
            rmsd_shift_abs_p95=float(np.percentile(np.abs(rmsd_shift), 95)) if rmsd_shift else None,
            threshold_crossings=vina_cross),
        kite_tors_median={src: {k: (float(np.median(v)) if v else None) for k, v in d.items()}
                          for src, d in tors_vals.items()},
        bootstrap=_bootstrap([r["kite_ok"] for r in rows], [r["vina_ok"] for r in rows]))
    verdict = lambda ok: "INCONCLUSIVE" if not validity["ok"] else ("PASS" if ok else "FAIL")
    res = dict(study=study.name, n_cases=n, n_error=n_err, n_missing=n_miss, complete=n_miss == 0,
               K0=k0, K0P=k0p, K1=k1, validity=validity, verdict_K0=verdict(k0["pass"]), verdict_K1=verdict(k1["pass"]),
               descriptive=desc, rows=rows)
    _write(study / "analysis.json", res)
    print(f"K0: KITE {k0['kite_ok']}/{n}, Vina {k0['vina_ok']}/{n}, kurtarma {k0['n_rescued']}/{k0['n_vina_missed']} "
          f"-> {res['verdict_K0']} (ölçüt {'sağlandı' if k0['pass'] else 'sağlanmadı'})")
    print(f"K0-P (kristalsiz, rapor): KITE {k0p['kite_ok']}/{n}, Vina {k0p['vina_ok']}/{n}, kurtarma "
          f"{k0p['n_rescued']}/{k0p['n_vina_missed']}")
    print(f"K1: ortanca Spearman {k1['median_spearman']}, p95 |fark| {k1['p95_abs_err']} -> {res['verdict_K1']}")
    print(f"geçerlilik: {'tamam' if validity['ok'] else '; '.join(reasons)}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("freeze")
    a.add_argument("--out", default=str(ROOT / "artifacts"))
    a.add_argument("--nm-max-evals", type=int, default=NM_MAX_EVALS)
    b = sub.add_parser("run")
    b.add_argument("--study", required=True)
    b.add_argument("--ids", nargs="*")
    b.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("analyze")
    c.add_argument("--study", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        print(freeze(args.out, nm_max_evals=args.nm_max_evals))
    elif args.cmd == "run":
        run(args.study, ids=args.ids, workers=args.workers)
    else:
        analyze(args.study)


if __name__ == "__main__":
    main()
