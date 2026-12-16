"""Geliştirme kümesi (dev, 186 vaka) çalışmaları: Plan 2 Görev 6 (cila bütçesi kalibrasyonu, K2 hız kapısı) ve
Görev 7 (K3 tek başına başarı kapısı).

Yalnız dev kimlikleri; test kümesi kilitli. Kurallar koşudan önce çalışma klasöründeki protocol_freeze.json dosyasına
yazılır ve koşu sırasında değişmez; yarıda kalan çalışma --resume ile aynı dondurmayla sürdürülür (kaynak, araç ve
sürümler dondurmayla aynı olmalı). RMSD yalnız k3-analyze içinde hesaplanır.

  calibrate --out artifacts [--workers 4] | --resume artifacts/<UTC>_calib
  k2 --out artifacts --calib artifacts/<UTC>_calib [--workers 4] | --resume artifacts/<UTC>_k2
  k3-freeze --out artifacts --k2 artifacts/<UTC>_k2      -> artifacts/<UTC>_k3/protocol_freeze.json (kapı koşudan önce)
  k3-run --study artifacts/<UTC>_k3 [--parallel-cases 4]  (K3'te süre ölçülmez; vaka-tohum işleri paralel, sürdürülebilir)
  k3-analyze --study artifacts/<UTC>_k3                  -> analysis.json ve özet (RMSD yalnız burada; bir kez)
  k3-selftest --out artifacts                            -> 2 vakalık gerçek disk öz-sınaması (kapı değil)
Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_dev.py <alt komut> ...
"""
import argparse
import json
import os
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from kitedock import SOURCE_DIGEST, __version__, evalkit  # noqa: E402

SEED = 20260926
N_RUNS = 20
CALIB_STEP = 6                       # kalibrasyon alt kümesi dev[::6] (31 vaka)
CALIB_BUDGETS = (1000, 2000, 5000, 20000)
CALIB_MAX_HIT = 0.20                 # bütçeye takılan cila oranı (tüm adaylar havuzlanmış) <= %20 olan en küçük bütçe
K2_RUNS = (20, 10, 5)
VINA_MEDIAN = 5.15                   # R05 havuzu, vaka başına 3 tohum ortancası, vakalar üzerinde ortanca (s)
K2_THRESHOLD = 15.45                 # 3 x Vina
WORKERS = 4
POOL_ARCHIVE = ROOT / "baselines/r05_dev_pool/r05_pool.tar.gz"
R05_ANALYSIS = ROOT / "baselines/r05_dev_pool/analysis.json"
K3_SEEDS = (20260926, 20260927, 20260928)
K3_SUCCESS_A = 2.0
K3_ERROR_FRAC_MAX = 0.05
ANCHOR_TOL = 1e-6
BOOT_N, BOOT_SEED = 10000, 20261004


# ---------------- kurallar (saf işlevler; test edilir) ----------------
def vina_baseline(archive=POOL_ARCHIVE):
    """R05 havuzu run.json wall_seconds: vaka başına tohum ortancası ve vakalar üzerinde ortanca."""
    per = defaultdict(list)
    with tarfile.open(archive, "r:gz") as t:
        for m in t:
            if m.name.startswith("pool/") and m.name.endswith("/run.json"):
                r = json.load(t.extractfile(m))
                if r.get("status") != "completed":
                    raise ValueError(f"havuz koşusu tamamlanmamış: {m.name}")
                per[r["case"]].append(float(r["wall_seconds"]))
    case_med = {k: float(np.median(v)) for k, v in sorted(per.items())}
    return dict(per_case=case_med, n_seeds={k: len(v) for k, v in per.items()},
                median=float(np.median(list(case_med.values()))))


def choose_budget(rates):
    """rates: {bütçe: bütçeye takılma oranı}. En küçük uygun bütçe; hiçbiri değilse (20000, True) ve kullanıcıya bildir."""
    for b in sorted(CALIB_BUDGETS):
        if rates[b] <= CALIB_MAX_HIT:
            return b, False
    return max(CALIB_BUDGETS), True


def k2_next(medians):
    """medians: {koşu sayısı: vaka ortancası (s)}. Sıra 20 -> 10 -> 5: ("measure", r), ("pass", r) ya da ("fail", None)."""
    for r in K2_RUNS:
        if r not in medians:
            return "measure", r
        if medians[r] <= K2_THRESHOLD:
            return "pass", r
    return "fail", None


def k2_record(res, loadavg=None):
    """K2 vaka kaydı: yalnız süre ve sayaçlar (RMSD yok)."""
    t = res["timing"]
    return dict(id=res["case"], runs=res["n_runs"], wall_s=round(float(t["wall_s"]), 4),
                setup_s=round(float(t.get("setup_s", 0.0)), 4), grid_from_cache=t.get("grid_from_cache"),
                n_poses=len(res["poses"]), errors=[e["code"] for e in res["errors"]], n_evals=res["n_evals"],
                n_polish_evals=res.get("n_polish_evals", 0), n_candidates=res["n_candidates"],
                n_hit_budget=res["n_hit_budget"], loadavg=loadavg)


# ---------------- dondurma ----------------
def _versions():
    import numba
    import rdkit
    import scipy
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, rdkit=rdkit.__version__,
                numba=numba.__version__, kitedock=__version__)


def _identity():
    sys.path.insert(0, str(ROOT / "tools"))
    from kite_dock import git_state
    head, dirty = git_state()
    return dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                versions=_versions(), git_head=head, git_dirty=dirty)


def _write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def new_study(out, name):
    art = (ROOT / out if not Path(out).is_absolute() else Path(out)).resolve()
    if art != (ROOT / "artifacts").resolve():
        raise ValueError("--out artifacts olmalı (çalışma klasörü artifacts/<UTC damga>_<ad>/)")
    study = art / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{name}"
    study.mkdir(parents=True, exist_ok=False)
    return study


def verify(fz):
    now = _identity()
    for k in ("source_digest", "tool_sha256", "versions"):
        if now[k] != fz["identity"][k]:
            raise RuntimeError(f"{k} dondurmadakiyle uyuşmuyor (dondurma); yeni çalışma gerekir")
    if evalkit.sha256(evalkit.IDS["dev"]) != fz["dev_ids_sha256"]:
        raise RuntimeError("dev_ids.txt dondurmadakiyle uyuşmuyor (dondurma)")


def _done(path):
    if not Path(path).exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l)}


def _append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")


# ---------------- kalibrasyon ----------------
def calibrate(out=None, resume=None, workers=WORKERS):
    from kitedock.dock import calibrate_case
    if resume:
        study = Path(resume).resolve()
        fz = _read(study / "protocol_freeze.json")
        verify(fz)
    else:
        study = new_study(out, "calib")
        ids = evalkit.load_ids("dev")[::CALIB_STEP]
        fz = dict(kind="calibration", created_utc=study.name[:16], ids=ids, seed=SEED, n_runs=N_RUNS,
                  budgets=list(CALIB_BUDGETS), max_hit_rate=CALIB_MAX_HIT, workers=workers,
                  dev_ids_sha256=evalkit.sha256(evalkit.IDS["dev"]), identity=_identity(),
                  rules=("dev[::6] (31 vaka), tohum 20260926, 20 koşu, GAConfig varsayılanları; her koşunun nişleri farklı "
                         "en iyi 10 adayı her bütçeyle ayrı cilalanır (aynı GA, aynı aday; ayrı dock koşularıyla aynı "
                         "sayım). Oran = tüm vakaların tüm adaylarında bütçeye takılan / aday. Seçim: oranı <= 0,20 olan "
                         "en küçük bütçe; hiçbiri değilse 20000 ve kullanıcıya bildirilir. RMSD yok."))
        _write(study / "protocol_freeze.json", fz)
    res_path = study / "results.jsonl"
    done = _done(res_path)
    for k, ident in enumerate(fz["ids"]):
        if ident in done:
            continue
        r = calibrate_case(evalkit.load_case(ident), fz["seed"], fz["n_runs"], fz["budgets"], workers=workers)
        r["id"] = ident
        _append(res_path, r)
        hits = ", ".join(f"{b}:{r['hits'].get(str(b), 0)}" for b in fz["budgets"])
        print(f"[{k + 1}/{len(fz['ids'])}] {ident}: aday {r['n_candidates']}, takılan {hits}, {r['wall_s']:.1f} s",
              flush=True)
    done = _done(res_path)
    n = sum(r["n_candidates"] for r in done.values())
    rates = {b: (sum(r["hits"].get(str(b), 0) for r in done.values()) / n if n else 1.0) for b in fz["budgets"]}
    chosen, fallback = choose_budget(rates)
    summary = dict(n_cases=len(done), n_candidates=n, hit_rate={str(b): rates[b] for b in fz["budgets"]},
                   chosen_polish_evals=chosen, fallback_20000=fallback,
                   n_error_cases=sum(bool(r["errors"]) for r in done.values()))
    _write(study / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    if fallback:
        print("UYARI: hiçbir bütçe %20 koşulunu sağlamadı; 20000 seçildi (kullanıcıya bildir)")
    return study, summary


# ---------------- K2 ----------------
def _warmup(fz, workers):
    """Zamanlanmayan ısıtma (kullanıcı kararı 04.10.2026): Numba önbelleği derlenir; ızgara geçici klasörde."""
    from kitedock.dock import dock
    from kitedock.ga_core import GAConfig
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as tmp:
        dock(evalkit.load_case(fz["ids"][0]), fz["seed"], workers, polish_evals=50, workers=workers,
             cfg=GAConfig(n_ops=2000), cache_dir=Path(tmp))
    return round(time.perf_counter() - t, 2)


def _tmp_root():
    p = evalkit.WORK / "k2_tmp"
    p.mkdir(parents=True, exist_ok=True)
    return p


def k2(out=None, calib=None, resume=None, workers=WORKERS):
    from kitedock.dock import dock
    if resume:
        study = Path(resume).resolve()
        fz = _read(study / "protocol_freeze.json")
        verify(fz)
    else:
        cal = Path(calib).resolve()
        summ = _read(cal / "summary.json")
        cfz = _read(cal / "protocol_freeze.json")
        if cfz["identity"]["source_digest"] != SOURCE_DIGEST:
            raise RuntimeError("Kalibrasyon başka bir kaynak özetiyle yapılmış (dondurma)")
        vb = vina_baseline()
        if abs(vb["median"] - VINA_MEDIAN) > 0.005 or len(vb["per_case"]) != 186:
            raise RuntimeError(f"Vina tabanı beklenenden farklı: {vb['median']}")
        study = new_study(out, "k2")
        fz = dict(kind="k2", created_utc=study.name[:16], ids=evalkit.load_ids("dev"), seed=SEED, runs_order=list(K2_RUNS),
                  polish_evals=int(summ["chosen_polish_evals"]), calibration=str(cal.relative_to(ROOT)),
                  calibration_summary_sha256=evalkit.sha256(cal / "summary.json"), workers=workers,
                  vina_median_s=vb["median"], threshold_s=K2_THRESHOLD, pool_archive_sha256=evalkit.sha256(POOL_ARCHIVE),
                  dev_ids_sha256=evalkit.sha256(evalkit.IDS["dev"]), identity=_identity(),
                  rules=("186 dev vakası sırayla, tohum 20260926, 4 işçi, cila bütçesi kalibrasyondan; vaka süresi = dock "
                         "duvar saati; ızgara her vakada boş geçici önbellekte sıfırdan kurulur ve süreye girer "
                         "(grid_from_cache False olmalı); Numba derlemesi zamanlanmayan ısıtma koşusuyla ölçüm dışı "
                         "(kullanıcı kararı 04.10.2026); makinede başka koşu yok (kullanıcı; loadavg kaydedilir). Geçme: "
                         "vaka ortancası <= 15,45 s (3 x Vina 5,15 s). Sıra 20 -> 10 -> 5 koşu; geçen en büyük değer K3'e "
                         "girer; 5 de kalırsa K2 KALDI, dur. RMSD yok."))
        _write(study / "protocol_freeze.json", fz)
    warm = _warmup(fz, workers)
    _append(study / "warmup.jsonl", dict(id="warmup", utc=datetime.now(timezone.utc).isoformat(), seconds=warm))
    print(f"ısıtma {warm} s (zamanlanmadı)", flush=True)
    medians = {}
    while True:
        action, runs = k2_next(medians)
        if action != "measure":
            break
        path = study / f"k2_runs{runs}.jsonl"
        done = _done(path)
        for k, ident in enumerate(fz["ids"]):
            if ident in done:
                continue
            load = os.getloadavg()[0]
            with tempfile.TemporaryDirectory(dir=_tmp_root()) as tmp:
                res = dock(evalkit.load_case(ident), fz["seed"], runs, polish_evals=fz["polish_evals"],
                           workers=workers, cache_dir=Path(tmp))
            rec = k2_record(res, loadavg=round(load, 2))
            if rec["grid_from_cache"]:
                raise RuntimeError(f"{ident}: ızgara önbellekten okundu; K2 kuralı soğuk ızgara ister")
            _append(path, rec)
            print(f"[{runs} koşu {k + 1}/{len(fz['ids'])}] {ident}: {rec['wall_s']:.2f} s", flush=True)
        done = _done(path)
        medians[runs] = float(np.median([r["wall_s"] for r in done.values()]))
        print(f"{runs} koşu: vaka ortancası {medians[runs]:.2f} s (eşik {K2_THRESHOLD})", flush=True)
    summary = dict(medians={str(r): m for r, m in medians.items()}, decision=action, k3_runs=runs,
                   polish_evals=fz["polish_evals"], threshold_s=K2_THRESHOLD,
                   n_error_cases={str(r): sum(bool(x["errors"]) for x in _done(study / f"k2_runs{r}.jsonl").values())
                                  for r in medians})
    _write(study / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    if action == "fail":
        print("K2 KALDI: 5 koşu da eşiği aşıyor. Dur ve tartış.")
    return study, summary


# ---------------- K3 (Görev 7) ----------------
K3_TIMEOUT_S = 900                   # kullanıcı kararı 04.10.2026 (R05 Vina havuzu sınırıyla aynı)
RENAME_TRIES = 6
TERMINAL = ("ok", "error", "crash", "timeout")


def k3_pass(K, V, n, n_seeds=3):
    """KITE_oran >= Vina_oran - 0,10; tamsayı biçimi 10*K >= 10*V - S*n (K, V tüm tohumların toplam başarısı,
    n vaka, S tohum sayısı; K3'te S = 3 ile 10*K >= 10*V - 3*n)."""
    return 10 * int(K) >= 10 * int(V) - int(n_seeds) * int(n)


def case_inputs(ident):
    c = evalkit.load_case(ident)
    files = dict(receptor=c["receptor"], query_sdf=c["query_sdf"], query_pdbqt=c["query_pdbqt"], reference=c["reference"],
                 result_json=Path(c["dir"]) / "result.json")
    return {k: evalkit.sha256(v) for k, v in files.items()}


K3_RULES = dict(
    gate=("top-1 = kesin skor sıralamasının ilk pozu (poses.pdbqt MODEL 1); başarı RMSD <= 2,0 Å; evalkit (reseptör "
          "çerçevesi, fit yok, graf/stereo eşlemeli, simetri dahil, ağır atomlar). Hata, çökme, zaman aşımı, boş çıktı, "
          "eksik iş ve RMSD'si hesaplanamayan (N/A) iş paydada başarısız. Vina: R05 havuzunun üç tohum dosyasının "
          "dosyadaki 1. modeli (arşivden doğrudan okunur). GEÇER: KITE_oran >= Vina_oran - 0,10; tamsayı biçim "
          "10*K >= 10*V - 3*n (K, V: üç tohum toplam top-1 başarı; n = 186)."),
    validity=("SONUÇSUZ: (a) hata oranı > 0,05 (hata = poz üretmeyen, çöken ya da zaman aşımına uğrayan vaka-tohum işi; "
              "payda 558); (b) eksik kayıt ya da çıktı > 0 (yazma hatası io_error yeniden denenir, bitmeden eksik "
              "sayılır); çelişkili kayıt > 0; (c) araç doğrulanamaz: kaynak özeti, araç SHA256, sürümler, dev_ids, "
              "havuz arşivi, R05 analysis.json, K2 özeti ve kayıtları, 186 vakanın 5 girdi dosyası, dondurulmuş "
              "değerlerin kod sabitleriyle eşitliği ya da her run.json'daki kaynak özeti ve ayar dondurmayla aynı değil; "
              "tohum 20260926 işlerinin aday sayısı, bütçeye takılan cila sayısı ve poz sayısı K2 10 koşu kaydıyla "
              "birebir aynı değil (kullanıcı kararı 04.10.2026); (d) çapa uyuşmazlığı > 0: Vina tohum 20260926 "
              "dosyasının 1. model RMSD'si, R05 analysis.json S0 (tohum 20260926 havuzunun Vina top-1 pozu) ile 186 "
              "vakanın hepsinde 1e-6 içinde değil; Vina tarafında RMSD hesaplanamayan iş > 0."),
    descriptives=("kapı değil: top-5 oranı (kesin skor sırasındaki ilk 5 pozdan biri <= 2 Å; 5'ten az pozda bulunanlar) "
                  "ve Vina top-5 (her tohum dosyasının ilk 5 modeli; havuz num_modes 20 ve energy_range 5 ile üretildiği "
                  "için, Vina varsayılanında 5'ten az model çıkacak vakalarda Vina lehine olabilir; raporda belirtilir), "
                  "ikisinin tohum ortalaması ve farkı; tohum başına top-1 oranları; en iyi-9 oranı; eşleşik bootstrap "
                  "(vaka yeniden örnekleme, vaka başına tohum ortalaması farkı, %95 yüzdelik aralık, 10000 örnek, tohum "
                  "20261004) KITE - Vina top-1 ve top-5; Vina'nın kaçırdığı vaka-tohumlarda (tohum eşleşmesi nominal) ve "
                  "üç tohumda da kaçırdığı vakalarda KITE top-1 başarısı; süre dağılımı (paralel koşu, karşılaştırma "
                  "değil; geri kazanılan kayıtlar hariç); formal_charged ligand sayısı; ızgara ve kesin ilk seçim uyumu "
                  "(kümelenmiş en çok 9 poz içinde ızgara skoru en iyi pozun kesin sırada 1. olma oranı; kullanıcı "
                  "kararı 04.10.2026)."),
    run=("186 dev vakası x 3 tohum (20260926, 20260927, 20260928); koşu sayısı ve cila bütçesi K2 çalışmasının özetinden "
         "(10 koşu, cila 5000); GAConfig varsayılanları (5 x 100, 100000 operasyon, n_keep 10); her iş ayrı süreçte "
         "dock(workers=1), işler paralel; iş başına zaman sınırı 900 s (aşan iş E_TIMEOUT, süreci çöken iş E_CRASH; "
         "ikisi de paydada başarısız, yeniden denenmez; kullanıcı kararı 04.10.2026); çıktı yazma ya da yeniden "
         "adlandırma 6 denemede başarısızsa io_error, k3-run yeniden çağrılınca tekrar koşar; kristal koordinatlarını "
         "yalnız k3-analyze okur; test kümesi kullanılmaz; çıktılar runs/<vaka>/s<tohum>/ altında, üzerine yazılmaz; "
         "k3-analyze koşu bittikten sonra, kaynak ve araç değişmeden bir kez çalıştırılır."))


def k3_freeze_dict(k2_study=None, *, ids=None, seeds=K3_SEEDS, n_runs=None, polish_evals=None, cfg=None,
                   selftest=False):
    """Dondurma sözlüğü (yazmadan). Gerçek K3: ayar K2 özetinden (GEÇTİ), tüm dev, sabit tohumlar, varsayılan GA,
    temiz git ağacı."""
    from dataclasses import asdict
    from kitedock.ga_core import GAConfig
    ident = _identity()
    ids = list(ids) if ids is not None else evalkit.load_ids("dev")
    extra = {}
    if not selftest:
        if ids != evalkit.load_ids("dev") or tuple(seeds) != K3_SEEDS or cfg is not None:
            raise ValueError("Gerçek K3 tüm dev vakaları, sabit tohumlar ve varsayılan GA ayarıyla dondurulur")
        k2s = Path(k2_study).resolve()
        summ = _read(k2s / "summary.json")
        if summ["decision"] != "pass":
            raise RuntimeError("K2 geçmedi; K3 dondurulamaz")
        if _read(k2s / "protocol_freeze.json")["identity"]["source_digest"] != SOURCE_DIGEST:
            raise RuntimeError("K2 başka bir kaynak özetiyle ölçülmüş (dondurma)")
        if ident["git_dirty"] is not False or ident["git_head"] is None:
            raise RuntimeError("Gerçek K3 yalnız temiz git ağacında dondurulur (commit edilmemiş değişiklik var)")
        n_runs, polish_evals = int(summ["k3_runs"]), int(summ["polish_evals"])
        k2rec = k2s / f"k2_runs{n_runs}.jsonl"
        extra = dict(k2_study=_rel(k2s), k2_summary_sha256=evalkit.sha256(k2s / "summary.json"),
                     k2_records=_rel(k2rec), k2_records_sha256=evalkit.sha256(k2rec), k2_seed=SEED)
    cfg = asdict(cfg if cfg is not None else GAConfig())
    return dict(kind="k3", selftest=bool(selftest), created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                ids=ids, seeds=list(seeds), n_runs=int(n_runs), polish_evals=int(polish_evals), cfg=cfg,
                success_A=K3_SUCCESS_A, margin=0.10, error_frac_max=K3_ERROR_FRAC_MAX, anchor_tol=ANCHOR_TOL,
                timeout_s=K3_TIMEOUT_S, boot=dict(n=BOOT_N, seed=BOOT_SEED), rules=K3_RULES, identity=ident,
                dev_ids_sha256=evalkit.sha256(evalkit.IDS["dev"]), pool_archive_sha256=evalkit.sha256(POOL_ARCHIVE),
                r05_analysis_sha256=evalkit.sha256(R05_ANALYSIS), case_inputs={i: case_inputs(i) for i in ids},
                **extra)


def _rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def k3_freeze(study, k2_study=None, **kw):
    fz = k3_freeze_dict(k2_study, **kw)
    _write(Path(study) / "protocol_freeze.json", fz)
    return fz


def k3_verify(fz):
    """Dondurmayla kaynak, araç, sürüm, kimlik listeleri, arşivler, K2 kayıtları, vaka girdileri ve (gerçek K3'te)
    dondurulmuş değerlerin kod sabitleriyle eşitliği; değilse RuntimeError ('dondurma')."""
    from dataclasses import asdict
    from kitedock.ga_core import GAConfig
    verify(fz)
    for path, key in ((POOL_ARCHIVE, "pool_archive_sha256"), (R05_ANALYSIS, "r05_analysis_sha256")):
        if evalkit.sha256(path) != fz[key]:
            raise RuntimeError(f"{path.name} dondurmadakiyle uyuşmuyor (dondurma)")
    for i in fz["ids"]:
        if case_inputs(i) != fz["case_inputs"][i]:
            raise RuntimeError(f"{i} girdi dosyaları dondurmadan sonra değişti (dondurma)")
    if fz.get("selftest"):
        return
    want = dict(ids=evalkit.load_ids("dev"), seeds=list(K3_SEEDS), cfg=asdict(GAConfig()), success_A=K3_SUCCESS_A,
                margin=0.10, error_frac_max=K3_ERROR_FRAC_MAX, anchor_tol=ANCHOR_TOL, timeout_s=K3_TIMEOUT_S,
                boot=dict(n=BOOT_N, seed=BOOT_SEED), rules=K3_RULES, k2_seed=SEED)
    for k, v in want.items():
        if fz.get(k) != v:
            raise RuntimeError(f"dondurulmuş {k} kod sabitiyle uyuşmuyor (dondurma)")
    k2s = _abs(fz["k2_study"])
    summ = _read(k2s / "summary.json")
    if (evalkit.sha256(k2s / "summary.json") != fz["k2_summary_sha256"]
            or evalkit.sha256(_abs(fz["k2_records"])) != fz["k2_records_sha256"]
            or (int(summ["k3_runs"]), int(summ["polish_evals"])) != (fz["n_runs"], fz["polish_evals"])):
        raise RuntimeError("K2 özeti ya da kayıtları dondurmayla uyuşmuyor (dondurma)")


def _k3_record(ident, seed, res, wall):
    poses = res["poses"]
    grids = [np.inf if p.get("grid") is None else p["grid"] for p in poses]
    return dict(id=ident, seed=int(seed), status="ok" if poses else "error", n_poses=len(poses),
                errors=[e["code"] for e in res["errors"]], wall_s=round(float(wall), 3),
                formal_charged=res.get("formal_charged"), symmetry_fallback=res.get("symmetry_fallback"),
                n_candidates=res.get("n_candidates", 0), n_hit_budget=res.get("n_hit_budget", 0),
                grid_first_is_exact_first=(int(np.argmin(grids)) == 0) if poses else None)


def _job_dir(study):
    d = evalkit.WORK / "k3_jobs" / Path(study).name
    d.mkdir(parents=True, exist_ok=True)
    return d


def k3_job(study, ident, seed):
    """Ayrı süreçte koşan tek vaka-tohum işi; kaydı yerel iş klasörüne JSON olarak yazar."""
    import shutil
    import traceback
    from kitedock.dock import dock, write_outputs
    from kitedock.ga_core import GAConfig
    from kitedock.ligand import Ligand
    study = Path(study)
    seed = int(seed)
    fz = _read(study / "protocol_freeze.json")
    final = study / "runs" / ident / f"s{seed}"
    t = time.perf_counter()
    if (final / "run.json").exists():                          # başka bir koşucu ya da önceki deneme bitirmiş
        rec = dict(_k3_record(ident, seed, _read(final / "run.json"), 0.0), recovered=True)
    else:
        try:
            case = evalkit.load_case(ident)
            res = dock(case, seed, fz["n_runs"], polish_evals=fz["polish_evals"], workers=1,
                       cfg=GAConfig(**fz["cfg"]))
        except Exception:  # noqa: BLE001  (kayda geçer, paydada başarısız)
            res, rec = None, dict(id=ident, seed=seed, status="crash", n_poses=0, errors=["E_CRASH"],
                                  crash=traceback.format_exc()[-2000:], wall_s=round(time.perf_counter() - t, 3))
        if res is not None:
            rec = _k3_record(ident, seed, res, time.perf_counter() - t)
            tmp = final.parent / f".s{seed}.tmp{os.getpid()}"
            try:
                final.parent.mkdir(parents=True, exist_ok=True)
                if tmp.exists():
                    shutil.rmtree(tmp)
                lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
                write_outputs(res, lig, Path(case["query_pdbqt"]).read_text(encoding="utf-8"), tmp)
                for k in range(RENAME_TRIES):
                    try:
                        os.replace(tmp, final)
                        break
                    except OSError:
                        if k == RENAME_TRIES - 1:
                            raise
                        time.sleep(0.5 * 2 ** k)
            except OSError:
                rec = dict(id=ident, seed=seed, status="io_error", n_poses=0, errors=["E_IO"],
                           crash=traceback.format_exc()[-2000:], wall_s=rec["wall_s"])
    out = _job_dir(study) / f"{ident}_s{seed}.json"
    tmpj = out.with_suffix(f".{os.getpid()}.tmp")
    tmpj.write_text(json.dumps(rec, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmpj, out)
    return rec


def pick_records(rows):
    """(id, tohum) başına son geçerli kayıt. Sonlu durumlar (ok, error, crash, timeout) tamamdır; io_error tamam
    değildir. Aynı işin farklı sonlu sonuçları (durum ya da poz sayısı) çelişkidir."""
    final, conflicts = {}, []
    for r in rows:
        k = (r["id"], int(r["seed"]))
        if r["status"] not in TERMINAL:
            final.setdefault(k, r)
            continue
        old = final.get(k)
        if old is not None and old["status"] in TERMINAL and (old["status"], old.get("n_poses")) != (
                r["status"], r.get("n_poses")):
            conflicts.append(f"{k[0]} s{k[1]}")
        final[k] = r
    return final, sorted(set(conflicts))


def _lock(study):
    lock = Path(study) / ".k3_run.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(lock.read_text().strip())
            os.kill(pid, 0)
            raise RuntimeError(f"Başka bir k3-run çalışıyor (pid {pid}); ikinci koşucu başlatılmaz")
        except (ValueError, ProcessLookupError):
            lock.unlink()                                       # bayat kilit
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def k3_run(study, parallel_cases=4, timeout_s=None):
    """Vaka-tohum işleri ayrı Python süreçlerinde, en çok parallel_cases eşzamanlı; iş başına zaman sınırı."""
    import subprocess
    from kitedock.dock import THREAD_ENV
    study = Path(study).resolve()
    fz = _read(study / "protocol_freeze.json")
    k3_verify(fz)
    timeout_s = fz["timeout_s"] if timeout_s is None else timeout_s
    res_path = study / "results.jsonl"
    lock = _lock(study)
    try:
        final, _ = pick_records(_read_jsonl(res_path))
        done = {k for k, r in final.items() if r["status"] in TERMINAL}
        for i in fz["ids"]:                                     # kaydı düşmüş tamamlanmış işler
            for s in fz["seeds"]:
                rj = study / "runs" / i / f"s{s}" / "run.json"
                if (i, s) not in done and rj.exists():
                    _append(res_path, dict(_k3_record(i, s, _read(rj), 0.0), recovered=True))
                    done.add((i, s))
        todo = [(i, s) for i in fz["ids"] for s in fz["seeds"] if (i, s) not in done]
        print(f"K3: {len(done)} tamam, {len(todo)} iş kaldı", flush=True)
        env = dict(os.environ, **{k: "1" for k in THREAD_ENV})
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "tools"), env.get("PYTHONPATH", "")])
        jd = _job_dir(study)
        running, n = {}, 0
        while todo or running:
            while todo and len(running) < parallel_cases:
                i, s = todo.pop(0)
                out = jd / f"{i}_s{s}.json"
                if out.exists():
                    out.unlink()
                log = open(jd / f"{i}_s{s}.log", "w", encoding="utf-8")
                p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_k3-job", "--study", str(study),
                                      "--id", i, "--seed", str(s)], env=env, stdout=log, stderr=log)
                running[p] = (i, s, time.monotonic(), log)
            for p in list(running):
                i, s, t0, log = running[p]
                rc = p.poll()
                if rc is None and time.monotonic() - t0 <= timeout_s:
                    continue
                if rc is None:
                    p.kill()
                    p.wait()
                    rec = dict(id=i, seed=s, status="timeout", n_poses=0, errors=["E_TIMEOUT"],
                               wall_s=round(time.monotonic() - t0, 3))
                else:
                    out = jd / f"{i}_s{s}.json"
                    if rc == 0 and out.exists():
                        rec = _read(out)
                    else:
                        log.flush()
                        tail = (jd / f"{i}_s{s}.log").read_text(encoding="utf-8", errors="replace")[-2000:]
                        rec = dict(id=i, seed=s, status="crash", n_poses=0, errors=["E_CRASH"], crash=tail,
                                   exit_code=rc, wall_s=round(time.monotonic() - t0, 3))
                log.close()
                del running[p]
                _append(res_path, rec)
                n += 1
                print(f"[{n}] {i} s{s}: {rec['status']}, {rec['n_poses']} poz, {rec['wall_s']:.1f} s", flush=True)
            time.sleep(0.2)
    finally:
        lock.unlink(missing_ok=True)
    return study


def _read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l]


def _boot_ci(diff, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def k3_summarize(ids, seeds, kite, vina, records, success_A=K3_SUCCESS_A, boot_n=BOOT_N, boot_seed=BOOT_SEED):
    """kite[(id, seed)]: rank sırasıyla RMSD listesi (hata/eksik/N/A: boş ya da yok); vina[(id, seed)]: aynı biçim;
    records[(id, seed)]: çalışma kaydı. Hata ve eksik paydada başarısız. Dönüş: kapı ve betimleyiciler."""
    n, S = len(ids), len(seeds)
    ok = lambda xs, k: any(x <= success_A for x in xs[:k])
    k1 = np.zeros((n, S), bool)
    v1 = np.zeros((n, S), bool)
    k5 = np.zeros((n, S), bool)
    v5 = np.zeros((n, S), bool)
    k9 = np.zeros((n, S), bool)
    for a, i in enumerate(ids):
        for b, s in enumerate(seeds):
            kx, vx = kite.get((i, s)) or [], vina.get((i, s)) or []
            k1[a, b], k5[a, b], k9[a, b] = ok(kx, 1), ok(kx, 5), ok(kx, 9)
            v1[a, b], v5[a, b] = ok(vx, 1), ok(vx, 5)
    K, V = int(k1.sum()), int(v1.sum())
    d1 = k1.mean(axis=1) - v1.mean(axis=1)
    d5 = k5.mean(axis=1) - v5.mean(axis=1)
    recs = [records.get((i, s)) for i in ids for s in seeds]
    n_err = sum(r is None or r.get("status") != "ok" for r in recs)
    walls = np.array([r["wall_s"] for r in recs if r and r.get("status") == "ok" and not r.get("recovered")])
    gf = [r["grid_first_is_exact_first"] for r in recs if r and r.get("grid_first_is_exact_first") is not None]
    vmiss = ~v1
    return dict(
        n_cases=n, seeds=list(seeds), K=K, V=V, kite_top1=K / (n * S), vina_top1=V / (n * S),
        gate_pass=k3_pass(K, V, n, S), gate_form=f"10*K >= 10*V - {S}*n", lhs=10 * K, rhs=10 * V - S * n,
        n_error=n_err, error_frac=n_err / (n * S),
        per_seed={str(s): dict(kite_top1=float(k1[:, b].mean()), vina_top1=float(v1[:, b].mean()))
                  for b, s in enumerate(seeds)},
        top1_diff=float(d1.mean()), top1_diff_ci95=_boot_ci(d1, boot_n, boot_seed),
        kite_top5=float(k5.mean()), vina_top5=float(v5.mean()), top5_diff=float(d5.mean()),
        top5_diff_ci95=_boot_ci(d5, boot_n, boot_seed), kite_best9=float(k9.mean()),
        kite_on_vina_missed=dict(n=int(vmiss.sum()), kite_success=int((k1 & vmiss).sum())),
        cases_vina_all_missed=dict(n=int(vmiss.all(axis=1).sum()),
                                   kite_any_seed=int((k1.any(axis=1) & vmiss.all(axis=1)).sum())),
        wall_s=dict(median=float(np.median(walls)) if len(walls) else None,
                    q90=float(np.percentile(walls, 90)) if len(walls) else None),
        formal_charged_cases=len({r["id"] for r in recs if r and r.get("formal_charged")}),
        grid_exact_first_agree=(float(np.mean(gf)) if gf else None))


def _vina_texts(ids, seeds):
    """Havuz poz dosyaları doğrudan arşivden (SHA256'sı dondurulmuş); çıkarılmış önbelleğe güvenilmez."""
    want = {f"pool/{i}/s{s}/poses.pdbqt": (i, s) for i in ids for s in seeds}
    out = {}
    with tarfile.open(POOL_ARCHIVE, "r:gz") as t:
        for m in t:
            if m.name in want:
                out[want[m.name]] = t.extractfile(m).read().decode("utf-8")
    return out


def k3_analyze(study):
    from dataclasses import asdict
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analysis.json zaten var; K3 analizi bir kez yapılır")
    fz = _read(study / "protocol_freeze.json")
    reasons = []
    try:
        k3_verify(fz)
    except RuntimeError as e:
        reasons.append(f"araç doğrulanamaz: {e}")
    final, conflicts = pick_records(_read_jsonl(study / "results.jsonl"))
    if conflicts:
        reasons.append(f"çelişkili kayıt {len(conflicts)}: {conflicts[:5]}")
    vtexts = _vina_texts(fz["ids"], fz["seeds"])
    s0 = {r["case"]: r["S0"] for r in _read(R05_ANALYSIS)["rows"]}
    k2 = {}
    if not fz.get("selftest"):
        k2 = {r["id"]: r for r in _read_jsonl(_abs(fz["k2_records"]))}
    kite, vina, missing, anchor_bad, kite_na, vina_na, run_bad, k2_bad = {}, {}, [], [], [], [], [], []
    n_anchor = 0
    for i in fz["ids"]:
        ctx = evalkit.Context(evalkit.load_case(i))
        for s in fz["seeds"]:
            try:
                vina[(i, s)] = [p["rmsd_A"] for p in evalkit.poses_rmsd(vtexts[(i, s)], ctx)]
                if s == K3_SEEDS[0]:
                    n_anchor += 1
                    if abs(vina[(i, s)][0] - s0[i]) > fz["anchor_tol"]:
                        anchor_bad.append(i)
            except (KeyError, ValueError) as e:
                vina_na.append(f"{i} s{s}: {e}")
            rec = final.get((i, s))
            out_dir = study / "runs" / i / f"s{s}"
            if rec is None or rec["status"] not in TERMINAL or (rec["status"] in ("ok", "error")
                                                                 and not (out_dir / "run.json").exists()):
                missing.append(f"{i} s{s}")
                continue
            if rec["status"] in ("ok", "error"):
                rj = _read(out_dir / "run.json")
                if (rj.get("source_digest") != fz["identity"]["source_digest"] or rj.get("seed") != s
                        or rj.get("n_runs") != fz["n_runs"] or rj.get("polish_evals") != fz["polish_evals"]
                        or rj.get("cfg") != fz["cfg"]):
                    run_bad.append(f"{i} s{s}")
                if k2 and s == fz["k2_seed"]:
                    kr = k2.get(i)
                    if kr is None or (kr["n_candidates"], kr["n_hit_budget"], kr["n_poses"]) != (
                            rj.get("n_candidates"), rj.get("n_hit_budget"), len(rj.get("poses", []))):
                        k2_bad.append(i)
            if rec["status"] == "ok":
                try:
                    kite[(i, s)] = [p["rmsd_A"] for p in evalkit.poses_rmsd(
                        (out_dir / "poses.pdbqt").read_text(encoding="utf-8"), ctx)]
                except (OSError, ValueError) as e:
                    kite_na.append(f"{i} s{s}: {e}")             # paydada başarısız
    summ = k3_summarize(fz["ids"], fz["seeds"], kite, vina, final, fz["success_A"], fz["boot"]["n"], fz["boot"]["seed"])
    if missing:
        reasons.append(f"eksik vaka-tohum {len(missing)}: {missing[:5]}")
    if summ["error_frac"] > fz["error_frac_max"]:
        reasons.append(f"hata oranı {summ['error_frac']:.4f} > {fz['error_frac_max']}")
    if run_bad:
        reasons.append(f"araç doğrulanamaz: run.json kaynak özeti ya da ayarı dondurmayla farklı {len(run_bad)}")
    if k2_bad:
        reasons.append(f"araç doğrulanamaz: K2 10 koşu kaydıyla uyuşmayan tohum 20260926 işi {len(k2_bad)}: {k2_bad[:5]}")
    if anchor_bad or n_anchor != len(fz["ids"]):
        reasons.append(f"çapa uyuşmazlığı {len(anchor_bad)} (sınanan {n_anchor}/{len(fz['ids'])})")
    if vina_na:
        reasons.append(f"Vina RMSD hesaplanamadı {len(vina_na)}: {vina_na[:3]}")
    verdict = "SONUÇSUZ" if reasons else ("GEÇTİ" if summ["gate_pass"] else "KALDI")
    out = dict(verdict=verdict, invalid_reasons=reasons, selftest=fz.get("selftest", False), n_missing=len(missing),
               n_anchor_checked=n_anchor, anchor_mismatch=anchor_bad, kite_rmsd_na=kite_na, k2_mismatch=k2_bad,
               run_json_mismatch=run_bad, conflicts=conflicts,
               crashes=[f"{r['id']} s{r['seed']} {r['status']}" for r in final.values()
                        if r["status"] in ("crash", "timeout")], **summ)
    _write(study / "analysis.json", out)
    return out


def k3_selftest(out):
    """Gerçek diskte (artifacts) 2 dev vakası x 1 tohum küçük ayarla uçtan uca sınama; kapı değil."""
    from kitedock.ga_core import GAConfig
    study = new_study(out, "k3selftest")
    k3_freeze(study, ids=evalkit.load_ids("dev")[:2], seeds=(SEED,), n_runs=2, polish_evals=200,
              cfg=GAConfig(pop=20, n_ops=2000), selftest=True)
    k3_run(study, parallel_cases=2)
    return study, k3_analyze(study)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--out")
    c.add_argument("--resume")
    c.add_argument("--workers", type=int, default=WORKERS)
    k = sub.add_parser("k2")
    k.add_argument("--out")
    k.add_argument("--calib")
    k.add_argument("--resume")
    k.add_argument("--workers", type=int, default=WORKERS)
    f = sub.add_parser("k3-freeze")
    f.add_argument("--out", required=True)
    f.add_argument("--k2", required=True)
    r = sub.add_parser("k3-run")
    r.add_argument("--study", required=True)
    r.add_argument("--parallel-cases", type=int, default=4)
    z = sub.add_parser("k3-analyze")
    z.add_argument("--study", required=True)
    t = sub.add_parser("k3-selftest")
    t.add_argument("--out", required=True)
    j = sub.add_parser("_k3-job")
    j.add_argument("--study", required=True)
    j.add_argument("--id", required=True)
    j.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "_k3-job":
        k3_job(a.study, a.id, a.seed)
        return 0
    if a.cmd == "k3-freeze":
        fz = k3_freeze_dict(a.k2)                               # korumalar klasör açılmadan önce
        study = new_study(a.out, "k3")
        _write(study / "protocol_freeze.json", fz)
        print(f"{study}: {len(fz['ids'])} vaka x {len(fz['seeds'])} tohum, {fz['n_runs']} koşu, cila {fz['polish_evals']}")
        return 0
    if a.cmd == "k3-run":
        k3_run(a.study, a.parallel_cases)
        return 0
    if a.cmd in ("k3-analyze", "k3-selftest"):
        if a.cmd == "k3-analyze":
            out = k3_analyze(a.study)
        else:
            study, out = k3_selftest(a.out)
            print(f"öz-sınama: {study}")
        hide = ("crashes", "kite_rmsd_na", "k2_mismatch", "run_json_mismatch", "conflicts")
        print(json.dumps({k: v for k, v in out.items() if k not in hide}, indent=1, ensure_ascii=False))
        print(f"K3: {out['verdict']}" + (f" ({'; '.join(out['invalid_reasons'])})" if out["invalid_reasons"] else ""))
        return 0
    if a.cmd == "calibrate":
        if bool(a.out) == bool(a.resume):
            raise ValueError("--out ya da --resume (yalnız biri)")
        calibrate(a.out, a.resume, a.workers)
    else:
        if a.resume:
            k2(resume=a.resume, workers=a.workers)
        elif a.out and a.calib:
            k2(a.out, a.calib, workers=a.workers)
        else:
            raise ValueError("--out ve --calib, ya da --resume")
    return 0


if __name__ == "__main__":
    sys.exit(main())
