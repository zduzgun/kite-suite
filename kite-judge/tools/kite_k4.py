"""K4: Vina'yı tamamlama ve tek uzlaşı kuralı (Plan 3 Görev 1; kurallar kullanıcı onayı 05.10.2026).

K3 çalışmasının KITE pozları ve R05 havuzunun Vina pozları yeniden kullanılır (yeni GA koşusu yok). Her vaka-tohumda
her motorun ilk 3 pozu havuzlanır (V1 V2 V3 K1 K2 K3), minimizasyonsuz iki skorla puanlanır (Vina --score_only
(1)+(2) INTER + INTRA, ADR-K0-1, 0,001'e yuvarlanmış; kesin ChemPLP M5, Vina pozunda polar H'ler dosyadan) ve sıra
toplamı en küçük poz seçilir. Kurallar protocol_freeze.json
dosyasına koşudan önce yazılır, sonuca göre değişmez. RMSD yalnız analizde hesaplanır.

  freeze  --out artifacts --k3 artifacts/<UTC>_k3 --diag artifacts/<UTC>_diag
  run     --study artifacts/<UTC>_k4 [--workers 4]     (sürdürülebilir)
  analyze --study artifacts/<UTC>_k4                   (bir kez)
  selftest --out artifacts --k3 artifacts/<UTC>_k3 [--diag artifacts/<UTC>_diag]   (2 vaka x 1 tohum, kapı değil)
Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_k4.py <alt komut> ...
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_dev as KD  # noqa: E402
from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402

SEEDS = (20260926, 20260927, 20260928)
N_TOP = 3
SUCCESS_A = 2.0
FIT_MAX_A = 0.05
H_BOND_TOL = 0.1          # Vina dosyasından alınan polar H ile bağlı ağır atom arası uzaklığın sorgu konformerinden sapması (Å)
VINA_ROUND = 3            # Vina skoru sıralamadan önce 0,001 kcal/mol'e yuvarlanır (kayan nokta gürültüsü eşitliği bozmasın)
SCALE_TOL = 0.05
SCALE_FAIL_MAX = 0.05
ERROR_FRAC_MAX = 0.05
ANCHOR_TOL = 1e-6
LOCK_NAME = ".k4_run.lock"
BOOT_N, BOOT_SEED = 10000, 20261005
VINA_SHA_EXPECTED = "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"   # R05 ve K0 dondurmaları

K4_RULES = dict(
    pairing="KITE tohumu s ile R05 Vina tohumu s (20260926, 20260927, 20260928); n = 186 vaka, 558 vaka-tohum.",
    catch=("M = Vina top-1 (R05 tohum dosyasının 1. modeli) RMSD > 2 Å olan ya da RMSD'si hesaplanamayan vaka-tohum "
           "sayısı; Y = bunlardan KITE top-1 (K3 poses.pdbqt 1. modeli) RMSD <= 2 Å olanlar. GEÇER1: 4*Y >= M."),
    consensus=("her motorun ilk 3 pozu (Vina dosya sırası; KITE kesin skor sırası; 3'ten azsa olanlar) havuzlanır, havuz "
               "sırası V1 V2 V3 K1 K2 K3. Her poz minimizasyonsuz iki skorla puanlanır. Vina skoru: vina --score_only "
               "--cpu 1, vaka kutusu (center/size) argümanlarıyla, ekrandaki (1)+(2) INTER + INTRA (ADR-K0-1), 0,001 "
               "kcal/mol'e yuvarlanmış; KITE pozu poses.pdbqt modelinden, Vina pozu dosya modelinden (REMARK satırları "
               "atılarak). ChemPLP skoru: kesin ReferenceScorer (M5, K3 ile aynı kaynak özeti); KITE pozu için K3 "
               "run.json kesin skoru (aynı pozun yuvarlanmamış koordinatları); Vina pozu için lig.fit ile ağır "
               "atomlarına uydurulan tam atomlu model (uydurma RMSD'si > 0,05 Å ise hata), polar H'ler Vina "
               "dosyasındaki konumlarından alınır (H ile bağlı ağır atom arası uzaklık sorgu konformerindekinden "
               "0,1 Å'dan fazla saparsa hata), apolar H'ler modelden. Her skorda artan sıra (eşitlikte havuz sırası); "
               "seçim sıra toplamı en küçük poz, eşitlikte Vina skoru sırası (motor değil) küçük olan, o da eşitse "
               "havuz sırası. Başarı: seçilen pozun RMSD'si <= 2 Å (evalkit, fitsiz, graf/stereo eşlemeli, simetri "
               "dahil)."),
    gain=("C = uzlaşı toplam başarı (558 vaka-tohum; hatalı vaka-tohum uzlaşıda başarısız), V = Vina toplam top-1 "
          "başarı. GEÇER2a: 20*(C - V) >= 3*n. GEÇER2b: vaka eşleşik bootstrap (vaka yeniden örnekleme, vaka başına "
          "tohum ortalaması farkı, 10000 örnek, tohum 20261005) %95 yüzdelik alt sınırı > 0."),
    verdict="K4 GEÇTİ: GEÇER1 ve GEÇER2a ve GEÇER2b.",
    validity=("SONUÇSUZ: vaka-tohum hata oranı > 0,05 (hata = havuzdaki bir pozun skorlanamaması ya da Vina veya KITE "
              "dosyasındaki herhangi bir modelin RMSD'sinin hesaplanamaması; paydada başarısız; hatalar yeniden "
              "denenmez); eksik > 0; yinelenen kayıt > 0; araç doğrulanamaz (kaynak özeti, araç SHA256, sürümler, K3 "
              "analysis.json, results.jsonl, protocol_freeze.json ve her vaka-tohumun poses.pdbqt ile run.json "
              "SHA256'ları, tanı kayıtları, havuz arşivi, Vina ikilisi, vaka girdileri); Vina çapası uyuşmazlığı > 0 "
              "(tohum 20260926 1. model dosya RMSD'si = R05 S0, 1e-6; 186 vakanın hepsinde sınanır); KITE çapası "
              "uyuşmazlığı > 0 (KITE top-1 RMSD'si = tanı kayıtlarındaki kite_rmsd[0], 1e-6; 558 vaka-tohumun hepsinde "
              "sınanır); K3 toplamları yeniden üretilemez (K = 276, V = 328, M = 230, Y = 50); ölçek denetimi "
              "başarısız > 0,05 (hatasız vaka-tohumların Vina havuz pozlarında --score_only INTER + INTRA ile "
              "dosyadaki INTER + INTRA farkı <= 0,05)."),
    descriptives=("kapı değil: uzlaşının seçtiği pozun kaynağı; 6'lı havuzun en iyisi (oracle) oranı; tohum başına oranlar; "
                  "Vina'ya göre kazanılan ve kaybedilen vaka-tohumlar; yalnız Vina skoruyla ve yalnız ChemPLP ile 6'lı "
                  "havuzdan seçim oranları; Vina'nın üç tohumda da kaçırdığı vakalarda uzlaşı başarısı; tanı sınıflarına "
                  "göre uzlaşı başarısı; ev sahibi avantajı (ChemPLP sırasında üç KITE pozunun üç Vina pozunun önünde, "
                  "Vina skoru sırasında üç Vina pozunun üç KITE pozunun önünde olduğu ve ikisinin birlikte olduğu "
                  "vaka-tohum sayıları)."),
    expectation=("önceden açıklandı (05.10.2026): K3 betimleyicilerine göre Y/M = 50/230 = 0,217; GEÇER1'in kalması "
                 "beklenir; tanım bu bilgiye bakılarak gevşetilmedi."))


# ---------------- saf kurallar ----------------
def _ranks(values):
    """Artan sıra (1'den), eşitlikte giriş sırası."""
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    r = [0] * len(values)
    for pos, i in enumerate(order, 1):
        r[i] = pos
    return r


def consensus_pick(vina_scores, plp_scores):
    """Havuz sırasındaki (V1.., K1..) skorlardan seçilen pozun indeksi."""
    rv, rc = _ranks(vina_scores), _ranks(plp_scores)
    return min(range(len(vina_scores)), key=lambda i: (rv[i] + rc[i], rv[i], i))


def home_advantage(srcs, vina_scores, plp_scores):
    """Betimleyici: (ChemPLP sırasında tüm KITE pozları tüm Vina pozlarının önünde, Vina skoru sırasında tüm Vina
    pozları tüm KITE pozlarının önünde); iki motordan da poz yoksa (False, False)."""
    rv, rc = _ranks(vina_scores), _ranks(plp_scores)
    v = [i for i, x in enumerate(srcs) if x == "vina"]
    k = [i for i, x in enumerate(srcs) if x == "kite"]
    if not v or not k:
        return False, False
    return max(rc[i] for i in k) < min(rc[i] for i in v), max(rv[i] for i in v) < min(rv[i] for i in k)


def k4_pass(M, Y, C, V, n, ci_low):
    p1 = 4 * int(Y) >= int(M)
    p2a = 20 * (int(C) - int(V)) >= 3 * int(n)
    p2b = ci_low > 0
    return dict(pass1=p1, pass2a=p2a, pass2b=bool(p2b), k4_pass=bool(p1 and p2a and p2b))


def k4_summarize(ids, seeds, rows, classes=None, boot_n=BOOT_N, boot_seed=BOOT_SEED):
    """rows[(id, seed)]: dict(status, vina_top1, kite_top1, cons, cons_src, oracle6, vina_only, plp_only) (RMSD'ler);
    hata ya da eksik: uzlaşı başarısız (paydada)."""
    n, S = len(ids), len(seeds)
    ok = lambda x: x is not None and x <= SUCCESS_A
    v1, k1, c1, o6, vo, po = (np.zeros((n, S), bool) for _ in range(6))
    src = {"vina": 0, "kite": 0}
    home = dict(n_ok=0, plp_kite_ahead=0, vina_vina_ahead=0, both=0)
    for a, i in enumerate(ids):
        for b, s in enumerate(seeds):
            r = rows.get((i, s))
            if r is None:
                continue
            v1[a, b], k1[a, b] = ok(r.get("vina_top1")), ok(r.get("kite_top1"))
            if r.get("status") == "ok":
                c1[a, b], o6[a, b] = ok(r["cons"]), bool(r["oracle6"])
                vo[a, b], po[a, b] = ok(r["vina_only"]), ok(r["plp_only"])
                src[r["cons_src"]] += 1
                hp, hv = bool(r.get("home_plp")), bool(r.get("home_vina"))
                home["n_ok"] += 1
                home["plp_kite_ahead"] += hp
                home["vina_vina_ahead"] += hv
                home["both"] += hp and hv
    M = int((~v1).sum())
    Y = int((~v1 & k1).sum())
    C, V, K = int(c1.sum()), int(v1.sum()), int(k1.sum())
    diff = c1.mean(axis=1) - v1.mean(axis=1)
    ci = KD._boot_ci(diff, boot_n, boot_seed)
    out = dict(n_cases=n, seeds=list(seeds), M=M, Y=Y, K=K, catch_rate=Y / M if M else None, C=C, V=V,
               cons_top1=C / (n * S), vina_top1=V / (n * S), gain=(C - V) / (n * S), gain_ci95=ci,
               **k4_pass(M, Y, C, V, n, ci[0]), lhs1=4 * Y, rhs1=M, lhs2a=20 * (C - V), rhs2a=3 * n,
               per_seed={str(s): dict(cons=float(c1[:, b].mean()), vina=float(v1[:, b].mean()),
                                      kite=float(k1[:, b].mean())) for b, s in enumerate(seeds)},
               cons_source=src, oracle6=float(o6.mean()), vina_only_pick=float(vo.mean()),
               plp_only_pick=float(po.mean()), home_advantage=home, won_vs_vina=int((c1 & ~v1).sum()), lost_vs_vina=int((~c1 & v1).sum()),
               cases_vina_all_missed=dict(n=int((~v1).all(axis=1).sum()),
                                          cons_any_seed=int((c1.any(axis=1) & (~v1).all(axis=1)).sum())))
    if classes:
        by = {}
        for a, i in enumerate(ids):
            for b, s in enumerate(seeds):
                cl = classes.get((i, s))
                if cl:
                    d = by.setdefault(cl, [0, 0])
                    d[0] += 1
                    d[1] += int(c1[a, b])
        out["cons_by_diag_class"] = {k: dict(n=v[0], cons_success=v[1]) for k, v in sorted(by.items())}
    return out


# ---------------- dondurma ----------------
def _identity():
    ident = KD._identity()
    ident.update(k4_tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                 k0_tool_sha256=evalkit.sha256(ROOT / "tools/kite_k0.py"))
    return ident


def _vina_path():
    from kite_k0 import VINA
    return VINA


def k3_file_hashes(k3, ids, seeds):
    """K3 çalışmasının K4'te okunan dosyaları: analiz, kayıtlar, dondurma ve her vaka-tohumun poz ve run.json'u."""
    k3 = Path(k3)
    files = ["analysis.json", "results.jsonl", "protocol_freeze.json"]
    files += [f"runs/{i}/s{s}/{f}" for i in ids for s in seeds for f in ("poses.pdbqt", "run.json")]
    return {f: evalkit.sha256(k3 / f) for f in files}


def freeze_dict(k3_study, diag_study=None, *, ids=None, seeds=SEEDS, selftest=False):
    k3 = Path(k3_study).resolve()
    a3 = KD._read(k3 / "analysis.json")
    if a3["verdict"] != "GEÇTİ" or a3.get("selftest"):
        raise RuntimeError("K4 yalnız GEÇMİŞ gerçek K3 çalışmasıyla dondurulur")
    if KD._read(k3 / "protocol_freeze.json")["identity"]["source_digest"] != SOURCE_DIGEST:
        raise RuntimeError("K3 başka bir kaynak özetiyle koşulmuş (dondurma)")
    ident = _identity()
    ids = list(ids) if ids is not None else evalkit.load_ids("dev")
    extra = {}
    if not selftest:
        if ids != evalkit.load_ids("dev") or tuple(seeds) != SEEDS:
            raise ValueError("Gerçek K4 tüm dev vakaları ve sabit tohumlarla dondurulur")
        if ident["git_dirty"] is not False or ident["git_head"] is None:
            raise RuntimeError("Gerçek K4 yalnız temiz git ağacında dondurulur")
        if diag_study is None:
            raise ValueError("Gerçek K4 tanı çalışmasıyla dondurulur (KITE çapası)")
        extra["k3_totals"] = dict(K=a3["K"], V=a3["V"], M=a3["kite_on_vina_missed"]["n"],
                                  Y=a3["kite_on_vina_missed"]["kite_success"])
    if diag_study is not None:
        d = Path(diag_study).resolve()
        extra.update(diag_study=KD._rel(d), diag_cases_sha256=evalkit.sha256(d / "cases.jsonl"))
    vina = _vina_path()
    vsha = evalkit.sha256(vina)
    if vsha != VINA_SHA_EXPECTED:
        raise RuntimeError("Vina ikilisi R05/K0 dondurmalarındakiyle aynı değil (dondurma)")
    return dict(kind="k4", selftest=bool(selftest), created_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                ids=ids, seeds=list(seeds), n_top=N_TOP, success_A=SUCCESS_A, fit_max_A=FIT_MAX_A,
                h_bond_tol=H_BOND_TOL, vina_round=VINA_ROUND, scale_tol=SCALE_TOL, scale_fail_max=SCALE_FAIL_MAX, error_frac_max=ERROR_FRAC_MAX,
                anchor_tol=ANCHOR_TOL, boot=dict(n=BOOT_N, seed=BOOT_SEED), rules=K4_RULES, identity=ident,
                k3_study=KD._rel(k3), k3_analysis_sha256=evalkit.sha256(k3 / "analysis.json"),
                k3_files_sha256=k3_file_hashes(k3, ids, seeds),
                vina=dict(path=str(vina), sha256=vsha), dev_ids_sha256=evalkit.sha256(evalkit.IDS["dev"]),
                pool_archive_sha256=evalkit.sha256(KD.POOL_ARCHIVE), r05_analysis_sha256=evalkit.sha256(KD.R05_ANALYSIS),
                case_inputs={i: KD.case_inputs(i) for i in ids}, **extra)


def verify(fz):
    now = _identity()
    for k in ("source_digest", "tool_sha256", "k4_tool_sha256", "k0_tool_sha256", "versions"):
        if now[k] != fz["identity"][k]:
            raise RuntimeError(f"{k} dondurmadakiyle uyuşmuyor (dondurma)")
    checks = [(evalkit.IDS["dev"], "dev_ids_sha256"), (KD.POOL_ARCHIVE, "pool_archive_sha256"),
              (KD.R05_ANALYSIS, "r05_analysis_sha256"), (KD._abs(fz["k3_study"]) / "analysis.json", "k3_analysis_sha256")]
    if fz.get("diag_study"):
        checks.append((KD._abs(fz["diag_study"]) / "cases.jsonl", "diag_cases_sha256"))
    elif not fz.get("selftest"):
        raise RuntimeError("gerçek K4 dondurmasında tanı çalışması yok (dondurma)")
    for path, key in checks:
        if evalkit.sha256(path) != fz[key]:
            raise RuntimeError(f"{Path(path).name} dondurmadakiyle uyuşmuyor (dondurma)")
    k3 = KD._abs(fz["k3_study"])
    want_files = ["analysis.json", "results.jsonl", "protocol_freeze.json"] + [
        f"runs/{i}/s{s}/{f}" for i in fz["ids"] for s in fz["seeds"] for f in ("poses.pdbqt", "run.json")]
    got = fz.get("k3_files_sha256") or {}
    if sorted(got) != sorted(want_files):
        raise RuntimeError("K3 dosya listesi dondurmada eksik (dondurma)")
    for f in want_files:
        if evalkit.sha256(k3 / f) != got[f]:
            raise RuntimeError(f"K3 {f} dondurmadakiyle uyuşmuyor (dondurma)")
    if evalkit.sha256(fz["vina"]["path"]) != fz["vina"]["sha256"]:
        raise RuntimeError("Vina ikilisi dondurmadakiyle uyuşmuyor (dondurma)")
    for i in fz["ids"]:
        if KD.case_inputs(i) != fz["case_inputs"][i]:
            raise RuntimeError(f"{i} girdi dosyaları dondurmadan sonra değişti (dondurma)")
    if not fz.get("selftest"):
        want = dict(ids=evalkit.load_ids("dev"), seeds=list(SEEDS), n_top=N_TOP, success_A=SUCCESS_A,
                    fit_max_A=FIT_MAX_A, h_bond_tol=H_BOND_TOL, vina_round=VINA_ROUND, scale_tol=SCALE_TOL, scale_fail_max=SCALE_FAIL_MAX,
                    error_frac_max=ERROR_FRAC_MAX, anchor_tol=ANCHOR_TOL, boot=dict(n=BOOT_N, seed=BOOT_SEED),
                    rules=K4_RULES)
        for k, v in want.items():
            if fz.get(k) != v:
                raise RuntimeError(f"dondurulmuş {k} kod sabitiyle uyuşmuyor (dondurma)")


# ---------------- vaka işi ----------------
def _strip(block):
    return "\n".join(l for l in block if not l.startswith("REMARK")) + "\n"


def score_only(case, block, path):
    from kite_k0 import _vina
    Path(path).write_text(_strip(block), encoding="utf-8")
    return _vina(case, path, "score_only")["total"]


def vina_full_model(lig, ctx, blk):
    """Vina dosya modelinden tam atomlu poz (minimizasyon yok): ağır atomlar lig.fit ile uydurulur, polar H'ler
    (dosyadaki H atomları) Vina dosyasındaki konumlarından alınır, apolar H'ler modelden. Dönüş: (xyz, uydurma
    RMSD'si, polar H bağ uzunluğu en büyük sapması, polar H sayısı)."""
    atoms = evalkit.pdbqt_atoms(blk)
    if len(atoms) != len(lig.pdbqt_order):
        raise ValueError("Vina modeli atom sayısı sorgu PDBQT'siyle uyuşmuyor")
    h = np.array([evalkit.xyz_of(atoms[j]) for j in ctx.heavy_pos])
    rv, tr, to, fit = lig.fit(h)
    xyz = lig.build(rv, tr, to)
    hdev, n_h = 0.0, 0
    for n, idx in enumerate(lig.pdbqt_order):
        a = lig.mol.GetAtomWithIdx(int(idx))
        if a.GetAtomicNum() != 1:
            continue
        nb = [b.GetIdx() for b in a.GetNeighbors()]
        if len(nb) != 1:
            raise ValueError("polar H tek komşulu değil")
        q = np.array(evalkit.xyz_of(atoms[n]))
        d0 = float(np.linalg.norm(lig.xyz0[idx] - lig.xyz0[nb[0]]))
        hdev = max(hdev, abs(float(np.linalg.norm(q - xyz[nb[0]])) - d0))
        xyz[idx] = q
        n_h += 1
    return xyz, fit, hdev, n_h


def _tb():
    return traceback.format_exc()[-1500:]


def case_job(study, ident, vina_texts):
    """Bir vakanın tohumları: satır listesi (vaka-tohum başına). Önce iki motorun RMSD'leri (top-1 değerleri kayda
    hemen geçer), sonra ligand modeli ve kesin skorlayıcı, en son havuz skorları; bir aşamadaki hata yalnız o
    vaka-tohumun uzlaşısını hatalı yapar (paydada başarısız), önceki aşamada kaydedilen top-1 değerleri kalır."""
    from kite_k0 import vina_total
    from kitedock.ligand import Ligand
    from kitedock.receptor import Receptor
    from kitedock.reference import ReferenceScorer
    study = Path(study)
    fz = KD._read(study / "protocol_freeze.json")
    k3 = KD._abs(fz["k3_study"])
    tmp = evalkit.WORK / "k4_tmp" / study.name
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        case = evalkit.load_case(ident)
        ctx = evalkit.Context(case)
    except Exception:  # noqa: BLE001  (RMSD bağlamı yok: tüm tohumlar hata, paydada)
        tb = _tb()
        return [dict(id=ident, seed=s, status="error", error=tb) for s in fz["seeds"]]
    rows, inp = [], {}
    for s in fz["seeds"]:
        row, d = dict(id=ident, seed=s), {}
        try:
            vt = vina_texts[s]
            d["vblocks"] = evalkit.pdbqt_models(vt)
            d["vr"] = [p["rmsd_A"] for p in evalkit.poses_rmsd(vt, ctx)]
            row["vina_top1"] = d["vr"][0]
            rd = k3 / "runs" / ident / f"s{s}"
            kt = (rd / "poses.pdbqt").read_text(encoding="utf-8")
            d["kblocks"] = evalkit.pdbqt_models(kt)
            d["kr"] = [p["rmsd_A"] for p in evalkit.poses_rmsd(kt, ctx)]
            row["kite_top1"] = d["kr"][0]
            d["kex"] = [p["exact"] for p in KD._read(rd / "run.json")["poses"]]
            if len(d["kex"]) != len(d["kblocks"]):
                raise ValueError("run.json poz sayısı poses.pdbqt model sayısıyla uyuşmuyor")
        except Exception:  # noqa: BLE001
            row.update(status="error", error=_tb())
        rows.append(row)
        inp[s] = d
    try:
        lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
        exact = ReferenceScorer(Receptor.from_pdbqt(case["receptor"]), lig, case["box"])
    except Exception:  # noqa: BLE001  (skorlayıcı yok: uzlaşı hatası; top-1 değerleri kalır)
        tb = _tb()
        for row in rows:
            if row.get("status") != "error":
                row.update(status="error", error=tb)
        return rows
    for row in rows:
        if row.get("status") == "error":
            continue
        s, d = row["seed"], inp[row["seed"]]
        try:
            pool, scale, fits, hdevs = [], [], [], []
            for k, blk in enumerate(d["vblocks"][:N_TOP]):
                raw = score_only(case, blk, tmp / f"{ident}_s{s}_v{k}.pdbqt")
                scale.append(raw - vina_total(blk))
                xyz, fit, hdev, _ = vina_full_model(lig, ctx, blk)
                fits.append(fit)
                hdevs.append(hdev)
                if fit > FIT_MAX_A:
                    raise ValueError(f"Vina pozu {k + 1} uydurma RMSD'si {fit:.4f} > {FIT_MAX_A}")
                if hdev > H_BOND_TOL:
                    raise ValueError(f"Vina pozu {k + 1} polar H bağ sapması {hdev:.4f} > {H_BOND_TOL}")
                pool.append(dict(src="vina", rank=k + 1, vina=round(raw, VINA_ROUND), vina_raw=raw,
                                 plp=float(exact.score(xyz)), rmsd=d["vr"][k]))
            for k, blk in enumerate(d["kblocks"][:N_TOP]):
                raw = score_only(case, blk, tmp / f"{ident}_s{s}_k{k}.pdbqt")
                pool.append(dict(src="kite", rank=k + 1, vina=round(raw, VINA_ROUND), vina_raw=raw,
                                 plp=float(d["kex"][k]), rmsd=d["kr"][k]))
            if not all(np.isfinite([p["vina"] for p in pool] + [p["plp"] for p in pool])):
                raise ValueError("sonlu olmayan skor")
            vs_, ps_ = [p["vina"] for p in pool], [p["plp"] for p in pool]
            c = consensus_pick(vs_, ps_)
            vo = min(range(len(pool)), key=lambda i: (vs_[i], i))
            po = min(range(len(pool)), key=lambda i: (ps_[i], i))
            hp, hv = home_advantage([p["src"] for p in pool], vs_, ps_)
            row.update(status="ok", pool=pool, cons_index=c, cons=pool[c]["rmsd"], cons_src=pool[c]["src"],
                       oracle6=any(p["rmsd"] <= SUCCESS_A for p in pool), vina_only=pool[vo]["rmsd"],
                       plp_only=pool[po]["rmsd"], home_plp=hp, home_vina=hv, scale_diffs=scale, fit_rmsds=fits,
                       h_bond_devs=hdevs)
        except Exception:  # noqa: BLE001  (kayda geçer; paydada başarısız; yeniden denenmez)
            row.update(status="error", error=_tb())
    return rows


def _job(args):
    return case_job(*args)


def _lock(study):
    """İkinci K4 koşucusunu engeller; ölü sürecin bayat kilidi kaldırılır (kite_dev._lock ile aynı mantık)."""
    lock = Path(study) / LOCK_NAME
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(lock.read_text().strip())
            os.kill(pid, 0)
            raise RuntimeError(f"Başka bir K4 koşusu çalışıyor (pid {pid}); ikinci koşucu başlatılmaz")
        except (ValueError, ProcessLookupError):
            lock.unlink()                                       # bayat kilit
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def run(study, workers=4):
    from kitedock.dock import _single_thread_env
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    verify(fz)
    res = study / "results.jsonl"
    lock = _lock(study)
    try:
        done = {r["id"] for r in KD._read_jsonl(res)}
        todo = [i for i in fz["ids"] if i not in done]
        texts = KD._vina_texts(todo, fz["seeds"])
        print(f"K4: {len(done)} vaka tamam, {len(todo)} kaldı", flush=True)
        jobs = [(str(study), i, {s: texts[(i, s)] for s in fz["seeds"]}) for i in todo]
        with _single_thread_env(), ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for n, f in enumerate(as_completed(futs), 1):
                rows = f.result()
                with open(res, "a", encoding="utf-8") as fh:                # vaka başına tek yazma + fsync
                    fh.write("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
                    fh.flush()
                    os.fsync(fh.fileno())
                print(f"[{n}/{len(jobs)}] {rows[0]['id']}: {[r['status'] for r in rows]}", flush=True)
    finally:
        lock.unlink(missing_ok=True)
    return study


def analyze(study):
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analysis.json zaten var; K4 analizi bir kez yapılır")
    if (study / LOCK_NAME).exists():
        raise RuntimeError("koşu kilidi var (koşu sürüyor ya da yarıda kaldı); önce run tamamlanır, analiz yazılmadı")
    fz = KD._read(study / "protocol_freeze.json")
    reasons = []
    try:
        verify(fz)
    except RuntimeError as e:
        reasons.append(f"araç doğrulanamaz: {e}")
    rows, dup = {}, []
    for r in KD._read_jsonl(study / "results.jsonl"):
        k = (r["id"], int(r["seed"]))
        if k in rows:
            dup.append(f"{k[0]} s{k[1]}")
        rows[k] = r
    missing = [f"{i} s{s}" for i in fz["ids"] for s in fz["seeds"] if (i, s) not in rows]
    s0 = {r["case"]: r["S0"] for r in KD._read(KD.R05_ANALYSIS)["rows"]}
    anchor_bad = [i for i in fz["ids"] if (i, SEEDS[0]) in rows and rows[(i, SEEDS[0])].get("vina_top1") is not None
                  and abs(rows[(i, SEEDS[0])]["vina_top1"] - s0[i]) > fz["anchor_tol"]]
    n_anchor = sum((i, SEEDS[0]) in rows and rows[(i, SEEDS[0])].get("vina_top1") is not None for i in fz["ids"])
    sd = [x for r in rows.values() if r.get("status") == "ok" for x in r["scale_diffs"]]
    scale_fail = sum(abs(x) > fz["scale_tol"] for x in sd)
    classes, kite_anchor_bad, n_kite_anchor = None, [], 0
    if fz.get("diag_study"):
        classes, dk = {}, {}
        for l in (KD._abs(fz["diag_study"]) / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            for r in json.loads(l)["rows"]:
                classes[(r["id"], int(r["seed"]))] = r["cls"]
                dk[(r["id"], int(r["seed"]))] = r["kite_rmsd"][0] if r.get("kite_rmsd") else None
        for i in fz["ids"]:
            for s in fz["seeds"]:
                got, ref = rows.get((i, s), {}).get("kite_top1"), dk.get((i, s))
                if got is None or ref is None:
                    continue
                n_kite_anchor += 1
                if abs(got - ref) > fz["anchor_tol"]:
                    kite_anchor_bad.append(f"{i} s{s}")
    summ = k4_summarize(fz["ids"], fz["seeds"], rows, classes, fz["boot"]["n"], fz["boot"]["seed"])
    totals_bad = None
    if fz.get("k3_totals"):
        got = {k: summ[k] for k in ("K", "V", "M", "Y")}
        totals_bad = {k: [got[k], v] for k, v in fz["k3_totals"].items() if got[k] != v}
    n_err = sum(rows.get((i, s), {}).get("status") != "ok" for i in fz["ids"] for s in fz["seeds"])
    err_frac = n_err / (len(fz["ids"]) * len(fz["seeds"]))
    if missing:
        reasons.append(f"eksik {len(missing)}: {missing[:5]}")
    if dup:
        reasons.append(f"yinelenen kayıt {len(dup)}")
    if err_frac > fz["error_frac_max"]:
        reasons.append(f"hata oranı {err_frac:.4f} > {fz['error_frac_max']}")
    if anchor_bad or n_anchor != len(fz["ids"]):
        reasons.append(f"çapa uyuşmazlığı {len(anchor_bad)} (sınanan {n_anchor}/{len(fz['ids'])})")
    if fz.get("diag_study") and (kite_anchor_bad or n_kite_anchor != len(fz["ids"]) * len(fz["seeds"])):
        reasons.append(f"KITE çapası uyuşmazlığı {len(kite_anchor_bad)} "
                       f"(sınanan {n_kite_anchor}/{len(fz['ids']) * len(fz['seeds'])})")
    if totals_bad:
        reasons.append(f"K3 toplamları yeniden üretilemedi: {totals_bad}")
    if sd and scale_fail / len(sd) > fz["scale_fail_max"]:
        reasons.append(f"ölçek denetimi başarısız {scale_fail}/{len(sd)}")
    verdict = "SONUÇSUZ" if reasons else ("GEÇTİ" if summ["k4_pass"] else "KALDI")
    out = dict(verdict=verdict, invalid_reasons=reasons, selftest=fz.get("selftest", False), n_error=n_err,
               error_frac=err_frac, n_missing=len(missing), n_anchor_checked=n_anchor, anchor_mismatch=anchor_bad,
               n_kite_anchor_checked=n_kite_anchor, kite_anchor_mismatch=kite_anchor_bad, k3_totals_mismatch=totals_bad,
               scale_check=dict(n=len(sd), fail=scale_fail, max_abs=float(max(map(abs, sd))) if sd else None),
               errors=[f"{r['id']} s{r['seed']}" for r in rows.values() if r.get("status") != "ok"], **summ)
    KD._write(study / "analysis.json", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    f.add_argument("--k3", required=True)
    f.add_argument("--diag", required=True)
    r = sub.add_parser("run")
    r.add_argument("--study", required=True)
    r.add_argument("--workers", type=int, default=4)
    z = sub.add_parser("analyze")
    z.add_argument("--study", required=True)
    t = sub.add_parser("selftest")
    t.add_argument("--out", required=True)
    t.add_argument("--k3", required=True)
    t.add_argument("--diag", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        fz = freeze_dict(a.k3, a.diag)
        study = KD.new_study(a.out, "k4")
        KD._write(study / "protocol_freeze.json", fz)
        print(f"{study}: {len(fz['ids'])} vaka x {len(fz['seeds'])} tohum")
        return 0
    if a.cmd == "run":
        run(a.study, a.workers)
        return 0
    if a.cmd == "selftest":
        study = KD.new_study(a.out, "k4selftest")
        KD._write(study / "protocol_freeze.json",
                  freeze_dict(a.k3, a.diag, ids=evalkit.load_ids("dev")[:2], seeds=(SEEDS[0],), selftest=True))
        run(study, 2)
        out = analyze(study)
        print(f"öz-sınama: {study}")
    else:
        out = analyze(a.study)
    print(json.dumps({k: v for k, v in out.items() if k != "errors"}, indent=1, ensure_ascii=False))
    print(f"K4: {out['verdict']}" + (f" ({'; '.join(out['invalid_reasons'])})" if out["invalid_reasons"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
