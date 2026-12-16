"""Plan 4 Görev 7: ağırlık ayarı (sentetik kayıtlarla)."""
import numpy as np

import kite_fit as F
import kite_lib as L


def _rec(ident, seed, rmsds, plp, tors, strain):
    poses = [dict(src="kite", rank=i + 1, rmsd=r, terms=dict(plp=p, tors=t), extra=dict(strain_mmff=s))
             for i, (r, p, t, s) in enumerate(zip(rmsds, plp, tors, strain))]
    return dict(id=ident, seed=seed, status="ok", poses=poses)


def _synthetic(n=60, seed=0):
    """Doğru poz, ChemPLP'de geride ama gerilim terimi eklenince öne geçer (gerçek ağırlık w_strain = 2)."""
    rng = np.random.default_rng(seed)
    recs = []
    for c in range(n):
        for s in (1, 2):
            k = 6
            rm = rng.uniform(3, 8, k)
            g = int(rng.integers(k))
            rm[g] = 1.0
            plp = rng.normal(-50, 3, k)
            strain = rng.uniform(5, 10, k)
            strain[g] = 0.5
            plp[g] = plp.min() + 4.0              # yalnız ChemPLP ile doğru poz kaybeder
            recs.append(_rec(f"c{c}", s, rm, plp, np.zeros(k), strain))
    return recs


def test_fit_recovers_synthetic():
    recs = _synthetic()
    base = np.mean([L.top1(r) for r in recs])
    out = F.cv(recs, F.feature_names("extra", ("strain_mmff",)), k=3, lams=(0.01, 1.0))
    assert base < 0.2 and out["oof_top1"] > 0.9 and out["final_weights"]["strain_mmff"] > 0.5


def test_fit_nonnegative():
    recs = _synthetic()
    for r in recs:                                  # ters işaret: gerilim doğru pozda büyük
        for q in r["poses"]:
            q["extra"]["strain_mmff"] = -q["extra"]["strain_mmff"]
    w, _ = F.fit([F._matrix(r, ["strain_mmff"]) for r in recs], ["strain_mmff"], 0.01)
    assert w["strain_mmff"] >= 0.0


def test_cv_deterministic():
    recs = _synthetic(30)
    a = F.cv(recs, F.feature_names("all", ("strain_mmff",)), k=3, lams=(0.1, 1.0))
    b = F.cv(recs, F.feature_names("all", ("strain_mmff",)), k=3, lams=(0.1, 1.0))
    assert a == b


def test_fit_fold_without_pairs():
    """Hiç doğru pozu olmayan vaka-tohumlar kayıpta çift vermez ama paydada başarısız sayılır; hesaplanamayan
    vaka-tohum (ek terim yok) da başarısız."""
    recs = _synthetic(30)
    for r in recs[:10]:
        for q in r["poses"]:
            q["rmsd"] = 5.0
    del recs[10]["poses"][0]["extra"]["strain_mmff"]
    out = F.cv(recs, ["strain_mmff"], k=3, lams=(0.1,))
    assert out["n_unscorable"] == 1 and out["oof_top1"] <= (len(recs) - 11) / len(recs) + 1e-12


def test_pose_score_and_top1():
    r = _rec("a", 1, [1.0, 3.0], [-10.0, -12.0], [1.0, 1.0], [0.0, 5.0])
    assert L.top1(r) is False                                   # M5 toplamı: ikinci poz (-11) önde
    assert L.top1(r, dict(strain_mmff=1.0)) is True             # -9 + 0 < -11 + 5
    assert L.pose_score(dict(src="kite", error="x")) is None


def test_choose_rule():
    res = dict(V0=0.5, V1=0.55, V2=0.55, V3=0.6, V8=0.6)
    assert L.choose(res) == "V3"                                 # V3 ve V8 eşit; V3 daha az müdahale
    assert L.choose(dict(V0=0.6, V1=0.5)) == "V0"
    assert L.choose(dict(V1=0.6, V2=0.6)) == "V1"                # müdahale eşit: menü sırası
