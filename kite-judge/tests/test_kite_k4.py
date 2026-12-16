"""Plan 3 Görev 1: K4 (tamamlayıcılık ve uzlaşı) kuralları ve uçtan uca öz-sınama."""
import json

import numpy as np
import pytest

import kite_dev as KD
import kite_k4 as K4
from kitedock import evalkit

K3_STUDY = KD.ROOT / "artifacts/20261004T202817Z_k3"
DIAG_STUDY = KD.ROOT / "artifacts/20261005T030237Z_diag"


@pytest.fixture(autouse=True)
def pin_k3_source_digest(monkeypatch):
    """K3 dondurması koşu anındaki kaynak özetini taşır. Motor B (Plan 4) src/kitedock dosyalarını değiştirdiğinden
    güncel özet artık o değerle eşit değildir; K4'ün gerçek koşusu yapılıp kapanmıştır. K4 öz-sınamaları K3 özet
    denetimini dondurmadaki değere sabitleyerek yalnız bu denetimi etkisizleştirir (verify güncel özeti kullanır)."""
    monkeypatch.setattr(K4, "SOURCE_DIGEST", KD._read(K3_STUDY / "protocol_freeze.json")["identity"]["source_digest"])


def test_k4_integer_forms():
    assert K4.k4_pass(230, 58, 0, 0, 186, 0.1)["pass1"] and not K4.k4_pass(230, 57, 0, 0, 186, 0.1)["pass1"]
    r = K4.k4_pass(1, 1, 356, 328, 186, 0.01)                                       # 20*28 = 560 >= 558
    assert r["pass2a"] is True and r["pass2b"] is True and r["k4_pass"] is True
    assert K4.k4_pass(1, 1, 355, 328, 186, 0.01)["pass2a"] is False                 # 540 < 558
    assert K4.k4_pass(1, 1, 400, 328, 186, 0.0)["pass2b"] is False                  # alt sınır > 0 olmalı


def test_consensus_rule():
    assert K4.consensus_pick([-9, -8, -7, -6, -5, -4], [5, 4, 3, 2, 1, 0]) == 0       # toplamlar eşit: Vina sırası
    assert K4.consensus_pick([-9, -9, -1], [0, -1, 5]) == 0                           # toplam 3 ve 3: Vina sırası 1 < 2
    assert K4.consensus_pick([-5, -6], [-60, -50]) == 1                               # 2+1 ve 1+2: Vina sırası 1 olan
    assert K4.consensus_pick([-7.0], [-40.0]) == 0
    assert K4._ranks([3.0, 1.0, 1.0, 2.0]) == [4, 1, 2, 3]


def test_home_advantage():
    src = ["vina"] * 3 + ["kite"] * 3
    assert K4.home_advantage(src, [-9, -8, -7, -6, -5, -4], [0, 1, 2, -3, -2, -1]) == (True, True)
    assert K4.home_advantage(src, [-6, -8, -7, -9, -5, -4], [0, 1, 2, -3, -2, 5]) == (False, False)
    assert K4.home_advantage(["vina", "vina"], [-1, -2], [0, 1]) == (False, False)        # tek motor: betimlenmez


def test_k4_summarize_synthetic():
    ids, seeds = ["a", "b"], [1, 2]
    ok = lambda v, k, c, src="kite": dict(status="ok", vina_top1=v, kite_top1=k, cons=c, cons_src=src, oracle6=True,
                                          vina_only=v, plp_only=k)
    rows = {("a", 1): dict(ok(3.0, 1.0, 1.0), home_plp=True, home_vina=True), ("a", 2): ok(1.0, 3.0, 1.0, "vina"),
            ("b", 1): ok(3.0, 3.0, 3.0), ("b", 2): dict(status="error", vina_top1=3.0)}
    out = K4.k4_summarize(ids, seeds, rows, {("a", 1): "skor"}, boot_n=200)
    assert (out["M"], out["Y"], out["C"], out["V"]) == (3, 1, 2, 1)                  # hata satırının Vina'sı sayılır
    assert out["cons_source"] == {"kite": 2, "vina": 1} and out["won_vs_vina"] == 1 and out["lost_vs_vina"] == 0
    assert out["cons_by_diag_class"] == {"skor": dict(n=1, cons_success=1)}
    assert out["pass1"] is True and (out["lhs1"], out["rhs1"]) == (4, 3)
    assert out["K"] == 1 and out["home_advantage"] == dict(n_ok=3, plp_kite_ahead=1, vina_vina_ahead=1, both=1)


def test_vina_full_model_polar_h_from_file(case):
    """Seçenek B: Vina pozunda polar H'ler dosyadaki konumlarından, ağır atomlar uydurmadan; minimizasyon yok."""
    from kitedock.ligand import Ligand
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    ctx = evalkit.Context(case)
    blk = evalkit.pdbqt_models(KD._vina_texts([case["id"]], [20260926])[(case["id"], 20260926)])[0]
    atoms = evalkit.pdbqt_atoms(blk)
    xyz, fit, hdev, n_h = K4.vina_full_model(lig, ctx, blk)
    hs = [(n, int(i)) for n, i in enumerate(lig.pdbqt_order) if lig.mol.GetAtomWithIdx(int(i)).GetAtomicNum() == 1]
    assert n_h == len(hs) > 0 and fit <= K4.FIT_MAX_A and hdev <= K4.H_BOND_TOL
    for n, i in hs:
        assert np.allclose(xyz[i], evalkit.xyz_of(atoms[n]), atol=1e-9)
    heavy = np.array([evalkit.xyz_of(atoms[j]) for j in ctx.heavy_pos])
    assert np.sqrt(np.mean(np.sum((xyz[lig.heavy] - heavy) ** 2, axis=1))) <= K4.FIT_MAX_A


def test_vina_score_only_matches_file(case, tmp_path):
    """Ölçek denetimi: Vina havuz pozunun --score_only INTER + INTRA değeri dosyadakiyle 0,05 içinde."""
    from kite_k0 import vina_total
    text = KD._vina_texts([case["id"]], [20260926])[(case["id"], 20260926)]
    blk = evalkit.pdbqt_models(text)[0]
    assert abs(K4.score_only(case, blk, tmp_path / "v.pdbqt") - vina_total(blk)) <= K4.SCALE_TOL


def test_k4_tamper(tmp_path, dev_ids):
    fz = K4.freeze_dict(K3_STUDY, DIAG_STUDY, ids=dev_ids[:1], seeds=(20260926,), selftest=True)
    K4.verify(fz)
    for mutate in (lambda f: f["identity"].__setitem__("k4_tool_sha256", "0" * 64),
                   lambda f: f["identity"].__setitem__("source_digest", "0" * 16),
                   lambda f: f.__setitem__("k3_analysis_sha256", "0" * 64),
                   lambda f: f["vina"].__setitem__("sha256", "0" * 64),
                   lambda f: f["case_inputs"][dev_ids[0]].__setitem__("receptor", "0" * 64),
                   lambda f: f["k3_files_sha256"].__setitem__(f"runs/{dev_ids[0]}/s20260926/poses.pdbqt", "0" * 64),
                   lambda f: f["k3_files_sha256"].pop(f"runs/{dev_ids[0]}/s20260926/run.json"),
                   lambda f: f["k3_files_sha256"].__setitem__("results.jsonl", "0" * 64),
                   lambda f: f.__setitem__("diag_cases_sha256", "0" * 64)):
        g = json.loads(json.dumps(fz))
        mutate(g)
        with pytest.raises(RuntimeError, match="dondurma"):
            K4.verify(g)
    with pytest.raises(ValueError, match="Gerçek K4"):
        K4.freeze_dict(K3_STUDY, "x", ids=dev_ids[:2])


def test_k4_analyze_refuses_while_locked(tmp_path, dev_ids):
    KD._write(tmp_path / "protocol_freeze.json",
              K4.freeze_dict(K3_STUDY, ids=dev_ids[:1], seeds=(20260926,), selftest=True))
    (tmp_path / K4.LOCK_NAME).write_text("1")
    with pytest.raises(RuntimeError, match="kilidi"):
        K4.analyze(tmp_path)
    assert not (tmp_path / "analysis.json").exists()


def test_k4_selftest_two_cases(tmp_path, dev_ids):
    KD._write(tmp_path / "protocol_freeze.json",
              K4.freeze_dict(K3_STUDY, DIAG_STUDY, ids=dev_ids[:2], seeds=(20260926,), selftest=True))
    K4.run(tmp_path, workers=2)
    rows = KD._read_jsonl(tmp_path / "results.jsonl")
    assert len(rows) == 2 and all(r["status"] == "ok" for r in rows)
    assert all(len(r["pool"]) == 6 and max(r["fit_rmsds"]) <= K4.FIT_MAX_A for r in rows)
    assert all(max(r["h_bond_devs"]) <= K4.H_BOND_TOL for r in rows)
    assert all(p["vina"] == round(p["vina_raw"], 3) for r in rows for p in r["pool"])
    assert not (tmp_path / K4.LOCK_NAME).exists()
    out = K4.analyze(tmp_path)
    assert out["n_missing"] == 0 and out["anchor_mismatch"] == [] and out["scale_check"]["fail"] == 0
    assert out["n_kite_anchor_checked"] == 2 and out["kite_anchor_mismatch"] == [] and out["k3_totals_mismatch"] is None
    assert out["home_advantage"]["n_ok"] == 2
    assert out["verdict"] in ("GEÇTİ", "KALDI") and "rmsd" not in " ".join(k for k in out if k != "errors").lower()
