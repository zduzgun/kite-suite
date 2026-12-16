"""Plan 5 Görev 1: `tools/ft_cache.py` sözleşmesi (GPU yok; gövde üretimi ve eşdeğerlik ayrı koşuda doğrulandı,
`artifacts/20261028T135659Z_ft_cache_esdegerlik`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ft_cache as fc  # noqa: E402
import ft_data as fd  # noqa: E402


def test_cached_keys_are_the_b1_set():
    """B1 kararı: koşullama çıktısı ve rel_pos saklanmaz; yalnız bu üçü saklanır."""
    assert fc.KEYS == ("s_inputs", "s_trunk", "z_trunk")
    assert "rel_pos" not in fc.KEYS and "conditioning" not in fc.KEYS


def test_cache_path_shards_by_prefix(tmp_path):
    p = fc.cache_path(tmp_path, "1abc")
    assert p == tmp_path / "1a" / "1abc.pt"
    assert fc.cache_path(tmp_path, "9zzz").parent.name == "9z"


def test_build_seed_matches_ft_data():
    """Öznitelikler eğitimde yeniden üretilecek; tohum hedeflerle aynı olmalı."""
    assert fc.BUILD_SEED == fd.BUILD_SEED


def test_config_is_v1_and_exists():
    assert fc.CONFIG.name == "kite2_v1.json" and fc.CONFIG.is_file()


def _chain(n=8):
    """Düz zikzak zincir: 1-2 uzaklığı yaklaşık 1,46 Å, 1-3 yaklaşık 2,5 Å, 1-4 en az 3,8 Å. Yakın çift eşiği
    (2,7 Å) yalnız 1-2 ve 1-3 çiftlerini seçer; komşuluk bozulursa belirgin biçimde fark edilir."""
    import numpy as np
    i = np.arange(n)
    return np.stack([1.25 * i, 0.75 * (i % 2), 0.2 * np.sin(i)], axis=1)


# Komşulukları bilerek bozan permütasyon (adım 3): ref çifti (k, l) hedefte orijinal (perm[k], perm[l]) olur.
_BREAK = [0, 3, 6, 1, 4, 7, 2, 5]


def test_neighbor_consistency_is_one_for_rigid_copy_and_low_for_scrambled():
    import numpy as np
    ref = _chain()
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    target = (ref @ rot.T + np.array([5.0, -3.0, 2.0]))[None]  # katı kopya, farklı çerçeve
    assert fc.neighbor_consistency(ref, target) == 1.0
    assert fc.neighbor_consistency(ref, target[:, _BREAK, :]) < 0.6, "atom sırası bozulunca komşuluk korunmaz"


def test_neighbor_consistency_takes_worst_symmetry_alternative():
    import numpy as np
    ref = _chain()
    ok = ref[None] + 1.0
    bad = ok[:, _BREAK, :].copy()
    assert fc.neighbor_consistency(ref, ok) == 1.0
    assert fc.neighbor_consistency(ref, np.concatenate([ok, bad])) < 0.6, "en kötü simetri eşleşmesi döner"


def test_neighbor_consistency_no_close_pairs_is_one():
    import numpy as np
    ref = np.array([[0.0, 0, 0], [10.0, 0, 0], [0, 10.0, 0]])  # birbirine uzak, yakın çift yok
    assert fc.neighbor_consistency(ref, ref[None]) == 1.0


def test_case_inputs_uses_prepared_layout(tmp_path):
    """Girdi yolları BENCH_F vaka düzeniyle aynı olmalı (eğitim vakaları da bu düzende hazırlandı)."""
    d = tmp_path / "docking_girdileri"
    d.mkdir(parents=True)
    for f in ("box.json", "query.sdf", "query.pdbqt", "receptor.pdbqt"):
        (d / f).write_text("{}", encoding="utf-8")
    (tmp_path / "reseptor_hazirlanmis.pdb").write_text("", encoding="utf-8")
    ci = fc.case_inputs(tmp_path)
    assert ci.receptor_pdb == tmp_path / "reseptor_hazirlanmis.pdb"
    assert ci.box_json == d / "box.json" and ci.query_sdf == d / "query.sdf"


def test_receptor_contact_flags_overlap_and_detached_ligand():
    """A2 çerçeve taraması: temas geçer; ligandın reseptörde kopyası (3g3m, 4x68) ve kopuk ligand elenir."""
    import numpy as np
    rng = np.random.default_rng(0)
    rec = rng.normal(size=(50, 3)) * 8.0
    lig = np.stack([rec[0] + [3.4, 0, 0], rec[0] + [4.4, 0, 0], rec[0] + [5.4, 0, 0]])
    tg = np.stack([lig, lig[::-1]])  # iki simetri eşleşmesi, aynı koordinat kümesi
    r = fc.receptor_contact(rec, tg)
    assert r["ok"] and r["n_overlap"] == 0 and abs(r["frame_dist"] - 3.4) < 1e-6 and r["closest_rec"] == 0
    copy = np.concatenate([rec, lig])  # hazırlanmış reseptörde ligandın kendisi
    r = fc.receptor_contact(copy, tg)
    assert not r["ok"] and r["frame_dist"] == 0.0 and r["n_overlap"] == 3
    r = fc.receptor_contact(rec, tg + 40.0)
    assert not r["ok"] and r["frame_dist"] > 6.0


def test_cross_check_tolerance_is_pre_registered():
    assert fc.CROSS_SIGMA_REL_TOL == 0.05


def test_tensor_diff_relative_and_shape_mismatch():
    import torch
    a = {k: torch.ones(1, 4, 3) for k in fc.KEYS}
    b = {k: torch.ones(1, 4, 3) * 1.1 for k in fc.KEYS}
    d = fc.tensor_diff(a, b)
    assert all(abs(d[k]["rel_l2"] - 0.1) < 1e-5 for k in fc.KEYS)
    b["z_trunk"] = torch.ones(1, 5, 3)
    assert "shape_mismatch" in fc.tensor_diff(a, b)["z_trunk"]


def _ev(outs, n=20, skipped=0, **args):
    a = {"ids": "ids.txt", "targets": "t.npz", "formulation": "T1", "sigmas": "0.5,2.0", "n_noise": 8,
         "seed": 20261201, "limit": None, "weights": ["base"], "cache": "X"}
    a.update(args)
    return {"args": a, "n": n, "results": {"base": {"skipped": skipped, "by_sigma": {
        "0.5": {"rmsd_out": outs[0]}, "2.0": {"rmsd_out": outs[1]}}}}}


def test_eval_agreement_decision():
    assert fc.eval_agreement(_ev([0.35, 1.00]), _ev([0.36, 1.04], cache="Y"))["passes"]
    assert not fc.eval_agreement(_ev([0.35, 1.00]), _ev([0.35, 1.06]))["passes"], "%6 fark geçmez"
    assert not fc.eval_agreement(_ev([0.35, 1.00]), _ev([0.35, 1.00], n_noise=4))["passes"], "farklı gürültü"
    assert not fc.eval_agreement(_ev([0.35, 1.00]), _ev([0.35, 1.00], skipped=1))["passes"]
    assert not fc.eval_agreement(_ev([0.35, 1.00]), _ev([0.35, 1.00], n=19))["passes"]
