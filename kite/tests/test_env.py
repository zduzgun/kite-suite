from pathlib import Path


def test_versions_and_constants():
    import kitedock, numba, numpy, rdkit
    from kitedock import params as P
    assert kitedock.__version__ == "0.1.0"
    assert numba.__version__ == "0.63.1" and numpy.__version__ == "2.3.5" and rdkit.__version__ == "2025.09.4"
    assert P.PLP["hbond"] == (2.3, 2.6, 3.1, 3.4) and P.PLP["metal"] == (1.4, 2.2, 2.6, 2.8)
    assert P.PLP["buried"] == (3.4, 3.6, 4.5, 5.5) == P.PLP["nonpolar"]
    assert P.M5 == dict(w_plp_hb=-0.5, w_plp_met=-0.5, w_plp_bur=-0.1, w_plp_nonp=-0.4, w_plp_rep=1.0, w_tors=2.0,
                        w_hb=-3.0, w_hb_ch=2.0, w_met=-6.0, w_met_ch=2.0, w_hb_cho=-3.0)
    assert P.GRID_SPACING == 0.3


def test_numba_cache_dir_follows_source_digest(tmp_path):
    """Görev 5 hata ayıklaması: Numba önbelleği modüller arası bağımlılığı izlemez; klasör kaynak özetine bağlı."""
    import os
    import kitedock
    from numba.core import config
    assert os.environ["NUMBA_CACHE_DIR"] == str(kitedock.NUMBA_CACHE_ROOT / kitedock.SOURCE_DIGEST)
    assert config.CACHE_DIR == os.environ["NUMBA_CACHE_DIR"]
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 2\n")
    d1 = kitedock._source_digest(tmp_path)
    (tmp_path / "b.py").write_text("y = 3\n")
    assert kitedock._source_digest(tmp_path) != d1 and len(d1) == 16


def test_source_digest_covers_data_json(tmp_path):
    """Görev 3 düzeltme turu 1: data/*.json parametre tabloları özete girer (gerçek dosyaya dokunulmaz)."""
    import kitedock
    (tmp_path / "a.py").write_text("x = 1\n")
    d0 = kitedock._source_digest(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "t.json").write_bytes(b'{"k": 0.126}\n')
    d1 = kitedock._source_digest(tmp_path)
    (tmp_path / "data" / "t.json").write_bytes(b'{"k": 0.127}\n')   # tek bayt farkı
    d2 = kitedock._source_digest(tmp_path)
    (tmp_path / "data" / "notes.txt").write_text("json değil\n")     # yalnız .json kapsanır
    assert len({d0, d1, d2}) == 3 and kitedock._source_digest(tmp_path) == d2
    real = kitedock._source_digest()
    assert real == kitedock.SOURCE_DIGEST and (Path(kitedock.__file__).parent / "data/tripos52_torsions.json").exists()

