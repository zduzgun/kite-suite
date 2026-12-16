"""KITE pytest ortak ayarları ve fixture'ları."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Numba önbellek klasörü kitedock/__init__.py içinde kaynak özetine bağlanır (Görev 5 hata ayıklaması).


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: uzun süren bütünlük veya eşdeğerlik testi")


@pytest.fixture(scope="session")
def dev_ids():
    """dev_ids.txt içindeki ilk 3 kimlik."""
    return (ROOT / "data/posebusters_v1/dev_ids.txt").read_text(encoding="utf-8").split()[:3]


@pytest.fixture(scope="session")
def tune_ids():
    """Motor B tune kümesinin ilk 3 kimliği (docking yapan testler için; val kilitlidir)."""
    from kitedock import evalkit
    return evalkit.load_ids("tune")[:3]


@pytest.fixture(scope="session")
def case(dev_ids):
    """İlk dev vakasının evalkit.load_case kaydı."""
    from kitedock import evalkit
    return evalkit.load_case(dev_ids[0])


def pdbqt_line(serial, name, resname, resseq, xyz, ad, record="HETATM", chain="A"):
    """Sabit sütunlu sentetik PDBQT atom satırı (testler için)."""
    x, y, z = xyz
    return (f"{record:<6s}{serial:5d} {name:<4s} {resname:3s} {chain}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    {0.0:+6.3f} {ad:<2s}")


@pytest.fixture
def make_receptor(tmp_path):
    """atoms: [(name, resname, resseq, (x, y, z), ad), ...] -> Receptor."""
    def factory(atoms):
        from kitedock.receptor import Receptor
        path = tmp_path / f"rec_{len(list(tmp_path.glob('rec_*.pdbqt')))}.pdbqt"
        path.write_text("\n".join(pdbqt_line(i + 1, *a) for i, a in enumerate(atoms)) + "\n", encoding="utf-8")
        return Receptor.from_pdbqt(path)
    return factory


# ---------------- Plan 6: kite-judge çalışma zamanı (WSL'de package/runtime.wsl.json, konteynerde /opt/kite/runtime.json) ----
RT_FIELDS = ("code_root", "assets_dir", "blobs_dir", "kite_venv", "prep_venv", "lipdock_root", "cache_root")


def package_runtime():
    """Bu ortamın kite-judge çalışma zamanı; ortamlar ya da blob deposu yoksa None."""
    try:
        from kite_judge.runtime import Runtime
        rt = Runtime.load()
    except Exception:  # noqa: BLE001
        return None
    return rt if rt.kite_python.exists() and rt.prep_python.exists() and (rt.blobs_dir / "vina").exists() else None


def pkg_rt_json(dest, cache_root=None):
    """package_runtime() alanlarıyla dest/rt.json; cache_root verilirse onu kullanır."""
    rt = package_runtime()
    d = {k: str(getattr(rt, k)) for k in RT_FIELDS}
    if cache_root is not None:
        d["cache_root"] = str(cache_root)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "rt.json").write_text(json.dumps(d), encoding="utf-8")
    return dest / "rt.json"
