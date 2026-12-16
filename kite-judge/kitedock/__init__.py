"""KITE: Kabsch-fitted Island Torsion Evolution (özel araştırma kodu).

GOLD 1997 tipi H-bağı eşlemeli GA ve PLANTS-ChemPLP (Korb 2009, model M5) skoru üzerine
yayımlanmış tariflerden sıfırdan yazılır. Ayrıntı: docs/DESIGN.md.
"""
import hashlib as _hashlib
import os as _os
import sys as _sys
from pathlib import Path as _Path


def _source_digest(src_dir=None):
    """Paketteki tüm .py dosyalarının ve `data/*.json` parametre tablolarının (göreli ad ve içerik, sıralı) SHA256
    özetinin ilk 16 karakteri. Plan 4 Görev 3 düzeltme turu 1: parametre tablosu (ör. Tripos Tablo V) değişikliği de
    kod kimliğini değiştirir."""
    h = _hashlib.sha256()
    root = _Path(src_dir or _Path(__file__).resolve().parent)
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    for p in sorted((root / "data").glob("*.json")):
        h.update(("data/" + p.name).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# Numba önbelleği YandexDisk kaynak klasörüne değil WSL yerel diskine yazılır. Görev 5 hata ayıklaması (04.10.2026):
# Numba önbelleği yalnız fonksiyonun kendi dosyasının değişimini izler; başka modüldeki çağrılan fonksiyon (ör.
# fastscore._all_terms) değişince çağıran (ga_core._run) eski kopyasıyla önbellekten yüklenir. Bu hem eski kodun
# sessizce koşmasına hem de aynı sembolün iki kopyasının çakışmasına ("NRT_adapt_ndarray_to_python: descr is NULL")
# yol açtı. Önbellek klasörü kaynak özetine bağlanır: herhangi bir kaynak değişince tümü yeniden derlenir.
SOURCE_DIGEST = _source_digest()
NUMBA_CACHE_ROOT = _Path(_os.environ.get("KITE_NUMBA_CACHE_ROOT", str(_Path.home() / "kite_wsl" / "cache" / "numba")))
_os.environ["NUMBA_CACHE_DIR"] = str(NUMBA_CACHE_ROOT / SOURCE_DIGEST)
if "numba" in _sys.modules:  # numba önce yüklendiyse ayarı yeniden okut
    from numba.core import config as _nb_config
    _nb_config.reload_config()

__version__ = "0.1.0"
