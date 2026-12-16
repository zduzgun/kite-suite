"""KITE2 fiziksel puan: PLANTS-ChemPLP (Korb 2009, model M5) kesin puanı ve Nelder-Mead poz cilası.

KITE projesinin yayımlanmış tariften sıfırdan yazdığı uygulamanın kopyasıdır (`legacy_kite/src/kitedock/`, kökeni ve
SHA256'ları `KAYNAK.md`; Plan 3B Görev 1). Kopyalanan modüllerin içeriği değiştirilmedi; KITE2 değişiklikleri yalnız
bu dosyada (`# KITE2:`). GA, ızgara önbelleği yazımı ve değerlendirme kodu alınmadı.
"""
import hashlib as _hashlib
import os as _os
import sys as _sys
from pathlib import Path as _Path


def _source_digest(src_dir=None):
    """Paketteki tüm .py dosyalarının ve `data/*.json` parametre tablolarının SHA256 özetinin ilk 16 karakteri."""
    h = _hashlib.sha256()
    root = _Path(src_dir or _Path(__file__).resolve().parent)
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    for p in sorted((root / "data").glob("*.json")):
        h.update(("data/" + p.name).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# Numba önbelleği kaynak özetine bağlı klasöre yazılır (KITE Görev 5 hata ayıklaması: başka modüldeki çağrılan
# fonksiyon değişince çağıranın eski kopyası önbellekten yüklenebiliyordu).
# KITE2: önbellek kökü ~/kite2_wsl/cache/numba (disk düzeni, AGENTS.md); ortam değişkeni KITE2_NUMBA_CACHE_ROOT.
SOURCE_DIGEST = _source_digest()
NUMBA_CACHE_ROOT = _Path(_os.environ.get("KITE2_NUMBA_CACHE_ROOT",
                                         str(_Path.home() / "kite2_wsl" / "cache" / "numba")))
_os.environ["NUMBA_CACHE_DIR"] = str(NUMBA_CACHE_ROOT / SOURCE_DIGEST)
if "numba" in _sys.modules:  # numba önce yüklendiyse ayarı yeniden okut
    from numba.core import config as _nb_config
    _nb_config.reload_config()

__version__ = "0.1.0"  # KITE kitedock sürümü (kopyalanan kod)
