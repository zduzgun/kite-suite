"""Plan 8 Görev 1b: kod kopyasının yolundan bağımsız Numba önbelleği (kite-judge 1.1.1).

Paket her çalışma için dondurulmuş kodu `<out>/_ws/kite` altına kopyalar. Numba'nın UserProvidedCacheLocator'ı önbellek
alt yolunu kaynak klasörünün mutlak yolundan, tazeliği mtime'dan türetir; bu yüzden her dock önbelleği ıskalıyor ve
bütün çekirdekleri baştan derliyordu. Bu sınıf alt yolu `KITE_JUDGE_CODE_ROOT`'a göre göreli klasörden, tazeliği dosya
içeriğinin SHA256'sından türetir. Önbellek kökü yine `kitedock.NUMBA_CACHE_ROOT / SOURCE_DIGEST`; kaynak özeti değişirse
bütün önbellek yenilenir. Kök dışındaki dosyalarda Numba'nın özgün davranışı korunur. Numba 0.63.1'in
NUMBA_CACHE_LOCATOR_CLASSES ayarıyla etkinleşir (Workspace.env)."""
import hashlib
import os
from functools import lru_cache

from numba.core.caching import UserProvidedCacheLocator


@lru_cache(maxsize=None)
def _content_stamp(path, mtime_ns, size):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest(), size


def _relative_dir(py_file):
    root = os.environ.get("KITE_JUDGE_CODE_ROOT")
    if not root:
        return None
    d, r = os.path.dirname(os.path.abspath(py_file)), os.path.abspath(root)
    if os.path.commonpath([d, r]) != r:
        return None
    return os.path.relpath(d, r)


class StableLocator(UserProvidedCacheLocator):
    def __init__(self, py_func, py_file):
        super().__init__(py_func, py_file)
        rel = _relative_dir(py_file)
        if rel is not None:
            from numba.core import config
            leaf = os.path.split(rel)[-1]
            self._cache_path = os.path.join(config.CACHE_DIR, f"{leaf}_rel_{hashlib.sha1(rel.encode()).hexdigest()}")
            self._stable = True
        else:
            self._stable = False

    def get_source_stamp(self):
        if not self._stable:
            return super().get_source_stamp()
        st = os.stat(self._py_file)
        return _content_stamp(self._py_file, st.st_mtime_ns, st.st_size)
