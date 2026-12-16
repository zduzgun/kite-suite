"""Çalışma alanı: <out>/_ws/kite (dondurulmuş kod ağacının kopyası) ve <out>/_ws/home (yapay ev dizini).

Mevcut araçlardaki Path.home() ve ROOT göreli sabitleri (Vina, JUDGE_ROOT, evalkit.CASES, K3 dondurması, modeller)
böylece hiçbir algoritma dosyası değişmeden bu alana çözülür (DESIGN_D 1, Plan 6 mimarisi). Varlıklar özgün depo
yollarına SHA256 denetimiyle yerleşir."""
import os
import shutil
import stat
import subprocess
from pathlib import Path

from . import blobs, manifest
from .errors import PackageError

CODE_PATHS = ("src", "tools", "package/kite_judge", "MANIFEST_SHA256.json", "data/posebusters_v1/dev_ids.txt",
              "data/posebusters_v1/test_ids.txt", "data/posebusters_v1/source/posebusters_benchmark_set_ids.txt", "splits/motorB")
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


class Workspace:
    def __init__(self, out, rt):
        self.out = Path(out)
        self.rt = rt
        self.root = self.out / "_ws" / "kite"
        self.home = self.out / "_ws" / "home"

    @property
    def kite_python(self):
        return self.home / "kite_wsl/venv/bin/python"

    @property
    def prep_python(self):
        return self.home / "lipdock_wsl/venv/bin/python"

    def env(self):
        e = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "NUMBA_CACHE_DIR")}
        e.update(HOME=str(self.home), PYTHONPATH=f"{self.root}/src:{self.root}/tools:{self.root}/package",
                 KITE_LIPDOCK_ROOT=str(self.rt.lipdock_root), KITE_NUMBA_CACHE_ROOT=str(self.rt.cache_root / "numba"),
                 OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 # Plan 8 Görev 1b: Numba önbelleği kopyanın yolundan bağımsız (numba_cache.StableLocator)
                 KITE_JUDGE_CODE_ROOT=str(self.root),
                 NUMBA_CACHE_LOCATOR_CLASSES="kite_judge.numba_cache.StableLocator,UserProvidedCacheLocator",
                 # Plan 8 Görev 6: kite_core yeri (yapay ev dizininde değil, gerçek evde ya da imaj ortamında)
                 KITE_CORE_SITE=os.environ.get("KITE_CORE_SITE", str(Path.home() / "kite_wsl/package/kite_core/site")))
        return e

    def run(self, python, args, *, log, timeout=None):
        """Alt süreç (cwd root); çıktı log dosyasına. Zaman aşımında 124."""
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as f:
            try:
                return subprocess.run([str(python), *map(str, args)], cwd=self.root, env=self.env(), stdout=f,
                                      stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                f.write(f"\nZAMAN AŞIMI {timeout} s\n".encode())
                return 124


def _dest(entry, root, home):
    place = entry["place"]
    return Path(home) / place[len("home:"):] if place.startswith("home:") else Path(root) / place


def _install(entry, src, dst):
    if entry["path"].endswith(".tar"):
        blobs.unpack(src, dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if os.stat(src).st_mode & stat.S_IXUSR:
        os.chmod(dst, 0o755)


def _placed_entries(rt):
    """place alanı dolu varlıklar, metin varlıkları önce; her biri SHA denetimli (E_ASSET)."""
    entries = [e for e in manifest.load(rt.assets_dir / "MANIFEST.json")["files"] if e.get("place")]
    entries.sort(key=lambda e: (e["store"] != "assets", e["path"]))
    for e in entries:
        store = rt.assets_dir if e["store"] == "assets" else rt.blobs_dir
        if manifest.verify([e], store):
            raise PackageError("E_ASSET", f"{e['path']} ({store}) eksik ya da SHA256 uyuşmuyor")
    return entries


def _src(e, rt):
    return (rt.assets_dir if e["store"] == "assets" else rt.blobs_dir) / e["path"]


def make_home(home, rt, entries=None):
    """Yapay ev dizini: home: yerleşimli blob'lar (vina, mmseqs, CCD önbelleği) ve ortam ile önbellek bağlantıları.
    Çalışma alanı ve öz sınama (selftest) kullanır."""
    home = Path(home)
    for e in entries if entries is not None else _placed_entries(rt):
        if e["place"].startswith("home:"):
            _install(e, _src(e, rt), _dest(e, None, home))
    for link, target in (("kite_wsl/venv", rt.kite_venv), ("lipdock_wsl/venv", rt.prep_venv), ("kite_wsl/cache", rt.cache_root)):
        if link == "kite_wsl/cache":
            Path(target).mkdir(parents=True, exist_ok=True)
        (home / link).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, home / link)
    return home


def make_workspace(out, rt):
    ws = Workspace(out, rt)
    if (ws.out / "_ws").exists():
        raise PackageError("E_EXISTS", f"{ws.out / '_ws'} var")
    entries = _placed_entries(rt)                                                # önce doğrula, sonra kur
    ws.root.mkdir(parents=True)
    for rel in CODE_PATHS:
        src, dst = rt.code_root / rel, ws.root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=_IGNORE)
        else:
            shutil.copyfile(src, dst)
    for e in entries:
        if not e["place"].startswith("home:"):
            _install(e, _src(e, rt), _dest(e, ws.root, ws.home))
    make_home(ws.home, rt, entries)
    return ws


def open_workspace(out, rt):
    """Var olan çalışma alanı (train --resume)."""
    ws = Workspace(out, rt)
    if not ws.root.is_dir():
        raise PackageError("E_INPUT", f"{ws.root} yok; --resume için önceki train çıktı klasörü gerekir")
    return ws
