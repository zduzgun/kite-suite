"""Çalışma zamanı: kod kökü, varlık ve blob depoları, iki Python ortamı, vendor LIPDock kökü, önbellek kökü.

Çözüm sırası: açık yol, KITE_JUDGE_RUNTIME ortam değişkeni, /opt/kite/runtime.json (konteyner),
package/runtime.wsl.json (WSL). Göreli yollar json dosyasının klasörüne göre, `~` genişletilir."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

CONTAINER = Path("/opt/kite/runtime.json")
WSL = Path(__file__).resolve().parents[1] / "runtime.wsl.json"
FIELDS = ("code_root", "assets_dir", "blobs_dir", "kite_venv", "prep_venv", "lipdock_root", "cache_root")


@dataclass(frozen=True)
class Runtime:
    code_root: Path
    assets_dir: Path
    blobs_dir: Path
    kite_venv: Path
    prep_venv: Path
    lipdock_root: Path
    cache_root: Path
    source: Path

    @property
    def kite_python(self):
        return self.kite_venv / "bin/python"

    @property
    def prep_python(self):
        return self.prep_venv / "bin/python"

    @staticmethod
    def find():
        env = os.environ.get("KITE_JUDGE_RUNTIME")
        if env:
            return Path(env)
        return CONTAINER if CONTAINER.exists() else WSL

    @classmethod
    def load(cls, path=None):
        path = Path(path) if path else cls.find()
        d = json.loads(path.read_text(encoding="utf-8"))
        base = path.resolve().parent

        def res(v):
            p = Path(os.path.expanduser(str(v)))
            return p if p.is_absolute() else (base / p).resolve()
        return cls(**{k: res(d[k]) for k in FIELDS}, source=path.resolve())
