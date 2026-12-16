"""Boltz taban sürüm denetimi: kurulu `boltz` kaynağı `third_party/boltz-2.2.1/SOURCE.json` ile aynı olmalı."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE_JSON = ROOT / "third_party/boltz-2.2.1/SOURCE.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed_boltz_root() -> Path:
    """`boltz` paketini içeren site-packages klasörü (anahtarlar `boltz/...` biçiminde)."""
    import boltz
    return Path(boltz.__file__).resolve().parent.parent


def verify_boltz_base(source_json: Path = SOURCE_JSON, site: Path | None = None) -> None:
    """SOURCE.json'daki her `boltz/...` dosyası kurulu pakette aynı SHA256 ile var olmalı; kurulu pakette
    kayıtta olmayan `.py` dosyası da olmamalı. Sapmada `RuntimeError("E_BOLTZ_BASE: <dosya>")`."""
    site = installed_boltz_root() if site is None else Path(site)
    files = {k: v for k, v in json.loads(Path(source_json).read_text(encoding="utf-8"))["files"].items()
             if k.startswith("boltz/")}
    if not files:
        raise RuntimeError("E_BOLTZ_BASE: SOURCE.json boş")
    for rel, sha in sorted(files.items()):
        path = site / rel
        if not path.is_file():
            raise RuntimeError(f"E_BOLTZ_BASE: eksik {rel}")
        if _sha256(path) != sha:
            raise RuntimeError(f"E_BOLTZ_BASE: farklı {rel}")
    extra = sorted(str(p.relative_to(site)).replace("\\", "/") for p in (site / "boltz").rglob("*.py"))
    extra = [p for p in extra if p not in files]
    if extra:
        raise RuntimeError(f"E_BOLTZ_BASE: kayıtsız {extra[0]}")
