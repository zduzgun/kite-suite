"""SHA256 manifestleri: {"files": [{"path", "sha256", ...}]}. Yalnız standart kütüphane."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify(entries, base):
    """Eksik ya da SHA256'sı uyuşmayan göreli yollar (sıralı)."""
    base, bad = Path(base), []
    for e in entries:
        p = base / e["path"]
        if not p.is_file() or sha256_file(p) != e["sha256"]:
            bad.append(e["path"])
    return sorted(bad)


def write(path, entries, **meta):
    """Yola göre sıralı manifest; var olan dosyayı ezmez."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} var")
    doc = dict(meta, files=sorted((dict(e) for e in entries), key=lambda e: e["path"]))
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc
