"""MANIFEST_SHA256.tsv denetimi: her dosyanın boyutu ve SHA256 değeri manifestle aynı mı.

Biçim: başlık satırı `sha256<TAB>bytes<TAB>path`, yol köke göre ve `/` ayraçlı.
Çıkış kodu 0: hepsi aynı; 3: eksik ya da farklı dosya (ilk 20 sapma yazılır).
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(manifest, root):
    """Sapma satırları (`MISSING <yol>`, `SIZE <yol>`, `SHA <yol>`); boş liste = tamam."""
    root = Path(root)
    problems = []
    with Path(manifest).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != ["sha256", "bytes", "path"]:
            raise ValueError(f"E_MANIFEST_HEADER: {reader.fieldnames}")
        for row in reader:
            rel = row["path"]
            path = root / rel
            if not path.is_file():
                problems.append(f"MISSING {rel}")
            elif path.stat().st_size != int(row["bytes"]):
                problems.append(f"SIZE {rel}")
            elif sha256(path) != row["sha256"]:
                problems.append(f"SHA {rel}")
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("--root", default=None, help="varsayılan: manifestin bulunduğu klasör")
    a = p.parse_args(argv)
    root = Path(a.root) if a.root else Path(a.manifest).resolve().parent
    problems = verify(a.manifest, root)
    if problems:
        print(f"SAPMA {len(problems)}")
        for line in problems[:20]:
            print(line)
        return 3
    with Path(a.manifest).open(encoding="utf-8") as f:
        n = sum(1 for _ in f) - 1
    print(f"TAMAM {n} dosya")
    return 0


if __name__ == "__main__":
    sys.exit(main())
