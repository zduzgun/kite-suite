"""Plan 6 Görev 1: algoritma dosyalarının commit 496b3b6'daki SHA256'ları -> package/ALGO_FREEZE.json (tek seferlik).

İçerik çalışma ağacından değil `git show <commit>:<yol>` ile alınır. Kapsam: src/kitedock/**/*.py, src/kitedock/data/*.json,
tools/kite_*.py (DESIGN_D 1: paket algoritma kodu yazmaz)."""
import fnmatch
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "package"))
from kite_judge import manifest  # noqa: E402

COMMIT = "496b3b6"
PATTERNS = ("src/kitedock/*.py", "src/kitedock/**/*.py", "src/kitedock/data/*.json", "tools/kite_*.py")


def _git(*args, binary=False):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True, env=env).stdout
    return out if binary else out.decode()


def main():
    paths = [p for p in _git("ls-tree", "-r", "--name-only", COMMIT).splitlines()
             if any(fnmatch.fnmatch(p, pat) for pat in PATTERNS)]
    paths = [p for p in paths if not (p.startswith("tools/") and "/" in p[len("tools/"):])]
    entries = [dict(path=p, sha256=hashlib.sha256(_git("show", f"{COMMIT}:{p}", binary=True)).hexdigest()) for p in paths]
    manifest.write(ROOT / "package/ALGO_FREEZE.json", entries, commit=COMMIT,
                   note="Plan 6 Görev 1: paket bu dosyaları değiştirmez (test_algo_files_unchanged)")
    print(len(entries), "dosya")


if __name__ == "__main__":
    main()
