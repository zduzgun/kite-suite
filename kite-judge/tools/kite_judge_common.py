"""Plan 5 (havuz hakemi) ortak yardımcıları: yollar, tohumlar, jsonl, hazırlanmış PDBbind vakası yükleme, SHA listesi,
PDBbind arşivlerini açma. Yalnız standart kütüphane ve `kitedock.errors` (stdlib): `lipdock_wsl` ortamında da içe aktarılır.
Büyük veri `~/kite_wsl/judge/<çalışma>/`, özetler `artifacts/<UTC>_judge_<ad>/` (docs/DESIGN_C.md 8).
"""
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from kitedock.errors import KiteError

ROOT = Path(__file__).resolve().parents[1]
JUDGE_ROOT = Path.home() / "kite_wsl" / "judge"
PDBBIND = JUDGE_ROOT / "pdbbind"
PDBBIND_SRC = ROOT.parent / "PDBbind v2020.R1"
PL_SHA = "715e50e697356105f6b6dfaffc6ea4034ebadf574b3c06741757d78320d0016b"      # DESIGN_C 3.1
INDEX_SHA = "6b7a661354190a6f1458c479c2655ad64d0b791693cb5df607aceb8dbc52467b"   # DESIGN_C 3.1
N_COMPLEXES = 19037                                                              # PDBbind v2020 README

POOL_SEED = 20260926
SAMPLE_SEED = 20261007
FOLD_SEED = 20261010
LGB_SEED = 20261011
N_KITE, N_VINA = 9, 5
SUCCESS_A = 2.0
TUNE_SEEDS = (20260926, 20260927, 20260928)


# ---------------- dosya yardımcıları ----------------
def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} var; üstüne yazma yok")
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_ids(path):
    """Satır satır yazılan jsonl'deki kimlikler (yeniden başlatmada atlanacaklar)."""
    path = Path(path)
    return {r["id"] for r in read_jsonl(path)} if path.exists() else set()


def rehome(path, old_home):
    """Dondurmada kaydedilmiş mutlak yolu bu makinenin ev dizinine taşır (TRUBA: ev dizini farklı, düzen aynı)."""
    path, old_home = str(path), str(old_home).rstrip("/")
    home = str(Path.home())
    if old_home and old_home != home and (path == old_home or path.startswith(old_home + "/")):
        return Path(home + path[len(old_home):])
    return Path(path)


def merge_jsonl(parts, out):
    """Parça dosyalarını (dizi işi çıktıları) tek dosyada birleştirir; aynı kimlik bir kez (ilk görülen). Sayı döner."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} var; üstüne yazma yok")
    seen, rows = set(), []
    for part in sorted(Path(x) for x in parts):
        for r in read_jsonl(part):
            key = (r["id"], r.get("seed"))
            if key not in seen:
                seen.add(key)
                rows.append(r)
    write_jsonl(out, rows)
    return len(rows)


def sha_list(root, out):
    """root altındaki bütün dosyaların (göreli yol sırasıyla) `sha256  yol` satırları; sayısı döner."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    with Path(out).open("w", encoding="utf-8") as f:
        for p in files:
            f.write(f"{sha256_file(p)}  {p.relative_to(root).as_posix()}\n")
    return len(files)


def new_study(name, out="artifacts"):
    """artifacts/<UTC>_judge_<ad>/ (kite_dev.new_study ile aynı mantık; kite_dev içe aktarılmaz)."""
    art = (ROOT / out if not Path(out).is_absolute() else Path(out)).resolve()
    if art != (ROOT / "artifacts").resolve():
        raise ValueError("--out artifacts olmalı (çalışma klasörü artifacts/<UTC damga>_<ad>/)")
    study = art / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_judge_{name}"
    study.mkdir(parents=True, exist_ok=False)
    return study


def judge_dir(study):
    d = JUDGE_ROOT / Path(study).name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_judge_case(cases_dir, ident):
    """Hazırlanmış PDBbind vakası (evalkit.load_case ile aynı anahtarlar). Hazırlanmamışsa E_NOT_PREPARED."""
    d = Path(cases_dir) / ident
    result = json.loads((d / "result.json").read_text(encoding="utf-8"))
    if not str(result.get("status", "")).startswith("prepared_"):
        raise KiteError("E_NOT_PREPARED", f"{ident}: durum {result.get('status')!r}")
    box = result["box"]
    return dict(id=ident, dir=d, query_sdf=d / "query.sdf", query_pdbqt=d / "query.pdbqt",
                receptor=d / "receptor.pdbqt", reference=d / "reference_ligand.sdf",
                box={"center_A": [float(v) for v in box["center_A"]], "size_A": [float(v) for v in box["size_A"]]})


# ---------------- PDBbind ----------------
def extract_pdbbind():
    """SHA doğrular, P-L/ ve index/ yoksa PDBBIND altına açar, extract.json yazar ve döner."""
    PDBBIND.mkdir(parents=True, exist_ok=True)
    meta = PDBBIND / "extract.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))
    shas = {}
    for name, want in (("P-L.tar.gz", PL_SHA), ("index.tar.gz", INDEX_SHA)):
        got = sha256_file(PDBBIND_SRC / name)
        if got != want:
            raise KiteError("E_SHA", f"{name}: {got} != {want}")
        shas[name] = got
    for name in ("P-L.tar.gz", "index.tar.gz"):
        with tarfile.open(PDBBIND_SRC / name, "r:gz") as t:
            t.extractall(PDBBIND, filter="data")
    n = sum(1 for p in (PDBBIND / "P-L").glob("*/*") if p.is_dir())
    out = dict(sha256=shas, n_complexes=n, extracted_utc=datetime.now(timezone.utc).isoformat(),
               index=sorted(p.name for p in (PDBBIND / "index").iterdir()))
    meta.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
