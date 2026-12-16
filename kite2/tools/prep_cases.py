"""BENCH_F hazırlık hattıyla vaka hazırlığı (Plan 4 Görev 1; eval_venv ya da herhangi bir Python 3.11+, yalnız stdlib).

Hazırlık, BENCH_F girdilerini üreten koddur: `kite-judge-v2.0.0` etiketindeki `kite_judge.prep_user` (PDBFixer, OpenMM,
Meeko; `tools/wsl/setup_prep_env.sh` ile kurulan `prep_venv`). `--box-ligand` ligandın kendisiyken çıktı PDBbind
hazırlığı `prepare_judge_case` ile bayt düzeyinde aynıdır (prep_user belge dizesi). Vaka başına ayrı süreç, 900 s
zaman aşımı, tek iş parçacığı. Çıktı KITE2 vaka düzeninde (`data/bench_f/inputs/<ID>` ile aynı adlar):
  <out>/cases/<ID>/kristal_ligand.sdf, reseptor_hazirlanmis.pdb, docking_girdileri/{receptor.pdbqt, query.sdf,
  query.pdbqt, box.json, prep.json}; ham hazırlık klasörü <out>/raw/<ID>; kayıtlar <out>/records.jsonl.
Kayıtlı vaka atlanır (sürdürme). Başarısız vaka nedeniyle kayda geçer.

CCD önbelleği: hazırlık reseptördeki şablon dışı kalıntıların grafını RCSB CCD dosyalarından alır
(files.rcsb.org/ligands/download/<KOD>.cif; kullanıcı onayı 22.10.2026). `ccd` alt komutu protein dosyalarındaki
standart dışı kalıntı adlarını önceden indirir (geçici dosya ve yeniden adlandırma; paralel hazırlıkta yarım dosya
okunmaz) ve SHA256'ları yazar.

  prep_cases.py ccd --manifest M.tsv --cache DIR --out ccd.json
  prep_cases.py run --manifest M.tsv --out DIR --cache DIR [--workers N]
  prep_cases.py equiv --out DIR --ref data/bench_f/inputs --ids ID... > equiv.json
M.tsv: başlıklı, sekme ayrımlı `id protein ligand`.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENVROOT = Path(os.environ.get("ENVROOT", Path.home() / "kite2_wsl"))
CODE = ENVROOT / "package/kite_judge_2.0.0"
PREP_PY = ENVROOT / "prep_venv/bin/python"
TIMEOUT_S = 900
CCD_URL = "https://files.rcsb.org/ligands/download/{}.cif"
STANDARD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
            "SER", "THR", "TRP", "TYR", "VAL", "HOH", "WAT", "DOD"}
OUT_FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "box.json", "prep.json")


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def residue_names(pdb: Path) -> set:
    names = set()
    with pdb.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                names.add(line[17:20].strip())
    return names - STANDARD - {""}


def fetch_ccd(code: str, cache: Path) -> dict:
    path = cache / f"{code}.cif"
    if path.exists():
        return dict(code=code, status="cached", sha256=sha256(path))
    tmp = cache / f".{code}.cif.{os.getpid()}.tmp"
    try:
        data = urllib.request.urlopen(CCD_URL.format(code), timeout=30).read()
    except urllib.error.HTTPError as e:
        return dict(code=code, status=f"http_{e.code}")
    except (urllib.error.URLError, TimeoutError) as e:
        return dict(code=code, status=f"error: {e}")
    tmp.write_bytes(data)
    tmp.replace(path)
    return dict(code=code, status="downloaded", sha256=sha256(path))


def cmd_ccd(a) -> int:
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    codes = set()
    for r in read_manifest(a.manifest):
        codes |= residue_names(Path(r["protein"]))
    res = [fetch_ccd(c, cache) for c in sorted(codes)]
    out = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_codes=len(codes),
               statuses={s: sum(r["status"] == s for r in res) for s in sorted({r["status"] for r in res})},
               files=res)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["statuses"]))
    return 0


def prep_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP")}
    env.update(KITE_LIPDOCK_ROOT=str(CODE / "package/vendor/lipdock_prep"),
               PYTHONPATH=f"{CODE}/src:{CODE}/tools:{CODE}/package",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def prepare_one(r: dict, out: Path, cache: Path) -> dict:
    ident = r["id"]
    raw, case = out / "raw" / ident, out / "cases" / ident
    rec = dict(id=ident, protein=r["protein"], ligand=r["ligand"],
               input_sha256={"protein": sha256(r["protein"]), "ligand": sha256(r["ligand"])})
    if raw.exists():  # kaydı olmayan yarım deneme silinmez, kenara alınır (kayıtlı vakalar çağrılmaz)
        raw.rename(raw.with_name(f"{ident}.yarim_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"))
    cmd = [str(PREP_PY), "-B", "-m", "kite_judge.prep_user", "--protein", r["protein"], "--ligand", r["ligand"],
           "--box-ligand", r["ligand"], "--folder", str(raw), "--ccd-cache", str(cache)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, env=prep_env(), cwd=str(out), capture_output=True, text=True, timeout=TIMEOUT_S)
        rc, log = p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        rc, log = 124, "E_TIMEOUT"
    rec.update(exit_code=rc, wall_s=round(time.perf_counter() - t0, 2), log_tail=log[-500:])
    pj = raw / "prep.json"
    prep = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else {}
    rec.update(prep_status=prep.get("status"), stage=prep.get("stage"), reason=prep.get("reason"))
    ok = rc == 0 and str(prep.get("status", "")).startswith("prepared_")
    rec["status"] = "ok" if ok else "E_PREP"
    if ok:
        (case / "docking_girdileri").mkdir(parents=True, exist_ok=True)
        for name in OUT_FILES:
            shutil.copyfile(raw / name, case / "docking_girdileri" / name)
        shutil.copyfile(raw / "repaired.pdb", case / "reseptor_hazirlanmis.pdb")
        shutil.copyfile(r["ligand"], case / "kristal_ligand.sdf")
        rec["outputs_sha256"] = {str(q.relative_to(case)): sha256(q) for q in sorted(case.rglob("*")) if q.is_file()}
    return rec


def cmd_run(a) -> int:
    out, cache = Path(a.out), Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if not PREP_PY.is_file() or not (CODE / "package/kite_judge/prep_user.py").is_file():
        raise SystemExit("E_PREP_ENV: tools/wsl/setup_prep_env.sh")
    recs_path = out / "records.jsonl"
    done = set()
    if recs_path.exists():
        done = {json.loads(l)["id"] for l in recs_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in read_manifest(a.manifest) if r["id"] not in done]
    print(f"vaka {len(todo)} (kayıtlı {len(done)})", flush=True)
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, recs_path.open("a", encoding="utf-8") as f:
        for rec in ex.map(lambda r: prepare_one(r, out, cache), todo):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 100 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {time.strftime('%H:%M:%S')}", flush=True)
    return 0


def _strip_remark_date(path: Path) -> bytes:
    # PDBFixer/OpenMM ilk satıra yazım tarihini koyar ("REMARK   1 CREATED WITH OPENMM 8.6.1, <tarih>").
    lines = path.read_bytes().split(b"\n")
    return b"\n".join(l for l in lines if not l.startswith(b"REMARK   1 CREATED WITH OPENMM"))


def cmd_equiv(a) -> int:
    out, ref = Path(a.out), Path(a.ref)
    rows = []
    for ident in a.ids:
        case, base = out / "cases" / ident, ref / ident
        diff = []
        if not case.is_dir():
            rows.append(dict(id=ident, equal=False, diff=["E_NO_CASE"]))
            continue
        for name in OUT_FILES:
            x, y = case / "docking_girdileri" / name, base / "docking_girdileri" / name
            if name == "prep.json":
                jx, jy = (json.loads(p.read_text(encoding="utf-8")) for p in (x, y))
                keys = sorted(k for k in set(jx) | set(jy) if k not in ("seconds", "trace") and jx.get(k) != jy.get(k))
                if keys:
                    diff.append(f"prep.json:{','.join(keys)}")
            elif sha256(x) != sha256(y):
                diff.append(name)
        if _strip_remark_date(case / "reseptor_hazirlanmis.pdb") != _strip_remark_date(base / "reseptor_hazirlanmis.pdb"):
            diff.append("reseptor_hazirlanmis.pdb")
        if sha256(case / "kristal_ligand.sdf") != sha256(base / "kristal_ligand.sdf"):
            diff.append("kristal_ligand.sdf")
        rows.append(dict(id=ident, equal=not diff, diff=diff))
    res = dict(n=len(rows), n_equal=sum(r["equal"] for r in rows), passed=all(r["equal"] for r in rows),
               rule="docking_girdileri bayt eşit (prep.json: seconds ve trace dışında alan eşit); "
                    "reseptor_hazirlanmis.pdb OpenMM tarih satırı dışında bayt eşit; kristal_ligand.sdf bayt eşit",
               cases=rows)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["passed"] else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("ccd")
    c.add_argument("--manifest", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    e = sub.add_parser("equiv")
    e.add_argument("--out", required=True)
    e.add_argument("--ref", required=True)
    e.add_argument("--ids", nargs="+", required=True)
    a = ap.parse_args(argv)
    return {"ccd": cmd_ccd, "run": cmd_run, "equiv": cmd_equiv}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
