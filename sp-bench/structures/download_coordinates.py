"""Fetch the frozen witness coordinate set and the wwPDB CCD from public archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request


ROOT = Path(__file__).resolve().parent
CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"


def source_urls(pdb):
    if pdb == "CCD":
        return [CCD_URL]
    pid = pdb.lower()
    return [f"https://files.rcsb.org/download/{pdb}.cif.gz",
            f"https://files.wwpdb.org/pub/pdb/data/structures/divided/mmCIF/{pid[1:3]}/{pid}.cif.gz"]


def sha(path, decompressed=False):
    reader = gzip.open if decompressed else open
    digest = hashlib.sha256()
    with reader(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def retrieve(pdb):
    is_ccd = pdb == "CCD"
    dest = ROOT / ("ccd/components.cif.gz" if is_ccd else f"mmcif/{pdb}.cif.gz")
    receipt = ROOT / "download-receipts" / f"{pdb}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and receipt.is_file():
        row = json.loads(receipt.read_text(encoding="utf8"))
        if sha(dest) == row["sha256_gzip"]:
            return row
    temp = dest.with_suffix(".part")
    urls = source_urls(pdb)
    for attempt in range(5):
        url = urls[attempt % len(urls)]
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SPBench-structure-inventory/1.0"})
            with urllib.request.urlopen(req, timeout=80) as response, temp.open("wb") as out:
                headers = response.headers
                resolved = response.geturl()
                shutil.copyfileobj(response, out, length=1024 * 1024)
            with gzip.open(temp, "rb") as file:
                first = file.readline().strip().decode("ascii")
                if not first.lower().startswith("data_") or (not is_ccd and first[5:].upper()!=pdb):
                    raise ValueError(f"Unexpected mmCIF data-block header {first!r}")
            row = dict(id=pdb, file=dest.relative_to(ROOT).as_posix(), bytes=temp.stat().st_size,
                       sha256_gzip=sha(temp), sha256_decompressed=sha(temp, True), source_url=resolved,
                       last_modified=headers.get("Last-Modified", ""), etag=headers.get("ETag", ""),
                       obtained_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            temp.replace(dest)
            receipt.write_text(json.dumps(row, indent=2)+"\n", encoding="utf8")
            return row
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"{pdb} {url}: {exc}") from exc
            time.sleep(min(2**attempt, 8))


def write_csv(path, rows):
    temp = path.with_suffix(".part")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="Path to SP_Bench data/series.csv.gz or frozen manifest")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    with gzip.open(args.manifest, "rt", encoding="utf-8-sig", newline="") as file:
        pdbs = sorted({r["xray_pdb"].upper() for r in csv.DictReader(file) if r.get("v2_direct", "1") == "1"})
    rows = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(retrieve, pdb): pdb for pdb in ["CCD"] + pdbs}
        for job in as_completed(jobs):
            pdb = jobs[job]
            try:
                rows[pdb] = job.result()
            except Exception as exc:
                errors[pdb] = str(exc)
            if (len(rows)+len(errors)) % 50 == 0:
                print(f"Fetched and hashed {len(rows)}/{len(jobs)}, errors {len(errors)}", flush=True)
    if errors:
        raise RuntimeError(json.dumps(errors))
    write_csv(ROOT/"coordinate-sha256.csv", [rows[p] for p in pdbs])
    write_csv(ROOT/"ccd"/"dictionary-sha256.csv", [rows["CCD"]])
    print(f"Verified {len(pdbs)} PDB files and the CCD archive", flush=True)


if __name__ == "__main__":
    main()
