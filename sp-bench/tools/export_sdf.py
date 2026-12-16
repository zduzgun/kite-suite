import argparse, contextlib, csv, gzip, os, sqlite3, tempfile
from pathlib import Path
SQL = "SELECT molfile FROM compound_structures WHERE standard_inchi_key = ? LIMIT 2"

def main() -> None:
    p = argparse.ArgumentParser()
    for name in ("db", "csv_gz", "out_sdf_gz"):
        p.add_argument(name, type=Path)
    db, csv_gz, out = vars(p.parse_args()).values()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with contextlib.closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as con, \
             gzip.open(csv_gz, "rt", encoding="utf-8-sig", newline="") as src, \
             gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as dst:
            reader = csv.DictReader(src)
            if not reader.fieldnames or "inchi_key" not in reader.fieldnames:
                raise ValueError("Missing inchi_key column")
            for row in reader:
                key = (row["inchi_key"] or "").strip()
                rows = con.execute(SQL, (key,)).fetchall() if key and "\n" not in key and "\r" not in key else []
                if len(rows) != 1 or not isinstance(rows[0][0], str):
                    raise ValueError(f"Bad or missing molfile for {key!r} (rows={len(rows)})")
                body = rows[0][0].rstrip("\r\n")
                if body.rsplit("\n", 1)[-1].rsplit("\r", 1)[-1] != "M  END":
                    raise ValueError(f"Molfile does not end with M  END: {key}")
                dst.write(f"{body}\n> <INCHI_KEY>\n{key}\n\n$$$$\n")
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
if __name__ == "__main__":
    main()
