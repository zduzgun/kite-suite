"""Join ChEMBL document years, subset tags, 3D contact counts, and full laboratory/institution provenance for the offline SP_Bench catalogue."""
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path
from score import load_scope_exclusions

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LAB = ROOT / "provenance/laboratories"


def rows(path: Path):
    with gzip.open(path, "rt", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def index(path: Path):
    data = rows(path)
    indexed = {r["series_id"]: r for r in data}
    if len(indexed) != len(data):
        raise ValueError(f"Duplicate series IDs in {path.name}")
    return indexed


def publication_year(metadata):
    year = metadata["year"].strip()
    if year.isdigit() and 1800 <= int(year) <= 2100:
        kind = metadata["doc_type"].strip().upper()
        if kind in ("PUBLICATION", "PATENT"):
            return int(year), "ChEMBL original document year"
        return None, "ChEMBL date for non-publication source"
    return None, "Publication year unavailable"


def parse_resolution(raw: str):
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return round(float(text), 2)
    except ValueError:
        return None


def write_reproducible_gzip_csv(path: Path, fieldnames, records):
    tmp = path.with_suffix(".gz.tmp")
    with tmp.open("wb") as raw_fh:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_fh,
            compresslevel=9,
            mtime=0,
        ) as gz_fh:
            with io.TextIOWrapper(gz_fh, encoding="utf-8", newline="") as text_fh:
                writer = csv.DictWriter(text_fh, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
    tmp.replace(path)


def main():
    series = index(ROOT / "data/series.csv.gz")
    native = index(LAB / "native-chembl-assay-documents.csv.gz")
    groups = index(LAB / "assay-laboratory-evidence.csv.gz")
    assert set(series) == set(native) == set(groups)
    excluded = load_scope_exclusions(ROOT)
    pairs_manifest = ROOT / "provenance/active-scope-pairs.csv.gz"
    active_pair_counts = Counter()
    docking_pdb_by_sid = {}
    if pairs_manifest.is_file():
        for pr in rows(pairs_manifest):
            sid = pr["series_id"].strip()
            active_pair_counts[sid] += 1
            if pr.get("docking_pdb", "").strip():
                docking_pdb_by_sid[sid] = pr["docking_pdb"].strip()
        assert set(series) == set(active_pair_counts), "data/series.csv.gz does not match active-scope-pairs.csv.gz"

    records = []
    for sid, r in series.items():
        if sid in excluded:
            continue
        if active_pair_counts:
            assert int(r["n"]) == active_pair_counts[sid], f"Series {sid} n mismatch vs active-scope-pairs"
        m, l = native[sid], groups[sid]
        assert m["native_assay_id"] == l["assay"] == r["source_assay"]
        assert m["document"] == l["document"] == r["document"]
        year, basis = publication_year(m)
        records.append(
            dict(
                id=sid,
                title=m["title"],
                year=year,
                yearBasis=basis,
                documentType=m["doc_type"],
                assay=r["source_assay"],
                endpoint=r["endpoint"],
                ligandCount=int(r["n"]),
                congeneric=r["congeneric"] == "1",
                spans100Fold=r["spans_100_fold"] == "1",
                smallDescriptive=r["small_descriptive"] == "1",
                exp3dCount=int(r.get("experimental_3d_ligand_count", "0") or 0),
                accession=r["accession"],
                target=r["protein"],
                species=r["species"],
                pdb=r["xray_pdb"],
                dockingPdb=docking_pdb_by_sid.get(sid, ""),
                resolution=parse_resolution(r.get("resolution_A", "")),
                attributionTier=l["attribution_tier"],
                group=l["laboratory"],
                groupEvidence=l["evidence"],
                rawAffiliation=l["raw_affiliation"],
                country=l["institution_country"],
                authors=m["authors"],
                journal=m["journal"],
                doi=r["doi"],
                pmid=m["pubmed_id"],
                patent=m["patent_id"],
                document=r["document"],
                sourceUrl=r["source_url"],
                assayUrl=r["assay_url"],
            )
        )

    records.sort(key=lambda r: (r["year"] is None, -(r["year"] or 0), r["assay"], r["id"]))
    years = Counter(r["year"] for r in records)
    direct_cnt = sum(1 for r in records if r["attributionTier"] == "direct_measurement_evidence")
    source_cnt = sum(1 for r in records if r["attributionTier"] == "source_institution_evidence")
    unique_groups = len({r["group"] for r in records if r["group"]})

    data = dict(
        counts=dict(
            series=len(records),
            ligands=len(rows(ROOT / "data/ligands.csv.gz")),
            records=sum(r["ligandCount"] for r in records),
            proteins=len({r["accession"] for r in records}),
            congeneric=sum(1 for r in records if r["congeneric"]),
            spans100Fold=sum(1 for r in records if r["spans100Fold"]),
            smallDescriptive=sum(1 for r in records if r["smallDescriptive"]),
            exp3dSeries=sum(1 for r in records if r["exp3dCount"] > 0),
            yearKnown=len(records) - years[None],
            yearUnknown=years[None],
            groupKnown=sum(bool(r["group"]) for r in records),
            directGroupCount=direct_cnt,
            sourceInstCount=source_cnt,
            uniqueGroups=unique_groups,
        ),
        years=[
            dict(year=y, series=n)
            for y, n in sorted(years.items(), key=lambda x: (x[0] is None, -(x[0] or 0)))
        ],
        series=records,
    )

    assert data["counts"]["series"] == 419
    assert data["counts"]["ligands"] == 5959
    assert data["counts"]["records"] == 6796
    assert data["counts"]["proteins"] == 158
    assert data["counts"]["groupKnown"] == 419
    assert data["counts"]["directGroupCount"] == 14
    assert data["counts"]["sourceInstCount"] == 405
    assert data["counts"]["uniqueGroups"] == 148
    assert data["counts"]["congeneric"] == 242
    assert data["counts"]["spans100Fold"] == 268
    assert data["counts"]["smallDescriptive"] == 153
    assert data["counts"]["exp3dSeries"] == 419

    DOCS.mkdir(exist_ok=True)
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (DOCS / "series-data.js").write_text(
        "window.SP_BENCH_DATA = " + js + ";\n", encoding="utf-8", newline="\n"
    )

    csv_records = []
    for r in records:
        row_out = dict(r)
        row_out["congeneric"] = "1" if r["congeneric"] else "0"
        row_out["spans100Fold"] = "1" if r["spans100Fold"] else "0"
        row_out["smallDescriptive"] = "1" if r["smallDescriptive"] else "0"
        row_out["year"] = "" if r["year"] is None else str(r["year"])
        row_out["resolution"] = "" if r["resolution"] is None else f"{r['resolution']:.2f}"
        csv_records.append(row_out)

    write_reproducible_gzip_csv(
        DOCS / "series-catalog.csv.gz",
        list(csv_records[0].keys()),
        csv_records,
    )
    print(json.dumps(data["counts"], ensure_ascii=False))
    print("Years", min(y for y in years if y), max(y for y in years if y))


if __name__ == "__main__":
    main()
