"""Extract unmodified assay/document metadata from the frozen ChEMBL 37 SQLite database."""
import argparse
import csv
import gzip
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path


def fetch(conn, sql, identifiers):
    ordered = sorted(set(identifiers))
    for start in range(0, len(ordered), 500):
        batch = ordered[start:start + 500]
        for record in conn.execute(sql.format(",".join("?" for _ in batch)), batch):
            yield dict(record)


def main():
    here = Path(__file__).resolve().parent
    default_series = here.parents[1] / "data" / "series.csv.gz"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--series",
        "--manifest",
        dest="manifest",
        type=Path,
        default=default_series,
        help="Path to SP_Bench data/series.csv.gz (or a compatible manifest with v2_direct=1).",
    )
    ap.add_argument(
        "--db",
        type=Path,
        required=True,
        help="Path to the local ChEMBL 37 SQLite database (chembl_37.db).",
    )
    args = ap.parse_args()
    with gzip.open(args.manifest, "rt", encoding="utf-8-sig", newline="") as stream:
        selected = [row for row in csv.DictReader(stream) if row.get("v2_direct", "1") == "1"]
    sql_a = """select a.chembl_id as native_assay_id, d.chembl_id as native_assay_document,
      a.src_assay_id, a.src_id, s.src_short_name, s.src_description, s.src_url,
      s.src_comment, a.description as assay_description, a.assay_type, a.assay_organism,
      a.assay_tax_id, a.assay_tissue, a.assay_cell_type, a.assay_subcellular_fraction,
      a.assay_test_type, a.assay_category, a.bao_format, a.assay_strain, a.variant_id,
      v.mutation as variant_mutation, v.accession as variant_accession, a.aidx
      from assays a left join docs d on d.doc_id=a.doc_id
      left join source s on s.src_id=a.src_id left join variant_sequences v on v.variant_id=a.variant_id
      where a.chembl_id in ({})"""
    sql_d = """select d.chembl_id as document, d.pubmed_id, d.doi as native_document_doi,
      d.patent_id, d.title, d.authors, d.journal, d.year, d.doc_type,
      d.contact as document_contact, s.src_description as document_source
      from docs d left join source s on s.src_id=d.src_id where d.chembl_id in ({})"""
    with closing(sqlite3.connect(args.db.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        assays = {x["native_assay_id"]:x for x in fetch(conn, sql_a,
                                                        [x["source_assay"] for x in selected])}
        docs = {x["document"]:x for x in fetch(conn, sql_d, [x["document"] for x in selected])}
    assert len(selected) == 419 and len(assays) == 419 and len(docs) == 351
    with gzip.open(here / "native-chembl-assay-documents.csv.gz","wt",encoding="utf-8",
                   newline="") as output:
        fields = ["series_id", *next(iter(assays.values())), *next(iter(docs.values()))]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in selected:
            writer.writerow(dict(series_id=row["series_id"], **assays[row["source_assay"]],
                                 **docs[row["document"]]))
    print(len(selected), len(assays), len(docs), Counter(x["src_short_name"] for x in assays.values()))


if __name__ == "__main__":
    main()
