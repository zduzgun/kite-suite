"""Assign only supported testing-group provenance to each indexed ChEMBL experiment."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def rows(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8-sig", newline="") as h:
        yield from csv.DictReader(h)


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", type=Path, default=root / "data" / "series.csv.gz",
                    help="Path to SP_Bench data/series.csv.gz (or a manifest with v2_direct=1).")
    ap.add_argument("--affinities", type=Path, default=root / "data" / "affinities.csv.gz",
                    help="Path to SP_Bench data/affinities.csv.gz.")
    ap.add_argument("--reviewed-series", type=Path, default=None,
                    help="Optional externally reviewed series table (CSV with columns: series, scope, doi, accession, endpoint, lab, source).")
    ap.add_argument("--reviewed-ligands", type=Path, default=None,
                    help="Optional externally reviewed ligand table (CSV with columns: series, inchi_key, activity_nM).")
    args = ap.parse_args()

    native = {r["series_id"]: r for r in rows(here / "native-chembl-assay-documents.csv.gz")}
    labels = defaultdict(dict)
    for r in rows(args.affinities):
        labels[r["series_id"]][r["inchi_key"]] = float(r["median_pK"])

    by_source = defaultdict(list)
    reviewed = {}
    lookup = defaultdict(dict)
    if args.reviewed_series and args.reviewed_ligands:
        reviewed = {
            r["series"]: r
            for r in rows(args.reviewed_series)
            if r.get("scope", "primary") in ("primary", "historical", "ana", "tarihsel")
        }
        for r in rows(args.reviewed_ligands):
            if r["series"] in reviewed:
                lookup[r["series"]][r["inchi_key"]] = 9 - math.log10(float(r["activity_nM"]))
        for sid, r in reviewed.items():
            if r["doi"]:
                by_source[r["doi"].lower(), r["accession"], r["endpoint"]].append(sid)

    records = []
    nk = defaultdict(set)
    ns = Counter()
    for r in rows(args.series):
        if r.get("v2_direct", "1") != "1":
            continue
        g=r["series_id"];meta=native[g]; doi=r["doi"].lower()
        evidence="source_document_and_assay"; lab="";url=r["source_url"]; note="Physical measurement site not assigned."
        if doi.lower()=="10.6019/chembl5442175" and "pdsp secondary binding" in meta["title"].lower():
            evidence="named_program_in_source";lab="NIMH Psychoactive Drug Screening Program";url=r["source_url"];note="Source collection explicitly names the program; physical site for each experiment is unverified."
        matched=[]
        for sid in by_source.get((doi,r["accession"],r["endpoint"]),[]):
            y=lookup[sid];keys=labels[g];common=keys.keys()&y.keys()
            if len(common)>=5 and len(common)==len(keys) and all(abs(keys[k]-y[k])<1e-6 for k in common):
                matched.append(sid)
        if evidence=="source_document_and_assay" and len({reviewed[s]["lab"] for s in matched})==1:
            lab=reviewed[matched[0]]["lab"];url=reviewed[matched[0]]["source"]
            evidence="matched_reviewed_series";note="All selected ligand identities and numeric labels matched reviewed same-publication, target and endpoint series; consult that original report for facility evidence."
        records.append((g,r["source_assay"],r["document"],r["doi"],meta["pubmed_id"],r["accession"],r["endpoint"],r["n"],evidence,lab,note,url,r["assay_url"],"|".join(matched),meta["title"],meta["src_description"]))
        nk[evidence].update(labels[g]);ns[evidence]+=1
    with gzip.open(here/"assay-laboratory-evidence.csv.gz","wt",encoding="utf-8-sig",newline="") as h:
        w=csv.writer(h);w.writerow("series_id assay document doi pmid accession endpoint ligands evidence laboratory interpretation source_url assay_url matched_curated_series title registry_source".split());w.writerows(records)
    k=set().union(*(v for e,v in nk.items() if e!="source_document_and_assay"))
    out=dict(series=len(records),series_with_group_or_program=sum(v for n,v in ns.items() if n!="source_document_and_assay"),unique_ligands_with_group_or_program=len(k),groups={e:{"series":n,"distinct_ligands":len(nk[e])} for e,n in ns.items()})
    (here/"summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8");print(out)
if __name__=="__main__":main()
