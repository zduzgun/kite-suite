"""Find exact measured-ligand and target co-occurrences across target-matched X-ray entries."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request

def rows(path, delimiter=",", skip_comments=False):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8-sig",newline="") as file:
        lines=(line for line in file if not line.startswith("#")) if skip_comments else file
        yield from csv.DictReader(lines,delimiter=delimiter)

def archive_index(source):
    filters=source/"affinity-benchmark-filters"
    direct={r["series_id"]:r["accession"] for r in rows(filters/"v2-assay-manifest.csv.gz") if r["v2_direct"]=="1"}
    observed=defaultdict(lambda:defaultdict(set))
    for r in rows(filters/"v2-direct-ligand-series.csv.gz"):
        observed[direct[r["series_id"]]][r["inchi_key"]].add(r["series_id"])
    taxa={r["witness_uniprot"]:r["assay_tax_id"] for r in rows(source/"xray-5/genis-arsiv/hedef-taksonomisi.csv") if r["status"]=="verified"}
    sifts=source/"xray-5/neon/sources"
    with gzip.open(sifts/"entries.idx.gz","rt",encoding="utf8",errors="replace") as f:
        xray={s[0].upper() for line in f if len(s:=line.rstrip().split("\t"))>=8 and "X-RAY DIFFRACTION" in (m.strip() for m in s[-1].split(","))}
    pcs=defaultdict(set)
    for r in rows(sifts/"uniprot_segments_observed.tsv.gz","\t",True):
        p,c,a=r["PDB"].upper(),r["CHAIN"],r["SP_PRIMARY"]
        if p in xray and a in observed:
            pcs[p,c].add(a)
    relevant=defaultdict(lambda:defaultdict(set))
    for r in rows(sifts/"pdb_chain_taxonomy.tsv.gz","\t",True):
        p,c=r["PDB"].upper(),r["CHAIN"]
        for a in pcs.get((p,c),()):
            if taxa[a]==r["TAX_ID"]:
                relevant[p][a].add(c)
    return observed,relevant

def batch(ids,cache):
    api="https://data.rcsb.org/graphql"
    path=cache/(hashlib.sha256("|".join(ids).encode()).hexdigest()+".json")
    query='{entries(entry_ids:'+json.dumps(ids,separators=(",",":"))+'){rcsb_id nonpolymer_entities{nonpolymer_comp{chem_comp{id} rcsb_chem_comp_descriptor{InChIKey}}}}}'
    if not path.is_file():
        url=api+"?"+urllib.parse.urlencode({"query":query})
        for i in range(5):
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"SP-Bench-scientific-research/1.0","Accept-Encoding":"gzip"})
                with urllib.request.urlopen(req,timeout=45) as response:
                    raw=response.read()
                    if response.headers.get("Content-Encoding")=="gzip":
                        raw=gzip.decompress(raw)
                data=json.loads(raw)
                if "errors" in data or not isinstance(data.get("data",{}).get("entries"),list):
                    raise ValueError(str(data)[:400])
                temp=path.with_suffix(".part")
                temp.write_bytes(raw)
                temp.replace(path)
                break
            except Exception:
                if i==4:raise
                time.sleep(2**(i+1))
    return json.loads(path.read_bytes())["data"]["entries"]

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("literature",type=Path)
    ap.add_argument("--cache",type=Path,default=Path(tempfile.gettempdir())/"sp-bench-rcsb-entries-20261201")
    args=ap.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    observed,relevant=archive_index(args.literature)
    ids=sorted(relevant); print("Target-matched X-ray entries",len(ids),flush=True)
    matched=[]
    seen=set()
    unresolved_cc=set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(batch,ids[i:i+75],args.cache) for i in range(0,len(ids),75)]
        for job in as_completed(jobs):
            for entry in job.result():
                if entry is None:continue
                pdb=entry["rcsb_id"]
                seen.add(pdb)
                chemicals=set()
                for entity in entry["nonpolymer_entities"] or []:
                    c=entity["nonpolymer_comp"] or {}
                    code=(c.get("chem_comp") or {}).get("id","")
                    key=(c.get("rcsb_chem_comp_descriptor") or {}).get("InChIKey","")
                    if code and key:chemicals.add((code,key))
                    elif code:unresolved_cc.add(code)
                for accession,chains in relevant[pdb].items():
                    for code,key in chemicals:
                        if key in observed[accession]:
                            groups=observed[accession][key]
                            matched.append((accession,key,pdb,code,"|".join(sorted(chains)),"|".join(sorted(groups))))
    dest=Path(__file__).resolve().parent
    with gzip.open(dest/"entry-matches.csv.gz","wt",encoding="utf-8",newline="") as out:
        w=csv.writer(out);w.writerow(("uniprot_accession","full_inchi_key","pdb_id","nonpolymer_ccd","target_author_chains","matching_series_ids"))
        w.writerows(sorted(matched))
    stats=dict(xray_entry_ids_in_sifts=len(ids),entries_returned=len(seen),entries_missing=sorted(set(ids)-seen),
               candidate_accessions=len(observed),matching_accessions=len({r[0] for r in matched}),
               matching_full_inchi_keys=len({r[1] for r in matched}),matching_accession_ligand_pairs=len({r[:2] for r in matched}),
               matching_xray_entries=len({r[2] for r in matched}),matching_experimental_series=len({s for r in matched for s in r[5].split("|")}),
               rows=len(matched),components_without_key=len(unresolved_cc),
               interpretation="Nonpolymer and protein occur in the same deposited X-ray entry. Pocket contact, exact assay construct and binding pose require coordinate checks.")
    (dest/"summary.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(stats),flush=True)

if __name__=="__main__":
    run()
