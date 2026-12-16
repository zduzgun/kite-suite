"""Map RCSB nonpolymer neighbors to observed SIFTS segments and expose the experimental ligand coordinate URL."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request

from find_complexes import rows

def get_entries(ids,cache):
    query='{entries(entry_ids:'+json.dumps(ids,separators=(",",":"))+'){rcsb_id polymer_entities{polymer_entity_instances{rcsb_polymer_entity_instance_container_identifiers{asym_id auth_asym_id}}} nonpolymer_entities{nonpolymer_comp{chem_comp{id}} nonpolymer_entity_instances{rcsb_nonpolymer_entity_instance_container_identifiers{asym_id auth_asym_id auth_seq_id} rcsb_target_neighbors{target_asym_id target_seq_id distance}}}}}'
    path=cache/(hashlib.sha256(query.encode()).hexdigest()+".json")
    if not path.exists():
        url="https://data.rcsb.org/graphql?"+urllib.parse.urlencode({"query":query})
        for attempt in range(5):
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"SP-Bench-scientific-research/1.0","Accept-Encoding":"gzip"})
                with urllib.request.urlopen(req,timeout=60) as f:
                    raw=f.read()
                    if f.headers.get("Content-Encoding")=="gzip":raw=gzip.decompress(raw)
                result=json.loads(raw)
                if "errors" in result:raise ValueError(str(result["errors"])[:400])
                assert {e["rcsb_id"] for e in result["data"]["entries"]}==set(ids)
                path.with_suffix(".tmp").write_bytes(raw)
                path.with_suffix(".tmp").replace(path)
                break
            except Exception:
                if attempt==4:raise
                time.sleep(2**(attempt+1))
    return json.loads(path.read_bytes())["data"]["entries"]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sifts_observed",type=Path)
    args=ap.parse_args()
    here=Path(__file__).resolve().parent
    cache=Path(tempfile.gettempdir())/"sp-bench-contacts-20261201"
    cache.mkdir(exist_ok=True)
    wanted=defaultdict(lambda:defaultdict(list))
    for r in rows(here/"entry-matches.csv.gz"):
        wanted[r["pdb_id"]][r["nonpolymer_ccd"]].append(r)
    seg=defaultdict(list)
    for r in rows(args.sifts_observed,"\t",True):
        pdb=r["PDB"].upper()
        if pdb in wanted:
            seg[pdb,r["CHAIN"],r["SP_PRIMARY"]].append((int(r["RES_BEG"]),int(r["RES_END"])))
    ids=sorted(wanted)
    hits=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for entries in pool.map(lambda v:get_entries(v,cache),[ids[i:i+20] for i in range(0,len(ids),20)]):
            for e in entries:
                pdb=e["rcsb_id"]; mapping={}
                for pol in e["polymer_entities"] or []:
                    for ins in pol["polymer_entity_instances"] or []:
                        d=ins["rcsb_polymer_entity_instance_container_identifiers"];mapping[d["asym_id"]]=d["auth_asym_id"]
                for lig in e["nonpolymer_entities"] or []:
                    comp=((lig.get("nonpolymer_comp") or {}).get("chem_comp") or {}).get("id","")
                    if comp not in wanted[pdb]:continue
                    for ins in lig["nonpolymer_entity_instances"] or []:
                        inst=ins["rcsb_nonpolymer_entity_instance_container_identifiers"]
                        for r in wanted[pdb][comp]:
                            ac=r["uniprot_accession"]; ks=set(r["target_author_chains"].split("|"))
                            matches=defaultdict(list)
                            for contact in ins["rcsb_target_neighbors"] or []:
                                chain=mapping.get(contact["target_asym_id"])
                                seq=contact["target_seq_id"];distance=contact["distance"]
                                if chain in ks and seq is not None and distance is not None and 0<=distance<=5 and any(l<=seq<=h for l,h in seg[pdb,chain,ac]):
                                    matches[chain].append((seq,distance))
                            for chain,arr in matches.items():
                                label=inst["asym_id"]
                                url="https://models.rcsb.org/v1/"+pdb.lower()+"/ligand?"+urllib.parse.urlencode({"label_asym_id":label,"model_nums":1,"encoding":"sdf"})
                                hits.append((ac,r["full_inchi_key"],pdb,comp,chain,label,inst["auth_seq_id"],min(v[1] for v in arr),len({v[0] for v in arr}),r["matching_series_ids"],url))
    cols=("uniprot_accession","full_inchi_key","pdb_id","nonpolymer_ccd","target_author_chain","ligand_label_asym","ligand_author_seq","minimum_distance_A","n_observed_target_residues","series_ids","experimental_ligand_SDF")
    with gzip.open(here/"target-contacts.csv.gz","wt",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(sorted(hits))
    pairs={(r[0],r[1]) for r in hits}
    counts=dict(entry_candidates_checked=len(ids),within_5A_matching_accessions=len({r[0] for r in hits}),within_5A_matching_full_keys=len({r[1] for r in hits}),within_5A_matching_target_ligand_pairs=len(pairs),within_5A_matching_pdb_entries=len({r[2] for r in hits}),matched_series=len({g for r in hits for g in r[9].split("|")}),target_chain_ligand_instances=len(hits))
    (here/"contact-summary.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf8")
    print(counts)
if __name__=="__main__":main()
