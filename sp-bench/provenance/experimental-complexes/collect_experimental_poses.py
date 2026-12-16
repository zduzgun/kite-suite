"""Keep one experimental ligand instance per measured target/compound pair, retaining RCSB's coordinate block."""
import csv,gzip,hashlib,math,os,re,sys,tempfile,time,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from find_complexes import rows

def fetch(r):
    pdb,comp,asym=r["pdb_id"],r["nonpolymer_ccd"],r["ligand_label_asym"]
    path=cache/(pdb+"-"+asym+".sdf")
    if not path.exists():
        for i in range(3):
            try:
                with urllib.request.urlopen(r["experimental_ligand_SDF"],timeout=25) as f:data=f.read()
                text=data.decode("utf8").replace("\r\n","\n")
                records=[x for x in text.split("$$$$") if x.strip()]
                if len(records)!=1:raise ValueError("multiple or missing records")
                lines=records[0].splitlines()
                if lines[0].strip()!=comp or "M  END" not in lines:raise ValueError("invalid component")
                n=int(lines[3][:3])
                if n<1 or not all(math.isfinite(float(atom[j:j+10])) for atom in lines[4:4+n] for j in (0,10,20)):
                    raise ValueError("invalid 3D coordinates")
                path.write_text(text,encoding="utf8")
                break
            except Exception as e:
                if i==2:return None,str(e)
                time.sleep(i+1)
    return path.read_text(encoding="utf8").split("$$$$")[0].rstrip()+"\n",None

if __name__=="__main__":
    here=Path(__file__).resolve().parent
    cache=Path(tempfile.gettempdir())/"sp-bench-crystal-sdf-20261201";cache.mkdir(exist_ok=True)
    by_pair=defaultdict(list)
    for r in rows(here/"target-contacts.csv.gz"):
        by_pair[r["uniprot_accession"],r["full_inchi_key"]].append(r)
    # Sort on the number of mapped target-residue contacts, then the entry/instance identifiers.
    for records in by_pair.values():
        records.sort(key=lambda r:(-int(r["n_observed_target_residues"]),r["pdb_id"],r["ligand_label_asym"],r["target_author_chain"]))
    def select(pair):
        errs=[]
        for r in by_pair[pair]:
            text,err=fetch(r)
            if text:
                for field in ("uniprot_accession","full_inchi_key","pdb_id","nonpolymer_ccd","ligand_label_asym","target_author_chain","experimental_ligand_SDF"):
                    text+="\n>  <SP_BENCH_"+field.upper()+">\n"+r[field]+"\n"
                return text+"\n$$$$\n",(pair[0],pair[1],r["pdb_id"],r["ligand_label_asym"],"retrieved","")
            errs.append(err)
        return "",(pair[0],pair[1],"","","unavailable"," | ".join(errs))
    dest=here/"experimental-ligand-instances.sdf.gz";meta=here/"experimental-ligand-instances.csv"
    with ThreadPoolExecutor(max_workers=8) as pool,gzip.open(dest.with_suffix(".tmp"),"wt",encoding="utf8",newline="\n") as out,meta.with_suffix(".tmp").open("w",encoding="utf8",newline="") as mf:
        w=csv.writer(mf);w.writerow(("accession","full_inchi_key","pdb_entry","label_asym","status","reason"))
        for text,record in pool.map(select,sorted(by_pair)):
            out.write(text);w.writerow(record)
    os.replace(dest.with_suffix(".tmp"),dest);os.replace(meta.with_suffix(".tmp"),meta)
    print("pairs",len(by_pair))
