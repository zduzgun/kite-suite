"""Check observed atom graphs separately from the full assigned wwPDB CCD identity."""
import csv,gzip,json
from collections import Counter
from pathlib import Path
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

def main():
    here=Path(__file__).resolve().parent
    pairs=set()
    with gzip.open(here/"target-contacts.csv.gz","rt",encoding="utf8") as f:
        for r in csv.DictReader(f):pairs.add((r["uniprot_accession"],r["full_inchi_key"],r["pdb_id"],r["ligand_label_asym"]))
    statuses=Counter();seen=set();verified=set()
    with gzip.open(here/"experimental-ligand-instances.sdf.gz","rt",encoding="utf8") as f,gzip.open(here/"pose-identity-check.csv.gz","wt",encoding="utf-8-sig",newline="") as out,gzip.open(here/"experimental-ligand-instances-identity-verified.sdf.gz","wt",encoding="utf8",newline="\n") as clean:
        w=csv.writer(out);w.writerow(("accession","declared_ccd_key","pdb_id","label_asym","observed_sdf_key","identity_status"))
        block=[]
        for ln in f:
            if ln.strip()!="$$$$":block.append(ln);continue
            props={}
            for i,li in enumerate(block):
                if li.startswith(">  <SP_BENCH_"):props[li.split("<SP_BENCH_",1)[1].split(">",1)[0]]=block[i+1].strip()
            ac=props["UNIPROT_ACCESSION"];key=props["FULL_INCHI_KEY"];pid=props["PDB_ID"];asym=props["LIGAND_LABEL_ASYM"]
            assert (ac,key,pid,asym) in pairs and (ac,key) not in seen;seen.add((ac,key))
            try:
                mol=Chem.MolFromMolBlock("".join(block[:next(i for i,x in enumerate(block) if x.startswith("M  END"))+1]))
                actual=Chem.MolToInchiKey(mol) if mol else ""
            except Exception:actual=""
            status="full_key_match" if key==actual else "graph_unreadable" if not actual else "same_connectivity_different_suffix" if key[:14]==actual[:14] else "different_connectivity"
            if status=="full_key_match":
                clean.writelines(block);clean.write("$$$$\n");verified.add((ac,key))
            statuses[status]+=1;w.writerow((ac,key,pid,asym,actual,status));block=[]
        assert not block
    report=dict(rdkit=rdBase.rdkitVersion,downloaded_pairs=len(seen),unique_compounds=len({k for a,k in seen}),identity_classes=dict(statuses),verified_distinct_compounds=len({k for a,k in verified}))
    (here/"observed-identity-summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report)
if __name__=="__main__":main()
