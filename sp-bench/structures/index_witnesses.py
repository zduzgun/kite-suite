"""Index the deposited coordinates actually held in this folder, including nonpolymer component identifiers."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv,gzip
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

def inspect(path):
    with gzip.open(path,"rt",encoding="utf8") as f:data=MMCIF2Dict(f)
    pdb=path.name.split(".")[0]
    assert data["_entry.id"][0].upper()==pdb and "X-RAY DIFFRACTION" in data["_exptl.method"]
    entity=dict(zip(data["_entity.id"],data["_entity.type"]))
    polys=defaultdict(set); nps=set()
    for ent,auth,comp,model in zip(data["_atom_site.label_entity_id"],data["_atom_site.auth_asym_id"],data["_atom_site.label_comp_id"],data["_atom_site.pdbx_PDB_model_num"]):
        if model!="1":continue
        if entity[ent]=="non-polymer":nps.add(comp)
        if entity[ent]=="polymer":polys[auth].add(ent)
    return pdb,set(polys),sorted(nps)

def main():
    here=Path(__file__).resolve().parent
    with gzip.open(here.parent/"data/series.csv.gz","rt",encoding="utf-8-sig") as f:r=list(csv.DictReader(f))
    bytarget=defaultdict(list)
    for s in r:bytarget[(s["xray_pdb"],s["author_chain"],s["accession"])].append(s)
    contacts=defaultdict(set)
    with gzip.open(here.parent/"provenance/experimental-complexes/target-contacts.csv.gz","rt",encoding="utf8") as f:
        for s in csv.DictReader(f):
            contacts[s["pdb_id"],s["target_author_chain"],s["uniprot_accession"]].add(s["full_inchi_key"])
    with ProcessPoolExecutor(max_workers=5) as pool:
        inspected={p:(chains,nps) for p,chains,nps in pool.map(inspect,sorted((here/"mmcif").glob("*.cif.gz")),chunksize=4)}
    with (here/"target-witnesses.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(("accession","species","pdb_id","target_author_chain","resolution_A","observed_target_residues","n_experimental_series","relative_mmcif","deposited_nonpolymer_component_ids","matching_measured_keys_within_5A_of_witness_chain"))
        for (p,c,a),rr in sorted(bytarget.items()):
            assert c in inspected[p][0];s=rr[0]
            w.writerow((a,s["species"],p,c,s["resolution_A"],s["witness_observed_residues"],len(rr),"mmcif/"+p+".cif.gz","|".join(inspected[p][1]),"|".join(sorted(contacts[p,c,a]))))
    hits={k for key in bytarget for k in contacts[key]}
    print("entries",len(inspected),"target witnesses",len(bytarget),"bench ligands in contact in selected witnesses",len(hits))
if __name__=="__main__":main()
