"""Build the 2026-09-30 review snapshot from the original KITE_project directory."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
PROV = ROOT / "provenance"

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()

def table(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

def build(project):
    kite = project / "KITE"
    frozen = kite / "data/bench_f"
    study = kite / "artifacts/20261010T093951Z_bench_f_select"
    prep = kite / "artifacts/20261010T152726Z_bench_f1"
    prod = project / "KITE3_PRODUCT/deliveries"
    inputs = prod / "apex-truba-dual-fbench-20261120/inputs"
    archive = read(inputs / "INPUTS.json")
    (OUT / "known-pocket").mkdir(parents=True, exist_ok=True)
    PROV.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.jsonl","selected_ids.txt"):
        assert sha(frozen/name) == read(study/"summary.json").get("manifest_sha256", "") if name=="manifest.jsonl" else sha(frozen/name)==read(study/"summary_finalize.json")["selected_ids_sha256"]
        shutil.copyfile(frozen/name, OUT/name)
    for stage in ("search","meta","filter","download","geom","cluster","strata","finalize"):
        shutil.copyfile(study/f"summary_{stage}.json", PROV/f"{stage}.json")
    for name in ("search_query.json","reference_receipt.json"):
        shutil.copyfile(study/name, PROV/name)
    protocol = read(study/"protocol_freeze.json")
    (PROV/"protocol.json").write_text(json.dumps({k:protocol[k] for k in ("thresholds","versions","selector_sha256","helper_sha256","sort_keys") if k in protocol}, indent=2)+"\n")
    catalog = rows(OUT/"manifest.jsonl")
    prepared = {}
    for shard in archive["shards"]:
        source = inputs/shard["archive"]
        assert sha(source)==shard["sha256"]
        shutil.copyfile(source, OUT/"known-pocket"/source.name)
        for case in shard["cases"]:
            prepared[case["id"].upper()] = {"archive":source.name, "files":case["files"]}
    (OUT/"input-index.json").write_text(json.dumps(prepared,sort_keys=True,indent=1)+"\n")
    fail = {r["id"].upper():r["frozen_status"] for r in archive["excluded"]}
    graph = read(prep/"graphcheck_summary.json")
    excluded = set(graph["g1_excluded_ids"])
    stereo = set(graph["g2_mismatch_ids"])
    origins = {r["pdb_id"]:r for r in rows(prep/"extract_manifest.jsonl")}
    dev = {r["id"].upper() for r in read(prod/"fbench-dev300-combos-20261121/panel.json")}
    records = []
    with tarfile.open(OUT/"evaluation-references.tar", "w") as refs:
        for r in catalog:
            cid = r["pdb_id"]
            f = r["filter_record"]
            for v in r["files"].values():
                assert sha(kite/v["file"])==v["sha256"],(cid,v["file"])
            pin = ""
            if cid not in excluded:
                pin = origins[cid]["outputs"]["crystal_ligand.sdf"]
                path = kite/"BENCH_F_KOMPLEKSLER/00_HAM_GIRDILER"/cid/"kristal_ligand.sdf"
                if path.is_file() and sha(path)==pin:
                    raw=path.read_bytes()
                else:
                    raise ValueError(f"Reference unavailable or changed for {cid}")
                member=tarfile.TarInfo(cid+".sdf")
                member.size=len(raw)
                refs.addfile(member,io.BytesIO(raw))
            status = "G1_GRAPH_MISMATCH" if cid in excluded else "ready" if cid in prepared else fail[cid]
            records.append(dict(pdb_id=cid,first_release=r["release_date"],ligand=f["component_id"],instance=f["instance_id"],assembly_copy=f["assembly_copy_id"],pocket_chain=f["pocket_chain_id"],resolution_A=f["resolution"],r_free=f["R_free"],rscc=f["RSCC"],cluster=f["cluster_id"],stratum=r["stratum"],evaluation=int(cid not in excluded),known_pocket_status=status,g2_stereo_difference=int(cid in stereo),kite_mode_dev300=int(cid in dev),reference_sha256=pin))
    table(OUT/"cases.tsv",records)
    geometry=rows(study/"geom.jsonl")
    cluster=read(study/"cluster_map.json")
    table(PROV/"cluster-candidates.tsv",[dict(pdb_id=r["pdb_id"],cluster=cluster[r["pdb_id"]],resolution_A=r["resolution"],smiles=r["SMILES_stereo"]) for r in geometry])
    searched=(study/"search_ids.txt").read_text().split()
    filtered={r["pdb_id"] for r in rows(study/"filter.jsonl")}
    final={r["pdb_id"] for r in catalog}
    table(PROV/"entry-history.tsv",[dict(pdb_id=cid,last_stage="selected" if cid in final else "geometry_pass" if cid in cluster else "metadata_filter_pass" if cid in filtered else "search_hit") for cid in searched])
    assert len(final)==1515 and len(excluded)==3 and len(prepared)==1396 and len(fail)==116
    assert final == set(prepared) | set(fail) | excluded
    assert len(dev)==300 and dev<=set(prepared)
    files=sorted(p for folder in (OUT,PROV) for p in folder.rglob("*") if p.is_file())
    with (ROOT/"SHA256SUMS").open("w",encoding="ascii",newline="\n") as sums:
        sums.write("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files))
    print(f"Checked {2*len(catalog)} source structures and {len(catalog)-len(excluded)} references.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    build(parser.parse_args().project.resolve())
