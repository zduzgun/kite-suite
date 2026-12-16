"""Verify only the two PLINDER files explicitly authorized for BENCH_F."""
import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

COMMIT = "a59a88668bdede857fc51ef5d3606eb0b0f25504"
BADLIST_SHA = "37827e3adc8ac2fd5378ba5282a2898f660a7fc314e117448edfa45306e19b12"


def verify(study):
    sources = Path(study) / "sources_v2"
    sources.mkdir(parents=True, exist_ok=True)
    records = []
    for name, remote in (
        ("artifacts_badlist.csv", "src/plinder/data/annotations/static_files/artifacts_badlist.csv"),
        ("ligand_utils.py", "src/plinder/data/annotations/ligand_utils.py"),
    ):
        url = f"https://raw.githubusercontent.com/plinder-org/plinder/{COMMIT}/{remote}"
        with urlopen(Request(url, headers={"User-Agent": "KITE-bench-F"}), timeout=90) as response:
            if response.url != url:
                raise RuntimeError("Unexpected source redirect")
            raw = response.read()
        dest = sources / name
        if dest.exists() and dest.read_bytes() != raw:
            raise RuntimeError("Existing fixed source changed")
        if not dest.exists():
            dest.write_bytes(raw)
        records.append(dict(name=name, url=url, commit=COMMIT, sha256=hashlib.sha256(raw).hexdigest(),
                            size=len(raw), utc=datetime.now(timezone.utc).isoformat()))
    if records[0]["sha256"] != BADLIST_SHA:
        raise RuntimeError("PLINDER badlist SHA256 mismatch")
    codes = {s.strip() for s in (sources / "artifacts_badlist.csv").read_text().splitlines()
             if s.strip() and not s.lstrip().startswith("#")}
    tree = ast.parse((sources / "ligand_utils.py").read_text())
    names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    required = {"parse_artifacts", "_reference_smiles", "lig_has_dummies", "is_excluded_mol",
                "is_single_atom_or_ion", "identify_artifacts_cofactors_and_other"}
    if len(codes) != 255 or not required <= names:
        raise RuntimeError("PLINDER source prerequisites mismatch")
    result = dict(status="VERIFIED", utc=datetime.now(timezone.utc).isoformat(), sources=records,
                  n_codes=len(codes), functions=sorted(required),
                  definition="PLINDER only, DESIGN_F sections 3 and 9, user decision 2026-10-10",
                  github_scope="Only the two fixed raw URLs recorded here")
    path = Path(study) / "source_prerequisites_v2.json"
    if path.exists():
        raise RuntimeError("Source receipt already exists; inspect it instead of overwriting")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    verify(parser.parse_args().study)
