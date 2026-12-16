"""Inspect the two authorized public repositories for official exclusion lists."""
import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    dest = args.study / "sources"
    dest.mkdir(parents=True, exist_ok=True)
    for name, repo in (("posebusters", "maabuu/posebusters"), ("plinder", "plinder-org/plinder")):
        repo_url = f"https://api.github.com/repos/{repo}"
        with urlopen(Request(repo_url, headers={"User-Agent": "KITE-bench-F-source-check"}), timeout=90) as resp:
            repo_raw = resp.read()
        (dest / f"{name}_repo.json").write_bytes(repo_raw)
        branch = json.loads(repo_raw)["default_branch"]
        commit_url = f"{repo_url}/commits/{branch}"
        with urlopen(Request(commit_url, headers={"User-Agent": "KITE-bench-F-source-check"}), timeout=90) as resp:
            commit_raw = resp.read()
        (dest / f"{name}_commit.json").write_bytes(commit_raw)
        commit = json.loads(commit_raw)["sha"]
        url = f"{repo_url}/git/trees/{commit}?recursive=1"
        with urlopen(Request(url, headers={"User-Agent": "KITE-bench-F-source-check"}), timeout=90) as resp:
            raw = resp.read()
        (dest / f"{name}_tree.json").write_bytes(raw)
        tree = json.loads(raw)
        if tree.get("truncated"):
            raise RuntimeError("Truncated repository tree")
        candidates = [r["path"] for r in tree["tree"] if r["type"] == "blob"
                      and any(s in r["path"].lower() for s in ("artifact", "exclu", "ligand", "cofactor"))]
        record = dict(repo=repo, url=url, commit=commit, tree_sha=tree["sha"],
                      sha256=hashlib.sha256(raw).hexdigest(),
                      utc=datetime.now(timezone.utc).isoformat(), candidates=candidates)
        (dest / f"{name}_inventory.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)
        paths = (["posebusters/tools/protein.py", "posebusters/tools/loading.py",
                  "posebusters/modules/intermolecular_distance.py"] if name == "posebusters"
                 else ["src/plinder/data/annotations/static_files/artifacts_badlist.csv"])
        for path in paths:
            raw_url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
            with urlopen(Request(raw_url, headers={"User-Agent": "KITE-bench-F-source-check"}), timeout=90) as resp:
                data = resp.read()
            local = dest / f"{name}_{Path(path).name}"
            local.write_bytes(data)
            provenance = dict(url=raw_url, commit=commit, sha256=hashlib.sha256(data).hexdigest(),
                              utc=datetime.now(timezone.utc).isoformat(), bytes=len(data))
            local.with_suffix(local.suffix + ".provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    plinder_path = dest / "plinder_artifacts_badlist.csv"
    plinder_codes = sorted({s.strip() for s in plinder_path.read_text().splitlines()
                            if s.strip() and not s.lstrip().startswith("#")})
    protein_path = dest / "posebusters_protein.py"
    assignments = {}
    for node in ast.parse(protein_path.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                        "_inorganic_cofactor_elements", "_inorganic_cofactor_ccd_codes", "_water_ccd_codes"):
                    assignments[target.id] = sorted(ast.literal_eval(node.value))
    prerequisites = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        status="BLOCKED_REQUIRED_SOURCE_NOT_FOUND",
        rule="CODEX_PROMPT_BENCH_F.md: filter requires both official exclusion lists; stop if either is missing",
        plinder=dict(status="DOWNLOADED", n_codes=len(plinder_codes),
                     provenance=json.loads(plinder_path.with_suffix(".csv.provenance.json").read_text())),
        posebusters=dict(status="REQUIRED_PROPER_LIGAND_EXCLUSION_LIST_NOT_FOUND",
                        classifications_found=assignments,
                        explanation="Atom type masks for receptor validation are not a published proper-ligand selection list.",
                        provenance=json.loads(protein_path.with_suffix(".py.provenance.json").read_text())),
        selection_run=False, docking_run=False, scoring_run=False, rmsd_run=False,
        commits_created=False,
    )
    (args.study / "source_prerequisites.json").write_text(json.dumps(prerequisites, indent=2), encoding="utf-8")
    print(json.dumps(prerequisites), flush=True)


if __name__ == "__main__":
    main()
