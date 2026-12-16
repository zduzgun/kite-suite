"""F2 preparation with the user-approved, narrowly scoped determinism gate."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import shutil

from bench_f import f1

ROOT = f1.ROOT
F1 = ROOT / "artifacts/20261010T152726Z_bench_f1"
PARENT_COMMIT = "fbf3bf94d4f0d440192ad0632beb7cb6b88c6023"
SOURCE_NAMES = ("tools/bench_f/f2_prep.py", "tests/test_bench_f2_prep.py", "tools/bench_f/f1.py",
                "docs/CODEX_PROMPT_BENCH_F1.md", "docs/DESIGN_F_BENCHMARK.md")
EXCLUDED_PREP_FIELDS = ("seconds", "trace")


def prep_comparison(value):
    if not isinstance(value, dict):
        raise RuntimeError("E_PREP_JSON_OBJECT")
    # Only these two top-level fields are excluded by direct user approval.
    return {k:v for k,v in value.items() if k not in EXCLUDED_PREP_FIELDS}


def json_equal(left, right):
    return json.dumps(left,sort_keys=True,allow_nan=False) == json.dumps(right,sort_keys=True,allow_nan=False)


def tree_hashes(folder):
    """Hash every final prepared file, including unmodified timing metadata."""
    folder = Path(folder)
    if not folder.is_dir():
        return {}
    result = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            if p.is_symlink():
                raise RuntimeError("E_PREPARED_SYMLINK: " + str(p))
            result[str(p.relative_to(folder))] = f1.sha(p)
    return result


def hash_differences(baseline, actual):
    return [dict(file=n, baseline_sha256=baseline.get(n), actual_sha256=actual.get(n))
            for n in sorted(set(baseline) | set(actual)) if baseline.get(n) != actual.get(n)]


def success_gate(records, denominator):
    if len(records) != denominator or len({r["pdb_id"] for r in records}) != denominator:
        raise RuntimeError("E_PREPARATION_DENOMINATOR")
    success = sum(r["status"] == "OK" for r in records)
    return dict(prepared=success, denominator=denominator, success_rate=success/denominator,
                threshold=0.90, passed=success*10 >= denominator*9)


def eligible_ids(extract_records):
    return sorted(r["pdb_id"] for r in extract_records if r["G1"] is True and r["status"] == "OK")


def error_details(prep, code):
    if code == 124:
        return "E_TIMEOUT", "900 s timeout"
    if prep.get("status") == "engine_rejected":
        return "E_ENGINE_REJECTED", json.dumps({k:prep.get(k) for k in ("lipdock_0.2.1", "lipdock_0.2.1-m1")})
    reason = str(prep.get("reason", ""))
    codes = re.findall(r"\bE_[A-Z0-9_]+\b", reason)
    return (codes[0] if codes else "E_QUERY_MACROCYCLE_SCOPE" if "Macrocycles" in reason
            else "E_PREP_" + str(prep.get("stage", "UNKNOWN")).upper()), reason


def verify(study):
    p = f1.read_json(Path(study)/"protocol_freeze.json")
    for name, expected in p["source_hashes"].items():
        if f1.sha(ROOT/name) != expected:
            raise RuntimeError("E_SOURCE_CHANGED: " + name)
    if f1.sha(F1/"protocol_freeze.json") != p["f1_protocol_sha256"] or f1.sha(f1.SELECTED) != p["selected_sha256"]:
        raise RuntimeError("E_FROZEN_INPUT_CHANGED")
    for name, expected in p["f1_record_hashes"].items():
        if f1.sha(F1/name) != expected:
            raise RuntimeError("E_F1_RECORD_CHANGED: " + name)
    if f1.sha(Path(p["runtime_path"])) != p["runtime_sha256"]:
        raise RuntimeError("E_RUNTIME_CHANGED")
    for name, expected in p["package_sources"].items():
        if f1.sha(f1.WORKTREE/name) != expected:
            raise RuntimeError("E_PACKAGE_CHANGED: " + name)
    for name, expected in p.get("delivery_source_hashes",{}).items():
        if f1.sha(Path(study)/name) != expected:
            raise RuntimeError("E_DELIVERY_SOURCE_CHANGED: " + name)
    return p


def freeze_scope(study):
    """Preserve the failed raw-byte attempt and bind the approved scope change."""
    study=Path(study)
    f1.require_cpu(study)
    old=f1.read_json(study/"protocol_freeze.json")
    if old.get("prep_json_excluded_fields") == list(EXCLUDED_PREP_FIELDS):
        return verify(study)
    for name, expected in old["source_hashes"].items():
        if name not in ("tools/bench_f/f2_prep.py","tests/test_bench_f2_prep.py") and f1.sha(ROOT/name)!=expected:
            raise RuntimeError("E_SOURCE_CHANGED: "+name)
    if f1.sha(F1/"protocol_freeze.json")!=old["f1_protocol_sha256"]:
        raise RuntimeError("E_F1_PROTOCOL_CHANGED")
    archive=study/"raw_byte_gate_stopped"
    if archive.exists():
        raise RuntimeError("E_SCOPE_ARCHIVE_EXISTS: preserve prior attempt")
    archive.mkdir()
    names=["protocol_freeze.json","commands.json","report.md","summary.json","delivery_receipt.json",
           "preparation_summary.json","preparation_records.json","determinism_check.json",
           "metadata_difference_diagnosis.json","unit_tests.json","prepare.log","freeze.log","dock_contract.log"]
    names += [q.name for q in study.glob("frozen_*") if q.is_file()]
    hashes={}
    for name in sorted(set(names)):
        if (study/name).is_file():
            shutil.copyfile(study/name,archive/name)
            hashes[name]=f1.sha(archive/name)
    previous=f1.sha(archive/"protocol_freeze.json")
    f1.write_json(archive/"archive_receipt.json",dict(utc=f1.utc(),status="STOPPED_DETERMINISM",
        previous_protocol_sha256=previous,files=hashes))
    authority=dict(utc=f1.utc(),authority="direct human user message",excluded_prep_json_fields=list(EXCLUDED_PREP_FIELDS),
        rationale="seconds is measured wall time; trace contains output working-folder paths and error traceback text",
        required="Every other top-level prep.json field equal after parsing; every other file byte-identical; stop on any other difference",
        previous_protocol_sha256=previous)
    f1.write_json(study/"scope_approval.json",authority)
    p=dict(old,utc=f1.utc(),protocol_version="F2 prep / Addendum 4 / approved comparison scope v2",
        previous_protocol_sha256=previous,scope_approval_sha256=f1.sha(study/"scope_approval.json"),
        prep_json_excluded_fields=list(EXCLUDED_PREP_FIELDS),determinism_comparison=authority["required"],
        determinism_rationale=authority["rationale"],
        determinism_gate="Any difference outside the approved comparison scope stops before the remaining cases",
        source_hashes={n:f1.sha(ROOT/n) for n in SOURCE_NAMES},
        input_hashes_by_id={r["pdb_id"]:{n:r["outputs"][n] for n in ("protein.pdb","crystal_ligand.sdf")}
            for r in f1.read_json(F1/"extract_records.json") if r["pdb_id"] in set(old["eligible_ids"])},
        delivery_source_hashes={n:f1.sha(study/n) for n in ("delivery_pipeline.py","task_runner.py","test_delivery_fixtures.py")},
        delivery_sort_keys=dict(cases="prepared pdb_id ascending",tasks="pdb_id then seed ascending",
            archive="relative path lexical; directories then files; uid/gid/mtime zero; gzip level 1"))
    f1.write_json(study/"protocol_freeze.json",p)
    for name in SOURCE_NAMES:
        (study/("scope_v2_frozen_"+name.replace("/","_"))).write_bytes((ROOT/name).read_bytes())
    f1.verify_ccd_cache(F1)
    return p


def freeze(study):
    study = Path(study)
    f1.require_cpu(study)
    if (study/"protocol_freeze.json").exists():
        return verify(study)
    f1.selected_rows()
    parent = subprocess.check_output(["git", "rev-parse", "fbf3bf9^{commit}"], cwd=ROOT, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if parent != PARENT_COMMIT or head != PARENT_COMMIT:
        raise RuntimeError("E_PARENT_COMMIT")
    tagged = subprocess.check_output(["git", "rev-parse", "kite-judge-v2.0.0^{commit}"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=f1.WORKTREE, text=True).strip() != tagged:
        raise RuntimeError("E_TAGGED_WORKTREE")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=f1.WORKTREE):
        raise RuntimeError("E_WORKTREE_DIRTY")
    if subprocess.check_output(["git", "diff", "kite-judge-v1.1.1", "kite-judge-v2.0.0", "--",
                                "package/kite_judge/prep_user.py", "package/kite_judge/prep_child.py"], cwd=ROOT):
        raise RuntimeError("E_PREPARATION_CHANGED")
    f1.verify_ccd_cache(F1)
    records = f1.read_json(F1/"extract_records.json")
    ids = eligible_ids(records)
    if len(ids) != 1489 or len(set(ids)) != 1489:
        raise RuntimeError("E_ELIGIBLE_COUNT")
    pilot = f1.read_json(F1/"pilot_records.json")
    pilot_ids = [r["pdb_id"] for r in pilot]
    if pilot_ids != f1.read_json(F1/"addendum2_authority.json")["same_pilot_ids"] or not set(pilot_ids) <= set(ids):
        raise RuntimeError("E_PILOT_IDS")
    baselines = {}
    for r in pilot:
        folder = Path(r["prepared_folder"])
        hashes = tree_hashes(folder)
        for name, expected in r.get("prepared_hashes", {}).items():
            if hashes.get(name) != expected:
                raise RuntimeError("E_PILOT_BASELINE_CHANGED: " + r["pdb_id"])
        baselines[r["pdb_id"]] = dict(status=r["status"], prepared_folder=str(folder), outputs=hashes)
    original = f1.read_json(F1/"protocol_freeze.json")
    if f1.sha(ROOT/"tools/bench_f/f1.py") != original["source_hashes"]["tools/bench_f/f1.py"]:
        raise RuntimeError("E_F1_IMPLEMENTATION_CHANGED")
    runtime = f1.runtime_path(F1)
    package_names = ("package/kite_judge/prep_user.py", "package/kite_judge/prep_child.py",
                     "package/kite_judge/cli.py", "package/kite_judge/dock_pipeline.py",
                     "package/vendor/lipdock_prep/src/lipdock_studio/raw_structure.py",
                     "tools/kite_judge_prep.py", "tools/kite_judge_common.py")
    p = dict(utc=f1.utc(), protocol_version="F2 prep / Addendum 4", git_head=head,
        parent_commit=parent, f1_protocol_sha256=f1.sha(F1/"protocol_freeze.json"),
        source_hashes={name:f1.sha(ROOT/name) for name in SOURCE_NAMES},
        selected_sha256=f1.sha(f1.SELECTED), selected_count=1515, eligible_ids=ids, eligible_count=1489,
        f1_record_hashes={n:f1.sha(F1/n) for n in ("extract_records.json", "graphcheck_records.json", "pilot_records.json",
                                                 "ccd_cache_summary.json", "delivery_addendum2_receipt.json")},
        pilot_ids=pilot_ids, pilot_baselines=baselines, tagged_head=tagged, worktree=str(f1.WORKTREE),
        package_sources={n:f1.sha(f1.WORKTREE/n) for n in package_names}, preparation_diff_empty=True,
        runtime_path=str(runtime), runtime_sha256=f1.sha(runtime), preparation_limit_s=900,
        workers=max(1,(os.cpu_count() or 1)-2), cores=os.cpu_count(), success_threshold=0.90,
        preparation_ligand="F1 extract_attempt2/crystal_ligand.sdf for --ligand and --box-ligand",
        input_sort_key="first frozen pilot order (50), then remaining eligible pdb_id ascending",
        determinism_comparison="all prepared file relative paths and raw SHA256, no field normalization",
        determinism_gate="any output/status difference stops before remaining 1439 cases",
        seeds=[20261201,20261202,20261203], engine="rust", threads_per_task=1, tasks_per_node=40,
        versions=original["versions"], network=False, network_guard="inherited seccomp AF_INET/AF_INET6 deny",
        no_install=True, no_TRUBA=True, no_RMSD_value_read=True, no_pose_inspection=True, no_commit=True)
    f1.write_json(study/"protocol_freeze.json",p)
    for name in SOURCE_NAMES:
        target = study / ("frozen_"+name.replace("/","_"))
        target.write_bytes((ROOT/name).read_bytes())
    f1.write_json(study/"preflight_processes.json",dict(utc=f1.utc(),
        ps=subprocess.check_output(["ps","-eo","pid,etime,pcpu,stat,args"],text=True)))
    return p


def prepare_one(study, ident, protocol):
    f1.require_cpu(study)
    work = f1.native_stage(study,"preparation")
    out, receipt = work/ident, work/(ident+".receipt.json")
    # Use the original input paths and runtime verbatim; only output location changes.
    folder = f1.extract_root(F1)/ident
    hashes = {name:f1.sha(folder/name) for name in ("protein.pdb","crystal_ligand.sdf")}
    expected = protocol.get("input_hashes_by_id",{}).get(ident)
    if expected is None:
        expected=next(r["outputs"] for r in f1.read_json(F1/"extract_records.json") if r["pdb_id"] == ident)
    if any(hashes[n] != expected[n] for n in hashes):
        raise RuntimeError("E_INPUT_CHANGED: " + ident)
    cmd = f1.prepare_command(folder,out,Path(protocol["runtime_path"]))
    if receipt.exists():
        r = f1.read_json(receipt)
        if r["command"] != cmd or r["input_hashes"] != hashes or tree_hashes(out/"prepared") != r["outputs"]:
            raise RuntimeError("E_RESUME_CHANGED: " + ident)
        return r
    if out.exists():
        raise RuntimeError("E_INTERRUPTED_CASE: preserve " + str(out))
    rc, wall = f1.offline_process(cmd,work/(ident+".log"),timeout=900,env=f1.package_env(),cwd=f1.WORKTREE)
    pj = out/"prepared/prep.json"
    prep = f1.read_json(pj) if pj.exists() else {}
    ok = rc == 0 and str(prep.get("status","")).startswith("prepared_")
    code, reason = (None,None) if ok else error_details(prep,rc)
    r = dict(pdb_id=ident,status="OK" if ok else prep.get("status","E_NO_PREP_STATUS"),
        preparation_status=prep.get("status"),stage=prep.get("stage"),error_code=code,reason=reason,
        command=cmd,exit_code=rc,wall_s=wall,timeout_s=900,network_guard=True,input_hashes=hashes,
        prepared_folder=str(out/"prepared"),outputs=tree_hashes(out/"prepared"))
    f1.write_json(receipt,r)
    print("prepare "+ident+" "+r["status"],flush=True)
    return r


def run_cases(study, ids, p):
    completed = {}
    with ThreadPoolExecutor(max_workers=p["workers"]) as pool:
        futures = {pool.submit(prepare_one,study,i,p):i for i in ids}
        for future in as_completed(futures):
            r = future.result()
            completed[r["pdb_id"]] = r
    return [completed[i] for i in ids]


def determinism(study, records, p):
    if [r["pdb_id"] for r in records] != p["pilot_ids"]:
        raise RuntimeError("E_DETERMINISM_IDS")
    differences,raw_differences = [],[]
    scoped = p.get("prep_json_excluded_fields") == list(EXCLUDED_PREP_FIELDS)
    for r in records:
        base = p["pilot_baselines"][r["pdb_id"]]
        if tree_hashes(base["prepared_folder"]) != base["outputs"]:
            raise RuntimeError("E_PILOT_BASELINE_CHANGED: " + r["pdb_id"])
        changed = hash_differences(base["outputs"],r["outputs"])
        raw_differences.extend(dict(pdb_id=r["pdb_id"],**q) for q in changed)
        entry = dict(pdb_id=r["pdb_id"],status_same=r["status"] == base["status"],files=changed)
        if scoped or any(q["file"] == "prep.json" for q in changed):
            before = f1.read_json(Path(base["prepared_folder"])/"prep.json")
            after = f1.read_json(Path(r["prepared_folder"])/"prep.json")
            entry["prep_json_changed_keys"] = sorted(k for k in set(before)|set(after) if before.get(k) != after.get(k))
            entry["recorded_seconds"] = dict(baseline=before.get("seconds"),actual=after.get("seconds"))
            if scoped:
                left,right=prep_comparison(before),prep_comparison(after)
                entry["prep_json_comparison_passed"]=json_equal(left,right)
                entry["unexpected_prep_keys"]=sorted(k for k in set(left)|set(right)
                    if k not in left or k not in right or not json_equal(left[k],right[k]))
                entry["files"]=[q for q in changed if q["file"]!="prep.json"]
                if not entry["prep_json_comparison_passed"]:
                    entry["files"].append(dict(file="prep.json",reason="Unexpected parsed field difference",
                        keys=entry["unexpected_prep_keys"]))
        if entry["files"] or not entry["status_same"]:
            differences.append(entry)
    result = dict(utc=f1.utc(),case_count=50,same_ids=True,
        passed=not differences, scope_equal_cases=50-len(differences),different_cases=len(differences),
        differing_files=dict(Counter(q["file"] for r in differences for q in r["files"])),
        differences=differences, raw_hash_differences=raw_differences,
        raw_byte_identical_cases=50-len({r["pdb_id"] for r in raw_differences}),
        excluded_prep_json_fields=list(EXCLUDED_PREP_FIELDS) if scoped else [],
        comparison=p["determinism_comparison"],rationale=p.get("determinism_rationale"))
    f1.write_json(Path(study)/"determinism_check.json",result)
    return result


def preparation(study):
    p = verify(study)
    f1.require_cpu(study)
    f1.verify_ccd_cache(F1)
    pilot = run_cases(study,p["pilot_ids"],p)
    f1.write_json(Path(study)/"preparation_records.json",pilot)
    check = determinism(study,pilot,p)
    f1.verify_ccd_cache(F1)
    if not check["passed"]:
        f1.write_json(Path(study)/"preparation_summary.json",dict(utc=f1.utc(),stage="prepare",
            status="STOPPED_DETERMINISM",attempted=50,eligible=1489,remaining_not_run=1439,
            statuses=dict(Counter(r["status"] for r in pilot)),
            failures=dict(Counter(r["error_code"] for r in pilot if r["status"] != "OK")),
            determinism=check, overall_success_gate_evaluated=False))
        return 6
    remaining = [i for i in p["eligible_ids"] if i not in set(p["pilot_ids"])]
    records = pilot + run_cases(study,remaining,p)
    f1.write_json(Path(study)/"preparation_records.json",records)
    gate = success_gate(records,1489)
    f1.write_json(Path(study)/"preparation_summary.json",dict(utc=f1.utc(),stage="prepare",
        status="COMPLETE" if gate["passed"] else "STOPPED_PREPARATION_GATE",attempted=1489,eligible=1489,
        statuses=dict(Counter(r["status"] for r in records)),gate=gate,
        failures=dict(Counter(r["error_code"] for r in records if r["status"] != "OK")),determinism=check))
    verify(study)
    f1.verify_ccd_cache(F1)
    return 0 if gate["passed"] else 6


def dock_contract(study):
    """Inspect frozen code and existing F1 status/headers; never open pose files."""
    p = verify(study)
    source = (f1.WORKTREE/"package/kite_judge/dock_pipeline.py").read_text()
    required = ("pool_index", "src", "engine_rank", "h2_score", "h1_prob")
    assert all('"'+k+'"' in source for k in required)
    assert 'out / "ranked_poses.sdf"' in source and 'out / "top1.sdf"' in source
    assert 'out / "features.tsv"' in source and 'out / "dock_result.json"' in source
    common = (f1.WORKTREE/"tools/kite_judge_common.py").read_text()
    assert "N_KITE, N_VINA = 9, 5" in common
    runs=[]
    for r in f1.read_json(F1/"dockcheck_records.json"):
        out = (F1/"dockcheck/outputs"/r["pdb_id"]).resolve()
        f1.null_reference_check(out/"dock_result.json")
        result = f1.read_json(out/"dock_result.json")
        with (out/"features.tsv").open() as inp:
            header = inp.readline().rstrip("\n").split("\t")
        assert all(k in header for k in required)
        assert result["n_kite"] == 9 and result["n_vina"] == 5
        returns = ["features.tsv","ranked_poses.sdf","top1.sdf","dock_result.json","run.json"]
        assert all((out/n).is_file() for n in returns)
        runs.append(dict(pdb_id=r["pdb_id"],exit_code=r["exit_code"],n_kite=9,n_vina=5,
            header=header,all_rmsd_ref_null=True,files={n:dict(size=(out/n).stat().st_size,sha256=f1.sha(out/n)) for n in returns}))
    result=dict(utc=f1.utc(),confirmed=True,static_contract=True,existing_F1_run_evidence=runs,
        package_version="2.0.0",tagged_head=p["tagged_head"],engine="rust",pool_size=14,
        return_files=returns, pool_file="ranked_poses.sdf",
        mapping="features.tsv pool_index is source pool order; dock_result.json order maps H2-ranked SDF records to pool_index",
        H0="KITE engine_rank 1",Vina="Vina engine_rank 1",H1="h1_prob",H2="h2_score",
        no_new_dock=True,no_pose_inspection=True,no_RMSD_value_read=True)
    f1.write_json(Path(study)/"dock_contract.json",result)
    return 0


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("freeze","freeze_scope","prepare","dock_contract"))
    ap.add_argument("--study",required=True)
    ns=ap.parse_args()
    study=Path(ns.study).resolve()
    if study.parent != ROOT/"artifacts" or not study.name.endswith("_bench_f2_prep"):
        raise RuntimeError("E_STUDY_PATH")
    study.mkdir(parents=True,exist_ok=True)
    try:
        if ns.command in ("freeze","freeze_scope"):
            {"freeze":freeze,"freeze_scope":freeze_scope}[ns.command](study)
            return 0
        return {"prepare":preparation,"dock_contract":dock_contract}[ns.command](study)
    except Exception as e:
        f1.write_json(study/(ns.command+"_stop.json"),dict(utc=f1.utc(),reason=str(e),error_type=type(e).__name__,exit_code=4))
        print(str(e),file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
