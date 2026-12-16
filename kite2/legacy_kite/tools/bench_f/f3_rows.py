"""Addendum 8: sealed stage A rows; public output is metadata counts only.

Selection follows kite_judge_test.picks and kite_judge.dock_pipeline.arm_order.
No analysis, success threshold, plotting, or scientific value printing is provided.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("h0", "h1", "h2", "vina", "gnina", "gnina_pool", "ceiling")
SEEDS = (20261201, 20261202, 20261203)
FIELDS = {"pdb_id", "arm", "seed", "status", "rmsd", "pb_valid", "score"}
WORK = Path.home() / "kite_wsl/work"
PREP = ROOT / "artifacts/20261010T190500Z_bench_f2_prep"
ENTRY15 = ROOT / "artifacts/20261011T170000Z_bench_f2_pool_entry15"
GNINA = ROOT / "artifacts/20261011T031647Z_bench_f2_gnina_local"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_new(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def verify(path, digest):
    if not Path(path).is_file() or sha(path) != digest:
        raise RuntimeError("E_HASH: " + str(path))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def finite(value):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("E_NONFINITE_SELECTOR")
    return v


def optional_score(value):
    v = float(value)
    return v if math.isfinite(v) else None


def selection(features, order_function):
    """Gate T picks: engine rank 1; predictor argmax, first pool index on ties."""
    n = len(features)
    if [int(r["pool_index"]) for r in features] != list(range(n)):
        raise RuntimeError("E_FEATURE_POOL_ORDER")
    picked = {}
    for arm, src in (("h0", "kite"), ("vina", "vina")):
        matches = [i for i, r in enumerate(features) if r["src"] == src and int(r["engine_rank"]) == 1]
        if len(matches) != 1:
            raise RuntimeError("E_ENGINE_RANK1")
        picked[arm] = matches[0]
    h2 = [finite(r["h2_score"]) for r in features]
    h1 = [finite(r["h1_prob"]) for r in features]
    for arm in ("h1", "h2"):
        picked[arm] = int(order_function(arm, h2, h1)[0])
    return picked


def pool_pick(records, count):
    if sorted(int(r["pool_index"]) for r in records) != list(range(count)):
        raise RuntimeError("E_RESCORE_POOL_SET")
    chosen = min(records, key=lambda r: (-finite(r["CNNscore"]), int(r["pool_index"])))
    return int(chosen["pool_index"]), finite(chosen["CNNscore"])


def original_pool(ranked, order):
    if len(ranked) != len(order) or sorted(order) != list(range(len(order))):
        raise RuntimeError("E_SDF_ORDER")
    out = [None] * len(order)
    for mol, index in zip(ranked, order):
        out[index] = mol
    return out


def failure_rows(ident, seed, status, arms=ARMS):
    return [dict(pdb_id=ident, arm=arm, seed=seed, status=status,
                 rmsd=None, pb_valid=False, score=None) for arm in arms]


def validate(path, ids):
    """Inspect keys, schema and status only, never scientific field values."""
    expected = {(i, a, s) for i in ids for a in ARMS for s in SEEDS}
    seen, counts = set(), defaultdict(Counter)
    for line in Path(path).open(encoding="utf-8"):
        row = json.loads(line)
        if set(row) != FIELDS:
            raise RuntimeError("E_ROW_FIELDS")
        key = (row["pdb_id"], row["arm"], row["seed"])
        if key not in expected or key in seen:
            raise RuntimeError("E_ROW_KEY")
        status = row["status"]
        if status != "ok" and (not isinstance(status, str) or not status.startswith("E_")):
            raise RuntimeError("E_ROW_STATUS")
        seen.add(key)
        counts[row["arm"]][status] += 1
    if seen != expected:
        raise RuntimeError("E_ROW_COVERAGE")
    return dict(status="VALIDATED_COUNTS_ONLY", n_cases=len(ids), n_rows=len(seen),
                rows_per_arm={a: sum(counts[a].values()) for a in ARMS},
                statuses={a: dict(sorted(counts[a].items())) for a in ARMS},
                rows_sha256=sha(path), analysis_executed=False)


def attach_file(files, path, digest=None):
    path = Path(path)
    actual = sha(path)
    if digest is not None and actual != digest:
        raise RuntimeError("E_HASH: " + str(path))
    files[str(path)] = actual
    return str(path)


def authenticated_seal(files, path, base, ident, seed, expected):
    attach_file(files, path, expected)
    seal = read(path)
    if seal.get("pdb_id") != ident or seal.get("seed") != seed or seal.get("status") not in ("OK", "FAILED"):
        raise RuntimeError("E_SEAL_IDENTITY")
    for rel, digest in seal["outputs"].items():
        p = (base / rel).resolve()
        if not p.is_relative_to(base.resolve()):
            raise RuntimeError("E_SEAL_PATH")
        attach_file(files, p, digest)
    log = base / "logs" / ident / (str(seed) + ".log")
    attach_file(files, log, seal["log_sha256"])
    status = base / "status" / ident / (str(seed) + ".tsv")
    if "status_sha256" in seal:
        attach_file(files, status, seal["status_sha256"])
    return seal


def preflight(study):
    """All integrity checks and metadata task validity precede scientific parsing."""
    from bench_f import f1, f3_analysis as F
    f1.require_cpu(study)
    fz = read(study / "protocol_freeze.json")
    verify(F.DESIGN, fz["design_sha256"])
    verify(ROOT / "tools/bench_f/f3_analysis.py", fz["tool_sha256"])
    verify(fz["cases"], fz["cases_sha256"])
    ids, _, _ = F.load_cases(fz["cases"], fz["exclude"])
    if len(ids) != 1512 or hashlib.sha256("\n".join(ids).encode()).hexdigest() != fz["ids_sha256"]:
        raise RuntimeError("E_DENOMINATOR")
    files = {}
    archive_manifest = PREP / "prepared_bench_f2_manifest.tsv"
    attach_file(files, archive_manifest, "33f673322f048c25bb7234f05cc1193a89c3e3d4e9ab61e2ae5ca75ccbf74481")
    archive_hashes = {fields[0]:fields[2] for line in archive_manifest.read_text().splitlines()
                      if len(fields := line.split("\t")) == 3}
    prep_records_path = PREP / "preparation_records.json"
    attach_file(files, prep_records_path, archive_hashes["records/preparation_records.json"])
    preparations = {r["pdb_id"]: r for r in read(prep_records_path)}
    bundle = WORK / PREP.name / "truba_bundle"
    attach_file(files, bundle / "MANIFEST_SHA256.json", "0ccb04d2c99a39a2adc4395637a209a216a6e740033e2bbeda6bfe927503d819")
    pm = read(bundle / "MANIFEST_SHA256.json")["files"]
    attach_file(files, bundle / "case_status.json", pm["case_status.json"])
    cases = {r["pdb_id"]: r for r in read(bundle / "case_status.json")}
    extract_path = ROOT / "artifacts/20261010T152726Z_bench_f1/extract_records.json"
    attach_file(files, extract_path, "165f5ecd440be0c6f0320396044dc3b8bfffa76ca17e3025d591251501811cd1")
    extracts = {r["pdb_id"]: r for r in read(extract_path)}
    em = read(ENTRY15 / "MANIFEST_SHA256.json")["files"]
    for name in ("effective_pool_index.tsv", "run_pool_local.py", "supplemental_inputs.py", "protocol_freeze.json"):
        attach_file(files, ENTRY15 / name, em[name])
    sys.path.insert(0, str(ENTRY15))
    runner = module(ENTRY15 / "run_pool_local.py", "f3_upstream_rules")
    protocol = read(ENTRY15 / "protocol_freeze.json")
    runner.production_gate(protocol)
    pbundle = Path(protocol["pool_bundle"])
    attach_file(files, pbundle / "MANIFEST_SHA256.json", protocol["pool_manifest_sha256"])
    pool_manifest = read(pbundle / "MANIFEST_SHA256.json")["files"]
    results = Path(protocol["results_location"])
    with (ENTRY15 / "effective_pool_index.tsv").open() as f:
        effective = {(r["pdb_id"], int(r["seed"])): r for r in csv.DictReader(f, delimiter="\t")}
    attach_file(files, GNINA / "results_manifest.json", "59aaf26ce62c2898518e0017155ecb29ecb250fecd3c9c58b726aa1baf526496")
    gm = read(GNINA / "results_manifest.json")["files"]
    tasks, failed_cases = [], Counter()
    for ident in ids:
        case = cases.get(ident)
        if case is None:
            if extracts[ident]["status"] != "E_PDB_FORMAT":
                raise RuntimeError("E_EXTRACT_FAILURE_TYPE")
            code = "E_PDB_FORMAT"
        elif case["status"] != "OK":
            code = case["error_code"]
            if not isinstance(code, str) or not code.startswith("E_"):
                raise RuntimeError("E_PREPARATION_FAILURE_CODE")
        else:
            code = None
        if code:
            failed_cases[code] += 1
            tasks.extend(dict(pdb_id=ident, seed=s, failure=code) for s in SEEDS)
            continue
        prep = preparations[ident]
        directory = Path(prep["prepared_folder"])
        receptor = attach_file(files, directory / "repaired.pdb", archive_hashes["prepared/"+ident+"/repaired.pdb"])
        if prep["outputs"]["repaired.pdb"] != archive_hashes["prepared/"+ident+"/repaired.pdb"]:
            raise RuntimeError("E_PREPARATION_ARCHIVE_HASH")
        reference = WORK / "20261010T152726Z_bench_f1/extract_attempt2" / ident / "crystal_ligand.sdf"
        attach_file(files, reference, extracts[ident]["outputs"]["crystal_ligand.sdf"])
        for seed in SEEDS:
            f1.require_cpu(study)
            hashes, receipt, source, _ = runner.source_inputs(protocol, pool_manifest, results, ident, seed)
            for name in runner.VALIDATION_NAMES:
                if "kite/" + name in hashes:
                    attach_file(files, source / name, hashes["kite/" + name])
            if "kite_receipt" in hashes:
                original = results.parent / "status" / ident / (str(seed) + ".json")
                if not original.exists():
                    original = original.with_name(str(seed) + "_invalid.json")
                attach_file(files, original, hashes["kite_receipt"])
            try:
                metadata = runner.classify(receipt, source, ident, seed)
                kite_failure = None
            except runner.TaskInvalid:
                if (ident, seed) != ("21ZF", 20261203):
                    raise RuntimeError("E_UNEXPECTED_KITE_INVALID") from None
                metadata, kite_failure = None, "E_KITE_FAILED"
            gbase = WORK / GNINA.name / "production"
            grel = "production/seals/" + ident + "/" + str(seed) + ".json"
            gs = authenticated_seal(files, gbase / "seals" / ident / (str(seed) + ".json"),
                                    gbase, ident, seed, gm[grel])
            entry = effective[(ident, seed)]
            pp = Path(entry["seal_path"])
            pbase = pp.parent.parent.parent
            ps = authenticated_seal(files, pp, pbase, ident, seed, entry["seal_sha256"])
            if (ps["status"] == "OK") != (kite_failure is None):
                raise RuntimeError("E_POOL_UPSTREAM_STATUS")
            tasks.append(dict(pdb_id=ident, seed=seed, failure=None, receptor=receptor,
                              reference=str(reference), kite_source=str(source), metadata=metadata,
                              kite_failure=kite_failure, gnina_status=gs["status"],
                              gnina_sdf=str(gbase / "results" / ident / str(seed) / "out.sdf"),
                              pool_tsv=str(pbase / "results" / ident / str(seed) / "pool_rescore.tsv")))
    if len(tasks) != 4536 or sum(failed_cases.values()) != 116 or failed_cases["E_PDB_FORMAT"] != 23:
        raise RuntimeError("E_CORRECTED_IDENTITY")
    contract = dict(kind="bench_f3_rows", utc=datetime.now(timezone.utc).isoformat(), ids=ids,
                    tasks=tasks, files=files, freeze_sha256=sha(study / "protocol_freeze.json"),
                    builder_sha256=sha(__file__), n_rows=31752, arms=list(ARMS), seeds=list(SEEDS),
                    preparation_failure_counts=dict(failed_cases),
                    selection_source="tools/kite_judge_test.py:picks; package/kite_judge/dock_pipeline.py:arm_order,write_features_tsv,write_ranked_sdf",
                    scores={"h0":"chemplp_total (returned ChemPLP)", "h1":"h1_prob", "h2":"h2_score",
                            "vina":"vina_total (INTER + INTRA, kite_judge_feat.parse_vina_terms)",
                            "gnina":"CNNscore of first output pose", "gnina_pool":"CNNscore of selected pool pose", "ceiling":None},
                    mapping="bench_f.f3_mapping.mapping_targets_noh + evalkit.Context.rmsd; RemoveHsParameters.removeDefiningBondStereo=True, all other parameters default; positions from the same stripped query atom order; no fit; unchanged chemistry/stereo/symmetry/signature gates",
                    mapping_failure="E_MAPPING; no matching pose is assigned zero; ceiling uses mapped candidates, E_MAPPING if none",
                    receptor="F2 prepared/repaired.pdb; preparation asserts heavy atom coverage equal to receptor.pdbqt",
                    pb=dict(version="0.6.5", config="dock", mol_true=None, max_workers=0,
                            execution_override="energy_ratio num_threads=1, scientific parameters unchanged"),
                    no_analysis=True, public_output="row counts, schema, statuses and hashes only")
    for name in ("src/kitedock/evalkit.py", "tools/kite_judge_test.py", "tools/kite_judge_feat.py",
                 "tools/kite_k0.py", "package/kite_judge/dock_pipeline.py", "tools/bench_f/f1.py", "tools/bench_f/f3_mapping.py"):
        attach_file(contract["files"], ROOT / name)
    pbroot = Path.home() / "kite_wsl/pb_lib/posebusters"
    for p in sorted(pbroot.rglob("*")):
        if p.suffix in (".py", ".yml"):
            attach_file(contract["files"], p)
    save_new(study / "rows_contract_freeze.json", contract)
    print(json.dumps(dict(status="ROWS_CONTRACT_FROZEN", cases=1512, tasks=4536, rows=31752,
                          input_files=len(files), failed_cases=dict(failed_cases))), flush=True)
    return contract


def initialize_worker():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    # Never let third-party diagnostics expose values on real runs.
    logging.disable(logging.CRITICAL)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    sys.path.append(str(Path.home() / "kite_wsl/pb_lib"))
    sys.path.insert(0, str(ROOT / "package"))
    import posebusters
    if posebusters.__version__ != "0.6.5":
        raise RuntimeError("E_PB_VERSION")
    global PB, ORDER
    PB = posebusters.PoseBusters(config="dock", max_workers=0)
    for m in PB.config["modules"]:
        if m.get("function") == "energy_ratio":
            m.setdefault("parameters", {})["num_threads"] = 1
    ORDER = module(ROOT / "package/kite_judge/dock_pipeline.py", "kite_judge.dock_pipeline").arm_order


def mapped_rmsd(mol, reference):
    from kitedock import evalkit
    from bench_f.f3_mapping import mapping_targets_noh, strip_hydrogens
    query = strip_hydrogens(mol)
    ctx = object.__new__(evalkit.Context)
    # Already stripped query is passed to mapping; a second removal preserves
    # its atom order. Positions use this exact fully stripped query.
    ctx.targets = mapping_targets_noh(query, reference)
    result = ctx.rmsd(query.GetConformer().GetPositions())
    if not math.isfinite(result):
        raise ValueError("E_MAPPING_NONFINITE")
    return result


def pose_result(mol, reference, receptor):
    if mol is None:
        return "E_MAPPING", None, False, "SDF_LOAD_FAILED"
    try:
        value = mapped_rmsd(mol, reference)
    except Exception as e:
        return "E_MAPPING", None, False, str(e)
    table = PB.bust(mol_pred=mol, mol_cond=Path(receptor), mol_true=None, full_report=False)
    if len(table) != 1 or not len(table.columns):
        raise RuntimeError("E_PB_REPORT_SCHEMA")
    valid = bool(table.fillna(False).astype(bool).to_numpy().all())
    return "ok", value, valid, None


def task_rows(task):
    from rdkit import Chem
    ident, seed = task["pdb_id"], task["seed"]
    if task.get("failure"):
        return failure_rows(ident, seed, task["failure"]), []
    output, reasons, cache = [], [], {}

    def append(arm, mol, score, token):
        if token not in cache:
            cache[token] = pose_result(mol, task["reference"], task["receptor"])
        status, rmsd, pb, reason = cache[token]
        output.append(dict(pdb_id=ident, arm=arm, seed=seed, status=status, rmsd=rmsd,
                           pb_valid=pb, score=score if status == "ok" else None))
        if reason:
            reasons.append(dict(pdb_id=ident, seed=seed, arm=arm, status=status, reason=reason, message=reason))

    if task["gnina_status"] != "OK":
        output.extend(failure_rows(ident, seed, "E_GNINA_FAILED", ("gnina",)))
    else:
        supplier = Chem.SDMolSupplier(task["gnina_sdf"], removeHs=False)
        mol = supplier[0] if len(supplier) else None
        score = finite(mol.GetProp("CNNscore")) if mol is not None else None
        append("gnina", mol, score, "gnina")
    if task["kite_failure"]:
        output.extend(failure_rows(ident, seed, task["kite_failure"], tuple(a for a in ARMS if a != "gnina")))
        return output, reasons
    source = Path(task["kite_source"])
    with (source / "features.tsv").open() as f:
        features = list(csv.DictReader(f, delimiter="\t"))
    picked = selection(features, ORDER)
    ranked = list(Chem.SDMolSupplier(str(source / "ranked_poses.sdf"), removeHs=False))
    pool = original_pool(ranked, task["metadata"]["order"])
    for index, (mol, feature) in enumerate(zip(pool, features)):
        if mol is not None and (mol.GetProp("KITE_JUDGE_SOURCE") != feature["src"] or
                                int(mol.GetProp("KITE_JUDGE_ENGINE_RANK")) != int(feature["engine_rank"])):
            raise RuntimeError("E_SDF_FEATURE_IDENTITY")
    score_fields = dict(h0="chemplp_total", h1="h1_prob", h2="h2_score", vina="vina_total")
    for arm, index in picked.items():
        append(arm, pool[index], optional_score(features[index][score_fields[arm]]), index)
    with Path(task["pool_tsv"]).open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    index, score = pool_pick(records, len(pool))
    append("gnina_pool", pool[index], score, index)
    mapped, mapping_errors = [], Counter()
    for index, mol in enumerate(pool):
        try:
            if mol is not None:
                mapped.append((mapped_rmsd(mol, task["reference"]), index))
        except Exception as exc:
            mapping_errors[str(exc)] += 1
    if not mapped:
        output.extend(failure_rows(ident, seed, "E_MAPPING", ("ceiling",)))
        reasons.append(dict(pdb_id=ident, seed=seed, arm="ceiling", status="E_MAPPING", reason="NO_MAPPABLE_POOL_POSE",
                            message="; ".join(sorted(mapping_errors)) or "SDF_LOAD_FAILED",
                            candidate_exception_messages=dict(mapping_errors)))
    else:
        _, index = min(mapped)
        append("ceiling", pool[index], None, index)
    return sorted(output, key=lambda r: ARMS.index(r["arm"])), reasons


def build(study, workers):
    from bench_f import f1
    f1.require_cpu(study)
    c = read(study / "rows_contract_freeze.json")
    verify(__file__, c["builder_sha256"])
    verify(study / "protocol_freeze.json", c["freeze_sha256"])
    for path, digest in c["files"].items():
        verify(path, digest)
    native = WORK / study.name
    native.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    # Redirect OS-level stderr too: RDKit/InChI can bypass Python logging.
    sink = os.open(os.devnull, os.O_WRONLY)
    os.dup2(sink, 2)
    os.close(sink)
    with (native / "rows.jsonl").open("x") as f, (native / "mapping_reasons.jsonl").open("x") as reasons:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
            # Keep each case's three seeds on one process, allowing PB's own
            # conformation-ensemble cache to be shared without changing checks.
            for number, (rows, failures) in enumerate(pool.map(task_rows, c["tasks"], chunksize=3), 1):
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                for record in failures:
                    reasons.write(json.dumps(record) + "\n")
                if number % 100 == 0:
                    f.flush()
                    print(json.dumps(dict(status="BUILDING_ROWS", completed_tasks=number, total_tasks=len(c["tasks"]))), flush=True)
    receipt = validate(native / "rows.jsonl", c["ids"])
    receipt.update(rows_path=str(native / "rows.jsonl"), mapping_reasons_sha256=sha(native / "mapping_reasons.jsonl"),
                   seconds=time.monotonic()-start, workers=workers, contract_sha256=sha(study / "rows_contract_freeze.json"))
    for path, digest in c["files"].items():
        verify(path, digest)
    save_new(study / "rows_validation.json", receipt)
    save_new(native / "completion.json", receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("preflight", "build", "validate"))
    ap.add_argument("--study", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ns = ap.parse_args(argv)
    if not 1 <= ns.workers <= 8:
        raise ValueError("E_WORKER_COUNT")
    if ns.command == "preflight":
        preflight(ns.study)
    elif ns.command == "build":
        build(ns.study, ns.workers)
    else:
        c = read(ns.study / "rows_contract_freeze.json")
        print(json.dumps(validate(WORK / ns.study.name / "rows.jsonl", c["ids"])))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Values in exceptions are intentionally withheld, including worker tracebacks.
        print(json.dumps(dict(status="STOPPED_TECHNICAL_ERROR", exception_type=type(exc).__name__)), flush=True)
        raise SystemExit(1) from None
