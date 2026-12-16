"""Addendum 5 offline builders and standalone future TRUBA workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

SEEDS = (20261201, 20261202, 20261203)
GNINA_FILES = ("receptor.pdbqt", "query.sdf", "box.json")
IMAGE_SHA = "e9b29f8c0f25befdf6dccc1be6baf083bef3d66a1025a699092558496a2acf59"
ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "artifacts/20261010T190500Z_bench_f2_prep"
F1 = ROOT / "artifacts/20261010T152726Z_bench_f1"
PARENT_SHA = "438b9fed24d8a16544deeaa5873b465e973ecaee9d0781b3a151c08ead7411d1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(p)


def utc():
    return datetime.now(timezone.utc).isoformat()


def manifest(folder):
    folder = Path(folder)
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise RuntimeError("E_BUNDLE_SYMLINK")
        if p.is_file() and p.name != "MANIFEST_SHA256.json":
            files[p.relative_to(folder).as_posix()] = sha(p)
    write(folder/"MANIFEST_SHA256.json", {"algorithm":"SHA256", "files":files})
    return files


def verify_files(folder, expected):
    for name, digest in expected.items():
        p = Path(folder)/name
        if not p.is_file() or p.is_symlink() or sha(p) != digest:
            raise RuntimeError("E_HASH: " + name)


def prepared_ids(rows):
    ids = sorted(r["pdb_id"] for r in rows if r["status"] == "OK")
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Z0-9]{4}", i) for i in ids):
        raise RuntimeError("E_CASE_IDS")
    return ids


def copy_inputs(source, dest, names):
    dest = Path(dest)
    dest.mkdir(parents=True)
    hashes = {}
    for n in names:
        p = Path(source)/n
        if not p.is_file() or p.is_symlink():
            raise RuntimeError("E_INPUT: " + n)
        hashes[n] = sha(p)
        shutil.copyfile(p, dest/n)
    verify_files(dest, hashes)
    return hashes


def gnina_command(case, seed, output, pool=None):
    case, output = Path(case), Path(output)
    bind = str(Path.cwd())
    if pool is not None:
        bind += "," + str(Path(os.environ["KITE_RESULTS"]).resolve())
    cmd = ["apptainer", "exec", "--bind", os.environ.get("GNINA_BIND", bind),
           os.environ["GNINA_IMAGE"], "gnina", "-r", str(case/"receptor.pdbqt"),
           "-l", str(pool if pool is not None else case/"query.sdf")]
    if pool is None:
        box = read(case/"box.json")
        for label, key in (("center", "center_A"), ("size", "size_A")):
            vals = box[key]
            if len(vals) != 3 or any(not math.isfinite(float(v)) for v in vals):
                raise RuntimeError("E_BOX")
            if key == "size_A" and any(float(v) <= 0 for v in vals):
                raise RuntimeError("E_BOX_SIZE")
            for axis, v in zip("xyz", vals):
                cmd += ["--"+label+"_"+axis, str(v)]
        cmd += ["--exhaustiveness", "8", "--num_modes", "9", "--seed", str(seed),
                "--cpu", "1", "--no_gpu", "-o", str(output/"out.sdf"), "--log", str(output/"gnina.log")]
    else:
        cmd += ["--score_only", "--cpu", "1", "--no_gpu"]
    return cmd


def sdf_count(path):
    # Future pool worker checks delimiters only; it does not inspect coordinates.
    return sum(line.strip() == "$$$$" for line in Path(path).read_text().splitlines())


def rescore_rows(log, order, count):
    if (len(order) != count or sorted(order) != list(range(count))
            or any(type(i) is not int for i in order)):
        raise RuntimeError("E_POOL_ORDER")
    found = []
    current = None
    patterns = {"vina_affinity": r"^\s*Affinity:\s*([-+0-9.eE]+)",
                "CNNscore": r"^\s*CNNscore:\s*([-+0-9.eE]+)",
                "CNNaffinity": r"^\s*CNNaffinity:\s*([-+0-9.eE]+)"}
    for line in log.splitlines():
        for key, pattern in patterns.items():
            match = re.match(pattern, line)
            if not match:
                continue
            if key == "vina_affinity":
                if current is not None:
                    found.append(current)
                current = {}
            if current is None or key in current:
                raise RuntimeError("E_GNINA_SCORE_ORDER")
            v = float(match.group(1))
            if not math.isfinite(v):
                raise RuntimeError("E_GNINA_NONFINITE")
            current[key] = v
    if current is not None:
        found.append(current)
    if len(found) != count or any(set(r) != set(patterns) for r in found):
        raise RuntimeError("E_GNINA_SCORE_COUNT")
    return [dict(pool_index=i, **row) for i, row in zip(order, found)]


def write_rescore(path, rows):
    fields = ("pool_index", "CNNscore", "CNNaffinity", "vina_affinity")
    Path(path).write_text("\t".join(fields)+"\n"+"".join(
        "\t".join(str(r[k]) for k in fields)+"\n" for r in rows))


def boltz_yaml(chains, smiles):
    # JSON quoted scalars are valid YAML and preserve SMILES and arbitrary chain ids.
    if not chains or not smiles:
        raise RuntimeError("E_BOLTZ_INPUT")
    lines = ["version: 1", "sequences:"]
    for chain, seq in sorted(chains.items()):
        if not seq or not re.fullmatch(r"[A-Z]+", seq):
            raise RuntimeError("E_CANONICAL_SEQUENCE")
        ident = hashlib.sha1(seq.encode()).hexdigest()
        lines += ["  - protein:", "      id: "+json.dumps(chain),
                  "      sequence: "+json.dumps(seq), "      msa: msas/"+ident+".a3m"]
    ligand = next((name for name in ['LG']+[f'L{i}' for i in range(1000)] if name not in chains),None)
    if ligand is None:
        raise RuntimeError('E_LIGAND_ID')
    lines += ["  - ligand:", "      id: "+json.dumps(ligand), "      smiles: "+json.dumps(smiles)]
    return "\n".join(lines)+"\n"


def fasta_sequences(path):
    result, name, seq = {}, None, []
    for line in Path(path).read_text().splitlines()+[">"]:
        if line.startswith(">"):
            if name is not None:
                s = "".join(seq)
                if hashlib.sha1(s.encode()).hexdigest() != name or not re.fullmatch(r"[A-Z]+", s):
                    raise RuntimeError("E_FASTA_SEQUENCE")
                if name in result:
                    raise RuntimeError("E_FASTA_DUPLICATE")
                result[name] = s
            name, seq = line[1:], []
        elif line:
            seq.append(line.strip())
    return result


def validate_a3m(text, sequence):
    lines = text.strip().splitlines()
    if len(lines) < 2 or not lines[0].startswith(">"):
        raise RuntimeError("E_MSA_FORMAT")
    query = []
    for line in lines[1:]:
        if line.startswith(">"):
            break
        query.append(line.strip())
    if "".join(query) != sequence:
        raise RuntimeError("E_MSA_QUERY")


def fetch_msas(bundle, client=None):
    """Only the future explicitly invoked fetch command can contact ColabFold."""
    bundle = Path(bundle)
    if client is None:
        from importlib.metadata import version
        if version("boltz") != "2.2.1":
            raise RuntimeError("E_BOLTZ_VERSION")
        from boltz.data.msa.mmseqs2 import run_mmseqs2
        client = run_mmseqs2
    sequences = fasta_sequences(bundle/"sequences_unique.fasta")
    msa = bundle/"msas"
    msa.mkdir(exist_ok=True)
    for ident, seq in sorted(sequences.items()):
        out, seal = msa/(ident+".a3m"), msa/(ident+".seal.json")
        if seal.exists():
            verify_files(msa, read(seal)["files"])
            validate_a3m(out.read_text(), seq)
            continue
        if out.exists():
            raise RuntimeError("E_UNSEALED_MSA: " + ident)
        # Boltz 2.2.1 own client returns list[str], despite its stale tuple annotation.
        result = client([seq], str(bundle/"msa_work"/ident), use_env=True, use_pairing=False)
        if not isinstance(result, list) or len(result) != 1:
            raise RuntimeError("E_MSA_CLIENT_RESULT")
        validate_a3m(result[0], seq)
        out.write_text(result[0])
        write(seal, {"sequence_sha1":ident, "files":{out.name:sha(out)}, "utc":utc()})
    write(bundle/"MSA_MANIFEST_SHA256.json", {"files":{
        ("msas/"+k+".a3m"):sha(msa/(k+".a3m")) for k in sequences}})
    return len(sequences)


def boltz_command(bundle, ident, seed):
    return [os.environ["BOLTZ"], "predict", str(Path(bundle)/"cases"/(ident+".yaml")),
            "--cache", os.environ["BOLTZ_CACHE"], "--out_dir", str(Path(bundle)/"out"/ident/str(seed)),
            "--seed", str(seed)]


def resume(bundle, ident, seed, inputs):
    b = Path(bundle)
    seal = b/"seals"/ident/(str(seed)+".json")
    if seal.exists():
        r = read(seal)
        if r["inputs"] != inputs:
            raise RuntimeError("E_RESUME_INPUT_CHANGED")
        verify_files(b, r["outputs"])
        verify_files(b, r.get("diagnostics", {}))
        actual = {p.relative_to(b).as_posix() for p in (b/"results"/ident/str(seed)).rglob("*") if p.is_file()}
        if actual != set(r["outputs"]):
            raise RuntimeError("E_RESUME_OUTPUT_SET")
        return r
    for root in ("results", "out", "work"):
        if (b/root/ident/str(seed)).exists():
            raise RuntimeError("E_UNSEALED_RESULT: preserve incomplete task")
    return None


def task(bundle, mode, ident, seed):
    """Future worker, never invoked against benchmark data during local building."""
    b = Path(bundle).resolve()
    m = read(b/"MANIFEST_SHA256.json")["files"]
    names = ["run_task.py", "tasks.tsv", "protocol.json"]
    if mode == "boltz":
        names += ["cases/"+ident+".yaml", "chain_sequences.json"]
    else:
        names += ["cases/"+ident+"/"+n for n in (GNINA_FILES if mode == "gnina" else ("receptor.pdbqt",))]
    verify_files(b, {n:m[n] for n in names})
    inputs = {n:m[n] for n in names}
    if mode == "pool":
        source = Path(os.environ["KITE_RESULTS"])/ident/str(seed)
        for n in ("ranked_poses.sdf", "dock_result.json"):
            inputs["kite/"+n] = sha(source/n)
    if mode == "boltz":
        sequences = read(b/"chain_sequences.json")[ident]
        for seq in sequences.values():
            h = hashlib.sha1(seq.encode()).hexdigest()
            p = b/"msas"/(h+".a3m")
            seal = read(p.with_name(h+".seal.json"))
            verify_files(b/"msas", seal["files"])
            validate_a3m(p.read_text(), seq)
            inputs["msas/"+p.name] = sha(p)
    prior = resume(b, ident, seed, inputs)
    if prior:
        return prior["status"] == "OK"
    dest = b/"results"/ident/str(seed)
    dest.mkdir(parents=True)
    work = b/"work"/ident/str(seed)
    work.mkdir(parents=True)
    start = time.monotonic()
    code, error = -1, None
    try:
        if mode == "boltz":
            command = boltz_command(b, ident, seed)
        else:
            command = gnina_command(b/"cases"/ident, seed, dest, source/"ranked_poses.sdf" if mode == "pool" else None)
        with (work/"process.log").open("wb") as log:
            completed = subprocess.run(command, cwd=b, stdout=log, stderr=subprocess.STDOUT, check=False)
        code = completed.returncode
        if code != 0:
            log_text = (work/"process.log").read_text(errors="replace").lower()
            oom = code in (-9, 137) or any(t in log_text for t in ("out of memory", "outofmemory", "cuda oom"))
            raise RuntimeError("E_OOM" if oom else "E_PROCESS_EXIT_"+str(code))
        if mode == "gnina":
            required = [dest/"out.sdf", dest/"gnina.log"]
        elif mode == "pool":
            order = read(source/"dock_result.json")["order"]
            rows = rescore_rows((work/"process.log").read_text(), order, sdf_count(source/"ranked_poses.sdf"))
            write_rescore(dest/"pool_rescore.tsv", rows)
            required = [dest/"pool_rescore.tsv"]
        else:
            pred = b/"out"/ident/str(seed)/("boltz_results_"+ident)/"predictions"/ident
            cif = pred/(ident+"_model_0.cif")
            confidence = pred/("confidence_"+ident+"_model_0.json")
            if not cif.is_file() or not confidence.is_file():
                raise RuntimeError("E_BOLTZ_RANK0_OUTPUT")
            # Only file presence and hashes; no structure or confidence inspection.
            for p in (cif, confidence):
                shutil.copyfile(p, dest/p.name)
            required = [dest/cif.name, dest/confidence.name]
        if any(not p.is_file() or not p.stat().st_size for p in required):
            raise RuntimeError("E_OUTPUT_MISSING")
    except Exception as exc:
        error = str(exc)
    outputs = {p.relative_to(b).as_posix():sha(p) for p in dest.rglob("*") if p.is_file()}
    status = "OK" if error is None else "FAILED"
    record = dict(pdb_id=ident, seed=seed, status=status, exit_code=code, error=error,
                  wall_s=time.monotonic()-start, inputs=inputs, outputs=outputs, utc=utc(),
                  diagnostics={p.relative_to(b).as_posix():sha(p) for p in work.rglob("*") if p.is_file()})
    # Exclusive ownership of results directory prevents competing workers overwriting seals.
    seal = b/"seals"/ident/(str(seed)+".json")
    write(seal, record)
    status_file = b/"status"/(ident+"_"+str(seed)+".tsv")
    status_file.parent.mkdir(exist_ok=True)
    status_file.write_text(f"{ident}\t{seed}\t{status}\t{code}\t{record['wall_s']:.6f}\n")
    return status == "OK"


def run_block(bundle, mode, index):
    b = Path(bundle).resolve()
    if mode != "boltz" and sha(os.environ["GNINA_IMAGE"]) != IMAGE_SHA:
        raise RuntimeError("E_GNINA_IMAGE_SHA256")
    pairs = [(i, int(s)) for i,s in (line.split() for line in (b/"tasks.tsv").read_text().splitlines())]
    if mode == "boltz":
        ids = sorted(set(i for i,s in pairs))
        blocks = contiguous_blocks(len(ids), 8)
        if index not in range(8):
            raise RuntimeError("E_JOB_INDEX")
        lo, hi = blocks[index]
        ok = True
        for ident in ids[lo:hi]:
            for seed in SEEDS:
                ok = task(b, mode, ident, seed) and ok
        return ok
    block = pairs[index*40:(index+1)*40]
    if not block or index < 0:
        raise RuntimeError("E_JOB_INDEX")
    with ThreadPoolExecutor(max_workers=40) as pool:
        return all(list(pool.map(lambda pair: task(b, mode, *pair), block)))


def contiguous_blocks(count, jobs):
    return [(count*i//jobs, count*(i+1)//jobs) for i in range(jobs)]


def slurm(mode, partition, part2=False):
    gpu = mode == "boltz"
    array = "0-7" if gpu else "0" if partition == "debug" else "0-4" if part2 else "0-39"
    resources = "#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=20\n#SBATCH --gres=gpu:1" if gpu else "#SBATCH --ntasks=40\n#SBATCH --cpus-per-task=1"
    check = "" if gpu else ('test -n "${GNINA_IMAGE:?set GNINA_IMAGE}"\n'
        f'echo "{IMAGE_SHA}  $GNINA_IMAGE" | sha256sum -c -\n')
    threads = "${SLURM_CPUS_PER_TASK:-20}" if gpu else "1"
    return f'''#!/bin/bash
#SBATCH --partition={partition}
#SBATCH --nodes=1
{resources}
#SBATCH --array={array}
#SBATCH --time=03:00:00
set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:?}}"
export OMP_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads} MKL_NUM_THREADS={threads}
{check}INDEX=$((SLURM_ARRAY_TASK_ID + {100 if part2 else 0}))
"${{PYTHON:-python3}}" run_task.py block --mode {mode} --bundle "$PWD" --index "$INDEX"
'''


def submit_template(mode):
    original = (ROOT/"artifacts/20261009T072219Z_runner/submit_next.sh.txt").read_text()
    # Names only, retaining QOS capacity and MaxArraySize boundary algorithm verbatim.
    for old, new in (("run_kite_dock", "run_"+mode), ("kite-judge_2.0.0.sif", "gnina_1.3.3.sif"),
                     ("KITE_IMAGE", "GNINA_IMAGE"), ("f2_bundle", mode+"_bundle"),
                     ("f2_kite", "f2_"+mode), ("f2_submissions", "f2_"+mode+"_submissions"),
                     ("KITE/Vina", "GNINA")):
        original = original.replace(old, new)
    return original


def check_whitelist(bundle, mode):
    b = Path(bundle)
    allowed = (set(GNINA_FILES) if mode == "gnina" else {"receptor.pdbqt"})
    for p in b.rglob("*"):
        if not p.is_file():
            continue
        low = p.name.lower()
        if any(x in low for x in ("crystal_ligand", "reference_ligand", "box_ligand", "ligand_input")):
            raise RuntimeError("E_REFERENCE_WHITELIST: "+p.name)
        if p.suffix.lower() in (".pdb", ".cif"):
            raise RuntimeError("E_COORDINATE_WHITELIST: "+p.name)
        if p.is_relative_to(b/"cases"):
            if mode == "boltz":
                if p.suffix != ".yaml":
                    raise RuntimeError("E_BOLTZ_WHITELIST")
            elif p.name not in allowed:
                raise RuntimeError("E_CASE_WHITELIST")


def scaffold(bundle, mode, ids, protocol):
    b = Path(bundle)
    if b.exists() and list(b.iterdir()):
        raise RuntimeError("E_BUNDLE_EXISTS")
    b.mkdir(exist_ok=True)
    (b/"cases").mkdir()
    (b/"tasks.tsv").write_text("".join(f"{i}\t{s}\n" for i in ids for s in SEEDS))
    write(b/"protocol.json", protocol)
    shutil.copyfile(Path(__file__), b/"run_task.py")
    for partition, suffix in (("barbun-cuda", "") if mode == "boltz" else ("barbun", ""),):
        (b/("run_"+mode+suffix+".slurm")).write_text(slurm(mode, partition))
    if mode != "boltz":
        (b/("run_"+mode+"_part2.slurm")).write_text(slurm(mode, "barbun", True))
        (b/("run_"+mode+"_debug.slurm")).write_text(slurm(mode, "debug"))
        (b/"submit_next.sh").write_text(submit_template(mode))
        (b/"next_index.txt").write_text("0\n")
    else:
        (b/"msas").mkdir()
        (b/"fetch_msas.sh").write_text('#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")"\n"${BOLTZ_PYTHON:?set installed Boltz python}" run_task.py fetch --bundle "$PWD"\n')
    (b/"README.txt").write_text(
        "Local Addendum 5 delivery. No runs or submissions performed.\n"
        "Run from this bundle root with a shared writable absolute path.\n"
        "Results: results/<pdb_id>/<seed>/; seals/: immutable success or failure receipts; status/: task lines.\n"
        "Never overwrite sealed results. Incomplete directories stop; preserve them.\n"
        "The preparation denominator remains 1489; these arms have exactly 1396 prepared cases.\n"
        + ("Set BOLTZ (2.2.1 executable), BOLTZ_CACHE, PYTHON and BOLTZ_PYTHON.\n"
           "First run fetch_msas.sh on login node, then preserve and verify MSA seals for all seeds.\n"
           "Each unique sequence uses the own Boltz ColabFold client with environment database, unpaired.\n"
           "This explicit per-sequence MSA contract implements Addendum 5; no online MSA during prediction.\n"
           "8 contiguous case blocks, one GPU and 20 cores/job; all three seeds sequential.\n"
           "Return only <id>_model_0.cif and confidence_<id>_model_0.json plus separate seals/status.\n"
           "Option B chain membership gives indirect pocket information, a bias in favor of Boltz-2 (P3).\n"
           if mode == "boltz" else
           "Set GNINA_IMAGE to the frozen SIF; PYTHON defaults to python3 on the host.\n"
           "105 node jobs, 40 one-thread tasks/node, last block 28 tasks; debug first 40.\n"
           "submit_next.sh keeps at most 40 submitted barbun jobs; arrays split at index 100.\n"
           + ("Set KITE_RESULTS to the returned KITE results root before executing pool rescoring.\n"
              "Score-only stdout must have one Affinity/CNNscore/CNNaffinity block per input record.\n"
              "pool_index is dock_result.json order in ranked SDF order. Later choose max CNNscore, tie pool_index.\n"
              if mode == "pool" else "Return out.sdf and gnina.log; selection later uses the first output pose.\n")))


def build(study, chains_path=None):
    from bench_f import f1
    study = Path(study)
    f1.require_cpu(study)
    parent = PARENT/"protocol_freeze.json"
    if sha(parent) != PARENT_SHA:
        raise RuntimeError("E_PARENT_PROTOCOL")
    source = (PARENT/"truba_bundle").resolve()
    m = read(source/"MANIFEST_SHA256.json")["files"]
    verify_files(source, m)
    ids = prepared_ids(read(source/"case_status.json"))
    if len(ids) != 1396:
        raise RuntimeError("E_PREPARED_COUNT")
    cached = Path('/home/user/.cache/uv/archive-v0/VRKEkCy0HQSLMgDE/boltz')
    protocol = dict(stage="DESIGN_F F2 Addendum 5", utc=utc(), parent_protocol_sha256=sha(parent),
        parent_bundle_manifest_sha256=sha(source/"MANIFEST_SHA256.json"), cases=len(ids), seeds=list(SEEDS),
        source_hashes={n:sha(ROOT/n) for n in ("tools/bench_f/f2_arms.py", "tests/test_bench_f2_arms.py",
            "docs/DESIGN_F_BENCHMARK.md", "docs/CODEX_PROMPT_BENCH_F1.md")},
        f1_record_hashes={n:sha(F1/n) for n in ("boltz_stats_records.json", "ligand_annotations.json")},
        boltz_local_source={n:sha(cached/n) for n in ("main.py", "data/msa/mmseqs2.py", "data/parse/schema.py")},
        settings=dict(gnina_version="1.3.3", gnina_sif_sha256=IMAGE_SHA, exhaustiveness=8, num_modes=9,
            cpu=1, no_gpu=True, cnn="default", boltz_version="2.2.1", boltz_chains="B",
            boltz_sampling="defaults", msa="own Boltz ColabFold client, one unpaired A3M per unique sequence reused across seeds"),
        no_network=True, no_truba=True, no_pose_inspection=True, no_rmsd=True,
        sequence_source="pending user decision: canonical sequence metadata missing in F1 stats")
    continuation = (study/"protocol_freeze.json").exists()
    if continuation:
        previous = read(study/"protocol_freeze.json")
        if chains_path is None or (study/"boltz_bundle").exists():
            raise RuntimeError("E_BUILD_EXISTS")
        for key in ("source_hashes", "parent_protocol_sha256", "parent_bundle_manifest_sha256", "f1_record_hashes", "boltz_local_source"):
            if previous[key] != protocol[key]:
                raise RuntimeError("E_CONTINUATION_CHANGED: "+key)
        protocol["previous_protocol_sha256"] = sha(study/"protocol_freeze.json")
    if chains_path:
        protocol["sequence_source"] = read(chains_path)["provenance"]
        protocol["sequence_receipt_sha256"] = sha(chains_path)
    if (study/"protocol_attempt1.json").exists():
        protocol["supersedes_build_protocol_sha256"] = sha(study/"protocol_attempt1.json")
        protocol["build_attempt1_status"] = "INTERRUPTED: native I/O correction; no arm runs"
    write(study/("protocol_boltz.json" if continuation else "protocol_freeze.json"), protocol)
    results = read(study/"build_receipt.json") if continuation else {}
    for mode in (("boltz",) if continuation else ("gnina", "pool", "boltz")):
        if mode == "boltz" and chains_path is None:
            continue
        b = f1.native_stage(study, mode+"_bundle")
        scaffold(b, mode, ids, protocol)
        receipts = {}
        if mode != "boltz":
            for ident in ids:
                receipts[ident] = copy_inputs(source/"cases"/ident, b/"cases"/ident,
                    GNINA_FILES if mode == "gnina" else ("receptor.pdbqt",))
            write(b/"input_copy_receipt.json", receipts)
        else:
            chains = read(chains_path)["sequences"]
            annotations = read(F1/"ligand_annotations.json")
            stats = {r["pdb_id"]:r for r in read(F1/"boltz_stats_records.json")}
            unique = {}
            for ident in ids:
                seqs = chains[ident]
                if sorted(seqs) != sorted(stats[ident]["chains_B"]) or sum(map(len,seqs.values())) != stats[ident]["protein_residues_B"]:
                    raise RuntimeError("E_F1_CHAIN_CHECK: "+ident)
                (b/"cases"/(ident+".yaml")).write_text(boltz_yaml(seqs, annotations[ident]["boltz_smiles"]))
                for seq in seqs.values():
                    unique[hashlib.sha1(seq.encode()).hexdigest()] = seq
            write(b/"chain_sequences.json", {i:chains[i] for i in ids})
            (b/"sequences_unique.fasta").write_text("".join(f">{h}\n{s}\n" for h,s in sorted(unique.items())))
            write(b/"case_blocks.json", [dict(job=i, start=lo, stop=hi, cases=hi-lo, tasks=(hi-lo)*3)
                for i,(lo,hi) in enumerate(contiguous_blocks(len(ids),8))])
        check_whitelist(b, mode)
        scripts = [p for p in sorted(b.iterdir()) if p.suffix in (".sh", ".slurm")]
        for p in scripts:
            subprocess.run(["bash", "-n", str(p)], check=True)
        files = manifest(b)
        results[mode] = dict(bundle=str(b), cases=len(ids), tasks=len(ids)*3,
            jobs=8 if mode == "boltz" else math.ceil(len(ids)*3/40), files=len(files),
            manifest_sha256=sha(b/"MANIFEST_SHA256.json"), bash_n=[p.name for p in scripts])
    write(study/"build_receipt.json", results)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("build", "block", "fetch"))
    ap.add_argument("--study", type=Path)
    ap.add_argument("--chains", type=Path)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--mode", choices=("gnina", "pool", "boltz"))
    ap.add_argument("--index", type=int)
    ns = ap.parse_args(argv)
    if ns.command == "build":
        if ns.study.resolve().parent != ROOT/"artifacts" or not ns.study.name.endswith("_bench_f2_gnina_boltz"):
            ap.error("new artifacts study required")
        print(json.dumps(build(ns.study, ns.chains), indent=2))
    elif ns.command == "fetch":
        print(fetch_msas(ns.bundle))
    else:
        return 0 if run_block(ns.bundle, ns.mode, ns.index) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
