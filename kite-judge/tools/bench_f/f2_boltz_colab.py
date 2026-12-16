"""Addendum 7 portable, sealed Boltz runtime. Production CLI is opt-in."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

SEEDS = (20261201, 20261202, 20261203)
CLASSES = ("LOCAL", "L4", "BIG")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation prevents replacing an earlier receipt. Rename the
    # complete temporary file over our own reservation (Drive FUSE has no links).
    temporary = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    with temporary.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        with path.open("x"):
            pass
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def verify(path, digest):
    if not Path(path).is_file() or sha(path) != digest:
        raise RuntimeError("E_HASH: " + str(path))


def safe_file(root, relative):
    p = Path(root) / relative
    if p.is_symlink() or not p.resolve().is_relative_to(Path(root).resolve()):
        raise RuntimeError("E_UNSAFE_PATH")
    return p


def package_whitelist(bundle, ids):
    fixed = {"README.md", "boltz_runtime.py", "instrument_boltz.py", "collect_colab_results.py",
             "fetch_msas_wsl.sh", "run_local.sh", "Boltz_Colab.ipynb", "protocol.json",
             "tasks.json", "tasks.tsv", "chunks.json", "chain_sequences.json",
             "sequences_unique.fasta", "MANIFEST_SHA256.json"}
    expected = fixed | {"cases/"+i+".yaml" for i in ids}
    actual = set()
    for p in Path(bundle).rglob("*"):
        if p.is_symlink():
            raise RuntimeError("E_PACKAGE_SYMLINK")
        if p.is_file():
            actual.add(str(p.relative_to(bundle)))
    if actual != expected:
        raise RuntimeError("E_PACKAGE_WHITELIST")
    return dict(files=len(actual),cases=len(ids),no_coordinate_inputs=True,no_comparator_outputs=True)


@contextmanager
def locked(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("E_RUNNER_BUSY") from None
        try:
            yield f.fileno()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def verify_bundle(bundle):
    b = Path(bundle)
    manifest = read(b/"MANIFEST_SHA256.json")
    for name, digest in manifest["files"].items():
        verify(safe_file(b, name), digest)
    return read(b/"protocol.json")


def sequences(path):
    result, ident, parts = {}, None, []
    for line in Path(path).read_text().splitlines() + [">"]:
        if line.startswith(">"):
            if ident is not None:
                seq = "".join(parts)
                if not re.fullmatch("[A-Z]+", seq) or hashlib.sha1(seq.encode()).hexdigest() != ident or ident in result:
                    raise RuntimeError("E_FASTA")
                result[ident] = seq
            ident, parts = line[1:], []
        elif line:
            parts.append(line.strip())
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


def verify_msa(directory, ident, sequence):
    seal = read(directory/(ident+".seal.json"))
    if seal["sequence_sha1"] != ident or set(seal["files"]) != {ident+".a3m"}:
        raise RuntimeError("E_MSA_SEAL")
    verify(safe_file(directory, ident+".a3m"), seal["files"][ident+".a3m"])
    validate_a3m((directory/(ident+".a3m")).read_text(), sequence)
    return seal["files"][ident+".a3m"]


def verify_msas(bundle, directory):
    b, directory = Path(bundle), Path(directory)
    protocol = verify_bundle(b)
    seqs = sequences(b/"sequences_unique.fasta")
    if len(seqs) != protocol["unique_sequences"]:
        raise RuntimeError("E_MSA_COUNT")
    files = {i+".a3m":verify_msa(directory, i, s) for i,s in sorted(seqs.items())}
    manifest = read(directory/"MSA_MANIFEST_SHA256.json")
    if manifest["files"] != files or manifest["sequence_fasta_sha256"] != sha(b/"sequences_unique.fasta"):
        raise RuntimeError("E_MSA_MANIFEST")
    return files


def boltz_client(seqs, prefix, **kwargs):
    if importlib.metadata.version("boltz") != "2.2.1":
        raise RuntimeError("E_BOLTZ_VERSION")
    from boltz.data.msa.mmseqs2 import run_mmseqs2
    return run_mmseqs2(seqs, prefix, **kwargs)


def replace_ligand_id(text, ident, protein_ids):
    """Record 20: edit the sole ligand id line, preserve every other byte."""
    if not re.fullmatch(r"[A-Za-z0-9]{1,4}", ident) or ident in protein_ids:
        raise RuntimeError("E_LIGAND_ID")
    lines = text.splitlines(keepends=True)
    starts = [i for i,line in enumerate(lines) if line.strip() == "- ligand:"]
    if len(starts) != 1:
        raise RuntimeError("E_LIGAND_ID_LINE")
    index = starts[0]+1
    if index >= len(lines) or not re.fullmatch(r'      id: "[^"\n]+"\n', lines[index]):
        raise RuntimeError("E_LIGAND_ID_LINE")
    lines[index] = '      id: '+json.dumps(ident)+'\n'
    return ''.join(lines)


def parse_boltz_yaml(path, mol_dir):
    if importlib.metadata.version("boltz") != "2.2.1":
        raise RuntimeError("E_BOLTZ_VERSION")
    from boltz.data.parse.yaml import parse_yaml
    # Stock parser builds input conformers internally. Discard its returned
    # Target immediately; no prediction, coordinates or model values are read.
    parse_yaml(Path(path), ccd={}, mol_dir=Path(mol_dir), boltz2=True)


def preflight_binding(bundle, msas, cache):
    return dict(bundle_manifest_sha256=sha(Path(bundle)/"MANIFEST_SHA256.json"),
                msa_manifest_sha256=sha(Path(msas)/"MSA_MANIFEST_SHA256.json"),
                runtime_sha256=sha(Path(__file__)), mols_directory=str((Path(cache)/"mols").resolve()),
                boltz="2.2.1", boltz2=True)


def require_preflight(bundle, msas, cache, output):
    path = Path(output)/"preflight.json"
    try:
        receipt = read(path)
        ids = sorted(read(Path(bundle)/"chain_sequences.json"))
        cases = receipt['cases']
        valid = (receipt['binding'] == preflight_binding(bundle,msas,cache)
                 and receipt['status'] == 'OK' and receipt['counts'] == {'OK':len(ids)}
                 and [r['pdb_id'] for r in cases] == ids
                 and all(r['status']=='OK' and r['yaml_sha256']==sha(Path(bundle)/'cases'/(r['pdb_id']+'.yaml')) for r in cases))
    except (OSError, ValueError, KeyError, TypeError):
        valid = False
    if not valid:
        raise RuntimeError('E_PREFLIGHT_REQUIRED')
    return receipt


def preflight(bundle, msas, cache, output, *, parser=None):
    """CPU-only input parsing with absolute read-only MSA paths, no prediction."""
    b, msas, cache, output = (Path(p).resolve() for p in (bundle,msas,cache,output))
    verify_bundle(b)
    verify_msas(b,msas)
    if not (cache/'mols').is_dir():
        raise RuntimeError('E_MOLS_CACHE')
    if (output/'preflight.json').exists():
        return require_preflight(b,msas,cache,output)
    output.mkdir(parents=True,exist_ok=True)
    rows = []
    with locked(output/'preflight.lock'):
        # Stage only YAML text. No modifications or links under bundle/MSAs.
        with tempfile.TemporaryDirectory(prefix='preflight_',dir=output) as temp:
            for ident in sorted(read(b/'chain_sequences.json')):
                path = b/'cases'/(ident+'.yaml')
                row = dict(pdb_id=ident,yaml_sha256=sha(path),status='OK',error='')
                try:
                    text = path.read_text()
                    text,n = re.subn(r'(?m)^      msa: msas/([0-9a-f]{40}\.a3m)$',
                        lambda m:'      msa: '+json.dumps(str(msas/m[1])),text)
                    if n != len(read(b/'chain_sequences.json')[ident]):
                        raise RuntimeError('E_PREFLIGHT_MSA_PATH')
                    staged = Path(temp)/(ident+'.yaml')
                    staged.write_text(text)
                    (parser or parse_boltz_yaml)(staged,cache/'mols')
                except Exception as error:
                    row.update(status='ERROR',error=type(error).__name__+': '+str(error))
                rows.append(row)
        counts = dict(Counter(r['status'] for r in rows))
        receipt = dict(binding=preflight_binding(b,msas,cache),cases=rows,counts=counts,
                       status='OK' if all(r['status']=='OK' for r in rows) else 'ERROR',
                       CPU_only=True,prediction_started=False,MSAs_read_only=True)
        new_json(output/'preflight.json',receipt)
    if receipt['status'] != 'OK':
        raise RuntimeError('E_PREFLIGHT_FAILED')
    return receipt


def fetch_msas(bundle, directory, client=None):
    """Only this explicitly invoked command uses the public-sequence server."""
    b, directory = Path(bundle), Path(directory)
    protocol = verify_bundle(b)
    seqs = sequences(b/"sequences_unique.fasta")
    if len(seqs) != protocol["unique_sequences"]:
        raise RuntimeError("E_MSA_COUNT")
    directory.mkdir(parents=True, exist_ok=True)
    if client is None:
        import boltz
        verify(Path(boltz.__file__).parent/"data/msa/mmseqs2.py", protocol["boltz_source_hashes"]["data/msa/mmseqs2.py"])
    with locked(directory/"fetch.lock"):
        for ident, sequence in sorted(seqs.items()):
            out, seal = directory/(ident+".a3m"), directory/(ident+".seal.json")
            if seal.exists():
                verify_msa(directory, ident, sequence)
                continue
            if out.exists():
                raise RuntimeError("E_UNSEALED_MSA")
            result = (client or boltz_client)([sequence], str(directory/"client_work"/ident),
                                             use_env=True, use_pairing=False)
            if not isinstance(result, list) or len(result) != 1:
                raise RuntimeError("E_MSA_CLIENT_RESULT")
            validate_a3m(result[0], sequence)
            with out.open("x") as f:
                f.write(result[0])
            new_json(seal, dict(sequence_sha1=ident, files={out.name:sha(out)},
                               client="boltz 2.2.1 run_mmseqs2", use_env=True, use_pairing=False))
        payload = dict(sequence_fasta_sha256=sha(b/"sequences_unique.fasta"),
                       files={i+".a3m":verify_msa(directory, i, s) for i,s in sorted(seqs.items())})
        manifest = directory/"MSA_MANIFEST_SHA256.json"
        if manifest.exists():
            if read(manifest) != payload:
                raise RuntimeError("E_MSA_MANIFEST")
        else:
            new_json(manifest, payload)
    return dict(status="MSAS_SEALED", sequences=len(seqs), manifest_sha256=sha(manifest))


def cpu_gate(repo):
    runner = Path(repo)/"artifacts/20261009T072219Z_runner"
    marker, queue, current = runner/"done/127b_g8_tag_bench.rc", runner/"queue", runner/"current"
    receipt = dict(marker=marker.read_text().strip() if marker.is_file() else None,
                   queued=sorted(p.name for p in queue.iterdir()) if queue.is_dir() else None,
                   current=current.read_text().strip() if current.is_file() else "")
    if receipt['marker']!='0' or receipt['queued'] is None:
        raise RuntimeError('E_CPU_PREREQUISITE')
    if receipt != dict(marker="0", queued=[], current=""):
        raise RuntimeError("E_CPU_BUSY")
    return receipt


def process_start(pid):
    try:
        text=(Path("/proc")/str(pid)/"stat").read_text()
        fields=text.rsplit(")",1)[1].split()
        return None if fields[0]=="Z" else fields[19]
    except FileNotFoundError:
        return None


def launched_by_runner(repo):
    runner=Path(repo)/"artifacts/20261009T072219Z_runner"
    try:
        expected=int((runner/"runner.pid").read_text().strip())
    except (FileNotFoundError,ValueError):
        return False
    pid=os.getpid()
    while pid>1:
        if pid==expected:
            command=(Path("/proc")/str(pid)/"cmdline").read_bytes()
            return b"tools/wsl/runner.sh" in command
        try:
            text=(Path("/proc")/str(pid)/"stat").read_text()
            pid=int(text.rsplit(")",1)[1].split()[1])
        except FileNotFoundError:
            return False
    return False


def launch_after_runner(args, directory, repo):
    """Runner job is a light starter; detached worker waits for the strict gate."""
    if not launched_by_runner(repo):
        raise RuntimeError("E_CPU_BUSY")
    directory=Path(directory)/"launches"
    directory.mkdir(parents=True,exist_ok=True)
    with locked(directory/"launcher.lock"):
        for p in directory.glob("*/started.json"):
            old=read(p)
            current_start=process_start(old["pid"])
            if current_start is not None and current_start==old["process_start"]:
                raise RuntimeError("E_LAUNCH_ACTIVE")
        attempt=directory/uuid.uuid4().hex
        attempt.mkdir()
        command=[sys.executable,str(Path(__file__).resolve()),*args,"--wait-runner"]
        with (attempt/"worker.log").open("x") as log:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        new_json(attempt/"started.json",dict(pid=proc.pid,process_start=process_start(proc.pid),command=command,
            strict_cpu_gate_before_worker=True,runner_starter_only=True))
    return dict(status="DEFERRED_UNTIL_RUNNER_IDLE",pid=proc.pid,receipt=str(attempt/"started.json"))


def gpu_info():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True)
    rows = list(csv.reader(result.stdout.splitlines()))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise RuntimeError("E_SINGLE_GPU_REQUIRED")
    name, total, free, used = [s.strip() for s in rows[0]]
    return dict(name=name, total_mib=int(total), free_mib=int(free), used_mib=int(used))


def require_idle_gpu():
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if apps:
        raise RuntimeError("E_GPU_BUSY")
    if Path("/dev/dxg").exists():
        observed = subprocess.run(["fuser", "/dev/dxg"], capture_output=True, text=True)
        if observed.returncode not in (0, 1):
            raise RuntimeError("E_GPU_OBSERVER")
        for item in observed.stdout.split():
            if not item.isdigit():
                continue
            if int(item) == os.getpid():
                continue
            process = Path("/proc")/item
            try:
                command = (process/"cmdline").read_bytes().replace(b"\0", b" ").decode()
                state = (process/"status").read_text()
            except FileNotFoundError:
                continue
            if command and "Z (zombie)" not in state and "nvidia-smi" not in command:
                raise RuntimeError("E_GPU_BUSY")
    return dict(compute_apps=apps, live_other_dxg_holders=False)


def environment_record():
    import torch
    if importlib.metadata.version("boltz") != "2.2.1" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("E_ENVIRONMENT")
    import boltz
    source = Path(boltz.__file__).parent
    return dict(python=sys.version, boltz="2.2.1", torch=torch.__version__, cuda=torch.version.cuda,
                torch_init_sha256=sha(Path(torch.__file__)),
                boltz_source_hashes={n:sha(source/n) for n in ("main.py", "data/msa/mmseqs2.py", "data/parse/schema.py")})


def task_inputs(bundle, msa_directory, ident, msa_files):
    b = Path(bundle)
    chains = read(b/"chain_sequences.json")[ident]
    files = {"yaml":sha(b/"cases"/(ident+".yaml")), "protocol":sha(b/"protocol.json"),
             "manifest":sha(b/"MANIFEST_SHA256.json"),
             "msa_manifest":sha(Path(msa_directory)/"MSA_MANIFEST_SHA256.json")}
    for seq in chains.values():
        token = hashlib.sha1(seq.encode()).hexdigest()
        verify(Path(msa_directory)/(token+".a3m"), msa_files[token+".a3m"])
        files["msa/"+token] = msa_files[token+".a3m"]
    return files


def result_names(ident):
    return (ident+"_model_0.cif", "confidence_"+ident+"_model_0.json")


def verify_result(output, task, inputs=None):
    out = Path(output)
    ident, seed, cls = task["pdb_id"], task["seed"], task["gpu_class"]
    seal = read(out/"seals"/ident/(str(seed)+".json"))
    if (seal["pdb_id"], seal["seed"], seal["gpu_class"]) != (ident, seed, cls):
        raise RuntimeError("E_SEAL_IDENTITY")
    if inputs is not None and seal["inputs"] != inputs:
        raise RuntimeError("E_SEAL_INPUTS")
    folder = out/"results"/ident/str(seed)
    if seal["status"] == "OK":
        if set(seal["files"]) != set(result_names(ident)):
            raise RuntimeError("E_RESULT_WHITELIST")
    elif seal["status"] == "FAILED":
        if seal["files"]:
            raise RuntimeError("E_FAILED_FILES")
    else:
        raise RuntimeError("E_STATUS")
    actual = {p.name for p in folder.iterdir()} if folder.exists() else set()
    if actual != set(seal["files"]):
        raise RuntimeError("E_RESULT_WHITELIST")
    for name, digest in seal["files"].items():
        verify(safe_file(folder, name), digest)
    status = out/"status"/ident/(str(seed)+".tsv")
    expected = f"{ident}\t{seed}\t{cls}\t{seal['status']}\t{seal['reason']}\n"
    verify(status, seal["status_sha256"])
    if status.read_text() != expected:
        raise RuntimeError("E_STATUS_LINE")
    return seal


def commit_results(output, finished, task, inputs):
    out = Path(output)
    ident, seed = task["pdb_id"], task["seed"]
    seal_path = out/"seals"/ident/(str(seed)+".json")
    if seal_path.exists():
        return verify_result(out, task, inputs)
    data = finished["cases"][ident]
    folder = out/"results"/ident/str(seed)
    if data["status"] == "OK":
        folder.mkdir(parents=True, exist_ok=True)
        if not {p.name for p in folder.iterdir()} <= set(result_names(ident)):
            raise RuntimeError("E_RESULT_WHITELIST")
        for name, source in data["sources"].items():
            verify(source, data["files"][name])
            target = folder/name
            if target.exists():
                verify(target, data["files"][name])
            else:
                with target.open("xb") as f, Path(source).open("rb") as g:
                    shutil.copyfileobj(g, f)
                verify(target, data["files"][name])
    elif folder.exists() and any(folder.iterdir()):
        raise RuntimeError("E_FAILED_PARTIAL_OUTPUT")
    line = f"{ident}\t{seed}\t{task['gpu_class']}\t{data['status']}\t{data['reason']}\n"
    status_path = out/"status"/ident/(str(seed)+".tsv")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    if status_path.exists():
        if status_path.read_text() != line:
            raise RuntimeError("E_PARTIAL_STATUS")
    else:
        with status_path.open("x") as f:
            f.write(line)
    payload = dict(pdb_id=ident, seed=seed, gpu_class=task["gpu_class"], status=data["status"],
                   reason=data["reason"], files=data["files"], inputs=inputs,
                   chunk_receipt_sha256=finished["receipt_sha256"], status_sha256=sha(status_path),
                   wall_s=finished["wall_s"], gpu=finished["gpu"], environment=finished["environment"],
                   peak_gpu_memory=finished["peak_gpu_memory"],
                   chunk_process_crash=bool(finished.get('counted_nonzero_attempts')==3 and data['status']=='FAILED'))
    new_json(seal_path, payload)
    return payload


def gpu_smoke(python=None, runner=None, clock=None):
    """Fresh Boltz-Python process, fixed seed 0 and 1024-square float32 GEMM."""
    clock=clock or time.monotonic
    start=clock()
    script='''import json, math, torch
torch.manual_seed(0)
cpu=torch.randn((1024,1024),dtype=torch.float32)
gpu=torch.empty((1024,1024),dtype=torch.float32,device='cuda')
gpu.copy_(cpu)
product=gpu@gpu.T
torch.cuda.synchronize()
actual=float(product.diagonal().double().sum().cpu())
expected=float((cpu@cpu.T).diagonal().double().sum())
ok=math.isfinite(actual) and math.isfinite(expected) and abs(actual-expected)<=1e-3*abs(expected)
print(json.dumps(dict(ok=ok,error='' if ok else 'checksum mismatch')))
'''
    try:
        result=(runner or subprocess.run)([python or sys.executable,'-c',script],capture_output=True,text=True,timeout=60)
        if result.returncode:
            return dict(ok=False,error=(result.stderr or result.stdout or 'GPU smoke process failed').strip(),seconds=clock()-start)
        data=json.loads(result.stdout.strip().splitlines()[-1])
        return dict(ok=data.get('ok') is True,error=str(data.get('error','')),seconds=clock()-start)
    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired) as error:
        return dict(ok=False,error=str(error),seconds=clock()-start)


def checked_gate(gate, smoke):
    receipt=gate() if gate else {}
    health=receipt.get('gpu_smoke') if isinstance(receipt,dict) else None
    health=health if health is not None else smoke()
    if not health['ok']:
        raise RuntimeError('E_GPU_UNHEALTHY')
    return dict(gate=receipt,gpu_smoke=health)


def execute(command, cwd, log, metrics, lock_fd, *, wall_clock=None, mono_clock=None):
    wall_clock,mono_clock=wall_clock or time.time,mono_clock or time.monotonic
    wall_start,mono_start=wall_clock(),mono_clock()
    invocation = [sys.executable, str(Path(cwd)/"instrument_boltz.py"), str(metrics), *command[1:]]
    with Path(log).open("x") as f:
        proc = subprocess.Popen(invocation, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
        code = proc.wait()
    peaks = read(metrics) if Path(metrics).exists() else dict(status="E_PEAK_METRICS_UNAVAILABLE")
    wall_end,mono_end=wall_clock(),mono_clock()
    return dict(exit_code=code,wall_s=mono_end-mono_start,peak_gpu_memory=peaks,
        wall_start=wall_start,wall_end=wall_end,mono_start=mono_start,mono_end=mono_end,
        suspend_detected=(wall_end-wall_start)-(mono_end-mono_start)>120)


def run(bundle, output, msa_directory, cache, gpu_class, *, executor=None, gate=None, smoke=None, hardware=None, environment=None, max_chunks=None, scratch=None):
    """Immutable chunks and completion journals avoid retrying sealed tasks."""
    b, out, msa_directory, cache = map(Path, (bundle, output, msa_directory, cache))
    b, out, msa_directory, cache = (p.resolve() for p in (b,out,msa_directory,cache))
    scratch = Path(scratch).resolve() if scratch else out/"scratch"
    if max_chunks is not None and max_chunks < 1:
        raise RuntimeError("E_MAX_CHUNKS")
    verify_bundle(b)
    msa_files = verify_msas(b, msa_directory)  # Entire set, not only LOCAL chains.
    require_preflight(b,msa_directory,cache,out)  # Before GPU access or any attempt.
    protocol = read(b/"protocol.json")
    if gpu_class not in CLASSES:
        raise RuntimeError("E_GPU_CLASS")
    smoke=smoke or gpu_smoke
    with locked(out/"runner.lock") as lock_fd:
        checked_gate(gate,smoke)
        env = environment() if environment else environment_record()
        if env["boltz_source_hashes"] != protocol["boltz_source_hashes"]:
            raise RuntimeError("E_BOLTZ_SOURCE_HASH")
        for name, digest in protocol["model_weights"].items():
            verify(cache/name, digest)
        if not (cache/"mols").is_dir():
            raise RuntimeError("E_MOLS_CACHE")
        msa_link = b/"msas"
        if msa_link.exists() or msa_link.is_symlink():
            if msa_link.resolve() != msa_directory:
                raise RuntimeError("E_MSA_DIRECTORY_BINDING")
        else:
            msa_link.symlink_to(msa_directory, target_is_directory=True)
        tasks = {(r["pdb_id"],r["seed"]):r for r in read(b/"tasks.json")}
        performed = 0
        for chunk in read(b/"chunks.json"):
            if chunk["gpu_class"] != gpu_class:
                continue
            seed = chunk["seed"]
            entries = [tasks[(ident,seed)] for ident in chunk["ids"]]
            inputs = {r["pdb_id"]:task_inputs(b,msa_directory,r["pdb_id"],msa_files) for r in entries}
            pending = []
            for task in entries:
                if (out/"seals"/task["pdb_id"]/(str(seed)+".json")).exists():
                    verify_result(out,task,inputs[task["pdb_id"]])
                else:
                    pending.append(task)
            if not pending:
                continue
            journal = out/"chunks"/chunk["chunk_id"]
            attempts = sorted(journal.glob("attempt_*")) if journal.exists() else []
            if any(read(p/'interrupted.json').get('reason')=='E_CHUNK_NO_OUTPUT'
                   for p in attempts if (p/'interrupted.json').is_file()):
                raise RuntimeError('E_CHUNK_NO_OUTPUT')
            finished_path = next((p/"finished.json" for p in reversed(attempts) if (p/"finished.json").exists()),None)
            if finished_path:
                finished = read(finished_path)
                if finished["inputs"] != inputs:
                    raise RuntimeError("E_CHUNK_INPUTS")
                verify(finished_path.parent/"process.log",finished["log_sha256"])
                finished["receipt_sha256"] = sha(finished_path)
                for task in pending:
                    commit_results(out,finished,task,inputs[task["pdb_id"]])
                continue
            if len(pending) != len(entries):
                raise RuntimeError("E_PARTIAL_CHUNK_WITHOUT_COMPLETION")
            if max_chunks is not None and performed >= max_chunks:
                break
            counted=sum(bool(read(p/'interrupted.json').get('counted')) for p in attempts if (p/'interrupted.json').is_file())
            if counted>=3:
                raise RuntimeError('E_CHUNK_PERSISTENT_FAILURE')
            gate_receipt = checked_gate(gate,smoke)
            gpu = (hardware or gpu_info)()
            if gpu_class == "LOCAL" and "4070" not in gpu["name"]:
                raise RuntimeError("E_LOCAL_GPU")
            if gpu_class == "L4" and "L4" not in gpu["name"]:
                raise RuntimeError("E_L4_GPU")
            if gpu_class == "BIG" and ("L4" in gpu["name"] or "4070" in gpu["name"]):
                raise RuntimeError("E_BIG_GPU")
            attempt = journal/("attempt_"+f"{len(attempts):04d}")
            case_dir = scratch/chunk["chunk_id"]/attempt.name/"input"
            attempt.mkdir(parents=True, exist_ok=False)
            case_dir.mkdir(parents=True, exist_ok=False)
            for ident in chunk["ids"]:
                shutil.copyfile(b/"cases"/(ident+".yaml"),case_dir/(ident+".yaml"))
            raw_out = case_dir.parent/"out"
            command = ["boltz","predict",str(case_dir),"--cache",str(cache),"--out_dir",str(raw_out),
                       "--seed",str(seed),"--no_kernels"]
            new_json(attempt/"started.json",dict(chunk=chunk,inputs=inputs,command=command,gpu=gpu,
                environment=env,gate=gate_receipt,previous_interrupted_attempts=len(attempts),
                rerun_reason="SESSION_INTERRUPTION_NO_COMPLETION" if attempts else None))
            completed = (executor or execute)(command,b,attempt/"process.log",attempt/"gpu_metrics.json",lock_fd)
            text = (attempt/"process.log").read_text(errors="replace").lower()
            oom = "out of memory" in text or "out-of-memory" in text
            post_health=smoke() if completed['exit_code']!=0 or oom else dict(ok=True,error='',seconds=0,not_required=True)
            suspend=bool(completed.get('suspend_detected',False))
            count_this=bool(completed['exit_code']!=0 and not oom and not suspend and post_health['ok'])
            records = {}
            for ident in chunk["ids"]:
                prediction = raw_out/"boltz_results_input/predictions"/ident
                found = {name:prediction/name for name in result_names(ident)}
                present = all(p.is_file() and p.stat().st_size > 0 for p in found.values())
                stage = attempt/"rank0_staging"/ident
                partial={name:path for name,path in found.items() if path.is_file() and path.stat().st_size>0}
                if partial:
                    stage.mkdir(parents=True, exist_ok=False)
                    for name,path in partial.items():
                        shutil.copyfile(path,stage/name)
                records[ident] = dict(status="OK" if present else "FAILED",
                    reason="" if present else ("E_OOM" if oom else "E_MISSING_RANK0"),
                    files={n:sha(stage/n) for n in found} if present else {},
                    sources={n:str(stage/n) for n in found} if present else {})
            interrupted=bool(suspend or not post_health['ok'] or (completed['exit_code']!=0 and not oom))
            cap=count_this and counted==2
            has_pair=any(r['status']=='OK' for r in records.values())
            if not has_pair or (interrupted and not cap):
                new_json(attempt/'interrupted.json',dict(chunk_id=chunk['chunk_id'],chunk=chunk,
                    inputs=inputs,attempt_index=len(attempts),counted=count_this,
                    reason='E_CHUNK_NO_OUTPUT' if not has_pair else 'E_INFRA_INTERRUPTED',
                    exit_code=completed['exit_code'],oom=oom,suspend_detected=suspend,
                    wall_delta=completed.get('wall_end',0)-completed.get('wall_start',0),
                    mono_delta=completed.get('mono_end',0)-completed.get('mono_start',0),
                    gpu_check=post_health,log_sha256=sha(attempt/'process.log'),**{
                        k:completed.get(k) for k in ('wall_start','wall_end','mono_start','mono_end')}))
                if not has_pair:
                    raise RuntimeError('E_CHUNK_NO_OUTPUT')
                if not post_health['ok']:
                    raise RuntimeError('E_GPU_UNHEALTHY')
                if cap:
                    raise RuntimeError('E_CHUNK_PERSISTENT_FAILURE')
                raise RuntimeError('E_INFRA_INTERRUPTED')
            finished = dict(chunk=chunk,inputs=inputs,cases=records,gpu=gpu,environment=env,chunk_oom_in_log=oom,
                            post_gpu_check=post_health,previous_interrupted_attempts=len(attempts),
                            log_sha256=sha(attempt/"process.log"),**completed)
            if cap:
                finished['counted_nonzero_attempts']=3
            new_json(attempt/"finished.json",finished)
            finished["receipt_sha256"] = sha(attempt/"finished.json")
            for task in entries:
                commit_results(out,finished,task,inputs[task["pdb_id"]])
            performed += 1
    return dict(status="RUNNER_RETURNED",completed_chunks_this_invocation=performed)


def collect(bundle, output, destination):
    """Hash/status collection only; no structure or confidence-value parsing."""
    b,out,destination = map(Path,(bundle,output,destination))
    verify_bundle(b)
    destination.mkdir(parents=True,exist_ok=False)
    counts, rows, files, msa_manifests = Counter(),[],{},set()
    expected_seals = set()
    for task in read(b/"tasks.json"):
        ident,seed = task["pdb_id"],task["seed"]
        seal_path = out/"seals"/ident/(str(seed)+".json")
        expected_seals.add(str(seal_path.relative_to(out)))
        if seal_path.exists():
            seal = verify_result(out,task)
            expected = dict(protocol=sha(b/"protocol.json"),manifest=sha(b/"MANIFEST_SHA256.json"),
                            yaml=sha(b/"cases"/(ident+".yaml")))
            if any(seal["inputs"].get(k) != v for k,v in expected.items()):
                raise RuntimeError("E_SEAL_INPUTS")
            msa_manifests.add(seal["inputs"]["msa_manifest"])
            if len(msa_manifests)>1:
                raise RuntimeError("E_MSA_REUSE")
            status,reason = seal["status"],seal["reason"]
            process_crash='true' if seal.get('chunk_process_crash',False) else 'false'
            files[str(seal_path)] = sha(seal_path)
            for name,digest in seal["files"].items():
                files[str(out/"results"/ident/str(seed)/name)] = digest
        else:
            if (out/"results"/ident/str(seed)).exists() or (out/"status"/ident/(str(seed)+".tsv")).exists():
                raise RuntimeError("E_UNSEALED_RETURN_OUTPUT")
            status,reason = "PENDING","E_NO_SEAL"
            process_crash='false'
        counts[status] += 1
        rows.append(dict(pdb_id=ident,seed=seed,gpu_class=task["gpu_class"],status=status,reason=reason,process_crash=process_crash))
    actual = {str(p.relative_to(out)) for p in (out/"seals").rglob("*.json")} if (out/"seals").exists() else set()
    if actual - expected_seals:
        raise RuntimeError("E_EXTRA_SEALS")
    expected_results = {str(Path("results")/r["pdb_id"]/str(r["seed"])/n)
                        for r in read(b/"tasks.json") for n in result_names(r["pdb_id"])}
    if (out/"results").exists() and any(str(p.relative_to(out)) not in expected_results
                                       for p in (out/"results").rglob("*") if p.is_file()):
        raise RuntimeError("E_EXTRA_RESULT_FILES")
    with (destination/"boltz_status.tsv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=("pdb_id","seed","gpu_class","status","reason","process_crash"),delimiter="\t")
        w.writeheader();w.writerows(rows)
    receipt=dict(tasks=len(rows),counts=dict(counts),files=files,status_tsv_sha256=sha(destination/"boltz_status.tsv"),
                 msa_manifest_sha256=next(iter(msa_manifests)) if msa_manifests else None,
                 no_rmsd=True,no_confidence_values_read=True)
    new_json(destination/"collection_receipt.json",receipt)
    return dict(status="COLLECTED_STATUSES_ONLY",tasks=len(rows),counts=dict(counts))


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("fetch","verify-msas","preflight","run","collect","environment"))
    ap.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--msas",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--gpu-class",choices=CLASSES)
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--destination",type=Path)
    ap.add_argument("--max-chunks",type=int)
    ap.add_argument("--scratch",type=Path)
    ap.add_argument("--wait-runner",action="store_true",help=argparse.SUPPRESS)
    ns=ap.parse_args(argv)
    if ns.repo and ns.command in ("fetch","run"):
        if ns.wait_runner:
            while True:
                try:
                    cpu_gate(ns.repo)
                    break
                except RuntimeError as error:
                    if str(error)!='E_CPU_BUSY':
                        raise
                    time.sleep(3)
        else:
            try:
                cpu_gate(ns.repo)
            except RuntimeError as error:
                if str(error)!='E_CPU_BUSY':
                    raise
                args=list(argv if argv is not None else sys.argv[1:])
                print(json.dumps(launch_after_runner(args,ns.msas if ns.command=="fetch" else ns.output,ns.repo)))
                return
    if ns.command=="fetch":
        if ns.repo:
            cpu_gate(ns.repo)
        result=fetch_msas(ns.bundle,ns.msas)
    elif ns.command=="verify-msas":
        result=dict(status="MSAS_VERIFIED",sequences=len(verify_msas(ns.bundle,ns.msas)))
    elif ns.command=="preflight":
        if not all((ns.msas,ns.cache,ns.output)):
            raise RuntimeError('E_REQUIRED_ARGUMENTS')
        if ns.repo:
            cpu_gate(ns.repo)
        receipt=preflight(ns.bundle,ns.msas,ns.cache,ns.output)
        result=dict(status='PREFLIGHT_OK',cases=len(receipt['cases']),counts=receipt['counts'])
    elif ns.command=="collect":
        result=collect(ns.bundle,ns.output,ns.destination)
    elif ns.command=="environment":
        result=environment_record()
        new_json(ns.destination,result)
    else:
        if not all((ns.msas,ns.output,ns.cache,ns.gpu_class)):
            raise RuntimeError("E_REQUIRED_ARGUMENTS")
        if ns.gpu_class=="LOCAL" and ns.repo is None:
            raise RuntimeError("E_LOCAL_CPU_GATE_REQUIRED")
        def gate():
            cpu=cpu_gate(ns.repo) if ns.repo else None
            gpu=require_idle_gpu()
            health=gpu_smoke()
            if not health['ok']:
                raise RuntimeError('E_GPU_UNHEALTHY')
            return dict(cpu=cpu,gpu=gpu,gpu_smoke=health)
        result=run(ns.bundle,ns.output,ns.msas,ns.cache,ns.gpu_class,gate=gate,max_chunks=ns.max_chunks,scratch=ns.scratch)
    print(json.dumps(result))


if __name__=="__main__":
    try:
        main()
    except RuntimeError as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(1)
