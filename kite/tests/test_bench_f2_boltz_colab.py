"""Synthetic Addendum 7 runtime tests. No package install, server or GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from bench_f import f2_boltz_colab as B


def fake_bundle(tmp_path, *, ids=("AAAA","BBBB"), seeds=(20261201,), cls="LOCAL"):
    b=tmp_path/"bundle"; b.mkdir(); (b/"cases").mkdir()
    seqs=("AGST","WPFY")
    chains={i:{"A":seqs[k%2]} for k,i in enumerate(ids)}
    (b/"chain_sequences.json").write_text(json.dumps(chains))
    (b/"sequences_unique.fasta").write_text("".join(">"+hashlib.sha1(s.encode()).hexdigest()+"\n"+s+"\n" for s in seqs))
    for ident in ids:
        sequence=chains[ident]['A']
        (b/"cases"/(ident+".yaml")).write_text('version: 1\nsequences:\n  - protein:\n      id: "A"\n      sequence: '+json.dumps(sequence)+'\n      msa: msas/'+hashlib.sha1(sequence.encode()).hexdigest()+'.a3m\n  - ligand:\n      id: "LG"\n      smiles: "CC"\n')
    tasks=[dict(pdb_id=i,seed=s,tokens_B=10,gpu_class=cls) for s in seeds for i in ids]
    (b/"tasks.json").write_text(json.dumps(tasks))
    (b/"chunks.json").write_text(json.dumps([dict(chunk_id=cls+"_"+str(s)+"_0000",gpu_class=cls,seed=s,ids=list(ids)) for s in seeds]))
    cache=tmp_path/"cache";cache.mkdir();(cache/"mols").mkdir()
    weights={}
    for name in ("boltz2_conf.ckpt","boltz2_aff.ckpt","mols.tar"):
        (cache/name).write_text("fake weights")
        weights[name]=B.sha(cache/name)
    (b/"protocol.json").write_text(json.dumps(dict(unique_sequences=2,model_weights=weights,boltz_source_hashes={})))
    (b/"MANIFEST_SHA256.json").write_text(json.dumps(dict(files={str(p.relative_to(b)):B.sha(p) for p in b.rglob("*") if p.is_file()})))
    return b,cache,tmp_path/"msas",tmp_path/"output"


def fake_client(seqs,prefix,**kwargs):
    assert kwargs==dict(use_env=True,use_pairing=False)
    assert len(seqs)==1
    return [">query\n"+seqs[0]+"\n>hit\n"+seqs[0]+"\n"]


def ready(tmp_path,**kwargs):
    b,cache,msas,out=fake_bundle(tmp_path,**kwargs)
    B.fetch_msas(b,msas,client=fake_client)
    return b,cache,msas,out


def mock_executor(command,cwd,log,metrics,lock_fd):
    assert command[0:2]==["boltz","predict"]
    assert command[-1]=="--no_kernels"
    assert not {"--sampling_steps","--diffusion_samples","--use_msa_server","--recycling_steps"} & set(command)
    folder=Path(command[2]);output=Path(command[command.index("--out_dir")+1])
    for p in folder.glob("*.yaml"):
        target=output/"boltz_results_input/predictions"/p.stem;target.mkdir(parents=True)
        for name in B.result_names(p.stem):
            (target/name).write_text("mock opaque file, not parsed")
        (target/(p.stem+"_model_1.cif")).write_text("not returned")
    Path(log).write_text("mock CLI finished\n")
    return dict(exit_code=0,wall_s=0.001,peak_gpu_memory=dict(peak_reserved_bytes=12))


def run_fake(b,cache,msas,out,**kwargs):
    if not (out/'preflight.json').exists():
        B.preflight(b,msas,cache,out,parser=lambda *a:None)
    return B.run(b,out,msas,cache,"LOCAL",executor=kwargs.pop("executor",mock_executor),
                 hardware=lambda:dict(name="RTX 4070 Laptop",total_mib=8188,free_mib=5000,used_mib=2000),
                 environment=lambda:dict(boltz_source_hashes={},boltz="2.2.1"),
                 smoke=kwargs.pop('smoke',lambda:dict(ok=True,error='',seconds=0)),
                 gate=kwargs.pop("gate",lambda:dict(cpu="mock free",gpu="mock idle")),**kwargs)


def test_msa_shared_client_resume_and_manifest(tmp_path):
    b,cache,msas,out=fake_bundle(tmp_path)
    calls=[]
    def client(*args,**kwargs):
        calls.append(args[0]);return fake_client(*args,**kwargs)
    assert B.fetch_msas(b,msas,client=client)["sequences"]==2
    assert len(calls)==2
    B.fetch_msas(b,msas,client=lambda *a,**k:pytest.fail("sealed MSA refetched"))
    assert len(B.verify_msas(b,msas))==2


@pytest.mark.parametrize("fault",["bad_query","bad_result","unsealed","corrupt_seal"])
def test_msa_integrity_failures(tmp_path,fault):
    b,cache,msas,out=fake_bundle(tmp_path)
    msas.mkdir()
    ident=next(iter(B.sequences(b/"sequences_unique.fasta")))
    if fault=="bad_query":
        client=lambda *a,**k:[">q\nWRONG\n"]
    elif fault=="bad_result":
        client=lambda *a,**k:([],[])
    elif fault=="unsealed":
        (msas/(ident+".a3m")).write_text("partial")
        client=fake_client
    else:
        B.fetch_msas(b,msas,client=fake_client)
        (msas/(ident+".a3m")).write_text("tampered")
        client=fake_client
    with pytest.raises(RuntimeError):
        B.fetch_msas(b,msas,client=client)


def test_all_msas_required_before_any_prediction(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    (msas/next(p.name for p in msas.glob("*.seal.json"))).unlink()
    with pytest.raises(FileNotFoundError):
        run_fake(b,cache,msas,out,executor=lambda *a:pytest.fail("prediction before all MSAs"))


def test_rank0_only_all_seeds_resume_collect_and_tamper(tmp_path):
    b,cache,msas,out=ready(tmp_path,seeds=B.SEEDS)
    assert run_fake(b,cache,msas,out)["completed_chunks_this_invocation"]==3
    assert run_fake(b,cache,msas,out,executor=lambda *a:pytest.fail("sealed task rerun"))["completed_chunks_this_invocation"]==0
    for task in B.read(b/"tasks.json"):
        s=B.verify_result(out,task)
        assert s["status"]=="OK" and set(s["files"])==set(B.result_names(task["pdb_id"]))
        assert s["inputs"]["msa_manifest"]==B.sha(msas/"MSA_MANIFEST_SHA256.json")
    result=B.collect(b,out,tmp_path/"collect")
    assert result["counts"]==dict(OK=6)
    path=next((out/"results").rglob("*.cif"));path.write_text("tampered")
    with pytest.raises(RuntimeError,match="E_HASH"):
        B.collect(b,out,tmp_path/"collect_bad")


@pytest.mark.parametrize("log_text",["out of memory","error: invalid input"])
def test_cli_exit_zero_no_output_stops_without_sealing(tmp_path,log_text):
    b,cache,msas,out=ready(tmp_path)
    def skipped(command,cwd,log,metrics,fd):
        Path(log).write_text(log_text)
        return dict(exit_code=0,wall_s=0,peak_gpu_memory={})
    with pytest.raises(RuntimeError,match='E_CHUNK_NO_OUTPUT'):
        run_fake(b,cache,msas,out,executor=skipped)
    assert not (out/'seals').exists()
    with pytest.raises(RuntimeError,match='E_CHUNK_NO_OUTPUT'):
        run_fake(b,cache,msas,out,executor=lambda *a:pytest.fail('no-output retry'))


def test_interrupted_chunk_same_ids_new_attempt_recorded(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    def interrupted(command,cwd,log,metrics,fd):
        Path(log).write_text("session interrupted")
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run_fake(b,cache,msas,out,executor=interrupted)
    run_fake(b,cache,msas,out)
    records=sorted((out/"chunks").rglob("started.json"))
    assert len(records)==2
    assert B.read(records[0])["chunk"]==B.read(records[1])["chunk"]
    assert B.read(records[1])["previous_interrupted_attempts"]==1


def test_disconnect_during_sealing_recovers_without_prediction(tmp_path,monkeypatch):
    b,cache,msas,out=ready(tmp_path)
    original=B.commit_results
    count=0
    def stop_after_first(*args):
        nonlocal count
        count+=1
        if count==2:
            raise KeyboardInterrupt()
        return original(*args)
    monkeypatch.setattr(B,"commit_results",stop_after_first)
    with pytest.raises(KeyboardInterrupt):
        run_fake(b,cache,msas,out)
    monkeypatch.setattr(B,"commit_results",original)
    run_fake(b,cache,msas,out,executor=lambda *a:pytest.fail("completed chunk recomputed"))
    assert B.collect(b,out,tmp_path/"collect")["counts"]==dict(OK=2)


def test_cpu_gate_and_gpu_gate_before_execution(tmp_path):
    repo=tmp_path/"repo";runner=repo/"artifacts/20261009T072219Z_runner"
    (runner/"done").mkdir(parents=True);(runner/"queue").mkdir()
    (runner/"done/127b_g8_tag_bench.rc").write_text("0\n")
    assert B.cpu_gate(repo)["queued"]==[]
    (runner/"current").write_text("active job")
    with pytest.raises(RuntimeError,match="E_CPU_BUSY"):
        B.cpu_gate(repo)
    b,cache,msas,out=ready(tmp_path)
    def busy():
        raise RuntimeError("E_GPU_BUSY")
    with pytest.raises(RuntimeError,match="E_GPU_BUSY"):
        run_fake(b,cache,msas,out,gate=busy,executor=lambda *a:pytest.fail("busy GPU execution"))


def test_lock_cannot_be_taken_twice(tmp_path):
    with B.locked(tmp_path/"lock"):
        with pytest.raises(RuntimeError,match="E_RUNNER_BUSY"):
            with B.locked(tmp_path/"lock"):
                pass


@pytest.mark.parametrize("extra",["crystal_ligand.sdf","reference_ligand.sdf","other_model_1.cif"])
def test_collector_rejects_extra_case_files(tmp_path,extra):
    b,cache,msas,out=ready(tmp_path)
    run_fake(b,cache,msas,out)
    (out/"results/AAAA/20261201"/extra).write_text("extra")
    with pytest.raises(RuntimeError,match="E_RESULT_WHITELIST"):
        B.collect(b,out,tmp_path/"collect")


def test_collector_missing_seals_pending_and_wrong_identity(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    assert B.collect(b,out,tmp_path/"pending")["counts"]==dict(PENDING=2)
    run_fake(b,cache,msas,out)
    seal=out/"seals/AAAA/20261201.json"
    value=B.read(seal);value["gpu_class"]="BIG";seal.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match="E_SEAL_IDENTITY"):
        B.collect(b,out,tmp_path/"bad")


def test_bundle_hash_and_weight_hash_guard(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    (cache/"boltz2_conf.ckpt").write_text("tampered")
    with pytest.raises(RuntimeError,match="E_HASH"):
        run_fake(b,cache,msas,out)


def test_collector_unsealed_partial_return_stops(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    (out/"results/AAAA/20261201").mkdir(parents=True)
    with pytest.raises(RuntimeError,match="E_UNSEALED_RETURN_OUTPUT"):
        B.collect(b,out,tmp_path/"partial")


@pytest.mark.parametrize("name",["crystal_ligand.sdf","reference_ligand.sdf","protein.pdb","model.cif","ranked_poses.sdf"])
def test_package_positive_whitelist_rejects_coordinate_files(tmp_path,name):
    b=tmp_path/"delivery";b.mkdir();(b/"cases").mkdir()
    fixed=("README.md","boltz_runtime.py","instrument_boltz.py","collect_colab_results.py",
           "fetch_msas_wsl.sh","run_local.sh","Boltz_Colab.ipynb","protocol.json","tasks.json",
           "tasks.tsv","chunks.json","chain_sequences.json","sequences_unique.fasta","MANIFEST_SHA256.json")
    for p in fixed:
        (b/p).write_text("mock package file")
    (b/"cases/AAAA.yaml").write_text("mock YAML")
    assert B.package_whitelist(b,["AAAA"])["cases"]==1
    (b/name).write_text("not allowed")
    with pytest.raises(RuntimeError,match="E_PACKAGE_WHITELIST"):
        B.package_whitelist(b,["AAAA"])


def test_new_receipt_never_replaces_existing(tmp_path):
    path=tmp_path/"seal.json"
    B.new_json(path,dict(n=1))
    digest=B.sha(path)
    with pytest.raises(FileExistsError):
        B.new_json(path,dict(n=2))
    assert B.sha(path)==digest


def test_local_gpu_gate_busy_compute_application_is_rejected(monkeypatch):
    class Result:
        stdout="12345\n"
    monkeypatch.setattr(B.subprocess,"run",lambda *a,**k:Result())
    with pytest.raises(RuntimeError,match="E_GPU_BUSY"):
        B.require_idle_gpu()


def test_package_symlinks_rejected(tmp_path):
    b=tmp_path/"delivery";b.mkdir()
    target=tmp_path/"file";target.write_text("data")
    (b/"link").symlink_to(target)
    with pytest.raises(RuntimeError,match="E_PACKAGE_SYMLINK"):
        B.package_whitelist(b,[])


def test_default_subprocess_mock_boltz_instrument_and_offline_guard(tmp_path,monkeypatch):
    import shutil
    b,cache,msas,out=ready(tmp_path)
    instrument=Path(__file__).resolve().parents[1]/"tools/bench_f/boltz_instrument.py"
    shutil.copyfile(instrument,b/"instrument_boltz.py")
    mocks=tmp_path/"mocks";mocks.mkdir();(mocks/"boltz").mkdir()
    (mocks/"torch.py").write_text('''class CUDA:
    def reset_peak_memory_stats(self): pass
    def synchronize(self): pass
    def max_memory_allocated(self): return 12
    def max_memory_reserved(self): return 24
    def get_device_name(self): return "mock GPU"
cuda=CUDA()
''')
    (mocks/"boltz/__init__.py").write_text("")
    (mocks/"boltz/main.py").write_text('''from pathlib import Path
import socket
def cli(args):
    try:
        socket.socket(socket.AF_INET)
    except PermissionError:
        pass
    else:
        raise RuntimeError("offline guard not applied")
    s=socket.socket(socket.AF_UNIX);s.close()
    data=Path(args[1]);out=Path(args[args.index('--out_dir')+1])
    for path in data.glob('*.yaml'):
        p=out/'boltz_results_input/predictions'/path.stem;p.mkdir(parents=True)
        (p/(path.stem+'_model_0.cif')).write_text('opaque mock model')
        (p/('confidence_'+path.stem+'_model_0.json')).write_text('opaque mock confidence')
''')
    manifest=B.read(b/"MANIFEST_SHA256.json")
    manifest["files"]["instrument_boltz.py"]=B.sha(b/"instrument_boltz.py")
    (b/"MANIFEST_SHA256.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("PYTHONPATH",str(mocks));monkeypatch.setenv("BOLTZ_OFFLINE","1")
    assert run_fake(b,cache,msas,out,executor=B.execute)["completed_chunks_this_invocation"]==1
    assert B.collect(b,out,tmp_path/"collect")["counts"]==dict(OK=2)
    finished=B.read(next((out/"chunks").rglob("finished.json")))
    assert finished["peak_gpu_memory"]["peak_reserved_bytes"]==24


def test_defer_from_unrelated_busy_job_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(B,"launched_by_runner",lambda repo:False)
    with pytest.raises(RuntimeError,match="E_CPU_BUSY"):
        B.launch_after_runner(["fetch"],tmp_path,tmp_path)


def test_deferred_worker_waits_for_cpu_gate_before_fetch(tmp_path,monkeypatch):
    attempts=[];slept=[];fetched=[]
    def gate(repo):
        attempts.append(repo)
        if len(attempts)<3:
            raise RuntimeError("E_CPU_BUSY")
        return dict(marker="0",queued=[],current="")
    monkeypatch.setattr(B,"cpu_gate",gate)
    monkeypatch.setattr(B.time,"sleep",lambda seconds:slept.append(seconds))
    monkeypatch.setattr(B,"fetch_msas",lambda *args:fetched.append(args) or dict(status="mock"))
    B.main(["fetch","--bundle",str(tmp_path),"--msas",str(tmp_path/"msas"),"--repo",str(tmp_path),"--wait-runner"])
    assert len(slept)==2 and len(fetched)==1


def test_collector_enforces_one_msa_manifest_for_all_tasks(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    run_fake(b,cache,msas,out)
    path=out/"seals/BBBB/20261201.json"
    seal=B.read(path);seal["inputs"]["msa_manifest"]="0"*64
    path.write_text(json.dumps(seal))
    with pytest.raises(RuntimeError,match="E_MSA_REUSE"):
        B.collect(b,out,tmp_path/"mismatch")
