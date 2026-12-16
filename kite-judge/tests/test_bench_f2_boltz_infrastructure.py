"""Record 19 interruption tests: invented outputs, injected GPU and clocks."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest
from bench_f import f2_boltz_colab as B, f3_rows_boltz as R
from test_bench_f2_boltz_colab import ready,run_fake,mock_executor


def executor(code=1,oom=False,suspend=False,outputs=()):
    def fake(command,cwd,log,metrics,fd):
        Path(log).write_text('out of memory' if oom else 'synthetic exit')
        base=Path(command[command.index('--out_dir')+1])/'boltz_results_input/predictions'
        for ident in outputs:
            folder=base/ident;folder.mkdir(parents=True)
            for name in B.result_names(ident):
                (folder/name).write_text('opaque synthetic rank0')
        return dict(exit_code=code,wall_s=10,wall_start=100,wall_end=500 if suspend else 110,
            mono_start=10,mono_end=20,suspend_detected=suspend,peak_gpu_memory={})
    return fake


@pytest.mark.parametrize('oom',[False,True])
def test_suspend_no_seal_or_finished_same_inputs_on_resume(tmp_path,oom):
    b,cache,msas,out=ready(tmp_path)
    with pytest.raises(RuntimeError,match='E_INFRA_INTERRUPTED'):
        run_fake(b,cache,msas,out,executor=executor(1,oom,True,('AAAA',)))
    attempt=next((out/'chunks').glob('*/attempt_*'))
    receipt=B.read(attempt/'interrupted.json')
    assert receipt['counted'] is False and receipt['suspend_detected'] is True
    assert not (attempt/'finished.json').exists() and not (out/'seals').exists()
    assert (attempt/'rank0_staging/AAAA/AAAA_model_0.cif').exists()
    run_fake(b,cache,msas,out)
    starts=sorted((out/'chunks').rglob('started.json'))
    a,c=map(B.read,starts)
    assert a['inputs']==c['inputs'] and a['chunk']==c['chunk']
    assert c['previous_interrupted_attempts']==1


def test_post_gpu_failure_with_oom_never_seals(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    calls=[]
    def smoke():
        calls.append(1)
        return dict(ok=len(calls)<3,error='mock unhealthy',seconds=0)
    with pytest.raises(RuntimeError,match='E_GPU_UNHEALTHY'):
        run_fake(b,cache,msas,out,executor=executor(1,True,outputs=('AAAA',)),smoke=smoke)
    receipt=B.read(next((out/'chunks').rglob('interrupted.json')))
    assert receipt['counted'] is False and not receipt['gpu_check']['ok']
    assert not (out/'seals').exists()


def test_pre_chunk_smoke_failure_creates_no_attempt(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    with pytest.raises(RuntimeError,match='E_GPU_UNHEALTHY'):
        run_fake(b,cache,msas,out,smoke=lambda:dict(ok=False,error='mock',seconds=0))
    assert not (out/'chunks').exists()


def test_third_counted_crash_cap(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    for _ in range(2):
        with pytest.raises(RuntimeError,match='E_INFRA_INTERRUPTED'):
            run_fake(b,cache,msas,out,executor=executor(outputs=('AAAA',)))
    run_fake(b,cache,msas,out,executor=executor(outputs=('AAAA',)))
    finished=B.read(next((out/'chunks').rglob('finished.json')))
    assert finished['counted_nonzero_attempts']==3
    assert B.verify_result(out,dict(pdb_id='AAAA',seed=B.SEEDS[0],gpu_class='LOCAL'))['chunk_process_crash'] is False
    failed=B.verify_result(out,dict(pdb_id='BBBB',seed=B.SEEDS[0],gpu_class='LOCAL'))
    assert failed['chunk_process_crash'] is True and failed['reason']=='E_MISSING_RANK0'
    collection=tmp_path/'collect';B.collect(b,out,collection)
    rows=list(csv.DictReader((collection/'boltz_status.tsv').open(),delimiter='\t'))
    assert [r['process_crash'] for r in rows]==['false','true']
    # Stage B failure schema is unchanged by the additional metadata column.
    failure=R.evaluate_task(dict(rows[1],seed=B.SEEDS[0],failure=None),tmp_path/'unused.cif')
    assert failure['status']=='E_MISSING_RANK0' and set(failure)==R.FIELDS


def test_single_counted_exit_then_success(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    with pytest.raises(RuntimeError,match='E_INFRA_INTERRUPTED'):
        run_fake(b,cache,msas,out,executor=executor(outputs=('AAAA',)))
    run_fake(b,cache,msas,out)
    assert B.collect(b,out,tmp_path/'collect')['counts']=={'OK':2}


@pytest.mark.parametrize('code,oom',[(1,True),(0,True),(0,False)])
def test_oom_or_zero_partial_outputs_rule_unchanged(tmp_path,code,oom):
    b,cache,msas,out=ready(tmp_path)
    run_fake(b,cache,msas,out,executor=executor(code,oom,outputs=('AAAA',)))
    assert B.collect(b,out,tmp_path/'collect')['counts']=={'OK':1,'FAILED':1}
    assert not list((out/'chunks').rglob('interrupted.json'))
    failed=B.read(out/'seals/BBBB/20261201.json')
    assert failed['reason']==('E_OOM' if oom else 'E_MISSING_RANK0')
    assert failed['chunk_process_crash'] is False


def test_suspend_does_not_increment_counted_cap(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    for suspension in (True,False,True,False):
        with pytest.raises(RuntimeError,match='E_INFRA_INTERRUPTED'):
            run_fake(b,cache,msas,out,executor=executor(suspend=suspension,outputs=('AAAA',)))
    run_fake(b,cache,msas,out,executor=executor(outputs=('AAAA',)))
    finished=B.read(next((out/'chunks').rglob('finished.json')))
    assert finished['counted_nonzero_attempts']==3 and finished['previous_interrupted_attempts']==4


def test_execute_dual_clocks_and_suspend_threshold(tmp_path,monkeypatch):
    class Process:
        def wait(self):return 1
    monkeypatch.setattr(B.subprocess,'Popen',lambda *a,**kw:Process())
    for delta,expected in ((120,False),(121,True)):
        walls=iter((100,110+delta));monos=iter((10,20))
        result=B.execute(['boltz','predict','synthetic'],tmp_path,tmp_path/f'log{delta}',tmp_path/'missing',3,
                         wall_clock=lambda:next(walls),mono_clock=lambda:next(monos))
        assert result['suspend_detected'] is expected
        assert result['wall_start']==100 and result['mono_end']==20


@pytest.mark.parametrize('kind',['pass','error','timeout','bad_json'])
def test_smoke_fresh_process_definition_and_errors(kind):
    clocks=iter((1,4))
    def invoke(command,**kwargs):
        assert command[0]=='/fake/boltz_python' and command[1]=='-c'
        assert '1024,1024' in command[2] and 'manual_seed(0)' in command[2]
        assert kwargs['timeout']==60
        if kind=='timeout':raise subprocess.TimeoutExpired(command,60)
        return SimpleNamespace(returncode=1 if kind=='error' else 0,
            stdout='bad' if kind=='bad_json' else '{"ok":true,"error":""}',stderr='mock CUDA error')
    result=B.gpu_smoke('/fake/boltz_python',invoke,lambda:next(clocks))
    assert result['ok']==(kind=='pass') and result['seconds']==3


def test_wait_runner_only_retries_cpu_busy(tmp_path,monkeypatch):
    monkeypatch.setattr(B,'cpu_gate',lambda repo:(_ for _ in ()).throw(RuntimeError('E_CPU_PREREQUISITE')))
    monkeypatch.setattr(B.time,'sleep',lambda *a:pytest.fail('must not wait'))
    with pytest.raises(RuntimeError,match='E_CPU_PREREQUISITE'):
        B.main(['fetch','--repo',str(tmp_path),'--wait-runner'])


def test_stageB_collection_accepts_authenticated_process_crash_column(tmp_path,monkeypatch):
    from test_bench_f3_rows_boltz import synthetic_collection
    bundle,out,collection=synthetic_collection(tmp_path,monkeypatch)
    statuses=R.verify_collection(bundle,collection,B.sha(collection/'collection_receipt.json'))
    assert all(r['process_crash']=='false' for r in statuses.values())
    # A forged crash flag must also be rejected after receipt re-sealing.
    path=collection/'boltz_status.tsv';text=path.read_text().replace('\tfalse','\ttrue',1);path.write_text(text)
    receipt=B.read(collection/'collection_receipt.json');receipt['status_tsv_sha256']=B.sha(path)
    (collection/'collection_receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError,match='E_COLLECTION_PROCESS_CRASH'):
        R.verify_collection(bundle,collection,B.sha(collection/'collection_receipt.json'))


@pytest.mark.parametrize('code,oom',[(0,False),(0,True),(1,False),(1,True)])
def test_record20_no_output_always_stops(tmp_path,code,oom):
    b,cache,msas,out=ready(tmp_path)
    with pytest.raises(RuntimeError,match='E_CHUNK_NO_OUTPUT'):
        run_fake(b,cache,msas,out,executor=executor(code,oom))
    receipt=B.read(next((out/'chunks').rglob('interrupted.json')))
    assert receipt['reason']=='E_CHUNK_NO_OUTPUT' and receipt['exit_code']==code
    assert not (out/'seals').exists() and not list((out/'chunks').rglob('finished.json'))


@pytest.mark.parametrize('fault',['missing','bundle','msa','failed','case'])
def test_record20_preflight_binding_before_gpu(tmp_path,fault):
    b,cache,msas,out=ready(tmp_path)
    if fault!='missing':
        B.preflight(b,msas,cache,out,parser=lambda *a:None)
        path=out/'preflight.json';receipt=B.read(path)
        if fault in ('bundle','msa'):receipt['binding'][fault+'_manifest_sha256']='0'*64
        if fault=='failed':receipt['status']='ERROR'
        if fault=='case':receipt['cases'][0]['yaml_sha256']='0'*64
        path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError,match='E_PREFLIGHT_REQUIRED'):
        B.run(b,out,msas,cache,'LOCAL',gate=lambda:pytest.fail('GPU before preflight'))
    assert not (out/'runner.lock').exists() and not (out/'chunks').exists()


def test_record20_parser_fixture_and_sole_yaml_line(tmp_path):
    b,cache,msas,out=ready(tmp_path)
    path=b/'cases/AAAA.yaml'
    before=path.read_text().replace('id: "LG"','id: "LIGAND"')
    after=B.replace_ligand_id(before,'LG',{'A'})
    changes=[(a,c) for a,c in zip(before.splitlines(),after.splitlines()) if a!=c]
    assert changes==[('      id: "LIGAND"','      id: "LG"')]
    with pytest.raises(RuntimeError,match='E_LIGAND_ID'):B.replace_ligand_id(before,'A',{'A'})
    def parser(staged,mols):
        assert mols==cache/'mols'
        text=staged.read_text()
        assert str(msas) in text and 'msa: msas/' not in text
        if 'id: "LIGAND"' in text:raise KeyError('LIGAN')
    path.write_text(before)
    manifest=B.read(b/'MANIFEST_SHA256.json');manifest['files']['cases/AAAA.yaml']=B.sha(path)
    (b/'MANIFEST_SHA256.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError,match='E_PREFLIGHT_FAILED'):
        B.preflight(b,msas,cache,out,parser=parser)
    assert B.read(out/'preflight.json')['counts']=={'ERROR':1,'OK':1}
    path.write_text(after);manifest['files']['cases/AAAA.yaml']=B.sha(path)
    (b/'MANIFEST_SHA256.json').write_text(json.dumps(manifest))
    good=tmp_path/'good'
    assert B.preflight(b,msas,cache,good,parser=parser)['counts']=={'OK':2}
    assert B.require_preflight(b,msas,cache,good)['status']=='OK'
