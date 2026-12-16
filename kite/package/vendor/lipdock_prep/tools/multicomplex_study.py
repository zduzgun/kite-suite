"""Predeclared development study: frozen engine, prepared inputs, no tuning.

Stages create new directories; failed preparations/runs remain in the report.
Observed coordinates are used for a known-site box and post-hoc RMSD only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT/'.venv/Scripts/python.exe'
CASES = [('1HVR','XK2',''), ('1HSG','MK1',''), ('1HPV','478',''),
         ('181L','BNZ',''), ('1STP','BTN','1')]
SEEDS = list(range(20260926,20260931))
ENV = dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONDONTWRITEBYTECODE='1',
           PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    # Only new study artifacts, not engine states or prior runs.
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def snapshot():
    return {str(p.relative_to(ROOT)):sha(p) for folder in ('src/lipdock','tests','examples','data','reference','run_outputs','studio_examples')
            for p in (ROOT/folder).rglob('*') if p.is_file()}


def init():
    out=ROOT/'artifacts/multicomplex'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(id='R02-D1',status='declared_before_preparation_and_search',
                  complexes=[dict(pdb=p,ligand=l,assembly=a or 'file unit') for p,l,a in CASES],
                  seeds=SEEDS,evaluations=6000,query_seed=20260926,engine='0.2.1',
                  box='observed ligand heavy-atom bounds + 5 Angstrom on each face, full lengths, no rounding',
                  selection='model 0; all chains in selected unit; first matching ligand; coherent altloc A if needed',
                  preparation='graph-only query, Meeko standard-cso-v1; auxiliary exclusion policy; waters removed',
                  controls=['1STP historical prepared tetramer with the same new query, box and reference'],
                  success='top1/top5/best-sampled heavy-atom receptor-frame RMSD <= 2 A; no ligand fit',
                  secondary='top1 <2 A contacts and outside box atoms; counts and score gaps; sample discovery vs retention vs ranking',
                  limits=['development data, not blind test','five complexes are not five independent target families',
                          'no score tuning; five seeds insufficient for broad superiority claims',
                          'run durations under concurrent load are not speed benchmarks',
                          'only 1STP has a historical alternative receptor preparation'],
                  command=[sys.executable,*sys.argv],interpreter=str(PYTHON))
    write(out/'protocol.json',protocol)
    write(out/'protected_before.json',snapshot())
    write(out/'source_sha256.json',{str(p.relative_to(ROOT)):sha(p) for folder in ('src/lipdock','src/lipdock_studio') for p in (ROOT/folder).rglob('*.py')})
    print(out,flush=True)
    return out


def prepare_all(out):
    import numpy as np
    from lipdock_studio.raw_structure import inventory,selection,surrounding_box
    from lipdock_studio.inspection import fixture_arguments
    cases=[]
    for pdb,ligand,assembly in CASES:
        folder=out/pdb;folder.mkdir(exist_ok=False)
        source=ROOT/'studio_examples/ligandli_pdbler'/f'{pdb}.pdb'
        info=inventory(source,assembly=assembly)
        target=next(r for r in info['residues'] if r['name']==ligand and r['kind']=='ligand')
        altlocs={a for r in info['residues'] for a in r['altlocs']}
        sel=dict(model_index=0,assembly=assembly,chains=[c['index'] for c in info['chains']],
                 altloc='A' if altlocs else '',target=target['uid'],remove_equivalent=True,remove_water=True,
                 source_sha256=info['source_sha256'],component_policy='exclude-auxiliary-v1',
                 receptor_profile='standard-cso-v1',component_actions={})
        request=dict(action='prepare',source=str(source),selection=sel,query_mode='redock',seed=20260926,
                     template_path=str(source.parent/'ccd'/f'{ligand}.cif'),output=str(folder/'prepared'))
        write(folder/'request.json',request)
        row=dict(id=pdb,pdb=pdb,ligand=ligand,source=str(source),source_sha256=sha(source),selection=sel)
        try:
            selected=selection(source,**sel)
            row['box']=surrounding_box(selected['target_atoms'],padding=5.)
            if selected['blockers']:raise ValueError('; '.join(selected['blockers']))
            command=[str(PYTHON),'-B','-m','lipdock_studio.raw_worker','--request',str(folder/'request.json')]
            start=time.perf_counter()
            p=subprocess.run(command,cwd=ROOT,env=ENV,capture_output=True,text=True,encoding='utf-8')
            (folder/'prepare.log').write_text(p.stderr,encoding='utf-8')
            write(folder/'command.json',dict(command=command,exit_code=p.returncode,wall_seconds=time.perf_counter()-start))
            if p.returncode:raise ValueError(p.stderr[-6000:])
            result=json.loads(p.stdout);write(folder/'prepared_result.json',result)
            row.update(status='ready',prepared=result['directory'],query=result['query_path'],receptor=result['receptor_path'],
                       reference=result['reference_path'],evidence=result['reference_evidence'],
                       preparation_sha256=result['preparation_sha256'])
        except Exception as exc:row.update(status='preparation_failed',error=str(exc))
        cases.append(row);write(out/'cases.json',cases)
        print('PREP',pdb,row['status'],row.get('error','')[:200],flush=True)
    # One genuine alternative preparation; never imply independent controls for all targets.
    original=next(c for c in cases if c['id']=='1STP')
    control=dict(original,id='1STP_historical_receptor',control_of='1STP')
    try:
        if original['status']!='ready':raise ValueError('Studio 1STP preparation not ready')
        fixture=fixture_arguments(ROOT)
        from lipdock.chemistry import Receptor
        from scipy.spatial import cKDTree
        a=Receptor.from_pdbqt(original['receptor']).coordinates
        b=Receptor.from_pdbqt(fixture['receptor_path']).coordinates
        distances=[float(cKDTree(y).query(x)[0].max()) for x,y in ((a,b),(b,a))]
        if max(distances)>.002:raise ValueError(f'Historical receptor heavy coordinates do not match: {distances}')
        control.update(receptor=str(fixture['receptor_path']),historical_receptor_sha256=sha(fixture['receptor_path']),
                       coordinate_coverage_max_A=distances,protein_atom_counts=[len(a),len(b)],
                       status='ready',evidence=original['evidence']+'; historical tetramer heavy-coordinate coverage <=0.002 A')
    except Exception as exc:control.update(status='control_unavailable',error=str(exc))
    cases.append(control);write(out/'cases.json',cases)
    print('CONTROL',control['status'],control.get('error',''),flush=True)
    # Freeze all inputs/boxes before any search starts.
    frozen={c['id']:{k:sha(c[k]) for k in ('query','receptor','reference')} for c in cases if c['status']=='ready'}
    write(out/'frozen_inputs.json',dict(cases_sha256=sha(out/'cases.json'),protocol_sha256=sha(out/'protocol.json'),inputs=frozen))


def run_all(out,workers):
    from lipdock_research.windows_job import contain_process_tree
    contain_process_tree()
    from lipdock.config import SearchConfig
    from lipdock_studio.docking_jobs import make_job
    freeze=read(out/'frozen_inputs.json');cases=read(out/'cases.json');protocol=read(out/'protocol.json')
    assert sha(out/'cases.json')==freeze['cases_sha256'] and sha(out/'protocol.json')==freeze['protocol_sha256']
    tasks=[]
    for case in cases:
        if case['status']!='ready':continue
        assert all(sha(case[k])==v for k,v in freeze['inputs'][case['id']].items())
        folder=out/case['id']/'runs';folder.mkdir(parents=True,exist_ok=False)
        for seed in protocol['seeds']:
            box=case['box']
            job=make_job(folder,case['query'],case['receptor'],box['center_A'],box['size_A'],
                         SearchConfig(seed=seed,max_evaluations=protocol['evaluations']))
            tasks.append(dict(case=case['id'],seed=seed,job=str(job),status='queued'))
    write(out/'runs.json',tasks)
    def execute(row):
        command=[str(PYTHON),'-B','-m','lipdock_studio.docking_jobs','--job',row['job']]
        start=time.perf_counter()
        p=subprocess.run(command,cwd=ROOT,env=ENV,capture_output=True,text=True,encoding='utf-8')
        root=Path(row['job']).parent;(root/'launch.log').write_text(p.stdout+p.stderr,encoding='utf-8')
        state=read(root/'state.json')
        return dict(row,command=command,exit_code=p.returncode,wall_seconds=time.perf_counter()-start,
                    status='completed' if p.returncode==0 and state.get('status')=='completed' else 'failed',state=state)
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(execute,row):i for i,row in enumerate(tasks)}
        for future in as_completed(futures):
            i=futures[future]
            try:tasks[i]=future.result()
            except Exception as exc:tasks[i].update(status='failed',error=repr(exc))
            write(out/'runs.json',tasks)
            print('RUN',tasks[i]['case'],tasks[i]['seed'],tasks[i]['status'],round(tasks[i].get('wall_seconds',0),2),flush=True)
    write(out/'execution.json',dict(workers=workers,wall_seconds=time.perf_counter()-started,
          completed=sum(r['status']=='completed' for r in tasks),failed=sum(r['status']!='completed' for r in tasks)))
    if any(r['status']!='completed' for r in tasks):raise RuntimeError('Some runs failed; see runs.json')


def main():
    if Path(sys.executable).resolve()!=PYTHON:raise RuntimeError('Use the validated .venv/Scripts/python.exe')
    sys.path.insert(0,str(ROOT/'src'))
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);parser.add_argument('--study',type=Path)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.stage=='prepare':prepare_all(init())
    else:
        if args.study is None or not 1<=args.workers<=8:raise ValueError('Study path and 1-8 workers required')
        run_all(args.study.resolve(),args.workers)


if __name__=='__main__':main()
