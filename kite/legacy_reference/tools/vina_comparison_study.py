"""Local external comparator. Vina is never an engine dependency or search worker for LIPDock."""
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

ROOT=Path(__file__).resolve().parents[1]
PYTHON=ROOT/'.venv/Scripts/python.exe'
PARENT=ROOT/'artifacts/multicomplex/20260927T182004Z'
VINA=ROOT/'artifacts/dependencies/vina-1.2.7/vina_1.2.7_win.exe'
VINA_SHA='e0c4b2715e0c1a74f6e92d0f3be0328ac97542eafbc111e6b1efad897a73cce5'
SEEDS=list(range(20260926,20260931))
EXHAUSTIVENESS=(8,32)
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
         PYTHONIOENCODING='utf-8')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def input_map(pdbqt):
    mapping={}
    for line in pdbqt.splitlines():
        if not line.startswith('REMARK INDEX MAP'):continue
        pairs=list(map(int,line.split()[3:]))
        if len(pairs)%2:raise ValueError('Broken Meeko index map')
        for original,serial in zip(pairs[::2],pairs[1::2]):
            if original in mapping:raise ValueError('Repeated source atom index')
            mapping[original]=serial
    atoms={int(line[6:11]):line for line in pdbqt.splitlines() if line.startswith(('ATOM','HETATM'))}
    return mapping,atoms

def ligand_gate(source):
    import numpy as np
    from rdkit import Chem
    from meeko import MoleculePreparation,PDBQTWriterLegacy,PDBQTMolecule,RDKitMolCreate
    with Path(source).open('rb') as stream:records=list(Chem.ForwardSDMolSupplier(stream,removeHs=False))
    if len(records)!=1 or records[0] is None:raise ValueError('Expected one valid source ligand')
    native=records[0]
    setups=MoleculePreparation(rigid_macrocycles=True).prepare(native)
    if len(setups)!=1:raise ValueError('Meeko returned other than one setup')
    output,success,error=PDBQTWriterLegacy.write_string(setups[0],add_index_map=True)
    if not success:raise ValueError(error)
    recreated=RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(output))[0]
    if recreated is None or recreated.GetNumConformers()!=1:raise ValueError('Meeko roundtrip failed')
    a,b=[Chem.RemoveHs(m) for m in (native,recreated)]
    if Chem.MolToSmiles(a,isomericSmiles=True)!=Chem.MolToSmiles(b,isomericSmiles=True):
        raise ValueError('Heavy-atom graph/stereo changed')
    if a.GetNumHeavyAtoms()!=b.GetNumHeavyAtoms():raise ValueError('Heavy-atom count changed')
    mapping,atoms=input_map(output)
    expected={i+1 for i in range(a.GetNumHeavyAtoms())}
    if not expected.issubset(mapping):raise ValueError('Heavy-atom PDBQT index map incomplete')
    positions=native.GetConformer().GetPositions()
    differences=[]
    for i in range(a.GetNumHeavyAtoms()):
        line=atoms[mapping[i+1]]
        coord=np.array([float(line[start:start+8]) for start in (30,38,46)])
        differences.append(float(np.linalg.norm(coord-positions[i])))
    worst=max(differences)
    if worst>0.001:raise ValueError(f'Heavy-atom coordinate changed: {worst} A')
    torsions=int(next(line.split()[1] for line in output.splitlines() if line.startswith('TORSDOF ')))
    return output,dict(heavy_atoms=a.GetNumHeavyAtoms(),max_source_coordinate_difference_A=worst,
                       canonical_isomeric_smiles=Chem.MolToSmiles(a,isomericSmiles=True),
                       vina_torsdof=torsions,meeko_version='0.8.0',rigid_macrocycles=True,
                       index_map_heavy_complete=True)

def prepare():
    if sha(VINA)!=VINA_SHA:raise ValueError('Official local Vina binary hash mismatch')
    parent=read(PARENT/'frozen_inputs.json')
    if sha(PARENT/'cases.json')!=parent['cases_sha256']:raise ValueError('Parent study changed')
    cases=[c for c in read(PARENT/'cases.json') if c['id'] in ('1HVR','1HSG','1HPV','181L','1STP')]
    if len(cases)!=5 or any(c['status']!='ready' for c in cases):raise ValueError('Five frozen inputs required')
    for c in cases:
        if any(sha(c[key])!=value for key,value in parent['inputs'][c['id']].items()):
            raise ValueError(f"Input hash changed: {c['id']}")
    out=ROOT/'artifacts/vina_comparison'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'protocol.json',dict(id='R02-V1',status='declared_before_conversion_and_docking',
        parent=str(PARENT),parent_cases_sha256=sha(PARENT/'cases.json'),
        vina_version='1.2.7',vina_exe=str(VINA),vina_sha256=VINA_SHA,
        meeko_version='0.8.0',rigid_macrocycles=True,scoring='vina',
        complexes=[c['id'] for c in cases],seeds=SEEDS,exhaustiveness=EXHAUSTIVENESS,
        cpu_per_job=4,parallel_jobs=4,num_modes=30,energy_range=100,
        box='same full side lengths and center as R02-D1/D2, no rounding or tuning',
        success='graph/stereo mapped receptor-frame heavy-atom RMSD <=2 A; top1/top5/all recorded',
        limits=['Vina exhaustiveness is not LIPDock evaluation count',
                'same numeric seed does not mean same random trajectory across engines',
                'Meeko torsion perception differs from LIPDock on some ligands',
                'development holo structures, not blind validation'],command=[sys.executable,*sys.argv]))
    protected={str(p.relative_to(ROOT)):sha(p) for folder in ('src/lipdock','src/lipdock_studio','tests','examples','data','reference','run_outputs','studio_examples')
               for p in (ROOT/folder).rglob('*') if p.is_file()}
    write(out/'protected_before.json',protected)
    rows=[]
    for c in cases:
        target=out/c['id'];target.mkdir()
        row=dict(id=c['id'],source_query=c['query'],source_receptor=c['receptor'],
                 source_reference=c['reference'],box=c['box'],
                 source_hashes=parent['inputs'][c['id']],status='conversion_pending')
        try:
            pdbqt,gate=ligand_gate(c['query'])
            (target/'ligand.pdbqt').write_text(pdbqt,encoding='ascii')
            row.update(status='ready',ligand_pdbqt=str(target/'ligand.pdbqt'),
                       ligand_pdbqt_sha256=sha(target/'ligand.pdbqt'),conversion=gate)
        except Exception as exc:row.update(status='conversion_failed',reason=f'{type(exc).__name__}: {exc}')
        rows.append(row);write(out/'cases.json',rows)
        print('CONVERT',c['id'],row['status'],row.get('reason',''),flush=True)
    write(out/'frozen_inputs.json',dict(protocol_sha256=sha(out/'protocol.json'),
          cases_sha256=sha(out/'cases.json'),files={r['id']:{'receptor':r['source_hashes']['receptor'],
          'query':r['source_hashes']['query'],'reference':r['source_hashes']['reference'],
          'ligand_pdbqt':r['ligand_pdbqt_sha256']} for r in rows if r['status']=='ready'}))
    if any(r['status']!='ready' for r in rows):raise RuntimeError('Conversions need review; no docking started')
    print(out,flush=True)

def run(out):
    from lipdock_research.windows_job import contain_process_tree
    contain_process_tree()
    protocol=read(out/'protocol.json');cases=read(out/'cases.json');frozen=read(out/'frozen_inputs.json')
    if sha(out/'protocol.json')!=frozen['protocol_sha256'] or sha(out/'cases.json')!=frozen['cases_sha256']:
        raise ValueError('Frozen manifest changed')
    if sha(VINA)!=protocol['vina_sha256']:raise ValueError('Vina binary changed')
    jobs=[]
    for c in cases:
        if c['status']!='ready':continue
        if any(sha(c['source_'+k])!=v for k,v in c['source_hashes'].items()):
            raise ValueError('Source input changed')
        if sha(c['ligand_pdbqt'])!=c['ligand_pdbqt_sha256']:raise ValueError('Converted input changed')
        for level in protocol['exhaustiveness']:
            for seed in protocol['seeds']:
                directory=out/c['id']/f'e{level}_s{seed}';directory.mkdir()
                center,size=c['box']['center_A'],c['box']['size_A']
                command=[str(VINA),'--receptor',c['source_receptor'],'--ligand',c['ligand_pdbqt'],
                         '--scoring','vina','--center_x',str(center[0]),'--center_y',str(center[1]),'--center_z',str(center[2]),
                         '--size_x',str(size[0]),'--size_y',str(size[1]),'--size_z',str(size[2]),
                         '--seed',str(seed),'--exhaustiveness',str(level),'--cpu',str(protocol['cpu_per_job']),
                         '--num_modes',str(protocol['num_modes']),'--energy_range',str(protocol['energy_range']),
                         '--out',str(directory/'poses.pdbqt')]
                jobs.append(dict(case=c['id'],seed=seed,exhaustiveness=level,directory=str(directory),
                                 command=command,status='queued'))
    write(out/'runs.json',jobs)
    def execute(row):
        start=time.perf_counter();p=subprocess.run(row['command'],cwd=ROOT,env=ENV,
                                                    capture_output=True,text=True,encoding='utf-8',errors='replace')
        folder=Path(row['directory']);(folder/'vina.stdout.log').write_text(p.stdout,encoding='utf-8')
        (folder/'vina.stderr.log').write_text(p.stderr,encoding='utf-8')
        output=folder/'poses.pdbqt'
        return dict(row,exit_code=p.returncode,wall_seconds=time.perf_counter()-start,
                    output_sha256=sha(output) if output.is_file() else None,
                    status='completed' if p.returncode==0 and output.is_file() else 'failed')
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=protocol['parallel_jobs']) as pool:
        futures={pool.submit(execute,row):i for i,row in enumerate(jobs)}
        for future in as_completed(futures):
            i=futures[future]
            try:jobs[i]=future.result()
            except Exception as exc:jobs[i].update(status='failed',error=f'{type(exc).__name__}: {exc}')
            write(out/'runs.json',jobs)
            print('RUN',jobs[i]['case'],jobs[i]['seed'],jobs[i]['exhaustiveness'],jobs[i]['status'],
                  round(jobs[i].get('wall_seconds',0),1),flush=True)
    write(out/'execution.json',dict(completed=sum(j['status']=='completed' for j in jobs),
          failed=sum(j['status']!='completed' for j in jobs),wall_seconds=time.perf_counter()-started))
    if any(j['status']!='completed' for j in jobs):raise RuntimeError('Vina runs failed; inspect runs.json')

def main():
    if Path(sys.executable).resolve()!=PYTHON:raise RuntimeError('Use full validated workspace interpreter')
    sys.path.insert(0,str(ROOT/'src'))
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    parser.add_argument('study',type=Path,nargs='?');args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.study is None:raise ValueError('Study path required')
    else:run(args.study.resolve())

if __name__=='__main__':main()
