"""Post-hoc Vina pose analysis in the frozen receptor frame. No search inputs are changed."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
if Path(sys.executable).resolve()!=ROOT/'.venv/Scripts/python.exe':
    raise RuntimeError('Use the validated workspace interpreter')
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree
from meeko import PDBQTMolecule,RDKitMolCreate
from lipdock.chemistry import Ligand,Receptor
from lipdock_studio.comparison import atom_signature
from analyze_multicomplex import mapping_targets


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def analyze(case,job,context=None):
    if context is None:
        ligand=Ligand.from_file(case['source_query'])
        query=Chem.RemoveHs(ligand.mol)
        targets=mapping_targets(ligand,case['source_reference'])
        receptor=Receptor.from_pdbqt(case['source_receptor'])
        tree=cKDTree(receptor.coordinates)
        context=query,targets,tree
    query,targets,tree=context
    output=Path(job['directory'])/'poses.pdbqt'
    if sha(output)!=job['output_sha256']:raise ValueError('Vina output hash changed')
    pdbqt=output.read_text(encoding='utf-8')
    molecules=RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(pdbqt))
    if len(molecules)!=1 or molecules[0] is None:raise ValueError('Vina output reconstruction failed')
    recovered=Chem.RemoveHs(molecules[0])
    if Chem.MolToSmiles(query,isomericSmiles=True)!=Chem.MolToSmiles(recovered,isomericSmiles=True):
        raise ValueError('Vina output graph or stereo differs from query')
    if query.GetNumHeavyAtoms()!=recovered.GetNumHeavyAtoms():raise ValueError('Vina output heavy atoms differ')
    matches=recovered.GetSubstructMatches(query,uniquify=False,useChirality=True,maxMatches=4097)
    matches=[m for m in matches if all(atom_signature(a)==atom_signature(recovered.GetAtomWithIdx(m[a.GetIdx()])) for a in query.GetAtoms())]
    if not 0<len(matches)<4097:raise ValueError('Vina output heavy mapping ambiguous or incomplete')
    score_lines=[l for l in pdbqt.splitlines() if l.startswith('REMARK VINA RESULT:')]
    if len(score_lines)!=recovered.GetNumConformers():raise ValueError('Vina score/pose count mismatch')
    scores=[float(l.split()[3]) for l in score_lines]
    if scores!=sorted(scores):raise ValueError('Vina output score order differs')
    center=np.array(case['box']['center_A'],float);half=np.array(case['box']['size_A'],float)/2
    poses=[]
    for rank,(conf,score) in enumerate(zip(recovered.GetConformers(),scores),1):
        xyz=np.asarray(conf.GetPositions())[list(matches[0])]
        rmsd=float(np.sqrt(np.mean(np.sum((targets-xyz[None,:,:])**2,axis=2),axis=1)).min())
        near=tree.query(xyz)[0]
        pairs=sum(len(x) for x in tree.query_ball_point(xyz,np.nextafter(2.,0.)))
        outside=int(np.any((xyz<center-half)|(xyz>center+half),axis=1).sum())
        poses.append(dict(rank=rank,vina_score=score,rmsd_A=rmsd,min_contact_A=float(near.min()),
                          heavy_pairs_lt_2A=pairs,outside_box_atoms=outside))
    if not poses:raise ValueError('Vina output has no poses')
    return dict(case=job['case'],seed=job['seed'],exhaustiveness=job['exhaustiveness'],
                status='analyzed',wall_seconds=job['wall_seconds'],heavy_atoms=query.GetNumHeavyAtoms(),
                source_to_reference_mappings=len(targets),query_to_output_mappings=len(matches),
                vina_torsdof=case['conversion']['vina_torsdof'],pose_count=len(poses),
                top1_rmsd_A=poses[0]['rmsd_A'],top5_rmsd_A=min(p['rmsd_A'] for p in poses[:5]),
                best_recorded_rmsd_A=min(p['rmsd_A'] for p in poses),
                best_recorded_rank=min(poses,key=lambda p:p['rmsd_A'])['rank'],
                top1_score=poses[0]['vina_score'],top1_quality={k:poses[0][k] for k in
                ('min_contact_A','heavy_pairs_lt_2A','outside_box_atoms')},poses=poses)


def main():
    if len(sys.argv)!=2:raise ValueError('Usage: analyze_vina_comparison.py STUDY')
    out=Path(sys.argv[1]).resolve();frozen=read(out/'frozen_inputs.json')
    if sha(out/'protocol.json')!=frozen['protocol_sha256'] or sha(out/'cases.json')!=frozen['cases_sha256']:
        raise ValueError('Frozen study manifest changed')
    cases={c['id']:c for c in read(out/'cases.json')}
    jobs=read(out/'runs.json')
    for c in cases.values():
        if c['status']!='ready':raise ValueError('Conversion failed: '+c['id'])
        for key,digest in c['source_hashes'].items():
            if sha(c['source_'+key])!=digest:raise ValueError('Source changed: '+key)
        if sha(c['ligand_pdbqt'])!=c['ligand_pdbqt_sha256']:raise ValueError('Ligand PDBQT changed')
    contexts={}
    rows=[]
    for job in jobs:
        if job['status']!='completed':
            rows.append(dict(case=job['case'],seed=job['seed'],exhaustiveness=job['exhaustiveness'],
                             status='N/A',reason=job.get('error','Vina execution failed')))
            continue
        try:
            if job['case'] not in contexts:
                case=cases[job['case']]
                ligand=Ligand.from_file(case['source_query'])
                contexts[job['case']]=(Chem.RemoveHs(ligand.mol),
                    mapping_targets(ligand,case['source_reference']),
                    cKDTree(Receptor.from_pdbqt(case['source_receptor']).coordinates))
            rows.append(analyze(cases[job['case']],job,contexts[job['case']]))
        except Exception as exc:
            rows.append(dict(case=job['case'],seed=job['seed'],exhaustiveness=job['exhaustiveness'],
                             status='N/A',reason=f'{type(exc).__name__}: {exc}'))
        print('ANALYZE',rows[-1]['case'],rows[-1]['seed'],rows[-1]['exhaustiveness'],rows[-1]['status'],flush=True)
        write(out/'analysis.json',dict(runs=rows))
    protected=read(out/'protected_before.json')
    changed=[name for name,digest in protected.items() if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
    summary=[]
    for case in cases:
        for level in (8,32):
            subset=[r for r in rows if r['case']==case and r['exhaustiveness']==level]
            valid=[r for r in subset if r['status']=='analyzed']
            summary.append(dict(case=case,exhaustiveness=level,valid=len(valid),planned=len(subset),
                top1_le2A=sum(r['top1_rmsd_A']<=2 for r in valid),
                top5_le2A=sum(r['top5_rmsd_A']<=2 for r in valid),
                recorded_le2A=sum(r['best_recorded_rmsd_A']<=2 for r in valid),
                top1_median_A=statistics.median(r['top1_rmsd_A'] for r in valid) if valid else None,
                mean_wall_seconds=statistics.mean(r['wall_seconds'] for r in valid) if valid else None))
    baseline=read(ROOT/'artifacts/multicomplex/20260927T182004Z/analysis.json')['runs']
    extended=read(ROOT/'artifacts/budget_extension/20260927T184249Z/analysis.json')['runs']
    lpi=[]
    for name,source in (('6000',baseline),('24000',extended)):
        for case in cases:
            subset=[r for r in source if r['case']==case]
            lpi.append(dict(case=case,budget=int(name),valid=len(subset),
                top1_le2A=sum(r['top1_rmsd_A']<=2 for r in subset),
                top5_le2A=sum(r['top5_rmsd_A']<=2 for r in subset),
                sampled_le2A=sum(r['best_sampled_rmsd_A']<=2 for r in subset)))
    result=dict(command=sys.argv,protocol_sha256=frozen['protocol_sha256'],runs=rows,summary=summary,
                lpi_comparison=lpi,protected_files=len(protected),protected_changed=changed)
    write(out/'analysis.json',result)
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=('case','seed','exhaustiveness','status','reason','pose_count','top1_rmsd_A',
                'top5_rmsd_A','best_recorded_rmsd_A','top1_score','wall_seconds')
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({key:row.get(key) for key in fields})
    print('VALID',sum(r['status']=='analyzed' for r in rows),'OF',len(rows),
          'PROTECTED_CHANGED',len(changed),flush=True)
    if changed:raise RuntimeError('Protected source/input files changed')
    if len(rows)!=50 or any(r['status']!='analyzed' for r in rows):raise RuntimeError('Incomplete comparison')

if __name__=='__main__':main()
