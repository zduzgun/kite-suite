"""Separate research preparation: preserve metals, audit every original heavy atom."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import datetime as dt
import io
import json
import os
from pathlib import Path
import string
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'.venv-prep/Scripts/python.exe'
BASE=ROOT/'artifacts/b_panel_pilot/20260928T165842Z'
BANK=ROOT/'data/benchmark_bank/multicenter_hiqbind/xray_kd_v1'
sys.path.insert(0,str(ROOT/'src'))
from multicomplex_study import read,write,sha,ENV


def atoms(pdb):
    rows={}
    for line in pdb.splitlines():
        if not line.startswith(('ATOM  ','HETATM')):continue
        if line[76:78].strip() in ('H','D'):continue
        key=(line[21],line[22:27].strip(),line[12:16].strip())
        if key in rows:raise ValueError('Repeated heavy atom '+str(key))
        rows[key]=dict(xyz=[float(line[s:s+8]) for s in (30,38,46)],element=line[76:78].strip().title(),residue=line[17:20].strip())
    return rows


def prepare_one(out,ident):
    import gemmi
    import numpy as np
    from lipdock_studio.raw_structure import read_structure,residue_kind,removal_policy
    from lipdock_studio.preparation import ccd_graph,independent_query,write_sdf
    from meeko import Polymer,ResidueChemTemplates,MoleculePreparation,PDBQTWriterLegacy
    from pdbfixer import PDBFixer
    from openmm import app,unit,Platform
    from lipdock.chemistry import Receptor
    from vina_comparison_study import ligand_gate
    folder=out/ident;folder.mkdir(exist_ok=False)
    meta=read(BANK/'cases'/ident/'case.json'); h=meta['hiqbind'];pdb=h['PDBID'].upper()
    original=BANK/'source'/pdb/'complex.cif'
    structure,_=read_structure(original);model=structure[0]
    result=dict(id=ident,pdb=pdb,target=meta['target'],kd_M=meta['kd_M'],status='preparation_failed',source_sha256=sha(original))
    decisions=[];gaps=[];altlocs=[];metal_source=[]
    try:
        # Keep components participating in explicit covalent bonds to retained residues.
        linked=set()
        for link in structure.connections:
            if link.type.name in ('Covale','Disulf'):
                for partner in (link.partner1,link.partner2):linked.add((partner.chain_name,str(partner.res_id.seqid),partner.res_id.name))
        clean=gemmi.Structure();output=gemmi.Model('1')
        for ci,chain in enumerate(model):
            if ci>=62:raise ValueError('Too many chains for PDB format')
            dst=gemmi.Chain((string.ascii_uppercase+string.ascii_lowercase+string.digits)[ci]);prev=None
            for residue in chain:
                kind=residue_kind(residue); key=(chain.name,str(residue.seqid),residue.name)
                target=residue.name==h['Ligand Name'] and kind not in ('protein','unsupported_polymer')
                if target or kind=='water':
                    decisions.append(dict(key=key,action='remove',reason='query/reference component' if target else 'bulk water; water-mediated effects not modeled'));continue
                removable=removal_policy(residue)[0]
                if removable and key not in linked:
                    decisions.append(dict(key=key,action='remove',reason='auxiliary nonmetal noncofactor unlinked component'));continue
                labels=sorted({a.altloc for a in residue if a.altloc!='\x00'})
                label=max(labels,key=lambda l:(sum(a.occ for a in residue if a.altloc==l),l=='A',-ord(l))) if labels else ''
                if labels:altlocs.append(dict(key=key,chosen=label,available=labels,rule='max summed occupancy, tie A'))
                kept=[a for a in residue if not a.element.is_hydrogen and a.altloc in ('\x00',label)]
                if len({a.name for a in kept})!=len(kept):raise ValueError('Duplicate atoms after altloc selection')
                r=residue.clone()
                while len(r):del r[-1]
                for a in kept:
                    b=a.clone();b.altloc='\x00';r.add_atom(b)
                    if a.element.is_metal:metal_source.append(dict(key=key,atom=a.name,element=a.element.name,xyz=list(a.pos)))
                if kind in ('protein','unsupported_polymer'):
                    n=next((a for a in kept if a.name=='N'),None)
                    if prev is not None and n is not None and not 1<=prev.dist(n.pos)<=1.9:
                        gaps.append(dict(chain=chain.name,next_residue=str(residue.seqid),distance_A=prev.dist(n.pos),policy='observed fragments retained; no unobserved loop invented'))
                    prev=next((a.pos for a in kept if a.name=='C'),None)
                dst.add_residue(r)
                decisions.append(dict(key=key,action='retain',kind=kind,output_chain=dst.name))
            if len(dst):output.add_chain(dst)
        clean.add_model(output);clean.assign_serial_numbers()
        text=clean.make_minimal_pdb();(folder/'selected.pdb').write_text(text,encoding='utf-8')
        original_atoms=atoms(text)
        write(folder/'selection.json',dict(decisions=decisions,altlocs=altlocs,gaps=gaps,metals=metal_source,connections=[str(c) for c in structure.connections]))
        # Add only missing atoms of observed residues, never reconstruct a missing ligand or loop.
        fixer=PDBFixer(pdbfile=io.StringIO(text),platform=Platform.getPlatformByName('CPU'))
        fixer.missingResidues={};fixer.findMissingAtoms()
        additions=[dict(chain=r.chain.id,residue=r.id,name=r.name,atoms=[a.name for a in aa]) for r,aa in fixer.missingAtoms.items()]
        terminals=[dict(chain=r.chain.id,residue=r.id,name=r.name,atoms=aa) for r,aa in fixer.missingTerminals.items()]
        # Match legacy preparation's observed termini; do not add fictitious OXT
        # at experimental truncations or broken fragments. Meeko supplies H padding.
        fixer.missingTerminals={}
        fixer.addMissingAtoms(seed=20260926)
        stream=io.StringIO();app.PDBFile.writeFile(fixer.topology,fixer.positions,stream,keepIds=True);fixed=stream.getvalue()
        (folder/'repaired.pdb').write_text(fixed,encoding='utf-8')
        repaired=atoms(fixed)
        if not set(original_atoms).issubset(repaired):raise ValueError('PDBFixer lost observed heavy atoms: '+str(set(original_atoms)-set(repaired)))
        displacement=max(float(np.linalg.norm(np.array(v['xyz'])-repaired[k]['xyz'])) for k,v in original_atoms.items())
        if displacement>0.001:raise ValueError('Observed atoms moved by PDBFixer: '+str(displacement))
        for k,v in original_atoms.items():
            if repaired[k]['element']!=v['element']:raise ValueError('Observed element changed')
        write(folder/'repair.json',dict(missing_atoms=additions,terminal_atoms_not_added=terminals,added_atoms=[list(k) for k in repaired.keys()-original_atoms.keys()],max_observed_displacement_A=displacement,gaps_not_modeled=gaps,nonstandard_mutations=[]))
        templates=ResidueChemTemplates.create_from_defaults()
        if os.environ.get('LIPDOCK_CCD_GRAPH')=='1':
            from b_ccd_receptor import prepare as ccd_prepare
            lookup={tuple(d['key']):d['output_chain'] for d in decisions if d['action']=='retain'}
            explicit=[]
            for connection in structure.connections:
                if connection.type.name not in ('Covale','Disulf'):continue
                endpoints=[]
                for a in (connection.partner1,connection.partner2):
                    key=(a.chain_name,str(a.res_id.seqid),a.res_id.name)
                    if key in lookup:endpoints.append((lookup[key],str(a.res_id.seqid),a.atom_name))
                if len(endpoints)==2:explicit.append(endpoints)
            rigid,ccd_audit=ccd_prepare(fixed,explicit,out/'ccd')
            write(folder/'ccd_audit.json',ccd_audit);result['preparation_profile']=ccd_audit
            polymer=None;flex={}
        elif os.environ.get('LIPDOCK_BABEL')=='1':
            from b_babel_receptor import prepare_babel
            lookup={tuple(d['key']):d['output_chain'] for d in decisions if d['action']=='retain'}
            explicit=[]
            for connection in structure.connections:
                if connection.type.name not in ('Covale','Disulf'):continue
                endpoints=[]
                for a in (connection.partner1,connection.partner2):
                    key=(a.chain_name,str(a.res_id.seqid),a.res_id.name)
                    if key in lookup:endpoints.append((lookup[key],str(a.res_id.seqid),a.atom_name))
                if len(endpoints)==2:explicit.append(endpoints)
            rigid,babel_audit=prepare_babel(fixed,explicit)
            write(folder/'babel_audit.json',babel_audit);result['preparation_profile']=babel_audit
            polymer=None;flex={}
        elif os.environ.get('LIPDOCK_NAMED_CONNECTIVITY')=='1':
            from b_named_receptor import build_named_polymer
            lookup={tuple(d['key']):d['output_chain']+':'+d['key'][1] for d in decisions if d['action']=='retain'}
            links=set()
            for connection in structure.connections:
                if connection.type.name not in ('Covale','Disulf'):continue
                endpoints=[]
                for a in (connection.partner1,connection.partner2):
                    key=(a.chain_name,str(a.res_id.seqid),a.res_id.name)
                    if key in lookup:endpoints.append((lookup[key],a.atom_name))
                if len(endpoints)==2:links.add(frozenset(endpoints))
            polymer,bond_audit=build_named_polymer(fixed,templates,links)
            write(folder/'bond_audit.json',bond_audit)
        else:
            polymer=Polymer.from_pdb_string(fixed,templates,MoleculePreparation(),allow_bad_res=False,forgive_extra_bonds=False)
        if polymer is not None:rigid,flex=PDBQTWriterLegacy.write_from_polymer(polymer)
        if flex:raise ValueError('Unexpected flexible receptor')
        receptor=folder/'receptor.pdbqt';receptor.write_text(rigid,encoding='utf-8')
        # Identity may be renamed by template matching: require element-compatible coordinate coverage.
        from scipy.spatial import cKDTree
        rec=[]
        for line in rigid.splitlines():
            if line.startswith(('ATOM  ','HETATM')) and line[77:].strip() not in ('H','HD','HS'):
                rec.append([float(line[s:s+8]) for s in (30,38,46)])
        coords=np.array([r['xyz'] for r in repaired.values()]);tree=cKDTree(rec);d,ix=tree.query(coords)
        if len(rec)!=len(coords) or len(set(ix))!=len(coords) or d.max()>0.001:raise ValueError('Receptor heavy atom coverage changed')
        result.update(receptor=str(receptor),metal_count=len(metal_source),heavy_atom_count=len(rec),gaps=gaps,repair_added_count=len(repaired)-len(original_atoms),max_heavy_coordinate_difference_A=float(d.max()))
        component=h['Ligand Name'];template=BANK/'source/ccd'/f'{component}_element_case.cif'
        if not template.exists():template=BANK/'source/ccd'/f'{component}.cif'
        graph,_,_=ccd_graph(component,template)
        query_errors=[]
        for query_seed in (20260926,20260927,20260928):
            try:query=independent_query(graph,query_seed);break
            except ValueError as exc:query_errors.append(str(exc))
        else:raise ValueError('Three independent graph embedding attempts failed: '+str(query_errors))
        result['query_generation']=dict(seed=query_seed,previous_errors=query_errors,reference_coordinates_used=False)
        write_sdf(folder/'query.sdf',query)
        pdbqt,gate=ligand_gate(folder/'query.sdf');(folder/'query.pdbqt').write_text(pdbqt,encoding='utf-8')
        points=np.array([a['xyz'] for a in meta['observed_atoms']]);low=points.min(axis=0)-5;high=points.max(axis=0)+5
        result.update(query=str(folder/'query.sdf'),ligand_pdbqt=str(folder/'query.pdbqt'),reference=str(BANK/'cases'/ident/'observed_reference.sdf'),box=dict(center_A=((low+high)/2).tolist(),size_A=(high-low).tolist()),conversion=gate,evidence='original deposited coordinates preserved; no frame transform',status='prepared_engine_check_pending')
        try:Receptor.from_pdbqt(receptor);result['lipdock_compatible']=True
        except Exception as exc:result.update(lipdock_compatible=False,lipdock_reason=str(exc))
        result['hashes']={k:sha(result[k]) for k in ('query','ligand_pdbqt','receptor','reference')}
        result['templates']={k:v.residue_template_key for k,v in polymer.monomers.items()} if polymer is not None else None
        result['scientific_limits']=['unobserved loops not modeled','added heavy atoms are modeled, not experimental','default residue template protonation; no assay pH optimization','generic docking scores do not validate metal coordination energetics']
    except Exception as exc:
        import traceback
        result.update(error=str(exc));(folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
    write(folder/'result.json',result)
    print(ident,result['status'],result.get('lipdock_compatible'),result.get('error','')[:180],flush=True)


def main():
    if Path(sys.executable).resolve()!=PREP:raise RuntimeError('Use isolated .venv-prep interpreter')
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['all','one']);p.add_argument('--study',type=Path);p.add_argument('--case');args=p.parse_args()
    if args.stage=='one':prepare_one(args.study.resolve(),args.case);return
    out=ROOT/'artifacts/b_panel_extended'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ');out.mkdir(parents=True)
    accepted=read(BANK/'collection.json')['accepted'];old={c['id']:c for c in read(BASE/'cases.json')}
    write(out/'protocol.json',dict(id='R02-B10',source_bank=str(BANK),source_collection_sha256=sha(BANK/'collection.json'),cases=[c['case_id'] for c in accepted],previous_study=str(BASE),preparation='preserve all metals/cofactors/covalent components; deterministic residue altloc; PDBFixer add atoms to observed residues only; Meeko templates; no silent deletion',engine='unchanged 0.2.1; metals are explicitly unsupported',query_seed=20260926,original17='reuse immutable prior inputs and outputs',limits='technical input preparation is distinct from scientifically validated missing-loop or metal chemistry'))
    write(out/'protected.json',{str(p.relative_to(ROOT)):sha(p) for base in (BANK,ROOT/'src/lipdock',ROOT/'tests',BASE) for p in base.rglob('*') if p.is_file()})
    print('STUDY',out,flush=True)
    rows=[];todo=[]
    for item in accepted:
        ident=item['case_id']
        if old[ident]['status']=='ready':rows.append(dict(old[ident],status='reused_previous_ready',lipdock_compatible=True,previous_study=str(BASE)))
        else:todo.append(ident)
    write(out/'cases.json',rows)
    def run(ident):
        cmd=[str(PREP),'-B',str(Path(__file__)),'one','--study',str(out),'--case',ident]
        start=time.perf_counter()
        env=dict(ENV,OPENMM_CPU_THREADS='1',PYTHONUTF8='1')
        try:
            proc=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',timeout=300)
            folder=out/ident;folder.mkdir(exist_ok=True);(folder/'launch.log').write_text(proc.stdout+'\n'+proc.stderr,encoding='utf-8')
            row=read(folder/'result.json') if (folder/'result.json').exists() else dict(id=ident,status='worker_failed',error=proc.stderr[-3000:])
            row.update(command=cmd,exit_code=proc.returncode,wall_seconds=time.perf_counter()-start)
        except Exception as exc:row=dict(id=ident,status='worker_failed',error=repr(exc))
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run,i) for i in todo]
        for f in as_completed(futures):
            row=f.result();rows.append(row);write(out/'cases.json',rows)
            print('PREP',len(rows),row['id'],row['status'],row.get('lipdock_compatible'),str(row.get('error',''))[:100],flush=True)
    write(out/'frozen.json',dict(protocol=sha(out/'protocol.json'),cases=sha(out/'cases.json')))


if __name__=='__main__':main()
