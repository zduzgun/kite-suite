"""Addendum 12: only invented metadata, structures and confidence values."""
import io
import json
from pathlib import Path

import gemmi
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from bench_f import f3_rows_boltz as B


def numbering(sequence='AAAA', monomers=None, unobserved=()):
    monomers = monomers or ['ALA']*len(sequence)
    text = ('_entity_poly.entity_id 1\n_entity_poly.pdbx_seq_one_letter_code_can '+sequence+'\n#\n'
            '_struct_asym.id A\n_struct_asym.entity_id 1\n#\nloop_\n'
            '_pdbx_poly_seq_scheme.asym_id\n_pdbx_poly_seq_scheme.seq_id\n'
            '_pdbx_poly_seq_scheme.mon_id\n_pdbx_poly_seq_scheme.pdb_strand_id\n'
            '_pdbx_poly_seq_scheme.auth_seq_num\n_pdbx_poly_seq_scheme.pdb_seq_num\n'
            '_pdbx_poly_seq_scheme.pdb_ins_code\n')
    for pos, name in enumerate(monomers,1):
        num = '?' if pos in unobserved else str(10+pos)
        text += f'A {pos} {name} X {num} {num} .\n'
    return text+'#\n'


def test_metadata_parser_stops_before_coordinate_fields():
    stream = io.StringIO(numbering()+'_atom_site.Cartn_x\nDO_NOT_CONSUME\n')
    block = B.metadata_block(stream)
    assert stream.readline() == '_atom_site.Cartn_x\n'
    assert B.residue_map(block,{'A':'AAAA'})['A'][0]['auth_asym_id']=='X'


def test_metadata_before_atom_site_required():
    with pytest.raises(B.EvaluationFailure,match='before atom_site') as error:
        B.metadata_block(io.StringIO('_atom_site.Cartn_x\n'))
    assert error.value.code=='E_RESIDUE_MAP'


@pytest.mark.parametrize('sequence,monomers', [('AAAT',None),('AAAA',['ALA','GLY','ALA','ALA'])])
def test_residue_map_sequence_mismatch(sequence,monomers):
    block = B.metadata_block(io.StringIO(numbering(monomers=monomers)))
    with pytest.raises(B.EvaluationFailure) as error:
        B.residue_map(block,{'A':sequence})
    assert error.value.code=='E_RESIDUE_MAP'


def test_observed_flag_and_canonical_positions():
    rows = B.residue_map(B.metadata_block(io.StringIO(numbering(unobserved=(2,)))),{'A':'AAAA'})['A']
    assert [r['sequence_position'] for r in rows]==[1,2,3,4]
    assert [r['observed'] for r in rows]==[True,False,True,True]
    assert rows[1]['auth_seq_id'] is None


def test_yaml_parser_matches_frozen_writer(tmp_path):
    from bench_f.f2_arms import boltz_yaml
    path = tmp_path/'case.yaml'
    path.write_text(boltz_yaml({'A':'AAAA','XYZ':'GG'},'C[NH3+]'))
    assert B.yaml_inputs(path)==({'A':'AAAA','XYZ':'GG'},'C[NH3+]')


def ca_fixture():
    return {('A',i+1):np.array(p,dtype=float) for i,p in enumerate(((0,0,0),(2,0,0),(0,2,0),(0,0,2)))}


def test_pocket_observed_only_inclusive_ten_angstrom():
    mapping = {'A':[dict(sequence_position=1,observed=True),dict(sequence_position=2,observed=False),
                    dict(sequence_position=3,observed=True)]}
    ca = {('A',1):np.array([10.,0,0]),('A',2):np.zeros(3),('A',3):np.array([10.01,0,0])}
    assert B.pocket_positions(mapping,ca,[[0,0,0]])==[('A',1)]


@pytest.mark.parametrize('points', [((0,0,0),(1,0,0)), ((0,0,0),(1,0,0),(2,0,0),(3,0,0)),
                                  ((0,0,0),(1,0,0),(0,1,0)), ((0,0,0),(1,0,0),(0,1,0),(1,1,0))])
def test_insufficient_collinear_three_and_coplanar_fail(points):
    ca = {('A',i+1):np.array(p,dtype=float) for i,p in enumerate(points)}
    with pytest.raises(B.EvaluationFailure) as error:
        B.pocket_transform(ca,ca,list(ca))
    assert error.value.code=='E_POCKET_ALIGN'


def test_kabsch_recovers_rigid_transform():
    crystal = ca_fixture()
    rot = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    predicted = {k:p@rot+[7.,-3,5] for k,p in crystal.items()}
    rotation,translation = B.pocket_transform(crystal,predicted,list(crystal))
    for key in crystal:
        np.testing.assert_allclose(predicted[key]@rotation+translation,crystal[key],atol=1e-12)
    assert np.linalg.det(rotation)==pytest.approx(1)


def molecule(smiles='CCO'):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles,params)
    AllChem.EmbedMolecule(mol,randomSeed=17)
    return mol


def write_sdf(path,mol):
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)


def complex_fixture(folder,rotation=None,translation=None,ligand_shift=None):
    folder.mkdir()
    rotation = np.eye(3) if rotation is None else rotation
    translation = np.zeros(3) if translation is None else np.asarray(translation)
    ligand_shift = np.zeros(3) if ligand_shift is None else np.asarray(ligand_shift)
    mol = molecule()
    xyz = mol.GetConformer().GetPositions()
    reference = folder/'reference.sdf'
    write_sdf(reference,mol)
    def structure(predicted):
        st = gemmi.Structure(); model = gemmi.Model('1'); chain = gemmi.Chain('A' if predicted else 'X')
        for (_,position), coord in ca_fixture().items():
            res = gemmi.Residue(); res.name='ALA'; res.seqid=gemmi.SeqId(position if predicted else 10+position,' ')
            res.entity_type=gemmi.EntityType.Polymer; res.subchain='A'; res.label_seq=position
            atom = gemmi.Atom(); atom.name='CA'; atom.element=gemmi.Element('C')
            p = coord@rotation+translation if predicted else coord
            atom.pos=gemmi.Position(*p); res.add_atom(atom); chain.add_residue(res)
        model.add_chain(chain)
        chain=gemmi.Chain('LG'); res=gemmi.Residue(); res.name='LIG'; res.seqid=gemmi.SeqId(1,' ')
        res.entity_type=gemmi.EntityType.NonPolymer; res.subchain='L'
        for i,a in enumerate(mol.GetAtoms()):
            atom=gemmi.Atom(); atom.name=a.GetSymbol()+str(i+1); atom.element=gemmi.Element(a.GetSymbol())
            p=(xyz[i]+ligand_shift)@rotation+translation if predicted else xyz[i]
            atom.pos=gemmi.Position(*p); res.add_atom(atom)
        chain.add_residue(res); model.add_chain(chain); st.add_model(model)
        return st
    crystal=folder/'crystal.cif'; model=folder/'rank0.cif'
    structure(False).make_mmcif_document().write_file(str(crystal))
    structure(True).make_mmcif_document().write_file(str(model))
    mapping = folder/'map.json'
    B.save_new(mapping,dict(status='OK',chains=B.residue_map(B.metadata_block(io.StringIO(numbering())),{'A':'AAAA'})))
    confidence=folder/'confidence.json'; B.save_new(confidence,{'confidence_score':0.51})
    return dict(pdb_id='FAKE',seed=B.SEEDS[0],failure=None,status='OK',reason='',
                model=str(model),confidence=str(confidence),mapping=str(mapping),reference=str(reference),
                crystal_structure=str(crystal),sequences={'A':'AAAA'},smiles='CCO')


def test_fake_cif_rigid_invariance_and_known_ligand_shift(tmp_path):
    base = complex_fixture(tmp_path/'base')
    rot = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    rotated = complex_fixture(tmp_path/'rotated',rot,[8,-4,3])
    shifted = complex_fixture(tmp_path/'shifted',rot,[8,-4,3],[3,0,0])
    proteins=[]
    def fake_pb(mol,protein):
        proteins.append(gemmi.read_structure(str(protein)))
        return True
    a=B.evaluate_task(base,tmp_path/'protein_a.cif',fake_pb)
    b=B.evaluate_task(rotated,tmp_path/'protein_b.cif',fake_pb)
    c=B.evaluate_task(shifted,tmp_path/'protein_c.cif',fake_pb)
    assert a['status']==b['status']==c['status']=='ok'
    assert b['rmsd']==pytest.approx(a['rmsd'],abs=0.002)
    assert c['rmsd']==pytest.approx(3,abs=0.002)
    assert c['score']==0.51 and c['pb_valid'] is True
    np.testing.assert_allclose(list(proteins[1][0][0][0][0].pos),[0,0,0],atol=0.002)
    assert [chain.name for chain in proteins[1][0]]==['A']


def test_missing_model_failure_without_reading_other_files(tmp_path):
    task=dict(pdb_id='FAKE',seed=B.SEEDS[0],status='OK',failure=None,
              model=str(tmp_path/'missing.cif'),confidence=str(tmp_path/'missing.json'))
    assert B.evaluate_task(task,tmp_path/'unused.cif')['status']=='E_BOLTZ_NO_MODEL'


def test_pending_before_any_output_or_evaluation(tmp_path):
    destination=tmp_path/'rows'
    tasks=[dict(pdb_id='FAKE',seed=B.SEEDS[0],status='PENDING')]
    with pytest.raises(RuntimeError,match='E_PENDING'):
        B.write_rows(tasks,destination,lambda *args:pytest.fail('must not evaluate'))
    assert not destination.exists()


def test_full_frozen_denominator_failure_rows(tmp_path):
    ids=[f'ID{i:04}' for i in range(1512)]
    failures={i:'E_PDB_FORMAT' if n<23 else 'E_PREP_REJECTED' for n,i in enumerate(ids[:116])}
    statuses={(i,s):dict(status='FAILED',reason='E_OOM') for i in ids[116:] for s in B.SEEDS}
    tasks=B.planned_tasks(ids,failures,statuses)
    result=B.write_rows(tasks,tmp_path/'rows')
    assert result['rows']==4536
    assert result['statuses']=={'E_PDB_FORMAT':69,'E_PREP_REJECTED':279,'E_OOM':4188}


def test_record16_imine_mapping_after_full_hydrogen_removal(tmp_path):
    from bench_f.f3_mapping import strip_hydrogens
    mol=molecule('[H]/N=C(/C)CC')
    path=tmp_path/'imine.sdf'; write_sdf(path,strip_hydrogens(mol))
    assert B.mapped_rmsd(mol,path)==pytest.approx(0,abs=0.001)


def test_failed_map_code_preserved_before_structure_read(tmp_path):
    mapping=tmp_path/'map.json'; B.save_new(mapping,{'status':'E_RESIDUE_MAP'})
    model=tmp_path/'model.cif'; model.write_text('DO_NOT_PARSE')
    conf=tmp_path/'conf.json'; conf.write_text('DO_NOT_PARSE')
    task=dict(pdb_id='FAKE',seed=B.SEEDS[0],failure=None,status='OK',mapping=str(mapping),
              model=str(model),confidence=str(conf))
    assert B.evaluate_task(task,tmp_path/'unused.cif')['status']=='E_RESIDUE_MAP'


def test_stage_b_freeze_links_byte_copy_and_h2_rows(tmp_path):
    from bench_f import f3_analysis as F
    cases=tmp_path/'cases.jsonl'; cases.write_text(json.dumps({'pdb_id':'FAKE'})+'\n')
    parent=F.freeze(cases,None,None,tmp_path/'parent')
    original=b'{"opaque_synthetic_value": 123}\n'
    (parent/'analysis_A.json').write_bytes(original)
    rows=tmp_path/'boltz.jsonl'; h2=tmp_path/'h2.jsonl'
    for path,arm in ((rows,'boltz2'),(h2,'h2')):
        path.write_text(''.join(json.dumps(dict(B.failure_row('FAKE',s,'E_OOM'),arm=arm))+'\n' for s in B.SEEDS))
    dest=tmp_path/'stageB'
    result=B.prepare_stage_b(dest,parent,rows,h2,B.sha(parent/'protocol_freeze.json'),
                             B.sha(parent/'analysis_A.json'),B.sha(Path(F.__file__)),1)
    assert result['rows']==6 and result['analysis_executed'] is False
    assert (dest/'analysis_A.json').read_bytes()==original
    assert result['analysis_A_sha256']==B.sha(parent/'analysis_A.json')
    assert B.validate_rows(dest/'rows_B.jsonl',['FAKE'])['rows']==3
    assert B.validate_rows(dest/'rows_B.jsonl',['FAKE'],'h2')['rows']==3
    assert not (dest/'analysis_B.json').exists()


def test_no_freeze_if_rows_missing(tmp_path):
    from bench_f import f3_analysis as F
    cases=tmp_path/'cases'; cases.write_text('{"pdb_id":"FAKE"}\n')
    parent=F.freeze(cases,None,None,tmp_path/'parent')
    (parent/'analysis_A.json').write_text('{}')
    with pytest.raises(FileNotFoundError):
        B.prepare_stage_b(tmp_path/'new',parent,tmp_path/'missing',tmp_path/'missing2',
                          B.sha(parent/'protocol_freeze.json'),B.sha(parent/'analysis_A.json'),B.sha(Path(F.__file__)),1)
    assert not (tmp_path/'new').exists()


def synthetic_collection(tmp_path,monkeypatch,pending=False):
    from bench_f import f2_boltz_colab as runtime
    bundle=tmp_path/'bundle'; bundle.mkdir()
    (bundle/'cases').mkdir(); (bundle/'cases/FAKE.yaml').write_text('synthetic yaml')
    B.save_new(bundle/'protocol.json',{'synthetic':True})
    tasks=[dict(pdb_id='FAKE',seed=s,gpu_class='LOCAL') for s in B.SEEDS]
    B.save_new(bundle/'tasks.json',tasks)
    (bundle/'tasks.tsv').write_text('pdb_id\tseed\tgpu_class\n'+''.join(f'FAKE\t{s}\tLOCAL\n' for s in B.SEEDS))
    B.save_new(bundle/'MANIFEST_SHA256.json',{'files':{}})
    monkeypatch.setattr(runtime,'verify_bundle',lambda b:None)
    out=tmp_path/'out'; out.mkdir()
    for task in tasks:
        if pending and task['seed']==B.SEEDS[-1]:
            continue
        seed=task['seed']; folder=out/'results/FAKE'/str(seed); folder.mkdir(parents=True)
        names=runtime.result_names('FAKE')
        (folder/names[0]).write_text('data_synthetic_cif\n')
        (folder/names[1]).write_text('{"confidence_score":0.5}\n')
        status=out/'status/FAKE'/(str(seed)+'.tsv'); status.parent.mkdir(parents=True,exist_ok=True)
        status.write_text(f'FAKE\t{seed}\tLOCAL\tOK\t\n')
        seal=out/'seals/FAKE'/(str(seed)+'.json'); seal.parent.mkdir(parents=True,exist_ok=True)
        B.save_new(seal,dict(task,status='OK',reason='',files={n:B.sha(folder/n) for n in names},
            status_sha256=B.sha(status),inputs=dict(protocol=B.sha(bundle/'protocol.json'),
            manifest=B.sha(bundle/'MANIFEST_SHA256.json'),yaml=B.sha(bundle/'cases/FAKE.yaml'),msa_manifest='fake_msa_hash')))
    collection=tmp_path/'collection'
    runtime.collect(bundle,out,collection)
    return bundle,out,collection


def test_collection_authenticates_status_and_every_hash_without_values(tmp_path,monkeypatch):
    bundle,out,collection=synthetic_collection(tmp_path,monkeypatch)
    original_read=B.read
    def metadata_only(path):
        if Path(path).name.startswith('confidence_'):
            pytest.fail('collection verification must not parse confidence values')
        return original_read(path)
    monkeypatch.setattr(B,'read',metadata_only)
    statuses=B.verify_collection(bundle,collection,B.sha(collection/'collection_receipt.json'))
    assert len(statuses)==3
    assert all(r['status']=='OK' for r in statuses.values())


@pytest.mark.parametrize('target',['result','status','receipt'])
def test_collection_hash_tampering_stops(tmp_path,monkeypatch,target):
    bundle,out,collection=synthetic_collection(tmp_path,monkeypatch)
    receipt_hash=B.sha(collection/'collection_receipt.json')
    paths={'result':out/'results/FAKE'/str(B.SEEDS[0])/'FAKE_model_0.cif',
           'status':out/'status/FAKE'/(str(B.SEEDS[0])+'.tsv'),
           'receipt':collection/'collection_receipt.json'}
    with paths[target].open('a') as handle:
        handle.write('altered')
    with pytest.raises(RuntimeError,match='E_HASH|E_SEAL_HASH'):
        B.verify_collection(bundle,collection,receipt_hash)


def test_pending_collect_prevents_all_planning(tmp_path,monkeypatch):
    bundle,out,collection=synthetic_collection(tmp_path,monkeypatch,True)
    statuses=B.verify_collection(bundle,collection,B.sha(collection/'collection_receipt.json'))
    with pytest.raises(RuntimeError,match='E_PENDING'):
        B.planned_tasks(['FAKE'],{},statuses)


def test_template_restores_formal_charge_in_fake_structure(tmp_path):
    st=gemmi.Structure(); model=gemmi.Model('1'); chain=gemmi.Chain('LG')
    res=gemmi.Residue(); res.name='LIG'; res.seqid=gemmi.SeqId(1,' ')
    for name,element,p in [('C1','C',(0,0,0)),('N2','N',(1.45,0,0))]:
        atom=gemmi.Atom(); atom.name=name; atom.element=gemmi.Element(element); atom.pos=gemmi.Position(*p)
        res.add_atom(atom)
    chain.add_residue(res); model.add_chain(chain); st.add_model(model)
    mol=B.ligand_from_structure(st,{},'C[NH3+]')
    assert Chem.MolToSmiles(Chem.RemoveHs(mol))=='C[NH3+]'
    assert sum(a.GetFormalCharge() for a in mol.GetAtoms())==1


def test_cif_alignment_failure_row(tmp_path):
    task=complex_fixture(tmp_path/'bad')
    st=gemmi.read_structure(task['model'])
    del st[0][0][3]
    st.make_mmcif_document().write_file(task['model'])
    row=B.evaluate_task(task,tmp_path/'unused.cif',lambda *args:pytest.fail('PB must not run'))
    assert row['status']=='E_POCKET_ALIGN' and row['rmsd'] is None


@pytest.mark.parametrize('sequence,size',[('AG',0),('XAG',1)])
def test_record18_ace_n_cap_zero_and_one_letter(sequence,size):
    block=B.metadata_block(io.StringIO(numbering(sequence,['ACE','ALA','GLY'])))
    blocks={}
    rows=B.residue_map(block,{'A':sequence},blocks)['A']
    assert blocks['A'][0]['yaml_length']==size
    assert blocks['A'][0]['scheme_length']==1
    assert [r['mon_id'] for r in rows if r['mapped']]==['ALA','GLY']
    assert len(rows)==len(sequence)


@pytest.mark.parametrize('sequence,size',[('AG',0),('AGX',1)])
def test_record18_nh2_c_cap(sequence,size):
    blocks={}
    rows=B.residue_map(B.metadata_block(io.StringIO(numbering(sequence,['ALA','GLY','NH2']))),{'A':sequence},blocks)['A']
    assert blocks['A'][0]['yaml_length']==size
    assert [r['mapped'] for r in rows[:2]]==[True,True]
    if size:
        assert rows[-1]['mapped'] is False


def test_record18_internal_kcx_block():
    blocks={}
    rows=B.residue_map(B.metadata_block(io.StringIO(numbering('AKG',['ALA','KCX','GLY']))),{'A':'AKG'},blocks)['A']
    assert [r['mapped'] for r in rows]==[True,False,True]
    assert blocks['A'][0]['mon_ids']==['KCX']
    assert blocks['A'][0]['yaml_positions']==[2]


def test_record18_cro_block_three_yaml_letters():
    blocks={}
    rows=B.residue_map(B.metadata_block(io.StringIO(numbering('AGYGV',['ALA','CRO','VAL']))),{'A':'AGYGV'},blocks)['A']
    assert [r['mapped'] for r in rows]==[True,False,False,False,True]
    assert blocks['A'][0]['scheme_length']==1
    assert blocks['A'][0]['yaml_length']==3
    assert rows[-1]['sequence_position']==5 and rows[-1]['label_seq_id']==3


@pytest.mark.parametrize('sequence',['VKG','AGKV'])
def test_record18_anchor_mismatch_or_order_break_still_fails(sequence):
    block=B.metadata_block(io.StringIO(numbering(sequence,['ALA','KCX','GLY'])))
    with pytest.raises(B.EvaluationFailure,match='anchor mismatch|order break') as error:
        B.residue_map(block,{'A':sequence})
    assert error.value.code=='E_RESIDUE_MAP'


def test_record18_block_excluded_even_when_observed_and_inside_pocket():
    mapping=B.residue_map(B.metadata_block(io.StringIO(numbering('AKG',['ALA','KCX','GLY']))),{'A':'AKG'})
    assert mapping['A'][1]['observed'] is True and mapping['A'][1]['mapped'] is False
    ca={('A',i):np.zeros(3) for i in range(1,4)}
    assert B.pocket_positions(mapping,ca,[[0,0,0]])==[('A',1),('A',3)]


def test_record18_standard_only_entries_unchanged_except_mapped():
    rows=B.residue_map(B.metadata_block(io.StringIO(numbering())),{'A':'AAAA'})['A']
    for i,row in enumerate(rows,1):
        assert row==dict(sequence_position=i,label_asym_id='A',auth_asym_id='X',label_seq_id=i,
                        auth_seq_id=str(10+i),pdb_seq_num=str(10+i),pdb_ins_code=None,
                        mon_id='ALA',observed=True,mapped=True)


def test_record18_ambiguous_block_boundaries_do_not_choose_arbitrarily():
    block=B.metadata_block(io.StringIO(numbering('AAA',['ACE','ALA','KCX','ALA','NH2'])))
    with pytest.raises(B.EvaluationFailure,match='ambiguous'):
        B.residue_map(block,{'A':'AAA'})


# DESIGN_F record 21: BIG class not run; invented identifiers and rows only.
def record21_statuses(ids, failures, pending):
    return {(i,s):dict(status='PENDING' if i in pending else 'FAILED',reason='E_NO_SEAL' if i in pending else 'E_OOM')
            for i in ids if i not in failures for s in B.SEEDS}


def test_record21_not_run_become_failure_rows(tmp_path):
    ids=['AAA1','BIG1','CCC1']
    tasks=B.planned_tasks(ids,{'AAA1':'E_PDB_FORMAT'},record21_statuses(ids,{'AAA1'},{'BIG1'}),{'BIG1'})
    result=B.write_rows(tasks,tmp_path/'rows')
    assert result['rows']==9
    assert result['statuses']=={'E_PDB_FORMAT':3,B.NOT_RUN_STATUS:3,'E_OOM':3}


def test_record21_pending_outside_list_still_stops(tmp_path):
    ids=['BIG1','CCC1']
    with pytest.raises(RuntimeError,match='E_PENDING'):
        B.planned_tasks(ids,{},record21_statuses(ids,set(),{'BIG1','CCC1'}),{'BIG1'})


def test_record21_listed_but_sealed_stops():
    ids=['BIG1','CCC1']
    with pytest.raises(RuntimeError,match='E_NOT_RUN_SEALED'):
        B.planned_tasks(ids,{},record21_statuses(ids,set(),set()),{'BIG1'})


@pytest.mark.parametrize('not_run',[{'ZZZ9'},{'AAA1'}])
def test_record21_list_outside_ids_or_prep_failure_stops(not_run):
    ids=['AAA1','BIG1']
    with pytest.raises(RuntimeError,match='E_NOT_RUN_LIST'):
        B.planned_tasks(ids,{'AAA1':'E_PDB_FORMAT'},record21_statuses(ids,{'AAA1'},set()),not_run)


def record21_bundle(tmp_path):
    bundle=tmp_path/'bundle'; bundle.mkdir()
    B.save_new(bundle/'tasks.json',[dict(pdb_id=i,seed=s,gpu_class=c) for i,c in (('CCC1','LOCAL'),('BIG1','BIG'),('BIG2','BIG')) for s in B.SEEDS])
    return bundle


def test_record21_list_must_equal_frozen_big_class(tmp_path):
    bundle=record21_bundle(tmp_path)
    good=tmp_path/'good.txt'; good.write_text('BIG1\nBIG2\n')
    assert B.load_not_run(bundle,good,B.sha(good))=={'BIG1','BIG2'}
    short=tmp_path/'short.txt'; short.write_text('BIG1\n')
    with pytest.raises(RuntimeError,match='E_NOT_RUN_LIST'):
        B.load_not_run(bundle,short,B.sha(short))
    with pytest.raises(RuntimeError,match='E_HASH'):
        B.load_not_run(bundle,good,'0'*64)


def record21_parent(tmp_path, excluded=('XXX1',)):
    from bench_f import f3_analysis as F
    cases=tmp_path/'cases.jsonl'
    cases.write_text(''.join(json.dumps({'pdb_id':i})+'\n' for i in ('CCC1','BIG1','XXX1')))
    exclude=tmp_path/'parent_exclude.txt'; exclude.write_text('\n'.join(excluded)+'\n')
    parent=F.freeze(cases,exclude,None,tmp_path/'parent')
    (parent/'analysis_A.json').write_bytes(b'{"opaque": 1}\n')
    return F,parent


def record21_rows(tmp_path, big_status=None):
    rows=tmp_path/'boltz.jsonl'; h2=tmp_path/'h2.jsonl'
    rows.write_text(''.join(json.dumps(dict(B.failure_row(i,s,(big_status or B.NOT_RUN_STATUS) if i=='BIG1' else 'E_OOM'),arm='boltz2'))+'\n'
                            for i in ('BIG1','CCC1') for s in B.SEEDS))
    h2.write_text(''.join(json.dumps(dict(B.failure_row(i,s,'E_OOM'),arm='h2'))+'\n' for i in ('BIG1','CCC1') for s in B.SEEDS))
    return rows,h2


def record21_prepare(F,parent,dest,rows,h2,required,**kw):
    return B.prepare_stage_b(dest,parent,rows,h2,B.sha(parent/'protocol_freeze.json'),
                             B.sha(parent/'analysis_A.json'),B.sha(Path(F.__file__)),required,**kw)


def test_record21_exclusion_files_and_primary_freeze_excludes_both_arms(tmp_path):
    F,parent=record21_parent(tmp_path)
    bundle=tmp_path/'bundle1'; bundle.mkdir()
    B.save_new(bundle/'tasks.json',[dict(pdb_id=i,seed=s,gpu_class=c) for i,c in (('CCC1','LOCAL'),('BIG1','BIG')) for s in B.SEEDS])
    receipt=B.write_exclusion(bundle,parent,tmp_path/'excl',B.sha(parent/'protocol_freeze.json'))
    assert (tmp_path/'excl/exclude_primary.txt').read_text().split()==['BIG1','XXX1']
    assert receipt['primary_cases']==1
    rows,h2=record21_rows(tmp_path)
    not_run=tmp_path/'excl/not_run_big.txt'; exclude=tmp_path/'excl/exclude_primary.txt'
    dest=tmp_path/'primary'
    result=record21_prepare(F,parent,dest,rows,h2,1,not_run=not_run,not_run_sha=B.sha(not_run),
                            exclude=exclude,exclude_sha=B.sha(exclude))
    assert result['rows']==6
    assert B.validate_rows(dest/'rows_B.jsonl',['CCC1'])['rows']==3
    assert B.validate_rows(dest/'rows_B.jsonl',['CCC1'],'h2')['rows']==3
    freeze=B.read(dest/'protocol_freeze.json')
    assert freeze['n_cases']==1 and freeze['record']==21 and freeze['mode']=='primary'
    assert not (dest/'analysis_B.json').exists()


def test_record21_sensitivity_keeps_not_run_failure_rows(tmp_path):
    F,parent=record21_parent(tmp_path)
    rows,h2=record21_rows(tmp_path)
    not_run=tmp_path/'nr.txt'; not_run.write_text('BIG1\n')
    dest=tmp_path/'sens'
    result=record21_prepare(F,parent,dest,rows,h2,2,not_run=not_run,not_run_sha=B.sha(not_run))
    assert result['rows']==12
    assert B.validate_rows(dest/'rows_B.jsonl',['BIG1','CCC1'])['statuses']=={B.NOT_RUN_STATUS:3,'E_OOM':3}
    assert B.read(dest/'protocol_freeze.json')['mode']=='sensitivity'


def test_record21_exclude_must_be_parent_plus_not_run(tmp_path):
    F,parent=record21_parent(tmp_path)
    rows,h2=record21_rows(tmp_path)
    not_run=tmp_path/'nr.txt'; not_run.write_text('BIG1\n')
    wrong=tmp_path/'wrong.txt'; wrong.write_text('BIG1\n')
    with pytest.raises(RuntimeError,match='E_EXCLUSION'):
        record21_prepare(F,parent,tmp_path/'p',rows,h2,1,not_run=not_run,not_run_sha=B.sha(not_run),
                         exclude=wrong,exclude_sha=B.sha(wrong))
    assert not (tmp_path/'p').exists()


def test_record21_not_run_rows_must_carry_not_run_status(tmp_path):
    F,parent=record21_parent(tmp_path)
    rows,h2=record21_rows(tmp_path,big_status='E_OOM')
    not_run=tmp_path/'nr.txt'; not_run.write_text('BIG1\n')
    with pytest.raises(RuntimeError,match='E_NOT_RUN_ROWS'):
        record21_prepare(F,parent,tmp_path/'s',rows,h2,2,not_run=not_run,not_run_sha=B.sha(not_run))
    assert not (tmp_path/'s').exists()


def test_parallel_write_rows_identical_bytes(tmp_path):
    ids=['AAA1','BIG1','CCC1','DDD1']
    statuses=record21_statuses(ids,{'AAA1'},{'BIG1'})
    serial=B.write_rows(B.planned_tasks(ids,{'AAA1':'E_PDB_FORMAT'},statuses,{'BIG1'}),tmp_path/'serial')
    parallel=B.write_rows(B.planned_tasks(ids,{'AAA1':'E_PDB_FORMAT'},statuses,{'BIG1'}),tmp_path/'parallel',workers=3)
    assert (tmp_path/'serial/rows_boltz2.jsonl').read_bytes()==(tmp_path/'parallel/rows_boltz2.jsonl').read_bytes()
    assert serial['statuses']==parallel['statuses']


def test_parallel_requires_frozen_evaluator(tmp_path):
    with pytest.raises(RuntimeError,match='E_PARALLEL_EVALUATOR'):
        B.write_rows([dict(pdb_id='AAA1',seed=B.SEEDS[0],failure='E_X')],tmp_path/'r',lambda *a:None,workers=2)
    assert not (tmp_path/'r').exists()
