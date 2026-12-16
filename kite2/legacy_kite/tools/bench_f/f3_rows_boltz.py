"""DESIGN_F record 17: coordinate-free mapping and sealed stage B evaluation.

CLI map reads numbering metadata only. CLI build is for future sealed returns;
it is not run as part of Addendum 12. No analysis entry point is provided.
DESIGN_F record 21: the frozen BIG class is not run; its tasks become
E_NOT_RUN_BIG failure rows, and the primary stage B freeze excludes those
cases from both arms (sensitivity freeze keeps them).
"""
import argparse
from collections import Counter
import csv
import gzip
import json
import logging
import math
from functools import lru_cache
from pathlib import Path
import shutil
import sys

import gemmi
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from bench_f.f3_rows import SEEDS, FIELDS, ROOT, sha, read, verify, save_new, mapped_rmsd

PARENT_FREEZE = 'dea02a6c80643679f31b8634edc89cffe58264ac5588b84077aa8e2df920d0df'
ANALYSIS_A = 'f4865daf5241ce2526010b75ff1e36b7d8850d57e0153994fdd9a5ec9712ec29'
ANALYSIS_TOOL = '196d28ef44535baa812611f72edacc9c60a9b6dc48cf793b5f30dfe60eede5d7'
NOT_RUN_STATUS = 'E_NOT_RUN_BIG'
META_CATEGORIES = ('entity_poly', 'struct_asym', 'pdbx_poly_seq_scheme')
STANDARD_AMINO_ACIDS = dict(zip(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
    'ARNDCQEGHILKMFPSTWYV'))


class EvaluationFailure(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def metadata_block(stream):
    """Stop once numbering categories are obtained, before atom-site values.

    Reject layouts putting required metadata after atom_site rather than reading
    coordinates. Hashing compressed source bytes does not parse coordinates.
    """
    sections, section = {}, []
    for line in stream:
        if line.startswith('_atom_site.'):
            raise EvaluationFailure('E_RESIDUE_MAP', 'numbering metadata not complete before atom_site')
        section.append(line)
        if line.startswith('#'):
            for category in META_CATEGORIES:
                if any(s.startswith('_'+category+'.') for s in section):
                    sections[category] = ''.join(section)
            section = []
            if len(sections) == len(META_CATEGORIES):
                return gemmi.cif.read_string('data_metadata\n'+''.join(sections.values())).sole_block()
    raise EvaluationFailure('E_RESIDUE_MAP', 'missing numbering category')


def category_rows(block, category):
    data = block.get_mmcif_category('_'+category+'.')
    return [dict(zip(data, values)) for values in zip(*data.values())] if data else []


def optional_identifier(value):
    return None if value in ('?', '.', '', None, False) else str(value)


def anchor_blocks(rows, sequence):
    """Exact literal anchor runs with variable-length nonstandard blocks.

    This is constrained block matching, not a sequence aligner: no substitutions
    or gaps are allowed inside standard anchor runs. Ambiguous boundaries fail
    rather than arbitrarily choosing a correspondence.
    """
    tokens = []
    for row in rows:
        standard = row['mon_id'] in STANDARD_AMINO_ACIDS
        if not tokens or tokens[-1]['standard'] != standard:
            tokens.append(dict(standard=standard,rows=[]))
        tokens[-1]['rows'].append(row)
    for token in tokens:
        if token['standard']:
            token['literal'] = ''.join(STANDARD_AMINO_ACIDS[r['mon_id']] for r in token['rows'])

    @lru_cache(None)
    def solutions(index, offset):
        if index==len(tokens):
            return ((),) if offset==len(sequence) else ()
        token=tokens[index]
        if token['standard']:
            literal=token['literal']
            if not sequence.startswith(literal,offset):
                return ()
            ends=[offset+len(literal)]
        elif index+1==len(tokens):
            ends=[len(sequence)]
        else:
            literal=tokens[index+1]['literal']
            ends=[]
            found=sequence.find(literal,offset)
            while found!=-1:
                ends.append(found)
                found=sequence.find(literal,found+1)
        output=[]
        for end in ends:
            for tail in solutions(index+1,end):
                output.append(((offset,end),)+tail)
                # Two distinct exact solutions prove ambiguous numbering.
                if len(output)==2:
                    return tuple(output)
        return tuple(output)

    matches=solutions(0,0)
    if len(matches)!=1:
        detail='ambiguous nonstandard block boundaries' if matches else 'standard anchor mismatch or order break'
        raise EvaluationFailure('E_RESIDUE_MAP',detail)
    return [(token,start,end) for token,(start,end) in zip(tokens,matches[0])]


def residue_entry(row, position, mapped):
    auth=optional_identifier(row.get('auth_seq_num'))
    pdb=optional_identifier(row.get('pdb_seq_num'))
    return dict(sequence_position=position,label_asym_id=row['asym_id'],
        auth_asym_id=optional_identifier(row.get('pdb_strand_id')),label_seq_id=int(row['seq_id']),
        auth_seq_id=auth,pdb_seq_num=pdb,pdb_ins_code=optional_identifier(row.get('pdb_ins_code')),
        mon_id=row['mon_id'],observed=auth is not None and pdb is not None,mapped=mapped)


def residue_map(block, chain_sequences, block_receipts=None):
    """Record 18: standard anchors, coordinate-free unmapped monomer blocks."""
    canonical = {r['entity_id']:''.join(r['pdbx_seq_one_letter_code_can'].split())
                 for r in category_rows(block, 'entity_poly')}
    entities = {r['id']:r['entity_id'] for r in category_rows(block, 'struct_asym')}
    table = category_rows(block, 'pdbx_poly_seq_scheme')
    output = {}
    for chain, sequence in chain_sequences.items():
        if canonical.get(entities.get(chain)) != sequence:
            raise EvaluationFailure('E_RESIDUE_MAP', 'canonical sequence differs from Boltz input')
        rows = [r for r in table if r['asym_id'] == chain]
        positions=[int(r['seq_id']) for r in rows]
        if positions!=list(range(1,len(rows)+1)):
            raise EvaluationFailure('E_RESIDUE_MAP','scheme residue positions duplicated or out of order')
        entries,blocks=[],[]
        for token,start,end in anchor_blocks(rows,sequence):
            if token['standard']:
                entries.extend(residue_entry(r,start+i+1,True) for i,r in enumerate(token['rows']))
            else:
                source_rows=token['rows']
                blocks.append(dict(mon_ids=[r['mon_id'] for r in source_rows],
                    scheme_positions=[int(r['seq_id']) for r in source_rows],
                    scheme_length=len(source_rows),yaml_positions=list(range(start+1,end+1)),
                    yaml_length=end-start,mapped=False,
                    source_residues=[residue_entry(r,int(r['seq_id']),False) for r in source_rows]))
                for i,position in enumerate(range(start+1,end+1)):
                    if len(source_rows)==end-start:
                        # Preserve numbering metadata when widths coincide, but
                        # this is still a block, never a CA correspondence.
                        entry=residue_entry(source_rows[i],position,False)
                    else:
                        entry=dict(sequence_position=position,label_asym_id=chain,auth_asym_id=None,
                            label_seq_id=None,auth_seq_id=None,pdb_seq_num=None,pdb_ins_code=None,
                            mon_id=None,observed=False,mapped=False)
                    entries.append(entry)
        if [r['sequence_position'] for r in entries]!=list(range(1,len(sequence)+1)):
            raise EvaluationFailure('E_RESIDUE_MAP','canonical position coverage differs')
        output[chain]=entries
        if block_receipts is not None:
            block_receipts[chain]=blocks
    return output


def yaml_inputs(path):
    """Parse only the JSON-quoted scalar YAML emitted by f2_arms.boltz_yaml."""
    chains, ident, sequence, smiles = {}, None, None, None
    kind = None
    for line in Path(path).read_text().splitlines():
        value = line.strip()
        if value in ('- protein:', '- ligand:'):
            if kind == 'protein':
                if not ident or not sequence or ident in chains:
                    raise RuntimeError('E_BOLTZ_YAML')
                chains[ident] = sequence
            kind, ident, sequence = value, None, None
            kind = 'protein' if 'protein' in value else 'ligand'
        elif value.startswith('id: '):
            ident = json.loads(value[4:])
        elif value.startswith('sequence: '):
            sequence = json.loads(value[10:])
        elif value.startswith('smiles: '):
            smiles = json.loads(value[8:])
    if kind == 'protein' and ident and sequence:
        chains[ident] = sequence
    if not chains or not smiles:
        raise RuntimeError('E_BOLTZ_YAML')
    # Record 20: input ligand id is short and distinct from protein ids.
    # Structure extraction remains based on the sole nonprotein residue.
    if kind != 'ligand' or not isinstance(ident,str) or not 1<=len(ident)<=4 or ident in chains:
        raise RuntimeError('E_LIGAND_ID')
    return chains, smiles


def create_mapping_receipt(bundle, destination, selected=None, stats=None):
    from bench_f import f1, f2_boltz_colab as B
    destination, bundle = Path(destination), Path(bundle)
    f1.require_cpu(destination)
    B.verify_bundle(bundle)
    sequences = read(bundle/'chain_sequences.json')
    if len(sequences) != 1396:
        raise RuntimeError('E_PREPARED_DENOMINATOR')
    selected = {r['pdb_id']:r for r in (selected or f1.selected_rows())}
    stats_path = ROOT/'artifacts/20261010T152726Z_bench_f1/boltz_stats_records.json'
    stats = {r['pdb_id']:r for r in (stats or read(stats_path))}
    records, counts = {}, Counter()
    folder = destination/'residue_maps'
    folder.mkdir(exist_ok=False)
    for ident, chains in sorted(sequences.items()):
        source = selected[ident]['files']['assembly1']
        path = ROOT/source['file']
        verify(path,source['sha256'])
        record = dict(pdb_id=ident,source=str(path),source_sha256=source['sha256'],
                      yaml_sha256=sha(bundle/'cases'/(ident+'.yaml')),chains={},blocks={})
        try:
            if set(chains) != set(stats[ident]['chains_B']) or chains != yaml_inputs(bundle/'cases'/(ident+'.yaml'))[0]:
                raise EvaluationFailure('E_RESIDUE_MAP','option-B chains or YAML sequences differ')
            with gzip.open(path,'rt',encoding='utf-8') as stream:
                block = metadata_block(stream)
            record['chains'] = residue_map(block,chains,record['blocks'])
            record['status'] = 'OK'
            record['metadata_sha256'] = __import__('hashlib').sha256(block.as_string().encode()).hexdigest()
        except (EvaluationFailure, ValueError, KeyError) as error:
            record.update(status='E_RESIDUE_MAP',reason=str(error))
        counts[record['status']] += 1
        save_new(folder/(ident+'.json'), record)
        records[ident] = dict(path=str(folder/(ident+'.json')),sha256=sha(folder/(ident+'.json')),status=record['status'])
    receipt = dict(kind='residue_mapping',cases=len(records),counts=dict(counts),records=records,
        failed_ids=sorted(i for i,r in records.items() if r['status']!='OK'),
        bundle_manifest_sha256=sha(bundle/'MANIFEST_SHA256.json'),chain_sequences_sha256=sha(bundle/'chain_sequences.json'),
        boltz_stats_sha256=sha(stats_path),builder_sha256=sha(Path(__file__)),
        categories=list(META_CATEGORIES),coordinates_parsed=False,aligner_used=False,
        observed_rule='auth_seq_num and pdb_seq_num both present in pdbx_poly_seq_scheme',
        mapping_rule='record 18 standard amino acid anchors; nonstandard blocks mapped=false; no aligner',
        chains=sum(len(read(r['path'])['chains']) for r in records.values()),
        residues=sum(len(rows) for r in records.values() for rows in read(r['path'])['chains'].values()))
    save_new(destination/'residue_mapping_receipt.json',receipt)
    return dict(cases=len(records),statuses=dict(counts),failed_ids=receipt['failed_ids'])


def pocket_positions(mapping, crystal_ca, ligand_xyz):
    pocket = []
    ligand_xyz = np.asarray(ligand_xyz,dtype=float)
    if not len(ligand_xyz):
        raise EvaluationFailure('E_POCKET_ALIGN','empty crystal ligand')
    for chain, rows in mapping.items():
        for r in rows:
            key = (chain,r['sequence_position'])
            if r.get('mapped',True) and r['observed'] and key in crystal_ca and np.any(np.sum((ligand_xyz-crystal_ca[key])**2,axis=1) <= 10.0**2):
                pocket.append(key)
    return pocket


def pocket_transform(crystal_ca, predicted_ca, keys):
    matched = [k for k in keys if k in predicted_ca and k in crystal_ca]
    x = np.asarray([predicted_ca[k] for k in matched],dtype=float).reshape(-1,3)
    y = np.asarray([crystal_ca[k] for k in matched],dtype=float).reshape(-1,3)
    if len(matched)<3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise EvaluationFailure('E_POCKET_ALIGN','insufficient or nonfinite matched pocket C-alpha')
    cx, cy = x.mean(axis=0), y.mean(axis=0)
    a,b = x-cx,y-cy
    # Record 17 specifies rank 3, including the consequence for exactly 3 C-alpha.
    # numpy's default numerical rank criterion; no custom tolerance or cutoff.
    if np.linalg.matrix_rank(a)!=3 or np.linalg.matrix_rank(b)!=3:
        raise EvaluationFailure('E_POCKET_ALIGN','centered pocket coordinate rank is not 3')
    u,_,vt = np.linalg.svd(a.T@b)
    correction = np.eye(3)
    correction[-1,-1] = np.linalg.det(u@vt)
    rotation = u@correction@vt
    return rotation, cy-cx@rotation


def transform_structure(structure, rotation, translation):
    transformed = structure.clone()
    for chain in transformed[0]:
        for residue in chain:
            for atom in residue:
                p = np.asarray(list(atom.pos))@rotation+translation
                atom.pos = gemmi.Position(*p)
    return transformed


def crystal_ca_positions(structure, mapping):
    from bench_f.f1 import select_altloc
    index = {}
    for chain in structure[0]:
        for res in chain:
            key = (res.subchain,chain.name,str(res.seqid.num),res.seqid.icode.strip())
            if key in index:
                raise EvaluationFailure('E_RESIDUE_MAP','duplicate crystal residue identity')
            # Same recorded F1 altloc policy; never select an arbitrary first CA.
            index[key] = select_altloc(res,(chain.name,str(res.seqid),res.name))[0]
    result = {}
    for chain, rows in mapping.items():
        for row in rows:
            if not row.get('mapped',True) or not row['observed']:
                continue
            res = index.get((row['label_asym_id'],row['auth_asym_id'],row['auth_seq_id'],row['pdb_ins_code'] or ''))
            if res is None:
                continue
            atom = res.find_atom('CA','*')
            if atom:
                result[(chain,row['sequence_position'])] = np.asarray(list(atom.pos))
    return result


def predicted_ca_positions(structure, sequences):
    result = {}
    for chain in structure[0]:
        if chain.name not in sequences:
            continue
        for res in chain:
            position = res.seqid.num
            if not 1<=position<=len(sequences[chain.name]):
                raise EvaluationFailure('E_RESIDUE_MAP','predicted residue outside canonical positions')
            letter = gemmi.find_tabulated_residue(res.name).one_letter_code.upper()
            if letter != sequences[chain.name][position-1]:
                raise EvaluationFailure('E_RESIDUE_MAP','predicted monomer differs from canonical position')
            atom = res.find_atom('CA','*')
            if atom:
                key = (chain.name,position)
                if key in result:
                    raise EvaluationFailure('E_RESIDUE_MAP','duplicate predicted residue')
                result[key] = np.asarray(list(atom.pos))
    return result


def ligand_from_structure(structure, protein_chains, smiles):
    """Rank-0 ligand graph perceived only to restore the frozen SMILES template."""
    residues = [(chain,res) for chain in structure[0] if chain.name not in protein_chains for res in chain
                if any(not a.element.is_hydrogen for a in res)]
    if len(residues)!=1:
        raise EvaluationFailure('E_MAPPING','rank-0 ligand residue identity is ambiguous')
    ligand = gemmi.Structure()
    model = gemmi.Model('1')
    chain = gemmi.Chain('L')
    residue = residues[0][1].clone()
    residue.seqid = gemmi.SeqId(1,' ')
    residue.name = 'LIG'
    chain.add_residue(residue)
    model.add_chain(chain)
    ligand.add_model(model)
    try:
        mol = Chem.MolFromPDBBlock(ligand.make_pdb_string(),sanitize=False,removeHs=False,proximityBonding=True)
        template = Chem.MolFromSmiles(smiles)
        if mol is None or template is None:
            raise ValueError('ligand graph load failed')
        mol.UpdatePropertyCache(strict=False)
        mol = AllChem.AssignBondOrdersFromTemplate(template,mol)
        # AssignBondOrdersFromTemplate copies template formal charges as well.
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol,replaceExistingTags=True)
        return mol
    except Exception as error:
        raise EvaluationFailure('E_MAPPING',type(error).__name__) from error


def pb_valid(mol, protein):
    sys.path.append(str(Path.home()/'kite_wsl/pb_lib'))
    import posebusters
    if posebusters.__version__ != '0.6.5':
        raise RuntimeError('E_PB_VERSION')
    pb = posebusters.PoseBusters(config='dock',max_workers=0)
    for module in pb.config['modules']:
        if module.get('function')=='energy_ratio':
            module.setdefault('parameters',{})['num_threads'] = 1
    table = pb.bust(mol_pred=mol,mol_cond=protein,mol_true=None,full_report=False)
    if len(table)!=1 or not len(table.columns):
        raise RuntimeError('E_PB_REPORT_SCHEMA')
    return bool(table.fillna(False).astype(bool).to_numpy().all())


def failure_row(ident, seed, status):
    return dict(pdb_id=ident,arm='boltz2',seed=seed,status=status,rmsd=None,pb_valid=False,score=None)


def evaluate_task(task, protein_path, pb_function=pb_valid):
    ident,seed = task['pdb_id'],task['seed']
    if task.get('failure'):
        return failure_row(ident,seed,task['failure'])
    if task['status']=='PENDING':
        raise RuntimeError('E_PENDING')
    if task['status']=='FAILED':
        return failure_row(ident,seed,task['reason'])
    if not Path(task['model']).is_file() or not Path(task['confidence']).is_file():
        return failure_row(ident,seed,'E_BOLTZ_NO_MODEL')
    try:
        mapping_record = read(task['mapping'])
        if mapping_record['status']!='OK':
            raise EvaluationFailure('E_RESIDUE_MAP','numbering receipt failed')
        mapping = mapping_record['chains']
        predicted = gemmi.read_structure(task['model'])
        crystal = gemmi.read_structure(task['crystal_structure'])
        with Path(task['reference']).open('rb') as handle:
            reference = next(Chem.ForwardSDMolSupplier(handle,removeHs=False))
        heavy_xyz = np.asarray([reference.GetConformer().GetAtomPosition(a.GetIdx()) for a in reference.GetAtoms() if a.GetAtomicNum()>1])
        crystal_ca = crystal_ca_positions(crystal,mapping)
        predicted_ca = predicted_ca_positions(predicted,task['sequences'])
        keys = pocket_positions(mapping,crystal_ca,heavy_xyz)
        rotation,translation = pocket_transform(crystal_ca,predicted_ca,keys)
        transformed = transform_structure(predicted,rotation,translation)
        mol = ligand_from_structure(transformed,task['sequences'],task['smiles'])
        try:
            rmsd = mapped_rmsd(mol,task['reference'])
        except Exception as error:
            raise EvaluationFailure('E_MAPPING',type(error).__name__) from error
        protein = transformed.clone()
        for n in reversed(range(len(protein[0]))):
            if protein[0][n].name not in task['sequences']:
                del protein[0][n]
        protein.make_mmcif_document().write_file(str(protein_path))
        valid = pb_function(mol,Path(protein_path))
        try:
            confidence = float(read(task['confidence'])['confidence_score'])
        except (ValueError,KeyError,TypeError):
            return failure_row(ident,seed,'E_BOLTZ_CONFIDENCE')
        if not math.isfinite(confidence):
            return failure_row(ident,seed,'E_BOLTZ_CONFIDENCE')
        return dict(pdb_id=ident,arm='boltz2',seed=seed,status='ok',rmsd=rmsd,pb_valid=valid,score=confidence)
    except EvaluationFailure as error:
        return failure_row(ident,seed,error.code)


def planned_tasks(ids, prep_failures, statuses, not_run=frozenset()):
    not_run = frozenset(not_run)
    if not not_run<=set(ids) or not_run&set(prep_failures):
        raise RuntimeError('E_NOT_RUN_LIST')
    expected = {(ident,s) for ident in ids if ident not in prep_failures for s in SEEDS}
    if set(statuses)!=expected:
        raise RuntimeError('E_BOLTZ_TASK_COVERAGE')
    if any(r['status']!='PENDING' for (ident,_),r in statuses.items() if ident in not_run):
        raise RuntimeError('E_NOT_RUN_SEALED')
    if any(r['status']=='PENDING' for (ident,_),r in statuses.items() if ident not in not_run):
        raise RuntimeError('E_PENDING')
    tasks = []
    for ident in sorted(ids):
        for seed in SEEDS:
            if ident in prep_failures:
                tasks.append(dict(pdb_id=ident,seed=seed,failure=prep_failures[ident]))
            elif ident in not_run:
                tasks.append(dict(pdb_id=ident,seed=seed,failure=NOT_RUN_STATUS))
            else:
                r = statuses[(ident,seed)]
                if r['status'] not in ('OK','FAILED') or (r['status']=='FAILED' and not r['reason'].startswith('E_')):
                    raise RuntimeError('E_BOLTZ_STATUS')
                tasks.append(dict(r,pdb_id=ident,seed=seed,failure=None))
    return tasks


def load_not_run(bundle, path, expected):
    """Record 21 list: hash-bound and equal to the frozen bundle BIG class."""
    verify(path,expected)
    listed = Path(path).read_text(encoding='utf-8').split()
    big = sorted({t['pdb_id'] for t in read(Path(bundle)/'tasks.json') if t['gpu_class']=='BIG'})
    if not big or listed!=big:
        raise RuntimeError('E_NOT_RUN_LIST')
    return frozenset(big)


def write_exclusion(bundle, parent, destination, expected_parent=PARENT_FREEZE):
    """Record 21: write the BIG list and the primary stage B exclude list (parent exclude plus BIG)."""
    from bench_f import f3_analysis as F
    parent = Path(parent)
    verify(parent/'protocol_freeze.json',expected_parent)
    freeze = read(parent/'protocol_freeze.json')
    ids,_,excl = F.load_cases(freeze['cases'],freeze['exclude'])
    big = sorted({t['pdb_id'] for t in read(Path(bundle)/'tasks.json') if t['gpu_class']=='BIG'})
    if not big or not set(big)<=set(ids):
        raise RuntimeError('E_NOT_RUN_LIST')
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    with (destination/'not_run_big.txt').open('x',encoding='utf-8') as handle:
        handle.write('\n'.join(big)+'\n')
    with (destination/'exclude_primary.txt').open('x',encoding='utf-8') as handle:
        handle.write('\n'.join(sorted(set(excl)|set(big)))+'\n')
    receipt = dict(record=21,not_run=len(big),not_run_sha256=sha(destination/'not_run_big.txt'),
                   exclude_primary_sha256=sha(destination/'exclude_primary.txt'),
                   parent_freeze_sha256=expected_parent,parent_exclude=freeze['exclude'],
                   parent_cases=len(ids),primary_cases=len(ids)-len(big),
                   bundle_tasks_sha256=sha(Path(bundle)/'tasks.json'))
    save_new(destination/'exclusion_receipt.json',receipt)
    return receipt


def verify_collection(bundle, collection, expected_receipt):
    """Authenticate every receipt, result and status before scientific parsing."""
    from bench_f import f2_boltz_colab as B
    bundle,collection = Path(bundle),Path(collection)
    B.verify_bundle(bundle)
    verify(collection/'collection_receipt.json',expected_receipt)
    receipt = read(collection/'collection_receipt.json')
    verify(collection/'boltz_status.tsv',receipt['status_tsv_sha256'])
    for name,digest in receipt['files'].items():
        verify(name,digest)
    with (collection/'boltz_status.tsv').open() as handle:
        rows = list(csv.DictReader(handle,delimiter='\t'))
    tasks = read(bundle/'tasks.json')
    with (bundle/'tasks.tsv').open() as handle:
        tsv_tasks = list(csv.DictReader(handle,delimiter='\t'))
    if len(tsv_tasks)!=len(tasks) or {(r['pdb_id'],int(r['seed']),r['gpu_class']) for r in tsv_tasks}!={(r['pdb_id'],r['seed'],r['gpu_class']) for r in tasks}:
        raise RuntimeError('E_PACKAGE_TASKS_TSV')
    if len(rows)!=len(tasks) or len(rows)!=receipt['tasks']:
        raise RuntimeError('E_COLLECTION_COUNT')
    statuses,roots, authenticated = {},set(),{}
    for row in rows:
        key = (row['pdb_id'],int(row['seed']))
        if key in statuses:
            raise RuntimeError('E_COLLECTION_DUPLICATE')
        statuses[key] = row
    if set(statuses)!={(r['pdb_id'],r['seed']) for r in tasks}:
        raise RuntimeError('E_COLLECTION_TASKS')
    for task in tasks:
        ident,seed = task['pdb_id'],task['seed']
        row = statuses[(ident,seed)]
        if row['gpu_class']!=task['gpu_class']:
            raise RuntimeError('E_COLLECTION_GPU_CLASS')
        if row['status']=='PENDING':
            continue
        candidates = [Path(p) for p in receipt['files'] if Path(p).parts[-3:]==('seals',ident,str(seed)+'.json')]
        if len(candidates)!=1:
            raise RuntimeError('E_COLLECTION_SEAL')
        path = candidates[0]
        out = path.parents[2]
        seal = B.verify_result(out,task)
        if row.get('process_crash','false').lower()!=('true' if seal.get('chunk_process_crash',False) else 'false'):
            raise RuntimeError('E_COLLECTION_PROCESS_CRASH')
        roots.add(str(out))
        if (row['status'],row['reason'],row['gpu_class'])!=(seal['status'],seal['reason'],seal['gpu_class']):
            raise RuntimeError('E_COLLECTION_STATUS')
        expected = dict(protocol=sha(bundle/'protocol.json'),manifest=sha(bundle/'MANIFEST_SHA256.json'),
                        yaml=sha(bundle/'cases'/(ident+'.yaml')))
        if any(seal['inputs'].get(k)!=v for k,v in expected.items()) or seal['inputs']['msa_manifest']!=receipt['msa_manifest_sha256']:
            raise RuntimeError('E_COLLECTION_INPUTS')
        for name,digest in seal['files'].items():
            file = out/'results'/ident/str(seed)/name
            if receipt['files'].get(str(file))!=digest:
                raise RuntimeError('E_COLLECTION_FILE_RECEIPT')
        row['seed'] = seed
        authenticated[(ident,seed)] = row
        if seal['status']=='OK':
            model,conf = B.result_names(ident)
            row.update(model=str(out/'results'/ident/str(seed)/model),confidence=str(out/'results'/ident/str(seed)/conf))
    if len(roots)>1:
        raise RuntimeError('E_COLLECTION_ROOTS')
    return statuses


def validate_rows(path, ids, arm='boltz2'):
    seen,counts = set(),Counter()
    expected = {(i,s) for i in ids for s in SEEDS}
    for line in Path(path).open():
        row = json.loads(line)
        if row['arm']!=arm:
            continue
        key = (row['pdb_id'],row['seed'])
        if set(row)!=FIELDS or key in seen or key not in expected:
            raise RuntimeError('E_ROW_SCHEMA')
        if row['status']!='ok' and not row['status'].startswith('E_'):
            raise RuntimeError('E_ROW_STATUS')
        seen.add(key)
        counts[row['status']]+=1
    if seen!=expected:
        raise RuntimeError('E_ROW_COVERAGE')
    return dict(rows=len(seen),statuses=dict(counts),sha256=sha(path))


def _evaluate_job(job):
    task,path = job
    return evaluate_task(task,path)


def write_rows(tasks, destination, evaluator=evaluate_task, workers=1):
    """PENDING anywhere stops before opening any output or evaluating any task.
    workers > 1 only distributes the frozen evaluate_task; rows keep task order."""
    if any(t.get('status')=='PENDING' for t in tasks):
        raise RuntimeError('E_PENDING')
    if workers>1 and evaluator is not evaluate_task:
        raise RuntimeError('E_PARALLEL_EVALUATOR')
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    rows = destination/'rows_boltz2.jsonl'
    scratch = destination/'superposed_protein'
    scratch.mkdir()
    jobs = [(task,scratch/(task['pdb_id']+'_'+str(task['seed'])+'.cif')) for task in tasks]
    with rows.open('x') as handle:
        if workers>1:
            import multiprocessing
            with multiprocessing.get_context('fork').Pool(workers) as pool:
                for row in pool.imap(_evaluate_job,jobs,chunksize=4):
                    handle.write(json.dumps(row,allow_nan=False)+'\n')
        else:
            for task,path in jobs:
                row = evaluator(task,path)
                handle.write(json.dumps(row,allow_nan=False)+'\n')
    return validate_rows(rows,sorted({t['pdb_id'] for t in tasks}))


def prepare_stage_b(destination, parent, boltz_rows, h2_rows, expected_parent=PARENT_FREEZE,
                    expected_analysis=ANALYSIS_A, expected_tool=ANALYSIS_TOOL, required_cases=1512,
                    not_run=None, not_run_sha=None, exclude=None, exclude_sha=None):
    from bench_f import f3_analysis as F
    destination,parent = Path(destination),Path(parent)
    verify(parent/'protocol_freeze.json',expected_parent)
    verify(parent/'analysis_A.json',expected_analysis)
    verify(Path(F.__file__),expected_tool)
    freeze = read(parent/'protocol_freeze.json')
    verify(freeze['cases'],freeze['cases_sha256'])
    ids,_,excl = F.load_cases(freeze['cases'],freeze['exclude'])
    skipped = frozenset()
    if not_run is not None:
        verify(not_run,not_run_sha)
        skipped = frozenset(Path(not_run).read_text(encoding='utf-8').split())
        if not skipped or not skipped<=set(ids):
            raise RuntimeError('E_NOT_RUN_LIST')
    exclude_path = freeze['exclude']
    if exclude is not None:
        if not skipped:
            raise RuntimeError('E_NOT_RUN_LIST')
        verify(exclude,exclude_sha)
        if set(Path(exclude).read_text(encoding='utf-8').split())!=set(excl)|skipped:
            raise RuntimeError('E_EXCLUSION')
        exclude_path = exclude
    keep,_,_ = F.load_cases(freeze['cases'],exclude_path)
    if len(keep)!=required_cases:
        raise RuntimeError('E_DENOMINATOR')
    validate_rows(boltz_rows,ids)
    validate_rows(h2_rows,ids,'h2')
    if skipped:
        with Path(boltz_rows).open() as source:
            for line in source:
                row = json.loads(line)
                if row['arm']=='boltz2' and (row['pdb_id'] in skipped)!=(row['status']==NOT_RUN_STATUS):
                    raise RuntimeError('E_NOT_RUN_ROWS')
    # A real freeze is created only after both input row files exist and validate.
    F.freeze(freeze['cases'],exclude_path,freeze['strata_sensitivity'],destination)
    copied = destination/'analysis_A.json'
    with copied.open('xb') as out, (parent/'analysis_A.json').open('rb') as source:
        shutil.copyfileobj(source,out)
    verify(copied,expected_analysis)
    path = destination/'protocol_freeze.json'
    data = read(path)
    data.update(parent_v3_freeze_sha256=expected_parent,analysis_A_sha256=expected_analysis,
                boltz_rows_sha256=sha(boltz_rows),h2_source_rows_sha256=sha(h2_rows),
                builder_sha256=sha(Path(__file__)),record=21 if skipped else 17,
                mode=('primary' if exclude is not None else 'sensitivity') if skipped else 'full',
                not_run_sha256=sha(not_run) if skipped else None,
                exclude_sha256=sha(exclude) if exclude is not None else None)
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    combined = destination/'rows_B.jsonl'
    keep_set = set(keep)
    with combined.open('x') as out:
        for file,arm in ((boltz_rows,'boltz2'),(h2_rows,'h2')):
            with Path(file).open() as source:
                for line in source:
                    row = json.loads(line)
                    if row['arm']==arm and row['pdb_id'] in keep_set:
                        out.write(line if line.endswith('\n') else line+'\n')
    return dict(rows=2*len(keep)*len(SEEDS),analysis_A_sha256=sha(copied),freeze_sha256=sha(path),
                rows_sha256=sha(combined),analysis_executed=False)


def build(bundle, collection, collection_hash, mapping_receipt, mapping_hash, parent, destination,
          not_run=None, not_run_sha=None, workers=1):
    """Future production entry point. Not invoked by Addendum 12."""
    from bench_f import f1, f3_analysis as F
    f1.require_cpu(Path(destination).parent)
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog('rdApp.*')
    bundle = Path(bundle)
    statuses = verify_collection(bundle,collection,collection_hash)
    skipped = load_not_run(bundle,not_run,not_run_sha) if not_run is not None else frozenset()
    verify(mapping_receipt,mapping_hash)
    mappings = read(mapping_receipt)
    if mappings['bundle_manifest_sha256']!=sha(bundle/'MANIFEST_SHA256.json'):
        raise RuntimeError('E_RESIDUE_MAP_BUNDLE')
    for entry in mappings['records'].values():
        verify(entry['path'],entry['sha256'])
    freeze = read(Path(parent)/'protocol_freeze.json')
    verify(Path(parent)/'protocol_freeze.json',PARENT_FREEZE)
    verify(freeze['cases'],freeze['cases_sha256'])
    ids,_,_ = F.load_cases(freeze['cases'],freeze['exclude'])
    case_path = Path.home()/'kite_wsl/work/20261010T190500Z_bench_f2_prep/truba_bundle/case_status.json'
    manifest_path = case_path.parent/'MANIFEST_SHA256.json'
    verify(manifest_path,'0ccb04d2c99a39a2adc4395637a209a216a6e740033e2bbeda6bfe927503d819')
    verify(case_path,read(manifest_path)['files']['case_status.json'])
    cases = {r['pdb_id']:r for r in read(case_path)}
    extract_path = ROOT/'artifacts/20261010T152726Z_bench_f1/extract_records.json'
    verify(extract_path,'165f5ecd440be0c6f0320396044dc3b8bfffa76ca17e3025d591251501811cd1')
    extracts = {r['pdb_id']:r for r in read(extract_path)}
    failures = {}
    for ident in ids:
        if ident not in cases:
            if extracts[ident]['status']!='E_PDB_FORMAT':
                raise RuntimeError('E_EXTRACT_FAILURE')
            failures[ident] = 'E_PDB_FORMAT'
        elif cases[ident]['status']!='OK':
            failures[ident] = cases[ident]['error_code']
    if len(ids)!=1512 or len(failures)!=116 or len(statuses)!=4188 or sum(i not in cases for i in ids)!=23:
        raise RuntimeError('E_DENOMINATOR')
    tasks = planned_tasks(ids,failures,statuses,skipped)
    sequences = read(bundle/'chain_sequences.json')
    for task in tasks:
        if task['failure'] or task['status']=='FAILED':
            continue
        ident = task['pdb_id']
        if ident not in mappings['records']:
            raise RuntimeError('E_RESIDUE_MAP_COVERAGE')
        entry = mappings['records'][ident]
        if entry['status']!='OK':
            task['failure'] = 'E_RESIDUE_MAP'
            continue
        record = read(entry['path'])
        verify(record['source'],record['source_sha256'])
        reference = Path.home()/'kite_wsl/work/20261010T152726Z_bench_f1/extract_attempt2'/ident/'crystal_ligand.sdf'
        verify(reference,extracts[ident]['outputs']['crystal_ligand.sdf'])
        task.update(mapping=entry['path'],crystal_structure=record['source'],reference=str(reference),
                    sequences=sequences[ident],smiles=yaml_inputs(bundle/'cases'/(ident+'.yaml'))[1])
    return write_rows(tasks,destination,workers=workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('map','build','stage-b','exclusion'))
    parser.add_argument('--bundle',type=Path)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--collection',type=Path)
    parser.add_argument('--collection-sha256')
    parser.add_argument('--mapping-receipt',type=Path)
    parser.add_argument('--mapping-sha256')
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--boltz-rows',type=Path)
    parser.add_argument('--h2-rows',type=Path)
    parser.add_argument('--not-run',type=Path)
    parser.add_argument('--not-run-sha256')
    parser.add_argument('--exclude',type=Path)
    parser.add_argument('--exclude-sha256')
    parser.add_argument('--required-cases',type=int,default=1512)
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args(argv)
    if args.command=='map':
        result = create_mapping_receipt(args.bundle,args.destination)
    elif args.command=='build':
        result = build(args.bundle,args.collection,args.collection_sha256,args.mapping_receipt,args.mapping_sha256,
                       args.parent,args.destination,args.not_run,args.not_run_sha256,args.workers)
    elif args.command=='exclusion':
        result = write_exclusion(args.bundle,args.parent,args.destination)
    else:
        from bench_f.f1 import require_cpu
        require_cpu(args.destination.parent)
        result = prepare_stage_b(args.destination,args.parent,args.boltz_rows,args.h2_rows,
                                 required_cases=args.required_cases,not_run=args.not_run,not_run_sha=args.not_run_sha256,
                                 exclude=args.exclude,exclude_sha=args.exclude_sha256)
    print(json.dumps(result))


if __name__=='__main__':
    main()
