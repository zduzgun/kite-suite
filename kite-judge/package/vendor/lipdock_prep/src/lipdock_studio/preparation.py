"""Conservative, offline preparation; observed reference and query are separate."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
import uuid

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from lipdock.chemistry import Ligand, Receptor
from .raw_structure import selection, digest, STANDARD
from .protein_profiles import CSO_PROFILE, load_cso_templates, preserve_input_atom_names

RESOURCES = Path(__file__).parent / 'resources'


def ccd_graph(component, template_path=None):
    """Read only graph/name/stereo fields, never CCD ideal/model coordinates."""
    if not re.fullmatch(r'[A-Za-z0-9]{1,8}',component):raise ValueError('Geçersiz CCD bileşen kimliği.')
    path = Path(template_path) if template_path else RESOURCES / 'ccd' / f'{component}.cif'
    if not path.is_file():
        raise ValueError(f'{component}: yerel CCD kimya tanımı yok. CCD CIF dosyasını seçin; ağdan otomatik alınmaz.')
    data = path.read_bytes(); doc = gemmi.cif.read_string(data.decode('utf-8-sig'))
    blocks = [b for b in doc if b.find_value('_chem_comp.id') == component]
    if len(blocks) != 1:
        raise ValueError('CCD bileşen kimliği hedefle eşleşmiyor.')
    block = blocks[0]
    table = block.find('_chem_comp_atom.', ['atom_id', 'type_symbol', 'charge', 'pdbx_stereo_config'])
    rw = Chem.RWMol(); names = {}; stereos = {}
    for row in table:
        name, element, charge, stereo = map(str, row)
        if element in ('H', 'D'): continue
        if name in names: raise ValueError('CCD atom adı tekrarı.')
        a = Chem.Atom(element); a.SetFormalCharge(int(charge)); a.SetProp('ccd_atom_name', name)
        idx = rw.AddAtom(a); names[name] = idx
        if stereo in ('R', 'S'): stereos[idx] = stereo
        elif stereo not in ('N', '.', '?'): raise ValueError('CCD stereo tanımı desteklenmiyor.')
    if not names: raise ValueError('CCD ağır atom grafı boş.')
    order = {'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE, 'TRIP': Chem.BondType.TRIPLE, 'AROM': Chem.BondType.AROMATIC}
    for row in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_stereo_config']):
        a, b, kind, stereo = map(str, row)
        if a not in names or b not in names: continue
        if stereo not in ('N', '.', '?'):
            raise ValueError('CCD çift bağ stereokimyası bu hazırlık profilinde inceleme gerektiriyor.')
        if kind not in order: raise ValueError('CCD bağ türü desteklenmiyor.')
        rw.AddBond(names[a], names[b], order[kind])
    mol = rw.GetMol(); Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) != 1: raise ValueError('CCD tek bağlı küçük molekül olmalı.')
    for idx in stereos: mol.GetAtomWithIdx(idx).SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for idx, expected in stereos.items():
        a = mol.GetAtomWithIdx(idx)
        if not a.HasProp('_CIPCode'): raise ValueError('CCD stereomerkez atanamadı.')
        if a.GetProp('_CIPCode') != expected: a.InvertChirality()
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if any(mol.GetAtomWithIdx(i).GetProp('_CIPCode') != code for i, code in stereos.items()):
        raise ValueError('CCD R/S ataması doğrulanamadı.')
    return mol, names, dict(path=str(path.resolve()), sha256=digest(data), component=component,
                           modified=block.find_value('_chem_comp.pdbx_modified_date'), source='local CCD')


def observed_reference(graph, name_map, atoms):
    observed = {a['name']: a for a in atoms}
    if len(observed) != len(atoms) or set(observed) != set(name_map):
        missing = sorted(set(name_map)-set(observed)); extra = sorted(set(observed)-set(name_map))
        raise ValueError(f'Referans eksik/uyumsuz: eksik {missing}, ek {extra}. Tam RMSD N/A; atom tamamlanmaz.')
    mol = Chem.Mol(graph); mol.RemoveAllConformers(); conformer = Chem.Conformer(mol.GetNumAtoms()); conformer.Set3D(True)
    for name, idx in name_map.items():
        if mol.GetAtomWithIdx(idx).GetSymbol() != observed[name]['elem']:
            raise ValueError('CCD atom adı ile gözlenen element uyuşmuyor.')
        conformer.SetAtomPosition(idx, observed[name]['xyz'])
    mol.AddConformer(conformer)
    # Check observed stereochemistry without changing the graph used for query generation.
    check = Chem.Mol(mol); Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    Chem.AssignStereochemistry(check, cleanIt=True, force=True)
    for a in graph.GetAtoms():
        if a.HasProp('_CIPCode'):
            other = check.GetAtomWithIdx(a.GetIdx())
            if not other.HasProp('_CIPCode') or other.GetProp('_CIPCode') != a.GetProp('_CIPCode'):
                raise ValueError('Gözlenen ligand stereokimyası CCD ile uyuşmuyor; inceleme gerekiyor.')
    return mol


def independent_query(graph, seed):
    """The API accepts a graph only. No reference conformer survives this boundary."""
    mol = Chem.Mol(graph); mol.RemoveAllConformers()
    # Canonical graph reconstruction also discards metadata and all coordinate-derived properties.
    mol = Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=True)))
    params = AllChem.ETKDGv3(); params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0: raise ValueError('Bağımsız 3B sorgu üretilemedi.')
    if not AllChem.MMFFHasAllMoleculeParams(mol): raise ValueError('Sorgu için tam MMFF parametresi yok.')
    if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0: raise ValueError('Sorgu MMFF iyileştirmesi yakınsamadı.')
    Ligand(mol)
    return mol


def write_sdf(path, mol):
    with Path(path).open('w', encoding='utf-8', newline='\n') as stream:
        writer = Chem.SDWriter(stream); writer.SetForceV3000(True); writer.write(mol); writer.close()


def prepare_receptor(protein_pdb, destination, atom_records, profile='standard-v1'):
    from meeko import Polymer, ResidueChemTemplates, MoleculePreparation, PDBQTWriterLegacy
    import meeko
    # Only built-in standard templates are allowed. Unknown residues cannot trigger CCD downloads.
    if profile not in ('standard-v1',CSO_PROFILE):raise ValueError('Bilinmeyen reseptör profili.')
    allowed=STANDARD|({'CSO'} if profile==CSO_PROFILE else set())
    if any(a['residue_name'] not in allowed for a in atom_records):
        raise ValueError('Standart olmayan protein kalıntısı.')
    templates=ResidueChemTemplates.create_from_defaults();custom=None
    if any(a['residue_name']=='CSO' for a in atom_records):
        template,custom=load_cso_templates();templates.add_dict(template)
    polymer = Polymer.from_pdb_string(protein_pdb, templates,
                                     MoleculePreparation(), allow_bad_res=False)
    atom_mapping=preserve_input_atom_names(polymer,atom_records) if profile==CSO_PROFILE else []
    rigid, flexible = PDBQTWriterLegacy.write_from_polymer(polymer)
    if flexible: raise ValueError('Esnek reseptör bu profilde desteklenmiyor.')
    original = {(a['output_chain'], a['output_residue'], a['atom']): a for a in atom_records}
    observed = {}; hydrogen_count = 0
    for line in rigid.splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')): continue
        if line[77:].strip() in ('H', 'HD', 'HS'): hydrogen_count += 1; continue
        key = (line[21:22].strip(), line[22:27].strip(), line[12:16].strip())
        if key in observed: raise ValueError('Hazırlanmış reseptörde tekrarlanan atom kimliği.')
        observed[key] = [float(line[i:i+8]) for i in (30, 38, 46)]
    if set(original) != set(observed): raise ValueError('Hazırlık ağır atomları değiştirdi/eksiltti; kabul edilmedi.')
    max_delta = max(abs(observed[k][i]-a['xyz'][i]) for k,a in original.items() for i in range(3))
    if max_delta > 0.000501: raise ValueError('Reseptör ağır atom koordinatları değişti.')
    Path(destination).write_text(rigid, encoding='utf-8')
    receptor = Receptor.from_pdbqt(destination)
    return dict(provider='Meeko', version=meeko.__version__, heavy_atoms=len(observed),
                polar_hydrogens=hydrogen_count, max_coordinate_rounding_A=max_delta,
                profile=profile, custom_template=custom, source_atom_mapping=atom_mapping,
                assumptions='Meeko defaults; CSO neutral S-OH when present; Gasteiger; no pH prediction; no heavy atom repair',
                residue_templates={k:v.residue_template_key for k,v in polymer.monomers.items()},
                engine_warnings=receptor.metadata['warnings'])


def prepare(request, output):
    """Write a new directory only; failed output remains for diagnosis."""
    out = Path(output); out.mkdir(parents=False, exist_ok=False)
    (out/'request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        selected = selection(request['source'], **request['selection'])
        if selected['blockers']: raise ValueError('\n'.join(selected['blockers']))
        raw = Path(request['source']).read_bytes()
        if digest(raw) != selected['source_sha256']: raise ValueError('Ham kaynak okuma sırasında değişti.')
        (out/('source'+Path(request['source']).suffix.lower())).write_bytes(raw)
        (out/'protein.pdb').write_text(selected['protein_pdb'], encoding='utf-8')
        reference_path = ''; reference_info = None
        if selected['target_atoms']:
            graph, mapping, template = ccd_graph(selected['target_name'], request.get('template_path'))
            reference = observed_reference(graph, mapping, selected['target_atoms'])
            reference_path = str((out/'reference.sdf').resolve()); write_sdf(reference_path, reference)
            reference_info = dict(template=template, atom_mapping=mapping, observed_atoms=selected['target_atoms'],
                                  sha256=digest(Path(reference_path).read_bytes()))
            (out/'ccd.cif').write_bytes(Path(template['path']).read_bytes())
        if request.get('query_mode', 'redock') == 'redock':
            if not selected['target_atoms']: raise ValueError('Redocking için yapı içi ligand seçin veya harici sorgu kullanın.')
            query = independent_query(graph, request.get('seed', 20260926))
            write_sdf(out/'query.sdf', query)
            query_protocol = dict(method='graph-only ETKDGv3 + MMFF', seed=request.get('seed',20260926),
                                  native_conformers_removed=True, protonation='CCD graph; no pH adjustment')
        else:
            from .molecules import load_molecule, to_rdkit
            from .models import MoleculeRole, CoordinateFrame
            query_path = Path(request.get('query_path',''))
            query = to_rdkit(load_molecule(query_path, role=MoleculeRole.QUERY, frame=CoordinateFrame('external-query')))
            Ligand(query); write_sdf(out/'query.sdf', query)
            query_protocol = dict(method='external prepared query', source=str(query_path.resolve()), sha256=digest(query_path.read_bytes()))
        receptor_info = prepare_receptor(selected['protein_pdb'], out/'receptor.pdbqt', selected['protein_atoms'],selected['protocol']['receptor_profile'])
        if receptor_info['custom_template']:
            for name in receptor_info['custom_template']['files']:
                (out/name).write_bytes((RESOURCES/'protein'/name).read_bytes())
        manifest = dict(status='ready', schema=1, source_sha256=selected['source_sha256'], selection=selected['protocol'],
                        removed=selected['removed'], component_decisions=selected['component_decisions'],supported_connections=selected['supported_connections'],chain_mapping=selected['chain_mapping'], protein_atoms=selected['protein_atoms'],
                        reference=reference_info, query=query_protocol, receptor=receptor_info,
                        files={p.name:digest(p.read_bytes()) for p in out.iterdir() if p.is_file()})
        (out/'preparation.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        return dict(directory=str(out.resolve()), receptor_path=str((out/'receptor.pdbqt').resolve()),
                    query_path=str((out/'query.sdf').resolve()), reference_path=reference_path,
                    reference_evidence='same-source-heavy-atom-check:'+digest((out/'preparation.json').read_bytes()) if reference_path else '',
                    preparation_sha256=digest((out/'preparation.json').read_bytes()), manifest=manifest)
    except Exception as exc:
        (out/'FAILED.txt').write_text(str(exc), encoding='utf-8'); raise
