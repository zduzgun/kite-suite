"""Narrow offline protein profiles; no residue deletion or coordinate repair."""
from pathlib import Path
import hashlib
import json

CSO_PROFILE = 'standard-cso-v1'
CSO_ELEMENTS = {'N':'N','CA':'C','CB':'C','SG':'S','C':'C','O':'O','OD':'O'}


def preserve_input_atom_names(polymer, records):
    """Follow Meeko's explicit template -> raw map, never nearest-atom matching."""
    from rdkit import Chem
    original={(a['output_chain'],a['output_residue'],a['atom']):a for a in records}
    seen=set(); mapping=[]
    for resid,monomer in polymer.monomers.items():
        if monomer.input_resname=='CSO':
            check=Chem.Mol(monomer.rdkit_mol)
            Chem.AssignStereochemistryFrom3D(check,replaceExistingTags=True)
            Chem.AssignStereochemistry(check,cleanIt=True,force=True)
            ca=check.GetAtomWithIdx(monomer.atom_names.index('CA'))
            if not ca.HasProp('_CIPCode') or ca.GetProp('_CIPCode')!='R':
                raise ValueError('CSO gözlenen CA stereokimyası yerel CCD R tanımıyla uyuşmuyor.')
        for atom in monomer.molsetup.atoms:
            if atom.is_ignore or atom.atomic_num<=1:continue
            template_idx=monomer.molsetup_mapidx.get(atom.index)
            raw_idx=monomer.mapidx_to_raw.get(template_idx)
            if raw_idx is None:raise ValueError('Reseptör ağır atomu için kaynak eşlemesi yok.')
            raw=monomer.raw_rdkit_mol.GetAtomWithIdx(raw_idx)
            info=raw.GetPDBResidueInfo()
            if info is None:raise ValueError('Kaynak atom kimliği yok.')
            name=info.GetName().strip();chain,resnum=resid.split(':')
            key=(chain,resnum,name)
            if key in seen or key not in original:raise ValueError('Reseptör kaynak eşlemesi eksik/tekrarlı.')
            source=original[key]
            if source['residue_name']!=monomer.input_resname or raw.GetSymbol()!=source['elem'] or atom.atomic_num!=raw.GetAtomicNum():
                raise ValueError('Reseptör kaynak eşlemesinde kimlik/element uyuşmazlığı.')
            if max(abs(float(atom.coord[i])-source['xyz'][i]) for i in range(3))>0.000501:
                raise ValueError('Reseptör ağır atom koordinatları değişti.')
            seen.add(key)
            mapping.append(dict(residue=resid,template_index=template_idx,raw_index=raw_idx,
                                template_name=atom.pdbinfo.name,source_name=name))
            # Naming metadata only. Coordinates, type and charge stay on the same atom.
            atom.pdbinfo=atom.pdbinfo._replace(name=name)
    if seen!=set(original):raise ValueError('Hazırlık ağır atom kaynak eşlemesi tam değil.')
    return mapping


def load_cso_templates():
    directory=Path(__file__).parent/'resources/protein'
    metadata=json.loads((directory/'CSO.provenance.json').read_text(encoding='utf-8'))
    for name,sha in metadata['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('CSO yerel şablon bütünlüğü hatası.')
    return json.loads((directory/'CSO.json').read_text(encoding='utf-8')),metadata
