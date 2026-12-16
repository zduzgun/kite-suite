"""Explicit known residue connectivity, avoiding proximity-created covalent bonds."""
import json
from rdkit import Chem
from meeko import Polymer,MoleculePreparation
from meeko.polymer import find_inter_mols_bonds


def add_explicit_templates(templates):
    from meeko.polymer import ResidueTemplate
    # Conventional ionic forms; exact element identities, no carbon/sulfur proxies.
    for name,element,charge in [('NA','Na',1),('K','K',1),('CD','Cd',2),('NI','Ni',2),('CO','Co',2)]:
        templates.residue_templates[name]=ResidueTemplate(f'[{element}+{charge}]',{},[name])
        templates.ambiguous[name]=[name]
    import copy
    names=[]
    for original in ('MET','NMET','CMET'):
        template=copy.deepcopy(templates.residue_templates[original])
        idx=template.atom_names.index('SD');template.mol.GetAtomWithIdx(idx).SetAtomicNum(34)
        template.atom_names[idx]='SE';Chem.SanitizeMol(template.mol)
        name=original.replace('MET','MSE');templates.residue_templates[name]=template;names.append(name)
    templates.ambiguous['MSE']=names


def build_named_polymer(pdb,templates,explicit_links):
    add_explicit_templates(templates)
    blocks={}
    for line in pdb.splitlines():
        if line.startswith(('ATOM  ','HETATM')):
            key=line[21].strip()+':'+line[22:27].strip()
            blocks.setdefault(key,[]).append(line)
    raw={};names={};audit=[]
    for key,lines in blocks.items():
        name=lines[0][17:20].strip();block='\n'.join(lines)+'\n'
        mol=Chem.MolFromPDBBlock(block,sanitize=False,removeHs=False,proximityBonding=False)
        if mol is None:raise ValueError('Cannot parse atom identities '+key)
        atom_names=[a.GetPDBResidueInfo().GetName().strip() for a in mol.GetAtoms()]
        names[key]=atom_names
        choices=templates.ambiguous.get(name,[name])
        found=None
        for choice in choices:
            template=templates.residue_templates.get(choice)
            if template is None:continue
            heavy={n for a,n in zip(template.mol.GetAtoms(),template.atom_names) if a.GetAtomicNum()!=1}
            if heavy==set(atom_names):found=template;break
        if found is not None:
            rw=Chem.RWMol(mol);lookup={n:i for i,n in enumerate(atom_names)}
            for a,n in zip(found.mol.GetAtoms(),found.atom_names):
                if n in lookup:
                    dst=rw.GetAtomWithIdx(lookup[n]);dst.SetFormalCharge(a.GetFormalCharge());dst.SetIsAromatic(a.GetIsAromatic())
            for bond in found.mol.GetBonds():
                a,b=[found.atom_names[i] for i in (bond.GetBeginAtomIdx(),bond.GetEndAtomIdx())]
                if a in lookup and b in lookup:rw.AddBond(lookup[a],lookup[b],bond.GetBondType())
            mol=rw.GetMol();mol.UpdatePropertyCache(strict=False)
            audit.append(dict(residue=key,source='Meeko named template connectivity',name=name))
        else:
            parsed=Polymer._pdb_to_residue_mols(block,None,None)[key]
            mol=parsed[0]
            audit.append(dict(residue=key,source='Meeko native parser; unknown component',name=name))
        raw[key]=(mol,name)
    inferred=find_inter_mols_bonds(raw);bonds={};removed=[]
    standard={'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'}
    for pair,edges in inferred.items():
        for i,j in edges:
            a,b=names[pair[0]][i],names[pair[1]][j]
            signature=frozenset(((pair[0],a),(pair[1],b)))
            known=signature in explicit_links
            ordinary=raw[pair[0]][1] in standard and raw[pair[1]][1] in standard
            peptide=ordinary and {a,b}=={'N','C'}
            ss=raw[pair[0]][1]==raw[pair[1]][1]=='CYS' and a==b=='SG'
            metal=any(raw[pair[k]][0].GetAtomWithIdx(idx).GetAtomicNum() in (11,12,19,20,25,26,27,28,29,30,48) for k,idx in enumerate((i,j)))
            if known or peptide or ss or (not ordinary and not metal):bonds.setdefault(pair,[]).append((i,j))
            else:removed.append(dict(residues=pair,atoms=[a,b],reason='metal coordination is not a covalent bond' if metal else 'proximity-only noncanonical contact; no deposited covalent annotation'))
    polymer=Polymer(raw,bonds,templates,MoleculePreparation())
    ignored=polymer.get_ignored_monomers()
    if ignored:raise ValueError('Unmatched residues retained as failure: '+str(ignored))
    metal_types=[]
    for monomer in polymer.monomers.values():
        if monomer.molsetup is None:continue
        for atom in monomer.molsetup.atoms:
            if atom.is_ignore or atom.atom_type is not None:continue
            element=Chem.GetPeriodicTable().GetElementSymbol(atom.atomic_num)
            if element in ('Na','K','Cd','Co','Ni','Cu','Se'):
                atom.atom_type=element
                metal_types.append(dict(element=element,reason='exact element type supported by QVina non_ad_metal_names; no element substitution'))
    return polymer,dict(connectivity=audit,noncovalent_contacts=removed,explicit_metal_types=metal_types)
