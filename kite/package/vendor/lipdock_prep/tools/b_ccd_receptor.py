"""Experimental rigid receptor: named CCD/template graph, fixed heavy coordinates.

Partial charges are zero explicitly: the selected LPI and Vina scores do not
use them. This profile is NOT an AutoDock4/electrostatics preparation.
"""
from pathlib import Path
import json
import urllib.request
import gemmi
import numpy as np
from rdkit import Chem
from meeko import ResidueChemTemplates, MoleculePreparation
from meeko.molsetup import RDKitMoleculeSetup
from meeko.atomtyper import AtomTyper
from b_named_receptor import add_explicit_templates

METALS={11,12,19,20,25,26,27,28,29,30,48}
def ccd_graph(name,cache):
    path=cache/(name+'.cif')
    if not path.exists():
        path.write_bytes(urllib.request.urlopen('https://files.rcsb.org/ligands/download/'+name+'.cif',timeout=30).read())
    block=gemmi.cif.read_file(str(path)).sole_block()
    atoms={};bonds=[]
    for row in block.find('_chem_comp_atom.',['atom_id','type_symbol','charge']):
        symbol=row[1].title()
        if symbol=='H':continue
        atoms[gemmi.cif.as_string(row[0])]=(symbol,int(row[2]) if row[2] not in ('?','.') else 0)
    for row in block.find('_chem_comp_bond.',['atom_id_1','atom_id_2','value_order']):
        a,b=gemmi.cif.as_string(row[0]),gemmi.cif.as_string(row[1])
        if a in atoms and b in atoms:bonds.append((a,b,{'SING':1,'DOUB':2,'TRIP':3,'AROM':1.5}[row[2]]))
    return atoms,bonds

def prepare(pdb,links,cache):
    cache.mkdir(parents=True,exist_ok=True)
    templates=ResidueChemTemplates.create_from_defaults();add_explicit_templates(templates)
    blocks={}
    for line in pdb.splitlines():
        if line.startswith(('ATOM  ','HETATM')) and line[76:78].strip() not in ('H','D'):
            key=(line[21],line[22:27].strip());blocks.setdefault(key,[]).append(line)
    rw=Chem.RWMol();lookup={};lines_by_idx=[];audit=[];metal_n=[]
    for key,lines in blocks.items():
        name=lines[0][17:20].strip();names=[l[12:16].strip() for l in lines];found=None
        for choice in templates.ambiguous.get(name,[name]):
            t=templates.residue_templates.get(choice)
            if t and {n for a,n in zip(t.mol.GetAtoms(),t.atom_names) if a.GetAtomicNum()!=1}==set(names):found=t;break
        if found:
            aa={n:(a.GetSymbol(),a.GetFormalCharge()) for a,n in zip(found.mol.GetAtoms(),found.atom_names) if a.GetAtomicNum()!=1}
            bb=[(found.atom_names[b.GetBeginAtomIdx()],found.atom_names[b.GetEndAtomIdx()],b.GetBondTypeAsDouble()) for b in found.mol.GetBonds() if found.mol.GetAtomWithIdx(b.GetBeginAtomIdx()).GetAtomicNum()!=1 and found.mol.GetAtomWithIdx(b.GetEndAtomIdx()).GetAtomicNum()!=1]
            source='Meeko named template'
        else:aa,bb=ccd_graph(name,cache);source='RCSB CCD named graph'
        for line,n in zip(lines,names):
            symbol,charge=aa[n]
            assert symbol.lower()==line[76:78].strip().lower(),(key,n,symbol)
            atom=Chem.Atom(symbol);atom.SetFormalCharge(charge)
            if found:
                template_atom=found.mol.GetAtomWithIdx(found.atom_names.index(n))
                if template_atom.GetIsAromatic() and symbol=='N':
                    atom.SetNumExplicitHs(sum(a.GetAtomicNum()==1 for a in template_atom.GetNeighbors()))
            if atom.GetAtomicNum() in METALS:atom.SetNoImplicit(True)
            atom.SetIntProp('source_idx',len(lines_by_idx));i=rw.AddAtom(atom);lookup[(*key,n)]=i;lines_by_idx.append(line)
        for a,b,order in bb:
            if a not in names or b not in names:continue
            i,j=lookup[(*key,a)],lookup[(*key,b)]
            if rw.GetAtomWithIdx(i).GetAtomicNum() in METALS or rw.GetAtomWithIdx(j).GetAtomicNum() in METALS:
                # Coordination topology retained as dative, not valence-raising covalent bonds.
                if rw.GetAtomWithIdx(i).GetAtomicNum() in METALS:i,j=j,i
                rw.AddBond(i,j,Chem.BondType.DATIVE)
                if rw.GetAtomWithIdx(i).GetAtomicNum()==7:metal_n.append(i);rw.GetAtomWithIdx(i).SetNoImplicit(True)
            else:rw.AddBond(i,j,{1:Chem.BondType.SINGLE,2:Chem.BondType.DOUBLE,3:Chem.BondType.TRIPLE,1.5:Chem.BondType.AROMATIC}[order])
        audit.append(dict(residue=key,name=name,source=source,ccd_unobserved_atoms=sorted(set(aa)-set(names))))
    conf=Chem.Conformer(len(lines_by_idx));conf.Set3D(True)
    for i,line in enumerate(lines_by_idx):conf.SetAtomPosition(i,[float(line[s:s+8]) for s in (30,38,46)])
    rw.AddConformer(conf)
    added=[]
    for pair in links:
        a,b=map(tuple,pair)
        if a not in lookup or b not in lookup:raise ValueError('Missing explicit link endpoint '+str(pair))
        i,j=lookup[a],lookup[b]
        if rw.GetBondBetweenAtoms(i,j) is None:rw.AddBond(i,j,Chem.BondType.SINGLE);added.append([a,b])
    previous={}
    for key,lines in blocks.items():
        if (*key,'N') in lookup and (*key,'C') in lookup:
            if key[0] in previous:
                a=previous[key[0]];b=lookup[(*key,'N')]
                distance=np.linalg.norm(np.array(conf.GetAtomPosition(a))-conf.GetAtomPosition(b))
                if 1<=distance<=1.9 and rw.GetBondBetweenAtoms(a,b) is None:rw.AddBond(a,b,Chem.BondType.SINGLE)
            previous[key[0]]=lookup[(*key,'C')]
    mol=rw.GetMol()
    Chem.SanitizeMol(mol)
    mol=Chem.AddHs(mol,addCoords=True)
    assert np.array_equal(mol.GetConformer().GetPositions()[:len(lines_by_idx)],conf.GetPositions())
    prep=MoleculePreparation(charge_model='zero');records=[];types={};hcount=0
    for frag in Chem.GetMolFrags(mol,asMols=True,sanitizeFrags=True):
        setup=RDKitMoleculeSetup.from_mol(frag,charge_model='zero',compute_charges=True)
        AtomTyper.type_everything(setup,prep.atom_params,'zero')
        for atom in frag.GetAtoms():
            i=atom.GetIdx();atype=setup.atoms[i].atom_type
            if atom.GetAtomicNum() in METALS or atom.GetAtomicNum()==34:atype=atom.GetSymbol()
            if atom.HasProp('source_idx') and atom.GetIntProp('source_idx') in metal_n:atype='N'
            if atype is None:raise ValueError('Unassigned atom type '+atom.GetSymbol())
            if atom.GetAtomicNum()==1:
                if atype not in ('HD','HS'):continue
                neighbor=atom.GetNeighbors()[0];distance=np.linalg.norm(np.array(frag.GetConformer().GetAtomPosition(i))-frag.GetConformer().GetAtomPosition(neighbor.GetIdx()))
                if not .5<distance<1.5:raise ValueError('Invalid generated polar H distance')
                source=lines_by_idx[neighbor.GetIntProp('source_idx')];hcount+=1
                line=source[:12]+f'{"H"+str(hcount%1000):>4}'+source[16:]
            else:line=lines_by_idx[atom.GetIntProp('source_idx')];types[atom.GetIntProp('source_idx')]=atype
            xyz=frag.GetConformer().GetAtomPosition(i)
            records.append(line[:6]+f'{len(records)+1:5d}'+line[11:30]+f'{xyz.x:8.3f}{xyz.y:8.3f}{xyz.z:8.3f}'+f'{1.:6.2f}{0.:6.2f}    {0.:6.3f} {atype:>2}')
    assert len(types)==len(lines_by_idx)
    return '\n'.join(records)+'\n',dict(profile='ccd-rigid-zero-charge-v1',charge_model='explicit zero; only charge-independent LPI/Vina scoring allowed',residues=audit,explicit_links=added,heavy_atoms=len(types),polar_hydrogens=hcount,metal_coordination='CCD metal bonds represented as dative; bound N nonacceptor',limits=['not AD4 compatible','no oxidation-state or protonation validation','missing residues are not reconstructed','heavy coordinates unchanged'])
