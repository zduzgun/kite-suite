"""Reject distinct unspecified stereoisomers, not symmetry-redundant centers."""
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from lipdock_studio.comparison import atom_signature

def stereo_gate(mol):
    pending=[s for s in Chem.FindPotentialStereo(mol) if s.specified!=Chem.StereoSpecified.Specified]
    if not pending:return 'fully_specified'
    if len(pending)>8:raise ValueError('Unspecified stereo exceeds enumeration gate')
    variants=list(EnumerateStereoisomers(mol,options=StereoEnumerationOptions(onlyUnassigned=True,unique=True,maxIsomers=257,tryEmbedding=False)))
    original=Chem.MolToSmiles(mol,isomericSmiles=True)
    if len(variants)!=1 or Chem.MolToSmiles(variants[0],isomericSmiles=True)!=original:
        raise ValueError('Distinct unspecified stereoisomers; RMSD unavailable')
    return 'potential center is symmetry-redundant; exhaustive graph enumeration yields one unchanged stereoisomer'

def mapping_targets(ligand,reference):
    with Path(reference).open('rb') as f:native=next(Chem.ForwardSDMolSupplier(f,removeHs=False))
    query=Chem.RemoveHs(ligand.mol);native=Chem.RemoveHs(native)
    if Chem.MolToSmiles(query,isomericSmiles=True)!=Chem.MolToSmiles(native,isomericSmiles=True):raise ValueError('Different chemistry')
    stereo_gate(query);stereo_gate(native)
    matches=native.GetSubstructMatches(query,uniquify=False,useChirality=True,maxMatches=4097)
    if not 0<len(matches)<4097:raise ValueError('Incomplete symmetry enumeration')
    matches=[m for m in matches if all(atom_signature(a)==atom_signature(native.GetAtomWithIdx(m[a.GetIdx()])) for a in query.GetAtoms())]
    if not matches:raise ValueError('Atom signatures differ')
    return np.array([native.GetConformer().GetPositions()[list(m)] for m in matches])
