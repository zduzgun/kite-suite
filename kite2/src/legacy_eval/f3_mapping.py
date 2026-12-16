"""DESIGN_F record 16: evalkit mapping with stereo-defining H removal."""
from pathlib import Path

import numpy as np
from rdkit import Chem

from legacy_eval.evalkit import atom_signature, stereo_gate


def strip_hydrogens(mol):
    params = Chem.RemoveHsParameters()
    params.removeDefiningBondStereo = True
    return Chem.RemoveHs(mol, params)


def mapping_targets_noh(query_mol, reference_sdf):
    """Preserve evalkit chemistry, stereo, symmetry and signature gates."""
    with Path(reference_sdf).open("rb") as f:
        native = next(Chem.ForwardSDMolSupplier(f, removeHs=False))
    query = strip_hydrogens(query_mol)
    native = strip_hydrogens(native)
    if Chem.MolToSmiles(query, isomericSmiles=True) != Chem.MolToSmiles(native, isomericSmiles=True):
        raise ValueError("Different chemistry")
    stereo_gate(query)
    stereo_gate(native)
    matches = native.GetSubstructMatches(query, uniquify=False, useChirality=True, maxMatches=4097)
    if not 0 < len(matches) < 4097:
        raise ValueError("Incomplete symmetry enumeration")
    matches = [m for m in matches if all(atom_signature(a) == atom_signature(native.GetAtomWithIdx(m[a.GetIdx()]))
                                         for a in query.GetAtoms())]
    if not matches:
        raise ValueError("Atom signatures differ")
    return np.array([native.GetConformer().GetPositions()[list(m)] for m in matches])
