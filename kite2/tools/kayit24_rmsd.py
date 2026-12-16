"""KITE DESIGN_F kayıt 24 (2) fosfor sahte stereo kuralı, KITE2 `legacy_eval` yardımcılarıyla.

Kaynak: `legacy_kite/tools/bench_f/f3_record24.py` (`p4_indices`, `clear_p_stereo`, `stereo_gate_p`,
`mapping_targets_noh_p`, `mapped_rmsd_p`); mantık birebir aynıdır, yalnız içe aktarımlar KITE2 kopyalarına
(`legacy_eval.evalkit`, `legacy_eval.f3_mapping`) çevrildi. Dört bağlı fosfordaki stereo etiketi eşlemeden önce hem
pozdan hem referanstan kaldırılır; diğer kimya, stereo, simetri ve imza denetimleri aynen geçerlidir. Dondurulmuş
`kite2.eval.rmsd` değişmez; bu kural yalnız ayrı etiketli keşif kollarında kullanılır (kullanıcı kararı, kayıt 24).
"""
import math
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from legacy_eval import evalkit
from legacy_eval.evalkit import atom_signature
from legacy_eval.f3_mapping import strip_hydrogens


def p4_indices(mol):
    """Dört ağır komşulu fosfor atomları (fosfat, fosfonat ve benzerleri)."""
    return {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 15 and a.GetDegree() == 4}


def clear_p_stereo(mol):
    m = Chem.Mol(mol)
    for i in p4_indices(m):
        m.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return m


def stereo_gate_p(mol):
    """evalkit.stereo_gate ile aynı mantık; yalnız dört bağlı fosfor merkezleri belirsiz sayılmaz."""
    ignore = p4_indices(mol)
    pending = [s for s in Chem.FindPotentialStereo(mol)
               if s.specified != Chem.StereoSpecified.Specified
               and not (s.type == Chem.StereoType.Atom_Tetrahedral and s.centeredOn in ignore)]
    if not pending:
        return "fully_specified_except_p4"
    if len(pending) > 8:
        raise ValueError("Unspecified stereo exceeds enumeration gate")
    variants = list(EnumerateStereoisomers(mol, options=StereoEnumerationOptions(
        onlyUnassigned=True, unique=True, maxIsomers=257, tryEmbedding=False)))
    original = Chem.MolToSmiles(clear_p_stereo(mol), isomericSmiles=True)
    if {Chem.MolToSmiles(clear_p_stereo(v), isomericSmiles=True) for v in variants} != {original}:
        raise ValueError("Distinct unspecified stereoisomers; RMSD unavailable")
    return "potential center is symmetry-redundant apart from p4"


def mapping_targets_noh_p(query_mol, reference_sdf):
    with Path(reference_sdf).open("rb") as f:
        native = next(Chem.ForwardSDMolSupplier(f, removeHs=False))
    query = clear_p_stereo(strip_hydrogens(query_mol))
    native = clear_p_stereo(strip_hydrogens(native))
    if Chem.MolToSmiles(query, isomericSmiles=True) != Chem.MolToSmiles(native, isomericSmiles=True):
        raise ValueError("Different chemistry")
    stereo_gate_p(query)
    stereo_gate_p(native)
    matches = native.GetSubstructMatches(query, uniquify=False, useChirality=True, maxMatches=4097)
    if not 0 < len(matches) < 4097:
        raise ValueError("Incomplete symmetry enumeration")
    matches = [m for m in matches if all(atom_signature(a) == atom_signature(native.GetAtomWithIdx(m[a.GetIdx()]))
                                         for a in query.GetAtoms())]
    if not matches:
        raise ValueError("Atom signatures differ")
    return np.array([native.GetConformer().GetPositions()[list(m)] for m in matches])


def mapped_rmsd_p(mol, reference_sdf):
    """`kite2.eval.rmsd.mapped_rmsd` ile aynı (fit yok); eşleme `mapping_targets_noh_p`."""
    query = strip_hydrogens(mol)
    ctx = object.__new__(evalkit.Context)
    ctx.targets = mapping_targets_noh_p(query, reference_sdf)
    result = ctx.rmsd(query.GetConformer().GetPositions())
    if not math.isfinite(result):
        raise ValueError("E_MAPPING_NONFINITE")
    return result
