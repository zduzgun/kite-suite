"""DESIGN_F kayıt 24 (sonuçlar görüldükten sonra yapılan düzeltme; raporda ayrı etiketlenir).

(1) Zincir simetrisi: Boltz-2 değerlendirmesinde dizisi özdeş protein zincirleri arasındaki bütün permütasyonlar
    denenir; her permütasyonda cep kayıt 17'deki gibi kristal ligandla tanımlanır, cep C-alfa Kabsch ile hizalanır,
    RMSD kayıt 16 eşlemesiyle hesaplanır; görevin RMSD'si en küçük değerdir. Aynı zincirdeki başka bölge ya da
    dizisi özdeş olmayan zincirler başarı sayılmaz (permütasyon yalnız özdeş diziler arasında).
(2) Fosfor sahte stereo: dört bağlı fosfor üzerindeki stereo etiketi eşlemeden önce hem pozdan hem referanstan
    kaldırılır; diğer bütün stereo, kimya, simetri ve imza denetimleri aynen geçerlidir.

Dondurulmuş f3_rows.py, f3_rows_boltz.py ve f3_mapping.py değişmez; bu modül onların yardımcılarını çağırır.
"""
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from kitedock.evalkit import atom_signature

PERMUTATION_LIMIT = 40320  # 8!; aşılırsa görev E_PERMUTATION_LIMIT ile başarısızdır (sayı raporlanır)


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
    """f3_mapping.mapping_targets_noh ile aynı; yalnız dört bağlı fosfor stereo etiketi iki tarafta da kaldırılır."""
    from bench_f.f3_mapping import strip_hydrogens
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


def mapped_rmsd_p(mol, reference):
    """f3_rows.mapped_rmsd ile aynı (fit yok, konumlar aynı H'siz sorgudan); eşleme mapping_targets_noh_p."""
    from kitedock import evalkit
    from bench_f.f3_mapping import strip_hydrogens
    query = strip_hydrogens(mol)
    ctx = object.__new__(evalkit.Context)
    ctx.targets = mapping_targets_noh_p(query, reference)
    result = ctx.rmsd(query.GetConformer().GetPositions())
    if not math.isfinite(result):
        raise ValueError("E_MAPPING_NONFINITE")
    return result


def install_docking_p_fix():
    """Dondurulmuş f3_rows.mapped_rmsd, eşleme işlevini çağrı anında bench_f.f3_mapping'den alır;
    bu yer değiştirme yalnız fosfor kuralını docking kollarına da uygular (kayıt 24: bütün kollar)."""
    from bench_f import f3_mapping
    f3_mapping.mapping_targets_noh = mapping_targets_noh_p


def chain_permutations(sequences, limit=PERMUTATION_LIMIT):
    """Dizisi özdeş zincir grupları içindeki bütün permütasyonlar; ilk eleman özdeşliktir."""
    from bench_f.f3_rows_boltz import EvaluationFailure
    groups = defaultdict(list)
    for chain, seq in sequences.items():
        groups[seq].append(chain)
    groups = sorted((sorted(v) for v in groups.values()), key=lambda g: g[0])
    count = math.prod(math.factorial(len(g)) for g in groups)
    if count > limit:
        raise EvaluationFailure('E_PERMUTATION_LIMIT', str(count))
    result = []
    for combo in itertools.product(*(itertools.permutations(g) for g in groups)):
        p = {}
        for g, image in zip(groups, combo):
            p.update(zip(g, image))
        result.append(p)
    return result


def relabel(permutation, crystal_ca, mapping):
    """Kristal zincirini tahmin zincirine permütasyonla bağlar (kristal c -> tahmin p[c])."""
    cr = {(permutation.get(c, c), pos): v for (c, pos), v in crystal_ca.items()}
    mp = {permutation.get(c, c): rows for c, rows in mapping.items()}
    return cr, mp


def evaluate_task_r24(task, protein_path, pb_function=None):
    """f3_rows_boltz.evaluate_task ile aynı akış; cep hizalaması ve RMSD bütün özdeş-zincir permütasyonlarında,
    en küçük RMSD seçilir (eşitlikte özdeşlik). Hiçbir permütasyon değer vermezse özdeşliğin hata kodu yazılır."""
    from bench_f import f3_rows_boltz as B
    pb_function = pb_function or B.pb_valid
    ident, seed = task['pdb_id'], task['seed']
    if task.get('failure'):
        return B.failure_row(ident, seed, task['failure'])
    if task['status'] == 'PENDING':
        raise RuntimeError('E_PENDING')
    if task['status'] == 'FAILED':
        return B.failure_row(ident, seed, task['reason'])
    if not Path(task['model']).is_file() or not Path(task['confidence']).is_file():
        return B.failure_row(ident, seed, 'E_BOLTZ_NO_MODEL')
    try:
        mapping_record = B.read(task['mapping'])
        if mapping_record['status'] != 'OK':
            raise B.EvaluationFailure('E_RESIDUE_MAP', 'numbering receipt failed')
        mapping = mapping_record['chains']
        predicted = B.gemmi.read_structure(task['model'])
        crystal = B.gemmi.read_structure(task['crystal_structure'])
        with Path(task['reference']).open('rb') as handle:
            reference = next(Chem.ForwardSDMolSupplier(handle, removeHs=False))
        heavy_xyz = np.asarray([reference.GetConformer().GetAtomPosition(a.GetIdx())
                                for a in reference.GetAtoms() if a.GetAtomicNum() > 1])
        crystal_ca = B.crystal_ca_positions(crystal, mapping)
        predicted_ca = B.predicted_ca_positions(predicted, task['sequences'])
        perms = chain_permutations({c: s for c, s in task['sequences'].items() if c in mapping})
        best, first_error = None, None
        for number, perm in enumerate(perms):
            try:
                cr, mp = relabel(perm, crystal_ca, mapping)
                keys = B.pocket_positions(mp, cr, heavy_xyz)
                rotation, translation = B.pocket_transform(cr, predicted_ca, keys)
                transformed = B.transform_structure(predicted, rotation, translation)
                mol = B.ligand_from_structure(transformed, task['sequences'], task['smiles'])
                try:
                    rmsd = mapped_rmsd_p(mol, task['reference'])
                except Exception as error:
                    raise B.EvaluationFailure('E_MAPPING', type(error).__name__) from error
            except B.EvaluationFailure as error:
                if first_error is None:
                    first_error = error
                continue
            if best is None or rmsd < best[0]:
                best = (rmsd, transformed, mol, number)
        if best is None:
            raise first_error
        rmsd, transformed, mol, _ = best
        protein = transformed.clone()
        for n in reversed(range(len(protein[0]))):
            if protein[0][n].name not in task['sequences']:
                del protein[0][n]
        protein.make_mmcif_document().write_file(str(protein_path))
        valid = pb_function(mol, Path(protein_path))
        try:
            confidence = float(B.read(task['confidence'])['confidence_score'])
        except (ValueError, KeyError, TypeError):
            return B.failure_row(ident, seed, 'E_BOLTZ_CONFIDENCE')
        if not math.isfinite(confidence):
            return B.failure_row(ident, seed, 'E_BOLTZ_CONFIDENCE')
        return dict(pdb_id=ident, arm='boltz2', seed=seed, status='ok', rmsd=rmsd, pb_valid=valid, score=confidence)
    except B.EvaluationFailure as error:
        return B.failure_row(ident, seed, error.code)


def install_boltz_r24():
    """f3_rows_boltz.build'in dondurulmuş akışını korur; yalnız görev değerlendiricisini kayıt 24 sürümüyle değiştirir."""
    from bench_f import f3_rows_boltz as B
    original = B.write_rows
    B.evaluate_task = evaluate_task_r24

    def write_rows(tasks, destination, workers=1):
        return original(tasks, destination, evaluator=B.evaluate_task, workers=workers)
    B.write_rows = write_rows
