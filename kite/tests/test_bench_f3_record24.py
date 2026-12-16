"""DESIGN_F kayıt 24: özdeş zincir permütasyonu ve dört bağlı fosfor stereo kuralı (sentetik)."""
import copy
import io

import gemmi
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from bench_f import f3_mapping as M
from bench_f import f3_record24 as R24
from bench_f import f3_rows_boltz as B


def numbering(sequence='AAAA'):
    text = ('_entity_poly.entity_id 1\n_entity_poly.pdbx_seq_one_letter_code_can '+sequence+'\n#\n'
            '_struct_asym.id A\n_struct_asym.entity_id 1\n#\nloop_\n'
            '_pdbx_poly_seq_scheme.asym_id\n_pdbx_poly_seq_scheme.seq_id\n'
            '_pdbx_poly_seq_scheme.mon_id\n_pdbx_poly_seq_scheme.pdb_strand_id\n'
            '_pdbx_poly_seq_scheme.auth_seq_num\n_pdbx_poly_seq_scheme.pdb_seq_num\n'
            '_pdbx_poly_seq_scheme.pdb_ins_code\n')
    for pos in range(1, len(sequence)+1):
        text += f'A {pos} ALA X {10+pos} {10+pos} .\n'
    return text+'#\n'


CA = [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)]


def molecule(smiles='CCO'):
    params = Chem.SmilesParserParams(); params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    AllChem.EmbedMolecule(mol, randomSeed=17)
    return mol


def write_sdf(path, mol):
    with Chem.SDWriter(str(path)) as w:
        w.write(mol)


def dimer_fixture(folder, crystal_ligand_chain='B', predicted_ligand_shift=(0, 0, 0), offset=(30, 0, 0)):
    """İki özdeş zincir (A, B); B, A'nın offset kadar ötelenmişi. Kristal ligand seçilen zincirin cebinde,
    tahmin ligandı A'nın cebinde (artı isteğe bağlı kaydırma). Tahmin proteini kristalle aynı koordinatlarda."""
    folder.mkdir()
    mol = molecule(); xyz = mol.GetConformer().GetPositions()
    off = np.asarray(offset, float)
    ref = Chem.Mol(mol)
    shift_c = off if crystal_ligand_chain == 'B' else np.zeros(3)
    for i in range(ref.GetNumAtoms()):
        ref.GetConformer().SetAtomPosition(i, (xyz[i] + shift_c).tolist())
    reference = folder/'reference.sdf'; write_sdf(reference, ref)

    def structure(predicted):
        st = gemmi.Structure(); model = gemmi.Model('1')
        for cname, auth, sub, shift in (('A', 'X', 'A', np.zeros(3)), ('B', 'Y', 'B', off)):
            chain = gemmi.Chain(cname if predicted else auth)
            for i, p in enumerate(CA, 1):
                res = gemmi.Residue(); res.name = 'ALA'; res.seqid = gemmi.SeqId(i if predicted else 10+i, ' ')
                res.entity_type = gemmi.EntityType.Polymer; res.subchain = sub; res.label_seq = i
                atom = gemmi.Atom(); atom.name = 'CA'; atom.element = gemmi.Element('C')
                atom.pos = gemmi.Position(*(np.asarray(p, float)+shift)); res.add_atom(atom); chain.add_residue(res)
            model.add_chain(chain)
        chain = gemmi.Chain('LG'); res = gemmi.Residue(); res.name = 'LIG'; res.seqid = gemmi.SeqId(1, ' ')
        res.entity_type = gemmi.EntityType.NonPolymer; res.subchain = 'L'
        lig = xyz + np.asarray(predicted_ligand_shift, float) if predicted else xyz + shift_c
        for i, a in enumerate(mol.GetAtoms()):
            atom = gemmi.Atom(); atom.name = a.GetSymbol()+str(i+1); atom.element = gemmi.Element(a.GetSymbol())
            atom.pos = gemmi.Position(*lig[i]); res.add_atom(atom)
        chain.add_residue(res); model.add_chain(chain); st.add_model(model)
        return st
    crystal = folder/'crystal.cif'; model = folder/'rank0.cif'
    structure(False).make_mmcif_document().write_file(str(crystal))
    structure(True).make_mmcif_document().write_file(str(model))
    rows_a = B.residue_map(B.metadata_block(io.StringIO(numbering())), {'A': 'AAAA'})['A']
    rows_b = [dict(r, label_asym_id='B', auth_asym_id='Y') for r in copy.deepcopy(rows_a)]
    mapping = folder/'map.json'; B.save_new(mapping, dict(status='OK', chains={'A': rows_a, 'B': rows_b}))
    confidence = folder/'confidence.json'; B.save_new(confidence, {'confidence_score': 0.4})
    return dict(pdb_id='FAKE', seed=B.SEEDS[0], failure=None, status='OK', reason='', model=str(model),
                confidence=str(confidence), mapping=str(mapping), reference=str(reference),
                crystal_structure=str(crystal), sequences={'A': 'AAAA', 'B': 'AAAA'}, smiles='CCO')


def fake_pb(mol, protein):
    return True


def test_chain_permutations_identity_first_only_identical_sequences():
    perms = R24.chain_permutations({'A': 'XX', 'B': 'XX', 'C': 'YY'})
    assert perms[0] == {'A': 'A', 'B': 'B', 'C': 'C'}
    assert len(perms) == 2 and {'A': 'B', 'B': 'A', 'C': 'C'} in perms
    assert R24.chain_permutations({'A': 'XX', 'B': 'YY'}) == [{'A': 'A', 'B': 'B'}]


def test_permutation_limit_fails_with_code():
    seqs = {c: 'AA' for c in 'ABCDEFGHI'}
    with pytest.raises(B.EvaluationFailure) as e:
        R24.chain_permutations(seqs)
    assert e.value.code == 'E_PERMUTATION_LIMIT'


def test_homodimer_equivalent_pocket_counts_frozen_does_not(tmp_path):
    task = dimer_fixture(tmp_path/'d')
    frozen = B.evaluate_task(task, tmp_path/'p1.cif', fake_pb)
    fixed = R24.evaluate_task_r24(task, tmp_path/'p2.cif', fake_pb)
    assert frozen['status'] == fixed['status'] == 'ok'
    assert frozen['rmsd'] == pytest.approx(30, abs=0.01)
    assert fixed['rmsd'] == pytest.approx(0, abs=0.01)
    assert fixed['score'] == 0.4 and fixed['pb_valid'] is True


def test_same_chain_other_site_is_not_rescued(tmp_path):
    # Kristal ligand A cebinde; tahmin ligandı aynı zincirde 6 A ötede: permütasyon bunu düzeltmez.
    task = dimer_fixture(tmp_path/'s', crystal_ligand_chain='A', predicted_ligand_shift=(0, 0, 6))
    frozen = B.evaluate_task(task, tmp_path/'p1.cif', fake_pb)
    fixed = R24.evaluate_task_r24(task, tmp_path/'p2.cif', fake_pb)
    assert fixed['rmsd'] == pytest.approx(frozen['rmsd'], abs=1e-6)
    assert fixed['rmsd'] == pytest.approx(6, abs=0.01)


def test_identity_correct_case_unchanged(tmp_path):
    task = dimer_fixture(tmp_path/'i', crystal_ligand_chain='A')
    frozen = B.evaluate_task(task, tmp_path/'p1.cif', fake_pb)
    fixed = R24.evaluate_task_r24(task, tmp_path/'p2.cif', fake_pb)
    assert frozen == fixed


def chiral_p_pair(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles('CO[P@@](=O)(SC)OCC'))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    Chem.AssignStereochemistryFrom3D(mol)
    ref = tmp_path/'ref.sdf'; write_sdf(ref, mol)
    flipped = Chem.Mol(mol)
    p = next(a for a in flipped.GetAtoms() if a.GetAtomicNum() == 15)
    tag = p.GetChiralTag()
    p.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                   else Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    return mol, flipped, ref


def test_p_label_only_difference_frozen_fails_fixed_maps(tmp_path):
    mol, flipped, ref = chiral_p_pair(tmp_path)
    with pytest.raises(ValueError):
        M.mapping_targets_noh(M.strip_hydrogens(flipped), ref)
    assert R24.mapped_rmsd_p(flipped, ref) == pytest.approx(0, abs=1e-3)
    assert R24.mapped_rmsd_p(mol, ref) == pytest.approx(0, abs=1e-3)


def test_carbon_stereo_mismatch_still_fails(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles('C[C@H](N)CO'))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    Chem.AssignStereochemistryFrom3D(mol)
    ref = tmp_path/'ref.sdf'; write_sdf(ref, mol)
    flipped = Chem.Mol(mol)
    c = next(a for a in flipped.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
    c.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW if c.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                   else Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    with pytest.raises(ValueError):
        R24.mapped_rmsd_p(flipped, ref)


def test_no_phosphorus_equals_frozen_mapping(tmp_path):
    mol = molecule('CC(=O)Nc1ccccc1')
    ref = tmp_path/'ref.sdf'; write_sdf(ref, mol)
    a = M.mapping_targets_noh(M.strip_hydrogens(mol), ref)
    b = R24.mapping_targets_noh_p(M.strip_hydrogens(mol), ref)
    np.testing.assert_array_equal(a, b)


def test_install_docking_fix_routes_frozen_mapped_rmsd(tmp_path, monkeypatch):
    from bench_f import f3_rows
    mol, flipped, ref = chiral_p_pair(tmp_path)
    monkeypatch.setattr(M, 'mapping_targets_noh', M.mapping_targets_noh)
    with pytest.raises(ValueError):
        f3_rows.mapped_rmsd(flipped, ref)
    R24.install_docking_p_fix()
    assert f3_rows.mapped_rmsd(flipped, ref) == pytest.approx(0, abs=1e-3)
