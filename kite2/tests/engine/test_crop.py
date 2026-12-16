"""Cep kırpma ve öznitelik çıkarımı (Plan 2 Görev 4). Kristal ligand kullanılmaz; GPU gerekmez."""
import json

import numpy as np
import pytest
import torch

import boltz_profile as bp
from kite2.engine import crop, featurize, inputs, structure
from kite2.engine.config import EngineConfig
from kite2.engine.driver import EngineError

MOLS = bp.CACHE / "mols"
SEED = 20261201
DEV_CASE = "9PSQ"


# --- AffinityCropper sadakati -------------------------------------------------------------------

def _synthetic_tokens(rng, n_a=60, n_b=8, n_lig=6):
    from boltz.data.types import TokenV2
    rows = []
    specs = [(0, 0, i) for i in range(n_a)] + [(1, 0, i) for i in range(n_b)] + [(2, 3, 0)] * n_lig
    for k, (asym, mol_type, res) in enumerate(specs):
        row = np.zeros(1, dtype=TokenV2)[0]
        row["token_idx"], row["asym_id"], row["res_idx"], row["mol_type"] = k, asym, res, mol_type
        row["atom_num"] = 1 if mol_type == 3 else int(rng.integers(4, 12))
        row["resolved_mask"] = True
        row["center_coords"] = rng.normal(0, 12, 3)
        row["affinity_mask"] = asym == 2
        rows.append(row)
    return np.array(rows, dtype=TokenV2)


@pytest.mark.parametrize("trial", range(6))
def test_select_tokens_matches_affinity_cropper(trial):
    from boltz.data.crop.affinity import AffinityCropper
    from boltz.data.types import TokenBondV2, Tokenized
    rng = np.random.default_rng(100 + trial)
    tokens = _synthetic_tokens(rng)
    nb, max_tok, max_prot, max_atoms = (10, 40, 25, 400) if trial % 2 else (4, 30, 30, 120)
    ref = AffinityCropper(neighborhood_size=nb, max_tokens_protein=max_prot).crop(
        Tokenized(tokens, np.array([], dtype=TokenBondV2), None, {}), max_tokens=max_tok, max_atoms=max_atoms)
    lig = tokens[tokens["affinity_mask"]]["center_coords"]
    dists = np.min(np.linalg.norm(tokens["center_coords"][:, None] - lig[None], axis=-1), axis=1)
    mine = crop.select_tokens(tokens, dists, nb, max_tok, max_prot, max_atoms)
    assert mine.tolist() == sorted(ref.tokens["token_idx"].tolist())


def test_select_tokens_gapped_window_terminates():
    rng = np.random.default_rng(5)
    tokens = _synthetic_tokens(rng, n_a=30)
    tokens["res_idx"][:30] = np.arange(30) * 50  # her pencerede tek kalıntı
    lig = tokens[tokens["affinity_mask"]]["center_coords"]
    dists = np.min(np.linalg.norm(tokens["center_coords"][:, None] - lig[None], axis=-1), axis=1)
    sel = crop.select_tokens(tokens, dists, 10, 20, 15, None)
    assert 0 < len(sel) <= 20


# --- Sentetik zincirde kırpma ---------------------------------------------------------------------

def _long_case(tmp_path, n=40):
    lines, serial = [], 1
    for k in range(n):
        num = 10 + k + (5 if k >= 20 else 0)  # 20. kalıntıdan sonra 5'lik numara boşluğu
        for name, dx, dy in (("N", 0.0, 0.0), ("CA", 1.2, 0.3), ("C", 2.4, 0.0), ("O", 2.6, 1.2),
                             ("CB", 1.2, -1.4)):
            lines.append(f"ATOM  {serial:5d}  {name:<3s} ALA A{num:4d}    {3.8 * k + dx:8.3f}{dy:8.3f}"
                         f"{0.0:8.3f}  1.00  0.00           {name[0]}")
            serial += 1
    lines.append(f"HETATM{serial:5d} ZN    ZN A 901      {3.8 * 2:8.3f}{4.0:8.3f}{0.0:8.3f}  1.00  0.00          ZN")
    lines.append(f"HETATM{serial + 1:5d} MG    MG A 902      {3.8 * 35:8.3f}{4.0:8.3f}{0.0:8.3f}  1.00  0.00"
                 "          MG")
    (tmp_path / "docking_girdileri").mkdir()
    (tmp_path / inputs.RECEPTOR_NAME).write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    (tmp_path / inputs.BOX_NAME).write_text(json.dumps({"center_A": [3.8 * 2, 4.0, 0.0],
                                                         "size_A": [6.0, 6.0, 6.0]}), encoding="utf-8")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Nc1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    Chem.MolToMolFile(mol, str(tmp_path / inputs.QUERY_NAME))
    return inputs.from_case_dir(tmp_path)


def test_crop_keeps_ligand_res_idx_and_limits(tmp_path):
    case = _long_case(tmp_path)
    kt = structure.build_target(case, SEED, MOLS)
    cfg = EngineConfig(crop_neighborhood=2, crop_max_tokens=40, crop_max_tokens_protein=8)
    cropped, rep = crop.pocket_crop(kt, inputs.load_box(case.box_json), cfg)
    st = cropped.target.structure
    names = [str(c["name"]) for c in st.chains]
    assert structure.QUERY_CHAIN in names and "H1" in names and "H2" not in names  # ZN cepte, MG uzakta
    lig = [c for c in st.chains if str(c["name"]) == structure.QUERY_CHAIN][0]
    assert int(lig["atom_num"]) == kt.report["query_heavy_atoms"]
    prot = [c for c in st.chains if str(c["name"]) == "A"][0]
    r0, rn = int(prot["res_idx"]), int(prot["res_num"])
    res_idx = st.residues["res_idx"][r0:r0 + rn].tolist()
    assert rep["protein_tokens_after"] == rn <= 8
    assert set(res_idx) <= set(range(0, 20)) | set(range(25, 45))  # özgün, boşluklu numaralar
    assert min(res_idx) <= 2 <= max(res_idx)  # kutunun altındaki kalıntı (k=2) seçildi
    assert rep["tokens_after"] <= 40
    again, rep2 = crop.pocket_crop(kt, inputs.load_box(case.box_json), cfg)
    assert rep2 == rep and np.array_equal(again.known_coords, cropped.known_coords)


def test_crop_structure_consistency_on_dev_case():
    case = inputs.from_case_dir(bp.INPUTS / DEV_CASE)
    kt = structure.build_target(case, SEED, MOLS)
    cropped, rep = crop.pocket_crop(kt, inputs.load_box(case.box_json), EngineConfig())
    old, new = kt.target, cropped.target
    st = new.structure
    assert rep["tokens_after"] <= 256 and rep["protein_tokens_after"] <= 200
    # Zincir ve kalıntı tabloları bitişik ve tutarlı.
    a = 0
    for ch in st.chains:
        assert int(ch["atom_idx"]) == a
        for res in st.residues[int(ch["res_idx"]):int(ch["res_idx"]) + int(ch["res_num"])]:
            assert int(res["atom_idx"]) == a
            a += int(res["atom_num"])
    assert a == len(st.atoms)
    assert list(st.chains["asym_id"]) == list(range(len(st.chains)))
    # Kısıtlar aynı atom adlarını gösterir (yeniden indeksleme doğru).
    old_names = {}
    for ch in old.structure.chains:
        if str(ch["name"]) == kt.query_chain:
            a0 = int(ch["atom_idx"])
            old_names = [str(n) for n in old.structure.atoms["name"][a0:a0 + int(ch["atom_num"])]]
    q = [c for c in st.chains if str(c["name"]) == kt.query_chain][0]
    new_q0 = int(q["atom_idx"])
    old_q0 = [int(c["atom_idx"]) for c in old.structure.chains if str(c["name"]) == kt.query_chain][0]
    n_old = len(old.residue_constraints.chiral_atom_constraints)
    assert len(new.residue_constraints.chiral_atom_constraints) == n_old
    for o, n in zip(old.residue_constraints.chiral_atom_constraints["atom_idxs"],
                    new.residue_constraints.chiral_atom_constraints["atom_idxs"]):
        assert [int(x) - old_q0 for x in o] == [int(x) - new_q0 for x in n]
        assert [old_names[int(x) - old_q0] for x in o] == [str(st.atoms["name"][int(x)]) for x in n]
    assert np.max(new.residue_constraints.rdkit_bounds_constraints["atom_idxs"]) < len(st.atoms)
    # Bilinen koordinatlar kırpmayla birlikte taşındı.
    assert np.allclose(st.atoms["coords"][cropped.known_mask], cropped.known_coords[cropped.known_mask],
                       atol=1e-4)


def test_ligand_too_large(tmp_path):
    case = _long_case(tmp_path)
    kt = structure.build_target(case, SEED, MOLS)
    with pytest.raises(EngineError, match="E_LIGAND_TOO_LARGE"):
        crop.pocket_crop(kt, inputs.load_box(case.box_json), EngineConfig(crop_max_tokens=5))


# --- Öznitelik ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dev_cropped():
    from boltz.data.mol import load_canonicals
    case = inputs.from_case_dir(bp.INPUTS / DEV_CASE)
    kt = structure.build_target(case, SEED, MOLS)
    canon = load_canonicals(MOLS)
    box = inputs.load_box(case.box_json)
    return kt, box, canon


def test_featurize_alignment_and_determinism(dev_cropped):
    kt, box, canon = dev_cropped
    cropped, _ = crop.pocket_crop(kt, box, EngineConfig())
    mols = featurize.molecules_for(cropped, canon, MOLS)
    f1 = featurize.featurize(cropped, SEED, mols)
    f2 = featurize.featurize(cropped, SEED, mols)
    f3 = featurize.featurize(cropped, SEED + 1, mols)
    n = len(cropped.target.structure.atoms)
    assert torch.equal(f1.fixed_mask[0, :n], torch.from_numpy(cropped.known_mask))
    assert not f1.fixed_mask[0, n:].any()
    assert torch.allclose(f1.fixed_coords[0, :n][f1.fixed_mask[0, :n]],
                          torch.from_numpy(cropped.known_coords[cropped.known_mask]).float())
    assert not f1.fixed_mask[0, f1.query_atoms].any()
    assert len(f1.query_atoms) == kt.report["query_heavy_atoms"]
    for k, v in f1.batch.items():
        if torch.is_tensor(v):
            assert torch.equal(v, f2.batch[k]), k
    assert not torch.equal(f1.batch["ref_pos"], f3.batch["ref_pos"])
    # Küresel RNG durumu değişmez.
    state = torch.get_rng_state()
    featurize.featurize(cropped, SEED, mols)
    assert torch.equal(state, torch.get_rng_state())


def test_pocket_condition_feature(dev_cropped):
    from boltz.data import const
    kt, box, canon = dev_cropped
    off, _ = crop.pocket_crop(kt, box, EngineConfig(pocket_condition=False))
    on, rep = crop.pocket_crop(kt, box, EngineConfig(pocket_condition=True))
    assert rep["pocket_contacts"] > 0
    f_off = featurize.featurize(off, SEED, featurize.molecules_for(off, canon, MOLS))
    f_on = featurize.featurize(on, SEED, featurize.molecules_for(on, canon, MOLS))
    cc_off = f_off.batch["contact_conditioning"][0].argmax(-1)
    cc_on = f_on.batch["contact_conditioning"][0].argmax(-1)
    # Koşullama yokken Boltz bütün çiftleri UNSPECIFIED yapar (`featurizerv2.py:1018-1022`).
    assert bool((cc_off == const.contact_conditioning_info["UNSPECIFIED"]).all())
    assert int((cc_on == const.contact_conditioning_info["UNSELECTED"]).sum()) > 0
    assert int((cc_on == const.contact_conditioning_info["BINDER>POCKET"]).sum()) > 0


def test_dummy_msa_matches_boltz_on_contiguous_res_idx(dev_cropped):
    from boltz.data.feature.featurizerv2 import dummy_msa
    kt, _, _ = dev_cropped
    st = kt.target.structure
    ch = st.chains[0]
    residues = st.residues[int(ch["res_idx"]):int(ch["res_idx"]) + int(ch["res_num"])].copy()
    residues["res_idx"] = np.arange(len(residues))
    a, b = dummy_msa(residues), featurize.dummy_msa_by_res_idx(residues)
    for f in ("residues", "deletions", "sequences"):
        assert getattr(a, f).dtype == getattr(b, f).dtype and np.array_equal(getattr(a, f), getattr(b, f)), f


def test_msa_first_row_matches_tokens_with_gaps(tmp_path, dev_cropped):
    _, _, canon = dev_cropped
    case = _long_case(tmp_path)
    kt = structure.build_target(case, SEED, MOLS)
    cropped, _ = crop.pocket_crop(kt, inputs.load_box(case.box_json), EngineConfig(crop_max_tokens_protein=30))
    f = featurize.featurize(cropped, SEED, featurize.molecules_for(cropped, canon, MOLS))
    tokens_res_type = f.batch["res_type"][0].argmax(-1)
    msa_first = f.batch["msa"][0, 0]
    mask = f.batch["token_pad_mask"][0].bool()
    assert torch.equal(msa_first[mask], tokens_res_type[mask])


def test_featurize_error_is_loud(dev_cropped):
    kt, box, canon = dev_cropped
    cropped, _ = crop.pocket_crop(kt, box, EngineConfig())
    with pytest.raises(EngineError, match="E_FEATURIZE"):
        featurize.featurize(cropped, SEED, dict(canon))  # sorgu ligandının molekülü eksik
