"""Girdi okuma ve yapı kurma (Plan 2 Görev 3). Kristal ligand kullanılmaz."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import boltz_profile as bp
from kite2.engine import inputs, structure
from kite2.engine.driver import EngineError

MOLS = bp.CACHE / "mols"
DEV_CASE = "9PSQ"
SEED = 20261201

# Sentetik zincir: 98, 100, 100A, 101 numaralı dört ALA; bir ZN ve CCD karşılığı olmayan bir bileşen (zzz:
# Boltz mols klasöründe büyük harfli 3 karakterli kodların çoğu var, küçük harfli kod yok).
ALA_ATOMS = (("N", 0.0), ("CA", 1.46), ("C", 2.0), ("O", 3.2), ("CB", 1.9))


def _pdb_lines(drop=()):
    lines, serial = [], 1
    for k, (num, icode) in enumerate(((98, " "), (100, " "), (100, "A"), (101, " "))):
        for name, dx in ALA_ATOMS:
            if (k, name) in drop:
                continue
            x, y, z = 3.8 * k + dx, 0.5 * (name == "CB"), 0.1 * k
            element = name[0]
            lines.append(f"ATOM  {serial:5d}  {name:<3s} ALA A{num:4d}{icode}   {x:8.3f}{y:8.3f}{z:8.3f}"
                         f"  1.00  0.00           {element}")
            serial += 1
    lines.append(f"HETATM{serial:5d} ZN    ZN A 201       5.000   5.000   5.000  1.00  0.00          ZN")
    lines.append(f"HETATM{serial + 1:5d}  C1  zzz A 202       9.000   9.000   9.000  1.00  0.00           C")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _query_sdf(path: Path, smiles: str = "C/C=C/[C@H](O)[C@@H](N)C"):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    Chem.MolToMolFile(mol, str(path))


def _synthetic_case(tmp_path, drop=()):
    (tmp_path / "docking_girdileri").mkdir()
    (tmp_path / inputs.RECEPTOR_NAME).write_text(_pdb_lines(drop), encoding="utf-8")
    (tmp_path / inputs.BOX_NAME).write_text(json.dumps({"center_A": [5, 0, 0], "size_A": [20, 20, 20]}))
    _query_sdf(tmp_path / inputs.QUERY_NAME)
    return inputs.from_case_dir(tmp_path)


def test_res_idx_gaps_and_insertion_codes():
    res = [structure.PdbResidue("ALA", n, i, {}) for n, i in ((98, " "), (100, " "), (100, "A"), (101, " "))]
    assert structure.residue_indices(res) == [0, 2, 3, 4]
    bad = [structure.PdbResidue("ALA", n, " ", {}) for n in (10, 9)]
    with pytest.raises(EngineError, match="E_RES_NUMBERING"):
        structure.residue_indices(bad)


def test_box_distance():
    box = inputs.Box(np.zeros(3), np.array([2.0, 2.0, 2.0]))
    d = box.distance(np.array([[0, 0, 0], [1, 1, 1], [3, 0, 0], [2, 2, 1]]))
    assert np.allclose(d, [0, 0, 2, np.sqrt(2)])


def test_known_coords_mapping(tmp_path):
    kt = structure.build_target(_synthetic_case(tmp_path), SEED, MOLS)
    st = kt.target.structure
    prot = [c for c in st.chains if str(c["name"]) == "A"][0]
    r0 = int(prot["res_idx"])
    assert list(st.residues["res_idx"][r0:r0 + 4]) == [0, 2, 3, 4]
    from rdkit import Chem  # noqa: F401
    import gemmi
    pdb = gemmi.read_structure(str(tmp_path / inputs.RECEPTOR_NAME))
    expected = {}
    for k, res in enumerate(r for r in pdb[0]["A"] if r.name == "ALA"):
        for a in res:
            expected[(k, a.name)] = np.array(a.pos.tolist())
    for k in range(4):
        res = st.residues[r0 + k]
        for i in range(int(res["atom_idx"]), int(res["atom_idx"]) + int(res["atom_num"])):
            name = str(st.atoms[i]["name"])
            assert kt.known_mask[i]
            assert np.allclose(kt.known_coords[i], expected[(k, name)], atol=1e-6)
            assert np.allclose(st.atoms["coords"][i], expected[(k, name)], atol=1e-4)
    lig = [c for c in st.chains if str(c["name"]) == structure.QUERY_CHAIN][0]
    a0, na = int(lig["atom_idx"]), int(lig["atom_num"])
    assert not kt.known_mask[a0:a0 + na].any() and np.all(st.atoms["coords"][a0:a0 + na] == 0)


def test_missing_side_chain_atom_is_free(tmp_path):
    kt = structure.build_target(_synthetic_case(tmp_path, drop={(1, "CB")}), SEED, MOLS)
    assert kt.report["free_template_atoms"] == 1


def test_missing_ca_is_error(tmp_path):
    with pytest.raises(EngineError, match="E_RECEPTOR_MAP"):
        structure.build_target(_synthetic_case(tmp_path, drop={(2, "CA")}), SEED, MOLS)


def test_hetatm_components(tmp_path):
    kt = structure.build_target(_synthetic_case(tmp_path), SEED, MOLS)
    st = kt.target.structure
    assert [c["name"] for c in kt.report["components_kept"]] == ["ZN"]
    assert kt.report["components_dropped"] == [{"chain": "A", "resseq": 202, "name": "zzz", "reason": "no_ccd"}]
    zn = [c for c in st.chains if str(c["name"]) == "H1"][0]
    i = int(zn["atom_idx"])
    assert int(zn["atom_num"]) == 1 and kt.known_mask[i] and np.allclose(kt.known_coords[i], [5, 5, 5])


def test_ligand_stereo_and_seeded_conformer(tmp_path):
    from rdkit import Chem
    case = inputs.from_case_dir(bp.INPUTS / DEV_CASE)

    def build(seed):
        kt = structure.build_target(case, seed, MOLS)
        lig = next(iter(kt.target.extra_mols.values()))
        return kt, lig.GetConformer().GetPositions()

    kt, pos1 = build(SEED)
    _, pos2 = build(SEED)
    _, pos3 = build(SEED + 1)
    query = inputs.read_query(case.query_sdf)
    lig = next(iter(kt.target.extra_mols.values()))
    assert Chem.CanonSmiles(Chem.MolToSmiles(Chem.RemoveHs(lig, sanitize=False))) == \
        Chem.CanonSmiles(Chem.MolToSmiles(query))
    assert np.array_equal(pos1, pos2)
    assert not np.allclose(pos1, pos3)
    order = kt.ligand_atom_order
    assert sorted(order.tolist()) == list(range(query.GetNumAtoms()))


def test_stereo_survives_build(tmp_path):
    from rdkit import Chem
    kt = structure.build_target(_synthetic_case(tmp_path), SEED, MOLS)
    lig = Chem.RemoveHs(next(iter(kt.target.extra_mols.values())), sanitize=False)
    ref = Chem.MolFromSmiles("C/C=C/[C@H](O)[C@@H](N)C")
    assert Chem.CanonSmiles(Chem.MolToSmiles(lig)) == Chem.MolToSmiles(ref)


def test_engine_never_reads_crystal_ligand(tmp_path):
    src = bp.INPUTS / DEV_CASE
    for rel in (inputs.RECEPTOR_NAME, inputs.BOX_NAME, inputs.QUERY_NAME):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, tmp_path / rel)
    assert not (tmp_path / "kristal_ligand.sdf").exists()
    kt = structure.build_target(inputs.from_case_dir(tmp_path), SEED, MOLS)
    assert kt.report["protein_residues"] > 0
    engine = Path(structure.__file__).parent
    for py in engine.glob("*.py"):
        assert "kristal_ligand" not in py.read_text(encoding="utf-8"), py.name


def test_missing_input_is_error(tmp_path):
    with pytest.raises(EngineError, match="E_INPUT_MISSING"):
        inputs.from_case_dir(tmp_path)
