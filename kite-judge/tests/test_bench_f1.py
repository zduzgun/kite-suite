"""Tiny offline fixtures for F1; no benchmark docking or RMSD."""
import hashlib
import json

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from bench_f import f1


def fixture_block(*, bonds=True):
    atoms = """data_fixture
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
3 non-polymer
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code_can
1 'polypeptide(L)' A
loop_
_struct_asym.id
_struct_asym.entity_id
P 1
L 2
Z 3
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA P 1 1 ? 0 0 0 1 10 1 proteinlong 1
ATOM 2 C CA . ALA P 1 1 ? 1.4 0 0 1 10 1 proteinlong 1
ATOM 3 C C . ALA P 1 1 ? 2.7 0 0 1 10 1 proteinlong 1
ATOM 4 O O . ALA P 1 1 ? 3.7 0 0 1 10 1 proteinlong 1
HETATM 5 C C1 . LIG L 2 . ? 1 2 0 1 10 101 proteinlong 1
HETATM 6 C C2 . LIG L 2 . ? 2.4 2 0 1 10 101 proteinlong 1
HETATM 7 O O1 . LIG L 2 . ? 3.8 2 0 1 10 101 proteinlong 1
HETATM 8 Zn ZN . ZN Z 3 . ? 4 3 0 1 10 201 proteinlong 1
"""
    if bonds:
        atoms += """loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
LIG C1 C2
LIG C2 O1
"""
    return f1.gemmi.cif.read_string(atoms).sole_block()


def fixture_row():
    return dict(pdb_id="TEST", component_id="LIG", asym_id="L", assembly_copy_id="L:LIG:101:proteinlong")


def test_instance_uses_selected_copy_and_independent_connectivity():
    mol = f1.instance_graph(fixture_block(), fixture_row())
    assert f1.graph_checks(mol, Chem.MolFromSmiles("CCO"))["G1"]
    assert mol.GetNumAtoms() == 3 and mol.GetNumBonds() == 2
    assert mol.GetConformer().Is3D()


def test_instance_connectivity_is_independent_of_smiles_and_ccd_template():
    mol = f1.instance_graph(fixture_block(bonds=False), fixture_row())
    assert f1.graph_checks(mol, Chem.MolFromSmiles("CCO"))["G1"]
    assert not f1.graph_checks(mol, Chem.MolFromSmiles("C1CO1"))["G1"]


def test_protein_pdb_retains_metal_and_all_protein_without_selected_ligand(tmp_path):
    output = tmp_path / "protein.pdb"
    mapping = f1.protein_pdb(fixture_block(), fixture_row(), output)
    st = f1.gemmi.read_pdb(str(output))
    residues = [r.name for c in st[0] for r in c]
    assert residues == ["ALA", "ZN"]
    assert sum(len(r) for c in st[0] for r in c) == 5
    assert len(mapping["proteinlong"]) == 1


def test_query_2d_comes_from_smiles_only(tmp_path):
    mol = Chem.MolFromSmiles("C[C@H](O)C(=O)O")
    f1.rdDepictor.Compute2DCoords(mol)
    path = tmp_path / "query.sdf"
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    read = Chem.MolFromMolFile(str(path), removeHs=False)
    assert not read.GetConformer().Is3D()
    assert Chem.MolToSmiles(read, isomericSmiles=True) == Chem.MolToSmiles(mol, isomericSmiles=True)


def test_boltz_stats_include_ligand_and_each_protein_chain_copy():
    text = fixture_block(bonds=False).as_string()
    text = text.replace("P 1\n", "P 1\nQ 1\n")
    text += "ATOM 9 C CA . ALA Q 1 1 ? 100 100 100 1 10 1 remote 1\n"
    block = f1.gemmi.cif.read_string(text).sole_block()
    result = f1.boltz_counts(block, fixture_row())
    assert result["protein_residues_A"] == 2
    assert result["protein_residues_B"] == 1
    assert result["ligand_heavy_atoms"] == 3
    assert result["tokens_A"] == 5 and result["tokens_B"] == 4
    assert result["chains_B"] == ["P"]


def test_quartiles_are_explicit_linear_values():
    assert f1.quartiles([0, 10, 20, 30]) == dict(min=0, q25=7.5, median=15, q75=22.5, max=30)
    assert f1.quartiles([]) is None


def test_g2_decision_cannot_be_implicitly_bypassed(tmp_path):
    f1.write_json(tmp_path / "graphcheck_summary.json", dict(decision_required=True))
    with pytest.raises(RuntimeError, match="E_USER_DECISION"):
        f1.require_g2_decision(tmp_path)
    f1.write_json(tmp_path / "g2_user_decision.json", dict(authority="direct user instruction",
                 graphcheck_summary_sha256=f1.sha(tmp_path / "graphcheck_summary.json")))
    f1.require_g2_decision(tmp_path)


@pytest.mark.parametrize("a,b,g1,g2", [
    ("CCO", "OCC", True, True),
    ("CCO", "CCN", False, False),
    ("CCCC", "CC(C)C", False, False),
    ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", True, False),
    ("CC=O", "CCO", True, False),
    ("C[NH3+]", "CN", True, False),
    ("c1ccccc1", "C1CCCCC1", True, False),
])
def test_graph_ignores_only_non_g1_features(a, b, g1, g2):
    result = f1.graph_checks(Chem.MolFromSmiles(a), Chem.MolFromSmiles(b))
    assert result["G1"] is g1
    assert result["G2"] is g2


def test_graph_isomorphic_atom_permutation():
    m = Chem.MolFromSmiles("OC(C)C(=O)N")
    changed = Chem.RenumberAtoms(m, list(reversed(range(m.GetNumAtoms()))))
    assert f1.graph_checks(m, changed)["G1"]


def test_graph_excludes_hydrogens():
    m = Chem.MolFromSmiles("CCO")
    assert f1.graph_checks(Chem.AddHs(m), m)["G1"]


def test_3d_stereo_is_not_copied_from_smiles_template():
    template = Chem.MolFromSmiles("C[C@H](O)C(=O)O")
    crystal = Chem.AddHs(template)
    assert AllChem.EmbedMolecule(crystal, randomSeed=17) == 0
    conf = crystal.GetConformer()
    for i in range(crystal.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (-pos.x, pos.y, pos.z))
    Chem.AssignStereochemistryFrom3D(crystal, replaceExistingTags=True)
    result = f1.graph_checks(crystal, template)
    assert result["G1"] and not result["G2"]


def test_bond_template_removes_explicit_stereo_h_without_changing_g1():
    template = Chem.MolFromSmiles("[H]/N=C(/N)\\NCC")
    assert any(a.GetAtomicNum() == 1 for a in template.GetAtoms())
    heavy = Chem.RemoveAllHs(template)
    assert all(a.GetAtomicNum() > 1 for a in heavy.GetAtoms())
    assert f1.graph_checks(heavy, template)["G1"]
    raw = f1.neutral_graph(heavy)
    assigned = AllChem.AssignBondOrdersFromTemplate(heavy, raw)
    assert f1.graph_checks(assigned, template)["G1"]


def test_require_cpu_records_and_refuses_busy_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(f1, "cpu_receipt", lambda: dict(marker_code="0", free=False, current="busy"))
    with pytest.raises(RuntimeError, match="E_CPU_BUSY"):
        f1.require_cpu(tmp_path)
    receipt = next((tmp_path / "cpu_checks").glob("*.json"))
    assert json.loads(receipt.read_text())["current"] == "busy"


def test_require_cpu_stops_on_benchmark_error(tmp_path, monkeypatch):
    monkeypatch.setattr(f1, "cpu_receipt", lambda: dict(marker_code="1", free=False))
    with pytest.raises(RuntimeError, match="E_CPU_BENCH_FAILED"):
        f1.require_cpu(tmp_path)


def test_pilot_deterministic_and_exact_hash_rule():
    ids = [f"P{i:03d}" for i in range(90)]
    expected = sorted(ids, key=lambda i: hashlib.sha256((i + ":F1").encode()).hexdigest())[:50]
    assert f1.pilot_ids(ids) == expected
    assert f1.pilot_ids(reversed(ids)) == expected
    assert f1.pilot_ids(ids + ids) == expected


def test_bundle_whitelist_never_copies_crystal_or_arbitrary_files(tmp_path):
    for name in (*f1.DOCK_FILES, "reference_ligand.sdf", "crystal_ligand.sdf", "box_ligand.sdf", "protein.pdb"):
        (tmp_path / name).write_text("fixture")
    assert {p.name for p in f1.bundle_files(tmp_path)} == set(f1.DOCK_FILES)


def test_bundle_missing_input_fails(tmp_path):
    with pytest.raises(ValueError, match="E_BUNDLE_INPUT"):
        f1.bundle_files(tmp_path)


@pytest.mark.parametrize("partition", ["barbun", "debug"])
def test_slurm_40_single_thread_tasks(partition):
    text = f1.slurm_template(partition)
    assert f"#SBATCH --partition={partition}" in text
    assert "#SBATCH --ntasks=40" in text
    assert "#SBATCH --cpus-per-task=1" in text
    assert "srun --ntasks=40 --cpus-per-task=1" in text
    assert "--threads 1" in text
    assert "reference_ligand" not in text


def test_chain_mapping_preserves_unique_single_names():
    mapping = f1.chain_mapping(["A", "long", "B", "another"])
    assert mapping["A"] == "A" and mapping["B"] == "B"
    assert len(set(mapping.values())) == 4
    assert mapping == f1.chain_mapping(reversed(["A", "long", "B", "another"]))


def test_chain_mapping_capacity():
    with pytest.raises(ValueError, match="E_PDB_FORMAT"):
        f1.chain_mapping(["chain" + str(i) for i in range(63)])


@pytest.mark.parametrize("code,active,queued,free", [
    ("0", "", [], True), ("0", "running", [], False), ("0", "", ["job.sh"], False),
    ("1", "", [], False), (None, "", [], False),
])
def test_cpu_gate(tmp_path, code, active, queued, free):
    (tmp_path / "done").mkdir()
    (tmp_path / "queue").mkdir()
    if code is not None:
        (tmp_path / "done/127b_g8_tag_bench.rc").write_text(code)
    (tmp_path / "current").write_text(active)
    for name in queued:
        (tmp_path / "queue" / name).write_text("")
    assert f1.cpu_receipt(tmp_path)["free"] is free


def test_resume_verifies_outputs_and_inputs(tmp_path):
    p = tmp_path / "query_ligand.sdf"
    p.write_text("fixture")
    f1.write_json(tmp_path / "receipt.json", dict(input_hash="input", outputs={p.name: f1.sha(p)}))
    assert f1.resume_case(tmp_path, "input")
    with pytest.raises(RuntimeError, match="E_RESUME_INPUT"):
        f1.resume_case(tmp_path, "changed")
    p.write_text("modified")
    with pytest.raises(RuntimeError, match="E_RESUME_OUTPUT"):
        f1.resume_case(tmp_path, "input")


def test_json_receipt_replacement_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    f1.write_json(path, dict(version=1))
    def interrupted_replace(self, target):
        raise OSError("interrupted before replacement")
    monkeypatch.setattr(f1.Path, "replace", interrupted_replace)
    with pytest.raises(OSError, match="interrupted"):
        f1.write_json(path, dict(version=2))
    assert json.loads(path.read_text()) == dict(version=1)


def auxiliary(name="LONG1", element="C", x=20, seq=101):
    r = f1.gemmi.Residue()
    r.name = name
    r.seqid = f1.gemmi.SeqId(seq, " ")
    r.entity_type = f1.gemmi.EntityType.NonPolymer
    a = f1.gemmi.Atom()
    a.name = "X1"
    a.element = f1.gemmi.Element(element)
    a.pos = f1.gemmi.Position(x, 0, 0)
    r.add_atom(a)
    return r


@pytest.mark.parametrize("name,element,x,linked,omit", [
    ("LONG1", "C", 20, False, True), ("LONG1", "C", 6, False, False),
    ("LONG1", "C", 2, False, False), ("LONG1", "C", 20, True, False),
    ("LONG1", "Zn", 20, False, False), ("HEM", "C", 20, False, False),
    ("HOH", "O", 0, True, True),
])
def test_format_component_uses_frozen_protection(name, element, x, linked, omit):
    xyz = f1.np.asarray([[0., 0., 0.]])
    result = f1.component_decision(auxiliary(name, element, x), xyz, xyz, linked)
    assert (result["action"] == "omit") is omit


def test_removal_objects_are_imported_exactly():
    from lipdock_studio import raw_structure
    assert f1.residue_kind is raw_structure.residue_kind
    assert f1.removal_policy is raw_structure.removal_policy
    assert f1.COFACTORS is raw_structure.COFACTORS
    assert f1.KP.POCKET_KEEP_A == 6.0 and f1.KP.COVALENT_A == 2.0


def test_prepare_uses_crystal_for_both_inputs(tmp_path):
    cmd = f1.prepare_command(tmp_path, tmp_path / "out")
    assert cmd[cmd.index("--ligand") + 1] == str(tmp_path / "crystal_ligand.sdf")
    assert cmd[cmd.index("--box-ligand") + 1] == cmd[cmd.index("--ligand") + 1]


@pytest.mark.parametrize("success,passed", [(44, False), (45, True), (50, True)])
def test_pilot_gate_keeps_failures_in_denominator(success, passed):
    records = [dict(status="OK" if i < success else "E_PREP", wall_s=i + 1) for i in range(50)]
    result = f1.pilot_gate(records)
    assert result["denominator"] == 50 and result["passed"] is passed
    assert result["success_rate"] == success / 50 and result["median_wall_s"] == 25.5


def test_null_reference_guard(tmp_path):
    p = tmp_path / "dock_result.json"
    f1.write_json(p, dict(has_reference=False, poses=[dict(rmsd_ref=None)]))
    assert f1.null_reference_check(p) == dict(all_rmsd_ref_null=True)
    f1.write_json(p, dict(has_reference=True, poses=[dict(rmsd_ref=None)]))
    with pytest.raises(RuntimeError, match="E_DOCK_NULL_UNCONFIRMED"):
        f1.null_reference_check(p)


def test_array_covers_150_tasks_with_40_slots_per_node():
    assert "#SBATCH --array=0-3" in f1.slurm_template()
    assert "#SBATCH --array=0-0" in f1.slurm_template("debug")
    slots = [40 * batch + slot for batch in range(4) for slot in range(40)]
    assert [i for i in slots if i < 150] == list(range(150))


def test_network_guard_is_inherited_by_exec(tmp_path):
    code, _ = f1.offline_process([f1.sys.executable, "-c",
        "import socket,errno;\nfor family in (socket.AF_INET,socket.AF_INET6):\n"
        " try: socket.socket(family); raise AssertionError('network allowed')\n"
        " except PermissionError as e: assert e.errno == errno.EPERM\n"], tmp_path / "guard.log")
    assert code == 0, (tmp_path / "guard.log").read_text()


def altloc_residue(entries):
    r = f1.gemmi.Residue()
    r.name = "ALA"
    r.seqid = f1.gemmi.SeqId(1, " ")
    for name, label, occupancy, element in entries:
        atom = f1.gemmi.Atom()
        atom.name = name
        atom.element = f1.gemmi.Element(element)
        atom.altloc = label or "\x00"
        atom.occ = occupancy
        r.add_atom(atom)
    return r


@pytest.mark.parametrize("entries,chosen,kept", [
    ([("N", "", 1, "N"), ("CA", "A", .4, "C"), ("CA", "B", .6, "C")], "B", ["N", "CA"]),
    ([("CA", "B", .5, "C"), ("CA", "A", .5, "C")], "A", ["CA"]),
    ([("CA", "C", .5, "C"), ("CA", "B", .5, "C")], "B", ["CA"]),
    ([("CA", "A", .7, "C"), ("CA", "B", .4, "C"), ("CB", "B", .4, "C")], "B", ["CA", "CB"]),
])
def test_altloc_uses_exact_project_occupancy_key(entries, chosen, kept):
    raw = altloc_residue(entries)
    clean, receipt = f1.select_altloc(raw, ("A", "1", "ALA"))
    assert receipt["chosen"] == chosen
    assert receipt["available"] == sorted(set(x[1] for x in entries if x[1]))
    assert [a.name for a in clean] == kept
    assert all(a.altloc == "\x00" for a in clean)
    assert len(raw) == len(entries)


def test_altloc_duplicate_names_after_selection_stop():
    raw = altloc_residue([("CA", "", 1, "C"), ("CA", "A", 1, "C")])
    with pytest.raises(ValueError, match="E_ALTLOC_DUPLICATE"):
        f1.select_altloc(raw, ("A", "1", "ALA"))


def test_altloc_omits_hydrogen_as_existing_rule():
    clean, receipt = f1.select_altloc(altloc_residue([("CA", "", 1, "C"), ("H", "", 1, "H")]), ("A", "1", "ALA"))
    assert [a.name for a in clean] == ["CA"] and receipt is None


@pytest.mark.parametrize("code", ["../ALA", "ALA?x=1", "http", "a", "LONG1", ""])
def test_ccd_url_rejects_unapproved_paths(code):
    with pytest.raises(RuntimeError, match="E_CCD_CODE"):
        f1.ccd_url(code)


def test_ccd_url_exact_approved_host_and_pattern():
    assert f1.ccd_url("MSE") == "https://files.rcsb.org/ligands/download/MSE.cif"


def test_ccd_redirect_is_forbidden():
    with pytest.raises(RuntimeError, match="E_CCD_REDIRECT"):
        f1.NoRedirect().redirect_request(None, None, 302, "redirect", {}, "https://another.example/MSE.cif")


@pytest.mark.parametrize("smiles,expected", [("C1CCCCCCC1", False), ("C1CCCCCCCC1", True), ("CCC", False)])
def test_macrocycle_count_uses_same_frozen_ring_rule(smiles, expected):
    assert f1.has_macrocycle(Chem.MolFromSmiles(smiles)) is expected
