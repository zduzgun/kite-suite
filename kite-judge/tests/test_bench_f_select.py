"""Synthetic BENCH_F selection tests; no docking, score or RMSD calls."""
import copy
import gzip
import json
from collections import Counter
from pathlib import Path

import pytest
from rdkit import Chem
from bench_f import select as S

SMILES = "CC(=O)Nc1ccccc1"


def component():
    return dict(chem_comp=dict(id="ABC", formula_weight=200, formula="C8 H10 N O"),
                rcsb_chem_comp_descriptor=dict(SMILES=SMILES, SMILES_stereo=SMILES))


def instance():
    return dict(rcsb_id="ABCD.B", rcsb_nonpolymer_struct_conn=None,
                rcsb_nonpolymer_instance_validation_score=[dict(RSCC=0.90, completeness=1.0, alt_id=None, RSR=0.1)])


def entry():
    return dict(exptl=[dict(method="X-RAY DIFFRACTION")],
                rcsb_accession_info=dict(initial_release_date="2023-06-01T00:00:00Z"),
                rcsb_entry_info=dict(resolution_combined=[2.5]), refine=[dict(ls_R_factor_R_free=0.30)])


@pytest.mark.parametrize("key,value,expected", [
    ("method", "ELECTRON MICROSCOPY", "method"), ("date", "2023-05-31", "release_date"),
    ("date", "2026-10-01", "release_date"), ("date", "2026-09-30", None),
    ("resolution", 2.50001, "resolution"), ("resolution", 2.5, None),
    ("r_free", 0.30001, "r_free"), ("r_free", 0.30, None),
])
def test_structure_rules(key, value, expected):
    row = entry()
    if key == "method":
        row["exptl"][0]["method"] = value
    elif key == "date":
        row["rcsb_accession_info"]["initial_release_date"] = value
    elif key == "resolution":
        row["rcsb_entry_info"]["resolution_combined"] = [value]
    else:
        row["refine"][0]["ls_R_factor_R_free"] = value
    assert S.structure_reason(row) == expected


@pytest.mark.parametrize("weight,expected", [(199.99, "formula_weight"), (200, None), (800, None), (800.01, "formula_weight"), (None, "formula_weight")])
def test_weight_bounds(weight, expected):
    comp = component()
    comp["chem_comp"]["formula_weight"] = weight
    assert S.instance_reason(comp, instance(), set(), set(), {"ABC"}) == expected


@pytest.mark.parametrize("formula,expected", [("C85 H100", None), ("C86 H100", "heavy_atoms"),
    ("C8 B O", "elements"), ("C8 H10 Na", "elements"), ("C H N O S P F Cl Br I", None),
    ("C8 H10 (N O)", "formula_unparseable"), ("C8 H10 N O +", None)])
def test_formula_rules(formula, expected):
    comp = component()
    comp["chem_comp"]["formula"] = formula
    assert S.instance_reason(comp, instance(), set(), set(), {"ABC"}) == expected


@pytest.mark.parametrize("key,value,expected", [("RSCC", 0.89999, "rscc"), ("RSCC", None, "rscc"),
    ("completeness", 0.99999, "incomplete"), ("alt_id", "A", "alternate_location"), ("alt_id", "", "alternate_location")])
def test_validation_rules(key, value, expected):
    ins = instance()
    ins["rcsb_nonpolymer_instance_validation_score"][0][key] = value
    assert S.instance_reason(component(), ins, set(), set(), {"ABC"}) == expected


def test_missing_validation_and_unparseable_stereo():
    ins = instance()
    ins["rcsb_nonpolymer_instance_validation_score"] = None
    assert S.instance_reason(component(), ins, set(), set(), {"ABC"}) == "validation_missing"
    comp = component()
    comp["rcsb_chem_comp_descriptor"]["SMILES_stereo"] = "broken_smiles"
    assert S.instance_reason(comp, instance(), set(), set(), {"ABC"}) == "stereo_smiles"


@pytest.mark.parametrize("partner,kind,expected", [("ALA", "COVALE", "covalent_polymer"),
    ("OTHER", "covale", None), ("ALA", "metalc", None)])
def test_covalent_polymer(partner, kind, expected):
    ins = instance()
    ins["rcsb_nonpolymer_struct_conn"] = [dict(connect_type=kind, connect_partner=[dict(label_comp_id=partner)])]
    assert S.instance_reason(component(), ins, set(), set(), {"ABC", "OTHER"}) == expected


@pytest.mark.parametrize("smiles,ion", [("[Na+]", True), ("[I-]", True), ("[Zn+2]", True),
    ("[C]", False), ("O", False), ("[N]", False), ("[Se]", False), ("CC", False)])
def test_plinder_ion(smiles, ion):
    assert S.is_single_atom_or_ion(Chem.MolFromSmiles(smiles)) is ion


def test_artifact_precedence_synonyms_and_dummy_composites():
    assert S.proper_reason("NA", "[Na+]", {"NA"}, {"[Na+]"}) == "ion"
    assert S.proper_reason("ABC", SMILES, {"ABC"}, set()) == "artifact_code"
    assert S.proper_reason("NEW", SMILES, set(), {S.canonical(SMILES)}) == "artifact_smiles"
    assert S.proper_reason("ABC-UNL", SMILES, set(), set()) == "dummy_code"
    assert S.proper_reason("ABC", "CO", set(), set()) == "excluded_mol"
    assert S.proper_reason("ABC", SMILES, set(), set()) is None


@pytest.mark.parametrize("smiles,excluded", [("not_a_smiles", True), ("C", True), ("NNNNNN", True),
    ("CCCC", True), ("CCCCC", False), ("C" * 14, False), ("C" * 15, True),
    ("[NH3+]CC[NH3+].[NH4+].[NH4+].[NH4+].[NH4+]", False),
    ("[NH3+]CC[NH3+].[NH4+].[NH4+].[NH4+].[NH4+].[NH4+]", True)])
def test_plinder_molecular_rules(smiles, excluded):
    assert S.is_excluded_mol(smiles) is excluded


def test_exact_port_matches_published_functions():
    """Compile only the four trusted, inspected pure molecular functions."""
    import ast
    import logging
    path = S.ROOT / "artifacts/20261010T093951Z_bench_f_select/sources_v2/ligand_utils.py"
    tree = ast.parse(path.read_text())
    names = {"lig_has_dummies", "is_single_atom_or_ion", "is_excluded_mol", "get_len_of_longest_linear_hydrocarbon_linker"}
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in funcs:
        node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + funcs, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = dict(Chem=Chem, LOG=logging.getLogger(__name__))
    exec(compile(module, str(path), "exec"), ns)
    for smiles in (SMILES, "C" * 14, "C" * 15, "[Na+]", "O", "bad", "CCCCC", "C1CCCCC1"):
        assert S.is_excluded_mol(smiles) == ns["is_excluded_mol"](smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            assert S.is_single_atom_or_ion(mol) == ns["is_single_atom_or_ion"](mol)
    for code in ("ABC", "UNX", "ABC-GLX", "N", "ABC-UNL"):
        assert S.lig_has_dummies(code) == ns["lig_has_dummies"](code)


def snippet(other="", ligand_chain="B", protein_x=1):
    header = """data_test
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
3 non-polymer
4 water
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code_can
1 'polypeptide(L)' AAAAAAAAAAAAAAAAAAAA
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
C 3
W 4
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
"""
    atoms = [f"ATOM C CA . ALA A 1 1 1 A {protein_x} 0 0 1"]
    atoms += [f"HETATM C C{i} . ABC {ligand_chain} 2 . 1 B 0 {i * 0.1} 0 1" for i in range(5)]
    atoms += ["HETATM H H1 . ABC B 2 . 1 B 0 0 0 1", "HETATM O O . HOH W 4 . 1 W 0 0 0 1"]
    if other:
        atoms += [other]
    return header + "\n".join(atoms) + "\n"


def geometry_row():
    cand = dict(pdb_id="ABCD", instance_id="ABCD.B", asym_id="B", component_id="ABC", formula="C5 H12",
                RSCC=0.9, RSR=0.1, SMILES="CCCCC", SMILES_stereo="CCCCC", binding_affinity=[])
    return dict(pdb_id="ABCD", candidates=[cand], resolution=2.5, R_free=0.3,
                release_date="2024-01-01", components=[], files={})


@pytest.mark.parametrize("other,expected,ions", [("", None, 0),
    ("HETATM I I . I C 3 . 1 C 1 0 0 1", None, 1),
    ("HETATM C C . ONE C 3 . 1 C 1 0 0 1", "other_nonpolymer_clash", 0),
    ("HETATM C C . ONE C 3 . 1 C 4 0 0 1", "other_nonpolymer_clash", 0),
    ("HETATM C C . ONE C 3 . 1 C 4.001 0 0 1", None, 0)])
def test_geometry_water_ions_artifacts_and_boundary(other, expected, ions):
    assembly = S.parse_assembly(snippet(other))
    row, reasons = S.geometry_entry(geometry_row(), assembly, assembly)
    if expected:
        assert row is None and reasons[expected] == 1
    else:
        assert row["contacts"] == 1 and row["nearby_ion_count"] == ions
        assert row["pocket_chain_sequence"] == "A" * 20


def test_geometry_absent_contacts_completeness_and_copies():
    asymmetric = S.parse_assembly(snippet())
    absent = copy.deepcopy(asymmetric)
    absent["molecules"] = {}
    assert S.geometry_entry(geometry_row(), absent, asymmetric)[1]["not_in_assembly1"] == 1
    remote = S.parse_assembly(snippet(protein_x=20))
    assert S.geometry_entry(geometry_row(), remote, asymmetric)[1]["no_protein_contacts"] == 1
    copy_assembly = S.parse_assembly(snippet(ligand_chain="B-2"))
    assert S.geometry_entry(geometry_row(), copy_assembly, asymmetric)[0]["assembly_copy_id"].startswith("B-2")
    incomplete = copy.deepcopy(asymmetric)
    molecule = next(iter(incomplete["molecules"].values()))
    molecule["atom_ids"].pop()
    assert S.geometry_entry(geometry_row(), incomplete, asymmetric)[1]["incomplete_coordinates"] == 1


def test_geometry_polymer_covalence_and_alternate_location():
    assembly = S.parse_assembly(snippet())
    assembly["connections"] = [dict(conn_type_id="covale", ptnr1_label_asym_id="B", ptnr2_label_asym_id="A")]
    assert S.geometry_entry(geometry_row(), assembly, assembly)[1]["covalent_polymer_coordinates"] == 1
    assembly["connections"] = []
    next(iter(assembly["molecules"].values()))["alt_ids"][0] = "A"
    assert S.geometry_entry(geometry_row(), assembly, assembly)[1]["alternate_location_coordinates"] == 1


def test_ligand_choice_all_tie_breakers():
    base = dict(contacts=10, RSCC=0.95, RSR=0.1, instance_id="PDB.B")
    contenders = [dict(base, contacts=9), dict(base, RSCC=0.94), dict(base, RSR=0.2), dict(base, instance_id="PDB.C"), base]
    assert S.ligand_choice(contenders) == base
    assert S.ligand_choice([dict(base, RSR=None), dict(base, RSR=0.99)])["RSR"] == 0.99


def test_cluster_cap_diversity_resolution_and_order():
    smiles = ["CC(=O)Nc1ccccc1", "c1ccncc1", "CCN(CC)CC", "C1CCCCC1", "CC(=O)Nc1ccccc1"]
    rows = [dict(pdb_id=f"X{i}", resolution=1 + i / 10, SMILES_stereo=smi) for i, smi in enumerate(smiles)]
    chosen, reasons = S.cluster_select(list(reversed(rows)), {r["pdb_id"]: "cluster" for r in rows})
    assert [r["pdb_id"] for r in chosen] == ["X0", "X1", "X2"]
    assert reasons["cluster_cap"] == 2
    duplicate_rows = [rows[0], dict(rows[4], resolution=1.01)]
    chosen, reasons = S.cluster_select(duplicate_rows, {"X0": "cluster", "X4": "cluster"})
    assert len(chosen) == 1 and reasons["cluster_ligand_similarity"] == 1


@pytest.mark.parametrize("identity,tanimoto,expected", [(0.29999, 1.0, "new_target"),
    (0.30, 0.69999, "known_target_new_ligand"), (0.30, 0.70, "similar"), (0.9, 0.8, "similar")])
def test_stratum_boundaries(identity, tanimoto, expected):
    assert S.classify_stratum(identity, tanimoto) == expected


@pytest.mark.parametrize("reference,ident,reason,expected", [
    *(('pdbbind', i, 'unreadable_ligand', True) for i in ('1lvk', '2pll', '3vjs', '3vjt', '4hrd')),
    ('pdbbind', 'abcd', 'unreadable_ligand', False),
    ('posebusters', '1lvk', 'unreadable_ligand', False),
    ('pdbbind', '1lvk', 'fingerprint_error', False),
])
def test_missing_reference_reader_outcomes_are_limited(reference, ident, reason, expected):
    assert S.permitted_missing_fingerprint(dict(reference=reference, id=ident, reason=reason)) == expected


def test_sequence_matches_keep_all_references_and_exact_boundary(tmp_path):
    path = tmp_path / 'hits.tsv'
    path.write_text('ABCD\tpdbbind_1lvk_A\t0.30\nABCD\tpdbbind_1lvk_B\t0.40\n'
                    'ABCD\tpdbbind_2pll_A\t0.29999\nABCD\tpdbbind_other_A\t0.90\n'
                    'EFGH\tpdbbind_3vjs_A\t0.30\nEFGH\tpb_4hrd_A\t0.80\n')
    identities, matches = S.alignment_identities(path)
    assert identities == {'ABCD': 0.90, 'EFGH': 0.80}
    assert matches == {'ABCD': {'1lvk': 0.40}, 'EFGH': {'3vjs': 0.30}}
    assert S.classify_stratum(identities['ABCD'], 0.2) == 'known_target_new_ligand'


def test_search_query_exact_bounds_and_pagination():
    query = S.search_query(10000)
    assert query["request_options"]["paginate"] == {"start": 10000, "rows": 10000}
    nodes = {n["parameters"]["attribute"]: n["parameters"] for n in query["query"]["nodes"]}
    assert nodes["rcsb_accession_info.initial_release_date"]["value"] == dict(
        **{"from": "2023-06-01", "to": "2026-09-30"}, include_lower=True, include_upper=True)
    assert nodes["refine.ls_R_factor_R_free"]["value"] == 0.30


def test_network_guard_and_api_resume(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="Unauthorized"):
        S.request("https://github.com/not-allowed")
    calls = []
    def fake(url, payload=None):
        calls.append(url)
        return b'{"ok":true}'
    monkeypatch.setattr(S, "request", fake)
    assert S.api_json(tmp_path, "batch", "https://data.rcsb.org/graphql") == {"ok": True}
    assert S.api_json(tmp_path, "batch", "https://data.rcsb.org/graphql") == {"ok": True}
    assert len(calls) == 1
    (tmp_path / "api/batch.json.gz").write_bytes(gzip.compress(b'{}'))
    with pytest.raises(RuntimeError, match="Unverified"):
        S.api_json(tmp_path, "batch", "https://data.rcsb.org/graphql")


@pytest.mark.parametrize("total,new,expected", [(999, 200, "FAIL"), (1000, 199, "FAIL"), (1000, 200, "PASS"), (1001, 201, "PASS")])
def test_f0_gate_fixed_boundaries(total, new, expected):
    assert S.gate_verdict(total, new) == expected


def test_filter_entry_choice_counts_and_affinity_annotations(tmp_path, monkeypatch):
    row = entry()
    row["rcsb_id"] = "ABCD"
    row["rcsb_binding_affinity"] = [dict(comp_id="ABC", type="Kd", value=5, unit="nM", provenance_code="BindingDB")]
    ins = instance()
    ins["rcsb_nonpolymer_instance_validation_score"][0].update(is_subject_of_investigation="N", ranking_model_fit=0.0, RSR=0.9)
    row["nonpolymer_entities"] = [dict(nonpolymer_comp=component(),
        rcsb_nonpolymer_entity_container_identifiers=dict(nonpolymer_comp_id="ABC"), nonpolymer_entity_instances=[ins])]
    S.write_rows(tmp_path / "meta.jsonl", [row])
    monkeypatch.setattr(S, "artifact_references", lambda study: (set(), set()))
    S.stage_filter(tmp_path)
    candidate = S.read_rows(tmp_path / "filter.jsonl")[0]["candidates"][0]
    assert candidate["binding_affinity"] == row["rcsb_binding_affinity"]
    assert candidate["validation"]["ranking_model_fit"] == 0.0
    assert S.read_json(tmp_path / "summary_filter.json")["instances_out"] == 1


def test_finalize_empty_retains_failed_gate_and_file_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DATA", tmp_path / "data")
    monkeypatch.setattr(S, "ROOT", tmp_path)
    S.write_rows(tmp_path / "strata.jsonl", [])
    for stage in S.STAGES[:-1]:
        S.write_json(tmp_path / f"summary_{stage}.json", dict(in_count=0, out_count=0))
    S.write_json(tmp_path / "protocol_freeze.json", dict(test_protocol=True))
    S.write_json(tmp_path / "reference_receipt.json", dict(missing_fingerprints=[]))
    S.stage_finalize(tmp_path)
    summary = S.read_json(tmp_path / "summary.json")
    assert summary["F0"] == "FAIL" and summary["strata"]["new_target"] == 0
    assert summary["selected_ids_sha256"] == S.sha(S.DATA / "selected_ids.txt")
    assert summary["selected_jsonl_sha256"] == S.sha(S.DATA / "selected.jsonl")


def test_finalize_missing_reference_matches_are_annotations_only(tmp_path, monkeypatch):
    monkeypatch.setattr(S, 'DATA', tmp_path / 'data')
    monkeypatch.setattr(S, 'ROOT', tmp_path)
    row = dict(pdb_id='ABCD', instance_id='ABCD.B', component_id='ABC', release_date='2024-01-01',
               files={}, stratum='known_target_new_ligand', binding_affinity=[],
               missing_reference_fp_matches={'1lvk': 0.30})
    S.write_rows(tmp_path / 'strata.jsonl', [row, dict(row, pdb_id='EFGH', missing_reference_fp_matches={})])
    for stage in S.STAGES[:-1]:
        S.write_json(tmp_path / f'summary_{stage}.json', dict(in_count=2, out_count=2))
    S.write_json(tmp_path / 'protocol_freeze.json', dict(test_protocol=True))
    S.write_json(tmp_path / 'reference_receipt.json', dict(missing_fingerprints=[{'id': '1lvk'}]))
    S.stage_finalize(tmp_path)
    summary = S.read_json(tmp_path / 'summary.json')
    assert summary['n_selected'] == 2 and summary['strata']['known_target_new_ligand'] == 2
    assert summary['missing_reference_fp_sequence_matches']['pdb_ids'] == ['ABCD']
    assert summary['missing_reference_fp_sequence_matches']['per_reference_count'] == {'1lvk': 1}
    assert (S.DATA / 'missing_reference_fp_matches_ids.txt').read_text() == 'ABCD\n'
    assert S.read_rows(S.DATA / 'missing_reference_fp_matches.jsonl') == [
        dict(pdb_id='ABCD', reference_max_identities={'1lvk': 0.30})]
