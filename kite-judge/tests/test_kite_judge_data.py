"""Plan 5 Görev 2: PDBbind süzgeci ve katmanlı örnekleme (kite_judge_data)."""
import subprocess

import pytest
from rdkit import Chem

import kite_judge_data as D
from kitedock.errors import KiteError

INDEX = """# ==============================================================================
# List of the protein-ligand complexes in the PDBbind refined set v.2020
# ==============================================================================
2tpi  2.10  1982  -logKd/Ki=?  Kd=0.1uM     // 2tpi.pdf (ILE-VAL)
3zzf  2.20  2012  0.40  Ki=400mM      // 3zzf.pdf (NLG) incomplete ligand structure
1a1e  NMR   1997  5.00  Kd=10uM       // 1a1e.pdf (ABC) Covalent complex
"""


def test_parse_index_note_lowercase(tmp_path):
    p = tmp_path / "INDEX.lst"
    p.write_text(INDEX, encoding="utf-8")
    idx = D.parse_index(p)
    assert set(idx) == {"2tpi", "3zzf", "1a1e"}
    assert idx["2tpi"] == dict(resolution=2.10, year=1982, note="2tpi.pdf (ile-val)")
    assert idx["3zzf"]["note"].endswith("incomplete ligand structure") and idx["3zzf"]["resolution"] == 2.2
    assert idx["1a1e"]["resolution"] is None and "covalent" in idx["1a1e"]["note"]


def test_filter_excludes_pb_id_case_insensitive():
    assert D.pb_id_set(["7NLL_RBV", "5SAK_ZRY"]) == {"7nll", "5sak"}
    assert D.step1_reason("7nll", {"7nll"}) == "posebusters id"
    assert D.step1_reason("1abc", {"7nll"}) is None


PDB = """ATOM      1  N   MET A   1      10.000  10.000  10.000  1.00  0.00           N
ATOM      2  CA  MET A   1      11.000  10.000  10.000  1.00  0.00           C
ATOM      3  CA  GLY A   2      12.000  10.000  10.000  1.00  0.00           C
ATOM      4  CA AALA A   3      13.000  10.000  10.000  0.50  0.00           C
ATOM      5  CA BALA A   3      13.100  10.000  10.000  0.50  0.00           C
ATOM      6  CA  MSE A   4      14.000  10.000  10.000  1.00  0.00           C
ATOM      7  CA  GLY B   1      20.000  10.000  10.000  1.00  0.00           C
"""


def test_chain_sequences_ca_based(tmp_path):
    p = tmp_path / "x.pdb"
    p.write_text(PDB, encoding="utf-8")
    assert D.chain_sequences(p, min_len=1) == [("A", "MGAX"), ("B", "G")]
    assert D.chain_sequences(p, min_len=2) == [("A", "MGAX")]


def test_write_fasta(tmp_path):
    p = tmp_path / "a.fa"
    D.write_fasta([("1abc_A", "MGA"), ("1abc_B", "GG")], p)
    assert p.read_text(encoding="utf-8") == ">1abc_A\nMGA\n>1abc_B\nGG\n"


def test_mmseqs_nonzero_exit_raises(tmp_path, monkeypatch):
    def fake(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "boom")
    monkeypatch.setattr(D.subprocess, "run", fake)
    (tmp_path / "q.fa").write_text(">a_A\nMGA\n", encoding="utf-8")
    (tmp_path / "t.fa").write_text(">b_A\nMGA\n", encoding="utf-8")
    with pytest.raises(KiteError) as e:
        D.mmseqs_search(tmp_path / "q.fa", tmp_path / "t.fa", tmp_path / "w")
    assert e.value.code == "E_MMSEQS"


def test_mmseqs_empty_m8_ok(tmp_path, monkeypatch):
    def fake(cmd, **kw):
        out = cmd[cmd.index("easy-search") + 3]
        open(out, "w").close()
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(D.subprocess, "run", fake)
    (tmp_path / "q.fa").write_text(">a_A\nMGA\n", encoding="utf-8")
    (tmp_path / "t.fa").write_text(">b_A\nMGA\n", encoding="utf-8")
    assert D.mmseqs_search(tmp_path / "q.fa", tmp_path / "t.fa", tmp_path / "w") == set()


def test_mmseqs_search_hits_to_complex_ids(tmp_path, monkeypatch):
    def fake(cmd, **kw):
        out = cmd[cmd.index("easy-search") + 3]
        open(out, "w").write("1abc_A\t7NLL_RBV_A\t0.9\t100\n1abc_B\t5SAK_ZRY_A\t0.5\t80\n2def_A\t5SAK_ZRY_A\t0.4\t60\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(D.subprocess, "run", fake)
    (tmp_path / "q.fa").write_text(">1abc_A\nMGA\n", encoding="utf-8")
    (tmp_path / "t.fa").write_text(">x\nMGA\n", encoding="utf-8")
    assert D.mmseqs_search(tmp_path / "q.fa", tmp_path / "t.fa", tmp_path / "w") == {"1abc", "2def"}


def test_mmseqs_search_args(tmp_path, monkeypatch):
    seen = {}
    def fake(cmd, **kw):
        seen["cmd"] = cmd
        open(cmd[cmd.index("easy-search") + 3], "w").close()
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(D.subprocess, "run", fake)
    (tmp_path / "q.fa").write_text(">a_A\nMGA\n", encoding="utf-8")
    (tmp_path / "t.fa").write_text(">x\nMGA\n", encoding="utf-8")
    D.mmseqs_search(tmp_path / "q.fa", tmp_path / "t.fa", tmp_path / "w", threads=4)
    c = seen["cmd"]
    assert c[0] == str(D.MMSEQS) and c[1] == "easy-search"
    for flag, val in (("--min-seq-id", "0.3"), ("-c", "0.5"), ("--cov-mode", "0"), ("--threads", "4")):
        assert c[c.index(flag) + 1] == val


def test_complex_groups_union():
    clu = {"A_1": "c1", "B_1": "c1", "B_2": "c2", "C_1": "c2", "D_1": "c3"}
    g = D.complex_groups(clu)
    assert g["A"] == g["B"] == g["C"] and g["D"] != g["A"]
    assert set(g) == {"A", "B", "C", "D"}


def _sdf(tmp_path, smiles, name="m"):
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=1)
    p = tmp_path / f"{name}.sdf"
    w = Chem.SDWriter(str(p)); w.write(m); w.close()
    return p


def test_ligand_gate_peptide_rejected(tmp_path):
    ok, why = D.ligand_gate(_sdf(tmp_path, "C[C@H](N)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)O"))
    assert not ok and why == "peptide"


def test_ligand_gate_heavy_bounds(tmp_path):
    assert D.ligand_gate(_sdf(tmp_path, "CCCCO", "a"))[1] == "heavy_atoms 5"
    assert D.ligand_gate(_sdf(tmp_path, "CCCCCO", "b"))[0]
    assert D.ligand_gate(_sdf(tmp_path, "C" * 60, "c"))[0]
    assert D.ligand_gate(_sdf(tmp_path, "C" * 61, "d"))[1] == "heavy_atoms 61"


def test_ligand_gate_unassigned_stereo_and_fragments(tmp_path):
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("CC(N)C(=O)O"))
    AllChem.Compute2DCoords(m)                      # düzlemsel koordinat: 3B'den stereo atanamaz
    p = tmp_path / "u.sdf"
    w = Chem.SDWriter(str(p)); w.write(m); w.close()
    assert D.ligand_gate(p)[1].startswith("unassigned_stereo")
    assert D.ligand_gate(_sdf(tmp_path, "CCCCCC.CCCCCC", "f"))[1] == "fragments 2"
    assert D.ligand_gate(tmp_path / "yok.sdf")[1] == "unreadable"


def test_strata_labels():
    assert D.stratum(6, 0) == "h6-20_r0-4" and D.stratum(21, 5) == "h21-35_r5-9" and D.stratum(60, 10) == "h36-60_r10+"
    assert D.stratum(20, 4) == "h6-20_r0-4" and D.stratum(36, 9) == "h36-60_r5-9"
    assert len(D.STRATA) == 9


def test_sample_proportional_and_deterministic():
    kept = [dict(id=f"a{i}", stratum="h6-20_r0-4") for i in range(100)]
    kept += [dict(id=f"b{i}", stratum="h21-35_r5-9") for i in range(100)]
    kept += [dict(id=f"c{i}", stratum="h36-60_r10+") for i in range(3)]
    frac = {"h6-20_r0-4": 0.5, "h21-35_r5-9": 0.3, "h36-60_r10+": 0.2}
    s1 = D.sample(kept, 20, 1, frac)
    assert s1 == D.sample(kept, 20, 1, frac) and len(s1) == 20 and len(set(s1)) == 20
    n = {k: sum(1 for i in s1 if i.startswith(k)) for k in "abc"}
    assert n["c"] == 3 and n["a"] + n["b"] == 17 and n["a"] >= 10
    assert set(s1) <= {r["id"] for r in kept}


def test_sample_all_when_n_exceeds():
    kept = [dict(id=f"a{i}", stratum="h6-20_r0-4") for i in range(5)]
    assert sorted(D.sample(kept, 10, 1, {"h6-20_r0-4": 1.0})) == [f"a{i}" for i in range(5)]


def test_exclusion_row():
    assert D.exclusion("1abc", 2, "seq_identity") == dict(id="1abc", step=2, reason="seq_identity")


def test_tanimoto_max():
    gen = D.fp_generator()
    a = D.fingerprint(gen, Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O")))
    fps = [D.fingerprint(gen, Chem.MolFromSmiles(s)) for s in ("c1ccccc1O", "CCCC")]
    assert D.tanimoto_max(a, fps) == 1.0 and D.tanimoto_max(a, []) == 0.0


def test_index_note_peptide_nmer():
    assert D.PEPTIDE_NOTE.search("2tpi.pdf (2-mer)") and not D.PEPTIDE_NOTE.search("x.pdf (primer)")
    assert D.index_note_reason("5tln.pdf (ban) incomplete ligand structure") == "incomplete ligand structure"
    assert D.index_note_reason("1a1e.pdf (abc) covalent complex") == "covalent"
    assert D.index_note_reason("2tpi.pdf (12-mer)") == "peptide n-mer" and D.index_note_reason("x.pdf (abc)") is None
