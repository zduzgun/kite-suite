"""Plan 6 Görev 5: kite-judge prepare."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from kite_judge import cli, manifest
from kite_judge.prep_user import box_distance
from kitedock import evalkit

ROOT = Path(__file__).resolve().parents[1]
PB_ZIP = ROOT / "data/posebusters_v1/source/posebusters_paper_data.zip"
from conftest import package_runtime, pkg_rt_json  # noqa: E402

need_rt = pytest.mark.skipif(package_runtime() is None, reason="kite-judge çalışma zamanı (ortamlar ve blob deposu) yok")
need_pb = pytest.mark.skipif(not PB_ZIP.exists(), reason="PoseBusters zip yok (yerel veri bağlanmamış)")
PREP_FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "reference_ligand.sdf")


@pytest.fixture
def files(tmp_path):
    p, l = tmp_path / "p.pdb", tmp_path / "l.sdf"
    p.write_text("END\n", encoding="utf-8")
    l.write_text("\n$$$$\n", encoding="utf-8")
    return p, l


def _empty_or_missing(d):
    return not d.exists() or not any(d.iterdir())


def test_prepare_box_required_exit2(tmp_path, files):
    assert cli.main(["prepare", "--protein", str(files[0]), "--ligand", str(files[1]), "--out", str(tmp_path / "o")]) == 2
    assert _empty_or_missing(tmp_path / "o")


def test_prepare_both_box_options_exit2(tmp_path, files):
    assert cli.main(["prepare", "--protein", str(files[0]), "--ligand", str(files[1]), "--box-ligand", str(files[1]),
                     "--center", "0", "0", "0", "--size", "20", "20", "20", "--out", str(tmp_path / "o")]) == 2
    assert _empty_or_missing(tmp_path / "o")


@pytest.mark.parametrize("size", [["20", "0", "20"], ["20", "-1", "20"]])
def test_prepare_size_nonpositive_exit2(tmp_path, files, size):
    assert cli.main(["prepare", "--protein", str(files[0]), "--ligand", str(files[1]), "--center", "0", "0", "0",
                     "--size", *size, "--out", str(tmp_path / "o")]) == 2
    assert _empty_or_missing(tmp_path / "o")


def test_prepare_missing_file_exit2(tmp_path, files):
    assert cli.main(["prepare", "--protein", str(tmp_path / "yok.pdb"), "--ligand", str(files[1]), "--box-ligand", str(files[1]),
                     "--out", str(tmp_path / "o")]) == 2
    assert _empty_or_missing(tmp_path / "o")


def test_box_distance():
    d = box_distance(np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 9.0, 0.0]]), [0, 0, 0], [10, 10, 10])
    assert np.allclose(d, [0.0, 3.0, np.hypot(3.0, 4.0)])


def _rt(tmp_path):
    return pkg_rt_json(tmp_path, cache_root=tmp_path / "cache")


def _pb(ident, dest):
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(PB_ZIP) as z:
        for suf in ("protein.pdb", "ligand.sdf"):
            (dest / f"{ident}_{suf}").write_bytes(z.read(f"posebusters_benchmark_set/{ident}/{ident}_{suf}"))
            out.append(dest / f"{ident}_{suf}")
    return out


def _ref():
    return json.loads((ROOT / "package/assets/prep_reference.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.slow
@need_rt
@need_pb
def test_prepare_user_equals_judge_on_dev(tmp_path):
    ref = _ref()
    for ident in sorted(evalkit.load_ids("tune"))[:2]:
        prot, lig = _pb(ident, tmp_path / "src")
        out = tmp_path / ident
        rtdir = tmp_path / f"rt_{ident}"
        rtdir.mkdir()
        assert cli.main(["prepare", "--protein", str(prot), "--ligand", str(lig), "--box-ligand", str(lig), "--out", str(out),
                         "--runtime", str(_rt(rtdir))]) == 0
        for n in PREP_FILES:
            assert manifest.sha256_file(out / "prepared" / n) == ref[ident]["files"][n], (ident, n)
        prep = json.loads((out / "prepared/prep.json").read_text(encoding="utf-8"))
        assert prep["validated"] is True and prep["reference_graph_matches"] is True and prep["box_mode"] == "ligand"
        assert json.loads((out / "prepared/box.json").read_text(encoding="utf-8")) == ref[ident]["box"]
        assert json.loads((out / "run.json").read_text(encoding="utf-8"))["exit_code"] == 0


@pytest.mark.slow
@need_rt
@need_pb
def test_prepare_explicit_box_validated_false(tmp_path):
    ident = sorted(evalkit.load_ids("tune"))[0]
    prot, lig = _pb(ident, tmp_path / "src")
    box = _ref()[ident]["box"]
    out = tmp_path / "o"
    assert cli.main(["prepare", "--protein", str(prot), "--ligand", str(lig), "--center", *map(str, box["center_A"]),
                     "--size", *map(str, box["size_A"]), "--out", str(out), "--runtime", str(_rt(tmp_path))]) == 0
    prep = json.loads((out / "prepared/prep.json").read_text(encoding="utf-8"))
    assert prep["validated"] is False and prep["box_mode"] == "explicit"
    assert not (out / "prepared/reference_ligand.sdf").exists()
    assert json.loads((out / "prepared/box.json").read_text(encoding="utf-8")) == box


def _sdf(path, smiles_list, three_d=False):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    w = Chem.SDWriter(str(path))
    for s in smiles_list:
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        if three_d:
            AllChem.EmbedMolecule(m, randomSeed=1)
        else:
            AllChem.Compute2DCoords(m)
        w.write(m)
    w.close()
    return path


@pytest.mark.slow
@need_rt
@need_pb
def test_prepare_unassigned_stereo_exit3(tmp_path):
    ident = sorted(evalkit.load_ids("tune"))[0]
    prot, _ = _pb(ident, tmp_path / "src")
    box = _ref()[ident]["box"]
    lig = _sdf(tmp_path / "ala.sdf", ["CC(N)C(=O)O"])                            # kiral merkez, stereo yok, 2B
    out = tmp_path / "o"
    assert cli.main(["prepare", "--protein", str(prot), "--ligand", str(lig), "--center", *map(str, box["center_A"]),
                     "--size", *map(str, box["size_A"]), "--out", str(out), "--runtime", str(_rt(tmp_path))]) == 3
    prep = json.loads((out / "prepared/prep.json").read_text(encoding="utf-8"))
    assert prep["status"] == "failed" and "E_STEREO" in prep["reason"]


@pytest.mark.slow
@need_rt
@need_pb
def test_prepare_multimol_sdf_exit3(tmp_path):
    ident = sorted(evalkit.load_ids("tune"))[0]
    prot, _ = _pb(ident, tmp_path / "src")
    box = _ref()[ident]["box"]
    lig = _sdf(tmp_path / "two.sdf", ["CCO", "CCN"])
    out = tmp_path / "o"
    assert cli.main(["prepare", "--protein", str(prot), "--ligand", str(lig), "--center", *map(str, box["center_A"]),
                     "--size", *map(str, box["size_A"]), "--out", str(out), "--runtime", str(_rt(tmp_path))]) == 3
    prep = json.loads((out / "prepared/prep.json").read_text(encoding="utf-8"))
    assert prep["status"] == "failed" and "E_INPUT" in prep["reason"]
