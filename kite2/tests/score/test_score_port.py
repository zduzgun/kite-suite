"""Plan 3B Görev 1: ChemPLP'nin KITE2'ye taşınması (boltz_venv; numba Boltz bağımlılığı).

Kopyalanan modüller KITE kaynağıyla bayt olarak aynıdır; sayısal eşdeğerlik ayrı süreçte KITE paketiyle sınanır
(iki paketin Numba önbellek ayarları birbirine karışmasın diye). Kristal ligand yalnız duman testinde, teknik
denetim için okunur.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "legacy_kite" / "src" / "kitedock"
PORT = ROOT / "src" / "kite2" / "score"
CASES = ROOT / "data" / "bench_f" / "inputs"
DEV_CASES = ("10QH", "8BHG", "9DM6")  # dev vakaları (ayar alt kümesinden; 10QH ve 9DM6 cepte metal içerir)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_copied_modules_are_byte_identical():
    copied = sorted(p.name for p in PORT.glob("*.py") if p.name not in ("__init__.py", "rescore.py"))
    assert len(copied) == 16
    for name in copied:
        assert _sha(PORT / name) == _sha(LEGACY / name), name
    for p in (LEGACY / "data").glob("*.json"):
        assert _sha(PORT / "data" / p.name) == _sha(p), p.name


def test_dev_cases_are_dev():
    dev = set((ROOT / "splits" / "dev_ids.txt").read_text().split())
    assert set(DEV_CASES) <= dev


_SCRIPT = r"""
import json, os, sys
import numpy as np
pkg = sys.argv[1]
case = sys.argv[2]
if pkg == "legacy":
    sys.path.insert(0, sys.argv[3])
    from kitedock import params as P
    from kitedock.fastexact import ExactFastScorer
    from kitedock.fastlocal import refine_pose_exact
    from kitedock.fastpose import PoseBuilder
    from kitedock.ligand import Ligand
    from kitedock.receptor import Receptor
else:
    from kite2.score import params as P
    from kite2.score.fastexact import ExactFastScorer
    from kite2.score.fastlocal import refine_pose_exact
    from kite2.score.fastpose import PoseBuilder
    from kite2.score.ligand import Ligand
    from kite2.score.receptor import Receptor
d = os.path.join(case, "docking_girdileri")
lig = Ligand.from_files(os.path.join(d, "query.sdf"), os.path.join(d, "query.pdbqt"))
rec = Receptor.from_pdbqt(os.path.join(d, "receptor.pdbqt"))
box = json.load(open(os.path.join(d, "box.json")))
sc = ExactFastScorer(rec, lig, box, weights=P.M5, torsion="mmff")
b = PoseBuilder(lig)
c = np.asarray(box["center_A"])
rng = np.random.default_rng(7)
out = []
for k in range(3):
    rv, tr = rng.normal(0, 0.6, 3), c - lig.center + rng.normal(0, 1.0, 3)
    tors = rng.normal(0, 0.5, len(lig.rot_bonds))
    out.append(float(sc.score(b.build(rv, tr, tors))))
    p = refine_pose_exact(b, sc, rv, tr, tors, max_evals=300)
    out.append(float(p["score"]))
print(json.dumps(out))
"""


@pytest.mark.parametrize("case", DEV_CASES[:2])
def test_numeric_equivalence_with_kite(case, tmp_path):
    home = Path.home() / "kite2_wsl" / "cache"
    res = {}
    for pkg in ("legacy", "port"):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"),
                   KITE_NUMBA_CACHE_ROOT=str(home / "numba_legacy_test"),
                   KITE2_NUMBA_CACHE_ROOT=str(home / "numba"))
        r = subprocess.run([sys.executable, "-c", _SCRIPT, pkg, str(CASES / case), str(LEGACY.parent)],
                           capture_output=True, text=True, env=env, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        res[pkg] = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["legacy"] == res["port"]


@pytest.fixture(scope="module")
def scorers():
    from kite2.score.rescore import CasePaths, CaseScorer
    return {c: CaseScorer(CasePaths.from_case_dir(CASES / c)) for c in DEV_CASES}


def test_fit_of_query_conformer_is_exact(scorers):
    for c, s in scorers.items():
        heavy = s.lig.xyz0[s.lig.heavy]
        r = s.score(heavy)
        assert r["fit_rmsd"] < 1e-6, c
        assert r["score"] == pytest.approx(float(s.scorer.score(s.lig.xyz0)), abs=1e-6), c


def test_flip_candidates_geometry():
    from kite2.score.rescore import flip_candidates
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (12, 3)) * np.array([4.0, 2.0, 1.0])
    for f in flip_candidates(x):
        assert np.allclose(f.mean(0), x.mean(0))
        d0 = np.linalg.norm(x[:, None] - x[None], axis=2)
        assert np.allclose(np.linalg.norm(f[:, None] - f[None], axis=2), d0)
        assert np.linalg.det(np.linalg.lstsq(x - x.mean(0), f - f.mean(0), rcond=None)[0]) == pytest.approx(1.0)
    assert np.allclose(flip_candidates(flip_candidates(x)[0])[0], x)


def test_crystal_pose_scores_better_than_its_flips(scorers):
    """Duman (yalnız teknik): kristal poz, cilalanınca ters çevrilmiş ve cilalanmış hallerinin en iyisinden daha iyi
    ya da eşit puan alır (3 dev vakasının en az 2'sinde)."""
    from kite2.score.rescore import flip_candidates
    from kite2.engine.inputs import read_query
    from rdkit import Chem
    wins = 0
    for c, s in scorers.items():
        q = read_query(CASES / c / "docking_girdileri" / "query.sdf")
        x = next(Chem.SDMolSupplier(str(CASES / c / "kristal_ligand.sdf"), removeHs=False))
        x = Chem.RemoveHs(x)
        m = x.GetSubstructMatch(q, useChirality=True)
        assert len(m) == q.GetNumAtoms(), c
        heavy = x.GetConformer().GetPositions()[list(m)]
        native = s.polish(heavy, max_evals=500)["score"]
        flipped = min(s.polish(f, max_evals=500)["score"] for f in flip_candidates(heavy))
        wins += native <= flipped
    assert wins >= 2
