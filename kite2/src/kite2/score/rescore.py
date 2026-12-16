"""KITE2 uyum katmanı: Boltz ağır atom pozunu ChemPLP ile puanlama, cilalama ve ters çevirme adayları (Plan 3B).

Bu dosya KITE2'nindir (kopya değil). Ligand torsiyon ağacı ve hidrojenleri `query.sdf` + `query.pdbqt`'den
(`Ligand.from_files`), reseptör tipleri `receptor.pdbqt`'den (`Receptor.from_pdbqt`) kurulur; bunlar BENCH_F'te
Vina ve GNINA'ya verilen hazırlık dosyalarıdır (`docking_girdileri/`). Poz atom sırası: motorun pozu sorgunun ağır
atomlarını `query.sdf` sırasıyla taşır (`inputs.read_query` H'leri kaldırır, ağır atom sırası korunur), yani poz
atomu k = `Ligand.heavy[k]`.

Puanlanan poz, Boltz pozuna uydurulmuş torsiyon ağacı pozudur (`Ligand.fit`: torsiyonlar hedef dihedrallerden, sonra
ağır atomlarda Kabsch; bağ uzunlukları, açılar ve halka biçimi sorgu konformerinden). Uydurma RMSD'si kaydedilir.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import params as P
from .fastexact import ExactFastScorer
from .fastlocal import refine_pose_exact
from .fastpose import PoseBuilder
from .ligand import Ligand
from .receptor import Receptor

# SOURCE_GAP: Plan 3B'de önceden sabitlenen cila bütçesi (KITE duman koşularının 2000 değeri; KITE motor A 5000).
POLISH_EVALS = 2000


@dataclass
class CasePaths:
    receptor_pdbqt: Path
    query_sdf: Path
    query_pdbqt: Path | None  # None: torsiyon ağacı sorgu SDF'inden (`Ligand.from_mol`; tarama kipi)
    box_json: Path

    @classmethod
    def from_case_dir(cls, case_dir):
        d = Path(case_dir) / "docking_girdileri"
        return cls(d / "receptor.pdbqt", d / "query.sdf", d / "query.pdbqt", d / "box.json")


class CaseScorer:
    """Bir vakanın ChemPLP kesin puanlayıcısı (M5 ağırlıkları, MMFF torsiyon kaynağı; KITE varsayılanları)."""

    def __init__(self, paths: CasePaths):
        if paths.query_pdbqt is not None:
            self.lig = Ligand.from_files(str(paths.query_sdf), str(paths.query_pdbqt))
        else:
            from rdkit import Chem
            mol = Chem.MolFromMolFile(str(paths.query_sdf), removeHs=False)
            # SOURCE_GAP: PDBQT yoksa dönebilen bağlar KITE'nin SMARTS kuralıyla (Meeko'nun amit kuralı yok).
            self.lig = Ligand.from_mol(mol)
        self.rec = Receptor.from_pdbqt(paths.receptor_pdbqt)
        self.box = json.loads(Path(paths.box_json).read_text(encoding="utf-8"))
        self.scorer = ExactFastScorer(self.rec, self.lig, self.box, weights=P.M5, torsion="mmff")
        self.builder = PoseBuilder(self.lig)
        self.n_heavy = len(self.lig.heavy)

    def _check(self, heavy_xyz):
        x = np.asarray(heavy_xyz, dtype=np.float64)
        if x.shape != (self.n_heavy, 3):
            raise ValueError(f"poz ağır atom sayısı {x.shape} ile sorgu {self.n_heavy} uyuşmuyor")
        return x

    def fit(self, heavy_xyz):
        rotvec, trans, tors, rmsd = self.lig.fit(self._check(heavy_xyz))
        return rotvec, trans, tors, float(rmsd)

    def score(self, heavy_xyz) -> dict:
        """Uydurulmuş pozun kesin ChemPLP puanı (küçük daha iyi)."""
        rotvec, trans, tors, rmsd = self.fit(heavy_xyz)
        xyz = self.builder.build(rotvec, trans, tors)
        return dict(score=float(self.scorer.score(xyz)), fit_rmsd=rmsd, heavy_xyz=xyz[self.lig.heavy].copy())

    def polish(self, heavy_xyz, max_evals: int = POLISH_EVALS) -> dict:
        """Uydurulmuş pozdan kesin puanda Nelder-Mead (rijit + torsiyon; KITE `refine_pose_exact`)."""
        rotvec, trans, tors, rmsd = self.fit(heavy_xyz)
        p = refine_pose_exact(self.builder, self.scorer, rotvec, trans, tors, max_evals=int(max_evals))
        # Plan 4 Görev 3: cilalı pozun terimleri (toplamı `score`; sıralamayı etkilemez, öznitelik kaydı için).
        return dict(score=float(p["score"]), fit_rmsd=rmsd, heavy_xyz=p["xyz"][self.lig.heavy].copy(),
                    n_evals=int(p["n_evals"]), hit_budget=bool(p["hit_budget"]), terms=self.scorer.terms(p["xyz"]))


def principal_axes(heavy_xyz):
    """Ağır atom konumlarının ana eksenleri (sütunlar, büyükten küçüğe) ve merkez."""
    x = np.asarray(heavy_xyz, dtype=np.float64)
    c = x.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((x - c).T))
    return v[:, np.argsort(w)[::-1]], c


def flip_candidates(heavy_xyz):
    """Ağır atom merkezinden geçen üç ana eksen etrafında 180 derece döndürülmüş üç poz (ters çevirme adayları)."""
    x = np.asarray(heavy_xyz, dtype=np.float64)
    axes, c = principal_axes(x)
    out = []
    for i in range(3):
        u = axes[:, i]
        # 180 derece Rodrigues: R = 2 u u^T - I
        r = 2.0 * np.outer(u, u) - np.eye(3)
        out.append((x - c) @ r.T + c)
    return out
