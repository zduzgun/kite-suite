"""Uncalibrated reference objective, not AutoDock Vina and not binding free energy.

Intermolecular terms follow published Vina-like distance forms, with a smooth
7.5-8 A cutoff. Atom typing, MMFF delta and box walls deliberately differ.
The fixed function isolates search development; it is not a fitted affinity model.
"""
from dataclasses import dataclass
import numpy as np

SCORE_NAME = "lpi_reference_v1"
WEIGHTS = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
           "hydrophobic": -0.035069, "hbond": -0.587439}
MMFF_WEIGHT = 0.1
WALL_WEIGHT = 10.0
CUTOFF = 8.0
SWITCH_START = 7.5


@dataclass
class ScoreResult:
    total: float
    terms: dict[str, float]
    gradient: np.ndarray


class ReferenceScorer:
    def __init__(self, ligand, receptor, space):
        self.ligand, self.receptor, self.space = ligand, receptor, space

    def score_coordinates(self, coordinates):
        xyz = np.asarray(coordinates, dtype=float)
        if xyz.shape != self.ligand.base_coordinates.shape or not np.all(np.isfinite(xyz)):
            raise ValueError("Invalid scoring coordinates")
        heavy = self.ligand.heavy_indices
        hxyz = xyz[heavy]
        neighbours = self.receptor.tree.query_ball_point(hxyz, CUTOFF)
        counts = np.array([len(n) for n in neighbours], dtype=int)
        li = np.repeat(np.arange(len(heavy)), counts)
        ri = np.array([r for ns in neighbours for r in ns], dtype=int)
        hgrad = np.zeros_like(hxyz)
        terms = {k: 0.0 for k in WEIGHTS}
        min_surface = None
        if len(li):
            vector = hxyz[li] - self.receptor.coordinates[ri]
            distance = np.maximum(np.linalg.norm(vector, axis=1), 1e-12)
            lf, rf = self.ligand.features, self.receptor.features
            d = distance - lf.radii[li] - rf.radii[ri]
            min_surface = float(d.min())
            g1 = np.exp(-(d / 0.5) ** 2)
            g2 = np.exp(-((d - 3.0) / 2.0) ** 2)
            rep = np.minimum(d, 0.0) ** 2
            hp_mask = lf.hydrophobic[li] & rf.hydrophobic[ri]
            hb_mask = ((lf.donor[li] & rf.acceptor[ri]) |
                       (lf.acceptor[li] & rf.donor[ri]))
            hp = np.clip(1.5 - d, 0.0, 1.0) * hp_mask
            hb = np.clip(-d / 0.7, 0.0, 1.0) * hb_mask
            values = {"gauss1": g1, "gauss2": g2, "repulsion": rep,
                      "hydrophobic": hp, "hbond": hb}
            derivatives = {"gauss1": -8 * d * g1,
                           "gauss2": -(d - 3.0) / 2 * g2,
                           "repulsion": 2 * np.minimum(d, 0.0),
                           "hydrophobic": -((d > 0.5) & (d < 1.5)).astype(float) * hp_mask,
                           "hbond": -((d > -0.7) & (d < 0)).astype(float) / 0.7 * hb_mask}
            u = np.clip((distance - SWITCH_START) / (CUTOFF - SWITCH_START), 0, 1)
            switch = 1 - 3 * u**2 + 2 * u**3
            dswitch = (-6 * u + 6 * u**2) / (CUTOFF - SWITCH_START)
            total_pair = np.zeros(len(li))
            radial = np.zeros(len(li))
            for key, weight in WEIGHTS.items():
                terms[key] = float(np.sum(weight * values[key] * switch))
                total_pair += weight * values[key]
                radial += weight * derivatives[key] * switch
            radial += total_pair * dswitch
            np.add.at(hgrad, li, radial[:, None] * vector / distance[:, None])
        # Full ligand MMFF energy, relative to the supplied conformer. May be negative.
        flat = xyz.ravel().tolist()
        mmff = float(self.ligand.forcefield.CalcEnergy(flat))
        mmff_grad = np.asarray(self.ligand.forcefield.CalcGrad(flat)).reshape(xyz.shape)
        mmff_delta = mmff - self.ligand.reference_energy
        wall_displacement = np.where(hxyz < self.space.low, hxyz - self.space.low,
                                     np.where(hxyz > self.space.high, hxyz - self.space.high, 0.0))
        wall = WALL_WEIGHT * float(np.sum(wall_displacement**2))
        gradient = MMFF_WEIGHT * mmff_grad
        gradient[heavy] += hgrad + 2 * WALL_WEIGHT * wall_displacement
        terms.update({"mmff_delta": float(mmff_delta),
                      "mmff_weighted": float(MMFF_WEIGHT * mmff_delta),
                      "box_wall": wall})
        total = sum(terms[k] for k in WEIGHTS) + terms["mmff_weighted"] + wall
        if not np.isfinite(total) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Nonfinite objective or gradient")
        return ScoreResult(float(total), terms, gradient)

    @staticmethod
    def metadata():
        return {"name": SCORE_NAME, "units": "uncalibrated composite score units",
                "lower_is_better": True, "weights": WEIGHTS,
                "mmff_weight": MMFF_WEIGHT, "box_wall_weight": WALL_WEIGHT,
                "cutoff_A": CUTOFF, "switch_start_A": SWITCH_START,
                "affinity_prediction": False, "identical_to_vina": False,
                "warnings": ["No trained parameters", "No explicit electrostatics/desolvation",
                             "No angular hydrogen bonds", "No torsional entropy correction",
                             "MMFF delta is relative to input, not a free-energy strain estimate"]}
