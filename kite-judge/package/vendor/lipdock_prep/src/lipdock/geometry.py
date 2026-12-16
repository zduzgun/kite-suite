"""Rigid orientation on SO(3), periodic torsions, and fixed-geometry kinematics."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


def wrap_angles(x):
    return (np.asarray(x, dtype=float) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Pose:
    translation: np.ndarray
    quaternion: np.ndarray  # scipy ordering: x, y, z, w
    torsions: np.ndarray

    def __post_init__(self):
        self.translation = np.asarray(self.translation, dtype=float).copy()
        self.quaternion = np.asarray(self.quaternion, dtype=float).copy()
        self.torsions = wrap_angles(self.torsions).copy()
        if self.translation.shape != (3,) or self.quaternion.shape != (4,) or self.torsions.ndim != 1:
            raise ValueError("Invalid pose dimensions")
        if not all(np.all(np.isfinite(a)) for a in (self.translation, self.quaternion, self.torsions)):
            raise ValueError("Pose contains nonfinite values")
        norm = np.linalg.norm(self.quaternion)
        if norm < 1e-12:
            raise ValueError("Zero quaternion")
        self.quaternion /= norm
        if self.quaternion[3] < 0:
            self.quaternion *= -1

    def as_dict(self):
        return {"translation_A": self.translation.tolist(),
                "quaternion_xyzw": self.quaternion.tolist(),
                "torsions_rad": self.torsions.tolist()}


@dataclass(frozen=True)
class Rotor:
    fixed: int
    moving: int
    atom_indices: tuple[int, ...]


class PoseSpace:
    def __init__(self, ligand, center, size):
        self.ligand = ligand
        self.center = np.asarray(center, dtype=float)
        self.size = np.asarray(size, dtype=float)
        if self.center.shape != (3,) or self.size.shape != (3,):
            raise ValueError("center and size require three numbers")
        if not np.all(np.isfinite(self.center)) or not np.all(np.isfinite(self.size)) or np.any(self.size <= 0):
            raise ValueError("Search box must be finite with positive dimensions")
        self.low = self.center - self.size / 2
        self.high = self.center + self.size / 2
        self.n_torsions = len(ligand.rotors)
        self.dimension = 6 + self.n_torsions

    def random(self, rng):
        return Pose(rng.uniform(self.low, self.high),
                    Rotation.random(random_state=rng).as_quat(),
                    rng.uniform(-np.pi, np.pi, self.n_torsions))

    def move(self, pose, delta, clip=True):
        delta = np.asarray(delta, dtype=float)
        if delta.shape != (self.dimension,):
            raise ValueError("Wrong displacement dimensions")
        t = pose.translation + delta[:3]
        if clip:
            t = np.clip(t, self.low, self.high)
        r = Rotation.from_rotvec(delta[3:6]) * Rotation.from_quat(pose.quaternion)
        return Pose(t, r.as_quat(), pose.torsions + delta[6:])

    def difference(self, target, current):
        dr = (Rotation.from_quat(target.quaternion) * Rotation.from_quat(current.quaternion).inv()).as_rotvec()
        return np.concatenate((target.translation - current.translation, dr,
                               wrap_angles(target.torsions - current.torsions)))

    def coordinates(self, pose):
        if len(pose.torsions) != self.n_torsions:
            raise ValueError("Pose torsion count differs from ligand")
        xyz = self.ligand.base_coordinates.copy()
        # Root-to-leaf rotations preserve all bonds, ring geometries and chirality.
        for rotor, theta in zip(self.ligand.rotors, pose.torsions):
            origin = xyz[rotor.fixed].copy()
            axis = xyz[rotor.moving] - origin
            norm = np.linalg.norm(axis)
            if norm < 1e-10:
                raise ValueError("Degenerate rotor bond")
            indices = np.asarray(rotor.atom_indices)
            transform = Rotation.from_rotvec(axis / norm * theta)
            xyz[indices] = transform.apply(xyz[indices] - origin) + origin
        xyz -= xyz[self.ligand.heavy_indices].mean(axis=0)
        return Rotation.from_quat(pose.quaternion).apply(xyz) + pose.translation

    def local_bounds(self, base):
        return (list(zip(self.low - base.translation, self.high - base.translation))
                + [(-np.pi, np.pi)] * (self.dimension - 3))
