"""R03-M1 receptor features; original reference chemistry remains unchanged.

Generic donor-like 1.2 A metals and Se radius follow QVina atom_constants.h.
This is a declared research approximation, not validated metal coordination.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from lipdock.chemistry import AtomFeatures, AD_ELEMENTS as BASE_ELEMENTS, RADII as BASE_RADII

METALS={"Na","Mg","K","Ca","Mn","Fe","Co","Ni","Cu","Zn","Cd"}
AD_ELEMENTS=dict(BASE_ELEMENTS, **{e:e for e in METALS}, Se="Se")
RADII=dict(BASE_RADII, **{e:1.2 for e in METALS}, Se=2.0)

class GenericMetalReceptor:
    def __init__(self, coordinates, features, metadata=None):
        self.coordinates = np.asarray(coordinates, dtype=float)
        self.features = features
        self.metadata = metadata or {}
        n = len(self.coordinates)
        if self.coordinates.shape != (n, 3) or n == 0 or not np.all(np.isfinite(self.coordinates)):
            raise ValueError("Invalid receptor coordinates")
        if any(len(getattr(features, k)) != n for k in ("radii", "donor", "acceptor", "hydrophobic")):
            raise ValueError("Receptor feature length mismatch")
        self.tree = cKDTree(self.coordinates)
        if self.tree.query_pairs(0.2):
            raise ValueError("Duplicate or implausibly overlapping receptor heavy atoms")

    @classmethod
    def from_pdbqt(cls, path):
        if Path(path).suffix.lower() != ".pdbqt":
            raise ValueError("Prepared receptor must have .pdbqt extension; raw PDB is not prepared input")
        atoms, models = [], 0
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MODEL"):
                models += 1
                if models > 1:
                    raise ValueError("Multiple receptor models are not supported")
            if line.startswith(("ROOT", "BRANCH", "BEGIN_RES")):
                raise ValueError("Flexible receptor PDBQT is outside v0.1 scope")
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if line[16:17].strip():
                raise ValueError("Resolve receptor alternate locations before docking")
            if line[17:20].strip() in {"HOH", "WAT", "H2O"}:
                raise ValueError("Explicit waters unsupported in v0.1; prepare a water-free receptor")
            try:
                xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                if len(line) < 78:
                    raise ValueError("Missing PDBQT charge/type columns")
                atom_type = line[77:].strip()
                charge = float(line[70:76])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Malformed PDBQT record: {line}") from exc
            if not np.all(np.isfinite(xyz)) or not np.isfinite(charge):
                raise ValueError("Nonfinite receptor coordinates or charge")
            if atom_type not in AD_ELEMENTS:
                raise ValueError(f"Unsupported PDBQT atom type '{atom_type}'; no metal/pseudoatom fallback")
            atoms.append((xyz, atom_type, AD_ELEMENTS[atom_type]))
        if not atoms:
            raise ValueError("No receptor atoms found")
        heavy = [a for a in atoms if a[2] != "H"]
        coords = np.array([a[0] for a in heavy])
        if len(coords) == 0:
            raise ValueError("No receptor heavy atoms")
        types = [a[1] for a in heavy]
        elements = [a[2] for a in heavy]
        donor = np.array([e in METALS for e in elements], dtype=bool)
        hetero = np.array([i for i, e in enumerate(elements) if e in {"N", "O", "S", "Se"}], dtype=int)
        for xyz, atom_type, element in atoms:
            if atom_type in {"HD", "HS"}:
                if len(hetero) == 0:
                    raise ValueError("Polar hydrogen without donor heavy atom")
                distances = np.linalg.norm(coords[hetero] - xyz, axis=1)
                k = int(np.argmin(distances))
                if distances[k] > 1.5 or distances[k] < 0.5:
                    raise ValueError("Polar hydrogen has no plausible bonded N/O/S within 1.5 A")
                donor[hetero[k]] = True
        notes = ["Research generic metal model: 1.2 A donor-like metal; no angular/oxidation-state model", "Se retains identity; 2.0 A sulfur-equivalent radius assumption"]
        if not np.any(donor):
            notes.append("No donor detected: confirm polar hydrogens and receptor protonation")
        acceptor = np.array([a in {"NA", "NS", "OA", "OS", "SA"} for a in types])
        # PDBQT lacks complete connectivity: covalent-neighbour inference is approximate.
        polar = np.array([i for i, e in enumerate(elements) if e not in {"C", "F", "Cl", "Br", "I"}], dtype=int)
        hydrophobic = np.array([e in {"C", "F", "Cl", "Br", "I"} for e in elements])
        if len(polar):
            polar_tree = cKDTree(coords[polar])
            for i, element in enumerate(elements):
                if element == "C" and polar_tree.query(coords[i])[0] < 1.9:
                    hydrophobic[i] = False
        notes.append("Receptor typing uses PDBQT + distance-inferred C polarity; not exact Vina typing")
        return cls(coords, AtomFeatures(np.array([RADII[e] for e in elements]), donor, acceptor, hydrophobic),
                   {"source": str(Path(path).resolve()), "heavy_atoms": len(heavy), "warnings": notes, "profile": "generic-metal-v1", "atom_elements": elements, "atom_types": types})
