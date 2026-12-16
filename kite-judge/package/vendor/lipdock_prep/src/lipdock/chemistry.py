"""Strict ligand/receptor input. No automatic protein preparation or pH prediction."""
from dataclasses import dataclass
from pathlib import Path
import warnings
import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures, Lipinski
from scipy.spatial import cKDTree
from .geometry import Rotor
from .molecule_io import open_sdf_writer

RADII = {"C": 1.9, "N": 1.8, "O": 1.7, "S": 2.0, "P": 2.1,
         "F": 1.5, "Cl": 1.8, "Br": 2.0, "I": 2.2}
def _load_feature_factory(path):
    # Open Unicode filesystem paths in Python, not in RDKit's C++ filename API.
    # The same packaged feature definitions are parsed without modification.
    return ChemicalFeatures.BuildFeatureFactoryFromString(
        Path(path).read_text(encoding="utf-8"))


FEATURES = _load_feature_factory(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
AD_ELEMENTS = {"C": "C", "A": "C", "N": "N", "NA": "N", "NS": "N",
               "O": "O", "OA": "O", "OS": "O", "S": "S", "SA": "S",
               "P": "P", "F": "F", "Cl": "Cl", "CL": "Cl", "Br": "Br", "BR": "Br", "I": "I",
               "H": "H", "HD": "H", "HS": "H"}


@dataclass
class AtomFeatures:
    radii: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    hydrophobic: np.ndarray


def _features_for_ligand(mol, heavy):
    donor, acceptor = set(), set()
    for feature in FEATURES.GetFeaturesForMol(mol):
        if feature.GetFamily() == "Donor":
            donor.update(feature.GetAtomIds())
        elif feature.GetFamily() == "Acceptor":
            acceptor.update(feature.GetAtomIds())
    hydrophobic = []
    for i in heavy:
        a = mol.GetAtomWithIdx(int(i))
        z = a.GetAtomicNum()
        hydrophobic.append(z in (9, 17, 35, 53) or
                           (z == 6 and all(n.GetAtomicNum() in (1, 6) for n in a.GetNeighbors())))
    return AtomFeatures(np.array([RADII[mol.GetAtomWithIdx(int(i)).GetSymbol()] for i in heavy]),
                        np.array([i in donor for i in heavy]), np.array([i in acceptor for i in heavy]),
                        np.array(hydrophobic))


def _rotors(mol):
    # Select rotors on the heavy-atom graph: explicit H would turn terminal
    # heavy atoms into degree>1 and introduce spurious methyl/OH rotors.
    matches = Chem.RemoveHs(mol).GetSubstructMatches(Lipinski.RotatableBondSmarts)
    excluded = set()
    # Preserve common resonance-restricted amide, thioamide, amidine and sulfonamide bonds.
    for smarts in ("[C](=[O,S,N])-[N]", "[S](=[O])-[N]"):
        for hit in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
            excluded.add(frozenset((hit[0], hit[2])))
    candidates = [tuple(hit[:2]) for hit in matches
                  if frozenset(hit[:2]) not in excluded]
    graph = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]
             for i in range(mol.GetNumAtoms())}
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    root = max(heavy, key=lambda i: (mol.GetAtomWithIdx(i).IsInRing(),
                                   mol.GetAtomWithIdx(i).GetDegree(), -i))
    depth = {root: 0}
    queue = [root]
    for a in queue:
        for b in graph[a]:
            if b not in depth:
                depth[b] = depth[a] + 1
                queue.append(b)
    out = []
    for i, j in candidates:
        if depth[i] > depth[j]:
            i, j = j, i
        visited, stack = {j}, [j]
        while stack:
            b = stack.pop()
            for c in graph[b]:
                if {b, c} == {i, j}:
                    continue
                if c not in visited:
                    visited.add(c)
                    stack.append(c)
        if i in visited:
            raise ValueError("Rotor would break a ring; unsupported")
        out.append((depth[i], Rotor(i, j, tuple(sorted(visited)))))
    return [r for _, r in sorted(out, key=lambda item: (item[0], item[1].fixed, item[1].moving))]


class Ligand:
    def __init__(self, mol, optimize=False):
        if mol is None:
            raise ValueError("Unreadable ligand")
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("Provide one connected ligand; remove salts explicitly")
        mol = Chem.RemoveHs(mol)
        if mol.GetNumHeavyAtoms() < 2:
            raise ValueError("At least two heavy atoms are required")
        unsupported = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() not in RADII})
        if unsupported:
            raise ValueError(f"Unsupported ligand elements: {unsupported}; metals are not implemented")
        if any(len(r) > 8 for r in mol.GetRingInfo().AtomRings()):
            raise ValueError("Macrocycles (>8-membered rings) are outside v0.1 scope")
        if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
            raise ValueError("Provide exactly one 3D conformer; use prepare-ligand")
        mol = Chem.AddHs(mol, addCoords=True)
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            raise ValueError("MMFF94s parameters missing; no silent force-field fallback")
        if optimize:
            status = AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=1000)
            if status != 0:
                raise ValueError("Initial MMFF94s minimization failed to converge")
        self.mol = mol
        self.base_coordinates = np.array(mol.GetConformer().GetPositions(), dtype=float)
        if not np.all(np.isfinite(self.base_coordinates)):
            raise ValueError("Nonfinite ligand coordinates")
        self.heavy_indices = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1])
        # Reject zero-length bonds / overlapping heavy atoms instead of scoring corrupt input.
        for b in mol.GetBonds():
            d = np.linalg.norm(self.base_coordinates[b.GetBeginAtomIdx()] - self.base_coordinates[b.GetEndAtomIdx()])
            if d < 0.5 or d > 2.6:
                raise ValueError(f"Implausible input bond length: {d:.3f} A")
        self.features = _features_for_ligand(mol, self.heavy_indices)
        self.rotors = _rotors(mol)
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        # Use effectively uncropped ligand nonbonded terms. CalcEnergy(pos) allows new coordinates.
        self.forcefield = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=1e6)
        self.reference_energy = float(self.forcefield.CalcEnergy(self.base_coordinates.ravel().tolist()))
        hmol = Chem.RemoveHs(mol)
        maps = hmol.GetSubstructMatches(hmol, uniquify=False, useChirality=True, maxMatches=129)
        self.symmetry_complete = len(maps) < 129
        self.symmetry_maps = (np.asarray(maps, dtype=int) if self.symmetry_complete else
                              np.arange(len(self.heavy_indices), dtype=int)[None, :])
        if not self.symmetry_complete:
            warnings.warn("More than 128 automorphisms; clustering uses identity mapping only")
        self.smiles = Chem.MolToSmiles(hmol, isomericSmiles=True)
        self.stereo_unspecified = [i for i, label in Chem.FindMolChiralCenters(
            hmol, includeUnassigned=True, useLegacyImplementation=False) if label == "?"]

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        if path.suffix.lower() == ".sdf":
            # The file must stay open until the forward supplier is exhausted.
            with path.open("rb") as stream:
                records = list(Chem.ForwardSDMolSupplier(stream, removeHs=False))
            if len(records) != 1 or records[0] is None:
                raise ValueError("Input SDF must contain exactly one valid molecule")
            mol = records[0]
        elif path.suffix.lower() == ".mol":
            mol = Chem.MolFromMolBlock(path.read_text(encoding="utf-8-sig"), removeHs=False)
        else:
            raise ValueError("Ligand format must be .sdf or .mol, with bond orders")
        return cls(mol)

    def write_coordinates(self, writer, coordinates, properties=None):
        mol = Chem.Mol(self.mol)
        conf = mol.GetConformer()
        for i, p in enumerate(coordinates):
            conf.SetAtomPosition(i, tuple(float(v) for v in p))
        for key, value in (properties or {}).items():
            mol.SetProp(str(key), str(value))
        writer.write(mol)


def prepare_ligand(smiles, output, seed=20260926):
    if not isinstance(seed, int) or seed < 0 or seed > 2**31 - 1:
        raise ValueError("RDKit preparation seed must be in [0, 2^31-1]")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("SMILES must describe one valid connected ligand")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise ValueError("ETKDG conformer generation failed")
    ligand = Ligand(mol, optimize=True)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_sdf_writer(output) as writer:
        ligand.write_coordinates(writer, ligand.base_coordinates,
                                 {"PREPARATION": "ETKDGv3 + MMFF94s; no pH/tautomer enumeration", "SEED": seed})
    return ligand


class Receptor:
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
        donor = np.zeros(len(heavy), dtype=bool)
        hetero = np.array([i for i, e in enumerate(elements) if e in {"N", "O", "S"}], dtype=int)
        for xyz, atom_type, element in atoms:
            if atom_type in {"HD", "HS"}:
                if len(hetero) == 0:
                    raise ValueError("Polar hydrogen without donor heavy atom")
                distances = np.linalg.norm(coords[hetero] - xyz, axis=1)
                k = int(np.argmin(distances))
                if distances[k] > 1.5 or distances[k] < 0.5:
                    raise ValueError("Polar hydrogen has no plausible bonded N/O/S within 1.5 A")
                donor[hetero[k]] = True
        notes = []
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
                   {"source": str(Path(path).resolve()), "heavy_atoms": len(heavy), "warnings": notes})
