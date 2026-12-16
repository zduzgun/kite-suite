"""Bağımsız değerlendirme modülü: vaka okuma, PDBQT ayrıştırma, graf/stereo eşlemeli RMSD.

LIPDock araçlarının (legacy_reference/tools/b_stereo_mapping.py, posebusters_compare.py ve
legacy_reference/src/lipdock_studio/comparison.py) mantığı birebir taşınmıştır; LIPDock
paketlerine bağımlılık yoktur. RMSD reseptör çerçevesinde, fit edilmeden, ağır atomlarda,
simetri dahil (tüm graf/stereo eşlemeleri üzerinde minimum) hesaplanır.
"""
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from .errors import KiteError

ROOT = Path(__file__).resolve().parents[2]
WORK = Path.home() / "kite_wsl" / "work"
CACHE = Path.home() / "kite_wsl" / "cache"

SPLIT_DIR = ROOT / "splits/motorB"
SPLIT_JSON = SPLIT_DIR / "split.json"
IDS = {"dev": ROOT / "data/posebusters_v1/dev_ids.txt", "test": ROOT / "data/posebusters_v1/test_ids.txt",
       "tune": SPLIT_DIR / "tune_ids.txt", "val": SPLIT_DIR / "val_ids.txt"}
CASES = ROOT / "data/prepared_pb1/cases"
MANIFEST = ROOT / "MANIFEST_SHA256.json"


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ids(name):
    """Kimlik listesi. Test listesinin SHA256'sı manifestle, tune ve val listelerininki splits/motorB/split.json ile
    doğrulanır (kilitli kümeler)."""
    if name not in IDS:
        raise ValueError(f"Bilinmeyen kimlik kümesi: {name!r}")
    path = IDS[name]
    if name == "test":
        expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]["data/posebusters_v1/test_ids.txt"]
        if sha256(path) != expected:
            raise ValueError("test_ids.txt manifestle uyuşmuyor; kilitli küme değişmiş olabilir")
    elif name in ("tune", "val"):
        if not SPLIT_JSON.exists():
            raise KiteError("E_NO_SPLIT", f"{SPLIT_JSON} yok; bölme henüz yapılmamış (tools/kite_split.py run)")
        expected = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))[f"{name}_ids_sha256"]
        if sha256(path) != expected:
            raise ValueError(f"{name}_ids.txt split.json ile uyuşmuyor; bölme değişmiş olabilir")
    ids = path.read_text(encoding="utf-8").split()
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} kimlik listesinde tekrar var")
    return ids


_TEST_GATE = None


class test_gate:
    """Test kapısı bağlamı (DESIGN_C 11, kullanıcı kararı 08.10.2026). Yalnız kind == "judge_test_gate" ve dolu
    user_approval alanı olan bir dondurma dosyasıyla açılır; açıkken refuse_locked test kimliğini reddetmez. Val'ı açmaz.
    Süreç başına (alt süreçler kendi bağlamını açar)."""

    def __init__(self, freeze_path):
        try:
            fz = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise KiteError("E_LOCKED", f"{freeze_path}: test kapısı dondurması okunamadı ({type(e).__name__})") from None
        if fz.get("kind") != "judge_test_gate" or not str(fz.get("user_approval", "")).strip():
            raise KiteError("E_LOCKED", f"{freeze_path}: test kapısı dondurması değil ya da kullanıcı onayı yok")
        self.path = str(Path(freeze_path).resolve())

    def __enter__(self):
        global _TEST_GATE
        self._old, _TEST_GATE = _TEST_GATE, self.path
        return self

    def __exit__(self, *exc):
        global _TEST_GATE
        _TEST_GATE = self._old
        return False


def refuse_locked(ident, allow_val=False):
    """Kilitli kimliği reddeder (E_LOCKED). Test kimliği hiçbir zaman açılmaz; val kimliği yalnız allow_val=True ile
    açılır (yalnız B3 kapı aracı). Kapalı başarısız olur: bölme dosyası yoksa val sorgusu E_NO_SPLIT atar
    (load_ids ile aynı), val sessizce açılmaz."""
    if ident in set(load_ids("test")) and _TEST_GATE is None:
        raise KiteError("E_LOCKED", f"{ident} test kümesinde; test kümesi kilitli (yalnız dev kimlikleri)")
    if not allow_val and ident in set(load_ids("val")):
        raise KiteError("E_LOCKED", f"{ident} val kümesinde; val kilitli (yalnız B3 kapı aracı açar)")


def load_case(ident):
    d = CASES / ident
    result = json.loads((d / "result.json").read_text(encoding="utf-8"))
    box = result["box"]
    return dict(id=ident, dir=d, query_sdf=d / "query.sdf", query_pdbqt=d / "query.pdbqt",
                receptor=d / "receptor.pdbqt", reference=d / "reference_ligand.sdf",
                box={"center_A": [float(v) for v in box["center_A"]], "size_A": [float(v) for v in box["size_A"]]})


def vina_box_args(case):
    args = []
    for name, key in (("center", "center_A"), ("size", "size_A")):
        for ax, v in zip("xyz", case["box"][key]):
            args += [f"--{name}_{ax}", repr(float(v))]
    return args


# ---------------- graf/stereo eşleme (eski mantığın birebir taşınması) ----------------
def atom_signature(atom):
    return (atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(),
            atom.GetTotalNumHs(), atom.GetNumRadicalElectrons(), atom.GetIsAromatic())


def stereo_gate(mol):
    pending = [s for s in Chem.FindPotentialStereo(mol) if s.specified != Chem.StereoSpecified.Specified]
    if not pending:
        return "fully_specified"
    if len(pending) > 8:
        raise ValueError("Unspecified stereo exceeds enumeration gate")
    variants = list(EnumerateStereoisomers(mol, options=StereoEnumerationOptions(
        onlyUnassigned=True, unique=True, maxIsomers=257, tryEmbedding=False)))
    original = Chem.MolToSmiles(mol, isomericSmiles=True)
    if len(variants) != 1 or Chem.MolToSmiles(variants[0], isomericSmiles=True) != original:
        raise ValueError("Distinct unspecified stereoisomers; RMSD unavailable")
    return ("potential center is symmetry-redundant; exhaustive graph enumeration yields one "
            "unchanged stereoisomer")


def mapping_targets(query_mol, reference_sdf):
    """(K, H, 3): her graf/stereo eşlemesi için kristal ağır atom koordinatları, sorgu ağır atom sırasında."""
    with Path(reference_sdf).open("rb") as f:
        native = next(Chem.ForwardSDMolSupplier(f, removeHs=False))
    query = Chem.RemoveHs(query_mol)
    native = Chem.RemoveHs(native)
    if Chem.MolToSmiles(query, isomericSmiles=True) != Chem.MolToSmiles(native, isomericSmiles=True):
        raise ValueError("Different chemistry")
    stereo_gate(query)
    stereo_gate(native)
    matches = native.GetSubstructMatches(query, uniquify=False, useChirality=True, maxMatches=4097)
    if not 0 < len(matches) < 4097:
        raise ValueError("Incomplete symmetry enumeration")
    matches = [m for m in matches if all(atom_signature(a) == atom_signature(native.GetAtomWithIdx(m[a.GetIdx()]))
                                         for a in query.GetAtoms())]
    if not matches:
        raise ValueError("Atom signatures differ")
    return np.array([native.GetConformer().GetPositions()[list(m)] for m in matches])


# ---------------- PDBQT ----------------
def pdbqt_atoms(lines):
    return [l for l in lines if l.startswith(("ATOM", "HETATM"))]


def xyz_of(line):
    return [float(line[30:38]), float(line[38:46]), float(line[46:54])]


def pdbqt_models(text):
    models, cur = [], None
    for l in text.splitlines():
        if l.startswith("MODEL"):
            cur = []
        elif l.startswith("ENDMDL"):
            if cur is not None:
                models.append(cur)
            cur = None
        elif cur is not None:
            cur.append(l)
    if not models:
        models = [text.splitlines()]
    return models


def score_of(block):
    s = {}
    for l in block:
        if l.startswith("REMARK VINA RESULT:"):
            s["score"] = float(l.split()[3])
        elif l.startswith("REMARK minimizedAffinity"):
            s["score"] = float(l.split()[2])
        elif l.startswith("REMARK CNNscore"):
            s["cnn_score"] = float(l.split()[2])
        elif l.startswith("REMARK CNNaffinity"):
            s["cnn_affinity"] = float(l.split()[2])
    return s


class Context:
    """Vaka başına bir kez: sorgu molekülü, kristal hedefleri, girdi PDBQT haritası."""

    def __init__(self, case):
        self.case = case
        with Path(case["query_sdf"]).open("rb") as f:
            records = list(Chem.ForwardSDMolSupplier(f, removeHs=False))
        if len(records) != 1 or records[0] is None:
            raise ValueError("query.sdf tam olarak bir geçerli molekül içermeli")
        self.mol = records[0]
        self.heavy = [a.GetIdx() for a in self.mol.GetAtoms() if a.GetAtomicNum() > 1]
        self.targets = mapping_targets(self.mol, case["reference"])
        if self.targets.shape[1] != len(self.heavy):
            raise ValueError("Kristal hedef ağır atom sayısı sorguyla uyuşmuyor")
        lines = Path(case["query_pdbqt"]).read_text(encoding="utf-8").splitlines()
        mapping = {}
        for l in lines:
            if l.startswith("REMARK INDEX MAP"):
                v = list(map(int, l.split()[3:]))
                for a, b in zip(v[::2], v[1::2]):
                    mapping[a] = b
        self.in_atoms = pdbqt_atoms(lines)
        pos = {int(l[6:11]): i for i, l in enumerate(self.in_atoms)}
        self.heavy_pos = [pos[mapping[h + 1]] for h in self.heavy]
        self.names = [(l[12:16].strip(), l[77:79].strip()) for l in self.in_atoms]

    def rmsd(self, xyz):
        """Ağır atom koordinatları (H, 3), sorgu ağır atom sırasında; fit yok, eşlemeler üzerinde minimum."""
        return float(np.sqrt(np.mean(np.sum((self.targets - np.asarray(xyz)[None]) ** 2, axis=2), axis=1)).min())


def poses_rmsd(text, ctx):
    poses = []
    for rank, block in enumerate(pdbqt_models(text), 1):
        atoms = pdbqt_atoms(block)
        if len(atoms) != len(ctx.in_atoms):
            raise ValueError("Cikti atom sayisi girdiden farkli")
        if [(l[12:16].strip(), l[77:79].strip()) for l in atoms] != ctx.names:
            raise ValueError("Cikti atom sirasi girdiden farkli")
        xyz = np.array([xyz_of(atoms[i]) for i in ctx.heavy_pos])
        poses.append(dict(rank=rank, rmsd_A=ctx.rmsd(xyz), **score_of(block)))
    if not poses:
        raise ValueError("Poz yok")
    return poses


# ---------------- arşiv ----------------
def extract_archive(archive, dest):
    """Arşivi dest altına açar. dest/.extracted_sha256 arşivin SHA256'sına eşitse yeniden açmaz."""
    archive, dest = Path(archive), Path(dest)
    digest = sha256(archive)
    marker = dest / ".extracted_sha256"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == digest:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest, filter="data")
    marker.write_text(digest + "\n", encoding="utf-8")
    return dest
