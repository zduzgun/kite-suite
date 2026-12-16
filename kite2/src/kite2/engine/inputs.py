"""Görev girdileri: hazırlanmış reseptör, kutu ve sorgu ligandı. Kristal ligand burada hiç açılmaz."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kite2.engine.driver import EngineError

E_INPUT_MISSING = "E_INPUT_MISSING"
E_LIGAND_PARSE = "E_LIGAND_PARSE"
E_BOX = "E_BOX"

RECEPTOR_NAME = "reseptor_hazirlanmis.pdb"
BOX_NAME = "docking_girdileri/box.json"
QUERY_NAME = "docking_girdileri/query.sdf"


RECEPTOR_PDBQT_NAME = "receptor.pdbqt"


@dataclass(frozen=True)
class CaseInputs:
    receptor_pdb: Path
    box_json: Path
    query_sdf: Path
    # Plan 3B: ChemPLP yeniden sıralaması için docking hazırlık dosyaları (BENCH_F'te Vina ve GNINA'ya verilenler).
    receptor_pdbqt: Path | None = None
    query_pdbqt: Path | None = None


def with_prep(inputs: CaseInputs) -> CaseInputs:
    """Verilmemişse hazırlık dosyalarını adla bulur: kutu dosyasının klasöründe `receptor.pdbqt`, sorgu SDF'inin
    yanında aynı adlı `.pdbqt` (BENCH_F `docking_girdileri/` düzeni). Bulunamayan alan None kalır."""
    rec = inputs.receptor_pdbqt or Path(inputs.box_json).parent / RECEPTOR_PDBQT_NAME
    qry = inputs.query_pdbqt or Path(inputs.query_sdf).with_suffix(".pdbqt")
    return CaseInputs(inputs.receptor_pdb, inputs.box_json, inputs.query_sdf,
                      rec if Path(rec).is_file() else None, qry if Path(qry).is_file() else None)


def from_case_dir(case_dir: Path) -> CaseInputs:
    """BENCH_F vaka klasöründen üç girdi dosyası ve (varsa) hazırlık dosyaları."""
    case_dir = Path(case_dir)
    inputs = CaseInputs(case_dir / RECEPTOR_NAME, case_dir / BOX_NAME, case_dir / QUERY_NAME)
    for p in (inputs.receptor_pdb, inputs.box_json, inputs.query_sdf):
        if not p.is_file():
            raise EngineError(f"{E_INPUT_MISSING}: {p}")
    return with_prep(inputs)


@dataclass(frozen=True)
class Box:
    center: np.ndarray  # (3,) Å
    size: np.ndarray  # (3,) Å, kenar uzunlukları

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Noktaların eksen hizalı kutuya Öklid uzaklığı; kutunun içinde 0."""
        excess = np.abs(np.asarray(points, dtype=np.float64) - self.center) - self.size / 2.0
        return np.linalg.norm(np.maximum(excess, 0.0), axis=-1)


def load_box(path: Path) -> Box:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        center = np.asarray(doc["center_A"], dtype=np.float64)
        size = np.asarray(doc["size_A"], dtype=np.float64)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise EngineError(f"{E_BOX}: {path}: {e}") from e
    if center.shape != (3,) or size.shape != (3,) or not np.all(np.isfinite(center)) or not np.all(size > 0):
        raise EngineError(f"{E_BOX}: {path}: geçersiz merkez ya da boyut")
    return Box(center, size)


def read_query(path: Path):
    """Sorgu ligandı: ağır atomlar, stereo 3D koordinattan atanmış. Yalnız kimya ve stereo kullanılır;
    koordinatları motorun hiçbir yerinde arama başlangıcı olarak kullanılmaz."""
    from rdkit import Chem

    mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
    if mol is None or mol.GetNumAtoms() == 0:
        raise EngineError(f"{E_LIGAND_PARSE}: {path}")
    if mol.GetNumConformers() and mol.GetConformer().Is3D():
        Chem.AssignStereochemistryFrom3D(mol)
    mol = Chem.RemoveHs(mol)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise EngineError(f"{E_LIGAND_PARSE}: {path}: birden çok parça")
    return mol
