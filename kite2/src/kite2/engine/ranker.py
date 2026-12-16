"""Öğrenilmiş poz sıralayıcı (Plan 4 Görev 5, `EngineConfig.rescore="learned"`).

F2c havuzu (`rerank.chemplp_flip`) aynen kurulur. Aday öznitelikleri `features.candidate_rows`, gövde özeti
`features.trunk_summary` ile hesaplanır (`dock --features` kaydıyla aynı işlevler, aynı değerler). Seçim
`tools/ranker_train.py` modelinin (joblib demeti; yolu ve SHA256'sı yapılandırmada) en yüksek olasılıklı adayıdır
(eşitlikte küçük cand; `tools/ranker_dev_compare.py` seçimiyle aynı). Seçilen poza F2c'deki son adım (çakışma
gidericisi) uygulanır; havuz boşsa F2c ile aynı geri dönüş (güven sırasının ilk örneği).
Öznitelik sütunları `tools/ranker_train.py` ile aynıdır (test: `tests/engine/test_ranker.py`); demetin sütun listesi
farklıysa ya da dosyanın SHA256'sı yapılandırmadakiyle uyuşmazsa model yüklenmez (demet SHA denetiminden önce
açılmaz).
"""
import hashlib
from pathlib import Path

import numpy as np

E_RANKER = "E_RANKER"
ROOT = Path(__file__).resolve().parents[3]
KINDS = ("polish", "flip0", "flip1", "flip2")
PLP = ("clash", "hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch", "plp", "site", "tors")
TAB = (("conf_rank", "chemplp", "chemplp_rank", "chemplp_delta", "fit_rmsd", "n_evals", "hit_budget")
       + tuple(f"plp_{k}" for k in PLP)
       + ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt",
          "ptm", "protein_iptm", "complex_iplddt", "complex_pde", "complex_ipde", "lig_pae", "lig_pde",
          "ligand_plddt_min",
          "rec_min_dist", "rec_min_vdw_ratio", "pb_dist_ok", "frac_close", "frac_contact", "rec_neighbors_mean",
          "rec_neighbors_min", "centroid_box_dist", "frac_outside_box",
          "own_raw_rmsd", "cons_pool", "cons_raw", "pool_size", "n_valid"))
ID_KEYS = {"cand", "sample", "kind"}
COLUMNS = TAB + tuple(f"kind_{k}" for k in KINDS)
TRUNK_DIM = 768

_CACHE = {}


def resolve(path: str) -> Path:
    """Göreli model yolu depo köküne göredir."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_bundle(path: str, sha256: str) -> dict:
    from kite2.engine.driver import EngineError
    p = resolve(path)
    key = (str(p), sha256)
    if key in _CACHE:
        return _CACHE[key]
    try:
        data = p.read_bytes()
    except OSError as e:
        raise EngineError(f"{E_RANKER}: {p}: {e}") from e
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise EngineError(f"{E_RANKER}: model SHA256 {got} != yapılandırma {sha256}")
    import io
    import joblib
    bundle = joblib.load(io.BytesIO(data))
    if bundle.get("kind") not in ("L1", "L2") or list(bundle.get("columns", ())) != list(COLUMNS):
        raise EngineError(f"{E_RANKER}: demet türü ya da öznitelik listesi uyuşmuyor ({bundle.get('kind')})")
    if bundle["kind"] == "L2" and bundle.get("trunk_dim") != TRUNK_DIM:
        raise EngineError(f"{E_RANKER}: gövde boyutu {bundle.get('trunk_dim')}")
    _CACHE[key] = bundle
    return bundle


def task_matrix(rows: list[dict]) -> np.ndarray:
    """Aday satırları -> (aday x COLUMNS) float32; eksik anahtar ve sonsuz değer NaN (`ranker_train.task_matrix`)."""
    x = np.full((len(rows), len(COLUMNS)), np.nan, dtype=np.float64)
    col = {c: j for j, c in enumerate(COLUMNS)}
    for i, r in enumerate(rows):
        extra = set(r) - set(TAB) - ID_KEYS
        if extra:
            raise ValueError(f"bilinmeyen öznitelik: {sorted(extra)}")
        if r["kind"] not in KINDS:
            raise ValueError(f"bilinmeyen aday türü: {r['kind']}")
        for k in TAB:
            if k in r and r[k] is not None:
                x[i, col[k]] = float(r[k])
        for k in KINDS:
            x[i, col[f"kind_{k}"]] = float(r["kind"] == k)
    x[np.isinf(x)] = np.nan
    return x.astype(np.float32)


def probabilities(bundle: dict, rows: list[dict], trunk: np.ndarray) -> np.ndarray:
    from threadpoolctl import threadpool_limits
    x = task_matrix(rows)
    if bundle["kind"] == "L2":
        x = np.hstack([x, np.repeat(np.asarray(trunk, dtype=np.float32).reshape(1, -1), len(x), axis=0)])
    # En çok 40 aday: tek iş parçacığı yeter; OpenMP iş parçacıkları dolu çekirdeklerde beklerken saniyeler kaybedilir.
    with threadpool_limits(limits=1):  # SOURCE_GAP: tahmin iş parçacığı sayısı
        return bundle["model"].predict_proba(x)[:, 1]


def choose(bundle: dict, rows: list[dict], trunk: np.ndarray) -> tuple[int, float]:
    """Modelin seçtiği aday (en yüksek olasılık, eşitlikte küçük cand) ve olasılığı."""
    p = probabilities(bundle, rows, trunk)
    i = int(np.argmax(p))
    return i, float(p[i])
