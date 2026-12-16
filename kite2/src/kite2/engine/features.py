"""Aday başına öznitelik kaydı (Plan 4 Görev 3; `dock --features`). Seçim ve `poses.sdf` değişmez.

F2c havuzunun (`rerank.chemplp_flip`, süzgeçten geçen bütün cilalı ve ters çevrilmiş adaylar) her adayı için bir
satır `features.jsonl`'e, koordinatları aynı sırayla `candidates.sdf`'e (KITE2_CAND alanı satırın `cand` değeri)
yazılır. Ligand başına Boltz gövde temsilinin (`s`, pairformer çıkışı) sorgu belirteçleri üzerinde ortalaması ve
standart sapması `trunk.npy`'dedir (float32, 2 x 384). Kristal ligand kullanılmaz; etiketler (RMSD, PB) motor dışında
`candidates.sdf` üzerinden hesaplanır.

Öznitelik grupları: (a) ChemPLP terimleri ve toplamı (cila sonrası), havuz içi sıra ve en iyiye fark, uydurma RMSD'si,
cila bütçesi; (b) aday türü ve örneğin güven sırası; (c) örneğin Boltz güven ölçüleri, sorgu belirteçlerinde pLDDT ve
sorgu ile diğer belirteçler arasında ortalama PAE ve PDE; (d) PoseBusters'a yakın reseptör denetimleri (en küçük
uzaklık / vdW toplamı oranı; PB `minimum_distance_to_protein` eşiği 0,75) ve temas sayıları, kutu uzaklığı;
(e) havuz uzlaşısı: aynı atom sırasıyla yerinde RMSD'ye göre diğer adayların ve geçerli ham Boltz örneklerinin
2 Å içindeki oranı (simetri eşlemesi yok), adayın kendi ham örneğinden uzaklığı.
"""
import json
from pathlib import Path

import numpy as np

FEATURES = "features.jsonl"
CANDIDATES = "candidates.sdf"
TRUNK = "trunk.npy"
CONSENSUS_A = 2.0  # SOURCE_GAP: başarı eşiğiyle aynı uzaklık (değerlendirme 2 Å)
CONTACT_A = 4.0  # SOURCE_GAP: yaygın temas eşiği
CLOSE_A = 2.5  # SOURCE_GAP: ağır atom çiftinde yakın temas
NEIGHBOR_A = 6.0  # SOURCE_GAP: gömülme sayımı yarıçapı
PB_RATIO = 0.75  # PoseBusters `minimum_distance_to_protein` vdW oranı eşiği
SAMPLE_KEYS = ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt")
OUT_KEYS = ("ptm", "protein_iptm", "complex_iplddt", "complex_pde", "complex_ipde")


def _rmsd(a, b) -> float:
    return float(np.sqrt(np.mean(np.sum((np.asarray(a) - np.asarray(b)) ** 2, axis=-1))))


def sample_metrics(out: dict, query_tokens) -> list[dict]:
    """Örnek başına `predict_step` çıktısından ek güven ölçüleri (sıralamada kullanılanlar `rank.sample_scores`)."""
    q = np.asarray(query_tokens, dtype=np.int64)
    mask = out["token_masks"][0].bool().cpu().numpy()
    other = np.setdiff1d(np.nonzero(mask)[0], q)
    rows = []
    for s in range(int(out["coords"].shape[0])):
        r = {k: float(out[k][s]) for k in OUT_KEYS if k in out}
        for k in ("pae", "pde"):
            if k in out and len(other):
                m = out[k][s].float().cpu().numpy()
                r[f"lig_{k}"] = float((m[np.ix_(q, other)].mean() + m[np.ix_(other, q)].mean()) / 2)
        plddt = out["plddt"][s].float().cpu().numpy()[q]
        r["ligand_plddt_min"] = float(plddt.min())
        rows.append(r)
    return rows


def trunk_summary(out: dict, query_tokens) -> np.ndarray:
    s = out["s"][0].float().cpu().numpy()[np.asarray(query_tokens, dtype=np.int64)]
    return np.stack([s.mean(axis=0), s.std(axis=0)]).astype(np.float32)


def _receptor_terms(xyz, lig_vdw, rec, tree, box) -> dict:
    rxyz, rvdw = rec[0], np.asarray(rec[1])
    d, j = tree.query(xyz)
    ratio = np.inf
    for i, nbrs in enumerate(tree.query_ball_point(xyz, 6.0)):
        if nbrs:
            nb = np.asarray(nbrs)
            dist = np.linalg.norm(rxyz[nb] - xyz[i], axis=-1)
            ratio = min(ratio, float(np.min(dist / (lig_vdw[i] + rvdw[nb]))))
    counts = np.array([len(n) for n in tree.query_ball_point(xyz, NEIGHBOR_A)])
    return dict(rec_min_dist=float(d.min()), rec_min_vdw_ratio=float(ratio), pb_dist_ok=bool(ratio >= PB_RATIO),
                frac_close=float(np.mean(d < CLOSE_A)), frac_contact=float(np.mean(d < CONTACT_A)),
                rec_neighbors_mean=float(counts.mean()), rec_neighbors_min=int(counts.min()),
                centroid_box_dist=float(box.distance(xyz.mean(0)[None])[0]),
                frac_outside_box=float(np.mean(box.distance(xyz) > 0)))


def candidate_rows(pool: list, samples: list, metrics: list, raw: dict, rec, box) -> list[dict]:
    """`pool`: `rerank.chemplp_flip(keep_pool=...)` adayları; `samples`: `result["samples"]`; `raw`: {örnek: ham
    poz mol} (süzgeçten geçen örnekler); `rec`: `refine.receptor_atoms`."""
    from rdkit import Chem
    from scipy.spatial import cKDTree

    table = Chem.GetPeriodicTable()
    tree = cKDTree(rec[0])
    xyz = [c["mol"].GetConformer().GetPositions() for c in pool]
    raw_xyz = {s: m.GetConformer().GetPositions() for s, m in raw.items()}
    lig_vdw = np.array([table.GetRvdw(a.GetAtomicNum()) for a in pool[0]["mol"].GetAtoms()]) if pool else None
    scores = np.array([c["score"] for c in pool])
    order = np.argsort(scores, kind="stable")
    rank = np.empty(len(pool), dtype=np.int64)
    rank[order] = np.arange(1, len(pool) + 1)
    rows = []
    for i, c in enumerate(pool):
        s = c["sample"]
        others = [_rmsd(xyz[i], xyz[k]) for k in range(len(pool)) if k != i]
        to_raw = [_rmsd(xyz[i], x) for x in raw_xyz.values()]
        row = dict(cand=i, sample=s, kind=c["kind"], conf_rank=c["conf_rank"], chemplp=c["score"],
                   chemplp_rank=int(rank[i]), chemplp_delta=float(c["score"] - scores.min()),
                   fit_rmsd=c["fit_rmsd"], n_evals=c["n_evals"], hit_budget=c["hit_budget"],
                   **{f"plp_{k}": v for k, v in c["terms"].items()},
                   **{k: samples[s][k] for k in SAMPLE_KEYS}, **metrics[s],
                   **_receptor_terms(xyz[i], lig_vdw, rec, tree, box),
                   own_raw_rmsd=_rmsd(xyz[i], raw_xyz[s]),
                   cons_pool=float(np.mean(np.array(others) <= CONSENSUS_A)) if others else 0.0,
                   cons_raw=float(np.mean(np.array(to_raw) <= CONSENSUS_A)) if to_raw else 0.0,
                   pool_size=len(pool), n_valid=len(raw))
        rows.append(row)
    return rows


def write(out_dir: Path, rows: list, pool: list, trunk: np.ndarray, common: dict) -> None:
    from rdkit import Chem

    out_dir = Path(out_dir)
    with (out_dir / FEATURES).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    w = Chem.SDWriter(str(out_dir / CANDIDATES))
    for r, c in zip(rows, pool):
        m = Chem.Mol(c["mol"])
        m.GetConformer().Set3D(True)  # okuyucu "2D etiketli ama z sıfır değil" uyarısı vermesin
        m.SetProp("_Name", f"kite2_cand{r['cand']}")
        for k, v in {**common, "KITE2_CAND": r["cand"], "KITE2_SAMPLE": r["sample"], "KITE2_KIND": r["kind"]}.items():
            m.SetProp(k, str(v))
        w.write(m)
    w.close()
    np.save(out_dir / TRUNK, trunk)
