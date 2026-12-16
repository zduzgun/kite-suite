"""Örnek sıralama ölçütleri; hepsinde büyük olan iyi. Ölçüt geliştirme diliminde seçilir (DESIGN bölüm 5)."""
import numpy as np

CRITERIA = ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt")


def sample_scores(out: dict, query_tokens) -> list[dict]:
    """Boltz `predict_step` çıktısından örnek başına ölçütler. `confidence_score` Boltz'un kendi sıralama
    değeri (`boltz/model/models/boltz2.py:1085-1094`); `ligand_plddt` sorgu belirteçlerinin pLDDT ortalaması."""
    n = int(out["coords"].shape[0])
    if "plddt" not in out:  # `driver.predict(confidence=False)`: güven alanı yok, sıralama ölçütü de yok
        return [{} for _ in range(n)]
    plddt = out["plddt"].float().cpu()
    if plddt.shape[0] != n:
        raise ValueError(f"pLDDT örnek sayısı {plddt.shape[0]} != {n}")
    rows = []
    for s in range(n):
        rows.append({
            "confidence_score": float(out["confidence_score"][s]),
            "iptm": float(out["iptm"][s]),
            "ligand_iptm": float(out["ligand_iptm"][s]),
            "complex_plddt": float(out["complex_plddt"][s]),
            "ligand_plddt": float(plddt[s, query_tokens].mean()),
        })
    return rows


def order(scores: list[dict], candidates: list[int], rank_by: str) -> list[int]:
    """`candidates` örnek indeksleri, ölçüte göre azalan; eşitlikte düşük indeks önce."""
    if rank_by not in CRITERIA:
        raise ValueError(f"bilinmeyen ölçüt {rank_by}")
    return sorted(candidates, key=lambda s: (-scores[s][rank_by], s))


def finite(scores: list[dict]) -> bool:
    return all(np.isfinite(v) for row in scores for v in row.values())
