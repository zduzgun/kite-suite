"""BENCH_F geliştirme/nihai bölmesi (docs/DESIGN.md bölüm 4, ADR-K2-2).

Birim `cluster_id`; katmanlı; her katmanda kümeler tuzlu SHA256 değerine göre artan sıralanır ve
dev vaka sayısı katman vaka sayısının yüzde 15'ine ulaşana ya da onu ilk kez aşana kadar eklenir.
Hiçbir sonuç (RMSD, skor, başarı) kullanılmaz.
"""
import hashlib
from collections import defaultdict

STRATUM_ORDER = ("similar", "known_target_new_ligand", "new_target")
SALT = "KITE2-DEV-20261020:"
DEV_FRACTION = 0.15


def cluster_stratum(member_strata):
    """Üyeleri farklı katmanlardaysa küme en "benzer" katmana atanır."""
    unknown = set(member_strata) - set(STRATUM_ORDER)
    if unknown or not member_strata:
        raise ValueError(f"E_STRATUM: {sorted(unknown) or 'empty'}")
    return min(member_strata, key=STRATUM_ORDER.index)


def _order_key(cluster_id):
    return hashlib.sha256((SALT + cluster_id).encode()).hexdigest()


def make_split(cases):
    """`cases`: pdb_id -> (cluster_id, stratum). Dönüş: sıralı (dev_ids, holdout_ids)."""
    members = defaultdict(list)
    for ident, (cluster_id, stratum) in cases.items():
        members[cluster_id].append((ident, stratum))
    by_stratum = defaultdict(list)
    for cluster_id, items in members.items():
        by_stratum[cluster_stratum([s for _, s in items])].append(cluster_id)
    dev = []
    for stratum, cluster_ids in by_stratum.items():
        target = DEV_FRACTION * sum(len(members[c]) for c in cluster_ids)
        count = 0
        for cluster_id in sorted(cluster_ids, key=_order_key):
            if count >= target:
                break
            dev.extend(ident for ident, _ in members[cluster_id])
            count += len(members[cluster_id])
    dev_set = set(dev)
    return sorted(dev_set), sorted(set(cases) - dev_set)
