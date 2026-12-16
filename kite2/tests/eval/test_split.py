import random

from kite2.split import cluster_stratum, make_split


def synthetic():
    """40 vaka. Beklenen sıralar yalnız hashlib ile, uygulamadan bağımsız hesaplandı:
    similar: cM, cA4, cA3, cA1, cA2
    known_target_new_ligand: cK8, cK10, cK5, cK9, cK1, cK4, cK7, cK6, cK3, cK2
    new_target: cN6, cN4, cN1, cN7, cN3, cN5, cN2
    """
    cases = {}
    for cid, n in (("cA1", 2), ("cA2", 1), ("cA3", 1), ("cA4", 2)):
        for k in range(1, n + 1):
            cases[f"{cid}_{k}"] = (cid, "similar")
    # Karışık küme: bir üye similar, bir üye new_target; küme similar katmanına sayılır.
    cases["cM_1"] = ("cM", "similar")
    cases["cM_2"] = ("cM", "new_target")
    for i in range(1, 11):
        cases[f"cK{i}_1"] = (f"cK{i}", "known_target_new_ligand")
    for i, n in zip(range(1, 8), (3, 3, 3, 3, 3, 3, 4)):
        for k in range(1, n + 1):
            cases[f"cN{i}_{k}"] = (f"cN{i}", "new_target")
    assert len(cases) == 40
    return cases


def test_cluster_stratum_prefers_most_similar():
    assert cluster_stratum(["new_target", "similar"]) == "similar"
    assert cluster_stratum(["new_target", "known_target_new_ligand"]) == "known_target_new_ligand"
    assert cluster_stratum(["new_target"]) == "new_target"


def test_split_mixed_stratum_cluster_and_threshold():
    dev, holdout = make_split(synthetic())
    # similar: n=8, hedef 1,2 -> cM (2 vaka) yeter.
    # known: n=10, hedef 1,5 -> cK8, cK10 (tam sayıya denk gelmeyen hedef).
    # new_target: n=22, hedef 3,3 -> cN6 (3) yetmez, cN4 ile 6 (hedefi bir kümeyle aşma).
    assert dev == sorted(["cM_1", "cM_2", "cK8_1", "cK10_1",
                          "cN6_1", "cN6_2", "cN6_3", "cN4_1", "cN4_2", "cN4_3"])
    assert len(holdout) == 30


def test_split_is_deterministic_and_partition():
    cases = synthetic()
    dev, holdout = make_split(cases)
    assert (dev, holdout) == make_split(cases)
    assert set(dev) | set(holdout) == set(cases) and not set(dev) & set(holdout)
    assert dev == sorted(dev) and holdout == sorted(holdout)
    side = {i: "dev" for i in dev} | {i: "holdout" for i in holdout}
    by_cluster = {}
    for ident, (cid, _) in cases.items():
        by_cluster.setdefault(cid, set()).add(side[ident])
    assert all(len(s) == 1 for s in by_cluster.values())


def test_split_order_independent():
    cases = synthetic()
    items = list(cases.items())
    random.Random(1).shuffle(items)
    assert make_split(dict(items)) == make_split(cases)
