"""Kapı T seçim kuralı (kite_judge_test.picks ile aynı): en büyük skor, eşitlikte havuz sırası. Seçilen pozun kimliği
(src, rank) de tutulur (R2 seçim uyumu, DESIGN_D 3). kite ortamında koşar (numpy, LightGBM booster)."""


def pick_index(scores):
    best = 0
    for i, s in enumerate(scores):
        if s > scores[best]:
            best = i
    return best


def reference_picks(rows, boosters):
    import numpy as np
    out = []
    for r in rows:
        poses = r.get("poses", [])
        err = r.get("status") != "ok" or not poses
        k1 = [p for p in poses if p["src"] == "kite" and p["rank"] == 1]
        v1 = [p for p in poses if p["src"] == "vina" and p["rank"] == 1]
        rec = dict(id=r["id"], seed=int(r["seed"]), error=err,
                   h0=float(k1[0]["rmsd"]) if k1 else None, vina=float(v1[0]["rmsd"]) if v1 else None,
                   oracle=float(min(p["rmsd"] for p in poses)) if poses else None)
        for arm in ("h1", "h2"):
            if err or arm not in boosters:
                rec[arm] = None
                continue
            X = np.asarray([p["features"] for p in poses], dtype=np.float64)
            s = np.asarray(boosters[arm].predict(X), dtype=np.float64)
            p = poses[int(np.argmax(s))]                     # kite_judge_test.picks ile birebir (NaN dahil)
            rec[arm] = dict(src=p["src"], rank=int(p["rank"]), rmsd=float(p["rmsd"]))
        out.append(rec)
    return out
