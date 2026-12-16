"""R2 karar ve R3 rapor karşılaştırmaları (DESIGN_D 3; eşikler orada dondurulmuştur). Saf Python."""
import json
from pathlib import Path

from . import manifest

PREP_FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "reference_ligand.sdf")
ARMS = ("h2", "h1", "h0", "vina", "oracle")
R2_PICK_AGREE = 0.99        # H2 seçimi 666 vaka-tohumun en az %99'unda referansla aynı
R2_TOP1_TOL = 0.005         # her kolun top-1 değeri referanstan en çok 0,005 farklı
R3_CV_TOL = 0.01            # R3 (kapı değil): CV top-1 farkı
_EPS = 1e-9                 # kayan nokta yuvarlama payı (eşik değerinin kendisi geçer)


def prep_match(cases_dir, ref, ids):
    mism, boxm, n_match = [], [], 0
    for i in ids:
        d = Path(cases_dir) / i
        rj = d / "result.json"
        if not rj.exists():
            mism.append(dict(id=i, file="result.json", got=None, want="var"))
            continue
        res = json.loads(rj.read_text(encoding="utf-8"))
        ok = True
        if not str(res.get("status", "")).startswith("prepared_"):
            mism.append(dict(id=i, file="result.json", got=res.get("status"), want=ref[i]["status"]))
            ok = False
        for n in PREP_FILES:
            got = manifest.sha256_file(d / n) if (d / n).is_file() else None
            if got != ref[i]["files"][n]:
                mism.append(dict(id=i, file=n, got=got, want=ref[i]["files"][n]))
                ok = False
        if res.get("box") != ref[i]["box"]:
            boxm.append(i)
            ok = False
        n_match += ok
    return dict(n=len(ids), n_match=n_match, mismatches=mism, box_mismatches=boxm)


def picks_match(new, ref):
    """Kol başına seçilen poz kimliği (motor, sıra) uyumu; referansta olup yenide olmayan satır uyumsuz."""
    newd = {(r["id"], int(r["seed"])): r for r in new}
    out = {}
    for arm in ("h1", "h2"):
        agree, mism = 0, []
        for r in ref:
            key = (r["id"], int(r["seed"]))
            ka = None if r[arm] is None else [r[arm]["src"], r[arm]["rank"]]
            nr = newd.get(key)
            kb = "missing" if nr is None else (None if nr[arm] is None else [nr[arm]["src"], nr[arm]["rank"]])
            if ka == kb:
                agree += 1
            elif len(mism) < 40:
                mism.append(dict(id=key[0], seed=key[1], ref=ka, new=kb))
        out[arm] = dict(n=len(ref), n_agree=agree, agree=agree / len(ref) if ref else 0.0, mismatches=mism)
    return out


def r2_verdict(prep, picks_cmp, new, ref):
    checks = dict(prep_all_match=prep["n_match"] == prep["n"] and not prep["box_mismatches"],
                  h2_pick_agree=picks_cmp["h2"]["agree"] >= R2_PICK_AGREE - _EPS,
                  top1_within_tol={a: abs(new["top1"][a] - ref["top1"][a]) <= R2_TOP1_TOL + _EPS for a in ARMS},
                  verdict_same=bool(new["h2_beats_vina"]) == bool(ref["h2_beats_vina"]))
    passed = checks["prep_all_match"] and checks["h2_pick_agree"] and checks["verdict_same"] and all(checks["top1_within_tol"].values())
    return dict(passed=bool(passed), checks=checks,
                thresholds=dict(prep="%100", h2_pick_agree=R2_PICK_AGREE, top1_tol=R2_TOP1_TOL, verdict="aynı"))


def r3_report(cv_new, cv_ref, imp_new, imp_ref):
    keys = ("num_leaves", "learning_rate", "n_estimators", "feature_fraction")
    sel = cv_ref["selected"]
    same = all(cv_new["selected"][o][k] == sel[o][k] for o in sel for k in keys)
    diff = {o: cv_new["selected"][o]["cv_top1"] - sel[o]["cv_top1"] for o in sel}
    top5 = {m: len({n for n, _ in imp_new[m][:5]} & {n for n, _ in imp_ref[m][:5]}) for m in imp_ref}
    return dict(gate=False, selected_same=bool(same), cv_top1_diff=diff, within_tol=all(abs(d) <= R3_CV_TOL + _EPS for d in diff.values()),
                tol=R3_CV_TOL, top5_overlap=top5)
