"""Plan 5 Görev 6b: tune değerlendirmesi ve kapı (docs/DESIGN_C.md 7).

Küme: tune 124 vaka x 3 tohum, 14 pozluk havuz (kite_judge_feat --tune özellikleri). Kollar: H0 motor A 1. poz; H1 sınıflandırıcı
argmax (birincil); H2 LambdaRank argmax; karşılaştırma: Vina 1. poz, Q2 (RMSD-Pred çalışması, analysis.json), tavan (oracle14).
Eşitlikte havuz sırası. Öznitelik satırı hatalı ya da havuz boş: H1/H2 seçim yok = başarısız, n_error sayılır. Eksik vaka-tohum
paydada başarısız. Kapı P (pilot) H1 >= 0,50; Kapı S2 (tam veri) H1 >= 0,565; eşik freeze'de, analiz tek seferlik.
"Vina'yı geçer" yalnız vaka eşlemeli (tohum ortalaması) farkın bootstrap %95 GA alt sınırı > 0 ise (kite_dev BOOT_N, BOOT_SEED).
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_judge_common as C  # noqa: E402
from kite_judge_feat import FEATURE_NAMES, RMSDPRED_STUDY  # noqa: E402
from kitedock import evalkit  # noqa: E402

GATES = {"P": 0.50, "S2": 0.565}
ARMS = ("h0", "h1", "h2", "vina", "oracle")


def predict(booster, X):
    return np.asarray(booster.predict(np.asarray(X, dtype=np.float64)), dtype=np.float64)


def _argmax_rmsd(poses, scores):
    if not poses:
        return None
    k = int(np.argmax(scores))     # eşitlikte ilk (havuz sırası)
    return float(poses[k]["rmsd"])


def case_pick(ident, rows, h1, h2):
    """rows: bu vakanın tohum satırları (kite_judge_feat tune). Döner tohum -> dict(kol -> seçilen RMSD ya da None, error)."""
    evalkit.refuse_locked(ident)
    out = {}
    for r in rows:
        seed = int(r["seed"])
        poses = r.get("poses", [])
        res = dict(error=r.get("status") != "ok" or not poses)
        kite1 = [p for p in poses if p["src"] == "kite" and p["rank"] == 1]
        vina1 = [p for p in poses if p["src"] == "vina" and p["rank"] == 1]
        res["h0"] = float(kite1[0]["rmsd"]) if kite1 else None
        res["vina"] = float(vina1[0]["rmsd"]) if vina1 else None
        res["oracle"] = float(min(p["rmsd"] for p in poses)) if poses else None
        if res["error"]:
            res["h1"] = res["h2"] = None
        else:
            X = np.asarray([p["features"] for p in poses], dtype=np.float64)
            if X.shape[1] != len(FEATURE_NAMES):
                raise ValueError("öznitelik sayısı uyuşmuyor")
            res["h1"] = _argmax_rmsd(poses, predict(h1, X)) if h1 is not None else None
            res["h2"] = _argmax_rmsd(poses, predict(h2, X)) if h2 is not None else None
        out[seed] = res
    return out


def summarize(ids, seeds, picks, q2_rate=None, boot_n=None, boot_seed=None):
    """picks[(id, seed)] = case_pick satırı. Kol oranları (bütün vaka-tohumlar paydada), vaka eşlemeli farklar ve GA'lar."""
    import kite_dev as KD
    boot_n = boot_n or KD.BOOT_N
    boot_seed = boot_seed or KD.BOOT_SEED
    ok = lambda v: v is not None and v <= C.SUCCESS_A
    A = {a: np.array([[ok((picks.get((i, s)) or {}).get(a)) for s in seeds] for i in ids]) for a in ARMS}
    out = dict(n_case_seeds=len(ids) * len(seeds), n_rows=len(picks), n_error=int(sum(1 for p in picks.values() if p.get("error"))),
               top1={a: round(float(A[a].mean()), 5) for a in ARMS}, paired={}, q2=q2_rate)
    for a, b in (("h1", "vina"), ("h1", "h0"), ("h2", "vina"), ("h1", "h2")):
        diff = A[a].mean(axis=1) - A[b].mean(axis=1)
        x, y = A[a].ravel(), A[b].ravel()
        out["paired"][f"{a}-{b}"] = dict(diff=round(float(diff.mean()), 5), ci95=KD._boot_ci(diff, boot_n, boot_seed),
                                         only_a=int((x & ~y).sum()), only_b=int((y & ~x).sum()))
    out["h1_beats_vina"] = bool(out["paired"]["h1-vina"]["ci95"][0] > 0)
    return out


def freeze(name, train_study, feat_tune_study, gate):
    train_study, feat_tune_study = Path(train_study).resolve(), Path(feat_tune_study).resolve()
    tfz = json.loads((feat_tune_study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if not tfz.get("tune"):
        raise ValueError("--feat-tune tune çalışması olmalı")
    cv = json.loads((train_study / "cv.json").read_text(encoding="utf-8"))
    study = C.new_study(name)
    fjson = C.JUDGE_ROOT / feat_tune_study.name / "features.jsonl"
    ref = json.loads((RMSDPRED_STUDY / "analysis.json").read_text(encoding="utf-8"))
    fz = dict(kind="judge_eval", created_utc=datetime.now(timezone.utc).isoformat(), gate=gate, threshold=GATES[gate],
              train_study=str(train_study), models={t: dict(path=m["path"], sha256=m["sha256"]) for t, m in cv["models"].items()},
              feat_tune_study=str(feat_tune_study), features_jsonl=str(fjson), features_sha256=C.sha256_file(fjson),
              ids=tfz["ids"], seeds=tfz["seeds"], success_A=C.SUCCESS_A, reference=dict(rmsdpred_study=str(RMSDPRED_STUDY), top1=ref["top1"]),
              tool_sha256=C.sha256_file(Path(__file__).resolve()), arms=list(ARMS), primary="h1",
              rules="eşitlikte havuz sırası; hata/eksik paydada başarısız; kapı H1 >= eşik; analiz tek seferlik; Vina'yı geçer yalnız GA alt sınırı > 0")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def run(study):
    import lightgbm as lgb
    study = Path(study).resolve()
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if fz["tool_sha256"] != C.sha256_file(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    if (study / "picks.jsonl").exists():
        raise RuntimeError("picks.jsonl var; run bir kez")
    if C.sha256_file(fz["features_jsonl"]) != fz["features_sha256"]:
        raise RuntimeError("features.jsonl dondurmadan sonra değişti")
    models = {}
    for t, m in fz["models"].items():
        if C.sha256_file(m["path"]) != m["sha256"]:
            raise RuntimeError(f"model {t} SHA uyuşmuyor")
        models[t] = lgb.Booster(model_file=m["path"])
    rows = {}
    for r in C.read_jsonl(fz["features_jsonl"]):
        rows.setdefault(r["id"], []).append(r)
    t0 = time.perf_counter()
    out = []
    for i in fz["ids"]:
        picks = case_pick(i, rows.get(i, []), models.get("h1"), models.get("h2"))
        for s, p in picks.items():
            out.append(dict(id=i, seed=s, **p))
    C.write_jsonl(study / "picks.jsonl", out)
    print(f"{len(out)} vaka-tohum, {time.perf_counter() - t0:.1f} s")


def analyze(study):
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analysis.json var; analiz bir kez")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    picks = {(r["id"], r["seed"]): r for r in C.read_jsonl(study / "picks.jsonl")}
    feat_rows = C.read_jsonl(fz["features_jsonl"])
    out = summarize(fz["ids"], fz["seeds"], picks, q2_rate=fz["reference"]["top1"].get("Q2"))
    out.update(gate=fz["gate"], threshold=fz["threshold"], gate_passed=bool(out["top1"]["h1"] >= fz["threshold"]),
               reference=fz["reference"]["top1"],
               feat_wall_s_per_case_seed=round(float(np.median([r["wall_s"] for r in feat_rows])), 1) if feat_rows else None)
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", required=True); f.add_argument("--train", required=True)
    f.add_argument("--feat-tune", required=True); f.add_argument("--gate", choices=list(GATES), required=True)
    r = sub.add_parser("run"); r.add_argument("--study", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.name, ns.train, ns.feat_tune, ns.gate)
    elif ns.cmd == "run":
        run(ns.study)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
