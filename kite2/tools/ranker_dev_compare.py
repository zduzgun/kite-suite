"""Plan 4 Görev 5: dev diliminde L1, L2 ve bugünkü F2c seçiminin çevrimdışı karşılaştırması (boltz_venv; GPU yok).

Havuzlar: `tools/dev_features_run.py` koşusu (228 dev vakası, tohum 20261201, `kite2_v1`, `--features`; `poses.sdf`
dev kapısı koşusuyla bayt eşit olmalı, koşu günlüğünde denetlenir). Aday etiketleri `tools/pool_labels.py` ile
(değerlendirme yolu `kite2.eval`, "RMSD ≤ 2 Å ve PB geçerli").
Kollar (vaka başına, 228 vaka, satırı olmayan ya da başarısız görev paydada kalır):
  F2c: dev kapısı koşusunun resmi satırı (`report_s20261201/rows_kite2_v1.tsv`, `poses.sdf` ilk kaydı).
  L1, L2: `ranker_train.py` son modelleri; havuzda en yüksek olasılıklı aday (eşitlikte küçük cand), etiketi.
      Havuzu olmayan görevde (durum ok değil ya da boş F2c havuzu) motor F2c sonucunu verir: F2c satırı kullanılır.
  Not: F2c'nin poz dosyası çakışma gidericisinden geçer; L adayları havuzdaki (cila/ters çevirme) pozlardır.
Karar kuralı (PLAN4 Görev 5, koşudan önce yazıldı 27.10.2026): başarı sayıları üzerinden tek bakış. Aday =
L2 eğer başarı(L2) > başarı(L1), değilse L1 (eşitlikte L1, daha basit). başarı(aday) > başarı(F2c) ise aday seçilir
ve motora bağlanır; değilse durulur (kullanıcıyla konuşulur). Eşleşik bootstrap (`kite2.eval.compare`, 10000,
tohum 20261004) yalnız betimleyicidir.

  ranker_dev_compare.py --run artifacts/<damga>_dev_features/<damga>_dev_features_s20261201 --labels dev_labels.jsonl \
      --f2c-rows artifacts/20261022T065252Z_dev_gate_kite2_v1/report_s20261201/rows_kite2_v1.tsv \
      --models artifacts/<damga>_ranker --out artifacts/<damga>_ranker_dev_compare
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import ranker_train as rt  # noqa: E402
from kite2.eval.baselines import success_pb  # noqa: E402
from kite2.eval.compare import paired_bootstrap  # noqa: E402
from kite2.eval.kite2_rows import read_tsv  # noqa: E402

DEV_IDS = ROOT / "splits/dev_ids.txt"
SEED = 20261201
F2C_ARM = "kite2_v1"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decide(n_f2c: int, n_l1: int, n_l2: int) -> dict:
    """Önceden yazılmış karar kuralı (başarı sayıları)."""
    cand = "L2" if n_l2 > n_l1 else "L1"
    n = n_l2 if cand == "L2" else n_l1
    return dict(candidate=cand, proceed=bool(n > n_f2c), n_candidate=n, n_f2c=n_f2c)


def choose(bundle: dict, feats: list[dict], trunk: np.ndarray) -> int:
    """Görev havuzundan modelin seçtiği aday (en yüksek olasılık, eşitlikte küçük cand)."""
    x, _ = rt.task_matrix(feats)
    if bundle["kind"] == "L2":
        x = np.hstack([x, np.repeat(trunk.reshape(1, -1).astype(np.float32), len(x), axis=0)])
    p = bundle["model"].predict_proba(x)[:, 1]
    return int(np.argmax(p))


def main(argv=None) -> int:
    import joblib
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--f2c-rows", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    ids = DEV_IDS.read_text(encoding="utf-8").split()
    f2c = {k[0]: v[0] for k, v in read_tsv(Path(a.f2c_rows)).items() if k[1] == F2C_ARM and k[2] == SEED}
    labels = {}
    for line in Path(a.labels).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        labels[(r["id"], int(r["cand"]))] = (int(r["label"]), r["kind"], r["rmsd"])
    runs = {r["pdb_id"]: r for r in map(json.loads, (Path(a.run) / "rows.jsonl").read_text(encoding="utf-8")
                                        .splitlines())}
    bundles = {k: joblib.load(Path(a.models) / f"model_{k}.joblib") for k in ("L1", "L2")}
    for k, b in bundles.items():
        if b["kind"] != k or b["columns"] != list(rt.COLUMNS):
            raise ValueError(f"model {k} öznitelik listesi uyuşmuyor")

    cases, fallback = [], 0
    for i in ids:
        row = f2c.get(i)
        s_f2c = int(row is not None and success_pb(row))
        rec = dict(id=i, f2c=s_f2c, status=runs[i]["status"] if i in runs else None)
        task = Path(runs[i]["run_dir"]) if i in runs else None
        feats = []
        if task is not None and (task / "features.jsonl").is_file():
            feats = [json.loads(l) for l in (task / "features.jsonl").read_text(encoding="utf-8").splitlines()
                     if l.strip()]
        if not feats:
            fallback += 1
            for k in bundles:
                rec[k], rec[f"{k}_cand"] = s_f2c, None
        else:
            trunk = np.load(task / "trunk.npy")
            for k, b in bundles.items():
                c = choose(b, feats, trunk)
                lab, kind, rmsd = labels[(i, c)]
                if kind != feats[c]["kind"]:
                    raise ValueError(f"tür uyuşmazlığı: {i} {c}")
                rec[k], rec[f"{k}_cand"], rec[f"{k}_rmsd"] = lab, c, rmsd
        cases.append(rec)

    vec = {k: np.array([c[k] for c in cases], dtype=float) for k in ("f2c", "L1", "L2")}
    n = {k: int(v.sum()) for k, v in vec.items()}
    decision = decide(n["f2c"], n["L1"], n["L2"])
    report = dict(n_cases=len(ids), n_success=n, rates={k: n[k] / len(ids) for k in n}, fallback_f2c=fallback,
                  decision=decision,
                  bootstrap_descriptive=dict(L1_minus_f2c=paired_bootstrap(vec["L1"], vec["f2c"]),
                                             L2_minus_f2c=paired_bootstrap(vec["L2"], vec["f2c"]),
                                             L2_minus_L1=paired_bootstrap(vec["L2"], vec["L1"])),
                  inputs=dict(run=str(a.run), labels=str(a.labels), labels_sha256=sha256(a.labels),
                              f2c_rows=str(a.f2c_rows), f2c_rows_sha256=sha256(a.f2c_rows),
                              models={k: sha256(Path(a.models) / f"model_{k}.joblib") for k in bundles},
                              script_sha256=sha256(__file__)))
    (out / "compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    with (out / "cases.tsv").open("w", encoding="utf-8", newline="\n") as f:
        cols = ("id", "status", "f2c", "L1", "L1_cand", "L1_rmsd", "L2", "L2_cand", "L2_rmsd")
        f.write("\t".join(cols) + "\n")
        for c in cases:
            f.write("\t".join("" if c.get(k) is None else str(c.get(k)) for k in cols) + "\n")
    print(json.dumps(dict(n_success=n, decision=decision, fallback=fallback)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
