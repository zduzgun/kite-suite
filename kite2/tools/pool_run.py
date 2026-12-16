"""Plan 4 Görev 3: eğitim havuzu üretimi (boltz_venv; TRUBA iş dizisi ya da dizüstü).

Eğitim vakalarında (`prep_cases.py` çıktısı, `<cases>/<ID>/`) motor `--features` ile koşulur: model bir kez yüklenir,
görevler aynı süreçte sırayla (`dock.run_dock(model=...)`, tarama kipiyle aynı yol; tek görev CLI'siyle aynı top-1,
`tests/engine/test_screen.py`). Görev klasörü `<out>/tasks/<ID>_<tohum>/` (result.json, poses.sdf, features.jsonl,
candidates.sdf, trunk.npy). Satır kaydı `<out>/rows_<parça>.jsonl`; kaydı olan görev atlanır (sürdürme). Parça:
kimlik listesi sıralanır ve `--shard i/n` ile i. dilim alınır. Dev ve nihai küme kimlikleri reddedilir (eğitim
kümesi ayrıdır). Hız ölçümü değildir.

  pool_run.py --cases DIR --ids FILE --config C.json --seed 20261101 --out DIR [--shard 0/8]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def shard(ids: list[str], spec: str) -> list[str]:
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"E_SHARD: {spec}")
    return sorted(ids)[i::n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    ids = Path(a.ids).read_text(encoding="utf-8").split()
    locked = set()
    for name in ("splits/dev_ids.txt", "splits/holdout_ids.txt"):
        locked |= {x.upper() for x in (ROOT / name).read_text(encoding="utf-8").split()}
    bad = sorted(i for i in ids if i.upper() in locked)
    if bad:
        raise SystemExit(f"E_LOCKED_ID: {bad[:5]}")
    todo_ids = shard(ids, a.shard)
    out = Path(a.out)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    rows_path = out / f"rows_{a.shard.replace('/', 'of')}.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(l)["id"] for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [i for i in todo_ids if i not in done]
    print(f"parça {a.shard}: {len(todo_ids)} görev, kayıtlı {len(done)}", flush=True)

    from boltz.data.mol import load_canonicals

    from kite2.engine import base, dock, driver, fastload, inputs
    from kite2.engine.config import load_config

    t0 = time.time()
    cfg = load_config(Path(a.config))
    base.verify_boltz_base()
    driver.require_cuda()
    model = fastload.load_fast(settings=cfg.inference_settings(), use_kernels=cfg.use_kernels)
    canonicals = load_canonicals(dock.MOL_DIR)
    print(f"kurulum {time.time() - t0:.1f} s", flush=True)
    with rows_path.open("a", encoding="utf-8") as f:
        for n, ident in enumerate(todo, start=1):
            dest = out / "tasks" / f"{ident}_{a.seed}"
            t = time.time()
            rc = dock.run_dock(inputs.from_case_dir(Path(a.cases) / ident), cfg, a.seed, dest, model=model,
                               canonicals=canonicals, t0=t, features=True)
            res = json.loads((dest / "result.json").read_text(encoding="utf-8"))
            row = dict(id=ident, seed=a.seed, status=res["status"], exit_code=rc, wall_s=round(time.time() - t, 3),
                       n_candidates=(res.get("features") or {}).get("n_candidates"))
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {time.strftime('%H:%M:%S')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
