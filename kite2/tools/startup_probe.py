"""Süreç başlangıcından tahmin yazımına kadar aşama süreleri (Plan 2 Görev 2; boltz_venv).

Her vaka ayrı bir alt süreçte koşar; dış süreç başlatma anını (`time.time()`) alt sürece verir, alt süreç her
aşamanın bitişini bu ana göre yazar. Girdi yolu Boltz YAML'ı (`msa: empty`, Plan 1 `make_yaml`); motorun kendi
girdi yolu Görev 3'te gelir. Yalnız dev vakaları; poz kalitesi bakılmaz.

  startup_probe.py --ids 9PSQ,9RLY,8X46 --loader lightning --out artifacts/<damga>_startup_probe
"""
import time

T_IMPORT = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

LOADERS = ("lightning", "fast")
SEED = 20261201


def child(a) -> dict:
    marks = {"python_ready": T_IMPORT - a.spawn}

    def mark(name):
        marks[name] = time.time() - a.spawn

    import torch
    mark("import_torch")
    from boltz.model.models.boltz2 import Boltz2  # noqa: F401
    mark("import_boltz_model")
    import boltz_profile as bp
    from kite2.engine import driver
    mark("import_engine")
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    mark("cuda_ready")
    settings = driver.InferenceSettings(recycling_steps=0, sampling_steps=50, diffusion_samples=1)
    if a.loader == "lightning":
        model = driver.load_model(bp.CACHE, settings=settings)
    else:
        from kite2.engine import fastload
        model = fastload.load_fast(fastload.CACHE_DIR, settings=settings)
    torch.cuda.synchronize()
    mark("model_ready")
    import boltz.main as bm
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)  # boltz/main.py:1099 ile aynı
    mark("import_boltz_main")
    work = Path(a.work)
    yml = bp.make_yaml(bp.INPUTS / a.case, work / f"{a.case}.yaml")
    bm.process_inputs(data=[yml], out_dir=work, ccd_path=bp.CACHE / "ccd.pkl", mol_dir=bp.CACHE / "mols",
                      msa_server_url="", msa_pairing_strategy="greedy", boltz2=True)
    mark("process_inputs")
    batch = driver.featurize_processed(work / "processed", bp.CACHE / "mols")
    mark("featurize")
    pred = driver.predict(model, batch, settings, SEED)
    torch.cuda.synchronize()
    mark("predict")
    from boltz.data.write.writer import BoltzWriter
    BoltzWriter(data_dir=str(work / "processed/structures"), output_dir=str(work / "predictions"),
                output_format="mmcif", boltz2=True).write_on_batch_end(None, None, pred, None, batch, 0, 0)
    mark("write")
    tokens = int(batch["token_pad_mask"].sum())
    return {"case": a.case, "loader": a.loader, "tokens": tokens, "marks_s": {k: round(v, 3) for k, v in marks.items()}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids")
    p.add_argument("--loader", choices=LOADERS, required=True)
    p.add_argument("--out")
    p.add_argument("--child", action="store_true")
    p.add_argument("--case")
    p.add_argument("--spawn", type=float)
    p.add_argument("--work")
    a = p.parse_args(argv)
    if a.child:
        print("PROBE_JSON " + json.dumps(child(a)), flush=True)
        return 0

    import boltz_profile as bp
    ids = a.ids.split(",")
    if not set(ids) <= set(bp.dev_ids()):
        raise RuntimeError("E_NOT_DEV")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / f"rows_{a.loader}.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"E_EXISTS: {rows_path}")
    with rows_path.open("w", encoding="utf-8") as f:
        for case in ids:
            work = bp.ENVROOT / "work" / out.name / a.loader / case
            work.mkdir(parents=True, exist_ok=False)
            spawn = time.time()
            res = subprocess.run([sys.executable, __file__, "--child", "--loader", a.loader, "--case", case,
                                  "--spawn", repr(spawn), "--work", str(work)],
                                 capture_output=True, text=True, env=dict(os.environ, **bp.CHILD_ENV))
            wall = time.time() - spawn
            (work / "child.log").write_text(res.stdout + res.stderr, encoding="utf-8")
            line = [x for x in res.stdout.splitlines() if x.startswith("PROBE_JSON ")]
            row = json.loads(line[-1][11:]) if res.returncode == 0 and line else {"case": case, "loader": a.loader}
            row.update(rc=res.returncode, wall_s=round(wall, 3))
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
