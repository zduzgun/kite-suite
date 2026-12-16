"""Değiştirilmemiş Boltz-2 2.2.1 ile duman testi ve süre profili (Plan 1 Görev 5; boltz_venv).

Yalnız splits/dev_ids.txt vakaları; nihai küme kimlikleri reddedilir. MSA kullanılmaz (`msa: empty`).
Poz kalitesi bu araçta değerlendirilmez; yalnız süre, token sayısı, GPU belleği ve çıkış kodu.

  boltz_profile.py --pick first --n 3 --setting default --out DIR     (duman testi)
  boltz_profile.py --pick sample --n 10 --setting fast --out DIR      (profil)
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/bench_f/inputs"
DEV_IDS = ROOT / "splits/dev_ids.txt"
ENVROOT = Path.home() / "kite2_wsl"
BOLTZ = ENVROOT / "boltz_venv/bin/boltz"
CACHE = ENVROOT / "cache/boltz"
SEED = 20261201
SAMPLE_SEED = 20261020
# Bütün önbellekler ENVROOT/cache altında; ev dizinine dosya saçılmaz.
CHILD_ENV = dict(XDG_CACHE_HOME=str(ENVROOT / "cache/xdg"), TORCH_HOME=str(ENVROOT / "cache/torch"),
                 TRITON_CACHE_DIR=str(ENVROOT / "cache/triton"), BOLTZ_CACHE=str(CACHE),
                 CUDA_CACHE_PATH=str(ENVROOT / "cache/nv"))
SETTINGS = {
    "default": [],
    "fast": ["--recycling_steps", "0", "--sampling_steps", "50", "--diffusion_samples", "1"],
}


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("E_NO_CUDA")


def dev_ids():
    return DEV_IDS.read_text(encoding="utf-8").split()


def pick_ids(pick, n):
    ids = dev_ids()
    if pick == "first":
        return ids[:n]
    return sorted(random.Random(SAMPLE_SEED).sample(ids, n))


def make_yaml(case_dir, out):
    """BENCH_F Boltz girdisi; yalnız protein `msa` değerleri `empty` yapılır."""
    doc = yaml.safe_load((Path(case_dir) / "boltz_girdi.yaml").read_text(encoding="utf-8"))
    for entry in doc["sequences"]:
        if "protein" in entry:
            entry["protein"]["msa"] = "empty"
    out = Path(out)
    out.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out


def token_count(doc):
    from rdkit import Chem
    n = 0
    for entry in doc["sequences"]:
        if "protein" in entry:
            n += len(entry["protein"]["sequence"])
        elif "ligand" in entry:
            n += Chem.MolFromSmiles(entry["ligand"]["smiles"]).GetNumHeavyAtoms()
    return n


class GpuSampler(threading.Thread):
    """1 s aralıklı `nvidia-smi` bellek örneklemesi; en büyük değer MiB."""

    def __init__(self):
        super().__init__(daemon=True)
        # `_stop` adı kullanılmaz: threading.Thread'in iç metodunu ezer (20.10.2026 hatası).
        self.peak, self._halt = 0, threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, int(out.split()[0]))
            except Exception:
                pass
            self._halt.wait(1.0)

    def stop(self):
        self._halt.set()
        self.join()
        return self.peak


def run_one(pdb_id, setting, work):
    case_work = work / setting / pdb_id
    case_work.mkdir(parents=True, exist_ok=False)
    yml = make_yaml(INPUTS / pdb_id, case_work / f"{pdb_id}.yaml")
    tokens = token_count(yaml.safe_load(yml.read_text(encoding="utf-8")))
    cmd = [str(BOLTZ), "predict", str(yml), "--out_dir", str(case_work / "out"), "--cache", str(CACHE),
           "--seed", str(SEED), "--no_kernels", "--override"] + SETTINGS[setting]
    sampler = GpuSampler()
    sampler.start()
    t = time.perf_counter()
    with (case_work / "boltz.log").open("w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **CHILD_ENV)).returncode
    wall = time.perf_counter() - t
    peak = sampler.stop()
    tail = (case_work / "boltz.log").read_text(errors="replace").splitlines()[-5:]
    models = sorted(str(p.relative_to(case_work)) for p in (case_work / "out").rglob("*_model_0.cif"))
    return dict(pdb_id=pdb_id, setting=setting, tokens=tokens, wall_s=round(wall, 2), rc=rc, peak_gpu_mib=peak,
                models=models, error=None if rc == 0 and models else " | ".join(tail), cmd=cmd)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pick", choices=("first", "sample"), required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--setting", choices=tuple(SETTINGS), required=True)
    p.add_argument("--out", required=True, help="artifacts/<damga>_boltz_profile")
    a = p.parse_args(argv)
    require_cuda()
    for d in CHILD_ENV.values():  # önbellek klasörleri yoksa PyTorch önbelleklemeyi kapatır
        Path(d).mkdir(parents=True, exist_ok=True)
    ids = pick_ids(a.pick, a.n)
    allowed = set(dev_ids())
    if not set(ids) <= allowed:
        raise RuntimeError("E_NOT_DEV")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = ENVROOT / "work" / out.name
    rows_path = out / f"rows_{a.pick}_{a.setting}.jsonl"
    if rows_path.exists():
        raise FileExistsError(f"E_EXISTS: {rows_path}")
    with rows_path.open("w", encoding="utf-8") as f:
        for pdb_id in ids:
            row = run_one(pdb_id, a.setting, work)
            row["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(json.dumps({k: row[k] for k in ("pdb_id", "setting", "tokens", "wall_s", "rc", "peak_gpu_mib")}),
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
