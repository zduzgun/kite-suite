#!/usr/bin/env python3
"""PyTorch reference for fixed FP32 [1,28,48,48,48] inputs (build/research tool only).

Input spec (identical in the Rust crate, integer-exact):
  splitmix64 stream, state_i = SEED + (i+1)*GAMMA (mod 2^64), z = mix(state_i)
  u24 = z >> 40;  v = u24 / 2^24          (exactly representable in f32)
  kind "uniform_sK": v * 2^-K
  kind "sparse_sK":  (v if ((z >> 8) & 15) == 0 else 0.0) * 2^-K
Flat index i runs in C order over [1,28,48,48,48]; scaling by 2^-K is exact in f32.
"""
import hashlib, json, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
SEED = 20261201
GAMMA = 0x9E3779B97F4A7C15
SHAPE = (1, 28, 48, 48, 48)
N = int(np.prod(SHAPE))
KINDS = ["sparse_s0", "uniform_s0", "sparse_s4", "sparse_s6", "uniform_s6", "uniform_s8"]
NAMES = ["dense_1_3", "dense_1_3_PT_KD_3", "crossdock_default2018_KD_4"]

def make_input(kind):
    fam, sk = kind.split("_s"); k = int(sk)
    with np.errstate(over="ignore"):
        i = np.arange(1, N + 1, dtype=np.uint64)
        z = np.uint64(SEED) + i * np.uint64(GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u24 = (z >> np.uint64(40)).astype(np.uint32)
    v = u24.astype(np.float32) / np.float32(16777216.0)
    if fam == "sparse":
        keep = ((z >> np.uint64(8)) & np.uint64(15)) == 0
        v = np.where(keep, v, np.float32(0.0)).astype(np.float32)
    v = (v * np.float32(2.0 ** -k)).astype(np.float32)
    return v.reshape(SHAPE)

def bits(a): return [int(x) for x in np.asarray(a, dtype=np.float32).reshape(-1).view(np.uint32)]
def run(m, x, dt):
    with torch.no_grad():
        lp, aff = m(x)
    lp = lp.reshape(-1); aff = aff.reshape(-1)
    p1 = torch.exp(lp[1])
    d = {"logprob": [float(v) for v in lp], "prob1": float(p1), "affinity": float(aff[0])}
    if dt == torch.float32:
        d["logprob_bits"] = bits(lp.numpy()); d["prob1_bits"] = bits(p1.numpy())[0]; d["affinity_bits"] = bits(aff.numpy())[0]
    return d

if __name__ == "__main__":
    M, OUT = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    mods = {n: torch.jit.load(os.path.join(M, n + ".pt"), map_location="cpu").eval() for n in NAMES}
    mods64 = {n: torch.jit.load(os.path.join(M, n + ".pt"), map_location="cpu").eval().double() for n in NAMES}
    for kind in KINDS:
        x = make_input(kind)
        ref = {"kind": kind, "seed": SEED, "shape": list(SHAPE), "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
               "input_nonzero": int((x != 0).sum()), "input_sum_f64": float(x.astype(np.float64).sum()),
               "torch": {"version": torch.__version__, "threads": torch.get_num_threads()}, "models": {}}
        xt = torch.from_numpy(x.copy())
        for name in NAMES:
            a = run(mods[name], xt, torch.float32)
            b = run(mods[name], xt, torch.float32)
            ref["models"][name] = {
                "torch_f32": a,
                "torch_f32_rerun_bitwise_identical": a["logprob_bits"] == b["logprob_bits"] and a["affinity_bits"] == b["affinity_bits"],
                "torch_f64_gold": run(mods64[name], xt.double(), torch.float64)}
            print(f"{kind:11s} {name:27s} p1={a['prob1']:.9g} logp1={a['logprob'][1]:.7g} aff={a['affinity']:.7g}  f64 p1={ref['models'][name]['torch_f64_gold']['prob1']:.9g}")
        json.dump(ref, open(os.path.join(OUT, f"reference_{kind}.json"), "w"), indent=1)
    print("wrote", OUT)
