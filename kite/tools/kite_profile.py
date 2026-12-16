"""Hızlandırma öncesi süre profili (ölçüm notu, test değil; sonuç üretmez, yalnız ekrana yazar).

_all_terms içindeki blokların payı, ilgili girdi dizileri boşaltılarak (o blok hiç çalışmadan) ölçülen sürenin tam
süreden farkıyla kestirilir. Pozlar kısa bir GA koşusunun son popülasyonudur (cebe yerleşmiş gerçekçi pozlar).
Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_profile.py [vaka_kimliği]
"""
import sys
import time

import numpy as np

from kitedock import evalkit
from kitedock.chromosome import decode_nb
from kitedock.fastscore import _all_terms
from kitedock.ga_core import GAConfig, GAProblem, run_ga
from kitedock.ligand import Ligand
from kitedock.local import refine_pose
from kitedock.receptor import Receptor

NAMES = ("heavy cls grids origin h shape cov_lo cov_hi lo hi root_heavy l_acc l_acc_o l_charge l_nb_ptr l_nb_idx "
         "l_don l_cho p_xyz p_charge p_nb_ptr p_nb_idx p_don p_acc p_acc_o p_cho_xyz p_cho_c eq14 cp_m cp_xyz "
         "clash_pairs clash_rc tq phi0 ttab w").split()
I64 = lambda *s: np.zeros(s, dtype=np.int64)
F64 = lambda *s: np.zeros(s)
BLOCKS = {
    "hb (protein donör H)": dict(p_don=I64(0, 2)),
    "hb (ligand donör H)": dict(l_don=I64(0, 2)),
    "CH...O (ligand C-H)": dict(l_cho=I64(0, 2)),
    "CH...O (protein C-H)": dict(p_cho_xyz=F64(0, 3), p_cho_c=I64(0)),
    "metal": dict(eq14=I64(0), cp_m=I64(0), cp_xyz=F64(0, 3)),
    "iç çakışma": dict(clash_pairs=I64(0, 2), clash_rc=F64(0)),
    "torsiyon": dict(tq=I64(0, 4), phi0=F64(0), ttab=F64(0, 360)),
}


def per_call(args, poses, reps=20):
    for x in poses[:3]:
        _all_terms(x, *args)
    t = time.perf_counter()
    for _ in range(reps):
        for x in poses:
            _all_terms(x, *args)
    return (time.perf_counter() - t) / (reps * len(poses))


def main(ident):
    c = evalkit.load_case(ident)
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    rec = Receptor.from_pdbqt(c["receptor"])
    pr = GAProblem.build(lig, rec, c["box"], cache_dir=evalkit.CACHE / "grids")
    r = run_ga(pr, np.random.SeedSequence(0), GAConfig(pop=20, n_ops=3000))
    poses = [np.ascontiguousarray(x) for x in r.xyz]
    args = list(pr.scorer._args)
    a = dict(zip(NAMES, args))
    print(f"{ident}: ligand {len(lig.xyz0)} atom ({len(a['heavy'])} ağır), {len(a['tq'])} torsiyon dörtlüsü, "
          f"{len(a['clash_pairs'])} çakışma çifti; ligand akseptör {len(a['l_acc'])}, donör H {len(a['l_don'])}, "
          f"C-H {len(a['l_cho'])}; protein (kapsam+pay) donör H {len(a['p_don'])}, akseptör {len(a['p_acc'])}, "
          f"O akseptör {len(a['p_acc_o'])}, C-H {len(a['p_cho_c'])}, metal {len(a['eq14']) + len(a['cp_m'])}")
    full = per_call(args, poses)
    print(f"  _all_terms tam: {full * 1e6:.1f} us/çağrı")
    rest = full
    for name, repl in BLOCKS.items():
        v = [repl.get(n, x) for n, x in zip(NAMES, args)]
        d = full - per_call(v, poses)
        rest -= d
        print(f"  {name:24s} {d * 1e6:7.1f} us ({d / full * 100:5.1f}%)")
    print(f"  {'kalan (PLP ızgara, c_site)':24s} {rest * 1e6:7.1f} us ({rest / full * 100:5.1f}%)")
    out, rt = np.empty_like(poses[0]), np.empty((4, 3))
    ch = r.chroms
    for i in range(3):
        decode_nb(ch[i], *pr.dargs, out, rt)
    t = time.perf_counter()
    for _ in range(20):
        for x in ch:
            decode_nb(x, *pr.dargs, out, rt)
    print(f"  decode_nb: {(time.perf_counter() - t) / (20 * len(ch)) * 1e6:.1f} us/çağrı")
    from kitedock.chromosome import byte_to_delta, rt_to_params
    center = pr.builder.arrays["center"]
    i = int(np.argmin(r.grid_scores))
    rv, tr = rt_to_params(r.rts[i], center)
    refine_pose(pr.builder, pr.scorer, rv, tr, byte_to_delta(ch[i, :pr.spec.n_tors]), max_evals=200)
    t = time.perf_counter()
    p = refine_pose(pr.builder, pr.scorer, rv, tr, byte_to_delta(ch[i, :pr.spec.n_tors]), max_evals=5000)
    dt = time.perf_counter() - t
    print(f"  cila (refine_pose, PoseBuilder): {dt / p['n_evals'] * 1e6:.1f} us/değerlendirme ({p['n_evals']} değ.)")
    t = time.perf_counter()
    run_ga(pr, np.random.SeedSequence(1), GAConfig(n_ops=20000))
    dt = time.perf_counter() - t
    print(f"  run_ga 5x100, 20000 operasyon: {dt:.2f} s ({dt / 20000 * 1e6:.1f} us/operasyon)")


if __name__ == "__main__":
    for ident in (sys.argv[1:] or ["5SIS_JSM"]):
        main(ident)
