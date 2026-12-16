"""Görev 6 ölçüm notu: bir dev vakasında GridScorer.score çağrı süresi ve ReferenceScorer'a oranı (test değil).

Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_time_score.py [vaka_kimliği]
Yalnız ekrana yazar; proje dosyası üretmez.
"""
import sys
import time

import numpy as np

from kitedock import evalkit
from kitedock.fastscore import GridScorer
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor


def main(ident):
    c = evalkit.load_case(ident)
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    rec = Receptor.from_pdbqt(c["receptor"])
    t0 = time.perf_counter()
    g = GridScorer(rec, lig, c["box"])
    t1 = time.perf_counter()
    xyz = lig.build(*lig.fit(evalkit.Context(c).targets[0])[:3])
    g.score(xyz)
    ts = []
    for _ in range(1000):
        s = time.perf_counter()
        g.score(xyz)
        ts.append(time.perf_counter() - s)
    tr = []
    for _ in range(20):
        s = time.perf_counter()
        g.ref.score(xyz)
        tr.append(time.perf_counter() - s)
    print(f"{ident}: kurulum {t1 - t0:.2f} s (ızgara {g.shape.tolist()}), GridScorer ortanca {np.median(ts) * 1e6:.1f} us, "
          f"ReferenceScorer ortanca {np.median(tr) * 1e3:.2f} ms, oran {np.median(tr) / np.median(ts):.0f}x")
    from kitedock.fastpose import PoseBuilder  # Plan 2 Görev 1: poz kurma süresi
    pb, out = PoseBuilder(lig), np.empty_like(lig.xyz0)
    p = (np.array([0.3, -0.2, 0.5]), np.array([0.5, 0.1, -0.2]), np.full(len(lig.rot_bonds), 0.4))
    pb.build(*p, out=out)
    tb = []
    for _ in range(1000):
        s = time.perf_counter()
        pb.build(*p, out=out)
        tb.append(time.perf_counter() - s)
    tl = []
    for _ in range(200):
        s = time.perf_counter()
        lig.build(*p)
        tl.append(time.perf_counter() - s)
    print(f"{ident}: PoseBuilder ortanca {np.median(tb) * 1e6:.1f} us, Ligand.build ortanca {np.median(tl) * 1e6:.1f} us "
          f"({len(lig.rot_bonds)} torsiyon, {len(lig.xyz0)} atom)")
    from kitedock.chromosome import ChromSpec, decode_nb, nb_args, random_chromosome  # Plan 2 Görev 3: çözücü süresi
    from kitedock.site import LigandSites, ProteinSites
    ls, ps = LigandSites(lig), ProteinSites(rec, g)
    spec = ChromSpec(len(lig.rot_bonds), ls, ps)
    args, rt = nb_args(spec, pb, ls, ps), np.empty((4, 3))
    rng = np.random.default_rng(1)
    chroms = [random_chromosome(spec, rng) for _ in range(200)]
    decode_nb(chroms[0], *args, out, rt)
    td = []
    for _ in range(5):
        for ch in chroms:
            s = time.perf_counter()
            decode_nb(ch, *args, out, rt)
            td.append(time.perf_counter() - s)
    print(f"{ident}: decode_nb ortanca {np.median(td) * 1e6:.1f} us (200 rastgele kromozom x 5)")
    from kitedock.ga_core import GAConfig, GAProblem, run_ga  # Plan 2 Görev 4: tam boy GA koşusu (tek süreç)
    pr = GAProblem.build(lig, rec, c["box"], scorer=g)
    run_ga(pr, np.random.SeedSequence(0), GAConfig(pop=20, n_ops=500))       # derleme ve önbellek ısıtma
    s = time.perf_counter()
    r = run_ga(pr, np.random.SeedSequence(1), GAConfig())
    tg = time.perf_counter() - s
    print(f"{ident}: run_ga (5x100, 100000 operasyon) {tg:.2f} s, {r.n_evals} değerlendirme "
          f"({tg / r.n_evals * 1e6:.1f} us/değ.), geçersiz {r.n_invalid}, kopya {r.n_dup}, "
          f"en iyi {r.grid_scores.min():.2f} (başlangıç {r.init_best:.2f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "5SIS_JSM")
