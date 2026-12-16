"""R05-SEL: Vina cekirdegi + LIPDock poz secimi katmani (gelistirme asamasi).

Arama Vina 1.2.7 ikilisidir; yenilik yalniz secim katmanindadir: ayni olgu icin bagimsiz tohum
havuzlarindan, kristal bilgisi kullanmadan, tek bir top-1 poz secmek.
Gelistirme kumesi: R04-PB1 'prepared_m1_only' 186 olgu (R04-PB2 test kumesi olan 222 olgudan ayrik).
Test kumesi (222) yalniz secici donduruldukten sonra kullanilir.
Kollar: pool = 3 tohum x exhaustiveness 8, num_modes 20, energy_range 5;
        ctrl24 = tek tohum exhaustiveness 24 (havuzla esit hesap, Vina varsayilan cikti ayarlari).
Alt komutlar: freeze, run, analyze.
"""
import argparse, datetime as dt, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'tools'))
from vina_comparison_study import read, write, sha  # noqa: E402
import posebusters_compare as pc  # noqa: E402

PB1 = pc.PB1
VINA = pc.BIN['vina']
SEEDS = (20260926, 20260927, 20260928)
CPU = 4
TIMEOUT_S = 900
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
CLUSTER_A = 2.0


def id_set(name):
    rows = read(PB1/'cases.json')
    if name == 'dev': ids = sorted(r['id'] for r in rows if r['status'] == 'prepared_m1_only')
    elif name == 'test': ids = pc.ids()
    else: raise ValueError(name)
    return ids


def case(ident):
    d = PB1/'cases'/ident; r = read(d/'result.json')
    assert r['status'] in ('prepared_0.2.1', 'prepared_m1_only'), ident
    return dict(id=ident, dir=d, query=d/'query.sdf', ligand_pdbqt=d/'query.pdbqt', receptor=d/'receptor.pdbqt',
                reference=d/'reference_ligand.sdf', box=r['box'])


def freeze(parent, which):
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path(parent)/f'{stamp}_r05_{which}'; out.mkdir(parents=True, exist_ok=False)
    ids = id_set(which)
    write(out/'protocol_freeze.json', dict(
        id='R05-SEL', set=which, ids=ids, n=len(ids), prep_cases_sha256=sha(PB1/'cases.json'),
        vina=dict(path=str(VINA), sha256=sha(VINA)), seeds=list(SEEDS), cpu=CPU, timeout_s=TIMEOUT_S,
        arms=dict(pool='3 tohum x --exhaustiveness 8 --num_modes 20 --energy_range 5',
                  ctrl24='tohum 20260926, --exhaustiveness 24, num_modes/energy_range varsayilan (9/3)'),
        selectors=dict(S0='tohum 20260926 havuzunun Vina top-1 pozu (exh 8 taban)',
                       S1='3 havuzdaki en iyi Vina skorlu poz',
                       S2='en cok tohum tarafindan bulunan kume (2.0 A, simetri dahil), esitlikte en iyi skor',
                       S4='kume puani = kumenin en iyi skoru - lambda*(destek-1); lambda gelistirmede secilir'),
        lambdas=list(LAMBDAS), cluster_A=CLUSTER_A, tool_sha256=sha(__file__),
        note='Gelistirme kumesinde secici secimi serbesttir; test kumesinde secici ve lambda donmus olarak uygulanir.'))
    print('FREEZE', out); return out


def box_args(c):
    a = []
    for name, key in (('center', 'center_A'), ('size', 'size_A')):
        for ax, v in zip('xyz', c['box'][key]): a += [f'--{name}_{ax}', repr(float(v))]
    return a


def run(study, arm):
    study = Path(study); fz = read(study/'protocol_freeze.json')
    assert sha(VINA) == fz['vina']['sha256'] and fz['tool_sha256'] == sha(__file__), 'Arac veya ikili degisti'
    jobs = [(i, s) for i in fz['ids'] for s in (SEEDS if arm == 'pool' else SEEDS[:1])]
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for n, (ident, seed) in enumerate(jobs, 1):
        folder = study/arm/ident/f's{seed}'
        if (folder/'run.json').exists(): continue
        folder.mkdir(parents=True, exist_ok=True); c = case(ident)
        extra = ['--exhaustiveness', '8', '--num_modes', '20', '--energy_range', '5'] if arm == 'pool' else ['--exhaustiveness', '24']
        cmd = [str(VINA), '--receptor', str(c['receptor']), '--ligand', str(c['ligand_pdbqt']), '--out', str(folder/'poses.pdbqt'),
               *box_args(c), '--seed', str(seed), '--cpu', str(CPU), *extra]
        row = dict(arm=arm, case=ident, seed=seed, command=cmd); t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors='replace', timeout=TIMEOUT_S)
            (folder/'launch.log').write_text(p.stdout+'\n'+p.stderr, encoding='utf-8')
            ok = p.returncode == 0 and (folder/'poses.pdbqt').exists() and (folder/'poses.pdbqt').stat().st_size > 0
            row.update(exit_code=p.returncode, status='completed' if ok else 'failed')
            if ok: row['output_sha256'] = sha(folder/'poses.pdbqt')
            else: row['reason'] = (p.stderr or p.stdout)[-300:]
        except subprocess.TimeoutExpired: row.update(status='timeout')
        row['wall_seconds'] = round(time.perf_counter()-t0, 2); write(folder/'run.json', row)
        print(f'{arm} {n}/{len(jobs)} {ident} s{seed} {row["status"]} {row["wall_seconds"]} s', flush=True)
    print('DONE', arm)


def automorphisms(ctx):
    from rdkit import Chem
    q = Chem.RemoveHs(ctx.ligand.mol)
    m = q.GetSubstructMatches(q, uniquify=False, useChirality=True, maxMatches=4096)
    return np.array(m)


def pose_rmsd(a, b, autos):
    return float(np.sqrt(np.mean(np.sum((a[None]-b[autos])**2, axis=2), axis=1)).min())


def read_pool(folder, ctx):
    row = read(folder/'run.json')
    if row['status'] != 'completed': return row, []
    text = (folder/'poses.pdbqt').read_text(encoding='utf-8'); poses = []
    for rank, block in enumerate(pc.pdbqt_models(text), 1):
        atoms = pc.pdbqt_atoms(block)
        if [(l[12:16].strip(), l[77:79].strip()) for l in atoms] != ctx.names: raise ValueError('atom sirasi farkli')
        xyz = np.array([pc.xyz_of(atoms[i]) for i in ctx.heavy_pos])
        poses.append(dict(seed=row['seed'], rank=rank, score=pc.score_of('vina', block)['score'], xyz=xyz, rmsd=ctx.rmsd(xyz)))
    return row, poses


def select(poses, autos, lam):
    """Kristal bilgisi kullanmadan secim; poses: 3 tohum havuzu."""
    order = sorted(range(len(poses)), key=lambda k: poses[k]['score']); clusters = []
    for k in order:
        for cl in clusters:
            if pose_rmsd(poses[cl[0]]['xyz'], poses[k]['xyz'], autos) <= CLUSTER_A: cl.append(k); break
        else: clusters.append([k])
    def support(cl): return len({poses[k]['seed'] for k in cl})
    s0 = min((p for p in poses if p['seed'] == SEEDS[0]), key=lambda p: p['rank'])
    s1 = poses[order[0]]
    best2 = max(clusters, key=lambda cl: (support(cl), len(cl), -poses[cl[0]]['score']))
    s2 = poses[best2[0]]
    s4 = {l: poses[min(clusters, key=lambda cl: poses[cl[0]]['score']-l*(support(cl)-1))[0]] for l in lam}
    return s0, s1, s2, s4, len(clusters)


def analyze(study, lam_fixed=None):
    study = Path(study); fz = read(study/'protocol_freeze.json'); rows = []; fails = {}
    for ident in fz['ids']:
        try:
            ctx = pc.Context(case(ident)); autos = automorphisms(ctx); pools = []
            for s in SEEDS:
                r, p = read_pool(study/'pool'/ident/f's{s}', ctx)
                if r['status'] != 'completed': raise ValueError(f'pool {s} {r["status"]}')
                pools += p
            rc, pctrl = read_pool(study/'ctrl24'/ident/f's{SEEDS[0]}', ctx) if (study/'ctrl24'/ident).exists() else (None, [])
            s0, s1, s2, s4, ncl = select(pools, autos, LAMBDAS)
            rows.append(dict(case=ident, S0=s0['rmsd'], S1=s1['rmsd'], S2=s2['rmsd'], **{f'S4_{l}': s4[l]['rmsd'] for l in LAMBDAS},
                             ctrl24=pctrl[0]['rmsd'] if pctrl else None, oracle=min(p['rmsd'] for p in pools), n_pool=len(pools), n_clusters=ncl,
                             heavy=len(ctx.heavy)))
        except Exception as e: fails[ident] = repr(e)[:160]
    keys = ['S0', 'S1', 'S2', *[f'S4_{l}' for l in LAMBDAS], 'ctrl24', 'oracle']
    summ = {k: dict(n=sum(r[k] is not None for r in rows), top1_le2=float(np.mean([r[k] <= 2 for r in rows if r[k] is not None])) if rows else None) for k in keys}
    rng = np.random.default_rng(20261003); pairs = {}
    for k in keys[:-1]:
        both = [r for r in rows if r[k] is not None and r['ctrl24'] is not None]
        if not both or k == 'ctrl24': continue
        d = np.array([(r[k] <= 2)-(r['ctrl24'] <= 2) for r in both], float)
        b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        pairs[k+'_vs_ctrl24'] = dict(n=len(d), diff=float(d.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
    write(study/'analysis.json', dict(set=fz['set'], n_ids=len(fz['ids']), failed=fails, summary=summ, pairs=pairs, rows=rows))
    print('analyzed', len(rows), 'failed', len(fails), list(fails.items())[:5])
    for k in keys: print(f'{k:10s} n={summ[k]["n"]:4d} top1<=2A {summ[k]["top1_le2"]:.3f}')
    for k, v in pairs.items(): print(k, 'diff', round(v['diff'], 3), 'CI', [round(x, 3) for x in v['ci95']])


if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True)
    f = s.add_parser('freeze'); f.add_argument('--set', required=True, choices=('dev', 'test')); f.add_argument('--out', default=str(ROOT/'artifacts/r05_select'))
    r = s.add_parser('run'); r.add_argument('--study', required=True); r.add_argument('--arm', required=True, choices=('pool', 'ctrl24'))
    z = s.add_parser('analyze'); z.add_argument('--study', required=True)
    x = a.parse_args()
    if x.cmd == 'freeze': freeze(x.out, x.set)
    elif x.cmd == 'run': run(x.study, x.arm)
    else: analyze(x.study)
