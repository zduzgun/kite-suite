"""R04-PB2: PoseBusters V1 esit kosullu redocking karsilastirmasi (WSL).

Motorlar kendi varsayilan yontem ayarlariyla kosar. Tum motorlar ayni reseptor, ayni ligand konformeri
ve ayni kutuyu kullanir. RMSD reseptor cercevesinde, fit edilmeden, grafik ve stereo eslemeli, simetri dahil.
Hicbir motora kristal koordinat verilmez. Basarisiz kosular paydada kalir.
Alt komutlar: freeze, selftest, run, analyze.
"""
import argparse, csv, datetime as dt, hashlib, itertools, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'tools'))
from vina_comparison_study import read, write, sha  # noqa: E402

PB1 = ROOT/'artifacts/posebusters/20261002T114125Z_pb1_full'
IDS_FILE = ROOT/'data/benchmark_bank/posebusters_v1/common_ready_ids.txt'
IDS_SHA = '4ff3728ac76077105b69e56d7543b01ecd0d9c42020b632777ee1148656b26cf'
ENVROOT = Path(os.path.expanduser('~/lipdock_wsl'))
BIN = {'vina': ENVROOT/'bin/vina', 'qvina': ROOT/'artifacts/dependencies/qvina2/qvina2.1',
       'gnina': ENVROOT/'bin/gnina_run', 'gnina_real': ENVROOT/'bin/gnina'}
SEEDS = (20260926, 20260927, 20260928)
CPU = 4
EXHAUSTIVENESS = 8
TIMEOUT_S = 900
ENGINES = ('lipdock', 'vina', 'qvina', 'gnina', 'gnina_none')
PRIMARY = ('lipdock', 'vina', 'qvina', 'gnina')
BOOT_N, BOOT_SEED = 10000, 20261002


def ids():
    assert sha(IDS_FILE) == IDS_SHA, 'Ortak hazir kimlik listesi degisti'
    out = IDS_FILE.read_text().split(); assert len(out) == len(set(out)) == 222
    return out


def case(ident):
    d = PB1/'cases'/ident; r = read(d/'result.json')
    assert r['status'] == 'prepared_0.2.1', ident
    return dict(id=ident, dir=d, query=d/'query.sdf', ligand_pdbqt=d/'query.pdbqt', receptor=d/'receptor.pdbqt',
                reference=d/'reference_ligand.sdf', box=r['box'])


def version_text(cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[:3]
    except Exception as e: return [repr(e)]


def freeze(parent):
    parent = Path(parent); stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = parent/f'{stamp}_pb2_compare'; out.mkdir(parents=True, exist_ok=False)
    cases = {}
    for i in ids():
        c = case(i)
        cases[i] = {k: sha(c[k]) for k in ('query', 'ligand_pdbqt', 'receptor', 'reference')} | dict(box=c['box'])
    binaries = {n: dict(path=str(p), sha256=sha(p)) for n, p in BIN.items() if n != 'gnina'}
    binaries['gnina_wrapper'] = dict(path=str(BIN['gnina']), sha256=sha(BIN['gnina']))
    fz = dict(
        id='R04-PB2', frozen_utc=dt.datetime.now(dt.timezone.utc).isoformat(), protocol='docs/R04_PB_COMPARISON_PROTOCOL.md',
        ids_file=str(IDS_FILE.relative_to(ROOT)), ids_sha256=IDS_SHA, n_cases=len(cases), prep_study=str(PB1.relative_to(ROOT)),
        prep_cases_sha256=sha(PB1/'cases.json'), seeds=list(SEEDS), cpu=CPU, exhaustiveness=EXHAUSTIVENESS, timeout_s=TIMEOUT_S,
        engines=dict(
            lipdock='lipdock 0.2.1 SearchConfig(seed) varsayilanlari (max_evaluations 6000), tek surec, girdi query.sdf',
            vina='vina 1.2.7 exhaustiveness 8, num_modes 9 ve energy_range 3 varsayilan; --cpu 4',
            qvina='qvina2.1 exhaustiveness 8, num_modes 9 ve energy_range 3 varsayilan; --cpu 4',
            gnina='gnina 1.3 varsayilan: exhaustiveness 8, num_modes 9, cnn_scoring rescore; --cpu 4; GPU',
            gnina_none='gnina 1.3 --cnn_scoring none (varsayilan degil, etiketli ablasyon); --cpu 4'),
        binaries=binaries, versions=dict(vina=version_text([str(BIN['vina']), '--version']),
                                         gnina=version_text([str(BIN['gnina']), '--version'])),
        platform=platform.platform(), python=sys.version, tool_sha256=sha(__file__), cases=cases,
        rmsd=dict(frame='receptor', fit=False, mapping='graph+stereo, symmetry via GetSubstructMatches(useChirality)',
                  top1='motorun kendi cikti sirasinin ilk pozu', top5='ilk 5 poz', success='<= 2.0 A'),
        statistics=dict(unit='case', bootstrap_n=BOOT_N, bootstrap_seed=BOOT_SEED, pairs='6 birincil motor cifti',
                        mcnemar_outcome='3 tohumdan en az 2 sinde top1 <= 2 A'))
    write(out/'protocol_freeze.json', fz); print('FREEZE', out); return out


def command(engine, c, seed, folder):
    poses = str(folder/'poses.pdbqt'); box = []
    for name, key in (('center', 'center_A'), ('size', 'size_A')):
        for ax, v in zip('xyz', c['box'][key]): box += [f'--{name}_{ax}', repr(float(v))]
    if engine in ('vina', 'qvina'):
        return [str(BIN[engine]), '--receptor', str(c['receptor']), '--ligand', str(c['ligand_pdbqt']), '--out', poses, *box,
                '--seed', str(seed), '--cpu', str(CPU), '--exhaustiveness', str(EXHAUSTIVENESS)]
    cmd = [str(BIN['gnina']), '-r', str(c['receptor']), '-l', str(c['ligand_pdbqt']), '-o', poses, *box,
           '--seed', str(seed), '--cpu', str(CPU), '--exhaustiveness', str(EXHAUSTIVENESS)]
    return cmd + (['--cnn_scoring', 'none'] if engine == 'gnina_none' else [])


def verify(study):
    fz = read(study/'protocol_freeze.json')
    assert fz['ids_sha256'] == IDS_SHA and sha(IDS_FILE) == IDS_SHA
    assert fz['tool_sha256'] == sha(__file__), 'Arac dondurmadan sonra degisti'
    for n, b in fz['binaries'].items(): assert sha(b['path']) == b['sha256'], f'{n} ikilisi degisti'
    return fz


def run(study, engine, id_list, seeds, kind):
    study = Path(study); fz = verify(study); assert engine in ENGINES
    base = study/kind/engine; base.mkdir(parents=True, exist_ok=True)
    chosen = id_list or ids(); seeds = seeds or SEEDS
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{ROOT/"src"}:{ROOT/"tools"}')
    if engine in ('vina', 'qvina', 'lipdock'): env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    jobs = [(i, s) for i in chosen for s in seeds]; t_all = time.perf_counter()
    for n, (ident, seed) in enumerate(jobs, 1):
        folder = base/ident/f's{seed}'
        if (folder/'run.json').exists(): continue
        folder.mkdir(parents=True, exist_ok=True)
        c = case(ident); row = dict(engine=engine, case=ident, seed=seed, started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        t0 = time.perf_counter()
        try:
            if engine == 'lipdock':
                from lipdock.config import SearchConfig
                from lipdock_studio.docking_jobs import make_job
                job = make_job(folder, c['query'], c['receptor'], c['box']['center_A'], c['box']['size_A'], SearchConfig(seed=seed))
                cmd = [sys.executable, '-B', '-m', 'lipdock_studio.docking_jobs', '--job', str(job)]
                row.update(job=str(job), directory=str(Path(job).parent))
            else:
                cmd = command(engine, c, seed, folder)
            row['command'] = cmd
            p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=TIMEOUT_S)
            (folder/'launch.log').write_text(p.stdout+'\n'+p.stderr, encoding='utf-8')
            row.update(exit_code=p.returncode, status='completed' if p.returncode == 0 else 'failed')
            if p.returncode == 0:
                if engine == 'lipdock':
                    if read(Path(row['directory'])/'state.json')['status'] != 'completed': row['status'] = 'failed'
                else:
                    out = folder/'poses.pdbqt'
                    if not out.exists() or out.stat().st_size == 0: row['status'] = 'failed'; row['reason'] = 'cikti yok'
                    else: row['output_sha256'] = sha(out)
        except subprocess.TimeoutExpired: row.update(status='timeout')
        except Exception as e: row.update(status='failed', reason=repr(e)[:300])
        row['wall_seconds'] = round(time.perf_counter()-t0, 2)
        write(folder/'run.json', row)
        print(f'{kind}/{engine} {n}/{len(jobs)} {ident} s{seed} {row["status"]} {row["wall_seconds"]} s', flush=True)
    print('DONE', engine, round(time.perf_counter()-t_all), 's')


# ---------------- analiz ----------------
def pdbqt_atoms(lines):
    return [l for l in lines if l.startswith(('ATOM', 'HETATM'))]


def xyz_of(l): return [float(l[30:38]), float(l[38:46]), float(l[46:54])]


class Context:
    """Olgu basina bir kez: ligand, kristal hedefleri, girdi PDBQT haritasi."""
    def __init__(self, c):
        from lipdock.chemistry import Ligand
        from b_stereo_mapping import mapping_targets
        self.c = c; self.ligand = Ligand.from_file(str(c['query']))
        self.targets = mapping_targets(self.ligand, str(c['reference']))
        self.heavy = list(self.ligand.heavy_indices)
        assert self.targets.shape[1] == len(self.heavy)
        text = Path(c['ligand_pdbqt']).read_text(encoding='utf-8'); lines = text.splitlines()
        mapping = {}
        for l in lines:
            if l.startswith('REMARK INDEX MAP'):
                v = list(map(int, l.split()[3:]))
                for a, b in zip(v[::2], v[1::2]): mapping[a] = b
        self.in_atoms = pdbqt_atoms(lines)
        pos = {int(l[6:11]): i for i, l in enumerate(self.in_atoms)}
        self.heavy_pos = [pos[mapping[h+1]] for h in self.heavy]
        self.names = [(l[12:16].strip(), l[77:79].strip()) for l in self.in_atoms]

    def rmsd(self, xyz):
        return float(np.sqrt(np.mean(np.sum((self.targets-xyz[None])**2, axis=2), axis=1)).min())


def pdbqt_models(text):
    models, cur = [], None
    for l in text.splitlines():
        if l.startswith('MODEL'): cur = []
        elif l.startswith('ENDMDL'):
            if cur is not None: models.append(cur)
            cur = None
        elif cur is not None: cur.append(l)
    if not models:
        flat = text.splitlines(); models = [flat]
    return models


def score_of(engine, block):
    s = {}
    for l in block:
        if l.startswith('REMARK VINA RESULT:'): s['score'] = float(l.split()[3])
        elif l.startswith('REMARK minimizedAffinity'): s['score'] = float(l.split()[2])
        elif l.startswith('REMARK CNNscore'): s['cnn_score'] = float(l.split()[2])
        elif l.startswith('REMARK CNNaffinity'): s['cnn_affinity'] = float(l.split()[2])
    return s


def rmsd_from_pdbqt_text(text, ctx, engine='vina'):
    poses = []
    for rank, block in enumerate(pdbqt_models(text), 1):
        atoms = pdbqt_atoms(block)
        if len(atoms) != len(ctx.in_atoms): raise ValueError('Cikti atom sayisi girdiden farkli')
        if [(l[12:16].strip(), l[77:79].strip()) for l in atoms] != ctx.names: raise ValueError('Cikti atom sirasi girdiden farkli')
        xyz = np.array([xyz_of(atoms[i]) for i in ctx.heavy_pos])
        poses.append(dict(rank=rank, rmsd_A=ctx.rmsd(xyz), **score_of(engine, block)))
    if not poses: raise ValueError('Poz yok')
    return poses


def analyze_run(engine, ctx, row):
    if row['status'] != 'completed': return dict(status='run_'+row['status'], reason=row.get('reason', ''))
    if engine == 'lipdock':
        from rdkit import Chem
        root = Path(row['directory']); folder = root/'result'
        assert read(root/'state.json')['status'] == 'completed'
        summary = read(folder/'summary.json'); records = read(folder/'poses.json')
        assert summary['version'] == '0.2.1' and summary['objective_calls'] == 6000, 'LIPDock surum veya butce beklenenden farkli'
        assert summary['config']['seed'] == row['seed'] and summary['config']['max_evaluations'] == 6000
        assert summary['box']['center_A'] == ctx.c['box']['center_A'] and summary['box']['size_A'] == ctx.c['box']['size_A']
        with (folder/'poses.sdf').open('rb') as stream: mols = list(Chem.ForwardSDMolSupplier(stream, removeHs=False))
        assert len(mols) == len(records) == summary['archive_size'] and records
        poses = []
        for rank, (mol, rec) in enumerate(zip(mols, records), 1):
            assert mol is not None and mol.GetNumAtoms() == ctx.ligand.mol.GetNumAtoms() and mol.GetProp('RANK') == str(rank)
            poses.append(dict(rank=rank, score=rec['score'], rmsd_A=ctx.rmsd(mol.GetConformer().GetPositions()[ctx.heavy])))
        assert [p['score'] for p in poses] == sorted(p['score'] for p in poses) and abs(poses[0]['score']-summary['best_score']) < 1e-9
        return dict(status='analyzed', top1_rmsd_A=poses[0]['rmsd_A'], top5_rmsd_A=min(p['rmsd_A'] for p in poses[:5]),
                    best_recorded_rmsd_A=min(p['rmsd_A'] for p in poses), top1_score=poses[0]['score'], n_poses=len(poses))
    out = Path(row['command'][row['command'].index('--out' if engine in ('vina', 'qvina') else '-o')+1])
    if sha(out) != row['output_sha256']: raise ValueError('Cikti hash degisti')
    p = rmsd_from_pdbqt_text(out.read_text(encoding='utf-8'), ctx, engine)
    return dict(status='analyzed', top1_rmsd_A=p[0]['rmsd_A'], top5_rmsd_A=min(x['rmsd_A'] for x in p[:5]),
                best_recorded_rmsd_A=min(x['rmsd_A'] for x in p), top1_score=p[0].get('score'), top1_cnn_score=p[0].get('cnn_score'), n_poses=len(p))


def selftest(n_cases=3):
    """RMSD olcumunu sentetik pozlarla sinar: kristal poz 0, +1 A oteleme 1."""
    for ident in ids()[:n_cases]:
        ctx = Context(case(ident)); text = Path(ctx.c['ligand_pdbqt']).read_text(encoding='utf-8')
        atoms = pdbqt_atoms(text.splitlines()); native = ctx.targets[0]
        def build(shift):
            lines = []
            k = {p: i for i, p in enumerate(ctx.heavy_pos)}
            for i, l in enumerate(atoms):
                if i in k:
                    x = native[k[i]]+np.array([shift, 0, 0]); l = l[:30]+f'{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}'+l[54:]
                lines.append(l)
            return 'MODEL 1\n'+'\n'.join(lines)+'\nENDMDL\n'
        r0 = rmsd_from_pdbqt_text(build(0.0), ctx)[0]['rmsd_A']; r1 = rmsd_from_pdbqt_text(build(1.0), ctx)[0]['rmsd_A']
        assert r0 < 2e-3, (ident, r0); assert 0.0 < r1 <= 1.002, (ident, r1)
        print('SELFTEST', ident, 'heavy', len(ctx.heavy), 'esleme', len(ctx.targets), 'rmsd0', round(r0, 4), 'rmsd+1A', round(r1, 4))
    print('SELFTEST OK')


def analyze(study, kind):
    study = Path(study); fz = verify(study); rows, bad_cases, ctxs = [], {}, {}
    for ident in ids():
        try: ctxs[ident] = Context(case(ident))
        except Exception as e: bad_cases[ident] = repr(e)[:200]
    for engine in ENGINES:
        for ident in ids():
            if ident in bad_cases: continue
            for seed in SEEDS:
                f = study/kind/engine/ident/f's{seed}'/'run.json'
                if not f.exists(): rows.append(dict(engine=engine, case=ident, seed=seed, status='not_run')); continue
                row = read(f); rec = dict(engine=engine, case=ident, seed=seed, wall_seconds=row['wall_seconds'])
                try: rec.update(analyze_run(engine, ctxs[ident], row))
                except Exception as e: rec.update(status='analysis_error', reason=repr(e)[:200])
                rows.append(rec)
    # olgu duzeyi
    def val(r, k, thr=2.0):
        return 1.0 if r.get('status') == 'analyzed' and r[k] <= thr else 0.0
    keep = [i for i in ids() if i not in bad_cases]
    per = {e: {} for e in ENGINES}
    for e in ENGINES:
        for i in keep:
            rs = [r for r in rows if r['engine'] == e and r['case'] == i and r['status'] != 'not_run']
            if not rs: continue
            per[e][i] = dict(top1=np.mean([val(r, 'top1_rmsd_A') for r in rs]), top5=np.mean([val(r, 'top5_rmsd_A') for r in rs]),
                             seeds_ok=sum(val(r, 'top1_rmsd_A') for r in rs), n_seeds=len(rs))
    summary = {}
    for e in ENGINES:
        d = per[e]
        if not d: continue
        rr = [r for r in rows if r['engine'] == e and r['status'] == 'analyzed']
        statuses = {}
        for r in rows:
            if r['engine'] == e and r['status'] != 'not_run': statuses[r['status']] = statuses.get(r['status'], 0)+1
        summary[e] = dict(cases=len(d), top1=float(np.mean([v['top1'] for v in d.values()])), top5=float(np.mean([v['top5'] for v in d.values()])),
                          median_top1_rmsd_A=float(np.median([r['top1_rmsd_A'] for r in rr])) if rr else None,
                          median_wall_s=float(np.median([r['wall_seconds'] for r in rows if r['engine'] == e and r['status'] != 'not_run'])),
                          run_status=statuses, all_seeds_ok=sum(v['seeds_ok'] == v['n_seeds'] for v in d.values()),
                          no_seed_ok=sum(v['seeds_ok'] == 0 for v in d.values()))
    rng = np.random.default_rng(BOOT_SEED); pairs = []
    from scipy.stats import binomtest
    for a, b in list(itertools.combinations(PRIMARY, 2))+[('gnina', 'gnina_none'), ('gnina_none', 'vina')]:
        common = [i for i in keep if i in per[a] and i in per[b]]
        if not common: continue
        x = np.array([per[a][i]['top1'] for i in common]); y = np.array([per[b][i]['top1'] for i in common]); diff = x-y
        idx = rng.integers(0, len(common), size=(BOOT_N, len(common))); boots = diff[idx].mean(axis=1)
        ma = np.array([per[a][i]['seeds_ok'] >= 2 for i in common]); mb = np.array([per[b][i]['seeds_ok'] >= 2 for i in common])
        n10, n01 = int((ma & ~mb).sum()), int((~ma & mb).sum())
        p = binomtest(n10, n10+n01, 0.5).pvalue if n10+n01 else 1.0
        pairs.append(dict(a=a, b=b, primary=(a in PRIMARY and b in PRIMARY), cases=len(common), diff_top1=float(diff.mean()),
                          ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], mcnemar_a_only=n10, mcnemar_b_only=n01, mcnemar_p=float(p)))
    write(study/f'analysis_{kind}.json', dict(kind=kind, n_ids=len(ids()), excluded_rmsd_unavailable=bad_cases, summary=summary, pairs=pairs, runs=rows,
                                              note='Ana ozet yalnizca primary=true ciftleri; ablasyon etiketlidir.'))
    with (study/f'runs_{kind}.csv').open('w', encoding='utf-8-sig', newline='') as s:
        fields = ['engine', 'case', 'seed', 'status', 'top1_rmsd_A', 'top5_rmsd_A', 'best_recorded_rmsd_A', 'top1_score', 'top1_cnn_score', 'n_poses', 'wall_seconds', 'reason']
        w = csv.DictWriter(s, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    print(json.dumps(dict(excluded=len(bad_cases), summary=summary), indent=1))
    for p in pairs: print('PAIR', p['a'], 'vs', p['b'], 'diff', round(p['diff_top1'], 3), 'CI', [round(v, 3) for v in p['ci95']], 'McNemar', p['mcnemar_a_only'], p['mcnemar_b_only'], round(p['mcnemar_p'], 4))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True)
    f = s.add_parser('freeze'); f.add_argument('--out', default=str(ROOT/'artifacts/posebusters'))
    s.add_parser('selftest')
    r = s.add_parser('run'); r.add_argument('--study', required=True); r.add_argument('--engine', required=True, choices=ENGINES)
    r.add_argument('--ids', default=''); r.add_argument('--seeds', default=''); r.add_argument('--kind', default='runs', choices=('runs', 'calibration'))
    z = s.add_parser('analyze'); z.add_argument('--study', required=True); z.add_argument('--kind', default='runs', choices=('runs', 'calibration'))
    x = a.parse_args()
    if x.cmd == 'freeze': freeze(x.out)
    elif x.cmd == 'selftest': selftest()
    elif x.cmd == 'run': run(x.study, x.engine, [i for i in x.ids.split(',') if i], [int(v) for v in x.seeds.split(',') if v], x.kind)
    else: analyze(x.study, x.kind)
