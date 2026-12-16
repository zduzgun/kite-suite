"""R05-SEL2: Vina havuz pozlarini Vina'dan bagimsiz sinyallerle yeniden puanlayip secme.

Adimlar: export (havuz PDBQT -> coklu SDF, agir atomlar pozdan, H RDKit addCoords),
score (WSL; gnina --score_only: vinardo, ad4_scoring, dkoes_scoring, CNN), analyze (ozellikler,
olgu bazli capraz dogrulamali lojistik regresyon, ctrl24 ile eslesik karsilastirma).
Kristal bilgi yalniz etiket (RMSD <= 2 A) ve degerlendirme icin kullanilir; secici ozellikleri kristal icermez.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'tools'))
from vina_comparison_study import read, write, sha  # noqa: E402
import posebusters_compare as pc  # noqa: E402
import r05_select as r5  # noqa: E402

FUNCS = ('vinardo', 'ad4_scoring', 'dkoes_scoring', 'cnn')


def export_one(folder, ctx):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    out = folder/'poses.sdf'
    if out.exists(): return out
    _, poses = r5.read_pool(folder, ctx)
    q = Chem.RemoveHs(ctx.ligand.mol)
    w = Chem.SDWriter(str(out))
    for p in poses:
        m = Chem.Mol(q); conf = m.GetConformer()
        for j, xyz in enumerate(p['xyz']): conf.SetAtomPosition(j, Point3D(*map(float, xyz)))
        mh = Chem.AddHs(m, addCoords=True); mh.SetProp('_Name', f'rank{p["rank"]}')
        mh.SetProp('VINA_SCORE', str(p['score'])); w.write(mh)
    w.close(); return out


def export(study, ids=None):
    study = Path(study); fz = read(study/'protocol_freeze.json'); n = 0
    for ident in (ids or fz['ids']):
        ctx = pc.Context(r5.case(ident))
        for s in r5.SEEDS: export_one(study/'pool'/ident/f's{s}', ctx); n += 1
    print('EXPORTED', n)


def score(study, ids=None):
    study = Path(study); fz = read(study/'protocol_freeze.json'); g = os.path.expanduser('~/lipdock_wsl/bin/gnina_run')
    todo = [(i, s, f) for i in (ids or fz['ids']) for s in r5.SEEDS for f in FUNCS]
    for n, (ident, s, f) in enumerate(todo, 1):
        folder = study/'pool'/ident/f's{s}'; out = folder/f'score_{f}.txt'
        if out.exists(): continue
        c = r5.case(ident)
        cmd = [g, '-r', str(c['receptor']), '-l', str(folder/'poses.sdf'), '--score_only', '--cpu', '4']
        cmd += ['--scoring', f, '--cnn_scoring', 'none'] if f != 'cnn' else []
        t0 = time.perf_counter(); p = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=900)
        tmp = folder/f'score_{f}.tmp'; tmp.write_text(p.stdout+'\n#STDERR\n'+p.stderr+f'\n#EXIT {p.returncode}\n', encoding='utf-8'); tmp.rename(out)
        print(f'score {n}/{len(todo)} {ident} s{s} {f} exit {p.returncode} {time.perf_counter()-t0:.1f} s', flush=True)
    print('DONE score')


def parse_scores(text):
    aff = [float(x) for x in re.findall(r'^Affinity:\s+(-?[\d.]+)', text, re.M)]
    cnn = [float(x) for x in re.findall(r'^CNNscore:\s+(-?[\d.]+)', text, re.M)]
    cnna = [float(x) for x in re.findall(r'^CNNaffinity:\s+(-?[\d.]+)', text, re.M)]
    return aff, cnn, cnna


# ---------------- analiz ----------------
POLAR_R = {'OA', 'NA', 'N', 'O', 'OS', 'NS'}
FEATS = ['d_vina', 'd_vinardo', 'd_ad4', 'd_dkoes', 'r_vina', 'r_vinardo', 'r_ad4', 'r_dkoes',
         'contacts_per_atom', 'buried_frac', 'polar_contacts', 'support']


def receptor_atoms(path):
    xyz, polar = [], []
    for l in open(path):
        if l.startswith(('ATOM', 'HETATM')):
            t = l[77:79].strip()
            if t in ('HD', 'H'): continue
            xyz.append(pc.xyz_of(l)); polar.append(t in POLAR_R)
    return np.array(xyz), np.array(polar)


def case_table(study, ident):
    from scipy.spatial import cKDTree
    c = r5.case(ident); ctx = pc.Context(c); autos = r5.automorphisms(ctx)
    rx, rpol = receptor_atoms(c['receptor']); tree = cKDTree(rx)
    lpol = np.array([ctx.ligand.mol.GetAtomWithIdx(int(i)).GetSymbol() in ('N', 'O') for i in ctx.heavy])
    poses = []
    for s in r5.SEEDS:
        folder = study/'pool'/ident/f's{s}'; _, p = r5.read_pool(folder, ctx)
        sc = {}
        for f in FUNCS:
            aff, cnn, cnna = parse_scores((folder/f'score_{f}.txt').read_text(encoding='utf-8'))
            if len(aff) != len(p): raise ValueError(f'{f} {s}: {len(aff)} skor / {len(p)} poz')
            sc[f] = (aff, cnn)
        for k, q in enumerate(p):
            q.update(vinardo=sc['vinardo'][0][k], ad4=sc['ad4_scoring'][0][k], dkoes=sc['dkoes_scoring'][0][k], cnn=sc['cnn'][1][k])
            n4 = np.array([len(x) for x in tree.query_ball_point(q['xyz'], 4.0)])
            q['contacts_per_atom'] = float(n4.mean()); q['buried_frac'] = float((n4 >= 6).mean())
            pp = tree.query_ball_point(q['xyz'][lpol], 3.3) if lpol.any() else []
            q['polar_contacts'] = float(sum(sum(rpol[j] for j in x) for x in pp))
        poses += p
    for q in poses:
        q['support'] = len({o['seed'] for o in poses if r5.pose_rmsd(q['xyz'], o['xyz'], autos) <= 2.0})
    for f, key in (('vina', 'score'), ('vinardo', 'vinardo'), ('ad4', 'ad4'), ('dkoes', 'dkoes')):
        v = np.array([q[key] for q in poses]); rk = v.argsort().argsort() / max(len(v)-1, 1)
        for q, x, r in zip(poses, v, rk): q['d_'+f] = float(x - v.min()); q['r_'+f] = float(r)
    return poses


def fit_logreg(X, y, l2=1.0, it=50):
    w = np.zeros(X.shape[1]+1); A = np.hstack([X, np.ones((len(X), 1))])
    for _ in range(it):
        p = 1/(1+np.exp(-A@w)); g = A.T@(p-y) + l2*np.r_[w[:-1], 0]
        H = A.T@(A*(p*(1-p))[:, None]) + l2*np.diag(np.r_[np.ones(len(w)-1), 0])
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8: break
    return w


def analyze(study, ids=None):
    study = Path(study); fz = read(study/'protocol_freeze.json'); base = read(study/'analysis.json')
    ctrl = {r['case']: r['ctrl24'] for r in base['rows']}; s0 = {r['case']: r['S0'] for r in base['rows']}
    tables, fails = {}, {}
    for ident in (ids or fz['ids']):
        try: tables[ident] = case_table(study, ident)
        except Exception as e: fails[ident] = repr(e)[:160]
    cases = sorted(tables)
    def pick(ident, key, low=True):
        t = tables[ident]; return (min if low else max)(t, key=lambda q: q[key])['rmsd']
    res = {'S0': {c: s0[c] for c in cases}, 'ctrl24': {c: ctrl[c] for c in cases}}
    for name, key, low in (('vina', 'score', True), ('vinardo', 'vinardo', True), ('ad4', 'ad4', True), ('dkoes', 'dkoes', True), ('cnn_reference', 'cnn', False)):
        res[name] = {c: pick(c, key, low) for c in cases}
    res['ranksum4'] = {c: min(tables[c], key=lambda q: q['r_vina']+q['r_vinardo']+q['r_ad4']+q['r_dkoes'])['rmsd'] for c in cases}
    # olgu bazli 5 kat capraz dogrulama, 5 tekrar
    X_all = {c: np.array([[q[f] for f in FEATS] for q in tables[c]]) for c in cases}
    y_all = {c: np.array([q['rmsd'] <= 2.0 for q in tables[c]], float) for c in cases}
    reps = []; first = None
    for rep in range(5):
        rng = np.random.default_rng(100+rep); order = rng.permutation(cases); folds = np.array_split(order, 5); chosen = {}
        for k in range(5):
            test = set(folds[k]); train = [c for c in cases if c not in test]
            X = np.vstack([X_all[c] for c in train]); y = np.concatenate([y_all[c] for c in train])
            mu, sd = X.mean(0), X.std(0)+1e-9; w = fit_logreg((X-mu)/sd, y)
            for c in test:
                sc = np.hstack([(X_all[c]-mu)/sd, np.ones((len(X_all[c]), 1))])@w
                chosen[c] = tables[c][int(sc.argmax())]['rmsd']
        reps.append(float(np.mean([chosen[c] <= 2 for c in cases])))
        if first is None: first = chosen
    res['logreg_cv'] = first
    X = np.vstack([X_all[c] for c in cases]); y = np.concatenate([y_all[c] for c in cases]); mu, sd = X.mean(0), X.std(0)+1e-9
    w_full = fit_logreg((X-mu)/sd, y)
    summ, pairs = {}, {}; rng = np.random.default_rng(20261003)
    for k, v in res.items():
        summ[k] = float(np.mean([v[c] <= 2 for c in cases]))
        if k != 'ctrl24':
            d = np.array([(v[c] <= 2)-(res['ctrl24'][c] <= 2) for c in cases], float)
            b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            pairs[k] = dict(diff=float(d.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
    oracle = float(np.mean([min(q['rmsd'] for q in tables[c]) <= 2 for c in cases]))
    write(study/'analysis_sel2.json', dict(n=len(cases), failed=fails, features=FEATS, summary=summ, logreg_cv_repeats=reps,
                                          pairs_vs_ctrl24=pairs, oracle=oracle, weights_full=dict(zip(FEATS+['bias'], map(float, w_full))),
                                          note='cnn_reference yalniz tavan referansi; modele girmez. logreg_cv olgu bazli 5 kat CV, 5 tekrar.'))
    print('n', len(cases), 'failed', len(fails), list(fails.items())[:3])
    for k, v in summ.items():
        extra = f" vs ctrl24 {pairs[k]['diff']:+.3f} CI [{pairs[k]['ci95'][0]:+.3f},{pairs[k]['ci95'][1]:+.3f}]" if k in pairs else ''
        print(f'{k:14s} top1 {v:.3f}{extra}')
    print('logreg CV repeats', [round(r, 3) for r in reps], 'oracle', round(oracle, 3))
    print('weights', {k: round(v, 2) for k, v in zip(FEATS+['bias'], w_full)})


if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True)
    for name in ('export', 'score', 'analyze'):
        p = s.add_parser(name); p.add_argument('--study', required=True); p.add_argument('--ids', default='')
    x = a.parse_args(); ids = [i for i in x.ids.split(',') if i] or None
    {'export': export, 'score': score, 'analyze': analyze}[x.cmd](x.study, ids)
