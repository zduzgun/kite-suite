"""BENCH_F_KOMPLEKSLER paketleyici (kullanıcı isteği 18.10.2026).

Dondurulmuş BENCH_F satırlarından yalnız okuma yapar; hiçbir analiz, eşik ya da
satır değişmez. Her vaka için ham girdileri, seçilmiş docked ligandları (SDF),
reseptörle birleşik kompleksleri (PDB.gz) ve sonuç tablolarını yazar.
Seçim kuralları f3_rows.py (H2, Vina, GNINA) ve f3_rows_boltz.py (Boltz-2) ile
aynıdır; her 'ok' satırın RMSD'si yeniden hesaplanıp dondurulmuş değerle
karşılaştırılır (makbuzda).
"""
import argparse, csv, gzip, hashlib, json, math, os, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools'), str(ROOT / 'package')]
OUT = ROOT / 'BENCH_F_KOMPLEKSLER'
HOME = Path.home()
WORK = HOME / 'kite_wsl/work'
A = ROOT / 'artifacts'
V3 = A / '20261012T014434Z_bench_f3_v3'
H2_ROWS = WORK / '20261012T014434Z_bench_f3_v3/rows.jsonl'
H2_ROWS_SHA = '57ba1123'
B_ROWS = A / '20261018T091508Z_bench_f3_boltz_rows/rows/rows_boltz2.jsonl'
B_ROWS_SHA = 'e1a15a60cd7ba5ffb56aaddc4bbf966a3cbb491a3df4ea00d1bfd05d74f46bd1'
BOLTZ = WORK / '20261012T201150Z_bench_f2_boltz_colab_v3'
BUN = BOLTZ / 'delivery_final/boltz_package'
MAP = A / '20261018T090226Z_bench_f3_residue_map_v3/residue_maps'
EXTRACT = WORK / '20261010T152726Z_bench_f1/extract_attempt2'
NOT_RUN = A / '20261018T091219Z_stageB_big_exclusion/not_run_big.txt'
DIAG = A / '20261018T094000Z_boltz_mapping_diag'
FIG = A / '20261018T100000Z_bench_f_figures'
SEEDS = (20261201, 20261202, 20261203)
ARMS = ('h2', 'gnina', 'vina', 'boltz2')
TOL = 1e-6


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def init_worker():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    global R, BZ, ORDER, SEQS
    from bench_f import f3_rows as R
    from bench_f import f3_rows_boltz as BZ
    ORDER = R.module(ROOT / 'package/kite_judge/dock_pipeline.py', 'kite_judge.dock_pipeline').arm_order
    SEQS = read(BUN / 'chain_sequences.json')


CHAIN_POOL = 'ZYXWVUTSRQPONMLKJIHGFEDCBA0123456789abcdefghijklmnopqrstuvwxyz'


def shorten_chains(structure):
    """PDB tek karakter zincir adi ister; uzun adlar (or. A-2) bos harflere eslenir."""
    model = structure[0]
    used = {ch.name for ch in model if len(ch.name) == 1}
    free = [c for c in reversed(CHAIN_POOL) if c not in used]
    mapping = {}
    for ch in model:
        if len(ch.name) != 1:
            mapping[ch.name] = free.pop(0)
            ch.name = mapping[ch.name]
    return mapping


def ligand_pdb(mol, offset, chain='Z'):
    """Ligand PDB block; serials shifted after the receptor, residue LIG."""
    from rdkit import Chem
    out = []
    for line in Chem.MolToPDBBlock(mol).splitlines():
        rec = line[:6]
        if rec in ('HETATM', 'ATOM  '):
            serial = int(line[6:11]) + offset
            line = 'HETATM' + f'{serial:5d}' + line[11:17] + 'LIG' + ' ' + chain + line[22:]
            out.append(line)
        elif rec == 'CONECT':
            nums = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5) if line[i:i + 5].strip()]
            out.append('CONECT' + ''.join(f'{n + offset:5d}' for n in nums))
    return out


def receptor_lines(text):
    lines = [l for l in text.splitlines() if l[:6] in ('ATOM  ', 'HETATM', 'TER   ')]
    serials = [int(l[6:11]) for l in lines if l[:6] in ('ATOM  ', 'HETATM') and l[6:11].strip().isdigit()]
    return lines, (max(serials) if serials else 0)


def write_complex(path, receptor_text, mol, header):
    lines, offset = receptor_lines(receptor_text)
    used = {l[21] for l in lines if len(l) > 21}
    chain = next(c for c in CHAIN_POOL if c not in used)
    header = header + [f'ligand zinciri: {chain}']
    body = ['REMARK   1 ' + h for h in header] + lines + ['TER'] + ligand_pdb(mol, offset, chain) + ['END']
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=6) as f:
        f.write('\n'.join(body) + '\n')


MOTOR_NAMES = {'kite': 'KITE', 'vina': 'AutoDock Vina', 'gnina': 'GNINA 1.3.3', 'boltz2': 'Boltz-2'}
ARM_NAMES = {'h2': 'KITE H2 (havuzdan secim)', 'vina': 'AutoDock Vina', 'gnina': 'GNINA 1.3.3', 'boltz2': 'Boltz-2'}
POOL_PROPS = {'KITE_JUDGE_RANK': 'HAVUZ_SIRASI', 'KITE_JUDGE_SOURCE': None, 'KITE_JUDGE_ENGINE_RANK': 'MOTOR_ICI_SIRA',
              'KITE_JUDGE_H2': 'SKOR_H2', 'KITE_JUDGE_H1_PROB': 'SKOR_H1_OLASILIK',
              'KITE_JUDGE_CHEMPLP': 'SKOR_CHEMPLP', 'KITE_JUDGE_VINA': 'SKOR_VINA'}


def pose_motor(arm, mol):
    """Pozu ureten motor: H2 ve Vina havuz pozlarinda kite-judge kaynak alani."""
    if arm in ('gnina', 'boltz2'):
        return MOTOR_NAMES[arm]
    return MOTOR_NAMES[mol.GetProp('KITE_JUDGE_SOURCE')]


def write_sdf(path, mol, props, title):
    """Poz koordinatlari aynen; ozellikler motor adiyla yeniden adlandirilir."""
    from rdkit import Chem
    m = Chem.Mol(mol)
    old = {k: m.GetProp(k) for k in m.GetPropNames()}
    for k in list(old):
        m.ClearProp(k)
    m.SetProp('_Name', title)
    for k, v in props.items():
        m.SetProp(k, '' if v is None else str(v))
    for k, v in old.items():
        if k in POOL_PROPS:
            if POOL_PROPS[k]:
                m.SetProp(POOL_PROPS[k], v)
        elif k.startswith('KITE_JUDGE_'):
            m.SetProp('HAVUZ_' + k[len('KITE_JUDGE_'):], v)
        else:
            m.SetProp(k, v)
    with Chem.SDWriter(str(path)) as w:
        w.write(m)


def check(rmsd_new, frozen):
    if frozen.get('status') == 'E_MAPPING':
        return 'MAPPING_DIFFERS'
    if frozen.get('status') != 'ok' or frozen.get('rmsd') is None:
        return 'not_ok'
    return 'match' if abs(rmsd_new - frozen['rmsd']) <= TOL else 'MISMATCH'


def docking_case(job):
    ident, tasks, frozen = job
    from rdkit import Chem
    out = dict(pdb_id=ident, files=0, checks={}, errors=[], motors={})
    lig_dir, cx_dir = OUT / '01_DOCKED_LIGANDLAR' / ident, OUT / '02_KOMPLEKSLER' / ident
    lig_dir.mkdir(parents=True, exist_ok=True); cx_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        seed = task['seed']
        try:
            receptor = Path(task['receptor']).read_text()
            picks = {}
            if task['gnina_status'] == 'OK':
                sup = Chem.SDMolSupplier(task['gnina_sdf'], removeHs=False)
                if len(sup) and sup[0] is not None:
                    picks['gnina'] = sup[0]
            if not task['kite_failure']:
                src = Path(task['kite_source'])
                with (src / 'features.tsv').open() as f:
                    feats = list(csv.DictReader(f, delimiter='\t'))
                sel = R.selection(feats, ORDER)
                ranked = list(Chem.SDMolSupplier(str(src / 'ranked_poses.sdf'), removeHs=False))
                pool = R.original_pool(ranked, task['metadata']['order'])
                for arm in ('h2', 'vina'):
                    if pool[sel[arm]] is not None:
                        picks[arm] = pool[sel[arm]]
            for arm, mol in picks.items():
                fr = frozen.get((arm, seed), {})
                try:
                    new = R.mapped_rmsd(mol, task['reference'])
                    c = check(new, fr)
                except Exception:
                    c = 'mapping_failed' if fr.get('status') == 'E_MAPPING' else 'MAPPING_DIFFERS'
                out['checks'][c] = out['checks'].get(c, 0) + 1
                name = f'{ident}_{arm}_{seed}'
                motor = pose_motor(arm, mol)
                out['motors'][f'{arm}|{seed}'] = motor
                props = dict(POZ_URETEN_MOTOR=motor, KOL=ARM_NAMES[arm], PDB_ID=ident, TOHUM=seed,
                             DURUM=fr.get('status'), RMSD_DONDURULMUS=fr.get('rmsd'), SKOR_KOL=fr.get('score'),
                             PB_GECERLI=fr.get('pb_valid'))
                write_sdf(lig_dir / (name + '.sdf'), mol, props, f'{name} motor={motor}')
                write_complex(cx_dir / (name + '.pdb.gz'), receptor, mol,
                              [f'BENCH_F {ident} kol={arm} tohum={seed} durum={fr.get("status")} rmsd={fr.get("rmsd")}',
                               f'poz ureten motor: {motor}; secen kol: {ARM_NAMES[arm]}',
                               'reseptor: F2 prepared/repaired.pdb; ligand: secilmis docked poz (resname LIG)'])
                out['files'] += 2
        except Exception as e:
            out['errors'].append(dict(seed=seed, arm='docking', error=type(e).__name__, message=str(e)[:200]))
    return out


def boltz_case(job):
    ident, seeds, frozen = job
    import gemmi, numpy as np
    from rdkit import Chem
    out = dict(pdb_id=ident, files=0, checks={}, errors=[], motors={})
    lig_dir, cx_dir = OUT / '01_DOCKED_LIGANDLAR' / ident, OUT / '02_KOMPLEKSLER' / ident
    lig_dir.mkdir(parents=True, exist_ok=True); cx_dir.mkdir(parents=True, exist_ok=True)
    try:
        rec = read(MAP / (ident + '.json'))
        ref_path = EXTRACT / ident / 'crystal_ligand.sdf'
        with open(ref_path, 'rb') as h:
            ref = next(Chem.ForwardSDMolSupplier(h, removeHs=False))
        xyz = np.asarray([ref.GetConformer().GetAtomPosition(a.GetIdx()) for a in ref.GetAtoms() if a.GetAtomicNum() > 1])
        cry = gemmi.read_structure(rec['source'])
        smiles = BZ.yaml_inputs(BUN / 'cases' / (ident + '.yaml'))[1]
        cca = BZ.crystal_ca_positions(cry, rec['chains'])
    except Exception as e:
        out['errors'].append(dict(seed=None, arm='boltz2', error=type(e).__name__, message=str(e)[:200]))
        return out
    for seed in seeds:
        fr = frozen.get(('boltz2', seed), {})
        try:
            model = BOLTZ / 'combined/run/results' / ident / str(seed) / (ident + '_model_0.cif')
            pred = gemmi.read_structure(str(model))
            pca = BZ.predicted_ca_positions(pred, SEQS[ident])
            keys = BZ.pocket_positions(rec['chains'], cca, xyz)
            rot, tr = BZ.pocket_transform(cca, pca, keys)
            tf = BZ.transform_structure(pred, rot, tr)
            mol = BZ.ligand_from_structure(tf, SEQS[ident], smiles)
            try:
                c = check(R.mapped_rmsd(mol, str(ref_path)), fr)
            except Exception:
                c = 'mapping_failed' if fr.get('status') == 'E_MAPPING' else 'MAPPING_DIFFERS'
            out['checks'][c] = out['checks'].get(c, 0) + 1
            protein = tf.clone()
            for n in reversed(range(len(protein[0]))):
                if protein[0][n].name not in SEQS[ident]:
                    del protein[0][n]
            renamed = shorten_chains(protein)
            protein.setup_entities()
            if hasattr(protein, 'make_pdb_string'):
                text = protein.make_pdb_string()
            else:
                tmp = Path('/tmp') / f'kompleks_{ident}_{seed}_{os.getpid()}.pdb'
                protein.write_pdb(str(tmp)); text = tmp.read_text(); tmp.unlink()
            name = f'{ident}_boltz2_{seed}'
            out['motors'][f'boltz2|{seed}'] = 'Boltz-2'
            props = dict(POZ_URETEN_MOTOR='Boltz-2', KOL='Boltz-2', PDB_ID=ident, TOHUM=seed, DURUM=fr.get('status'),
                         RMSD_DONDURULMUS=fr.get('rmsd'), SKOR_KOL_GUVEN=fr.get('score'),
                         NOT='kristal reseptor cercevesine cep CA Kabsch ile tasindi (f3_rows_boltz)')
            write_sdf(lig_dir / (name + '.sdf'), mol, props, f'{name} motor=Boltz-2')
            write_complex(cx_dir / (name + '.pdb.gz'), text, mol,
                          [f'BENCH_F {ident} kol=boltz2 tohum={seed} durum={fr.get("status")} rmsd={fr.get("rmsd")}',
                           'protein: Boltz-2 tahmini, kristal cercevesine tasinmis; ligand: Boltz-2 tahmini (resname LIG)']
                          + ([('zincir adlari kisaltildi: ' + ', '.join(f'{a}->{b}' for a, b in renamed.items()))] if renamed else []))
            out['files'] += 2
        except Exception as e:
            out['errors'].append(dict(seed=seed, arm='boltz2', error=type(e).__name__, message=str(e)[:200]))
    return out


def copy_inputs(ident):
    d = OUT / '00_HAM_GIRDILER' / ident
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    pairs = [(EXTRACT / ident / 'protein.pdb', 'protein_kristal.pdb'),
             (EXTRACT / ident / 'crystal_ligand.sdf', 'kristal_ligand.sdf'),
             (EXTRACT / ident / 'query_ligand.sdf', 'sorgu_ligand.sdf'),
             (WORK / '20261010T190500Z_bench_f2_prep/preparation' / ident / 'prepared/repaired.pdb', 'reseptor_hazirlanmis.pdb'),
             (BUN / 'cases' / (ident + '.yaml'), 'boltz_girdi.yaml')]
    for src, name in pairs:
        if src.is_file():
            shutil.copy2(src, d / name)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ns = ap.parse_args()
    t0 = time.time()
    if not sha(H2_ROWS).startswith(H2_ROWS_SHA) or sha(B_ROWS) != B_ROWS_SHA:
        raise SystemExit('E_SOURCE_SHA')
    contract = read(V3 / 'rows_contract_freeze.json')
    ids = sorted(contract['ids'])
    if ns.limit:
        ids = ids[:ns.limit]
    frozen = {}
    for p in (H2_ROWS, B_ROWS):
        for line in open(p):
            r = json.loads(line)
            frozen.setdefault(r['pdb_id'], {})[(r['arm'], r['seed'])] = r
    not_run = set(NOT_RUN.read_text().split())
    strata = {}
    for line in open(ROOT / 'data/bench_f/selected.jsonl'):
        r = json.loads(line)
        strata[r['pdb_id']] = r.get('stratum')
    for sub in ('00_HAM_GIRDILER', '01_DOCKED_LIGANDLAR', '02_KOMPLEKSLER', '03_SONUCLAR', '04_ANALIZ', '_URETIM'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    by_case = {}
    for t in contract['tasks']:
        if not t.get('failure') and t['pdb_id'] in ids:
            by_case.setdefault(t['pdb_id'], []).append(t)
    dock_jobs = [(i, by_case[i], frozen.get(i, {})) for i in ids if i in by_case]
    boltz_jobs = []
    for i in ids:
        seeds = [s for s in SEEDS if frozen.get(i, {}).get(('boltz2', s), {}).get('status') in ('ok', 'E_MAPPING')]
        if seeds:
            boltz_jobs.append((i, seeds, frozen.get(i, {})))
    with Pool(ns.workers, initializer=init_worker) as pool:
        n_inputs = sum(pool.map(copy_inputs, ids, chunksize=8))
        dock = pool.map(docking_case, dock_jobs, chunksize=2)
        boltz = pool.map(boltz_case, boltz_jobs, chunksize=2)
    checks, errors, files, motors = {}, [], 0, {}
    for r in dock + boltz:
        files += r['files']
        for k, v in r['motors'].items():
            arm, seed = k.split('|')
            motors[(r['pdb_id'], arm, int(seed))] = v
        errors += [dict(pdb_id=r['pdb_id'], **e) for e in r['errors']]
        for k, v in r['checks'].items():
            checks[k] = checks.get(k, 0) + v
    # 03_SONUCLAR: tum gorevler tablosu (dondurulmus degerler + Boltz kesif sutunlari)
    emap = {}
    with open(DIAG / 'emapping_rows.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            cat = {'bond_EZ': 'tetrahedral_ters_P_disi', 'tetrahedral': 'EZ_cift_bag'}.get(r['category'], r['category'])
            emap[(r['pdb_id'], int(r['seed']))] = (cat, r['rmsd_nostereo'])
    pbx = {(r['pdb_id'], r['seed']): r for r in read(DIAG / 'pb_pdb_rows.json')}
    res = OUT / '03_SONUCLAR'
    cols = ['pdb_id', 'katman', 'birincil_1478', 'kol', 'poz_ureten_motor', 'tohum', 'durum', 'rmsd_A', 'basari_2A', 'skor', 'pb_gecerli',
            'ligand_sdf', 'kompleks_pdb_gz', 'kesif_emapping_sinifi', 'kesif_rmsd_stereosuz', 'kesif_pb_pdb']
    all_arms = ('h0', 'h1', 'h2', 'vina', 'gnina', 'gnina_pool', 'ceiling', 'boltz2')
    with open(res / 'tum_gorevler.tsv', 'w', newline='') as f:
        w = csv.writer(f, delimiter='\t'); w.writerow(cols)
        for i in ids:
            for arm in all_arms:
                for s in SEEDS:
                    r = frozen.get(i, {}).get((arm, s))
                    if r is None:
                        continue
                    name = f'{i}_{arm}_{s}'
                    has = (OUT / '01_DOCKED_LIGANDLAR' / i / (name + '.sdf')).is_file()
                    e = emap.get((i, s), ('', '')) if arm == 'boltz2' else ('', '')
                    pb = pbx.get((i, s), {}).get('pb_valid', '') if arm == 'boltz2' else ''
                    ok = r['status'] == 'ok' and r['rmsd'] is not None
                    w.writerow([i, strata.get(i), int(i not in not_run), arm, motors.get((i, arm, s), ''), s, r['status'],
                                f'{r["rmsd"]:.4f}' if ok else '', int(ok and r['rmsd'] <= 2.0),
                                '' if r['score'] is None else r['score'], int(bool(r['pb_valid'])),
                                f'01_DOCKED_LIGANDLAR/{i}/{name}.sdf' if has else '',
                                f'02_KOMPLEKSLER/{i}/{name}.pdb.gz' if has else '', e[0], e[1], pb])
    for src, name in ((V3 / 'analysis_A.json', 'analiz_A_asamaA.json'),
                      (A / '20261018T092758Z_bench_f3_stageB_primary/study/analysis_B.json', 'analiz_B_birincil_1478.json'),
                      (A / '20261018T092810Z_bench_f3_stageB_sensitivity/study/analysis_B.json', 'analiz_B_duyarlilik_1512.json'),
                      (DIAG / 'emapping_rows.tsv', 'kesif_boltz_emapping.tsv'),
                      (DIAG / 'diag2_summary.json', 'kesif_boltz_varyantlar.json'),
                      (DIAG / 'pb_pdb_rows.json', 'kesif_boltz_pb_pdb.json'),
                      (DIAG / 'diag3_pb_summary.json', 'kesif_boltz_pb_ozet.json')):
        if src.is_file():
            shutil.copy2(src, res / name)
    an = OUT / '04_ANALIZ'
    for p in sorted(FIG.iterdir()):
        if p.suffix in ('.pdf', '.png', '.svg', '.md', '.json', '.py') and p.name != 'state_entry.md':
            shutil.copy2(p, an / p.name)
    receipt = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), seconds=round(time.time() - t0, 1),
                   n_cases=len(ids), input_files=n_inputs, pose_and_complex_files=files,
                   rmsd_recheck=checks, errors=len(errors), builder_sha256=sha(__file__),
                   sources=dict(h2_rows=str(H2_ROWS), boltz_rows=str(B_ROWS), contract=str(V3 / 'rows_contract_freeze.json')))
    (OUT / '_URETIM' / 'errors.json').write_text(json.dumps(errors, indent=1))
    (OUT / '_URETIM' / 'receipt.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))
    if checks.get('MISMATCH') or checks.get('MAPPING_DIFFERS'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
