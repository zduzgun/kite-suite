"""BENCH_F_KOMPLEKSLER: diskte duran ham girdi ve ham çıktıları kopyalar (kullanıcı isteği 18.10.2026).

Yalnız okuma ve kopyalama; kaynaklara dokunulmaz, hiçbir dosya silinmez. Her kopya SHA256 ile
kaynağıyla karşılaştırılır ve 05_HAM_CIKTILAR/MANIFEST_HAM.tsv dosyasına yazılır.
Kaynak yolları dondurulmuş F3 sözleşmesinden (rows_contract_freeze.json) ve Boltz paketinden alınır.
"""
import argparse, hashlib, json, os, shutil, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'BENCH_F_KOMPLEKSLER'
HOME = Path.home()
WORK = HOME / 'kite_wsl/work'
CONTRACT = ROOT / 'artifacts/20261012T014434Z_bench_f3_v3/rows_contract_freeze.json'
KITE_RES = WORK / '20261011T140200Z_bench_f2_kite_results'
BUNDLE = WORK / '20261010T190500Z_bench_f2_prep/truba_bundle'
BOLTZ_RUN = WORK / '20261012T201150Z_bench_f2_boltz_colab_v3/combined/run'
SEEDS = (20261201, 20261202, 20261203)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def copy_dir_files(src_dir, dst_dir, rows, label):
    src_dir = Path(src_dir)
    if not src_dir.is_dir():
        return
    for p in sorted(src_dir.iterdir()):
        if p.is_file():
            copy_file(p, Path(dst_dir) / p.name, rows, label)


def copy_file(src, dst, rows, label):
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        os.chmod(dst, 0o644)  # pilotta salt-okunur kopyalanan dosyanin uzerine yazmak icin
    shutil.copyfile(src, dst)
    st = src.stat()
    os.utime(dst, (st.st_atime, st.st_mtime))  # zaman damgasi korunur; izin bitleri kopyalanmaz
    a, b = sha(src), sha(dst)
    rows.append((str(dst.relative_to(OUT)), b, str(src), label, 'OK' if a == b else 'SHA_FARKLI'))


def case_job(job):
    ident, tasks = job
    rows = []
    # Ham girdiler: docking'e giren bundle dosyalari (receptor.pdbqt, query.pdbqt, query.sdf, box.json, prep.json)
    copy_dir_files(BUNDLE / 'cases' / ident, OUT / '00_HAM_GIRDILER' / ident / 'docking_girdileri', rows, 'girdi_docking')
    base = OUT / '05_HAM_CIKTILAR' / ident
    for seed in SEEDS:
        d = base / str(seed)
        t = tasks.get(seed)
        if t:
            copy_dir_files(t['kite_source'], d / 'KITE_VINA_HAVUZ', rows, 'kite-judge_cikti')
            for suffix in ('.json', '.tsv', '_invalid.json'):
                copy_file(KITE_RES / 'status' / ident / (f'{seed}{suffix}'), d / 'KITE_VINA_HAVUZ' / 'makbuz' / f'{seed}{suffix}',
                          rows, 'kite-judge_makbuz')
            gres = Path(t['gnina_sdf']).parent
            copy_dir_files(gres, d / 'GNINA', rows, 'gnina_cikti')
            gseal = gres.parents[2] / 'seals' / ident / f'{seed}.json'
            copy_file(gseal, d / 'GNINA' / 'makbuz' / f'{seed}.json', rows, 'gnina_muhur')
            copy_dir_files(Path(t['pool_tsv']).parent, d / 'GNINA_HAVUZ_PUANLAMA', rows, 'gnina_havuz_puanlama')
        bres = BOLTZ_RUN / 'results' / ident / str(seed)
        copy_dir_files(bres, d / 'BOLTZ2', rows, 'boltz2_cikti')
        for p in sorted((BOLTZ_RUN / 'seals' / ident).glob(f'{seed}*')) if (BOLTZ_RUN / 'seals' / ident).is_dir() else []:
            if p.is_file():
                copy_file(p, d / 'BOLTZ2' / 'makbuz' / p.name, rows, 'boltz2_muhur')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ns = ap.parse_args()
    t0 = time.time()
    c = json.loads(CONTRACT.read_text())
    ids = sorted(c['ids'])[: ns.limit or None]
    by = {i: {} for i in ids}
    for t in c['tasks']:
        if not t.get('failure') and t['pdb_id'] in by:
            by[t['pdb_id']][t['seed']] = t
    with Pool(ns.workers) as pool:
        parts = pool.map(case_job, list(by.items()), chunksize=4)
    rows = [r for p in parts for r in p]
    (OUT / '05_HAM_CIKTILAR').mkdir(exist_ok=True)
    with open(OUT / '05_HAM_CIKTILAR' / 'MANIFEST_HAM.tsv', 'w') as f:
        f.write('goreli_yol\tsha256\tkaynak\ttur\tdenetim\n')
        for r in rows:
            f.write('\t'.join(r) + '\n')
    counts = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    bad = sum(r[4] != 'OK' for r in rows)
    receipt = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), seconds=round(time.time() - t0, 1),
                   n_cases=len(ids), files=len(rows), by_type=counts, sha_mismatch=bad, script_sha256=sha(__file__))
    (OUT / '_URETIM' / 'ham_ekle_receipt.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))
    if bad:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
