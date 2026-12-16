"""BENCH_F figurleri (asama A ve B). Yalniz dondurulmus satir dosyalarindan ve analiz JSON'larindan okur;
analizi degistirmez. Kesif amacli Boltz varyantlari (P sozde-stereo duzeltmesi, stereodan bagimsiz RMSD, PB-PDB)
tani dosyalarindan gelir ve figurlerde acikca 'kesif' (*) olarak isaretlenir.
Ortam: ~/kite_wsl/fig_env (numpy 2.1.3, matplotlib 3.9.2)."""
import csv, hashlib, json, math
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

K = Path('/opt/projects/DOCKING_ALGORITHM_PROJECT/KITE')
OUT = Path(__file__).resolve().parent
SRC = dict(
    rows_A=(Path('/home/user/kite_wsl/work/20261012T014434Z_bench_f3_v3/rows.jsonl'), '57ba1123b9e50cd3d699cfc2ce520ba51e03ecce3319564640516b376e49c89d'),
    rows_boltz=(K/'artifacts/20261018T091508Z_bench_f3_boltz_rows/rows/rows_boltz2.jsonl', 'e1a15a60cd7ba5ffb56aaddc4bbf966a3cbb491a3df4ea00d1bfd05d74f46bd1'),
    analysis_A=(K/'artifacts/20261012T014434Z_bench_f3_v3/analysis_A.json', 'f4865daf5241ce2526010b75ff1e36b7d8850d57e0153994fdd9a5ec9712ec29'),
    analysis_B=(K/'artifacts/20261018T092758Z_bench_f3_stageB_primary/study/analysis_B.json', '6a098c27e8e7bf8af55f7fa157359413b4a705883e6f7f49e48f4c997d01d5f6'),
    analysis_B_sens=(K/'artifacts/20261018T092810Z_bench_f3_stageB_sensitivity/study/analysis_B.json', 'f86127f6883f151a42dcce92938eb32deffd9a9d2b04f71b039be045ddf5c76f'),
    exclude_primary=(K/'artifacts/20261018T091219Z_stageB_big_exclusion/exclude_primary.txt', 'be49cc9d4c15837709c007a4531071ec4da5d18347aaa44539aa75862ccc2abc'),
)
CASES = K/'data/bench_f/selected.jsonl'
DIAG = K/'artifacts/20261018T094000Z_boltz_mapping_diag'
SEEDS = (20261201, 20261202, 20261203)
BOOT_N, BOOT_SEED = 10000, 20261004


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


for key, (path, digest) in SRC.items():
    if sha(path) != digest:
        raise SystemExit(f'E_HASH {key}')

# ---------------- veri ----------------
cases = {}
for line in CASES.read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        cases[r['pdb_id']] = r
excl = set(SRC['exclude_primary'][0].read_text().split())
IDS = sorted(set(cases) - excl)
assert len(IDS) == 1478
IDSET = set(IDS)
rows = {}
for p in (SRC['rows_A'][0], SRC['rows_boltz'][0]):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r['pdb_id'] in IDSET:
            rows[(r['pdb_id'], r['arm'], int(r['seed']))] = r
diag = {}
for r in csv.DictReader(open(DIAG/'emapping_rows.tsv'), delimiter='\t'):
    v = r['rmsd_nostereo']
    diag[(r['pdb_id'], int(r['seed']))] = (r['category'], float(v) if v not in ('', 'None') else None)
pbfix = {}
if (DIAG/'pb_pdb_rows.json').exists():
    for x in json.load(open(DIAG/'pb_pdb_rows.json')):
        pbfix[(x['pdb_id'], int(x['seed']))] = x.get('pb_valid')

ARMS = ['ceiling', 'h2', 'h1', 'h0', 'gnina_pool', 'gnina', 'vina', 'boltz2']
LABEL = dict(ceiling='Tavan (havuz)', h2='KITE H2', h1='KITE H1', h0='KITE H0', gnina_pool='GNINA havuz',
             gnina='GNINA', vina='Vina', boltz2='Boltz-2', boltz2_P='Boltz-2 (P düzeltmesi)*',
             boltz2_S='Boltz-2 (stereodan bağımsız)*')
COL = dict(ceiling='#999999', h2='#0072B2', h1='#56B4E9', h0='#9ECAE1', gnina_pool='#E69F00', gnina='#D55E00',
           vina='#009E73', boltz2='#CC79A7', boltz2_P='#CC79A7', boltz2_S='#CC79A7')


def rmsd_of(i, arm, s):
    """Başarı için RMSD (inf = başarısız). P ve S varyantları yalnız boltz2 E_MAPPING satırlarını değiştirir."""
    base = 'boltz2' if arm.startswith('boltz2') else arm
    r = rows.get((i, base, s))
    if r is None:
        return math.inf
    if r['status'] == 'ok' and r['rmsd'] is not None:
        return float(r['rmsd'])
    if base == 'boltz2' and r['status'] == 'E_MAPPING' and arm != 'boltz2':
        cat, v = diag.get((i, s), (None, None))
        if v is None:
            return math.inf
        if arm == 'boltz2_P' and cat == 'P_pseudo_only':
            return v
        if arm == 'boltz2_S' and cat in ('P_pseudo_only', 'bond_EZ', 'tetrahedral'):
            return v
    return math.inf


ALL = ARMS + ['boltz2_P', 'boltz2_S']
R = {a: np.array([[rmsd_of(i, a, s) for s in SEEDS] for i in IDS]) for a in ALL}


def boot(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    n = len(x)
    m = np.array([x[rng.integers(0, n, n)].mean() for _ in range(BOOT_N)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def case_rate(a, thr=2.0):
    return (R[a] <= thr).mean(axis=1)


# ---------------- stil ----------------
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.linewidth': 0.7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 600, 'pdf.fonttype': 42,
                     'svg.fonttype': 'none'})


def save(fig, name):
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(OUT/f'{name}.{ext}', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


NOTE = 'n = 1478 vaka × 3 tohum; başarı: RMSD ≤ 2,0 Å, başarısızlıklar paydada. * keşif amaçlı, dondurulmuş analiz değil.'
summary = {}

# ---------------- Fig 1: başarı oranları ----------------
order = ['ceiling', 'h2', 'h1', 'h0', 'gnina_pool', 'gnina', 'vina', 'boltz2', 'boltz2_P', 'boltz2_S']
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for k, a in enumerate(order):
    cr = case_rate(a)
    m = float(cr.mean())
    lo, hi = boot(cr)
    summary[f'rate_{a}'] = [round(m, 4), round(lo, 4), round(hi, 4)]
    explo = a in ('boltz2_P', 'boltz2_S')
    ax.barh(k, m, color=COL[a], alpha=0.35 if explo else 0.9, hatch='////' if explo else None, edgecolor=COL[a], lw=0.6)
    ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt='none', ecolor='black', elinewidth=0.7, capsize=2)
    ax.text(hi + 0.012, k, f'{100*m:.1f}%', va='center', fontsize=6.6)
ax.set_yticks(range(len(order)), [LABEL[a] for a in order])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel('Başarı oranı (vaka ortalaması, %95 bootstrap GA)')
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_title('Kol başına poz başarısı (RMSD ≤ 2 Å)', loc='left', fontweight='bold')
fig.text(0, -0.04, NOTE, fontsize=5.6, ha='left', va='top')
save(fig, 'fig1_success_rates')

# ---------------- Fig 2: eşik eğrisi ----------------
thr = np.linspace(0, 5, 251)
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for a in ['ceiling', 'h2', 'gnina_pool', 'gnina', 'vina', 'boltz2', 'boltz2_S']:
    y = [(R[a] <= t).mean() for t in thr]
    ax.plot(thr, y, color=COL[a], lw=1.4 if a in ('h2', 'boltz2') else 0.9,
            ls='--' if a in ('boltz2_S', 'ceiling') else '-', label=LABEL[a])
for t in (1, 2, 3):
    ax.axvline(t, color='0.85', lw=0.5, zorder=0)
ax.set_xlim(0, 5)
ax.set_ylim(0, 1)
ax.set_xlabel('RMSD eşiği (Å)')
ax.set_ylabel('Başarılı görev oranı')
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5))
ax.set_title('Eşik eğrisi (tohumlar havuzlanmış)', loc='left', fontweight='bold')
save(fig, 'fig2_threshold_curves')
for t in (1.0, 2.0, 3.0):
    for a in ['h2', 'gnina', 'vina', 'boltz2', 'boltz2_S']:
        summary[f'task_rate_{a}_le{t}'] = round(float((R[a] <= t).mean()), 4)

# ---------------- Fig 3: RMSD dağılımları ----------------
arms3 = ['h2', 'h1', 'h0', 'gnina', 'vina', 'boltz2']
fig, ax = plt.subplots(figsize=(3.5, 2.7))
data = [np.log10(R[a][np.isfinite(R[a])]) for a in arms3]
vp = ax.violinplot(data, positions=range(len(arms3)), widths=0.8, showextrema=False)
for body, a in zip(vp['bodies'], arms3):
    body.set_facecolor(COL[a]); body.set_edgecolor('none'); body.set_alpha(0.55)
for k, (d, a) in enumerate(zip(data, arms3)):
    q1, q2, q3 = np.percentile(d, [25, 50, 75])
    ax.plot([k, k], [q1, q3], color='black', lw=2.2, solid_capstyle='butt')
    ax.plot(k, q2, 'o', ms=2.6, color='white', mec='black', mew=0.5)
    fail = 1 - np.isfinite(R[a]).mean()
    ax.text(k, np.log10(80), f'{100*fail:.0f}%', ha='center', fontsize=6.2)
ax.axhline(np.log10(2), color='0.4', lw=0.6, ls='--')
ax.set_xticks(range(len(arms3)), [LABEL[a] for a in arms3], rotation=30, ha='right')
ax.set_yticks(np.log10([0.25, 0.5, 1, 2, 5, 10, 20, 50]), ['0.25', '0.5', '1', '2', '5', '10', '20', '50'])
ax.set_ylim(np.log10(0.15), np.log10(110))
ax.set_ylabel('RMSD (Å, log ölçek)')
fig.text(0.01, -0.02, 'Üstteki yüzdeler: RMSD değerlendirilemeyen görev oranı (hazırlık hatası, makrosiklik, E_MAPPING).\nKeman grafikleri yalnız değerlendirilen pozları gösterir.', fontsize=5.4, va='top')
ax.set_title('RMSD dağılımı', loc='left', fontweight='bold')
save(fig, 'fig3_rmsd_violins')

# ---------------- Fig 4: eşli vaka saçılımı ----------------
def case_med(a):
    x = R[a].copy()
    x[~np.isfinite(x)] = 80.0
    return np.median(x, axis=1)


hx, bx = case_med('h2'), case_med('boltz2')
strat = np.array([cases[i].get('stratum') for i in IDS])
SC = dict(similar='#0072B2', known_target_new_ligand='#E69F00', new_target='#CC79A7')
SL = dict(similar='benzer', known_target_new_ligand='bilinen hedef, yeni ligand', new_target='yeni hedef')
SL6 = dict(similar='benzer', known_target_new_ligand='bilinen hedef,\nyeni ligand', new_target='yeni hedef')
fig, ax = plt.subplots(figsize=(3.4, 3.4))
for st in SC:
    m = strat == st
    ax.scatter(hx[m], bx[m], s=4, alpha=0.55, color=SC[st], lw=0, label=f'{SL[st]} (n={m.sum()})')
lim = (0.1, 100)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.plot(lim, lim, color='0.5', lw=0.6)
ax.axvline(2, color='0.6', lw=0.5, ls='--'); ax.axhline(2, color='0.6', lw=0.5, ls='--')
ax.axvspan(60, 100, color='0.93', zorder=0); ax.axhspan(60, 100, color='0.93', zorder=0)
q = dict(both=int(((hx <= 2) & (bx <= 2)).sum()), only_h2=int(((hx <= 2) & (bx > 2)).sum()),
         only_boltz2=int(((hx > 2) & (bx <= 2)).sum()), neither=int(((hx > 2) & (bx > 2)).sum()))
summary['quadrants_median'] = q
for x, y, t in ((0.12, 0.13, f'ikisi ≤ 2 Å: {q["both"]}'), (0.12, 45, f'yalnız H2 ≤ 2 Å: {q["only_h2"]}'),
                (2.6, 0.13, f'yalnız Boltz-2 ≤ 2 Å: {q["only_boltz2"]}'), (2.6, 45, f'ikisi > 2 Å: {q["neither"]}')):
    ax.text(x, y, t, fontsize=5.8, va='center')
ax.set_xlabel('KITE H2, vaka medyan RMSD (Å)')
ax.set_ylabel('Boltz-2, vaka medyan RMSD (Å)')
ax.text(62, 0.13, 'değerlendirilemedi', fontsize=5.0, color='0.35', rotation=90, va='bottom')
ax.text(0.12, 75, 'değerlendirilemedi (Boltz-2)', fontsize=5.0, color='0.35', va='center')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, markerscale=2.5)
ax.set_title('Eşli vaka karşılaştırması: H2 ve Boltz-2', loc='left', fontweight='bold')
save(fig, 'fig4_paired_scatter_h2_boltz2')

# ---------------- Fig 5: sonuç dökümü ----------------
PREP = ('E_PDB_FORMAT', 'E_PREP_RECEPTOR_TYPING', 'E_PREP_RECEPTOR_SELECTION', 'E_PREP_PDBFIXER', 'E_PREP_QUERY',
        'E_ENGINE_REJECTED', 'E_STEREO')


def group(st):
    if st == 'E_MAPPING':
        return 'Eşleme/stereo (E_MAPPING)'
    if st in PREP:
        return 'Hazırlık/girdi hatası'
    if st == 'E_QUERY_MACROCYCLE_SCOPE':
        return 'Makrosiklik (kapsam dışı)'
    return 'Diğer'


cats = ['≤ 2 Å', '> 2 Å', 'Eşleme/stereo (E_MAPPING)', 'Hazırlık/girdi hatası', 'Makrosiklik (kapsam dışı)', 'Diğer']
CC = ['#009E73', '#F0E442', '#CC79A7', '#999999', '#56B4E9', '#000000']
arms5 = ['h2', 'h1', 'h0', 'gnina', 'vina', 'boltz2']
fig, ax = plt.subplots(figsize=(3.5, 2.3))
tab = {}
for k, a in enumerate(arms5):
    c = Counter()
    for i in IDS:
        for s in SEEDS:
            r = rows.get((i, a, s))
            st = r['status'] if r else 'E_MISSING'
            if st == 'ok':
                c['≤ 2 Å' if r['rmsd'] <= 2 else '> 2 Å'] += 1
            else:
                c[group(st)] += 1
    tot = sum(c.values())
    tab[a] = {x: c[x] for x in cats}
    left = 0
    for x, col in zip(cats, CC):
        w = c[x] / tot
        ax.barh(k, w, left=left, color=col, edgecolor='white', lw=0.3, height=0.72)
        left += w
ax.set_yticks(range(len(arms5)), [LABEL[a] for a in arms5])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel('Görevlerin oranı (1478 × 3)')
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in CC], cats, ncol=3, frameon=False, loc='upper center',
          bbox_to_anchor=(0.45, -0.25), fontsize=5.8)
ax.set_title('Görev sonuç dökümü', loc='left', fontweight='bold')
save(fig, 'fig5_outcome_breakdown')
summary['outcome_breakdown'] = tab

# ---------------- Fig 6: katmanlar ----------------
arms6 = ['h2', 'gnina', 'vina', 'boltz2']
fig, ax = plt.subplots(figsize=(3.5, 2.5))
w = 0.2
for j, a in enumerate(arms6):
    for k, st in enumerate(SC):
        m = strat == st
        cr = case_rate(a)[m]
        mu = float(cr.mean())
        lo, hi = boot(cr)
        ax.bar(k + (j - 1.5) * w, mu, w * 0.92, color=COL[a], label=LABEL[a] if k == 0 else None)
        ax.errorbar(k + (j - 1.5) * w, mu, yerr=[[mu - lo], [hi - mu]], fmt='none', ecolor='black', elinewidth=0.6, capsize=1.5)
        summary[f'stratum_{st}_{a}'] = [round(mu, 4), round(lo, 4), round(hi, 4), int(m.sum())]
ax.set_xticks(range(3), [f'{SL6[s]}\n(n={(strat == s).sum()})' for s in SC])
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylabel('Başarı oranı')
ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.13))
ax.set_title('Benzerlik katmanına göre başarı', loc='left', fontweight='bold', pad=16)
save(fig, 'fig6_strata')

# ---------------- Fig 7: orman grafiği ----------------
aA = json.load(open(SRC['analysis_A'][0]))
aB = json.load(open(SRC['analysis_B'][0]))
aS = json.load(open(SRC['analysis_B_sens'][0]))
items = [('P1: H2 − Vina (aşama A, n=1512)', aA['primary']['P1']['diff'], aA['primary']['P1']['ci95'], 'black'),
         ('P2: H2 − GNINA (aşama A, n=1512)', aA['primary']['P2']['diff'], aA['primary']['P2']['ci95'], 'black'),
         ('P3: H2 − Boltz-2 (birincil, n=1478)', aB['primary']['P3']['diff'], aB['primary']['P3']['ci95'], 'black'),
         ('P3 duyarlılık (BIG başarısız, n=1512)', aS['primary']['P3']['diff'], aS['primary']['P3']['ci95'], '0.4')]
for a, lab in (('boltz2_P', 'P3* fosfor sözde-stereo düzeltmesi'), ('boltz2_S', 'P3* stereodan bağımsız RMSD')):
    d = case_rate('h2') - case_rate(a)
    lo, hi = boot(d)
    items.append((lab, float(d.mean()), [lo, hi], COL['boltz2']))
    summary[f'diff_h2_{a}'] = [round(float(d.mean()), 4), round(lo, 4), round(hi, 4)]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
for k, (lab, d, ci, c) in enumerate(items):
    ax.errorbar(d, k, xerr=[[d - ci[0]], [ci[1] - d]], fmt='o', color=c, ms=3, elinewidth=0.9, capsize=2)
    ax.text(0.40, k, f'{100*d:+.1f} [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]', va='center', fontsize=6)
ax.axvline(0, color='0.5', lw=0.6)
ax.set_yticks(range(len(items)), [x[0] for x in items])
ax.invert_yaxis()
ax.set_xlim(-0.1, 0.6)
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel('Eşli başarı farkı (yüzde puan, %95 GA)')
ax.set_title('Önceden yazılmış karşılaştırmalar ve keşif varyantları', loc='left', fontweight='bold')
save(fig, 'fig7_forest')

# ---------------- Fig 8: tohum tutarlılığı ----------------
arms8 = ['h2', 'gnina', 'vina', 'boltz2']
fig, ax = plt.subplots(figsize=(3.5, 2.2))
for j, a in enumerate(arms8):
    n = (R[a] <= 2).sum(axis=1)
    frac = [float((n == v).mean()) for v in range(4)]
    ax.bar(np.arange(4) + (j - 1.5) * 0.2, frac, 0.18, color=COL[a], label=LABEL[a])
    summary[f'seeds_{a}'] = [round(x, 4) for x in frac]
ax.set_xticks(range(4), ['0/3', '1/3', '2/3', '3/3'])
ax.set_xlabel('Başarılı tohum sayısı (vaka başına)')
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylabel('Vaka oranı')
ax.legend(frameon=False, ncol=2)
ax.set_title('Tohumlar arası tutarlılık', loc='left', fontweight='bold')
save(fig, 'fig8_seed_consistency')

# ---------------- Fig 9: Boltz E_MAPPING tanısı ----------------
cnt = Counter(c for (c, v) in diag.values())
names = dict(P_pseudo_only='Yalnız fosfor sözde-stereo', bond_EZ='Tetrahedral ters (P dışı merkez)',
             tetrahedral='E/Z çift bağ', graph='Bağlantı (graf) farkı', error='Okunamadı')
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1, 1.3]))
ks = [k for k in names if cnt.get(k)]
pal = dict(P_pseudo_only='#CC79A7', bond_EZ='#D55E00', tetrahedral='#E69F00', graph='#999999', error='#000000')
axs[0].barh(range(len(ks)), [cnt[k] for k in ks], color=[pal[k] for k in ks])
for y, k in enumerate(ks):
    axs[0].text(cnt[k] + 8, y, str(cnt[k]), va='center', fontsize=6.5)
axs[0].set_yticks(range(len(ks)), [names[k] for k in ks])
axs[0].invert_yaxis()
axs[0].set_xlabel('Boltz-2 görev sayısı (tüm 1512 vaka)')
axs[0].set_title(f'E_MAPPING nedenleri (n={sum(cnt.values())})', loc='left', fontweight='bold')
for k in ('P_pseudo_only', 'bond_EZ'):
    v = np.array([v for (c, v) in diag.values() if c == k and v is not None])
    if len(v):
        axs[1].hist(np.clip(v, 0, 15), bins=np.linspace(0, 15, 61), color=pal[k], alpha=0.6,
                    label=f'{names[k]} (≤ 2 Å: {100*(v <= 2).mean():.0f}%)')
axs[1].axvline(2, color='0.4', lw=0.6, ls='--')
axs[1].set_xlabel('Stereodan bağımsız RMSD (Å, 15 Å üstü kırpıldı)')
axs[1].set_ylabel('Görev')
axs[1].legend(frameon=False)
axs[1].set_title('Bu görevlerin stereosuz RMSD dağılımı*', loc='left', fontweight='bold')
save(fig, 'fig9_boltz_mapping_diagnosis')
summary['emapping_categories'] = dict(cnt)

# ---------------- Fig 10: PoseBusters ----------------
if pbfix:
    arms10 = ['h2', 'h1', 'h0', 'gnina', 'vina', 'boltz2']
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for k, a in enumerate(arms10):
        pb = np.zeros((len(IDS), 3), bool)
        sc = R[a] <= 2
        for x, i in enumerate(IDS):
            for y, s in enumerate(SEEDS):
                r = rows.get((i, a, s))
                if a == 'boltz2':
                    pb[x, y] = bool(pbfix.get((i, s))) if r and r['status'] == 'ok' else False
                else:
                    pb[x, y] = bool(r and r.get('pb_valid') is True)
        ax.barh(k + 0.18, sc.mean(), 0.34, color=COL[a], alpha=0.45)
        ax.barh(k - 0.18, (sc & pb).mean(), 0.34, color=COL[a])
        ax.text(sc.mean() + 0.01, k + 0.18, f'{100*sc.mean():.1f}%', va='center', fontsize=5.8)
        ax.text((sc & pb).mean() + 0.01, k - 0.18, f'{100*(sc & pb).mean():.1f}%', va='center', fontsize=5.8)
        summary[f'pb_{a}'] = dict(success=round(float(sc.mean()), 4), success_and_pb=round(float((sc & pb).mean()), 4),
                                  pb=round(float(pb.mean()), 4))
    ax.set_yticks(range(len(arms10)), [LABEL[a] + ('*' if a == 'boltz2' else '') for a in arms10])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend([plt.Rectangle((0, 0), 1, 1, color='0.6', alpha=0.45), plt.Rectangle((0, 0), 1, 1, color='0.3')],
              ['RMSD ≤ 2 Å', 'RMSD ≤ 2 Å ve PB-geçerli'], frameon=False, loc='lower right', fontsize=5.6, borderaxespad=0.1, handlelength=1.2)
    ax.set_title('Fiziksel geçerlilik (PoseBusters dock)', loc='left', fontweight='bold')
    fig.text(0, -0.03, '* Boltz-2 PB keşif amaçlı: protein PDB biçiminde yeniden denetlendi; dondurulmuş satırlarda .cif okunamadı.',
             fontsize=5.4, va='top')
    save(fig, 'fig10_posebusters')

json.dump(dict(sources={k: str(p) for k, (p, d) in SRC.items()}, summary=summary),
          open(OUT/'figure_numbers.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False))
