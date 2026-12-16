"""Numba GA çekirdeği: Jones 1997 ada modeli, kopyasız sabit durum (Plan 2 Görev 4).

Ayarlar Jones 1997'den: 5 ada x 100 birey, 100 000 operasyon, çaprazlama 0,475, mutasyon 0,475, göç 0,05, doğrusal
sıralama seçim baskısı 1,1, niş RMSD 1,0 Å. Operasyon k ada (k mod ada sayısı) üzerinde yürür (PLAN2 sapma 1); adalar
tek süreçte sırayla, bağımsız GA koşuları süreç havuzunda paralel (Görev 5). Uygunluk ızgara ChemPLP toplam skorudur
(küçük daha iyi). Çekirdekteki tüm rastgelelik Numba np.random akışındandır; akış her koşu başında tohumlanır.
# SOURCE_GAP (PLAN2 sapma 5): Jones 1995a klasörde yok. Çaprazlama parça başına tek noktalı (torsiyon bit dizisi MSB
#   önce; (b), (c), (d) eşleme dizileri ayrı ayrı; tek genli parça 0,5 olasılıkla takas), iki çocuk; mutasyon tek gen
#   (torsiyon baytında tek bit, hedefi olan eşleme geninde boş dahil düzgün rastgele değer); her çocuk onarılır.
# SOURCE_GAP (PLAN2 sapma 6): çocuk, nişinde (niş atomlarında RMSD < 1 Å) birden çok birey varsa nişin en kötüsünün,
#   yoksa adanın en kötüsünün yerine koşulsuz geçer; popülasyondaki bir bireyin aynısı olan çocuk eklenmez (Jones 1997
#   Şekil 9). Göç: halka komşusu adaya (ada + 1) sıralama seçimiyle seçilen bireyin kopyası aynı kuralla eklenir.
# SOURCE_GAP (inceleme 04.10.2026): niş atomları ligand akseptör ve donör ağır atomlarının birleşimi; bu küme 3'ten
#   küçükse tüm ağır atomlar. Geçersiz çözüm (-1/-2) dönen çocuk değerlendirilmiş sayılır ve atılır (ceza yerine);
#   başlangıçta geçersiz ya da kopya birey yeniden üretilir. Kopya denetimi değerlendirmeden önce yapılır (sonuç aynı,
#   değerlendirme RNG kullanmaz; yalnız gereksiz skor çağrısı kalkar).
# SOURCE_GAP (inceleme 04.10.2026): çaprazlamanın iki ebeveyni farklı bireydir; mutasyon geni torsiyon genleri ve
#   hedefi olan eşleme genleri arasından düzgün seçilir (hedefsiz gen her zaman boştur).
# Sayaçlar: n_evals = çözme denemesi sayısı (başlangıç denemeleri + kopya olmayan çocuklar; geçersiz çözümler dahil,
#   bunlar skorlanmaz). Izgara skor çağrısı sayısı = n_evals - n_invalid - n_init_invalid.
"""
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .chromosome import MIN_PAIRS, P_NULL, ChromSpec, FitError, decode_nb, nb_args
from .fastpose import PoseBuilder
from .fastscore import GridScorer, _all_terms
from .site import LigandSites, ProteinSites

# SOURCE_GAP (inceleme 04.10.2026): başlangıç bireyi başına en çok deneme; aşılırsa koşu E_NO_FIT (uygulanabilir
# vakada beklenmez). Jones 1997 başlangıç popülasyonunun geçersiz bireylerini ele almaz.
MAX_INIT_TRIES = 1000
# Sayaç dizisi indeksleri
C_CHILD, C_INIT, C_INVALID, C_DUP, C_VIOL, C_INIT_BAD, C_MIGR_DUP, C_NICHE = range(8)


@dataclass(frozen=True)
class GAConfig:
    n_islands: int = 5
    pop: int = 100
    n_ops: int = 100_000
    p_cross: float = 0.475
    p_mut: float = 0.475
    p_migr: float = 0.05
    sel_pressure: float = 1.1
    niche_rmsd: float = 1.0
    n_keep: int = 10  # Görev 5: koşu başına nişleri farklı aday sayısı


def rank_weights(n, s):
    """Doğrusal sıralama ağırlığı w_r = (2 - s) + 2 (s - 1) (n - 1 - r) / (n - 1); r = 0 en iyi; toplam n."""
    if n == 1:
        return np.ones(1)
    r = np.arange(n, dtype=np.float64)
    return (2.0 - s) + 2.0 * (s - 1.0) * (n - 1 - r) / (n - 1)


class GAProblem:
    """Bir vaka için GA girdileri: ızgara skorer, uydurma noktaları, kromozom tanımı ve Numba argümanları."""

    def __init__(self, lig, scorer, builder, ls, ps, spec):
        self.lig, self.scorer, self.builder, self.ls, self.ps, self.spec = lig, scorer, builder, ls, ps, spec
        polar = np.union1d(ls.acc_idx, ls.don_h[:, 1]).astype(np.int64)
        # SOURCE_GAP (inceleme 04.10.2026): polar atom < 3 ise niş RMSD'si tüm ağır atomlar üzerinden.
        self.niche_idx = polar if len(polar) >= MIN_PAIRS else np.asarray(lig.heavy, dtype=np.int64).copy()
        self.dargs = nb_args(spec, builder, ls, ps)
        self.sargs = scorer._args
        mapping = [spec.n_tors + g for g in range(len(spec.alpha)) if spec.alpha[g] > 0]
        self.mut_genes = np.array(list(range(spec.n_tors)) + mapping, dtype=np.int64)

    @classmethod
    def build(cls, lig, rec, box, cache_dir=None, scorer=None):
        scorer = scorer if scorer is not None else GridScorer(rec, lig, box, cache_dir=cache_dir)
        builder = PoseBuilder(lig)
        ls, ps = LigandSites(lig), ProteinSites(rec, scorer)
        return cls(lig, scorer, builder, ls, ps, ChromSpec(builder.n_tors, ls, ps))


@dataclass
class GAResult:
    chroms: np.ndarray
    grid_scores: np.ndarray
    rts: np.ndarray
    niche: np.ndarray
    xyz: np.ndarray
    island: np.ndarray
    n_ops: int
    ops_by_kind: np.ndarray
    n_children: int
    n_init_evals: int
    n_evals: int
    n_invalid: int
    n_dup: int
    n_init_invalid: int
    n_migr_dup: int
    n_niche_repl: int
    best_violations: int
    init_best: float
    extra: dict = field(default_factory=dict)


# ---------------- Numba ----------------
@njit(cache=True)
def seed_nb(seed):
    np.random.seed(seed)


@njit(cache=True)
def repair_nb(c, n_tors, alpha, gene_class):
    """chromosome.repair ile aynı kural (Numba akışıyla): en az MIN_PAIRS farklı (sınıf, hedef) eşlemesi."""
    m = alpha.shape[0]
    amax = 1
    for g in range(m):
        if alpha[g] > amax:
            amax = alpha[g]
    cnt = np.zeros((3, amax), dtype=np.int64)
    used = np.zeros(3, dtype=np.int64)
    cand = np.empty(m, dtype=np.int64)
    while True:
        cnt[:, :] = 0
        used[:] = 0
        distinct = 0
        for g in range(m):
            v = c[n_tors + g]
            if v >= 0:
                k = gene_class[g]
                if cnt[k, v] == 0:
                    distinct += 1
                    used[k] += 1
                cnt[k, v] += 1
        if distinct >= MIN_PAIRS:
            return
        nc = 0
        for g in range(m):
            k = gene_class[g]
            if alpha[g] > used[k]:
                v = c[n_tors + g]
                if v < 0 or cnt[k, v] > 1:
                    cand[nc] = g
                    nc += 1
        g = cand[np.random.randint(0, nc)]
        k = gene_class[g]
        j = np.random.randint(0, alpha[g] - used[k])
        for v in range(alpha[g]):
            if cnt[k, v] == 0:
                if j == 0:
                    c[n_tors + g] = v
                    break
                j -= 1


@njit(cache=True)
def _random_chrom(c, n_tors, alpha, gene_class):
    for k in range(n_tors):
        c[k] = np.random.randint(0, 256)
    for g in range(alpha.shape[0]):
        if alpha[g] > 0 and np.random.random() >= P_NULL:
            c[n_tors + g] = np.random.randint(0, alpha[g])
        else:
            c[n_tors + g] = -1
    repair_nb(c, n_tors, alpha, gene_class)


@njit(cache=True)
def _is_dup(chroms, n, child):
    L = child.shape[0]
    for i in range(n):
        same = True
        for j in range(L):
            if chroms[i, j] != child[j]:
                same = False
                break
        if same:
            return True
    return False


@njit(cache=True)
def insert_nb(chroms, scores, niche, rts, child, child_score, child_niche, child_rt, niche_rmsd):
    """Çocuğu adaya ekler. Dönüş: 2 kopya (eklenmedi), 1 nişin en kötüsü yerine, 0 adanın en kötüsü yerine."""
    P = chroms.shape[0]
    if _is_dup(chroms, P, child):
        return 2
    K = child_niche.shape[0]
    thr = niche_rmsd * niche_rmsd * K
    worst = 0
    worst_n = -1
    n_in = 0
    for i in range(P):
        if scores[i] > scores[worst]:
            worst = i
        d = 0.0
        for k in range(K):
            for a in range(3):
                e = niche[i, k, a] - child_niche[k, a]
                d += e * e
        if d < thr:
            n_in += 1
            if worst_n < 0 or scores[i] > scores[worst_n]:
                worst_n = i
    code = 0
    tgt = worst
    if n_in > 1:
        code = 1
        tgt = worst_n
    chroms[tgt, :] = child
    scores[tgt] = child_score
    niche[tgt, :, :] = child_niche
    rts[tgt, :, :] = child_rt
    return code


@njit(cache=True)
def _eval(c, d, s, xyz, rt):
    n = decode_nb(c, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16], d[17], d[18], d[19], xyz, rt)
    if n < 0:
        return np.inf
    return _all_terms(xyz, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31], s[32], s[33], s[34], s[35]).sum()


@njit(cache=True)
def _select(order, cw):
    u = np.random.random() * cw[cw.shape[0] - 1]
    for r in range(cw.shape[0]):
        if u < cw[r]:
            return order[r]
    return order[cw.shape[0] - 1]


@njit(cache=True)
def _crossover(p1, p2, c1, c2, n_tors, o_don, o_hyd, L):
    c1[:] = p1
    c2[:] = p2
    nbits = 8 * n_tors
    if nbits > 0:
        cut = np.random.randint(1, nbits)                  # 1..nbits-1, MSB önce
        for g in range(n_tors):
            if (g + 1) * 8 <= cut:
                continue
            if g * 8 >= cut:
                c1[g] = p2[g]
                c2[g] = p1[g]
            else:
                k = cut - g * 8                            # p1'den gelen üst bit sayısı (1..7)
                hi = (0xFF << (8 - k)) & 0xFF
                lo = 0xFF ^ hi
                c1[g] = (p1[g] & hi) | (p2[g] & lo)
                c2[g] = (p2[g] & hi) | (p1[g] & lo)
    for seg in range(3):
        a = n_tors if seg == 0 else (o_don if seg == 1 else o_hyd)
        b = o_don if seg == 0 else (o_hyd if seg == 1 else L)
        m = b - a
        if m == 0:
            continue
        if m == 1:
            if np.random.random() < 0.5:
                c1[a] = p2[a]
                c2[a] = p1[a]
            continue
        cut = a + np.random.randint(1, m)
        for g in range(cut, b):
            c1[g] = p2[g]
            c2[g] = p1[g]


@njit(cache=True)
def _mutate(c, n_tors, alpha, mut_genes):
    g = mut_genes[np.random.randint(0, mut_genes.shape[0])]
    if g < n_tors:
        c[g] = c[g] ^ (1 << np.random.randint(0, 8))
    else:
        c[g] = np.random.randint(0, alpha[g - n_tors] + 1) - 1


@njit(cache=True)
def _child(c, C, S, N, R, d, s, xyz, rt, cn, niche_idx, niche_rmsd, cnt):
    cnt[C_CHILD] += 1
    if _is_dup(C, C.shape[0], c):                          # Jones 1997 Şekil 9: kopya eklenmez (skorlanmadan)
        cnt[C_DUP] += 1
        return
    sc = _eval(c, d, s, xyz, rt)
    if not np.isfinite(sc):
        cnt[C_INVALID] += 1
        return
    for k in range(niche_idx.shape[0]):
        for a in range(3):
            cn[k, a] = xyz[niche_idx[k], a]
    if insert_nb(C, S, N, R, c, sc, cn, rt, niche_rmsd) == 1:
        cnt[C_NICHE] += 1


@njit(cache=True)
def _run(seed, chroms, scores, niche, rts, n_islands, pop, n_ops, p_cross, p_mut, cw, niche_rmsd, niche_idx,
         n_tors, alpha, gene_class, o_don, o_hyd, mut_genes, d, s, cnt, ops, fl):
    np.random.seed(seed)
    L = chroms.shape[1]
    xyz = np.empty((d[0].shape[0], 3))
    rt = np.empty((4, 3))
    cn = np.empty((niche_idx.shape[0], 3))
    c1 = np.empty(L, dtype=np.int64)
    c2 = np.empty(L, dtype=np.int64)
    # Başlangıç popülasyonu: geçerli ve ada içinde kopyasız
    for isl in range(n_islands):
        o = isl * pop
        for i in range(pop):
            tries = 0
            while True:
                tries += 1
                if tries > MAX_INIT_TRIES:
                    return -1
                _random_chrom(c1, n_tors, alpha, gene_class)
                if _is_dup(chroms[o:o + pop], i, c1):
                    continue
                cnt[C_INIT] += 1
                sc = _eval(c1, d, s, xyz, rt)
                if np.isfinite(sc):
                    break
                cnt[C_INIT_BAD] += 1
            chroms[o + i, :] = c1
            scores[o + i] = sc
            rts[o + i, :, :] = rt
            for k in range(niche_idx.shape[0]):
                for a in range(3):
                    niche[o + i, k, a] = xyz[niche_idx[k], a]
    fl[0] = scores.min()
    best = np.empty(n_islands)
    for isl in range(n_islands):
        best[isl] = scores[isl * pop:(isl + 1) * pop].min()
    for op in range(n_ops):
        isl = op % n_islands
        o = isl * pop
        C = chroms[o:o + pop]
        S = scores[o:o + pop]
        N = niche[o:o + pop]
        R = rts[o:o + pop]
        order = np.argsort(S, kind="mergesort")
        u = np.random.random()
        dst = isl
        if u < p_cross:
            ops[0] += 1
            a = _select(order, cw)
            b = _select(order, cw)
            while b == a and pop > 1:
                b = _select(order, cw)
            _crossover(C[a], C[b], c1, c2, n_tors, o_don, o_hyd, L)
            repair_nb(c1, n_tors, alpha, gene_class)
            repair_nb(c2, n_tors, alpha, gene_class)
            _child(c1, C, S, N, R, d, s, xyz, rt, cn, niche_idx, niche_rmsd, cnt)
            _child(c2, C, S, N, R, d, s, xyz, rt, cn, niche_idx, niche_rmsd, cnt)
        elif u < p_cross + p_mut:
            ops[1] += 1
            a = _select(order, cw)
            c1[:] = C[a]
            _mutate(c1, n_tors, alpha, mut_genes)
            repair_nb(c1, n_tors, alpha, gene_class)
            _child(c1, C, S, N, R, d, s, xyz, rt, cn, niche_idx, niche_rmsd, cnt)
        else:
            ops[2] += 1
            a = _select(order, cw)
            dst = (isl + 1) % n_islands
            od = dst * pop
            code = insert_nb(chroms[od:od + pop], scores[od:od + pop], niche[od:od + pop], rts[od:od + pop],
                             C[a].copy(), S[a], N[a].copy(), R[a].copy(), niche_rmsd)
            if code == 2:
                cnt[C_MIGR_DUP] += 1
        for j in range(2):
            t = isl if j == 0 else dst
            if j == 1 and dst == isl:
                break
            mn = scores[t * pop:(t + 1) * pop].min()
            if mn > best[t]:
                cnt[C_VIOL] += 1
            best[t] = mn
    return 0


def run_ga(problem, seed_seq, cfg=GAConfig()):
    """Tek GA koşusu. seed_seq: np.random.SeedSequence; aynı tohum aynı sonucu verir."""
    spec = problem.spec
    I, P, L = cfg.n_islands, cfg.pop, spec.length
    if abs(cfg.p_cross + cfg.p_mut + cfg.p_migr - 1.0) > 1e-12:
        raise ValueError("Operatör olasılıkları toplamı 1 olmalı")
    K = len(problem.niche_idx)
    chroms = np.zeros((I * P, L), dtype=np.int64)
    scores = np.zeros(I * P)
    niche = np.zeros((I * P, K, 3))
    rts = np.zeros((I * P, 4, 3))
    cnt = np.zeros(8, dtype=np.int64)
    ops = np.zeros(3, dtype=np.int64)
    fl = np.zeros(1)
    cw = np.cumsum(rank_weights(P, cfg.sel_pressure))
    seed = int(seed_seq.generate_state(1)[0])
    status = _run(seed, chroms, scores, niche, rts, I, P, int(cfg.n_ops), float(cfg.p_cross), float(cfg.p_mut), cw,
                  float(cfg.niche_rmsd), problem.niche_idx, spec.n_tors, spec.alpha, spec.gene_class, spec.o_don,
                  spec.o_hyd, problem.mut_genes, problem.dargs, problem.sargs, cnt, ops, fl)
    if status != 0:
        raise FitError("E_NO_FIT", f"başlangıç bireyi {MAX_INIT_TRIES} denemede geçerli çözülemedi")
    xyz = np.empty((I * P, len(problem.dargs[0]), 3))
    rt = np.empty((4, 3))
    for i in range(I * P):
        decode_nb(chroms[i], *problem.dargs, xyz[i], rt)
    n_evals = int(cnt[C_INIT] + cnt[C_CHILD] - cnt[C_DUP])
    problem.scorer.n_evals += n_evals - int(cnt[C_INVALID] + cnt[C_INIT_BAD])
    return GAResult(chroms=chroms, grid_scores=scores, rts=rts, niche=niche, xyz=xyz,
                    island=np.repeat(np.arange(I), P), n_ops=int(ops.sum()), ops_by_kind=ops,
                    n_children=int(cnt[C_CHILD]), n_init_evals=int(cnt[C_INIT]),
                    n_evals=n_evals, n_invalid=int(cnt[C_INVALID]), n_dup=int(cnt[C_DUP]),
                    n_init_invalid=int(cnt[C_INIT_BAD]), n_migr_dup=int(cnt[C_MIGR_DUP]),
                    n_niche_repl=int(cnt[C_NICHE]), best_violations=int(cnt[C_VIOL]), init_best=float(fl[0]))
