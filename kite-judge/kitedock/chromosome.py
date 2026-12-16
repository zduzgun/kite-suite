"""GA kromozomu ve iki geçişli Kabsch çözümü (Jones 1997 s. 740 ila 741; Plan 2 Görev 3).

Kromozom tek int64 dizisidir: [torsiyon baytları | ligand akseptörü -> protein donör hedefi (don_pts) |
ligand donör H -> protein akseptörü (acc_pts) | (yalnız use_hyd) ligand apolar atomu -> hidrofobik nokta (hyd_pts)].
Torsiyon baytı b (0..255) xyz0'a göre fark açısıdır: -pi + b * 2pi/256 (1,40625°, ikili kod). Eşleme geni -1 boştur.
Çözüm: torsiyonlarla konformer kurulur; eşlenen ligand noktaları protein noktalarına Kabsch ile uydurulur; ikinci
geçişte 1,5 Å'dan yakın çiftlerle yeniden uydurulur, bu tür çift üçten azsa en yakın üç çift kullanılır.
# SOURCE_GAP: Jones 1995a klasörde yok; ilk geçiş tüm eşlenen çiftleri ağırlıksız kullanır.
# SOURCE_GAP (inceleme bulgusu 04.10.2026, PLAN2 sapma 9): tekil uydurma kuralı. Çapraz kovaryans H'nin tekil değerleri
# s1 >= s2 >= s3 için s2 <= RANK_TOL * s1 (veya s1 = 0) ise uydurma tekildir (eşdoğrusal ya da iki farklı hedef; dönme
# gürültüyle belirlenir). İkinci geçiş kümesi tekilse ilk geçiş kalıntı sırasıyla sıradaki çiftler eklenir; ilk geçiş
# (tüm çiftler) tekilse kromozom geçersizdir (-2).
"""
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from .errors import KiteError
from .fastpose import build_xyz
from .ligand import _kabsch
from .site import HB_POINT_DIST, POLAR_MIN, ligand_points

TORS_STEP = 2.0 * np.pi / 256.0
PAIR_CUTOFF = 1.5  # Jones 1997: ikinci geçiş çift mesafesi (Å)
MIN_PAIRS = 3
RANK_TOL = 1e-6
# SOURCE_GAP (PLAN2 sapma 5): Jones 1995a klasörde yok; başlangıçta eşleme geni bu olasılıkla boş.
P_NULL = 0.5


class FitError(KiteError):
    """Uydurma kurulamıyor (kod E_NO_FIT)."""


def byte_to_delta(b):
    return -np.pi + np.asarray(b, dtype=np.float64) * TORS_STEP


class ChromSpec:
    def __init__(self, n_tors, ls, ps):
        self.n_tors = int(n_tors)
        self.n_acc, self.n_don = len(ls.acc_idx), len(ls.don_h)
        # Jones 1997 eşiği (kullanıcı kararı 04.10.2026): eşlenebilir polar özellik < 5 ise (d) dizisi de kromozoma girer.
        n_map_polar = (self.n_acc if len(ps.don_pts) else 0) + (self.n_don if len(ps.acc_pts) else 0)
        self.use_hyd = bool(n_map_polar < POLAR_MIN and len(ps.hyd_pts) > 0)
        self.n_hyd = len(ls.apolar_idx) if self.use_hyd else 0
        self.o_acc = self.n_tors
        self.o_don = self.o_acc + self.n_acc
        self.o_hyd = self.o_don + self.n_don
        self.length = self.o_hyd + self.n_hyd
        self.alpha = np.array([len(ps.don_pts)] * self.n_acc + [len(ps.acc_pts)] * self.n_don
                              + [len(ps.hyd_pts)] * self.n_hyd, dtype=np.int64)
        self.gene_class = np.array([0] * self.n_acc + [1] * self.n_don + [2] * self.n_hyd, dtype=np.int64)
        # Uygulanabilirlik: sınıf başına min(hedefi olan gen, hedef sayısı) toplamı = ulaşılabilir farklı hedef sayısı.
        n_distinct = sum(min(int((self.gene_class == k).sum()), int(self.alpha[self.gene_class == k][0]))
                         for k in range(3) if (self.gene_class == k).any())
        if n_distinct < MIN_PAIRS:
            raise FitError("E_NO_FIT", f"ulaşılabilir farklı hedef {n_distinct} < {MIN_PAIRS}")


def _n_distinct(spec, m):
    return len({(int(k), int(v)) for k, v in zip(spec.gene_class, m) if v >= 0})


def repair(spec, chrom, rng):
    """Kromozom en az üç farklı (sınıf, hedef) eşlemesi taşıyana dek, sınıfında kullanılmayan hedef kalmış ve boş ya da
    başka bir genle aynı hedefi paylaşan bir gene o sınıfta kullanılmayan rastgele bir hedef atar (SOURCE_GAP, sapma 5; inceleme 04.10.2026)."""
    c = np.array(chrom, dtype=np.int64)
    m = c[spec.n_tors:]
    while _n_distinct(spec, m) < MIN_PAIRS:
        used = {}
        for g, (k, v) in enumerate(zip(spec.gene_class, m)):
            if v >= 0:
                used.setdefault((int(k), int(v)), []).append(g)
        n_used = [sum(1 for (k, _) in used if k == cl) for cl in range(3)]
        # Görev 4 düzeltmesi: sınıfının tüm hedefleri kullanılmış gen aday değildir (eski sürüm boş listeden seçebilirdi).
        cand = [g for g in range(len(m)) if spec.alpha[g] > n_used[int(spec.gene_class[g])]
                and (m[g] < 0 or len(used[(int(spec.gene_class[g]), int(m[g]))]) > 1)]
        g = cand[rng.integers(len(cand))]
        k = int(spec.gene_class[g])
        free = [v for v in range(int(spec.alpha[g])) if (k, v) not in used]
        m[g] = free[rng.integers(len(free))]
    return c


def random_chromosome(spec, rng):
    c = np.empty(spec.length, dtype=np.int64)
    c[:spec.n_tors] = rng.integers(0, 256, size=spec.n_tors)
    u = rng.random(len(spec.alpha))
    v = rng.integers(0, np.maximum(spec.alpha, 1))
    c[spec.n_tors:] = np.where((spec.alpha > 0) & (u >= P_NULL), v, -1)
    return repair(spec, c, rng)


def _kabsch_s(p, q):
    """ligand._kabsch ile aynı R, t; ek olarak çapraz kovaryansın tekil değerleri."""
    mp, mq = p.mean(axis=0), q.mean(axis=0)
    h = (p - mp).T @ (q - mq)
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, mq - mp @ r.T, s


def _degenerate(s):
    return s[0] <= 0.0 or s[1] <= RANK_TOL * s[0]


def two_pass_kabsch(p, q, return_sel=False):
    """(R, t, kullanılan çift sayısı ya da tekilse -2[, seçilen çift indeksleri]); q ≈ p @ R.T + t."""
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    r, t, s = _kabsch_s(p, q)
    if _degenerate(s):
        sel = np.arange(len(p))
        return (r, t, -2, sel) if return_sel else (r, t, -2)
    d = np.linalg.norm(p @ r.T + t - q, axis=1)
    order = np.argsort(d, kind="mergesort")
    mask = d < PAIR_CUTOFF
    if mask.sum() < MIN_PAIRS:
        mask[:] = False
        mask[order[:MIN_PAIRS]] = True
    while True:
        sel = np.where(mask)[0]
        r, t, s = _kabsch_s(p[sel], q[sel])
        if not _degenerate(s):
            break
        mask[next(i for i in order if not mask[i])] = True   # ilk geçiş tekil değilse tüm küme tekil değildir
    return (r, t, len(sel), sel) if return_sel else (r, t, len(sel))


def _pairs(spec, ls, ps, chrom, x):
    acc, don, apo = ligand_points(ls, x)
    p, q = [], []
    for i in range(spec.n_acc):
        v = chrom[spec.o_acc + i]
        if v >= 0:
            p.append(acc[i]); q.append(ps.don_pts[v])
    for i in range(spec.n_don):
        v = chrom[spec.o_don + i]
        if v >= 0:
            p.append(don[i]); q.append(ps.acc_pts[v])
    for i in range(spec.n_hyd):
        v = chrom[spec.o_hyd + i]
        if v >= 0:
            p.append(apo[i]); q.append(ps.hyd_pts[v])
    return np.array(p).reshape(-1, 3), np.array(q).reshape(-1, 3)


def rt_to_params(rt, center):
    """Numba çözücünün rt (4,3) çıktısından (satır 0 ila 2 R, satır 3 t) PoseBuilder parametreleri (rotvec, trans).
    Dejenere uydurmada (ör. iki özellik aynı hedefe eşli, tekil değerler sıfır) dönme tek değildir; GA'nın skorladığı
    poz ile aday parametreleri aynı olsun diye parametreler her zaman Numba çözücünün kendi R ve t'sinden alınır."""
    r, t = np.asarray(rt[:3]), np.asarray(rt[3])
    return Rotation.from_matrix(r).as_rotvec(), t + center @ r.T - center


def decode_ref(spec, builder, ls, ps, chrom):
    """Python referans çözücü: (rotvec, trans, tors, xyz, kullanılan çift)."""
    chrom = np.asarray(chrom, dtype=np.int64)
    tors = byte_to_delta(chrom[:spec.n_tors])
    x = builder.build(np.zeros(3), np.zeros(3), tors)
    p, q = _pairs(spec, ls, ps, chrom, x)
    if len(p) < MIN_PAIRS:
        raise FitError("E_NO_FIT", f"kromozomda {len(p)} eşleme")
    r, t, n_used = two_pass_kabsch(p, q)
    center = builder.arrays["center"]
    rotvec = Rotation.from_matrix(r).as_rotvec()
    trans = t + center @ r.T - center
    return rotvec, trans, tors, x @ r.T + t, n_used


# ---------------- Numba ----------------
def nb_args(spec, builder, ls, ps):
    a = builder.arrays
    f = lambda z: np.ascontiguousarray(np.asarray(z, dtype=np.float64).reshape(-1, 3))
    i = lambda z: np.ascontiguousarray(np.asarray(z, dtype=np.int64))
    return (a["xyz0"], a["center"], a["order"], a["bond_j"], a["bond_k"], a["mv_ptr"], a["mv_idx"],
            spec.n_tors, spec.o_acc, spec.n_acc, spec.o_don, spec.n_don, spec.o_hyd, spec.n_hyd,
            i(ls.acc_idx), i(ls.don_h).reshape(-1, 2), i(ls.apolar_idx), f(ps.don_pts), f(ps.acc_pts), f(ps.hyd_pts))


@njit(cache=True)
def _kabsch_nb(p, q):
    n = p.shape[0]
    mp = np.zeros(3)
    mq = np.zeros(3)
    for i in range(n):
        mp += p[i]
        mq += q[i]
    mp /= n
    mq /= n
    h = np.zeros((3, 3))
    for i in range(n):
        for a in range(3):
            for b in range(3):
                h[a, b] += (p[i, a] - mp[a]) * (q[i, b] - mq[b])
    u, s, vt = np.linalg.svd(h)
    v = vt.T
    d = np.sign(np.linalg.det(v @ u.T))
    dm = np.eye(3)
    dm[2, 2] = d
    r = v @ dm @ u.T
    t = mq - r @ mp
    return r, t, s


@njit(cache=True)
def _degenerate_nb(s):
    return s[0] <= 0.0 or s[1] <= RANK_TOL * s[0]


@njit(cache=True)
def two_pass_nb(p, q):
    r, t, s = _kabsch_nb(p, q)
    if _degenerate_nb(s):
        return r, t, -2
    n = p.shape[0]
    d = np.empty(n)
    for i in range(n):
        s = 0.0
        for a in range(3):
            e = r[a, 0] * p[i, 0] + r[a, 1] * p[i, 1] + r[a, 2] * p[i, 2] + t[a] - q[i, a]
            s += e * e
        d[i] = np.sqrt(s)
    order = np.argsort(d, kind="mergesort")
    mask = d < PAIR_CUTOFF
    if mask.sum() < MIN_PAIRS:
        mask[:] = False
        for i in range(MIN_PAIRS):
            mask[order[i]] = True
    while True:
        sel = np.where(mask)[0]
        r, t, s = _kabsch_nb(p[sel], q[sel])
        if not _degenerate_nb(s):
            break
        for i in order:
            if not mask[i]:
                mask[i] = True
                break
    return r, t, sel.shape[0]


@njit(cache=True)
def decode_nb(chrom, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, n_tors, o_acc, n_acc, o_don, n_don, o_hyd,
              n_hyd, acc_idx, don_h, apolar_idx, don_pts, acc_pts, hyd_pts, out, rt):
    """Pozu out dizisine, dönme ve ötelemeyi rt (4,3) dizisine yazar; kullanılan çift sayısını, eşleme üçten azsa -1
    döndürür."""
    tors = np.empty(n_tors)
    for k in range(n_tors):
        tors[k] = -np.pi + chrom[k] * TORS_STEP
    z3 = np.zeros(3)
    build_xyz(xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, z3, z3, tors, out)
    m = n_acc + n_don + n_hyd
    p = np.empty((m, 3))
    q = np.empty((m, 3))
    k = 0
    for i in range(n_acc):
        v = chrom[o_acc + i]
        if v >= 0:
            p[k] = out[acc_idx[i]]
            q[k] = don_pts[v]
            k += 1
    for i in range(n_don):
        v = chrom[o_don + i]
        if v >= 0:
            h, dd = don_h[i, 0], don_h[i, 1]
            w = out[h] - out[dd]
            p[k] = out[dd] + HB_POINT_DIST * w / np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
            q[k] = acc_pts[v]
            k += 1
    for i in range(n_hyd):
        v = chrom[o_hyd + i]
        if v >= 0:
            p[k] = out[apolar_idx[i]]
            q[k] = hyd_pts[v]
            k += 1
    if k < MIN_PAIRS:
        return -1
    r, t, n_used = two_pass_nb(p[:k], q[:k])
    for a in range(3):
        for b in range(3):
            rt[a, b] = r[a, b]
        rt[3, a] = t[a]
    for i in range(out.shape[0]):
        x, y, z = out[i, 0], out[i, 1], out[i, 2]
        for a in range(3):
            out[i, a] = r[a, 0] * x + r[a, 1] * y + r[a, 2] * z + t[a]
    return n_used
