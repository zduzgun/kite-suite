"""Izgarasız, Numba ile derlenmiş kesin ChemPLP skoru (ExactFastScorer; Plan 4 Görev 4b, kullanıcı kararı 05.10.2026).

ReferenceScorer'ın (saf Python, doğruluk ölçütü) hızlı karşılığı; kesin skorla cila (polish="exact") bunu kullanır.
- PLP ve itici terim (Korb 2009 denklem 4 ve 5, Tablo 2 ve 3) ızgarasız, ligand ağır atomu ile protein atomu (ptype >= 0,
  metaller dahil) çiftleri üzerinden. Protein atomları hücre listesine yerleşir: hücre boyu en büyük kesim mesafesi
  (reference.PLP_CUTOFF, Tablo 3'ten), her ligand atomu yalnız kendi hücresine ve 26 komşusuna bakar. Hücre ızgarası
  kapsam kutusunu (kutu ± GRID_PAD) her yandan bir hücre aşar; bunun dışındaki protein atomu kapsam içindeki hiçbir
  ligand atomuna kesimden yakın olamaz. Kesimden uzak çift atlanır; referansta da katkısı 0'dır. Kapsam kuralı
  referansla aynı: kapsam dışındaki ligand atomu PLP'ye katkı vermez.
- H-bağı, metal, ligand iç çakışması, torsiyon ve c_site motor A çekirdeğiyle (fastscore._all_terms) hesaplanır: aynı
  hazırlık verisi ve ön elemeler (GridScorer ile özdeş, testle sınanır). Bu çağrıda PLP ızgarası sıfırla dolu 2x2x2 bir
  yer tutucudur; çekirdeğin PLP çıktısı (0) kesin değerle değiştirilir. Motor A ızgara yolu değişmez.
- Toplam, ReferenceScorer.score gibi terim sırasıyla ardışık yapılır.
Doğruluk sözleşmesi: her terim ve toplam ReferenceScorer ile mutlak 1e-8 içinde (yalnız toplama sırası farkı);
tests/test_fastexact.py. Yeni sabit yoktur.
"""
import numpy as np
from numba import njit

from . import params as P
from .fastscore import PREFILTER_MARGIN, _all_terms, _csr, _inside
from .grid import kind_table, param_tables, plp_value, rep_value
from .reference import PLP_CUTOFF, TERM_KEYS, ReferenceScorer


def _cell_list(rec, cov_lo, cov_hi, size):
    """Protein atomları (ptype >= 0) için hücre listesi: (başlangıç, hücre boyu, boyut, CSR başlangıçları, hücre sırasıyla
    koordinatlar, ptype). Hücre ızgarası [cov_lo - size, cov_hi + size] aralığını kapsar."""
    origin = np.asarray(cov_lo, dtype=np.float64) - size
    shape = np.floor((np.asarray(cov_hi, dtype=np.float64) + size - origin) / size).astype(np.int64) + 1
    prot = np.where(rec.ptype >= 0)[0]
    x = rec.xyz[prot]
    keep = prot[np.all((x >= cov_lo - size) & (x <= cov_hi + size), axis=1)] if len(prot) else prot
    x = rec.xyz[keep]
    c = np.clip(np.floor((x - origin) / size).astype(np.int64), 0, shape - 1)
    cell = (c[:, 0] * shape[1] + c[:, 1]) * shape[2] + c[:, 2]
    order = np.argsort(cell, kind="stable")
    start = np.zeros(int(np.prod(shape)) + 1, dtype=np.int64)
    start[1:] = np.cumsum(np.bincount(cell, minlength=int(np.prod(shape))))
    return (origin, float(size), shape, start, np.ascontiguousarray(x[order], dtype=np.float64),
            np.ascontiguousarray(rec.ptype[keep][order], dtype=np.int64))


@njit(cache=True)
def _cidx(x, o, size, n):
    i = int(np.floor((x - o) / size))
    if i < 0:
        return 0
    if i > n - 1:
        return n - 1
    return i


@njit(cache=True)
def _plp_exact(xyz, heavy, cls, cov_lo, cov_hi, c_origin, c_size, c_shape, c_start, c_xyz, c_pc, kinds, plp, rep):
    """ReferenceScorer._plp_term karşılığı: kapsam içindeki her ligand ağır atomu için kesim içindeki protein atomlarının
    Tablo 2 türüne göre plp ya da rep katkısı."""
    cut2 = c_size * c_size
    n0, n1, n2 = c_shape[0], c_shape[1], c_shape[2]
    tot = 0.0
    for t in range(heavy.shape[0]):
        p = xyz[heavy[t]]
        if not _inside(p, cov_lo, cov_hi):
            continue
        lc = cls[t]
        px, py, pz = p[0], p[1], p[2]
        i0 = _cidx(px, c_origin[0], c_size, n0)
        i1 = _cidx(py, c_origin[1], c_size, n1)
        i2 = _cidx(pz, c_origin[2], c_size, n2)
        for a in range(max(i0 - 1, 0), min(i0 + 2, n0)):
            for b in range(max(i1 - 1, 0), min(i1 + 2, n1)):
                base = (a * n1 + b) * n2
                for c in range(max(i2 - 1, 0), min(i2 + 2, n2)):
                    for k in range(c_start[base + c], c_start[base + c + 1]):
                        dx, dy, dz = px - c_xyz[k, 0], py - c_xyz[k, 1], pz - c_xyz[k, 2]
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 > cut2:                      # kesimden uzak: plp ve rep 0 (referansta sorgu dışı)
                            continue
                        r = np.sqrt(d2)
                        kd = kinds[lc, c_pc[k]]
                        if kd == 0:
                            tot += rep_value(r, rep[0], rep[1], rep[2], rep[3])
                        else:
                            tot += plp_value(r, plp[kd, 0], plp[kd, 1], plp[kd, 2], plp[kd, 3], plp[kd, 4], plp[kd, 5])
    return tot


@njit(cache=True)
def _exact_terms(xyz, e, s):
    """11 terim (TERM_KEYS sırası). e: hücre listesi ve PLP tabloları; s: motor A çekirdek argümanları (yer tutucu ızgara)."""
    out = _all_terms(xyz, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14],
                     s[15], s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26], s[27], s[28],
                     s[29], s[30], s[31], s[32], s[33], s[34], s[35])
    out[0] = _plp_exact(xyz, s[0], s[1], s[6], s[7], e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8])
    return out


@njit(cache=True)
def _exact_score(xyz, e, s):
    """Terimlerin ardışık toplamı (ReferenceScorer.score ile aynı sıra)."""
    t = _exact_terms(xyz, e, s)
    res = 0.0
    for i in range(t.shape[0]):
        res += t[i]
    return res


class ExactFastScorer:
    """Kesin ChemPLP (ızgarasız) Numba skoru; arayüz ReferenceScorer ve GridScorer ile aynı (.terms, .score, .n_evals)."""

    def __init__(self, rec, lig, box, weights=P.M5, torsion="mmff"):
        ref = ReferenceScorer(rec, lig, box, weights, torsion=torsion)
        self.ref, self.n_evals = ref, 0
        plp, rep = param_tables(dict(weights))
        self._cells = _cell_list(rec, ref.cov_lo, ref.cov_hi, float(PLP_CUTOFF))
        e = self._cells + (kind_table(), plp, rep)

        # PLP dışı terimler: GridScorer.__init__ ile aynı hazırlık ve ön elemeler (test_fastexact bunu sınar); ızgara
        # yerine sıfır dolu yer tutucu (2x2x2, aralık 1 Å).
        i64 = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.int64))
        lt = ref.lt
        m_lo, m_hi = ref.cov_lo - PREFILTER_MARGIN, ref.cov_hi + PREFILTER_MARGIN
        near = lambda x: np.all((x >= m_lo) & (x <= m_hi), axis=-1) if len(x) else np.zeros(0, bool)
        p_don = rec.donor_h[near(rec.xyz[rec.donor_h[:, 0]])] if len(rec.donor_h) else rec.donor_h
        cp = [(m, p) for m, p in ref.coord_points if near(np.asarray(p)[None])[0]]
        l_nb_ptr, l_nb_idx = _csr(lt["acc_nb"])
        p_nb_ptr, p_nb_idx = _csr(rec.neighbors)
        cho_keep = near(rec.cho_h_xyz) if len(rec.cho_c) else np.zeros(0, bool)
        s = (
            i64(ref.lig_heavy), i64(lt["ptype"][ref.lig_heavy]), np.zeros((4, 2, 2, 2)), ref.cov_lo.copy(), 1.0,
            i64([2, 2, 2]),
            ref.cov_lo, ref.cov_hi, ref.lo, ref.hi, i64(ref.root_heavy),
            i64(ref.l_acc), i64(ref.l_acc_o), i64(lt["charge"]), l_nb_ptr, l_nb_idx, i64(ref.l_don).reshape(-1, 2),
            i64(ref.l_cho).reshape(-1, 2),
            np.ascontiguousarray(rec.xyz), i64(rec.charge), p_nb_ptr, p_nb_idx, i64(p_don).reshape(-1, 2),
            i64(ref.p_acc[near(rec.xyz[ref.p_acc])]), i64(ref.p_acc_o[near(rec.xyz[ref.p_acc_o])]),
            np.ascontiguousarray(rec.cho_h_xyz[cho_keep]).reshape(-1, 3), i64(rec.cho_c[cho_keep]),
            i64([m for m in ref.eq14_metals if near(rec.xyz[m][None])[0]]),
            i64([m for m, _ in cp]), np.array([p for _, p in cp], dtype=np.float64).reshape(-1, 3),
            i64(ref.clash_pairs).reshape(-1, 2), np.ascontiguousarray(ref.clash_rc, dtype=np.float64),
            i64(ref.tors_quads).reshape(-1, 4), np.ascontiguousarray(ref.tors_phi0, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(ref.tors_table, dtype=np.float64).reshape(-1, 360),
            np.array([ref.w["w_hb"], ref.w["w_hb_ch"], ref.w["w_hb_cho"], ref.w["w_met"], ref.w["w_met_ch"],
                      ref.w["w_tors"], P.CLASH_W, P.W_CLASH, P.SITE_CONST], dtype=np.float64),
        )
        self._args = (e, s)

    def terms(self, xyz):
        out = _exact_terms(np.ascontiguousarray(xyz, dtype=np.float64), *self._args)
        return {k: float(v) for k, v in zip(TERM_KEYS, out)}

    def score(self, xyz):
        self.n_evals += 1
        return float(_exact_score(np.ascontiguousarray(xyz, dtype=np.float64), *self._args))
