"""Izgarasız, çift çift hesaplayan referans ChemPLP skoru (doğruluk ölçütü; yavaş).

Terimler: PLP, H-bağı (hb, hb_ch, hb_cho), metal (met, met_ch, met_coord, met_coord_ch), ligand iç çakışması,
torsiyon ve c_site (Korb 2009 denklem 3 ila 18).
"""
from collections import deque

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from . import params as P
from . import metal, terms, torsion
from . import torsion as torsion_module   # ReferenceScorer.__init__ içinde `torsion` parametresi modülü gölgeler
from .ligand import _dihedral, _wrap
from .typing import ACCEPTOR, DONACC, DONOR, METAL, NONPOLAR, ligand_types

# Korb 2009 Tablo 2: PAIR[ligand tipi][protein tipi]
PAIR = {
    DONOR: {DONOR: "rep", ACCEPTOR: "hbond", DONACC: "hbond", NONPOLAR: "buried", METAL: "rep"},
    ACCEPTOR: {DONOR: "hbond", ACCEPTOR: "rep", DONACC: "hbond", NONPOLAR: "buried", METAL: "metal"},
    DONACC: {DONOR: "hbond", ACCEPTOR: "hbond", DONACC: "hbond", NONPOLAR: "buried", METAL: "metal"},
    NONPOLAR: {DONOR: "buried", ACCEPTOR: "buried", DONACC: "buried", NONPOLAR: "nonpolar", METAL: "buried"},
}
PLP_WEIGHT = {"hbond": "w_plp_hb", "metal": "w_plp_met", "buried": "w_plp_bur", "nonpolar": "w_plp_nonp"}
PLP_CUTOFF = max(max(v[3] for v in P.PLP.values()), P.REP[1])
TERM_KEYS = ("plp", "hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch", "clash", "tors", "site")

_CLASS1 = {"O", "N", "F", "Cl", "Br"}
# Tablo 4: (r_clash 1-4, r_clash >1-4)
_RC = {"c11": (2.50, 2.50), "c23": (2.50, 2.75), "other": (2.75, 3.00)}


def clash_rc(elem_a, has_h_a, elem_b, has_h_b, n_bonds):
    """Tablo 4 kesim mesafesi. class1: O, N, F, Cl, Br; class2: class1 içinden H taşımayanlar; class3: diğer."""
    c1a, c1b = elem_a in _CLASS1, elem_b in _CLASS1
    c2a = c1a and not (elem_a in ("N", "O") and has_h_a)
    c2b = c1b and not (elem_b in ("N", "O") and has_h_b)
    if c1a and c1b:
        key = "c11"
    elif (c2a and not c1b) or (c2b and not c1a):
        key = "c23"
    else:
        key = "other"
    return _RC[key][0] if n_bonds == 3 else _RC[key][1]


def _angle(a, b, c):
    """∠abc (derece)."""
    u, v = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0))))


class ReferenceScorer:
    def __init__(self, rec, lig, box, weights=P.M5, torsion="mmff"):
        self.rec, self.lig, self.w = rec, lig, dict(weights)
        self.torsion_source = torsion
        self.lt = ligand_types(lig.mol)
        center = np.asarray(box["center_A"], dtype=np.float64)
        half = np.asarray(box["size_A"], dtype=np.float64) / 2.0
        self.lo, self.hi = center - half, center + half
        self.cov_lo, self.cov_hi = self.lo - P.GRID_PAD, self.hi + P.GRID_PAD

        self.prot = np.where(rec.ptype >= 0)[0]
        self.prot_tree = cKDTree(rec.xyz[self.prot])
        w = self.w
        self._plp = {k: (*P.PLP[k], w[PLP_WEIGHT[k]], P.PLP_F) for k in PLP_WEIGHT}
        self._rep = (P.REP[0], P.REP[1], 0.1 * w["w_plp_rep"], 20.0 * w["w_plp_rep"])

        mol = lig.mol
        heavy = lig.heavy
        self.lig_heavy = heavy
        self.root_heavy = np.array([a for a in lig.root if mol.GetAtomWithIdx(int(a)).GetAtomicNum() > 1], dtype=np.int64)
        if len(self.root_heavy) == 0:
            self.root_heavy = np.asarray(lig.root, dtype=np.int64)
        self._init_clash()
        self.tors_table = torsion_module.build_table(lig, torsion)
        self.tors_quads = torsion_module.reference_quads(lig)
        x0 = lig.xyz0
        self.tors_phi0 = np.array([_dihedral(x0[i], x0[j], x0[k], x0[l]) for i, j, k, l in self.tors_quads])
        self._init_polar()

    def _init_polar(self):
        rec, lt = self.rec, self.lt
        elem_l = np.array([a.GetSymbol() for a in self.lig.mol.GetAtoms()])
        self.l_acc = np.where((lt["ptype"] == ACCEPTOR) | (lt["ptype"] == DONACC))[0]
        self.l_acc_o = np.array([a for a in self.l_acc if elem_l[a] == "O"], dtype=np.int64)
        self.l_don = lt["donor_h"]
        self.l_cho = lt["cho_h"]
        self.p_acc = np.where((rec.ptype == ACCEPTOR) | (rec.ptype == DONACC))[0]
        self.p_acc_o = np.array([a for a in self.p_acc if rec.elem[a] == "O"], dtype=np.int64)
        self.p_don = rec.donor_h
        self.eq14_metals = np.array([m for m in rec.metals if metal.mode(rec, m) == "eq14"], dtype=np.int64)
        self.coord_points = metal.coord_points(rec)

    # SOURCE_GAP: Korb 'farklı katı parçalar, dönebilen bağlarla ayrılmış' der; parçaların yalnız ağır atom tanımlı
    # dönebilen bağlarla ayrılması (terminal OH/NH dönmeleri ayırmaz) bizim yorumumuzdur.
    def _init_clash(self):
        """Çakışma çiftleri: farklı katı parçalarda ve en az 3 bağ uzaklıkta ligand ağır atomları. Katı parçalar
        ağır atomlarla tanımlı dönebilen bağlarla ayrılır (terminal polar H dönmeleri ağır atom mesafesini değiştirmez)."""
        lig, mol = self.lig, self.lig.mol
        n = mol.GetNumAtoms()
        cut = {frozenset(b) for b, hd in zip(lig.rot_bonds, lig.tors_heavy) if hd}
        frag = [-1] * n
        nf = 0
        for s in range(n):
            if frag[s] >= 0:
                continue
            frag[s] = nf
            q = deque([s])
            while q:
                a = q.popleft()
                for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                    b = nb.GetIdx()
                    if frag[b] < 0 and frozenset((a, b)) not in cut:
                        frag[b] = nf
                        q.append(b)
            nf += 1
        dist = Chem.GetDistanceMatrix(mol)
        pairs, rcs = [], []
        heavy = [int(a) for a in lig.heavy]
        for x, a in enumerate(heavy):
            atom_a = mol.GetAtomWithIdx(a)
            for b in heavy[x + 1:]:
                if frag[a] == frag[b] or dist[a, b] < 3:
                    continue
                atom_b = mol.GetAtomWithIdx(b)
                rcs.append(clash_rc(atom_a.GetSymbol(), atom_a.GetTotalNumHs(includeNeighbors=True) > 0,
                                    atom_b.GetSymbol(), atom_b.GetTotalNumHs(includeNeighbors=True) > 0, int(dist[a, b])))
                pairs.append((a, b))
        self.clash_pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        self.clash_rc = np.array(rcs, dtype=np.float64)

    # SOURCE_GAP: PLP yalnız ligand ağır atomları için hesaplanır (Tablo 1 tipleri ağır atomlara verilir; H'nin
    # dışlanması bizim yorumumuzdur).
    def _plp_term(self, xyz):
        rec, total = self.rec, 0.0
        for a in self.lig_heavy:
            p = xyz[a]
            if np.any(p < self.cov_lo) or np.any(p > self.cov_hi):
                continue  # ızgara kapsamı dışında PLP katkısı 0 (ızgaralı skorla aynı kural)
            lt = int(self.lt["ptype"][a])
            for k in self.prot_tree.query_ball_point(p, r=PLP_CUTOFF):
                b = self.prot[k]
                r = float(np.linalg.norm(p - rec.xyz[b]))
                kind = PAIR[lt][int(rec.ptype[b])]
                total += terms.rep(r, *self._rep) if kind == "rep" else terms.plp(r, *self._plp[kind])
        return total

    def _clash_term(self, xyz):
        total = 0.0
        for (a, b), rc in zip(self.clash_pairs, self.clash_rc):
            total += terms.clash(float(np.linalg.norm(xyz[a] - xyz[b])), rc, P.CLASH_W)
        return P.W_CLASH * total

    def _tors_term(self, xyz):
        total = 0.0
        for t, (i, j, k, l) in enumerate(self.tors_quads):
            total += torsion.lookup(self.tors_table[t], _dihedral(xyz[i], xyz[j], xyz[k], xyz[l]) - self.tors_phi0[t])
        return self.w["w_tors"] * total

    # ---------------- H-bağı ve metal (denklem 11 ila 17) ----------------
    def _covered(self, idx, xyz):
        """Korb 2009: bağlanma bölgesi dışında etkileşim potansiyeli hesaplanmaz. Ligand atomu ızgara kapsamı
        (kutu ± GRID_PAD) içinde olanlar; PLP ile aynı kural."""
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            return idx
        p = xyz[idx]
        return idx[np.all((p >= self.cov_lo) & (p <= self.cov_hi), axis=1)]

    def _inside(self, p):
        return bool(np.all(p >= self.cov_lo) and np.all(p <= self.cov_hi))

    def _beta(self, nbs, nb_xyz, a_xyz, x_xyz, x1, x2):
        """Akseptör komşuları q için Π f(|∠qAX - 180|, x1, x2); X donör H ya da metal."""
        val = 1.0
        for q in nbs:
            val *= terms.ramp(abs(_angle(nb_xyz[q], a_xyz, x_xyz) - 180.0), x1, x2)
            if val == 0.0:
                break
        return val

    def _best_hbond(self, h_xyz, d_xyz, h_charged, acc_idx, acc_xyz, acc_charge, acc_nb, nb_xyz, r0, a1, a2, cho):
        """Bir donör H için en iyi (en negatif) etkileşim: (katkı, yüklü çift mi)."""
        best, best_ch = 0.0, False
        if len(acc_idx) == 0:
            return best, best_ch
        near = acc_idx[np.linalg.norm(acc_xyz[acc_idx] - h_xyz, axis=1) <= r0 + 0.65]
        for a in near:
            r = float(np.linalg.norm(acc_xyz[a] - h_xyz))
            fr = terms.ramp(abs(r - r0), 0.25, 0.65)
            if fr == 0.0:
                continue
            fa = terms.ramp(abs(_angle(d_xyz, h_xyz, acc_xyz[a]) - 180.0), a1, a2)
            if fa == 0.0:
                continue
            val = fr * fa * self._beta(acc_nb[a], nb_xyz, acc_xyz[a], h_xyz, 80.0, 100.0)
            if cho:
                c, ch = self.w["w_hb_cho"] * val, False
            else:
                ch = bool(h_charged and acc_charge[a] < 0)
                c = self.w["w_hb"] * (self.w["w_hb_ch"] if ch else 1.0) * val
            if c < best:
                best, best_ch = c, ch
        return best, best_ch

    def _hbond_terms(self, xyz, out):
        rec, lt = self.rec, self.lt
        l_acc = self._covered(self.l_acc, xyz)
        l_acc_o = self._covered(self.l_acc_o, xyz)
        for h, d in self.p_don:  # protein donör H -> ligand akseptör
            c, ch = self._best_hbond(rec.xyz[h], rec.xyz[d], rec.charge[d] > 0, l_acc, xyz, lt["charge"],
                                     lt["acc_nb"], xyz, 1.85, 30.0, 80.0, False)
            out["hb_ch" if ch else "hb"] += c
        for h, d in self.l_don:  # ligand donör H -> protein akseptör
            if not self._inside(xyz[h]):
                continue
            c, ch = self._best_hbond(xyz[h], xyz[d], lt["charge"][d] > 0, self.p_acc, rec.xyz, rec.charge,
                                     rec.neighbors, rec.xyz, 1.85, 30.0, 80.0, False)
            out["hb_ch" if ch else "hb"] += c
        for h, c_ in self.l_cho:  # ligand CH-donör -> protein O akseptör
            if not self._inside(xyz[h]):
                continue
            out["hb_cho"] += self._best_hbond(xyz[h], xyz[c_], False, self.p_acc_o, rec.xyz, rec.charge,
                                              rec.neighbors, rec.xyz, 2.35, 50.0, 100.0, True)[0]
        for hx, c_ in zip(rec.cho_h_xyz, rec.cho_c):  # protein His CH-donör -> ligand O akseptör
            out["hb_cho"] += self._best_hbond(hx, rec.xyz[c_], False, l_acc_o, xyz, lt["charge"],
                                              lt["acc_nb"], xyz, 2.35, 50.0, 100.0, True)[0]

    def _metal_terms(self, xyz, out):
        rec, lt, w = self.rec, self.lt, self.w
        l_acc = self._covered(self.l_acc, xyz)
        for m in self.eq14_metals:  # denklem 14: her akseptör-metal çifti
            mx = rec.xyz[m]
            for a in l_acc:
                r = float(np.linalg.norm(xyz[a] - mx))
                fr = terms.ramp(r, 2.6, 3.0)
                if fr == 0.0:
                    continue
                c = w["w_met"] * fr * self._beta(lt["acc_nb"][a], xyz, xyz[a], mx, 80.0, 90.0)
                if lt["charge"][a] < 0:
                    out["met_ch"] += w["w_met_ch"] * c  # denklem 16
                else:
                    out["met"] += c
        for m, p in self.coord_points:  # denklem 15: her uydurma noktasına yalnız en iyi akseptör
            mx = rec.xyz[m]
            best, best_ch = 0.0, False
            for a in l_acc:
                fr = terms.ramp(float(np.linalg.norm(xyz[a] - p)), 0.6, 0.8)
                if fr == 0.0:
                    continue
                ch = bool(lt["charge"][a] < 0)
                c = w["w_met"] * fr * self._beta(lt["acc_nb"][a], xyz, xyz[a], mx, 80.0, 90.0)
                c *= w["w_met_ch"] if ch else 1.0  # denklem 17
                if c < best:
                    best, best_ch = c, ch
            out["met_coord_ch" if best_ch else "met_coord"] += best

    def terms(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64)
        out = dict.fromkeys(TERM_KEYS, 0.0)
        out["plp"] = self._plp_term(xyz)
        self._hbond_terms(xyz, out)
        self._metal_terms(xyz, out)
        out["clash"] = self._clash_term(xyz)
        out["tors"] = self._tors_term(xyz)
        out["site"] = terms.site_penalty(xyz[self.root_heavy].mean(axis=0), xyz[self.lig_heavy], self.lo, self.hi)
        return out

    def score(self, xyz):
        return float(sum(self.terms(xyz).values()))
