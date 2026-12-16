"""Reseptör modeli ve ChemPLP atom tipleme (Korb 2009 Tablo 1), receptor.pdbqt'den.

PDBQT'de bağ derecesi ve yük yoktur. Bağlar mesafeyle (kovalent yarıçap toplamı + 0,45 Å) kurulur;
metal iyonları kovalent bağa katılmaz. Polar H (HD) en yakın N/O/S'ye bağlanır. Yükler kalıntı şablonundan,
hazırlıktaki protonasyonla tutarlı olacak şekilde okunur.
"""
from pathlib import Path

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from .typing import ACCEPTOR, DONACC, DONOR, METAL, NONPOLAR

# SOURCE_GAP: Korb 2009 "metal-ion" der, liste vermez. Hazırlıkta (R04-PB1) tutulan iyonları kapsar.
METALS = frozenset({"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
                    "Cd", "Hg", "Al", "Cr", "V", "Mo", "W", "Pt", "Pd", "Ag", "Au", "Ga"})
# SOURCE_GAP (kullanıcı kararı 03.10.2026): metale bu mesafeden yakın polar H hazırlık hatasıdır, yok sayılır.
METAL_H_CUTOFF = 1.6
# SOURCE_GAP: bağ algılama payı kaynakta yok (plan değeri).
BOND_TOL = 0.45      # kovalent yarıçap toplamına eklenen pay (plan)
# Polar H ebeveyni: ideal X-H uzunluğuna en yakın N/O/S (ayrıştırma kuralı, skor parametresi değil).
# Hazırlıkta S-H 1,37 Å; N-H ve O-H yaklaşık 1,0 Å.
XH_IDEAL = {"N": 1.01, "O": 0.96, "S": 1.34}
XH_TOL = 0.2
# SOURCE_GAP: His CE1/CD2 CH donör H konumu için C-H uzunluğu kaynakta yok (plan değeri).
CH_LENGTH = 1.08     # His C-H uzunluğu (plan)
AD_ELEMENT = {"A": "C", "C": "C", "N": "N", "NA": "N", "NS": "N", "OA": "O", "OS": "O", "SA": "S", "S": "S",
              "HD": "H", "HS": "H", "H": "H"}
_PT = Chem.GetPeriodicTable()


def _element(ad):
    el = AD_ELEMENT.get(ad, ad)
    try:
        _PT.GetAtomicNumber(el)
    except Exception:
        raise ValueError(f"Desteklenmeyen PDBQT atom tipi: {ad!r}") from None
    return el


class Receptor:
    @classmethod
    def from_pdbqt(cls, path):
        lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.startswith(("ATOM", "HETATM"))]
        if not lines:
            raise ValueError("Reseptörde atom yok")
        r = cls()
        r.name = [l[12:16].strip() for l in lines]
        r.resname = [l[17:20].strip() for l in lines]
        r.resid = [(l[21], l[22:26].strip(), l[26]) for l in lines]
        r.ad = [l[77:79].strip() for l in lines]
        r.elem = np.array([_element(a) for a in r.ad])
        r.xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines], dtype=np.float64)
        r._type()
        return r

    def _type(self):
        n = len(self.xyz)
        elem = self.elem
        is_h = elem == "H"
        is_metal = np.array([e in METALS for e in elem])
        heavy = np.where(~is_h & ~is_metal)[0]
        self.metals = np.where(is_metal)[0]
        self.metal_elem = [str(e) for e in elem[self.metals]]
        neighbors = [[] for _ in range(n)]

        rcov = np.array([_PT.GetRcovalent(_PT.GetAtomicNumber(str(e))) for e in elem])
        pairs = np.zeros((0, 2), dtype=np.int64)
        if len(heavy) > 1:  # yalnız metal ya da tek atom içeren (sentetik) reseptörde bağ yok
            pairs = cKDTree(self.xyz[heavy]).query_pairs(r=2 * rcov[heavy].max() + BOND_TOL, output_type="ndarray")
        if len(pairs):
            i_, j_ = heavy[pairs[:, 0]], heavy[pairs[:, 1]]
            ok = np.linalg.norm(self.xyz[i_] - self.xyz[j_], axis=1) <= rcov[i_] + rcov[j_] + BOND_TOL
            for i, j in zip(i_[ok].tolist(), j_[ok].tolist()):
                neighbors[i].append(j)
                neighbors[j].append(i)

        # Polar H: metale METAL_H_CUTOFF'tan yakınsa yok sayılır; değilse en yakın N/O/S'ye bağlanır.
        hs = np.where(is_h)[0]
        ignored = []
        if len(self.metals):
            mtree = cKDTree(self.xyz[self.metals])
            near = mtree.query(self.xyz[hs], k=1)[0] < METAL_H_CUTOFF if len(hs) else np.zeros(0, bool)
            ignored = hs[near].tolist()
        self.ignored_h = np.array(ignored, dtype=np.int64)
        polar = np.array([i for i in heavy if elem[i] in XH_IDEAL], dtype=np.int64)
        ptree = cKDTree(self.xyz[polar]) if len(polar) else None
        ignored_set = set(ignored)
        r_max = max(XH_IDEAL.values()) + XH_TOL
        for h in hs:
            if h in ignored_set:
                continue
            cand = ptree.query_ball_point(self.xyz[h], r=r_max) if ptree is not None else []
            best, best_dev = None, XH_TOL
            for k in sorted(cand):
                p = int(polar[k])
                dev = abs(np.linalg.norm(self.xyz[h] - self.xyz[p]) - XH_IDEAL[elem[p]])
                if dev <= best_dev:
                    best, best_dev = p, dev
            if best is None:
                raise ValueError(f"Polar H {self.name[h]} {self.resname[h]} için bağlı N/O/S yok")
            neighbors[h].append(best)
            neighbors[best].append(int(h))
        self.neighbors = [np.array(sorted(x), dtype=np.int64) for x in neighbors]
        self.acc_nb = self.neighbors
        self.n_h = np.array([sum(is_h[j] for j in nb) for nb in neighbors], dtype=np.int64)
        n_heavy = np.array([sum((not is_h[j]) for j in nb) for nb in neighbors], dtype=np.int64)

        ptype = np.full(n, -1, dtype=np.int8)
        for i in range(n):
            e = elem[i]
            if is_metal[i]:
                ptype[i] = METAL
            elif is_h[i]:
                continue
            elif e == "O":
                if self.n_h[i] > 0:
                    ptype[i] = DONACC
                elif n_heavy[i] in (1, 2) and not self._ester_oxygen(i, n_heavy):
                    ptype[i] = ACCEPTOR
                else:
                    ptype[i] = NONPOLAR
            elif e == "N":
                if self.n_h[i] > 0:
                    # 4 komşulu (amonyum) donör; aksi halde PDBQT 'NA' tipi erişilebilir ortaklanmamış çifti gösterir.
                    if len(neighbors[i]) == 4:
                        ptype[i] = DONOR
                    else:
                        ptype[i] = DONACC if self.ad[i] == "NA" else DONOR
                elif n_heavy[i] in (1, 2):
                    ptype[i] = ACCEPTOR
                else:
                    ptype[i] = NONPOLAR
            else:
                ptype[i] = NONPOLAR
        self.ptype = ptype
        self.charge = self._charges(neighbors, n_heavy)

        dh = [(h, int(self.neighbors[h][0])) for h in hs if h not in ignored_set and elem[self.neighbors[h][0]] in ("N", "O")]
        self.donor_h = np.array(dh, dtype=np.int64).reshape(-1, 2)
        self._his_ch_donors()

    def _ester_oxygen(self, i, n_heavy):
        """C(=O)-O-C: iki ağır komşulu O'nun C komşusu ayrıca uçta (tek ağır komşulu, H'siz) bir O taşıyorsa."""
        if n_heavy[i] != 2:
            return False
        for c in self.neighbors[i]:
            if self.elem[c] != "C":
                continue
            for o in self.neighbors[c]:
                if o != i and self.elem[o] == "O" and n_heavy[o] == 1 and self.n_h[o] == 0:
                    return True
        return False

    def _charges(self, neighbors, n_heavy):
        # SOURCE_GAP: Korb 2009 yüklü grupları sayar ama reseptör yük atama kuralı vermez; amonyum, karboksilat,
        # tam protonlu Arg ve iki N'si protonlu His kuralları hazırlık protonasyonundan türetilir (DESIGN bölüm 5).
        n = len(self.xyz)
        q = np.zeros(n, dtype=np.int8)
        elem = self.elem
        # Amonyum (Lys NZ, N-uç, HETATM): 4 komşulu ve H taşıyan N.
        for i in range(n):
            if elem[i] == "N" and self.n_h[i] > 0 and len(neighbors[i]) == 4:
                q[i] = 1
        # Karboksilat (Asp, Glu, C-uç, HETATM): iki uç O taşıyan C, iki O da H'siz.
        for c in range(n):
            if elem[c] != "C":
                continue
            term_o = [o for o in neighbors[c] if elem[o] == "O" and n_heavy[o] == 1]
            if len(term_o) == 2 and all(self.n_h[o] == 0 for o in term_o):
                q[term_o] = -1
        residues = {}
        for i, key in enumerate(self.resid):
            residues.setdefault((key, self.resname[i]), {})[self.name[i]] = i
        for (_, res), atoms in residues.items():
            if res == "ARG" and all(a in atoms for a in ("NE", "NH1", "NH2")):
                ids = [atoms[a] for a in ("NE", "NH1", "NH2")]
                if sum(self.n_h[i] for i in ids) >= 5:  # tam protonlu guanidinyum
                    q[ids] = 1
            elif res == "HIS" and "ND1" in atoms and "NE2" in atoms:
                ids = [atoms["ND1"], atoms["NE2"]]
                if all(self.n_h[i] > 0 for i in ids):
                    q[ids] = 1
        return q

    def _his_ch_donors(self):
        """His CE1/CD2: komşu halka N'si akseptörse halka düzleminde, açıortay doğrultusunda 1,08 Å C-H."""
        hx, cs = [], []
        for c in range(len(self.xyz)):
            if self.resname[c] != "HIS" or self.name[c] not in ("CE1", "CD2"):
                continue
            ring = [j for j in self.neighbors[c] if self.elem[j] in ("C", "N")]
            if len(ring) != 2 or not any(self.elem[j] == "N" and self.ptype[j] == ACCEPTOR for j in ring):
                continue
            u = sum((self.xyz[c] - self.xyz[j]) / np.linalg.norm(self.xyz[c] - self.xyz[j]) for j in ring)
            hx.append(self.xyz[c] + CH_LENGTH * u / np.linalg.norm(u))
            cs.append(c)
        self.cho_h_xyz = np.array(hx, dtype=np.float64).reshape(-1, 3)
        self.cho_c = np.array(cs, dtype=np.int64)
