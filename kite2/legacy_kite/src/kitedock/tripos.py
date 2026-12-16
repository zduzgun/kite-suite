"""Tripos 5.2 torsiyon terimi (Clark, Cramer, Van Opdenbosch 1989, J Comput Chem 10:982; Plan 4 Görev 3).

Korb 2009 denklem 9, ChemPLP'nin ligand torsiyon terimi için Tripos kuvvet alanının torsiyon parametrelerini kullanır.
Biçim (Tablo V dipnotu, s. 992): E = k * (1 + (s/|s|) * cos(|s| * B)); B, i-j-k-l torsiyon açısı; her bağlı dörtlü
katkı verir. Dipnot b k birimini "kcal/mol-degree^2" basar; formül E'yi k ile aynı birimde verdiği için k kcal/mol
kullanılır (plan bağlamı kararı; MMFF tablosu gibi w_tors ile çarpılır).

Parametreler `data/tripos52_torsions.json` içindedir: Tablo V'in 76 satırı (s. 991'de 64, s. 992'de 12), PDF sayfa
görüntüsünden elle; her satırda sayfa ve sayfa içi satır numarası.

Arama kuralı (dipnot): dış atomlar için tam eşleşme yoksa joker (*) satırı; iç iki atom için satır yoksa k = 0,2 ve
s = 3 (kaynakta yazılı, SOURCE_GAP değil). Dörtlü iki yönde aranır (i-j-k-l ve l-k-j-i).
# SOURCE_GAP: Birden çok satır eşleşirse öncelik kaynakta yazılı değil; bizim kuralımız: (1) aday satırlar, yöndeki
#   iç çifti (j, k) ve bağ türü aynı olan satırlardır; (2) bir satır, her dış konumu "*" ya da tipe eşitse eşleşir;
#   (3) belirtilmiş (joker olmayan) dış atom sayısı en büyük satır kazanır (2: "exact"; 1 ya da 0: "wild");
#   (4) eşitlikte önce i-j-k-l yönü, sonra tablodaki sıra. Tablo V'te (4)'e düşen ve farklı k, s veren iki satır
#   yoktur (her yönde en çok bir tek-joker satır eşleşebilir). İç çift var ama bağ türü farklıysa "iç iki atomla
#   eşleşen satır yok" sayılır: default.

Sybyl atom tipleri Tablo I'deki adlardır (s. 984). Tablo I yalnız ad, geometri ve H-bağı/ortaklanmamış çift sütunlarını
verir; RDKit molekülünden tip atama kuralı kaynakta yoktur. Kurallar aşağıda ve her biri SOURCE_GAP ile işaretli.
+1 yüklü azot ve nitro O kuralları Sybyl mol2 yazım kuralına dayanır (Görev 3 düzeltme turu 1, denetleyici
kararı). Tanınmayan her durum KiteError("E_SYBYL_TYPE") verir; varsayılan tip yoktur. Tablo I "S.o" ve "S.o2" basar; adlar
plan arayüzündeki gibi "S.O" ve "S.O2" yazılır (Sybyl mol2 yazımı).
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem

from .errors import KiteError

TABLE_PATH = Path(__file__).resolve().parent / "data" / "tripos52_torsions.json"
SYBYL_TYPES = ("C.1", "C.2", "C.3", "C.ar", "N.1", "N.2", "N.3", "N.4", "N.am", "N.ar", "N.pl3", "O.2", "O.3",
               "S.2", "S.3", "S.O", "S.O2", "P.3", "H", "F", "Cl", "Br", "I")
BOND_TYPES = ("1", "2", "3", "ar", "am")
DEFAULT_K, DEFAULT_S = 0.2, 3     # Tablo V dipnotu: iç iki atomla eşleşen satır yoksa
_HALOGENS = {9: "F", 17: "Cl", 35: "Br", 53: "I"}
_BT = Chem.BondType


# ---------------- Sybyl tipleme ----------------
def _fail(atom, why):
    raise KiteError("E_SYBYL_TYPE", f"atom {atom.GetIdx()} ({atom.GetSymbol()}): {why}")


def _is_carbonyl_c(atom):
    """C=O karbonu: O'ya çift bağı olan karbon."""
    return atom.GetAtomicNum() == 6 and any(
        b.GetBondType() == _BT.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in atom.GetBonds())


def _is_amide_n(atom):
    # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Amid N: yüksüz, aromatik olmayan, üç tekli bağlı
    #   ve karbonil C'ye bağlı N (amid, üre, karbamat, imid). Sülfonamid N bu kurala girmez (N.pl3 ya da N.3 olur).
    return (atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 0 and not atom.GetIsAromatic()
            and atom.GetDegree() == 3 and all(b.GetBondType() == _BT.SINGLE for b in atom.GetBonds())
            and any(_is_carbonyl_c(nb) for nb in atom.GetNeighbors()))


def _is_nitro_n(atom):
    """Nitro N: +1 yüklü, aromatik olmayan, üç komşulu; bir yüksüz O'ya çift, bir -1 yüklü O'ya tekli bağlı (iki O
    da tek komşulu)."""
    if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 1 or atom.GetIsAromatic() or atom.GetDegree() != 3:
        return False
    dbl = sgl = 0
    for b in atom.GetBonds():
        o = b.GetOtherAtom(atom)
        if o.GetAtomicNum() != 8 or o.GetDegree() != 1:
            continue
        if b.GetBondType() == _BT.DOUBLE and o.GetFormalCharge() == 0:
            dbl += 1
        elif b.GetBondType() == _BT.SINGLE and o.GetFormalCharge() == -1:
            sgl += 1
    return dbl == 1 and sgl == 1


def _atom_type(atom):
    z, q, deg = atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetDegree()
    if atom.GetNumRadicalElectrons():
        _fail(atom, "radikal")
    if atom.GetTotalNumHs(includeNeighbors=False):
        _fail(atom, "örtük hidrojen; tüm H atomları açık olmalı")
    orders = [b.GetBondType() for b in atom.GetBonds()]
    n_double, n_triple = orders.count(_BT.DOUBLE), orders.count(_BT.TRIPLE)
    hyb, arom = atom.GetHybridization(), atom.GetIsAromatic()
    H = Chem.HybridizationType
    if z == 1:
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Yüksüz, tek bağlı H: "H".
        if q == 0 and deg == 1:
            return "H"
        _fail(atom, f"yük {q}, derece {deg}")
    if z in _HALOGENS:
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Yüksüz, tek bağlı halojen: element adı.
        if q == 0 and deg == 1:
            return _HALOGENS[z]
        _fail(atom, f"halojen yük {q}, derece {deg}")
    if z == 6:
        if q != 0:
            _fail(atom, f"yüklü karbon ({q})")
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Aromatik C: C.ar; değilse RDKit
        #   hibritleşmesi SP: C.1, SP2: C.2, SP3: C.3.
        if arom:
            return "C.ar"
        t = {H.SP: "C.1", H.SP2: "C.2", H.SP3: "C.3"}.get(hyb)
        if t is None:
            _fail(atom, f"karbon hibritleşmesi {hyb}")
        return t
    if z == 7:
        if q == 1:
            # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. +1 yüklü, aromatik olmayan, dört tekli
            #   bağlı N: N.4 (Tablo I "cationic", TH).
            if not arom and deg == 4 and all(o == _BT.SINGLE for o in orders):
                return "N.4"
            # SOURCE_GAP: Tablo I yalnız tip adını verir; Sybyl mol2 kuralına göre bizim. Aromatik +1 yüklü N
            #   (piridinyum, tiyazolyum, imidazolyum), iki ya da üç komşulu: N.ar.
            if arom:
                if deg in (2, 3):
                    return "N.ar"
                _fail(atom, f"+1 yüklü aromatik azot derecesi {deg}")
            # SOURCE_GAP: Tablo I yalnız tip adını verir; Sybyl mol2 kuralına göre bizim. Nitro N (O'ya bir çift,
            #   -1 yüklü O'ya bir tekli bağ): N.pl3; O atomları O.2 (oksijen dalı).
            if _is_nitro_n(atom):
                return "N.pl3"
            # SOURCE_GAP: Tablo I yalnız tip adını verir; Sybyl mol2 kuralına göre bizim. Aromatik olmayan, üç
            #   komşulu ve tek çift bağlı +1 yüklü N (iminyum, amidinyum, guanidinyum): N.pl3.
            if deg == 3 and n_double == 1 and n_triple == 0:
                return "N.pl3"
            _fail(atom, "tanınmayan +1 yüklü azot")
        if q != 0:
            _fail(atom, f"yüklü azot ({q})")
        if arom:
            # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Aromatik N iki bağlıysa (piridin tipi)
            #   N.ar; üç bağlıysa (pirol tipi, N-H ya da N-sübstitüe) N.pl3. Dayanak Tablo I sütunları: N.ar H-bağı
            #   alıcısı ve bir ortaklanmamış çiftli, N.pl3 verici, alıcı değil ve çiftsiz.
            if deg == 2:
                return "N.ar"
            if deg == 3:
                return "N.pl3"
            _fail(atom, f"aromatik azot derecesi {deg}")
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Aromatik olmayan yüksüz N: üçlü bağlı ve tek
        #   komşulu N.1; bir çift bağlı ve iki komşulu N.2; üç tekli bağlı ve karbonil C'ye bağlı N.am; diğer üç
        #   tekli bağlı N, RDKit hibritleşmesi SP2 ise (konjuge: anilin, enamin, tiyoamid) N.pl3, SP3 ise N.3.
        if n_triple:
            if n_triple == 1 and deg == 1:
                return "N.1"
            _fail(atom, "üçlü bağlı azotun derecesi 1 değil")
        if n_double:
            if n_double == 1 and deg == 2:
                return "N.2"
            _fail(atom, "çift bağlı azot iki komşulu değil")
        if deg != 3:
            _fail(atom, f"tekli bağlı yüksüz azot derecesi {deg}")
        if _is_amide_n(atom):
            return "N.am"
        t = {H.SP2: "N.pl3", H.SP3: "N.3"}.get(hyb)
        if t is None:
            _fail(atom, f"azot hibritleşmesi {hyb}")
        return t
    if z == 8:
        # SOURCE_GAP: Tablo I yalnız tip adını verir; Sybyl mol2 kuralına göre bizim. Nitro grubunun -1 yüklü tek bağlı
        #   O'su: O.2 (nitro N'nin iki O'su da O.2).
        if q == -1 and deg == 1 and orders == [_BT.SINGLE] and _is_nitro_n(atom.GetNeighbors()[0]):
            return "O.2"
        if q != 0:
            _fail(atom, f"yüklü oksijen ({q})")
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Tek komşuya çift bağlı O: O.2; iki tekli
        #   bağlı O (eter, hidroksil, ester O) ve iki bağlı aromatik O (furan; Tablo I'de O.ar yok): O.3.
        if n_double == 1 and deg == 1:
            return "O.2"
        if deg == 2 and (arom or all(o == _BT.SINGLE for o in orders)):
            return "O.3"
        _fail(atom, f"oksijen derecesi {deg}, çift bağ {n_double}")
    if z == 16:
        if q != 0:
            _fail(atom, f"yüklü kükürt ({q})")
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Aromatik iki bağlı S (tiyofen; Tablo I'de
        #   S.ar yok) ve iki tekli bağlı S (tiyoeter, tiyol): S.3; tek komşuya, O dışı atoma çift bağlı S (tiyon): S.2;
        #   O'ya bir çift bağlı ve üç komşulu S: S.O (sülfoksit); O'ya iki çift bağlı ve dört komşulu S: S.O2
        #   (sülfon, sülfonamid, sülfonat).
        if arom:
            if deg == 2:
                return "S.3"
            _fail(atom, f"aromatik kükürt derecesi {deg}")
        if n_triple:
            _fail(atom, "üçlü bağlı kükürt")
        d_o = sum(1 for b in atom.GetBonds()
                  if b.GetBondType() == _BT.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8)
        if n_double == 0 and deg == 2:
            return "S.3"
        if n_double == 1 and d_o == 0 and deg == 1:
            return "S.2"
        if n_double == d_o == 1 and deg == 3:
            return "S.O"
        if n_double == d_o == 2 and deg == 4:
            return "S.O2"
        _fail(atom, f"kükürt derecesi {deg}, çift bağ {n_double} (O'ya {d_o})")
    if z == 15:
        # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Yüksüz, aromatik olmayan P: dört komşulu ve
        #   bir çift bağlı (fosfat, fosfonat) ya da üç tekli bağlı (fosfin): P.3 (Tablo I'deki tek fosfor tipi).
        if q == 0 and not arom and n_triple == 0 and ((deg == 4 and n_double == 1) or (deg == 3 and n_double == 0)):
            return "P.3"
        _fail(atom, f"fosfor yük {q}, derece {deg}, çift bağ {n_double}")
    _fail(atom, "element Tablo I tip listesinde (plan arayüzü) yok")


def sybyl_types(mol):
    """Her atom için Tablo I Sybyl tip adı (atom sırasıyla). Molekül değiştirilmez; RDKit aromatiklik ve
    hibritleşmesi (sanitize sonrası) kullanılır. Tanınmayan durum KiteError("E_SYBYL_TYPE")."""
    return [_atom_type(a) for a in mol.GetAtoms()]


def bond_type(mol, j, k):
    """Tablo V bağ türü: aromatik bağ "ar"; amid N ile karbonil C arasındaki tekli bağ "am"; diğerleri bağ derecesi
    "1", "2", "3". Bağ yoksa ValueError; başka bağ türü KiteError("E_SYBYL_TYPE")."""
    b = mol.GetBondBetweenAtoms(int(j), int(k))
    if b is None:
        raise ValueError(f"({j}, {k}) arasında bağ yok")
    bt = b.GetBondType()
    # SOURCE_GAP: Tablo I yalnız tip adını verir; atama kuralı bizim. Bağ türü kuralı: RDKit aromatik bağı "ar";
    #   C(=O)-N amid bağı (N, _is_amide_n ile N.am olan azot) "am"; diğerleri bağ derecesi.
    if b.GetIsAromatic() or bt == _BT.AROMATIC:
        return "ar"
    if bt == _BT.SINGLE:
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if (_is_amide_n(a1) and _is_carbonyl_c(a2)) or (_is_amide_n(a2) and _is_carbonyl_c(a1)):
            return "am"
        return "1"
    if bt == _BT.DOUBLE:
        return "2"
    if bt == _BT.TRIPLE:
        return "3"
    raise KiteError("E_SYBYL_TYPE", f"bağ ({j}, {k}) türü {bt} Tablo V bağ türlerinde yok")


# ---------------- Tablo V ----------------
@lru_cache(maxsize=1)
def load_table():
    """JSON satırları (doğrulanmış) ve (j, k, bağ türü) anahtarlı aday dizinleri."""
    doc = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    rows = doc["rows"]
    seen, index = set(), {}
    for n, r in enumerate(rows):
        for key in ("i", "l"):
            if r[key] != "*" and r[key] not in SYBYL_TYPES:
                raise ValueError(f"Tablo V satırı {r['page']}/{r['row']}: bilinmeyen tip {r[key]!r}")
        if r["j"] not in SYBYL_TYPES or r["k"] not in SYBYL_TYPES or r["bond_type"] not in BOND_TYPES:
            raise ValueError(f"Tablo V satırı {r['page']}/{r['row']}: iç çift ya da bağ türü geçersiz")
        if not isinstance(r["s"], int) or r["s"] == 0 or float(r["k_printed"]) != r["k_kcal"]:
            raise ValueError(f"Tablo V satırı {r['page']}/{r['row']}: s ya da k geçersiz")
        key = (r["i"], r["j"], r["k"], r["l"], r["bond_type"])
        if key in seen:
            raise ValueError(f"Tablo V satırı {r['page']}/{r['row']}: yinelenen anahtar {key}")
        seen.add(key)
        index.setdefault((r["j"], r["k"], r["bond_type"]), []).append(n)
    return rows, index


def torsion_params(ti, tj, tk, tl, btype):
    """(k kcal/mol, s, eşleşme türü "exact" | "wild" | "default"). Öncelik kuralı modül belgesinde."""
    for t in (ti, tj, tk, tl):
        if t not in SYBYL_TYPES:
            raise ValueError(f"bilinmeyen Sybyl tipi {t!r}")
    if btype not in BOND_TYPES:
        raise ValueError(f"bilinmeyen bağ türü {btype!r}")
    rows, index = load_table()
    best = None                                          # (-belirtilmiş dış atom sayısı, yön, tablo sırası)
    for direction, (a, b, c, d) in enumerate(((ti, tj, tk, tl), (tl, tk, tj, ti))):
        for n in index.get((b, c, btype), ()):
            r = rows[n]
            if r["i"] in ("*", a) and r["l"] in ("*", d):
                rank = (-((r["i"] != "*") + (r["l"] != "*")), direction, n)
                if best is None or rank < best:
                    best = rank
    if best is None:
        return DEFAULT_K, DEFAULT_S, "default"
    r = rows[best[2]]
    return float(r["k_kcal"]), int(r["s"]), ("exact" if best[0] == -2 else "wild")


def torsion_energy(k, s, theta):
    """E = k * (1 + (s/|s|) * cos(|s| * theta)), theta radyan (dizi olabilir)."""
    return k * (1.0 + np.sign(s) * np.cos(abs(s) * np.asarray(theta, dtype=np.float64)))
