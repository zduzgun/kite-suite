"""Ligand torsiyon potansiyeli için 1° çözünürlüklü arama tablosu.

# SOURCE_GAP: Korb arama tablosu kullanıldığını söyler, çözünürlüğü vermez; 1° bölme ve doğrusal enterpolasyon bizim.

# SOURCE_GAP: Korb 2009 denklem 9 Tripos kuvvet alanı torsiyon parametrelerini (Clark ve ark. 1989) kullanır;
# motor A'da kaynak klasörde yoktu. Motor A kaynağı (source="mmff") RDKit MMFF94 torsiyon terimleridir:
# E = 0,5 [V1 (1 + cos φ) + V2 (1 - cos 2φ) + V3 (1 + cos 3φ)], bağ etrafındaki tüm i-j-k-l dihedralleri üzerinden.
source="tripos" (Plan 4 Görev 3): Clark 1989 Tablo V, `tripos` modülü; aynı dörtlüler, E = k (1 + (s/|s|) cos(|s| φ)).
Korb denklem 9 gereği terminal H-bağı donör grupları (Ligand.tors_heavy False) hariçtir: satırları sıfırdır.
source="etkdg" (Plan 4 Görev 3b): RDKit'in ETKDGv3 deneysel torsiyon tercihleri (Riniker ve Landrum 2015, Wang ve
ark. 2020), `rdDistGeom.GetExperimentalTorsions(mol, ETKDGv3())`; E = Σ_{k=1..6} V_k (1 + s_k cos(kφ)).
`source` Görev 2'de eklendi; "mmff", "tripos" (Görev 3) ve "etkdg" (Görev 3b) uygulanmıştır.
Tablo indeksi d, xyz0'a göre d derecelik torsiyon farkıdır; değer ham kaynak enerjisidir (kcal/mol, kaydırma yok).
RDKit, MMFF'in terim içermediği dörtlüler için None döndürür; bu katkı sıfırdır (RDKit MMFF kuvvet alanı da
bu dörtlüler için terim kurmaz). MMFF tipleme molekülün aromatiklik bayraklarını değiştirdiği için kopya üzerinde
çalışılır; ligand tiplemesi etkilenmez.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom

from . import tripos
from .errors import KiteError
from .ligand import _dihedral, _wrap

SOURCES = ("mmff", "tripos", "etkdg")   # scoreconfig.TORSION_SOURCES ile aynı olmalı (testle sınanır)


def check_source(source):
    """Torsiyon kaynağı denetimi (Görev 2): mmff, tripos (Görev 3) ve etkdg (Görev 3b) uygulanmıştır;
    bilinmeyen değer ValueError."""
    if source not in SOURCES:
        raise ValueError(f"torsiyon kaynağı {source!r}: beklenen {SOURCES}")


def reference_quads(lig):
    """Her dönebilen bağ için (i, j, k, l): j'nin k dışındaki, k'nin j dışındaki ilk komşusu (ağır öncelikli).
    Bu dihedral, bağın torsiyon parametresiyle birebir değişir (komşular dönen kümenin iki yanındadır)."""
    quads = []
    for j, k in lig.rot_bonds:
        def first(a, skip):
            nbs = sorted((nb.GetAtomicNum() == 1, nb.GetIdx()) for nb in lig.mol.GetAtomWithIdx(a).GetNeighbors()
                         if nb.GetIdx() != skip)
            if not nbs:
                raise ValueError(f"Dönebilen bağ ({j},{k}) ucunun başka komşusu yok")
            return nbs[0][1]
        quads.append((first(j, k), j, k, first(k, j)))
    return np.array(quads, dtype=np.int64).reshape(-1, 4)


def build_table(lig, source="mmff", match_counts=None):
    """match_counts (tripos ve etkdg): verilirse eşleşme sayıları bu sözlüğe eklenir (betimleyici istatistik; docking
    ile aynı yol). tripos: Tablo V eşleşme türleri ("exact", "wild", "default"). etkdg: tors_heavy olan dönebilen
    bağlardan RDKit deseni eşleşenler ("matched") ve eşleşmeyenler ("unmatched"; satır sıfır)."""
    check_source(source)
    if match_counts is not None and source not in ("tripos", "etkdg"):
        raise ValueError("match_counts yalnız source='tripos' ve 'etkdg' için")
    # Görev 3 düzeltme turu 1: tripos tiplemesi koşulsuzdur; tanınmayan atom, ligand esnek olsun olmasın
    # E_SYBYL_TYPE verir (hata davranışı dönebilen bağ sayısına bağlı değildir).
    types = tripos.sybyl_types(lig.mol) if source == "tripos" else None
    n_t = len(lig.rot_bonds)
    table = np.zeros((n_t, 360), dtype=np.float64)
    if n_t == 0 or not np.any(lig.tors_heavy):
        return table
    if source == "tripos":
        return _tripos_table(lig, table, types, match_counts)
    if source == "etkdg":
        return _etkdg_table(lig, table, match_counts)
    mol = Chem.Mol(lig.mol)  # MMFF kurulumu bayrakları yerinde değiştirir; ligand molekülü korunur
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise KiteError("E_TORS_PARAMS", "MMFF94 parametreleri eksik; torsiyon tablosu kurulamaz")
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    delta = np.radians(np.arange(360, dtype=np.float64))
    x0 = lig.xyz0
    for t, (j, k) in enumerate(lig.rot_bonds):
        if not lig.tors_heavy[t]:
            continue
        e = np.zeros(360)
        for nb_i in mol.GetAtomWithIdx(j).GetNeighbors():
            i = nb_i.GetIdx()
            if i == k:
                continue
            for nb_l in mol.GetAtomWithIdx(k).GetNeighbors():
                l = nb_l.GetIdx()
                if l == j:
                    continue
                prm = props.GetMMFFTorsionParams(mol, i, j, k, l)
                if prm is None:
                    continue  # MMFF bu dörtlü için terim tanımlamaz: katkı 0
                _, v1, v2, v3 = prm  # RDKit: (torsionType, V1, V2, V3)
                phi = _dihedral(x0[i], x0[j], x0[k], x0[l]) + delta
                e += 0.5 * (v1 * (1 + np.cos(phi)) + v2 * (1 - np.cos(2 * phi)) + v3 * (1 + np.cos(3 * phi)))
        table[t] = e
    return table


def _tripos_table(lig, table, types, match_counts):
    """Tripos 5.2 (Clark 1989 Tablo V): MMFF dalıyla aynı dörtlüler ve aynı başvuru (xyz0 + d). Tipleme hatası
    (build_table içinde) KiteError("E_SYBYL_TYPE") olarak yükselir (docking bunu vaka hatası olarak yazar)."""
    mol, x0 = lig.mol, lig.xyz0                          # tipleme molekülü değiştirmez
    delta = np.radians(np.arange(360, dtype=np.float64))
    for t, (j, k) in enumerate(lig.rot_bonds):
        if not lig.tors_heavy[t]:
            continue
        btype = tripos.bond_type(mol, j, k)
        e = np.zeros(360)
        for nb_i in mol.GetAtomWithIdx(j).GetNeighbors():
            i = nb_i.GetIdx()
            if i == k:
                continue
            for nb_l in mol.GetAtomWithIdx(k).GetNeighbors():
                l = nb_l.GetIdx()
                if l == j:
                    continue
                kf, s, kind = tripos.torsion_params(types[i], types[j], types[k], types[l], btype)
                if match_counts is not None:
                    match_counts[kind] = match_counts.get(kind, 0) + 1
                e += tripos.torsion_energy(kf, s, _dihedral(x0[i], x0[j], x0[k], x0[l]) + delta)
        table[t] = e
    return table


def etkdg_terms(mol):
    """RDKit ETKDGv3 deneysel torsiyon terimleri (Riniker ve Landrum 2015; Wang ve ark. 2020), molekül üzerinde.
    Dönüş: [dict(bond=bağ indeksi, atoms=(a1, a2, a3, a4), v=(V1..V6), signs=(s1..s6), smarts=desen)].
    Kullanılan küme: `rdDistGeom.ETKDGv3()` varsayılanı (RDKit 2025.09.4: ETversion 2 desen dosyası, deneysel torsiyon
    tercihleri açık, makrosikl torsiyonları açık, küçük halka torsiyonları kapalı); `srETKDGv3` (küçük halka) değil.
    SOURCE_GAP: iki makale de desen listesini ve V değerlerini yazmaz, "RDKit uygulamasında" der (Riniker 2015 s. 6;
    Wang 2020 s. 2045 ve 2050); parametreler bu yüzden RDKit'in kendi API'sinden okunur, kaynak makaleden doğrulanamaz.
    RDKit bağ başına en çok bir girdi döndürür (ilk eşleşen desen)."""
    raw = rdDistGeom.GetExperimentalTorsions(Chem.Mol(mol), rdDistGeom.ETKDGv3())   # kopya: ring bilgisi vb. korunur
    terms = []
    for r in raw:
        v, s = tuple(float(x) for x in r["V"]), tuple(int(x) for x in r["signs"])
        atoms = tuple(int(a) for a in r["atomIndices"])
        if len(v) != 6 or len(s) != 6 or len(atoms) != 4 or any(x not in (-1, 1) for x in s):
            raise KiteError("E_TORS_PARAMS", f"ETKDG terimi beklenen biçimde değil: {r['smarts']}")
        terms.append(dict(bond=int(r["bondIndex"]), atoms=atoms, v=v, signs=s, smarts=str(r["smarts"])))
    return terms


def etkdg_energy(v, signs, phi):
    """Riniker ve Landrum 2015 denklem 2 (s. 5): V(φ) = Σ_{i=1..6} K_i (1 + cos(d_i) cos(iφ)), d_i 0 ya da π;
    RDKit'te signs = cos(d_i) = ±1 ve v = K_i. phi radyan (dizi olabilir).
    SOURCE_GAP: makaleler K'nin birimini yazmaz (Riniker 2015 s. 5 yalnız "force constant" der; Wang 2020 s. 2045 de);
    değerler RDKit'in uzaklık geometrisi küçültmesinde göreli ağırlıktır. Tripos ve MMFF ile ölçek ilişkisini
    yalnız w_tors belirler."""
    phi = np.asarray(phi, dtype=np.float64)
    e = np.zeros_like(phi)
    for m in range(1, 7):
        e = e + float(v[m - 1]) * (1.0 + float(signs[m - 1]) * np.cos(m * phi))
    return e


def _etkdg_table(lig, table, match_counts):
    """ETKDGv3 deneysel torsiyon tercihi: MMFF ve tripos dalıyla aynı başvuru (xyz0 + d) ve aynı satır kuralları.
    Her dönebilen bağ için RDKit'in o bağa eşlediği girdi(ler)in dörtlüsü (RDKit atom sırası; dihedral dörtlünün
    tersinde değişmez) üzerinden toplanır; eşleşme yoksa satır sıfırdır (kaynakta terim yok, SOURCE_GAP değil).
    Not: RDKit ETKDG'de ligand-iç torsiyon bağ başına tek dörtlüdür (MMFF ve Tripos gibi bağ etrafındaki tüm i-j-k-l
    dörtlüleri toplanmaz)."""
    mol, x0 = lig.mol, lig.xyz0
    by_bond = {}
    for tm in etkdg_terms(mol):
        by_bond.setdefault(tm["bond"], []).append(tm)
    delta = np.radians(np.arange(360, dtype=np.float64))
    for t, (j, k) in enumerate(lig.rot_bonds):
        if not lig.tors_heavy[t]:
            continue
        terms = by_bond.get(mol.GetBondBetweenAtoms(j, k).GetIdx(), [])
        if match_counts is not None:
            key = "matched" if terms else "unmatched"
            match_counts[key] = match_counts.get(key, 0) + 1
        e = np.zeros(360)
        for tm in terms:
            a, b, c, d = tm["atoms"]
            e += etkdg_energy(tm["v"], tm["signs"], _dihedral(x0[a], x0[b], x0[c], x0[d]) + delta)
        table[t] = e
    return table


def lookup(row, delta):
    """Tablo satırında radyan cinsinden fark açısı için 1° bölmeler arası doğrusal enterpolasyon (döngüsel)."""
    deg = np.degrees(float(_wrap(delta))) % 360.0
    lo = int(np.floor(deg)) % 360
    frac = deg - np.floor(deg)
    return float(row[lo] * (1.0 - frac) + row[(lo + 1) % 360] * frac)
