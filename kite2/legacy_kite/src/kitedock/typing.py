"""ChemPLP atom tipleme: ligand tarafı (Korb 2009 Tablo 1).

Tip kodları: DONOR, ACCEPTOR, DONACC (donör-akseptör), NONPOLAR, METAL (yalnız protein). H atomları -1.
Ek tipler dizilerle temsil edilir: donör H (`donor_h`), CH-donör H (`cho_h`), yük (`charge`; yüklü H
komşusunun pozitif yükünden, yüklü akseptör kendi negatif yükünden okunur).

Yük paylaştırma (kullanıcı kararı 04.10.2026, bütün dal incelemesi): RDKit formal yükü rezonans grubunda tek
atoma koyar. Reseptör kuralıyla tutarlı olmak için yük eşdeğer uç atomlara yayılır: C, P veya S'nin uç O'larından
biri negatifse tüm uç O'lar (karboksilat, fosfat, sülfonat); H taşıyan N+ bir C'ye çift veya aromatik bağlıysa o
C'nin H taşıyan diğer N'leri (amidinyum, guanidinyum, imidazolyum). Formal yüklü ligand `formal_charged` ile
işaretlenir; koşu araçları bunu kaydeder.
"""
import numpy as np
from rdkit import Chem

DONOR, ACCEPTOR, DONACC, NONPOLAR, METAL = 0, 1, 2, 3, 4
_SINGLE = Chem.BondType.SINGLE
_NITRO = Chem.MolFromSmarts("[N+](=O)[O-]")
_CONJ = (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC)


def _delocalize(mol, charge):
    """Formal yükü rezonansla eşdeğer uç atomlara paylaştırır (yerinde).
    # SOURCE_GAP: Korb 2009 yüklü grup tanımı vermez; kural reseptör tarafıyla tutarlılık için konmuştur."""
    for x in mol.GetAtoms():  # anyonik oksoasit uçları
        if x.GetAtomicNum() not in (6, 15, 16):
            continue
        term = [nb.GetIdx() for nb in x.GetNeighbors() if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1]
        if len(term) >= 2 and any(charge[o] < 0 for o in term):
            charge[term] = -1
    has_h = lambda a: any(nb.GetAtomicNum() == 1 for nb in a.GetNeighbors())
    cations = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and charge[a.GetIdx()] > 0 and has_h(a)]
    for npl in cations:  # amidinyum, guanidinyum, imidazolyum
        for b in npl.GetBonds():
            c = b.GetOtherAtom(npl)
            if c.GetAtomicNum() != 6 or b.GetBondType() not in _CONJ:
                continue
            for nb in c.GetNeighbors():
                if nb.GetAtomicNum() == 7 and nb.GetIdx() != npl.GetIdx() and charge[nb.GetIdx()] == 0 and has_h(nb):
                    charge[nb.GetIdx()] = 1


def _amine_lone_pair_accessible(atom):
    """H taşıyan N için erişilebilir ortaklanmamış çift: nötr, aromatik değil, yalnız tekli bağ ve hiçbir
    ağır komşusu aromatik değil ya da çoklu bağ taşımıyor (amid, anilin, sülfonamid, amidin, pirol tipi
    NH hariç). Kullanıcı kararı 03.10.2026: bu durumda DONACC."""
    if atom.GetIsAromatic() or atom.GetFormalCharge() > 0:
        return False
    if any(b.GetBondType() != _SINGLE for b in atom.GetBonds()):
        return False
    for nb in atom.GetNeighbors():
        if nb.GetAtomicNum() == 1:
            continue
        if nb.GetIsAromatic() or any(b.GetBondType() != _SINGLE for b in nb.GetBonds()):
            return False
    return True


def _is_ester_oxygen(atom):
    """C(=O)-O-C tipi ester -O- (iki ağır komşu, komşulardan biri çift bağlı O taşıyan C)."""
    heavy = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
    if len(heavy) != 2:
        return False
    for nb in heavy:
        if nb.GetAtomicNum() != 6:
            continue
        for b in nb.GetBonds():
            other = b.GetOtherAtom(nb)
            if other.GetIdx() != atom.GetIdx() and other.GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE:
                return True
    return False


def ligand_types(mol):
    """mol: tüm H'leri açık atom olan RDKit molekülü (query.sdf sırası)."""
    n = mol.GetNumAtoms()
    ptype = np.full(n, -1, dtype=np.int8)
    charge = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int8)
    formal_charged = bool(np.any(charge != 0))
    for match in mol.GetSubstructMatches(_NITRO):
        # Korb 2009: nitro gibi özel durumlarda yük ataması geçersiz, akseptörler nötr.
        charge[list(match)] = 0
    _delocalize(mol, charge)
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z == 1:
            continue
        n_h = sum(nb.GetAtomicNum() == 1 for nb in a.GetNeighbors())
        n_heavy = a.GetDegree() - n_h
        i = a.GetIdx()
        if z == 8:
            if n_h > 0:
                ptype[i] = DONACC
            elif n_heavy in (1, 2) and not _is_ester_oxygen(a):
                ptype[i] = ACCEPTOR
            else:
                ptype[i] = NONPOLAR
        elif z == 7:
            if n_h > 0:
                ptype[i] = DONACC if _amine_lone_pair_accessible(a) else DONOR
            elif n_heavy in (1, 2):
                ptype[i] = ACCEPTOR
            else:
                ptype[i] = NONPOLAR
        else:
            ptype[i] = NONPOLAR
    donor_h, cho_h = [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1 or a.GetDegree() != 1:
            continue
        parent = a.GetNeighbors()[0]
        if parent.GetAtomicNum() in (7, 8):
            donor_h.append((a.GetIdx(), parent.GetIdx()))
        elif parent.GetAtomicNum() == 6 and any(
                nb.GetAtomicNum() == 7 and nb.GetIsAromatic() and nb.IsInRing() and ptype[nb.GetIdx()] == ACCEPTOR
                for nb in parent.GetNeighbors()):
            cho_h.append((a.GetIdx(), parent.GetIdx()))
    acc_nb = [np.array([nb.GetIdx() for nb in a.GetNeighbors()], dtype=np.int64) for a in mol.GetAtoms()]
    return dict(ptype=ptype, charge=charge, formal_charged=formal_charged,
                donor_h=np.array(donor_h, dtype=np.int64).reshape(-1, 2),
                cho_h=np.array(cho_h, dtype=np.int64).reshape(-1, 2),
                acc_nb=acc_nb)
