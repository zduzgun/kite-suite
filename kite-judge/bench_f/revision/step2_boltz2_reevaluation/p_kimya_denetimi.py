"""EVAL-01 5.1-5.2: fosfor sözde stereo düzeltmesinin kimyasal denetimi ve kontrol vakaları.
(1) P_pseudo_only sınıfındaki 691 görevin kristal ligandlarında her dört bağlı P için terminal (tek komşulu) O/S sayısı;
    >= 2 terminal O ise P'nin dört komşusundan ikisi rezonans eşdeğeridir, stereo etiketi sözde kabul edilir;
    < 2 ise P gerçek stereo merkezi olabilir ("belirsiz").
(2) Kontrol vakaları (KITE değerlendirici kodu: f3_mapping.mapping_targets_noh ve f3_record24.mapped_rmsd_p):
    a atom sırası karıştırılmış kristal ligand -> RMSD 0 (P düzeltmesiyle)
    b ayna görüntüsü (karbon stereo merkezli ligand) -> P düzeltmesiyle de eşleme hatası
    c bağ grafı değiştirilmiş ligand -> eşleme hatası
    d gerçek P stereo merkezi (yapay metil fosfonotiyoat diester) ayna görüntüsü -> P düzeltmesi hatayı bağışlar (sınırlılık)
    e 8I6I: dondurulmuş eşleme hatası, P düzeltmesiyle değer
Kullanım: python p_kimya_denetimi.py <DOCKING_ALGORITHM_PROJECT kökü> <çıktı klasörü>"""
import csv
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
sys.path[:0] = [str(K / "src"), str(K / "tools")]
from rdkit import RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")
from bench_f import f3_record24 as R  # noqa: E402
from bench_f.f3_mapping import mapping_targets_noh, strip_hydrogens  # noqa: E402
from kitedock import evalkit  # noqa: E402


def load(p):
    with open(p, "rb") as f:
        return next(Chem.ForwardSDMolSupplier(f, removeHs=False))


def p_profile(mol):
    out = []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 15 and a.GetDegree() == 4:
            term = [n for n in a.GetNeighbors() if n.GetDegree() == 1 and n.GetAtomicNum() in (8, 16)]
            out.append(dict(idx=a.GetIdx(), terminal_O=sum(n.GetAtomicNum() == 8 for n in term),
                            terminal_S=sum(n.GetAtomicNum() == 16 for n in term)))
    return out


# ---- (1) 691 görevin P profili
rows = [r for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t")
        if r["kol"] == "boltz2" and r["birincil_1478"] == "1" and r["kesif_emapping_sinifi"] == "P_pseudo_only"]
assert len(rows) == 691
prof, cls = {}, Counter()
for pdb in sorted({r["pdb_id"] for r in rows}):
    m = strip_hydrogens(load(BF / "00_HAM_GIRDILER" / pdb / "kristal_ligand.sdf"))
    pp = p_profile(m)
    kind = "sozde" if pp and all(x["terminal_O"] >= 2 for x in pp) else "belirsiz"
    prof[pdb] = dict(p_atoms=pp, kind=kind, smiles=Chem.MolToSmiles(m))
task_kind = Counter(prof[r["pdb_id"]]["kind"] for r in rows)

# ---- (2) kontrol vakaları
def rmsd_p(mol, ref_path):
    try:
        return R.mapped_rmsd_p(mol, ref_path)
    except Exception as e:
        return f"FAIL {type(e).__name__}: {e}"[:120]


def rmsd_frozen(mol, ref_path):
    from bench_f.f3_rows import mapped_rmsd
    try:
        return mapped_rmsd(mol, ref_path)
    except Exception as e:
        return f"FAIL {type(e).__name__}: {e}"[:120]


def mirror(mol):
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (-p.x, p.y, p.z))
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    return m


def shuffled(mol, seed=7):
    order = list(range(mol.GetNumAtoms()))
    random.Random(seed).shuffle(order)
    m = Chem.RenumberAtoms(mol, order)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    return m


ctrl = {}
fad = BF / "00_HAM_GIRDILER/8I6I/kristal_ligand.sdf"
ref = load(fad)
ctrl["a_atom_sirasi_karisik_8I6I"] = dict(p_duzeltmeli=rmsd_p(shuffled(ref), fad), dondurulmus=rmsd_frozen(shuffled(ref), fad))
ctrl["b_ayna_8I6I_karbon_stereo"] = dict(p_duzeltmeli=rmsd_p(mirror(ref), fad), dondurulmus=rmsd_frozen(mirror(ref), fad))
g = Chem.RWMol(ref)
b0 = next(b for b in g.GetBonds() if not b.IsInRing() and b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6)
g.RemoveBond(b0.GetBeginAtomIdx(), b0.GetEndAtomIdx())
gm = g.GetMol()
gm.UpdatePropertyCache(strict=False)
ctrl["c_graf_degisik_8I6I"] = dict(p_duzeltmeli=rmsd_p(gm, fad))
# d: gerçek P stereo merkezi: O-etil O-metil metilfosfonotiyoat değil, P(=O)(SC)(OC)C gibi dört farklı komşu
tmp = Path(tempfile.mkdtemp(dir=str(OUT)))
chiralP = Chem.AddHs(Chem.MolFromSmiles("C[P@@](=O)(OCC)SC"))
AllChem.EmbedMolecule(chiralP, randomSeed=11)
Chem.AssignStereochemistryFrom3D(chiralP, replaceExistingTags=True)
w = Chem.SDWriter(str(tmp / "chiralP_ref.sdf")); w.write(chiralP); w.close()
ctrl["d_gercek_P_stereo_ayna"] = dict(profil=p_profile(Chem.RemoveHs(chiralP)),
                                     p_duzeltmeli=rmsd_p(mirror(chiralP), tmp / "chiralP_ref.sdf"),
                                     dondurulmus=rmsd_frozen(mirror(chiralP), tmp / "chiralP_ref.sdf"))
# e: 8I6I Boltz-2 pozu (dondurulmuş hizalı ligand dosyası)
pose = load(BF / "01_DOCKED_LIGANDLAR/8I6I/8I6I_boltz2_20261201.sdf")
Chem.AssignStereochemistryFrom3D(pose, replaceExistingTags=True)
ctrl["e_8I6I_boltz2_tohum1"] = dict(p_duzeltmeli=rmsd_p(pose, fad), dondurulmus=rmsd_frozen(pose, fad))

ozet = dict(n_gorev=len(rows), n_kompleks=len(prof), gorev_turu=dict(task_kind),
            kompleks_turu=dict(Counter(v["kind"] for v in prof.values())),
            belirsiz_kompleksler={k: v for k, v in prof.items() if v["kind"] == "belirsiz"},
            kontrol_vakalari=ctrl)
json.dump(ozet, open(OUT / "p_kimya_denetimi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in ozet.items() if k != "belirsiz_kompleksler"}, ensure_ascii=False, indent=1, default=str))
print("belirsiz kompleks sayısı", len(ozet["belirsiz_kompleksler"]))
for k, v in list(ozet["belirsiz_kompleksler"].items())[:10]:
    print(k, v["p_atoms"], v["smiles"][:90])
