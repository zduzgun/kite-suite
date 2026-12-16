"""Dondurulmuş Boltz-2 çıktılarının `boltz_api_eval` yoluyla keşif amaçlı yeniden değerlendirilmesi (eval_venv).

Dondurulmuş `boltz2` kolu (`baselines/bench_f/results/tum_gorevler.tsv`) değişmez; bu araç ayrı keşif satırları
yazar. Boltz-2.1 API koluyla aynı değerlendirme yolu: simetriye duyarlı zincir eşlemesi (birincil) ve sabit eşleme
(`_sabit`), ligand bağlantısı uzaklıktan tahmin edilmez.

Açık Boltz-2 mmCIF çıktısında `_chem_comp_bond` yoktur. Bağlantı, Boltz-2'nin SMILES ligand atom adlandırmasından
(`boltz/data/parse/schema.py`: AddHs sonrası `CanonicalRankAtoms`, ad = sembol + sıra + 1) yeniden kurulur. Ad ve
element dosyadakiyle birebir tutmazsa ya da kurulan bir bağ BOND_MAX_A'dan uzunsa (RDKit sürümü sıralamayı
değiştirmiş olabilir) o vaka uzaklıktan tahmine düşer ve `bag_kaynagi` sütununa `uzaklik` yazılır.

Kullanım:
  python tools/boltz2_reeval.py --ids splits/dev_ids.txt --seeds 20261201 20261202 20261203 --work DIR --out rows.tsv
"""
import argparse
import csv
import json
from pathlib import Path

import gemmi
import numpy as np
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

import boltz_api_eval as E

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "KITE/BENCH_F_KOMPLEKSLER/05_HAM_CIKTILAR"
FROZEN = ROOT / "baselines/bench_f/results/tum_gorevler.tsv"
BOND_MAX_A = 2.6  # SOURCE_GAP: kovalent bağdan uzun, komşu olmayan atom çiftinden kısa
COLUMNS = E.COLUMNS + ("bag_kaynagi", "dondurulmus_durum")


def smiles_bonds(smiles: str) -> list[tuple[str, str, str, str]]:
    """Boltz-2 atom adlarıyla ağır atom bağları: (ad1, ad2, element1, element2)."""
    mol = AllChem.AddHs(AllChem.MolFromSmiles(smiles))
    rank = AllChem.CanonicalRankAtoms(mol)
    name = {a.GetIdx(): a.GetSymbol().upper() + str(rank[a.GetIdx()] + 1) for a in mol.GetAtoms()}
    out = []
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() > 1 and a2.GetAtomicNum() > 1:
            out.append((name[a1.GetIdx()], name[a2.GetIdx()], a1.GetSymbol().upper(), a2.GetSymbol().upper()))
    return out


def ligand_bonds(st: gemmi.Structure, prot_chains: set, smiles: str):
    """{residue adı: bağ çiftleri} ya da tutarsızlıkta None (uzaklıktan tahmine düşülür)."""
    residues = [res for ch in st[0] if ch.name not in prot_chains for res in ch]
    if len(residues) != 1:
        return None
    atoms = {a.name: a for a in residues[0] if not a.element.is_hydrogen}
    try:
        bonds = smiles_bonds(smiles)
    except Exception:
        return None
    names = {n for b in bonds for n in b[:2]}
    if names != set(atoms) and not (len(bonds) == 0 and len(atoms) == 1):
        return None
    for n1, n2, e1, e2 in bonds:
        if atoms[n1].element.name.upper() != e1 or atoms[n2].element.name.upper() != e2:
            return None
        if atoms[n1].pos.dist(atoms[n2].pos) > BOND_MAX_A:
            return None
    return {residues[0].name: [(n1, n2) for n1, n2, _, _ in bonds]}


def load_entities(pdb_id: str):
    spec = yaml.safe_load((E.INPUTS / pdb_id / "boltz_girdi.yaml").read_text())
    ents, smiles = [], None
    for item in spec["sequences"]:
        if "protein" in item:
            ids = item["protein"]["id"]
            ents.append({"type": "protein", "chain_ids": ids if isinstance(ids, list) else [ids],
                         "value": item["protein"]["sequence"]})
        elif "ligand" in item:
            smiles = item["ligand"]["smiles"]
    return ents, smiles


def evaluate(pdb_id: str, seed: str, pb, work: Path) -> dict:
    cif = RAW / pdb_id / seed / "BOLTZ2" / f"{pdb_id}_model_0.cif"
    if not cif.is_file():
        return {"status": "E_NO_MODEL"}
    ents, smiles = load_entities(pdb_id)
    case = E.INPUTS / pdb_id
    ref_sdf = case / "kristal_ligand.sdf"
    ref = next(Chem.ForwardSDMolSupplier(str(ref_sdf), removeHs=False))
    lig_xyz = np.array([list(ref.GetConformer().GetAtomPosition(a.GetIdx())) for a in ref.GetAtoms()
                        if a.GetAtomicNum() > 1])
    cryst = gemmi.read_structure(str(case / "protein_kristal.pdb"))
    cryst.remove_hydrogens()
    maps = E.crystal_ca_maps(cryst, ents, lig_xyz)
    pred = gemmi.read_structure(str(cif))
    pred.remove_hydrogens()
    prot = {c for e in ents for c in e["chain_ids"]}
    bonds = ligand_bonds(pred, prot, smiles)
    src = "smiles_ad" if bonds else "uzaklik"
    conf = cif.parent / f"confidence_{pdb_id}_model_0.json"
    score = json.loads(conf.read_text()).get("confidence_score") if conf.is_file() else None
    res = E.eval_sample(cif, ents, smiles, ref_sdf, maps, lig_xyz, pb, work / f"{pdb_id}_{seed}.pdb", bonds or {})
    out = {}
    for tag in ("sym", "fixed"):
        r = res[tag]
        if isinstance(r, E.EvalFailure):
            out[tag] = {"status": r.code, "score": score, "bag": src}
        else:
            out[tag] = {"status": "ok", "rmsd": r[0], "pb": r[1], "pocket_ca": r[2], "score": score, "bag": src}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ids", required=True)
    p.add_argument("--seeds", nargs="+", default=["20261201"])
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-pb", action="store_true")
    p.add_argument("--kayit24", action="store_true", help="fosfor sahte stereo kuralı; kol adlarına _k24 eklenir")
    a = p.parse_args(argv)
    E.KAYIT24 = a.kayit24
    sfx = "_k24" if a.kayit24 else ""
    RDLogger.DisableLog("rdApp.*")
    from kite2.eval.pb import PBChecker
    pb = None if a.no_pb else PBChecker()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    frozen = {}
    with open(FROZEN, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["kol"] == "boltz2":
                frozen[(r["pdb_id"], r["tohum"])] = r
    rows = []
    for seed in a.seeds:
        for pdb_id in Path(a.ids).read_text().split():
            fr = frozen[(pdb_id, seed)]
            if not (E.INPUTS / pdb_id / "boltz_girdi.yaml").is_file():
                both = {"sym": {"status": "E_NO_BOLTZ_INPUT"}}
            else:
                try:
                    both = evaluate(pdb_id, seed, pb, work)
                except E.EvalFailure as e:
                    both = {"sym": {"status": e.code}}
                if "sym" not in both:
                    both = {"sym": both}
            both.setdefault("fixed", both["sym"])
            for tag, arm in (("sym", "boltz2_kesif_yeni_yol" + sfx), ("fixed", "boltz2_kesif_yeni_yol_sabit" + sfx)):
                r = both[tag]
                ok = r["status"] == "ok"
                rmsd = r.get("rmsd")
                succ = int(ok and rmsd is not None and rmsd <= 2.0)
                valid = int(bool(ok and r.get("pb")))
                rows.append([pdb_id, fr["katman"], fr["birincil_1478"], arm, "Boltz-2", seed, r["status"],
                             "" if rmsd is None else f"{rmsd:.4f}", succ, valid,
                             "" if r.get("score") is None else f"{r['score']:.4f}", 1 if ok else 0,
                             int(succ and (valid or pb is None)), "" if rmsd is None else f"{rmsd:.4f}",
                             r.get("pocket_ca", ""), "", r.get("bag", ""), fr["durum"]])
                print("\t".join(map(str, rows[-1])), flush=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
