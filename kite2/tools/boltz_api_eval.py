"""Boltz API (boltz-2.1) çıktılarının dondurulmuş Boltz-2 koluyla aynı yoldan değerlendirilmesi (eval_venv, ADR-K2-12).

Yol (`legacy_kite/tools/bench_f/f3_rows_boltz.py` `evaluate_task` ile aynı adımlar):
  1. Tahmin, kristal ligand ağır atomlarına 10 Å içindeki kristal cep CA'ları üzerinden Kabsch ile kristal
     reseptör çerçevesine taşınır (kristal ligand yalnız değerlendirmede kullanılır).
  2. Ligand tahmin yapısından alınır, bağ dereceleri girdi SMILES şablonundan atanır. Bağlantı, dosyada varsa
     `_chem_comp_bond` döngüsünden okunur (dondurulmuş koldan fark: orada atomlar arası uzaklıktan tahmin edilirdi
     ve bozuk yerel geometride sahte bağ kurup E_MAPPING üretiyordu); yoksa uzaklıktan tahmine düşülür.
  3. RMSD `kite2.eval.rmsd.mapped_rmsd`, PoseBusters `kite2.eval.pb.PBChecker` (tahmin edilen protein, PDB).
Kristal zincirle girdi zinciri eşlemesi dizi hizalamasıyla (gemmi) yapılır; dondurulmuş koldaki numaralandırma
makbuzlarının yerine geçer.

Homo-multimerlerde kopya etiketleri keyfidir: birincil kol (`boltz21_<değişke>_s<n>`) özdeş kopyalar arasındaki
zincir permütasyonlarından en düşük ligand RMSD'sini verenini kullanır (simetriye duyarlı). `_sabit` son ekli kol,
tek sabit eşlemedir: her girdi zincirine cebe en çok CA'sı yakın kullanılmamış kristal zincir verilir. Bu, dondurulmuş
Boltz-2 kolunun makbuz numaralandırmasıyla aynı değildir; homo-multimerlerde ondan farklı sonuç verebilir. Tekli
zincirlerde iki kol aynıdır.

Top-1 = API'nin güvene göre sıraladığı ilk örnek (sample_0). Havuz tavanı = örneklerden herhangi biri başarılı.

Kullanım:
  python tools/boltz_api_eval.py --runs RUNS_DIR --inputs INPUTS_DIR --variant pocket_template --seed 20261201 \
      --ids IDS --out rows.tsv
"""
import argparse
import csv
import json
import math
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/bench_f/inputs"
POCKET_CA_A = 10.0  # f3_rows_boltz.pocket_positions ile aynı
MIN_IDENTITY = 0.9
# --kayit24: KITE DESIGN_F kayıt 24 fosfor sahte stereo kuralı (tools/kayit24_rmsd.py); kollar "_k24" etiketlenir
KAYIT24 = False
COLUMNS = ("pdb_id", "katman", "birincil_1478", "kol", "poz_ureten_motor", "tohum", "durum", "rmsd_A", "basari_2A",
           "pb_gecerli", "skor", "n_ornek", "havuz_basari", "havuz_min_rmsd", "pocket_ca", "prediction_id")


class EvalFailure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _align_map(seq: str, chain: gemmi.Chain) -> tuple[dict, float]:
    """Polimer kalıntı indisi -> girdi dizisi konumu (1 tabanlı) ve kimlik oranı."""
    polymer = chain.get_polymer()
    aln = gemmi.align_sequence_to_polymer(gemmi.expand_one_letter_sequence(seq, gemmi.ResidueKind.AA),
                                          polymer, gemmi.PolymerType.PeptideL)
    num, ops = "", []
    for ch in aln.cigar_str():
        if ch.isdigit():
            num += ch
        else:
            ops.append((ch, int(num)))
            num = ""
    out, si, pi = {}, 0, 0
    for op, n in ops:
        for _ in range(n):
            if op == "M":
                out[pi] = si + 1
                si += 1
                pi += 1
            elif op == "I":
                si += 1
            else:
                pi += 1
    return out, aln.match_count / max(1, polymer.length())


MAX_CHAIN_MAPS = 120


def crystal_ca_maps(crystal: gemmi.Structure, entities: list[dict], lig_xyz: np.ndarray) -> list[dict]:
    """Olası zincir eşlemeleri; her biri (girdi zinciri, konum) -> kristal CA.

    İlk eşleme sabit eşlemedir (dondurulmuş Boltz-2 kolunun mantığı): girdi zincirleri sırayla, kimliği yeterli ve
    ligand çevresinde en çok CA'sı olan kullanılmamış kristal zincire. Diğerleri aynı varlığın özdeş kopyaları
    arasındaki permütasyonlardır (homo-multimer simetrisi); kopya etiketleri keyfi olduğu için simetriye duyarlı
    sonuç bunların en iyisidir.
    """
    import itertools

    chains = [ch for ch in crystal[0] if ch.get_polymer().length() > 0]
    per_entity = []
    for ent in entities:
        if ent["type"] != "protein":
            continue
        cands = []
        for ch in chains:
            amap, ident = _align_map(ent["value"], ch)
            if ident < MIN_IDENTITY:
                continue
            cas = {}
            for k, res in enumerate(ch.get_polymer()):
                a = res.find_atom("CA", "*")
                if a and k in amap:
                    cas[amap[k]] = np.array(a.pos.tolist())
            near = sum(1 for p in cas.values() if np.min(np.sum((lig_xyz - p) ** 2, axis=1)) <= POCKET_CA_A ** 2)
            cands.append((near, ch.name, cas))
        cands.sort(key=lambda c: -c[0])
        per_entity.append((ent["chain_ids"], cands))

    def fixed():
        out, used = {}, set()
        for cids, cands in per_entity:
            for cid in cids:
                pick = next((c for c in cands if c[1] not in used), None)
                if pick:
                    used.add(pick[1])
                    out.update({(cid, pos): p for pos, p in pick[2].items()})
        return out

    maps = [fixed()]
    options = []
    for cids, cands in per_entity:
        n = min(len(cids), len(cands))
        options.append([(cids, perm) for perm in itertools.permutations(cands, n)] or [(cids, ())])
    for combo in itertools.islice(itertools.product(*options), MAX_CHAIN_MAPS):
        names = [c[1] for _, perm in combo for c in perm]
        if len(names) != len(set(names)):
            continue
        m = {}
        for cids, perm in combo:
            for cid, c in zip(cids, perm):
                m.update({(cid, pos): p for pos, p in c[2].items()})
        maps.append(m)
    return maps


def predicted_ca(pred: gemmi.Structure, entities: list[dict]) -> dict:
    seqs = {cid: e["value"] for e in entities if e["type"] == "protein" for cid in e["chain_ids"]}
    out = {}
    for ch in pred[0]:
        if ch.name not in seqs:
            continue
        for res in ch:
            pos = res.seqid.num
            if not 1 <= pos <= len(seqs[ch.name]):
                raise EvalFailure("E_RESIDUE_MAP")
            if gemmi.find_tabulated_residue(res.name).one_letter_code.upper() != seqs[ch.name][pos - 1]:
                raise EvalFailure("E_RESIDUE_MAP")
            a = res.find_atom("CA", "*")
            if a:
                out[(ch.name, pos)] = np.array(a.pos.tolist())
    return out


def kabsch(x: np.ndarray, y: np.ndarray):
    cx, cy = x.mean(axis=0), y.mean(axis=0)
    a, b = x - cx, y - cy
    if np.linalg.matrix_rank(a) != 3 or np.linalg.matrix_rank(b) != 3:
        raise EvalFailure("E_POCKET_ALIGN")
    u, _, vt = np.linalg.svd(a.T @ b)
    corr = np.eye(3)
    corr[-1, -1] = np.linalg.det(u @ vt)
    rot = u @ corr @ vt
    return rot, cy - cx @ rot


def transformed(st: gemmi.Structure, rot, tr) -> gemmi.Structure:
    out = st.clone()
    for ch in out[0]:
        for res in ch:
            for atom in res:
                atom.pos = gemmi.Position(*(np.array(atom.pos.tolist()) @ rot + tr))
    return out


def cif_bonds(path: Path) -> dict[str, list[tuple[str, str]]]:
    """mmCIF `_chem_comp_bond` döngüsü: bileşen adı -> (atom, atom) çiftleri. Yoksa boş."""
    out = {}
    try:
        table = gemmi.cif.read(str(path)).sole_block().find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2"])
    except Exception:
        return out
    for row in table:
        out.setdefault(gemmi.cif.as_string(row[0]), []).append(
            (gemmi.cif.as_string(row[1]), gemmi.cif.as_string(row[2])))
    return out


def ligand_mol(st: gemmi.Structure, protein_chains: set, smiles: str, bonds: dict | None = None):
    residues = [res for ch in st[0] if ch.name not in protein_chains for res in ch
                if any(not a.element.is_hydrogen for a in res)]
    if len(residues) != 1:
        raise EvalFailure("E_MAPPING")
    pairs = (bonds or {}).get(residues[0].name)
    if pairs:
        # Bağlantı dosyadaki `_chem_comp_bond`'dan; yakınlık tahmini bozuk geometride (ör. P-P 2,4 Å) sahte bağ kurar.
        try:
            rw = Chem.RWMol()
            conf = Chem.Conformer()
            idx = {}
            for a in residues[0]:
                if a.element.is_hydrogen:
                    continue
                idx[a.name] = rw.AddAtom(Chem.Atom(a.element.atomic_number))
                conf.SetAtomPosition(idx[a.name], a.pos.tolist())
            for n1, n2 in pairs:
                if n1 in idx and n2 in idx:
                    rw.AddBond(idx[n1], idx[n2], Chem.BondType.SINGLE)
            mol = rw.GetMol()
            mol.AddConformer(conf, assignId=True)
            tmpl = Chem.MolFromSmiles(smiles)
            if tmpl is None:
                raise ValueError("load")
            mol.UpdatePropertyCache(strict=False)
            mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
            Chem.SanitizeMol(mol)
            Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
            return mol
        except Exception as e:
            raise EvalFailure("E_MAPPING") from e
    lig = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("L")
    res = residues[0].clone()
    res.seqid = gemmi.SeqId(1, " ")
    res.name = "LIG"
    chain.add_residue(res)
    model.add_chain(chain)
    lig.add_model(model)
    try:
        mol = Chem.MolFromPDBBlock(lig.make_pdb_string(), sanitize=False, removeHs=False, proximityBonding=True)
        tmpl = Chem.MolFromSmiles(smiles)
        if mol is None or tmpl is None:
            raise ValueError("load")
        mol.UpdatePropertyCache(strict=False)
        mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        return mol
    except Exception as e:
        raise EvalFailure("E_MAPPING") from e


def sample_files(pred_dir: Path) -> list[Path]:
    files = []
    for k in range(10):
        p = pred_dir / f"sample_{k}_predicted_structure.cif"
        if k == 0 and not p.is_file():
            cand = sorted(pred_dir.glob("sab_pred_*_predicted.cif"))
            p = cand[0] if len(cand) == 1 else p
        if not p.is_file():
            break
        files.append(p)
    return files


def eval_sample(path: Path, entities, smiles, ref_sdf, maps, lig_xyz, pb, protein_out: Path | None, bonds=None):
    """Sabit eşleme ve simetriye duyarlı eşleme için (rmsd, pb, n_ca) döndürür.

    `bonds` verilmezse ligand bağlantısı dosyanın `_chem_comp_bond` döngüsünden okunur.
    """
    pred = gemmi.read_structure(str(path))
    pred.remove_hydrogens()
    if bonds is None:
        bonds = cif_bonds(path)
    pca = predicted_ca(pred, entities)
    prot_chains = {cid for e in entities if e["type"] == "protein" for cid in e["chain_ids"]}
    if KAYIT24:
        from kayit24_rmsd import mapped_rmsd_p as mapped_rmsd
    else:
        from kite2.eval.rmsd import mapped_rmsd

    def place(cmap):
        keys = [k for k, p in cmap.items() if np.min(np.sum((lig_xyz - p) ** 2, axis=1)) <= POCKET_CA_A ** 2]
        matched = [k for k in keys if k in pca]
        if len(matched) < 3:
            raise EvalFailure("E_POCKET_ALIGN")
        rot, tr = kabsch(np.array([pca[k] for k in matched]), np.array([cmap[k] for k in matched]))
        st = transformed(pred, rot, tr)
        mol = ligand_mol(st, prot_chains, smiles, bonds)
        try:
            return float(mapped_rmsd(mol, ref_sdf)), st, mol, len(matched)
        except Exception as e:
            raise EvalFailure("E_MAPPING") from e

    results, codes = [], []
    for m in maps:
        try:
            results.append(place(m))
        except EvalFailure as e:
            results.append(None)
            codes.append(e.code)
    out = {}
    if results[0] is None:
        out["fixed"] = EvalFailure(codes[0])
    ok = [r for r in results if r is not None]
    if not ok:
        out["sym"] = EvalFailure(codes[0])
        out.setdefault("fixed", out["sym"])
        return out
    best = min(ok, key=lambda r: r[0])
    for tag, res in (("fixed", results[0]), ("sym", best)):
        if res is None:
            continue
        if tag == "sym" and res is results[0]:
            out["sym"] = out["fixed"]
            continue
        rmsd, st, mol, n = res
        valid = _pb(st, mol, prot_chains, pb, protein_out.with_suffix(f".{tag}.pdb")) if pb else None
        out[tag] = (rmsd, valid, n)
    return out


def _pb(st, mol, prot_chains, pb, protein_out: Path) -> bool:
    prot = st.clone()
    for n in reversed(range(len(prot[0]))):
        if prot[0][n].name not in prot_chains:
            del prot[0][n]
    # PDB biçimi zincir adını tek karaktere sınırlar; yeniden adlandırma geçerliliği etkilemez
    for i, ch in enumerate(prot[0]):
        ch.name = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i]
    prot.setup_entities()
    protein_out.write_text(prot.make_pdb_string(gemmi.PdbWriteOptions(minimal=True)))
    return bool(pb.valid(mol, protein_out))


def evaluate_case(pdb_id, run_dir: Path, inp: dict, pb, work: Path) -> dict:
    case = INPUTS / pdb_id
    ref_sdf = case / "kristal_ligand.sdf"
    entities = inp["entities"]
    smiles = next(e["value"] for e in entities if e["type"] == "ligand_smiles")
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("status") not in (None, "succeeded", "completed", "SUCCEEDED", "COMPLETED") or run.get("error"):
        return {"status": "E_BOLTZ_FAILED", "prediction_id": run.get("id", "")}
    pred_dir = run_dir / "outputs/files/prediction"
    files = sample_files(pred_dir)
    if not files:
        return {"status": "E_BOLTZ_NO_MODEL", "prediction_id": run.get("id", "")}
    metrics = json.loads((pred_dir / "metrics.json").read_text())
    score = metrics["best_sample"]["metrics"]["structure_confidence"]
    ref = next(Chem.ForwardSDMolSupplier(str(ref_sdf), removeHs=False))
    lig_xyz = np.array([list(ref.GetConformer().GetAtomPosition(a.GetIdx())) for a in ref.GetAtoms()
                        if a.GetAtomicNum() > 1])
    cryst = gemmi.read_structure(str(case / "protein_kristal.pdb"))
    cryst.remove_hydrogens()
    maps = crystal_ca_maps(cryst, entities, lig_xyz)
    base = {"status": "ok", "score": score, "n": len(files), "prediction_id": run.get("id", ""),
            "pool": [], "rmsd": None, "pb": False, "pocket_ca": "", "n_maps": len(maps)}
    out = {"sym": dict(base, pool=[]), "fixed": dict(base, pool=[])}
    for k, f in enumerate(files):
        res = eval_sample(f, entities, smiles, ref_sdf, maps, lig_xyz, pb, work / f"{pdb_id}_s{k}.pdb")
        for tag in ("sym", "fixed"):
            r = res[tag]
            if isinstance(r, EvalFailure):
                if k == 0:
                    out[tag]["status"] = r.code
                out[tag]["pool"].append((None, False))
                continue
            out[tag]["pool"].append((r[0], r[1]))
            if k == 0:
                out[tag]["rmsd"], out[tag]["pb"], out[tag]["pocket_ca"] = r
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", required=True, help="CLI run dizinlerinin kökü (her vaka için <key>/)")
    p.add_argument("--inputs", required=True, help="boltz_api_inputs.py çıktısı")
    p.add_argument("--variant", required=True)
    p.add_argument("--samples", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--strata", default=str(ROOT / "baselines/bench_f/results/tum_gorevler.tsv"))
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-pb", action="store_true")
    p.add_argument("--kayit24", action="store_true", help="fosfor sahte stereo kuralı; kol adlarına _k24 eklenir")
    a = p.parse_args(argv)
    global KAYIT24
    KAYIT24 = a.kayit24
    RDLogger.DisableLog("rdApp.*")
    from kite2.eval.pb import PBChecker
    pb = None if a.no_pb else PBChecker()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    strata = {}
    with open(a.strata, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            strata[r["pdb_id"]] = (r["katman"], r["birincil_1478"])
    arm = f"boltz21_{a.variant}_s{a.samples}" + ("_k24" if a.kayit24 else "")
    rows = []
    for pdb_id in Path(a.ids).read_text().split():
        key = f"kite2-boltz21-{a.variant}-s{a.samples}-seed{a.seed}-{pdb_id}"
        run_dir = Path(a.runs) / key
        inp_path = Path(a.inputs) / f"{pdb_id}.{a.variant}.json"
        if not inp_path.is_file():
            both = {"sym": {"status": "E_NO_BOLTZ_INPUT"}}
        elif not (run_dir / "run.json").is_file():
            both = {"sym": {"status": "E_NOT_RUN"}}
        else:
            both = evaluate_case(pdb_id, run_dir, json.loads(inp_path.read_text()), pb, work)
            if "sym" not in both:  # API hatası: iki eşlemede de aynı satır
                both = {"sym": both}
        both.setdefault("fixed", both["sym"])
        st, prim = strata.get(pdb_id, ("", "0"))
        # birincil kol simetriye duyarlı eşleme; "_sabit" tek açgözlü zincir eşlemesi (bkz. modül belgesi)
        for tag, arm_name in (("sym", arm), ("fixed", arm + "_sabit")):
            res = both[tag]
            ok = res["status"] == "ok"
            rmsd = res.get("rmsd")
            pool = res.get("pool", [])
            pool_ok = any(r is not None and r <= 2.0 and (v or pb is None) for r, v in pool)
            pool_min = min((r for r, _ in pool if r is not None), default=None)
            rows.append([pdb_id, st, prim, arm_name, "Boltz-2.1 API", a.seed, res["status"],
                         "" if rmsd is None else f"{rmsd:.4f}", int(ok and rmsd is not None and rmsd <= 2.0),
                         int(bool(ok and res.get("pb"))), "" if res.get("score") is None else f"{res['score']:.4f}",
                         res.get("n", 0), int(pool_ok), "" if pool_min is None else f"{pool_min:.4f}",
                         res.get("pocket_ca", ""), res.get("prediction_id", "")])
            print("\t".join(map(str, rows[-1])), flush=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
