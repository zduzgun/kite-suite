"""Google derin incelemesi önerisi (sonradan / post hoc; yeni cofolding yok): Boltz-2 başarısızlıklarının cep bulma ve
cep içi yerleşim olarak ayrılması. Her Stage B görevinde (1478 kompleks, 4434 görev) Boltz-2 rank 0 ligandı, adım 2 E11
akışıyla aynı cep C-alfa Kabsch dönüşümüyle kristal çerçeveye taşınır (KITE f3_rows_boltz ve f3_record24 işlevleri, salt
okunur); ligand ağır atom merkezinin kristal ligand merkezine uzaklığı ve docking kutusunun (docking_girdileri/box.json;
yoksa kristal ligand ağır atomları + 5 Å) içinde olup olmadığı kaydedilir.
Permütasyon: E11 (en küçük ligand RMSD'li) değerlendirilebildiyse adım 2'nin seçtiği permütasyon (gorevler.jsonl E11lig.perm);
E11 eşlemesi başarısızsa, ligand merkezini kristal merkeze en yakın getiren permütasyon (cep bulma için iyimser seçim).
Dönüşüm yalnız ligand koordinatlarına uygulanır (x @ rot + tr, adım 2'de C-alfa'lara uygulanan dönüşümle aynı).
Kullanım (WSL, eval_venv):
  python boltz_konum.py kos     <DOCKING_ALGORITHM_PROJECT kökü> <adım2 gorevler.jsonl> <iş klasörü> [işçi]
  python boltz_konum.py cozumle <DOCKING_ALGORITHM_PROJECT kökü> <iş klasörü> <çıktı klasörü>"""
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODE, ROOT = sys.argv[1], Path(sys.argv[2])
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
MAPS = K / "artifacts/20261018T090226Z_bench_f3_residue_map_v3/residue_maps"
B2X2 = ROOT / "KITE2/artifacts/20261025T210000Z_kite1_revizyon_adim2/sonuc_cozumleme/gorev_2x2_kati.tsv"


def setup():
    for p in (str(K / "src"), str(K / "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import logging
    from rdkit import RDLogger
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog("rdApp.*")


def build_tasks(step2):
    setup()
    from bench_f import f3_rows_boltz as B
    prev = {(d["pdb_id"], str(d["seed"])): d for d in map(json.loads, open(step2, encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t")
            if r["kol"] == "boltz2" and r["birincil_1478"] == "1"]
    assert len(rows) == 4434 and len(prev) == 4434
    tasks = []
    for r in rows:
        pdb, seed = r["pdb_id"], r["tohum"]
        t = dict(pdb_id=pdb, seed=seed, katman=r["katman"], frozen_status=r["durum"])
        if r["durum"] in ("ok", "E_MAPPING"):
            d = BF / "05_HAM_CIKTILAR" / pdb / seed / "BOLTZ2"
            chains, smiles = B.yaml_inputs(BF / "00_HAM_GIRDILER" / pdb / "boltz_girdi.yaml")
            rec = json.loads((MAPS / f"{pdb}.json").read_text())
            e = prev[(pdb, seed)].get("E11lig", {})
            t.update(model=str(d / f"{pdb}_model_0.cif"), mapping=str(MAPS / f"{pdb}.json"),
                     crystal_structure=str(K / "data/bench_f/raw" / Path(rec["source"]).name),
                     reference=str(BF / "00_HAM_GIRDILER" / pdb / "kristal_ligand.sdf"), sequences=chains, smiles=smiles,
                     e11_perm=e.get("perm") if e.get("status") == "ok" else None)
        tasks.append(t)
    return tasks


def box_of(pdb, heavy):
    f = BF / "00_HAM_GIRDILER" / pdb / "docking_girdileri/box.json"
    if f.exists():
        b = json.loads(f.read_text())
        c, s = np.asarray(b["center_A"]), np.asarray(b["size_A"])
        return c - s / 2, c + s / 2, "box.json"
    return heavy.min(0) - 5.0, heavy.max(0) + 5.0, "kristal+5"


def run(task):
    setup()
    from rdkit import Chem
    from bench_f import f3_rows_boltz as B, f3_record24 as R
    out = {k: task[k] for k in ("pdb_id", "seed", "katman", "frozen_status")}
    if "model" not in task:
        return dict(out, durum="MODEL_YOK")
    try:
        mapping = B.read(task["mapping"])["chains"]
        predicted = B.gemmi.read_structure(task["model"])
        crystal = B.gemmi.read_structure(task["crystal_structure"])
        with Path(task["reference"]).open("rb") as h:
            reference = next(Chem.ForwardSDMolSupplier(h, removeHs=False))
        heavy = np.asarray([reference.GetConformer().GetAtomPosition(a.GetIdx()) for a in reference.GetAtoms()
                            if a.GetAtomicNum() > 1])
        c0 = heavy.mean(0)
        lo, hi, kutu = box_of(task["pdb_id"], heavy)
        mol = B.ligand_from_structure(predicted, task["sequences"], task["smiles"])
        xl = np.asarray([mol.GetConformer().GetAtomPosition(a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() > 1])
        cl = xl.mean(0)
        crystal_ca = B.crystal_ca_positions(crystal, mapping)
        predicted_ca = B.predicted_ca_positions(predicted, task["sequences"])
        perms = R.chain_permutations({c: s for c, s in task["sequences"].items() if c in mapping})
        cands = {}
        for n, perm in enumerate(perms):
            try:
                cr, mp = R.relabel(perm, crystal_ca, mapping)
                keys = B.pocket_positions(mp, cr, heavy)
                rot, tr = B.pocket_transform(cr, predicted_ca, keys)
            except B.EvaluationFailure:
                continue
            c = cl @ rot + tr
            cands[n] = (float(np.linalg.norm(c - c0)), bool(np.all(c >= lo) and np.all(c <= hi)))
        if not cands:
            return dict(out, durum="HIZALAMA_YOK")
        if task["e11_perm"] is not None and task["e11_perm"] in cands:
            n, kaynak = task["e11_perm"], "E11"
        else:
            n, kaynak = min(cands, key=lambda k: (cands[k][0], k)), "en_yakin_merkez"
        d, inside = cands[n]
        return dict(out, durum="ok", merkez_uzaklik_A=round(d, 3), kutu_icinde=inside, kutu_kaynagi=kutu,
                    permutasyon=n, permutasyon_kaynagi=kaynak, n_permutasyon=len(perms))
    except B.EvaluationFailure as e:
        return dict(out, durum=f"HATA {e.code}")
    except Exception as e:  # noqa: BLE001
        return dict(out, durum=f"HATA {type(e).__name__}: {e}"[:160])


if MODE == "kos":
    step2, WORK = Path(sys.argv[3]), Path(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    WORK.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(step2)
    dst = WORK / "konum.jsonl"
    done = {(d["pdb_id"], d["seed"]) for d in map(json.loads, open(dst))} if dst.exists() else set()
    todo = [t for t in tasks if (t["pdb_id"], t["seed"]) not in done]
    if len(sys.argv) > 6:                       # deneme: ilk n görev
        todo = todo[:int(sys.argv[6])]
    print("görev", len(tasks), "kalan", len(todo), flush=True)
    with open(dst, "a") as f, ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(run, todo, chunksize=4), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 500 == 0:
                print(i, flush=True)
    print("kos bitti", flush=True)

elif MODE == "cozumle":
    WORK, OUT = Path(sys.argv[3]), Path(sys.argv[4])
    OUT.mkdir(parents=True, exist_ok=True)
    R_ = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, open(WORK / "konum.jsonl"))}
    D = {(r["pdb_id"], r["tohum"]): r for r in csv.DictReader(open(B2X2, encoding="utf-8"), delimiter="\t")}
    assert len(R_) == 4434 and set(R_) == set(D)
    durum = Counter(r["durum"] if r["durum"] in ("ok", "MODEL_YOK", "HIZALAMA_YOK") else "HATA" for r in R_.values())

    def summ(keys):
        ok = [R_[k] for k in keys if R_[k]["durum"] == "ok"]
        d = np.array([r["merkez_uzaklik_A"] for r in ok]) if ok else np.array([])
        return dict(n_gorev=len(keys), n_olculen=len(ok),
                    kutu_disinda=int(sum(not r["kutu_icinde"] for r in ok)),
                    kutu_disinda_oran=round(float(np.mean([not r["kutu_icinde"] for r in ok])), 3) if ok else None,
                    merkez_gt_5A=int((d > 5).sum()), merkez_gt_5A_oran=round(float((d > 5).mean()), 3) if ok else None,
                    merkez_ortanca_A=round(float(np.median(d)), 2) if ok else None)

    succ = [k for k in R_ if D[k]["desen"][3] == "1"]
    fail = [k for k in R_ if D[k]["desen"][3] == "0"]
    out = dict(not_="Sonradan; Boltz-2 rank 0 ligandının E11 çerçevesinde kristal ligand merkezine uzaklığı ve docking kutusu.",
               durum=dict(durum), E11_basarili=summ(succ), E11_basarisiz=summ(fail), katman={})
    for kat in sorted({r["katman"] for r in R_.values()}):
        out["katman"][kat] = dict(basarisiz=summ([k for k in fail if R_[k]["katman"] == kat]),
                                  basarili=summ([k for k in succ if R_[k]["katman"] == kat]))
    out["permutasyon_kaynagi_basarisiz"] = dict(Counter(R_[k].get("permutasyon_kaynagi") for k in fail if R_[k]["durum"] == "ok"))
    (OUT / "boltz_konum_ozet.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "boltz_konum_gorevler.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        cols = ["pdb_id", "seed", "katman", "frozen_status", "durum", "merkez_uzaklik_A", "kutu_icinde", "kutu_kaynagi",
                "permutasyon", "permutasyon_kaynagi", "n_permutasyon"]
        w.writerow(cols + ["E11_basari"])
        for k in sorted(R_):
            w.writerow([R_[k].get(c, "") for c in cols] + [D[k]["desen"][3]])
    print(json.dumps(out, indent=1, ensure_ascii=False))
