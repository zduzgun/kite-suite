"""Nihai küme (holdout, 1284 vaka) MN5 koşusu için vaka dağıtımı (yalnız stdlib; RMSD, skor ya da başarıya bakmaz).

Vakalar N işe dağıtılır: her iş kendi vakalarını üç tohumla (20261201, 20261202, 20261203) koşar. Dağıtım belirlenimci:
maliyet tahminine göre en büyükten başlayarak en az yüklü işe (açgözlü, eşitlikte küçük numara). Maliyet vekili dev
koşusundan uyduruldu (kite2_v1, tohum 20261201, 209 girdili vaka; görev süresi ortalama 26,5 s, sd 2,4 s; yalnız
girdi boyutlarına dayanır, yani sonuca bakmaz): 22,2 + 0,169 x (reseptör atomu / 1000) + 0,542 x (kutu hacmi A^3 / 1000).
Girdisi olmayan vaka (CLI hemen E_INPUT_MISSING yazar) maliyeti 3 sayılır. Kristal ligand okunmaz.

  holdout_plan.py --out artifacts/<damga>_holdout_mn5 [--jobs 10]
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (20261201, 20261202, 20261203)
NO_INPUT_COST = 3.0


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def case_cost(case: Path):
    """(maliyet, girdi_var). Yalnız reseptör, kutu ve sorgu ligand dosyalarının boyutuna bakar."""
    rec, sdf, box = (case / "reseptor_hazirlanmis.pdb", case / "docking_girdileri/query.sdf",
                     case / "docking_girdileri/box.json")
    if not (rec.is_file() and sdf.is_file() and box.is_file()):
        return NO_INPUT_COST, False
    n_atoms = sum(1 for ln in rec.read_text(errors="ignore").splitlines() if ln.startswith(("ATOM", "HETATM")))
    size = json.loads(box.read_text(encoding="utf-8"))["size_A"]
    return 22.2 + 0.169 * n_atoms / 1000 + 0.542 * size[0] * size[1] * size[2] / 1000, True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    ids_file = ROOT / "splits/holdout_ids.txt"
    ids = ids_file.read_text(encoding="utf-8").split()
    assert len(ids) == len(set(ids)) == 1284, "holdout listesi beklenen 1284 benzersiz kimlik degil"
    inputs = ROOT / "data/bench_f/inputs"
    costed = []
    for i in ids:
        c, ok = case_cost(inputs / i)
        costed.append((c, i, ok))
    load = [0.0] * a.jobs
    shards = [[] for _ in range(a.jobs)]
    for c, i, ok in sorted(costed, key=lambda t: (-t[0], t[1])):
        k = min(range(a.jobs), key=lambda j: (load[j], j))
        shards[k].append((i, ok))
        load[k] += c
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = {"holdout_ids_sha256": sha256(ids_file), "n_cases": len(ids), "n_jobs": a.jobs, "seeds": list(SEEDS),
            "n_with_input": sum(1 for _, _, ok in costed if ok), "n_no_input": sum(1 for _, _, ok in costed if not ok),
            "cost_model": "22.2 + 0.169*rec_atoms/1000 + 0.542*box_vol_A3/1000 (s, dizustu vekili); girdisiz 3",
            "shards": []}
    for k, sh in enumerate(shards):
        names = sorted(i for i, _ in sh)
        f = out / f"shard_{k}.txt"
        f.write_text("\n".join(names) + "\n", encoding="utf-8", newline="\n")
        plan["shards"].append({"shard": k, "n_cases": len(names), "n_with_input": sum(1 for _, ok in sh if ok),
                               "n_runs_with_input": 3 * sum(1 for _, ok in sh if ok),
                               "est_cost_s_per_seed": round(load[k], 1), "sha256": sha256(f)})
    assert sorted(i for sh in shards for i, _ in sh) == sorted(ids), "dagitim vakalari eksik ya da fazla"
    (out / "PLAN.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    for s in plan["shards"]:
        print(s)
    print("maliyet en cok / en az:", round(max(load), 1), round(min(load), 1))


if __name__ == "__main__":
    main()
