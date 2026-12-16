"""Plan 4 Görev 1: PDBbind v2020.R1 eğitim kümesi ve BENCH_F'e karşı sızıntı süzgeci (prep_venv).

Dizi, parmak izi ve INDEX okuma işlevleri kite-judge 2.0.0 `tools/kite_judge_data.py`'den aynen alınır (BENCH_F
seçiminin `select.py` stage_strata adımı aynı işlevleri kullandı): zincir dizileri CA atomlarından (20 kalıntıdan
kısa zincir yok), ECFP4 Morgan r=2 2048 bit ağır atom grafında, ligand SDF'den (sanitize). Sıra:
 1. PDB kimliği BENCH_F seçiminde (1515 kayıt; 1512 vakanın üst kümesi).
 2. INDEX: çözünürlük > 2,5 Å ya da sayı değil (NMR); notta "incomplete ligand structure" ya da "covalent";
    ligand adı "n-mer" (peptit).
 3. Ligand (DESIGN_F bölüm 3 eşikleri): SDF okunamaz, çok parçalı, ağır atom > 85, molekül ağırlığı 200-800 dışı,
    C/H/N/O/S/P/F/Cl/Br/I dışı element, peptit SMARTS (kite_judge_data, en az 3).
 4. Protein: 20 kalıntıdan uzun zincir yok.
 5. Sızıntı (DESIGN_F katmanları, select.py ile aynı MMseqs2 çağrısı): sorgu BENCH_F cep zinciri dizileri, hedef
    adayların bütün zincirleri, `easy-search --min-seq-id 0.0 -c 0.5 --cov-mode 0`; aday başına en yüksek kimlik;
    aday ligandına en yakın BENCH_F ligandı (`SMILES_stereo`) Tanimoto. Katman "benzer" (kimlik >= 0,30 ve
    Tanimoto >= 0,70) eğitimden çıkarılır (kullanıcı kararı K1).
Çıktı: --out altında candidates.tsv (bütün kimlikler, neden), train_ids.txt, manifest.tsv (prep_cases girdisi),
summary.json; ağır ara dosyalar --work altında.

  train_set.py --pdbbind DIR --out artifacts/<damga>_train_set --work ~/kite2_wsl/work/<damga>_train_set
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVROOT = Path(os.environ.get("ENVROOT", Path.home() / "kite2_wsl"))
CODE = ENVROOT / "package/kite_judge_2.0.0"
for p in (CODE / "src", CODE / "tools"):
    sys.path.insert(0, str(p))

import kite_judge_data as J  # noqa: E402

J.MMSEQS = ENVROOT / "bin/mmseqs-18-8cc5c/bin/mmseqs"
BENCH_SELECTED = ROOT / "data/bench_f/selection/selected.jsonl"
RES_MAX = 2.5
HEAVY_MAX = 85
MW_RANGE = (200.0, 800.0)
ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
SEQ_ID, TANIMOTO = 0.30, 0.70


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stratum(identity: float, tanimoto: float) -> str:
    if identity < SEQ_ID:
        return "new_target"
    return "known_target_new_ligand" if tanimoto < TANIMOTO else "similar"


def ligand_reason(mol, peptide) -> tuple[str | None, dict]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    if mol is None:
        return "ligand: SDF okunamadı", {}
    if len(Chem.GetMolFrags(mol)) != 1:
        return "ligand: çok parçalı", {}
    heavy = Chem.RemoveHs(mol)
    info = dict(heavy_atoms=heavy.GetNumHeavyAtoms(), mw=round(Descriptors.MolWt(heavy), 3))
    if info["heavy_atoms"] > HEAVY_MAX:
        return f"ligand: ağır atom > {HEAVY_MAX}", info
    if not MW_RANGE[0] <= info["mw"] <= MW_RANGE[1]:
        return "ligand: molekül ağırlığı 200-800 dışı", info
    if {a.GetSymbol() for a in heavy.GetAtoms()} - ELEMENTS:
        return "ligand: izinsiz element", info
    if len(heavy.GetSubstructMatches(peptide)) >= J.PEPTIDE_MIN:
        return "ligand: peptit (SMARTS)", info
    return None, info


def main(argv=None) -> int:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pdbbind", required=True, help="P-L/ ve index/ içeren açılmış klasör")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    src, out, work = Path(a.pdbbind), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=True)

    index = J.parse_index(src / "index/INDEX_general_PL.2020R1.lst")
    dirs = {p.name: p for p in sorted((src / "P-L").glob("*/*")) if p.is_dir()}
    bench = [json.loads(l) for l in BENCH_SELECTED.read_text(encoding="utf-8").splitlines() if l.strip()]
    bench_ids = {r["pdb_id"].upper() for r in bench}
    peptide = Chem.MolFromSmarts(J.PEPTIDE_SMARTS)
    gen = J.fp_generator()

    rows, fps, chains = {}, {}, []
    for n, ident in enumerate(sorted(dirs)):
        d, idx = dirs[ident], index.get(ident, {})
        row = dict(id=ident, resolution=idx.get("resolution"), year=idx.get("year"), reason=None)
        note = idx.get("note", "")
        if ident.upper() in bench_ids:
            row["reason"] = "BENCH_F kimliği"
        elif not idx:
            row["reason"] = "INDEX kaydı yok"
        elif row["resolution"] is None or row["resolution"] > RES_MAX:
            row["reason"] = "çözünürlük > 2,5 Å ya da NMR"
        elif any(k in note for k in J.NOTES):
            row["reason"] = "INDEX notu: " + next(k for k in J.NOTES if k in note)
        elif J.PEPTIDE_NOTE.search(note):
            row["reason"] = "INDEX notu: peptit (n-mer)"
        if row["reason"] is None:
            mol = J.read_ligand(d / f"{ident}_ligand.sdf")
            row["reason"], info = ligand_reason(mol, peptide)
            row.update(info)
            if row["reason"] is None:
                fps[ident] = J.fingerprint(gen, mol)
                seqs = J.chain_sequences(d / f"{ident}_protein.pdb")
                if not seqs:
                    row["reason"] = "protein: 20 kalıntıdan uzun zincir yok"
                chains += [(f"pdbbind_{ident}_{c}", s) for c, s in seqs]
        rows[ident] = row
        if n % 2000 == 0:
            print(f"aday {n + 1}/{len(dirs)}", flush=True)

    query, target = work / "bench_f_pockets.fasta", work / "candidates.fasta"
    J.write_fasta([(r["pdb_id"], r["pocket_chain_sequence"]) for r in bench], query)
    J.write_fasta(sorted(chains), target)
    m8 = work / "identity.tsv"
    if not m8.exists():
        J._mmseqs(["easy-search", query, target, m8, work / "tmp", "--min-seq-id", "0.0", "-c", "0.5",
                   "--cov-mode", "0", "--max-seqs", str(len(chains)), "--format-output", "query,target,fident",
                   "--threads", str(a.threads)], work)
    identity = Counter()
    for line in m8.read_text(encoding="utf-8").splitlines():
        if line.strip():
            _q, t, v = line.split("\t")
            ident = t.split("_", 2)[1]
            identity[ident] = max(identity[ident], float(v))
    bench_fps = [J.fingerprint(gen, Chem.MolFromSmiles(r["SMILES_stereo"])) for r in bench]
    for ident, row in rows.items():
        if row["reason"] is not None:
            continue
        row["max_identity"] = round(identity.get(ident, 0.0), 4)
        row["max_tanimoto"] = round(J.tanimoto_max(fps[ident], bench_fps), 4)
        row["stratum"] = stratum(row["max_identity"], row["max_tanimoto"])
        if row["stratum"] == "similar":
            row["reason"] = "sızıntı: benzer (dizi >= 0,30 ve Tanimoto >= 0,70)"

    cols = ("id", "resolution", "year", "heavy_atoms", "mw", "max_identity", "max_tanimoto", "stratum", "reason")
    with (out / "candidates.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for ident in sorted(rows):
            w.writerow(["" if rows[ident].get(c) is None else rows[ident].get(c) for c in cols])
    kept = sorted(i for i, r in rows.items() if r["reason"] is None)
    (out / "train_ids.txt").write_text("".join(f"{i}\n" for i in kept), encoding="utf-8")
    with (out / "manifest.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("id", "protein", "ligand"))
        for i in kept:
            w.writerow((i, dirs[i] / f"{i}_protein.pdb", dirs[i] / f"{i}_ligand.sdf"))
    from rdkit import rdBase
    summary = dict(n_pdbbind=len(rows), n_train=len(kept), n_bench_f_query=len(bench),
                   reasons=dict(Counter(r["reason"] or "eğitimde" for r in rows.values()).most_common()),
                   strata_checked=dict(Counter(r["stratum"] for r in rows.values() if "stratum" in r)),
                   strata_train=dict(Counter(rows[i]["stratum"] for i in kept)),
                   n_candidate_chains=len(chains), thresholds=dict(resolution_max=RES_MAX, heavy_max=HEAVY_MAX,
                   mw=MW_RANGE, elements=sorted(ELEMENTS), seq_id=SEQ_ID, tanimoto=TANIMOTO, coverage=0.5,
                   cov_mode=0, peptide_min=J.PEPTIDE_MIN, notes=list(J.NOTES)),
                   mmseqs=J.MMSEQS.as_posix(), mmseqs_sha256=sha256(J.MMSEQS), rdkit=rdBase.rdkitVersion,
                   sha256={"bench_f_selected": sha256(BENCH_SELECTED), "train_set.py": sha256(__file__),
                           "kite_judge_data.py": sha256(J.__file__), "train_ids.txt": sha256(out / "train_ids.txt"),
                           "candidates.tsv": sha256(out / "candidates.tsv"), "identity.tsv": sha256(m8)})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_pdbbind", "n_train", "reasons", "strata_train")}, indent=1,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
