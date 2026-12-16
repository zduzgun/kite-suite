"""Plan 5 Görev 2: PDBbind v2020.R1 sızıntı süzgeci ve katmanlı örnekleme (docs/DESIGN_C.md 3.2, 3.3).

Süzgeç sırası (her atılan kayıt exclusions.jsonl'e id, step, reason ile):
 1. PDB kimliği PoseBusters V1 kimliklerinde (428; büyük/küçük harf duyarsız).
 2. Protein dizisi: PoseBusters proteinlerinin herhangi bir zincirine MMseqs2 easy-search ile özdeşlik >= 0,30 ve
    kapsama >= 0,50 (her iki yönde, --cov-mode 0). Diziler CA atomlarından (ATOM kayıtları), 20 kalıntıdan kısa zincirler atlanır.
 3. Ligand: PoseBusters ligandlarına ECFP4 (Morgan r=2, 2048 bit) Tanimoto >= 0,70.
 4. Ligand kapısı: SDF okunabilir, tek parça, atanmamış stereo yok, 6 <= ağır atom <= 60, peptit değil;
    INDEX notunda "incomplete ligand structure" ya da "covalent" ya da ligand adı "n-mer" (peptit).
 5. Çözünürlük > 3,0 Å (NMR girişleri de dışarı).
Kalan < 2000 ise E_TOO_FEW. Katmanlı örnekleme: ağır atom x dönebilen bağ katmanları, tune oranları, tohum 20261007.
Çıktılar: artifacts/<UTC>_judge_data/ (kept.jsonl, exclusions.jsonl, pilot_ids.txt, full_ids.txt, summary.json);
büyük ara dosyalar (FASTA, MMseqs2 geçici) ~/kite_wsl/judge/<çalışma>/work/.
"""
import argparse
import json
import random
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import kite_judge_common as C  # noqa: E402
from kitedock import evalkit  # noqa: E402
from kitedock.errors import KiteError  # noqa: E402

MMSEQS = Path.home() / "kite_wsl" / "bin" / "mmseqs"
PB_ZIP = ROOT / "data/posebusters_v1/source/posebusters_paper_data.zip"
PB_IDS = ROOT / "data/posebusters_v1/source/posebusters_benchmark_set_ids.txt"
SEQ_ID, COV = 0.30, 0.50          # DESIGN_C 3.2 (seçim; kaynak göstermez, DESIGN_C 9)
TANIMOTO = 0.70                   # DESIGN_C 3.2
HEAVY_MIN, HEAVY_MAX = 6, 60      # DESIGN_C 3.2
RES_MAX = 3.0                     # DESIGN_C 3.2
MIN_KEPT = 2000                   # DESIGN_C 3.2
MIN_CHAIN = 20
NOTES = ("incomplete ligand structure", "covalent")
PEPTIDE_NOTE = re.compile(r"\b\d+-mer\b")   # INDEX ligand adı "(n-mer)": peptit ligand (DESIGN_C 3.2 madde 4 peptit kuralı)
PEPTIDE_SMARTS = "[NX3][CX4H]([*])C(=O)[NX3]"
PEPTIDE_MIN = 3
AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
           MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
HEAVY_BINS = ((6, 20, "h6-20"), (21, 35, "h21-35"), (36, 60, "h36-60"))
ROTB_BINS = ((0, 4, "r0-4"), (5, 9, "r5-9"), (10, 10 ** 9, "r10+"))
STRATA = tuple(f"{h}_{r}" for _, _, h in HEAVY_BINS for _, _, r in ROTB_BINS)


# ---------------- INDEX ve kimlikler ----------------
def parse_index(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        try:
            res = float(tok[1])
        except ValueError:
            res = None
        note = line.split("//", 1)[1].strip().lower() if "//" in line else ""
        out[tok[0].lower()] = dict(resolution=res, year=int(tok[2]), note=note)
    return out


def pb_id_set(ids):
    return {i.split("_")[0].lower() for i in ids}


def step1_reason(ident, pb_ids):
    return "posebusters id" if ident.lower() in pb_ids else None


def pdbbind_ids(root=None):
    root = Path(root or C.PDBBIND) / "P-L"
    return sorted(p.name for p in root.glob("*/*") if p.is_dir())


def pdbbind_dir(ident, root=None):
    root = Path(root or C.PDBBIND) / "P-L"
    hits = [p for p in root.glob(f"*/{ident}") if p.is_dir()]
    if len(hits) != 1:
        raise KiteError("E_PDBBIND_DIR", f"{ident}: {len(hits)} klasör")
    return hits[0]


# ---------------- diziler ----------------
def chain_sequences(pdb_path, min_len=MIN_CHAIN):
    """CA atomlarından zincir dizileri (ATOM kayıtları; altLoc tekrarları bir kez; standart olmayan kalıntı X)."""
    chains, seen = defaultdict(list), set()
    for l in Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not l.startswith("ATOM") or l[12:16].strip() != "CA":
            continue
        key = (l[21], l[22:27])
        if key in seen:
            continue
        seen.add(key)
        chains[l[21]].append(AA3.get(l[17:20].strip(), "X"))
    return [(c, "".join(s)) for c, s in chains.items() if len(s) >= min_len]


def write_fasta(items, path):
    with Path(path).open("w", encoding="utf-8") as f:
        for name, seq in items:
            f.write(f">{name}\n{seq}\n")


def _mmseqs(cmd, work):
    p = subprocess.run([str(MMSEQS)] + [str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode != 0:
        raise KiteError("E_MMSEQS", f"çıkış {p.returncode}: {(p.stderr or p.stdout)[-500:]}")
    return p


def mmseqs_search(query_fa, target_fa, work, min_id=SEQ_ID, cov=COV, threads=None):
    """Hedefe en az bir eşleşmesi olan sorgu kompleks kimlikleri (sorgu adı <id>_<zincir>)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if Path(query_fa).stat().st_size == 0:
        raise KiteError("E_MMSEQS", "sorgu FASTA boş")
    out = work / "search.m8"
    _mmseqs(["easy-search", query_fa, target_fa, out, work / "tmp", "--min-seq-id", str(min_id), "-c", str(cov),
             "--cov-mode", "0", "--threads", str(threads or _cpus())], work)
    hits = set()
    for l in out.read_text(encoding="utf-8").splitlines():
        if l.strip():
            hits.add(l.split("\t")[0].split("_", 1)[0])
    return hits


def mmseqs_cluster(fa, work, min_id=SEQ_ID, cov=COV, threads=None):
    """easy-cluster: üye -> temsilci."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    _mmseqs(["easy-cluster", fa, work / "clu", work / "tmp", "--min-seq-id", str(min_id), "-c", str(cov),
             "--cov-mode", "0", "--threads", str(threads or _cpus())], work)
    out = {}
    for l in (work / "clu_cluster.tsv").read_text(encoding="utf-8").splitlines():
        if l.strip():
            rep, mem = l.split("\t")[:2]
            out[mem] = rep
    return out


def complex_groups(chain_cluster):
    """Bir zinciri aynı kümede olan kompleksler aynı grup (birleşik bileşen); grup numaraları 0..n-1, kimlik sırasıyla."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for member, rep in chain_cluster.items():
        a, b = find("c:" + member.split("_", 1)[0]), find("k:" + rep)
        if a != b:
            parent[a] = b
    ids = sorted({m.split("_", 1)[0] for m in chain_cluster})
    roots, out = {}, {}
    for i in ids:
        r = find("c:" + i)
        out[i] = roots.setdefault(r, len(roots))
    return out


def _cpus():
    import os
    return os.cpu_count() or 1


# ---------------- ligand ----------------
def fp_generator():
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprint(gen, mol):
    """ECFP4 ağır atom grafiği üzerinde (H'ler çıkarılır; standart Morgan kullanımı)."""
    from rdkit import Chem
    return gen.GetFingerprint(Chem.RemoveHs(mol))


def tanimoto_max(fp, fps):
    from rdkit import DataStructs
    return max(DataStructs.BulkTanimotoSimilarity(fp, fps)) if fps else 0.0


def read_ligand(sdf):
    from rdkit import Chem
    try:
        with Path(sdf).open("rb") as f:
            recs = [m for m in Chem.ForwardSDMolSupplier(f, removeHs=False, sanitize=True)]
    except Exception:  # noqa: BLE001
        return None
    return recs[0] if recs and recs[0] is not None else None


def ligand_gate(sdf, mol=None):
    """(geçti, neden). DESIGN_C 3.2 madde 4 (INDEX notu hariç; o filter_all'da)."""
    from rdkit import Chem
    mol = mol if mol is not None else read_ligand(sdf)
    if mol is None:
        return False, "unreadable"
    n_frag = len(Chem.GetMolFrags(mol))
    if n_frag != 1:
        return False, f"fragments {n_frag}"
    heavy = Chem.RemoveHs(mol)
    Chem.AssignStereochemistryFrom3D(heavy)
    un = [c for c in Chem.FindMolChiralCenters(heavy, includeUnassigned=True, useLegacyImplementation=False) if c[1] == "?"]
    if un:
        return False, f"unassigned_stereo {un}"
    n = heavy.GetNumHeavyAtoms()
    if not HEAVY_MIN <= n <= HEAVY_MAX:
        return False, f"heavy_atoms {n}"
    if len(heavy.GetSubstructMatches(Chem.MolFromSmarts(PEPTIDE_SMARTS))) >= PEPTIDE_MIN:
        return False, "peptide"
    return True, ""


def ligand_descriptors(mol):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    heavy = Chem.RemoveHs(mol)
    return dict(heavy=heavy.GetNumHeavyAtoms(), rotb=int(rdMolDescriptors.CalcNumRotatableBonds(heavy)))


def stratum(heavy, rotb):
    h = next(n for lo, hi, n in HEAVY_BINS if lo <= heavy <= hi)
    r = next(n for lo, hi, n in ROTB_BINS if lo <= rotb <= hi)
    return f"{h}_{r}"


def tune_strata_fractions():
    cnt = Counter()
    for i in evalkit.load_ids("tune"):
        d = ligand_descriptors(read_ligand(evalkit.CASES / i / "query.sdf"))
        cnt[stratum(d["heavy"], d["rotb"])] += 1
    n = sum(cnt.values())
    return {k: cnt.get(k, 0) / n for k in STRATA}


def sample(kept, n, seed, frac):
    """Katman payları frac ile orantılı (en büyük artık), katman kapasitesi aşılırsa eksik öbür katmanlara pay sırasıyla;
    katman içi seçim random.Random(seed).sample (sıralı kimlikler). Döndürülen liste sıralıdır."""
    by = defaultdict(list)
    for r in kept:
        by[r["stratum"]].append(r["id"])
    for k in by:
        by[k].sort()
    total = sum(len(v) for v in by.values())
    n = min(n, total)
    keys = sorted(by, key=lambda k: (-frac.get(k, 0.0), k))
    raw = {k: n * frac.get(k, 0.0) for k in keys}
    want = {k: int(raw[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(raw[k] - want[k]), k))[: n - sum(want.values())]:
        want[k] += 1
    take = {k: min(want[k], len(by[k])) for k in keys}
    short = n - sum(take.values())
    for k in keys:
        if short <= 0:
            break
        add = min(short, len(by[k]) - take[k])
        take[k] += add
        short -= add
    rng = random.Random(seed)
    out = []
    for k in keys:
        out += rng.sample(by[k], take[k])
    return sorted(out)


def index_note_reason(note):
    """INDEX notundan dışlama nedeni: listedeki not ya da ligand adı "n-mer" (peptit); yoksa None."""
    return next((n for n in NOTES if n in note), None) or ("peptide n-mer" if PEPTIDE_NOTE.search(note) else None)


def exclusion(ident, step, reason):
    return dict(id=ident, step=step, reason=reason)


# ---------------- PoseBusters kaynakları ----------------
def pb_sources(work):
    """Zip'ten 428 PoseBusters proteini ve ligandı work/pb/ altına (yalnız sızıntı süzgeci için; skor yok)."""
    ids = PB_IDS.read_text(encoding="utf-8").split()
    d = Path(work) / "pb"
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(PB_ZIP) as z:
        for i in ids:
            for suf in ("protein.pdb", "ligand.sdf"):
                p = d / f"{i}_{suf}"
                if not p.exists():
                    p.write_bytes(z.read(f"posebusters_benchmark_set/{i}/{i}_{suf}"))
    return ids, d


# ---------------- çalışma ----------------
def _identity():
    from kite_dock import git_state
    import kite_dev as KD
    head, dirty = git_state()
    v = subprocess.run([str(MMSEQS), "version"], capture_output=True, text=True).stdout.strip()
    return dict(tool_sha256=evalkit.sha256(Path(__file__).resolve()), common_sha256=evalkit.sha256(ROOT / "tools/kite_judge_common.py"),
                versions=KD._versions(), mmseqs_version=v, mmseqs_sha256=evalkit.sha256(MMSEQS), git_head=head, git_dirty=dirty)


def freeze(name="data", n_pilot=500):
    study = C.new_study(name)
    fz = dict(kind="judge_data", created_utc=datetime.now(timezone.utc).isoformat(), identity=_identity(),
              seq_id=SEQ_ID, cov=COV, cov_mode=0, tanimoto=TANIMOTO, heavy=[HEAVY_MIN, HEAVY_MAX], res_max=RES_MAX,
              min_kept=MIN_KEPT, min_chain=MIN_CHAIN, notes=list(NOTES), peptide=dict(smarts=PEPTIDE_SMARTS, min=PEPTIDE_MIN),
              strata=list(STRATA), n_pilot=n_pilot, sample_seed=C.SAMPLE_SEED,
              pb_ids_sha256=evalkit.sha256(PB_IDS), pb_zip_sha256=evalkit.sha256(PB_ZIP), n_pb_ids=len(PB_IDS.read_text().split()),
              pdbbind=C.extract_pdbbind(), tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]),
              rules="DESIGN_C 3.2 sırası; her atılan kayıt exclusions.jsonl; kalan < min_kept ise dur; pilot tam kümenin alt kümesi")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def run(study, threads=None):
    study = Path(study).resolve()
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if fz["identity"]["tool_sha256"] != evalkit.sha256(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    if (study / "kept.jsonl").exists():
        raise RuntimeError("kept.jsonl var; run bir kez")
    work = C.judge_dir(study) / "work"
    work.mkdir(parents=True, exist_ok=True)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.warning")       # "tagged as 2D" uyarıları (19 bin ligand) günlüğü boğuyor
    t0 = time.perf_counter()
    log = lambda *a: print(f"[{time.perf_counter() - t0:7.0f}s]", *a, flush=True)
    index = parse_index(C.PDBBIND / "index" / "INDEX_general_PL.2020R1.lst")
    ids = pdbbind_ids()
    pb_ids, pb_dir = pb_sources(work)
    pbset = pb_id_set(pb_ids)
    excl, alive = [], []
    for i in ids:
        r = step1_reason(i, pbset)
        (excl.append(exclusion(i, 1, r)) if r else alive.append(i))
    log("adım 1", len(alive))
    # adım 2: diziler
    pb_items = [(f"{i}_{c}", s) for i in pb_ids for c, s in chain_sequences(pb_dir / f"{i}_protein.pdb")]
    write_fasta(pb_items, work / "pb.fa")
    q_items = []
    for i in alive:
        q_items += [(f"{i}_{c}", s) for c, s in chain_sequences(pdbbind_dir(i) / f"{i}_protein.pdb")]
    write_fasta(q_items, work / "pdbbind.fa")
    hits = mmseqs_search(work / "pdbbind.fa", work / "pb.fa", work / "search", threads=threads)
    alive2 = []
    for i in alive:
        (excl.append(exclusion(i, 2, "seq_identity")) if i in hits else alive2.append(i))
    log("adım 2", len(alive2), "zincir", len(q_items))
    # adım 3: ligand benzerliği
    gen = fp_generator()
    pb_fps = []
    for i in pb_ids:
        m = read_ligand(pb_dir / f"{i}_ligand.sdf")
        if m is not None:
            pb_fps.append(fingerprint(gen, m))
    mols, alive3 = {}, []
    for i in alive2:
        m = read_ligand(pdbbind_dir(i) / f"{i}_ligand.sdf")
        mols[i] = m
        if m is not None and tanimoto_max(fingerprint(gen, m), pb_fps) >= TANIMOTO:
            excl.append(exclusion(i, 3, "ligand_similarity"))
        else:
            alive3.append(i)
    log("adım 3", len(alive3), "pb ligand", len(pb_fps))
    # adım 4: ligand kapısı ve INDEX notu
    alive4, desc = [], {}
    for i in alive3:
        note = index.get(i, {}).get("note", "")
        bad = index_note_reason(note)
        if bad:
            excl.append(exclusion(i, 4, f"index_note {bad}"))
            continue
        ok, why = ligand_gate(None, mols[i])
        if not ok:
            excl.append(exclusion(i, 4, why))
            continue
        desc[i] = ligand_descriptors(mols[i])
        alive4.append(i)
    log("adım 4", len(alive4))
    # adım 5: çözünürlük
    kept = []
    for i in alive4:
        e = index.get(i)
        res = e["resolution"] if e else None
        if e is None:
            excl.append(exclusion(i, 5, "no_index_entry"))
        elif res is None or res > RES_MAX:
            excl.append(exclusion(i, 5, f"resolution {res}"))
        else:
            kept.append(dict(id=i, resolution=res, year=e["year"], **desc[i], stratum=stratum(desc[i]["heavy"], desc[i]["rotb"])))
    log("adım 5", len(kept))
    C.write_jsonl(study / "exclusions.jsonl", excl)
    if len(kept) < MIN_KEPT:
        C.write_jsonl(study / "kept.jsonl", kept)
        raise KiteError("E_TOO_FEW", f"kalan {len(kept)} < {MIN_KEPT}")
    # gruplar (yalnız kalanlar)
    keep_set = {r["id"] for r in kept}
    write_fasta([q for q in q_items if q[0].split("_", 1)[0] in keep_set], work / "kept.fa")
    clu = mmseqs_cluster(work / "kept.fa", work / "cluster", threads=threads)
    groups = complex_groups(clu)
    for r in kept:
        r["group"] = groups.get(r["id"], -1)
    log("kümeleme", len(set(groups.values())))
    C.write_jsonl(study / "kept.jsonl", kept)
    frac = tune_strata_fractions()
    pilot = sample(kept, fz["n_pilot"], fz["sample_seed"], frac)
    (study / "pilot_ids.txt").write_text("\n".join(pilot) + "\n", encoding="utf-8")
    (study / "full_ids.txt").write_text("\n".join(r["id"] for r in kept) + "\n", encoding="utf-8")
    (study / "tune_strata.json").write_text(json.dumps(frac, indent=1), encoding="utf-8")
    (study / "run.json").write_text(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), n_chains=len(q_items),
                                                      n_pb_chains=len(pb_items), n_pb_fps=len(pb_fps)), indent=1), encoding="utf-8")
    log("bitti; pilot", len(pilot))


def analyze(study):
    study = Path(study).resolve()
    if (study / "summary.json").exists():
        raise RuntimeError("summary.json var; analiz bir kez")
    kept = C.read_jsonl(study / "kept.jsonl")
    excl = C.read_jsonl(study / "exclusions.jsonl")
    pilot = set((study / "pilot_ids.txt").read_text(encoding="utf-8").split())
    frac = json.loads((study / "tune_strata.json").read_text(encoding="utf-8"))
    steps = Counter(e["step"] for e in excl)
    reasons = Counter((e["step"], e["reason"].split(" ")[0]) for e in excl)
    kc, pc = Counter(r["stratum"] for r in kept), Counter(r["stratum"] for r in kept if r["id"] in pilot)
    out = dict(n_pdbbind=len(kept) + len(excl), n_kept=len(kept), excluded_by_step={str(k): v for k, v in sorted(steps.items())},
               reasons={f"{s}:{r}": n for (s, r), n in sorted(reasons.items())},
               strata={k: dict(tune=round(frac[k], 4), kept=kc.get(k, 0), kept_frac=round(kc.get(k, 0) / len(kept), 4),
                               pilot=pc.get(k, 0)) for k in STRATA},
               n_groups=len({r["group"] for r in kept}), n_pilot=len(pilot),
               largest_groups=[n for _, n in Counter(r["group"] for r in kept).most_common(5)],
               run=json.loads((study / "run.json").read_text(encoding="utf-8")))
    (study / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", default="data"); f.add_argument("--n-pilot", type=int, default=500)
    r = sub.add_parser("run"); r.add_argument("--study", required=True); r.add_argument("--threads", type=int, default=None)
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.name, ns.n_pilot)
    elif ns.cmd == "run":
        run(ns.study, ns.threads)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
