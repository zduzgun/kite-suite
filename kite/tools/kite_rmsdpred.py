"""Öğrenilmiş poz kalitesi sınaması: RMSD-Pred ile KITE ve Vina pozlarının yeniden sıralanması (tune; kullanıcı onayı 06.10.2026).

Model: RMSD-Pred (Sim ve Lee, JCIM 2026, 10.1021/acs.jcim.5c02591; Apache-2.0), depo commit e2a82c99, ayrı ortam
~/kite_wsl/rp_venv (tools/wsl/setup_rmsdpred.sh). Ağırlıklar: deponun "random" bölmesi (PDBbind v2020 genel küme), üç
tohumun ortalaması, GPU (CUDA) üzerinde; sınıflandırma çıktısı P(RMSD > 2 Å), regresyon çıktısı tahmini RMSD. PoseBusters yalnız 2021 ve
sonrası kompleksleri içerir (PDBbind v2020'de yok): tarih bakımından temiz; protein ailesi benzerliği denetlenmez
(yorumda sınır olarak yazılır).
Pozlar (koşu yapılmaz, var olan dosyalar): vaka-tohum başına K3 (motor A) KITE pozları (en çok 9, dosya sırası) ve R05
Vina havuzunun ilk 5 pozu. Her poz evalkit eşlemesiyle sorgu ağır atom sırasına çevrilir ve sorgu molekülünün (H'siz)
konformeri olarak SDF'e yazılır. Reseptör: receptor.pdbqt'den H (HD, HS, H) atomları atılmış PDB.
Kurallar (koşudan önce dondurulur): Q0 motor A sırası (K3 ilk poz); Q1 9 KITE pozunda en küçük P(>2 Å); Q2 14 pozluk
havuzda (KITE ve Vina) en küçük P(>2 Å) (BİRİNCİL); Q3 14 pozda en küçük tahmini RMSD. Eşitlikte havuz sırası (KITE
1-9, sonra Vina 1-5). Skorlanamayan poz havuzdan düşer; havuz boşsa vaka-tohum başarısız (paydada).
Ölçüt: top-1 başarısı (RMSD <= 2 Å), 372 vaka-tohum. Karşılaştırmalar: Vina top-1 (R05 havuzu ilk poz) ve Q0; vaka
başına tohum ortalaması farkı, vakalar üzerinde bootstrap %95 GA (kite_dev BOOT_N, BOOT_SEED). Eşik ve otomatik karar
yok; "Vina'yı anlamlı geçer" ifadesi yalnız Q2 eksi Vina GA alt sınırı > 0 ise kullanılır. Test ve val reddedilir.

  freeze --out artifacts           run --study <s>           analyze --study <s>
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_dev as KD  # noqa: E402
from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402

SEEDS = (20260926, 20260927, 20260928)
K3_STUDY = ROOT / "artifacts/20261004T202817Z_k3"
N_KITE, N_VINA = 9, 5
SUCCESS_A = 2.0
RP_PY = Path.home() / "kite_wsl/rp_venv/bin/python"
RP_SRC = Path.home() / "kite_wsl/vendor/RMSD-Pred"
RP_COMMIT = "e2a82c99ef946a684458034211042516e018f15e"
WEIGHTS = {
    "random_cls_seed0.pth": "938f4453180d49bb71e74fe69ce5121e65fc5db5482f4f44230a49c548170a5b",
    "random_cls_seed1.pth": "5b04f4a9648e8e8b02d6bc115bf84666d6e44c3b77f2ad49885133f13c2bf6bd",
    "random_cls_seed2.pth": "1c2a68b59e52251d163a0393bab8cb141e69d5f18e6316c00d156a59611ac366",
    "random_reg_seed0.pth": "11c1776580229fb883c69f21cc126d468d6e65baac353bb4878f2c20b525455e",
    "random_reg_seed1.pth": "249bbf1523363486af6960682715cd1c464d386c02bdbae0c91428414af05c46",
    "random_reg_seed2.pth": "5c825e21211f249e01dfeca815bc8be7ad07b22e153e80b60cd9151fa1ea504c",
}
DEVICE = "cuda"
RULES = ("Q0", "Q1", "Q2", "Q3")
PRIMARY = "Q2"
H_TYPES = {"H", "HD", "HS"}
AD_ELEMENT = {"A": "C", "OA": "O", "NA": "N", "SA": "S", "N": "N", "C": "C", "S": "S", "P": "P"}


def weight_dir():
    return RP_SRC / "src/rmsdpred/weight/random"


def receptor_pdb(pdbqt, out):
    """receptor.pdbqt -> H'siz PDB (koordinat sütunları aynı; element sütunu AD tipinden)."""
    lines = []
    for l in Path(pdbqt).read_text(encoding="utf-8").splitlines():
        if not l.startswith(("ATOM", "HETATM")):
            continue
        ad = l[77:].strip() or l.split()[-1]
        if ad in H_TYPES:
            continue
        el = AD_ELEMENT.get(ad, ad).upper()
        lines.append(f"{l[:54]:<54}{'  1.00  0.00':<22}{el:>2}")
    lines.append("END")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def heavy_mol(ctx):
    from rdkit import Chem
    m = Chem.RemoveHs(ctx.mol)
    sym_q = [ctx.mol.GetAtomWithIdx(i).GetSymbol() for i in ctx.heavy]
    if m.GetNumAtoms() != len(ctx.heavy) or [a.GetSymbol() for a in m.GetAtoms()] != sym_q:
        raise ValueError("H'siz sorgu molekülü ağır atom sırasıyla uyuşmuyor")
    return m


def block_xyz(ctx, block):
    atoms = evalkit.pdbqt_atoms(block)
    if len(atoms) != len(ctx.in_atoms):
        raise ValueError("poz atom sayısı girdiden farklı")
    return np.array([evalkit.xyz_of(atoms[i]) for i in ctx.heavy_pos])


def write_sdf(mol, xyz_list, names, path):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    w = Chem.SDWriter(str(path))
    for xyz, name in zip(xyz_list, names):
        m = Chem.Mol(mol)
        conf = m.GetConformer()
        for i, (x, y, z) in enumerate(xyz):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        m.SetProp("_Name", name)
        w.write(m)
    w.close()
    return path


def score(rec_pdb, sdf, tsv):
    wd = weight_dir()
    cls = [str(wd / f"random_cls_seed{k}.pth") for k in range(3)]
    reg = [str(wd / f"random_reg_seed{k}.pth") for k in range(3)]
    cmd = [str(RP_PY), "-m", "rmsdpred.inference", "-r", str(rec_pdb), "-l", str(sdf), "-o", str(tsv),
           "--device", DEVICE, "--ncpu", "4", "--batch_size", "64", "--reg_weight", *reg, "--cls_weight", *cls]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rmsdpred rc {p.returncode}: {p.stderr[-800:]}")
    rows = [l.split("\t") for l in Path(tsv).read_text(encoding="utf-8").splitlines()]
    head, body = rows[0], rows[1:]
    i_r, i_p = head.index("pRMSD"), head.index("Is_Above_2A")
    num = lambda s: float("nan") if s == "NaN" else float(s)
    return [(num(r[i_r]), num(r[i_p])) for r in body]


def case_job(ident, seeds, study, vina_texts=None):
    evalkit.refuse_locked(ident)
    case = evalkit.load_case(ident)
    ctx = evalkit.Context(case)
    if vina_texts is None:
        vina_texts = KD._vina_texts([ident], seeds)
    d = Path(study) / "runs" / ident
    d.mkdir(parents=True, exist_ok=True)
    recs, xyz_all, names, owner = [], [], [], []
    mol = heavy_mol(ctx)
    for s in seeds:
        rec = dict(id=ident, seed=int(s), poses=[])
        try:
            kt = (K3_STUDY / "runs" / ident / f"s{s}" / "poses.pdbqt").read_text(encoding="utf-8")
            kblocks = evalkit.pdbqt_models(kt)[:N_KITE]
            krms = [q["rmsd_A"] for q in evalkit.poses_rmsd(kt, ctx)][:N_KITE]
        except Exception:  # noqa: BLE001  (K3'te de başarısız: KITE pozu yok)
            kblocks, krms = [], []
            rec["kite_error"] = traceback.format_exc()[-500:]
        vt = vina_texts[(ident, s)]
        vblocks = evalkit.pdbqt_models(vt)[:N_VINA]
        vrms = [q["rmsd_A"] for q in evalkit.poses_rmsd(vt, ctx)][:N_VINA]
        for src, blocks, rms in (("kite", kblocks, krms), ("vina", vblocks, vrms)):
            for k, (blk, r) in enumerate(zip(blocks, rms)):
                rec["poses"].append(dict(src=src, rank=k + 1, rmsd=float(r)))
                xyz_all.append(block_xyz(ctx, blk))
                names.append(f"s{s}_{src}_{k + 1}")
                owner.append((len(recs), len(rec["poses"]) - 1))
        recs.append(rec)
    t0 = time.perf_counter()
    try:
        rec_pdb = receptor_pdb(case["receptor"], d / "receptor_noH.pdb")
        sdf = write_sdf(mol, xyz_all, names, d / "poses.sdf")
        out = score(rec_pdb, sdf, d / "rmsdpred.tsv")
        if len(out) != len(names):
            raise RuntimeError(f"skor sayısı {len(out)} poz sayısı {len(names)}")
        for (ri, pi), (prmsd, pab) in zip(owner, out):
            recs[ri]["poses"][pi].update(prmsd=prmsd, p_above=pab)
        for r in recs:
            r["status"] = "ok"
    except Exception:  # noqa: BLE001  (paydada başarısız)
        for r in recs:
            r.update(status="error", error=traceback.format_exc()[-1500:])
    wall = time.perf_counter() - t0
    for r in recs:
        r["score_wall_s"] = wall
    return recs


def _ok(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def pick(poses, rule):
    """Seçilen pozun RMSD'si ya da None (havuz boş). poses havuz sırasında (KITE 1-9, Vina 1-5)."""
    if rule == "Q0":
        k = [q for q in poses if q["src"] == "kite" and q["rank"] == 1]
        return k[0]["rmsd"] if k else None
    if rule in ("Q1", "Q2"):
        c = [i for i, q in enumerate(poses) if _ok(q.get("p_above")) and (rule == "Q2" or q["src"] == "kite")]
        key = "p_above"
    elif rule == "Q3":
        c = [i for i, q in enumerate(poses) if _ok(q.get("prmsd"))]
        key = "prmsd"
    else:
        raise ValueError(rule)
    if not c:
        return None
    return poses[min(c, key=lambda i: (poses[i][key], i))]["rmsd"]


def freeze(out):
    from kite_dock import git_state
    head, dirty = git_state()
    if dirty is not False:
        raise RuntimeError("temiz git ağacı gerekir")
    if not RP_PY.exists():
        raise RuntimeError("rp_venv yok (tools/wsl/setup_rmsdpred.sh)")
    got = subprocess.run(["git", "-C", str(RP_SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if got != RP_COMMIT:
        raise RuntimeError(f"RMSD-Pred commit {got} beklenen {RP_COMMIT}")
    for f, h in WEIGHTS.items():
        if evalkit.sha256(weight_dir() / f) != h:
            raise RuntimeError(f"ağırlık SHA256 uyuşmuyor: {f}")
    gpu = subprocess.run([str(RP_PY), "-c", "import torch; assert torch.cuda.is_available(); "
                          "print(torch.__version__, torch.cuda.get_device_name(0))"], capture_output=True, text=True)
    if gpu.returncode != 0:
        raise RuntimeError(f"rp_venv'de CUDA yok: {gpu.stderr[-300:]}")
    freeze_txt = subprocess.run([str(RP_PY), "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    study = KD.new_study(out, "rmsdpred_tune")
    KD._write(study / "protocol_freeze.json", dict(
        kind="rmsdpred_tune", ids=evalkit.load_ids("tune"), seeds=list(SEEDS), n_kite=N_KITE, n_vina=N_VINA,
        rules=list(RULES), primary=PRIMARY, success_A=SUCCESS_A, rmsdpred_commit=RP_COMMIT, weights_sha256=WEIGHTS,
        rp_venv_freeze=freeze_txt.splitlines(), device=DEVICE, gpu=gpu.stdout.strip(), k3_study=KD._rel(K3_STUDY),
        pool_archive_sha256=evalkit.sha256(KD.POOL_ARCHIVE), tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]),
        boot_n=KD.BOOT_N, boot_seed=KD.BOOT_SEED, doc=__doc__,
        identity=dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                      versions=KD._versions(), git_head=head, git_dirty=dirty)))
    return study


def run(study):
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    if fz["identity"]["tool_sha256"] != evalkit.sha256(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadakiyle uyuşmuyor")
    for f, h in fz["weights_sha256"].items():
        if evalkit.sha256(weight_dir() / f) != h:
            raise RuntimeError(f"ağırlık SHA256 uyuşmuyor: {f}")
    res = study / "results.jsonl"
    done = {r["id"] for r in KD._read_jsonl(res)}
    ids = [i for i in fz["ids"] if i not in done]
    print(f"{len(done)} vaka tamam, {len(ids)} kaldı", flush=True)
    texts = KD._vina_texts(ids, fz["seeds"]) if ids else {}
    for n, i in enumerate(ids, 1):
        try:
            rows = case_job(i, fz["seeds"], study, {k: v for k, v in texts.items() if k[0] == i})
        except Exception:  # noqa: BLE001  (vaka hazırlanamadı: tüm tohumlar paydada başarısız)
            err = traceback.format_exc()[-1500:]
            rows = [dict(id=i, seed=int(s), poses=[], status="error", error=err) for s in fz["seeds"]]
        with open(res, "a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        if n % 10 == 0:
            print(f"[{n}/{len(ids)}] {i}: {[r['status'] for r in rows]}", flush=True)


def summarize(keys, rows, boot_n, boot_seed):
    """rows[(id, seed)]: kayıt. Dönüş: kural başarıları, Vina, tavanlar ve vaka eşlemeli farklar."""
    ids = list(dict.fromkeys(k[0] for k in keys))
    seeds = list(dict.fromkeys(k[1] for k in keys))
    ok = lambda r: r is not None and r <= SUCCESS_A

    def hit(k, rule):
        rec = rows.get(k)
        if rule == "vina":
            v = [q for q in (rec or {}).get("poses", []) if q["src"] == "vina" and q["rank"] == 1]
            return bool(v) and ok(v[0]["rmsd"])
        if rule in ("oracle9", "oracle14"):
            ps = [q for q in (rec or {}).get("poses", []) if rule == "oracle14" or q["src"] == "kite"]
            return any(ok(q["rmsd"]) for q in ps)
        if rec is None or rec.get("status") != "ok":
            return False
        return ok(pick(rec["poses"], rule))

    names = (*RULES, "vina", "oracle9", "oracle14")
    A = {r: np.array([[hit((i, s), r) for s in seeds] for i in ids]) for r in names}
    out = dict(n_case_seeds=len(keys), top1={r: float(A[r].mean()) for r in names}, paired={})
    for a, b in ((PRIMARY, "vina"), (PRIMARY, "Q0"), ("Q1", "Q0"), ("Q3", "vina")):
        diff = A[a].mean(axis=1) - A[b].mean(axis=1)
        x, y = A[a].ravel(), A[b].ravel()
        out["paired"][f"{a}-{b}"] = dict(diff=float(diff.mean()), ci95=KD._boot_ci(diff, boot_n, boot_seed),
                                         only_a=int((x & ~y).sum()), only_b=int((y & ~x).sum()))
    return out


def analyze(study):
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analiz bir kez yapılır")
    fz = KD._read(study / "protocol_freeze.json")
    rows = {(r["id"], r["seed"]): r for r in KD._read_jsonl(study / "results.jsonl")}
    keys = [(i, s) for i in fz["ids"] for s in fz["seeds"]]
    out = summarize(keys, rows, fz["boot_n"], fz["boot_seed"])
    walls = [rows[(i, fz["seeds"][0])]["score_wall_s"] for i in fz["ids"] if (i, fz["seeds"][0]) in rows]
    out.update(n_missing=sum(k not in rows for k in keys),
               n_error=sum(rows.get(k, {}).get("status") != "ok" for k in keys),
               n_unscored_poses=sum(not _ok(q.get("p_above")) for r in rows.values() for q in r.get("poses", [])),
               score_wall_s_per_case=dict(median=float(np.median(walls)) if walls else None,
                                          total=float(np.sum(walls)) if walls else None),
               primary=fz["primary"],
               primary_beats_vina=out["paired"][f"{fz['primary']}-vina"]["ci95"][0] > 0)
    KD._write(study / "analysis.json", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").add_argument("--out", required=True)
    sub.add_parser("run").add_argument("--study", required=True)
    sub.add_parser("analyze").add_argument("--study", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        print(freeze(a.out))
    elif a.cmd == "run":
        run(a.study)
    else:
        print(json.dumps(analyze(a.study), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
