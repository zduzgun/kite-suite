"""v3 revizyon talimatı 26.10.2026, R1 (sonradan / post hoc): çift bağ E/Z stereokimyasının kristal referansla denetimi.
Seçilmiş top-1 pozlar değiştirilmez, onarılmaz, minimize edilmez; başka aday seçilmez. Yalnız mevcut koordinatlar okunur.

Tanımlar (koşudan önce sabitlendi):
- Uygun bağ: kristal referansın (00_HAM_GIRDILER/<PDB>/kristal_ligand.sdf, RDKit sanitize, ağır atomlar) RDKit
  FindPotentialStereo ile Bond_Double olarak işaretlenen, RDKit'in 3B referanstan stereosunu tanımlı (Specified) saydığı,
  iki atomu da doğrusal (SP) olmayan ve her iki ucunda en az bir ağır komşu bulunan çift bağı. Tanımsız (Unspecified)
  ya da SP atomlu bağlar "referans tanımsız" olarak ayrı kaydedilir. (Düzeltme 26.10.2026: 60 komplekslik denemede
  flagPossible=True, doğrusal azid N=N bağını da almış ve sahte TERS üretmişti; ölçüt talimattaki "referans
  stereokimyası tanımlı" şartına göre daraltıldı, ilk koşu `..._ilk_deneme_azid_hatasi` olarak saklandı.) Referans
  dihedralı (her uçtan en küçük indisli ağır komşu) |phi| <= 60 ise cis, >= 120 ise trans; 60 < |phi| < 120 ise bağ
  "referans belirsiz" sayılır ve denetim dışı kalır (ayrı kaydedilir). Ucunda ağır komşu olmayan bağ ayrı kaydedilir.
- Atom eşlemesi: ağır atomlar (H'ler dondurulmuş değerlendiricideki gibi removeDefiningBondStereo=True ile silinir);
  stereo yok sayılarak bağ mertebeli RDKit alt yapı eşlemesi (sanitize edilmiş poz kopyası); bu olmazsa element ve
  bağlantı grafı, yalnız her uygun bağı pozda da çift bağa düşüren eşlemelerle. Bütün eşlemeler (en çok 20000) denenir
  ve (ters bağ sayısı, belirsiz bağ sayısı) en küçük olan seçilir (RMSD'deki simetri enküçüklemesine benzer). Sınıra
  ulaşılırsa kaydedilir. (Düzeltmeler 26.10.2026: ikinci koşu H silme, üçüncü koşu bağ mertebeli eşleme; ikinci koşuda
  bağ mertebesiz graf, simetrik 21ZF ligandında enol C=C bağını tekli C-C bağına eşleyip ters bir pozu DOGRU saymıştı.)
- Dondurulmuş değerlendiriciyle tutarlılık kapısı: dondurulmuş eşleme poz ve referansın izomerik kanonik SMILES'ının
  aynı olmasını ister; 3B'den algılanan çift bağ stereosu bu SMILES'a girer. Boltz-2'de TERS ya da BELIRSIZ bulunan her
  poz dondurulmuş değerlendirmede E_MAPPING olmalı; dondurulmuş 'graph' sınıfındaki her görev burada TERS ya da BELIRSIZ olmalı.
- Poz bağı: aynı dört atomun pozdaki dihedralı, aynı eşiklerle cis/trans; arada ise "poz belirsiz".
- Poz durumu: UYGUN_DEGIL (referansta uygun bağ yok), DOGRU (bütün uygun bağlar aynı), TERS (en az bir bağ ters),
  BELIRSIZ (ters yok, en az bir bağ poz belirsiz), ESLEME_YOK (graf eşleşmedi), POZ_YOK.
- Yeni sonradan uç noktalar: E/Z koşullu geometrik başarı = özgün RMSD <= 2 Å başarısı ve durum UYGUN_DEGIL ya da DOGRU;
  E/Z koşullu ortak başarı = özgün ortak başarı (RMSD ve PoseBusters) ve aynı koşul. BELIRSIZ ana hesapta başarısız sayılır;
  başarılı sayıldığı seçenek ayrıca verilir. Bütün kollara aynı kural uygulanır; paydalar özgün paydalardır.
- Kollar ve poz kaynakları: Stage A (1512 kompleks, 4536 görev) h0, h1, h2, vina, gnina_pool: havuz (ranked_poses.sdf)
  pozları; h2 ve vina için 01_DOCKED_LIGANDLAR SDF'indeki motor ve motor içi sıra, h0, h1, gnina_pool için havuz satırındaki
  RMSD'nin dondurulmuş RMSD'ye eşitliği (|fark| <= 6e-5) ile bulunur; gnina: 01 SDF'i (GNINA'nın kendi top-1 pozu);
  G_V14: gnina_vina14 seçimi (sıra <= 5 havuz pozu, 6-14 pose_mol ile yeniden kurulmuş poz). Stage B (1478 kompleks, 4434
  görev): boltz2, 01 SDF'i (E/Z süperpozisyondan bağımsızdır; dondurulmuş ve düzeltilmiş (E11) değerlendirme aynı pozu kullanır).
  Ayrıca her görevde bütün havuz pozları ve docking girdisi (query.sdf) denetlenir.
Bootstrap: kompleks içi tohum ortalaması, eşleşik kompleks bootstrap'ı 10000 örnek, tohum 20261025.
Kullanım (WSL, eval_venv):
  python ez_denetimi.py kos     <DOCKING_ALGORITHM_PROJECT kökü> <gnina_vina14 iş klasörü> <iş klasörü> [işçi] [sınır]
  python ez_denetimi.py cozumle <DOCKING_ALGORITHM_PROJECT kökü> <iş klasörü> <çıktı klasörü>"""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODE, ROOT = sys.argv[1], Path(sys.argv[2])
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
K2 = ROOT / "KITE2/artifacts"
G14 = K2 / "20261026T103054Z_gnina_vina14/sonuc/gnina_vina14_gorevler.tsv.gz"
PBV = K2 / "20261026T135218Z_pb_vina14/sonuc/pb_vina14_gorevler.tsv.gz"
B2X2 = K2 / "20261025T210000Z_kite1_revizyon_adim2/sonuc_cozumleme/gorev_2x2_kati.tsv"
POOL = K / "artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv"
CIS, TRANS, MAXM = 60.0, 120.0, 20000
RNG_SEED = 20261025
MOTOR = {"AutoDock Vina": "vina", "KITE": "kite"}      # 01 SDF POZ_URETEN_MOTOR -> havuz KITE_JUDGE_SOURCE


def frozen_rows():
    T = defaultdict(dict)
    for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
        T[(r["pdb_id"], r["tohum"])][r["kol"]] = r
    return T


def sdf_props(path):
    out, lines = {}, Path(path).read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(">") and "<" in line:
            out[line.split("<", 1)[1].split(">", 1)[0]] = lines[i + 1].strip() if i + 1 < len(lines) else ""
    return out


# ---------------- kimya ----------------
def hparams():
    """dondurulmuş değerlendiriciyle aynı: stereo tanımlayan H'ler de silinir (removeDefiningBondStereo=True)"""
    from rdkit import Chem
    ps = Chem.RemoveHsParameters()
    ps.removeDefiningBondStereo = True
    ps.removeWithWedgedBond = True
    return ps


def heavy(m):
    from rdkit import Chem
    m = Chem.Mol(m)
    m.UpdatePropertyCache(strict=False)
    return Chem.RemoveHs(m, hparams(), sanitize=False)


def generic(m):
    from rdkit import Chem
    rw = Chem.RWMol(m)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    g = rw.GetMol()
    g.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(g)
    return g


def dihedral(conf, q):
    from rdkit.Chem import rdMolTransforms
    return abs(rdMolTransforms.GetDihedralDeg(conf, *map(int, q)))


def klass(phi):
    return "cis" if phi <= CIS else ("trans" if phi >= TRANS else "belirsiz")


def ref_bonds(ref):
    """Referansın uygun bağları: [(a, b, c, d, sınıf, phi)], ayrıca referans belirsiz ve ağır komşusuz bağ sayıları."""
    from rdkit import Chem
    conf = ref.GetConformer()
    out, ref_und, no_nb, pot, undef = [], 0, 0, 0, 0
    for si in Chem.FindPotentialStereo(ref, cleanIt=True, flagPossible=True):
        if si.type != Chem.StereoType.Bond_Double:
            continue
        pot += 1
        bd = ref.GetBondWithIdx(si.centeredOn)
        if si.specified != Chem.StereoSpecified.Specified or any(
                a.GetHybridization() == Chem.HybridizationType.SP for a in (bd.GetBeginAtom(), bd.GetEndAtom())):
            undef += 1
            continue
        b, c = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        na = sorted(n.GetIdx() for n in ref.GetAtomWithIdx(b).GetNeighbors() if n.GetIdx() != c and n.GetAtomicNum() > 1)
        nd = sorted(n.GetIdx() for n in ref.GetAtomWithIdx(c).GetNeighbors() if n.GetIdx() != b and n.GetAtomicNum() > 1)
        if not na or not nd:
            no_nb += 1
            continue
        q = (na[0], b, c, nd[0])
        phi = dihedral(conf, q)
        if klass(phi) == "belirsiz":
            ref_und += 1
            continue
        out.append((*q, klass(phi), round(phi, 1)))
    return out, dict(potansiyel=pot, referans_tanimsiz=undef, referans_belirsiz=ref_und, agir_komsusuz=no_nb, uygun=len(out))


class Ref:
    def __init__(self, path):
        from rdkit import Chem
        m = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
        self.ok = m is not None
        if not self.ok:
            return
        self.mol = Chem.RemoveHs(m, hparams())
        self.bonds, self.info = ref_bonds(self.mol)
        self.gen = generic(self.mol)
        self.cache = {}

    def maps(self, pm):
        """pozun ağır atomları -> referans eşlemeleri; yalnız uygun bağ atomlarına izdüşüm, tekilleştirilmiş.
        Önce bağ mertebeli eşleme (sanitize edilmiş poz kopyası); olmazsa genel graf, ama yalnız her uygun bağı pozda
        da çift bağa düşüren eşlemeler (simetrik ligandda çift bağın tekli bağa eşlenmesini önler)."""
        from rdkit import Chem
        key = (tuple(a.GetAtomicNum() for a in pm.GetAtoms()),
               tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType())) for b in pm.GetBonds())))
        if key not in self.cache:
            if pm.GetNumAtoms() != self.mol.GetNumAtoms() or pm.GetNumBonds() != self.mol.GetNumBonds():
                self.cache[key] = (None, False, None)
            else:
                ms, mode = (), "bag_mertebeli"
                try:
                    pc = Chem.Mol(pm)
                    Chem.SanitizeMol(pc)
                    ms = pc.GetSubstructMatches(self.mol, uniquify=False, useChirality=False, maxMatches=MAXM)
                except Exception:  # noqa: BLE001
                    ms = ()
                if not ms:
                    mode = "genel_graf"
                    ms = [m for m in generic(pm).GetSubstructMatches(self.gen, uniquify=False, useChirality=False,
                                                                       maxMatches=MAXM)
                          if all((bd := pm.GetBondBetweenAtoms(m[b], m[c])) is not None
                                 and bd.GetBondType() == Chem.BondType.DOUBLE for _, b, c, _, _, _ in self.bonds)]
                # ms: referans atomu i -> poz atomu ms[k][i]
                atoms = sorted({x for bd in self.bonds for x in bd[:4]})
                proj = sorted({tuple(m[i] for i in atoms) for m in ms})
                self.cache[key] = ([dict(zip(atoms, p)) for p in proj] if ms else None, len(ms) >= MAXM, mode)
        return self.cache[key]

    def status(self, pose):
        if pose is None:
            return dict(durum="POZ_YOK")
        if not self.bonds:
            return dict(durum="UYGUN_DEGIL")
        pm = heavy(pose)
        maps, capped, mode = self.maps(pm)
        if not maps:
            return dict(durum="ESLEME_YOK")
        conf, best = pm.GetConformer(), None
        for mp in maps:
            ters = bel = 0
            for a, b, c, d, cls, _ in self.bonds:
                k = klass(dihedral(conf, (mp[a], mp[b], mp[c], mp[d])))
                ters += k not in (cls, "belirsiz")
                bel += k == "belirsiz"
            if best is None or (ters, bel) < best[:2]:
                best = (ters, bel)
        ters, bel = best
        return dict(durum="TERS" if ters else ("BELIRSIZ" if bel else "DOGRU"), n_uygun=len(self.bonds), n_ters=ters,
                    n_belirsiz=bel, n_esleme=len(maps), sinirli=capped, esleme_turu=mode)


def read_sdf(path, first=True):
    from rdkit import Chem
    if not Path(path).exists():
        return None if first else []
    ms = [m for m in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False) if m is not None]
    return (ms[0] if ms else None) if first else ms


# ---------------- görev ----------------
def run_pdb(arg):
    import logging
    from rdkit import RDLogger, rdBase
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog("rdApp.*")
    pdb, tasks, gwork = arg
    ref = Ref(BF / "00_HAM_GIRDILER" / pdb / "kristal_ligand.sdf")
    head = dict(pdb_id=pdb, rdkit=rdBase.rdkitVersion)
    if not ref.ok:
        return dict(head, referans="OKUNAMADI", gorevler=[])
    head.update(referans="ok", bag=ref.info, bag_ayrinti=[list(b) for b in ref.bonds])
    q = BF / "00_HAM_GIRDILER" / pdb / "docking_girdileri/query.sdf"
    head["query"] = ref.status(read_sdf(q)) if q.exists() else dict(durum="POZ_YOK")
    rows = []
    for t in tasks:
        seed, d = t["seed"], BF / "05_HAM_CIKTILAR" / pdb / t["seed"]
        pool = read_sdf(d / "KITE_VINA_HAVUZ/ranked_poses.sdf", first=False)
        pool = {(m.GetProp("KITE_JUDGE_SOURCE"), int(m.GetProp("KITE_JUDGE_ENGINE_RANK"))): m for m in pool}
        pst = {k: ref.status(m) for k, m in pool.items()}
        row = dict(pdb_id=pdb, seed=seed, havuz=Counter(s["durum"] for s in pst.values()),
                   havuz_ayrinti={f"{k[0]}{k[1]}": s["durum"] for k, s in pst.items()}, kollar={})
        for kol, spec in t["kollar"].items():
            kind = spec[0]
            if kind == "havuz":
                keys = [tuple(x) for x in spec[1]]
                ss = [pst[k] for k in keys if k in pst]
                if not ss:
                    st = dict(durum="POZ_YOK")
                elif len({s["durum"] for s in ss}) == 1:
                    st = dict(ss[0], aday=len(ss))
                else:
                    st = dict(durum="SECIM_BELIRSIZ", adaylar=[s["durum"] for s in ss])
            elif kind == "sdf":
                st = ref.status(read_sdf(BF / spec[1]))
            elif kind == "yeniden":
                ms = {int(m.GetProp("VINA_RANK")): m for m in read_sdf(Path(gwork) / "poz" / f"{pdb}_{seed}.sdf", first=False)}
                st = ref.status(ms.get(spec[1]))
            else:
                st = dict(durum="POZ_YOK")
            row["kollar"][kol] = st
        rows.append(row)
    return dict(head, gorevler=rows)


def plan(gwork):
    T = frozen_rows()
    P = defaultdict(list)
    for r in csv.DictReader(open(POOL, encoding="utf-8"), delimiter="\t"):
        P[(r["pdb_id"], r["seed"])].append(r)
    sel = {(r["pdb_id"], r["seed"]): r for r in csv.DictReader(gzip.open(G14, "rt"), delimiter="\t")}
    jobs = defaultdict(list)
    for key in sorted(T):
        rows = T[key]
        if "h2" not in rows:
            continue
        kollar = {}
        for kol in ("h2", "vina"):
            r = rows[kol]
            if r["ligand_sdf"]:
                pr = sdf_props(BF / r["ligand_sdf"])
                kollar[kol] = ["havuz", [[MOTOR[pr["POZ_URETEN_MOTOR"]], int(pr["MOTOR_ICI_SIRA"])]]]
        for kol in ("h0", "h1", "gnina_pool"):
            r = rows[kol]
            if r["durum"] == "ok" and r["rmsd_A"]:
                v = float(r["rmsd_A"])
                c = [[p["src"], int(p["engine_rank"])] for p in P.get(key, [])
                     if p["rmsd"] not in ("", "nan") and abs(float(p["rmsd"]) - v) <= 6e-5]
                kollar[kol] = ["havuz", c] if c else ["eslesmedi"]
        for kol in ("gnina", "boltz2"):
            if kol in rows and rows[kol]["ligand_sdf"]:
                kollar[kol] = ["sdf", rows[kol]["ligand_sdf"]]
        s = sel.get(key)
        if s and s["gnina_vina14_rank"]:
            k = int(s["gnina_vina14_rank"])
            kollar["G_V14"] = ["havuz", [["vina", k]]] if k <= 5 else ["yeniden", k]
        jobs[key[0]].append(dict(seed=key[1], kollar=kollar))
    return jobs


if MODE == "kos":
    gwork, WORK = Path(sys.argv[3]), Path(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = plan(gwork)
    res = WORK / "ez_satirlari.jsonl"
    done = {json.loads(l)["pdb_id"] for l in open(res)} if res.exists() else set()
    todo = [(p, jobs[p], str(gwork)) for p in sorted(jobs) if p not in done][:limit]
    print(f"plan: {len(jobs)} kompleks, {sum(len(v) for v in jobs.values())} görev; kalan {len(todo)}", flush=True)
    with open(res, "a") as f, ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(run_pdb, todo, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, "kompleks", flush=True)
    print("kos bitti", flush=True)

elif MODE == "cozumle":
    WORK, OUT = Path(sys.argv[3]), Path(sys.argv[4])
    OUT.mkdir(parents=True, exist_ok=True)
    T = frozen_rows()
    R = {d["pdb_id"]: d for d in map(json.loads, open(WORK / "ez_satirlari.jsonl"))}
    EZ = {}
    for d in R.values():
        for g in d["gorevler"]:
            EZ[(g["pdb_id"], g["seed"])] = g
    PBV_ = {(r["pdb_id"], r["seed"]): r for r in csv.DictReader(gzip.open(PBV, "rt"), delimiter="\t") if r["kol"] == "G_V14"}
    B = {(r["pdb_id"], r["tohum"]): r for r in csv.DictReader(open(B2X2, encoding="utf-8"), delimiter="\t")}
    tasksA = sorted(k for k, v in T.items() if "h2" in v)
    assert len(tasksA) == 4536
    tasksB = sorted(k for k in tasksA if T[k]["h2"]["birincil_1478"] == "1")
    assert len(tasksB) == 4434 and set(tasksB) == set(B)

    def ez(t, kol):
        g = EZ.get(t)
        return (g["kollar"].get(kol) or {}).get("durum", "POZ_YOK") if g else "POZ_YOK"

    def base(t, kol):
        """özgün (geometrik, ortak) başarı"""
        if kol == "G_V14":
            r = PBV_[t]
            return r["basari_2A"] == "1", r["ortak_basari"] == "1"
        if kol == "boltz2_E11":
            r = B[t]
            return r["desen"][3] == "1", r["desen"][3] == "1" and r["pb_gecerli"] == "1"
        if kol == "boltz2":
            r = T[t]["boltz2"]
            return r["basari_2A"] == "1", None
        r = T[t][kol]
        return r["basari_2A"] == "1", r["basari_2A"] == "1" and r["pb_gecerli"] == "1"

    ARMS_A = ("h0", "h1", "h2", "vina", "gnina", "gnina_pool", "G_V14")
    ARMS_B = ("h2", "boltz2", "boltz2_E11")
    S = defaultdict(dict)
    unexpected = []
    for stage, tasks, arms in (("A", tasksA, ARMS_A), ("B", tasksB, ARMS_B)):
        for t in tasks:
            for kol in arms:
                st = ez(t, "boltz2" if kol.startswith("boltz2") else kol)
                geo, joint = base(t, kol)
                ok = st in ("UYGUN_DEGIL", "DOGRU")
                okb = ok or st == "BELIRSIZ"
                if geo and st in ("POZ_YOK", "ESLEME_YOK", "SECIM_BELIRSIZ"):
                    unexpected.append([t[0], t[1], kol, st])
                S[(stage, kol)][t] = dict(st=st, geo=geo, geo_ez=geo and ok, geo_ez_b=geo and okb,
                                          joint=joint, joint_ez=None if joint is None else (joint and ok),
                                          joint_ez_b=None if joint is None else (joint and okb))

    def pdbs_of(tasks):
        return sorted({t[0] for t in tasks})

    def cvec(stage, kol, f, tasks):
        by = defaultdict(list)
        for t in tasks:
            by[t[0]].append(S[(stage, kol)][t][f])
        return np.array([np.mean(by[p]) for p in pdbs_of(tasks)], dtype=float)

    def boot(d, n=10000):
        rng = np.random.default_rng(RNG_SEED)
        m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    def comp(stage, a, b, f, tasks):
        d = cvec(stage, a, f, tasks) - cvec(stage, b, f, tasks)
        return dict(fark=round(float(d.mean()), 4), ci95=[round(x, 4) for x in boot(d)])

    ozet = dict(not_="Sonradan (post hoc) E/Z duyarlılığı; seçilmiş pozlar değişmedi.", beklenmeyen=unexpected[:20],
                n_beklenmeyen=len(unexpected))
    # dondurulmuş izomerik-SMILES kapısıyla tutarlılık (Boltz-2, Stage B)
    zt = [t for t in tasksB if S[("B", "boltz2")][t]["st"] in ("TERS", "BELIRSIZ")]
    gr = [t for t in tasksB if T[t]["boltz2"]["kesif_emapping_sinifi"] == "graph"]
    ozet["kapi_dondurulmus_tutarlilik"] = dict(
        boltz_ters_belirsiz=len(zt),
        boltz_ters_belirsiz_ama_dondurulmus_E_MAPPING_degil=[list(t) for t in zt if T[t]["boltz2"]["durum"] != "E_MAPPING"],
        dondurulmus_graph_sinifi=len(gr),
        graph_sinifi_durumlari=dict(Counter(S[("B", "boltz2")][t]["st"] for t in gr)),
        graph_sinifi_ama_ters_belirsiz_degil=[list(t) for t in gr if S[("B", "boltz2")][t]["st"] not in ("TERS", "BELIRSIZ")],
        docking_kollarinda_ters_belirsiz=sum(1 for (st_, k), d in S.items() if not k.startswith("boltz2")
                                             for v in d.values() if v["st"] in ("TERS", "BELIRSIZ")))
    ozet["esleme_turu"] = dict(Counter(s.get("esleme_turu") for d in R.values() for g in d["gorevler"]
                                       for s in g["kollar"].values() if s.get("esleme_turu")))
    # referans kapsamı
    refs = [d for d in R.values()]
    elig = [d for d in refs if d.get("referans") == "ok" and d["bag"]["uygun"] > 0]
    ozet["referans"] = dict(
        kompleks=len(refs), okunamayan=sum(d.get("referans") != "ok" for d in refs),
        potansiyel_bagli_kompleks=sum(1 for d in refs if d.get("referans") == "ok" and d["bag"]["potansiyel"] > 0),
        uygun_bagli_kompleks=len(elig), uygun_bag=sum(d["bag"]["uygun"] for d in elig),
        referans_tanimsiz_bag=sum(d["bag"]["referans_tanimsiz"] for d in refs if d.get("referans") == "ok"),
        referans_belirsiz_bag=sum(d["bag"]["referans_belirsiz"] for d in refs if d.get("referans") == "ok"),
        agir_komsusuz_bag=sum(d["bag"]["agir_komsusuz"] for d in refs if d.get("referans") == "ok"),
        uygun_bagli_gorev_A=sum(1 for t in tasksA if t[0] in {d["pdb_id"] for d in elig}),
        uygun_bagli_gorev_B=sum(1 for t in tasksB if t[0] in {d["pdb_id"] for d in elig}),
        query_durum=Counter(d["query"]["durum"] for d in elig),
        query_ters_kompleksler=sorted(d["pdb_id"] for d in elig if d["query"]["durum"] != "DOGRU"),
        rdkit=sorted({d.get("rdkit") for d in refs}), esleme_sinirli=sum(
            1 for d in refs for g in d["gorevler"] for s in g["kollar"].values() if s.get("sinirli")))
    # havuz tutarlılığı: bir görevdeki havuz pozlarının durumları
    hv = Counter()
    for t in tasksA:
        g = EZ.get(t)
        if g and g["havuz"]:
            hv["tek_durum" if len(g["havuz"]) == 1 else "karisik"] += 1
    ozet["havuz_pozlari"] = dict(gorev=dict(hv), poz=dict(sum((Counter(EZ[t]["havuz"]) for t in tasksA if t in EZ), Counter())))
    kol_ozet = {}
    for (stage, kol), d in S.items():
        tasks = tasksA if stage == "A" else tasksB
        c = Counter(v["st"] for v in d.values())
        kol_ozet[f"{stage}:{kol}"] = dict(
            durum=dict(c), ters_ve_rmsd_basarili=sum(1 for v in d.values() if v["st"] == "TERS" and v["geo"]),
            belirsiz_ve_rmsd_basarili=sum(1 for v in d.values() if v["st"] == "BELIRSIZ" and v["geo"]),
            geo=round(float(np.mean([v["geo"] for v in d.values()])), 4),
            geo_ez=round(float(np.mean([v["geo_ez"] for v in d.values()])), 4),
            geo_ez_belirsiz_basarili=round(float(np.mean([v["geo_ez_b"] for v in d.values()])), 4),
            joint=None if d[tasks[0]]["joint"] is None else round(float(np.mean([v["joint"] for v in d.values()])), 4),
            joint_ez=None if d[tasks[0]]["joint"] is None else round(float(np.mean([v["joint_ez"] for v in d.values()])), 4))
    ozet["kollar"] = kol_ozet
    cmp = {}
    for name, stage, a, b, tasks in (("P1_h2_eksi_vina", "A", "h2", "vina", tasksA), ("P2_h2_eksi_gnina", "A", "h2", "gnina", tasksA),
                                     ("ikincil_gnina_pool_eksi_gnina", "A", "gnina_pool", "gnina", tasksA),
                                     ("A4_eksi_G_V14", "A", "gnina_pool", "G_V14", tasksA),
                                     ("P3_dondurulmus_h2_eksi_boltz2", "B", "h2", "boltz2", tasksB),
                                     ("P3_duzeltilmis_h2_eksi_boltz2_E11", "B", "h2", "boltz2_E11", tasksB)):
        cmp[name] = {f: comp(stage, a, b, f, tasks) for f in ("geo", "geo_ez", "joint", "joint_ez")
                     if S[(stage, a)][tasks[0]][f] is not None and S[(stage, b)][tasks[0]][f] is not None}
    ozet["karsilastirmalar"] = cmp
    ozet["bootstrap"] = dict(ornek=10000, tohum=RNG_SEED)
    (OUT / "ez_ozet.json").write_text(json.dumps(ozet, indent=1, ensure_ascii=False, default=dict), encoding="utf-8")
    with gzip.open(OUT / "ez_gorevler.tsv.gz", "wt") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["asama", "kol", "pdb_id", "seed", "ez_durum", "n_uygun_bag", "n_ters", "n_belirsiz", "rmsd_basari",
                    "ortak_basari", "ez_kosullu_rmsd_basari", "ez_kosullu_ortak_basari"])
        for (stage, kol), d in sorted(S.items()):
            for t, v in sorted(d.items()):
                g = (EZ.get(t) or {}).get("kollar", {}).get("boltz2" if kol.startswith("boltz2") else kol, {})
                w.writerow([stage, kol, t[0], t[1], v["st"], g.get("n_uygun", ""), g.get("n_ters", ""), g.get("n_belirsiz", ""),
                            int(v["geo"]), "" if v["joint"] is None else int(v["joint"]), int(v["geo_ez"]),
                            "" if v["joint_ez"] is None else int(v["joint_ez"])])
    with open(OUT / "ez_referans_bagleri.tsv", "w", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["pdb_id", "potansiyel", "uygun", "referans_tanimsiz", "referans_belirsiz", "agir_komsusuz", "query_durum",
                    "bag_atomlari_sinif_phi"])
        for p, d in sorted(R.items()):
            if d.get("referans") != "ok":
                w.writerow([p, "", "", "", "", "", "REFERANS_OKUNAMADI", ""])
                continue
            w.writerow([p, d["bag"]["potansiyel"], d["bag"]["uygun"], d["bag"]["referans_tanimsiz"], d["bag"]["referans_belirsiz"],
                        d["bag"]["agir_komsusuz"],
                        d["query"]["durum"], ";".join(",".join(map(str, b)) for b in d["bag_ayrinti"])])
    print(json.dumps(ozet, indent=1, ensure_ascii=False, default=dict))
