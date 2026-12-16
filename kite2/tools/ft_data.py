"""Plan 5 Görev 1: ince ayar eğitim verisi (boltz_venv; GPU yok).

Girdi: Plan 4'ün dondurulmuş kümesi. Hazırlanmış vakalar `--cases` (BENCH_F düzeni: `reseptor_hazirlanmis.pdb`,
`docking_girdileri/{box.json,query.sdf}`, `kristal_ligand.sdf`), gruplar `--groups` (`train_groups.py` çıktısı,
MMseqs2 bileşenleri). Dev ve kilitli nihai küme vakaları bu kümede yoktur (ADR-K2-2 sızıntı süzgeci, Plan 4 Görev 1).

İki alt komut:

  split    Gruplara göre eğitim ve doğrulama bölmesi. Birim gruptur, grup bölünmez. Sıra
           `sha256(SALT + grup)` artan; doğrulama payı hedefe ulaşana ya da ilk kez aşana kadar grup alınır
           (dev bölmesindeki kuralın aynısı, `kite2.split`; yalnız tuz ve oran farklı). Hiçbir RMSD, skor ya da
           başarı değerine bakılmaz.

  targets  Her kompleks için kristal ligand hedefi. Zincir: `structure.build_target` ile Boltz sorgu ligandı
           atom sırası (`ligand_atom_order`), `legacy_eval.f3_mapping.mapping_targets_noh` ile kristal
           koordinatların sorgu sırasına simetri eşlemeleri, sonra Boltz sırasına çevrim. Bütün simetri
           eşleşmeleri saklanır: eğitimde kayıp en yakın eşleşmeye göre alınacaktır (Plan 5 Görev 2;
           sabit bir eşleşme seçmek simetrik gruplarda fiziksel olarak aynı pozu cezalandırır).
           Çıktı tek `targets.npz` (10 bin vakada yaklaşık 13 MB; çok sayıda küçük dosya yazılmaz, TRUBA'da
           dosya sayısı kotasına takılmıştık).

Kristal ligand yalnız eğitim hedefidir ve bu yol motora bağlanmaz (AGENTS.md: kristal ligand arama girdisi olmaz).

  ft_data.py split --groups artifacts/<damga>_train_groups/groups.tsv --out artifacts/<damga>_ft_data
  ft_data.py targets --ids artifacts/<damga>_ft_data/train_ids.txt --cases WORK/<damga>_train_prep/cases \
      --out artifacts/<damga>_ft_data
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

SALT = "KITE2-FT-VAL-20261128:"  # Plan 5 Görev 1; dev bölmesinin tuzundan ayrı
VAL_FRACTION = 0.05
BUILD_SEED = 20261101  # Plan 4 havuz tohumlarından; hedef eşlemesi tohuma bağlı değildir, kayda geçer
MAX_SYM = 64  # saklanan en çok simetri eşleşmesi; aşan vaka ilk MAX_SYM ile saklanır ve raporlanır


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_groups(path) -> dict:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines[0] != "id\tgroup":
        raise ValueError(f"beklenmeyen başlık: {lines[0]}")
    out = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        i, g = line.split("\t")
        out[i] = int(g)
    return out


def split_groups(groups: dict, fraction: float = VAL_FRACTION, salt: str = SALT) -> tuple[list, list]:
    """Grup birimli bölme; grup bölünmez. Dönüş: (eğitim kimlikleri, doğrulama kimlikleri), ikisi de sıralı."""
    members = {}
    for i, g in groups.items():
        members.setdefault(g, []).append(i)
    order = sorted(members, key=lambda g: hashlib.sha256(f"{salt}{g}".encode()).hexdigest())
    target = len(groups) * fraction
    val, n = [], 0
    for g in order:
        if n >= target:
            break
        val.extend(members[g])
        n += len(members[g])
    val_set = set(val)
    return sorted(set(groups) - val_set), sorted(val_set)


def case_target(case: Path, mol_dir: Path, seed: int = BUILD_SEED) -> dict:
    """Bir kompleksin Boltz atom sırasındaki kristal hedefi ve simetri eşleşmeleri."""
    from kite2.engine import inputs as inp, structure
    from legacy_eval.f3_mapping import mapping_targets_noh

    ci = inp.with_prep(inp.CaseInputs(receptor_pdb=case / "reseptor_hazirlanmis.pdb",
                                      box_json=case / "docking_girdileri/box.json",
                                      query_sdf=case / "docking_girdileri/query.sdf"))
    kt = structure.build_target(ci, seed=seed, mol_dir=mol_dir)
    order = np.asarray(kt.ligand_atom_order, dtype=np.int64)
    tg = mapping_targets_noh(kt.query_mol, case / "kristal_ligand.sdf")  # (n_sym, n_q, 3), sorgu sırası
    if tg.ndim != 3 or tg.shape[1] != len(order):
        raise ValueError(f"beklenmeyen hedef biçimi {tg.shape}, ligand atomu {len(order)}")
    n_sym_all = int(tg.shape[0])
    boltz = tg[:MAX_SYM, order, :].astype(np.float32)  # Boltz sorgu atomu k -> sorgu atomu order[k]
    if not np.all(np.isfinite(boltz)):
        raise ValueError("hedefte sonlu olmayan değer")
    return dict(target=boltz, n_sym_all=n_sym_all, n_atom=int(len(order)),
                identity_order=bool(np.array_equal(order, np.arange(len(order)))),
                protein_residues=int(kt.report.get("protein_residues", -1)))


def cmd_split(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = read_groups(a.groups)
    train, val = split_groups(groups, a.fraction, SALT)
    if set(train) & set(val):
        raise RuntimeError("bölme kesişiyor")
    if len(train) + len(val) != len(groups):
        raise RuntimeError("bölme toplamı tutmuyor")
    gt = {groups[i] for i in train}
    gv = {groups[i] for i in val}
    if gt & gv:
        raise RuntimeError("bir grup iki tarafa düştü")
    train_text = "".join(i + "\n" for i in train)
    val_text = "".join(i + "\n" for i in val)
    (out / "train_ids.txt").write_text(train_text, encoding="utf-8", newline="\n")
    (out / "val_ids.txt").write_text(val_text, encoding="utf-8", newline="\n")
    report = dict(n_total=len(groups), n_train=len(train), n_val=len(val),
                  val_fraction_actual=round(len(val) / len(groups), 5),
                  n_groups_total=len(set(groups.values())), n_groups_train=len(gt), n_groups_val=len(gv),
                  rule=dict(unit="group", salt=SALT, val_fraction=a.fraction,
                            order="sha256(salt + grup) artan; doğrulama sayısı hedefe ulaşana ya da ilk kez "
                                  "aşana kadar grup alınır"),
                  inputs=dict(groups=str(a.groups), groups_sha256=sha256_file(a.groups)),
                  outputs=dict(train_ids_sha256=sha256_text(train_text), val_ids_sha256=sha256_text(val_text)),
                  env=dict(script_sha256=sha256_file(__file__), python=platform.python_version()))
    (out / "split_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_total", "n_train", "n_val", "val_fraction_actual",
                                             "n_groups_train", "n_groups_val")}, ensure_ascii=False))
    return 0


def cmd_targets(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = Path(a.cases)
    mol_dir = Path(a.mol_dir)
    ids = Path(a.ids).read_text(encoding="utf-8").split()
    if a.limit:
        ids = ids[:a.limit]
    t0 = time.perf_counter()
    kept, flat, offs, n_sym, n_atom, extra = [], [], [], [], [], []
    fails, truncated = [], []
    pos = 0
    for k, pid in enumerate(ids):
        try:
            r = case_target(cases / pid, mol_dir)
        except Exception as e:  # noqa: BLE001
            fails.append(dict(id=pid, err=f"{type(e).__name__}: {e}"[:200]))
            continue
        t = r["target"]
        if r["n_sym_all"] > MAX_SYM:
            truncated.append(dict(id=pid, n_sym_all=r["n_sym_all"]))
        kept.append(pid)
        flat.append(t.reshape(-1))
        offs.append(pos)
        pos += t.size
        n_sym.append(t.shape[0])
        n_atom.append(r["n_atom"])
        extra.append((r["identity_order"], r["protein_residues"], r["n_sym_all"]))
        if a.progress and (k + 1) % a.progress == 0:
            print(f"{k + 1}/{len(ids)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    if not kept:
        raise RuntimeError("hiçbir vaka işlenmedi")
    npz = out / "targets.npz"
    np.savez_compressed(npz, ids=np.array(kept), offset=np.array(offs, dtype=np.int64),
                        n_sym=np.array(n_sym, dtype=np.int16), n_atom=np.array(n_atom, dtype=np.int16),
                        target=np.concatenate(flat).astype(np.float32),
                        n_sym_all=np.array([e[2] for e in extra], dtype=np.int32))
    secs = time.perf_counter() - t0
    report = dict(n_requested=len(ids), n_ok=len(kept), n_fail=len(fails),
                  n_truncated_sym=len(truncated), max_sym_stored=MAX_SYM,
                  sym=dict(median=int(np.median(n_sym)), p90=int(np.percentile(n_sym, 90)), max=int(max(n_sym)),
                           frac_single=round(float(np.mean(np.array(n_sym) == 1)), 4)),
                  atoms=dict(median=int(np.median(n_atom)), max=int(max(n_atom))),
                  identity_order_frac=round(float(np.mean([e[0] for e in extra])), 4),
                  build_seed=BUILD_SEED,
                  inputs=dict(ids=str(a.ids), ids_sha256=sha256_file(a.ids), cases=str(cases), mol_dir=str(mol_dir)),
                  outputs=dict(targets_npz=str(npz), targets_sha256=sha256_file(npz),
                               bytes=int(npz.stat().st_size)),
                  failures=fails[:50], truncated=truncated[:50],
                  env=dict(script_sha256=sha256_file(__file__), python=platform.python_version(),
                           numpy=np.__version__, seconds=round(secs, 1)))
    (out / "targets_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_requested", "n_ok", "n_fail", "sym", "identity_order_frac")},
                     ensure_ascii=False))
    print(f"targets.npz {npz.stat().st_size / 1e6:.1f} MB, {secs:.0f} s")
    return 0 if not fails else 0  # hatalar rapora yazılır; koşu durmaz, sayı denetlenir


def load_targets(npz_path) -> dict:
    """`targets.npz` -> {id: (n_sym, n_atom, 3) float32}. Eğitim ve testler bunu kullanır."""
    d = np.load(npz_path, allow_pickle=False)
    # Diziler bir kez okunur: sıkıştırılmış npz'de `d[ad]` her erişimde yeniden açılır.
    flat, ids, n_sym, n_atom, offset = d["target"], d["ids"], d["n_sym"], d["n_atom"], d["offset"]
    out = {}
    for i, pid in enumerate(ids):
        ns, na, off = int(n_sym[i]), int(n_atom[i]), int(offset[i])
        out[str(pid)] = flat[off:off + ns * na * 3].reshape(ns, na, 3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--groups", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--fraction", type=float, default=VAL_FRACTION)
    t = sub.add_parser("targets")
    t.add_argument("--ids", required=True)
    t.add_argument("--cases", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
    t.add_argument("--limit", type=int, default=None, help="yalnız duman denemesi")
    t.add_argument("--progress", type=int, default=0, help="her N vakada ilerleme yaz")
    a = ap.parse_args(argv)
    return cmd_split(a) if a.cmd == "split" else cmd_targets(a)


if __name__ == "__main__":
    sys.exit(main())
