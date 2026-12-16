"""KITE Plan 4 (motor B), Görev 1: dev kümesinin tune/val bölmesi (tek seferlik).

Kullanım:
  PYTHONPATH=src:tools $PY tools/kite_split.py run

186 dev vakası ligandın dönebilir bağ sayısına (sorgu query.pdbqt içindeki BRANCH satırları) göre 0-3, 4-7, 8-11 ve
12+ katmanlarına ayrılır; katman içinde sabit tohumla (20261006) karıştırılıp val payı ayrılır (docs/DESIGN_B.md bölüm 2).
K3 başarısı ya da tanı sınıfı katmanlamada kullanılmaz. Araç bir kez çalışır: splits/motorB/ varsa reddeder. Çıktı
splits/motorB/ (git içinde: tune_ids.txt, val_ids.txt, split.json) ve artifacts/<UTC>_split/ altında kayıt kopyası.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from kitedock import evalkit  # noqa: E402

SEED = 20261006
N_VAL = 62
STRATA = ((0, 3), (4, 7), (8, 11), (12, None))        # (en az, en çok); son katman sınırsız


def n_rot(case):
    """Dönebilir bağ sayısı: sorgu query.pdbqt dosyasındaki BRANCH satırlarının sayısı."""
    lines = Path(case["query_pdbqt"]).read_text(encoding="utf-8").splitlines()
    return sum(1 for l in lines if l.split()[:1] == ["BRANCH"])


def stratum_index(n):
    if n < 0:
        raise ValueError(f"Negatif dönebilir bağ sayısı: {n}")
    for k, (lo, hi) in enumerate(STRATA):
        if n >= lo and (hi is None or n <= hi):
            return k
    raise ValueError(f"Katman bulunamadı: {n}")


def _name(k):
    lo, hi = STRATA[k]
    return f"{lo}-{hi}" if hi is not None else f"{lo}+"


def make_split(ids, nrot, seed=SEED, n_val=N_VAL):
    """(tune, val) kimlik listeleri (girdi sırasında). Her katmanda val = taban(n/3); toplamı n_val'e tamamlamak için
    kesirli payı (n mod 3) en büyük katmanlardan, eşitlikte katman sırasıyla birer vaka eklenir. Katmanlar sırayla ve
    tek bir default_rng(seed) akışıyla karıştırılır; val her katmanda karışık listenin ilk share kimliğidir."""
    ids = list(ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Kimlik listesinde tekrar var")
    groups = [[] for _ in STRATA]
    for ident in ids:
        groups[stratum_index(nrot[ident])].append(ident)
    sizes = [len(g) for g in groups]
    share = [n // 3 for n in sizes]
    extra = n_val - sum(share)
    if not 0 <= extra <= sum(1 for n in sizes if n % 3):
        raise ValueError(f"val payı {n_val} katman boyutlarından tamamlanamıyor (taban toplamı {sum(share)})")
    for k in sorted(range(len(STRATA)), key=lambda k: (-(sizes[k] % 3), k))[:extra]:
        share[k] += 1
    rng = np.random.default_rng(seed)
    val = set()
    for g, s in zip(groups, share):
        perm = rng.permutation(len(g))
        val.update(g[j] for j in perm[:s])
    return [i for i in ids if i not in val], [i for i in ids if i in val]


def strata_counts(ids, nrot, val):
    val = set(val)
    out = [dict(name=_name(k), min=lo, max=hi, n=0, tune=0, val=0) for k, (lo, hi) in enumerate(STRATA)]
    for ident in ids:
        c = out[stratum_index(nrot[ident])]
        c["n"] += 1
        c["val" if ident in val else "tune"] += 1
    return out


def _git_head():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              env=env, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(split_dir=None, art_root=None):
    """Bölmeyi bir kez yazar. split_dir varsa FileExistsError (bölme sonuca bakılarak yeniden yapılamaz)."""
    split_dir = Path(split_dir) if split_dir is not None else evalkit.SPLIT_DIR
    art_root = Path(art_root) if art_root is not None else ROOT / "artifacts"
    if split_dir.exists():
        raise FileExistsError(f"{split_dir} var; bölme bir kez yapılır ve dondurulur")
    ids = evalkit.load_ids("dev")
    nrot = {i: n_rot(evalkit.load_case(i)) for i in ids}
    tune, val = make_split(ids, nrot)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    art = art_root / f"{stamp}_split"
    if art.exists():
        raise FileExistsError(f"{art} var")
    tmp = split_dir.parent / (split_dir.name + ".tmp")
    tmp.mkdir(parents=True)                                       # var olan geçici klasör: FileExistsError
    (tmp / "tune_ids.txt").write_text("\n".join(tune) + "\n", encoding="utf-8")
    (tmp / "val_ids.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    info = dict(seed=SEED, strata=[[lo, hi] for lo, hi in STRATA], strata_counts=strata_counts(ids, nrot, val),
                n_dev=len(ids), n_tune=len(tune), n_val=len(val),
                tune_ids_sha256=evalkit.sha256(tmp / "tune_ids.txt"), val_ids_sha256=evalkit.sha256(tmp / "val_ids.txt"),
                dev_ids_sha256=evalkit.sha256(evalkit.IDS["dev"]), git_head=_git_head(), created_utc=stamp)
    (tmp / "split.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    art.mkdir(parents=True)
    for name in ("split.json", "tune_ids.txt", "val_ids.txt"):
        shutil.copyfile(tmp / name, art / name)
    os.rename(tmp, split_dir)
    return dict(info, tune=tune, val=val, split_dir=str(split_dir), artifact=str(art))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="bölmeyi bir kez yazar (splits/motorB/ varsa reddeder)")
    ap.parse_args(argv)
    info = run()
    print(f"seed {info['seed']}: dev {info['n_dev']} -> tune {info['n_tune']}, val {info['n_val']}")
    for c in info["strata_counts"]:
        print(f"katman {c['name']:>5}: n {c['n']:3d}  tune {c['tune']:3d}  val {c['val']:3d}")
    print(f"tune_ids sha256 {info['tune_ids_sha256']}\nval_ids sha256  {info['val_ids_sha256']}")
    print(f"yazıldı: {info['split_dir']} ve {info['artifact']}")


if __name__ == "__main__":
    main()
