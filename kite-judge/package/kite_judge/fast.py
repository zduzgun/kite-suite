"""Hız çekirdeği A evresi (docs/DESIGN_E_SPEED.md 2; Plan 7). Sonucu bayt düzeyinde değiştirmeyen hızlandırmalar.

- `vina_dock`: `kite_judge_pool.vina_poses` ile aynı; tek fark Vina `--cpu N` (çekirdek sayısından bağımsızlık A1 kapısı (a)).
- `prefetch_vina`: dondurulmuş `kite_judge_feat.pose_features`'ın yazacağı Vina girdilerini aynı adlarla yazar ve 28 çağrıyı
  (score_only, local_only) paralel koşar; sonuçlar `VinaCache`'e.
- `cached_vina`: `kite_judge_feat.vina_raw`'ı geçici olarak önbellekten okuyan fonksiyonla değiştirir; dondurulmuş
  `_row_features` aynen koşar. Önbellekte olmayan anahtar özgün fonksiyonla hesaplanır ve `misses` sayılır (beklenen 0).
`ALGO_FREEZE` kapsamındaki dosyalar değişmez."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


class VinaCache(dict):
    """(girdi dosya adı, kip) -> ("ok", stdout, çıktı baytları ya da None) | ("err", istisna)."""

    def __init__(self):
        super().__init__()
        self.misses = 0


def vina_command(case, seed, out, cpu):
    import kite_judge_pool as P
    cmd = list(P.vina_command(case, seed, out))
    cmd[cmd.index("--cpu") + 1] = str(int(cpu))
    return cmd


def vina_dock(case, run_dir, seed, cpu):
    """kite_judge_pool.vina_poses ile aynı davranış (var olan çıktı yeniden kullanılır); yalnız --cpu."""
    import kite_judge_pool as P
    out = Path(run_dir) / "vina" / "poses.pdbqt"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(vina_command(case, seed, out, cpu), capture_output=True, text=True, timeout=P.VINA_TIMEOUT_S)
        (out.parent / "vina.log").write_text((p.stdout or "") + (p.stderr or ""), encoding="utf-8")
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"vina çıkış {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return out.read_text(encoding="utf-8")


def prefetch_vina(case, entries, work, ident_seed, workers):
    """Girdi adları `_row_features`'ın `pose_features`'a verdiği stem ile aynı: f"{ident_seed}_{k}_in.pdbqt"."""
    import kite_judge_feat as F
    work = Path(work)
    pre = work / "prefetch"
    pre.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k, e in enumerate(entries):
        vin = work / f"{ident_seed}_{k}_in.pdbqt"
        vin.write_text("\n".join(l for l in e["blk"] if not l.startswith("REMARK")) + "\n", encoding="utf-8")
        jobs.append((vin, "score_only", None))
        jobs.append((vin, "local_only", pre / f"{ident_seed}_{k}_out.pdbqt"))
    raw = F.vina_raw                                           # çağrı anındaki fonksiyon (testlerde yamalanabilir)

    def one(job):
        vin, mode, out = job
        try:
            txt = raw(case, vin, mode, out) if out is not None else raw(case, vin, mode)
            data = Path(out).read_bytes() if out is not None and Path(out).exists() else None
            return (vin.name, mode), ("ok", txt, data)
        except Exception as e:  # noqa: BLE001  (dondurulmuş yolda pose_features yakalar; aynısı yeniden atılır)
            return (vin.name, mode), ("err", e)
    cache = VinaCache()
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        for key, val in ex.map(one, jobs):
            cache[key] = val
    return cache


@contextmanager
def cached_vina(cache):
    import kite_judge_feat as F
    orig = F.vina_raw

    def lookup(case, ligand, mode, out=None):
        hit = cache.get((Path(ligand).name, mode))
        if hit is None:
            cache.misses += 1
            return orig(case, ligand, mode, out) if out is not None else orig(case, ligand, mode)
        if hit[0] == "err":
            raise hit[1]
        _, txt, data = hit
        if mode == "local_only" and out is not None and data is not None:
            Path(out).write_bytes(data)
        return txt
    F.vina_raw = lookup
    try:
        yield cache
    finally:
        F.vina_raw = orig
