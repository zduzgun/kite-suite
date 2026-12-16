"""Tek vaka KITE docking (Plan 2 Görev 5). Yalnız dev kimlikleri; test kümesi kilitli.

Kullanım:
  PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_dock.py --case ID --seed S --out artifacts/<UTC>_<ad>/ID \
      --polish-evals N [--runs 20] [--workers 4] [--score-config <json>]
Çıktı: poses.pdbqt, poses.sdf, run.json (RMSD hesaplanmaz). Çıktı klasörü artifacts/<UTC damga>_<ad>/ altında olmalı
ve boş olmalı (yeni koşu yeni klasöre). Hata ya da poz yoksa çıkış kodu 1.
--score-config: ScoreConfig JSON dosyası (ScoreConfig.from_dict); verilirse run.json'a score_config ve score_config_digest
yazılır, verilmezse çıktı motor A ile aynıdır.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kitedock import evalkit  # noqa: E402

STAMP = re.compile(r"^\d{8}T\d{6}Z_[A-Za-z0-9_.-]+$")


def check_out(out):
    """Yeni çıktı yalnız ROOT/artifacts/<UTC damga>_<ad>/... altına ve boş ya da var olmayan klasöre."""
    out = Path(out)
    out = (out if out.is_absolute() else ROOT / out).resolve()
    art = (ROOT / "artifacts").resolve()
    if not out.is_relative_to(art) or out == art or not STAMP.match(out.relative_to(art).parts[0]):
        raise ValueError(f"Çıktı artifacts/<UTC damga>_<ad>/ altında olmalı: {out}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Çıktı klasörü boş değil (yeni koşu yeni klasöre): {out}")
    return out


def git_state():
    """(HEAD, kirli mi); git yoksa (None, None). Kilit dosyası bırakmamak için GIT_OPTIONAL_LOCKS=0."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              env=env, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "tools"],
                                    capture_output=True, text=True, env=env, check=True).stdout.strip())
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--polish-evals", type=int, default=None)
    ap.add_argument("--score-config", default=None, help="ScoreConfig JSON dosyası (Plan 4 motor B)")
    a = ap.parse_args(argv)
    if a.case not in set(evalkit.load_ids("dev")):
        raise ValueError(f"{a.case}: yalnız dev kimlikleri kullanılabilir (test kümesi kilitli)")
    out = check_out(a.out)
    if a.polish_evals is None:
        raise ValueError("--polish-evals gerekli (Görev 6 kalibrasyonu seçer)")
    from kitedock.dock import dock, write_outputs
    from kitedock.ligand import Ligand
    from kitedock.scoreconfig import ScoreConfig
    score_cfg = None
    if a.score_config is not None:
        score_cfg = ScoreConfig.from_dict(json.loads(Path(a.score_config).read_text(encoding="utf-8")))
    case = evalkit.load_case(a.case)
    res = dock(case, a.seed, a.runs, polish_evals=a.polish_evals, workers=a.workers, score_cfg=score_cfg)
    if score_cfg is not None:
        res["score_config"], res["score_config_digest"] = score_cfg.to_dict(), score_cfg.digest()
    res["git_head"], res["git_dirty"] = git_state()
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    write_outputs(res, lig, Path(case["query_pdbqt"]).read_text(encoding="utf-8"), out)
    top = f"{res['poses'][0]['exact']:.3f}" if res["poses"] else "yok"
    print(f"{a.case}: {len(res['poses'])} poz, en iyi kesin skor {top}, süre {res['timing']['wall_s']:.2f} s, "
          f"hata {len(res['errors'])}, cila bütçesine takılan {res['n_hit_budget']}/{res['n_candidates']} -> {out}")
    return 0 if res["poses"] and not res["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
