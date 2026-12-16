"""Plan 4 Görev 5 ön koşusu: dev vakalarında `kite2_run.py` düzeniyle `dock --features` (boltz_venv).

Dev kapısı koşusunda (`artifacts/20261022T065252Z_dev_gate_kite2_v1`) aday öznitelikleri yok (öznitelik kaydı Görev 3'te
eklendi). Görev 5'in çevrimdışı karşılaştırması için aynı yapılandırma ve tohumla havuzlar `features.jsonl`,
`candidates.sdf`, `trunk.npy` ile yeniden üretilir. `kite2_run.py` dev kapısının dondurulmuş dosyasıdır
(`dev_gate.FROZEN_FILES`) ve değiştirilmez: bu sarmalayıcı onun `main`'ini aynen çağırır, yalnız dock komutuna
`--features` ekler. `--features` seçimi ve `poses.sdf`'i değiştirmez (tests/engine/test_features.py); eski koşuyla bayt
eşitliği ayrıca denetlenir. Süre ölçümü amacı yoktur; eşzamanlı iş varken `--max-load` yükseltilebilir.

  dev_features_run.py --ids splits/dev_ids.txt --config configs/kite2_v1.json --seed 20261201 \
      --out artifacts/<damga>_dev_features_s20261201 --max-load 64
"""
import hashlib
import json
import sys
from pathlib import Path

import kite2_run

_dock_cmd = kite2_run.dock_cmd


def dock_cmd_features(case_dir, config, seed, out) -> list[str]:
    return _dock_cmd(case_dir, config, seed, out) + ["--features"]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    kite2_run.dock_cmd = dock_cmd_features
    rc = kite2_run.main(argv)
    out = Path(argv[argv.index("--out") + 1])
    (out / "features_wrapper.json").write_text(json.dumps(dict(
        features=True, wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        kite2_run_sha256=hashlib.sha256(Path(kite2_run.__file__).read_bytes()).hexdigest()), indent=1),
        encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
