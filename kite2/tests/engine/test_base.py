import json

import pytest

from kite2.engine import base


def test_installed_boltz_matches_snapshot():
    base.verify_boltz_base()


def test_changed_sha_is_detected(tmp_path):
    doc = json.loads(base.SOURCE_JSON.read_text(encoding="utf-8"))
    key = "boltz/model/modules/diffusionv2.py"
    doc["files"][key] = "0" * 64
    fake = tmp_path / "SOURCE.json"
    fake.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match=f"E_BOLTZ_BASE: farklı {key}"):
        base.verify_boltz_base(fake)


def test_unrecorded_file_is_detected(tmp_path):
    doc = json.loads(base.SOURCE_JSON.read_text(encoding="utf-8"))
    site = tmp_path / "site"
    for rel in doc["files"]:
        if rel.startswith("boltz/"):
            src = base.installed_boltz_root() / rel
            dst = site / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    base.verify_boltz_base(site=site)
    (site / "boltz/extra_patch.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="E_BOLTZ_BASE: kayıtsız boltz/extra_patch.py"):
        base.verify_boltz_base(site=site)
