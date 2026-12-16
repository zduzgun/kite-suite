"""Plan 6 Görev 4: çalışma zamanı çözümü, çalışma alanı (kod kopyası, yapay ev dizini), run.json, CLI iskeleti."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kite_judge import cli, manifest, runinfo
from kite_judge.errors import PackageError
from kite_judge.runtime import Runtime
from kite_judge.workspace import CODE_PATHS, make_workspace

ROOT = Path(__file__).resolve().parents[1]
WSL_RT = ROOT / "package/runtime.wsl.json"
from conftest import package_runtime, pkg_rt_json  # noqa: E402

need_rt = pytest.mark.skipif(package_runtime() is None, reason="kite-judge çalışma zamanı (ortamlar ve blob deposu) yok")


def _rt_json(tmp_path, **over):
    d = dict(code_root=str(ROOT), assets_dir=str(ROOT / "package/assets"), blobs_dir="~/kite_wsl/package/blobs",
             kite_venv="~/kite_wsl/venv", prep_venv="~/lipdock_wsl/venv", lipdock_root=str(ROOT / "package/vendor/lipdock_prep"),
             cache_root=str(tmp_path / "cache"))
    d.update(over)
    p = tmp_path / "rt.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def test_runtime_resolution_order(tmp_path, monkeypatch):
    a = _rt_json(tmp_path, cache_root="rel_cache")
    rt = Runtime.load(a)
    assert rt.cache_root == (tmp_path / "rel_cache").resolve()                 # göreli yol json'a göre
    assert rt.kite_venv == Path.home() / "kite_wsl/venv"                        # ~ genişler
    assert rt.kite_python == rt.kite_venv / "bin/python"
    monkeypatch.setenv("KITE_JUDGE_RUNTIME", str(a))
    assert Runtime.load().cache_root == rt.cache_root                           # ortam değişkeni
    monkeypatch.delenv("KITE_JUDGE_RUNTIME")
    assert Runtime.find() in (Path("/opt/kite/runtime.json"), WSL_RT)            # öntanımlı sıra


def test_workspace_asset_sha_mismatch_raises(tmp_path):
    assets = tmp_path / "assets"
    shutil.copytree(ROOT / "package/assets", assets)
    (assets / "model_h2.txt").write_text("bozuk", encoding="utf-8")
    rt = Runtime.load(_rt_json(tmp_path, assets_dir=str(assets)))
    with pytest.raises(PackageError) as e:
        make_workspace(tmp_path / "out", rt)
    assert e.value.code == "E_ASSET"


def test_workspace_exists_raises(tmp_path):
    (tmp_path / "out/_ws").mkdir(parents=True)
    with pytest.raises(PackageError) as e:
        make_workspace(tmp_path / "out", Runtime.load(_rt_json(tmp_path)))
    assert e.value.code == "E_EXISTS"


@need_rt
def test_workspace_layout(tmp_path):
    ws = make_workspace(tmp_path / "out", Runtime.load(pkg_rt_json(tmp_path, cache_root=tmp_path / "cache")))
    assert ws.root == tmp_path / "out/_ws/kite" and ws.home == tmp_path / "out/_ws/home"
    for p in CODE_PATHS:
        assert (ws.root / p).exists(), p
    assert not list(ws.root.rglob("__pycache__"))
    m = {e["path"]: e for e in manifest.load(ROOT / "package/assets/MANIFEST.json")["files"]}
    assert manifest.sha256_file(ws.root / m["model_h2.txt"]["place"]) == m["model_h2.txt"]["sha256"]
    vina = ws.home / "lipdock_wsl/bin/vina"
    assert os.access(vina, os.X_OK) and manifest.sha256_file(vina) == m["vina"]["sha256"]
    assert len(list((ws.home / "kite_wsl/judge/ccd_cache").glob("*.cif"))) == 184
    assert (ws.home / "kite_wsl/venv").resolve() == ws.rt.kite_venv.resolve()
    assert (ws.home / "lipdock_wsl/venv").resolve() == ws.rt.prep_venv.resolve()
    assert (ws.home / "kite_wsl/cache").resolve() == (tmp_path / "cache").resolve()


def _child(ws, code, python=None):
    p = subprocess.run([str(python or ws.kite_python), "-c", code], capture_output=True, text=True, env=ws.env(), cwd=ws.root, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@need_rt
def test_workspace_home_isolated(tmp_path):
    ws = make_workspace(tmp_path / "out", Runtime.load(pkg_rt_json(tmp_path, cache_root=tmp_path / "cache")))
    got = _child(ws, "import json, os, kitedock, kite_k0, kite_judge_common as C, kite_judge_prep as P; from kitedock import evalkit;"
                     "print(json.dumps(dict(kitedock=kitedock.__file__, vina=str(kite_k0.VINA), lpy=str(P.LIPDOCK_PY), lroot=str(P.LIPDOCK_ROOT),"
                     "judge=str(C.JUDGE_ROOT), cases=str(evalkit.CASES), numba=os.environ['NUMBA_CACHE_DIR'])))")
    base, cache = str(tmp_path / "out/_ws"), str(tmp_path / "cache")
    for k in ("kitedock", "vina", "lpy", "judge", "cases"):
        assert got[k].startswith(base), (k, got[k])
    assert got["numba"].startswith(cache)
    assert got["lroot"] == str(ws.rt.lipdock_root)


@need_rt
def test_workspace_load_ids_test_ok(tmp_path):
    ws = make_workspace(tmp_path / "out", Runtime.load(pkg_rt_json(tmp_path, cache_root=tmp_path / "cache")))
    got = _child(ws, "import json; from kitedock import evalkit; print(json.dumps([len(evalkit.load_ids(n)) for n in ('test', 'val', 'tune', 'dev')]))")
    assert got[0] == 222 and got[3] == 186 and got[1] + got[2] == 186


def test_run_json_fields(tmp_path):
    venv = Path(sys.prefix)
    rt = Runtime.load(_rt_json(tmp_path, kite_venv=str(venv), prep_venv=str(venv)))
    (tmp_path / "in.txt").write_text("x", encoding="utf-8")
    doc = runinfo.write_run_json(tmp_path / "o", command="dock", argv=["dock"], rt=rt, inputs={"in": tmp_path / "in.txt"},
                                 seed=20260926, exit_code=0, errors=[], started=0.0)
    saved = json.loads((tmp_path / "o/run.json").read_text(encoding="utf-8"))
    assert saved == doc
    assert set(doc) >= {"package_version", "command", "argv", "started_utc", "finished_utc", "wall_s", "envs",
                        "assets_manifest_sha256", "inputs", "seed", "exit_code", "errors"}
    import kite_judge
    assert doc["package_version"] == kite_judge.__version__
    assert doc["inputs"]["in"]["sha256"] == manifest.sha256_file(tmp_path / "in.txt")
    assert set(doc["envs"]) == {"kite", "prep"} and doc["envs"]["kite"]["lock_satisfied"] is True


def test_cli_out_not_empty_exit2(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("x", encoding="utf-8")
    assert cli.main(["dock", "--prepared", str(tmp_path), "--out", str(out)]) == 2
    assert sorted(p.name for p in out.iterdir()) == ["x"]


def test_cli_usage_error_exit2():
    assert cli.main(["dock"]) == 2
    assert cli.main(["nope"]) == 2


@need_rt
def test_make_home_layout(tmp_path):
    from kite_judge.workspace import make_home
    rt = Runtime.load(pkg_rt_json(tmp_path, cache_root=tmp_path / "cache"))
    home = make_home(tmp_path / "home", rt)
    assert os.access(home / "lipdock_wsl/bin/vina", os.X_OK) and os.access(home / "kite_wsl/bin/mmseqs", os.X_OK)
    assert len(list((home / "kite_wsl/judge/ccd_cache").glob("*.cif"))) == 184
    assert (home / "kite_wsl/venv").resolve() == rt.kite_venv.resolve()
    assert (home / "lipdock_wsl/venv/bin/python").exists()
    assert not (home / "artifacts").exists()                                    # depo yerleşimleri eve gitmez


def test_cli_asset_error_exit4(tmp_path, capsys):
    assets = tmp_path / "assets"
    shutil.copytree(ROOT / "package/assets", assets)
    (assets / "model_h1.txt").write_text("bozuk", encoding="utf-8")
    (tmp_path / "p").mkdir()
    rc = cli.main(["dock", "--prepared", str(tmp_path / "p"), "--out", str(tmp_path / "o"), "--runtime", str(_rt_json(tmp_path, assets_dir=str(assets)))])
    assert rc == 4 and "E_ASSET" in capsys.readouterr().err


def test_cli_missing_runtime_exit2(tmp_path, capsys):
    (tmp_path / "p").mkdir()
    assert cli.main(["dock", "--prepared", str(tmp_path / "p"), "--out", str(tmp_path / "o"), "--runtime", str(tmp_path / "yok.json")]) == 2
    assert "yok.json" in capsys.readouterr().err


def test_cli_out_is_file_exit2(tmp_path):
    (tmp_path / "p").mkdir()
    (tmp_path / "o").write_text("x", encoding="utf-8")
    assert cli.main(["dock", "--prepared", str(tmp_path / "p"), "--out", str(tmp_path / "o")]) == 2


def test_selftest_scope_without_data(tmp_path):
    from kite_judge.selftest import test_files
    (tmp_path / "package").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "package/tests_in_image.txt").write_text("# başlık\ntest_kite_a.py\n# dışarıda: test_b.py\n", encoding="utf-8")
    for n in ("test_kite_a.py", "test_package_x.py"):
        (tmp_path / "tests" / n).write_text("", encoding="utf-8")
    assert test_files(tmp_path) == (["tests/test_kite_a.py", "tests/test_package_x.py"], "full")
    assert test_files(tmp_path, have_data=False) == (["tests/test_package_x.py"], "package_only (data/prepared_pb1 bağlı değil)")
