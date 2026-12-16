"""Plan 8 Görev 6: kite-judge dock --engine numba|rust."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_engine_rust_missing_exit4(tmp_path, monkeypatch):
    from kite_judge import cli, rust_engine
    from kite_judge.errors import PackageError

    def boom():
        raise PackageError("E_ENGINE", "deneme")
    monkeypatch.setattr(rust_engine, "load_core", boom)
    called = []
    monkeypatch.setattr("kite_judge.workspace.make_workspace", lambda *a, **k: called.append(1))
    (tmp_path / "prep").mkdir()
    rc = cli.main(["dock", "--prepared", str(tmp_path / "prep"), "--out", str(tmp_path / "out"), "--engine", "rust"])
    assert rc == 4 and not called and not (tmp_path / "out" / "dock_result.json").exists()


def test_rust_panic_is_case_error(monkeypatch, tmp_path):
    from kite_judge import dock_pipeline, rust_engine

    class PanicException(BaseException):
        pass

    def panic(*a, **k):
        raise PanicException("deneme paniği")
    monkeypatch.setattr(rust_engine, "dock_rust", panic)
    mcfg = dict(n_runs=1, polish_evals=10, cfg={})
    with pytest.raises(RuntimeError, match="kite_core panik"):
        dock_pipeline.kite_run({}, tmp_path, 1, mcfg, tmp_path, 1, engine="rust")


@pytest.mark.parametrize("engine", ["numba", "rust"])
def test_dock_engine_field(engine, monkeypatch, tmp_path):
    from kite_judge import dock_pipeline, rust_engine
    from kite_judge.errors import PackageError

    def bad(prepared):
        raise PackageError("E_INPUT", "deneme")
    monkeypatch.setattr(dock_pipeline, "load_prepared", bad)
    monkeypatch.setattr(rust_engine, "load_core", lambda: type("C", (), {"version": staticmethod(lambda: "9.9.9")}))
    rc = dock_pipeline.run_dock(tmp_path, tmp_path / "out", seed=1, threads=1, arm="h2", work=tmp_path / "w",
                                cache_dir=tmp_path / "c", engine=engine)
    r = json.loads((tmp_path / "out" / "dock_result.json").read_text(encoding="utf-8"))
    assert rc == 3 and r["engine"] == engine
    assert (r.get("kite_core_version") == "9.9.9") == (engine == "rust")


def test_reproduce_has_no_engine_flag():
    from kite_judge import cli
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["reproduce-test", "--posebusters-zip", "x.zip", "--out", "o", "--engine", "rust"])
    ns = cli.build_parser().parse_args(["dock", "--prepared", "p", "--out", "o"])
    assert ns.engine == "rust"   # 2.0.0 varsayılanı (B2 kapısı geçti)
