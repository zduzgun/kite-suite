#!/usr/bin/env python3
"""
Unit test suite for KITE3 reproducibility drivers (`reproduce_archived_tables_and_stats.py`,
`reproduce_manuscript_figures.py`, `verify_reproducibility_bundle.py`, and
`run_fresh_benchmark_recipes.py`).

Covers:
  1. Pure whitelisted AST arithmetic evaluator (`safe_ast_eval`):
     - Valid arithmetic, subscripting, conditionals, and allowlisted functions.
     - Strict rejection of `ast.Attribute` (`(1).__class__`, `abs.__globals__`, `math.__dict__`),
       `ast.Lambda`, comprehensions, unknown calls, andslices.
  2. Strict archive member path-traversal & escape guards (`validate_and_resolve_archive_member`):
     - Rejection of `../evil`, `sub/../../evil`, leading `/` or `\\`, backslash separators
       (`sub\\..\\..\\evil`), drive-letter prefixes, empty names, and symlink/device entries.
  3. Safe output directory cleanup guard (`safe_cleanup_owned_subdir`):
     - Rejection of `out_dir` itself or any parent/sibling directory outside `out_dir`.
  4. Honest `PARTIAL` vs `PASS` vs `FAIL` status semantics when R recomputation or lineage
     replay is skipped (`NOT_RUN`) vs required (`--require-r`, `--require-lineage`).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import reproduce_archived_tables_and_stats as rats  # noqa: E402
import reproduce_manuscript_figures as rmf  # noqa: E402
import run_fresh_benchmark_recipes as rfbr  # noqa: E402
import verify_reproducibility_bundle as vrb  # noqa: E402


class TestSafeAstEvaluator(unittest.TestCase):
    def test_valid_arithmetic_and_functions(self) -> None:
        self.assertAlmostEqual(
            rats.safe_ast_eval("round((inputs[0] - inputs[1]) * 100.0, 2)", {"inputs": [0.642, 0.512]}),
            13.0,
        )
        self.assertEqual(rats.safe_ast_eval("min(inputs) + max(inputs)", {"inputs": [3, 7, 10]}), 13)
        self.assertEqual(rats.safe_ast_eval("abs(-42) if len(inputs) == 2 else 0", {"inputs": [1, 2]}), 42)
        self.assertAlmostEqual(rats.safe_ast_eval("sqrt(16.0) + log10(100.0)", {}), 6.0)

    def test_rejects_attribute_access_and_builtins_escape(self) -> None:
        for bad_expr in [
            "(1).__class__",
            "abs.__globals__",
            "inputs.__class__.__mro__",
            "math.__dict__",
            "().__class__.__bases__[0]",
        ]:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_expr!r}"):
                rats.safe_ast_eval(bad_expr, {"inputs": [1, 2]})

    def test_rejects_unallowlisted_calls_and_nodes(self) -> None:
        for bad_expr in [
            "__import__('os')",
            "eval('1+1')",
            "(lambda x: x)(5)",
            "[x for x in inputs]",
            "inputs[0:1]",
            "round(1.234, ndigits=2)",
        ]:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_expr!r}"):
                rats.safe_ast_eval(bad_expr, {"inputs": [1, 2]})


class TestArchiveMemberAndCleanupGuards(unittest.TestCase):
    def test_valid_relative_member_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = rats.validate_and_resolve_archive_member("folder/sub/file.json", root)
            self.assertTrue(p1.is_relative_to(root.resolve()))
            p2 = rmf.validate_and_resolve_archive_member("R_V9/figures/fig1.pdf", root)
            self.assertTrue(p2.is_relative_to(root.resolve()))

    def test_rejects_path_traversal_backslashes_and_drive_prefixes(self) -> None:
        drive_colon_slash = "C" + ":" + "/evil"
        drive_colon_bslash = "C" + ":" + "\\evil"
        malicious_names = [
            "../evil",
            "a/../../evil",
            "/evil",
            "\\evil",
            "sub\\..\\..\\evil",
            "a\\b.txt",
            drive_colon_slash,
            drive_colon_bslash,
            "",
            "   ",
            "a/./b",
            "a//b",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mod in (rats, rmf):
                for bad in malicious_names:
                    with self.assertRaises(ValueError, msg=f"{mod.__name__} failed to reject {bad!r}"):
                        mod.validate_and_resolve_archive_member(bad, root)
                with self.assertRaises(ValueError):
                    mod.validate_and_resolve_archive_member("valid/name.txt", root, is_special_entry=True)

    def test_safe_cleanup_owned_subdir_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            child_dir = out_dir / "extracted_capsule"
            sibling_dir = root / "sibling"
            child_dir.mkdir(parents=True)
            sibling_dir.mkdir(parents=True)

            # Refuses to delete out_dir itself or sibling/parent
            with self.assertRaises(ValueError):
                rats.safe_cleanup_owned_subdir(out_dir, out_dir)
            with self.assertRaises(ValueError):
                rats.safe_cleanup_owned_subdir(out_dir, sibling_dir)
            with self.assertRaises(ValueError):
                rats.safe_cleanup_owned_subdir(out_dir, root)

            # Deletes valid owned child subdirectory
            rats.safe_cleanup_owned_subdir(out_dir, child_dir)
            self.assertFalse(child_dir.exists())
            self.assertTrue(sibling_dir.exists())


class TestStatusSemantics(unittest.TestCase):
    def test_python_verify_only_marks_r_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = rats.run_rscript_analyse_v6_isolated(
                capsule_root=Path(tmp),
                out_dir=Path(tmp),
                rscript_arg=None,
                require_r=False,
                python_verify_only=True,
            )
            self.assertEqual(res["status"], "NOT_RUN")

    def test_require_r_fails_closed_when_rscript_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("shutil.which", return_value=None):
                res_req = rats.run_rscript_analyse_v6_isolated(
                    capsule_root=Path(tmp),
                    out_dir=Path(tmp),
                    rscript_arg=Path(tmp) / "missing_Rscript",
                    require_r=True,
                    python_verify_only=False,
                )
                self.assertEqual(res_req["status"], "FAIL")

                res_opt = rats.run_rscript_analyse_v6_isolated(
                    capsule_root=Path(tmp),
                    out_dir=Path(tmp),
                    rscript_arg=Path(tmp) / "missing_Rscript",
                    require_r=False,
                    python_verify_only=False,
                )
                self.assertEqual(res_opt["status"], "NOT_RUN")

    def test_figure_driver_status_semantics(self) -> None:
        fresh_fig6 = {
            "status": "PASS_COMPOSED_FROM_ARCHIVED_CHIMERAX_OVERLAYS",
            "freshly_composed": True,
            "three_d_molecular_views_rerendered_in_chimerax": False,
        }
        copied_fig6 = {
            "status": "COPIED_ARCHIVED_COMPOSITE_NOT_REGENERATED",
            "freshly_composed": False,
            "three_d_molecular_views_rerendered_in_chimerax": False,
        }

        # 1. Exact match + fresh Fig6 -> PASS (exit 0)
        st, code, reasons = rmf.evaluate_figure_driver_status(
            all_10_ok=True,
            plotted_values_exact_match=True,
            fig6_result=fresh_fig6,
            require_full=True,
        )
        self.assertEqual((st, code, reasons), ("PASS", 0, []))

        # 2. Mismatched plotted values -> FAIL (exit 1) regardless of require_full
        for req in (False, True):
            st, code, reasons = rmf.evaluate_figure_driver_status(
                all_10_ok=True,
                plotted_values_exact_match=False,
                fig6_result=fresh_fig6,
                require_full=req,
            )
            self.assertEqual(st, "FAIL")
            self.assertEqual(code, 1)
            self.assertIn("plotted_values_mismatch_against_v9_reference", reasons)

        # 3. Missing reference PLOTTED_VALUES_V9.json -> PARTIAL (or FAIL under --require-full)
        st_opt, code_opt, _ = rmf.evaluate_figure_driver_status(
            all_10_ok=True,
            plotted_values_exact_match=None,
            fig6_result=fresh_fig6,
            require_full=False,
        )
        self.assertEqual((st_opt, code_opt), ("PARTIAL", 0))
        st_req, code_req, _ = rmf.evaluate_figure_driver_status(
            all_10_ok=True,
            plotted_values_exact_match=None,
            fig6_result=fresh_fig6,
            require_full=True,
        )
        self.assertEqual((st_req, code_req), ("FAIL", 1))

        # 4. Copied archived Figure 6 composite -> PARTIAL (or FAIL under --require-full)
        st_c_opt, code_c_opt, _ = rmf.evaluate_figure_driver_status(
            all_10_ok=True,
            plotted_values_exact_match=True,
            fig6_result=copied_fig6,
            require_full=False,
        )
        self.assertEqual((st_c_opt, code_c_opt), ("PARTIAL", 0))
        st_c_req, code_c_req, _ = rmf.evaluate_figure_driver_status(
            all_10_ok=True,
            plotted_values_exact_match=True,
            fig6_result=copied_fig6,
            require_full=True,
        )
        self.assertEqual((st_c_req, code_c_req), ("FAIL", 1))

    def test_plotted_values_tuple_vs_list_json_parity_and_mutation_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gen_path = Path(tmp) / "PLOTTED_VALUES_V9.json"
            in_memory_plot_data = {
                "FIGURE_1_ALGORITHM": {
                    "ci_95_tuple": (38.36, 46.64),
                    "nested_tuples": [(1, 2.5), (3, 4.75)],
                }
            }
            rmf.write_json_long(gen_path, in_memory_plot_data)
            ref_json_text = '{"FIGURE_1_ALGORITHM": {"ci_95_tuple": [38.36, 46.64], "nested_tuples": [[1, 2.5], [3, 4.75]]}}'
            self.assertTrue(
                rmf.compare_plotted_values_json_parity(
                    reference_text=ref_json_text,
                    generated_plotted_values_path=gen_path,
                )
            )
            mutated_ref_text = '{"FIGURE_1_ALGORITHM": {"ci_95_tuple": [38.36, 46.65], "nested_tuples": [[1, 2.5], [3, 4.75]]}}'
            self.assertFalse(
                rmf.compare_plotted_values_json_parity(
                    reference_text=mutated_ref_text,
                    generated_plotted_values_path=gen_path,
                )
            )


class TestEngineArtifactManifestAndHistoricalR06Verifiers(unittest.TestCase):
    def test_valid_live_repo_engine_and_r06_manifests(self) -> None:
        repo_root = SCRIPT_DIR.parent.parent
        res = vrb.verify_engine_artifact_manifest(repo_root=repo_root, dry_run=False)
        self.assertEqual(res["status"], "PASS", msg=f"Errors: {res['errors']}, Mismatches: {res['mismatches']}")
        self.assertEqual(res["verified_tracked_files"], 52)
        self.assertEqual(
            res["per_inventory_verified_counts"],
            {
                "frozen_source_files_inventory": 41,
                "frozen_weights_inventory": 3,
                "binary_payload_spec_inventory": 2,
                "build_scripts_and_provenance_inventory": 6,
            },
        )
        self.assertEqual(res["source_crate_file_counts"], {"c1": 19, "arm_a": 19, "nms_helper": 3, "other": 0})

        r06_res = vrb.verify_historical_r06_manifest(repo_root=repo_root, dry_run=False)
        self.assertEqual(r06_res["status"], "PASS", msg=f"Errors: {r06_res['errors']}, Mismatches: {r06_res['mismatches']}")
        self.assertEqual(r06_res["verified_files"], 5)
        self.assertFalse(r06_res["portable_runner_validated"])

    def test_rejects_empty_or_unknown_schema_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Empty object {}
            (root / "ENGINE_ARTIFACT_MANIFEST.json").write_text("{}", encoding="utf-8")
            res_empty = vrb.verify_engine_artifact_manifest(repo_root=root, dry_run=False)
            self.assertEqual(res_empty["status"], "FAIL")
            self.assertEqual(res_empty["verified_tracked_files"], 0)

            # Old / unknown key {"files": []}
            (root / "ENGINE_ARTIFACT_MANIFEST.json").write_text('{"files": []}', encoding="utf-8")
            res_old = vrb.verify_engine_artifact_manifest(repo_root=root, dry_run=False)
            self.assertEqual(res_old["status"], "FAIL")

    def test_corrupting_single_byte_or_unsafe_relpath_fails_closed(self) -> None:
        import json
        import shutil

        repo_root = SCRIPT_DIR.parent.parent
        orig_manifest = json.loads((repo_root / "ENGINE_ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Copy all 52 files referenced in ENGINE_ARTIFACT_MANIFEST.json
            for key in [
                "frozen_source_files_inventory",
                "frozen_weights_inventory",
                "binary_payload_spec_inventory",
                "build_scripts_and_provenance_inventory",
            ]:
                for item in orig_manifest[key]:
                    src = repo_root / item["relpath"]
                    dst = root / item["relpath"]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

            (root / "ENGINE_ARTIFACT_MANIFEST.json").write_text(
                json.dumps(orig_manifest, indent=2), encoding="utf-8"
            )
            res_clean = vrb.verify_engine_artifact_manifest(repo_root=root, dry_run=False)
            self.assertEqual(res_clean["status"], "PASS")

            # Corrupt 1 byte in 1 source file while keeping byte length identical
            first_rel = orig_manifest["frozen_source_files_inventory"][0]["relpath"]
            corrupt_target = root / first_rel
            raw = bytearray(corrupt_target.read_bytes())
            raw[0] ^= 0xFF
            corrupt_target.write_bytes(bytes(raw))

            res_corrupt = vrb.verify_engine_artifact_manifest(repo_root=root, dry_run=False)
            self.assertEqual(res_corrupt["status"], "FAIL")
            self.assertTrue(
                any(m.get("relpath") == first_rel and m.get("error") == "sha256_mismatch" for m in res_corrupt["mismatches"])
            )

            # Restore file and test unsafe '../' relpath rejection
            raw[0] ^= 0xFF
            corrupt_target.write_bytes(bytes(raw))
            bad_manifest = json.loads(json.dumps(orig_manifest))
            bad_manifest["frozen_source_files_inventory"][0]["relpath"] = "../outside.rs"
            (root / "ENGINE_ARTIFACT_MANIFEST.json").write_text(
                json.dumps(bad_manifest, indent=2), encoding="utf-8"
            )
            res_escape = vrb.verify_engine_artifact_manifest(repo_root=root, dry_run=False)
            self.assertEqual(res_escape["status"], "FAIL")
            self.assertTrue(any(m.get("error") == "unsafe_relpath" for m in res_escape["mismatches"]))


class TestFreshBenchmarkRecipesParserAndArchives(unittest.TestCase):
    def test_validates_kite3_cli_commands_including_spaces_bang_and_turkish_unicode(self) -> None:
        import shlex

        argv = [
            "python",
            "launcher/kite3_cli.py",
            "run",
            "--receptor",
            "/tmp/Özel Klasör! 2026/Şğüıöç/1a30/receptor.pdb",
            "--ligand",
            "/tmp/Özel Klasör! 2026/Şğüıöç/1a30/query.sdf",
            "--box",
            "/tmp/Özel Klasör! 2026/Şğüıöç/1a30/box.json",
            "--mode",
            "C1+CNN",
            "--seed",
            "20261201",
            "--gnina-env-json",
            "/tmp/Özel Klasör! 2026/gnina_env.json",
            "--out-dir",
            "/tmp/Özel Klasör! 2026/out",
        ]
        res = rfbr.validate_kite3_command_argv(argv)
        self.assertTrue(res["valid"], msg=f"Unexpected failure: {res}")
        self.assertEqual(res["subcommand"], "run")
        self.assertEqual(res["mode"], "C1+CNN")

        # Verify POSIX shell quoting round-trips back to exact argv via shlex.split
        posix_str = rfbr.format_posix_command(argv)
        self.assertEqual(shlex.split(posix_str, posix=True), argv)

    def test_rejects_nonexistent_entrypoints_flags_and_modes(self) -> None:
        bad_argvs = [
            ["python", "launcher/kite3_dock.py", "--mode", "c1_native"],
            ["python", "launcher/kite3_cli.py", "run", "--receptor", "a.pdb", "--ligand", "b.sdf", "--box-json", "c.json", "--mode", "C1", "--out-dir", "out"],
            ["python", "launcher/kite3_cli.py", "run", "--receptor", "a.pdb", "--ligand", "b.sdf", "--box", "c.json", "--mode", "C1", "--platform", "auto", "--out-dir", "out"],
            ["python", "launcher/kite3_cli.py", "run", "--receptor", "a.pdb", "--ligand", "b.sdf", "--box", "c.json", "--mode", "c1_native", "--out-dir", "out"],
            ["python", "launcher/kite3_cli.py", "batch", "--manifest", "m.json", "--mode", "a_cnn", "--out-dir", "out"],
            ["python", "launcher/kite3_cli.py", "run", "--receptor", "a.pdb", "--ligand", "kristal_ligand.sdf", "--box", "c.json", "--mode", "C1", "--out-dir", "out"],
        ]
        for bad in bad_argvs:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                rfbr.validate_kite3_command_argv(bad)

    def test_missing_archives_fails_closed_without_template_flag_and_never_writes_synthetic_fb0001(self) -> None:
        import json

        repo_root = SCRIPT_DIR.parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_inputs = tmp_path / "empty_inputs"
            empty_repro = tmp_path / "empty_repro"
            out_strict = tmp_path / "out_strict"
            out_tmpl = tmp_path / "out_tmpl"
            empty_inputs.mkdir()
            empty_repro.mkdir()

            # 1. Without --allow-template-only -> exit code 1 and PARTIAL_MISSING_ARCHIVES
            rc_strict = rfbr.main(
                [
                    "--repo-root",
                    str(repo_root),
                    "--inputs-root",
                    str(empty_inputs),
                    "--repro-root",
                    str(empty_repro),
                    "--out-dir",
                    str(out_strict),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_strict, 1)
            rep_strict = json.loads((out_strict / "DRY_RUN_RECIPE_PLAN.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_strict["overall_status"], "PARTIAL_MISSING_ARCHIVES")
            strict_mfs = sorted(p.name for p in (out_strict / "generated_manifests").glob("*.json"))
            self.assertEqual(strict_mfs, ["dev271_smoke_1a30_job.json"])
            for mf in (out_strict / "generated_manifests").glob("*.json"):
                self.assertNotIn("FB_0001", mf.read_text(encoding="utf-8"))

            # 2. With --allow-template-only -> exit code 0 and TEMPLATE_ONLY (not PASS)
            rc_tmpl = rfbr.main(
                [
                    "--repo-root",
                    str(repo_root),
                    "--inputs-root",
                    str(empty_inputs),
                    "--repro-root",
                    str(empty_repro),
                    "--out-dir",
                    str(out_tmpl),
                    "--dry-run",
                    "--allow-template-only",
                ]
            )
            self.assertEqual(rc_tmpl, 0)
            rep_tmpl = json.loads((out_tmpl / "DRY_RUN_RECIPE_PLAN.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_tmpl["overall_status"], "TEMPLATE_ONLY")
            tmpl_mfs = sorted(p.name for p in (out_tmpl / "generated_manifests").glob("*.json"))
            self.assertEqual(tmpl_mfs, ["dev271_smoke_1a30_job.json"])
            for mf in (out_tmpl / "generated_manifests").glob("*.json"):
                self.assertNotIn("FB_0001", mf.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
