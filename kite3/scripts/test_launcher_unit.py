#!/usr/bin/env python3
"""
Offline Unit Test Suite for KITE3 Portable CLI & Stage-2 CNN Launcher (`scripts/test_launcher_unit.py`).
Executes ZERO real scientific docking engine or GNINA invocations (all subprocess calls are mocked).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from launcher.constants import (
    FROZEN_ARTIFACTS,
    FROZEN_SCIENTIFIC_DEFAULTS,
    FROZEN_WEIGHTS,
    OFFICIAL_GNINA_V133_ASSET_METADATA,
    REFERENCE_GNINA_1_3_3_SHA256,
    VALID_MODES,
)
from launcher.gnina_stage2 import (
    build_gnina_runtime_env,
    load_gnina_env_overrides,
    parse_gnina_score_only_stdout,
    probe_gnina_binary,
)
from launcher.kite3_cli import (
    build_arg_parser,
    build_stage1_engine_args,
    load_batch_manifest,
    load_preset,
    normalize_mode,
    run_batch_manifest,
    run_doctor,
    run_single_complex,
    validate_and_parse_docking_result,
)
from launcher.paths_and_wsl import (
    build_wsl_env_command,
    get_install_root,
    get_user_cache_root,
    resolve_and_verify_binary,
    resolve_and_verify_weights_root,
    resolve_user_path,
    sha256_file,
    stage_binary_to_cache_dir,
    stage_wsl_binary_to_cache,
    validate_no_crystal_reference,
    windows_path_to_wsl,
)


class TestKite3LauncherUnit(unittest.TestCase):
    def test_01_mode_normalization_and_presets(self) -> None:
        self.assertEqual(normalize_mode("c1"), "C1")
        self.assertEqual(normalize_mode("A"), "A")
        self.assertEqual(normalize_mode("c1+cnn"), "C1+CNN")
        self.assertEqual(normalize_mode("c1_cnn"), "C1+CNN")
        self.assertEqual(normalize_mode("a+cnn"), "A+CNN")
        self.assertEqual(normalize_mode("arm_a+cnn"), "A+CNN")
        with self.assertRaises(ValueError):
            normalize_mode("unknown_mode")
        with self.assertRaises(ValueError):
            normalize_mode("")

        for m in VALID_MODES:
            preset = load_preset(m, install_root=REPO_ROOT)
            self.assertEqual(preset["mode"], m)
            sci = preset["scientific_parameters"]
            self.assertEqual(sci["ensemble_mode"], "strategy-b")
            self.assertEqual(sci["selector_mode"], "r8_tor_minus3_eclipsed_brake_trace")
            self.assertEqual(float(sci["tor_prior_alpha"]), -3.0)
            self.assertEqual(float(sci["eclipsed_rotor_beta"]), 6.0)
            self.assertEqual(float(sci["eclipsed_rotor_tau"]), 1.0)
            self.assertEqual(float(sci["s03_beta"]), 0.0)
            self.assertEqual(float(sci["s03_delta"]), 1.50)
            self.assertEqual(int(sci["walkers"]), 192)
            self.assertEqual(int(sci["steps"]), 50)
            self.assertEqual(int(sci["cycles"]), 3)
            self.assertEqual(int(sci["seed"]), 20261201)
            if m in ("C1+CNN", "A+CNN"):
                self.assertTrue(preset["stage2_cnn_rescore"])
                s2 = preset["stage2_pipeline"]
                self.assertEqual(s2["pool_source"], "pre_nms_trace.json")
                self.assertEqual(s2["prepare_subcommand"], "prepare-and-verify")
                self.assertEqual(s2["select_subcommand"], "select-b3")
                self.assertEqual(s2["gnina_ensemble"], "default_ensemble")
                self.assertTrue(s2["external_gnina_not_kite3_trained"])
                self.assertFalse(s2["post_top10_shortcut_allowed"])
                self.assertEqual(s2["coordinate_modification"], "none")

    def test_02_wsl_path_translation_spaces_and_turkish_unicode(self) -> None:
        win_tr = r"D:\ Deneme Klasörü \ ŞĞİÖÜÇ \ 1a30"
        wsl_tr = windows_path_to_wsl(win_tr)
        self.assertEqual(wsl_tr, "/mnt/d/ Deneme Klasörü / ŞĞİÖÜÇ / 1a30")

        win_ext = r"\\?\C:\Klasör Adı (Özel)\çğıöşü\poses_top10.sdf"
        self.assertEqual(
            windows_path_to_wsl(win_ext),
            "/mnt/c/Klasör Adı (Özel)/çğıöşü/poses_top10.sdf",
        )

        unc_path = r"\\wsl.localhost\Ubuntu-24.04\home\user\deneme klasörü\env.json"
        self.assertEqual(
            windows_path_to_wsl(unc_path),
            "/home/user/deneme klasörü/env.json",
        )

        posix_already = "/home/user/ŞĞİÖÜÇ klasör/pool_poses.sdf"
        self.assertEqual(windows_path_to_wsl(posix_already), posix_already)

        with self.assertRaises(ValueError):
            windows_path_to_wsl("relative/path/1a30")
        with self.assertRaises(ValueError):
            windows_path_to_wsl("")

        cmd, host_env = build_wsl_env_command(
            linux_cmd=["/path/to/bin", "--out", wsl_tr],
            linux_env={"RAYON_NUM_THREADS": "2", "OMP_NUM_THREADS": "1"},
            wsl_distro="Ubuntu-24.04",
        )
        self.assertEqual(host_env.get("WSLUTF8"), "1")
        self.assertEqual(
            cmd[:5],
            ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env"],
        )
        self.assertIn(wsl_tr, cmd)

        # Real zero-science sh -c positional argv roundtrip test (spaces, Turkish Unicode, literal !, literal $1 / $HOME_NOT_EXPANDED)
        tricky_arg = "örnek path ! literal $1 $HOME_NOT_EXPANDED ŞĞİÖÜÇ"
        probe_linux_cmd = ["sh", "-c", 'printf "<%s>\\n" "$1"', "kite3-probe", tricky_arg]
        if os.name == "nt" and shutil.which("wsl.exe"):
            wsl_probe_cmd, wsl_probe_env = build_wsl_env_command(
                linux_cmd=probe_linux_cmd,
                linux_env={"KITE3_PROBE_ENV": "ok_value"},
            )
            self.assertIn("--exec", wsl_probe_cmd)
            self.assertNotIn("--", wsl_probe_cmd)
            p_probe = subprocess.run(
                wsl_probe_cmd,
                env=wsl_probe_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(p_probe.returncode, 0, msg=f"WSL argv roundtrip failed: {p_probe.stderr}")
            self.assertEqual(p_probe.stdout.strip(), f"<{tricky_arg}>")
        elif shutil.which("sh"):
            p_probe = subprocess.run(
                probe_linux_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(p_probe.returncode, 0)
            self.assertEqual(p_probe.stdout.strip(), f"<{tricky_arg}>")

    def test_03_relative_cwd_resolution_with_spaces_and_unicode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_cwd = Path(tmp) / "Dış Klasör Örneği" / "ŞĞİÖÜÇ_Çalışma"
            ext_cwd.mkdir(parents=True, exist_ok=True)
            rel_in = Path("girdi_klasörü/receptor.pdb")
            resolved = resolve_user_path(rel_in, base_dir=ext_cwd)
            self.assertTrue(resolved.is_absolute())
            self.assertEqual(resolved, (ext_cwd / rel_in).resolve())

    def test_04_drvfs_cache_staging_without_tmp(self) -> None:
        cache_parent_dir: str | None = None
        if os.name != "nt":
            candidate_parents: List[Path] = []
            try:
                candidate_parents.append(get_user_cache_root())
            except ValueError:
                pass
            candidate_parents.append(Path.home() / ".cache")
            try:
                import pwd

                candidate_parents.append(Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache")
            except (ImportError, KeyError, AttributeError):
                pass
            for cand in candidate_parents:
                norm_cand = str(cand.expanduser()).replace("\\", "/")
                if norm_cand and not norm_cand.startswith("/tmp") and "/tmp/" not in f"{norm_cand}/":
                    cand_resolved = cand.expanduser()
                    norm_resolved = str(cand_resolved.resolve()).replace("\\", "/")
                    if not norm_resolved.startswith("/tmp") and "/tmp/" not in f"{norm_resolved}/":
                        cand_resolved.mkdir(parents=True, exist_ok=True)
                        cache_parent_dir = str(cand_resolved)
                        break
            self.assertIsNotNone(
                cache_parent_dir,
                "Could not locate an owned non-/tmp user-cache directory on POSIX for test_04 fixture.",
            )

        with tempfile.TemporaryDirectory() as src_tmp, tempfile.TemporaryDirectory(
            prefix="kite3_ut04_", dir=cache_parent_dir
        ) as cache_tmp:
            src_root = Path(src_tmp)
            cache_tmp_root = Path(cache_tmp)
            fake_cache = cache_tmp_root / "xdg_cache_özel"
            src_dir = src_root / "drvfs_mnt_d"
            src_dir.mkdir(parents=True, exist_ok=True)
            fake_elf = src_dir / "bfhc01_rust_nms_helper"
            payload = b"\x7fELF_FAKE_NMS_HELPER_BINARY_PAYLOAD"
            fake_elf.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()

            env = {"XDG_CACHE_HOME": str(fake_cache), "HOME": str(cache_tmp_root)}
            staged_path, verified_sha = stage_binary_to_cache_dir(
                src_path=fake_elf,
                expected_sha256=expected_sha,
                allow_custom=False,
                env=env,
            )
            self.assertEqual(verified_sha, expected_sha)
            self.assertTrue(staged_path.is_file())
            self.assertIn(expected_sha[:12], str(staged_path))
            norm_staged = str(staged_path).replace("\\", "/")
            self.assertFalse(norm_staged.startswith("/tmp/"))
            self.assertNotIn("/tmp/", norm_staged)

            # Fail closed if SHA-256 does not match and allow_custom=False
            with self.assertRaises(RuntimeError):
                stage_binary_to_cache_dir(
                    src_path=fake_elf,
                    expected_sha256="0" * 64,
                    allow_custom=False,
                    env=env,
                )

            # Fail closed if XDG_CACHE_HOME points to /tmp
            with self.assertRaises(ValueError):
                get_user_cache_root(env={"XDG_CACHE_HOME": "/tmp/bad_cache"})

            # Test Windows -> WSL2 positional-arg staging helper with mocked runner
            recorded_cmds: List[List[str]] = []

            def fake_wsl_runner(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
                recorded_cmds.append(cmd)
                out_str = f"/home/testuser/.cache/kite3/bin/{expected_sha[:12]}/bfhc01_rust_nms_helper\n{expected_sha}\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out_str, stderr="")

            staged_wsl, wsl_sha = stage_wsl_binary_to_cache(
                host_src_path=fake_elf,
                wsl_distro="Ubuntu-24.04",
                expected_sha256=expected_sha,
                allow_custom=False,
                runner=fake_wsl_runner,
            )
            self.assertEqual(wsl_sha, expected_sha)
            self.assertTrue(staged_wsl.endswith(f"/kite3/bin/{expected_sha[:12]}/bfhc01_rust_nms_helper"))
            self.assertEqual(len(recorded_cmds), 1)
            self.assertIn("kite3-stage", recorded_cmds[0])

    def test_05_gnina_dual_schema_env_json_and_stdout_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Schema 1: top-level scalar keys
            env1_p = tdir / "env_top.json"
            env1_p.write_text(
                json.dumps({"LD_LIBRARY_PATH": "/opt/cuda12/lib:/usr/lib/wsl/lib", "OMP_NUM_THREADS": "1"}),
                encoding="utf-8",
            )
            ov1 = load_gnina_env_overrides(gnina_env_json=env1_p, use_wsl=False)
            self.assertEqual(ov1["LD_LIBRARY_PATH"], "/opt/cuda12/lib:/usr/lib/wsl/lib")
            self.assertEqual(ov1["OMP_NUM_THREADS"], "1")

            # Schema 2: nested {"env": {...}} + top-level keys
            env2_p = tdir / "env_nested.json"
            env2_p.write_text(
                json.dumps(
                    {
                        "env": {"LD_LIBRARY_PATH": "/nested/cudnn9/lib", "CUSTOM_NUM": 42},
                        "EXTRA_VAR": "hello",
                    }
                ),
                encoding="utf-8",
            )
            ov2 = load_gnina_env_overrides(gnina_env_json=env2_p, use_wsl=False)
            self.assertEqual(ov2["LD_LIBRARY_PATH"], "/nested/cudnn9/lib")
            self.assertEqual(ov2["CUSTOM_NUM"], "42")
            self.assertEqual(ov2["EXTRA_VAR"], "hello")

            # Auto-discovery of sibling env.json next to gnina_bin
            sib_dir = tdir / "gnina_bundle"
            sib_dir.mkdir()
            fake_gnina = sib_dir / "gnina"
            fake_gnina.write_bytes(b"fake")
            (sib_dir / "env.json").write_text(
                json.dumps({"LD_LIBRARY_PATH": "/sibling/cudnn9/lib"}),
                encoding="utf-8",
            )
            ov_sib = load_gnina_env_overrides(gnina_env_json=None, gnina_bin=fake_gnina, use_wsl=False)
            self.assertEqual(ov_sib["LD_LIBRARY_PATH"], "/sibling/cudnn9/lib")

            rt_gpu = build_gnina_runtime_env(ov_sib, gpu_device="0", cpu_only=False)
            self.assertEqual(rt_gpu["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(rt_gpu["LD_LIBRARY_PATH"], "/sibling/cudnn9/lib")

            rt_cpu = build_gnina_runtime_env(ov_sib, gpu_device="0", cpu_only=True)
            self.assertEqual(rt_cpu["CUDA_VISIBLE_DEVICES"], "")

        # (a) Ordinary fixed-decimal GNINA stdout compatibility test
        sample_stdout = (
            "Using random seed: 0\n"
            "## Name: pose_0\n"
            "Affinity: -8.45123 (kcal/mol)\n"
            "CNNscore: 0.892341\n"
            "CNNaffinity: 7.41239\n"
            "CNNvariance: 0.12345\n"
            "## Name: pose_1\n"
            "Affinity: -7.12000 (-0.25) (kcal/mol)\n"
            "CNNscore: 0.654321\n"
            "CNNaffinity: 6.50112\n"
            "CNNvariance: 0.09876\n"
        )
        affs, cnns, caffs, cvars = parse_gnina_score_only_stdout(sample_stdout, expected_count=2)
        self.assertEqual(affs, [-8.45123, -7.12])
        self.assertEqual(cnns, [0.892341, 0.654321])
        self.assertEqual(caffs, [7.41239, 6.50112])
        self.assertEqual(cvars, [0.12345, 0.09876])

        # (b) Scientific-notation exponent GNINA stdout regression test
        exp_stdout = (
            "Affinity: -7.0 (kcal/mol)\n"
            "CNNscore: 1e-05\n"
            "CNNaffinity: 6.2e-01\n"
            "CNNvariance: 2e-07\n"
            "Affinity: -1.25E+01 (-1.5e-02) (kcal/mol)\n"
            "CNNscore: 9.5E-01\n"
            "CNNaffinity: 7.5e+00\n"
            "CNNvariance: 1.0E-04\n"
        )
        e_affs, e_cnns, e_caffs, e_cvars = parse_gnina_score_only_stdout(exp_stdout, expected_count=2)
        self.assertEqual(e_affs, [-7.0, -12.5])
        self.assertEqual(e_cnns, [1e-05, 0.95])
        self.assertEqual(e_caffs, [0.62, 7.5])
        self.assertEqual(e_cvars, [2e-07, 1e-04])

        # (c) Fail-closed rejection on nan, inf, -inf, malformed trailing characters, and count mismatches
        for bad_stdout in (
            "Affinity: -7.0 (kcal/mol)\nCNNscore: nan\nCNNaffinity: 6.2\nCNNvariance: 0.1\n",
            "Affinity: inf (kcal/mol)\nCNNscore: 0.8\nCNNaffinity: 6.2\nCNNvariance: 0.1\n",
            "Affinity: -7.0 (kcal/mol)\nCNNscore: -inf\nCNNaffinity: 6.2\nCNNvariance: 0.1\n",
            "Affinity: -7.0 (kcal/mol)\nCNNscore: 1.5xyz\nCNNaffinity: 6.2\nCNNvariance: 0.1\n",
            "Affinity: -7.0 (kcal/mol)\nCNNscore: 0.8\nCNNaffinity: 1.2abc\nCNNvariance: 0.1\n",
            "Affinity: -7.0 (kcal/mol)\nCNNscore: 0.8\nCNNaffinity: 6.2\nCNNvariance: 2e-07bad\n",
            "Affinity: -7.0 (kcal/mol)\nCNNscore: 0.8 extra_token\nCNNaffinity: 6.2\nCNNvariance: 0.1\n",
        ):
            with self.assertRaises((ValueError, RuntimeError), msg=f"Did not fail closed on: {bad_stdout!r}"):
                parse_gnina_score_only_stdout(bad_stdout, expected_count=1)

        with self.assertRaises(RuntimeError):
            parse_gnina_score_only_stdout(sample_stdout, expected_count=3)
        with self.assertRaises(ValueError):
            parse_gnina_score_only_stdout(sample_stdout, expected_count=0)

    def test_06_fail_closed_crystal_ligand_and_fixture_1a30_integrity(self) -> None:
        with self.assertRaises(ValueError):
            validate_no_crystal_reference("D:/cases/1a30/kristal_ligand.sdf", role="ligand")
        with self.assertRaises(ValueError):
            validate_no_crystal_reference("/path/to/crystal_ligand.sdf", role="ligand")

        fix_dir = REPO_ROOT / "fixtures" / "1a30"
        self.assertFalse((fix_dir / "kristal_ligand.sdf").exists())
        self.assertFalse((fix_dir / "crystal_ligand.sdf").exists())
        self.assertEqual(
            sha256_file(fix_dir / "receptor.pdb"),
            "a0fdd8ebb0112d71be2c645f49d568f67a1ae953fc4047a5d9aad26846853f2a",
        )
        self.assertEqual(
            sha256_file(fix_dir / "query.sdf"),
            "1200cde08a75bc2a3872f28d70612fedc67faa39f009e7b9e99bf752715f9187",
        )
        self.assertEqual(
            sha256_file(fix_dir / "box.json"),
            "a871dbb0176bf094cec9e256e494beab852eee1f1da69cd238d922c27c2fa750",
        )
        prov = json.loads((fix_dir / "FIXTURE_PROVENANCE.json").read_text(encoding="utf-8"))
        self.assertEqual(prov["pdb_id"], "1A30")
        self.assertEqual(prov["existing_dev_role"], "CASF271_SEEN_DEV")
        self.assertFalse(prov["in_fbench"])

    def test_07_mocked_end_to_end_single_and_batch_and_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            # Create fake install root with custom binaries & weights to test full pipeline offline
            fake_install = troot / "install"
            (fake_install / "presets").mkdir(parents=True)
            for fn in ("c1.json", "a.json", "c1_cnn.json", "a_cnn.json"):
                (fake_install / "presets" / fn).write_bytes((REPO_ROOT / "presets" / fn).read_bytes())

            w_src = fake_install / "weights" / "src" / "track2"
            w_src.mkdir(parents=True)
            (fake_install / "weights" / "src" / "calibrated_weights.json").write_text("{}", encoding="utf-8")
            (fake_install / "weights" / "src" / "track2" / "calibrated_weights.json").write_text("{}", encoding="utf-8")

            bin_win = fake_install / "bin" / "windows-x86_64"
            bin_lin = fake_install / "bin" / "linux-x86_64"
            bin_win.mkdir(parents=True)
            bin_lin.mkdir(parents=True)
            for b in ("kite3_c1.exe", "kite3_arm_a.exe"):
                (bin_win / b).write_bytes(b"MZ_FAKE_PE")
            for b in ("kite3_c1", "kite3_arm_a", "bfhc01_rust_nms_helper"):
                p = bin_lin / b
                p.write_bytes(b"\x7fELF_FAKE")
                p.chmod(0o755)
            fake_gnina = bin_lin / "gnina"
            fake_gnina.write_bytes(b"\x7fELF_FAKE_GNINA")
            fake_gnina.chmod(0o755)

            # Fail closed when custom binaries are used without --allow-custom-binaries
            with self.assertRaises(RuntimeError):
                resolve_and_verify_weights_root(install_root=fake_install, allow_custom=False)
            with self.assertRaises(RuntimeError):
                resolve_and_verify_binary("c1_windows_pe", install_root=fake_install, allow_custom=False)

            fix_dir = REPO_ROOT / "fixtures" / "1a30"
            out_c1 = troot / "runs" / "c1_örnek 1a30"
            out_cnn = troot / "runs" / "c1_cnn_örnek 1a30"

            def mock_runner(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
                cmd_str = " ".join(str(x) for x in cmd)
                # Stage-1 native mock
                if "--selector-mode" in cmd:
                    # Verify CWD was switched to weights_root!
                    self.assertEqual(Path(kwargs["cwd"]).resolve(), (fake_install / "weights").resolve())
                    out_idx = cmd.index("--out") + 1
                    json_idx = cmd.index("--json") + 1
                    trc_idx = cmd.index("--trace-out") + 1
                    Path(cmd[out_idx]).write_text("POSE1\nM  END\n$$$$\n", encoding="utf-8")
                    Path(cmd[json_idx]).write_text(
                        json.dumps(
                            {
                                "poses": [[[1.25, -2.50, 3.75], [4.00, 5.10, -6.20]]],
                                "energies": [-9.5],
                                "rerank_scores": [-11.2],
                                "elapsed_seconds": 0.12,
                            }
                        ),
                        encoding="utf-8",
                    )
                    Path(cmd[trc_idx]).write_text(
                        json.dumps({"pre_nms_candidates": [{"pose_id": "p0"}, {"pose_id": "p1"}], "post_nms_top10_pose_ids": ["p0"]}),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="STAGE1_OK\n", stderr="")

                # WSL staging mock
                if "kite3-stage" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="/home/mock/.cache/kite3/bin/123456789abc/bfhc01_rust_nms_helper\ndeadbeef\n",
                        stderr="",
                    )

                # WSL test -f mock
                if "test" in cmd and "-f" in cmd:
                    if any(str(x).endswith("env.json") for x in cmd):
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

                # sha256sum mock
                if "sha256sum" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout=f"{REFERENCE_GNINA_1_3_3_SHA256}  gnina\n", stderr="")

                # gnina --version mock
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="gnina v1.3.3 master:6fe1ce2\n", stderr="")

                # prepare-and-verify mock
                if "prepare-and-verify" in cmd:
                    # write pool_poses.sdf, b1_poses_top10.sdf, b1_b2_meta.json, b1_verify.json
                    out_cnn.mkdir(parents=True, exist_ok=True)
                    (out_cnn / "pool_poses.sdf").write_text("POOL0\n$$$$\nPOOL1\n$$$$\n", encoding="utf-8")
                    (out_cnn / "b1_poses_top10.sdf").write_text("POSE1\nM  END\n$$$$\n", encoding="utf-8")
                    (out_cnn / "b1_b2_meta.json").write_text(
                        json.dumps(
                            {
                                "n_pool_poses": 2,
                                "b1_matches_native_pose_ids_exact": True,
                                "b1_v2000_molblocks_match_native_exact": True,
                                "b1_sdf_full_bytes_match_native": True,
                                "b1_top10_pose_ids": ["p0"],
                                "native_top10_pose_ids": ["p0"],
                            }
                        ),
                        encoding="utf-8",
                    )
                    (out_cnn / "b1_verify.json").write_text(
                        json.dumps(
                            {
                                "total_jobs": 1,
                                "b1_exact_pose_id_matches": 1,
                                "b1_pose_id_mismatches": 0,
                                "v2000_molblock_exact_matches": 1,
                                "v2000_molblock_mismatches": 0,
                            }
                        ),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

                # gnina --score_only mock
                if "--score_only" in cmd:
                    out_txt = (
                        "Affinity: -8.10 (kcal/mol)\nCNNscore: 0.9100\nCNNaffinity: 7.50\nCNNvariance: 0.05\n"
                        "Affinity: -7.80 (kcal/mol)\nCNNscore: 0.8200\nCNNaffinity: 7.10\nCNNvariance: 0.04\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout=out_txt, stderr="")

                # select-b3 mock
                if "select-b3" in cmd:
                    (out_cnn / "b3_poses_top10.sdf").write_text("B3_POSE1\nM  END\n$$$$\n", encoding="utf-8")
                    (out_cnn / "b3_meta.json").write_text(
                        json.dumps(
                            {
                                "b3_top10_pose_ids": ["p0"],
                                "b3_top10_cnnscores": [0.91],
                                "b3_top10_cnnaffinities": [7.50],
                                "b3_top10_vina_affinities": [-8.10],
                                "b3_top1_pose_id": "p0",
                                "b3_top1_cnnscore": 0.91,
                                "b3_top1_cnnaffinity": 7.50,
                                "b3_top1_vina_affinity": -8.10,
                            }
                        ),
                        encoding="utf-8",
                    )
                    (out_cnn / "b3_summary.json").write_text(
                        json.dumps({"status": "B3_SELECT_ALL_OK", "total_jobs": 1, "total_top10_poses_written": 1}),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

                raise AssertionError(f"Unexpected command in mock_runner: {cmd_str}")

            # 1) Test Stage-1 C1 mocked run
            res_c1 = run_single_complex(
                mode="C1",
                receptor=fix_dir / "receptor.pdb",
                ligand=fix_dir / "query.sdf",
                box=fix_dir / "box.json",
                out_dir=out_c1,
                allow_custom_binaries=True,
                install_root=fake_install,
                runner=mock_runner,
            )
            self.assertEqual(res_c1["mode"], "C1")
            self.assertEqual(res_c1["stage1_native"]["pre_nms_pool_count"], 2)
            self.assertEqual(res_c1["stage1_native"]["top10_pose_count"], 1)

            # 2) Test Stage-2 C1+CNN reusing Stage-1 dir
            res_cnn = run_single_complex(
                mode="C1+CNN",
                receptor=fix_dir / "receptor.pdb",
                ligand=fix_dir / "query.sdf",
                box=fix_dir / "box.json",
                out_dir=out_cnn,
                reuse_stage1_dir=out_c1,
                explicit_gnina_bin=str(fake_gnina),
                allow_custom_binaries=True,
                install_root=fake_install,
                runner=mock_runner,
            )
            self.assertEqual(res_cnn["mode"], "C1+CNN")
            self.assertTrue(res_cnn["reused_stage1"])
            self.assertTrue(res_cnn["stage2_cnn"]["b1_matches_native_pose_ids_exact"])
            self.assertEqual(res_cnn["stage2_cnn"]["b3_top1_cnnscore"], 0.91)

            # 3) Fail-closed if pre_nms_trace.json or kite3_run_summary.json is missing in --reuse-stage1-dir
            incomplete_s1 = troot / "incomplete_stage1"
            incomplete_s1.mkdir()
            (incomplete_s1 / "poses_top10.sdf").write_text("POSE1\n$$$$\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_cnn_out",
                    reuse_stage1_dir=incomplete_s1,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=mock_runner,
                )

            # 4) Strict --reuse-stage1-dir provenance & content-hash binding tests (asserting 0 subprocess calls!)
            import shutil as _shutil

            zero_call_counter = [0]

            def fail_if_called_runner(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess:
                zero_call_counter[0] += 1
                raise AssertionError(f"Subprocess should NOT be invoked on provenance failure: {cmd}")

            # (i) C1 cache passed to A+CNN -> fail closed with 0 subprocess calls
            with self.assertRaises(ValueError):
                run_single_complex(
                    mode="A+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_arm_out",
                    reuse_stage1_dir=out_c1,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            # (ii) Wrong --seed passed to C1+CNN -> fail closed with 0 subprocess calls
            with self.assertRaises(ValueError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_seed_out",
                    reuse_stage1_dir=out_c1,
                    seed=999999,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            # (iii) Modified receptor.pdb / query.sdf / box.json -> fail closed with 0 subprocess calls
            mod_inputs = troot / "mod_inputs"
            mod_inputs.mkdir()
            mod_rec = mod_inputs / "receptor.pdb"
            mod_lig = mod_inputs / "query.sdf"
            mod_box = mod_inputs / "box.json"
            mod_rec.write_bytes((fix_dir / "receptor.pdb").read_bytes() + b"\nREMARK MODIFIED\n")
            mod_lig.write_bytes((fix_dir / "query.sdf").read_bytes() + b"\n")
            mod_box.write_bytes((fix_dir / "box.json").read_bytes() + b" ")

            for kw_override in (
                {"receptor": mod_rec},
                {"ligand": mod_lig},
                {"box": mod_box},
            ):
                base_kwargs: dict[str, Any] = {
                    "mode": "C1+CNN",
                    "receptor": fix_dir / "receptor.pdb",
                    "ligand": fix_dir / "query.sdf",
                    "box": fix_dir / "box.json",
                    "out_dir": troot / "bad_input_out",
                    "reuse_stage1_dir": out_c1,
                    "explicit_gnina_bin": str(fake_gnina),
                    "allow_custom_binaries": True,
                    "install_root": fake_install,
                    "runner": fail_if_called_runner,
                }
                base_kwargs.update(kw_override)
                with self.assertRaises(ValueError):
                    run_single_complex(**base_kwargs)
                self.assertEqual(zero_call_counter[0], 0)

            # (iv) Tampered pre_nms_trace.json or poses_top10.sdf -> fail closed with 0 subprocess calls
            tampered_trace_dir = troot / "tampered_trace_s1"
            _shutil.copytree(out_c1, tampered_trace_dir)
            (tampered_trace_dir / "pre_nms_trace.json").write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_trace_out",
                    reuse_stage1_dir=tampered_trace_dir,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            tampered_sdf_dir = troot / "tampered_sdf_s1"
            _shutil.copytree(out_c1, tampered_sdf_dir)
            (tampered_sdf_dir / "poses_top10.sdf").write_text("TAMPERED_SDF\n$$$$\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_sdf_out",
                    reuse_stage1_dir=tampered_sdf_dir,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            # (v) Missing kite3_run_summary.json -> fail closed with 0 subprocess calls
            no_summary_dir = troot / "no_summary_s1"
            _shutil.copytree(out_c1, no_summary_dir)
            (no_summary_dir / "kite3_run_summary.json").unlink()
            with self.assertRaises(FileNotFoundError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_nosum_out",
                    reuse_stage1_dir=no_summary_dir,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            # (vi) Positive test: valid Stage-1 cache moved/copied to a renamed folder passes content-hash binding!
            moved_s1_dir = troot / "taşınmış_klasör_ŞĞİÖÜÇ_1a30"
            _shutil.copytree(out_c1, moved_s1_dir)
            res_moved_cnn = run_single_complex(
                mode="C1+CNN",
                receptor=fix_dir / "receptor.pdb",
                ligand=fix_dir / "query.sdf",
                box=fix_dir / "box.json",
                out_dir=out_cnn,
                reuse_stage1_dir=moved_s1_dir,
                explicit_gnina_bin=str(fake_gnina),
                allow_custom_binaries=True,
                install_root=fake_install,
                runner=mock_runner,
            )
            self.assertEqual(res_moved_cnn["mode"], "C1+CNN")
            self.assertTrue(res_moved_cnn["reused_stage1"])
            self.assertEqual(Path(res_moved_cnn["reused_stage1_dir"]).resolve(), moved_s1_dir.resolve())

            # (vii) Install root layout validation (fail-closed on bare directory without presets/weights)
            bare_dir = troot / "bare_site_packages"
            bare_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                get_install_root(bare_dir, validate_layout=True)
            self.assertEqual(get_install_root(fake_install, validate_layout=True), fake_install.resolve())

            # (viii) seed=0 positive and negative provenance binding tests (0 real engine calls)
            out_c1_seed0 = troot / "runs" / "c1_seed0"
            res_c1_s0 = run_single_complex(
                mode="C1",
                receptor=fix_dir / "receptor.pdb",
                ligand=fix_dir / "query.sdf",
                box=fix_dir / "box.json",
                out_dir=out_c1_seed0,
                seed=0,
                allow_custom_binaries=True,
                install_root=fake_install,
                runner=mock_runner,
            )
            self.assertEqual(res_c1_s0["seed"], 0)
            self.assertEqual(res_c1_s0["stage1_native"]["seed"], 0)

            # Positive: seed=0 Stage-1 cache accepted by C1+CNN with --seed 0
            res_cnn_s0 = run_single_complex(
                mode="C1+CNN",
                receptor=fix_dir / "receptor.pdb",
                ligand=fix_dir / "query.sdf",
                box=fix_dir / "box.json",
                out_dir=out_cnn,
                reuse_stage1_dir=out_c1_seed0,
                seed=0,
                explicit_gnina_bin=str(fake_gnina),
                allow_custom_binaries=True,
                install_root=fake_install,
                runner=mock_runner,
            )
            self.assertEqual(res_cnn_s0["seed"], 0)

            # Negative: seed=0 cache rejected by --seed 1 (0 subprocess calls)
            with self.assertRaises(ValueError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_s0_to_s1",
                    reuse_stage1_dir=out_c1_seed0,
                    seed=1,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            # Negative: seed=20261201 cache rejected by --seed 0 (0 subprocess calls)
            with self.assertRaises(ValueError):
                run_single_complex(
                    mode="C1+CNN",
                    receptor=fix_dir / "receptor.pdb",
                    ligand=fix_dir / "query.sdf",
                    box=fix_dir / "box.json",
                    out_dir=troot / "bad_default_to_s0",
                    reuse_stage1_dir=out_c1,
                    seed=0,
                    explicit_gnina_bin=str(fake_gnina),
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)

            # (ix) Strict Rust DockingResult array schema validation & negative tests
            valid_dr = {
                "poses": [[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
                "energies": [-9.5, -8.4],
                "rerank_scores": [-53.2, -48.1],
                "elapsed_seconds": 3.23,
            }
            parsed_dr = validate_and_parse_docking_result(valid_dr)
            self.assertEqual(parsed_dr["n_top10"], 2)
            self.assertEqual(parsed_dr["top1_energy"], -9.5)
            self.assertEqual(parsed_dr["top1_rerank"], -53.2)
            self.assertEqual(parsed_dr["elapsed_seconds"], 3.23)

            for bad_dr in (
                {"poses": [], "energies": [], "rerank_scores": []},
                {"poses": [{"energy": -9.5}], "energies": [-9.5], "rerank_scores": [-11.2]},
                {"poses": [[[1.0, 2.0, 3.0]]], "energies": [-9.5, -8.0], "rerank_scores": [-11.2]},
                {"poses": [[[1.0, 2.0, 3.0]]], "energies": [-9.5], "rerank_scores": [-11.2, -10.0]},
                {"poses": [[[1.0, 2.0]]], "energies": [-9.5], "rerank_scores": [-11.2]},
                {"poses": [[[1.0, float("nan"), 3.0]]], "energies": [-9.5], "rerank_scores": [-11.2]},
                {"poses": [[[1.0, 2.0, 3.0]]], "energies": [float("inf")], "rerank_scores": [-11.2]},
                {"poses": [[[1.0, 2.0, 3.0]]], "energies": [-9.5], "rerank_scores": [float("-inf")]},
                {"poses": [[[1.0, 2.0, 3.0]]], "energies": [-9.5], "rerank_scores": [-11.2], "elapsed_seconds": float("nan")},
            ):
                with self.assertRaises(ValueError):
                    validate_and_parse_docking_result(bad_dr)

            # (x) Batch manifest multi-seed job_id derivation, collision rejection, and traversal containment guards
            rec_str = str(fix_dir / "receptor.pdb")
            lig_str = str(fix_dir / "query.sdf")
            box_str = str(fix_dir / "box.json")

            # Positive: two rows with complex_id="1A30", seed=0 and seed=1, no explicit job_id/out_dir
            multiseed_manifest = troot / "batch_multiseed_ok.json"
            multiseed_out_root = troot / "batch_multiseed_runs"
            multiseed_manifest.write_text(
                json.dumps(
                    [
                        {"complex_id": "1A30", "seed": 0, "receptor": rec_str, "ligand": lig_str, "box": box_str},
                        {"complex_id": "1A30", "seed": 1, "receptor": rec_str, "ligand": lig_str, "box": box_str},
                    ]
                ),
                encoding="utf-8",
            )
            parsed_jobs = load_batch_manifest(multiseed_manifest, default_out_root=multiseed_out_root, default_seed=20261201)
            self.assertEqual(len(parsed_jobs), 2)
            self.assertEqual(parsed_jobs[0]["job_id"], "1A30_seed0")
            self.assertEqual(parsed_jobs[1]["job_id"], "1A30_seed1")
            self.assertEqual(parsed_jobs[0]["out_dir"], (multiseed_out_root / "1A30_seed0").resolve())
            self.assertEqual(parsed_jobs[1]["out_dir"], (multiseed_out_root / "1A30_seed1").resolve())
            self.assertNotEqual(parsed_jobs[0]["out_dir"], parsed_jobs[1]["out_dir"])

            batch_summary = run_batch_manifest(
                mode="C1",
                manifest_path=multiseed_manifest,
                out_dir=multiseed_out_root,
                allow_custom_binaries=True,
                install_root=fake_install,
                runner=mock_runner,
            )
            self.assertEqual(batch_summary["completed_jobs"], 2)
            self.assertTrue((multiseed_out_root / "1A30_seed0" / "kite3_run_summary.json").is_file())
            self.assertTrue((multiseed_out_root / "1A30_seed1" / "kite3_run_summary.json").is_file())

            # Negative 1: duplicate explicit job_id (rejected BEFORE any mkdir or subprocess!)
            dup_jid_manifest = troot / "batch_dup_jid.json"
            dup_jid_out_root = troot / "never_created_dup_jid_out"
            dup_jid_manifest.write_text(
                json.dumps(
                    [
                        {
                            "job_id": "same_job",
                            "complex_id": "1A30",
                            "seed": 0,
                            "out_dir": str(troot / "explicit_a"),
                            "receptor": rec_str,
                            "ligand": lig_str,
                            "box": box_str,
                        },
                        {
                            "job_id": "same_job",
                            "complex_id": "1A30",
                            "seed": 1,
                            "out_dir": str(troot / "explicit_b"),
                            "receptor": rec_str,
                            "ligand": lig_str,
                            "box": box_str,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                run_batch_manifest(
                    mode="C1",
                    manifest_path=dup_jid_manifest,
                    out_dir=dup_jid_out_root,
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)
            self.assertFalse(dup_jid_out_root.exists())

            # Negative 2a: duplicate complex_id + identical seed without explicit job_id/out_dir
            dup_seed_manifest = troot / "batch_dup_seed.json"
            dup_seed_out_root = troot / "never_created_dup_seed_out"
            dup_seed_manifest.write_text(
                json.dumps(
                    [
                        {"complex_id": "1A30", "seed": 0, "receptor": rec_str, "ligand": lig_str, "box": box_str},
                        {"complex_id": "1A30", "seed": 0, "receptor": rec_str, "ligand": lig_str, "box": box_str},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                run_batch_manifest(
                    mode="C1",
                    manifest_path=dup_seed_manifest,
                    out_dir=dup_seed_out_root,
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)
            self.assertFalse(dup_seed_out_root.exists())

            # Negative 2b: distinct job_ids pointing to the same resolved out_dir
            shared_out = troot / "shared_target_dir"
            dup_outdir_manifest = troot / "batch_dup_outdir.json"
            dup_outdir_root = troot / "never_created_dup_outdir_root"
            dup_outdir_manifest.write_text(
                json.dumps(
                    [
                        {
                            "job_id": "job_one",
                            "complex_id": "1A30",
                            "seed": 0,
                            "out_dir": str(shared_out),
                            "receptor": rec_str,
                            "ligand": lig_str,
                            "box": box_str,
                        },
                        {
                            "job_id": "job_two",
                            "complex_id": "1A30",
                            "seed": 1,
                            "out_dir": str(shared_out / "."),
                            "receptor": rec_str,
                            "ligand": lig_str,
                            "box": box_str,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                run_batch_manifest(
                    mode="C1",
                    manifest_path=dup_outdir_manifest,
                    out_dir=dup_outdir_root,
                    allow_custom_binaries=True,
                    install_root=fake_install,
                    runner=fail_if_called_runner,
                )
            self.assertEqual(zero_call_counter[0], 0)
            self.assertFalse(dup_outdir_root.exists())

            # Negative 3: job_id traversal / escape attempts when deriving out_dir = out_root / job_id
            for idx_bad, bad_jid in enumerate(
                (
                    "",
                    "   ",
                    ".",
                    "..",
                    "../escape",
                    "sub/../escape",
                    "..\\escape",
                    "C:\\escape",
                    "/abs/escape",
                    "drive:colon",
                )
            ):
                bad_jid_manifest = troot / f"batch_bad_jid_{idx_bad}.json"
                bad_jid_out_root = troot / f"never_created_bad_jid_{idx_bad}"
                bad_jid_manifest.write_text(
                    json.dumps(
                        [
                            {
                                "job_id": bad_jid,
                                "complex_id": "1A30",
                                "seed": 0,
                                "receptor": rec_str,
                                "ligand": lig_str,
                                "box": box_str,
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError, msg=f"Expected ValueError for unsafe job_id={bad_jid!r}"):
                    run_batch_manifest(
                        mode="C1",
                        manifest_path=bad_jid_manifest,
                        out_dir=bad_jid_out_root,
                        allow_custom_binaries=True,
                        install_root=fake_install,
                        runner=fail_if_called_runner,
                    )
                self.assertEqual(zero_call_counter[0], 0)
                self.assertFalse(bad_jid_out_root.exists())

    def test_08_real_wrapper_exit_codes_and_foreign_cwd_with_bang_and_unicode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            foreign_cwd = Path(tmp) / "dış klasör ! örnek_ŞĞİÖÜÇ"
            foreign_cwd.mkdir(parents=True, exist_ok=True)

            cmd_wrapper = REPO_ROOT / "kite3.cmd"
            ps1_wrapper = REPO_ROOT / "kite3.ps1"
            sh_wrapper = REPO_ROOT / "kite3"

            self.assertTrue(cmd_wrapper.is_file())
            self.assertTrue(ps1_wrapper.is_file())
            self.assertTrue(sh_wrapper.is_file())
            self.assertEqual(sh_wrapper.read_bytes().count(b"\r\n"), 0)

            if os.name == "nt":
                for use_custom_py in (True, False):
                    env = os.environ.copy()
                    if use_custom_py:
                        env["KITE3_PYTHON"] = sys.executable
                    else:
                        env.pop("KITE3_PYTHON", None)

                    # 1. --help -> returncode == 0
                    p_help = subprocess.run(
                        [str(cmd_wrapper), "--help"],
                        cwd=str(foreign_cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(p_help.returncode, 0, msg=f"kite3.cmd --help failed: {p_help.stderr}")

                    # 2. --root-audit-invalid-option -> returncode == 2
                    p_inv = subprocess.run(
                        [str(cmd_wrapper), "--root-audit-invalid-option"],
                        cwd=str(foreign_cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        p_inv.returncode,
                        2,
                        msg=f"kite3.cmd invalid option expected rc=2 (custom_py={use_custom_py}), got {p_inv.returncode}",
                    )

                    # 3. Missing --receptor -> returncode == 2
                    p_miss = subprocess.run(
                        [str(cmd_wrapper), "run", "--mode", "C1"],
                        cwd=str(foreign_cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(p_miss.returncode, 2)

                # Test kite3.ps1 via powershell
                p_ps1_inv = subprocess.run(
                    ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1_wrapper), "--root-audit-invalid-option"],
                    cwd=str(foreign_cwd),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p_ps1_inv.returncode, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
