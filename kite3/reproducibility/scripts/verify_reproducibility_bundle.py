#!/usr/bin/env python3
"""
Relocatable integrity, cold-SHA256, and scientific-invariant verifier for the
KITE3 (BFHC-01 / V9) release and manuscript reproducibility bundle.

Verifies:
  1. Tracked repository files: frozen runtime weights, ENGINE_ARTIFACT_MANIFEST.json,
     and the seen-DEV 1A30 fixture (including strict prohibition of kristal_ligand.sdf
     in runtime fixture inputs).
  2. Frozen KITE3 engine & helper binaries (Windows PE and Linux x86_64 ELF) when
     --bin-root or <repo-root>/bin is present.
  3. Sealed KITE3_BFHC01_V9_Reproducibility_Capsule.zip (5,743,329 B,
     SHA-256 a7bd53f36981a4236ca842434f2e6357cad553a084f849bbd60b8b2de6cd20f6)
     plus in-stream SHA-256 verification of all 189 bundled files listed in
     CAPSULE_MANIFEST_SHA256.json AND cold-source scientific invariants:
       - `02_prep_and_evaluators/f0_protocol/protocol_freeze.json`:
         `release_from == "2023-06-01"`, `release_to == "2026-09-30"`,
         `method == "X-RAY DIFFRACTION"`, `resolution_max == 2.5`, `r_free_max == 0.3`,
         `rscc_min == 0.9`, `completeness == 1.0`, `formula_weight_min == 200`,
         `formula_weight_max == 800`, `heavy_max == 85`, `plinder_min_heavy == 5`,
         `plinder_min_c == 2`, `plinder_max_charge == 6`, `plinder_max_linker == 12`,
         `distance == 4.0`, `cluster_cap == 3`, `sequence_identity == 0.3`,
         `coverage == 0.5`, `cov_mode == 0`, `ligand_tanimoto == 0.7`,
         `fingerprint_bits == 2048`, `fingerprint_radius == 2`,
         `total_min == 1000`, `new_target_min == 200`.
       - `03_task_tables_and_ledgers/casf271_dev/c22_fold_manifest.json`:
         `n_connected_components == 4`, `n_folds == 4`, `n_complexes == 271`,
         `n_blocks == 813`, validation block counts `[768, 15, 15, 15]`.
       - `03_task_tables_and_ledgers/external60/EXTERNAL60_PER_TASK_TABLE.csv`:
         `180` unique complex-seed task rows (`60` complexes x `3` seeds
         `42, 142, 242`), `7` method column groups (`1,260` cells:
         `720` KITE3 2x2 factorial slots + `540` baseline cells across VINA, QVINA2, KITE3_R8B).
  4. Repository-wide factual & lineage invariants across all JSON/Markdown files in
     --repo-root (failing closed on prohibited template errors or unrelated KITE2 archives).
  5. F_Bench Zenodo dataset deposit archives and MANUSCRIPT_REPRODUCIBILITY staged
     archives (including the recovered original frozen Boltz-2 MSA archive
     `kite_benchf_msas.tar.gz`, 1,635,360,166 B, SHA-256 fcbe8e37...).

Supports --repro-root, --repo-root, --capsule-zip, --fbench-dir, --bin-root,
--dry-run, --allow-partial, and --out-json. Zero scientific engine invocations.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional


EXPECTED_WEIGHTS = {
    "weights/src/calibrated_weights.json": {
        "bytes": 2608,
        "sha256": "5c4df40f36528ada67d18efbd5a5d89c12bb1fdf5842f260ef96d2a136a7666c",
    },
    "weights/src/track2/calibrated_weights.json": {
        "bytes": 2783,
        "sha256": "ebc7e71a317bbc7359c4a562d6576fc21e8a9389101ddea420e97b5e2e92b69b",
    },
}

EXPECTED_FIXTURE_1A30 = {
    "fixtures/1a30/receptor.pdb": {
        "bytes": 122800,
        "sha256": "a0fdd8ebb0112d71be2c645f49d568f67a1ae953fc4047a5d9aad26846853f2a",
    },
    "fixtures/1a30/query.sdf": {
        "bytes": 2275,
        "sha256": "1200cde08a75bc2a3872f28d70612fedc67faa39f009e7b9e99bf752715f9187",
    },
    "fixtures/1a30/box.json": {
        "bytes": 298,
        "sha256": "a871dbb0176bf094cec9e256e494beab852eee1f1da69cd238d922c27c2fa750",
    },
}

EXPECTED_BINARIES = {
    "windows-x86_64/kite3_c1.exe": {
        "bytes": 3382784,
        "sha256": "f18b63cbc71895ede5c3e7f93dbbb308460f12de7b9114a8f29f0d0f0e14811e",
    },
    "windows-x86_64/kite3_arm_a.exe": {
        "bytes": 3422208,
        "sha256": "b7707554b80047e771da255f915a7e539ad5ee557ebb597361d06e9e6c2d4c7f",
    },
    "linux-x86_64/kite3_c1": {
        "bytes": 3467288,
        "sha256": "69c4f484bf52b961a0209d80feb7cd8c0bf90b5bb569e7c3eadeb7912b6e47eb",
    },
    "linux-x86_64/kite3_arm_a": {
        "bytes": 3506480,
        "sha256": "316aa8ee3c7ab8ee9d5b6c51e5fc9b90e481d8e6724a1c7836d91dc6af330694",
    },
    "linux-x86_64/bfhc01_rust_nms_helper": {
        "bytes": 1412592,
        "sha256": "5967b12f549e9c41b126a737937cf1b37cff95fa38303d706712ecfe507b9a16",
    },
}

EXPECTED_CAPSULE_ZIP = {
    "filename": "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
    "bytes": 5743329,
    "sha256": "a7bd53f36981a4236ca842434f2e6357cad553a084f849bbd60b8b2de6cd20f6",
    "zip_entry_count": 190,
    "bundled_manifest_file_count": 189,
}

EXPECTED_FBENCH_ARCHIVES = {
    "fbench-v1.0.0-bfhc01-manifests-curation-and-reconstruction.zip": {
        "bytes": 2704742,
        "sha256": "0fc4194c1382cb64d59d35224f1361fcb39e027064e9cdcb21d5ba820ef9e273",
    },
    "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz": {
        "bytes": 119141710,
        "sha256": "fc587bbda74ccd06b88ec2cae1972cb4a2523ad582557434665d09b872b630b9",
    },
}

EXPECTED_MANUSCRIPT_REPRODUCIBILITY_FILES = {
    "KITE3_BFHC01_V9_Reproducibility_Capsule.zip": {
        "bytes": 5743329,
        "sha256": "a7bd53f36981a4236ca842434f2e6357cad553a084f849bbd60b8b2de6cd20f6",
    },
    "v9-manuscript-analysis-and-figure-sources.zip": {
        "bytes": 24889884,
        "sha256": "03adfb47871844918579b206c0621dd6c20012ce294afe36bd7511caf3994a40",
    },
    "KITE3_BFHC01_V9_LaTeX_ve_R_Kaynak.zip": {
        "bytes": 38173275,
        "sha256": "9cc192ea5b844b936550f89439ea8e3e798975a88e16e7c1e8e00766d55ec1e7",
    },
    "KITE3_BFHC01_Turkce_Makale_V9.pdf": {
        "bytes": 3655491,
        "sha256": "1f577788539799f7a10f0d59024c13ead13c8aa631e7f03a040bb6b57f635082",
    },
    "KITE3_BFHC01_Turkce_Makale_V9.docx": {
        "bytes": 3580180,
        "sha256": "cccba0325a67543ed84b5eb58526fd681633f5b76ac77cf2740cb2a6cdba4ab7",
    },
    "9vmc-v1.0.0-bfhc01-eight-arms-poses-and-fig6-assets.tar.gz": {
        "bytes": 31620463,
        "sha256": "66a2a8827ced8b77a44f6864114a4ccb9c1a8e3c8cbd43913e685ffadc1c930e",
    },
    "external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz": {
        "bytes": 10165702,
        "sha256": "9fafa70a0436ccad0d71630ab2651a8f578b1c1916b94b869a6015053f47c6ff",
    },
    "external60-v1.0.0-bfhc01-measured-poses-and-scores.tar.gz": {
        "bytes": 194422907,
        "sha256": "4e6afaea62d46724694f7e103765cd99cbfa727c3a9427f981a88c3bee411414",
    },
    "external60-v1.0.0-bfhc01-prenms-traces.tar.gz": {
        "bytes": 141733209,
        "sha256": "7c56643905729f959a30d1c1a307a2583c1251e7312db9850389be3c248ab7a7",
    },
    "boltz_colab_package.tar.gz": {
        "bytes": 1057582,
        "sha256": "9ce684d4a2f04dcfcb9b77b3be9e9321773425bdd060ccaf37b5182621d02763",
    },
    "kite_benchf_msas.tar.gz": {
        "bytes": 1635360166,
        "sha256": "fcbe8e37a0c8b0cff78d6b86a92f68cc57a50a23cd8083e7916f41900afda523",
    },
    "boltz2-v1.0.0-bfhc01-msa-provenance-and-k24-aligned-poses.tar.gz": {
        "bytes": 56732697,
        "sha256": "53b91db822aa829f630598d514ef10af501ba335faf0f9da663f47da9a269bdc",
    },
    "dev271-v1.0.0-bfhc01-oof-ablation-and-input-pins.tar.gz": {
        "bytes": 58694856,
        "sha256": "d89e14921f183ceb451dd7f650f13475e8dc7126122a78a7422a71256a483066",
    },
    "r06-speed96-v1.0.0-bfhc01-raw-telemetry-and-logs.tar.gz": {
        "bytes": 163513032,
        "sha256": "dcc5dbb2b1faa2075dfbe52c459f03b4953c9835df810293ea6213c7f5c99c88",
    },
    "r06-speed96-v1.0.0-bfhc01-prenms-traces.tar.gz": {
        "bytes": 153035973,
        "sha256": "14be4f2f75f3d0a7e9b9c0a945e38a5a3d3ed0e43dd4c3e5f2797960282afcd3",
    },
    "fbench-v1.0.0-bfhc01-docked-ligands-and-sonuclar-3seed.tar.gz": {
        "bytes": 55213341,
        "sha256": "b74d6b74a6e5b8b4d7d5e1e7471a54ba4f9fc14ce524804f6e073f0f5b98279d",
    },
    "fbench-v1.0.0-bfhc01-kite3-arm-a-and-c1-3seed-poses-and-scores.tar.gz": {
        "bytes": 410764214,
        "sha256": "71f42b3b5beb278ef088e339e92d6a98a66573d43f751de65a672ff5f7beb20f",
    },
    "fbench-v1.0.0-bfhc01-kite3-arm-a-3seed-prenms-pools.tar.gz": {
        "bytes": 1492680140,
        "sha256": "231755a6fa87642bbc799b73b43a20cd4a1b1dd989f5922d241a501be9c9986a",
    },
    "fbench-v1.0.0-bfhc01-kite3-c1-3seed-prenms-pools.tar.gz": {
        "bytes": 1496709438,
        "sha256": "592aff843f525396e5be90d4e858718ed32581c25ab2691f526d0905b6b896fa",
    },
    "truba_runs_4188_poses_and_telemetry.tar.gz": {
        "bytes": 1160208577,
        "sha256": "6a34b5978d24b7b9b95d806ab48f4814531c1842d36b79b71ca66b04b4be4055",
    },
    "fbench-v1.0.0-bfhc01-comparator-raw-outputs-05-ham-ciktilar.tar.gz": {
        "bytes": 659007173,
        "sha256": "428464410103f33687101e94a8ec907cbdf7411dc9031cdca097142ec46915bf",
    },
    "poses_bench_f_1396_all_engines.tar.gz": {
        "bytes": 18562471,
        "sha256": "25e6acccfad678dfb4cb5b07f6af68512d95b3af464cd0f8fdadf7648e447065",
    },
    "fbench-v1.0.0-bfhc01-upstream-rcsb-raw-downloads.tar.gz": {
        "bytes": 3793776930,
        "sha256": "8131fc5c82a0847e0dfb7c54847cd5a1e68ea8645447db91064bf6dfc8cc444c",
    },
    "FBENCH_RAW_OUTPUTS_COLD_INVENTORY.json": {
        "bytes": 10742,
        "sha256": "6619355bf801a887431bd134c1d96a31650156473591b6da98556be82de0b556",
    },
    "MANUSCRIPT_REPRODUCIBILITY_INDEX.json": {
        "bytes": 35910,
        "sha256": "7033ee12977880b4b3d6affab1e943286f2a4816edfc0f403af859e986ad3db9",
    },
    "MANUSCRIPT_REPRODUCIBILITY_INDEX.md": {
        "bytes": 10918,
        "sha256": "a5611883d52dea5386c37a645889979814c6ec36c3065fbbe30a26c65859b268",
    },
    "SHA256SUMS": {
        "bytes": 2966,
        "sha256": "d6277d3dd5500f11a34de100b9276b2368d56769f682e9ffb28f9e049640c6a7",
    },
}

EXPECTED_F0_THRESHOLDS = {
    "cluster_cap": 3,
    "completeness": 1.0,
    "cov_mode": 0,
    "coverage": 0.5,
    "distance": 4.0,
    "elements": ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"],
    "fingerprint_bits": 2048,
    "fingerprint_radius": 2,
    "formula_weight_max": 800,
    "formula_weight_min": 200,
    "heavy_max": 85,
    "ligand_tanimoto": 0.7,
    "method": "X-RAY DIFFRACTION",
    "new_target_min": 200,
    "plinder_max_charge": 6,
    "plinder_max_linker": 12,
    "plinder_min_c": 2,
    "plinder_min_heavy": 5,
    "r_free_max": 0.3,
    "release_from": "2023-06-01",
    "release_to": "2026-09-30",
    "resolution_max": 2.5,
    "rscc_min": 0.9,
    "sequence_identity": 0.3,
    "total_min": 1000,
}


def win_long(p: Path) -> str:
    s = os.path.abspath(str(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(win_long(p), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file_record(
    fpath: Path,
    expected_bytes: Optional[int],
    expected_sha256: Optional[str],
    dry_run: bool,
    label: str,
) -> Dict[str, Any]:
    exists = os.path.isfile(win_long(fpath))
    if not exists:
        return {
            "label": label,
            "path": fpath.name,
            "exists": False,
            "expected_bytes": expected_bytes,
            "expected_sha256": expected_sha256,
            "status": "MISSING",
        }
    actual_bytes = os.stat(win_long(fpath)).st_size
    size_ok = expected_bytes is None or actual_bytes == expected_bytes
    if dry_run:
        return {
            "label": label,
            "path": fpath.name,
            "exists": True,
            "actual_bytes": actual_bytes,
            "expected_bytes": expected_bytes,
            "size_match": size_ok,
            "status": "DRY_RUN_OK" if size_ok else "SIZE_MISMATCH",
        }
    actual_sha = sha256_file(fpath)
    sha_ok = expected_sha256 is None or actual_sha.lower() == expected_sha256.lower()
    ok = size_ok and sha_ok
    return {
        "label": label,
        "path": fpath.name,
        "exists": True,
        "actual_bytes": actual_bytes,
        "expected_bytes": expected_bytes,
        "size_match": size_ok,
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha256,
        "sha256_match": sha_ok,
        "status": "PASS" if ok else "HASH_OR_SIZE_MISMATCH",
    }


def verify_capsule_zip_internal(cap_zip_path: Path, dry_run: bool) -> Dict[str, Any]:
    outer = check_file_record(
        cap_zip_path,
        EXPECTED_CAPSULE_ZIP["bytes"],
        EXPECTED_CAPSULE_ZIP["sha256"],
        dry_run=dry_run,
        label="KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
    )
    if not outer["exists"]:
        return {
            "outer_zip": outer,
            "internal_manifest_check": {"status": "MISSING"},
            "scientific_invariants_check": {"status": "MISSING"},
        }
    if dry_run:
        return {
            "outer_zip": outer,
            "internal_manifest_check": {"status": "DRY_RUN_SKIPPED"},
            "scientific_invariants_check": {"status": "DRY_RUN_SKIPPED"},
        }

    with zipfile.ZipFile(win_long(cap_zip_path), "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        manifest_entry = "KITE3_BFHC01_V9_Reproducibility_Capsule/CAPSULE_MANIFEST_SHA256.json"
        if manifest_entry not in names:
            return {
                "outer_zip": outer,
                "internal_manifest_check": {
                    "status": "FAIL",
                    "reason": f"Missing {manifest_entry} inside capsule ZIP",
                },
                "scientific_invariants_check": {"status": "FAIL"},
            }
        manifest = json.loads(zf.read(manifest_entry).decode("utf-8"))
        bundled = manifest.get("bundled_capsule_files", [])
        mismatches: List[Dict[str, Any]] = []
        verified_count = 0
        total_uncompressed_bytes = 0
        for item in bundled:
            rel = item["capsule_relpath"]
            zname = f"KITE3_BFHC01_V9_Reproducibility_Capsule/{rel}"
            if zname not in names:
                mismatches.append({"rel": rel, "error": "missing_in_zip"})
                continue
            raw_bytes = zf.read(zname)
            act_size = len(raw_bytes)
            act_sha = hashlib.sha256(raw_bytes).hexdigest()
            if act_size != int(item["size_bytes"]) or act_sha != item["sha256"]:
                mismatches.append(
                    {
                        "rel": rel,
                        "expected_bytes": item["size_bytes"],
                        "actual_bytes": act_size,
                        "expected_sha256": item["sha256"],
                        "actual_sha256": act_sha,
                    }
                )
            else:
                verified_count += 1
                total_uncompressed_bytes += act_size

        status = (
            "PASS"
            if (
                len(names) == EXPECTED_CAPSULE_ZIP["zip_entry_count"]
                and verified_count == EXPECTED_CAPSULE_ZIP["bundled_manifest_file_count"]
                and not mismatches
            )
            else "FAIL"
        )

        # Verify cold-source scientific invariants inside capsule
        pf_data = json.loads(
            zf.read("KITE3_BFHC01_V9_Reproducibility_Capsule/02_prep_and_evaluators/f0_protocol/protocol_freeze.json").decode("utf-8")
        )
        c22_data = json.loads(
            zf.read("KITE3_BFHC01_V9_Reproducibility_Capsule/03_task_tables_and_ledgers/casf271_dev/c22_fold_manifest.json").decode("utf-8")
        )
        ext60_csv_text = zf.read(
            "KITE3_BFHC01_V9_Reproducibility_Capsule/03_task_tables_and_ledgers/external60/EXTERNAL60_PER_TASK_TABLE.csv"
        ).decode("utf-8-sig")
        ext60_rows = list(csv.DictReader(io.StringIO(ext60_csv_text)))

        pf_thresholds = pf_data.get("thresholds", {})
        f0_ok = pf_thresholds == EXPECTED_F0_THRESHOLDS

        c22_val_blocks = [
            int(c22_data["folds"][f"fold_{i}"]["n_val_blocks"])
            for i in range(4)
            if f"fold_{i}" in c22_data.get("folds", {})
        ]
        c22_ok = (
            c22_data.get("n_connected_components") == 4
            and c22_data.get("n_folds") == 4
            and c22_data.get("n_complexes") == 271
            and c22_data.get("n_blocks") == 813
            and c22_val_blocks == [768, 15, 15, 15]
        )

        ext60_pdbs = sorted({r["pdb_id"] for r in ext60_rows})
        ext60_seeds = sorted({int(r["seed"]) for r in ext60_rows})
        ext60_ok = (
            len(ext60_rows) == 180
            and len(ext60_pdbs) == 60
            and ext60_seeds == [42, 142, 242]
        )

        sci_status = "PASS" if (f0_ok and c22_ok and ext60_ok) else "FAIL"

        return {
            "outer_zip": outer,
            "internal_manifest_check": {
                "status": status,
                "zip_file_entry_count": len(names),
                "expected_zip_file_entry_count": EXPECTED_CAPSULE_ZIP["zip_entry_count"],
                "bundled_files_verified": verified_count,
                "expected_bundled_files": EXPECTED_CAPSULE_ZIP["bundled_manifest_file_count"],
                "total_uncompressed_bytes": total_uncompressed_bytes,
                "mismatches": mismatches[:20],
            },
            "scientific_invariants_check": {
                "status": sci_status,
                "f0_thresholds_exact_match": f0_ok,
                "f0_release_from": pf_thresholds.get("release_from"),
                "f0_release_to": pf_thresholds.get("release_to"),
                "c22_fold_invariants_ok": c22_ok,
                "c22_n_connected_components": c22_data.get("n_connected_components"),
                "c22_n_folds": c22_data.get("n_folds"),
                "c22_val_blocks_by_fold": c22_val_blocks,
                "external60_invariants_ok": ext60_ok,
                "external60_unique_complex_seed_tasks": len(ext60_rows),
                "external60_unique_complexes": len(ext60_pdbs),
                "external60_seeds": ext60_seeds,
                "external60_kite3_2x2_method_task_slots": len(ext60_rows) * 4,
                "external60_baseline_method_task_cells": len(ext60_rows) * 3,
                "external60_wide_table_total_method_task_cells": len(ext60_rows) * 7,
            },
        }


def verify_repo_factual_and_lineage_invariants(
    repo_root: Path,
    repro_root: Optional[Path],
) -> Dict[str, Any]:
    """
    Programmatically scans all JSON and Markdown files in `repo_root` to ensure
    zero prohibited template errors or unrelated KITE2 campaign archives appear,
    and verifies exact per-cohort seed lists in `comparator_versions_pin.json`.
    """
    tok_wrong_date = "2023-" + "01-01"
    tok_wrong_heavy1 = "10-" + "80 heavy"
    tok_wrong_heavy2 = "10\u2013" + "80 heavy"
    tok_wrong_heavy3 = '"10-' + '80"'
    tok_wrong_rot1 = "rotatable_bonds " + "<= 20"
    tok_wrong_rot2 = "rotatable bonds " + "<= 20"
    tok_wrong_rot3 = "<= 20 " + "rotatable"
    tok_wrong_ext360_1 = '"kite3_2x2_total_tasks": ' + "360"
    tok_wrong_ext360_2 = "kite3_2x2_total_tasks = " + "360"
    tok_kite2_archive = "gnina_vina14" + "_skorlar.tar.gz"
    tok_stale_figs18 = "Figures " + "1-8"
    tok_stale_figs18_en = "Figures " + "1\u20138"
    re_c22_5fold = re.compile(r"(?i)(c22|casf-2016|dev-271)[^\n]{0,80}\b5[- ]folds?\b|\b5[- ]folds?\b[^\n]{0,80}(c22|dev-271)")
    re_ext60_wrong_seed = re.compile(
        r"(?i)external[-_]?60(?![^\n]{0,80}(?:42,\s*142|f_?bench|r06))[^\n]{0,60}20261201"
    )
    re_upstream_selected_1512 = re.compile(
        r"(?i)data/bench_f/(?:manifest\.jsonl|selected\.jsonl|selected_ids\.txt)[^\n]{0,80}\b1,?512\s+selected\s+complexes"
    )

    validator_self_check_scripts = {
        "zenodo/validate_zenodo_and_cff.py",
        "reproducibility/scripts/verify_reproducibility_bundle.py",
        "reproducibility/scripts/test_reproducibility_drivers.py",
    }

    violations: List[Dict[str, str]] = []
    scanned_files = 0

    if os.path.isdir(win_long(repo_root)):
        for root_str, _, files in os.walk(win_long(repo_root)):
            for fn in files:
                if not fn.lower().endswith((".json", ".md", ".cff", ".txt", ".py", ".r")):
                    continue
                clean_root = root_str[4:] if root_str.startswith("\\\\?\\") else root_str
                full_p = Path(clean_root) / fn
                rel_p = full_p.relative_to(repo_root).as_posix()
                if rel_p in validator_self_check_scripts or rel_p.startswith("reproducibility/historical_r06/"):
                    continue
                try:
                    with open(win_long(full_p), "r", encoding="utf-8", errors="replace") as f:
                        content = f.read()
                except Exception:
                    continue
                scanned_files += 1

                for label, needle in [
                    ("wrong_fbench_release_from_2023_01_01", tok_wrong_date),
                    ("invented_heavy_atom_10_80_filter", tok_wrong_heavy1),
                    ("invented_heavy_atom_10_80_en_dash", tok_wrong_heavy2),
                    ("invented_heavy_atom_10_80_json", tok_wrong_heavy3),
                    ("invented_rotatable_bonds_le_20", tok_wrong_rot1),
                    ("invented_rotatable_bonds_le_20_text", tok_wrong_rot2),
                    ("invented_le_20_rotatable", tok_wrong_rot3),
                    ("mislabeled_kite3_2x2_total_tasks_360_json", tok_wrong_ext360_1),
                    ("mislabeled_kite3_2x2_total_tasks_360_text", tok_wrong_ext360_2),
                    ("unrelated_kite2_archive_reference", tok_kite2_archive),
                    ("stale_figures_1_8_label", tok_stale_figs18),
                    ("stale_figures_1_8_en_dash_label", tok_stale_figs18_en),
                ]:
                    if needle in content:
                        violations.append({"file": rel_p, "violation": label})

                if re_c22_5fold.search(content):
                    violations.append({"file": rel_p, "violation": "mislabeled_c22_5_folds"})
                if re_ext60_wrong_seed.search(content):
                    violations.append({"file": rel_p, "violation": "wrong_external60_seeds_2026120x"})
                if re_upstream_selected_1512.search(content):
                    violations.append({"file": rel_p, "violation": "mislabeled_upstream_selected_jsonl_as_1512"})

    pin_path = repo_root / "reproducibility" / "env" / "comparator_versions_pin.json"
    cohort_seeds_verified = False
    if os.path.isfile(win_long(pin_path)):
        try:
            pin_data = json.loads(Path(win_long(pin_path)).read_text(encoding="utf-8"))
            cs = pin_data.get("frozen_cohort_seeds_and_invariants", {})
            cohort_seeds_verified = (
                cs.get("fbench", {}).get("seeds") == [20261201, 20261202, 20261203]
                and cs.get("external60", {}).get("seeds") == [42, 142, 242]
                and cs.get("dev271", {}).get("seeds") == [2026, 2027, 2028]
                and cs.get("r06_speed96", {}).get("seeds") == [20261201]
            )
            if not cohort_seeds_verified:
                violations.append(
                    {
                        "file": "reproducibility/env/comparator_versions_pin.json",
                        "violation": "cohort_seeds_mismatch",
                    }
                )
        except Exception:
            violations.append(
                {
                    "file": "reproducibility/env/comparator_versions_pin.json",
                    "violation": "invalid_json",
                }
            )

    unrelated_kite2_in_repro = False
    if repro_root and os.path.isdir(win_long(repro_root)):
        bad_arch = repro_root / tok_kite2_archive
        bad_arch_sub = repro_root / "MANUSCRIPT_REPRODUCIBILITY" / tok_kite2_archive
        if os.path.exists(win_long(bad_arch)) or os.path.exists(win_long(bad_arch_sub)):
            unrelated_kite2_in_repro = True
            violations.append(
                {
                    "file": f"MANUSCRIPT_REPRODUCIBILITY/{tok_kite2_archive}",
                    "violation": "unrelated_kite2_archive_staged_in_repro_root",
                }
            )

    return {
        "status": "PASS" if not violations else "FAIL",
        "scanned_files_count": scanned_files,
        "cohort_seeds_verified": cohort_seeds_verified,
        "unrelated_kite2_archive_in_repro_root": unrelated_kite2_in_repro,
        "violations": violations,
    }


def resolve_default_paths(
    repo_root: Path,
    repro_root: Optional[Path],
    capsule_zip: Optional[Path],
    fbench_dir: Optional[Path],
    bin_root: Optional[Path],
) -> Dict[str, Optional[Path]]:
    if repro_root is None:
        p1 = repo_root / "zenodo_uploads" / "MANUSCRIPT_REPRODUCIBILITY"
        p2 = repo_root / "MANUSCRIPT_REPRODUCIBILITY"
        repro_root = p1 if os.path.isdir(win_long(p1)) else p2

    if capsule_zip is None:
        candidates = []
        if repro_root is not None:
            candidates.extend(
                [
                    repro_root / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
                    repro_root / "MANUSCRIPT_REPRODUCIBILITY" / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
                ]
            )
        candidates.append(repo_root / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip")
        for c in candidates:
            if os.path.isfile(win_long(c)):
                capsule_zip = c
                break
        if capsule_zip is None:
            capsule_zip = candidates[0]

    if fbench_dir is None:
        fb_candidates = []
        if repro_root is not None:
            fb_candidates.extend(
                [
                    repro_root / "fbench_dataset",
                    repro_root.parent / "fbench_dataset",
                ]
            )
        fb_candidates.extend(
            [
                repo_root / "zenodo_uploads" / "fbench_dataset",
                repo_root / "fbench_dataset",
            ]
        )
        for c in fb_candidates:
            if os.path.isdir(win_long(c)):
                fbench_dir = c
                break
        if fbench_dir is None:
            fbench_dir = fb_candidates[0]

    if bin_root is None:
        bin_root = repo_root / "bin"

    return {
        "repro_root": repro_root,
        "capsule_zip": capsule_zip,
        "fbench_dir": fbench_dir,
        "bin_root": bin_root,
    }


def verify_engine_artifact_manifest(repo_root: Path, dry_run: bool = False) -> Dict[str, Any]:
    """
    Strictly validate `ENGINE_ARTIFACT_MANIFEST.json` against on-disk files in `repo_root`.
    Fails closed (`status = "FAIL"`) on:
      - Missing or non-dict `ENGINE_ARTIFACT_MANIFEST.json`
      - Missing, empty, or wrong-length inventory lists:
          * `frozen_source_files_inventory` must have 41 entries (`19` C1 crate + `19` Arm A crate + `3` NMS helper crate)
          * `frozen_weights_inventory` must have 3 entries
          * `binary_payload_spec_inventory` must have 2 entries
          * `build_scripts_and_provenance_inventory` must have 6 entries
          * Total tracked files across all 4 lists must be 52
      - Malformed entry dicts, duplicate `relpath`s, or path-escaping `relpath`s (`..`, leading `/` or `\\`, `\\` separators, or `:`)
      - Missing on-disk file, byte-size mismatch, or cold SHA-256 mismatch (when `not dry_run`).
    """
    manifest_path = repo_root / "ENGINE_ARTIFACT_MANIFEST.json"
    if not os.path.isfile(win_long(manifest_path)):
        return {
            "present": False,
            "status": "MISSING",
            "verified_tracked_files": 0,
            "expected_total_tracked_files": 52,
            "errors": ["ENGINE_ARTIFACT_MANIFEST.json is missing"],
            "mismatches": [],
        }

    try:
        em = json.loads(Path(win_long(manifest_path)).read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "present": True,
            "status": "FAIL",
            "verified_tracked_files": 0,
            "expected_total_tracked_files": 52,
            "errors": [f"Invalid JSON in ENGINE_ARTIFACT_MANIFEST.json: {exc}"],
            "mismatches": [],
        }

    if not isinstance(em, dict):
        return {
            "present": True,
            "status": "FAIL",
            "verified_tracked_files": 0,
            "expected_total_tracked_files": 52,
            "errors": ["ENGINE_ARTIFACT_MANIFEST.json root must be a JSON object"],
            "mismatches": [],
        }

    required_inventories = [
        ("frozen_source_files_inventory", 41),
        ("frozen_weights_inventory", 3),
        ("binary_payload_spec_inventory", 2),
        ("build_scripts_and_provenance_inventory", 6),
    ]

    errors: List[str] = []
    mismatches: List[Dict[str, Any]] = []
    seen_relpaths: set[str] = set()
    verified_total = 0
    per_section_verified: Dict[str, int] = {}
    crate_counts = {"c1": 0, "arm_a": 0, "nms_helper": 0, "other": 0}
    resolved_repo_root = repo_root.resolve()
    hex64_re = re.compile(r"^[0-9a-fA-F]{64}$")

    for section_key, expected_len in required_inventories:
        items = em.get(section_key)
        if not isinstance(items, list):
            errors.append(f"Missing or non-list inventory key '{section_key}'")
            per_section_verified[section_key] = 0
            continue
        if len(items) != expected_len:
            errors.append(
                f"Inventory '{section_key}' has {len(items)} entries, expected {expected_len}"
            )
        sec_ok = 0
        for idx, entry in enumerate(items):
            if not isinstance(entry, dict):
                errors.append(f"{section_key}[{idx}] is not a dict")
                continue
            rel = entry.get("relpath")
            exp_bytes = entry.get("bytes")
            exp_sha = entry.get("sha256")
            if not isinstance(rel, str) or not rel.strip():
                errors.append(f"{section_key}[{idx}] missing valid string 'relpath'")
                continue
            if (
                "\\" in rel
                or rel.startswith("/")
                or ":" in rel
                or any(part in ("", ".", "..") for part in rel.split("/"))
            ):
                errors.append(f"{section_key}[{idx}] unsafe/escaping relpath: '{rel}'")
                mismatches.append({"section": section_key, "relpath": rel, "error": "unsafe_relpath"})
                continue
            if rel in seen_relpaths:
                errors.append(f"Duplicate relpath across ENGINE_ARTIFACT_MANIFEST inventories: '{rel}'")
                mismatches.append({"section": section_key, "relpath": rel, "error": "duplicate_relpath"})
                continue
            seen_relpaths.add(rel)

            if not isinstance(exp_bytes, int) or isinstance(exp_bytes, bool) or exp_bytes <= 0:
                errors.append(f"{section_key}[{idx}] ('{rel}') invalid 'bytes': {exp_bytes!r}")
                mismatches.append({"section": section_key, "relpath": rel, "error": "invalid_bytes_metadata"})
                continue
            if not isinstance(exp_sha, str) or not hex64_re.match(exp_sha):
                errors.append(f"{section_key}[{idx}] ('{rel}') invalid 64-hex 'sha256': {exp_sha!r}")
                mismatches.append({"section": section_key, "relpath": rel, "error": "invalid_sha256_metadata"})
                continue

            if section_key == "frozen_source_files_inventory":
                if rel.startswith(("engines/c1_windows_port/", "engines/kite3_c1/")):
                    crate_counts["c1"] += 1
                elif rel.startswith(("engines/arm_a_windows_port/", "engines/kite3_arm_a/")):
                    crate_counts["arm_a"] += 1
                elif rel.startswith("engines/bfhc01_rust_nms_helper/"):
                    crate_counts["nms_helper"] += 1
                else:
                    crate_counts["other"] += 1

            rp = (repo_root / rel).resolve()
            try:
                rp.relative_to(resolved_repo_root)
            except ValueError:
                errors.append(f"{section_key}[{idx}] ('{rel}') escapes repo_root")
                mismatches.append({"section": section_key, "relpath": rel, "error": "escapes_repo_root"})
                continue

            if not os.path.isfile(win_long(rp)):
                mismatches.append({"section": section_key, "relpath": rel, "error": "missing_on_disk"})
                continue

            act_bytes = os.stat(win_long(rp)).st_size
            if act_bytes != exp_bytes:
                mismatches.append(
                    {
                        "section": section_key,
                        "relpath": rel,
                        "error": "size_mismatch",
                        "expected_bytes": exp_bytes,
                        "actual_bytes": act_bytes,
                    }
                )
                continue

            if not dry_run:
                act_sha = sha256_file(rp)
                if act_sha.lower() != exp_sha.lower():
                    mismatches.append(
                        {
                            "section": section_key,
                            "relpath": rel,
                            "error": "sha256_mismatch",
                            "expected_sha256": exp_sha,
                            "actual_sha256": act_sha,
                        }
                    )
                    continue

            sec_ok += 1
            verified_total += 1
        per_section_verified[section_key] = sec_ok

    if (
        crate_counts["c1"] != 19
        or crate_counts["arm_a"] != 19
        or crate_counts["nms_helper"] != 3
        or crate_counts["other"] != 0
    ):
        errors.append(
            f"frozen_source_files_inventory crate breakdown mismatch: got {crate_counts}, "
            "expected {'c1': 19, 'arm_a': 19, 'nms_helper': 3, 'other': 0}"
        )

    ok = (verified_total == 52) and not errors and not mismatches
    return {
        "present": True,
        "status": ("DRY_RUN_OK" if dry_run else "PASS") if ok else "FAIL",
        "verified_tracked_files": verified_total,
        "expected_total_tracked_files": 52,
        "per_inventory_verified_counts": per_section_verified,
        "source_crate_file_counts": crate_counts,
        "errors": errors,
        "mismatches": mismatches,
    }


def verify_historical_r06_manifest(repo_root: Path, dry_run: bool = False) -> Dict[str, Any]:
    """
    Validate `reproducibility/historical_r06/HISTORICAL_R06_MANIFEST.json` and the 5
    verbatim historical WP3 R06 scripts on disk (size + cold SHA-256).
    Never imports or executes the historical scripts.
    """
    manifest_path = repo_root / "reproducibility" / "historical_r06" / "HISTORICAL_R06_MANIFEST.json"
    if not os.path.isfile(win_long(manifest_path)):
        return {
            "present": False,
            "status": "MISSING",
            "verified_files": 0,
            "expected_files": 5,
            "errors": ["reproducibility/historical_r06/HISTORICAL_R06_MANIFEST.json is missing"],
            "mismatches": [],
        }
    try:
        hm = json.loads(Path(win_long(manifest_path)).read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "present": True,
            "status": "FAIL",
            "verified_files": 0,
            "expected_files": 5,
            "errors": [f"Invalid JSON in HISTORICAL_R06_MANIFEST.json: {exc}"],
            "mismatches": [],
        }

    errors: List[str] = []
    mismatches: List[Dict[str, Any]] = []
    if hm.get("validation_status") != "historical_original_runner_supplied_requires_relocation_and_hardware_adaptation":
        errors.append(
            f"Unexpected validation_status in HISTORICAL_R06_MANIFEST.json: {hm.get('validation_status')!r}"
        )
    if hm.get("portable_runner_validated") is not False:
        errors.append("HISTORICAL_R06_MANIFEST.json must set portable_runner_validated: false")

    files = hm.get("files")
    if not isinstance(files, list) or len(files) != 5:
        errors.append(f"Expected 5 files in HISTORICAL_R06_MANIFEST.json, got {len(files) if isinstance(files, list) else type(files).__name__}")
        files = files if isinstance(files, list) else []

    verified = 0
    for idx, entry in enumerate(files):
        if not isinstance(entry, dict):
            errors.append(f"files[{idx}] is not a dict")
            continue
        rel = entry.get("relpath", "")
        exp_bytes = entry.get("bytes")
        exp_sha = entry.get("sha256")
        if not isinstance(rel, str) or not rel.startswith("reproducibility/historical_r06/"):
            errors.append(f"files[{idx}] invalid relpath: {rel!r}")
            continue
        fp = repo_root / rel
        if not os.path.isfile(win_long(fp)):
            mismatches.append({"relpath": rel, "error": "missing_on_disk"})
            continue
        act_bytes = os.stat(win_long(fp)).st_size
        if act_bytes != exp_bytes:
            mismatches.append(
                {
                    "relpath": rel,
                    "error": "size_mismatch",
                    "expected_bytes": exp_bytes,
                    "actual_bytes": act_bytes,
                }
            )
            continue
        if not dry_run:
            act_sha = sha256_file(fp)
            if not isinstance(exp_sha, str) or act_sha.lower() != exp_sha.lower():
                mismatches.append(
                    {
                        "relpath": rel,
                        "error": "sha256_mismatch",
                        "expected_sha256": exp_sha,
                        "actual_sha256": act_sha,
                    }
                )
                continue
        verified += 1

    ok = (verified == 5) and not errors and not mismatches
    return {
        "present": True,
        "status": ("DRY_RUN_OK" if dry_run else "PASS") if ok else "FAIL",
        "validation_status": hm.get("validation_status"),
        "portable_runner_validated": hm.get("portable_runner_validated"),
        "verified_files": verified,
        "expected_files": 5,
        "errors": errors,
        "mismatches": mismatches,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify cold SHA-256 digests, scientific invariants, and completeness of KITE3 release & manuscript reproducibility archives."
    )
    default_repo = Path(__file__).resolve().parent.parent.parent
    parser.add_argument("--repo-root", type=Path, default=default_repo, help="Path to KITE3 repository root.")
    parser.add_argument(
        "--repro-root",
        type=Path,
        default=None,
        help="Path to MANUSCRIPT_REPRODUCIBILITY or zenodo_uploads directory.",
    )
    parser.add_argument(
        "--capsule-zip",
        type=Path,
        default=None,
        help="Explicit path to KITE3_BFHC01_V9_Reproducibility_Capsule.zip.",
    )
    parser.add_argument(
        "--fbench-dir",
        type=Path,
        default=None,
        help="Explicit path to directory containing F_Bench Zenodo archives.",
    )
    parser.add_argument(
        "--bin-root",
        type=Path,
        default=None,
        help="Explicit path to bin/ root containing windows-x86_64/ and linux-x86_64/ binaries.",
    )
    parser.add_argument(
        "--scope",
        choices=["full", "source-and-data", "source-only"],
        default="full",
        help=(
            "Verification scope: 'full' (52 tracked source/weight/build files + 5 binaries + 2 F_Bench archives + "
            "27 MANUSCRIPT_REPRODUCIBILITY files), 'source-and-data' (52 tracked files + 2 F_Bench archives + "
            "27 MANUSCRIPT_REPRODUCIBILITY files without compiled binaries), or 'source-only' (52 tracked files + "
            "weights + 1A30 fixture + repo factual invariants)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check file presence and byte sizes without full SHA-256 stream reads.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return exit code 0 if optional external/staged archives are absent while present files pass.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON verification report.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    resolved = resolve_default_paths(
        repo_root=repo_root,
        repro_root=args.repro_root.resolve() if args.repro_root else None,
        capsule_zip=args.capsule_zip.resolve() if args.capsule_zip else None,
        fbench_dir=args.fbench_dir.resolve() if args.fbench_dir else None,
        bin_root=args.bin_root.resolve() if args.bin_root else None,
    )

    weights_results = [
        check_file_record(repo_root / rel, meta["bytes"], meta["sha256"], args.dry_run, rel)
        for rel, meta in EXPECTED_WEIGHTS.items()
    ]

    fixture_results = [
        check_file_record(repo_root / rel, meta["bytes"], meta["sha256"], args.dry_run, rel)
        for rel, meta in EXPECTED_FIXTURE_1A30.items()
    ]
    prohibited_crystal = repo_root / "fixtures" / "1a30" / "kristal_ligand.sdf"
    prohibited_absent = not os.path.exists(win_long(prohibited_crystal))

    engine_manifest_checks = verify_engine_artifact_manifest(repo_root=repo_root, dry_run=args.dry_run)
    engine_manifest_ok = engine_manifest_checks["status"] in ("PASS", "DRY_RUN_OK")

    historical_r06_checks = verify_historical_r06_manifest(repo_root=repo_root, dry_run=args.dry_run)
    historical_r06_ok = historical_r06_checks["status"] in ("PASS", "DRY_RUN_OK")

    bin_root = resolved["bin_root"]
    if args.scope == "full":
        binary_results = [
            check_file_record(bin_root / rel, meta["bytes"], meta["sha256"], args.dry_run, f"bin/{rel}")
            for rel, meta in EXPECTED_BINARIES.items()
        ]
        platform_binaries_status = (
            ("DRY_RUN_OK" if args.dry_run else "PASS")
            if all(r["status"] in ("PASS", "DRY_RUN_OK") for r in binary_results)
            else "FAIL"
        )
    else:
        binary_results = []
        platform_binaries_status = "SKIPPED_BY_SCOPE"

    if args.scope in ("full", "source-and-data"):
        capsule_result = verify_capsule_zip_internal(resolved["capsule_zip"], dry_run=args.dry_run)
        fbench_dir = resolved["fbench_dir"]
        fbench_results = [
            check_file_record(fbench_dir / fname, meta["bytes"], meta["sha256"], args.dry_run, fname)
            for fname, meta in EXPECTED_FBENCH_ARCHIVES.items()
        ]
        repro_root = resolved["repro_root"]
        repro_index_checks: Dict[str, Any] = {"repro_root": repro_root.name if repro_root else None}
        if repro_root and os.path.isdir(win_long(repro_root)):
            idx_json = repro_root / "MANUSCRIPT_REPRODUCIBILITY_INDEX.json"
            if not os.path.isfile(win_long(idx_json)) and os.path.isfile(
                win_long(repro_root / "MANUSCRIPT_REPRODUCIBILITY" / "MANUSCRIPT_REPRODUCIBILITY_INDEX.json")
            ):
                idx_json = repro_root / "MANUSCRIPT_REPRODUCIBILITY" / "MANUSCRIPT_REPRODUCIBILITY_INDEX.json"
            repro_dir = idx_json.parent if os.path.isfile(win_long(idx_json)) else repro_root
            staged_checks = [
                check_file_record(
                    repro_dir / fn,
                    meta["bytes"],
                    meta["sha256"],
                    args.dry_run,
                    f"MANUSCRIPT_REPRODUCIBILITY/{fn}",
                )
                for fn, meta in EXPECTED_MANUSCRIPT_REPRODUCIBILITY_FILES.items()
            ]
            if os.path.isfile(win_long(idx_json)):
                idx_data = json.loads(Path(win_long(idx_json)).read_text(encoding="utf-8"))
                prenms_acc = idx_data.get("prenms_candidate_pool_completeness_accounting", {})
                prenms_zero_absent = all(
                    v.get("pre_nms_trace_json_absent_count", -1) == 0
                    and v.get("pool_poses_sdf_absent_count", -1) == 0
                    for v in prenms_acc.values()
                    if isinstance(v, dict)
                )
                repro_index_checks["index_present"] = True
                repro_index_checks["total_bound_files"] = len(EXPECTED_MANUSCRIPT_REPRODUCIBILITY_FILES)
                repro_index_checks["prenms_candidate_pool_zero_absent_verified"] = prenms_zero_absent
                repro_index_checks["prenms_candidate_pool_completeness_accounting"] = prenms_acc
                repro_index_checks["staged_archive_checks"] = staged_checks
            else:
                repro_index_checks["index_present"] = False
                repro_index_checks["staged_archive_checks"] = staged_checks
                repro_index_checks["note"] = "MANUSCRIPT_REPRODUCIBILITY_INDEX.json not yet present in repro_root."
        else:
            repro_index_checks["index_present"] = False
            repro_index_checks["staged_archive_checks"] = [
                check_file_record(
                    (repro_root or repo_root) / fn,
                    meta["bytes"],
                    meta["sha256"],
                    args.dry_run,
                    f"MANUSCRIPT_REPRODUCIBILITY/{fn}",
                )
                for fn, meta in EXPECTED_MANUSCRIPT_REPRODUCIBILITY_FILES.items()
            ]
    else:
        repro_root = resolved["repro_root"]
        capsule_result = {
            "outer_zip": {"label": "KITE3_BFHC01_V9_Reproducibility_Capsule.zip", "status": "SKIPPED_BY_SCOPE"},
            "internal_manifest_check": {"status": "SKIPPED_BY_SCOPE"},
            "scientific_invariants_check": {"status": "SKIPPED_BY_SCOPE"},
        }
        fbench_results = []
        repro_index_checks = {"status": "SKIPPED_BY_SCOPE"}

    factual_scan = verify_repo_factual_and_lineage_invariants(repo_root=repo_root, repro_root=repro_root)

    all_records = weights_results + fixture_results + binary_results + fbench_results
    if args.scope in ("full", "source-and-data"):
        all_records.append(capsule_result["outer_zip"])
    if "staged_archive_checks" in repro_index_checks:
        all_records.extend(repro_index_checks["staged_archive_checks"])

    hard_failures = [
        r for r in all_records if r["status"] in ("HASH_OR_SIZE_MISMATCH", "SIZE_MISMATCH")
    ]
    missing_records = [r for r in all_records if r["status"] == "MISSING"]
    cap_internal_status = capsule_result["internal_manifest_check"]["status"]
    cap_sci_status = capsule_result["scientific_invariants_check"]["status"]
    cap_internal_ok = cap_internal_status in ("PASS", "DRY_RUN_SKIPPED", "SKIPPED_BY_SCOPE") and cap_sci_status in (
        "PASS",
        "DRY_RUN_SKIPPED",
        "SKIPPED_BY_SCOPE",
    )
    factual_ok = factual_scan["status"] == "PASS"

    if not prohibited_absent:
        hard_failures.append({"label": "fixtures/1a30/kristal_ligand.sdf", "status": "PROHIBITED_FILE_PRESENT"})
    if not engine_manifest_ok:
        hard_failures.append({"label": "ENGINE_ARTIFACT_MANIFEST.json", "status": engine_manifest_checks["status"]})
    if not historical_r06_ok:
        hard_failures.append({"label": "reproducibility/historical_r06/HISTORICAL_R06_MANIFEST.json", "status": historical_r06_checks["status"]})
    if not factual_ok:
        for v in factual_scan["violations"]:
            hard_failures.append({"label": v["file"], "status": v["violation"]})

    if args.allow_partial:
        overall_ok = (
            len(hard_failures) == 0
            and prohibited_absent
            and engine_manifest_ok
            and historical_r06_ok
            and factual_ok
            and (cap_internal_ok or capsule_result["outer_zip"]["status"] == "MISSING")
        )
    else:
        overall_ok = (
            len(hard_failures) == 0
            and len(missing_records) == 0
            and prohibited_absent
            and engine_manifest_ok
            and historical_r06_ok
            and factual_ok
            and cap_internal_ok
        )

    report = {
        "schema_version": "1.2.0",
        "verifier": "reproducibility/scripts/verify_reproducibility_bundle.py",
        "verified_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "verification_scope": args.scope,
        "platform_binaries_status": platform_binaries_status,
        "dry_run": args.dry_run,
        "allow_partial": args.allow_partial,
        "overall_status": "PASS" if overall_ok else "FAIL",
        "summary_counts": {
            "total_checked_items": len(all_records),
            "passed_or_dry_run_ok": sum(1 for r in all_records if r["status"] in ("PASS", "DRY_RUN_OK")),
            "missing_count": len(missing_records),
            "mismatch_or_failure_count": len(hard_failures),
            "prohibited_1a30_crystal_ligand_absent": prohibited_absent,
            "engine_artifact_manifest_52_files_status": engine_manifest_checks["status"],
            "engine_artifact_manifest_verified_files": engine_manifest_checks.get("verified_tracked_files", 0),
            "historical_r06_manifest_5_files_status": historical_r06_checks["status"],
            "historical_r06_manifest_verified_files": historical_r06_checks.get("verified_files", 0),
            "platform_binaries_status": platform_binaries_status,
            "capsule_internal_189_files_status": cap_internal_status,
            "capsule_scientific_invariants_status": cap_sci_status,
            "repo_factual_and_lineage_scan_status": factual_scan["status"],
        },
        "weights": weights_results,
        "fixture_1a30": {
            "files": fixture_results,
            "prohibited_kristal_ligand_absent": prohibited_absent,
        },
        "engine_artifact_manifest": engine_manifest_checks,
        "historical_r06_manifest": historical_r06_checks,
        "binaries": binary_results,
        "reproducibility_capsule": capsule_result,
        "fbench_dataset_archives": fbench_results,
        "manuscript_reproducibility_index": repro_index_checks,
        "repo_factual_and_lineage_invariants": factual_scan,
    }

    if args.out_json:
        out_p = args.out_json.resolve()
        os.makedirs(win_long(out_p.parent), exist_ok=True)
        with open(win_long(out_p), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"[{report['overall_status']}] verify_reproducibility_bundle (scope={args.scope}): "
        f"{report['summary_counts']['passed_or_dry_run_ok']}/{report['summary_counts']['total_checked_items']} items verified "
        f"(missing={len(missing_records)}, mismatches={len(hard_failures)}, "
        f"engine_manifest={engine_manifest_checks['status']}({engine_manifest_checks.get('verified_tracked_files', 0)}/52), "
        f"binaries={platform_binaries_status}, "
        f"capsule_internal={cap_internal_status}, capsule_sci={cap_sci_status}, "
        f"factual_scan={factual_scan['status']}, 1a30_crystal_absent={prohibited_absent})"
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
