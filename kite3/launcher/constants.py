"""
Frozen scientific constants, artifact SHA-256 digests, and mode definitions for KITE3 v1.1.0-bfhc01.
Pure Python 3 standard library only.
"""

from __future__ import annotations

from typing import Any, Dict

RELEASE_VERSION = "1.1.0-bfhc01"

VALID_MODES = ("C1", "A", "C1+CNN", "A+CNN")

MODE_ALIASES: Dict[str, str] = {
    "c1": "C1",
    "arm_c1": "C1",
    "a": "A",
    "arm_a": "A",
    "arma": "A",
    "c1+cnn": "C1+CNN",
    "c1_cnn": "C1+CNN",
    "c1-cnn": "C1+CNN",
    "a+cnn": "A+CNN",
    "a_cnn": "A+CNN",
    "a-cnn": "A+CNN",
    "arm_a+cnn": "A+CNN",
    "arm_a_cnn": "A+CNN",
}

MODE_TO_PRESET_FILENAME: Dict[str, str] = {
    "C1": "c1.json",
    "A": "a.json",
    "C1+CNN": "c1_cnn.json",
    "A+CNN": "a_cnn.json",
}

MODE_TO_BASE_ARM: Dict[str, str] = {
    "C1": "C1",
    "A": "A",
    "C1+CNN": "C1",
    "A+CNN": "A",
}

FROZEN_SCIENTIFIC_DEFAULTS: Dict[str, Any] = {
    "ensemble_mode": "strategy-b",
    "selector_mode": "r8_tor_minus3_eclipsed_brake_trace",
    "tor_prior_alpha": -3.0,
    "eclipsed_rotor_beta": 6.0,
    "eclipsed_rotor_tau": 1.0,
    "s03_beta": 0.0,
    "s03_delta": 1.50,
    "walkers": 192,
    "steps": 50,
    "cycles": 3,
    "seed": 20261201,
    "union_dedup_angstrom": 0.25,
    "nms_angstrom": 1.50,
    "max_output_poses": 10,
}

FROZEN_ARTIFACTS: Dict[str, Dict[str, Any]] = {
    "c1_windows_pe": {
        "binary_name": "kite3_c1.exe",
        "platform_subdir": "windows-x86_64",
        "crate_name": "c1_windows_port",
        "cargo_bin_name": "kite3.exe",
        "sha256": "f18b63cbc71895ede5c3e7f93dbbb308460f12de7b9114a8f29f0d0f0e14811e",
        "bytes": 3382784,
    },
    "arm_a_windows_pe": {
        "binary_name": "kite3_arm_a.exe",
        "platform_subdir": "windows-x86_64",
        "crate_name": "arm_a_windows_port",
        "cargo_bin_name": "kite3.exe",
        "sha256": "b7707554b80047e771da255f915a7e539ad5ee557ebb597361d06e9e6c2d4c7f",
        "bytes": 3422208,
    },
    "c1_linux_elf": {
        "binary_name": "kite3_c1",
        "platform_subdir": "linux-x86_64",
        "crate_name": "c1_windows_port",
        "cargo_bin_name": "kite3",
        "sha256": "69c4f484bf52b961a0209d80feb7cd8c0bf90b5bb569e7c3eadeb7912b6e47eb",
        "bytes": 3467288,
    },
    "arm_a_linux_elf": {
        "binary_name": "kite3_arm_a",
        "platform_subdir": "linux-x86_64",
        "crate_name": "arm_a_windows_port",
        "cargo_bin_name": "kite3",
        "sha256": "316aa8ee3c7ab8ee9d5b6c51e5fc9b90e481d8e6724a1c7836d91dc6af330694",
        "bytes": 3506480,
    },
    "nms_helper_linux_elf": {
        "binary_name": "bfhc01_rust_nms_helper",
        "platform_subdir": "linux-x86_64",
        "crate_name": "bfhc01_rust_nms_helper",
        "cargo_bin_name": "bfhc01_rust_nms_helper",
        "sha256": "5967b12f549e9c41b126a737937cf1b37cff95fa38303d706712ecfe507b9a16",
        "bytes": 1412592,
    },
}

FROZEN_WEIGHTS: Dict[str, Dict[str, Any]] = {
    "main_calibrated_weights": {
        "relpath": "src/calibrated_weights.json",
        "sha256": "5c4df40f36528ada67d18efbd5a5d89c12bb1fdf5842f260ef96d2a136a7666c",
        "bytes": 2608,
    },
    "track2_calibrated_weights": {
        "relpath": "src/track2/calibrated_weights.json",
        "sha256": "ebc7e71a317bbc7359c4a562d6576fc21e8a9389101ddea420e97b5e2e92b69b",
        "bytes": 2783,
    },
}

REFERENCE_GNINA_1_3_3_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"
REFERENCE_GNINA_1_3_3_BYTES = 2056131000

OFFICIAL_GNINA_V133_ASSET_METADATA: Dict[str, Any] = {
    "release_tag": "v1.3.3",
    "release_url": "https://github.com/gnina/gnina/releases/tag/v1.3.3",
    "asset_name": "gnina.cuda12.8.static",
    "download_url": "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static",
    "bytes": REFERENCE_GNINA_1_3_3_BYTES,
    "sha256": REFERENCE_GNINA_1_3_3_SHA256,
    "runtime_note": (
        "Despite the '.static' filename, gnina.cuda12.8.static dynamically links against CUDA 12.8 / cuDNN 9 "
        "shared libraries (e.g., libcudnn.so.9) and requires LD_LIBRARY_PATH or system CUDA/cuDNN libraries at runtime."
    ),
}

PROHIBITED_CRYSTAL_FILENAMES = frozenset(
    {
        "kristal_ligand.sdf",
        "crystal_ligand.sdf",
        "kristal_ligand.mol2",
        "crystal_ligand.mol2",
    }
)
