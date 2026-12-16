# Third-Party Notices & Non-Redistribution Disclosures

**Project:** KITE3 (`v1.1.0-bfhc01`)  
**First-Party Copyright:** Copyright 2026 Zekeriya Düzgün  
**First-Party License:** [Apache License, Version 2.0](LICENSE) (`SPDX-License-Identifier: Apache-2.0`).

---

## 1. Statically Linked Rust Crate Dependencies (`Cargo.lock` Inventory)

The KITE3 native docking engines (`engines/c1_windows_port`, `engines/arm_a_windows_port`) and the symmetry-aware NMS helper (`engines/bfhc01_rust_nms_helper`) are compiled from Rust source code and statically link the following crates from `crates.io`. Every crate in the lockfile dependency graph is permissively licensed under `MIT OR Apache-2.0` (or `Apache-2.0 WITH LLVM-exception`).

### 1.1 Direct Dependencies (`Cargo.toml`)

| Crate | Locked Version (`c1` / `arm_a`) | Locked Version (`bfhc01_rust_nms_helper`) | Crate SHA-256 Checksum (`crates.io`) | License (SPDX) | Upstream Repository / Attribution |
|---|---|---|---|---|---|
| `rayon` | `1.12.0` | `1.12.0` | `fb39b166781f92d482534ef4b4b1b2568f42613b53e5b6c160e24cfbfa30926d` | `MIT OR Apache-2.0` | `https://github.com/rayon-rs/rayon` — Niko Matsakis, Josh Stone, and Rayon contributors |
| `serde` | `1.0.229` | `1.0.229` | `4148590afebada386688f18773da617792bf2ef03ffc1e4cbd2b1d45b023e0ba` | `MIT OR Apache-2.0` | `https://github.com/serde-rs/serde` — Erick Tryzelaar, David Tolnay, and Serde contributors |
| `serde_json` | `1.0.154` | `1.0.154` | `e7e9cc8b1b85264074fbcc02a88680c4096b1e47df8f739dceb03bf482f04bd6` | `MIT OR Apache-2.0` | `https://github.com/serde-rs/json` — Erick Tryzelaar, David Tolnay, and Serde contributors |

### 1.2 Transitive Dependencies (`Cargo.lock`)

| Crate | Locked Version (`c1` / `arm_a`) | Locked Version (`bfhc01_rust_nms_helper`) | Crate SHA-256 Checksum (`crates.io`) | License (SPDX) | Upstream Repository / Attribution |
|---|---|---|---|---|---|
| `crossbeam-deque` | `0.8.8` | `0.8.8` | `622f3fc73690be383c7214310406f28a90e6edeadc3cea882f9d71e495b9711a` | `MIT OR Apache-2.0` | `https://github.com/crossbeam-rs/crossbeam` — The Crossbeam Project Developers |
| `crossbeam-epoch` | `0.9.21` | `0.9.21` | `dc74980687109a3b14c72fd458107bf0baa1da1a1a805e178d15501ba9b86d9d` | `MIT OR Apache-2.0` | `https://github.com/crossbeam-rs/crossbeam` — The Crossbeam Project Developers |
| `crossbeam-utils` | `0.8.23` | `0.8.23` | `a31eee39dddec8330830986fcd7625edb5a24ec90ea038215273bbc3adb08ac6` | `MIT OR Apache-2.0` | `https://github.com/crossbeam-rs/crossbeam` — The Crossbeam Project Developers |
| `either` | `1.19.0` | `1.19.0` | `0e9c71c2167ca323c882b99918929403426e2373ea17242ff5653e0d5e1058be` | `MIT OR Apache-2.0` | `https://github.com/rayon-rs/either` — bluss and contributors |
| `itoa` | `1.0.18` | `1.0.19` | `8f42a60cbdf9a97f5d2305f08a87dc4e09308d1276d28c869c684d7777685682` (`1.0.18`) / `3bd1574e617a9a6c1f8f8181bd7e841e1f20e4277607ef28945765188d6284d4` (`1.0.19`) | `MIT OR Apache-2.0` | `https://github.com/dtolnay/itoa` — David Tolnay |
| `memchr` | `2.8.3` | `2.8.3` | `cf8baf1c55e62ffcace7a9f06f4bd9cd3f0c4beb022d3b367256b91b87513d98` | `Unlicense OR MIT` | `https://github.com/BurntSushi/memchr` — Andrew Gallant and bluss |
| `proc-macro2` | `1.0.107` | `1.0.107` | `985e7ec9bb745e6ce6535b544d84d6cd6f7ad8bd711c398938ae983b91a766d9` | `MIT OR Apache-2.0` | `https://github.com/dtolnay/proc-macro2` — David Tolnay, Alex Crichton |
| `quote` | `1.0.47` | `1.0.47` | `1fbf4db142a473a8d80c26bbf18454ed458bf8d26c8219c331daecfdbd079001` | `MIT OR Apache-2.0` | `https://github.com/dtolnay/quote` — David Tolnay |
| `rayon-core` | `1.13.0` | `1.13.0` | `22e18b0f0062d30d4230b2e85ff77fdfe4326feb054b9783a3460d8435c8ab91` | `MIT OR Apache-2.0` | `https://github.com/rayon-rs/rayon` — Niko Matsakis, Josh Stone, and Rayon contributors |
| `serde_core` | `1.0.229` | `1.0.229` | `67dca2c9c51e58a4791a4b1ed58308b39c64224d349a935ab5039aa360942a48` | `MIT OR Apache-2.0` | `https://github.com/serde-rs/serde` — Erick Tryzelaar, David Tolnay |
| `serde_derive` | `1.0.229` | `1.0.229` | `e7a5d71263a5a7d47b41f6b3f06ba276f10cc18b0931f1799f710578e2309348` | `MIT OR Apache-2.0` | `https://github.com/serde-rs/serde` — Erick Tryzelaar, David Tolnay |
| `syn` | `3.0.9` | `3.0.10` | `d78c8dee4c7bf0e14673097256fed6142ce9d3b85a408189d07482442145823b` (`3.0.9`) / `4ae9ccbea3a7b0b09443036490c8f34a8b1b760fd345e5c0dae0aac718faea79` (`3.0.10`) | `MIT OR Apache-2.0` | `https://github.com/dtolnay/syn` — David Tolnay |
| `unicode-ident` | `1.0.27` | `1.0.27` | `a2c754d6c33795a1c324727428e5a7dedb5b06195f9890bdbcba760d3e246563` | `(MIT OR Apache-2.0) AND Unicode-3.0` | `https://github.com/dtolnay/unicode-ident` — David Tolnay |
| `zmij` | `1.0.23` | `1.0.23` | `29666d0abbfad1e3dc4dcf6144730dd3a3ab225bbbdac83319345b1b44ccfc1b` | `MIT OR Apache-2.0` | Float-to-string formatting dependency of `serde_json 1.0.154` (similar in role to `ryu`) |

### 1.3 Rust Standard Library & Compiler Runtime
The prebuilt binaries were compiled with `rustc 1.99.1 (58cf8f9c3 2026-10-13)` (LLVM `23.1.1`) and link the Rust standard library (`std`, `alloc`, `core`, `panic_unwind`, `rustc-demangle 0.1.28`), distributed under `MIT OR Apache-2.0` and `Apache-2.0 WITH LLVM-exception`.

---

## 2. Explicit Non-Redistribution Disclosures for External Software & Data

The following external tools and datasets are **NOT bundled, NOT modified, and NOT redistributed** in the KITE3 software repository or binary release archives:

### 2.1 GNINA (`v1.3.3`) — External Stage-2 CNN Rescoring Binary (Not Redistributed)
- **Role in KITE3:** Optional external Stage-2 rescoring tool invoked as a subprocess (`gnina --score_only`) by the `C1+CNN` and `A+CNN` modes to score the full Stage-1 pre-NMS union pool (`U_union`) with GNINA's built-in `default_ensemble` prior to KITE3's `select-b3` (`0.25 A` dedup + `1.50 A` symmetry-aware NMS, zero coordinate modifications). KITE3 does not train, fine-tune, or redistribute any GNINA neural network weights or binaries.
- **Official Pinned Release Asset:**
  - **Release Page:** `https://github.com/gnina/gnina/releases/tag/v1.3.3`
  - **Official Asset Name:** `gnina.cuda12.8.static`
  - **Direct Download URL:** `https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static`
  - **Exact Size:** `2,056,131,000` bytes (~2.06 GB)
  - **Official SHA-256 Digest:** `3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172`
- **Runtime Shared Library Requirement (`CUDA 12.8` / `libcudnn.so.9`):**
  - Despite `.static` in the upstream asset filename `gnina.cuda12.8.static`, the official binary dynamically links against CUDA 12.8 and cuDNN 9 shared libraries (`libcudnn.so.9` is required at runtime). Users invoking `C1+CNN` or `A+CNN` must provide CUDA 12 / cuDNN 9 libraries on `LD_LIBRARY_PATH` or pass `--gnina-env-json` / `KITE3_GNINA_ENV_JSON` (or a sibling `env.json` next to the `gnina` binary).
- **Upstream License:** Apache License 2.0 / GPL-2.0 (per upstream `gnina/gnina` repository; users obtain `gnina` directly from upstream).

### 2.2 RDKit — External Upstream Preparation Tool (Not Redistributed, Not Used at Runtime)
- **Role in KITE3:** KITE3 native docking engines (`kite3_c1`, `kite3_arm_a`, `bfhc01_rust_nms_helper`) and the portable Python CLI launcher (`launcher/kite3_cli.py`, Python 3.10+ stdlib only) do **not** link or import RDKit at runtime. Prepared `receptor.pdb`, `query.sdf`, and `box.json` inputs run without RDKit.
- Upstream ligand 3D conformer embedding/sanitization from raw SMILES during benchmark dataset preparation (`F_Bench`) used host RDKit (`BSD-3-Clause`). RDKit is not redistributed in this release.

### 2.3 MMseqs2 & Boltz-2 — External Benchmark Curation & Baseline Comparison Only (Not Redistributed)
- **MMseqs2 (`GPL-3.0`):** Used offline during `F_Bench` benchmark curation to compute 30% sequence identity receptor clusters (`976` clusters across `1,512` complexes). Not invoked by KITE3 at runtime and not redistributed.
- **Boltz-2 (`MIT`):** Evaluated solely as an external baseline comparator in the V9 manuscript (`34` complexes exceeding `1,200` Boltz-2 tokens define the `1,478`-complex primary subset). No Boltz-2 code, weights, or MSA caches are included in KITE3.

### 2.4 RCSB Protein Data Bank (PDB) & CASF-2016 (`1A30` Smoke Fixture)
- The included single-complex smoke test fixture (`fixtures/1a30/`: `receptor.pdb`, `query.sdf`, `box.json`; crystal reference `kristal_ligand.sdf` excluded from runtime inputs) derives from RCSB Protein Data Bank entry `1A30` (`CC0 1.0` public domain structural data) prepared under the `CASF271_SEEN_DEV` development split (`in_fbench_1512 = false`). The full CASF-2016 benchmark distribution is not redistributed.

---

## 3. Standard MIT License Text (Applicable to Dual-Licensed `MIT OR Apache-2.0` Rust Crates)

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
