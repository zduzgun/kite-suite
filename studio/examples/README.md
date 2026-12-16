# Reproducible Manuscript Case Studies (`v0.2.1`)

This directory contains three self-contained, content-addressed **`.kiteproj`** project archives (open Stored-ZIP + UTF-8 JSON + SHA-256 blobs) alongside their matching **`.kite.jsonl`** provenance recipes generated with **KITE Studio `v0.2.1`** and bundled **AutoDock Vina `v1.2.7`** (`Apache-2.0`).

Double-click any `.kiteproj` file on Windows/macOS/Linux (or click **Open .kiteproj** in the KITE Studio top toolbar) to inspect the docked poses, chemical contacts, grid boxes, and `RunManifest` SHA-256 integrity audit directly inside the desktop workbench.

| Case Study | `.kiteproj` Archive | `.kite.jsonl` Provenance Recipe | What It Demonstrates | Verified Result |
| --- | --- | --- | --- | --- |
| **1. Human ABL1 Kinase + Imatinib Redocking** | [`01_2HYY_imatinib_redocking_and_contacts.kiteproj`](01_2HYY_imatinib_redocking_and_contacts.kiteproj) | [`01_2HYY_imatinib_redocking_and_contacts.kite.jsonl`](01_2HYY_imatinib_redocking_and_contacts.kite.jsonl) | Receptor prep (`strip_bulk` / `retain_and_coordinate`), Auto-Box (`4.0 Å`), bundled AutoDock Vina `v1.2.7` (`vina`, `seed=42`, `exhaustiveness=8`), `kite-ifp-v2` hinge `Met318`/`Thr315`/`Glu286`/`Asp381` contacts, 2D pocket graph (`2HYY`) | Best crystal RMSD **`0.422 Å`** (`-13.60 kcal/mol`, `16.1 s`), `29` contacts, `replay --verify` (`0` mismatches) |
| **2. T4 Lysozyme Vinardo & Surface** | [`02_3HTB_vinardo_and_edt_surface.kiteproj`](02_3HTB_vinardo_and_edt_surface.kiteproj) | [`02_3HTB_vinardo_and_edt_surface.kite.jsonl`](02_3HTB_vinardo_and_edt_surface.kite.jsonl) | AutoDock Vina `v1.2.7` (`vinardo`, `seed=42`, `exhaustiveness=8`) redocking on `3HTB` + staged `mini_library.sdf` ligand blobs + watertight EDT Connolly SES surface & 92-point SASA | Best crystal RMSD **`0.277 Å`** (`1.58 s`), `replay --verify` (`0` mismatches) |
| **3. Strict Deterministic Rust Replay (ABL1 + DHFR)** | [`03_2HYY_4DFR_deterministic_analysis_and_superpose.kiteproj`](03_2HYY_4DFR_deterministic_analysis_and_superpose.kiteproj) | [`03_2HYY_4DFR_deterministic_analysis_and_superpose.kite.jsonl`](03_2HYY_4DFR_deterministic_analysis_and_superpose.kite.jsonl) | Pure-Rust structural loading (`2HYY`, `4DFR`), Auto-Box (`4.0 Å`), `kite-ifp-v2` contacts (`30` & `20`), sequence parsing, Horn/Kabsch + BLOSUM62 Cα superposition (`147` aligned residues), `box_json` & `diagram_2d_json` exports | **`FULLY_VERIFIED`** under `--verify --strict` (`9/9` entries, `4/4` SHA-256 digests, `0` skipped) |

## Command-Line Provenance Verification

From the repository root, independently re-execute and verify the cryptographic SHA-256 digests without launching a GUI:

```bash
# Strict 100% pure-Rust deterministic verification (exits 0 only on FULLY_VERIFIED)
cargo run -p kite-cli -- replay examples/03_2HYY_4DFR_deterministic_analysis_and_superpose.kite.jsonl --verify --strict --fixtures fixtures

# Verify deterministic steps & digests for docking workflows (external Vina runs recorded in .kiteproj RunManifest)
cargo run -p kite-cli -- replay examples/01_2HYY_imatinib_redocking_and_contacts.kite.jsonl --verify --fixtures fixtures
cargo run -p kite-cli -- replay examples/02_3HTB_vinardo_and_edt_surface.kite.jsonl --verify --fixtures fixtures
```
