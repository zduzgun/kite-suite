# Third-Party Notices and Attributions

**KITE Studio** is licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

## Zero-GPL Dependency Graph Scope

KITE Studio enforces a **zero GPL / LGPL / AGPL** policy across its bundled Rust and JavaScript dependency graph, verifiable from a repository checkout via `npm run audit:licenses` (`node scripts/audit_licenses.mjs`).

- **Covered by `audit:licenses`:** All declared crates across the Rust workspace (`Cargo.lock`), the Tauri desktop shell crate graph, and all packages in `package-lock.json` (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `CC0-1.0`, `MPL-2.0`, `BSL-1.0`, `Unicode-3.0`, `0BSD`, `Python-2.0`, `Unlicense`, or dual-licensed `OR` expressions providing an approved permissive alternative).
- **Outside the repository dependency graph:** Operating-system runtime WebView libraries dynamically linked by Tauri at OS execution time (for example WebKitGTK / GTK libraries on Linux, which carry LGPL notices) and optional external executables installed separately by the user (such as `kite` / KITE Apex).

## Core Software, Runtime Weights & Tooling

| Component | Version / Artifact | License | Role in KITE Studio |
| --- | --- | --- | --- |
| **Mol\*** (`molstar`) | `5.13.1` | MIT | Interactive WebGL2 3D molecular canvas, Grid Box wireframe, and MD trajectory playback |
| **Three.js** (`three`) & `three-mesh-bvh` | `0.187.0` · `0.10.0` | MIT | WebGPU geometry preparation & bounding volume hierarchy (BVH) acceleration |
| **three-gpu-pathtracer** | `0.0.30` | MIT | Physically based GPU path tracer via WebGPU for Studio Render |
| **oidn-webgpu** & **Intel OIDN weights** | `0.6.2` · `rt_hdr_alb_nrm.tza` (1.84 MB) + `rt_hdr_small.tza` (0.63 MB) | MIT / Apache-2.0 | Local HDR + Albedo + Normal neural denoiser (~2.47 MB combined weights; no `SharedArrayBuffer` / COOP-COEP required) |
| **AutoDock Vina** (`forlilab/AutoDock-Vina`) | `v1.2.7` | Apache-2.0 | Built-in CPU docking engine (`vina` and `vinardo` scoring); SHA-256 verified via `npm run fetch:vina` and bundled in release installers |
| **Tauri v2** (`tauri`, `@tauri-apps/api`) | `2.x` | Apache-2.0 OR MIT | Cross-platform desktop shell and binary IPC |
| **Tokio**, **Axum**, **Serde**, **thiserror** | `tokio 1.54.1` · `axum 0.8.9` · `serde 1.0.229` · `thiserror 2.0.21` | MIT / Apache-2.0 | Async runtime, local WebSocket/HTTP daemon (`kite-studiod`), serialization, typed errors |

## Structural Biology Fixtures & Benchmark References

RCSB PDB coordinate archive files are dedicated to the public domain under **CC0 1.0** in accordance with the [RCSB PDB Usage Policy](https://www.rcsb.org/pages/usage-policy):

- **Bundled Sample & Synthetic Test Fixtures (`fixtures/`):**
  - `2HYY.pdb` (`doi:10.2210/pdb2HYY/pdb`) — Human ABL1 Kinase Domain (Chain A) in complex with Imatinib (`STI`) · Cowan-Jacob et al., *Acta Crystallogr. D* **63**, 80–93 (2007).
  - `3HTB.pdb` (`doi:10.2210/pdb3HTB/pdb`) — T4 Lysozyme L99A/M102Q in complex with 2-Propylphenol (`JZ4`) · Boyce et al., *J. Mol. Biol.* **394**, 747–763 (2009).
  - `4DFR.pdb` (`doi:10.2210/pdb4DFR/pdb`) — *E. coli* Dihydrofolate Reductase (DHFR, Chain B) in complex with Methotrexate (`MTX`) · Bolin et al., *J. Biol. Chem.* **257**, 13650–13662 (1982).
  - `fixtures/samples/` (`mini_metallo.cif`, `mini_library.sdf`, `mini_ligands.mol2`) — Original synthetic Apache-2.0 test fixtures created for KITE Studio parser and integration verification.
- **2D Pocket Interaction Gallery (`docs/assets/diagrams/`):**
  - `2HYY_imatinib_2d.svg` (`doi:10.2210/pdb2HYY/pdb`) — Human ABL1 Kinase Domain (Chain A) + Imatinib · Cowan-Jacob et al., *Acta Crystallogr. D* **63**, 80–93 (2007).
  - `1ATP_atp_mn_2d.svg` (`doi:10.2210/pdb1ATP/pdb`) — cAMP-dependent Protein Kinase A (PKA, Chain E) + PKI + ATP + 2×Mn²⁺ · Zheng et al., *Acta Crystallogr. D* **49**, 362–365 (1993).
  - `4DFR_methotrexate_2d.svg` (`doi:10.2210/pdb4DFR/pdb`) — *E. coli* Dihydrofolate Reductase (DHFR, Chain B) + Methotrexate · Bolin et al., *J. Biol. Chem.* **257**, 13650–13662 (1982).

## Upstream Scientific & Algorithmic References

- **AutoDock Vina & Vinardo Scoring:**
  - Eberhardt, J., Santos-Martins, D., Tillack, A. F. & Forli, S. AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. *J. Chem. Inf. Model.* **61**(8), 3891–3898 (2021), [`doi:10.1021/acs.jcim.1c00203`](https://doi.org/10.1021/acs.jcim.1c00203).
  - Trott, O. & Olson, A. J. AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. *J. Comput. Chem.* **31**(2), 455–461 (2010), [`doi:10.1002/jcc.21334`](https://doi.org/10.1002/jcc.21334).
  - Quiroga, R. & Villarreal, M. A. Vinardo: A Scoring Function Based on Autodock Vina Improves Scoring, Docking, and Virtual Screening. *PLoS ONE* **11**(5), e0155183 (2016), [`doi:10.1371/journal.pone.0155183`](https://doi.org/10.1371/journal.pone.0155183).
- **Mol\* Viewer:** Sehnal, D. *et al.* Mol\* Viewer: modern web app for 3D visualization and analysis of large biomolecular structures. *Nucleic Acids Res.* **49**(W1), W431–W437 (2021).
- **SASA Calculation:** Shrake, A. & Rupley, J. A. Environment and exposure to solvent of protein atoms: Lysozyme and insulin. *J. Mol. Biol.* **79**(2), 351–371 (1973).
- **Rigid-Body Superposition:** Kabsch, W. A solution for the best rotation to relate two sets of vectors. *Acta Crystallogr. A* **32**, 922–923 (1976); Horn, B. K. P. Closed-form solution of absolute orientation using unit quaternions. *J. Opt. Soc. Am. A* **4**(4), 629–642 (1987).
- **Grid EDT Surface Meshing:** Inspired by Euclidean Distance Transform macromolecular surfacing (Xu, D. & Zhang, Y., *PLoS ONE* **4**(12), e8140, 2009) using watertight Marching Tetrahedra extraction with displacement-clamped Taubin smoothing.
- **Sequence Alignment & Scoring Matrices:** Needleman–Wunsch global alignment (Needleman, S. B. & Wunsch, C. D., *J. Mol. Biol.* **48**, 443–453, 1970) with BLOSUM62 substitution matrix (Henikoff, S. & Henikoff, J. G., *PNAS* **89**, 10915–10919, 1992).
- **Atomic van der Waals Radii:** Bondi, A. *J. Phys. Chem.* **68**, 441–451 (1964) and Mantina, M. *et al.* *J. Phys. Chem. A* **113**, 5806–5812 (2009).

## Optional External Tools (Not Bundled)

- **KITE Apex CLI (`kite` / `kite.exe`):** Optional external docking executable invoked via subprocess only when explicitly configured (`KITE_BIN_PATH`, `KITE_APEX_BIN_DIR`, or discovered on standard paths). Neither the binary nor external docking engines (such as Vina-family / GNINA tools invoked via `kite`) are distributed inside KITE Studio.
- **Blender (`GPL-3.0-or-later` as a whole; © Blender Foundation and contributors):** Optional external 3D creation and rendering application launched only when explicitly initiated by the user. Users install Blender separately; KITE Studio does **not** bundle, distribute, modify, or link `blender`, `bpy`, or Cycles libraries. Inter-process communication occurs strictly through declarative scene/image files (`.glb`, `manifest.json`, `.png`, `.exr`, `.blend`) and line-delimited stdio JSON frames. The only KITE code executed inside the user's Blender Python interpreter is [`crates/kite-studio-core/scripts/kite_blender_bridge.py`](crates/kite-studio-core/scripts/kite_blender_bridge.py) (`resources/scripts/kite_blender_bridge.py` in desktop bundles), authored originally by KITE Studio contributors and dual-licensed under `Apache-2.0 OR MIT` (GPL-compatible; see [Blender License](https://www.blender.org/about/license/)). Rendered images and `.blend` files produced are the user's own work. *Blender®* is a registered trademark of the Blender Foundation; KITE Studio is an independent project and is not affiliated with, sponsored by, or endorsed by the Blender Foundation.
