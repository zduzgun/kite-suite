F_Bench prepared-input edition, 2026-12-13. The original search and scoring code uses the supplied ligand branches and system math. The Meeko adaptation, Windows glibc adaptations and embedded model and parameter data are excluded. Third-party rights and all prior grants remain in force.

Historical notes for the upstream tree follow. They do not describe the component selection of this build.

# Source provenance

| Code | Upstream sources and notices |
| --- | --- |
| KITE3 and KITE-GA core | Original KITE code under Apache-2.0. See LICENSE and vendor/apex_ga/NOTICE.md. |
| QVina2.1 and Vina | QVina/qvina commit 0d064d4760f231ca8acec22e3cea63daa25879de. Rust adaptation of search, optimization and grid scoring. See vendor/apex_vina/PROVENANCE.md and LICENSE. |
| GNINA CPU | gnina/gnina v1.3.3, commit 6fe1ce2bb9c35c8067de9f49bb9169857dfbad70. Rust physical search, minimization and coordinates. See vendor/gnina_cpu/src/gnina_cpu.rs and its Apache, Arm MIT and Boost terms. |
| Grid and input typing | libmolgrid v0.5.5, commit 4674cfa0835ae777c0eb9a75562bfb16e28d1bbe, supplies the mathematical grid reference. GNINA v1.3.3 supplies settings and comparison behavior. The PDB/SDF paths use independent Rust preparation and RDKit-based ligand perception. The historical comparison comments from the frozen Alpha.3 baseline were reworded for the repository review. See [source scope](docs/review/SOURCE-SCOPE.md). The inspected source and binaries have no Open Babel dependency or known embedded Open Babel tables. |
| GA preparation and fitting | Meeko 0.8.0, RDKit Release_2025_09_4, Reference LAPACK, OpenBLAS and Boost. SeedSequence portions adapt the MIT-licensed O’Neill/NumPy implementation in numpy/random/bit_generator.pyx. See vendor/apex_ga/NOTICE.md and full license texts. |
| Math on Windows | GNU libc 2.39 and Sun fdlibm routines in vendor/apex_math. The LGPL-derived portions compile on Windows. Linux uses system math. |
| MMFF94 parameter data | The custom loader accepts a data file prepared locally from the user's copy of RDKit Release_2025_09_4 Params.cpp. The original database retains its Merck notices. The local standalone-cpu build embeds the hash-verified JSON file. |
| GNINA model weights | MODELS.md records the sources and hashes. The local standalone-cpu build embeds the three verified ONNX files. |

The Rust ports and external MMFF94 loader are modifications to the referenced implementations. Preserve their individual attribution and license files.
