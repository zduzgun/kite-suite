# `apex_vina` Provenance, Source Versions, and Licensing

## License

`apex_vina` is licensed under the **Apache License, Version 2.0** (`LICENSE`).
Zero GPL / OpenBabel / RDKit / Python / external binary dependencies are linked or invoked at build time or runtime.

## Pinned Reference Sources & Local Binaries Audited

1. **AutoDock Vina 1.1.2 / QuickVina 2.1 (`Policy::Qvina2`)**
   - Upstream repository: `QVina/qvina`
   - Pinned release tag: `QVina_2.1` (`"QuickVina 2.1 (24 Dec, 2017)"`)
   - Pinned commit: `0d064d4760f231ca8acec22e3cea63daa25879de`
   - Upstream license: `Apache-2.0` (The Scripps Research Institute / Amr Alhossary, Stephanus Daniel Handoko, Yuguang Mu, Chee-Keong Kwoh)
   - Local reference binary audited for version/scoring verification:
     - Path: `KITE_project/KITE/third_party/qvina2/qvina2.1`
     - SHA-256: `bc1f908869181d17b48c9a9b4c2a28cce5264ccf3053e15bce32bb5baf83b43d`
   - Ported algorithmic components:
     - X-Score (`XS`) 19-type heavy-atom empirical Vina potential (`gauss1 = -0.035579`, `gauss2 = -0.005156`, `repulsion = 0.840245`, `hydrophobic = -0.035069`, `non_dir_h_bond = -0.587439`, `num_tors_div = 0.05846`, `8.0 Å` pairwise cutoff, `r^2` precalc `factor = 32`, `0.375 Å` trilinear grid cache with `v = 1000.0` curl) (`src/xs.rs`, `src/grid.rs`).
     - Analytical forward/backward kinematic torsion tree over `(position[3], orientation_axis_angle[3], torsions[M])` (`src/prep.rs`).
     - Quasi-Newton BFGS local optimizer (`src/bfgs.rs`) gated at entry by `Visited::interesting(x, f, g)` (`src/lib/visited.h`, `src/lib/visited.cpp:18-114` at commit `0d064d4760f231ca8acec22e3cea63daa25879de` -> `src/visited.rs`): circular ring buffer of `5 * d` entries, querying the `4 * d` nearest parameter-space neighbors once full, applying single-neighbor `ele::check` (`!(now_positive ^ new_x_bigger ^ new_y_bigger)` with plain coordinate differences and exact `== 0.0` zero-gradient exclusion across all `d` coordinates), returning `true` as soon as any 1 of `4 * d` neighbors passes `check`, and skipping BFGS (`false`) only when all `4 * d` fail `check`.
     - Single-DOF Vina Monte Carlo mutation (`T = 1.2`), `max_saved = 20`, `1.0 Å` heavy-atom RMSD clustering, and `3.0 kcal/mol` `energy_range` filtering (`src/search.rs`).

2. **GNINA v1.3.3 Physical Empirical Search (`Policy::Gnina`)**
   - Upstream repository: `gnina/gnina` (`gninasrc/lib/` smina/Vina physical search engine; David Ryan Koes et al.)
   - Pinned release tag: `v1.3.3`
   - Pinned commit: `6fe1ce2bb9c35c8067de9f49bb9169857dfbad70`
   - Upstream license for `gninasrc/lib/` empirical search: `Apache-2.0` (OpenBabel chemical I/O in `gnina` is **not** used; `apex_vina` parses raw `.pdb` and `.sdf` V2000 directly in pure Rust).
   - Local reference binary audited for `1e-5 kcal/mol` empirical term & affinity verification (`--score_only --cnn_scoring none`):
     - Path (WSL): `/home/user/kite2_wsl/bin/gnina-1.3.3/gnina`
     - SHA-256: `3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172`
   - Ported algorithmic components:
     - Shared XS physical scoring, `0.375 Å` trilinear grid cache, and kinematic torsion tree (`src/xs.rs`, `src/prep.rs`, `src/grid.rs`).
     - `gninasrc/lib/monte_carlo.cpp` two-stage minimization policy (`!minimize_single_full`, no `Visited` BFGS skip): truncated fast-Armijo BFGS pre-evaluation on every mutated candidate -> Metropolis acceptance (`T = 1.2`) -> full accurate-quadratic-line-search BFGS refinement on accepted steps (`src/bfgs.rs`, `src/search.rs`).
     - Expanded basin retention (`num_mc_saved = 50` per chain) and `1.0 Å` heavy-atom RMSD clustering **without** a `3.0 kcal/mol` energy-range cutoff, retaining diverse physical pocket poses up to `max_poses` for downstream 3-CNN ensemble ranking (`src/search.rs`).

## Documented Differences Between `apex_vina` (Rust) and Upstream C++ Binaries

In keeping with scientific reporting requirements, `apex_vina` is a faithful algorithmic Rust port of the `QVina_2.1` and `GNINA v1.3.3` physical search policies, **not** a bit-for-bit trajectory clone of the external C++ executables:

1. **Direct Raw Input Preparation (No PDBQT / No OpenBabel)**:
   - `qvina2.1` requires pre-converted `.pdbqt` inputs and `gnina` uses OpenBabel internal perception. `apex_vina` reads raw `.pdb` (`ATOM`/`HETATM`) and `.sdf` V2000 directly in pure Rust (`src/prep.rs`), assigning XS atom types from PDB residue/atom templates and V2000 valence/bond/aromatic perception while preserving the **exact input SDF atom order** on output.
   - Against `gnina v1.3.3 --score_only --cnn_scoring none` on raw PDB + SDF DEV poses (`5avf`, `1g50`), unweighted empirical Vina terms (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `non_dir_h_bond`), intramolecular energy, and total affinity agree to `< 1e-4 kcal/mol` (floating-point `f32`/`f64` rounding).
2. **PRNG & Thread-Count-Invariant Determinism**:
   - Upstream `qvina2.1` uses Boost `mt19937` and mutates a shared unsynchronized global `Visited` buffer across worker threads, making multi-threaded C++ runs non-deterministic across OS thread schedules.
   - `apex_vina` derives per-chain `SplitMix64`/`Xoshiro256++` streams from `(policy, seed, chain_idx)` and executes `Policy::Qvina2` in two deterministic waves (wave 0 warms history, wave 1 inherits a deterministic merged snapshot of wave 0's `Visited` ring), so identical `(policy, seed)` inputs produce identical poses regardless of worker thread count.
3. **Arbitrary-Dimension `Visited` Coordinates (`d > 64` Safe)**:
   - Upstream `QVina_2.1` stores `d_zero` and `d_positive` in 64-bit C++ `long long` bitmasks (`1LL << i`), which exhibits undefined shift behavior when `6 + N_rot >= 64`. `apex_vina` stores per-coordinate boolean slices while preserving the exact `QVina_2.1` single-neighbor `ele::check` logic for all `d`.
