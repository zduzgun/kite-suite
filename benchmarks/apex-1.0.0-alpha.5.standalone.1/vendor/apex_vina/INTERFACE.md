# `apex_vina` Bridge Interface (`0.1.0`)

Status: **Exact requested signature, no breaking changes.**

## Crate Path & Dependency

```toml
apex_vina = { path = "vendor/apex_vina" }
```

- Pure Rust (`edition = "2021"`, `std`-only, zero external crate or C/FFI/OpenBabel/Python dependencies).
- License: `Apache-2.0` (see `PROVENANCE.md` and `LICENSE`).

## Public Rust API

```rust
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    Qvina2,
    Gnina,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub coordinates: Vec<[f32; 3]>,
    pub native_score: f32,
}

pub fn search(
    receptor: &Path,
    ligand: &Path,
    box_json: &Path,
    policy: Policy,
    seed: u64,
    max_poses: usize,
) -> Result<Vec<Pose>, String>;
```

## Behavioural Contract

1. **Inputs**:
   - `receptor`: Raw `.pdb` (or `.pdbqt`) receptor file (`ATOM`/`HETATM`).
   - `ligand`: Single-molecule SDF `V2000` ligand file (Kekulé `1..3` or aromatic `4` bond orders; heavy-atom-only or explicit-H SDFs supported).
   - `box_json`: JSON search box accepting top-level or nested `"box"` object with `"center_A"` / `"center"` (`[x, y, z]`) or scalar `"center_x"/"center_y"/"center_z"`, and `"size_A"` / `"size"` (`[sx, sy, sz]`) or scalar `"size_x"/"size_y"/"size_z"` in Å.
2. **Outputs**:
   - Freshly generated 3D poses (`1..=max_poses`, or empty only when `max_poses == 0`).
   - `Pose::coordinates`: Exact **original input SDF atom order** (`0..N_sdf`), in Å (`f32`, all finite).
   - `Pose::native_score`: AutoDock Vina / smina empirical physical binding score in `kcal/mol` (`E_inter / (1 + 0.05846 * N_rot)`), sorted **ascending** (most negative = best physical pose first).
3. **Distinct Policies**:
   - `Policy::Qvina2` (`QVina/qvina` tag `QVina_2.1`, commit `0d064d4760f231ca8acec22e3cea63daa25879de`):
     - Shared receptor/ligand/torsion-tree/grid prep.
     - At BFGS entry (`bfgs.h`), applies the ported `QVina_2.1` `Visited::interesting(x, f, g)` history filter (`src/lib/visited.h`, `src/lib/visited.cpp:18-114`): circular ring buffer of `5 * d` parameter vectors (`x`, energy `f`, per-component exact-zero and positive gradient flags), querying the `4 * d` nearest parameter-space neighbors (`dist2`, plain coordinate difference) once full. Each neighbor runs `ele::check`: a single coordinate passes when neither endpoint has an exact zero gradient (`== 0.0`) and `!(now_positive ^ (x[i] - p.x[i] > 0) ^ (f - p.f > 0))`; a neighbor passes `check` only if **all** `d` coordinates pass (`!not_yet_checked`); `interesting` returns `true` as soon as **any** of the `4 * d` neighbors passes `check`, and skips BFGS (`false`) only when all `4 * d` neighbors fail `check`.
     - Documented Rust adaptations vs upstream C++ `QVina_2.1`: (a) arbitrary-length coordinate flag slices instead of 64-bit `long long` bitmasks so high-torsion ligands (`d > 64`) cannot overflow; (b) deterministic per-chain `Visited` ring buffer (plus two-wave cross-chain history handoff) instead of an unsynchronized multithreaded shared ring so `seed` produces identical poses independent of OS thread scheduling; (c) direct raw PDB + SDF V2000 preparation instead of external PDBQT files.
     - Classical Vina single-category mutation (`position` / `orientation` / `single torsion`), `1.0 Å` heavy-atom RMSD clustering, and `3.0 kcal/mol` `energy_range` output filtering.
   - `Policy::Gnina` (`gnina/gnina` tag `v1.3.3`, commit `6fe1ce2bb9c35c8067de9f49bb9169857dfbad70`, `gninasrc/lib/`):
     - Shared receptor/ligand/torsion-tree/grid prep.
     - Two-stage minimization (`!minimize_single_full` in `monte_carlo.cpp`): truncated BFGS pre-evaluation on every mutated candidate -> Metropolis gate (`T = 1.2`) -> full accurate-line-search BFGS refinement on accepted candidates (no `Visited` skip filter).
     - Wider per-chain saved basin archive (`num_mc_saved = 50`) and `1.0 Å` heavy-atom RMSD clustering **without** a `3.0 kcal/mol` energy-range cutoff, preserving diverse pocket modes up to `max_poses` for downstream CNN rescoring.
4. **Determinism & Concurrency**:
   - Deterministic per `(policy, seed)` independent of worker thread count.
   - Worker pool respects `APEX_VINA_THREADS`, then `RAYON_NUM_THREADS`, falling back to `available_parallelism().min(8)`.
   - Zero external binaries, zero Python, zero archived poses at runtime.
