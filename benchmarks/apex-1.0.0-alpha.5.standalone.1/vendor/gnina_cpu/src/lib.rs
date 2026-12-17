//! GNINA v1.3.3 CPU search with the validated single-ligand budget.
#![allow(dead_code)]
macro_rules! profile_region {
    ($region:ident, $value:expr) => {{
        #[cfg(feature = "search-profile")]
        { crate::search_profile::measure(crate::search_profile::Region::$region, || $value) }
        #[cfg(not(feature = "search-profile"))]
        { $value }
    }};
}

#[cfg(feature = "search-profile")]
pub mod search_profile;

mod box_json;
mod gnina_cpu;
mod grid;
mod mt19937;
mod native_math;
pub use native_math::exp as reference_expf;
mod prep;
mod sdf_io;
mod xs;

pub use self::gnina_cpu::{select_native, Output, Refined};
pub use self::prep::{scoring_frames, ScoringFrame};
use std::path::Path;

pub fn search(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    seed: u32,
    modes: usize,

) -> Result<Output, String> {
    search_with_workers(receptor, ligand, bounds, seed, modes, 4)
}

pub fn search_with_workers(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    seed: u32,
    modes: usize,
    workers: usize,
) -> Result<Output, String> {
    let ligand = prep::load_ligand_sdf_v133(ligand)?;
    let bounds = box_json::load_box_json(bounds)?;
    let receptor = prep::load_receptor_pocket(receptor, Some(&bounds))?;
    let movable = ligand.heavy_atoms.len() + ligand.perceived_polar_h;
    let iterations = (25 + movable) / 3;
    let budget = gnina_cpu::Budget {
        seed,
        threads: workers.clamp(1, 8),
        chains: 8,
        steps: 105 * (50 + movable + 10 * (6 + ligand.num_torsions())),
        pre_iters: iterations,
        full_iters: iterations,
        saved: 50,
        modes,
        trace_steps: 0,
        trace_chain: 0,
    };
    gnina_cpu::dock(&ligand, &receptor, &bounds, &budget)
}
