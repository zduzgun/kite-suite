// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust, zero-GPL streaming Molecular Dynamics trajectory reader and analytics engine.

pub mod analysis;
pub mod dcd;
pub mod error;
pub mod pdb_traj;
pub mod session;
pub mod topology;
pub mod trajectory;
pub mod xtc;

pub use analysis::{export_md_csv, kabsch_transform_in_place, vdw_radius};
pub use dcd::{index_dcd, read_dcd_frame, write_dcd};
pub use error::MdError;
pub use pdb_traj::{index_pdb_trajectory, read_pdb_trajectory_frame};
pub use session::{MdSession, PreparedFrame};
pub use topology::{AtomRole, MdTopology};
pub use trajectory::{RawTrajectoryFrame, TrajectoryIndex, TrajectorySource};
pub use xtc::{index_xtc, read_xtc_frame, write_xtc_frame};
