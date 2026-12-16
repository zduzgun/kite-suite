//! Shared binary wire framing and serde protocol contracts for KITE Studio.

pub mod affinity;
pub mod agent;
pub mod analysis;
pub mod batch;
pub mod blender;
pub mod campaign;
pub mod copilot;
pub mod docking;
pub mod error;
pub mod frame;
pub mod md;
pub mod project;

pub use affinity::*;
pub use agent::*;
pub use analysis::*;
pub use batch::*;
pub use blender::*;
pub use campaign::*;
pub use copilot::*;
pub use docking::*;
pub use error::*;
pub use frame::*;
pub use md::*;
pub use project::*;
