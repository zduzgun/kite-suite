//! ChemPLP preparation: receptor and ligand typing, PLP grids, GA fitting points. The Rust replacement for the
//! RDKit/NumPy/Numba preparation `kitedock` ran before it called `kite_core`. See each module for the
//! reference file it ports and `work/claude_apex_ga/parity` for how agreement is measured.
pub mod case;
pub mod grid;
pub mod ligand;
pub mod meeko_tree;
pub mod mol;
pub mod receptor;
pub mod sdf;
pub mod tripos_table;
