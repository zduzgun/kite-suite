# apex_ga: reused KITE sources, pure-Rust ChemPLP preparation, and MMFF94 torsion integration

The crate contains Apache-2.0 KITE code and adaptations under the upstream terms below.
The Merck-noticed numeric MMFF94 tables are supplied externally by the user.

## Apex MMFF94 library integration (`search_mmff94_files`)

This library revision integrates the independently verified `deliveries/kitega-mmff94-dev10-20261119/apex_ga`
modules (see `deliveries/kitega-mmff94-dev10-20261119/REPORT.md`) without DEV CLI binaries while preserving the
existing Tripos `search_files` entry point:

* `src/mmff_types.rs`: pure-Rust ligand MMFF94 atom typing and `setMMFFAromaticity` ported from RDKit `Release_2025_09_4`
  (`Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp`, `Code/GraphMol/Aromaticity.cpp`; BSD 3-Clause, see
  [`LICENSE-RDKIT.txt`](LICENSE-RDKIT.txt)).
* `src/mmff_params.rs` and `src/mmff_params_tables.rs`: pure-Rust MMFF94 data loading and torsion parameter lookup (`MMFFTOR`, `MMFFDEF`,
  `MMFFPROP`, `MMFFAROM`, bond/4,5-ring torsion classes, 5-stage equivalence and secondary-type fallback, and `(a)`-`(h)`
  empirical rules) ported from RDKit `Release_2025_09_4` (`Params.h`, `Params.cpp`, `AtomTyper.cpp`; BSD 3-Clause, see
  [`LICENSE-RDKIT.txt`](LICENSE-RDKIT.txt)).
* `src/mmff_energy.rs`: 360-degree MMFF94 Fourier torsion table builder in input SDF bond neighbor order.
* `src/lib.rs::search_mmff94_files`: runs MMFF94 KITE-GA search over either validated archived receptor PDBQT
  (`archived_pdbqt = true`) or normalized raw receptor PDB (`archived_pdbqt = false`, `keep_waters = false`), applies
  exact final grid-free PLP candidate rescoring (`prepare::grid::exact_plp`) before clustering, and clusters candidates
  with caller-supplied heavy-atom symmetry maps in caller atom order (`0..n_input` coordinates preserved on output).
  Never silently falls back to Tripos.

## DEV10 Kabsch and RNG revision

* `src/decode.rs` and `src/lapack_svd.rs`: 3x3 Kabsch SVD drawing on Reference LAPACK (`dgesdd` bidiagonalization and
  bidiagonal SVD; [`LICENSE-LAPACK.txt`](LICENSE-LAPACK.txt)) with accumulation orders verified against OpenBLAS 0.3.30
  Haswell kernels ([`LICENSE-OPENBLAS.txt`](LICENSE-OPENBLAS.txt)).
* `src/mt19937.rs`, `src/boost_random_tables.rs`, and `src/legacy_rng.rs`: MT19937 stream with NumPy `SeedSequence`
  sub-seeds and Boost.Random tables. See [`LICENSE-NUMPY-SEEDSEQUENCE.txt`](LICENSE-NUMPY-SEEDSEQUENCE.txt) and [`LICENSE-BOOST.txt`](LICENSE-BOOST.txt).

## Reused KITE motor A core

Derived from `KITE_project/KITE/rust/kite_core/src/` (`Apache-2.0`, [`LICENSE`](LICENSE)):
`src/pose.rs`, `src/decode.rs`, `src/score.rs`, `src/ga.rs`, `src/polish.rs`, and `src/runs.rs` implement the Jones 1997
island GA operators, two-pass Kabsch chromosome decoding, grid ChemPLP terms, Nelder-Mead polish, and niche selection.
Nothing in `apex_ga` links Python, RDKit, SciPy, Numba, Open Babel, or external binaries at build or run time.

## Pure-Rust preparation modules

* `src/topology.rs`: ligand topology in caller atom order (`PoseArrays`).
* `src/prepare/mol.rs` and `src/prepare/sdf.rs`: V2000 SDF parser/writer, ring/aromaticity/conjugation/hybridisation
  perception, and explicit hydrogen placement (`MolOps::setTerminalAtomCoords` port from RDKit 2025.09,
  [`LICENSE-RDKIT.txt`](LICENSE-RDKIT.txt)).
* `src/prepare/meeko_tree.rs`: independent Rust port of Meeko 0.8.0 (`rigid_macrocycles=True`) torsion-tree perception
  ([`LICENSE-MEEKO.txt`](LICENSE-MEEKO.txt)).
* `src/prepare/ligand.rs` and `src/prepare/tripos_table.rs`: Korb 2009 Table 1 ligand typing, clash pairs, MMFF94
  (`prepare_ligand_mmff94`) and Tripos (`prepare_ligand_with`) torsion table construction.
* `src/prepare/receptor.rs`, `src/prepare/grid.rs`, and `src/prepare/case.rs`: archived `.pdbqt` (`Receptor::from_pdbqt`)
  and raw `.pdb` (`Receptor::from_pdb`) receptor preparation, `0.3 A` trilinear ChemPLP grids, exact grid-free PLP
  (`exact_plp`), and GA fitting sites.
