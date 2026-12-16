# Third-Party Data & Software Notices — F_Bench

F_Bench — Time-Split Known-Pocket Protein-Ligand Docking Benchmark
Copyright 2026 Zekeriya Düzgün

1. First-Party Code (`tools/fbench.py`, `tests/`): Licensed under the Apache License, Version 2.0 (`LICENSE`).
2. Author-Curated Selection Tables, Box Definitions, and Documentation: Prepared for distribution under Creative Commons Attribution 4.0 International (`CC BY 4.0`, `LICENSE-DATA.md`).
3. Upstream Structural Data & Ported Filtering Definitions:
   - RCSB PDB / wwPDB Structural Coordinates and CCD Records: `CC0 1.0 Universal` (`https://www.wwpdb.org/about/usage-policies`).
   - Ligand Proper-Molecule Filtering Rules: Clean Python port of PLINDER (`Apache-2.0`, commit `a59a88668bdede857fc51ef5d3606eb0b0f25504`, `ligand_utils.py` & `artifacts_badlist.csv`).
   - PDBbind v2020 and PoseBusters v1 were used solely as external reference sets to compute sequence/ligand similarity strata and are NOT redistributed in this repository.
