# Third-Party Notices — KITE2

```text
KITE2
Copyright 2026 Zekeriya Düzgün

KITE2 is licensed under the Apache License, Version 2.0 (see LICENSE). It is a thin fork of Boltz-2 and
reuses code from an earlier project of the same author. The third-party material below keeps its own license.

1. Boltz 2.2.1
   MIT License, Copyright (c) 2024 Jeremy Wohlwend, Gabriele Corso, Saro Passaro.
   The installed boltz==2.2.1 package is imported unchanged. The functions that must differ are copied into
   src/kite2/engine/ and every change is marked "# KITE2:". The full license text is kept in
   src/kite2/engine/BOLTZ_LICENSE (identical to third_party/boltz-2.2.1/LICENSE, which is not tracked in git).

2. alphafold3-pytorch
   MIT License, Copyright (c) 2024 Phil Wang, as stated in the Boltz source headers.
   Parts of the Boltz diffusion code, and through it src/kite2/engine/sampler.py, start from this code.

3. Published parameter tables and methods
   src/kite2/score/data/ad4_desolv_huey2007.json: values transcribed from Huey R, Morris GM, Olson AJ,
   Goodsell DS. J Comput Chem 2007, 28, 1145-1152.
   src/kite2/score/data/tripos52_torsions.json: values transcribed from Clark M, Cramer RD, Van Opdenbosch N.
   J Comput Chem 1989, 10, 982-1012.
   The ChemPLP score follows Korb O, Stützle T, Exner TE. J Chem Inf Model 2009, 49, 84-96. The code was
   written for the earlier project and copied here.

4. Earlier project of the same author
   Parts of src/kite2/score/, src/legacy_eval/ and legacy_kite/ were copied from the earlier in-house docking
   project (Apache License 2.0). KAYNAK.md records the origin of each copy.

Not included in this repository, and used under their own licenses: the Boltz-2 model weights, AutoDock Vina,
GNINA, PoseBusters, RDKit, PyTorch, and the other packages that the setup scripts install.

```
