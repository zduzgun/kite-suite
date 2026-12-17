# KITE Apex 1.0.0-alpha.5.standalone.1

This is the Standard Apex source for the known-pocket F_Bench experiment. The four generators are KITE3, QVina2.1, GNINA and KITE-GA. The final ranking uses three GNINA CNNs. Select `--mode apex` explicitly. The CLI default is Cruise.

[Study and analysis code](https://github.com/zduzgun/kite-apex-benchmark) · [Numerical data](https://doi.org/10.5281/zenodo.25252652) · [Prepared-input Apex and Apex+](replay/) · [Source hashes](SOURCE.sha256)

## Choose a build

| Purpose | Cargo features | Data |
| --- | --- | --- |
| Standard Apex, default seed 20261201 | `standalone-cpu,cuda-cnn` | Three ONNX files and MMFF94 embedded at build time |
| Additional seeds and controlled engine subsets | `standalone-cpu,cuda-cnn,benchmark-controls` | Same four build inputs |
| CPU only | `standalone-cpu` | Same four build inputs |
| Zenodo software archive, Linux | [Separate source variants](replay/README.md) | External data and prepared inputs |

The study used seeds 20261201, 20261202 and 20261203. The runner selected the regular binary for default-seed built-in profiles and a controlled build for additional seeds and other subsets. The package version alone cannot identify which build ran. The [older suite component](../../apex/) is a separate alpha.4 package.

## Build on Linux x86-64

Run these commands in this directory. The source has the standalone changes applied. No source archive or patch download is needed.

1. Use Rust and Cargo 1.99.1, a compatible linker and a Clang-compatible C compiler. The historical build used Zig 0.15.2 targeting glibc 2.35. Make the `zig` command available for the included wrapper.
2. Follow [MODELS.md](MODELS.md) for the three pinned TorchScript inputs and local filenames in `input-models/`. Get [RDKit Params.cpp](https://raw.githubusercontent.com/rdkit/rdkit/Release_2025_09_4/Code/ForceField/MMFF/Params.cpp) separately as `Params.cpp`. Use these inputs under their respective terms. The converter uses PyTorch and NumPy. Use a fresh `models/` directory.
3. Run the following commands in Bash. A hash mismatch means that the inputs differ from those used for the study. Resolve any mismatch before compiling.

```bash
set -eu
sha256sum -c SOURCE.sha256
mkdir -p models
python3 tools/export_onnx_logits.py input-models models
python3 tools/prepare_mmff94_data.py Params.cpp models/mmff94-rdkit-2025.09.4.json
(cd models && sha256sum -c ../BUILD-DATA.sha256)
export KITE_EMBEDDED_DATA_DIR="$PWD/models"
export CC_x86_64_unknown_linux_gnu="$PWD/tools/build/zig-linux-cc.sh"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$CC_x86_64_unknown_linux_gnu"
cargo build --locked --release --features standalone-cpu,cuda-cnn
cp target/release/kite3 target/release/kite
cargo build --locked --release --features standalone-cpu,cuda-cnn,benchmark-controls
cp target/release/kite3 target/release/kite-bench
./target/release/kite --version
./target/release/kite-bench doctor --device cpu
```

The standalone executable embeds the four local data files. CPU inference uses Tract. CUDA inference also requires a compatible NVIDIA runtime and ONNX Runtime with the CUDA provider. Use `ORT_DYLIB_PATH` to identify the runtime library. Test with `doctor --device cuda` before running a CUDA comparison. [Windows build notes](docs/BUILD.md)

## Run one prepared case

Supply the files for one case. The study used a known pocket, prepared receptor and ligand files and a common case-specific box. The example keeps all poses. Choose a new output directory for each run.

```bash
KITE3_BENCH_ENGINES=kite3,qvina2,gnina,kite_ga KITE3_BENCH_SEED=20261202 \
  ./target/release/kite-bench dock --mode apex --device cuda --resources 100 \
  --output-poses all --vina-pdbqt receptor.pdbqt query.pdbqt \
  --ga-receptor-pdbqt receptor.pdbqt --reference-ligands gnina.sdf ga.sdf \
  receptor.pdb query.sdf box.json results-20261202
```

The runner used CPU affinity in addition to these options. CPU-only tests can use `--device cpu`. A CPU smoke test alone cannot establish CUDA results or study timings.

## Provenance and verification

The original alpha.5 archive (SHA-256 `5ce116bea9c1ba753977c1fef4d2218f40f7b40b21c3203429fa0459729369e1`) and standalone patch (`3f7be28a0f2345131aa827d78f82645cc939834fd2aca4800ff804c04d75825d`) reconstructed 500 files matching both preserved Linux build trees. All 118 Rust files, Cargo manifests and lockfiles, build scripts, preparation tools and compiled assets retain their original bytes. This distribution replaces the old user guides, omits review figures, example data and viewers, and shortens one workstation path in a vendor provenance note. [SOURCE.sha256](SOURCE.sha256) covers the published study files, excluding this page, supplemental manifests and the replay variants.

| Rebuilt Linux executable | Historical and local rebuild SHA-256 |
| --- | --- |
| Standard | `1be91df34da8154bd627d11150c7428b62c9995bbba5603fedd777800a1ba93d` |
| Benchmark controls | `0b9e325037b01a2ec4cc4bdc412eb29c6afef06cc0821d314bae8f20c8c1dd2f` |

Both comparisons used the original toolchain and cached dependencies. Both three-model CPU smoke tests passed. Binary hashes can vary on other toolchains. This source check did not rerun F_Bench.

## Licensing

Original KITE code is under [Apache-2.0](LICENSE). Keep the [notices](NOTICE) and [component terms](LICENSING.md), including the LGPL provisions for the Meeko adaptation and Windows math code. See [source provenance](PROVENANCE.md) and [relinking instructions](RELINKING.md). References to extracting and patching an archive in historical notices describe steps already completed here. The source distribution excludes model weights, MMFF94 parameter data and runtime libraries.
