# Reconstruct the Linux sources for the Zenodo software archive

The [software record](https://doi.org/10.5281/zenodo.25163148) contains prepared-input builds. Both binaries report `1.0.0-alpha.5.standalone.1`. They read model and parameter data separately. The [study builds](../README.md) embed those files.

| Source variant | Program | Features |
| --- | --- | --- |
| [matrix](matrix.sha256) | `software/kite-apex` | `benchmark-controls,cuda-cnn` |
| [plus](plus.sha256) | `software/kite-apex-plus` | `benchmark-controls` |

Each subdirectory contains only changed files. Run these commands **from the parent benchmark directory**, with Python 3.9+ and the Linux compiler setup in the [build guide](../README.md). Each destination must be new. The script uses only files listed in the corresponding manifest, checks every SHA-256 and leaves the original source intact.

```bash
work=$(mktemp -d "$HOME/kite-replay.XXXXXXXX")
python3 replay/materialize.py matrix "$work/matrix"
python3 replay/materialize.py plus "$work/plus"
(cd "$work/matrix" && cargo build --locked --release --features benchmark-controls,cuda-cnn)
(cd "$work/plus" && cargo build --locked --release --features benchmark-controls)
```

The matrix variant uses the prepared ligand branches and system math. Its manifest omits the Meeko port and Windows math implementation. The plus variant applies ten additional Rust files. Its [docking path](plus/src/dock.rs) invokes [external KITE2](plus/src/kite2_support.rs) before the four generators when Apex+ is requested. Accepted KITE2 poses enter the pool after the four generators. An unsuccessful call or empty accepted set stops the Apex+ run. Use the archive's launcher and input instructions for the external KITE2 dependency, model setup and reference inputs.

The two manifests describe the recovered Linux source trees with public documentation and the same path cleanup as the main source. Both Linux programs were rebuilt from these source variants with the historical toolchain and cached dependencies. Each executable matched the corresponding archived file byte for byte. The archive used Zig 0.15.2, Rust 1.99.1 and the following compiler options for a build under the user’s home directory.

```bash
export RUSTFLAGS="--remap-path-prefix=$HOME=/build -C strip=symbols"
```

Set this before compiling to reproduce the path remapping. A build in another environment can produce different executable hashes.

| Linux archive file | SHA-256 |
| --- | --- |
| `kite-apex` | `139af44c84ad1cd992c992a2b7ed8af5e73d3ec079be5c118efe101c3be30216` |
| `kite-apex-plus` | `c4e8d35ef8a1b03e8bbf9c13e8005a147cf9d96ed2c8507d7b4d64d525ea209c` |
