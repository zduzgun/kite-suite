# Rebuild or relink KITE Apex 1.0.0-alpha.4

Use the matching source archive that accompanies the binaries. It includes the
Rust adaptations and the original third-party license files. The combined work
can be built with changes to the included LGPL components. The applicable LGPL
copies are vendor/apex_ga/LICENSE-MEEKO.txt and vendor/apex_math/COPYING.LESSER.

In the matching release source archive, the pinned Cargo.lock and a Rust 1.99.1 toolchain were used for this candidate.
Build on each platform with:

```text
cargo build --release --locked --features cuda-cnn
```

The Windows target is x86_64-pc-windows-gnu. Use the linker and C compiler setup in [the build guide](docs/BUILD.md).

The Linux binary uses x86_64-unknown-linux-gnu. A host linker and glibc headers
are required. The build can resolve pinned Rust crates through Cargo's registry
or an equivalent local mirror. CPU inference uses the built-in Tract backend.
The CUDA path opens ONNX Runtime supplied by the user's platform.

To verify the replacement, rebuild after editing
vendor/apex_ga/src/prepare/meeko_tree.rs on both platforms, or
vendor/apex_math/src/lib.rs on Windows. Run the rebuilt executable with the same
external model and MMFF94 data files. See [MODELS.md](MODELS.md) and the [source build guide](docs/BUILD.md) for data and compiler setup.
