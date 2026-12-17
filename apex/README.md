# KITE Apex and Apex+

**Version note.** This directory contains the alpha.4 package. The paper used [1.0.0-alpha.5.standalone.1](../benchmarks/apex-1.0.0-alpha.5.standalone.1/). The [prepared-input replay sources](../benchmarks/apex-1.0.0-alpha.5.standalone.1/replay/) include the Apex+ path.

Build the CPU version from this directory with a current stable Rust toolchain.

```sh
cargo build --release --locked --features embedded-cnn
./target/release/kite3 --help
```

The historical executable name is `kite3`. The [separate KITE3 project](../kite3/) has its own launcher. The Cargo package reports 1.0.0-alpha.4. The distribution notice identifies the alpha.5 lineage. Use the suite commit for an exact source identifier.

The feature includes CNN inference code. Prepare the external GNINA models and MMFF94 tables using [MODELS.md](MODELS.md). For the optional CUDA build, see [build instructions](docs/BUILD.md). See the [benchmark repository](https://github.com/zduzgun/kite-apex-benchmark) for study outputs and the [Affinity family](https://github.com/zduzgun/kite-affinity-fast) for integrated scoring.

Original KITE code is under [Apache-2.0](LICENSE). Keep [upstream notices](THIRD_PARTY_NOTICES.md) and [LGPL relinking instructions](RELINKING.md).
