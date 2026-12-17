# Building 1.0.0-alpha.5.standalone.1

[Linux build, asset preparation and checks](../README.md) · [Prepared-input editions](../replay/README.md)

## Windows x86-64 cross-build from Linux or WSL

Use the same four build inputs and `KITE_EMBEDDED_DATA_DIR` as for Linux. Install the Rust Windows GNU target, Zig 0.15.2 and the MinGW-w64 archiver. Run in the benchmark directory. These instructions describe the original build environment. The public source audit rebuilt the Linux programs.

```bash
rustup target add x86_64-pc-windows-gnu
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$PWD/tools/build/zig-windows-cc.sh"
export CC_x86_64_pc_windows_gnu="$CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER"
export AR_x86_64_pc_windows_gnu=x86_64-w64-mingw32-ar
cargo build --release --locked --target x86_64-pc-windows-gnu --features standalone-cpu,cuda-cnn
```

Cargo writes `target/x86_64-pc-windows-gnu/release/kite3.exe`. Use [RELINKING.md](../RELINKING.md) when rebuilding a modified LGPL component.
