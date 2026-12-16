# KITE

Python modules are in [src/kitedock](src/kitedock/). Set `PYTHONPATH=src` from this directory. Run `cargo check --locked --manifest-path rust/kite_core/Cargo.toml` to check the Rust extension and use `maturin develop --release` in `rust/kite_core` to install it into a virtual environment. See [tests](tests/) for examples. Historical packaging scripts refer to separately supplied Python environments, data and tools. The package notices describe the original distributions. No external executable is included in this snapshot.
