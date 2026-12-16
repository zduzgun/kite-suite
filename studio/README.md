# KITE Studio 0.2.1

KITE Studio provides a desktop and web viewer, a docking interface, and tools for trajectory analysis and rendering. Install stable Rust and Node.js with npm. Desktop development also requires the [Tauri platform prerequisites](https://v2.tauri.app/start/prerequisites/).

From `studio/`, install dependencies with `npm ci`. Run `npm run dev` for the web interface or `npm run build` to build the static application. For desktop development run `npm run fetch:vina` to fetch the verified Vina sidecar and then `npm run tauri -- dev`.

Run the JavaScript tests with `npm test`, the Rust workspace tests with `cargo test --workspace --locked` and dependency checks with `npm run audit:licenses`. Some integration tests use locally installed programs. The npm private flag prevents registry publication of the workspace.

[Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Trademark policy](TRADEMARK_POLICY.md)
