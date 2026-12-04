# AGENTS.md

Workspace rules for `mepr` — pure-Rust MEP engineering library on `numr`.

## Architectural Invariants

- **Zero `unsafe`**: `unsafe_code = "forbid"` across the entire workspace.
- **Strict lint policy**: `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, and `unreachable` are `"deny"`; `missing_docs` is `"warn"`. Return typed errors everywhere.
- **Wiring-only module roots**: `lib.rs` and `mod.rs` files contain only module declarations and `pub use` re-exports — never implementations, structs, or tests.
- **Canonical SI units**: `mepr-core` stores thermodynamic, fluid, thermal, and geometric quantities in base SI units (m, kg, s, K, Pa, J, W, m^3/s, kg/kg) and derives secondary properties deterministically.
- **Multi-runtime & multi-DType (`numr`)**: Implement the pipe-network Global Gradient Algorithm (`mepr-fluid`) and fire sprinkler hydraulic solver (`mepr-fire`) generic over `R: numr::Runtime` (CPU, CUDA, WGPU) and `F64`/`F32` (`F64` primary for ill-conditioned loops; `F32` for GPU preview).
- **Config-driven climate & code packs**: `mepr-core`, `mepr-thermal`, and `mepr-fire` load regional climate design conditions, OTTV/RTTV coefficients, and sprinkler hazard/density tables from JSON config packs. Never hardcode country or jurisdiction defaults.
- **Analytical verification gates**: Gate psychrometrics on ASHRAE Handbook tables, thermal loads on ASHRAE 140 / hand-calculated RTS profiles, pipe hydraulics on EPANET 2.2 benchmark networks, and fire sprinkler loops on NFPA 13 / EN 12845 reference trees before large-model runs.

## Public Repo Hygiene

- Never put internal plans, research notes, strategic direction, or dev logs in `README.md`, `docs/`, code comments, or commits. Keep them in gitignored `research/`, `plans/`, or `devlog/`.
- Commit `Cargo.lock` only when resolved against published crates.io versions. Never commit a `Cargo.lock` generated with local `.cargo/config.toml` `[patch.crates-io]` overrides, `.cargo/config.toml`, machine-local paths, or downstream deployment details.

## Build & Test

- Copy `.cargo/config.toml.example` to `.cargo/config.toml` for local sibling `numr` paths.
- Check before committing:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo doc --workspace --no-deps` (with `RUSTDOCFLAGS="-D warnings"`)
  - `cargo nextest run --workspace --all-targets`
  - `cargo test --workspace --doc`
