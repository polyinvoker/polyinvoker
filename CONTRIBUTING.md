# Contributing to PolyInvoker

**English** | [简体中文](docs/zh-CN/contributing.md)

Thank you for considering contributing to **PolyInvoker**!

## Architectural Invariants

1. **100% Pure Rust Core (Zero C/C++ FFI)**:
   Default workspace crates MUST NOT depend on native C/C++ libraries (`cmake`, `bindgen`, C++ toolchains; verified via `cargo tree -i cc`). All geometry kernels (`manifold-rust`, `parry3d`, `meshopt-pure`, `glam`, `sha2`) run purely in safe Rust so `cargo install` stays frictionless and `polyinvoker-geo` avoids host I/O to preserve a path toward future `wasm32` targets.
2. **Engine-Agnostic Kernel**:
   Keep core Rust operators strictly domain-neutral. Never hardcode game-specific shader channel conventions or project-specific material semantics into `polyinvoker-ops` or `polyinvoker-io`; express custom shading workflows cleanly via generic attributes and reusable `examples/modules/*.toml` subgraphs.
3. **Single Source of Truth Schemas & Catalog Parity**:
   Every operator parameter struct in `crates/polyinvoker-ops` must derive `Serialize`, `Deserialize`, `JsonSchema` (`#[serde(deny_unknown_fields)]`), register inside `OperatorParams` (with plain-language doc comments & aliases), and register a verified minimal example in `catalog.rs` exposed automatically via `polyinvoker schema list`, `polyinvoker schema operators`, and `polyinvoker mcp`.
4. **CoW SoA Discipline**:
   Read [docs/architecture.md](docs/architecture.md) carefully before editing `polyinvoker-geo`. Never unnecessarily clone topology buffers when modifying point coordinates or attributes.

## Verification Checklist

All pull requests must pass formatting, lints, docs, and workspace tests on **Rust >= 1.90**:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTFLAGS="-D warnings" cargo test --workspace
```

For new modeling or boolean/fracture/I/O code:
- Guard untrusted inputs against unbounded allocations, recursion, or non-finite floats using [`EvalLimits`](crates/polyinvoker-ops/src/limits.rs) and preserve MCP `--root` sandbox / `serve` HTTP security boundaries (see [SECURITY.md](SECURITY.md)).
- Validate output invariants (`out.validate()?`) and add topology health checks (`has_nan == false`, `degenerate_faces == 0`, strict closed 2-manifold edge pairing where applicable).
- Use `OpError::group_not_found` and `OpError::attrib_not_found` for actionable closest-match diagnostics.
- Verify exported `.glb` / `.usda` roundtrips and update [docs/operator-reference.md](docs/operator-reference.md) (validated automatically by tests) plus localized translations.

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md).
