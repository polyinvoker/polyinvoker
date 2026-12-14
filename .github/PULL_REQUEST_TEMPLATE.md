## Summary
Describe what changed and why.

## Architectural Checklist
- [ ] Workspace remains 100% pure Rust with zero `cc` build dependencies (`cargo tree -i cc` is empty).
- [ ] Core crates (`polyinvoker-ops`, `polyinvoker-io`) remain domain-neutral without game-specific conventions.
- [ ] Untrusted inputs respect `EvalLimits` / GLB bounds and preserve MCP `--root` & `serve` security checks.
- [ ] Operator docs (`docs/operator-reference.md` and translations) match live schema properties.

## Verification Run
- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
- [ ] `RUSTFLAGS="-D warnings" cargo test --workspace`
