---
name: Bug report
about: Report a crash, geometry bug, assertion mismatch, or CLI/MCP issue
title: "[Bug]: "
labels: bug
---

## Describe the Bug
A clear description of what happened vs. what you expected.

## Environment
- `polyinvoker --version`:
- `rustc --version`:
- OS / architecture:

## Minimal Reproducer
If possible, attach a minimal `.toml` Graph IR snippet or command:

```toml
# minimal repro.toml
```

Command executed:

```bash
polyi eval repro.toml --out out.glb
```

## Error Output / `GeoReport`
Paste stderr, stack trace, or JSON report output here.
