# Overgrown Ruins & Environmental Asset Showcases

The declarative `.toml` graphs in this directory demonstrate **domain-agnostic core operators** in PolyInvoker combined with **reusable subgraph modules** in [`../../modules/`](../../modules/) (such as multi-channel PBR vertex weathering and root-locked wind vertex colors) and bundled self-contained test fixtures in [`../../assets/`](../../assets/).

Custom engine or pipeline metadata is authored purely declaratively via attributes (`@Cd`, `@uv`, `@material`, `@node_name`, `@marker`, and generic pass-through tags such as `@extra_nocollide` / `@extra_climb` mapped to glTF `node.extras` and OpenUSD custom attributes) and reusable `subgraph` definitions.

All graphs here are **100% self-contained** with zero external path dependencies and can be evaluated cleanly from the repository root:

```bash
polyinvoker eval examples/showcases/overgrown_ruins/fractured_viaduct_pier.toml \
  --out out/viaduct.glb \
  --render out/viaduct.png
```
