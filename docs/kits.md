# Everyday Parameterized Starter Kits Guide

**English** ([Directory](../examples/kits/README.md)) | [简体中文](zh-CN/kits.md)

Starter kits in [`examples/kits/`](../examples/kits/) are self-contained, parameterized building blocks designed so both creators and AI Agents can customize geometry cleanly without rewriting internal DAG nodes.

## Included Kits

| Kit | Exposed `[params]` | Quick Command |
| :--- | :--- | :--- |
| [`staircase.toml`](../examples/kits/staircase.toml) | `steps`, `width`, `total_rise`, `total_run`, `tread_thickness`, `tread_overhang`, `stringer_depth`, `stringer_thickness`, `railing_height`, `seed` | `polyi eval examples/kits/staircase.toml -p steps=14 -p total_rise=3.0 -p total_run=4.2 --out out/stairs.glb` |
| [`stone_archway.toml`](../examples/kits/stone_archway.toml) | `wall_width`, `wall_height`, `wall_thickness`, `opening_width`, `opening_height`, `bevel_width`, `material` | `polyi eval examples/kits/stone_archway.toml -p opening_width=2.0 --out out/arch.glb` |
| [`wooden_crate.toml`](../examples/kits/wooden_crate.toml) | `width`, `height`, `depth`, `planks`, `board`, `batten`, `gap`, `skid_height`, `seed` | `polyi eval examples/kits/wooden_crate.toml -p width=1.6 -p height=0.7 -p planks=4 --out out/crate.glb` |
| [`stylized_boulder.toml`](../examples/kits/stylized_boulder.toml) | `seed`, `radius`, `squash`, `lumpiness`, `facet_depth`, `moss` | `polyi eval examples/kits/stylized_boulder.toml -p seed=77 -p radius=1.2 -p moss=0.0 --out out/rock.glb` |
| [`stylized_tree.toml`](../examples/kits/stylized_tree.toml) | `seed`, `trunk_height`, `crown_radius`, `crown_height`, `clumps`, `clump_size`, `autumn` | `polyi eval examples/kits/stylized_tree.toml -p seed=8 -p crown_radius=1.9 -p autumn=1.0 --out out/tree.glb` |

## Interactive Sliders (`polyi serve`)

Launch the loopback-locked local WebGL2 preview studio directly on any kit to drag sliders generated automatically from `[params]` and download `.glb` or `.usda`:

```bash
# Built-in zero-clone demo (fractured_pillar, smart_mask_shrine, rope_bridge, stone_archway, stylized_tree)
polyi serve --demo --open
# Or open any local kit file
polyi serve examples/kits/staircase.toml --open
```

By default `polyi serve` uses an embedded offline WebGL2 viewport (`--renderer offline`). Pass `--renderer threejs` if you want optional CDN Three.js rendering.

## Headless Rendering & Inspection

```bash
# Inspect telemetry and sample the first 8 attribute rows
polyi inspect examples/kits/stone_archway.toml -p opening_width=2.4 --sample 8

# Render a custom 1024x1024 4-view PNG sheet (material, cd-rgb, cd-a, or normal shading)
polyi render examples/kits/wooden_crate.toml --out out/crate_norm.png --color-mode normal --size 1024
```

## Authoring Your Own Kit

Every starter kit follows the [Graph IR specification](graph-ir.md):

1. Put human-readable defaults under `[params]` (numbers, booleans, strings, or 3-component vectors).
2. Reference parameters inside `[nodes.*]` via `"$name"` (typed value) or `"${name}"` (inside expressions/strings).
3. Set `[output].target` and assert geometric invariants (`has_nan == false`, `degenerate_faces == 0`, `bbox.min.y >= -0.001`).
