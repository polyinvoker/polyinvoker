# Everyday Parameterized Starter Kits Guide

**English** ([Directory](../examples/kits/README.md)) | [简体中文](zh-CN/kits.md)

Starter kits in [`examples/kits/`](../examples/kits/) are self-contained, parameterized building blocks designed so both creators and AI Agents can customize geometry cleanly without rewriting internal DAG nodes.

## Included Kits

| Kit | Exposed `[params]` | Quick Command |
| :--- | :--- | :--- |
| [`industrial_vent_panel.toml`](../examples/kits/industrial_vent_panel.toml) | `width`, `height`, `frame_width`, `frame_depth`, `louver_pitch`, `louver_thick`, `rib_width`, `rib_spacing`, `bolt_pitch`, `bolt_radius`, `bevel_width` | `polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --strict --detect-intersections` |
| [`hull_panel_outfitter.toml`](../examples/kits/hull_panel_outfitter.toml) | `hull_sides` (`4`/`6`/`8`), `hull_radius`, `hull_height`, `top_taper`, `edge_margin`, `frame_width`, `frame_depth`, `louver_pitch`, `bolt_pitch` | `polyi eval examples/kits/hull_panel_outfitter.toml --preset octagonal_pod --out out/hull.glb` |
| [`staircase.toml`](../examples/kits/staircase.toml) | `steps`, `width`, `total_rise`, `total_run`, `tread_thickness`, `tread_overhang`, `stringer_depth`, `stringer_thickness`, `railing_height`, `seed` | `polyi eval examples/kits/staircase.toml --preset grand_lobby --out out/stairs.glb` |
| [`stone_archway.toml`](../examples/kits/stone_archway.toml) | `wall_width`, `wall_height`, `wall_thickness`, `opening_width`, `opening_height`, `bevel_width`, `material` | `polyi eval examples/kits/stone_archway.toml --preset grand_gate --out out/arch.glb` |
| [`wooden_crate.toml`](../examples/kits/wooden_crate.toml) | `width`, `height`, `depth`, `planks`, `board`, `batten`, `gap`, `skid_height`, `seed` | `polyi eval examples/kits/wooden_crate.toml --preset long_cargo --out out/crate.glb` |
| [`stylized_boulder.toml`](../examples/kits/stylized_boulder.toml) | `seed`, `radius`, `squash`, `lumpiness`, `facet_depth`, `moss` | `polyi eval examples/kits/stylized_boulder.toml --preset bare_monolith --out out/rock.glb` |
| [`stylized_tree.toml`](../examples/kits/stylized_tree.toml) | `seed`, `trunk_height`, `crown_radius`, `crown_height`, `clumps`, `clump_size`, `autumn` | `polyi eval examples/kits/stylized_tree.toml --preset autumn_oak --out out/tree.glb` |

## Kit Introspection & Exhaustive Extreme Verification (`polyi kit`)

Every starter & flagship kit ships with declarative `[meta]`, bounded `[params.<name>]` (`min`/`max`/`step`/`choices`/`description`), and named `[presets.*]` — inspectable and verifiable in one command:

```bash
polyi kit info examples/kits/industrial_vent_panel.toml
polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --random 10 --strict --detect-intersections --format markdown
```

## Interactive Sliders (`polyi serve`)

Launch the loopback-locked local WebGL2 preview studio directly on any kit to drag sliders generated automatically from `[params]` and download `.glb` or `.usda`:

```bash
# Built-in zero-clone demo (fractured_pillar, smart_mask_shrine, rope_bridge, stone_archway, stylized_tree, clay_chronometer)
polyi serve --demo --open
# Or open any local kit file
polyi serve examples/kits/staircase.toml --open
```

By default `polyi serve` uses an embedded offline WebGL2 viewport (`--renderer offline`). Pass `--renderer threejs` if you want optional CDN Three.js rendering.

## Headless Rendering & Inspection

```bash
# Inspect telemetry and sample the first 8 attribute rows
polyi inspect examples/kits/stone_archway.toml -p opening_width=2.0 --sample 8

# Render a custom 1024x1024 4-view PNG sheet (material, cd-rgb, cd-a, or normal shading)
polyi render examples/kits/wooden_crate.toml --out out/crate_norm.png --color-mode normal --size 1024
```

## Authoring Your Own Kit

Every starter kit follows the [Graph IR specification](graph-ir.md):

1. Put human-readable defaults under `[params]` (numbers, booleans, strings, or 3-component vectors).
2. Reference parameters inside `[nodes.*]` via `"$name"` (typed value) or `"${name}"` (inside expressions/strings).
3. Set `[output].target` and assert geometric invariants (`has_nan == false`, `degenerate_faces == 0`, `bbox.min.y >= -0.001`).
