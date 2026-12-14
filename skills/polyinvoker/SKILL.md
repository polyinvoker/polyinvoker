---
name: polyinvoker
description: Build, customize, inspect, and export verified, engine-ready procedural 3D assets (.glb, .gltf, .usda, .obj) via PolyInvoker's pure-Rust MCP server and CLI without desktop DCC overhead.
---

# PolyInvoker 3D Asset Compiler Skill

Use this skill whenever the user wants to create, modify, dimension-check, fracture, or export procedural 3D models (architectural props, furniture, boulders, stylized foliage, ruins, revolved vessels/columns, convex physics colliders, or deduplicated multi-variant scene packs) using **PolyInvoker** (`polyinvoker` / `polyi`).

## Core Principles

1. **Right-handed Y-up meters**: Positive `+Y` is up, ground rests at `Y = 0.0`, dimensions are in meters.
2. **Reuse parameterized starter kits first**: Before authoring a complex graph from scratch, check `examples/kits/` (`staircase.toml`, `stone_archway.toml`, `wooden_crate.toml`, `stylized_boulder.toml`, `stylized_tree.toml`) and `examples/showcases/revolved_ruins_kit.toml`, overriding their top-level `[params]` via `eval_graph(params=...)` or `patch_node(action="set_params", params=...)`.
3. **Progressive schema discovery (save tokens)**:
   - Call `list_operators` (optionally filtered by `category`) first for concise operator summaries, aliases, input counts, ordered `input_roles`, and minimal examples.
   - Only call `get_operator_schema(op="<name>")` for the specific operator you are configuring (always check `input_roles` on multi-input ops like `copy_to_points`, `space_colonization`, `voronoi_fracture`, `boolean`, and `ray_project`).
4. **Never guess geometry or field quality — inspect `GeoReport` + `attribute_stats` + `craft_hints`**:
   - Always check `topology_health`, `bounds`, `assertions_passed`, `attribute_stats` (`min`, `max`, `mean`, `std_dev`, `zero_ratio` for numeric fields & `@Cd` luminance), AND non-blocking `craft_hints` (`micro_floating_gap`, `unbeveled_sharp_box`, `flat_uniform_appearance`, `heavy_instance_prototype`, `degenerate_field`).
   - Calibrate noise frequency, amplitude, and smart-mask thresholds quantitatively via `attribute_stats` and assertions like `attrib.point.moss_mask.std_dev > 0.05` or `attrib.primitive.moss_mask.mean >= 0.15` (4-part `attrib.<domain>.<name>.<stat>` selects an exact domain; 3-part shorthand `attrib.<name>.<stat>` auto-prefers the first non-zero domain).
   - Use `render_sheet` (or CLI `polyi render graph.toml --node <intermediate_node> --color-mode material|cd-rgb|cd-a|normal`) to visually verify silhouettes, intermediate sculpting steps, and color balance: `material` renders glTF-accurate `@Cd` (linear RGBA → sRGB vertex colors, multiplied by `@base_color` when both are set, or material palette when `@Cd` is absent) plus `@emissive` glow; `cd-rgb`/`cd-a` inspect raw attribute channels; `normal` isolates subtle geometric relief.
5. **Derived Parameter Expressions (`$eval(...)`)**:
   - Declare clean user-facing `[params]`, reference them directly as `"$param"` or `"${param}"`, and compute derived dimensions, center offsets, curve profile coordinates, or integer counts inline using `"$eval(...)"` (e.g. `center = [0.0, "$eval(height * 0.5)", 0.0]`, `count = "$eval(steps + 2)"`, `size = "$eval(vec3(w, run / steps + 0.012, d))"`). Avoid boilerplate `box(1,1,1) + attrib_expr` scaling hacks.
6. **Respect `--root` workspace confinement**: All file reads (`path`, `subgraph.path`, `import_glb.path`) and writes (`export_path`, `render_path`, `output_path`) are confined inside the MCP `--root` directory. Pass `overwrite: true` explicitly when replacing existing files.

## Visual Craft Playbook (Avoid Flat Blockout Look)

Apply these battle-tested pure-geometry craft patterns so exported `.glb`/`.usda` assets read cleanly in Three.js, Godot, Unity, Unreal, and Blender even without external image textures:

1. **Smart Geometric Masks & Field-Driven Modeling (AO + Curvature + Ground Proximity + Noise)**:
   - Combine geometry-derived fields (`attrib_occlusion` -> `@ao`/`@sky_occlusion` where `0.0` = open and `1.0` = occluded — always pass a ground/context mesh as input #2 for isolated convex props so `@ao` isn't identically `0`; `measure(compute_curvature=true)` -> `@curvature`; height `@P.y` / `ray_project` distance; upward `@N.y`) with subtle `fbm` breakup (`octaves` in `1..=12`) into **80% base masks** (`@moss_mask`, `@wear_mask`, `@wet_mask`).
   - For spatial clearing or proximity-driven placement/scaling (e.g., clearing `scatter` foliage/rubble along a path curve or tapering scale near walls), use `attrib_falloff` (`attrib_proximity` / `proximity_mask`) with a mesh, polyline curve, point set, or `source_group` (`mode = "set" | "add" | "subtract" | "max" | "min" | "multiply"`).
   - Let those masks drive **both geometry AND shading**:
     - `bevel(width=..., width_attrib="wear_mask")` for heavier chamfer wear on exposed/high-curvature edges while keeping recessed edges crisp;
     - `extrude(distance=..., distance_attrib="relief_mask", inset_attrib=...)` for masonry relief, carved erosion, or stepped panels;
     - `sweep(radius=..., radius_attrib="root_r", twist_deg=..., twist_attrib="root_twist")` for organically tapering/twisting roots and vines;
     - `scatter(density_attrib="moss_mask")` -> `copy_to_points(scale_attrib="moss_mask", color_attrib="moss_tint", pack_instances=true)` to scatter field-sized, field-tinted GPU-instanced micro-props (`_COLOR_0`).
   - Split distinct Primitive `@material` slots with explicit `@roughness` / `@metallic` / `@emissive` and bake crevice moss, convex edge wear, and wet-base darkening into Point `@Cd`. (`@Cd` is preserved across `clip`, `boolean`, and `voronoi_fracture`, and never double-darkened when `@base_color` is omitted.)
2. **Lathe / Rotational Silhouettes (`revolve`)**:
   - Use `curve` (Catmull-Rom or polyline profile in XY with `x >= 0`) -> `revolve` (`lathe`) for classical columns, moldings, stone lanterns, domes, wheels, and vessels.
   - Pass `thickness = 0.02..0.05` on open profiles to produce strictly watertight hollow pottery/amphorae/bottles that shatter into real thin-walled shards when fed into `voronoi_fracture`.
3. **Architectural & Masonry Silhouette Craft**:
   - Always soften hard 90° edges with `bevel(width=0.01..0.04, segments=2)` so edges catch rim light.
   - Break sterile flat walls with staggered `duplicate` courses or low-frequency `attrib_expr` noise (`fbm(@P * 2.2, 3, ${seed})`) while keeping `Y = 0` grounding planes flat via `smoothstep(0.03, 0.20, @P.y)`.
4. **Sharp Concrete & Rock Fracture Craft**:
   - Pre-erode outer surfaces lightly with `fbm` + `worley` before fracturing, then use `clip` / `voronoi_fracture(roughness_style="ridge"|"stepped", roughness_detail=2)` for crisp angular cleavage facets instead of pillowy waves.
   - Drive localized damage with `scatter(density_attrib=...)` + `blast` on `@piece_centroid`/`@piece_extent` + subtle per-chunk `curl`/`rotate` displacement around `@piece_centroid` (remember to rotate Vertex `@N` identically and clamp `explode` so chunks don't float).
5. **Production Foliage-Card Canopies (Game-Engine Ready)**:
   - Grow curl-guided trunks with `space_colonization(trunk_height=..., curl_amplitude=..., attractor_weight_attrib="weight", basal_flare=...)` -> `sweep` -> ground `clip`.
   - Prefer **open bent crossed foliage cards** (`grid` bent via `attrib_expr`, `[0,1]` UV0, spherical dome `@N`, `@double_sided = true`, `@alpha_cutoff = 0.45` emitting glTF `alphaMode: "MASK"` & USD `opacityThreshold`), aligned along inherited `@branch_tangent` via `copy_to_points(pack_instances=true, align_to_normal=true)` instead of heavy 20k-tri solid spheres.
6. **Multi-Variant Delivery Without `.glb` Bloat**:
   - Export single assets with `--quantize --gpu-instancing` (`KHR_mesh_quantization` `SHORT`/`BYTE`/`USHORT` + binary `EXT_mesh_gpu_instancing`).
   - For multi-variant scenes, compile a declarative `pack.toml` via `polyi pack spec.toml -o out_dir/` so identical meshes and foliage prototypes across all variants are deduplicated by `ContentHash` into one shared GPU-instanced `.glb` + `manifest.json`.

## Standard MCP Workflow

1. **Discover operators incrementally**:
   - `list_operators(category="curves")` -> pick canonical `op` or alias (`delete`, `array`, `tag`, `select`, `displace_noise`, `bake_ao`, `instance_on_points`, `colliders`, `fracture`, `lathe`, `kit`).
   - `get_operator_schema(op="revolve")` -> check exact fields and defaults.
2. **Draft & evaluate with assertions + `craft_hints`**:
   - Express custom domain metadata generically using Primitive `@extra_<key>` attributes (mapped automatically to glTF `node.extras` and OpenUSD `custom polyinvoker:<key>`).
   - Call `eval_graph` with solid assertions (`bbox.min.y >= -0.001`, `has_nan == false`, `is_manifold == true`, `is_watertight == true`, `degenerate_faces == 0`, `floating_components == 0`).
3. **Iterate with LRU content-addressed caching (512 MiB / 1024 entries)**:
   - Use `patch_node(action="set_params", params={...})`, `"upsert"`, `"remove"`, or `"set_output"`.
   - When assertions fail, MCP sets `isError: true` while still returning the complete `GeoReport` JSON payload (consistent with CLI exit code `2`).
   - Call `close_session(graph_id="...")` when finished with temporary sessions.
4. **Visual check & engine-ready export (`web` / `godot` / `unity`)**:
   - Call `render_sheet(inline_base64=true, ...)` to visually verify.
   - Call `export_asset(output_path="...", target="web"|"godot"|"unity", overwrite=true)` so quantization, GPU instancing, and physics collider naming (`-convcolonly` for Godot 4, `UCX_` for Unity) match the destination runtime automatically.

## CLI Quick Reference

```bash
# Export with engine presets (`web`, `godot`, `unity`) and 4-view PNG preview
polyi eval examples/showcases/smart_mask_shrine.toml --target web --out out/shrine.glb --render out/shrine.png
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target godot --out out/pillar_godot.glb
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target unity --out out/pillar_unity.glb

# Compile a multi-variant scene pack into one content-addressed shared .glb + manifest.json
polyi pack scene.pack.toml --target web --out-dir out/pack/

# Inspect JSON telemetry (including craft_hints) or focused operator schemas
polyi inspect examples/showcases/revolved_ruins_kit.toml --sample 4
polyi schema list --category curves
polyi schema operators --op revolve

# Launch local interactive 3D web studio or sandboxed stdio MCP server
polyi serve --demo --open
polyinvoker mcp --root .
```
