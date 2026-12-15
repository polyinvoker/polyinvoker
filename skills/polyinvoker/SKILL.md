---
name: polyinvoker
description: Build, customize, inspect, and export verified, engine-ready procedural 3D assets (.glb, .gltf, .usda, .obj) via PolyInvoker's pure-Rust MCP server and CLI without desktop DCC overhead.
---

# PolyInvoker 3D Asset Compiler Skill

Use this skill whenever the user wants to create, modify, dimension-check, fracture, or export procedural 3D models (architectural props, furniture, boulders, stylized foliage, ruins, revolved vessels/columns, convex physics colliders, or deduplicated multi-variant scene packs) using **PolyInvoker** (`polyinvoker` / `polyi`).

## Core Principles

1. **Right-handed Y-up meters**: Positive `+Y` is up, ground rests at `Y = 0.0`, dimensions are in meters.
2. **Reuse parameterized starter kits & reference showcases first**: Before authoring a complex graph from scratch, check `examples/kits/` (`staircase.toml`, `stone_archway.toml`, `wooden_crate.toml`, `stylized_boulder.toml`, `stylized_tree.toml`) and `examples/showcases/` (`clay_gothic_sanctuary_vault.toml`, `clay_aerospace_recon_pod.toml`, `clay_horological_orrery_chronometer.toml`, `revolved_ruins_kit.toml`, `smart_mask_shrine.toml`, `weathered_shrine_lantern.toml`, `overgrown_astrolabe.toml`), overriding their top-level `[params]` via `eval_graph(params=...)` or `patch_node(action="set_params", params=...)`.
3. **Progressive schema discovery (save tokens)**:
   - Call `list_operators` (optionally filtered by `category`) first for concise operator summaries, aliases, input counts, ordered `input_roles`, and minimal examples.
   - Only call `get_operator_schema(op="<name>")` for the specific operator you are configuring (always check `input_roles` on multi-input ops like `copy_to_points`, `space_colonization`, `voronoi_fracture`, `boolean`, and `ray_project`).
4. **Never guess geometry or field quality — inspect `GeoReport` + `hot_nodes` + `attribute_stats` + `craft_hints`**:
   - Always check `topology_health`, `bounds`, `assertions_passed`, `total_eval_time_ms` + `hot_nodes` (pipeline hotspot profiling), `attribute_stats` (`min`, `max`, `mean`, `std_dev`, `zero_ratio` for numeric fields & `@Cd` luminance), AND non-blocking `craft_hints` (`micro_floating_gap`, `coplanar_overlapping_faces` Z-fighting detector, `unbeveled_sharp_box`, `flat_uniform_appearance`, `heavy_instance_prototype`, `collapsed_instance_prototype`, `degenerate_field`). Pass `compact_report = true` on rapid MCP iteration steps to cut report JSON tokens by ~65%.
   - Calibrate noise frequency, amplitude, and smart-mask thresholds quantitatively via `attribute_stats` and assertions like `attrib.point.moss_mask.std_dev > 0.05` or `attrib.primitive.moss_mask.mean >= 0.15` (4-part `attrib.<domain>.<name>.<stat>` selects an exact domain; 3-part shorthand `attrib.<name>.<stat>` auto-prefers the first non-zero domain).
   - Eliminate 3D blind spots using multi-angle view presets (`--views quad|turntable|orbit6|diagnostic` on CLI `eval`/`render`, or `views` on MCP `eval_graph`/`patch_node`/`render_sheet`): **`orbit6`** renders all 6 faces + ISO (`F/B/T/L/R/ISO` `3×2` sheet, catching rear `-Z` & left `-X` asymmetries immediately), **`turntable`** renders 4 `360°` diagonal corners (`NE/NW/SW/SE`), and **`diagnostic`** renders `ISO CLAY + REAR CLAY + ISO NORM + ISO MAT/UV` in a single `2×2` sheet! Always inspect `--color-mode clay` first to judge pure 3D form honestly without vertex-color camouflage.
5. **Derived Parameter Expressions (`$eval(...)`)**:
   - Declare clean user-facing `[params]`, reference them directly as `"$param"` or `"${param}"`, and compute derived dimensions, center offsets, curve profile coordinates, or integer counts inline using `"$eval(...)"` (supports `int()`, `floor()`, `ceil()`, `round()`, e.g. `center = [0.0, "$eval(height * 0.5)", 0.0]`, `count = "$eval(int(steps) + 2)"`, `size = "$eval(vec3(w, run / steps + 0.012, d))"`). Avoid boilerplate `box(1,1,1) + attrib_expr` scaling hacks.
6. **Respect `--root` workspace confinement**: All file reads (`path`, `subgraph.path`, `import_glb.path`) and writes (`export_path`, `render_path`, `output_path`) are confined inside the MCP `--root` directory. Pass `overwrite: true` explicitly when replacing existing files.

## Visual Craft Playbook (6-Stage Pure-Geometry Pipeline)

> **Genre Fidelity Rule**: Match the requested style, era, and material language strictly. Never add stone plinths, moss, rubble, cracks, chips, or weathering to clean sci-fi, industrial, modern product, furniture, or stylized assets unless explicitly requested.

Pure-geometry models look "boxy" or "low-poly" when they stop at single-pass primitives, raw boolean cutouts, and coarse vertex colors. Under zero-texture `@Cd` rendering, **silhouette breaks, crisp panel seams, physical micro-chamfers, and vertex-density-backed shading** carry the visual weight normally hidden by image textures. Apply this 6-stage pipeline so exported `.glb`/`.usda` assets hold up in Three.js, Godot, Unity, Unreal, and Blender across any genre without external texture maps:

### 1. Primary → Secondary → Tertiary Silhouette Hierarchy
Never ship a bare primitive (`box`, `cylinder`) or raw boolean cutout as a finished hero asset:
- **Primary (Massing)**: Overall chassis, appliance/product housing, furniture carcass, vessel body, or architectural volume.
- **Secondary (Trim, Framing & Rotational Profiles)**: Add physical framing around every opening, bay, and seam — recessed vents, screen bezels, port collars, mounting flanges, window/door frames, stepped moldings (`curve` + `sweep`), and lathe-turned silhouettes (`curve` in XY with `x >= 0` → `revolve` / `lathe` for rotary dials, camera lenses, rims, wheels, vessels, domes, and columns; pass `thickness = 0.02..0.05` on open profiles for watertight hollow shells).
- **Tertiary (Functional & Micro-Detail)**: Layer reusable `subgraph` or instanced micro-assets (`copy_to_points` with `pack_instances = true` and `color_attrib` → `_COLOR_0`) along seams and mounting rails — bolts, rivets, cables/hoses (`curve` + `sweep`), knobs, handles, cooling fins, louvers, OR optional ruin micro-details (bent rebar, vines via `space_colonization`, rubble/moss tufts) only when authoring weathered/ruined subjects.

### 2. Pure White-Model (Clay) Sculptural & Hard-Surface Craft
Before touching `@Cd` or multi-material palettes, make sure the **pure monochrome clay geometry** reads with museum-grade form hierarchy under `--color-mode clay` (tag `@material = "white_model"` or `"plaster"` for intentional zero-`@Cd` clay assets so `GeoReport` emits `0` `craft_hints`):
1. **Primary Gesture & Symmetry (`deform` + `mirror`)**:
   - Break stiff axis-aligned boxes using `deform` (`mode = "bend"` for upturned flying eaves, arches, curved armor plates; `mode = "twist"` for Solomonic spiral columns/blades; `mode = "taper"` with `taper_profile = "entasis"` and `entasis = 0.04..0.08` for classical column swell; or 2-input `deform` `[detail_mesh, backbone_curve]` to wrap high-detail ribs/mullions/tracks smoothly along 3D splines).
   - Model one rich quadrant/half and close symmetrically via `mirror(axis = "x", clip_plane = true, weld_seam = true)` — outputs a 100% watertight 2-manifold ready for downstream `bevel` and `subdivide`.
2. **Closed Parametric Profiles, Multi-Step Moldings, Heterogeneous Lofts & Thin Shells (`curve`, `extrude.steps`, `loft`, `thicken`)**:
   - Generate exact closed `XZ` architectural/mechanical cross-sections in 1 node via `curve(mode = "rounded_rect" | "ngon" | "star" | "gear")` (e.g. `mode = "gear", sides = 18, radius = 0.34, inner_radius = 0.27, tooth_taper = 0.26` or `mode = "rounded_rect", width = 0.42, depth = 0.16, corner_radius = 0.04`) and pipe **directly into `extrude`** — `extrude` automatically ear-clips even concave `gear`/`star` curves into 100% watertight 2-manifold 3D solids!
   - Replace chains of 4–5 extrude nodes with 1 multi-step `extrude(steps = [[0.0, 0.09], [0.04, 0.03], [0.05, 0.0], [0.0, -0.02]])` (or `individual_faces = true, steps = ...` for 1-node coffered vaults, stepped bezels, and recessed hatches).
   - Use `loft` (`skin` / `bridge`) to transition smoothly across `2+` heterogeneous profile curves (e.g. `rounded_rect` → `ngon` octagon → `arc` circle) or set `bridge_group` to weld arched flying buttresses/handles across separated polygon faces.
   - Convert open curved roof canopies, vault webs, petals, or armor cowlings into watertight double-sided solids via `thicken(thickness = 0.02..0.06, even_thickness = true)`, then bevel `group = "shell_rim"` for crisp tactile edges.
3. **Semi-Sharp SubD, Profiled Moldings & Recessed Panel Grooves (`subdivide`, `bevel`, `normals`)**:
   - For rounded hard-surface housings without boolean artifacts, run `subdivide(mode = "catmull_clark", iterations = 2, crease_angle_deg = 45.0, crease_weight = 1.5)` (OpenSubdiv semi-sharp crease decay).
   - Carve classical **concave cove moldings** with `bevel(segments = 3..4, profile = 0.0..0.15)` or tight superellipse catchlights with `profile = 0.80..0.95`.
   - Carve **coplanar `2–6 mm` armor panel lines / masonry joints** in one watertight step via `bevel(width = 0.004, segments = 2, groove_depth = 0.004, group = "panel_region", only_group_border = true)` (or `only_material_seams = true`).
   - Finish medium-poly hard surfaces with `normals(mode = "face_weighted", crease_angle_deg = 42.0, weight_power = 2.0)` so broad planar panels stay dead-flat next to narrow bevel catchlights.

### 2b. Surface Paneling, Seams & Recesses (Eliminate Flat Giant Quads)
Never leave a large hull plate, casing face, tabletop, or wall slab as a single flat quad:
1. Subdivide target surfaces to believable panel, slat, or block scale (e.g., armor plates, console/appliance housing panels, slatted vents/grilles, wooden planks/slats, or ashlar masonry/flagstones).
2. Isolate target faces (`group_by_expr`) and write a deterministic per-primitive variation attribute (`@relief_mask` via `attrib_expr` — uniform/stepped for precision hardware and slats, or `fbm` + row stagger for organic/masonry relief).
3. Run `extrude(individual_faces = true, inset = ..., inset_attrib = ..., distance = ..., distance_attrib = ...)` to carve crisp panel gaps, recessed louvers, expansion grooves, or mortar joints.
4. Follow with selective `bevel(width = 0.004..0.04, width_attrib = ..., segments = 2, angle_threshold_deg = 35..42)` so edges catch clean specular rim light.

### 3. CSG Topology Hygiene & Optional Surface Damage
Keep precision cutouts, housings, and carved solids strictly watertight (`is_manifold == true`, `degenerate_faces == 0`):
- **Bevel primitives BEFORE `boolean(union)`**: Beveling post-CSG triangles risks non-manifold edges. Always chamfer/bevel clean input solids (housings, recessed bays, ports, frames, or structural blocks) first, then union.
- **Prefer 2–3 stage hierarchical `boolean(union)`** over flat 10-way unions to prevent sliver faces. Always union overlapping solids *before* running `boolean(subtract)`, `clip`, or `voronoi_fracture`.
- **Never blindly run `fuse` after clean Manifold `clip` or `space_colonization`**: Welding adjacent micro-bevels, louvers, or branch tips can *introduce* non-manifold edges.
- **Optional — Weathered / Organic / Ruin Assets Only**:
  - **`blast` Voronoi pieces *before* ground `clip(Y = 0)`**: Newly capped `clip_cut` faces do not inherit `@piece_centroid`, so blasting pieces after ground-clipping leaves open shells. Chained `clip` also overwrites `clip_cut` and drops `fracture_interior`.
  - **Crisp fracture roughness**: Pre-erode outer surfaces lightly with masked `attrib_noise`/`fbm` + `worley` (keeping `Y = 0` grounding planes flat via `smoothstep(0.03, 0.20, @P.y)`). For small-scale stone/masonry chips, `clip(roughness_style = "ridge")` needs **`amplitude >= 0.04, frequency >= 12, detail = 3`** (use `"stepped"` for brick/strata), and subdivide broad ruin fracture caps so they do not facet coarsely against dense surfaces.
  - **Controlled chunk scatter**: When displacing Voronoi pieces around `@piece_centroid`, rotate Vertex `@N` identically and clamp separation so chunks stay grounded instead of floating.

### 4. Subdivide-Before-Color 3-Frequency `@Cd` & Multi-Material PBR
Vertex color (`COLOR_0`) crispness is bounded by vertex density, and multi-part heroes need cross-part shading and balanced instancing:
- **Localize `subdivide` to broad surfaces**: Bring broad hero surfaces to appropriate vertex spacing (`0.04m–0.45m` depending on asset scale) *before* baking `attrib_occlusion`, `measure(compute_curvature = true)`, and `@Cd` — do **not** globally subdivide dense 2-segment bevel strips.
- **Tag `@mat_id` (or `@material`) BEFORE unified ground-context `attrib_occlusion`**: Merge the hero's parts with a local ground `grid` as input #2 (`inputs = ["hero_merged", "ground_ctx"]`) so all sub-assemblies cast authentic cross-part and base-contact AO (`0.0` = open, `1.0` = occluded).
- **Bake 3 spatial frequencies into linear `@Cd` + explicit PBR slots** (`vec4(r, g, b, 1.0)`, typically `0.02..0.88` for ACES tone-mapping headroom; `@Cd` is preserved across `clip`/`boolean`/`voronoi_fracture`, and never double-darkened when `@base_color` is omitted; pair distinct Primitive `@material` slots with `@roughness`, `@metallic`, and `@emissive`):
  - **Clean Industrial / Sci-Fi / Product**: Painted enamel or anodized alloy (`m=0.0..0.85, r=0.22..0.42`), brushed metal (`m=0.92, r=0.24`), matte rubber/polymer (`m=0.0, r=0.78`), crisp `@emissive` optics/LEDs/displays; drive `@Cd` with subtle contact `@ao` + clean micro-edge specular catchlights (`@curvature`) and subtle panel-to-panel tonal separation — **zero dirt, cracks, or moss**.
  - **Warm Craft / Furniture / Stylized Props**: Warm wood grain/tone variation (`fbm` stretched along the grain axis), satin ceramic or lacquer (`m=0.0, r=0.28..0.45`), turned brass or chrome hardware (`m=0.90, r=0.22..0.30`), and clean contact shadows (`@ao` + soft `@curvature` edge lift).
  - **Weathered / Outdoor / Ruin (Optional)**: Macro `@ao`/`@sky_occlusion` + damp waterline/grime streaks, meso thresholded `fbm` moss/lichen/verdigris patina patches, and micro convex `@curvature` arris wear + crevice darkening.
- **Split `scatter` pools via `blast` on merged heroes**: Large housings or plinths dominate surface area and starve thin trims, cables, rings, or vines of scattered instances. `blast` by `@mat_id`/group into separate scatter targets, use `attrib_falloff` (`attrib_proximity` / `proximity_mask`) for spatial clearing or proximity-driven masks, and drive `copy_to_points(scale_attrib=..., color_attrib=..., pack_instances=true)`.
- **Production foliage canopies (when authoring trees/plants)**: Grow curl-guided trunks with `space_colonization(trunk_height=..., curl_amplitude=..., attractor_weight_attrib="weight", basal_flare=...)` → `sweep` → ground `clip`. Prefer open bent crossed foliage cards (`grid` bent via `attrib_expr`, `[0,1]` UV0, spherical dome `@N`, `@double_sided = true`, `@alpha_cutoff = 0.45` emitting glTF `alphaMode: "MASK"` & USD `opacityThreshold`), aligned along `@branch_tangent` via `copy_to_points(pack_instances = true, align_to_normal = true)`.

### 5. Orientation, Parameter & Expression Trap Quick-Reference
Avoid the highest-frequency authoring traps:
- **`grid` vertex counts**: `rows` and `cols` are **vertex counts `>= 2`** (e.g. `rows = 2, cols = 2` is 1 quad — unlike `box.divisions` segment counts). Never pair `rows = 2, cols = 2` with `sin(u * PI)` profile pinching or the prototype collapses to a zero-area sliver (`collapsed_instance_prototype`).
- **`curve(mode = "arc")`**: Defaults to the horizontal **`XZ` plane**.
- **`revolve` (`lathe`)**: Partial `angle_deg` sweeps **`+X` around `+Y` into `-Z`** (author profiles in XY with `x >= 0`).
- **2-input `sweep`**: Maps profile **`+X` inward on CCW** closed paths and **outward on CW** paths (chamfer + `resample` sharp closed corners for clean mitering). Single-input tubes take `radius`, `sides`, `caps` (there is no `circle` op or `cap_ends` field).
- **Flat-bottomed ground prototypes**: Clamp `@P.y = max(@P.y, 0.0)` and keep low `tilt_jitter_deg` on ground-seated micro-props (feet, pads, fasteners, pebbles, or tufts) placed near `Y = 0` so rotated instances never dip below `bbox.min.y < 0` or float.
- **`$eval(...)` integer helpers**: Use `int()`, `floor()`, `ceil()`, and `round()` directly inside `"$eval(...)"` expressions.
- **Exact parameter names & expression syntax**:
  - `fuse`: `distance` (not `tolerance`); `resample`: `segment_length` (not `length`);
  - `uv_project` (`box`/`triplanar`/`planar`/`cylindrical`/`spherical`): `axis = [0.0, 1.0, 0.0]` `Vec3` (not `"y"`);
  - `group_combine`: `group` + `mode` (not `result` / `op_mode`);
  - `attrib_expr`: construct sub-vectors explicitly as `vec3(@Cd.x, @Cd.y, @Cd.z)` (`.xyz` / `.rgb` swizzles are unsupported).

### 6. UV Unwrapping & Lightmap Recipe (`uv_project` vs `uv_unwrap`)
Choose the right UV operator for the downstream shading pipeline:
- **Seamless tiling textures (`uv_project`)**: Use `uv_project(mode = "box" | "triplanar" | "planar" | "cylindrical" | "spherical", scale = ...)` when applying world-scale tiling PBR materials (brick, wood grain, rock, columns/vessels with `cylindrical`, domes with `spherical`). Tiling UVs intentionally extend beyond `[0,1]`.
- **Non-overlapping `[0,1]` texture baking & lightmaps (`uv_unwrap` / `auto_uv` / `lightmap_uv`)**:
  - **Albedo/Normal baking (`TEXCOORD_0`)**: Run `uv_unwrap(method = "smart_project" | "conformal", angle_limit_deg = 45.0, margin = 0.008, target_attrib = "uv")` (`smart_project` for crisp hard-surface panels/architecture; `conformal` for curved organic/revolved surfaces).
  - **Unity / Godot / Three.js Lightmaps (`TEXCOORD_1` / `primvars:st1`)**: Keep your tiling `@uv` untouched and chain `uv_unwrap(target_attrib = "uv2", split_by_material = false, margin = 0.012)` — exports automatically to glTF `TEXCOORD_1` and OpenUSD `primvars:st1` with seam splits preserved.
- **Verify UVs quantitatively & visually**:
  - Assert `"uv.has_uv == true"`, `"uv.out_of_bounds_ratio == 0"`, `"uv.flipped_faces == 0"`, `"uv.coverage > 0.35"` (and `"uv.has_uv2 == true"` for lightmaps).
  - Visually verify texel density, distortion, and seams with `polyi render asset.toml --size 1024 --color-mode uv-checker --out /tmp/uv.png` (or toggle **UV Checker** in `polyi serve`).

### 7. Dual-Budget Discipline & Visual Inspection Loop
Match geometric density to the delivery mode and inspect intermediate nodes before exporting:
- **Offline Static Showcase**: Generous detail budgets (`25k–120k` prims) are encouraged whenever every polygon contributes to silhouette, chamfer catchlights, or zero-texture `@Cd` fidelity. Export with `--target web` (`KHR_mesh_quantization` + binary `EXT_mesh_gpu_instancing`) or deduplicate multi-variant scenes with `polyi pack spec.toml -o out_dir/`.
- **Interactive Live WASM Customizer**: Keep default segment counts and `attrib_occlusion.samples` (`12–18`) balanced so single-asset browser eval stays **`< 80 ms`**, or expose detail density as a `[params]` slider.
- **Inspection loop (`--node` + `--size` / `--render-size`)**:
  - Debug intermediate stages directly with `--node <name>` and high-res 4-views (`--size` and `--render-size` work interchangeably on both `polyi eval` and `polyi render`):
    ```bash
    polyi eval asset.toml --node primary_body --render /tmp/stage.png --render-size 1024
    polyi render asset.toml --node final_out --size 1024 --color-mode material --out /tmp/final.png
    polyi render asset.toml --node final_out --size 1024 --color-mode normal --out /tmp/normal.png
    ```
  - Always verify `assertions_passed == true`, `is_manifold == true`, `is_watertight == true`, `degenerate_faces == 0`, and `craft_hints == []` — never rely on external textures to mask flat geometry.

## Standard MCP Workflow

1. **Discover operators incrementally**:
   - `list_operators(category="curves")` -> pick canonical `op` or alias (`delete`, `array`, `tag`, `select`, `displace_noise`, `bake_ao`, `proximity_mask`, `instance_on_points`, `colliders`, `fracture`, `lathe`, `auto_uv`, `lightmap_uv`, `kit`).
   - `get_operator_schema(op="uv_unwrap")` -> check exact fields and defaults.
2. **Draft & evaluate with assertions + `craft_hints`**:
   - Express custom domain metadata generically using Primitive `@extra_<key>` attributes (mapped automatically to glTF `node.extras` and OpenUSD `custom polyinvoker:<key>`).
   - Call `eval_graph` with solid assertions (`bbox.min.y >= -0.001`, `has_nan == false`, `is_manifold == true`, `is_watertight == true`, `degenerate_faces == 0`, `floating_components == 0`).
3. **Iterate with LRU content-addressed caching, batch patching & direct TOML/JSON persistence**:
   - Prefer `patch_node(action="batch", patches=[...], compact_report=true, views="orbit6")` to apply multi-node upserts, renames (`action="rename", node_name="old", new_node_name="new"` — automatically rewires downstream `inputs` and `output.target`), deletions, and `[params]` tweaks atomically in **one round-trip and one DAG evaluation**.
   - Pass `save_path="assets/hero.toml", overwrite=true` on `eval_graph` or `patch_node` to persist the active in-memory session Graph IR directly to disk (preserving `$param` templates).
   - When assertions fail, MCP sets `isError: true` while still returning the complete `GeoReport` JSON payload (consistent with CLI exit code `2`).
   - Call `close_session(graph_id="...")` when finished with temporary sessions.
4. **Visual check & engine-ready export (`web` / `godot` / `unity`)**:
   - Call `render_sheet(inline_base64=true, ...)` to visually verify.
   - Call `export_asset(output_path="...", target="web"|"godot"|"unity", overwrite=true)` so quantization, GPU instancing, and physics collider naming (`-convcolonly` for Godot 4, `UCX_` for Unity) match the destination runtime automatically.

## CLI Quick Reference

```bash
# Export with engine presets (`web`, `godot`, `unity`) and 4-view PNG preview (`--render-size` / `--size` aliases)
polyi eval examples/showcases/smart_mask_shrine.toml --target web --out out/shrine.glb --render out/shrine.png --render-size 1024
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target godot --out out/pillar_godot.glb
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target unity --out out/pillar_unity.glb

# Render intermediate nodes or diagnostic color modes (`material`, `cd-rgb`, `cd-a`, `normal`, `uv-checker`)
polyi render examples/showcases/smart_mask_shrine.toml --node final_shrine --size 1024 --color-mode normal --out out/shrine_normal.png
polyi render examples/showcases/smart_mask_shrine.toml --node final_shrine --size 1024 --color-mode uv-checker --out out/shrine_uv.png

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
