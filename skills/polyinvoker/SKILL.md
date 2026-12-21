---
name: polyinvoker
description: Compile, inspect, and export verified procedural 3D assets, modular level kits, low-poly game props, multi-object scenes, parametric mechanisms, and sculptural white-models (.glb, .gltf, .usda, .obj) via PolyInvoker's pure-Rust MCP server and CLI.
---

# PolyInvoker Spatial Content Compiler Skill

Use this skill whenever creating, editing, validating, or exporting procedural 3D geometry with **PolyInvoker** (`polyinvoker` / `polyi`). PolyInvoker compiles declarative DAGs into verified, engine-ready `.glb`, `.gltf`, `.usda`, and `.obj` deliverables.

## Core Principles

1. **Right-handed Y-up meters**: `+Y` is up, `+Z` is front (`-Z` rear), `+X` is right, ground plane is `Y = 0.0`, units are meters.
2. **Progressive operator discovery (save tokens)**:
   - Call `list_operators` (filtered by `category`) first for concise summaries, aliases, input counts, ordered `input_roles`, and minimal examples.
   - Call `get_operator_schema(op="<name>")` only for operators whose exact fields you need to check (always verify `input_roles` port order on multi-input ops like `copy_to_points`, `boolean`, `sweep`, `deform`, `ray_project`, `voronoi_fracture`, `space_colonization`).
3. **Closed-loop quantitative + multi-view visual verification**:
   - Choose a scale-appropriate inspection profile (`inspection_profile = "auto" | "mechanical" | "miniature" | "architectural" | "standard"` or `[inspection]` block in TOML) so millimeter-scale details never trigger false `degenerate_faces` and sub-10 mm gaps are never missed! Enable `detect_intersections = true` when checking tight mechanical clearances.
   - Inspect `GeoReport`: `topology_health` (`is_manifold`, `is_watertight`, `degenerate_faces`, `floating_components`, `intersecting_pairs`), `bounds`, `counts`, `eval_time_ms` / `inspect_time_ms` / `export_time_ms` + `hot_nodes`, `assertions_passed`, AND `craft_hints` (`micro_floating_gap`, `coplanar_overlapping_faces` Z-fighting, `unbeveled_sharp_box`, `heavy_instance_prototype`, `collapsed_instance_prototype`). Pass `compact_report = true` and `inspection_level = "fast"` during rapid intermediate MCP edits, then switch back to `"full"` (or call `validate_asset` / `polyi validate --strict --auto-focus`) before final delivery.
   - Eliminate 3D blind spots with multi-angle contact sheets (`views = "orbit6" | "diagnostic" | "turntable" | "quad"` on MCP `eval_graph`/`patch_node`/`render_sheet` or `--views` on CLI): **`orbit6`** (`F/B/T/L/R/ISO` `3×2`) exposes rear `-Z`, left `-X`, and top-down `T` layout defects immediately; **`diagnostic`** (`ISO CLAY + REAR CLAY + ISO NORM + ISO MAT/UV`) verifies form, rear silhouette, and normal flatness in one image. Always check `--color-mode clay` first so colors never mask weak 3D geometry.
4. **Parameterized `$eval(...)` expressions**:
   - Declare clean top-level `[params]`, reference via `"$param"`, and compute derived dimensions, positions, counts, and safety clamps inline with `"$eval(...)"` (supports `int()`, `floor()`, `ceil()`, `round()`, `min()`, `max()`, `clamp()`, `sin()`, `cos()`, `vec3(...)`).
5. **Genre & constraint fidelity**:
   - Match the target archetype, poly budget, snap grid, and era strictly. Never add plinths, moss, cracks, or weathering to clean industrial, architectural-kit, furniture, functional, or stylized game assets. (For trees, vines, boulders, or fractured ruins, read `references/organic-and-ruins.md`.)

---

## Step 0: Route Every Request to Its Target Asset Archetype

Do **not** treat every 3D task as a high-poly freestanding hero monument! Before authoring nodes, classify the request into one of the **5 Spatial Asset Archetypes** and follow its specific engineering contract:

| Archetype | Typical Use Case | Poly / Eval Target | Primary Engineering Contract |
| :--- | :--- | :--- | :--- |
| **A. Low-Poly / Budget Prop** | RTS / mobile / isometric game props, stylized items, LODs | `150 – 2,000` tris (`< 15 ms`) | Strict triangle ceiling; bold macro silhouette & 1-step chamfers; **zero `subdivide`**; delete hidden caps |
| **B. Modular Snap-Grid Kit** | Corridor/wall/archway/pipe/stair/roof level tiles | `400 – 6,000` prims (`< 25 ms`) | **Sacred snap planes** (`±W/2`); zero protruding plinths/bevels across seams; mandatory 2-tile seam check |
| **C. Multi-Prop Scene / Diorama** | Workbenches, rooms, courtyards, street corners, table layouts | `3k – 35k` prims + GPU instances | **Ergonomic human scale**; `60/30/10` focal-to-clutter budget; `attrib_falloff` clearing; zero floating/overlap |
| **D. Parametric & Sim-Ready** | Adjustable mechanisms, robotics links, physics props, CAD families | `< 40 ms` across param sweeps | **`$eval(clamp/max)` sweep invariance** (`0.5×–2.5×`); `@node_name` links; `@marker` anchors; convex colliders |
| **E. Close-Up Hero Showcase** | Key sculptural/hard-surface centerpieces, museum white-models | `8k – 45k` prims (`< 100 ms`) | 3-scale Primary→Secondary→Tertiary silhouette, multi-step `extrude.steps` moldings, semi-sharp SubD & FWN |

---

## Archetype Playbooks

### Archetype A: Low-Poly / Stylized / Budget-Constrained Props
Maximize visual readability **per triangle** while staying strictly under the triangle ceiling (note: 1 quad primitive = **2 triangles**, 1 `N`-gon = `N - 2` triangles; run `triangulate` or check `2 * quads + tris` when verifying strict triangle limits!):
1. **Exaggerate macro proportions & tapers**: Use `deform(mode = "taper" | "bend")`, tapered `cylinder(radius_top = ...)`, `loft(..., interpolation = "linear", subdivisions = 1)`, and extruded `curve(mode = "ngon" | "rounded_rect" | "star" | "gear")` with low sample counts (`samples = 8..16`, `segments = 8..14`).
2. **Ban wasteful subdivision**: **Never** run Catmull-Clark `subdivide` or 3-segment micro-bevels on low-poly assets. Use `normals(mode = "face_weighted", crease_angle_deg = 42.0)` for crisp shading for `0` extra triangles, and reserve `bevel(segments = 1, angle_threshold_deg = 48.0)` strictly for the primary outer hull silhouette if budget permits.
3. **Cull unseen faces & weld**: Delete buried mating/bottom faces when flush-mounted via `blast`, avoid tiny 2mm rivets/bolts that sub-pixel alias at game camera distance, and assert `"primitives <= <budget>"`.

### Archetype B: Modular Snap-Grid Architecture & Level Kits
Modular tiles fail in production whenever adjacent pieces gap, overhang their grid cell, or Z-fight on shared end-caps:
1. **Sacred Snap Envelope & Pivot Convention**:
   - Define module grid constants in `[params]` (`module_w = 2.0`, `module_h = 3.2`, `wall_t = 0.36`).
   - Seat the module floor at `Y = 0.0` and span exact grid coordinates (`X ∈ [-module_w * 0.5, +module_w * 0.5]`). **Never** place base plinths, cornices, or bevels that protrude past `X = ±module_w * 0.5`! Keep cornices/baseboards protruding only along `±Z` (front/back facade depth), stopping flush at `X = ±module_w * 0.5`.
   - When beveling a modular block, either bevel *before* slicing flush at `X = ±module_w * 0.5` with `clip` / `mirror`, or select only non-seam edges (`group_by_bounds` inside `[-module_w * 0.5 + 0.02, +module_w * 0.5 - 0.02]`) so the `X = ±module_w * 0.5` mating cross-section stays 100% planar and identical across Straight, Corner, and T-junction modules.
2. **Avoid End-Cap Z-Fighting & Run a 2-Tile Seam Self-Test**:
   - Note that two closed modules abutting at `X = +1.0` and `X = +1.0` have **opposite outward normals** (`+X` vs `-X`), which do *not* Z-fight as long as modules do not overlap past `X = ±1.000`! Overlap by even `5 mm` causes visible facade Z-fighting, while falling short by `5 mm` creates a `floating_components` gap!
   - **Mandatory Verification Step**: Before finalizing, add or temporarily evaluate a 2-span test node (`duplicate(count = 2, translate = ["$module_w", 0.0, 0.0])`): confirm `bbox.size.x == 2 * module_w` (within `1 mm`), `coplanar_overlapping_faces == 0`, and inspect `orbit6` (`F` and `B` views) to verify cornices, dado rails, and arches flow seamlessly across the joint!

### Archetype C: Multi-Prop Scenes, Dioramas & Spatial Composition
Multi-object scenes look amateurish when props violate human scale, float `2 cm` off tables, interpenetrate, or waste 90% of polygons on tiny clutter:
1. **Anchor to Real-World Ergonomic Scale (Meters)**:
   - Seating surface: `0.45m` (`0.65m` high stool) · Table / desk top: `0.75m` · Standing workbench / counter: `0.90m`
   - Doorway clear opening: `0.95m × 2.10m` · Balustrade / handrail: `0.95–1.05m` · Stair step: `0.17m` rise × `0.28m` run
   - Tabletop props: lamp `0.38–0.52m` tall, mug/jar `0.10–0.14m`, hand tool `0.18–0.28m`.
2. **`60 / 30 / 10` Visual Hierarchy & GPU Instancing**:
   - Allocate `~60%` detail to the focal hero structure/furniture, `~30%` to secondary fixtures (shelving, lamps, stools), and `~10%` to repeated clutter (fasteners, jars, books, gears, stones) placed via `copy_to_points(pack_instances = true)` (or multi-variant `polyi pack`).
3. **Collision-Free Seating & Clearance Zones**:
   - Seat tabletop props at exact `Y = table_top_y` (verify `bbox.min.y` of each prop!).
   - For scattered items, carve clean functional workzones/walkways first using 2-input `attrib_falloff(inputs = ["scatter_surface", "keepout_zone"], name = "spawn_density", mode = "subtract", inner_radius = 0.25, radius = 0.40)` -> `scatter(density_attrib = "spawn_density", relax_iterations = 10)` -> `ray_project` if surface is curved.
   - Always inspect the **`T CLAY` (Top)** and **`F/R CLAY`** panels of `orbit6` to verify balanced spatial composition and zero prop-to-prop interpenetration!

### Archetype D: Parametric Asset Families & Sim-Ready Functional Mechanisms
Functional assets must remain valid across their entire `[params]` space and export clean kinematic/collision metadata:
1. **Parameter-Sweep Invariance (`0.5× – 2.5×` Stress-Test)**:
   - Guard all `$eval(...)` formulas against degenerate geometry when user parameters shrink or stretch:
     - Clamp thicknesses & clearances: `width = "$eval(max(0.015, platform_w * 0.04))"`
     - Derive integer counts safely: `count = "$eval(int(max(2, round(span / 0.45))))"`
     - Link kinematic sub-parts trigonometrically (e.g. scissor-lift pin centers & arm length `L` linked via `cos_a = sqrt(max(0.05, 1.0 - pow(h / L, 2)))` or direct endpoint curve/sweep) so mechanisms **never disconnect** as `lift_height` or `extension` changes!
   - **Test 2+ extreme parameter sets** via `patch_node(action = "set_params", params = {...})` during authoring to prove assertions hold across min/max bounds!
2. **Scene-Graph Part Naming, Attachment Markers & Convex Colliders**:
   - Tag distinct functional parts (`attrib_create(domain = "primitive", name = "node_name", value = "base_frame" | "scissor_arms" | "deck_platform")`) before `merge` so exported `.glb`/`.usda` preserves named sub-meshes.
   - Emit exact attachment/hinge/payload sockets via `points_to_markers(prefix = "anchor_", orient_mode = "normal")` (`@marker`).
   - Generate simulation-ready convex collision hulls via `convex_decomposition(max_hulls = 8..16, concavity_threshold = 0.04, tag_node_names = true)` and merge them with the visual mesh (automatically suffixed `-convcolonly` for `--target godot` and prefixed `UCX_` for `--target unity`).

### Archetype E: Close-Up Hero Showcases & Pure White-Model Sculptural Craft
When close-up sculptural or industrial showcase quality is requested (tag `@material = "white_model"` for intentional zero-`@Cd` clay assets):
1. **Primary → Secondary → Tertiary Form Hierarchy**:
   - **Primary**: Bold non-boxy massing (`loft` across heterogeneous profiles e.g. `rounded_rect → ngon → arc`, `revolve` lathe silhouettes, or `deform(bend / taper / entasis / twist)` + `mirror` bilateral symmetry).
   - **Secondary**: Architectural/industrial framing around every transition — 1-node parametric profiles (`curve(mode = "gear" | "star" | "ngon" | "rounded_rect")`) piped directly into multi-step `extrude(steps = [[0.0, 0.08], [0.02, 0.02], [0.03, 0.0], [0.0, -0.02]])` for stepped bezels, classical moldings, coffered vaults (`individual_faces = true, steps = ...`), and phase-meshed gear trains (`start_angle_deg = 180.0 / teeth`), plus `thicken(even_thickness = true)` double-sided cowlings/canopies.
   - **Tertiary**: Coplanar recessed armor/panel grooves via `bevel(width = 0.004, segments = 2, groove_depth = 0.004, group = "panel", only_group_border = true)`, OpenSubdiv semi-sharp fillets (`subdivide(iterations = 2, crease_angle_deg = 42.0, crease_weight = 1.6)`), superellipse arris catchlights (`bevel(profile = 0.80, segments = 2)`), and final `normals(mode = "face_weighted", crease_angle_deg = 42.0, weight_power = 2.0)`.
2. **Optional Multi-Material PBR & UV Unwrapping (Only When Colored/Textured Output Is Requested)**:
   - Assign semantic `@material`, `@roughness`, `@metallic`, `@emissive`, or 3-frequency `@Cd` driven by 2-input `attrib_occlusion` (`@ao`) + `measure` (`@curvature`).
   - Use `uv_project` for seamless tiling materials or `uv_unwrap(method = "smart_project" | "conformal", target_attrib = "uv" | "uv2")` for non-overlapping `[0, 1]` bake/lightmap atlases (verify via `--color-mode uv-checker`).

---

## High-Frequency Operator & Orientation Trap Quick-Reference

- **`grid` vertex counts**: `rows` and `cols` are **vertex counts `>= 2`** (`rows = 2, cols = 2` = 1 quad, unlike `box.divisions` segment counts).
- **`curve` planar profiles**: `arc`, `rounded_rect`, `ngon`, `star`, and `gear` generate points in the horizontal **`XZ` plane** centered at `center` (`rounded_rect`, `ngon`, `star`, and `gear` are always closed and extrude directly into watertight 3D solids via `extrude`!).
- **`revolve` (`lathe`)**: Author profiles in `XY` (`x >= 0`); partial `angle_deg` sweeps **`+X` around `+Y` into `-Z`**. Pass `thickness > 0` on open profiles for 1-node hollow vessels, or pipe open revolved canopies into `thicken(even_thickness = true)`.
- **2-input `sweep`**: Maps profile `+X` **inward on CCW** closed horizontal paths and **outward on CW** paths. Single-input circular sweep uses `radius`, `sides`, `caps`.
- **CSG hygiene, clean bevels & zero-boolean perforated plates**: Prefer multi-input hole-punched `extrude(inputs = ["outer_curve", "hole_1", ...])` (or Python SDK `g.perforated_plate(...)` / `g.stadium(...)`) for VESA plates, bolt flanges, and slotted brackets — 100% watertight with zero 3D CSG booleans! `bevel` works cleanly on extruded closed curves, gussets, concave brackets, and perforated plates; when 3D `boolean` is needed, `bevel` clean primitives *before* `boolean`, never blindly `fuse` post-boolean meshes, and keep `normals(mode = "face_weighted", crease_angle_deg = 42.0, weight_power = 2.0)` (avoid low `crease_angle_deg = 16.0` which facets curved fillets & cylinders).
- **Parametric linkages & axis cylinders**: Use Python SDK `g.link_between(p0, p1, radius=...)` and `g.beam_between(p0, p1, width=..., height=...)` (plus `expr_atan2`, `expr_acos`, `expr_degrees`, `g.cylinder(..., axis="x"|"y"|"z")`) for articulated single-boom or dual-parallel 4-bar linkages, struts, and hinge pins so arms track `$eval(...)` endpoints cleanly with zero manual Euler-angle trial-and-error!
- **Fast seating & winding repair**: Use `transform(align = "ground" | "center" | "center_xz" | "ground_center")` (Python SDK `.align_ground()` / `.center_origin()`) to seat or center imported/merged assets without manual bounding-box math, and `normals(fix_winding = true)` (Python SDK `.fix_winding()`) to unify inconsistent or inverted triangle winding outward on external meshes before export/validation.
- **Geometry-Driven Modeling (`v0.5.0` — prefer over hardcoded coordinates!)**:
  - Instead of computing hand-coded positions on tilted/irregular hulls or arbitrary contours, derive downstream parts directly from upstream geometry:
    - `segment_regions(mode = "planar" | "connected", max_plane_distance = 0.0005, frame_alignment = "world_up" | "longest_edge")` segments surfaces into planar facets or connected shells with `@region_id`, `@region_area`, `@region_max_plane_error`, `@region_rms_plane_error`, `@region_planarity`, `@region_u_len`, `@region_v_len`, `@region_normal`, `@region_centroid`, `@region_orient` (`world_up` default keeps wall/gable louvers strictly horizontal; pass `max_plane_distance` on high-facet curved hulls to prevent merging curved strips).
    - `extract_curves(mode = "boundary" | "group_border" | "material_seam" | "region_border" | "crease" | "section", outer_only = false)` extracts exact boundary contours and section cuts (tags `@loop_role` as `"outer"`/`"hole"`/`"open"`).
    - `offset_curve(mode = "offset" | "union" | "difference" | "intersect", distance = ...)` performs pure-Rust Clipper2 2D polygon inset/outset and 2D clipping (note: set `distance = 0.0` for pure `intersect`/`union`/`difference` clipping!).
    - `orient_frame` emits canonical right-handed local frames (`@tangent` = `+X`, `@N` = `+Y`, `@bitangent` = `+Z`, `@orient`) and classifies `curve_straight` vs `curve_corners` (`@run_id`, `@run_length`).
    - `surface_sample` / `ray_project` transfer attributes/groups and project attachments cleanly onto curved surfaces.
    - `for_each(piece_attrib = "region_id", group = "...", align_to_local_frame = true, frame_alignment = "world_up", on_error = "abort" | "skip", on_empty = "empty" | "error", subgraph = "..." | path = "...")` runs a reusable subgraph per planar facet in canonical local OBB space (`Y = 0`, outward `+Y`) with auto-injected `$piece_u_len` / `$piece_v_len`, Detail telemetry (`@for_each_piece_count`, `@for_each_skipped_count`), and restores each output to its exact world pose.
  - **Semantic propagation & debugging (`v0.5.0`)**: `boolean`, `clip`, `voronoi_fracture`, and `bevel` preserve upstream groups & attributes; `merge(source_attrib = "part")` tags provenance; `attrib_expr` supports `in_group("name")`, `detail("attr")`, `@rel_P`, and `@bbox_min`/`@bbox_max`/`@bbox_size`/`@bbox_center`.
  - **Fast defect localization**: When a complex DAG fails strict validation, call `find_first_regression(node=..., watch_groups=[...], strict=true)` or `compare_nodes(before=..., after=...)` instead of inspecting every node manually. Use `group_count("vent_bezel") > 0` and `group_contacts("part_a", "part_b") == true` in assertions; prefer surgical scoped intersection waivers (`@allow_intersect_with = "stringers,rails"` or `[inspection].allow_intersect_pairs = [["posts", "stringers"]]`) over blanket `@allow_intersect = 1` so unintended collisions against other parts are still caught.
  - **Deliverable HDA kits**: Add `[meta]`, bounded `[params.<name>]` (`default`/`min`/`max`/`step`/`choices`), and `[presets.*]` to reusable generators and verify them via `verify_kit(path=..., extremes=true, strict=true, detect_intersections=true)` (or `polyi kit verify`).
- **Exact field names**: `curve(mode = "gear")` uses `radius`, `inner_radius`, `sides` (not `outer_radius`/`teeth`); `duplicate.radial_axis` and `uv_project.axis` take `[f32; 3]` (e.g. `[0.0, 1.0, 0.0]`, not `"y"`); `fuse` uses `distance`; `resample` uses `segment_length`; `attrib_expr` constructs sub-vectors as `vec3(@Cd.x, @Cd.y, @Cd.z)` (no `.xyz` swizzle).

---

## Fast Low-Token Iteration Workflows (Python SDK & MCP)

### Preferred for Complex / Parametric Assets: Zero-Dependency Python Graph Builder SDK (`sdk/python/`)
When building multi-part mechanical, modular, or parametric assemblies (especially `> 12` nodes or repeated bolt/flange/linkage patterns), author a concise Python script using `polyinvoker` (`Graph`, `Subgraph`, `Inspection`, `McpClient`, `PolyInvoker`) instead of hand-writing verbose raw TOML.

**IMPORTANT PERFORMANCE RULE**: Whenever inspecting multiple intermediate nodes, iterating edits, or testing parameter sweeps, ALWAYS use a single persistent `with McpClient(root=".") as mcp:` (or `with polyi.session(root=".") as mcp:`) session (sub-millisecond in-memory DAG & `GeoReport` cache) rather than calling cold `PolyInvoker.eval`/`inspect` inside a Python loop!

```python
from polyinvoker import (
    Graph, Inspection, McpClient,
    default_solid_assertions, assert_grounded, assert_no_floating, assert_no_intersections,
)

g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
w = g.param("width", 0.08)
base = g.box([w, 0.02, 0.06], grounded=True, name="base").bevel(width=0.001, segments=1)
bore = g.cylinder(radius=0.008, height=0.04, center=[0.0, 0.01, 0.0], name="bore")
part = base - bore  # `+` merge, `|` union, `-` subtract, `&` intersect
g.set_output(
    part,
    assertions=[*default_solid_assertions(), assert_grounded(0.00025), assert_no_floating(), assert_no_intersections()],
)
g.save("part.toml")

with McpClient(root=".") as mcp:
    rep = mcp.eval_graph(g, compact_report=True, render_path="part.png", views="orbit6", overwrite=True)
    # Inspect any intermediate node at 0.4ms from the warm DAG cache:
    # mcp.inspect_node(node="base", compact_report=True)
    # Test multiple parameter presets cleanly over the warm DAG:
    # sweeps = mcp.verify_sweeps([{"width": 0.06}, {"width": 0.12}], inspection_profile="mechanical")
    val = mcp.validate_asset(inspection_profile="mechanical", detect_intersections=True, strict=True)
    exp = mcp.export_asset("part.glb", verify_roundtrip=True, overwrite=True)
```
- Arithmetic on `ParamRef` (`w * 0.5`, `expr_clamp(...)`, `expr_min(...)`, `expr_max(...)`, `expr_atan2(...)`, `expr_acos(...)`, `expr_degrees(...)`, `expr_vec3(...)`) compiles directly to safe `$eval(...)` expressions; attribute operators accept `attr_name=` (never colliding with node `name=`).
- Built-in CAD builders (`g.perforated_plate(...)`, `g.stadium(...)`, `g.cylinder(..., axis="x"|"y"|"z")`, `g.link_between(p0, p1, ...)`, `g.beam_between(p0, p1, ...)`, `.align_ground()`, `.fix_winding()`) all compile to pure native Graph IR nodes and support parametric `$eval(...)` expressions seamlessly.
- Assertions natively support `abs(...)`, `min(...)`, `max(...)`, `floor(...)`, `ceil(...)`, `round(...)`, `sqrt(...)`, and `+ - * /` arithmetic (e.g. `abs(bounds.min.y) <= 0.00025` or `assert_grounded(0.00025)`).
- Use `Subgraph("name", input_ports=["base"], params={...})` for reusable sub-assemblies, and `PolyInvoker()` only for simple one-shot CLI evaluation/rendering/validation.

### Direct MCP JSON-RPC Workflow
1. **Discover**: `list_operators(category="...")` → `get_operator_schema(op="...")`.
2. **Build, Checkpoint & Batch-Patch**:
   - Create session via `eval_graph(graph={...}, inspection_profile="auto", compact_report=true, render_path="stage1.png", views="orbit6", overwrite=true)`.
   - Save safe rollback points before risky edits via `patch_node(graph_id="...", action="checkpoint", checkpoint="pre_booleans")`, and restore instantly via `action="restore"`; or pass `rollback_on_failure=true` so failed assertions never corrupt the active session.
   - Apply multi-node edits atomically in **one round-trip** via `patch_node(graph_id="...", action="batch", patches=[{"action":"upsert",...}, {"action":"rename","from":"old","to":"new"}, {"action":"set_params","params":{...}}], inspection_level="fast", compact_report=true, render_path="stage2.png", views="orbit6", save_path="asset.toml", overwrite=true)`.
3. **Validate & Verify-Export**:
   - Run `validate_asset(graph_id="...", inspection_profile="auto", detect_intersections=true, strict=true, auto_focus_path="anomaly.png", overwrite=true)` (or standalone `polyi validate asset.glb --profile mechanical --detect-intersections --strict --auto-focus anomaly.png`) to inspect tiered `errors`/`warnings`/`hints` and zoomed anomaly bounds.
   - Visually inspect `orbit6` (and `diagnostic` when checking normals/UVs), confirm `assertions_passed == true` and `craft_hints == []` (and test parameter extremes or 2-tile snap seams when applicable!).
   - Export with automatic re-import topology verification via `export_asset(graph_id="...", output_path="asset.glb", target="web"|"godot"|"unity", verify_roundtrip=true, overwrite=true)` and `close_session`.
