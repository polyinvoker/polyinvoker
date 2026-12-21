# PolyInvoker Graph IR Specification

PolyInvoker graphs are declarative `.toml` or `.json` documents evaluated deterministically by `polyinvoker-dag`. Inspect the machine-readable schema at any time with:

```bash
polyi schema graph
```

## Top-Level Structure

A Graph IR file contains up to seven optional top-level sections (`[meta]`, `[params]`, `[presets.*]`, `[subgraphs.*]`, `[nodes.*]`, `[output]`, and `[inspection]`):

```toml
[params]
width = 1.6
material = "oak"

[subgraphs.weathered_box]
input_ports = ["geo"]
params = { bevel = 0.04, material = "stone" }
output = { target = "out" }

[subgraphs.weathered_box.nodes.b]
op = "bevel"
inputs = ["$geo"]
width = "$bevel"

[subgraphs.weathered_box.nodes.out]
op = "tag"
inputs = ["b"]
domain = "primitive"
name = "material"
value = "$material"

[nodes.base]
op = "box"
size = ["$width", 1.0, 1.0]

[nodes.styled]
op = "subgraph"
subgraph = "weathered_box"
inputs = ["base"]
args = { bevel = 0.06, material = "$material" }

[output]
target = "styled"
assertions = [
  "has_nan == false",
  "is_manifold == true",
  "is_watertight == true",
  "degenerate_faces == 0",
]
```

### 1. `[meta]`, `[params]`, Rich `[params.<name>]` Specs & `[presets.*]`

- Optional `[meta]` records kit metadata (`name`, `version`, `description`, `tags`, `author`) exposed by `polyi kit info` and `polyi serve`.
- `[params]` declares flat key-value defaults (numbers, booleans, strings, arrays) **or** rich HDA parameter tables `[params.<name>]` with `{ default, min, max, step, choices, description }`:
  ```toml
  [params.width]
  default = 0.60
  min = 0.30
  max = 1.40
  step = 0.05
  description = "Panel outer width (m)"
  ```
- Optional `[presets.<name>]` tables declare named parameter presets applied via `--preset <NAME>`, `POST /api/eval { "preset": "<name>" }`, or swept automatically by `polyi kit verify`.
- Overridden cleanly via CLI (`-p key=val` / `--param key=val`, `--preset <name>`, optional `--allow-out-of-range`), HTTP `POST /api/eval`, or MCP `eval_graph(params=...)` / `patch_node(action="set_params")`.
- Unknown override keys and out-of-range parameter values fail fast with diagnostics rather than being silently ignored.
- `"$param"` substitutes an entire typed TOML/JSON value (e.g., float, int, bool, array); `"$eval(...)"` evaluates safe scalar/trig/vector expressions; `"${param}"` performs string interpolation inside expression fields (`expr = "@P.y * ${height}"`).

### 2. `[nodes.<name>]`

Each node specifies:

- `op`: Any canonical operator name or plain-language alias defined in [operator-reference.md](operator-reference.md).
- `inputs`: Optional ordered array of upstream node names (defaults to `[]`).
- Remaining fields belong strictly to that operator (`#[serde(deny_unknown_fields)]`).

### 3. `[subgraphs.<name>]` & External Subgraphs

Subgraphs enable modular parameterized kits and utility channels without touching Rust:

- Each subgraph defines optional `input_ports = ["geo", ...]` (referenced inside internal node `inputs` as `"$geo"`, positional `"$0"`, or default `"$in"` for port `0`), optional `[params]` / `params = { ... }` defaults overridden by caller `args = { ... }`, internal `nodes`, and `output = { target = "<node>" }` (or `[output]` with `target = "<node>"`).
- Inline subgraphs live under `[subgraphs.<name>]` and are invoked with `op = "subgraph"`, `subgraph = "<name>"`, `inputs = [...]`, `args = { ... }`.
- External `.toml`/`.json` subgraphs are invoked with `op = "subgraph"`, `path = "relative/module.toml"`, `inputs = [...]`, `args = { ... }`.
- Inside `polyinvoker mcp --root <DIR>`, all external `subgraph.path`, `for_each.path`, `import_glb.path`, and `import_obj.path` references are canonicalized and confined inside `<DIR>`.
- Expansion is capped at `20,000` expanded nodes cleanly to prevent recursive expansion DoS.

### 4. `[output]` & Verification Assertions

- `target`: Default node name evaluated by `eval`, `inspect`, `render`, and `serve`.
- `assertions`: List of boolean expressions verified against `GeoReport` telemetry (`has_nan`, `is_manifold`, `is_watertight`, `degenerate_faces`, `non_manifold_edges`, `floating_components`, `intersecting_pairs`, `assembly_checks_skipped`, `waived_intersections_truncated`, `point_count`, `prim_count`, `marker_count`, `bbox.min.{x,y,z}`, `bbox.max.{x,y,z}`, `attrib.<name>.<stat>`, `detail.<name>`, `group_count("name")`, `group_distance("a", "b")`, `group_contacts("a", "b")`, and UV quality metrics `uv.has_uv`, `uv.has_uv2`, `uv.island_count`, `uv.coverage`, `uv.out_of_bounds_ratio`, `uv.flipped_faces`, `uv.texel_density_cv`).
  - Note: `is_manifold` requires a non-empty polygon surface (`polygon_count > 0`) free of degenerate faces, non-manifold edges, pinch vertices, and NaNs; point clouds and polylines report `is_manifold = false`.
  - UV assertions evaluate against `GeoReport.uv_stats` (alias `uv_stats.*`): e.g. `"uv.has_uv == true"`, `"uv.has_uv2 == true"`, `"uv.out_of_bounds_ratio == 0"`, `"uv.flipped_faces == 0"`, `"uv.coverage > 0.35"`, `"uv.island_count >= 1"`.
  - Failing assertions exit with status `2` on CLI (unless `--allow-failed-assertions` is set) and return `"isError": true` alongside the full `GeoReport` JSON payload in MCP `eval_graph` / `patch_node` / `inspect_node` (unless `allow_failed_assertions: true` is set).

### 5. `[inspection]` Scale-Aware Quality Policy

Optional `[inspection]` block configures scale-aware tolerances and inspection depth for `eval`, `inspect`, `validate`, and MCP sessions (overridable via CLI `--profile` / `--level` / `--contact-tolerance` / `--ground-tolerance` / `--min-triangle-area` / `--detect-intersections` or MCP arguments):

```toml
[inspection]
profile = "mechanical"      # "standard" | "auto" | "architectural" | "mechanical" | "miniature"
level = "full"              # "none" | "fast" | "standard" | "full"
contact_tolerance = 0.0005  # optional override in meters
ground_tolerance = 0.0005   # optional override in meters
min_triangle_area = 1e-12   # optional override in m^2
detect_intersections = true # optional BVH inter-component penetration check
allow_intersect_pairs = [["posts", "stringers"], ["posts", "rails"]] # optional scoped pairwise intersection waivers
```

## Standard Attributes & Generic Engine Pass-Through

`polyinvoker-io` stays strictly engine-agnostic while preserving explicit structural, shading, and custom metadata across `.glb` / `.gltf` and `.usda`:

- `Point` `@P`, `@N`, `@Cd`, `@pscale`, `@orient`, `@marker` (exported as glTF empty nodes / OpenUSD `Xform` anchors), plus `orient_frame` curve attributes `@tangent`, `@bitangent`, `@turn_angle`, `@run_id`, `@run_length` and `surface_sample` `@closest_*`.
- `Vertex` `@uv` (exported to glTF `TEXCOORD_0` and OpenUSD `texCoord2f[] primvars:st`), `@uv2` (exported to glTF `TEXCOORD_1` and OpenUSD `texCoord2f[] primvars:st1`, round-tripped cleanly via `import_glb` with seam splits preserved), `@N`.
- `Primitive` `@material`, `@node_name`, `@piece_id`, `@uv_island`, `segment_regions` (`@region_id`, `@region_area`, `@region_max_plane_error`, `@region_rms_plane_error`, `@region_planarity`, `@region_u_len`, `@region_v_len`, `@region_normal`, `@region_centroid`, `@region_orient`), `extract_curves` (`@loop_role`), and semantic inspection waivers `@allow_float` / `@allow_intersect` / scoped `@allow_intersect_with`.
- Physics colliders: `convex_decomposition` tags `@collider` and `@collider_part`, exported to glTF `node.extras` and OpenUSD `PhysicsCollisionAPI` + `PhysicsMeshCollisionAPI`.
- Generic custom metadata: any Primitive attribute prefixed with `extra_`, `extras_`, `extra:`, or `extras:` passes through generically as `<key>` in glTF `node.extras` and `custom ... polyinvoker:<key>` in OpenUSD `.usda` (round-tripped cleanly via `import_glb`).
