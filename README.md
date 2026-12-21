# PolyInvoker

**Procedural, parameter-driven 3D asset compiler built for Web (Three.js / Babylon.js), Unity, Godot, and AI Agents.**  
*Author a single declarative `.toml` graph once — generate unlimited differentiated 3D variants, smart-masked weathering, and convex physics colliders compiled in milliseconds to compact `.glb` packs or a zero-glue WebAssembly runtime, without desktop DCC overhead.*

[![CI](https://github.com/polyinvoker/polyinvoker/actions/workflows/ci.yml/badge.svg)](https://github.com/polyinvoker/polyinvoker/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/polyinvoker?color=cb3837)](https://www.npmjs.com/package/polyinvoker)
[![Rust](https://img.shields.io/badge/rust-1.90%2B-informational)](#30-second-quickstart)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](#license)
[![Pure Rust](https://img.shields.io/badge/FFI-Zero%20C%2FC%2B%2B%20Deps-orange)](docs/architecture.md)
[![WASM](https://img.shields.io/badge/wasm32-953%20KiB%20gzip-blue)](examples/threejs/README.md)

**English** | [简体中文](README.zh-CN.md)

PolyInvoker pairs a **Houdini-inspired, 100% pure-Rust Geometry-Driven Modeling kernel** (55 operators — including `surface_sample`, `segment_regions`, `extract_curves`, `orient_frame`, `offset_curve`, native DAG `for_each`, `import_obj`, Face-Weighted `normals`, `deform`, `mirror`, `loft`, `thicken`, pure-Rust `uv_unwrap` & `TEXCOORD_1` lightmap UVs, zero `cc`/C++ build dependencies) with a **quantitative AI-Agent closed loop** (`GeoReport` topology & Z-fighting checks, `compare_nodes` / `find_first_regression` node diffing, `@allow_float` / `@allow_intersect` semantic waivers, `group_contacts()` assertions, `UvStats` / `uv.*` assertions, `attribute_stats`, `craft_hints`, declarative HDA kits with `polyi kit verify`, progressive MCP schema discovery, and zero-GPU multi-view `Clay` + `uv-checker` renders) and **first-class delivery targets** for **Web**, **Godot 4**, and **Unity**.

---

## Visual Gallery

> Every image below is a **real-time Three.js (WebGL2) render of unmodified `polyi` output** — no retouching. Regenerate them yourself with [`tools/promo/`](tools/promo/README.md).

![Ruined courtyard: 96 placed objects compiled from 8 recipes](docs/images/hero_courtyard.webp)

<sub>**Ruined courtyard** — 96 placed objects / 1,741 GPU instances from 8 `.toml` recipes, deduplicated by `polyi pack` into one instanced `.glb` ([`examples/threejs/`](examples/threejs/README.md)).</sub>

### One Recipe, Endless Variants

| Same recipe, five seeds | Each row is one recipe; each column a different seed / `[params]` set |
| :---: | :---: |
| ![Seed sweep of one tree recipe](docs/images/seed_sweep.gif) | ![Variant wall: trees, fractured pillars, amphorae, boulders](docs/images/variant_wall.webp) |

### Geometry-Derived Smart Masks

![Before vs after: the same silhouette driven by AO, curvature and height masks](docs/images/smart_mask.webp)

<sub>**Left:** raw blockout. **Right:** the same silhouette after occlusion, curvature, and height masks drive `extrude`, `bevel`, `sweep`, and instanced moss — no textures ([`smart_mask_shrine.toml`](examples/showcases/smart_mask_shrine.toml)).</sub>

### Zero-Texture Sculpted Heroes

![Zero-texture sculpted hero pair: weathered shrine lantern and overgrown astrolabe](docs/images/craft_heroes.webp)

<sub>Pure-geometry, zero-texture hero assets built with PolyInvoker's 6-stage craft pipeline (watertight & manifold, `0` degenerate faces, `0` craft hints, `--target web`): **Left:** [`weathered_shrine_lantern.toml`](examples/showcases/weathered_shrine_lantern.toml) (`32,466` pts / `45,032` prims, `366` GPU instances across `5` prototypes, `9.35 ms` eval, `1.03 MiB` `.glb`, `11/11` assertions). **Right:** [`overgrown_astrolabe.toml`](examples/showcases/overgrown_astrolabe.toml) (`34,543` pts / `40,887` prims, `367` GPU instances across `4` prototypes, `10.55 ms` eval, `1.55 MiB` `.glb`, `10/10` assertions).</sub>

### Sim-Ready Colliders

![Fractured pillar and its convex collider hulls](docs/images/colliders.webp)

<sub>Voronoi-fractured pillar (left) and its `convex_decomposition` hulls (right), exported as Godot `-convcolonly` / Unity `UCX_` / USD `PhysicsCollisionAPI` colliders ([`fractured_pillar_colliders.toml`](examples/core/fractured_pillar_colliders.toml)).</sub>

### Starter Kits ([`examples/kits/`](examples/kits/README.md))

| Open-riser staircase | Framed shipping crate |
| :---: | :---: |
| ![Staircase kit](docs/images/kit_staircase.webp) | ![Crate kit](docs/images/kit_crate.webp) |
| `-p steps=14 -p total_rise=3.0` | `-p width=1.6 -p planks=4` |
| **Stylized canopy tree** | **Faceted boulder** |
| ![Tree kit](docs/images/kit_tree.webp) | ![Boulder kit](docs/images/kit_boulder.webp) |
| `-p seed=8 -p autumn=1.0` | `-p seed=77 -p moss=0.0` |

### What the Agent Sees

The headless four-view sheet (`polyi render`) plus a structured `GeoReport` — the closed loop an AI agent uses instead of guessing from screenshots:

<table><tr><td width="46%"><img src="docs/images/agent_4view.png" alt="Headless four-view render"></td><td>

```json
{
  "node": "pillar_final",
  "counts": { "points": 1674, "primitives": 2916 },
  "bounds": { "min": [-0.73, 0.0, -0.732], "max": [0.731, 2.604, 0.73] },
  "topology_health": {
    "has_nan": false, "is_manifold": true, "is_watertight": true,
    "degenerate_faces": 0, "non_manifold_edges": 0
  },
  "assertions_passed": true,
  "craft_hints": []
}
```

</td></tr></table>

---

## First-Class Engine Targets: Web · Godot 4 · Unity

Export any recipe or multi-variant scene pack with `--target web | godot | unity` — one pure-Rust core, zero engine lock-in:

| Target | CLI / Pack Preset | Out-of-the-Box Capabilities | Thin Integration Package |
| :--- | :--- | :--- | :--- |
| **Web** *(Three.js, Babylon, R3F, PlayCanvas)* | `--target web` | Full `KHR_mesh_quantization` + `TEXCOORD_0`/`TEXCOORD_1` (`@uv2`) + binary `EXT_mesh_gpu_instancing` (`_COLOR_0`); **default static delivery** via `691 KiB` gz (`~14 ms`) shared `.glb` pack (`1.5×` smaller than 20 unique `.glb`s), **plus** zero-COOP/COEP 4-Worker WASM (`953 KiB` gz) for live `25–42 ms` parameter customizers & multi-layout worlds | [`examples/threejs/`](examples/threejs/README.md) (`polyinvoker-three.js` + `.d.ts` + Worker pool) |
| **Godot 4** | `--target godot` | Native `.glb` + `KHR_mesh_quantization` + non-overlapping `TEXCOORD_1` (`@uv2`) lightmaps + automatic **`-convcolonly`** convex physics colliders (zero-script `StaticBody3D` + `ConvexPolygonShape3D`) + `COLOR_0` & `MASK` foliage | [`integrations/godot/`](integrations/godot/README.md) (`EXT_mesh_gpu_instancing` → `MultiMeshInstance3D` + Editor `.toml` tool) |
| **Unity** *(URP / `glTFast`)* | `--target unity` | Native `glTFast` quantized meshes, `TEXCOORD_1` (`@uv2`) lightmaps & `EXT_mesh_gpu_instancing` + **`UCX_`** convex collider convention + linear `COLOR_0` vertex colors | [`integrations/unity/`](integrations/unity/README.md) (`com.polyinvoker.unity` UPM: URP vertex-color/alpha-clip shader + auto `MeshCollider` + `.polyi`/`.toml` importer) |

*(OpenUSD `.usda` with `PointInstancer` & `UsdPhysics.CollisionAPI` and `.obj` remain supported as standard interchange formats.)*

---

## Why PolyInvoker?

| Capability | Design Choice | Real-World Outcome |
| :--- | :--- | :--- |
| **Author Once, Scale Variants Without `.glb` Bloat** | Declarative `[params]` + `$eval(...)` expressions + `polyi pack` `ContentHash` cross-variant deduplication + full `KHR_mesh_quantization` & `EXT_mesh_gpu_instancing` | Compile 20 archetypes (96 placed objects / 1,741 GPU instances) from 8 `.toml` recipes (`32.8 KiB`) into one `1.20 MiB` (`691 KiB` gz, `46` Draw Calls) `.glb` — **`1.5×` smaller** than 20 unique `.glb` exports (`1.79 MiB`) and **`6.1×` smaller** than 96 naive per-placement `.glb`s (`7.26 MiB`) — or run live in-browser edits (`25–42 ms`) via 4-Worker WASM. |
| **Sculptural White-Model (`Clay`) Craft** | Face-Weighted `normals` (FWN), spatial & spline `deform`, watertight `mirror`, heterogeneous cross-section `loft`, mitered `thicken`, closed parametric `curve` profiles (`rounded_rect`, `ngon`, `star`, `gear`), multi-step `extrude.steps` moldings, recessed `bevel.groove_depth`, and dual-end 3-point studio `Clay` shading | Build high-precision architectural vaults, aerospace hard-surface pods, and geared horological mechanisms whose form reads crisply in untextured plaster (`clay_horological_orrery_chronometer.toml`, `clay_gothic_sanctuary_vault.toml`, `clay_aerospace_recon_pod.toml`). |
| **Smart Geometric Masks** | Combine `attrib_occlusion` (`@ao`), `measure` (`@curvature`), ground proximity, and 3D noise to drive **`extrude` (`distance_attrib`/`inset_attrib`)**, **`bevel` (`width_attrib`)**, **`sweep` (`radius_attrib`/`twist_attrib`)**, **`copy_to_points` (`scale_attrib`/`color_attrib` → `_COLOR_0`)**, and `revolve` (`lathe`) | Turn sterile blockouts into weathered stone, fluted columns, hollow pottery, and instanced crevice moss — zero external textures required. |
| **Geometry-Driven Modeling & Native HDA Kits (`v0.5.0`)** | Full cross-topology semantic/group propagation (`boolean`, `clip`, `voronoi_fracture`, `bevel`, `merge.source_attrib`) + 5 geometry-driven primitives (`surface_sample`, `segment_regions` with `max_plane_distance` & `world_up` alignment, `extract_curves`, `orient_frame`, pure-Rust Clipper2 `offset_curve`) + DAG-native `for_each(align_to_local_frame=true)` + declarative `[meta]`/`[params.*]`/`[presets.*]` HDA kits (`polyi kit verify`) | Analyze unseen `.glb`/`.obj` meshes or arbitrary concave polygons, extract planar facets & boundaries, and mount adaptive sub-assemblies automatically (`119/119` pass across 5 adaptability stages including 4 unseen external `.glb` hulls & 100 randomized variants with `0.0%` core generator rewrite and `<= 0.0012 mm` seating gap). |
| **Quantitative AI-Agent Verification Loop** | `GeoReport` topology & coplanar Z-fighting checks (`is_watertight`, `is_manifold`, `coplanar_overlapping_faces`, BVH-accelerated `floating_components` / `intersecting_pairs` up to `65,536` components with zero silent skips), **node-to-node `polyi diff` / `compare_nodes` & `find_first_regression`**, `@allow_float` / `@allow_intersect` / surgical `@allow_intersect_with` & `allow_intersect_pairs` semantic waivers, `group_distance()` / `group_contacts()` / `group_count()` assertions, **`UvStats` / `uv.*` assertions**, **`attribute_stats`**, **`craft_hints`**, multi-view (`quad` / `turntable` / `orbit6` / `diagnostic`) `Clay` + `uv-checker` sheets, atomic MCP `batch`/`rename`/`save_path`, and a **5-Archetype `SKILL.md`** | Agents pinpoint the exact first DAG node introducing a topological defect or dropping a semantic group, verify HDA kits across extremes (`polyi kit verify --extremes --strict`), and iterate across all 5 spatial archetypes with deterministic defect feedback. |
| **100% Pure Rust & Native == WASM Parity** | `manifold-rust`, `parry3d`, `meshopt-pure` (desktop), `glam` (`libm` + `scalar-math`), `libm`, `sha2` | Zero C/C++ compiler, CMake, Blender, or Python setup; compiles cleanly to native binaries and `wasm32-unknown-unknown` with **`20/20` bit-exact `ContentHash` parity** across native CLI and WebAssembly. |
| **4-Domain SoA CoW Geometry + Accelerated Incremental DAG** | `Point`, `Vertex`, `Primitive`, `Detail` columns in `Arc<Vec<T>>` + top-down recipe-cache pruning, parallel slot-bound `@attrib` expression VM, & deferred tile-parallel rasterizer (`512 MiB` / `1024` entries LRU) | `2.5×–19×` faster complex graph evaluation & multi-view rendering; tweaking downstream params or materials in `mcp` / `serve` / WASM skips unchanged upstream nodes in milliseconds. |

---

## 30-Second Quickstart

### Try Instantly with `npx` (No Rust Toolchain or Git Clone Required)

```bash
# Built-in interactive WebGL2 demos: fractured_pillar (default), clay_chronometer, smart_mask_shrine, rope_bridge, stone_archway, stylized_tree
npx -y polyinvoker serve --demo --open
npx -y polyinvoker serve --demo clay_chronometer --open

# Standalone Spatial Inspector: validate any external .glb/.gltf/.obj or asset folder in CI
npx -y polyinvoker validate assets/ --glob "*.glb" --profile auto --detect-intersections --strict --summary-md qa.md
```

Or drop the reusable **GitHub Action** directly into your PR workflow (see [docs/spatial-inspector.md](docs/spatial-inspector.md) for all inputs & outputs):

```yaml
- uses: polyinvoker/polyinvoker@v0.5.0
  with:
    paths: assets/
    glob: "*.glb"
    profile: auto
    strict: "true"
    detect-intersections: "true"
    auto-focus-dir: qa-anomalies
```

See [sdk/python/README.md](sdk/python/README.md) for the zero-dependency Python Graph Builder SDK, or connect the sandboxed MCP server directly into **Cursor**, **Claude Code**, or **Antigravity** via `npx -y polyinvoker mcp --root .`. Prebuilt native binaries for Linux, macOS, and Windows are published on [GitHub Releases](https://github.com/polyinvoker/polyinvoker/releases).

### Build from Source (Rust >= 1.90)

```bash
cargo install --path crates/polyinvoker-cli

# Export the smart-mask shrine or fractured colliders directly for Web, Godot 4, or Unity
polyi eval examples/showcases/smart_mask_shrine.toml --target web --out out/shrine_web.glb
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target godot --out out/pillar_godot.glb
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target unity --out out/pillar_unity.glb

# Compile a 96-object multi-variant courtyard pack into one deduplicated GPU-instanced .glb + manifest.json
polyi pack examples/threejs/courtyard/ruined_courtyard.pack.toml --target web --out-dir out/courtyard/

# Render studio Clay 6-view (`orbit6`) or `diagnostic` (front/rear Clay + normals) sheets for .toml or .glb/.obj
polyi render examples/showcases/clay_horological_orrery_chronometer.toml --color-mode clay --views orbit6 -o out/orrery_orbit6.png

# Inspect quantitative attribute_stats, node diffs, first-regression diagnosis, and HDA kit verification
polyi inspect examples/showcases/smart_mask_shrine.toml --sample 4
polyi diff graph.toml --before panel_extrude --after panel_bevel
polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --strict --detect-intersections
polyi schema list                        # Compact directory of all 55 operators
polyi schema operators --op loft         # Focused JSON Schema for a single operator or alias
```

---

## AI Agent Integration (`polyinvoker mcp` + Skill)

PolyInvoker ships a stateful **MCP (Model Context Protocol)** server over stdio (`polyinvoker mcp --root <DIR>`) and an official Agent Skill in [`skills/polyinvoker/SKILL.md`](skills/polyinvoker/SKILL.md):

- `list_operators` / `get_operator_schema(op=...)` — Progressive token-efficient discovery across all 55 operators and aliases.
- `eval_graph` / `patch_node` (`set_params` / `upsert` / `remove` / `rename` / `batch` / `checkpoint` / `restore` / `rollback_on_failure` / `set_output`) — In-memory LRU session DAG (`512 MiB` / `1024` entries, `64` sessions) with optional `save_path` & `compact_report`.
- `inspect_node` / `compare_nodes` / `find_first_regression` / `validate_asset` / `verify_kit` / `render_sheet` (`views="quad"|"turntable"|"orbit6"|"diagnostic"`, `color_mode="clay"|...`) / `export_asset(target="web"|"godot"|"unity", verify_roundtrip=true, ...)` / `close_session` — 12 MCP tools covering structured `GeoReport` + `NodeDiffReport` + `RegressionReport` + `ValidationReport` + `KitVerifyReport`, multi-view PNGs, and lossless round-trip verified exports.

```json
{
  "mcpServers": {
    "polyinvoker": {
      "command": "npx",
      "args": ["-y", "polyinvoker", "mcp", "--root", "."]
    }
  }
}
```

---

## Repository Structure

- [`crates/polyinvoker-geo`](crates/polyinvoker-geo) — 4-domain SoA CoW `Geometry` kernel & CSR topology.
- [`crates/polyinvoker-ops`](crates/polyinvoker-ops) — All 55 procedural operators (including Geometry-Driven `surface_sample`, `segment_regions`, `extract_curves`, `orient_frame`, pure-Rust Clipper2 `offset_curve`, `for_each`, `import_obj`, Face-Weighted `normals`, `deform`, `mirror`, `loft`, `thicken`, pure-Rust `uv_unwrap`, `revolve`, & field-driven `extrude`/`bevel`/`sweep`/`copy_to_points`), aliases, catalog, & diagnostics ([reference](docs/operator-reference.md)).
- [`crates/polyinvoker-dag`](crates/polyinvoker-dag) — Graph IR parser (`[meta]`, rich `[params.*]`, `[presets.*]`, `$eval(...)`), `subgraph` expansion, DAG-native `for_each` piece iteration, `compare_nodes`/`find_first_regression`, top-down recipe pruning, & LRU cache ([spec](docs/graph-ir.md)).
- [`crates/polyinvoker-inspect`](crates/polyinvoker-inspect) — Manifold/watertight & coplanar Z-fighting checks, `UvStats` (`uv.*` assertions), `attribute_stats`, `craft_hints`, `attrib.*` assertions, & multi-view (`quad`/`turntable`/`orbit6`/`diagnostic`) `Clay` + `uv-checker` software renderer.
- [`crates/polyinvoker-io`](crates/polyinvoker-io) — Meshopt glTF & Wavefront `.obj` importers, quantized/GPU-instanced `.glb` (`TEXCOORD_0` + `TEXCOORD_1` `@uv2`) + `polyi pack` compiler, `--target web|godot|unity` presets, `.obj`, & `.usda` (`primvars:st` / `primvars:st1`).
- [`crates/polyinvoker-wasm`](crates/polyinvoker-wasm) — Zero-glue pure-Rust `wasm32-unknown-unknown` runtime (`953 KiB` gzip-9, bit-exact `ContentHash` parity with native CLI).
- [`crates/polyinvoker-cli`](crates/polyinvoker-cli) — Native `polyinvoker` / `polyi` CLI, `pack` compiler, local `serve` studio, and sandboxed MCP server.
- [`examples/threejs`](examples/threejs/README.md) — Reusable ES Module + `.d.ts` Three.js library, 4-Worker streaming WASM pool, and 96-object Courtyard demo.
- [`integrations/godot`](integrations/godot/README.md) — Godot 4 addon (`EXT_mesh_gpu_instancing` → `MultiMeshInstance3D` + `.toml` editor compiler).
- [`integrations/unity`](integrations/unity/README.md) — Unity UPM package (`com.polyinvoker.unity`: URP vertex-color/alpha-clip shader, `UCX_` convex `MeshCollider` postprocessor, `.polyi`/`.toml` importer).
- [`examples/kits`](examples/kits) · [`examples/core`](examples/core) · [`examples/showcases`](examples/showcases) — Starter kits, sculpted white-model & hero showcases (`clay_horological_orrery_chronometer.toml`, `clay_gothic_sanctuary_vault.toml`, `clay_aerospace_recon_pod.toml`, `overgrown_astrolabe.toml`, `weathered_shrine_lantern.toml`), revolved ruins kit, smart-mask shrine, and overgrown ruins.
- [`sdk/python`](sdk/python/README.md) — Zero-dependency pure-Python Graph Builder SDK (`Graph`, `Subgraph`, `PolyInvoker`, persistent `McpClient`, high-level CAD builders & `$eval` helpers).
- [`action.yml`](action.yml) · [`docs/spatial-inspector.md`](docs/spatial-inspector.md) — Reusable GitHub Action & standalone batch Spatial Inspector CLI documentation.
- [`skills/polyinvoker`](skills/polyinvoker/SKILL.md) · [`docs/architecture.md`](docs/architecture.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

---

## Inspiration & Prior Art

PolyInvoker stands on the shoulders of several trailblazing ecosystems:

- **[SideFX Houdini](https://www.sidefx.com/)** — for pioneering the 4-domain attribute flow (`Point`, `Vertex`, `Primitive`, `Detail`), procedural operator DAGs, and attribute-driven modeling workflows that keep complex edits non-destructive.
- **[Blender](https://www.blender.org/)** *(Geometry Nodes)* — for making modifier-style procedural building blocks approachable to indie creators and game developers outside specialized VFX studios.
- **[Sculta](https://sculta3d.com/)** — for inspiring the pure-Rust headless compiler, stateful MCP server, and zero-GPU 4-view visual verification loop that make AI coding agents productive in 3D.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

*Houdini, Blender, Sculta, Unity, Godot, Three.js, Babylon.js, OpenUSD, and all other product names mentioned are trademarks or product names of their respective owners. PolyInvoker is an independent open-source project and is not affiliated with or endorsed by any of them.*
