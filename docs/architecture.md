# PolyInvoker Architecture Overview

**English** | [简体中文](zh-CN/architecture.md)

PolyInvoker pairs a **Houdini-inspired, pure-Rust procedural geometry core** with a **zero-DCC declarative surface** designed for both human creators and autonomous AI Agents. Graphs resolve top-level parameters (`[params]`), execute deterministically over an in-memory session content-addressed cache, and return structured topology telemetry alongside headless 4-view snapshots without relying on heavyweight desktop apps or brittle UI scripting.

```
Creator / AI Agent (Parameterized Kit or JSON/TOML GraphIr + Assertions)
        │
        ▼
CLI (`polyinvoker` / `polyi`), `serve` WebGL2 Studio & MCP Server (`polyinvoker-cli`)
  ├── Progressive discovery (`list_operators`, `get_operator_schema(op=...)`)
  ├── 4-view software rasterizer + section-box focus (`polyinvoker-inspect`)
  └── `.glb` / `.gltf` / `.obj` / `.usda` I/O & preview (`polyinvoker-io`, `serve`, `--root` sandbox)
        │
        ▼
In-Memory Content-Addressed DAG (`polyinvoker-dag`)
  ├── Top-level `[params]` override binding + recursive `subgraph` expansion
  └── Content-addressed SHA-256 node-level caching on `(op_json, input_hashes)` (`512 MiB` / `1024` entries LRU)
        │
        ▼
Pure-Rust SoA CoW Geometry Kernel (`polyinvoker-geo` + `polyinvoker-ops`)
```

## Crate Topology

| Crate | Role | Key Dependencies |
| :--- | :--- | :--- |
| `polyinvoker-geo` | 4-domain SoA Geometry (`Point`, `Vertex`, `Primitive`, `Detail`), `Arc`-backed CoW attribute columns, CSR topology, `ElementGroup` masks, deterministic `ContentHash` (pure-Rust SHA-256) | `glam`, `sha2`, `schemars`, `serde` |
| `polyinvoker-ops` | 55 procedural operators (including Geometry-Driven `surface_sample`, `segment_regions`, `extract_curves`, `orient_frame`, Clipper2 `offset_curve`, `for_each`, `import_obj`, plus plain-language aliases & curated discovery catalog), parallel slot-bound `@attrib` AST expression VM (`in_group`, `detail`, `@rel_P`, `@bbox_*`), exact CSG (`manifold-rust`), BVH rayqueries/hulls (`parry3d`), Face-Weighted `normals`, `deform`, `mirror`, `loft`, `thicken`, pure-Rust `uv_unwrap` chart unwrapping & MaxRects atlas packing, space colonization, contextual group/attribute diagnostics | `manifold-rust`, `parry3d`, `rayon`, `glam`, `libm` |
| `polyinvoker-dag` | Declarative TOML/JSON `GraphIr`, HDA `[meta]` / bounded `[params.*]` / `[presets.*]` kits, recursive `subgraph` expansion & parallel `for_each` piece subgraphs, topological execution, incremental content-addressed caching, `compare_nodes` & `find_first_regression` | `toml`, `serde_json`, `rayon` |
| `polyinvoker-inspect` | Pure-Rust topology health & coplanar Z-fighting analyzer (manifoldness, watertightness, winding, degenerate faces, floating component checks), `UvStats` (`uv.*` assertions), attribute-field statistics & `craft_hints`, assertion verifier, deferred tile-parallel multi-view (`quad`/`turntable`/`orbit6`/`diagnostic`) `Clay` & `uv_checker` software rasterizer | `png`, `glam` |
| `polyinvoker-io` | Meshopt `EXT_meshopt_compression` & `KHR_mesh_quantization` importer (`meshopt-pure`), pure-Rust `.obj` importer, glTF 2.0 `.glb`/`.gltf` exporter (`TEXCOORD_0` `@uv` + `TEXCOORD_1` `@uv2`, `@node_name`, `EXT_mesh_gpu_instancing`, shared-prototype `pack`, `extras`), OpenUSD `.usda` (`PolyInvokerRoot`, `primvars:st` / `primvars:st1`, `PointInstancer`, `UsdPhysics.CollisionAPI`), `.obj` | `meshopt-pure`, `serde_json` |
| `polyinvoker-wasm` | Zero-glue pure-Rust `wasm32-unknown-unknown` runtime (`meshopt-pure` excluded) with bit-exact `ContentHash` parity against the native CLI for live Three.js / Web Worker generation | `polyinvoker-dag`, `polyinvoker-io` |
| `polyinvoker-cli` | Native CLI (`polyinvoker` + short alias `polyi`), `pack`, loopback-locked WebGL2 `serve` preview studio, and stateful `--root`-sandboxed `polyinvoker mcp` JSON-RPC 2.0 server | `clap`, `anyhow` |

## 4-Domain SoA Memory Model

`Geometry` stores positions and typed columns (`F32`, `I32`, `Bool`, `Vec2`, `Vec3`, `Vec4`, `Quat`, `String`) inside copy-on-write `Arc<Vec<T>>` wrappers across 4 domains:
- **Point**: vertices in 3D space (`@P`, `@N`, `@pscale`, `@orient`, `@root_dist`, `@Cd`, `@marker`).
- **Vertex**: per-face-corner properties (`@uv` → `TEXCOORD_0`, `@uv2` → `TEXCOORD_1`, hard-edge split `@N`).
- **Primitive**: polygons, polylines, or packed instances (`@material`, `@node_name`, `@piece_id`, `@collider`, `@collider_part`, and generic `extra_<key>` glTF/USD pass-through attributes).
- **Detail**: graph-global metadata (such as `gltf_extras_json` or promoted area totals).

Cloning a `Geometry` shares all untouched buffers in O(1); operators such as `transform` or `attrib_expr` only mutate touched columns via `Arc::make_mut`.

## Dependency & Future Optimization Notes

- **Zero-`cc` dependency tree & future SIMD hashing optimization**: All geometry, physics, glTF/USD I/O, rendering, and content-hashing crates are 100% pure Rust with **zero `cc` build dependencies** (`cargo tree -i cc` is empty). Content hashing currently uses pure-Rust SHA-256 (`sha2`) encapsulated behind `polyinvoker_geo::{ContentHash, ContentHasher}` with canonical per-scalar normalization loops in `attr.rs`. As a future performance optimization for very large procedural graphs, an opt-in native SIMD/assembly feature (such as `blake3` or `sha2/asm`) combined with contiguous bulk-slice hashing in `attr.rs` / `topology.rs` can be introduced behind `ContentHasher` without changing any downstream crate APIs.
