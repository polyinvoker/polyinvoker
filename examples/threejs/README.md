# PolyInvoker × Three.js Integration & Dual-Mode Courtyard Example

Reusable zero-build ES Module library and full **Ruined Woodland Courtyard** showcase demonstrating how to ship **90+ differentiated procedural 3D assets** to Three.js without bloating `.glb` bundle size.

## What's Included

- **`lib/polyinvoker-three.js`** + **`lib/polyinvoker-three.d.ts`** — Reusable ES Module library with full TypeScript declarations:
  - `registerPolyInvokerInstancing(gltfLoader, THREE)` — `EXT_mesh_gpu_instancing` plugin decoding binary `TRANSLATION` / `ROTATION` / `SCALE` / `_COLOR_0` into native `THREE.InstancedMesh` batches.
  - `PolyInvokerWasmPool` — Zero-COOP/COEP multi-worker streaming WebAssembly runtime (`WebAssembly.compileStreaming` once, shared across `N` standard Web Workers, LPT scheduling, streaming progressive mount into Three.js, `clearAllCaches()` for reclaiming heap or benchmarking).
  - `loadPolyInvokerPack(glbUrl, gltfLoader)` — Loader for `polyi pack` dual-scene deduplicated `.glb` packs (`scenes[0]` = full scene, `scenes[1]` = unique prototypes gallery).
  - `createLeafSprigAlphaTexture(THREE)` & `enhancePolyInvokerScene(...)` — Runtime procedural leaf-sprig alpha mask + GPU vertex wind sway for exported double-sided `MASK` foliage cards.
- **`lib/polyinvoker-worker.js`** — Zero-glue Web Worker hosting `polyinvoker_wasm.wasm`.
- **`courtyard/`** — 8 declarative `.toml` recipes (`courtyard_ground`, `courtyard_tree`, `courtyard_pillar`, `courtyard_arch`, `courtyard_rubble`, plus `revolve` + `$eval(...)` `courtyard_column`, `courtyard_amphora`, `courtyard_lantern`) and `ruined_courtyard.pack.toml` (20 parameterized archetypes → 96 placed objects / 1,741 GPU instances) + interactive Three.js benchmark studio (`index.html`).

## Quickstart

From the repository root:

```bash
# 1. Build release CLI + slimmed wasm32 runtime (pure Rust, zero cc)
cargo build --release --bin polyi
cargo build -p polyinvoker-wasm --target wasm32-unknown-unknown --profile wasm-release

# 2. Export a single web-ready asset or compile the shared courtyard pack (`--target web`)
./target/release/polyi eval examples/showcases/smart_mask_shrine.toml --target web --out out/shrine.glb
./target/release/polyi pack examples/threejs/courtyard/ruined_courtyard.pack.toml \
  --target web --out-dir out/threejs_courtyard/pack_out

# 3. Copy the compiled WASM runtime beside your static assets (Approach B)
cp target/wasm32-unknown-unknown/wasm-release/polyinvoker_wasm.wasm \
  out/threejs_courtyard/polyinvoker_wasm.wasm
```

You can then import `examples/threejs/lib/polyinvoker-three.js` directly in Vite, esbuild, TypeScript, React Three Fiber, or native browser ES modules:

```ts
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  registerPolyInvokerInstancing,
  loadPolyInvokerPack,
  PolyInvokerWasmPool,
} from "./lib/polyinvoker-three.js";

const loader = registerPolyInvokerInstancing(new GLTFLoader(), THREE);

// Approach A (Recommended default for static scenes):
// Instant single-file quantized + GPU-instanced pack (~14 ms load, 1.20 MiB raw / 691 KiB gzip —
// 1.50x smaller than 20 unique per-archetype .glb files [1.79 MiB], 6.09x smaller than 96 naive exports)
const pack = await loadPolyInvokerPack("./pack_out/ruined_courtyard.glb", loader);
scene.add(pack.mainScene);

// Approach B (Recommended for live parameter customizers / UGC & multi-layout procedural scenes):
// 4-Worker streaming WASM evaluation straight from tiny .toml recipes (32.8 KiB recipes,
// ~25–42 ms single-prop live updates, 314 ms first asset / 817 ms full 20-archetype eval after WASM compile,
// 20/20 bit-exact Native == WASM ContentHash parity via pure-Rust libm)
const pool = new PolyInvokerWasmPool();
await pool.init("./polyinvoker_wasm.wasm", { workerCount: 4 });
await pool.loadSceneStreaming({ recipes, assets, placements, gltfLoader: loader, THREE, targetGroup });
```

## Other Web Runtimes (Babylon.js / React Three Fiber / PlayCanvas)

- **Babylon.js**: Built-in `@babylonjs/loaders/glTF` natively supports `KHR_mesh_quantization`, `EXT_mesh_gpu_instancing` (thin instances), `COLOR_0`, `doubleSided`, and `MASK` alpha cutout — `--target web` `.glb` files load out of the box with zero extra plugins.
- **React Three Fiber (`@react-three/drei`)**: Pass `registerPolyInvokerInstancing(loader, THREE)` inside `useGLTF(url, false, false, (loader) => registerPolyInvokerInstancing(loader, THREE))`.
- **PlayCanvas**: Supports `KHR_mesh_quantization` and `EXT_mesh_gpu_instancing` natively via its glTF 2.0 container loader.
