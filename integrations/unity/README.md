# PolyInvoker × Unity (URP / `glTFast`) Integration

Lightweight Unity Package Manager (UPM) package solving the three real-world Unity procedural `.glb` gotchas out of the box:
1. **URP Vertex Colors (`COLOR_0`) + Double-Sided `AlphaClip` Foliage**: Unity's built-in `Universal Render Pipeline/Lit` shader ignores `COLOR_0`. `Shaders/PolyInvokerUrpLit.shader` multiplies `BaseColor * COLOR_0` in linear PBR space, supports `AlphaClip` shadows and double-sided rendering (`Cull Off`), GPU instancing, and optional wind sway.
2. **Automatic Convex Physics Colliders (`UCX_*`)**: `PolyInvokerGltfPostprocessor` converts exported `UCX_*` / `collider_*` hulls from `convex_decomposition` directly into invisible `MeshCollider (convex = true)` components.
3. **In-Editor Recipe Compilation**: Right-click any `.toml` recipe in the Project view → **PolyInvoker → Compile Selected .toml to Unity .glb** (or use `.polyi` extension for automatic `ScriptedImporter` parameter overrides in the Inspector).

---

## 60-Second Setup

1. Install Unity's official **glTFast** package (`com.unity.cloud.gltfast`) via **Window → Package Manager → Add package by name**.
2. Add `integrations/unity/com.polyinvoker.unity/package.json` via **Package Manager → Add package from disk**.
3. Export any asset or scene pack with `--target unity`:

```bash
# Single asset with convex physics colliders (`UCX_collider_*`) + quantized linear COLOR_0
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders \
  --target unity --out Assets/Models/pillar.glb

# Smart geometric mask shrine (145 GPU-instanced moss cushions via EXT_mesh_gpu_instancing)
polyi eval examples/showcases/smart_mask_shrine.toml \
  --target unity --out Assets/Models/shrine.glb

# Multi-variant deduplicated scene pack (glTFast natively supports KHR_mesh_quantization + EXT_mesh_gpu_instancing!)
polyi pack examples/threejs/courtyard/ruined_courtyard.pack.toml \
  --target unity --out-dir Assets/Models/Courtyard/
```

Drop the generated `.glb` into `Assets/`: `glTFast` decodes quantized meshes & GPU instancing, while `PolyInvokerGltfPostprocessor` automatically assigns `PolyInvoker/URP Lit (Vertex Color)` and converts `UCX_*` hulls to convex `MeshCollider`s.
