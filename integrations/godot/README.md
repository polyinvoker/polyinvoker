# PolyInvoker × Godot 4 Integration

PolyInvoker pairs seamlessly with **Godot 4.2+** — either **zero-plugin** via `--target godot` or with the lightweight `addons/polyinvoker/` EditorPlugin for native `MultiMeshInstance3D` instancing and in-editor `.toml` compilation.

---

## Option 1: Zero-Plugin Native Workflow (Recommended for Single Assets)

Export any PolyInvoker recipe with `--target godot`:

```bash
# Single procedural asset with convex physics colliders (`collider_0-convcolonly`)
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders \
  --target godot --out res_assets/pillar.glb

# Smart geometric mask monument (linear COLOR_0 vertex colors + quantized mesh)
polyi eval examples/showcases/smart_mask_shrine.toml \
  --target godot --out res_assets/shrine.glb

# Multi-variant shared-mesh scene pack (zero-plugin shared meshes)
polyi pack examples/threejs/courtyard/ruined_courtyard.pack.toml \
  --target godot --out-dir res_assets/courtyard/
```

What `--target godot` automatically configures for you:
- **`KHR_mesh_quantization`**: Native Godot 4 fast binary decode (~35% smaller `.glb`).
- **Auto Convex Physics (`-convcolonly`)**: All `convex_decomposition` collider meshes are named `collider_0-convcolonly`, `collider_1-convcolonly`, … — Godot 4 automatically turns them into invisible `StaticBody3D` + `ConvexPolygonShape3D` shapes on import with **zero scripts**.
- **Native PBR & Foliage Cards**: `COLOR_0` vertex colors, `doubleSided`, `alphaMode: "MASK"` / `alphaCutoff`, and `@emissive` import cleanly into Godot `StandardMaterial3D`.
- **Shared-Mesh Nodes by Default**: Sets `gpu_instancing = false` so Godot imports instanced foliage/props with zero extra addons while reusing mesh resources.

---

## Option 2: `addons/polyinvoker/` (`MultiMeshInstance3D` + Editor `.toml` Compiler)

Copy `integrations/godot/addons/polyinvoker/` into your Godot project's `res://addons/polyinvoker/` directory and enable **PolyInvoker** under **Project → Project Settings → Plugins**.

Once enabled:
1. **Hardware GPU Instancing (`MultiMeshInstance3D`)**: Export packs or dense foliage/moss assets with `--target godot --gpu-instancing`. `PolyInvokerInstancingExt` (`GLTFDocumentExtension`) decodes `EXT_mesh_gpu_instancing` (`TRANSLATION`, `ROTATION`, `SCALE`, and `_COLOR_0` instance tinting) directly into native Godot `MultiMeshInstance3D` nodes (1 GPU draw call per prototype).
2. **In-Editor Recipe Compilation**: Use **Project → Tools → PolyInvoker: Compile .toml Recipe...** to compile any `.toml` graph in `res://` straight to `.glb` and auto-rescan the Godot filesystem. Configure `polyinvoker/cli_path` in Editor Settings if `polyi` is not on your `PATH`.
