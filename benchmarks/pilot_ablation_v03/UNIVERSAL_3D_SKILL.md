# Universal Procedural 3D Asset Engineering Skill (Python + Trimesh / Manifold3D)

Use this engineering playbook whenever creating, editing, repairing, or exporting procedural 3D white-model assets in Python (`numpy`, `trimesh`, `manifold3d`, `shapely`, `scipy`).

## 1. Core Spatial & Coordinate Conventions
- **Right-handed Y-up meters**: `+Y` is up, `+Z` is front (`-Z` rear), `+X` is right, ground plane is `Y = 0.0`, units are meters (`0.001` = 1 mm).
- **White-model craft**: 100% of visual quality is judged under monochrome warm-plaster Clay shading across 6 views (`F, B, T, L, R, ISO`) and normal diagnostics. Do not spend effort on textures or vertex colors; focus on crisp silhouettes, chamfers, bevels, ergonomic proportions, and clean watertight topology.
- **Exact grounding**: Always seat the lowest load-bearing face at `Y = 0.0` (e.g., verify `abs(mesh.bounds[0, 1]) < 1e-4`).

## 2. Clean Watertight CSG & Modeling Practices (`trimesh` + `manifold3d` + `shapely`)
1. **Always fuse touching/overlapping sub-parts of the same rigid body with Manifold CSG**:
   - Use `trimesh.boolean.union(meshes, engine="manifold")` and `trimesh.boolean.difference([body, cutter], engine="manifold")`.
   - **Avoid coplanar Z-fighting & grazing CSG artifacts**:
     - When subtracting holes/slots, overshoot the cutter by `2–5 mm` past both entry and exit surfaces.
     - When unioning mating parts (e.g., boss onto wall, collar onto flange, gusset onto L-bracket), **overlap them by `0.5–2.0 mm`** before `boolean.union(..., engine="manifold")` so Manifold fuses them into a single clean watertight shell with zero coplanar seams and zero internal intersection errors!
2. **Prevent unwanted interpenetrations between separate moving/assembled components**:
   - If two parts remain distinct shells (e.g., sliding jaw on a dovetail bed, hinged arm links), either fuse them cleanly with `boolean.union` into a unified assembly solid OR seat them with a verified non-overlapping physical contact / pin seat (never leave two un-unioned shells overlapping in 3D space!).
   - Never leave floating gaps (`> 0.5 mm` for mechanical parts, `> 5 mm` for standard assemblies) between supposedly mated parts.
3. **Extrusions, profiles & chamfers**:
   - Build clean 2D cross-sections with `shapely.geometry.Polygon` / `.buffer(...)` (for rounded/chamfered corners) and extrude with `trimesh.creation.extrude_polygon(poly, height)` (remember `extrude_polygon` extrudes along `+Z`, so rotate into Y-up orientation deliberately!).
   - Add crisp stepped chamfers / flanges / countersunk recesses / fastener bosses so silhouettes read clearly in Clay shading without wasting triangles on microscopic noise.
4. **Always sanitize before `.glb` export**:
   - Verify `mesh.is_watertight`, `mesh.is_volume`, zero NaNs, consistent outward normals (`trimesh.repair.fix_normals(mesh)` or `mesh.fix_normals()`), and positive signed volume (`if mesh.volume < 0: mesh.invert()`).
   - Export as binary glTF (`mesh.export("turn_N.glb")`).

## 3. Archetype Engineering Contracts
- **Precision Mechanical Assemblies (`~50–150 mm`)**:
  - Maintain real-world sub-millimeter precision: clean chamfers (`0.5–1.5 mm`), flush seating at `Y = 0.0` (`< 0.25 mm` error), zero un-unioned interpenetrating shells, zero micro-floating rings/fasteners.
- **Parametric Mechanisms (`sweep_sets`)**:
  - Derive every joint center, link angle, link length, and attachment position analytically from the CLI parameters (`argparse` flags) using clamped trigonometry (`math.sqrt(max(1e-6, ...))`).
  - Always test your script across the extreme min/max parameter combinations to verify no link disconnects, flips, or interpenetrates!
- **External Asset Diagnosis & Repair**:
  - Load `input_broken.glb` via `trimesh.load("input_broken.glb", force="scene")` or `force="mesh"`.
  - Split disconnected components (`mesh.split(only_watertight=False)`), inspect every component's exact `bounds`, `is_watertight`, `volume`, signed winding, face-level edge manifoldness (edges shared by != 2 faces or same-direction winding), and pairwise component AABB/triangle intersections!
  - Fix grounding (`Y = 0.0`), close/rebuild flipped or non-manifold shells cleanly, eliminate floating gaps by seating mating flanges flush + overlapping into CSG union, and resolve interpenetrating gussets/ribs via clean Manifold CSG union so the repaired asset preserves all functional dimensions and features while being 100% watertight and manifold.

## 4. Mandatory Closed-Loop Visual Verification
- Render your `.glb` after every major step with `./preview_mesh turn_N.glb preview_tN.png` and inspect ALL 6 views (`F, B, T, L, R, ISO`) via `read_file`.
- Check the Rear (`B`), Top (`T`), and Left/Right (`L`/`R`) tiles specifically for misaligned bores, floating collars, protruding pins, or missing back-side detail before calling `finish`.
