# PolyInvoker Operator Reference

**English** | [简体中文](zh-CN/operator-reference.md)

All 55 procedural operators are defined as a single-source-of-truth tagged enum (`OperatorParams`) in [`crates/polyinvoker-ops/src/lib.rs`](../crates/polyinvoker-ops/src/lib.rs), paired with plain-language aliases (`delete`, `array`, `tag`, `select`, `autosmooth`, `curve_deform`, `symmetry`, `skin`, `bridge`, `solidify`, `displace_noise`, `bake_ao`, `proximity_mask`, `instance_on_points`, `fracture`, `colliders`, `lathe`, `auto_uv`, `lightmap_uv`, `kit`, `attrib_transfer`, `closest_point`, `planar_regions`, `polyframe`, `inset_curve`, `for_each_piece`, `map_pieces`) and a curated discovery catalog in [`crates/polyinvoker-ops/src/catalog.rs`](../crates/polyinvoker-ops/src/catalog.rs).

Inspect live schemas incrementally without dumping the full union:

```bash
polyi schema list                       # Compact directory of all 55 operators + examples
polyi schema list --category modeling   # Filter catalog by category
polyi schema operators --op bevel       # Focused JSON Schema for a single operator (accepts aliases too)
polyi schema operators                  # Full OperatorParams JSON Schema
```

## Primitives & I/O

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `box` | — | Welded outward-oriented hexahedron | `size`, `center`, `divisions` |
| `grid` | — | Planar subdivided quad grid (`xz`, `xy`, `yz`); `rows` and `cols` are **vertex counts** `>= 2` (e.g. `rows=2, cols=2` = 1 quad, unlike `box.divisions` segment counts) | `size`, `rows`, `cols`, `orientation`, `center` |
| `sphere` | — | Outward icosphere or UV sphere | `kind`, `radius`, `subdivisions`, `rows`, `cols`, `center` |
| `cylinder` | `tube` | Vertical cylinder or tapered frustum/cone | `radius`, `radius_top`, `height`, `segments`, `height_segments`, `caps` |
| `import_glb` | — | Pure-Rust `.glb` / `.gltf` importer decoding `EXT_meshopt_compression` & `KHR_mesh_quantization` | `path`, `node_prefix`, `node_prefixes`, `exclude_prefix`, `exclude_prefixes`, `material_filter`, `weld_distance`, `bounds_min`, `bounds_max` |
| `import_obj` | — | Pure-Rust Wavefront `.obj` mesh & control-curve importer with optional vertex welding | `path`, `weld_distance`, `auto_weld` |

## Modeling, Selection & Arrays

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `transform` | — | CoW TRS, auto-alignment (`ground`, `center`, `center_xz`, `ground_center`), & normal transform (supports `group` point mask & `@orient`) | `translate`, `rotate_deg`, `scale`, `uniform_scale`, `pivot`, `group`, `align` |
| `merge` | — | Merges multiple inputs, padding missing columns with semantic defaults, unioning prototypes, and optionally stamping 0-based input slot indices (`source_attrib`) | `source_attrib` |
| `duplicate` | `array` | Linear, **fitted** (`total_translate`), **radial** (`radial_total_deg`), or spiral array writing `@copynum` & `@copyratio` | `count`, `translate`, `total_translate`, `rotate_deg`, `radial_total_deg`, `radial_axis`, `scale`, `uniform_scale`, `pivot`, `cumulative` |
| `triangulate` | — | Fan-triangulates n-gon polygons while preserving all attributes & groups | *(none)* |
| `fuse` | — | Spatial hash vertex welding & collapsed-face cleanup | `distance` |
| `blast` | `delete`, `filter` | Deletes or isolates (`keep_selected`) elements with full attribute/group/topology compaction | `group`, `expr`, `domain`, `keep_selected`, `remove_unused_points` |
| `extrude` | — | Watertight polygon shell or closed-polyline solid prism extrusion (supports 2nd..Nth coplanar inner hole curves for zero-boolean perforated plates!), multi-step molding `steps = [[inset, distance], ...]`, `extrude_front` & `extrude_side` groups, and per-face/point field modulation | `group`, `mode`, `distance`, `distance_attrib`, `inset`, `inset_attrib`, `divisions`, `direction`, `individual_faces`, `steps` |
| `subdivide` | — | Linear or Catmull-Clark quad surface subdivision with OpenSubdiv semi-sharp creases (`crease_angle_deg`, `crease_weight`, `crease_group`, `crease_attrib`) | `mode`, `iterations`, `crease_boundaries`, `crease_angle_deg`, `crease_weight`, `crease_group`, `crease_attrib` |
| `normals` | `autosmooth`, `facet`, `cusp_normals` | Coplanar-patch Face-Weighted (FWN `patch_area^weight_power`), angle-weighted, smooth, or flat `@N` recomputation with dihedral creases, `hard_group` seams, `fix_winding` outward repair, and winding `reverse` | `mode`, `crease_angle_deg`, `weight_power`, `hard_group`, `group`, `reverse`, `fix_winding` |
| `deform` | `spatial_deform`, `curve_deform`, `spline_deform` | Spatial nonlinear `bend`, `twist`, `taper` (with classical `entasis`), `bulge`, `shear`, or 2-input Bishop-frame `curve` spline-wrap transporting `@N` & instances | `mode`, `axis`, `up_axis`, `origin`, `span`, `angle_deg`, `curve_twist_deg`, `scale_start`, `scale_end`, `taper_profile`, `entasis`, `factor`, `stretch_to_fit`, `curve_offset`, `group` |
| `mirror` | `symmetry` | Symmetry-plane half-space slicing, outward-CCW winding reflection, and centerline seam welding into a watertight manifold (`mirrored_prims`, `mirror_seam`) | `axis`, `origin`, `normal`, `keep_positive`, `clip_plane`, `merge_original`, `weld_seam`, `tolerance` |
| `group_by_bounds` | `select_by_bounds`, `select_box` | Spatial AABB selection group (`point`, `vertex`, `primitive`) | `group_name`, `domain`, `min`, `max`, `invert` |
| `group_by_expr` | `select_by_expr`, `select` | Boolean predicate selection group via expression AST | `group_name`, `domain`, `expr` |
| `group_combine` | `select_combine` | Boolean set algebra (`union`, `intersect`, `subtract`, `invert`) & element domain promotion | `group`, `mode`, `source_a`, `source_b`, `domain`, `promote_domain`, `promote_require_all` |

## Attributes, Expressions & Fields

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `attrib_create` | `set_attribute`, `tag` | Creates or overwrites typed `Point`/`Vertex`/`Primitive`/`Detail` constants (optional `group`) | `name`, `domain`, `value`, `attr_type`, `group` |
| `attrib_promote` | `transfer_attribute`, `promote_attribute` | Promotes & aggregates attributes across domains (`average`, `sum`, `min`, `max`, `first`) | `name`, `from_domain`, `to_domain`, `new_name`, `method`, `delete_original` |
| `attrib_expr` | `compute_attribute`, `math`, `wrangle` | Vector/scalar `@attrib` AST math evaluator (supports `fbm(pos, octaves)` with strict `octaves` in `1..=12`, `perlin`, `worley`, `curl`) | `domain`, `name`, `expr`, `group` |
| `attrib_noise` | `displace_noise`, `noise` | Deterministic 3D `fbm` / `simplex` (`perlin`) / `ridge` / `worley` (`cellular`) displacement or attribute field | `domain`, `name`, `noise_type`, `frequency`, `amplitude`, `octaves`, `lacunarity`, `gain`, `offset`, `bias`, `seed`, `displace_along_normal`, `vector`, `remap_zero_to_one`, `group`, `mask_attrib` |
| `measure` | — | Computes face `area`, `perimeter`, and signed 3D dihedral vertex `curvature` | `curvature_scale`, `compute_area`, `compute_perimeter`, `compute_curvature` |
| `attrib_blur` | `smooth_attribute` | Laplacian topological smoothing over attributes respecting `@material` seams | `name`, `domain`, `iterations`, `weight`, `respect_material_seams` |
| `attrib_occlusion` | `bake_ao`, `compute_ao`, `occlusion` | 1- or 2-input BVH multi-ray hemisphere occlusion (`@ao` & `@sky_occlusion`: `0.0` = open, `1.0` = occluded; pass ground/context mesh on input 1 for convex props) and `@contact_dist` | `samples`, `max_distance`, `bias`, `compute_sky_occlusion`, `compute_contact_dist`, `seed` |
| `attrib_falloff` | `attrib_proximity`, `proximity_mask`, `semantic_mask` | 1- or 2-input 3D distance-falloff mask blending (`set`, `add`, `subtract`, `max`, `min`, `multiply`) from a mesh, polyline curve, point set, or `source_group` with optional noise breakup | `name`, `domain`, `mode`, `inner_radius`, `radius`, `strength`, `exponent`, `noise_amplitude`, `noise_frequency`, `seed`, `clamp_zero_to_one`, `group`, `source_group`, `distance_attrib` |

## Curves, Sweeps & Surface Routing

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `curve` | `line`, `path` | Procedural polyline, Catmull-Rom, Bezier, Arc (`XZ` plane), Helix, **Catenary**, or closed architectural/mechanical profile loops (`rounded_rect`, `ngon`, `star`, `gear`) | `mode`, `points`, `start`, `end`, `sag`, `samples`, `closed`, `center`, `radius`, `radius_end`, `height`, `turns`, `start_angle_deg`, `end_angle_deg`, `width`, `depth`, `corner_radius`, `sides`, `inner_radius`, `tooth_taper` |
| `resample` | — | Uniform arc-length resampling interpolating custom Point attributes & updating `@curveu`/`@tangent` | `segment_length`, `segments`, `group` |
| `sweep` | — | Parallel-transport Bishop frame sweep driven by `@pscale`/`radius_attrib` and `twist_attrib`, inheriting custom Point attribs & groups; 2-input profiles map `+X` inward on CCW closed paths and outward on CW paths (chamfer + `resample` sharp closed corners for clean mitering) | `radius`, `radius_attrib`, `sides`, `scale_start`, `scale_end`, `twist_deg`, `twist_attrib`, `caps`, `material` |
| `revolve` | `lathe` | Revolve a 2D/3D profile curve around an axis into watertight columns, vessels, domes, or hollow shells (`thickness > 0`); partial `angle_deg` sweeps `+X` around `+Y` into `-Z` | `axis`, `origin`, `segments`, `angle_deg`, `caps`, `thickness`, `crease_angle_deg`, `material` |
| `loft` | `skin`, `bridge` | Multi-profile cross-section skinning (including heterogeneous vertex counts such as square → octagon → circle) or welded polygon loop/face-group bridging (`loft_skin`, `loft_caps`) | `interpolation`, `subdivisions`, `profile_samples`, `closed`, `caps`, `align_profiles`, `bridge_group`, `crease_angle_deg`, `material` |
| `shortest_path` | — | Surface-mesh Dijkstra geodesic path with `prerefine_max_edge` coarse tessellation & seam bridging | `start_pos`, `end_pos`, `start_group`, `end_group`, `waypoints`, `cost_attrib`, `normal_offset`, `bridge_distance`, `prerefine_max_edge` |
| `extract_curves` | `boundary_curves`, `feature_edges` | Extracts ordered polylines from mesh open boundaries, group/region borders, material seams, sharp creases, or planar cross-sections (tags `@loop_role` as `outer`/`hole`/`open`; optional `outer_only`) | `mode`, `group`, `attrib`, `angle_threshold_deg`, `plane_origin`, `plane_normal`, `min_length`, `simplify_collinear_deg`, `outer_only` |
| `orient_frame` | `polyframe`, `local_frame` | Computes orthonormal local frames (`@tangent`, `@N`, `@bitangent`, `@orient`) plus curve straight-run & corner analysis (`@turn_angle`, `@run_id`, `@run_length`, `curve_straight`, `curve_corners`) | `up_axis`, `use_parallel_transport`, `straight_angle_tol_deg`, `group` |
| `offset_curve` | `inset_curve`, `poly_offset_2d` | Offsets closed coplanar curves inward/outward or runs 2D planar boolean clipping (`union`, `difference`, `intersect`) via pure-Rust Clipper2 | `distance`, `mode`, `join_type`, `miter_limit`, `arc_segments`, `simplify_epsilon`, `plane_normal`, `allow_empty`, `keep_original` |

## Spatial Placement & Instancing

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `scatter` | — | Stratified triangle sampling + blue-noise relaxation with built-in yaw/tilt/scale variation | `count`, `density`, `density_attrib`, `seed`, `group`, `relax_iterations`, `yaw_jitter_deg`, `tilt_jitter_deg`, `scale_range` |
| `ray_project` | — | BVH raycast point snapping or probing onto target geometry surfaces with optional hit telemetry and attribute transfer | `direction`, `use_point_normal`, `max_distance`, `bidirectional`, `offset`, `align_normal`, `snap_position`, `hit_group`, `dist_attrib`, `transfer_attribs`, `group` |
| `surface_sample` | `attrib_transfer`, `closest_point` | 2-input BVH closest-point surface query writing `@closest_P`, `@closest_N`, `@closest_dist`, `@closest_prim`, and transferring arbitrary target attributes & groups | `domain`, `group`, `target_group`, `max_distance`, `snap_position`, `offset`, `align_normal`, `write_closest_pos`, `write_closest_normal`, `write_closest_dist`, `write_closest_prim`, `hit_group`, `transfer_attribs`, `transfer_groups` |
| `segment_regions` | `connectivity`, `planar_regions` | Segments meshes into connected shells (`@part_id`) or coplanar flat regions with spatial plane residual gating & 2D OBB frames (`@region_id`, `@region_area`, `@region_max_plane_error`, `@region_rms_plane_error`, `@region_planarity`, `@region_size`, `@region_u_len`, `@region_v_len`, `@region_normal`, `@region_centroid`, `@region_orient`, optional `emit_centers`) | `mode`, `angle_threshold_deg`, `max_plane_deviation_deg`, `max_plane_distance`, `frame_alignment`, `respect_material_seams`, `group`, `min_area`, `attrib_name`, `emit_centers` |
| `copy_to_points` | `instance_on_points`, `scatter_copy` | Single- or multi-prototype instancing (`pack_instances` & merged) driven by `@orient`/`@N`/`@pscale`/`@scale`, `scale_attrib`, `color_attrib` (`_COLOR_0`), & `variant_attrib` | `align_to_normal`, `pack_instances`, `group`, `variant_attrib`, `seed`, `yaw_jitter_deg`, `tilt_jitter_deg`, `scale_range`, `scale_attrib`, `color_attrib` |

## Hard-Surface, Booleans & Physics Colliders

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `bevel` | — | Manifold dihedral edge chamfer, cove molding (`profile < 0.25`), superellipse fillet, or recessed coplanar panel groove (`groove_depth > 0`, `only_group_border`, `only_material_seams`) propagating upstream groups/point attribs & outputting `bevel_faces` | `width`, `width_attrib`, `segments`, `profile`, `groove_depth`, `angle_threshold_deg`, `group`, `only_group_border`, `only_material_seams`, `bevel_material`, `clamp_overlap`, `inherit_groups_on_bevel` |
| `thicken` | `solidify`, `shell` | Extrudes open polygon sheets into watertight 2-manifold shells with miter-compensated `even_thickness` and `shell_outer`/`shell_inner`/`shell_rim` groups | `thickness`, `thickness_attrib`, `offset_ratio`, `even_thickness`, `rim_divisions`, `cap_rim`, `crease_angle_deg`, `inner_material`, `rim_material` |
| `uv_project` | — | Seamless continuous `box`, `triplanar`, `planar`, `cylindrical`, or `spherical` `Vertex` `@uv` generation | `mode`, `scale`, `axis`, `offset`, `group` |
| `uv_unwrap` | `unwrap_uv`, `auto_uv`, `uv_atlas`, `lightmap_uv` | Pure-Rust non-overlapping `[0,1]` UV chart unwrapping (`smart_project` / `conformal` clamped-cotangent relaxation) & MaxRects atlas packing for texture baking (`@uv`) or lightmaps (`target_attrib="uv2"` → `TEXCOORD_1`), writing Primitive `@uv_island` | `method`, `angle_limit_deg`, `max_chart_angle_deg`, `split_by_material`, `margin`, `allow_rotate`, `normalize_texel_density`, `target_attrib`, `island_attrib`, `group` |
| `boolean` | — | Exact closed 2-manifold CSG (`union`, `subtract`, `intersect`) with `boolean_cut`/`boolean_keep` | `mode`, `cut_material`, `crease_angle_deg` |
| `clip` | — | Watertight half-space planar / rough (`fbm`/`ridge`/`stepped`) cut & split (`front`, `back`, `both`) outputting `clip_cut` | `origin`, `normal`, `keep`, `roughness_amplitude`, `roughness_frequency`, `roughness_style`, `roughness_detail`, `cut_material` |
| `voronoi_fracture` | `fracture`, `shatter` | Watertight interlocking Voronoi fracture chunks (`target_solid`, `seed_points`) with `@piece_id`, `@piece_centroid`, `@piece_extent` & `fracture_interior` | `cell_gap`, `roughness_amplitude`, `roughness_frequency`, `roughness_style`, `roughness_detail`, `seed`, `cut_material`, `crease_angle_deg` |
| `sdf_remesh` | `voxel_remesh` | Oriented BVH SDF smooth-minimum fusion, volumetric FBM noise, ground clip & BCC surface nets | `voxel_size`, `blend_radius`, `iso_offset`, `noise_amplitude`, `ground_clip_y`, `skirt_height`, `material` |
| `convex_decomposition` | `colliders`, `vhacd` | Concavity-guided recursive hull decomposition tagging `@collider`, `@collider_part`, and `@node_name = "collider_i"` | `max_hulls`, `concavity_threshold`, `max_vertices_per_hull`, `prefix`, `tag_node_names` |

## Botanical Growth, Anchors & Starter Kits

| Operator | Aliases | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `space_colonization` | — | 3D branching with Murray's Law radii, attractor `@weight`, 3D curl flow, guided `trunk_height` & BVH `avoid`/`cling`, emitting `@root_dist`, `@branch_depth`, `@branch_tangent`, `branch_roots`, `branch_tips`, `branch_twigs` | `iterations`, `step_size`, `influence_radius`, `kill_distance`, `curl_amplitude`, `curl_frequency`, `attractor_weight_attrib`, `trunk_height`, `murray_exponent`, `obstacle_mode`, `taper_tips` |
| `points_to_markers` | `markers`, `anchors` | Converts points into meshless glTF/USD anchor empties (`@marker`, `@orient`) | `prefix`, `numbered`, `group`, `max_points`, `pick_highest_y`, `orient_mode` |
| `subgraph` | `kit`, `macro` | Reusable parameterized module (`inline` or external `.toml`/`.json`) expanded & cached per node | `path`, `subgraph`, `args` |
| `for_each` | `for_each_piece`, `map_pieces`, `apply_per_region` | Partitions input 0 by `piece_attrib` (`@region_id`, `@part_id`, `"__prim"`), evaluates a subgraph per piece (optional `align_to_local_frame` + `frame_alignment`, `on_error`/`on_empty` fault-tolerance, Detail telemetry + cached parallel execution), and merges deterministically | `path`, `subgraph`, `args`, `piece_attrib`, `group`, `align_to_local_frame`, `frame_alignment`, `keep_unselected`, `max_pieces`, `tag_piece_index`, `on_error`, `on_empty` |
