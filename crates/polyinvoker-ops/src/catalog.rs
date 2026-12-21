use std::collections::{BTreeMap, BTreeSet};

use schemars::schema_for;
use serde::Serialize;
use serde_json::{Value, json};

use crate::OperatorParams;
use crate::error::{OpError, suggest_closest};

/// Concise catalog metadata for progressive MCP / CLI operator discovery.
#[derive(Debug, Clone, Serialize)]
pub struct OperatorCatalogEntry {
    pub op: &'static str,
    pub aliases: &'static [&'static str],
    pub category: &'static str,
    pub inputs: &'static str,
    pub input_roles: &'static [&'static str],
    pub summary: &'static str,
    pub example: Value,
}

macro_rules! entry {
    ($op:expr, [$($alias:expr),*], $cat:expr, $inputs:expr, [$($role:expr),*], $summary:expr, $example:tt) => {
        OperatorCatalogEntry {
            op: $op,
            aliases: &[$($alias),*],
            category: $cat,
            inputs: $inputs,
            input_roles: &[$($role),*],
            summary: $summary,
            example: json!($example),
        }
    };
}

/// Returns the complete curated catalog of all registered procedural geometry operators.
pub fn operator_catalog() -> Vec<OperatorCatalogEntry> {
    vec![
        // ---- primitives ----
        entry!(
            "box", [], "primitives", "0", [],
            "Create a welded watertight 3D box centered at `center` with `size` and subdivisions.",
            { "op": "box", "size": [1.6, 0.8, 1.2], "center": [0.0, 0.4, 0.0], "divisions": [1, 1, 1] }
        ),
        entry!(
            "grid", [], "primitives", "0", [],
            "Create a subdivided open planar grid sheet on the XZ, XY, or YZ plane (`rows`/`cols` are vertex counts >= 2; e.g. 2x2 = 1 quad, unlike `box.divisions`).",
            { "op": "grid", "size": [4.0, 4.0], "rows": 8, "cols": 8 }
        ),
        entry!(
            "sphere", [], "primitives", "0", [],
            "Create a watertight UV sphere or geodesic icosphere.",
            { "op": "sphere", "kind": "icosphere", "radius": 0.5, "subdivisions": 2 }
        ),
        entry!(
            "cylinder", ["tube"], "primitives", "0", [],
            "Create a watertight capped cylinder or tapered cone (`radius_top`).",
            { "op": "cylinder", "radius": 0.35, "radius_top": 0.25, "height": 2.0, "segments": 24 }
        ),
        entry!(
            "import_glb", [], "primitives", "0", [],
            "Import a binary `.glb` mesh (supports Meshopt & quantization) with optional node prefix filters.",
            { "op": "import_glb", "path": "examples/assets/facade_meshopt_fixture.glb" }
        ),
        entry!(
            "import_obj", [], "primitives", "0", [],
            "Import a Wavefront `.obj` mesh or polyline control geometry with optional vertex welding.",
            { "op": "import_obj", "path": "part.obj", "auto_weld": true }
        ),
        // ---- modeling ----
        entry!(
            "transform", [], "modeling", "1", ["geometry"],
            "Translate, rotate, scale, pivot-transform, or post-TRS auto-align (`ground`, `center`, `center_xz`, `ground_center`) geometry or a target group.",
            { "op": "transform", "translate": [1.0, 0.0, 0.0], "rotate_deg": [0.0, 45.0, 0.0], "scale": [1.0, 1.0, 1.0], "align": "ground" }
        ),
        entry!(
            "merge", [], "modeling", "1+", ["geo_0", "geo_1", "..."],
            "Combine two or more geometries into a single mesh while unifying attributes and groups (optional `source_attrib` stamps 0-based input slot index).",
            { "op": "merge", "source_attrib": "source_id" }
        ),
        entry!(
            "duplicate", ["array"], "modeling", "1", ["geometry"],
            "Create linear, fitted (`total_translate`), radial ring (`radial_total_deg`), or spiral copies.",
            { "op": "duplicate", "count": 6, "total_translate": [0.0, 1.8, 3.0] }
        ),
        entry!(
            "triangulate", [], "modeling", "1", ["geometry"],
            "Convert quads and n-gons cleanly into triangles while preserving attributes and groups.",
            { "op": "triangulate" }
        ),
        entry!(
            "fuse", [], "modeling", "1", ["geometry"],
            "Weld coincident or nearby points within `distance` and drop collapsed polygons.",
            { "op": "fuse", "distance": 0.0001 }
        ),
        entry!(
            "blast", ["delete", "filter"], "modeling", "1", ["geometry"],
            "Delete elements matching a group or expression (or set `keep_selected = true` to isolate).",
            { "op": "blast", "group": "top", "keep_selected": false }
        ),
        entry!(
            "extrude", [], "modeling", "1+", ["geometry_or_outer_curve", "optional_hole_curves..."],
            "Extrude polygon faces or cap+extrude closed polyline curves (with optional 2nd..Nth coplanar inner hole curves!) into watertight 3D solids, with optional multi-step molding `steps = [[inset, distance], ...]`, `individual_faces`, `distance_attrib`, and `inset_attrib`.",
            { "op": "extrude", "group": "top", "steps": [[0.0, 0.25], [0.04, 0.03], [0.05, -0.04]] }
        ),
        entry!(
            "subdivide", [], "modeling", "1", ["geometry"],
            "Smooth and subdivide polygons using Catmull-Clark or simple linear refinement.",
            { "op": "subdivide", "mode": "catmull_clark", "iterations": 1 }
        ),
        entry!(
            "normals", ["autosmooth", "facet", "cusp_normals"], "modeling", "1", ["geometry"],
            "Recompute Face-Weighted (FWN), angle-weighted, smooth, or flat `@N` with dihedral `crease_angle_deg`, `hard_group` seams, optional `fix_winding` consistent outward orientation, and `reverse`.",
            { "op": "normals", "mode": "face_weighted", "crease_angle_deg": 42.0, "weight_power": 2.0, "fix_winding": false }
        ),
        entry!(
            "deform", ["spatial_deform", "curve_deform", "spline_deform"], "modeling", "1 or 2", ["geometry", "optional_backbone_curve"],
            "Bend, twist, taper (with classical `entasis`), bulge, shear, or spline-wrap (`mode=\"curve\"` with 2nd input curve) geometry while transporting `@N` and instances.",
            { "op": "deform", "mode": "bend", "axis": [0.0, 1.0, 0.0], "up_axis": [1.0, 0.0, 0.0], "angle_deg": 45.0 }
        ),
        entry!(
            "mirror", ["symmetry"], "modeling", "1", ["geometry"],
            "Clip across a symmetry plane (`axis` or `origin`+`normal`), flip mirrored winding, and weld the centerline seam into a watertight manifold.",
            { "op": "mirror", "axis": "x", "clip_plane": true, "weld_seam": true }
        ),
        // ---- selection ----
        entry!(
            "group_by_bounds", ["select_by_bounds", "select_box"], "selection", "1", ["geometry"],
            "Select points, vertices, or primitives inside an axis-aligned 3D bounding box.",
            { "op": "group_by_bounds", "group_name": "top", "domain": "primitive", "min": [-2.0, 0.9, -2.0], "max": [2.0, 2.0, 2.0] }
        ),
        entry!(
            "group_by_expr", ["select_by_expr", "select"], "selection", "1", ["geometry"],
            "Select points, vertices, or primitives matching a boolean spatial/attribute expression.",
            { "op": "group_by_expr", "group_name": "top_faces", "domain": "primitive", "expr": "@N.y > 0.7" }
        ),
        entry!(
            "group_combine", ["select_combine"], "selection", "1", ["geometry"],
            "Combine two existing groups via `union`, `intersect`, `subtract`, or `invert`.",
            { "op": "group_combine", "group": "combined", "mode": "subtract", "source_a": "all_top", "source_b": "rim" }
        ),
        // ---- attributes ----
        entry!(
            "attrib_create", ["set_attribute", "tag"], "attributes", "1", ["geometry"],
            "Assign a constant scalar, vector, color, or string attribute (such as `@material`).",
            { "op": "attrib_create", "domain": "primitive", "name": "material", "value": "stone" }
        ),
        entry!(
            "attrib_promote", ["transfer_attribute", "promote_attribute"], "attributes", "1", ["geometry"],
            "Transfer or aggregate attributes across domains (e.g. `point` -> `primitive`).",
            { "op": "attrib_promote", "name": "ao", "from_domain": "point", "to_domain": "primitive", "method": "average" }
        ),
        entry!(
            "attrib_expr", ["compute_attribute", "math", "wrangle"], "attributes", "1", ["geometry"],
            "Evaluate math expressions to deform `@P`, tint `@Cd`, or compute custom attributes.",
            { "op": "attrib_expr", "domain": "point", "expr": "@Cd = vec4(clamp(@P.y, 0.0, 1.0), 0.3, 0.1, 0.0);" }
        ),
        entry!(
            "attrib_noise", ["displace_noise", "noise"], "attributes", "1", ["geometry"],
            "Apply deterministic 3D FBM/Simplex procedural noise to positions (`P`) or attributes.",
            { "op": "attrib_noise", "domain": "point", "name": "P", "amplitude": 0.12, "frequency": 1.8, "seed": 7 }
        ),
        entry!(
            "measure", [], "attributes", "1", ["geometry"],
            "Measure polygon area, face perimeter, and signed 3D dihedral vertex curvature.",
            { "op": "measure", "compute_area": true, "compute_curvature": true }
        ),
        entry!(
            "attrib_blur", ["smooth_attribute"], "attributes", "1", ["geometry"],
            "Iteratively diffuse/smooth point or primitive attributes across mesh neighbors.",
            { "op": "attrib_blur", "domain": "point", "name": "Cd", "iterations": 3, "weight": 0.5 }
        ),
        entry!(
            "attrib_occlusion", ["bake_ao", "compute_ao", "occlusion"], "attributes", "1 or 2", ["target_mesh", "optional_occluder_mesh"],
            "Raytrace self/context ambient occlusion, sky exposure, and contact distance on BVH.",
            { "op": "attrib_occlusion", "samples": 16, "max_distance": 1.2, "compute_sky_occlusion": true }
        ),
        entry!(
            "attrib_falloff", ["attrib_proximity", "proximity_mask", "semantic_mask"], "attributes", "1 or 2", ["target_mesh", "optional_source_geometry"],
            "Blend a 3D distance-falloff mask (`set`, `add`, `subtract`, `max`, `min`, `multiply`) from a mesh, polyline curve, point set, or `source_group` with optional noise breakup.",
            { "op": "attrib_falloff", "name": "moss_mask", "mode": "subtract", "inner_radius": 0.1, "radius": 0.6, "strength": 1.0, "noise_amplitude": 0.2 }
        ),
        // ---- curves ----
        entry!(
            "curve", ["line", "path"], "curves", "0 or 1", ["optional_point_source"],
            "Create polylines, Catmull-Rom/Bezier splines, XZ-plane arcs (`arc`), helices, catenaries, or closed profile loops (`rounded_rect`, `ngon`, `star`, `gear`).",
            { "op": "curve", "mode": "gear", "sides": 16, "radius": 0.45, "inner_radius": 0.36, "tooth_taper": 0.25 }
        ),
        entry!(
            "resample", [], "curves", "1", ["polylines"],
            "Resample polylines to uniform spacing or segment counts and emit `@curveu` & `@tangent`.",
            { "op": "resample", "segments": 12 }
        ),
        entry!(
            "sweep", [], "curves", "1 or 2", ["backbone_curves", "optional_profile_curve"],
            "Sweep a procedural circle/profile along backbone curves with optional `radius_attrib`/`twist_attrib` (2-input profile `+X` maps inward on CCW closed paths, outward on CW; chamfer + `resample` sharp closed corners for clean mitering).",
            { "op": "sweep", "radius": 0.06, "sides": 10, "caps": true }
        ),
        entry!(
            "revolve", ["lathe"], "curves", "1", ["profile_curve"],
            "Revolve (lathe) a 2D/3D profile curve around an axis (partial `angle_deg` sweeps from `+X` around `+Y` into `-Z`) into a watertight column, vessel, dome, or hollow shell.",
            { "op": "revolve", "segments": 24, "angle_deg": 360.0, "caps": true, "thickness": 0.0 }
        ),
        entry!(
            "loft", ["skin", "bridge"], "curves", "1+", ["profile_curve_0..N (or polygon mesh with bridge_group / open holes)"],
            "Skin across 2+ heterogeneous profile curves (e.g. square -> octagon -> circle) or bridge polygon face loops into a smooth watertight mesh.",
            { "op": "loft", "interpolation": "catmull_rom", "subdivisions": 4, "caps": true }
        ),
        entry!(
            "shortest_path", [], "curves", "1", ["surface_mesh"],
            "Compute geodesic/weighted shortest paths across a mesh surface between waypoints or groups.",
            { "op": "shortest_path", "start_pos": [-1.0, 0.0, 0.0], "end_pos": [1.0, 0.0, 0.0] }
        ),
        entry!(
            "extract_curves", ["boundary_curves", "feature_edges"], "curves", "1", ["surface_mesh"],
            "Extract ordered polylines from mesh open boundaries, group/region borders, material seams, sharp creases, or planar cross-sections (stamps `@loop_role` as `outer`/`hole`/`open`; optional `outer_only`).",
            { "op": "extract_curves", "mode": "region_border", "simplify_collinear_deg": 0.5 }
        ),
        entry!(
            "orient_frame", ["polyframe", "local_frame"], "curves", "1", ["curves_or_surface"],
            "Compute orthonormal local frames (`@tangent`, `@N`, `@bitangent`, `@orient`) plus curve straight-run/corner analysis (`@turn_angle`, `@run_id`, `@run_length`).",
            { "op": "orient_frame", "straight_angle_tol_deg": 12.0 }
        ),
        entry!(
            "offset_curve", ["inset_curve", "poly_offset_2d"], "curves", "1 or 2", ["closed_curves_a", "optional_clip_curves_b"],
            "Offset closed coplanar curves inward/outward (miter/bevel/round/square) or perform 2D planar boolean clipping (`union`, `difference`, `intersect`).",
            { "op": "offset_curve", "distance": -0.04, "join_type": "miter" }
        ),
        // ---- spatial ----
        entry!(
            "scatter", [], "spatial", "1", ["surface_mesh"],
            "Distribute relaxed blue-noise points across surface faces with optional yaw/tilt/scale jitter.",
            { "op": "scatter", "count": 24, "seed": 42, "yaw_jitter_deg": 180.0, "scale_range": [0.8, 1.2] }
        ),
        entry!(
            "ray_project", [], "spatial", "2", ["source_points", "target_surface"],
            "Snap or probe source points onto a target surface along rays or point normals via BVH, optionally recording `hit_group`, `dist_attrib`, and transferring attributes.",
            { "op": "ray_project", "direction": [0.0, -1.0, 0.0], "max_distance": 10.0, "hit_group": "ray_hit" }
        ),
        entry!(
            "surface_sample", ["attrib_transfer", "closest_point"], "spatial", "2", ["source", "target_surface"],
            "BVH closest-point surface query writing `@closest_P`, `@closest_N`, `@closest_dist`, and transferring arbitrary target attributes & groups onto source elements.",
            { "op": "surface_sample", "transfer_attribs": ["material", "region_id"], "snap_position": false }
        ),
        entry!(
            "segment_regions", ["connectivity", "planar_regions"], "spatial", "1", ["surface_mesh"],
            "Segment meshes into connected shells (`@part_id`) or coplanar flat regions (`@region_id`, `@region_area`, `@region_max_plane_error`, `@region_rms_plane_error`, `@region_planarity`, 2D OBB `@region_size`, `@region_orient`, `max_plane_distance`, `frame_alignment`, optional `emit_centers`).",
            { "op": "segment_regions", "mode": "planar", "angle_threshold_deg": 5.0, "min_area": 0.05 }
        ),
        entry!(
            "copy_to_points", ["instance_on_points", "scatter_copy"], "spatial", "2+", ["prototype_0..N (geometry to copy)", "target_points (placement points; last input)"],
            "Stamp or hardware-instance prototypes onto target points driven by `@orient`/`@N`/`@pscale`/`@scale`, `scale_attrib`, `color_attrib`, and `variant_attrib`.",
            { "op": "copy_to_points", "align_to_normal": true, "yaw_jitter_deg": 180.0, "scale_range": [0.85, 1.15] }
        ),
        // ---- hard_surface ----
        entry!(
            "bevel", [], "hard_surface", "1", ["solid_mesh"],
            "Chamfer or fillet sharp polyhedral edges with optional per-vertex/face `width_attrib` field modulation.",
            { "op": "bevel", "width": 0.03, "segments": 2, "angle_threshold_deg": 35.0 }
        ),
        entry!(
            "thicken", ["solidify", "shell"], "hard_surface", "1", ["open_or_closed_surface"],
            "Thicken open polygon sheets into watertight 2-manifold shells with miter-compensated `even_thickness` and `shell_outer`/`shell_inner`/`shell_rim` groups.",
            { "op": "thicken", "thickness": 0.04, "offset_ratio": -1.0, "even_thickness": true }
        ),
        entry!(
            "uv_project", [], "hard_surface", "1", ["mesh"],
            "Project box, triplanar, planar, cylindrical, or spherical UV texture coordinates onto vertices.",
            { "op": "uv_project", "mode": "box", "scale": 1.0 }
        ),
        entry!(
            "uv_unwrap", ["unwrap_uv", "auto_uv", "uv_atlas", "lightmap_uv"], "hard_surface", "1", ["mesh"],
            "Automatically segment, unfold (`smart_project` or `conformal`), and MaxRects-pack non-overlapping `[0, 1]^2` `@uv` or `@uv2` lightmap atlases.",
            { "op": "uv_unwrap", "method": "smart_project", "angle_limit_deg": 45.0, "margin": 0.008, "target_attrib": "uv" }
        ),
        entry!(
            "boolean", [], "hard_surface", "2+", ["target_a", "cutter_b", "..."],
            "Exact manifold CSG `union`, `subtract`, or `intersect` preserving groups and `@material`.",
            { "op": "boolean", "mode": "subtract", "cut_material": "cut_stone" }
        ),
        entry!(
            "clip", [], "hard_surface", "1", ["solid_mesh"],
            "Slice watertight geometry along a plane (optionally noise-roughened) keeping front/back/both.",
            { "op": "clip", "origin": [0.0, 0.5, 0.0], "normal": [0.0, 1.0, 0.0], "keep": "back" }
        ),
        entry!(
            "voronoi_fracture", ["fracture", "shatter"], "hard_surface", "2", ["target_solid", "seed_points"],
            "Shatter watertight geometry into capped Voronoi chunks using input seed points.",
            { "op": "voronoi_fracture", "cell_gap": 0.01, "cut_material": "concrete_core" }
        ),
        entry!(
            "sdf_remesh", ["voxel_remesh"], "hard_surface", "1+", ["solid_0", "solid_1", "..."],
            "Smoothly fuse and remesh input solids into unified watertight organic geometry.",
            { "op": "sdf_remesh", "voxel_size": 0.08, "blend_radius": 0.06 }
        ),
        entry!(
            "convex_decomposition", ["colliders", "vhacd"], "hard_surface", "1", ["solid_mesh"],
            "Decompose concave geometry into watertight engine/USD-Physics convex hull colliders.",
            { "op": "convex_decomposition", "max_hulls": 8, "concavity_threshold": 0.04 }
        ),
        // ---- organic ----
        entry!(
            "space_colonization", [], "organic", "2 or 3", ["seed_root_points", "attractor_points", "optional_obstacle_mesh"],
            "Grow realistic branching vines, roots, or tree skeletons toward attractors around obstacles.",
            { "op": "space_colonization", "iterations": 60, "step_size": 0.12, "influence_radius": 1.5, "kill_distance": 0.25 }
        ),
        // ---- composition ----
        entry!(
            "points_to_markers", ["markers", "anchors"], "composition", "1", ["marker_points"],
            "Convert points into empty named locator transforms (e.g. spawn/VFX anchors) for `.glb`/`.usda`.",
            { "op": "points_to_markers", "prefix": "anchor", "numbered": true }
        ),
        entry!(
            "subgraph", ["kit", "macro"], "composition", "0+", ["port_0..N (optional; bound to $0/$in inside subgraph)"],
            "Invoke an external `.toml`/`.json` kit or inline `[subgraphs.<name>]` with `$param` args.",
            { "op": "subgraph", "path": "examples/modules/weathering_vertex_channels.toml", "args": {} }
        ),
        entry!(
            "for_each", ["for_each_piece", "map_pieces", "apply_per_region"], "composition", "1+", ["partitioned_geometry", "optional_context_inputs..."],
            "Partition input 0 by `piece_attrib` (`@region_id`, `@part_id`, or `\"__prim\"`), run a subgraph per piece (with optional `align_to_local_frame`, `frame_alignment`, `on_error`, `on_empty`, and Detail telemetry), and merge outputs deterministically.",
            { "op": "for_each", "piece_attrib": "region_id", "subgraph": "panel_detail", "align_to_local_frame": true }
        ),
    ]
}

/// Resolves canonical operator names and user-friendly aliases (case-insensitive) to the canonical `op` string.
pub fn resolve_operator_name(name: &str) -> Option<&'static str> {
    let normalized = name.trim().to_ascii_lowercase();
    for entry in operator_catalog() {
        if entry.op == normalized || entry.aliases.contains(&normalized.as_str()) {
            return Some(entry.op);
        }
    }
    None
}

/// Lists catalog entries, optionally filtered by category (`"all"` or `None` returns all operators).
pub fn list_operators_filtered(
    category: Option<&str>,
) -> Result<Vec<OperatorCatalogEntry>, OpError> {
    let entries = operator_catalog();
    let Some(cat) = category
        .map(str::trim)
        .filter(|c| !c.is_empty() && !c.eq_ignore_ascii_case("all"))
    else {
        return Ok(entries);
    };
    let cat_low = cat.to_ascii_lowercase();
    let filtered: Vec<_> = entries
        .into_iter()
        .filter(|e| e.category == cat_low)
        .collect();
    if filtered.is_empty() {
        let mut cats: BTreeSet<&str> = BTreeSet::new();
        for e in operator_catalog() {
            cats.insert(e.category);
        }
        let avail: Vec<&str> = cats.into_iter().collect();
        let hint = suggest_closest(&cat_low, avail.iter().copied());
        let mut reason = format!(
            "unknown operator category '{cat}' (available: [{}])",
            avail.join(", ")
        );
        if let Some(h) = hint {
            reason.push_str(&format!("; did you mean '{h}'?"));
        }
        return Err(OpError::InvalidParam {
            op: "catalog",
            param: "category",
            reason,
        });
    }
    Ok(filtered)
}

/// Returns a focused JSON Schema (plus referenced sub-definitions) for a single operator or alias.
pub fn operator_schema_for(name: &str) -> Result<Value, OpError> {
    let Some(canonical) = resolve_operator_name(name) else {
        let cat = operator_catalog();
        let mut all_names: Vec<&str> = Vec::with_capacity(cat.len() * 2);
        for entry in &cat {
            all_names.push(entry.op);
            all_names.extend_from_slice(entry.aliases);
        }
        let canon_list: Vec<&str> = cat.iter().map(|e| e.op).collect();
        let mut reason = format!(
            "unknown operator '{name}' (canonical ops: [{}])",
            canon_list.join(", ")
        );
        if let Some(h) = suggest_closest(name, all_names) {
            let resolved_h = resolve_operator_name(h).unwrap_or(h);
            reason.push_str(&format!("; did you mean '{resolved_h}'?"));
        }
        return Err(OpError::InvalidParam {
            op: "schema",
            param: "op",
            reason,
        });
    };

    let full =
        serde_json::to_value(schema_for!(OperatorParams)).map_err(|e| OpError::InvalidParam {
            op: "schema",
            param: "op",
            reason: format!("failed to serialize OperatorParams schema: {e}"),
        })?;
    let one_of =
        full.get("oneOf")
            .and_then(Value::as_array)
            .ok_or_else(|| OpError::InvalidParam {
                op: "schema",
                param: "op",
                reason: "OperatorParams schema does not contain 'oneOf'".to_string(),
            })?;

    let variant_schema = one_of
        .iter()
        .find(|v| {
            v.get("properties")
                .and_then(|p| p.get("op"))
                .and_then(|op| op.get("enum"))
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some(canonical)))
        })
        .cloned()
        .ok_or_else(|| OpError::InvalidParam {
            op: "schema",
            param: "op",
            reason: format!("operator '{canonical}' missing from OperatorParams JSON schema"),
        })?;

    // Collect only `#/definitions/<Key>` entries transitively referenced by this operator variant.
    let all_defs = full.get("definitions").and_then(Value::as_object);
    let mut needed_defs: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(defs) = all_defs {
        let mut stack = vec![&variant_schema];
        while let Some(node) = stack.pop() {
            collect_refs(node, defs, &mut needed_defs, &mut stack);
        }
    }

    let entry = operator_catalog()
        .into_iter()
        .find(|e| e.op == canonical)
        .ok_or_else(|| OpError::InvalidParam {
            op: "schema",
            param: "op",
            reason: format!("operator '{canonical}' missing from catalog"),
        })?;

    Ok(json!({
        "op": entry.op,
        "aliases": entry.aliases,
        "category": entry.category,
        "inputs": entry.inputs,
        "input_roles": entry.input_roles,
        "summary": entry.summary,
        "minimal_example": entry.example,
        "schema": variant_schema,
        "definitions": needed_defs
    }))
}

fn collect_refs<'a>(
    val: &'a Value,
    all_defs: &'a serde_json::Map<String, Value>,
    out: &mut BTreeMap<String, Value>,
    stack: &mut Vec<&'a Value>,
) {
    match val {
        Value::Object(map) => {
            if let Some(r) = map.get("$ref").and_then(Value::as_str)
                && let Some(key) = r.strip_prefix("#/definitions/")
                && !out.contains_key(key)
                && let Some(def_val) = all_defs.get(key)
            {
                out.insert(key.to_string(), def_val.clone());
                stack.push(def_val);
            }
            for v in map.values() {
                collect_refs(v, all_defs, out, stack);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                collect_refs(v, all_defs, out, stack);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn catalog_strictly_matches_operator_params_names_and_counts() {
        let entries = operator_catalog();
        let full = serde_json::to_value(schema_for!(OperatorParams)).unwrap();
        let one_of = full["oneOf"].as_array().unwrap();

        let schema_ops: BTreeSet<&str> = one_of
            .iter()
            .filter_map(|v| {
                v.get("properties")?
                    .get("op")?
                    .get("enum")?
                    .as_array()?
                    .first()?
                    .as_str()
            })
            .collect();

        let mut catalog_ops: BTreeSet<&str> = BTreeSet::new();
        let mut all_names: BTreeSet<&str> = BTreeSet::new();

        for entry in &entries {
            assert!(
                catalog_ops.insert(entry.op),
                "duplicate canonical op '{}' in operator_catalog()",
                entry.op
            );
            assert!(
                all_names.insert(entry.op),
                "op '{}' collides with alias or another op",
                entry.op
            );
            for &alias in entry.aliases {
                assert!(
                    all_names.insert(alias),
                    "alias '{alias}' on '{}' collides with existing name",
                    entry.op
                );
                assert_eq!(resolve_operator_name(alias), Some(entry.op));
            }
            let parsed: OperatorParams = serde_json::from_value(entry.example.clone())
                .unwrap_or_else(|e| panic!("invalid minimal example for '{}': {e}", entry.op));
            assert_eq!(parsed.op_name(), entry.op);
            if entry.inputs == "0" {
                assert!(
                    entry.input_roles.is_empty(),
                    "0-input op '{}' must not declare input_roles",
                    entry.op
                );
            } else {
                assert!(
                    !entry.input_roles.is_empty(),
                    "op '{}' accepts inputs '{}' and must declare input_roles",
                    entry.op,
                    entry.inputs
                );
            }
            let focused = operator_schema_for(entry.op).unwrap();
            assert_eq!(
                focused["input_roles"].as_array().unwrap().len(),
                entry.input_roles.len(),
                "focused schema for '{}' must mirror catalog input_roles",
                entry.op
            );
        }

        assert_eq!(
            entries.len(),
            one_of.len(),
            "catalog vs schema variant count mismatch"
        );
        assert_eq!(
            catalog_ops, schema_ops,
            "catalog vs OperatorParams canonical op name mismatch"
        );
    }
}
