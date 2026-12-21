//! Standard procedural geometry operators for PolyInvoker.

pub mod attrib;
pub mod boolean_sdf;
pub mod catalog;
pub mod colonize_markers;
pub mod curves_modeling;
pub mod deform_mirror;
pub mod error;
pub mod expr;
pub mod generators;
pub mod geometry_driven;
pub mod hard_surface;
pub mod limits;
pub mod loft_thicken;
pub mod modeling;
pub mod noise_measure;
pub mod normals;
pub mod spatial;
pub mod subdiv_blur;
pub mod uv_unwrap;

use polyinvoker_geo::Geometry;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::attrib::{
    AttribCreateParams, AttribPromoteParams, LiteralAttrValue, PromoteMethod, eval_attrib_create,
    eval_attrib_promote,
};
pub use crate::boolean_sdf::{
    BooleanMode, BooleanParams, ClipKeep, ClipParams, FractureRoughnessStyle, SdfRemeshParams,
    VoronoiFractureParams, compute_autosmooth_vertex_normals, eval_boolean, eval_clip,
    eval_sdf_remesh, eval_voronoi_fracture,
};
pub use crate::catalog::{
    OperatorCatalogEntry, list_operators_filtered, operator_catalog, operator_schema_for,
    resolve_operator_name,
};
pub use crate::colonize_markers::{
    MarkerOrientMode, ObstacleMode, PointsToMarkersParams, SpaceColonizationParams,
    eval_points_to_markers, eval_space_colonization,
};
pub use crate::curves_modeling::{
    CurveMode, CurveParams, ExtrudeNormalMode, ExtrudeParams, ResampleParams, RevolveParams,
    ShortestPathParams, SweepParams, build_polyline_geometry, build_polylines_geometry, eval_curve,
    eval_curve_with_input, eval_extrude, eval_extrude_with_holes, eval_resample, eval_revolve,
    eval_shortest_path, eval_sweep,
};
pub use crate::deform_mirror::{
    DeformMode, DeformParams, MirrorAxis, MirrorParams, TaperProfile, eval_deform, eval_mirror,
};
pub use crate::error::{OpError, suggest_closest};
pub use crate::expr::{
    AttribExprParams, GroupByExprParams, eval_attrib_expr, eval_group_by_expr, eval_param_expr,
};
pub use crate::generators::{
    BoxParams, CylinderParams, GridOrientation, GridParams, ImportGlbParams, ImportObjParams,
    SphereKind, SphereParams, eval_box, eval_cylinder, eval_grid, eval_import_glb, eval_import_obj,
    eval_sphere,
};
pub use crate::geometry_driven::{
    ExtractCurvesMode, ExtractCurvesParams, OffsetCurveMode, OffsetCurveParams, OffsetJoinType,
    OrientFrameParams, PlanarFrameAlignment, PlanarObbFrame, SegmentRegionsMode,
    SegmentRegionsParams, canonical_plane_basis, eval_extract_curves, eval_offset_curve,
    eval_orient_frame, eval_segment_regions, fit_planar_frame_obb, fit_planar_frame_with_alignment,
};
pub use crate::hard_surface::{
    BevelParams, ConvexDecompositionParams, UvProjectMode, UvProjectParams, eval_bevel,
    eval_convex_decomposition, eval_uv_project,
};
pub use crate::loft_thicken::{
    LoftInterpolation, LoftParams, ThickenParams, eval_loft, eval_thicken,
};
pub use crate::modeling::{
    BlastParams, DuplicateParams, FuseParams, GroupByBoundsParams, GroupCombineMode,
    GroupCombineParams, MergeParams, TransformAlign, TransformParams, TriangulateParams,
    eval_blast, eval_duplicate, eval_fuse, eval_group_by_bounds, eval_group_combine, eval_merge,
    eval_merge_with_params, eval_transform, eval_triangulate,
};
pub use crate::noise_measure::{
    AttribNoiseParams, FloatOrVec3, MeasureParams, NoiseType, eval_attrib_noise, eval_measure,
};
pub use crate::normals::{NormalsMode, NormalsParams, eval_normals};
pub use crate::spatial::{
    AttribFalloffParams, AttribOcclusionParams, CopyToPointsParams, FalloffBlendMode,
    RayProjectParams, ScatterParams, SurfaceSampleParams, eval_attrib_falloff,
    eval_attrib_occlusion, eval_copy_to_points, eval_ray_project, eval_scatter,
    eval_surface_sample,
};
pub use crate::subdiv_blur::{
    AttribBlurParams, SubdivideMode, SubdivideParams, eval_attrib_blur, eval_subdivide,
};
pub use crate::uv_unwrap::{UvUnwrapMethod, UvUnwrapParams, eval_uv_unwrap};

/// Parameters for invoking a reusable parameterized subgraph module (`op = "subgraph"`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubgraphParams {
    /// Relative or absolute path to an external `.toml` or `.json` `SubgraphDef` module file.
    #[serde(default)]
    pub path: Option<String>,
    /// Name of an inline subgraph defined under `[subgraphs.<name>]` in the same `GraphIr`.
    #[serde(default)]
    pub subgraph: Option<String>,
    /// Named parameter overrides substituting `$param` / `${param}` inside the subgraph.
    #[serde(default)]
    pub args: std::collections::BTreeMap<String, serde_json::Value>,
}

fn default_for_each_piece_attrib() -> String {
    "region_id".to_string()
}

fn default_for_each_max_pieces() -> u32 {
    256
}

fn default_for_each_true() -> bool {
    true
}

/// Fault-handling policy when an individual piece subgraph fails inside `for_each`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ForEachErrorPolicy {
    /// Fail the entire `for_each` node immediately with detailed piece diagnostics (default).
    #[default]
    Abort,
    /// Skip failing pieces, keep all healthy pieces, and record `@for_each_skipped_count` / `@for_each_skipped_ids` on Detail.
    Skip,
}

/// Behavior when `for_each` selects 0 eligible pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ForEachEmptyPolicy {
    /// Return empty geometry (or unselected primitives if `keep_unselected = true`) with Detail telemetry (`@for_each_piece_count = 0`, `@for_each_empty_node`) so Inspector emits a `no_eligible_regions` warning (default).
    #[default]
    Empty,
    /// Fail the `for_each` node immediately with a `no_eligible_regions` diagnostic error.
    Error,
}

/// Parameters for per-piece / per-region subgraph iteration (`op = "for_each"`, aliases: `for_each_piece`, `map_pieces`, `apply_per_region`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForEachParams {
    /// Relative or absolute path to an external `.toml` or `.json` `SubgraphDef` module file.
    #[serde(default)]
    pub path: Option<String>,
    /// Name of an inline subgraph defined under `[subgraphs.<name>]` in the same `GraphIr`.
    #[serde(default)]
    pub subgraph: Option<String>,
    /// Named parameter overrides passed to the subgraph on each piece iteration.
    #[serde(default)]
    pub args: std::collections::BTreeMap<String, serde_json::Value>,
    /// Primitive attribute name partitioning input 0 into independent pieces (`default = "region_id"`; supports `I32`, `String`, or `"__prim"` for 1 piece per primitive; negative `I32` values are skipped).
    #[serde(default = "default_for_each_piece_attrib")]
    pub piece_attrib: String,
    /// Optional `Primitive` group restricting which elements participate in iteration.
    #[serde(default)]
    pub group: Option<String>,
    /// When `true`, automatically aligns each planar piece into canonical local OBB space (`+X = u`, `+Y = normal`, `+Z = v`, centered at origin) before invoking the subgraph and transforms the output back into the piece's world pose.
    #[serde(default)]
    pub align_to_local_frame: bool,
    /// In-plane axis alignment when fitting or validating local planar frames (`world_up` keeps `+X` horizontal on walls/gables (default); `longest_edge` aligns `+X` along the longer OBB side).
    #[serde(default)]
    pub frame_alignment: PlanarFrameAlignment,
    /// When `true`, merges unmodified/unselected primitives from input 0 alongside the iterated outputs.
    #[serde(default)]
    pub keep_unselected: bool,
    /// Safety cap on the number of pieces processed (`default = 256`, hard limit `1024`).
    #[serde(default = "default_for_each_max_pieces")]
    pub max_pieces: u32,
    /// Stamp `@for_each_index` (`I32`) onto each iterated output piece's primitives (`default = true`).
    #[serde(default = "default_for_each_true")]
    pub tag_piece_index: bool,
    /// Per-piece error handling policy (`abort` (default) or `skip` faulty pieces with Detail telemetry).
    #[serde(default)]
    pub on_error: ForEachErrorPolicy,
    /// Behavior when 0 pieces match (`empty` (default; writes `@for_each_empty_node` Detail telemetry) or `error`).
    #[serde(default)]
    pub on_empty: ForEachEmptyPolicy,
}

impl Default for ForEachParams {
    fn default() -> Self {
        Self {
            path: None,
            subgraph: None,
            args: std::collections::BTreeMap::new(),
            piece_attrib: default_for_each_piece_attrib(),
            group: None,
            align_to_local_frame: false,
            frame_alignment: PlanarFrameAlignment::WorldUp,
            keep_unselected: false,
            max_pieces: default_for_each_max_pieces(),
            tag_piece_index: true,
            on_error: ForEachErrorPolicy::Abort,
            on_empty: ForEachEmptyPolicy::Empty,
        }
    }
}

/// Single-source-of-truth operator tagged union (drives TOML/JSON Graph IR and MCP JSON Schema).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OperatorParams {
    /// Create a welded watertight 3D box centered at `center` with `size` and `divisions`.
    Box(BoxParams),
    /// Create an open subdivided planar grid mesh.
    Grid(GridParams),
    /// Create a watertight UV sphere or icosphere.
    Sphere(SphereParams),
    /// Create a watertight capped cylinder or truncated cone (`alias: tube`).
    #[serde(alias = "tube")]
    Cylinder(CylinderParams),
    /// Load a `.glb` asset with Meshopt/quantization decoding and node filtering.
    ImportGlb(ImportGlbParams),
    /// Load a Wavefront `.obj` mesh or control curve asset with optional vertex welding.
    ImportObj(ImportObjParams),
    /// Translate, rotate, scale, or pivot-transform whole geometry or a target group.
    Transform(TransformParams),
    /// Combine two or more geometries into a single attribute-consistent mesh.
    Merge(MergeParams),
    /// Select points, vertices, or primitives inside an axis-aligned 3D bounding box (`aliases: select_by_bounds, select_box`).
    #[serde(alias = "select_by_bounds", alias = "select_box")]
    GroupByBounds(GroupByBoundsParams),
    /// Convert arbitrary polygons (quads/n-gons) cleanly into triangles.
    Triangulate(TriangulateParams),
    /// Weld nearby points within `distance` and clean collapsed polygons.
    Fuse(FuseParams),
    /// Delete or isolate (`keep_selected = true`) elements by group or expression (`aliases: delete, filter`).
    #[serde(alias = "delete", alias = "filter")]
    Blast(BlastParams),
    /// Combine two existing groups with boolean set algebra (`union`, `intersect`, `subtract`, `invert`) (`alias: select_combine`).
    #[serde(alias = "select_combine")]
    GroupCombine(GroupCombineParams),
    /// Create linear, fitted (`total_translate`), radial ring (`radial_total_deg`), or spiral arrays (`alias: array`).
    #[serde(alias = "array")]
    Duplicate(DuplicateParams),
    /// Set or create a uniform typed attribute on points, vertices, primitives, or detail (`aliases: set_attribute, tag`).
    #[serde(alias = "set_attribute", alias = "tag")]
    AttribCreate(AttribCreateParams),
    /// Transfer or aggregate an attribute between domains (`point` <-> `primitive` / `vertex` / `detail`) (`aliases: transfer_attribute, promote_attribute`).
    #[serde(alias = "transfer_attribute", alias = "promote_attribute")]
    AttribPromote(AttribPromoteParams),
    /// Compute or modify geometry positions, normals, colors, and custom attributes via math expressions (`aliases: compute_attribute, math, wrangle`).
    #[serde(alias = "compute_attribute", alias = "math", alias = "wrangle")]
    AttribExpr(AttribExprParams),
    /// Select points, vertices, or primitives matching a boolean attribute/spatial expression (`aliases: select_by_expr, select`).
    #[serde(alias = "select_by_expr", alias = "select")]
    GroupByExpr(GroupByExprParams),
    /// Displace or modulate attributes using deterministic FBM/Simplex procedural noise (`aliases: displace_noise, noise`).
    #[serde(alias = "displace_noise", alias = "noise")]
    AttribNoise(AttribNoiseParams),
    /// Compute element measurements (`area`, `perimeter`, and signed dihedral `curvature`) into primitive/point attributes.
    Measure(MeasureParams),
    /// Build straight, spline, or hanging catenary curves from control points or input anchors (`aliases: line, path`).
    #[serde(alias = "line", alias = "path")]
    Curve(CurveParams),
    /// Resample polylines to uniform segment count or arc length, emitting `@curveu` and `@tangent`.
    Resample(ResampleParams),
    /// Extrude selected polygon faces along normals or custom directions with inset and multi-division segments.
    Extrude(ExtrudeParams),
    /// Sweep a cross-section (or procedural circle/polygon) along backbone curves with adaptive radius & twist.
    Sweep(SweepParams),
    /// Revolve (lathe) a 2D/3D profile curve around an axis to produce watertight columns, vessels, domes, or hollow shells (`alias: lathe`).
    #[serde(alias = "lathe")]
    Revolve(RevolveParams),
    /// Loft (skin) across 2+ heterogeneous profile curves or bridge open polygon boundary loops / face patches into a smooth watertight mesh (`aliases: skin, bridge`).
    #[serde(alias = "skin", alias = "bridge")]
    Loft(LoftParams),
    /// Find shortest geodesic/weighted path(s) along an input surface mesh between waypoints or groups.
    ShortestPath(ShortestPathParams),
    /// Distribute quasi-uniform points across surface triangles with optional jitter and `@pscale` range.
    Scatter(ScatterParams),
    /// Project points along rays or surface normals onto a target mesh surface via BVH.
    RayProject(RayProjectParams),
    /// Query closest point, surface normal, distance, and transfer arbitrary attributes/groups from a target surface (`aliases: attrib_transfer, closest_point`).
    #[serde(alias = "attrib_transfer", alias = "closest_point")]
    SurfaceSample(SurfaceSampleParams),
    /// Segment connected shells (`@part_id`) or coplanar flat regions (`@region_id`, 2D OBB `@region_size`, `@region_orient`) (`aliases: connectivity, planar_regions`).
    #[serde(alias = "connectivity", alias = "planar_regions")]
    SegmentRegions(SegmentRegionsParams),
    /// Extract ordered polyline curves from mesh open boundaries, group/region borders, material seams, sharp creases, or planar cross-sections (`aliases: boundary_curves, feature_edges`).
    #[serde(alias = "boundary_curves", alias = "feature_edges")]
    ExtractCurves(ExtractCurvesParams),
    /// Compute deterministic orthonormal local frames (`@tangent`, `@N`, `@bitangent`, `@orient`) plus curve straight-run & corner analysis (`@turn_angle`, `@run_id`, `@run_length`) (`aliases: polyframe, local_frame`).
    #[serde(alias = "polyframe", alias = "local_frame")]
    OrientFrame(OrientFrameParams),
    /// Offset coplanar closed curves inward/outward or run 2D planar boolean clipping (`union`, `difference`, `intersect`) via pure-Rust Clipper2 (`aliases: inset_curve, poly_offset_2d`).
    #[serde(alias = "inset_curve", alias = "poly_offset_2d")]
    OffsetCurve(OffsetCurveParams),
    /// Bake ambient occlusion, sky exposure, and context contact distance into `@ao`, `@sky_occlusion`, `@contact_dist` (`aliases: bake_ao, compute_ao, occlusion`).
    #[serde(alias = "bake_ao", alias = "compute_ao", alias = "occlusion")]
    AttribOcclusion(AttribOcclusionParams),
    /// Blend a semantic proximity distance-falloff mask (`set`, `add`, `subtract`, `max`, `min`, `multiply`) from a mesh, curve, point anchor, or group (`aliases: attrib_proximity, proximity_mask, semantic_mask`).
    #[serde(
        alias = "attrib_proximity",
        alias = "proximity_mask",
        alias = "semantic_mask"
    )]
    AttribFalloff(AttribFalloffParams),
    /// Place or hardware-instance one or more prototype meshes onto target points (`aliases: instance_on_points, scatter_copy`).
    #[serde(alias = "instance_on_points", alias = "scatter_copy")]
    CopyToPoints(CopyToPointsParams),
    /// Smooth point or primitive attributes across mesh connectivity (`alias: smooth_attribute`).
    #[serde(alias = "smooth_attribute")]
    AttribBlur(AttribBlurParams),
    /// Apply Catmull-Clark or linear subdivision surfaces.
    Subdivide(SubdivideParams),
    /// Recompute Face-Weighted (FWN), angle-weighted, smooth, or flat normals with dihedral creases & optional winding reversal (`aliases: autosmooth, facet, cusp_normals`).
    #[serde(alias = "autosmooth", alias = "facet", alias = "cusp_normals")]
    Normals(NormalsParams),
    /// Apply spatial nonlinear deformation (`bend`, `twist`, `taper`, `bulge`, `shear`) or 2-input `curve` spline-wrap with Jacobian normal & instance transport (`aliases: spatial_deform, curve_deform, spline_deform`).
    #[serde(
        alias = "spatial_deform",
        alias = "curve_deform",
        alias = "spline_deform"
    )]
    Deform(DeformParams),
    /// Slice across a symmetry plane, reflect with outward-CCW winding flip, and weld the centerline seam into a watertight manifold (`alias: symmetry`).
    #[serde(alias = "symmetry")]
    Mirror(MirrorParams),
    /// Chamfer or round sharp polygon edges/faces with configurable profile segments.
    Bevel(BevelParams),
    /// Thicken open polygon sheets into watertight 2-manifold thin-walled shells with miter-angle compensation (`aliases: solidify, shell`).
    #[serde(alias = "solidify", alias = "shell")]
    Thicken(ThickenParams),
    /// Generate planar, box, triplanar, cylindrical, or spherical `@uv` texture coordinates.
    UvProject(UvProjectParams),
    /// Automatically unwrap non-overlapping `[0, 1]^2` UV or lightmap (`uv2`) atlases with MaxRects packing (`aliases: unwrap_uv, auto_uv, uv_atlas, lightmap_uv`).
    #[serde(
        alias = "unwrap_uv",
        alias = "auto_uv",
        alias = "uv_atlas",
        alias = "lightmap_uv"
    )]
    UvUnwrap(UvUnwrapParams),
    /// Decompose a complex concave mesh into engine-ready watertight convex collision hulls (`aliases: colliders, vhacd`).
    #[serde(alias = "colliders", alias = "vhacd")]
    ConvexDecomposition(ConvexDecompositionParams),
    /// Perform exact manifold CSG `union`, `subtract`, or `intersect` with face group & material provenance.
    Boolean(BooleanParams),
    /// Slice watertight geometry cleanly across an arbitrary plane (with optional noise & cap seam).
    Clip(ClipParams),
    /// Fracture watertight geometry into capped Voronoi shards with optional interior detail tagging (`aliases: fracture, shatter`).
    #[serde(alias = "fracture", alias = "shatter")]
    VoronoiFracture(VoronoiFractureParams),
    /// Voxelize & remesh watertight manifold unions into organic smoothed geometry (`alias: voxel_remesh`).
    #[serde(alias = "voxel_remesh")]
    SdfRemesh(SdfRemeshParams),
    /// Grow organic branching vines, roots, or tree skeletons toward attractors while wrapping obstacles.
    SpaceColonization(SpaceColonizationParams),
    /// Tag points as empty named engine/gameplay locator transforms on `.glb`/`.usda` export (`aliases: markers, anchors`).
    #[serde(alias = "markers", alias = "anchors")]
    PointsToMarkers(PointsToMarkersParams),
    /// Invoke a reusable parameterized `.toml`/`.json` kit or inline subgraph with `$param` overrides (`aliases: kit, macro`).
    #[serde(alias = "kit", alias = "macro")]
    Subgraph(SubgraphParams),
    /// Partition input 0 by `piece_attrib` (`@region_id`, `@part_id`, `@piece_id`, or `"__prim"`), execute a subgraph independently per piece (with optional local OBB frame alignment & cached parallel evaluation), and merge the results (`aliases: for_each_piece, map_pieces, apply_per_region`).
    #[serde(
        alias = "for_each_piece",
        alias = "map_pieces",
        alias = "apply_per_region"
    )]
    ForEach(ForEachParams),
}

impl OperatorParams {
    pub fn op_name(&self) -> &'static str {
        match self {
            Self::Box(_) => "box",
            Self::Grid(_) => "grid",
            Self::Sphere(_) => "sphere",
            Self::Cylinder(_) => "cylinder",
            Self::ImportGlb(_) => "import_glb",
            Self::ImportObj(_) => "import_obj",
            Self::Transform(_) => "transform",
            Self::Merge(_) => "merge",
            Self::GroupByBounds(_) => "group_by_bounds",
            Self::Triangulate(_) => "triangulate",
            Self::Fuse(_) => "fuse",
            Self::Blast(_) => "blast",
            Self::GroupCombine(_) => "group_combine",
            Self::Duplicate(_) => "duplicate",
            Self::AttribCreate(_) => "attrib_create",
            Self::AttribPromote(_) => "attrib_promote",
            Self::AttribExpr(_) => "attrib_expr",
            Self::GroupByExpr(_) => "group_by_expr",
            Self::AttribNoise(_) => "attrib_noise",
            Self::Measure(_) => "measure",
            Self::Curve(_) => "curve",
            Self::Resample(_) => "resample",
            Self::Extrude(_) => "extrude",
            Self::Sweep(_) => "sweep",
            Self::Revolve(_) => "revolve",
            Self::Loft(_) => "loft",
            Self::ShortestPath(_) => "shortest_path",
            Self::Scatter(_) => "scatter",
            Self::RayProject(_) => "ray_project",
            Self::SurfaceSample(_) => "surface_sample",
            Self::SegmentRegions(_) => "segment_regions",
            Self::ExtractCurves(_) => "extract_curves",
            Self::OrientFrame(_) => "orient_frame",
            Self::OffsetCurve(_) => "offset_curve",
            Self::AttribOcclusion(_) => "attrib_occlusion",
            Self::AttribFalloff(_) => "attrib_falloff",
            Self::CopyToPoints(_) => "copy_to_points",
            Self::AttribBlur(_) => "attrib_blur",
            Self::Subdivide(_) => "subdivide",
            Self::Normals(_) => "normals",
            Self::Deform(_) => "deform",
            Self::Mirror(_) => "mirror",
            Self::Bevel(_) => "bevel",
            Self::Thicken(_) => "thicken",
            Self::UvProject(_) => "uv_project",
            Self::UvUnwrap(_) => "uv_unwrap",
            Self::ConvexDecomposition(_) => "convex_decomposition",
            Self::Boolean(_) => "boolean",
            Self::Clip(_) => "clip",
            Self::VoronoiFracture(_) => "voronoi_fracture",
            Self::SdfRemesh(_) => "sdf_remesh",
            Self::SpaceColonization(_) => "space_colonization",
            Self::PointsToMarkers(_) => "points_to_markers",
            Self::Subgraph(_) => "subgraph",
            Self::ForEach(_) => "for_each",
        }
    }

    /// Generates canonical JSON bytes of this operator's parameters for deterministic SHA-256 caching.
    pub fn canonical_json_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("OperatorParams must always serialize to JSON")
    }
}

/// Evaluates an [`OperatorParams`] node given its upstream input geometries.
pub fn execute_op(params: &OperatorParams, inputs: &[&Geometry]) -> Result<Geometry, OpError> {
    let require_zero = |op: &'static str| -> Result<(), OpError> {
        if !inputs.is_empty() {
            return Err(OpError::InputCountMismatch {
                op,
                expected: "0",
                actual: inputs.len(),
            });
        }
        Ok(())
    };
    let require_one = |op: &'static str| -> Result<&Geometry, OpError> {
        if inputs.len() != 1 {
            return Err(OpError::InputCountMismatch {
                op,
                expected: "1",
                actual: inputs.len(),
            });
        }
        Ok(inputs[0])
    };

    match params {
        OperatorParams::Box(p) => {
            require_zero("box")?;
            eval_box(p)
        }
        OperatorParams::Grid(p) => {
            require_zero("grid")?;
            eval_grid(p)
        }
        OperatorParams::Sphere(p) => {
            require_zero("sphere")?;
            eval_sphere(p)
        }
        OperatorParams::Cylinder(p) => {
            require_zero("cylinder")?;
            eval_cylinder(p)
        }
        OperatorParams::ImportGlb(p) => {
            require_zero("import_glb")?;
            eval_import_glb(p)
        }
        OperatorParams::ImportObj(p) => {
            require_zero("import_obj")?;
            eval_import_obj(p)
        }
        OperatorParams::Transform(p) => {
            let input = require_one("transform")?;
            eval_transform(input, p)
        }
        OperatorParams::Merge(p) => eval_merge_with_params(inputs, p),
        OperatorParams::GroupByBounds(p) => {
            let input = require_one("group_by_bounds")?;
            eval_group_by_bounds(input, p)
        }
        OperatorParams::Triangulate(_) => {
            let input = require_one("triangulate")?;
            eval_triangulate(input)
        }
        OperatorParams::Fuse(p) => {
            let input = require_one("fuse")?;
            eval_fuse(input, p)
        }
        OperatorParams::Blast(p) => {
            let input = require_one("blast")?;
            eval_blast(input, p)
        }
        OperatorParams::GroupCombine(p) => {
            let input = require_one("group_combine")?;
            eval_group_combine(input, p)
        }
        OperatorParams::Duplicate(p) => {
            let input = require_one("duplicate")?;
            eval_duplicate(input, p)
        }
        OperatorParams::AttribCreate(p) => {
            let input = require_one("attrib_create")?;
            eval_attrib_create(input, p)
        }
        OperatorParams::AttribPromote(p) => {
            let input = require_one("attrib_promote")?;
            eval_attrib_promote(input, p)
        }
        OperatorParams::AttribExpr(p) => {
            let input = require_one("attrib_expr")?;
            eval_attrib_expr(input, p)
        }
        OperatorParams::GroupByExpr(p) => {
            let input = require_one("group_by_expr")?;
            eval_group_by_expr(input, p)
        }
        OperatorParams::AttribNoise(p) => {
            let input = require_one("attrib_noise")?;
            eval_attrib_noise(input, p)
        }
        OperatorParams::Measure(p) => {
            let input = require_one("measure")?;
            eval_measure(input, p)
        }
        OperatorParams::Curve(p) => {
            if inputs.len() > 1 {
                return Err(OpError::InputCountMismatch {
                    op: "curve",
                    expected: "0 or 1",
                    actual: inputs.len(),
                });
            }
            eval_curve_with_input(inputs.first().copied(), p)
        }
        OperatorParams::Resample(p) => {
            let input = require_one("resample")?;
            eval_resample(input, p)
        }
        OperatorParams::Extrude(p) => eval_extrude_with_holes(inputs, p),
        OperatorParams::Sweep(p) => {
            if inputs.is_empty() || inputs.len() > 2 {
                return Err(OpError::InputCountMismatch {
                    op: "sweep",
                    expected: "1 or 2",
                    actual: inputs.len(),
                });
            }
            eval_sweep(inputs[0], inputs.get(1).copied(), p)
        }
        OperatorParams::Revolve(p) => {
            let input = require_one("revolve")?;
            eval_revolve(input, p)
        }
        OperatorParams::Loft(p) => eval_loft(inputs, p),
        OperatorParams::ShortestPath(p) => {
            let input = require_one("shortest_path")?;
            eval_shortest_path(input, p)
        }
        OperatorParams::Scatter(p) => {
            let input = require_one("scatter")?;
            eval_scatter(input, p)
        }
        OperatorParams::RayProject(p) => {
            if inputs.len() != 2 {
                return Err(OpError::InputCountMismatch {
                    op: "ray_project",
                    expected: "2 (source, target_surface)",
                    actual: inputs.len(),
                });
            }
            eval_ray_project(inputs[0], inputs[1], p)
        }
        OperatorParams::SurfaceSample(p) => {
            if inputs.len() != 2 {
                return Err(OpError::InputCountMismatch {
                    op: "surface_sample",
                    expected: "2 (source, target_surface)",
                    actual: inputs.len(),
                });
            }
            eval_surface_sample(inputs[0], inputs[1], p)
        }
        OperatorParams::SegmentRegions(p) => {
            let input = require_one("segment_regions")?;
            eval_segment_regions(input, p)
        }
        OperatorParams::ExtractCurves(p) => {
            let input = require_one("extract_curves")?;
            eval_extract_curves(input, p)
        }
        OperatorParams::OrientFrame(p) => {
            let input = require_one("orient_frame")?;
            eval_orient_frame(input, p)
        }
        OperatorParams::OffsetCurve(p) => eval_offset_curve(inputs, p),
        OperatorParams::AttribOcclusion(p) => eval_attrib_occlusion(inputs, p),
        OperatorParams::AttribFalloff(p) => eval_attrib_falloff(inputs, p),
        OperatorParams::CopyToPoints(p) => eval_copy_to_points(inputs, p),
        OperatorParams::AttribBlur(p) => {
            let input = require_one("attrib_blur")?;
            eval_attrib_blur(input, p)
        }
        OperatorParams::Subdivide(p) => {
            let input = require_one("subdivide")?;
            eval_subdivide(input, p)
        }
        OperatorParams::Normals(p) => {
            let input = require_one("normals")?;
            eval_normals(input, p)
        }
        OperatorParams::Deform(p) => eval_deform(inputs, p),
        OperatorParams::Mirror(p) => {
            let input = require_one("mirror")?;
            eval_mirror(input, p)
        }
        OperatorParams::Bevel(p) => {
            let input = require_one("bevel")?;
            eval_bevel(input, p)
        }
        OperatorParams::Thicken(p) => {
            let input = require_one("thicken")?;
            eval_thicken(input, p)
        }
        OperatorParams::UvProject(p) => {
            let input = require_one("uv_project")?;
            eval_uv_project(input, p)
        }
        OperatorParams::UvUnwrap(p) => {
            let input = require_one("uv_unwrap")?;
            eval_uv_unwrap(input, p)
        }
        OperatorParams::ConvexDecomposition(p) => {
            let input = require_one("convex_decomposition")?;
            eval_convex_decomposition(input, p)
        }
        OperatorParams::Boolean(p) => eval_boolean(inputs, p),
        OperatorParams::Clip(p) => {
            let input = require_one("clip")?;
            eval_clip(input, p)
        }
        OperatorParams::VoronoiFracture(p) => eval_voronoi_fracture(inputs, p),
        OperatorParams::SdfRemesh(p) => eval_sdf_remesh(inputs, p),
        OperatorParams::SpaceColonization(p) => eval_space_colonization(inputs, p),
        OperatorParams::PointsToMarkers(p) => {
            let input = require_one("points_to_markers")?;
            eval_points_to_markers(input, p)
        }
        OperatorParams::Subgraph(_) => Err(OpError::InvalidParam {
            op: "subgraph",
            param: "subgraph",
            reason: "subgraph macro nodes must be expanded via GraphIr::expand_subgraphs / DagEngine prior to execution".to_string(),
        }),
        OperatorParams::ForEach(_) => Err(OpError::InvalidParam {
            op: "for_each",
            param: "subgraph",
            reason: "for_each nodes must be evaluated via polyinvoker_dag::DagEngine".to_string(),
        }),
    }
}
