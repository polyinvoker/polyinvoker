//! Deterministic geometry telemetry (`GeoReport`), topology diagnostics, assertions, and headless 4-view PNG snapshots.

pub mod assertions;
pub mod blind_clay;
pub mod diff;
pub mod error;
pub mod render;

use std::collections::{BTreeMap, HashMap, HashSet};

use glam::{Vec2, Vec3};
use parry3d::math::Vector as PVec;
use parry3d::query::{PointQuery, Ray, RayCast};
use parry3d::shape::TriMesh;
use polyinvoker_geo::{
    Aabb, AttributeColumn, AttributeDomain, AttributeType, ContentHash, Geometry, PrimKind,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::assertions::{eval_single_assertion, eval_single_assertion_with_geo};
pub use crate::blind_clay::normalize_for_double_blind_clay;
pub use crate::diff::{GroupDiffEntry, NodeDiffReport, compare_geometries};
pub use crate::error::InspectError;
pub use crate::render::{
    RenderColorMode, RenderOptions, RenderViewPreset, render_quad_sheet_png,
    render_quad_sheet_to_file,
};

#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms_since(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InspectionProfile {
    /// Backward-compatible v0.1/v0.2 defaults (10 mm contact, 5 mm ground, 5e-10 m^2 min triangle area).
    #[default]
    #[serde(alias = "default")]
    Standard,
    /// Scale-adaptive tolerances derived automatically from the geometry bounding-box diagonal.
    Auto,
    /// Architectural / environment prop scale (10 mm contact, 5 mm ground, 5e-10 m^2 min triangle area).
    #[serde(alias = "arch")]
    Architectural,
    /// Precision mechanical / industrial scale (0.5 mm contact, 0.5 mm ground, 1e-12 m^2 min triangle area).
    #[serde(alias = "mech", alias = "precision")]
    Mechanical,
    /// Watchmaking / miniature scale (0.15 mm contact, 0.2 mm ground, 1e-13 m^2 min triangle area).
    #[serde(alias = "micro", alias = "watch")]
    Miniature,
}

impl InspectionProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Auto => "auto",
            Self::Architectural => "architectural",
            Self::Mechanical => "mechanical",
            Self::Miniature => "miniature",
        }
    }
}

impl std::str::FromStr for InspectionProfile {
    type Err = InspectError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standard" | "default" => Ok(Self::Standard),
            "auto" => Ok(Self::Auto),
            "architectural" | "arch" => Ok(Self::Architectural),
            "mechanical" | "mech" | "precision" => Ok(Self::Mechanical),
            "miniature" | "micro" | "watch" => Ok(Self::Miniature),
            other => Err(InspectError::InvalidInspectionOption(format!(
                "unknown inspection profile '{other}'; expected standard|auto|architectural|mechanical|miniature"
            ))),
        }
    }
}

/// Depth of geometry inspection performed when building a [`GeoReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InspectionLevel {
    /// Skip heavy topology, BVH floating, UV, attribute stats, and craft hints (counts/bounds/NaN only).
    #[serde(alias = "off")]
    None,
    /// Fast O(V+F) manifold/watertight/degenerate checks; skips BVH floating, coplanar, UV, and attribute stats.
    #[serde(alias = "quick")]
    Fast,
    /// Full topology, BVH floating components, UV stats, and craft hints; skips full attribute field scans.
    #[serde(alias = "normal")]
    Standard,
    /// Complete geometry telemetry including attribute distribution statistics (default).
    #[default]
    #[serde(alias = "all")]
    Full,
}

impl InspectionLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }

    pub fn rank(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Fast => 1,
            Self::Standard => 2,
            Self::Full => 3,
        }
    }

    pub fn at_least(self, min: Self) -> Self {
        if self.rank() >= min.rank() { self } else { min }
    }
}

/// Promotes `options` monotonically so every metric referenced by `assertions` is actually computed
/// (preventing `UnknownMetric` crashes on `attrib.*` and false-passes/false-rollbacks at `none`/`fast`).
pub fn effective_options_for_assertions(
    options: &InspectionOptions,
    assertions: &[String],
) -> InspectionOptions {
    let mut effective = options.clone();
    for expr in assertions {
        for metric in crate::assertions::referenced_metrics(expr) {
            match metric.as_str() {
                "is_manifold"
                | "topology_health.is_manifold"
                | "is_watertight"
                | "topology_health.is_watertight"
                | "connected_components"
                | "topology_health.connected_components"
                | "degenerate_faces"
                | "topology_health.degenerate_faces"
                | "non_manifold_edges"
                | "topology_health.non_manifold_edges"
                | "non_manifold_vertices"
                | "topology_health.non_manifold_vertices"
                | "boundary_edges"
                | "topology_health.boundary_edges" => {
                    effective.level = effective.level.at_least(InspectionLevel::Fast);
                }
                "floating_components"
                | "topology_health.floating_components"
                | "waived_floating_components"
                | "topology_health.waived_floating_components"
                | "assembly_checks_skipped"
                | "topology_health.assembly_checks_skipped" => {
                    effective.level = effective.level.at_least(InspectionLevel::Standard);
                }
                "intersecting_pairs"
                | "topology_health.intersecting_pairs"
                | "waived_intersecting_pairs"
                | "topology_health.waived_intersecting_pairs"
                | "intersections_truncated"
                | "topology_health.intersections_truncated"
                | "waived_intersections_truncated"
                | "topology_health.waived_intersections_truncated" => {
                    effective.level = effective.level.at_least(InspectionLevel::Standard);
                    effective.detect_intersections = true;
                }
                m if m.starts_with("uv.") || m.starts_with("uv_stats.") => {
                    effective.level = effective.level.at_least(InspectionLevel::Standard);
                }
                m if m.starts_with("attrib.")
                    || m.starts_with("attribute.")
                    || m.starts_with("attribute_stats.")
                    || m.starts_with("detail.") =>
                {
                    effective.level = effective.level.at_least(InspectionLevel::Full);
                }
                _ => {}
            }
        }
    }
    effective
}

impl std::str::FromStr for InspectionLevel {
    type Err = InspectError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "fast" | "quick" => Ok(Self::Fast),
            "standard" | "normal" => Ok(Self::Standard),
            "full" | "all" => Ok(Self::Full),
            other => Err(InspectError::InvalidInspectionOption(format!(
                "unknown inspection level '{other}'; expected none|fast|standard|full"
            ))),
        }
    }
}

/// Configurable scale-aware inspection policy accepted by CLI, TOML `[inspection]`, and MCP.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InspectionOptions {
    #[serde(default)]
    pub profile: InspectionProfile,
    #[serde(default)]
    pub level: InspectionLevel,
    /// Assembly contact tolerance in meters (components within this distance count as connected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_tolerance: Option<f32>,
    /// Ground-seating tolerance in meters around `Y = 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_tolerance: Option<f32>,
    /// Minimum non-degenerate polygon area in square meters (`m^2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_triangle_area: Option<f32>,
    /// Enable BVH inter-component mesh intersection detection (`intersecting_pairs`).
    #[serde(default)]
    pub detect_intersections: bool,
    /// Optional surgical pairwise intersection waivers: each `[tag_a, tag_b]` waives intersections
    /// ONLY between components matching `tag_a` (group/material/part tag) and components matching `tag_b`,
    /// preserving full intersection checks against every other component in the assembly.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow_intersect_pairs: Vec<[String; 2]>,
}

/// Effective resolved inspection thresholds recorded inside [`GeoReport::inspection`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedInspectionOptions {
    pub profile: InspectionProfile,
    pub level: InspectionLevel,
    pub contact_tolerance: f32,
    pub ground_tolerance: f32,
    pub min_triangle_area: f32,
    #[serde(default)]
    pub detect_intersections: bool,
}

/// Hashable canonical key for caching [`GeoReport`] values per `(ContentHash, InspectionOptions)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InspectionCacheKey {
    profile: InspectionProfile,
    level: InspectionLevel,
    contact_tolerance: Option<u32>,
    ground_tolerance: Option<u32>,
    min_triangle_area: Option<u32>,
    detect_intersections: bool,
    allow_intersect_pairs: Vec<(String, String)>,
}

fn canon_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

impl InspectionOptions {
    pub fn is_default(&self) -> bool {
        self.profile == InspectionProfile::Standard
            && self.level == InspectionLevel::Full
            && self.contact_tolerance.is_none()
            && self.ground_tolerance.is_none()
            && self.min_triangle_area.is_none()
            && !self.detect_intersections
            && self.allow_intersect_pairs.is_empty()
    }

    pub fn validate(&self) -> Result<(), InspectError> {
        if let Some(v) = self.contact_tolerance
            && (!v.is_finite() || v < 0.0)
        {
            return Err(InspectError::InvalidInspectionOption(format!(
                "contact_tolerance must be finite and >= 0 (got {v})"
            )));
        }
        if let Some(v) = self.ground_tolerance
            && (!v.is_finite() || v < 0.0)
        {
            return Err(InspectError::InvalidInspectionOption(format!(
                "ground_tolerance must be finite and >= 0 (got {v})"
            )));
        }
        if let Some(v) = self.min_triangle_area
            && (!v.is_finite() || v < 0.0)
        {
            return Err(InspectError::InvalidInspectionOption(format!(
                "min_triangle_area must be finite and >= 0 (got {v})"
            )));
        }
        for pair in &self.allow_intersect_pairs {
            if pair[0].trim().is_empty() || pair[1].trim().is_empty() {
                return Err(InspectError::InvalidInspectionOption(
                    "allow_intersect_pairs entries must contain two non-empty group/tag names"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }

    pub fn cache_key(&self) -> InspectionCacheKey {
        let mut pairs: Vec<(String, String)> = self
            .allow_intersect_pairs
            .iter()
            .map(|[a, b]| {
                let ta = a.trim().to_string();
                let tb = b.trim().to_string();
                if ta <= tb { (ta, tb) } else { (tb, ta) }
            })
            .collect();
        pairs.sort();
        pairs.dedup();
        InspectionCacheKey {
            profile: self.profile,
            level: self.level,
            contact_tolerance: self.contact_tolerance.map(canon_f32_bits),
            ground_tolerance: self.ground_tolerance.map(canon_f32_bits),
            min_triangle_area: self.min_triangle_area.map(canon_f32_bits),
            detect_intersections: self.detect_intersections,
            allow_intersect_pairs: pairs,
        }
    }

    /// Resolves profile defaults (using bounding-box diagonal when `profile == Auto`) and applies
    /// any explicit tolerance overrides.
    pub fn resolve(&self, bounds: Option<&BoundsReport>) -> ResolvedInspectionOptions {
        let (base_contact, base_ground, base_area) = match self.profile {
            InspectionProfile::Standard | InspectionProfile::Architectural => {
                (0.01f32, 0.005, 5e-10)
            }
            InspectionProfile::Mechanical => (0.0005, 0.0005, 1e-12),
            InspectionProfile::Miniature => (0.00015, 0.0002, 1e-13),
            InspectionProfile::Auto => {
                let diag = bounds
                    .map(|b| Vec3::from_array(b.size).length())
                    .filter(|d| d.is_finite() && *d > 0.0)
                    .unwrap_or(1.0);
                let contact = (diag * 0.002).clamp(1e-6, 0.01);
                let ground = (diag * 0.002).clamp(1e-6, 0.005);
                let side = diag * 1e-5;
                let min_area = (side * side).clamp(1e-15, 5e-10);
                (contact, ground, min_area)
            }
        };
        ResolvedInspectionOptions {
            profile: self.profile,
            level: self.level,
            contact_tolerance: self.contact_tolerance.unwrap_or(base_contact),
            ground_tolerance: self.ground_tolerance.unwrap_or(base_ground),
            min_triangle_area: self.min_triangle_area.unwrap_or(base_area),
            detect_intersections: self.detect_intersections,
        }
    }

    /// Resolves profile defaults using `geo`'s finite bounding box (identical to `inspect_geometry_with_options`).
    pub fn resolve_for_geometry(&self, geo: &Geometry) -> ResolvedInspectionOptions {
        let bounds = geo
            .compute_bounds()
            .filter(Aabb::is_finite)
            .map(|b| bounds_from_aabb(&b));
        self.resolve(bounds.as_ref())
    }
}

fn bounds_from_aabb(aabb: &Aabb) -> BoundsReport {
    BoundsReport {
        min: aabb.min,
        max: aabb.max,
        size: aabb.size(),
        centroid: aabb.centroid(),
    }
}

fn padded_focus_bounds(min: Vec3, max: Vec3, extra_pad: f32) -> BoundsReport {
    let size = (max - min).max(Vec3::ZERO);
    let max_dim = size.max_element();
    let pad = (max_dim * 0.35 + extra_pad).max((max_dim * 0.25).max(1e-5));
    let lo = min - Vec3::splat(pad);
    let hi = max + Vec3::splat(pad);
    BoundsReport {
        min: lo.to_array(),
        max: hi.to_array(),
        size: (hi - lo).to_array(),
        centroid: ((lo + hi) * 0.5).to_array(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ElementCounts {
    pub points: usize,
    pub vertices: usize,
    pub primitives: usize,
    #[serde(default)]
    pub instances: usize,
    #[serde(default)]
    pub prototypes: usize,
    #[serde(default)]
    pub markers: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoundsReport {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub size: [f32; 3],
    pub centroid: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AttributesReport {
    pub point: BTreeMap<String, AttributeType>,
    pub vertex: BTreeMap<String, AttributeType>,
    pub primitive: BTreeMap<String, AttributeType>,
    pub detail: BTreeMap<String, AttributeType>,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Topological health summary reported by [`inspect_geometry`].
///
/// `is_manifold` is `true` only for non-empty polygon surfaces (`polygon_count > 0`) without
/// NaN coordinates, zero-area/degenerate faces, non-manifold edges, or pinch vertices.
/// Point clouds and polylines (`polygon_count == 0`) report `is_manifold = false` and `is_watertight = false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyHealth {
    pub has_nan: bool,
    pub is_manifold: bool,
    pub is_watertight: bool,
    pub connected_components: usize,
    pub degenerate_faces: usize,
    pub non_manifold_edges: usize,
    pub non_manifold_vertices: usize,
    pub boundary_edges: usize,
    #[serde(default)]
    pub floating_components: usize,
    #[serde(default)]
    pub intersecting_pairs: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub intersections_truncated: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub waived_intersections_truncated: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub assembly_checks_skipped: bool,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub waived_floating_components: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub waived_intersecting_pairs: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FloatingComponentReport {
    pub component_index: usize,
    pub points: usize,
    pub primitives: usize,
    pub centroid: [f32; 3],
    pub nearest_distance: f32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub bounds: Option<BoundsReport>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub suggested_focus_bounds: Option<BoundsReport>,
}

/// Pair of disconnected mesh components whose triangles strictly interpenetrate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IntersectingPairReport {
    pub component_a: usize,
    pub component_b: usize,
    pub hit_count: usize,
    pub intersection_bounds: BoundsReport,
    pub suggested_focus_bounds: BoundsReport,
}

/// Severity tier emitted by standalone `polyi validate` / [`build_validation_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValidationSeverity {
    /// Certain geometric/topological corruption or failed assertion.
    Error,
    /// Assembly or delivery quality risk (floating parts, interpenetration, open edges, Z-fighting, flipped UVs).
    Warning,
    /// Non-blocking craft/aesthetic guidance.
    Hint,
}

/// Single localized diagnostic emitted inside [`ValidationReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationIssue {
    pub severity: ValidationSeverity,
    pub code: String,
    pub message: String,
    pub suggestion: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub component_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub nearest_distance: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub bounds: Option<BoundsReport>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub centroid: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub suggested_focus_bounds: Option<BoundsReport>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationSummary {
    pub error_count: usize,
    pub warning_count: usize,
    pub hint_count: usize,
}

/// Tiered standalone Spatial Inspector validation report produced by `polyi validate` / MCP `validate_asset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationReport {
    /// `true` when zero deterministic `errors` were found.
    pub passed: bool,
    /// `true` when zero `errors` AND zero `warnings` were found (`--strict`).
    pub strict_passed: bool,
    pub target: String,
    pub content_hash: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub inspection: Option<ResolvedInspectionOptions>,
    pub counts: ElementCounts,
    pub bounds: Option<BoundsReport>,
    pub topology_health: TopologyHealth,
    pub summary: ValidationSummary,
    pub errors: Vec<ValidationIssue>,
    pub warnings: Vec<ValidationIssue>,
    pub hints: Vec<ValidationIssue>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub primary_focus_bounds: Option<BoundsReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GroupSummary {
    pub domain: AttributeDomain,
    pub selected_count: usize,
    pub total_count: usize,
    pub ratio: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AssertionResult {
    pub expr: String,
    pub passed: bool,
    pub detail: String,
}

/// Non-blocking visual/production craft hint emitted in [`GeoReport::craft_hints`]
/// to help AI Agents catch subtle grounding gaps, razor-sharp un-beveled blockouts,
/// flat unshaded single-material assets, or overly heavy instanced prototypes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CraftHint {
    pub code: String,
    pub message: String,
    pub suggestion: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub focus_bounds: Option<BoundsReport>,
}

/// Quantitative summary statistics for a numeric geometry attribute field (`F32`, `I32`, `Vec2`, `Vec3`, `Vec4`).
///
/// For vector attributes, statistics summarize Euclidean magnitude (`Cd` uses perceptual luminance
/// `0.2126*r + 0.7152*g + 0.0722*b`), letting AI Agents calibrate field frequency, amplitude,
/// and smart-mask thresholds quantitatively without guessing solely from rendered PNGs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttributeFieldStats {
    pub domain: AttributeDomain,
    pub data_type: AttributeType,
    pub count: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub zero_ratio: f64,
}

/// Quantitative UV layout and texel-density telemetry reported in [`GeoReport::uv_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct UvStats {
    pub has_uv: bool,
    pub has_uv2: bool,
    pub island_count: usize,
    pub coverage: f64,
    pub out_of_bounds_ratio: f64,
    pub flipped_faces: usize,
    pub texel_density_cv: f64,
}

/// Per-node execution hotspot summary attached to [`GeoReport::hot_nodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HotNodeReport {
    pub node: String,
    pub op: String,
    pub eval_time_ms: f64,
    pub primitives: usize,
}

/// High-density structured geometry telemetry packet returned to AI Agents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeoReport {
    pub node: String,
    pub content_hash: String,
    pub eval_time_ms: f64,
    /// Time spent running geometry inspection for this report in milliseconds (`0.0` on report cache hit).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub inspect_time_ms: Option<f64>,
    /// Time spent exporting output asset files in milliseconds when requested alongside evaluation.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub export_time_ms: Option<f64>,
    /// Total end-to-end DAG evaluation + target inspection time in milliseconds across all ancestors.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub total_eval_time_ms: Option<f64>,
    /// Top slowest recomputed upstream nodes during this evaluation (helps AI Agents spot bottlenecks immediately).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub hot_nodes: Vec<HotNodeReport>,
    pub cache_hit: bool,
    /// `true` when this [`GeoReport`] was served from the engine's content-addressed report cache.
    #[serde(default)]
    pub report_cache_hit: bool,
    /// Resolved scale-aware inspection policy used to compute this report.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub inspection: Option<ResolvedInspectionOptions>,
    pub counts: ElementCounts,
    pub bounds: Option<BoundsReport>,
    pub attributes: AttributesReport,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub attribute_stats: BTreeMap<String, AttributeFieldStats>,
    pub topology_health: TopologyHealth,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub uv_stats: Option<UvStats>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub floating_details: Vec<FloatingComponentReport>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub intersecting_pairs: Vec<IntersectingPairReport>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub topology_focus_bounds: Option<BoundsReport>,
    #[serde(default)]
    pub craft_hints: Vec<CraftHint>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub markers: Vec<String>,
    pub groups: BTreeMap<String, GroupSummary>,
    pub assertions_passed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub assertion_results: Vec<AssertionResult>,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }

    fn count_roots(&mut self) -> usize {
        let n = self.parent.len();
        let mut roots = vec![false; n];
        let mut count = 0;
        for i in 0..n {
            let r = self.find(i);
            if !roots[r] {
                roots[r] = true;
                count += 1;
            }
        }
        count
    }
}

fn aabb_distance(a: &Aabb, b: &Aabb) -> f32 {
    let amin = a.min_vec();
    let amax = a.max_vec();
    let bmin = b.min_vec();
    let bmax = b.max_vec();
    let dx = (amin.x - bmax.x).max(bmin.x - amax.x).max(0.0);
    let dy = (amin.y - bmax.y).max(bmin.y - amax.y).max(0.0);
    let dz = (amin.z - bmax.z).max(bmin.z - amax.z).max(0.0);
    Vec3::new(dx, dy, dz).length()
}

fn point_aabb_distance(p: Vec3, b: &Aabb) -> f32 {
    let lo = b.min_vec();
    let hi = b.max_vec();
    let clamped = p.clamp(lo, hi);
    p.distance(clamped)
}

fn segment_overlaps_aabb(p0: Vec3, p1: Vec3, b: &Aabb) -> bool {
    let seg_min = p0.min(p1);
    let seg_max = p0.max(p1);
    let bmin = b.min_vec();
    let bmax = b.max_vec();
    seg_max.x >= bmin.x - 1e-5
        && seg_min.x <= bmax.x + 1e-5
        && seg_max.y >= bmin.y - 1e-5
        && seg_min.y <= bmax.y + 1e-5
        && seg_max.z >= bmin.z - 1e-5
        && seg_min.z <= bmax.z + 1e-5
}

struct KdTree {
    pts: Vec<Vec3>,
}

impl KdTree {
    fn build(mut pts: Vec<Vec3>) -> Self {
        fn build_rec(slice: &mut [Vec3], depth: usize) {
            if slice.len() <= 1 {
                return;
            }
            let axis = depth % 3;
            let mid = slice.len() / 2;
            slice.select_nth_unstable_by(mid, |a, b| a[axis].total_cmp(&b[axis]));
            let (left, right_with_mid) = slice.split_at_mut(mid);
            build_rec(left, depth + 1);
            build_rec(&mut right_with_mid[1..], depth + 1);
        }
        build_rec(&mut pts, 0);
        Self { pts }
    }

    fn nearest_dist(&self, query: Vec3, mut best_sq: f32) -> f32 {
        fn search_rec(slice: &[Vec3], depth: usize, q: Vec3, best_sq: &mut f32) {
            if slice.is_empty() || *best_sq <= 1e-10 {
                return;
            }
            let axis = depth % 3;
            let mid = slice.len() / 2;
            let p = slice[mid];
            let d_sq = q.distance_squared(p);
            if d_sq < *best_sq {
                *best_sq = d_sq;
            }
            let diff = q[axis] - p[axis];
            let (near, far) = if diff <= 0.0 {
                (&slice[..mid], &slice[mid + 1..])
            } else {
                (&slice[mid + 1..], &slice[..mid])
            };
            search_rec(near, depth + 1, q, best_sq);
            if diff * diff < *best_sq {
                search_rec(far, depth + 1, q, best_sq);
            }
        }
        search_rec(&self.pts, 0, query, &mut best_sq);
        best_sq.sqrt()
    }
}

struct CompGeometry {
    points: Vec<Vec3>,
    prim_count: usize,
    aabb: Aabb,
    edges: Vec<(Vec3, Vec3)>,
    trimesh: Option<TriMesh>,
    is_closed: bool,
    kdtree: Option<KdTree>,
}

/// Exact squared Euclidean distance between two 3D line segments `[p1, q1]` and `[p2, q2]`
/// (Ericson, *Real-Time Collision Detection*, §5.1.9).
fn segment_segment_distance_sq(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f32 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0f32, 0.0f32)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    let c1 = p1 + d1 * s;
    let c2 = p2 + d2 * t;
    c1.distance_squared(c2)
}

#[inline]
fn point_segment_distance_sq(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

/// Lightweight deterministic AABB-BVH over 3D segments for fast exact edge-edge distance queries.
struct SegBvhNode {
    min: Vec3,
    max: Vec3,
    left: u32,
    right: u32,
    count: u32,
}

struct SegBvh {
    nodes: Vec<SegBvhNode>,
    indices: Vec<usize>,
}

impl SegBvh {
    fn build(segs: &[(Vec3, Vec3)]) -> Self {
        if segs.is_empty() {
            return Self {
                nodes: Vec::new(),
                indices: Vec::new(),
            };
        }
        let entries: Vec<(usize, Vec3, Vec3, Vec3)> = segs
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| (i, a.min(b), a.max(b), (a + b) * 0.5))
            .collect();
        Self::build_from_entries(entries)
    }

    fn build_from_aabbs<I>(aabbs: I) -> Self
    where
        I: IntoIterator<Item = (usize, Aabb)>,
    {
        let entries: Vec<(usize, Vec3, Vec3, Vec3)> = aabbs
            .into_iter()
            .map(|(id, bb)| {
                let lo = bb.min_vec();
                let hi = bb.max_vec();
                (id, lo, hi, (lo + hi) * 0.5)
            })
            .collect();
        Self::build_from_entries(entries)
    }

    fn build_from_entries(mut entries: Vec<(usize, Vec3, Vec3, Vec3)>) -> Self {
        if entries.is_empty() {
            return Self {
                nodes: Vec::new(),
                indices: Vec::new(),
            };
        }
        let mut nodes = Vec::with_capacity(entries.len() * 2);
        let mut indices = Vec::with_capacity(entries.len());
        Self::build_rec(&mut entries, &mut nodes, &mut indices, 0);
        Self { nodes, indices }
    }

    fn build_rec(
        slice: &mut [(usize, Vec3, Vec3, Vec3)],
        nodes: &mut Vec<SegBvhNode>,
        indices: &mut Vec<usize>,
        depth: usize,
    ) -> u32 {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &(_, lo, hi, _) in slice.iter() {
            mn = mn.min(lo);
            mx = mx.max(hi);
        }
        let ni = nodes.len() as u32;
        if slice.len() <= 8 || depth >= 28 {
            let start = indices.len() as u32;
            for &(id, _, _, _) in slice.iter() {
                indices.push(id);
            }
            nodes.push(SegBvhNode {
                min: mn,
                max: mx,
                left: start,
                right: 0,
                count: slice.len() as u32,
            });
            return ni;
        }
        let ext = mx - mn;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| {
            a.3.to_array()[axis]
                .total_cmp(&b.3.to_array()[axis])
                .then_with(|| a.0.cmp(&b.0))
        });
        nodes.push(SegBvhNode {
            min: mn,
            max: mx,
            left: 0,
            right: 0,
            count: 0,
        });
        let (ls, rs) = slice.split_at_mut(mid);
        let l = Self::build_rec(ls, nodes, indices, depth + 1);
        let r = Self::build_rec(rs, nodes, indices, depth + 1);
        nodes[ni as usize].left = l;
        nodes[ni as usize].right = r;
        ni
    }

    #[inline]
    fn box_box_dist_sq(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> f32 {
        let dx = (a_min.x - b_max.x).max(b_min.x - a_max.x).max(0.0);
        let dy = (a_min.y - b_max.y).max(b_min.y - a_max.y).max(0.0);
        let dz = (a_min.z - b_max.z).max(b_min.z - a_max.z).max(0.0);
        dx * dx + dy * dy + dz * dz
    }

    fn query_box<F>(&self, q_min: Vec3, q_max: Vec3, best_d2: &mut f32, mut visit: F)
    where
        F: FnMut(usize, &mut f32),
    {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        if Self::box_box_dist_sq(q_min, q_max, self.nodes[0].min, self.nodes[0].max) < *best_d2 {
            stack.push(0);
        }
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if Self::box_box_dist_sq(q_min, q_max, node.min, node.max) >= *best_d2 {
                continue;
            }
            if node.count > 0 {
                let start = node.left as usize;
                let end = start + node.count as usize;
                for &id in &self.indices[start..end] {
                    visit(id, best_d2);
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let dl = Self::box_box_dist_sq(q_min, q_max, self.nodes[l].min, self.nodes[l].max);
                let dr = Self::box_box_dist_sq(q_min, q_max, self.nodes[r].min, self.nodes[r].max);
                if dl <= dr {
                    if dr < *best_d2 {
                        stack.push(node.right);
                    }
                    if dl < *best_d2 {
                        stack.push(node.left);
                    }
                } else {
                    if dl < *best_d2 {
                        stack.push(node.left);
                    }
                    if dr < *best_d2 {
                        stack.push(node.right);
                    }
                }
            }
        }
    }

    fn query_overlap<F>(&self, q_min: Vec3, q_max: Vec3, mut visit: F)
    where
        F: FnMut(usize),
    {
        if self.nodes.is_empty() {
            return;
        }
        let overlaps = |a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3| -> bool {
            a_min.x <= b_max.x
                && a_max.x >= b_min.x
                && a_min.y <= b_max.y
                && a_max.y >= b_min.y
                && a_min.z <= b_max.z
                && a_max.z >= b_min.z
        };
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        if overlaps(q_min, q_max, self.nodes[0].min, self.nodes[0].max) {
            stack.push(0);
        }
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if node.count > 0 {
                let start = node.left as usize;
                let end = start + node.count as usize;
                for &id in &self.indices[start..end] {
                    visit(id);
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                if overlaps(q_min, q_max, self.nodes[r].min, self.nodes[r].max) {
                    stack.push(node.right);
                }
                if overlaps(q_min, q_max, self.nodes[l].min, self.nodes[l].max) {
                    stack.push(node.left);
                }
            }
        }
    }
}

fn pairwise_component_distance(a: &CompGeometry, b: &CompGeometry, cutoff: f32) -> f32 {
    let mut best = cutoff;

    // Query smaller component against larger component first so `best` shrinks immediately for AABB pruning!
    let (first_pts_vs_b, second_pts_vs_a) =
        if a.points.len() + a.edges.len() <= b.points.len() + b.edges.len() {
            (true, true)
        } else {
            (false, true)
        };

    let probe_against_mesh =
        |src: &CompGeometry, dst_mesh: &TriMesh, dst_aabb: &Aabb, best: &mut f32| -> bool {
            for &(p0, p1) in &src.edges {
                if !segment_overlaps_aabb(p0, p1, dst_aabb) {
                    continue;
                }
                let d = p1 - p0;
                let len = d.length();
                if len > 1e-6 {
                    let dir = d / len;
                    let ray = Ray::new(PVec::new(p0.x, p0.y, p0.z), PVec::new(dir.x, dir.y, dir.z));
                    if dst_mesh.cast_local_ray(&ray, len, false).is_some() {
                        *best = 0.0;
                        return true;
                    }
                }
            }
            for &p in &src.points {
                if point_aabb_distance(p, dst_aabb) >= *best {
                    continue;
                }
                let proj = dst_mesh.project_local_point(PVec::new(p.x, p.y, p.z), false);
                let q = Vec3::new(proj.point.x, proj.point.y, proj.point.z);
                let dist = p.distance(q);
                *best = best.min(dist);
                if *best <= 1e-5 {
                    *best = 0.0;
                    return true;
                }
            }
            false
        };

    if first_pts_vs_b {
        if let Some(tm_b) = &b.trimesh
            && probe_against_mesh(a, tm_b, &b.aabb, &mut best)
        {
            return 0.0;
        }
        if second_pts_vs_a
            && let Some(tm_a) = &a.trimesh
            && probe_against_mesh(b, tm_a, &a.aabb, &mut best)
        {
            return 0.0;
        }
    } else {
        if let Some(tm_a) = &a.trimesh
            && probe_against_mesh(b, tm_a, &a.aabb, &mut best)
        {
            return 0.0;
        }
        if let Some(tm_b) = &b.trimesh
            && probe_against_mesh(a, tm_b, &b.aabb, &mut best)
        {
            return 0.0;
        }
    }

    // Exact skew edge-to-edge distance (catches crossing polylines, skew beams, and non-piercing
    // segments passing close over mesh edges without any vertex nearby).
    if best > 1e-5 && !a.edges.is_empty() && !b.edges.is_empty() {
        let mut best_sq = if best.is_finite() {
            best * best
        } else {
            f32::INFINITY
        };
        let (q_edges, t_edges, t_aabb) = if a.edges.len() <= b.edges.len() {
            (&a.edges, &b.edges, &b.aabb)
        } else {
            (&b.edges, &a.edges, &a.aabb)
        };
        if q_edges.len().saturating_mul(t_edges.len()) <= 512 {
            for &(a0, a1) in q_edges {
                let smin = a0.min(a1);
                let smax = a0.max(a1);
                if SegBvh::box_box_dist_sq(smin, smax, t_aabb.min_vec(), t_aabb.max_vec())
                    >= best_sq
                {
                    continue;
                }
                for &(b0, b1) in t_edges {
                    let d2 = segment_segment_distance_sq(a0, a1, b0, b1);
                    if d2 < best_sq {
                        best_sq = d2;
                        if best_sq <= 1e-10 {
                            return 0.0;
                        }
                    }
                }
            }
        } else {
            let bvh = SegBvh::build(t_edges);
            for &(a0, a1) in q_edges {
                let smin = a0.min(a1);
                let smax = a0.max(a1);
                if SegBvh::box_box_dist_sq(smin, smax, t_aabb.min_vec(), t_aabb.max_vec())
                    >= best_sq
                {
                    continue;
                }
                bvh.query_box(smin, smax, &mut best_sq, |ti, cur_best_sq| {
                    let (b0, b1) = t_edges[ti];
                    let d2 = segment_segment_distance_sq(a0, a1, b0, b1);
                    if d2 < *cur_best_sq {
                        *cur_best_sq = d2;
                    }
                });
                if best_sq <= 1e-10 {
                    return 0.0;
                }
            }
        }
        if best_sq.is_finite() {
            best = best.min(best_sq.sqrt());
            if best <= 1e-5 {
                return 0.0;
            }
        }
    }

    // Point-cloud to polyline/mesh-edge distance when one side has edges and the other is pure points.
    if best > 1e-5 && (a.edges.is_empty() ^ b.edges.is_empty()) {
        let (pts_side, edge_side) = if a.edges.is_empty() { (a, b) } else { (b, a) };
        let mut best_sq = if best.is_finite() {
            best * best
        } else {
            f32::INFINITY
        };
        if pts_side.points.len().saturating_mul(edge_side.edges.len()) <= 512 {
            for &p in &pts_side.points {
                let d_aabb = point_aabb_distance(p, &edge_side.aabb);
                if d_aabb * d_aabb >= best_sq {
                    continue;
                }
                for &(e0, e1) in &edge_side.edges {
                    let d2 = point_segment_distance_sq(p, e0, e1);
                    if d2 < best_sq {
                        best_sq = d2;
                        if best_sq <= 1e-10 {
                            return 0.0;
                        }
                    }
                }
            }
        } else {
            let bvh = SegBvh::build(&edge_side.edges);
            for &p in &pts_side.points {
                let d_aabb = point_aabb_distance(p, &edge_side.aabb);
                if d_aabb * d_aabb >= best_sq {
                    continue;
                }
                bvh.query_box(p, p, &mut best_sq, |ei, cur_best_sq| {
                    let (e0, e1) = edge_side.edges[ei];
                    let d2 = point_segment_distance_sq(p, e0, e1);
                    if d2 < *cur_best_sq {
                        *cur_best_sq = d2;
                    }
                });
                if best_sq <= 1e-10 {
                    return 0.0;
                }
            }
        }
        if best_sq.is_finite() {
            best = best.min(best_sq.sqrt());
            if best <= 1e-5 {
                return 0.0;
            }
        }
    }

    if a.trimesh.is_none() && b.trimesh.is_none() && a.edges.is_empty() && b.edges.is_empty() {
        let (query_comp, tree_comp) = if a.points.len() <= b.points.len() {
            (a, b)
        } else {
            (b, a)
        };
        if let Some(kd) = &tree_comp.kdtree {
            for &p in &query_comp.points {
                if point_aabb_distance(p, &tree_comp.aabb) >= best {
                    continue;
                }
                let best_sq = if best.is_finite() {
                    best * best
                } else {
                    f32::INFINITY
                };
                best = best.min(kd.nearest_dist(p, best_sq));
                if best <= 1e-5 {
                    return 0.0;
                }
            }
        } else {
            for &pa in &query_comp.points {
                if point_aabb_distance(pa, &tree_comp.aabb) >= best {
                    continue;
                }
                for &pb in &tree_comp.points {
                    best = best.min(pa.distance(pb));
                }
            }
        }
    }

    best
}

/// Scales ray-advancement epsilon with both mesh scale and coordinate magnitude so `origin + dir * step`
/// never stalls on the same `f32` value far from the origin (`|coord| >> 1`).
#[inline]
fn ray_step_eps(diag: f32, pos: Vec3) -> f32 {
    let coord_mag = pos.abs().max_element().max(1.0);
    (diag * 1e-6).max(coord_mag * 1e-5).clamp(1e-7, 1e-2)
}

/// Exact Van Oosterom–Strackee generalized winding number for a closed orientable triangle mesh.
/// Returns ~`±1.0` for points strictly inside and ~`0.0` for points strictly outside, immune to
/// ray-edge double-hits and grazing corner singularities.
fn closed_trimesh_winding_number(tm: &TriMesh, point: Vec3) -> f64 {
    let p = glam::DVec3::new(point.x as f64, point.y as f64, point.z as f64);
    let verts = tm.vertices();
    let mut omega = 0.0f64;
    for tri in tm.indices() {
        let va = verts[tri[0] as usize];
        let vb = verts[tri[1] as usize];
        let vc = verts[tri[2] as usize];
        let a = glam::DVec3::new(va.x as f64, va.y as f64, va.z as f64) - p;
        let b = glam::DVec3::new(vb.x as f64, vb.y as f64, vb.z as f64) - p;
        let c = glam::DVec3::new(vc.x as f64, vc.y as f64, vc.z as f64) - p;
        let la = a.length();
        let lb = b.length();
        let lc = c.length();
        if la <= 1e-12 || lb <= 1e-12 || lc <= 1e-12 {
            continue;
        }
        let num = a.dot(b.cross(c));
        let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        omega += 2.0 * libm::atan2(num, den);
    }
    omega / (4.0 * std::f64::consts::PI)
}

fn is_point_inside_closed_trimesh(tm: &TriMesh, point: Vec3, diag: f32) -> bool {
    if tm.indices().len() <= 256 {
        return closed_trimesh_winding_number(tm, point).abs() > 0.5;
    }
    // Balanced 6-direction set spanning all +/- X, Y, Z hemispheres (immune to +Z fin stacks).
    let dirs = [
        Vec3::new(0.577_350_26, 0.618_034, 0.533_522_25).normalize(),
        Vec3::new(-0.412_391_2, 0.781_234_5, -0.468_629_1).normalize(),
        Vec3::new(0.731_512_9, -0.354_811_4, -0.582_384_8).normalize(),
        Vec3::new(-0.621_845_1, -0.519_321_7, 0.586_213_4).normalize(),
        Vec3::new(0.319_421_5, 0.841_223_9, -0.436_217_8).normalize(),
        Vec3::new(-0.793_124_6, 0.214_551_8, 0.570_019_2).normalize(),
    ];
    let max_dist = (diag * 2.5).max(1.0);
    let origin = PVec::new(point.x, point.y, point.z);

    let mut inside_votes = 0u8;
    let mut valid_votes = 0u8;

    'next_dir: for dir in dirs {
        let mut t_acc = 0.0f32;
        let mut hits = 0usize;
        for _ in 0..64 {
            let cur_pos = point + dir * t_acc;
            let step_eps = ray_step_eps(diag, cur_pos);
            let start = origin + PVec::new(dir.x, dir.y, dir.z) * t_acc;
            let ray = Ray::new(start, PVec::new(dir.x, dir.y, dir.z));
            let Some(hit) = tm.cast_local_ray_and_get_normal(&ray, max_dist - t_acc, false) else {
                valid_votes += 1;
                if hits % 2 == 1 {
                    inside_votes += 1;
                }
                continue 'next_dir;
            };
            let n_hit = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);
            if dir.dot(n_hit).abs() < 1e-3 {
                // Grazing hit near silhouette/edge: skip this ray direction.
                continue 'next_dir;
            }
            hits += 1;
            t_acc += hit.time_of_impact + step_eps;
            if t_acc >= max_dist {
                valid_votes += 1;
                if hits % 2 == 1 {
                    inside_votes += 1;
                }
                continue 'next_dir;
            }
        }
    }
    // Fast outside reject ONLY when >= 2 valid rays unanimously report outside.
    // On any positive vote, tie, disagreement, or exhausted/grazing rays (`valid_votes < 2`),
    // confirm symmetrically with the exact generalized winding number!
    if valid_votes >= 2 && inside_votes == 0 {
        false
    } else {
        closed_trimesh_winding_number(tm, point).abs() > 0.5
    }
}

fn clip_segment_to_aabb(p0: Vec3, p1: Vec3, aabb: &Aabb) -> Option<(f32, f32)> {
    let d = p1 - p0;
    let bmin = aabb.min_vec();
    let bmax = aabb.max_vec();
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for axis in 0..3 {
        if d[axis].abs() <= 1e-12 {
            if p0[axis] < bmin[axis] - 1e-5 || p0[axis] > bmax[axis] + 1e-5 {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let mut ta = (bmin[axis] - p0[axis]) * inv;
            let mut tb = (bmax[axis] - p0[axis]) * inv;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

fn aabb_contains(outer: &Aabb, inner: &Aabb, eps: f32) -> bool {
    let omin = outer.min_vec();
    let omax = outer.max_vec();
    let imin = inner.min_vec();
    let imax = inner.max_vec();
    imin.x >= omin.x - eps
        && imin.y >= omin.y - eps
        && imin.z >= omin.z - eps
        && imax.x <= omax.x + eps
        && imax.y <= omax.y + eps
        && imax.z <= omax.z + eps
}

struct ScopedIntersectionWaivers<'a> {
    global_allow: &'a [bool],
    allow_with: &'a [HashSet<String>],
    comp_tags: &'a [HashSet<String>],
    allow_pairs: &'a [[String; 2]],
}

impl ScopedIntersectionWaivers<'_> {
    #[inline]
    fn is_pair_waived(&self, i: usize, j: usize) -> bool {
        if self.global_allow[i] || self.global_allow[j] {
            return true;
        }
        if !self.allow_with[i].is_empty()
            && self.allow_with[i]
                .iter()
                .any(|t| self.comp_tags[j].contains(t))
        {
            return true;
        }
        if !self.allow_with[j].is_empty()
            && self.allow_with[j]
                .iter()
                .any(|t| self.comp_tags[i].contains(t))
        {
            return true;
        }
        if !self.allow_pairs.is_empty() {
            for [a, b] in self.allow_pairs {
                let ta = a.trim();
                let tb = b.trim();
                if (self.comp_tags[i].contains(ta) && self.comp_tags[j].contains(tb))
                    || (self.comp_tags[i].contains(tb) && self.comp_tags[j].contains(ta))
                {
                    return true;
                }
            }
        }
        false
    }
}

fn detect_component_intersections(
    comps: &[CompGeometry],
    comp_bvh: &SegBvh,
    waivers: &ScopedIntersectionWaivers<'_>,
    resolved: ResolvedInspectionOptions,
) -> (Vec<IntersectingPairReport>, bool, usize, bool) {
    const MAX_INTERSECTING_PAIRS: usize = 64;
    const MAX_WAIVED_PAIRS: usize = 4096;
    const MAX_HITS_PER_EDGE: usize = 16;
    let ov_eps = (resolved.contact_tolerance * 0.02).clamp(1e-7, 1e-5);
    let surface_eps = (resolved.contact_tolerance * 0.02).clamp(1e-7, 1e-5);
    let trim_cap = (resolved.contact_tolerance * 0.2).clamp(1e-6, 2e-4);
    let probe_cap = (resolved.contact_tolerance * 0.2).clamp(1e-5, 2e-4);

    let mut pairs = Vec::new();
    let mut waived_count = 0usize;
    let mut waived_truncated = false;
    let n = comps.len();
    let mut candidates: Vec<usize> = Vec::new();
    for i in 0..n {
        let Some(tm_i) = &comps[i].trimesh else {
            continue;
        };
        let diag_i = (comps[i].aabb.max_vec() - comps[i].aabb.min_vec())
            .length()
            .max(1e-5);
        candidates.clear();
        let qi_min = comps[i].aabb.min_vec();
        let qi_max = comps[i].aabb.max_vec();
        comp_bvh.query_overlap(qi_min, qi_max, |j| {
            if j > i {
                candidates.push(j);
            }
        });
        candidates.sort_unstable();
        for &j in &candidates {
            let Some(tm_j) = &comps[j].trimesh else {
                continue;
            };
            let diag_j = (comps[j].aabb.max_vec() - comps[j].aabb.min_vec())
                .length()
                .max(1e-5);
            // Require strict positive 3-axis AABB overlap so flush face/edge/corner contacts never false-positive.
            let ov_min = comps[i].aabb.min_vec().max(comps[j].aabb.min_vec());
            let ov_max = comps[i].aabb.max_vec().min(comps[j].aabb.max_vec());
            let ov_size = ov_max - ov_min;
            if ov_size.x <= ov_eps || ov_size.y <= ov_eps || ov_size.z <= ov_eps {
                continue;
            }
            let ov_aabb = Aabb::new(ov_min, ov_max);

            let pair_waived = waivers.is_pair_waived(i, j);
            if pair_waived && waived_count >= MAX_WAIVED_PAIRS {
                waived_truncated = true;
                continue;
            }
            let target_hits: usize = if pair_waived { 1 } else { 16 };

            let mut hit_count = 0usize;
            let mut hit_min = Vec3::splat(f32::INFINITY);
            let mut hit_max = Vec3::splat(f32::NEG_INFINITY);

            let mut probe_edges = |src: &CompGeometry,
                                   dst: &TriMesh,
                                   dst_closed: bool,
                                   dst_diag: f32| {
                if hit_count >= target_hits {
                    return;
                }
                let mut midpoint_budget = 64usize;
                for &(p0, p1) in &src.edges {
                    if !segment_overlaps_aabb(p0, p1, &ov_aabb) {
                        continue;
                    }
                    // Coplanar-slab overlap fallback: clip edge to `ov_aabb` and test bounded midpoints
                    // so asymmetric longitudinal edges crossing flush boundary planes are still caught
                    // without triggering O(E * T) winding-number cliffs on large non-intersecting meshes.
                    if dst_closed
                        && midpoint_budget > 0
                        && let Some((t_enter, t_exit)) = clip_segment_to_aabb(p0, p1, &ov_aabb)
                    {
                        midpoint_budget -= 1;
                        let mid = p0 + (p1 - p0) * ((t_enter + t_exit) * 0.5);
                        let proj = dst.project_local_point(PVec::new(mid.x, mid.y, mid.z), false);
                        let d_mid =
                            mid.distance(Vec3::new(proj.point.x, proj.point.y, proj.point.z));
                        if d_mid > surface_eps && is_point_inside_closed_trimesh(dst, mid, dst_diag)
                        {
                            hit_count += 1;
                            hit_min = hit_min.min(mid);
                            hit_max = hit_max.max(mid);
                            if hit_count >= target_hits {
                                return;
                            }
                            continue;
                        }
                    }
                    let d = p1 - p0;
                    let len = d.length();
                    if len <= 2.0 * ov_eps {
                        continue;
                    }
                    // Scale trim with contact_tolerance so precision mechanical interferences are never trimmed away.
                    let trim = (len * 0.005)
                        .min(trim_cap)
                        .clamp(1e-6, 2e-4)
                        .min(len * 0.25);
                    let dir = d / len;
                    let start = p0 + dir * trim;
                    let max_t = len - 2.0 * trim;
                    let base_step_eps = ray_step_eps(dst_diag, start);
                    if max_t <= base_step_eps {
                        continue;
                    }

                    // Step through ALL ray-triangle hits so grazing contacts never hide a deeper collision.
                    let mut t_cursor = 0.0f32;
                    for _ in 0..MAX_HITS_PER_EDGE {
                        let cur_origin = start + dir * t_cursor;
                        let step_eps = ray_step_eps(dst_diag, cur_origin);
                        let rem = max_t - t_cursor;
                        if rem <= step_eps {
                            break;
                        }
                        let ray = Ray::new(
                            PVec::new(cur_origin.x, cur_origin.y, cur_origin.z),
                            PVec::new(dir.x, dir.y, dir.z),
                        );
                        let Some(hit) = dst.cast_local_ray_and_get_normal(&ray, rem, false) else {
                            break;
                        };
                        let hit_t = t_cursor + hit.time_of_impact;
                        let n_hit = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);
                        let hp = start + dir * hit_t;
                        let hit_step_eps = ray_step_eps(dst_diag, hp);
                        t_cursor = hit_t + hit_step_eps;

                        // Reject grazing coplanar edge hits (|dir · normal| ≈ 0) and continue searching.
                        if dir.dot(n_hit).abs() <= 0.05 {
                            continue;
                        }

                        // Compute bounded probe offsets on both sides of `hp` without stepping past the next wall.
                        let mut probe_after = (max_t - hit_t).min(probe_cap);
                        if probe_after > hit_step_eps {
                            let after_origin = hp + dir * hit_step_eps;
                            let after_ray = Ray::new(
                                PVec::new(after_origin.x, after_origin.y, after_origin.z),
                                PVec::new(dir.x, dir.y, dir.z),
                            );
                            if let Some(next_toi) =
                                dst.cast_local_ray(&after_ray, probe_after, false)
                            {
                                probe_after = (hit_step_eps + next_toi) * 0.5;
                            }
                        }
                        let mut probe_before = hit_t.min(probe_cap);
                        if probe_before > hit_step_eps {
                            let before_origin = hp - dir * hit_step_eps;
                            let before_ray = Ray::new(
                                PVec::new(before_origin.x, before_origin.y, before_origin.z),
                                PVec::new(-dir.x, -dir.y, -dir.z),
                            );
                            if let Some(prev_toi) =
                                dst.cast_local_ray(&before_ray, probe_before, false)
                            {
                                probe_before = (hit_step_eps + prev_toi) * 0.5;
                            }
                        }

                        let p_after = hp + dir * probe_after;
                        let p_before = hp - dir * probe_before;
                        let proj_dist = |pt: Vec3| -> f32 {
                            let proj = dst.project_local_point(PVec::new(pt.x, pt.y, pt.z), false);
                            pt.distance(Vec3::new(proj.point.x, proj.point.y, proj.point.z))
                        };
                        let d_after = proj_dist(p_after);
                        let d_before = proj_dist(p_before);

                        // Reject flush L-bracket/channel boundary contacts where the segment rides directly on a face of `dst`.
                        let confirmed = if dst_closed {
                            (d_after > surface_eps
                                && is_point_inside_closed_trimesh(dst, p_after, dst_diag))
                                || (d_before > surface_eps
                                    && is_point_inside_closed_trimesh(dst, p_before, dst_diag))
                        } else {
                            d_before > surface_eps && d_after > surface_eps
                        };
                        if !confirmed {
                            continue;
                        }

                        hit_count += 1;
                        hit_min = hit_min.min(hp);
                        hit_max = hit_max.max(hp);
                        if hit_count >= target_hits {
                            return;
                        }
                    }
                }
            };

            probe_edges(&comps[i], tm_j, comps[j].is_closed, diag_j);
            probe_edges(&comps[j], tm_i, comps[i].is_closed, diag_i);

            // Containment & symmetric cross-joint fallback (`+`-joints / `T`-joints / enclosed solids):
            // 1. Check whether `ov_aabb` centroid lies strictly inside BOTH closed solids.
            if hit_count == 0 && comps[i].is_closed && comps[j].is_closed {
                let c_ov = (ov_min + ov_max) * 0.5;
                let p_i = tm_i.project_local_point(PVec::new(c_ov.x, c_ov.y, c_ov.z), false);
                let p_j = tm_j.project_local_point(PVec::new(c_ov.x, c_ov.y, c_ov.z), false);
                let d_i = c_ov.distance(Vec3::new(p_i.point.x, p_i.point.y, p_i.point.z));
                let d_j = c_ov.distance(Vec3::new(p_j.point.x, p_j.point.y, p_j.point.z));
                if d_i > surface_eps
                    && d_j > surface_eps
                    && is_point_inside_closed_trimesh(tm_i, c_ov, diag_i)
                    && is_point_inside_closed_trimesh(tm_j, c_ov, diag_j)
                {
                    hit_count = 1;
                    hit_min = ov_min;
                    hit_max = ov_max;
                }
            }
            // 2. Containment fallback: a closed solid completely nested inside another closed solid produces 0 edge hits.
            if hit_count == 0 {
                let check_contained = |outer: &CompGeometry,
                                       outer_tm: &TriMesh,
                                       outer_diag: f32,
                                       inner: &CompGeometry| {
                    if !outer.is_closed || !aabb_contains(&outer.aabb, &inner.aabb, ov_eps) {
                        return false;
                    }
                    let step = (inner.points.len() / 8).max(1);
                    for &pt in inner.points.iter().step_by(step).take(8) {
                        let proj = outer_tm.project_local_point(PVec::new(pt.x, pt.y, pt.z), false);
                        let q = Vec3::new(proj.point.x, proj.point.y, proj.point.z);
                        if pt.distance(q) > surface_eps
                            && is_point_inside_closed_trimesh(outer_tm, pt, outer_diag)
                        {
                            return true;
                        }
                    }
                    false
                };
                if check_contained(&comps[i], tm_i, diag_i, &comps[j]) {
                    hit_count = 1;
                    hit_min = comps[j].aabb.min_vec();
                    hit_max = comps[j].aabb.max_vec();
                } else if check_contained(&comps[j], tm_j, diag_j, &comps[i]) {
                    hit_count = 1;
                    hit_min = comps[i].aabb.min_vec();
                    hit_max = comps[i].aabb.max_vec();
                }
            }

            if hit_count > 0 && hit_min.is_finite() && hit_max.is_finite() {
                if pair_waived {
                    waived_count += 1;
                    continue;
                }
                if pairs.len() >= MAX_INTERSECTING_PAIRS {
                    return (pairs, true, waived_count, waived_truncated);
                }
                let ib = BoundsReport {
                    min: hit_min.to_array(),
                    max: hit_max.to_array(),
                    size: (hit_max - hit_min).to_array(),
                    centroid: ((hit_min + hit_max) * 0.5).to_array(),
                };
                let focus = padded_focus_bounds(hit_min, hit_max, ov_size.max_element() * 0.25);
                pairs.push(IntersectingPairReport {
                    component_a: i,
                    component_b: j,
                    hit_count,
                    intersection_bounds: ib,
                    suggested_focus_bounds: focus,
                });
            }
        }
    }
    (pairs, false, waived_count, waived_truncated)
}

/// Resolves a semantic boolean attribute (e.g. `@allow_float`, `@allow_intersect`) across
/// `Primitive`, `Point`, and `Detail` domains via logical OR so merge zero-padding on one
/// domain never shadows valid waivers defined on another domain.
fn resolve_prim_semantic_flag(geo: &Geometry, attr_name: &str) -> Option<Vec<bool>> {
    let prim_count = geo.prim_count();
    if prim_count == 0 {
        return None;
    }
    let mut out = vec![false; prim_count];
    let mut any_domain = false;

    if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, attr_name) {
        if let Some(bs) = col.as_bool() {
            for (o, &b) in out.iter_mut().zip(bs) {
                *o |= b;
            }
            any_domain = true;
        } else if let Some(is) = col.as_i32() {
            for (o, &v) in out.iter_mut().zip(is) {
                *o |= v != 0;
            }
            any_domain = true;
        } else if let Some(fs) = col.as_f32() {
            for (o, &v) in out.iter_mut().zip(fs) {
                *o |= v > 0.5;
            }
            any_domain = true;
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Point, attr_name) {
        let pt_flags: Option<Vec<bool>> = if let Some(bs) = col.as_bool() {
            Some(bs.to_vec())
        } else if let Some(is) = col.as_i32() {
            Some(is.iter().map(|&v| v != 0).collect())
        } else {
            col.as_f32().map(|fs| fs.iter().map(|&v| v > 0.5).collect())
        };
        if let Some(pf) = pt_flags {
            for (p, slot) in out.iter_mut().enumerate() {
                let pts = geo.topology.prim_points(p);
                if !pts.is_empty() && pts.iter().all(|&pt| pf[pt as usize]) {
                    *slot = true;
                }
            }
            any_domain = true;
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Detail, attr_name) {
        let flag = col
            .as_bool()
            .and_then(|v| v.first().copied())
            .or_else(|| col.as_i32().and_then(|v| v.first().map(|&x| x != 0)))
            .or_else(|| col.as_f32().and_then(|v| v.first().map(|&x| x > 0.5)))
            .unwrap_or(false);
        if flag {
            out.fill(true);
            any_domain = true;
        }
    }
    any_domain.then_some(out)
}

fn resolve_point_semantic_flag(geo: &Geometry, attr_name: &str) -> Option<Vec<bool>> {
    let pt_count = geo.point_count();
    if pt_count == 0 {
        return None;
    }
    let mut out = vec![false; pt_count];
    let mut any_domain = false;
    if let Some(col) = geo.get_attrib(AttributeDomain::Point, attr_name) {
        if let Some(bs) = col.as_bool() {
            for (o, &b) in out.iter_mut().zip(bs) {
                *o |= b;
            }
            any_domain = true;
        } else if let Some(is) = col.as_i32() {
            for (o, &v) in out.iter_mut().zip(is) {
                *o |= v != 0;
            }
            any_domain = true;
        } else if let Some(fs) = col.as_f32() {
            for (o, &v) in out.iter_mut().zip(fs) {
                *o |= v > 0.5;
            }
            any_domain = true;
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Detail, attr_name) {
        let flag = col
            .as_bool()
            .and_then(|v| v.first().copied())
            .or_else(|| col.as_i32().and_then(|v| v.first().map(|&x| x != 0)))
            .or_else(|| col.as_f32().and_then(|v| v.first().map(|&x| x > 0.5)))
            .unwrap_or(false);
        if flag {
            out.fill(true);
            any_domain = true;
        }
    }
    any_domain.then_some(out)
}

/// Computes exact minimum Euclidean surface/edge/point distance between two named groups in `geo`.
/// Returns `Ok(f32::INFINITY)` when either existing group has 0 selected elements, and `Ok(f32::NAN)`
/// if either group contains non-finite coordinates.
pub fn compute_group_distance(
    geo: &Geometry,
    group_a: &str,
    group_b: &str,
) -> Result<f32, InspectError> {
    let build_group_comp = |gname: &str| -> Result<Option<(CompGeometry, bool)>, InspectError> {
        let grp = geo
            .get_group(gname)
            .ok_or_else(|| InspectError::UnknownMetric {
                metric: format!("group '{gname}'"),
                expr: format!("group_distance(\"{group_a}\", \"{group_b}\")"),
            })?;
        let positions = geo.positions();
        let mut pt_map: HashMap<u32, u32> = HashMap::new();
        let mut pts: Vec<Vec3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut edge_set: std::collections::BTreeSet<(u32, u32)> =
            std::collections::BTreeSet::new();
        let mut prim_count = 0usize;
        let mut has_nan = false;

        let get_local = |orig_pt: u32,
                         pt_map: &mut HashMap<u32, u32>,
                         pts: &mut Vec<Vec3>,
                         has_nan: &mut bool|
         -> u32 {
            *pt_map.entry(orig_pt).or_insert_with(|| {
                let id = pts.len() as u32;
                let p = positions[orig_pt as usize];
                if !p.is_finite() {
                    *has_nan = true;
                }
                pts.push(p);
                id
            })
        };

        let append_instance = |prim_idx: usize,
                               pts: &mut Vec<Vec3>,
                               tris: &mut Vec<[u32; 3]>,
                               edge_set: &mut std::collections::BTreeSet<(u32, u32)>,
                               prim_count: &mut usize,
                               has_nan: &mut bool| {
            if let Some((proto_id, t_i, r_i, s_i)) = geo.instance_trs(prim_idx)
                && let Some(proto) = geo.prototypes.get(proto_id as usize)
            {
                let mat = glam::Mat4::from_scale_rotation_translation(s_i, r_i, t_i);
                let base_pt = pts.len() as u32;
                for &pp in proto.positions() {
                    let wp = mat.transform_point3(pp);
                    if !wp.is_finite() {
                        *has_nan = true;
                    }
                    pts.push(wp);
                }
                for ppi in 0..proto.prim_count() {
                    let pkind = proto.topology.prim_kind(ppi);
                    let ppts = proto.topology.prim_points(ppi);
                    if pkind == PrimKind::Polygon && ppts.len() >= 3 {
                        *prim_count += 1;
                        let l0 = base_pt + ppts[0];
                        for k in 1..(ppts.len() - 1) {
                            let l1 = base_pt + ppts[k];
                            let l2 = base_pt + ppts[k + 1];
                            if l0 != l1 && l1 != l2 && l2 != l0 {
                                tris.push([l0, l1, l2]);
                            }
                        }
                        for i in 0..ppts.len() {
                            let u = base_pt + ppts[i];
                            let v = base_pt + ppts[(i + 1) % ppts.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    } else if let PrimKind::Polyline { closed } = pkind
                        && ppts.len() >= 2
                    {
                        *prim_count += 1;
                        let ec = if closed { ppts.len() } else { ppts.len() - 1 };
                        for i in 0..ec {
                            let u = base_pt + ppts[i];
                            let v = base_pt + ppts[(i + 1) % ppts.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    }
                }
            }
        };

        match grp.domain {
            AttributeDomain::Primitive => {
                for prim_idx in 0..geo.prim_count() {
                    if !grp.contains(prim_idx) {
                        continue;
                    }
                    let kind = geo.topology.prim_kind(prim_idx);
                    if matches!(kind, PrimKind::Instance { .. }) {
                        append_instance(
                            prim_idx,
                            &mut pts,
                            &mut tris,
                            &mut edge_set,
                            &mut prim_count,
                            &mut has_nan,
                        );
                        continue;
                    }
                    let ppts = geo.topology.prim_points(prim_idx);
                    if ppts.is_empty() {
                        continue;
                    }
                    prim_count += 1;
                    let locals: Vec<u32> = ppts
                        .iter()
                        .map(|&pt| get_local(pt, &mut pt_map, &mut pts, &mut has_nan))
                        .collect();
                    if kind == PrimKind::Polygon && locals.len() >= 3 {
                        let l0 = locals[0];
                        for k in 1..(locals.len() - 1) {
                            let l1 = locals[k];
                            let l2 = locals[k + 1];
                            if l0 != l1 && l1 != l2 && l2 != l0 {
                                tris.push([l0, l1, l2]);
                            }
                        }
                        for i in 0..locals.len() {
                            let u = locals[i];
                            let v = locals[(i + 1) % locals.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    } else if let PrimKind::Polyline { closed } = kind
                        && locals.len() >= 2
                    {
                        let ec = if closed {
                            locals.len()
                        } else {
                            locals.len() - 1
                        };
                        for i in 0..ec {
                            let u = locals[i];
                            let v = locals[(i + 1) % locals.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    }
                }
            }
            AttributeDomain::Vertex => {
                // Respect exact vertex selection without widening onto adjacent unselected faces.
                for vi in 0..geo.vertex_count() {
                    if grp.contains(vi) {
                        let _ = get_local(
                            geo.topology.vertex_to_point[vi],
                            &mut pt_map,
                            &mut pts,
                            &mut has_nan,
                        );
                    }
                }
                for prim_idx in 0..geo.prim_count() {
                    let vrange = geo.topology.prim_vertex_range(prim_idx);
                    if vrange.is_empty() || !vrange.clone().all(|vi| grp.contains(vi)) {
                        continue;
                    }
                    let kind = geo.topology.prim_kind(prim_idx);
                    let ppts = geo.topology.prim_points(prim_idx);
                    let locals: Vec<u32> = ppts
                        .iter()
                        .map(|&pt| get_local(pt, &mut pt_map, &mut pts, &mut has_nan))
                        .collect();
                    if kind == PrimKind::Polygon && locals.len() >= 3 {
                        prim_count += 1;
                        let l0 = locals[0];
                        for k in 1..(locals.len() - 1) {
                            let l1 = locals[k];
                            let l2 = locals[k + 1];
                            if l0 != l1 && l1 != l2 && l2 != l0 {
                                tris.push([l0, l1, l2]);
                            }
                        }
                        for i in 0..locals.len() {
                            let u = locals[i];
                            let v = locals[(i + 1) % locals.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    } else if let PrimKind::Polyline { closed } = kind
                        && locals.len() >= 2
                    {
                        prim_count += 1;
                        let ec = if closed {
                            locals.len()
                        } else {
                            locals.len() - 1
                        };
                        for i in 0..ec {
                            let u = locals[i];
                            let v = locals[(i + 1) % locals.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    }
                }
            }
            AttributeDomain::Point | AttributeDomain::Detail => {
                let pt_mask = geo.resolve_point_mask(gname).unwrap_or_default();
                for (pt_idx, &sel) in pt_mask.iter().enumerate() {
                    if sel {
                        let _ = get_local(pt_idx as u32, &mut pt_map, &mut pts, &mut has_nan);
                    }
                }
                for prim_idx in 0..geo.prim_count() {
                    let kind = geo.topology.prim_kind(prim_idx);
                    let ppts = geo.topology.prim_points(prim_idx);
                    if matches!(kind, PrimKind::Instance { .. }) {
                        if let Some(&anchor) = ppts.first()
                            && pt_mask.get(anchor as usize).copied().unwrap_or(false)
                        {
                            append_instance(
                                prim_idx,
                                &mut pts,
                                &mut tris,
                                &mut edge_set,
                                &mut prim_count,
                                &mut has_nan,
                            );
                        }
                        continue;
                    }
                    if kind == PrimKind::Polygon
                        && ppts.len() >= 3
                        && ppts.iter().all(|&pt| pt_mask[pt as usize])
                    {
                        prim_count += 1;
                        let locals: Vec<u32> = ppts
                            .iter()
                            .map(|&pt| get_local(pt, &mut pt_map, &mut pts, &mut has_nan))
                            .collect();
                        let l0 = locals[0];
                        for k in 1..(locals.len() - 1) {
                            let l1 = locals[k];
                            let l2 = locals[k + 1];
                            if l0 != l1 && l1 != l2 && l2 != l0 {
                                tris.push([l0, l1, l2]);
                            }
                        }
                        for i in 0..locals.len() {
                            let u = locals[i];
                            let v = locals[(i + 1) % locals.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    } else if let PrimKind::Polyline { closed } = kind
                        && ppts.len() >= 2
                        && ppts.iter().all(|&pt| pt_mask[pt as usize])
                    {
                        prim_count += 1;
                        let locals: Vec<u32> = ppts
                            .iter()
                            .map(|&pt| get_local(pt, &mut pt_map, &mut pts, &mut has_nan))
                            .collect();
                        let ec = if closed {
                            locals.len()
                        } else {
                            locals.len() - 1
                        };
                        for i in 0..ec {
                            let u = locals[i];
                            let v = locals[(i + 1) % locals.len()];
                            if u != v {
                                edge_set.insert(if u < v { (u, v) } else { (v, u) });
                            }
                        }
                    }
                }
            }
        }

        if pts.is_empty() {
            return Ok(None);
        }

        let aabb = Aabb::from_points(&pts).unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO));
        let edges: Vec<(Vec3, Vec3)> = edge_set
            .iter()
            .map(|&(u, v)| (pts[u as usize], pts[v as usize]))
            .collect();
        let trimesh = if !tris.is_empty() && !has_nan {
            let pverts: Vec<PVec> = pts.iter().map(|p| PVec::new(p.x, p.y, p.z)).collect();
            TriMesh::new(pverts, tris).ok()
        } else {
            None
        };
        let kdtree = if trimesh.is_none() && edges.is_empty() && !has_nan && pts.len() >= 32 {
            Some(KdTree::build(pts.clone()))
        } else {
            None
        };
        Ok(Some((
            CompGeometry {
                points: pts,
                prim_count,
                aabb,
                edges,
                trimesh,
                is_closed: false,
                kdtree,
            },
            has_nan,
        )))
    };

    let Some((ca, nan_a)) = build_group_comp(group_a)? else {
        return Ok(f32::INFINITY);
    };
    let Some((cb, nan_b)) = build_group_comp(group_b)? else {
        return Ok(f32::INFINITY);
    };
    if nan_a || nan_b {
        return Ok(f32::NAN);
    }
    let dist = pairwise_component_distance(&ca, &cb, f32::INFINITY);
    Ok(dist)
}

const MAX_ASSEMBLY_COMPONENTS: usize = 65_536;

#[derive(Default)]
struct FloatingAndIntersectionOutcome {
    floating: Vec<FloatingComponentReport>,
    intersecting_pairs: Vec<IntersectingPairReport>,
    intersections_truncated: bool,
    waived_intersections_truncated: bool,
    assembly_checks_skipped: bool,
    waived_floating_components: usize,
    waived_intersecting_pairs: usize,
}

fn parse_waiver_tag_list(s: &str) -> HashSet<String> {
    s.split([',', ';', '|'])
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(String::from)
        .collect()
}

fn collect_component_tags_and_scoped_waivers(
    geo: &Geometry,
    pt_comp_id: &[Option<usize>],
    comp_count: usize,
    comp_prims: &[usize],
) -> (Vec<HashSet<String>>, Vec<HashSet<String>>) {
    let mut comp_tags: Vec<HashSet<String>> = vec![HashSet::new(); comp_count];
    let mut comp_allow_with: Vec<Option<HashSet<String>>> = vec![None; comp_count];

    let has_scoped_attr = geo
        .get_attrib(AttributeDomain::Primitive, "allow_intersect_with")
        .is_some()
        || geo
            .get_attrib(AttributeDomain::Point, "allow_intersect_with")
            .is_some()
        || geo
            .get_attrib(AttributeDomain::Detail, "allow_intersect_with")
            .is_some();

    // 1. Collect per-component Primitive & Point group membership (a component matches a group
    //    when all of its primitives / points belong to that group).
    if !geo.groups.is_empty() {
        let mut comp_pt_counts = vec![0usize; comp_count];
        for &cid_opt in pt_comp_id {
            if let Some(cid) = cid_opt {
                comp_pt_counts[cid] += 1;
            }
        }
        for (gname, grp) in &geo.groups {
            match grp.domain {
                AttributeDomain::Primitive => {
                    let mut hits = vec![0usize; comp_count];
                    for p in 0..geo.prim_count() {
                        if !grp.contains(p)
                            || matches!(geo.topology.prim_kind(p), PrimKind::Instance { .. })
                        {
                            continue;
                        }
                        if let Some(&first_pt) = geo.topology.prim_points(p).first()
                            && let Some(cid) = pt_comp_id[first_pt as usize]
                        {
                            hits[cid] += 1;
                        }
                    }
                    for cid in 0..comp_count {
                        if comp_prims[cid] > 0 && hits[cid] == comp_prims[cid] {
                            comp_tags[cid].insert(gname.clone());
                        }
                    }
                }
                AttributeDomain::Point => {
                    let mut hits = vec![0usize; comp_count];
                    for (pt_idx, &cid_opt) in pt_comp_id.iter().enumerate() {
                        if grp.contains(pt_idx)
                            && let Some(cid) = cid_opt
                        {
                            hits[cid] += 1;
                        }
                    }
                    for cid in 0..comp_count {
                        if comp_pt_counts[cid] > 0 && hits[cid] == comp_pt_counts[cid] {
                            comp_tags[cid].insert(gname.clone());
                        }
                    }
                }
                AttributeDomain::Vertex | AttributeDomain::Detail => {}
            }
        }
    }

    // 2. Collect uniform string identity tags (`material`, `assembly_part`, `part_tag`, `part_type`, `node_name`).
    for attr_name in [
        "material",
        "assembly_part",
        "part_tag",
        "part_type",
        "node_name",
    ] {
        if let Some(vals) = geo
            .get_attrib(AttributeDomain::Primitive, attr_name)
            .and_then(AttributeColumn::as_strings)
        {
            let mut uniform: Vec<Option<Option<&str>>> = vec![None; comp_count];
            for (p, s) in vals.iter().enumerate() {
                if matches!(geo.topology.prim_kind(p), PrimKind::Instance { .. }) {
                    continue;
                }
                if let Some(&first_pt) = geo.topology.prim_points(p).first()
                    && let Some(cid) = pt_comp_id[first_pt as usize]
                {
                    let trimmed = s.trim();
                    match uniform[cid] {
                        None => {
                            uniform[cid] = Some((!trimmed.is_empty()).then_some(trimmed));
                        }
                        Some(Some(prev)) if prev == trimmed => {}
                        _ => {
                            uniform[cid] = Some(None);
                        }
                    }
                }
            }
            for (cid, entry) in uniform.into_iter().enumerate() {
                if let Some(Some(tag)) = entry {
                    comp_tags[cid].insert(tag.to_string());
                }
            }
        }
    }

    // 3. Resolve `@allow_intersect_with` across Primitive (or Point/Detail) via per-component intersection.
    if has_scoped_attr {
        let prim_col = geo
            .get_attrib(AttributeDomain::Primitive, "allow_intersect_with")
            .and_then(AttributeColumn::as_strings);
        let pt_col = geo
            .get_attrib(AttributeDomain::Point, "allow_intersect_with")
            .and_then(AttributeColumn::as_strings);
        let detail_tags = geo
            .get_attrib(AttributeDomain::Detail, "allow_intersect_with")
            .and_then(AttributeColumn::as_strings)
            .and_then(|v| v.first())
            .map(|s| parse_waiver_tag_list(s))
            .unwrap_or_default();

        for p in 0..geo.prim_count() {
            if matches!(geo.topology.prim_kind(p), PrimKind::Instance { .. }) {
                continue;
            }
            let pts = geo.topology.prim_points(p);
            let Some(&first_pt) = pts.first() else {
                continue;
            };
            let Some(cid) = pt_comp_id[first_pt as usize] else {
                continue;
            };
            let mut p_tags = detail_tags.clone();
            if let Some(pc) = prim_col
                && let Some(s) = pc.get(p)
            {
                p_tags.extend(parse_waiver_tag_list(s));
            }
            if let Some(ptc) = pt_col {
                let mut pt_inter: Option<HashSet<String>> = None;
                for &pt in pts {
                    let tset = ptc
                        .get(pt as usize)
                        .map(|s| parse_waiver_tag_list(s))
                        .unwrap_or_default();
                    pt_inter = Some(match pt_inter {
                        None => tset,
                        Some(prev) => prev.intersection(&tset).cloned().collect(),
                    });
                }
                if let Some(pi) = pt_inter {
                    p_tags.extend(pi);
                }
            }
            comp_allow_with[cid] = Some(match comp_allow_with[cid].take() {
                None => p_tags,
                Some(prev) => prev.intersection(&p_tags).cloned().collect(),
            });
        }
    }

    let final_allow_with = comp_allow_with
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect();
    (comp_tags, final_allow_with)
}

fn detect_floating_and_intersections(
    geo: &Geometry,
    pt_comp_id: &[Option<usize>],
    comp_count: usize,
    resolved: ResolvedInspectionOptions,
    allow_intersect_pairs: &[[String; 2]],
    run_floating: bool,
    run_intersections: bool,
) -> FloatingAndIntersectionOutcome {
    if comp_count < 2 || geo.has_nan_or_inf() || (!run_floating && !run_intersections) {
        return FloatingAndIntersectionOutcome::default();
    }
    if comp_count > MAX_ASSEMBLY_COMPONENTS {
        return FloatingAndIntersectionOutcome {
            assembly_checks_skipped: true,
            ..Default::default()
        };
    }

    let allow_float_mask = resolve_prim_semantic_flag(geo, "allow_float");
    let allow_intersect_mask = resolve_prim_semantic_flag(geo, "allow_intersect");
    let mut comp_allow_float = vec![true; comp_count];
    let mut comp_allow_intersect = vec![true; comp_count];

    let positions = geo.positions();
    let mut comp_pts: Vec<Vec<Vec3>> = vec![Vec::new(); comp_count];
    let mut pt_local_idx = vec![0u32; geo.point_count()];
    for (pt_idx, &cid_opt) in pt_comp_id.iter().enumerate() {
        if let Some(cid) = cid_opt {
            pt_local_idx[pt_idx] = comp_pts[cid].len() as u32;
            comp_pts[cid].push(positions[pt_idx]);
        }
    }

    let mut comp_tris: Vec<Vec<[u32; 3]>> = vec![Vec::new(); comp_count];
    let mut comp_edge_sets: Vec<HashSet<(u32, u32)>> = vec![HashSet::new(); comp_count];
    let mut comp_prims = vec![0usize; comp_count];

    for prim_idx in 0..geo.prim_count() {
        let kind = geo.topology.prim_kind(prim_idx);
        if matches!(kind, PrimKind::Instance { .. }) {
            continue;
        }
        let pts = geo.topology.prim_points(prim_idx);
        let Some(&first_pt) = pts.first() else {
            continue;
        };
        let Some(cid) = pt_comp_id[first_pt as usize] else {
            continue;
        };
        comp_prims[cid] += 1;
        if !allow_float_mask
            .as_ref()
            .is_some_and(|m| m.get(prim_idx).copied().unwrap_or(false))
        {
            comp_allow_float[cid] = false;
        }
        if !allow_intersect_mask
            .as_ref()
            .is_some_and(|m| m.get(prim_idx).copied().unwrap_or(false))
        {
            comp_allow_intersect[cid] = false;
        }

        if kind == PrimKind::Polygon && pts.len() >= 3 {
            let l0 = pt_local_idx[pts[0] as usize];
            for k in 1..(pts.len() - 1) {
                let l1 = pt_local_idx[pts[k] as usize];
                let l2 = pt_local_idx[pts[k + 1] as usize];
                if l0 != l1 && l1 != l2 && l2 != l0 {
                    comp_tris[cid].push([l0, l1, l2]);
                    if run_intersections {
                        for (u, v) in [(l0, l1), (l1, l2), (l2, l0)] {
                            let key = if u < v { (u, v) } else { (v, u) };
                            comp_edge_sets[cid].insert(key);
                        }
                    }
                }
            }
            if !run_intersections {
                for i in 0..pts.len() {
                    let u = pt_local_idx[pts[i] as usize];
                    let v = pt_local_idx[pts[(i + 1) % pts.len()] as usize];
                    if u != v {
                        let key = if u < v { (u, v) } else { (v, u) };
                        comp_edge_sets[cid].insert(key);
                    }
                }
            }
        }
    }

    let mut comps: Vec<CompGeometry> = Vec::with_capacity(comp_count);
    for cid in 0..comp_count {
        let pts = std::mem::take(&mut comp_pts[cid]);
        let aabb = Aabb::from_points(&pts).unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO));
        let edges: Vec<(Vec3, Vec3)> = comp_edge_sets[cid]
            .iter()
            .map(|&(u, v)| (pts[u as usize], pts[v as usize]))
            .collect();
        let tris = std::mem::take(&mut comp_tris[cid]);
        let is_closed = if tris.is_empty() {
            false
        } else {
            let mut ec: HashMap<(u32, u32), (u8, u8)> = HashMap::with_capacity(tris.len() * 2);
            let mut signed_vol6 = 0.0f64;
            let origin = pts[tris[0][0] as usize].as_dvec3();
            for &[a, b, c] in &tris {
                let pa = pts[a as usize].as_dvec3() - origin;
                let pb = pts[b as usize].as_dvec3() - origin;
                let pc = pts[c as usize].as_dvec3() - origin;
                signed_vol6 += pa.dot(pb.cross(pc));
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let (key, fwd) = if u < v {
                        ((u, v), true)
                    } else {
                        ((v, u), false)
                    };
                    let entry = ec.entry(key).or_insert((0, 0));
                    if fwd {
                        entry.0 = entry.0.saturating_add(1);
                    } else {
                        entry.1 = entry.1.saturating_add(1);
                    }
                }
            }
            !ec.is_empty()
                && ec.values().all(|&(f, r)| f == 1 && r == 1)
                && signed_vol6.abs() > 1e-17
        };
        let trimesh = if !tris.is_empty() {
            let pverts: Vec<PVec> = pts.iter().map(|p| PVec::new(p.x, p.y, p.z)).collect();
            TriMesh::new(pverts, tris).ok()
        } else {
            None
        };
        let kdtree = if run_floating && trimesh.is_none() && pts.len() >= 32 {
            Some(KdTree::build(pts.clone()))
        } else {
            None
        };
        comps.push(CompGeometry {
            points: pts,
            prim_count: comp_prims[cid],
            aabb,
            edges,
            trimesh,
            is_closed,
            kdtree,
        });
    }

    let pt_allow_float_mask = resolve_point_semantic_flag(geo, "allow_float");
    let mut pt_comp_allow_float = vec![true; comp_count];
    for (pt_idx, &cid_opt) in pt_comp_id.iter().enumerate() {
        if let Some(cid) = cid_opt
            && !pt_allow_float_mask
                .as_ref()
                .is_some_and(|m| m.get(pt_idx).copied().unwrap_or(false))
        {
            pt_comp_allow_float[cid] = false;
        }
    }
    for cid in 0..comp_count {
        if comp_prims[cid] == 0 {
            comp_allow_float[cid] = pt_comp_allow_float[cid];
            comp_allow_intersect[cid] = false;
        }
    }

    // Build O(N log N) AABB BVH over all components so assemblies with 3,500..65,536 components
    // never suffer quadratic blowup and never silently skip verification!
    let comp_bvh = SegBvh::build_from_aabbs(comps.iter().enumerate().map(|(id, c)| (id, c.aabb)));

    let (
        intersecting_pairs,
        intersections_truncated,
        waived_intersecting_pairs,
        waived_intersections_truncated,
    ) = if run_intersections {
        let need_scoped = !allow_intersect_pairs.is_empty()
            || geo
                .get_attrib(AttributeDomain::Primitive, "allow_intersect_with")
                .is_some()
            || geo
                .get_attrib(AttributeDomain::Point, "allow_intersect_with")
                .is_some()
            || geo
                .get_attrib(AttributeDomain::Detail, "allow_intersect_with")
                .is_some();
        let (comp_tags, comp_allow_with) = if need_scoped {
            collect_component_tags_and_scoped_waivers(geo, pt_comp_id, comp_count, &comp_prims)
        } else {
            (
                vec![HashSet::new(); comp_count],
                vec![HashSet::new(); comp_count],
            )
        };
        let waivers = ScopedIntersectionWaivers {
            global_allow: &comp_allow_intersect,
            allow_with: &comp_allow_with,
            comp_tags: &comp_tags,
            allow_pairs: allow_intersect_pairs,
        };
        detect_component_intersections(&comps, &comp_bvh, &waivers, resolved)
    } else {
        (Vec::new(), false, 0, false)
    };
    if !run_floating {
        return FloatingAndIntersectionOutcome {
            floating: Vec::new(),
            intersecting_pairs,
            intersections_truncated,
            waived_intersections_truncated,
            assembly_checks_skipped: false,
            waived_floating_components: 0,
            waived_intersecting_pairs,
        };
    }

    let contact_tol = resolved.contact_tolerance.max(0.0);
    let ground_tol = resolved.ground_tolerance.max(0.0);
    let mut contact_dsu = DisjointSet::new(comp_count);

    // Phase 1: Union touching/intersecting components using O(N log N) AABB BVH broadphase + DSU pruning!
    let pad_tol = Vec3::splat(contact_tol);
    let mut nbr_cands: Vec<usize> = Vec::new();
    for i in 0..comp_count {
        nbr_cands.clear();
        let q_min = comps[i].aabb.min_vec() - pad_tol;
        let q_max = comps[i].aabb.max_vec() + pad_tol;
        comp_bvh.query_overlap(q_min, q_max, |j| {
            if j > i {
                nbr_cands.push(j);
            }
        });
        for &j in &nbr_cands {
            if contact_dsu.find(i) == contact_dsu.find(j) {
                continue;
            }
            if aabb_distance(&comps[i].aabb, &comps[j].aabb) > contact_tol {
                continue;
            }
            if pairwise_component_distance(&comps[i], &comps[j], contact_tol + 1e-4) <= contact_tol
            {
                contact_dsu.union(i, j);
            }
        }
    }

    // Group components by contact cluster and select the dominant main assembly
    let mut cluster_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..comp_count {
        let root = contact_dsu.find(i);
        cluster_members.entry(root).or_default().push(i);
    }
    if cluster_members.len() <= 1 {
        return FloatingAndIntersectionOutcome {
            floating: Vec::new(),
            intersecting_pairs,
            intersections_truncated,
            waived_intersections_truncated,
            assembly_checks_skipped: false,
            waived_floating_components: 0,
            waived_intersecting_pairs,
        };
    }

    let overall_min_y = comps
        .iter()
        .map(|c| c.aabb.min[1])
        .fold(f32::INFINITY, f32::min);
    let cluster_min_y: BTreeMap<usize, f32> = cluster_members
        .iter()
        .map(|(&root, members)| {
            let min_y = members
                .iter()
                .map(|&m| comps[m].aabb.min[1])
                .fold(f32::INFINITY, f32::min);
            (root, min_y)
        })
        .collect();
    // Treat clusters seated flush on `Y = 0` as grounded even when a deep foundation extends below `Y = -0.05`.
    let is_cluster_grounded = |root: usize| -> bool {
        let c_min_y = cluster_min_y[&root];
        (c_min_y >= -ground_tol && c_min_y <= ground_tol)
            || (c_min_y <= ground_tol && (c_min_y - overall_min_y) <= ground_tol)
    };

    let Some((&main_root, _)) =
        cluster_members
            .iter()
            .max_by(|(a_root, a_list), (b_root, b_list)| {
                let a_has_unwaived = a_list.iter().any(|&c| !comp_allow_float[c]);
                let b_has_unwaived = b_list.iter().any(|&c| !comp_allow_float[c]);
                let a_grounded = is_cluster_grounded(**a_root);
                let b_grounded = is_cluster_grounded(**b_root);
                let a_prims: usize = a_list.iter().map(|&c| comps[c].prim_count).sum();
                let b_prims: usize = b_list.iter().map(|&c| comps[c].prim_count).sum();
                let a_pts: usize = a_list.iter().map(|&c| comps[c].points.len()).sum();
                let b_pts: usize = b_list.iter().map(|&c| comps[c].points.len()).sum();
                (a_has_unwaived, a_grounded, a_prims, a_pts).cmp(&(
                    b_has_unwaived,
                    b_grounded,
                    b_prims,
                    b_pts,
                ))
            })
    else {
        return FloatingAndIntersectionOutcome {
            floating: Vec::new(),
            intersecting_pairs,
            intersections_truncated,
            waived_intersections_truncated,
            assembly_checks_skipped: false,
            waived_floating_components: 0,
            waived_intersecting_pairs,
        };
    };

    let main_set = &cluster_members[&main_root];
    let main_bvh = SegBvh::build_from_aabbs(main_set.iter().map(|&m| (m, comps[m].aabb)));
    let mut floating = Vec::new();
    let mut waived_floating_components = 0usize;
    for cid in 0..comp_count {
        let root = contact_dsu.find(cid);
        if root == main_root {
            continue;
        }
        // Do not flag disconnected components/clusters seated flush on the Y=0 ground plane
        // (aligns with `micro_floating_gap` so ground-seated rubble chunks aren't marked floating).
        if is_cluster_grounded(root) {
            continue;
        }
        if comp_allow_float[cid] {
            waived_floating_components += 1;
            continue;
        }
        // O(log N) best-first AABB BVH query against `main_set` so 3,500+ component assemblies stay fast.
        let mut best_d2 = f32::INFINITY;
        let q_min = comps[cid].aabb.min_vec();
        let q_max = comps[cid].aabb.max_vec();
        main_bvh.query_box(q_min, q_max, &mut best_d2, |m, cur_d2| {
            let cur_best = cur_d2.sqrt();
            let d = pairwise_component_distance(&comps[cid], &comps[m], cur_best);
            let d2 = d * d;
            if d2 < *cur_d2 {
                *cur_d2 = d2;
            }
        });
        let nearest = best_d2.sqrt();
        let comp_bounds = bounds_from_aabb(&comps[cid].aabb);
        let focus = padded_focus_bounds(
            comps[cid].aabb.min_vec(),
            comps[cid].aabb.max_vec(),
            nearest.min(0.25) * 1.5,
        );
        floating.push(FloatingComponentReport {
            component_index: cid,
            points: comps[cid].points.len(),
            primitives: comps[cid].prim_count,
            centroid: comps[cid].aabb.centroid(),
            nearest_distance: (nearest * 10_000.0).round() / 10_000.0,
            bounds: Some(comp_bounds),
            suggested_focus_bounds: Some(focus),
        });
    }

    FloatingAndIntersectionOutcome {
        floating,
        intersecting_pairs,
        intersections_truncated,
        waived_intersections_truncated,
        assembly_checks_skipped: false,
        waived_floating_components,
        waived_intersecting_pairs,
    }
}

pub fn analyze_topology_health_with_details(
    geo: &Geometry,
) -> (TopologyHealth, Vec<FloatingComponentReport>) {
    let bounds = geo
        .compute_bounds()
        .filter(Aabb::is_finite)
        .map(|b| bounds_from_aabb(&b));
    let resolved = InspectionOptions::default().resolve(bounds.as_ref());
    let (h, f, _, _) = analyze_topology_health_resolved(geo, resolved, &[]);
    (h, f)
}

pub fn analyze_topology_health_with_options(
    geo: &Geometry,
    options: &InspectionOptions,
) -> (TopologyHealth, Vec<FloatingComponentReport>) {
    let bounds = geo
        .compute_bounds()
        .filter(Aabb::is_finite)
        .map(|b| bounds_from_aabb(&b));
    let resolved = options.resolve(bounds.as_ref());
    let (h, f, _, _) =
        analyze_topology_health_resolved(geo, resolved, &options.allow_intersect_pairs);
    (h, f)
}

fn analyze_topology_health_resolved(
    geo: &Geometry,
    resolved: ResolvedInspectionOptions,
    allow_intersect_pairs: &[[String; 2]],
) -> (
    TopologyHealth,
    Vec<FloatingComponentReport>,
    Vec<IntersectingPairReport>,
    Option<BoundsReport>,
) {
    let has_nan = geo.has_nan_or_inf();
    let pt_count = geo.point_count();
    let prim_count = geo.prim_count();
    let positions = geo.positions();

    // Mark points exclusively used as PrimKind::Instance anchors so packed instance clouds
    // don't masquerade as disconnected surface mesh islands when polygons exist.
    let mut pt_used_by_surface = vec![false; pt_count];
    let mut pt_used_by_instance = vec![false; pt_count];
    let mut has_surface_prims = false;

    for prim_idx in 0..prim_count {
        let kind = geo.topology.prim_kind(prim_idx);
        let pts = geo.topology.prim_points(prim_idx);
        if matches!(kind, PrimKind::Instance { .. }) {
            for &pt in pts {
                pt_used_by_instance[pt as usize] = true;
            }
        } else {
            has_surface_prims = true;
            for &pt in pts {
                pt_used_by_surface[pt as usize] = true;
            }
        }
    }

    let marker_col = geo
        .get_attrib(AttributeDomain::Point, "marker")
        .and_then(|c| c.as_strings());
    let pt_is_marker: Vec<bool> = (0..pt_count)
        .map(|i| {
            !pt_used_by_surface[i]
                && !pt_used_by_instance[i]
                && marker_col
                    .and_then(|ms| ms.get(i))
                    .is_some_and(|s| !s.trim().is_empty())
        })
        .collect();

    let active_pt: Vec<bool> = (0..pt_count)
        .map(|i| {
            if pt_is_marker[i] {
                false
            } else if has_surface_prims {
                pt_used_by_surface[i] || !pt_used_by_instance[i]
            } else {
                !pt_used_by_instance[i]
            }
        })
        .collect();

    let mut dsu = DisjointSet::new(pt_count);
    for prim_idx in 0..prim_count {
        if matches!(geo.topology.prim_kind(prim_idx), PrimKind::Instance { .. }) {
            continue;
        }
        let pts = geo.topology.prim_points(prim_idx);
        if let Some(&first) = pts.first() {
            for &pt in &pts[1..] {
                dsu.union(first as usize, pt as usize);
            }
        }
    }

    let mut root_to_compact: BTreeMap<usize, usize> = BTreeMap::new();
    let mut pt_comp_id: Vec<Option<usize>> = vec![None; pt_count];
    for (i, &is_active) in active_pt.iter().enumerate() {
        if is_active {
            let r = dsu.find(i);
            let next_id = root_to_compact.len();
            let cid = *root_to_compact.entry(r).or_insert(next_id);
            pt_comp_id[i] = Some(cid);
        }
    }
    let connected_components = root_to_compact.len();

    let mut edge_counts: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut point_incident_poly_neighbors: Vec<Vec<(u32, u32)>> = vec![Vec::new(); pt_count];

    let mut polygon_count = 0usize;
    let mut degenerate_faces = 0usize;
    let mut self_loop_edges = 0usize;
    let mut topo_err_min = Vec3::splat(f32::INFINITY);
    let mut topo_err_max = Vec3::splat(f32::NEG_INFINITY);
    let mut mark_err_pt = |p: Vec3| {
        if p.is_finite() {
            topo_err_min = topo_err_min.min(p);
            topo_err_max = topo_err_max.max(p);
        }
    };

    for prim_idx in 0..prim_count {
        if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        polygon_count += 1;
        let pts = geo.topology.prim_points(prim_idx);
        let n = pts.len();
        if n < 3 {
            degenerate_faces += 1;
            for &pt in pts {
                mark_err_pt(positions[pt as usize]);
            }
            continue;
        }

        let p0 = positions[pts[0] as usize].as_dvec3();
        let mut has_duplicate_adj = false;
        let mut newell = glam::DVec3::ZERO;
        for i in 0..n {
            let u = pts[i];
            let v = pts[(i + 1) % n];
            let prev = pts[(i + n - 1) % n];
            if u == v {
                has_duplicate_adj = true;
                self_loop_edges += 1;
                mark_err_pt(positions[u as usize]);
            } else {
                let (key, is_forward) = if u < v {
                    ((u, v), true)
                } else {
                    ((v, u), false)
                };
                let entry = edge_counts.entry(key).or_insert((0, 0));
                if is_forward {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }

            point_incident_poly_neighbors[u as usize].push((prev, v));

            if !has_nan {
                // Center at `p0` and accumulate in f64 to prevent catastrophic cancellation away from origin.
                let pu = positions[u as usize].as_dvec3() - p0;
                let pv = positions[v as usize].as_dvec3() - p0;
                newell.x += (pu.y - pv.y) * (pu.z + pv.z);
                newell.y += (pu.z - pv.z) * (pu.x + pv.x);
                newell.z += (pu.x - pv.x) * (pu.y + pv.y);
            }
        }

        let double_area = newell.length();
        let double_area_tol = (2.0 * (resolved.min_triangle_area as f64)).max(0.0);
        if has_duplicate_adj || (!has_nan && double_area <= double_area_tol) {
            degenerate_faces += 1;
            for &pt in pts {
                mark_err_pt(positions[pt as usize]);
            }
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = self_loop_edges;
    for (&(u, v), &(fwd, rev)) in &edge_counts {
        let total = fwd + rev;
        if total == 1 {
            boundary_edges += 1;
        } else if total != 2 || fwd != 1 || rev != 1 {
            non_manifold_edges += 1;
            mark_err_pt(positions[u as usize]);
            mark_err_pt(positions[v as usize]);
        }
    }

    let mut non_manifold_vertices = 0usize;
    let mut nbr_first_corner: HashMap<u32, usize> = HashMap::new();
    for (pt_idx, corners) in point_incident_poly_neighbors.iter().enumerate() {
        if corners.len() <= 1 {
            continue;
        }
        nbr_first_corner.clear();
        let mut fan_dsu = DisjointSet::new(corners.len());
        for (i, &(a, b)) in corners.iter().enumerate() {
            for nbr in [a, b] {
                if let Some(&prev_i) = nbr_first_corner.get(&nbr) {
                    fan_dsu.union(prev_i, i);
                } else {
                    nbr_first_corner.insert(nbr, i);
                }
            }
        }
        if fan_dsu.count_roots() > 1 {
            non_manifold_vertices += 1;
            mark_err_pt(positions[pt_idx]);
        }
    }

    let topology_focus_bounds = (topo_err_min.is_finite() && topo_err_max.is_finite()).then(|| {
        let diag = geo
            .compute_bounds()
            .filter(Aabb::is_finite)
            .map(|b| (b.max_vec() - b.min_vec()).length())
            .unwrap_or(0.0);
        padded_focus_bounds(topo_err_min, topo_err_max, (diag * 0.05).max(1e-5))
    });

    let run_floating = resolved.level != InspectionLevel::Fast;
    let outcome = if run_floating || resolved.detect_intersections {
        detect_floating_and_intersections(
            geo,
            &pt_comp_id,
            connected_components,
            resolved,
            allow_intersect_pairs,
            run_floating,
            resolved.detect_intersections,
        )
    } else {
        FloatingAndIntersectionOutcome::default()
    };

    let is_manifold = polygon_count > 0
        && !has_nan
        && degenerate_faces == 0
        && non_manifold_edges == 0
        && non_manifold_vertices == 0;
    let is_watertight = is_manifold && boundary_edges == 0;

    let health = TopologyHealth {
        has_nan,
        is_manifold,
        is_watertight,
        connected_components,
        degenerate_faces,
        non_manifold_edges,
        non_manifold_vertices,
        boundary_edges,
        floating_components: outcome.floating.len(),
        intersecting_pairs: outcome.intersecting_pairs.len(),
        intersections_truncated: outcome.intersections_truncated,
        waived_intersections_truncated: outcome.waived_intersections_truncated,
        assembly_checks_skipped: outcome.assembly_checks_skipped,
        waived_floating_components: outcome.waived_floating_components,
        waived_intersecting_pairs: outcome.waived_intersecting_pairs,
    };
    (
        health,
        outcome.floating,
        outcome.intersecting_pairs,
        topology_focus_bounds,
    )
}

fn has_cd_variation(geo: &Geometry) -> bool {
    for domain in [
        AttributeDomain::Point,
        AttributeDomain::Vertex,
        AttributeDomain::Primitive,
    ] {
        if let Some(col) = geo.get_attrib(domain, "Cd") {
            if let Some(v4) = col.as_vec4()
                && !v4.is_empty()
            {
                let mut lo = v4[0];
                let mut hi = v4[0];
                let step = (v4.len() / 512).max(1);
                for &c in v4.iter().step_by(step) {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
                let diff = hi - lo;
                if diff.x.max(diff.y).max(diff.z) > 0.02 {
                    return true;
                }
            } else if let Some(v3) = col.as_vec3()
                && !v3.is_empty()
            {
                let mut lo = v3[0];
                let mut hi = v3[0];
                let step = (v3.len() / 512).max(1);
                for &c in v3.iter().step_by(step) {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
                let diff = hi - lo;
                if diff.x.max(diff.y).max(diff.z) > 0.02 {
                    return true;
                }
            }
        }
    }
    false
}

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let r = (v * 10_000.0).round() / 10_000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn summarize_scalars(
    domain: AttributeDomain,
    data_type: AttributeType,
    values: impl Iterator<Item = f64>,
) -> Option<AttributeFieldStats> {
    let mut count = 0usize;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut zeros = 0usize;

    for x in values {
        if !x.is_finite() {
            continue;
        }
        count += 1;
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
        if x.abs() <= 1e-6 {
            zeros += 1;
        }
        let delta = x - mean;
        mean += delta / count as f64;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }

    if count == 0 {
        return None;
    }
    let variance = (m2 / count as f64).max(0.0);
    Some(AttributeFieldStats {
        domain,
        data_type,
        count,
        min: round4(min_v),
        max: round4(max_v),
        mean: round4(mean),
        std_dev: round4(variance.sqrt()),
        zero_ratio: round4(zeros as f64 / count as f64),
    })
}

fn collect_attribute_stats(geo: &Geometry) -> BTreeMap<String, AttributeFieldStats> {
    let mut out = BTreeMap::new();
    for domain in [
        AttributeDomain::Point,
        AttributeDomain::Vertex,
        AttributeDomain::Primitive,
        AttributeDomain::Detail,
    ] {
        for (name, col) in geo.attribs(domain) {
            if matches!(
                name.as_str(),
                "P" | "N" | "uv" | "uv2" | "up" | "tangent" | "orient" | "scale"
            ) {
                continue;
            }
            let dtype = col.data_type();
            let stats = match dtype {
                AttributeType::F32 => col
                    .as_f32()
                    .and_then(|s| summarize_scalars(domain, dtype, s.iter().map(|&v| v as f64))),
                AttributeType::I32 => col
                    .as_i32()
                    .and_then(|s| summarize_scalars(domain, dtype, s.iter().map(|&v| v as f64))),
                AttributeType::Vec2 => col.as_vec2().and_then(|s| {
                    summarize_scalars(domain, dtype, s.iter().map(|v| v.length() as f64))
                }),
                AttributeType::Vec3 => col.as_vec3().and_then(|s| {
                    if name == "Cd" {
                        summarize_scalars(
                            domain,
                            dtype,
                            s.iter().map(|v| {
                                0.2126 * v.x as f64 + 0.7152 * v.y as f64 + 0.0722 * v.z as f64
                            }),
                        )
                    } else {
                        summarize_scalars(domain, dtype, s.iter().map(|v| v.length() as f64))
                    }
                }),
                AttributeType::Vec4 => col.as_vec4().and_then(|s| {
                    if name == "Cd" {
                        summarize_scalars(
                            domain,
                            dtype,
                            s.iter().map(|v| {
                                0.2126 * v.x as f64 + 0.7152 * v.y as f64 + 0.0722 * v.z as f64
                            }),
                        )
                    } else {
                        summarize_scalars(domain, dtype, s.iter().map(|v| v.length() as f64))
                    }
                }),
                AttributeType::Quat | AttributeType::Bool | AttributeType::String => None,
            };
            if let Some(st) = stats {
                out.insert(format!("{}.{name}", domain.as_str()), st);
            }
        }
    }
    out
}

fn geometry_polygon_area(geo: &Geometry) -> f64 {
    if geo.has_nan_or_inf() {
        return 0.0;
    }
    let positions = geo.positions();
    let mut total = 0.0f64;
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        let n = pts.len();
        if n < 3 {
            continue;
        }
        let mut newell = Vec3::ZERO;
        for i in 0..n {
            let pu = positions[pts[i] as usize];
            let pv = positions[pts[(i + 1) % n] as usize];
            newell.x += (pu.y - pv.y) * (pu.z + pv.z);
            newell.y += (pu.z - pv.z) * (pu.x + pv.x);
            newell.z += (pu.x - pv.x) * (pu.y + pv.y);
        }
        total += 0.5 * f64::from(newell.length());
    }
    total
}

fn compute_craft_hints(
    geo: &Geometry,
    bounds: Option<&BoundsReport>,
    health: &TopologyHealth,
    floating_details: &[FloatingComponentReport],
    attribute_stats: &BTreeMap<String, AttributeFieldStats>,
    resolved: ResolvedInspectionOptions,
) -> Vec<CraftHint> {
    let mut hints = Vec::new();
    let poly_count = (0..geo.prim_count())
        .filter(|&p| geo.topology.prim_kind(p) == PrimKind::Polygon)
        .count();

    if poly_count > 0 && !health.has_nan {
        // 1. Micro-floating gaps (detached components above contact_tolerance up to max(50mm, 5*contact_tol),
        //    or ground-plane hover above ground_tolerance up to 80mm)
        let micro_min = resolved.contact_tolerance.min(0.001);
        let micro_max = (resolved.contact_tolerance * 5.0).max(0.05);
        let micro_floating: Vec<&FloatingComponentReport> = floating_details
            .iter()
            .filter(|f| f.nearest_distance >= micro_min && f.nearest_distance <= micro_max)
            .collect();
        if !micro_floating.is_empty() {
            let min_gap_mm = micro_floating
                .iter()
                .map(|f| f.nearest_distance)
                .fold(f32::INFINITY, f32::min)
                * 1000.0;
            let focus_bounds = micro_floating
                .iter()
                .filter_map(|f| f.suggested_focus_bounds)
                .reduce(|acc, b| {
                    let lo = Vec3::from_array(acc.min).min(Vec3::from_array(b.min));
                    let hi = Vec3::from_array(acc.max).max(Vec3::from_array(b.max));
                    BoundsReport {
                        min: lo.to_array(),
                        max: hi.to_array(),
                        size: (hi - lo).to_array(),
                        centroid: ((lo + hi) * 0.5).to_array(),
                    }
                });
            hints.push(CraftHint {
                code: "micro_floating_gap".to_string(),
                message: format!(
                    "{} detached component(s) hover {:.2} mm from the main mesh",
                    micro_floating.len(),
                    min_gap_mm
                ),
                suggestion: "Snap sub-parts slightly into contact (overlap 2-5 mm), clamp per-chunk explode offset, or blast stray tiny shards.".to_string(),
                focus_bounds,
            });
        } else if let Some(b) = bounds
            && b.min[1] > resolved.ground_tolerance.min(0.002)
            && b.min[1] < 0.08
        {
            let lo = Vec3::new(b.min[0], 0.0, b.min[2]);
            let hi = Vec3::new(b.max[0], (b.min[1] * 3.0).max(0.05).min(b.max[1]), b.max[2]);
            hints.push(CraftHint {
                code: "micro_floating_gap".to_string(),
                message: format!(
                    "mesh bottom hovers {:.2} mm above Y=0 ground plane (bbox.min.y = {:.4})",
                    b.min[1] * 1000.0,
                    b.min[1]
                ),
                suggestion: "Translate down to Y=0 or ground cleanly with clip(origin=[0,0,0], normal=[0,1,0], keep=\"front\").".to_string(),
                focus_bounds: Some(padded_focus_bounds(lo, hi, 0.01)),
            });
        }

        // 2. Unbeveled sharp 90° architectural blockout (only when zero smooth/bevel dihedral edges exist)
        if (6..=20_000).contains(&poly_count) && geo.get_group("bevel_faces").is_none() {
            let prim_normals = geo.compute_prim_normals();
            let mut edge_faces: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
            for p_idx in 0..geo.prim_count() {
                if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
                    continue;
                }
                let pts = geo.topology.prim_points(p_idx);
                if pts.len() < 3 {
                    continue;
                }
                for k in 0..pts.len() {
                    let u = pts[k];
                    let v = pts[(k + 1) % pts.len()];
                    let key = if u < v { (u, v) } else { (v, u) };
                    edge_faces
                        .entry(key)
                        .and_modify(|e| {
                            if e.1 == usize::MAX {
                                e.1 = p_idx;
                            } else {
                                e.1 = usize::MAX - 1; // non-manifold
                            }
                        })
                        .or_insert((p_idx, usize::MAX));
                }
            }
            let mut hard_90_edges = 0usize;
            let mut smooth_or_bevel_edges = 0usize;
            for &(f0, f1) in edge_faces.values() {
                if f1 >= geo.prim_count() {
                    continue;
                }
                let n0 = prim_normals[f0];
                let n1 = prim_normals[f1];
                if n0.length_squared() < 1e-8 || n1.length_squared() < 1e-8 {
                    continue;
                }
                let d = n0.dot(n1).clamp(-1.0, 1.0);
                if d.abs() < 0.175 {
                    hard_90_edges += 1;
                } else if d > 0.26 && d < 0.996 {
                    smooth_or_bevel_edges += 1;
                }
            }
            if hard_90_edges >= 12 && smooth_or_bevel_edges == 0 {
                hints.push(CraftHint {
                    code: "unbeveled_sharp_box".to_string(),
                    message: format!(
                        "{hard_90_edges} razor-sharp 90° edges detected with zero bevel or curved transitions"
                    ),
                    suggestion: "Add bevel(width=0.01..0.04, segments=2) or subtle surface weathering so edges catch specular rim highlights.".to_string(),
                    focus_bounds: None,
                });
            }
        }

        // 3. Flat single-material uniform shading (zero material variety AND zero @Cd variation)
        // Intentional sculptural white-models (`clay`, `plaster`, `alabaster`, `white_model`, `gypsum`, `porcelain`)
        // are exempt so pure-geometry clay showcases are never pressured into adding noisy @Cd camouflage.
        if poly_count >= 24 {
            let unique_mats: HashSet<String> = geo
                .get_attrib(AttributeDomain::Primitive, "material")
                .and_then(|c| c.as_strings())
                .map(|s| {
                    s.iter()
                        .map(|m| m.trim().to_ascii_lowercase())
                        .filter(|m| !m.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let is_intentional_clay = unique_mats.len() == 1
                && unique_mats.iter().any(|m| {
                    matches!(
                        m.as_str(),
                        "clay"
                            | "white_clay"
                            | "sculpt_clay"
                            | "plaster"
                            | "alabaster"
                            | "white_model"
                            | "gypsum"
                            | "porcelain"
                            | "chalk"
                    )
                });
            if unique_mats.len() <= 1 && !is_intentional_clay && !has_cd_variation(geo) {
                hints.push(CraftHint {
                    code: "flat_uniform_appearance".to_string(),
                    message: format!(
                        "polygon mesh ({poly_count} prims) uses <= 1 material and has no @Cd color variation"
                    ),
                    suggestion: "Set @material = \"clay\" for pure white-models, split @material slots, or bake attrib_occlusion + measure(curvature) into Point @Cd.".to_string(),
                    focus_bounds: None,
                });
            }
        }

        // 3b. Stale or inverted shading normals check (stored Vertex/Point @N severely contradicting polygon face normals)
        let vtx_n = geo
            .get_attrib(AttributeDomain::Vertex, "N")
            .and_then(|c| c.as_vec3());
        let pt_n = if vtx_n.is_none() {
            geo.get_attrib(AttributeDomain::Point, "N")
                .and_then(|c| c.as_vec3())
        } else {
            None
        };
        if vtx_n.is_some() || pt_n.is_some() {
            let prim_normals = geo.compute_prim_normals();
            let mut checked_corners = 0usize;
            let mut inverted_corners = 0usize;
            for (p_idx, &fn_unit) in prim_normals.iter().enumerate().take(geo.prim_count()) {
                if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
                    continue;
                }
                if fn_unit.length_squared() < 0.5 {
                    continue;
                }
                let range = geo.topology.prim_vertex_range(p_idx);
                if range.len() < 3 {
                    continue;
                }
                for v_idx in range {
                    let sn = if let Some(vn) = vtx_n {
                        vn[v_idx]
                    } else if let Some(pn) = pt_n {
                        pn[geo.topology.vertex_to_point[v_idx] as usize]
                    } else {
                        Vec3::ZERO
                    };
                    let sn_u = sn.normalize_or_zero();
                    if sn_u != Vec3::ZERO {
                        checked_corners += 1;
                        if sn_u.dot(fn_unit) < -0.15 {
                            inverted_corners += 1;
                        }
                    }
                }
            }
            if checked_corners >= 12 && inverted_corners * 4 >= checked_corners {
                hints.push(CraftHint {
                    code: "stale_or_inverted_normals".to_string(),
                    message: format!(
                        "{inverted_corners}/{checked_corners} polygon vertex normals oppose their geometric face normals"
                    ),
                    suggestion: "Append normals(mode=\"face_weighted\", crease_angle_deg=42.0) (or reverse=true if winding is inverted) to restore crisp white-model shading.".to_string(),
                    focus_bounds: None,
                });
            }
        }

        // 3c. Coplanar same-facing overlapping polygon detector (catches visible Z-fighting duplicates!)
        if (2..=40_000).contains(&poly_count)
            && let Some((z_fight_pairs, z_focus)) = detect_coplanar_z_fighting_faces(geo)
        {
            hints.push(CraftHint {
                code: "coplanar_overlapping_faces".to_string(),
                message: format!(
                    "detected {z_fight_pairs} coplanar same-facing overlapping polygon pair(s) causing Z-fighting flicker"
                ),
                suggestion: "Inset or offset overlapping coplanar slabs by >= 1-2 mm, or fuse/boolean-union coplanar shells instead of stacking duplicate faces.".to_string(),
                focus_bounds: Some(z_focus),
            });
        }
    }

    // 4. Instanced prototype checks (collapsed/zero-area prototypes & heavy prototypes)
    if geo.instance_count() > 0 && !geo.prototypes.is_empty() {
        let mut counts = vec![0usize; geo.prototypes.len()];
        for p_idx in 0..geo.prim_count() {
            if let PrimKind::Instance { asset_id } = geo.topology.prim_kind(p_idx)
                && let Some(slot) = counts.get_mut(asset_id as usize)
            {
                *slot += 1;
            }
        }
        for (proto_id, &inst_cnt) in counts.iter().enumerate() {
            if inst_cnt == 0 {
                continue;
            }
            let proto = &geo.prototypes[proto_id];

            // 4a. Catch silently collapsed / zero-area prototypes (e.g. `grid(2,2)` shaped with `sin(u*PI)`)
            let max_extent = proto
                .compute_bounds()
                .filter(Aabb::is_finite)
                .map_or(0.0f32, |b| b.size_vec().max_element());
            let total_area = geometry_polygon_area(proto);
            if total_area < 1e-6 || max_extent < 1e-4 {
                hints.push(CraftHint {
                    code: "collapsed_instance_prototype".to_string(),
                    message: format!(
                        "prototype #{proto_id} (instanced {inst_cnt} time(s)) has collapsed geometry (polygon area = {total_area:.2e}, max extent = {max_extent:.2e})"
                    ),
                    suggestion: "Check prototype dimensions and vertex counts (`grid` rows/cols are vertex counts >= 2; use >= 3 when shaping with sin(u*PI) so edges do not collapse to zero area).".to_string(),
                    focus_bounds: None,
                });
            }

            // 4b. Heavy instanced prototype check (warns before solid-blob canopies blow up GPU triangle budget)
            if inst_cnt >= 10 {
                let tri_est: usize = (0..proto.prim_count())
                    .filter(|&p| proto.topology.prim_kind(p) == PrimKind::Polygon)
                    .map(|p| proto.topology.prim_points(p).len().saturating_sub(2))
                    .sum();
                if tri_est > 2_000 {
                    hints.push(CraftHint {
                        code: "heavy_instance_prototype".to_string(),
                        message: format!(
                            "prototype #{proto_id} has {tri_est} triangles instanced {inst_cnt} times ({} total tris)",
                            tri_est * inst_cnt
                        ),
                        suggestion: "Simplify prototype geometry or use open double_sided + alpha_cutoff MASK cards for dense foliage/scatters.".to_string(),
                        focus_bounds: None,
                    });
                }
            }
        }
    }

    // 5. Degenerate all-zero scalar F32 field check (e.g. Perlin sampled on integer grid or dead mask)
    for (key, st) in attribute_stats {
        if st.data_type != AttributeType::F32
            || st.count < 16
            || !matches!(
                st.domain,
                AttributeDomain::Point | AttributeDomain::Primitive
            )
        {
            continue;
        }
        let short_name = key.split_once('.').map_or(key.as_str(), |(_, n)| n);
        if matches!(
            short_name,
            "roughness"
                | "metallic"
                | "alpha_cutoff"
                | "pscale"
                | "curveu"
                | "area"
                | "perimeter"
                | "root_dist"
                | "contact_dist"
        ) {
            continue;
        }
        if st.std_dev <= 1e-5 && st.zero_ratio >= 0.999 {
            // Skip if the same field name is active (non-degenerate) on another domain (e.g. merge-padded copy)
            let active_elsewhere = attribute_stats.iter().any(|(other_k, other_st)| {
                other_k != key
                    && other_k
                        .split_once('.')
                        .is_some_and(|(_, other_short)| other_short == short_name)
                    && other_st.std_dev > 1e-5
            });
            if active_elsewhere {
                continue;
            }
            hints.push(CraftHint {
                code: "degenerate_field".to_string(),
                message: format!(
                    "field '{key}' is identically zero across all {} elements (min=0, max=0, std_dev=0)",
                    st.count
                ),
                suggestion: "Check noise frequency/offset (avoid integer lattice hits on Perlin/simplex), verify upstream mask thresholds, or inspect attribute_stats before driving geometry.".to_string(),
                focus_bounds: None,
            });
        }
    }

    // 6. Upstream `for_each` empty-selection or partial-skip diagnostics (never silently drop all panels!).
    if let Some(empty_node) = geo
        .get_attrib(AttributeDomain::Detail, "for_each_empty_node")
        .and_then(AttributeColumn::as_strings)
        .and_then(|v| v.first())
        .filter(|s| !s.trim().is_empty())
    {
        let empty_group = geo
            .get_attrib(AttributeDomain::Detail, "for_each_empty_group")
            .and_then(AttributeColumn::as_strings)
            .and_then(|v| v.first())
            .filter(|s| !s.trim().is_empty())
            .map(String::as_str);
        let group_note = empty_group
            .map(|g| format!(" (group '{g}' matched 0 elements)"))
            .unwrap_or_default();
        hints.push(CraftHint {
            code: "no_eligible_regions".to_string(),
            message: format!(
                "for_each node '{empty_node}' matched 0 eligible pieces{group_note}; no sub-assemblies were generated"
            ),
            suggestion: "Relax upstream region/group filters (e.g. min area/span or max_plane_distance), use a smaller kit, or set on_empty = \"error\" on for_each.".to_string(),
            focus_bounds: None,
        });
    }
    if let Some(skipped) = geo
        .get_attrib(AttributeDomain::Detail, "for_each_skipped_count")
        .and_then(AttributeColumn::as_i32)
        .and_then(|v| v.first().copied())
        .filter(|&n| n > 0)
    {
        hints.push(CraftHint {
            code: "for_each_skipped_pieces".to_string(),
            message: format!(
                "for_each skipped {skipped} failing piece(s) under on_error = \"skip\""
            ),
            suggestion: "Inspect failed piece IDs or switch on_error = \"abort\" to debug individual failing facets.".to_string(),
            focus_bounds: None,
        });
    }

    hints
}

fn clip_poly_half_plane(
    poly: &[[f64; 2]],
    inside: impl Fn([f64; 2]) -> bool,
    intersect: impl Fn([f64; 2], [f64; 2]) -> [f64; 2],
) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = *poly.last().unwrap();
    let mut prev_in = inside(prev);
    for &cur in poly {
        let cur_in = inside(cur);
        if cur_in {
            if !prev_in {
                out.push(intersect(prev, cur));
            }
            out.push(cur);
        } else if prev_in {
            out.push(intersect(prev, cur));
        }
        prev = cur;
        prev_in = cur_in;
    }
    out
}

fn triangle_area_in_unit_square(u0: Vec2, u1: Vec2, u2: Vec2) -> f64 {
    if !u0.is_finite() || !u1.is_finite() || !u2.is_finite() {
        return 0.0;
    }
    let p0 = [u0.x as f64, u0.y as f64];
    let p1 = [u1.x as f64, u1.y as f64];
    let p2 = [u2.x as f64, u2.y as f64];
    let min_x = p0[0].min(p1[0]).min(p2[0]);
    let max_x = p0[0].max(p1[0]).max(p2[0]);
    let min_y = p0[1].min(p1[1]).min(p2[1]);
    let max_y = p0[1].max(p1[1]).max(p2[1]);
    if max_x <= 0.0 || min_x >= 1.0 || max_y <= 0.0 || min_y >= 1.0 {
        return 0.0;
    }
    if min_x >= 0.0 && max_x <= 1.0 && min_y >= 0.0 && max_y <= 1.0 {
        return 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
    }

    let mut poly = vec![p0, p1, p2];
    poly = clip_poly_half_plane(
        &poly,
        |p| p[0] >= 0.0,
        |a, b| {
            let t = (0.0 - a[0]) / (b[0] - a[0]);
            [0.0, a[1] + t * (b[1] - a[1])]
        },
    );
    poly = clip_poly_half_plane(
        &poly,
        |p| p[0] <= 1.0,
        |a, b| {
            let t = (1.0 - a[0]) / (b[0] - a[0]);
            [1.0, a[1] + t * (b[1] - a[1])]
        },
    );
    poly = clip_poly_half_plane(
        &poly,
        |p| p[1] >= 0.0,
        |a, b| {
            let t = (0.0 - a[1]) / (b[1] - a[1]);
            [a[0] + t * (b[0] - a[0]), 0.0]
        },
    );
    poly = clip_poly_half_plane(
        &poly,
        |p| p[1] <= 1.0,
        |a, b| {
            let t = (1.0 - a[1]) / (b[1] - a[1]);
            [a[0] + t * (b[0] - a[0]), 1.0]
        },
    );
    if poly.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0f64;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * area2.abs()
}

pub fn analyze_uv_stats(geo: &Geometry) -> Option<UvStats> {
    let vtx_uv = geo
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(|c| c.as_vec2());
    let pt_uv = geo
        .get_attrib(AttributeDomain::Point, "uv")
        .and_then(|c| c.as_vec2());
    let has_uv = vtx_uv.is_some() || pt_uv.is_some();

    let vtx_uv2 = geo
        .get_attrib(AttributeDomain::Vertex, "uv2")
        .and_then(|c| c.as_vec2());
    let pt_uv2 = geo
        .get_attrib(AttributeDomain::Point, "uv2")
        .and_then(|c| c.as_vec2());
    let has_uv2 = vtx_uv2.is_some() || pt_uv2.is_some();

    if !has_uv && !has_uv2 {
        return None;
    }

    if !has_uv {
        return Some(UvStats {
            has_uv: false,
            has_uv2: true,
            ..Default::default()
        });
    }

    let positions = geo.positions();
    let uv_of = |v_idx: usize| -> Vec2 {
        if let Some(vuv) = vtx_uv {
            vuv[v_idx]
        } else if let Some(puv) = pt_uv {
            puv[geo.topology.vertex_to_point[v_idx] as usize]
        } else {
            Vec2::ZERO
        }
    };

    let prim_uv_island = geo
        .get_attrib(AttributeDomain::Primitive, "uv_island")
        .and_then(|c| c.as_i32());

    let mut total_poly_verts = 0usize;
    let mut oob_verts = 0usize;
    let mut coverage_sum = 0.0f64;
    let mut flipped_faces = 0usize;

    let mut td_count = 0usize;
    let mut td_mean = 0.0f64;
    let mut td_m2 = 0.0f64;

    let mut poly_prims: Vec<usize> = Vec::new();
    let mut explicit_islands: HashSet<i32> = HashSet::new();

    for prim_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        let range = geo.topology.prim_vertex_range(prim_idx);
        if range.len() < 3 {
            continue;
        }
        poly_prims.push(prim_idx);
        if let Some(isl_col) = prim_uv_island
            && let Some(&isl_id) = isl_col.get(prim_idx)
            && isl_id >= 0
        {
            explicit_islands.insert(isl_id);
        }

        for v_idx in range.clone() {
            total_poly_verts += 1;
            let uv = uv_of(v_idx);
            if !uv.is_finite() || uv.x < -1e-4 || uv.x > 1.0001 || uv.y < -1e-4 || uv.y > 1.0001 {
                oob_verts += 1;
            }
        }

        let n_v = range.len();
        let uvs_poly: Vec<Vec2> = range.clone().map(uv_of).collect();
        if uvs_poly.iter().any(|u| !u.is_finite()) {
            continue;
        }
        let mut poly_signed_area = 0.0f64;
        for i in 0..n_v {
            let ua = uvs_poly[i];
            let ub = uvs_poly[(i + 1) % n_v];
            poly_signed_area +=
                0.5 * (f64::from(ua.x) * f64::from(ub.y) - f64::from(ua.y) * f64::from(ub.x));
        }

        // Detect self-intersecting UV polygons (e.g. bowtie quads) where opposite-winding
        // triangles cancel in the Shoelace sum.
        let mut is_self_intersecting = false;
        if (4..=64).contains(&n_v) {
            let orient2d = |a: Vec2, b: Vec2, c: Vec2| -> f64 {
                (f64::from(b.x) - f64::from(a.x)) * (f64::from(c.y) - f64::from(a.y))
                    - (f64::from(b.y) - f64::from(a.y)) * (f64::from(c.x) - f64::from(a.x))
            };
            'si: for i in 0..n_v {
                let a = uvs_poly[i];
                let b = uvs_poly[(i + 1) % n_v];
                for j in (i + 2)..n_v {
                    if i == 0 && j + 1 == n_v {
                        continue;
                    }
                    let c = uvs_poly[j];
                    let d = uvs_poly[(j + 1) % n_v];
                    let o1 = orient2d(a, b, c);
                    let o2 = orient2d(a, b, d);
                    let o3 = orient2d(c, d, a);
                    let o4 = orient2d(c, d, b);
                    if ((o1 > 1e-10 && o2 < -1e-10) || (o1 < -1e-10 && o2 > 1e-10))
                        && ((o3 > 1e-10 && o4 < -1e-10) || (o3 < -1e-10 && o4 > 1e-10))
                    {
                        is_self_intersecting = true;
                        break 'si;
                    }
                }
            }
        }

        // Triangulate simple UV polygons via 2D ear-clipping so concave N-gons never overcount
        // coverage or inject phantom negative-winding notch triangles into `texel_density_cv`.
        let tri_indices: Vec<[usize; 3]> = if n_v == 3 {
            vec![[0, 1, 2]]
        } else if is_self_intersecting || poly_signed_area.abs() <= 1e-12 {
            (1..(n_v - 1)).map(|k| [0, k, k + 1]).collect()
        } else {
            let w_sign = if poly_signed_area < 0.0 {
                -1.0f64
            } else {
                1.0f64
            };
            let cross2 = |a: Vec2, b: Vec2, c: Vec2| -> f64 {
                ((f64::from(b.x) - f64::from(a.x)) * (f64::from(c.y) - f64::from(a.y))
                    - (f64::from(b.y) - f64::from(a.y)) * (f64::from(c.x) - f64::from(a.x)))
                    * w_sign
            };
            let pt_in_tri = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| -> bool {
                cross2(a, b, p) >= -1e-10 && cross2(b, c, p) >= -1e-10 && cross2(c, a, p) >= -1e-10
            };
            let mut rem: Vec<usize> = (0..n_v).collect();
            let mut tris = Vec::with_capacity(n_v - 2);
            let mut guard = n_v * n_v;
            while rem.len() > 3 && guard > 0 {
                guard -= 1;
                let m = rem.len();
                let mut clipped = false;
                for i in 0..m {
                    let ia = rem[(i + m - 1) % m];
                    let ib = rem[i];
                    let ic = rem[(i + 1) % m];
                    if cross2(uvs_poly[ia], uvs_poly[ib], uvs_poly[ic]) <= 1e-12 {
                        continue;
                    }
                    let any_inside = rem
                        .iter()
                        .copied()
                        .filter(|&k| k != ia && k != ib && k != ic)
                        .any(|k| pt_in_tri(uvs_poly[k], uvs_poly[ia], uvs_poly[ib], uvs_poly[ic]));
                    if !any_inside {
                        tris.push([ia, ib, ic]);
                        rem.remove(i);
                        clipped = true;
                        break;
                    }
                }
                if !clipped {
                    break;
                }
            }
            if rem.len() == 3 {
                tris.push([rem[0], rem[1], rem[2]]);
            } else if rem.len() > 3 {
                for k in 1..(rem.len() - 1) {
                    tris.push([rem[0], rem[k], rem[k + 1]]);
                }
            }
            tris
        };

        let mut neg_tris = 0usize;
        for [ia, ib, ic] in tri_indices {
            let va = range.start + ia;
            let vb = range.start + ib;
            let vc = range.start + ic;
            let pa = positions[geo.topology.vertex_to_point[va] as usize];
            let pb = positions[geo.topology.vertex_to_point[vb] as usize];
            let pc = positions[geo.topology.vertex_to_point[vc] as usize];
            let ua = uvs_poly[ia];
            let ub = uvs_poly[ib];
            let uc = uvs_poly[ic];

            let signed_area = 0.5
                * (((ub.x - ua.x) as f64) * ((uc.y - ua.y) as f64)
                    - ((ub.y - ua.y) as f64) * ((uc.x - ua.x) as f64));
            if signed_area < -1e-10 {
                neg_tris += 1;
            }
            let uv_area = signed_area.abs();
            if uv_area > 1e-12 {
                let clipped_area = triangle_area_in_unit_square(ua, ub, uc);
                if clipped_area > 1e-12 {
                    coverage_sum += clipped_area;
                }
            }

            let area_3d = 0.5 * ((pb - pa).cross(pc - pa)).length() as f64;
            if area_3d.is_finite() && area_3d > 1e-12 && uv_area > 1e-12 {
                let density = (uv_area / area_3d).sqrt();
                if density.is_finite() {
                    td_count += 1;
                    let delta = density - td_mean;
                    td_mean += delta / td_count as f64;
                    let delta2 = density - td_mean;
                    td_m2 += delta * delta2;
                }
            }
        }
        if poly_signed_area < -1e-10 {
            flipped_faces += n_v - 2;
        } else if is_self_intersecting {
            flipped_faces += neg_tris.max(1);
        }
    }

    let island_count = if prim_uv_island.is_some() && !explicit_islands.is_empty() {
        explicit_islands.len()
    } else if poly_prims.is_empty() {
        0
    } else {
        type UvEnd = (u32, i64, i64);
        let quant_uv = |uv: Vec2| -> (i64, i64) {
            if uv.is_finite() {
                (
                    (uv.x as f64 * 10_000.0).round() as i64,
                    (uv.y as f64 * 10_000.0).round() as i64,
                )
            } else {
                (0, 0)
            }
        };
        let mut dsu = DisjointSet::new(poly_prims.len());
        let mut edge_owner: HashMap<(UvEnd, UvEnd), usize> = HashMap::new();
        for (local_id, &prim_idx) in poly_prims.iter().enumerate() {
            let range = geo.topology.prim_vertex_range(prim_idx);
            let n = range.len();
            for i in 0..n {
                let va = range.start + i;
                let vb = range.start + (i + 1) % n;
                let pa = geo.topology.vertex_to_point[va];
                let pb = geo.topology.vertex_to_point[vb];
                let (ua_x, ua_y) = quant_uv(uv_of(va));
                let (ub_x, ub_y) = quant_uv(uv_of(vb));
                let ea = (pa, ua_x, ua_y);
                let eb = (pb, ub_x, ub_y);
                let key = if ea <= eb { (ea, eb) } else { (eb, ea) };
                if let Some(&prev_id) = edge_owner.get(&key) {
                    dsu.union(prev_id, local_id);
                } else {
                    edge_owner.insert(key, local_id);
                }
            }
        }
        dsu.count_roots()
    };

    let out_of_bounds_ratio = if total_poly_verts == 0 {
        0.0
    } else {
        round4(oob_verts as f64 / total_poly_verts as f64)
    };
    let texel_density_cv = if td_count == 0 || td_mean <= 1e-12 {
        0.0
    } else {
        let std_dev = (td_m2 / td_count as f64).max(0.0).sqrt();
        round4(std_dev / td_mean)
    };

    Some(UvStats {
        has_uv,
        has_uv2,
        island_count,
        coverage: round4(coverage_sum),
        out_of_bounds_ratio,
        flipped_faces,
        texel_density_cv,
    })
}

pub fn analyze_topology_health(geo: &Geometry) -> TopologyHealth {
    analyze_topology_health_with_details(geo).0
}

fn polygon_intersection_area_2d(poly_a: &[Vec2], poly_b: &[Vec2]) -> f32 {
    if poly_a.len() < 3 || poly_b.len() < 3 {
        return 0.0;
    }
    let clip_convex_tri = |mut subj: Vec<Vec2>, clip: [Vec2; 3]| -> f32 {
        // Ensure `clip` is CCW in 2D
        let cross_c = (clip[1] - clip[0]).perp_dot(clip[2] - clip[0]);
        if cross_c.abs() < 1e-10 {
            return 0.0;
        }
        let tri = if cross_c > 0.0 {
            clip
        } else {
            [clip[0], clip[2], clip[1]]
        };
        for e in 0..3 {
            if subj.len() < 3 {
                return 0.0;
            }
            let c0 = tri[e];
            let c1 = tri[(e + 1) % 3];
            let edge = c1 - c0;
            let mut next = Vec::with_capacity(subj.len() + 1);
            for k in 0..subj.len() {
                let s = subj[k];
                let p = subj[(k + subj.len() - 1) % subj.len()];
                let ds = edge.perp_dot(s - c0);
                let dp = edge.perp_dot(p - c0);
                if ds >= -1e-7 {
                    if dp < -1e-7 {
                        let t = dp / (dp - ds);
                        next.push(p + (s - p) * t);
                    }
                    next.push(s);
                } else if dp >= -1e-7 {
                    let t = dp / (dp - ds);
                    next.push(p + (s - p) * t);
                }
            }
            subj = next;
        }
        if subj.len() < 3 {
            return 0.0;
        }
        let mut twice_a = 0.0f32;
        for i in 0..subj.len() {
            let u = subj[i];
            let v = subj[(i + 1) % subj.len()];
            twice_a += u.perp_dot(v);
        }
        0.5 * twice_a.abs()
    };

    let mut total = 0.0f32;
    for ia in 1..(poly_a.len() - 1) {
        let ta = vec![poly_a[0], poly_a[ia], poly_a[ia + 1]];
        for ib in 1..(poly_b.len() - 1) {
            let tb = [poly_b[0], poly_b[ib], poly_b[ib + 1]];
            total += clip_convex_tri(ta.clone(), tb);
        }
    }
    total
}

pub(crate) fn detect_coplanar_z_fighting_faces(geo: &Geometry) -> Option<(usize, BoundsReport)> {
    struct PlaneFace<'a> {
        comp_root: usize,
        pts: &'a [u32],
        normal: Vec3,
        centroid: Vec3,
        min3: Vec3,
        max3: Vec3,
        area: f32,
        diag: f32,
    }

    let positions = geo.positions();
    let collider_i32 = geo
        .get_attrib(AttributeDomain::Primitive, "extra_collider")
        .and_then(|c| c.as_i32());
    let collider_f32 = geo
        .get_attrib(AttributeDomain::Primitive, "extra_collider")
        .and_then(|c| c.as_f32());
    let is_collider_prim = |p_idx: usize| -> bool {
        collider_i32.is_some_and(|v| v.get(p_idx).copied().unwrap_or(0) != 0)
            || collider_f32.is_some_and(|v| v.get(p_idx).copied().unwrap_or(0.0).abs() > 1e-6)
    };

    let mut dsu = DisjointSet::new(positions.len());
    let mut global_min_y = f32::INFINITY;
    for &p in positions {
        if p.y.is_finite() {
            global_min_y = global_min_y.min(p.y);
        }
    }
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon || is_collider_prim(p_idx) {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() >= 3 {
            let p0 = pts[0] as usize;
            for &pk in &pts[1..] {
                dsu.union(p0, pk as usize);
            }
        }
    }

    let mut buckets: HashMap<(i32, i32, i32, i32), Vec<PlaneFace<'_>>> = HashMap::new();
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon || is_collider_prim(p_idx) {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        let comp_root = dsu.find(pts[0] as usize);
        let p0 = positions[pts[0] as usize];
        let mut newell = Vec3::ZERO;
        let mut min3 = Vec3::splat(f32::INFINITY);
        let mut max3 = Vec3::splat(f32::NEG_INFINITY);
        let mut c_sum = Vec3::ZERO;
        for i in 0..pts.len() {
            let pu = positions[pts[i] as usize];
            let pv = positions[pts[(i + 1) % pts.len()] as usize];
            newell.x += (pu.y - pv.y) * (pu.z + pv.z);
            newell.y += (pu.z - pv.z) * (pu.x + pv.x);
            newell.z += (pu.x - pv.x) * (pu.y + pv.y);
            min3 = min3.min(pu);
            max3 = max3.max(pu);
            c_sum += pu;
        }
        let area = 0.5 * newell.length();
        if !area.is_finite() || area < 4e-4 {
            continue;
        }
        let n = newell / (2.0 * area);
        let centroid = c_sum / (pts.len() as f32);
        // Ignore downward-facing ground base caps clipped flush to `global_min_y`
        if n.y < -0.98 && (centroid.y - global_min_y).abs() < 2e-3 {
            continue;
        }
        let diag = (max3 - min3).length();
        if diag < 0.02 {
            continue;
        }
        let d = p0.dot(n);
        let qnx = (n.x * 20.0).round() as i32;
        let qny = (n.y * 20.0).round() as i32;
        let qnz = (n.z * 20.0).round() as i32;
        let qd = (d * 500.0).round() as i32;
        buckets
            .entry((qnx, qny, qnz, qd))
            .or_default()
            .push(PlaneFace {
                comp_root,
                pts,
                normal: n,
                centroid,
                min3,
                max3,
                area,
                diag,
            });
    }

    let mut pairs = 0usize;
    let mut focus_min = Vec3::splat(f32::INFINITY);
    let mut focus_max = Vec3::splat(f32::NEG_INFINITY);
    for list in buckets.values() {
        if list.len() < 2 || list.len() > 256 {
            continue;
        }
        for i in 0..list.len() {
            let a = &list[i];
            let up_ref = if a.normal.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            };
            let tu = up_ref.cross(a.normal).normalize_or_zero();
            let tv = a.normal.cross(tu).normalize_or_zero();
            let mut poly_a_2d: Option<Vec<Vec2>> = None;

            for b in &list[(i + 1)..] {
                if a.comp_root == b.comp_root {
                    continue;
                }
                if a.normal.dot(b.normal) < 0.998 {
                    continue;
                }
                if (b.centroid - a.centroid).dot(a.normal).abs() > 1.5e-4 {
                    continue;
                }
                if a.max3.x < b.min3.x - 1e-3
                    || b.max3.x < a.min3.x - 1e-3
                    || a.max3.y < b.min3.y - 1e-3
                    || b.max3.y < a.min3.y - 1e-3
                    || a.max3.z < b.min3.z - 1e-3
                    || b.max3.z < a.min3.z - 1e-3
                {
                    continue;
                }
                let min_diag = a.diag.min(b.diag);
                if a.centroid.distance(b.centroid) > 0.12 * min_diag {
                    continue;
                }
                let pa = poly_a_2d.get_or_insert_with(|| {
                    a.pts
                        .iter()
                        .map(|&pt| {
                            let p = positions[pt as usize];
                            Vec2::new(p.dot(tu), p.dot(tv))
                        })
                        .collect()
                });
                let pb: Vec<Vec2> = b
                    .pts
                    .iter()
                    .map(|&pt| {
                        let p = positions[pt as usize];
                        Vec2::new(p.dot(tu), p.dot(tv))
                    })
                    .collect();
                let inter_area = polygon_intersection_area_2d(pa, &pb);
                let larger_area = a.area.max(b.area);
                if inter_area > 0.72 * larger_area {
                    pairs += 1;
                    focus_min = focus_min.min(a.min3).min(b.min3);
                    focus_max = focus_max.max(a.max3).max(b.max3);
                    if pairs >= 32 {
                        return Some((pairs, padded_focus_bounds(focus_min, focus_max, 0.01)));
                    }
                }
            }
        }
    }

    (pairs > 0).then(|| (pairs, padded_focus_bounds(focus_min, focus_max, 0.01)))
}

impl GeoReport {
    /// Returns the highest-priority anomaly focus box (first floating component, first intersecting
    /// component pair, or first craft hint with spatial `focus_bounds`), ready to pass directly into
    /// `RenderOptions.focus_bounds`.
    pub fn primary_focus_bounds(&self) -> Option<BoundsReport> {
        self.topology_focus_bounds
            .or_else(|| {
                self.floating_details
                    .iter()
                    .find_map(|f| f.suggested_focus_bounds.or(f.bounds))
            })
            .or_else(|| {
                self.intersecting_pairs
                    .first()
                    .map(|p| p.suggested_focus_bounds)
            })
            .or_else(|| self.craft_hints.iter().find_map(|h| h.focus_bounds))
    }
}

/// Classifies a [`GeoReport`] into tiered `errors` / `warnings` / `hints` for standalone Spatial
/// Inspector workflows (`polyi validate` and MCP `validate_asset`).
pub fn build_validation_report(report: &GeoReport) -> ValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut hints = Vec::new();

    let h = report.topology_health;
    if report.counts.points == 0 && report.counts.primitives == 0 {
        errors.push(ValidationIssue {
            severity: ValidationSeverity::Error,
            code: "empty_geometry".to_string(),
            message: "geometry contains 0 points and 0 primitives".to_string(),
            suggestion: "Verify upstream node inputs, group filters, or blast/clip predicates."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.bounds,
            centroid: report.bounds.map(|b| b.centroid),
            suggested_focus_bounds: None,
        });
    }
    if h.has_nan {
        errors.push(ValidationIssue {
            severity: ValidationSeverity::Error,
            code: "nan_coordinates".to_string(),
            message: "geometry contains NaN or infinite point coordinates".to_string(),
            suggestion:
                "Check attrib_expr divisions, zero-length normalizations, or extreme deform angles."
                    .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.bounds,
            centroid: report.bounds.map(|b| b.centroid),
            suggested_focus_bounds: None,
        });
    }
    if h.degenerate_faces > 0 {
        let min_area = report
            .inspection
            .map_or(5e-10, |opts| opts.min_triangle_area);
        errors.push(ValidationIssue {
            severity: ValidationSeverity::Error,
            code: "degenerate_faces".to_string(),
            message: format!(
                "{} degenerate/zero-area polygon face(s) (area <= {min_area:.2e} m^2)",
                h.degenerate_faces
            ),
            suggestion: "Remove zero-area slivers, adjust boolean/clip alignment, or use --profile mechanical/miniature for sub-millimeter parts."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.topology_focus_bounds.or(report.bounds),
            centroid: report
                .topology_focus_bounds
                .or(report.bounds)
                .map(|b| b.centroid),
            suggested_focus_bounds: report.topology_focus_bounds,
        });
    }
    if h.non_manifold_edges > 0 {
        errors.push(ValidationIssue {
            severity: ValidationSeverity::Error,
            code: "non_manifold_edges".to_string(),
            message: format!(
                "{} non-manifold edge(s) detected (shared by >2 faces or inverted winding)",
                h.non_manifold_edges
            ),
            suggestion: "Inspect boolean/extrude/merge seams, separate kissing shells, or fix inverted face winding with normals(reverse=true)."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.topology_focus_bounds.or(report.bounds),
            centroid: report
                .topology_focus_bounds
                .or(report.bounds)
                .map(|b| b.centroid),
            suggested_focus_bounds: report.topology_focus_bounds,
        });
    }
    if h.non_manifold_vertices > 0 {
        errors.push(ValidationIssue {
            severity: ValidationSeverity::Error,
            code: "non_manifold_vertices".to_string(),
            message: format!(
                "{} non-manifold pinch vertex/vertices detected",
                h.non_manifold_vertices
            ),
            suggestion:
                "Avoid welding two distinct solids that touch only at a single corner vertex."
                    .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.topology_focus_bounds.or(report.bounds),
            centroid: report
                .topology_focus_bounds
                .or(report.bounds)
                .map(|b| b.centroid),
            suggested_focus_bounds: report.topology_focus_bounds,
        });
    }
    for ar in &report.assertion_results {
        if !ar.passed {
            errors.push(ValidationIssue {
                severity: ValidationSeverity::Error,
                code: "failed_assertion".to_string(),
                message: format!("assertion failed: '{}' ({})", ar.expr, ar.detail),
                suggestion:
                    "Adjust recipe parameters or geometry to satisfy the declared assertion."
                        .to_string(),
                component_index: None,
                nearest_distance: None,
                bounds: report.bounds,
                centroid: report.bounds.map(|b| b.centroid),
                suggested_focus_bounds: None,
            });
        }
    }

    // Warnings: assembly & delivery quality risks
    for f in &report.floating_details {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "floating_component".to_string(),
            message: format!(
                "component #{} ({} prims) floats {:.2} mm from the main assembly",
                f.component_index,
                f.primitives,
                f.nearest_distance * 1000.0
            ),
            suggestion:
                "Snap the component into contact, seat it on Y=0, or verify --contact-tolerance."
                    .to_string(),
            component_index: Some(f.component_index),
            nearest_distance: Some(f.nearest_distance),
            bounds: f.bounds,
            centroid: Some(f.centroid),
            suggested_focus_bounds: f.suggested_focus_bounds.or(f.bounds),
        });
    }
    for p in &report.intersecting_pairs {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "component_intersection".to_string(),
            message: format!(
                "components #{} and #{} interpenetrate ({} interior edge-triangle hit(s))",
                p.component_a, p.component_b, p.hit_count
            ),
            suggestion: "Add clearance between mating parts or fuse intentionally overlapping solids with boolean(mode=\"union\")."
                .to_string(),
            component_index: Some(p.component_a),
            nearest_distance: Some(0.0),
            bounds: Some(p.intersection_bounds),
            centroid: Some(p.intersection_bounds.centroid),
            suggested_focus_bounds: Some(p.suggested_focus_bounds),
        });
    }
    if h.assembly_checks_skipped {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "assembly_checks_skipped".to_string(),
            message: format!(
                "assembly floating & intersection checks were skipped because connected_components ({}) exceeds safety limit ({MAX_ASSEMBLY_COMPONENTS})",
                h.connected_components
            ),
            suggestion: "Pack repeated identical details with copy_to_points(pack_instances=true), boolean-union sub-assemblies, or inspect sub-modules individually so checks are never skipped."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.bounds,
            centroid: report.bounds.map(|b| b.centroid),
            suggested_focus_bounds: None,
        });
    }
    if h.intersections_truncated {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "intersections_truncated".to_string(),
            message: format!(
                "more than {} intersecting component pairs exist (report truncated at cap)",
                h.intersecting_pairs
            ),
            suggestion: "Resolve the reported component intersections and re-validate to inspect remaining pairs."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.bounds,
            centroid: report.bounds.map(|b| b.centroid),
            suggested_focus_bounds: None,
        });
    }
    if h.waived_intersections_truncated {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "waived_intersections_truncated".to_string(),
            message: format!(
                "more than {} waived intersecting component pairs exist (waived pair count truncated at cap)",
                h.waived_intersecting_pairs
            ),
            suggestion: "Prefer scoped @allow_intersect_with / [inspection].allow_intersect_pairs or reduce excess overlapping clusters."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.bounds,
            centroid: report.bounds.map(|b| b.centroid),
            suggested_focus_bounds: None,
        });
    }
    if h.boundary_edges > 0 {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "open_boundary_edges".to_string(),
            message: format!(
                "{} open boundary edge(s) detected (mesh is not watertight)",
                h.boundary_edges
            ),
            suggestion: "Cap open ends, enable caps=true on cylinder/sweep/revolve/loft, or solidify open shells with thicken."
                .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: report.bounds,
            centroid: report.bounds.map(|b| b.centroid),
            suggested_focus_bounds: None,
        });
    }
    if let Some(uv) = report.uv_stats
        && uv.flipped_faces > 0
    {
        warnings.push(ValidationIssue {
            severity: ValidationSeverity::Warning,
            code: "uv_flipped_faces".to_string(),
            message: format!("{} UV face(s) have inverted winding", uv.flipped_faces),
            suggestion:
                "Re-run uv_unwrap or fix negative UV scaling before baking textures or lightmaps."
                    .to_string(),
            component_index: None,
            nearest_distance: None,
            bounds: None,
            centroid: None,
            suggested_focus_bounds: None,
        });
    }

    for hint in &report.craft_hints {
        match hint.code.as_str() {
            "coplanar_overlapping_faces"
            | "stale_or_inverted_normals"
            | "collapsed_instance_prototype"
            | "no_eligible_regions"
            | "for_each_skipped_pieces" => {
                warnings.push(ValidationIssue {
                    severity: ValidationSeverity::Warning,
                    code: hint.code.clone(),
                    message: hint.message.clone(),
                    suggestion: hint.suggestion.clone(),
                    component_index: None,
                    nearest_distance: None,
                    bounds: hint.focus_bounds,
                    centroid: hint.focus_bounds.map(|b| b.centroid),
                    suggested_focus_bounds: hint.focus_bounds,
                });
            }
            "micro_floating_gap" if !report.floating_details.is_empty() => {
                // Already emitted per-component `floating_component` warnings above.
            }
            _ => {
                hints.push(ValidationIssue {
                    severity: ValidationSeverity::Hint,
                    code: hint.code.clone(),
                    message: hint.message.clone(),
                    suggestion: hint.suggestion.clone(),
                    component_index: None,
                    nearest_distance: None,
                    bounds: hint.focus_bounds,
                    centroid: hint.focus_bounds.map(|b| b.centroid),
                    suggested_focus_bounds: hint.focus_bounds,
                });
            }
        }
    }

    let summary = ValidationSummary {
        error_count: errors.len(),
        warning_count: warnings.len(),
        hint_count: hints.len(),
    };
    let passed = errors.is_empty();
    let strict_passed = errors.is_empty() && warnings.is_empty();
    let primary_focus_bounds = errors
        .iter()
        .find_map(|i| i.suggested_focus_bounds)
        .or_else(|| warnings.iter().find_map(|i| i.suggested_focus_bounds))
        .or_else(|| hints.iter().find_map(|i| i.suggested_focus_bounds));

    ValidationReport {
        passed,
        strict_passed,
        target: report.node.clone(),
        content_hash: report.content_hash.clone(),
        inspection: report.inspection,
        counts: report.counts,
        bounds: report.bounds,
        topology_health: report.topology_health,
        summary,
        errors,
        warnings,
        hints,
        primary_focus_bounds,
    }
}

/// Evaluates declarative assertions against an existing (possibly cached) [`GeoReport`].
pub fn evaluate_assertions_on_report(
    report: &mut GeoReport,
    assertions: &[String],
) -> Result<(), InspectError> {
    evaluate_assertions_with_geo(report, None, assertions)
}

/// Evaluates declarative assertions against a [`GeoReport`] with optional live [`Geometry`]
/// access for spatial contact/distance functions (`group_distance`, `group_contacts`).
pub fn evaluate_assertions_with_geo(
    report: &mut GeoReport,
    geo: Option<&Geometry>,
    assertions: &[String],
) -> Result<(), InspectError> {
    if assertions.is_empty() {
        report.assertions_passed = true;
        report.assertion_results.clear();
        return Ok(());
    }
    let mut all_passed = true;
    let mut results = Vec::with_capacity(assertions.len());
    for expr in assertions {
        let (passed, detail) = eval_single_assertion_with_geo(report, geo, expr)?;
        if !passed {
            all_passed = false;
        }
        results.push(AssertionResult {
            expr: expr.clone(),
            passed,
            detail,
        });
    }
    report.assertions_passed = all_passed;
    report.assertion_results = results;
    Ok(())
}

/// Builds a [`GeoReport`] for a node's evaluated geometry and optionally evaluates assertions.
pub fn inspect_geometry(
    node_name: impl Into<String>,
    geo: &Geometry,
    eval_time_ms: f64,
    cache_hit: bool,
    assertions: &[String],
) -> Result<GeoReport, InspectError> {
    inspect_geometry_with_options(
        node_name,
        geo,
        None,
        eval_time_ms,
        cache_hit,
        assertions,
        &InspectionOptions::default(),
    )
}

/// Builds a [`GeoReport`] reusing a precomputed [`ContentHash`] when already known by `polyinvoker-dag`.
pub fn inspect_geometry_with_hash(
    node_name: impl Into<String>,
    geo: &Geometry,
    precomputed_hash: Option<ContentHash>,
    eval_time_ms: f64,
    cache_hit: bool,
    assertions: &[String],
) -> Result<GeoReport, InspectError> {
    inspect_geometry_with_options(
        node_name,
        geo,
        precomputed_hash,
        eval_time_ms,
        cache_hit,
        assertions,
        &InspectionOptions::default(),
    )
}

/// Builds a [`GeoReport`] with explicit scale-aware [`InspectionOptions`] and inspection depth.
pub fn inspect_geometry_with_options(
    node_name: impl Into<String>,
    geo: &Geometry,
    precomputed_hash: Option<ContentHash>,
    eval_time_ms: f64,
    cache_hit: bool,
    assertions: &[String],
    options: &InspectionOptions,
) -> Result<GeoReport, InspectError> {
    options.validate()?;
    let effective_options = effective_options_for_assertions(options, assertions);
    #[cfg(not(target_arch = "wasm32"))]
    let inspect_start = std::time::Instant::now();

    let bounds = geo
        .compute_bounds()
        .filter(Aabb::is_finite)
        .map(|b| BoundsReport {
            min: b.min,
            max: b.max,
            size: b.size(),
            centroid: b.centroid(),
        });
    let resolved = effective_options.resolve(bounds.as_ref());

    let collect_schema = |domain: AttributeDomain| -> BTreeMap<String, AttributeType> {
        geo.attribs(domain)
            .iter()
            .map(|(k, v)| (k.clone(), v.data_type()))
            .collect()
    };

    let mut groups = BTreeMap::new();
    for (name, grp) in &geo.groups {
        let selected = grp.selected_count();
        let total = grp.len();
        let ratio = if total == 0 {
            0.0
        } else {
            ((selected as f64 / total as f64) * 10_000.0).round() / 10_000.0
        };
        groups.insert(
            name.clone(),
            GroupSummary {
                domain: grp.domain,
                selected_count: selected,
                total_count: total,
                ratio,
            },
        );
    }

    let (
        topology_health,
        floating_details,
        intersecting_pairs,
        topology_focus_bounds,
        uv_stats,
        attribute_stats,
        craft_hints,
    ) = match resolved.level {
        InspectionLevel::None => {
            let has_nan = geo.has_nan_or_inf();
            let health = TopologyHealth {
                has_nan,
                is_manifold: false,
                is_watertight: false,
                connected_components: 0,
                degenerate_faces: 0,
                non_manifold_edges: 0,
                non_manifold_vertices: 0,
                boundary_edges: 0,
                floating_components: 0,
                intersecting_pairs: 0,
                intersections_truncated: false,
                waived_intersections_truncated: false,
                assembly_checks_skipped: false,
                waived_floating_components: 0,
                waived_intersecting_pairs: 0,
            };
            (
                health,
                Vec::new(),
                Vec::new(),
                None,
                None,
                BTreeMap::new(),
                Vec::new(),
            )
        }
        InspectionLevel::Fast => {
            let (health, floating, inters, topo_fb) = analyze_topology_health_resolved(
                geo,
                resolved,
                &effective_options.allow_intersect_pairs,
            );
            (
                health,
                floating,
                inters,
                topo_fb,
                None,
                BTreeMap::new(),
                Vec::new(),
            )
        }
        InspectionLevel::Standard => {
            let (health, floating, inters, topo_fb) = analyze_topology_health_resolved(
                geo,
                resolved,
                &effective_options.allow_intersect_pairs,
            );
            let uv = analyze_uv_stats(geo);
            let attr_stats = BTreeMap::new();
            let hints = compute_craft_hints(
                geo,
                bounds.as_ref(),
                &health,
                &floating,
                &attr_stats,
                resolved,
            );
            (health, floating, inters, topo_fb, uv, attr_stats, hints)
        }
        InspectionLevel::Full => {
            let (health, floating, inters, topo_fb) = analyze_topology_health_resolved(
                geo,
                resolved,
                &effective_options.allow_intersect_pairs,
            );
            let uv = analyze_uv_stats(geo);
            let attr_stats = collect_attribute_stats(geo);
            let hints = compute_craft_hints(
                geo,
                bounds.as_ref(),
                &health,
                &floating,
                &attr_stats,
                resolved,
            );
            (health, floating, inters, topo_fb, uv, attr_stats, hints)
        }
    };

    let markers: Vec<String> = geo
        .get_attrib(AttributeDomain::Point, "marker")
        .and_then(|c| c.as_strings())
        .map(|ms| {
            ms.iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let content_hash = precomputed_hash
        .unwrap_or_else(|| geo.content_hash())
        .to_hex();

    #[cfg(not(target_arch = "wasm32"))]
    let inspect_ms = (elapsed_ms_since(inspect_start) * 1000.0).round() / 1000.0;
    #[cfg(target_arch = "wasm32")]
    let inspect_ms = 0.0;

    let mut report = GeoReport {
        node: node_name.into(),
        content_hash,
        eval_time_ms: (eval_time_ms * 1000.0).round() / 1000.0,
        inspect_time_ms: Some(inspect_ms),
        export_time_ms: None,
        total_eval_time_ms: None,
        hot_nodes: Vec::new(),
        cache_hit,
        report_cache_hit: false,
        inspection: Some(resolved),
        counts: ElementCounts {
            points: geo.point_count(),
            vertices: geo.vertex_count(),
            primitives: geo.prim_count(),
            instances: geo.instance_count(),
            prototypes: geo.prototypes.len(),
            markers: markers.len(),
        },
        bounds,
        attributes: AttributesReport {
            point: collect_schema(AttributeDomain::Point),
            vertex: collect_schema(AttributeDomain::Vertex),
            primitive: collect_schema(AttributeDomain::Primitive),
            detail: collect_schema(AttributeDomain::Detail),
        },
        attribute_stats,
        topology_health,
        uv_stats,
        floating_details,
        intersecting_pairs,
        topology_focus_bounds,
        craft_hints,
        markers,
        groups,
        assertions_passed: true,
        assertion_results: Vec::new(),
    };

    evaluate_assertions_with_geo(&mut report, Some(geo), assertions)?;

    Ok(report)
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec3};
    use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry};

    use super::*;

    fn make_unit_tetrahedron(offset: Vec3) -> Geometry {
        let pts = vec![
            offset + Vec3::new(0.0, 0.0, 0.0),
            offset + Vec3::new(1.0, 0.0, 0.0),
            offset + Vec3::new(0.0, 1.0, 0.0),
            offset + Vec3::new(0.0, 0.0, 1.0),
        ];
        let polys = vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]];
        Geometry::from_points_and_polygons(pts, &polys).unwrap()
    }

    #[test]
    fn closed_tetrahedron_is_watertight_and_manifold() {
        let mut tet = make_unit_tetrahedron(Vec3::ZERO);
        tet.insert_group(
            "base",
            AttributeDomain::Primitive,
            vec![true, false, false, false],
        )
        .unwrap();

        let report = inspect_geometry(
            "tet",
            &tet,
            0.42,
            false,
            &[
                "bbox.min.y >= -0.001".to_string(),
                "prim_count == 4 && point_count == 4".to_string(),
                "has_nan == false".to_string(),
                "is_manifold == true && is_watertight == true".to_string(),
                "connected_components == 1".to_string(),
                "floating_components == 0".to_string(),
                "groups.base.selected_count == 1".to_string(),
            ],
        )
        .unwrap();

        assert!(report.assertions_passed);
        assert!(report.topology_health.is_manifold);
        assert!(report.topology_health.is_watertight);
        assert_eq!(report.topology_health.boundary_edges, 0);
        assert_eq!(report.topology_health.non_manifold_edges, 0);
        assert_eq!(report.topology_health.non_manifold_vertices, 0);
    }

    #[test]
    fn open_sheet_is_manifold_but_not_watertight() {
        let quad = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
            &[vec![0, 3, 2, 1]],
        )
        .unwrap();
        let health = analyze_topology_health(&quad);
        assert!(health.is_manifold);
        assert!(!health.is_watertight);
        assert_eq!(health.boundary_edges, 4);
    }

    #[test]
    fn detects_flipped_face_and_pinch_vertex_and_failed_assertion() {
        let bad_winding = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
            &[vec![0, 1, 2], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]],
        )
        .unwrap();
        let h = analyze_topology_health(&bad_winding);
        assert!(!h.is_manifold);
        assert_eq!(h.non_manifold_edges, 3);

        let bowtie = Geometry::from_points_and_polygons(
            vec![
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(0.0, -1.0, 0.0),
            ],
            &[vec![0, 1, 2], vec![0, 3, 4]],
        )
        .unwrap();
        let hb = analyze_topology_health(&bowtie);
        assert_eq!(hb.non_manifold_vertices, 1);
        assert!(!hb.is_manifold);

        let rep = inspect_geometry(
            "bowtie",
            &bowtie,
            0.1,
            false,
            &["is_manifold == true".to_string()],
        )
        .unwrap();
        assert!(!rep.assertions_passed);
        assert!(!rep.assertion_results[0].passed);
    }

    #[test]
    fn detects_floating_component_distance_and_renders_valid_768_png() {
        // Two disjoint tetrahedra separated by 2.0m along +Y (top apex of tet0 is y=1.0, bottom of tet1 is y=2.5 -> distance = 1.5m!)
        let mut pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            // Second smaller hovering triangle at y = 2.5
            Vec3::new(0.0, 2.5, 0.0),
            Vec3::new(0.5, 2.5, 0.0),
            Vec3::new(0.0, 2.5, 0.5),
        ];
        let polys = vec![
            vec![0, 2, 1],
            vec![0, 1, 3],
            vec![0, 3, 2],
            vec![1, 2, 3],
            vec![4, 6, 5],
        ];
        let mut geo = Geometry::from_points_and_polygons(std::mem::take(&mut pts), &polys).unwrap();
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![
                "concrete".to_string(),
                "concrete".to_string(),
                "concrete".to_string(),
                "concrete".to_string(),
                "rust".to_string(),
            ]),
        )
        .unwrap();

        let rep = inspect_geometry("hover", &geo, 0.2, false, &[]).unwrap();
        assert_eq!(rep.topology_health.connected_components, 2);
        assert_eq!(rep.topology_health.floating_components, 1);
        assert!((rep.floating_details[0].nearest_distance - 1.5).abs() < 1e-3);

        let png_bytes = render_quad_sheet_png(&geo, &RenderOptions::default()).unwrap();
        assert_eq!(&png_bytes[0..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn point_cloud_and_polyline_without_polygons_are_not_manifold() {
        let pts_only = Geometry::with_points(vec![Vec3::ZERO, Vec3::X, Vec3::Y]);
        let h_pts = analyze_topology_health(&pts_only);
        assert!(!h_pts.is_manifold);
        assert!(!h_pts.is_watertight);

        let topo = polyinvoker_geo::Topology::from_raw(
            vec![0, 1, 2],
            vec![0, 3],
            vec![polyinvoker_geo::PrimKind::Polyline { closed: false }],
        )
        .unwrap();
        let poly =
            Geometry::from_raw(vec![Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0)], topo).unwrap();
        let h_poly = analyze_topology_health(&poly);
        assert!(!h_poly.is_manifold);
        assert!(!h_poly.is_watertight);
    }

    #[test]
    fn assertions_cap_recursion_short_circuit_and_non_finite_bounds_serialize() {
        let empty = Geometry::new();
        // Short-circuiting prevents `bbox.min.y` evaluation on 0-point geometry!
        let rep = inspect_geometry(
            "empty",
            &empty,
            0.0,
            false,
            &[
                "point_count == 0 || bbox.min.y >= 0.0".to_string(),
                "!(point_count > 0 && bbox.size.y > 1.0)".to_string(),
            ],
        )
        .unwrap();
        assert!(rep.assertions_passed);

        // Deeply nested `!` or `(` assertions fail cleanly without stack overflow
        let deep_parens = format!("{}true{}", "(".repeat(200), ")".repeat(200));
        assert!(eval_single_assertion(&rep, &deep_parens).is_err());
        let deep_nots = format!("{}true", "!".repeat(200));
        assert!(eval_single_assertion(&rep, &deep_nots).is_err());

        // Non-finite @P sets report.bounds to None so GeoReport JSON serialization never emits invalid null floats
        let nan_geo = Geometry::with_points(vec![Vec3::NAN]);
        let nan_rep = inspect_geometry("nan", &nan_geo, 0.0, false, &[]).unwrap();
        assert!(nan_rep.topology_health.has_nan);
        assert!(nan_rep.bounds.is_none());
    }

    #[test]
    fn craft_hints_catch_hover_sharp_box_and_flat_shading_without_false_positives() {
        // 1. Sharp un-beveled unit box hovering 3 cm above Y=0 -> triggers micro_floating_gap + unbeveled_sharp_box
        let hover_box = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(-0.5, 0.03, -0.5),
                Vec3::new(0.5, 0.03, -0.5),
                Vec3::new(0.5, 0.03, 0.5),
                Vec3::new(-0.5, 0.03, 0.5),
                Vec3::new(-0.5, 1.03, -0.5),
                Vec3::new(0.5, 1.03, -0.5),
                Vec3::new(0.5, 1.03, 0.5),
                Vec3::new(-0.5, 1.03, 0.5),
            ],
            &[
                vec![0, 1, 2, 3],
                vec![7, 6, 5, 4],
                vec![0, 4, 5, 1],
                vec![1, 5, 6, 2],
                vec![2, 6, 7, 3],
                vec![3, 7, 4, 0],
            ],
        )
        .unwrap();
        let rep1 = inspect_geometry("hover_box", &hover_box, 0.0, false, &[]).unwrap();
        let codes1: Vec<&str> = rep1.craft_hints.iter().map(|h| h.code.as_str()).collect();
        assert!(
            codes1.contains(&"micro_floating_gap"),
            "expected micro_floating_gap, got {codes1:?}"
        );
        assert!(
            codes1.contains(&"unbeveled_sharp_box"),
            "expected unbeveled_sharp_box, got {codes1:?}"
        );

        // 2. Grounded multi-face beveled/shaded mesh with @Cd variation -> ZERO craft_hints!
        let mut grounded = make_unit_tetrahedron(Vec3::ZERO);
        grounded
            .insert_attrib(
                AttributeDomain::Point,
                "Cd",
                AttributeColumn::from_vec4(vec![
                    glam::Vec4::new(0.2, 0.2, 0.2, 1.0),
                    glam::Vec4::new(0.8, 0.7, 0.6, 1.0),
                    glam::Vec4::new(0.5, 0.5, 0.5, 1.0),
                    glam::Vec4::new(0.9, 0.8, 0.7, 1.0),
                ]),
            )
            .unwrap();
        let rep2 = inspect_geometry("clean_tet", &grounded, 0.0, false, &[]).unwrap();
        assert!(
            rep2.craft_hints.is_empty(),
            "expected zero false-positive hints, got {:?}",
            rep2.craft_hints
        );
    }

    #[test]
    fn attribute_stats_reports_field_distribution_assertions_and_degenerate_zero_hint() {
        let pts: Vec<Vec3> = (0..20)
            .map(|i| Vec3::new(i as f32 * 0.1, 0.0, 0.0))
            .collect();
        let mut geo = Geometry::with_points(pts);
        let moss: Vec<f32> = (0..20)
            .map(|i| if i < 4 { 0.0 } else { (i as f32) / 19.0 })
            .collect();
        geo.insert_attrib(
            AttributeDomain::Point,
            "moss_mask",
            AttributeColumn::from_f32(moss),
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Point,
            "dead_noise",
            AttributeColumn::from_f32(vec![0.0; 20]),
        )
        .unwrap();

        let assertions = vec![
            "attrib.moss_mask.min == 0".to_string(),
            "attrib.moss_mask.max == 1".to_string(),
            "attrib.point.moss_mask.std_dev > 0.25".to_string(),
            "attrib.moss_mask.zero_ratio >= 0.19 && attrib.moss_mask.zero_ratio <= 0.21"
                .to_string(),
            "attrib.dead_noise.std_dev == 0".to_string(),
        ];
        let rep = inspect_geometry("field_check", &geo, 0.5, false, &assertions).unwrap();
        assert!(
            rep.assertions_passed,
            "results: {:?}",
            rep.assertion_results
        );

        let moss_st = rep.attribute_stats.get("point.moss_mask").unwrap();
        assert_eq!(moss_st.count, 20);
        assert_eq!(moss_st.min, 0.0);
        assert_eq!(moss_st.max, 1.0);
        assert!(moss_st.mean > 0.4 && moss_st.mean < 0.6);
        assert!(moss_st.std_dev > 0.25);

        // `dead_noise` (all zeros across 20 points) triggers `degenerate_field`, while `moss_mask` does not!
        let deg_hints: Vec<&CraftHint> = rep
            .craft_hints
            .iter()
            .filter(|h| h.code == "degenerate_field")
            .collect();
        assert_eq!(
            deg_hints.len(),
            1,
            "expected 1 degenerate_field hint, got {deg_hints:?}"
        );
        assert!(deg_hints[0].message.contains("point.dead_noise"));
    }

    #[test]
    fn shorthand_attrib_assertion_prefers_nonzero_primitive_domain_and_material_render_uses_cd_rgb()
    {
        let mut geo = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            &[vec![0, 1, 2, 3]],
        )
        .unwrap();
        // Simulate promoted primitive mask while a stale zero-filled point column also exists
        geo.insert_attrib(
            AttributeDomain::Point,
            "moss_mask",
            AttributeColumn::from_f32(vec![0.0; 4]),
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "moss_mask",
            AttributeColumn::from_f32(vec![0.65]),
        )
        .unwrap();
        // Paint bright crimson linear @Cd with alpha=1.0 (must render crimson, NOT moss-green!)
        geo.insert_attrib(
            AttributeDomain::Point,
            "Cd",
            AttributeColumn::from_vec4(vec![glam::Vec4::new(0.85, 0.04, 0.04, 1.0); 4]),
        )
        .unwrap();

        let rep = inspect_geometry(
            "domain_fallback_check",
            &geo,
            0.1,
            false,
            &[
                "attrib.moss_mask.mean > 0.5".to_string(),
                "attrib.primitive.moss_mask.mean > 0.5".to_string(),
                "attrib.point.moss_mask.mean == 0".to_string(),
            ],
        )
        .unwrap();
        assert!(
            rep.assertions_passed,
            "shorthand & explicit domain assertions should both pass: {:?}",
            rep.assertion_results
        );

        let png_bytes = render_quad_sheet_png(
            &geo,
            &RenderOptions {
                size: 256,
                color_mode: RenderColorMode::Material,
                outlines: false,
                show_grid: false,
                ..Default::default()
            },
        )
        .unwrap();
        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let bytes = &buf[..info.buffer_size()];
        // Front view tile (top-left quadrant) center pixel should be strongly red-dominant (R > 2*G)
        let cx = (info.width / 4) as usize;
        let cy = (info.height / 4) as usize;
        let stride = info.width as usize * 3;
        let idx = cy * stride + cx * 3;
        let (r, g, b) = (bytes[idx], bytes[idx + 1], bytes[idx + 2]);
        assert!(
            r > 120 && r > g.saturating_mul(2) && r > b.saturating_mul(2),
            "Material render must respect @Cd RGB albedo without legacy alpha moss tinting; got RGB=({r},{g},{b})"
        );
    }

    #[test]
    fn ground_flush_rubble_reports_zero_floating_while_airborne_chunks_still_flag() {
        // Main tetrahedron + 2 disconnected rubble tetrahedra seated flush on Y=0 ground plane
        let mut pts = Vec::new();
        let mut polys = Vec::new();
        let add_tet = |pts: &mut Vec<Vec3>, polys: &mut Vec<Vec<u32>>, offset: Vec3, scale: f32| {
            let base = pts.len() as u32;
            pts.extend_from_slice(&[
                offset + Vec3::new(0.0, 0.0, 0.0) * scale,
                offset + Vec3::new(1.0, 0.0, 0.0) * scale,
                offset + Vec3::new(0.0, 1.0, 0.0) * scale,
                offset + Vec3::new(0.0, 0.0, 1.0) * scale,
            ]);
            polys.extend_from_slice(&[
                vec![base, base + 2, base + 1],
                vec![base, base + 1, base + 3],
                vec![base, base + 3, base + 2],
                vec![base + 1, base + 2, base + 3],
            ]);
        };

        add_tet(&mut pts, &mut polys, Vec3::new(0.0, 0.0, 0.0), 1.0);
        add_tet(&mut pts, &mut polys, Vec3::new(2.2, 0.0, 0.0), 0.35);
        add_tet(&mut pts, &mut polys, Vec3::new(-1.8, 0.002, 0.5), 0.25);

        let grounded_rubble = Geometry::from_points_and_polygons(pts.clone(), &polys).unwrap();
        let rep_ground = inspect_geometry("rubble", &grounded_rubble, 0.1, false, &[]).unwrap();
        assert_eq!(rep_ground.topology_health.connected_components, 3);
        assert_eq!(
            rep_ground.topology_health.floating_components, 0,
            "ground-flush rubble must not be marked floating: {:?}",
            rep_ground.floating_details
        );
        assert!(rep_ground.floating_details.is_empty());

        // Now add an airborne chunk at Y = 0.8 -> MUST be flagged as floating!
        add_tet(&mut pts, &mut polys, Vec3::new(0.5, 0.8, 1.5), 0.2);
        let with_airborne = Geometry::from_points_and_polygons(pts, &polys).unwrap();
        let rep_air = inspect_geometry("rubble_air", &with_airborne, 0.1, false, &[]).unwrap();
        assert_eq!(rep_air.topology_health.connected_components, 4);
        assert_eq!(rep_air.topology_health.floating_components, 1);
    }

    #[test]
    fn craft_hints_catch_collapsed_instance_prototype() {
        // 1. Collapsed sliver prototype (like grid(2,2) + sin(u*PI) where width collapses to 0)
        let collapsed_sliver = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.12, 0.0),
                Vec3::new(0.0, 0.12, 0.0),
            ],
            &[vec![0, 1, 2, 3]],
        )
        .unwrap();
        let mut inst_geo = Geometry::with_points(vec![Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0)]);
        inst_geo
            .prototypes
            .push(std::sync::Arc::new(collapsed_sliver));
        let proto_id = 0u32;
        inst_geo.topology = polyinvoker_geo::Topology::from_raw(
            vec![0, 1],
            vec![0, 1, 2],
            vec![
                PrimKind::Instance { asset_id: proto_id },
                PrimKind::Instance { asset_id: proto_id },
            ],
        )
        .unwrap();

        let rep = inspect_geometry("collapsed_leaves", &inst_geo, 0.1, false, &[]).unwrap();
        let codes: Vec<&str> = rep.craft_hints.iter().map(|h| h.code.as_str()).collect();
        assert!(
            codes.contains(&"collapsed_instance_prototype"),
            "expected collapsed_instance_prototype hint, got {codes:?}"
        );

        // 2. Healthy quad prototype should NOT emit collapsed_instance_prototype
        let healthy_leaf = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(-0.04, 0.0, 0.0),
                Vec3::new(0.04, 0.0, 0.0),
                Vec3::new(0.04, 0.12, 0.0),
                Vec3::new(-0.04, 0.12, 0.0),
            ],
            &[vec![0, 1, 2, 3]],
        )
        .unwrap();
        let mut healthy_geo = Geometry::with_points(vec![Vec3::ZERO]);
        healthy_geo
            .prototypes
            .push(std::sync::Arc::new(healthy_leaf));
        let healthy_id = 0u32;
        healthy_geo.topology = polyinvoker_geo::Topology::from_raw(
            vec![0],
            vec![0, 1],
            vec![PrimKind::Instance {
                asset_id: healthy_id,
            }],
        )
        .unwrap();
        let rep_ok = inspect_geometry("healthy_leaves", &healthy_geo, 0.1, false, &[]).unwrap();
        assert!(
            !rep_ok
                .craft_hints
                .iter()
                .any(|h| h.code == "collapsed_instance_prototype"),
            "healthy prototype must not trigger collapsed_instance_prototype: {:?}",
            rep_ok.craft_hints
        );
    }

    #[test]
    fn metallic_specular_preview_brightens_specular_and_grazing_angles() {
        let make_angled_quad = |normal: Vec3, metallic: f32, roughness: f32| -> Geometry {
            let n = normal.normalize();
            let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let t = up.cross(n).normalize();
            let b = n.cross(t).normalize();
            let mut g = Geometry::from_points_and_polygons(
                vec![-t - b, t - b, t + b, -t + b],
                &[vec![0, 1, 2, 3]],
            )
            .unwrap();
            g.insert_attrib(
                AttributeDomain::Primitive,
                "base_color",
                AttributeColumn::from_vec3(vec![Vec3::new(0.68, 0.56, 0.34)]),
            )
            .unwrap();
            g.insert_attrib(
                AttributeDomain::Primitive,
                "metallic",
                AttributeColumn::from_f32(vec![metallic]),
            )
            .unwrap();
            g.insert_attrib(
                AttributeDomain::Primitive,
                "roughness",
                AttributeColumn::from_f32(vec![roughness]),
            )
            .unwrap();
            g
        };

        let sample_iso_center_luma = |geo: &Geometry| -> f32 {
            let png_bytes = render_quad_sheet_png(
                geo,
                &RenderOptions {
                    size: 128,
                    color_mode: RenderColorMode::Material,
                    outlines: false,
                    show_grid: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
            let mut reader = decoder.read_info().unwrap();
            let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            let bytes = &buf[..info.buffer_size()];
            let bpp = info.color_type.samples();
            // ISO quadrant is bottom-right: center at (3/4 width, 3/4 height)
            let cx = (info.width * 3 / 4) as usize;
            let cy = (info.height * 3 / 4) as usize;
            let idx = (cy * info.width as usize + cx) * bpp;
            0.2126 * f32::from(bytes[idx])
                + 0.7152 * f32::from(bytes[idx + 1])
                + 0.0722 * f32::from(bytes[idx + 2])
        };

        let iso_view = Vec3::new(1.0, 0.76, 1.0).normalize();
        let key_dir = Vec3::new(0.52, 0.76, 0.39).normalize();

        // 1. Specular peak angle (normal aligned with Blinn-Phong half-vector for ISO view)
        let spec_normal = (key_dir + iso_view).normalize();
        let brass_spec = sample_iso_center_luma(&make_angled_quad(spec_normal, 0.95, 0.18));
        let matte_spec = sample_iso_center_luma(&make_angled_quad(spec_normal, 0.0, 0.90));
        assert!(
            brass_spec > matte_spec + 20.0,
            "polished metallic quad should read visibly brighter at specular angle: brass={brass_spec:.1}, matte={matte_spec:.1}"
        );

        // 2. Grazing Fresnel angle (normal ~80 deg away from ISO view direction)
        let iso_right = Vec3::Y.cross(iso_view).normalize();
        let grazing_normal = (iso_right * 0.985 + iso_view * 0.17).normalize();
        let brass_grazing = sample_iso_center_luma(&make_angled_quad(grazing_normal, 0.95, 0.18));
        let matte_grazing = sample_iso_center_luma(&make_angled_quad(grazing_normal, 0.0, 0.90));
        assert!(
            brass_grazing > matte_grazing + 8.0,
            "polished metallic quad should read brighter at grazing Fresnel angle: brass={brass_grazing:.1}, matte={matte_grazing:.1}"
        );
    }

    #[test]
    fn uv_stats_assertions_and_uv_checker_rendering_cover_islands_oob_flips_and_missing_uv() {
        // 1. Two 1x1 quads in XY plane (front-facing +Z):
        //    Quad 0: clean [0, 0.5] x [0, 0.5] UV (area 0.25, positive winding, island 0)
        //    Quad 1: 2x wider UV [0.5, 1.5] x [0, 0.5] with FLIPPED winding (2 vertices out-of-bounds u=1.5 > 1.0, island 1)
        let mut geo = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(-1.0, -0.5, 0.0),
                Vec3::new(0.0, -0.5, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
                Vec3::new(-1.0, 0.5, 0.0),
                Vec3::new(0.0, -0.5, 0.0),
                Vec3::new(1.0, -0.5, 0.0),
                Vec3::new(1.0, 0.5, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
            ],
            &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(vec![
                // Quad 0: positive CCW UV in [0, 0.5]^2 -> area 0.25, density sqrt(0.25 / 1.0) = 0.5
                Vec2::new(0.0, 0.0),
                Vec2::new(0.5, 0.0),
                Vec2::new(0.5, 0.5),
                Vec2::new(0.0, 0.5),
                // Quad 1: flipped CW UV in [0.5, 1.5] x [0, 0.5] -> area 0.50 (clipped to [0,1]^2 = 0.25), density sqrt(0.5 / 1.0)
                Vec2::new(0.5, 0.5),
                Vec2::new(1.5, 0.5),
                Vec2::new(1.5, 0.0),
                Vec2::new(0.5, 0.0),
            ]),
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "uv2",
            AttributeColumn::from_vec2(vec![
                Vec2::new(0.05, 0.05),
                Vec2::new(0.45, 0.05),
                Vec2::new(0.45, 0.95),
                Vec2::new(0.05, 0.95),
                Vec2::new(0.55, 0.05),
                Vec2::new(0.95, 0.05),
                Vec2::new(0.95, 0.95),
                Vec2::new(0.55, 0.95),
            ]),
        )
        .unwrap();

        // Connectivity fallback (no @uv_island yet) -> 2 UV islands
        let rep_conn = inspect_geometry(
            "uv_conn",
            &geo,
            0.1,
            false,
            &[
                "uv.has_uv == true".to_string(),
                "uv.has_uv2 == true".to_string(),
                "uv.island_count == 2".to_string(),
                "uv.coverage >= 0.49 && uv.coverage <= 0.51".to_string(),
                "uv.out_of_bounds_ratio >= 0.24 && uv.out_of_bounds_ratio <= 0.26".to_string(),
                "uv.flipped_faces == 2".to_string(),
                "uv.texel_density_cv > 0.1".to_string(),
            ],
        )
        .unwrap();
        assert!(
            rep_conn.assertions_passed,
            "uv assertions failed: {:?}",
            rep_conn.assertion_results
        );
        let uv_st = rep_conn.uv_stats.expect("uv_stats must be present");
        assert!(uv_st.has_uv && uv_st.has_uv2);
        assert_eq!(uv_st.island_count, 2);
        assert_eq!(uv_st.flipped_faces, 2);

        // Explicit Primitive @uv_island overrides connectivity count
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "uv_island",
            AttributeColumn::from_i32(vec![7, 7]),
        )
        .unwrap();
        let rep_explicit = inspect_geometry(
            "uv_explicit",
            &geo,
            0.1,
            false,
            &["uv.island_count == 1".to_string()],
        )
        .unwrap();
        assert!(rep_explicit.assertions_passed);

        // 2. Render UvChecker on geometry WITH @uv (left quad inside [0,1], right quad partially OOB -> warm red/orange tint)
        let decode_png = |bytes: &[u8]| -> (u32, u32, usize, Vec<u8>) {
            let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
            let mut reader = decoder.read_info().unwrap();
            let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            let bpp = info.color_type.samples();
            (
                info.width,
                info.height,
                bpp,
                buf[..info.buffer_size()].to_vec(),
            )
        };
        let uv_png = render_quad_sheet_png(
            &geo,
            &RenderOptions {
                size: 256,
                color_mode: RenderColorMode::UvChecker,
                outlines: false,
                show_grid: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(&uv_png[0..8], b"\x89PNG\r\n\x1a\n");
        let (w, h, bpp, pixels) = decode_png(&uv_png);
        // Sample front-view (top-left 128x128 quadrant) right half (x ~ 88, y ~ 64 -> u > 1.0 OOB region)
        let oob_idx = ((h / 4) as usize * w as usize + (w * 3 / 8) as usize) * bpp;
        let (or, og, ob) = (pixels[oob_idx], pixels[oob_idx + 1], pixels[oob_idx + 2]);
        assert!(
            or > og + 25 && or > ob + 35,
            "OOB UV region should show warm red/orange tint, got RGB=({or},{og},{ob})"
        );

        // 3. Geometry WITHOUT @uv reports uv_stats = None, uv.has_uv == false, and renders dark magenta warning checker
        let no_uv_geo = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            &[vec![0, 1, 2, 3]],
        )
        .unwrap();
        let no_uv_rep = inspect_geometry(
            "no_uv",
            &no_uv_geo,
            0.1,
            false,
            &[
                "uv.has_uv == false".to_string(),
                "uv.has_uv2 == false".to_string(),
            ],
        )
        .unwrap();
        assert!(no_uv_rep.uv_stats.is_none());
        assert!(no_uv_rep.assertions_passed);

        let missing_png = render_quad_sheet_png(
            &no_uv_geo,
            &RenderOptions {
                size: 256,
                color_mode: RenderColorMode::UvChecker,
                outlines: false,
                show_grid: false,
                ..Default::default()
            },
        )
        .unwrap();
        let (mw, mh, mbpp, mpix) = decode_png(&missing_png);
        let mid_idx = ((mh / 4) as usize * mw as usize + (mw / 4) as usize) * mbpp;
        let (mr, mg, mb) = (mpix[mid_idx], mpix[mid_idx + 1], mpix[mid_idx + 2]);
        assert!(
            mr > mg + 10 && mb > mg + 8,
            "missing @uv should render dark magenta warning checker, got RGB=({mr},{mg},{mb})"
        );
    }

    #[test]
    fn clay_render_mode_strips_cd_casts_shadows_and_inspect_validates_white_models_and_normals() {
        // 1. Overhanging canopy above a grounded plinth painted neon magenta in @Cd:
        //    Clay mode must render neutral warm plaster (`|R - G| < 22`) AND cast a real directional shadow onto the plinth!
        let mut geo = Geometry::from_points_and_polygons(
            vec![
                // Lower 3x3 plinth top at Y = 0.2
                Vec3::new(-1.5, 0.2, -1.5),
                Vec3::new(-1.5, 0.2, 1.5),
                Vec3::new(1.5, 0.2, 1.5),
                Vec3::new(1.5, 0.2, -1.5),
                // Upper 1.4x1.4 canopy at Y = 1.2 shifted toward key light (+X, +Z)
                Vec3::new(-0.15, 1.2, -0.25),
                Vec3::new(-0.15, 1.2, 1.15),
                Vec3::new(1.25, 1.2, 1.15),
                Vec3::new(1.25, 1.2, -0.25),
            ],
            &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Point,
            "Cd",
            AttributeColumn::from_vec4(vec![glam::Vec4::new(1.0, 0.02, 0.95, 1.0); 8]),
        )
        .unwrap();

        let png_bytes = render_quad_sheet_png(
            &geo,
            &RenderOptions {
                size: 256,
                color_mode: RenderColorMode::Clay,
                outlines: false,
                show_grid: false,
                ..Default::default()
            },
        )
        .unwrap();
        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let bytes = &buf[..info.buffer_size()];
        let w = info.width as usize;
        let bpp = info.color_type.samples();

        let mut min_luma = 255.0f32;
        let mut max_luma = 0.0f32;
        for py in 156..232 {
            for px in 24..104 {
                let idx = (py * w + px) * bpp;
                let (r, g, b) = (
                    f32::from(bytes[idx]),
                    f32::from(bytes[idx + 1]),
                    f32::from(bytes[idx + 2]),
                );
                if r > 48.0 {
                    assert!(
                        (r - g).abs() < 22.0 && (g - b).abs() < 26.0,
                        "Clay mode must strip neon magenta @Cd to warm plaster, got RGB=({r},{g},{b})"
                    );
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    min_luma = min_luma.min(luma);
                    max_luma = max_luma.max(luma);
                }
            }
        }
        assert!(
            max_luma - min_luma > 45.0,
            "expected canopy to cast directional key-light shadow onto plinth in Clay Top view (min={min_luma:.1}, max={max_luma:.1})"
        );

        // 2. Corrupt inverted Vertex `@N` triggers `stale_or_inverted_normals`, while intentional `@material = "white_model"` suppresses `flat_uniform_appearance`!
        let mut bad_tet = make_unit_tetrahedron(Vec3::ZERO);
        let flip_n: Vec<Vec3> = (0..bad_tet.prim_count())
            .flat_map(|p| {
                let n = -bad_tet.compute_prim_normals()[p];
                std::iter::repeat_n(n, bad_tet.topology.prim_points(p).len())
            })
            .collect();
        bad_tet
            .insert_attrib(
                AttributeDomain::Vertex,
                "N",
                AttributeColumn::from_vec3(flip_n),
            )
            .unwrap();
        let rep_bad = inspect_geometry("bad_n", &bad_tet, 0.1, false, &[]).unwrap();
        assert!(
            rep_bad
                .craft_hints
                .iter()
                .any(|h| h.code == "stale_or_inverted_normals"),
            "expected stale_or_inverted_normals hint, got {:?}",
            rep_bad.craft_hints
        );

        // 3. Coplanar same-facing duplicate quads trigger `coplanar_overlapping_faces` Z-fighting hint
        let dup_quads = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.05, 0.0, 0.05),
                Vec3::new(0.95, 0.0, 0.05),
                Vec3::new(0.95, 0.0, 0.95),
                Vec3::new(0.05, 0.0, 0.95),
            ],
            &[vec![0, 3, 2, 1], vec![4, 7, 6, 5]],
        )
        .unwrap();
        let rep_z = inspect_geometry("z_fight", &dup_quads, 0.1, false, &[]).unwrap();
        assert!(
            rep_z
                .craft_hints
                .iter()
                .any(|h| h.code == "coplanar_overlapping_faces"),
            "expected coplanar_overlapping_faces hint, got {:?}",
            rep_z.craft_hints
        );

        // 4. Multi-view `Orbit6` (`3x2`) and `Diagnostic` (`2x2`) sheets decode with exact dimensions
        let orbit6_png = render_quad_sheet_png(
            &geo,
            &RenderOptions {
                size: 256,
                color_mode: RenderColorMode::Clay,
                view_preset: RenderViewPreset::Orbit6,
                ..Default::default()
            },
        )
        .unwrap();
        let dec6 = png::Decoder::new(std::io::Cursor::new(&orbit6_png));
        let info6 = dec6.read_info().unwrap();
        assert_eq!(info6.info().width, 384);
        assert_eq!(info6.info().height, 256);

        let diag_png = render_quad_sheet_png(
            &geo,
            &RenderOptions {
                size: 256,
                view_preset: RenderViewPreset::Diagnostic,
                ..Default::default()
            },
        )
        .unwrap();
        let dec_d = png::Decoder::new(std::io::Cursor::new(&diag_png));
        let info_d = dec_d.read_info().unwrap();
        assert_eq!(info_d.info().width, 256);
        assert_eq!(info_d.info().height, 256);
    }

    #[test]
    fn scale_aware_inspection_profiles_catch_2mm_gaps_and_avoid_mm_false_degenerates() {
        // 1. Two 100 mm tetrahedra separated by 2 mm (0.002 m):
        //    Standard (10 mm tolerance) treats them as touching; Mechanical (0.5 mm) and Auto
        //    catch the detached part and emit spatial bounds + suggested_focus_bounds.
        let mut pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.10, 0.0, 0.0),
            Vec3::new(0.0, 0.10, 0.0),
            Vec3::new(0.0, 0.0, 0.10),
        ];
        let base_pts = pts.clone();
        for p in base_pts {
            pts.push(p + Vec3::new(0.0, 0.102, 0.0)); // 2 mm gap above apex
        }
        let polys = vec![
            vec![0, 2, 1],
            vec![0, 1, 3],
            vec![0, 3, 2],
            vec![1, 2, 3],
            vec![4, 6, 5],
            vec![4, 5, 7],
            vec![4, 7, 6],
            vec![5, 6, 7],
        ];
        let geo = Geometry::from_points_and_polygons(pts, &polys).unwrap();

        let rep_std = inspect_geometry_with_options(
            "asm",
            &geo,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions::default(),
        )
        .unwrap();
        assert_eq!(rep_std.topology_health.floating_components, 0);

        let rep_mech = inspect_geometry_with_options(
            "asm",
            &geo,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions {
                profile: InspectionProfile::Mechanical,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_mech.topology_health.floating_components, 1);
        let flt = &rep_mech.floating_details[0];
        assert!((flt.nearest_distance - 0.002).abs() < 0.0005);
        assert!(flt.bounds.is_some());
        assert!(flt.suggested_focus_bounds.is_some());
        assert!(rep_mech.primary_focus_bounds().is_some());

        let rep_auto = inspect_geometry_with_options(
            "asm",
            &geo,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions {
                profile: InspectionProfile::Auto,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_auto.topology_health.floating_components, 1);

        // 2. Millimeter-scale precision tetrahedron (edge = 0.02 mm => face area ~2e-10 m^2):
        //    Standard (min_triangle_area = 5e-10) flags degenerate faces; Mechanical/Miniature pass!
        let tiny_pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.00002, 0.0, 0.0),
            Vec3::new(0.0, 0.00002, 0.0),
            Vec3::new(0.0, 0.0, 0.00002),
        ];
        let tiny_polys = vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]];
        let tiny = Geometry::from_points_and_polygons(tiny_pts, &tiny_polys).unwrap();
        let tiny_std = inspect_geometry("tiny", &tiny, 0.0, false, &[]).unwrap();
        assert!(tiny_std.topology_health.degenerate_faces > 0);

        let tiny_mech = inspect_geometry_with_options(
            "tiny",
            &tiny,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions {
                profile: InspectionProfile::Mechanical,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tiny_mech.topology_health.degenerate_faces, 0);
        assert!(tiny_mech.topology_health.is_manifold);
        assert!(tiny_mech.topology_health.is_watertight);

        // 3. InspectionLevel::Fast skips BVH floating components; InspectionLevel::None skips topology.
        let rep_fast = inspect_geometry_with_options(
            "asm",
            &geo,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions {
                profile: InspectionProfile::Mechanical,
                level: InspectionLevel::Fast,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rep_fast.topology_health.is_manifold);
        assert_eq!(rep_fast.topology_health.floating_components, 0);
        assert!(rep_fast.craft_hints.is_empty());

        let rep_none = inspect_geometry_with_options(
            "asm",
            &geo,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions {
                level: InspectionLevel::None,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_none.counts.primitives, 8);
        assert_eq!(rep_none.topology_health.connected_components, 0);
    }

    #[test]
    fn detect_intersections_catches_penetration_ignores_flush_contact_and_builds_tiered_validation()
    {
        fn box_mesh(min: Vec3, max: Vec3) -> (Vec<Vec3>, Vec<Vec<u32>>) {
            let pts = vec![
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(min.x, max.y, max.z),
            ];
            let quads = vec![
                vec![0, 3, 2, 1],
                vec![4, 5, 6, 7],
                vec![0, 1, 5, 4],
                vec![2, 3, 7, 6],
                vec![0, 4, 7, 3],
                vec![1, 2, 6, 5],
            ];
            (pts, quads)
        }
        fn merge_two(a: (Vec<Vec3>, Vec<Vec<u32>>), b: (Vec<Vec3>, Vec<Vec<u32>>)) -> Geometry {
            let off = a.0.len() as u32;
            let mut pts = a.0;
            pts.extend(b.0);
            let mut polys = a.1;
            for mut p in b.1 {
                for idx in &mut p {
                    *idx += off;
                }
                polys.push(p);
            }
            Geometry::from_points_and_polygons(pts, &polys).unwrap()
        }

        let opts = InspectionOptions {
            profile: InspectionProfile::Mechanical,
            detect_intersections: true,
            ..Default::default()
        };

        // 1. Flush stacked cubes (touching cleanly on Y = 0.10): ZERO intersections!
        let flush = merge_two(
            box_mesh(Vec3::ZERO, Vec3::splat(0.10)),
            box_mesh(Vec3::new(0.0, 0.10, 0.0), Vec3::new(0.10, 0.20, 0.10)),
        );
        let rep_flush = inspect_geometry_with_options(
            "flush",
            &flush,
            None,
            0.0,
            false,
            &["intersecting_pairs == 0".to_string()],
            &opts,
        )
        .unwrap();
        assert_eq!(rep_flush.topology_health.intersecting_pairs, 0);
        assert!(rep_flush.assertions_passed);

        // 2. Regression H1: Flush L-bracket + resting block (3-axis AABB overlap, zero penetration) => 0 intersections!
        let l_bracket = merge_two(
            box_mesh(Vec3::new(-0.10, -0.02, 0.0), Vec3::new(0.10, 0.0, 0.10)),
            box_mesh(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.10, 0.10, 0.10)),
        );
        let rep_l =
            inspect_geometry_with_options("l_bracket", &l_bracket, None, 0.0, false, &[], &opts)
                .unwrap();
        assert_eq!(
            rep_l.topology_health.intersecting_pairs, 0,
            "{:?}",
            rep_l.intersecting_pairs
        );

        // 3. Regression H1: 1.8 mm shaft penetration into a 120 mm plate under Mechanical profile => caught!
        let shaft_overlap = merge_two(
            box_mesh(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.12, 0.12, 0.12)),
            box_mesh(Vec3::new(0.1182, 0.04, 0.04), Vec3::new(0.24, 0.08, 0.08)),
        );
        let rep_shaft = inspect_geometry_with_options(
            "shaft_overlap",
            &shaft_overlap,
            None,
            0.0,
            false,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(rep_shaft.topology_health.intersecting_pairs, 1);

        // 4. Regression H1: Solid cube completely enclosed inside a larger closed solid cube => caught!
        let enclosed = merge_two(
            box_mesh(Vec3::new(0.0, 0.0, 0.0), Vec3::splat(0.20)),
            box_mesh(Vec3::new(0.05, 0.05, 0.05), Vec3::splat(0.15)),
        );
        let rep_enclosed =
            inspect_geometry_with_options("enclosed", &enclosed, None, 0.0, false, &[], &opts)
                .unwrap();
        assert_eq!(rep_enclosed.topology_health.intersecting_pairs, 1);

        // 5. Regression H1: Small cube sitting in the empty cavity of a watertight thick-walled hollow cup
        //    (1 closed component whose AABB strictly contains the cube) => 0 intersections!
        let cup_pts = vec![
            // Outer bottom (0..4) & outer top (4..8)
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.2, 0.0, 0.0),
            Vec3::new(0.2, 0.0, 0.2),
            Vec3::new(0.0, 0.0, 0.2),
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(0.2, 0.2, 0.0),
            Vec3::new(0.2, 0.2, 0.2),
            Vec3::new(0.0, 0.2, 0.2),
            // Inner bottom (8..12) & inner top (12..16)
            Vec3::new(0.02, 0.02, 0.02),
            Vec3::new(0.18, 0.02, 0.02),
            Vec3::new(0.18, 0.02, 0.18),
            Vec3::new(0.02, 0.02, 0.18),
            Vec3::new(0.02, 0.2, 0.02),
            Vec3::new(0.18, 0.2, 0.02),
            Vec3::new(0.18, 0.2, 0.18),
            Vec3::new(0.02, 0.2, 0.18),
        ];
        let cup_quads = vec![
            vec![0, 1, 2, 3],
            vec![0, 4, 5, 1],
            vec![1, 5, 6, 2],
            vec![2, 6, 7, 3],
            vec![3, 7, 4, 0],
            vec![8, 11, 10, 9],
            vec![8, 9, 13, 12],
            vec![9, 10, 14, 13],
            vec![10, 11, 15, 14],
            vec![11, 8, 12, 15],
            vec![4, 12, 13, 5],
            vec![5, 13, 14, 6],
            vec![6, 14, 15, 7],
            vec![7, 15, 12, 4],
        ];
        let hollow_with_block = merge_two(
            (cup_pts, cup_quads),
            box_mesh(Vec3::new(0.07, 0.07, 0.07), Vec3::splat(0.13)),
        );
        let rep_hollow = inspect_geometry_with_options(
            "hollow",
            &hollow_with_block,
            None,
            0.0,
            false,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(rep_hollow.topology_health.connected_components, 2);
        assert!(rep_hollow.topology_health.is_watertight);
        assert_eq!(
            rep_hollow.topology_health.intersecting_pairs, 0,
            "{:?}",
            rep_hollow.intersecting_pairs
        );

        // 6. Regression H1: Grazing-floor-before-back-wall edge collision => caught!
        let grazing_hit = merge_two(
            box_mesh(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.10, 0.10, 0.10)),
            // Side block whose bottom face rides Y=0.0, grazing bottom face of box 1 before crashing into box 2 at X=0.05!
            box_mesh(Vec3::new(-0.05, 0.0, 0.02), Vec3::new(0.05, 0.05, 0.08)),
        );
        let rep_graze =
            inspect_geometry_with_options("graze", &grazing_hit, None, 0.0, false, &[], &opts)
                .unwrap();
        assert_eq!(rep_graze.topology_health.intersecting_pairs, 1);

        // 7. Regression C1: Assertion promotion from None/Fast & ignoring string literals
        let promo_none_uv = effective_options_for_assertions(
            &InspectionOptions {
                level: InspectionLevel::None,
                ..Default::default()
            },
            &["uv.has_uv == true".to_string()],
        );
        assert_eq!(promo_none_uv.level, InspectionLevel::Standard);
        let promo_fast_inter = effective_options_for_assertions(
            &InspectionOptions {
                level: InspectionLevel::Fast,
                ..Default::default()
            },
            &["intersecting_pairs == 0".to_string()],
        );
        assert_eq!(promo_fast_inter.level, InspectionLevel::Standard);
        assert!(promo_fast_inter.detect_intersections);
        let promo_literal = effective_options_for_assertions(
            &InspectionOptions {
                level: InspectionLevel::None,
                ..Default::default()
            },
            &["groups.foo.domain == \"attrib.wear.mean\"".to_string()],
        );
        assert_eq!(promo_literal.level, InspectionLevel::None);
        let promo_attrib = effective_options_for_assertions(
            &InspectionOptions {
                level: InspectionLevel::None,
                ..Default::default()
            },
            &["attrib.wear.mean >= 0.0".to_string()],
        );
        assert_eq!(promo_attrib.level, InspectionLevel::Full);

        // 8. Regression M2: Centered f64 Newell area far from origin preserves tiny triangles!
        let offset = Vec3::new(10.0, 10.0, 0.0);
        let far_tiny = Geometry::from_points_and_polygons(
            vec![
                offset + Vec3::new(0.0, 0.0, 0.0),
                offset + Vec3::new(0.002, 0.0, 0.0),
                offset + Vec3::new(0.0, 0.002, 0.0),
                offset + Vec3::new(0.0, 0.0, 0.002),
            ],
            &[vec![0, 2, 1], vec![0, 1, 3], vec![0, 3, 2], vec![1, 2, 3]],
        )
        .unwrap();
        let rep_far = inspect_geometry_with_options(
            "far_tiny",
            &far_tiny,
            None,
            0.0,
            false,
            &[],
            &InspectionOptions {
                profile: InspectionProfile::Mechanical,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep_far.topology_health.degenerate_faces, 0);

        // 9. Regression M3: Deep foundation extending below Y=-0.05 keeps Y=0 bench grounded,
        //    and Auto profile handles sub-micrometer diagonals without jumping to 1.0 m.
        let deep_foundation = merge_two(
            box_mesh(Vec3::new(0.0, -0.5, 0.0), Vec3::new(1.0, 2.0, 1.0)),
            box_mesh(Vec3::new(2.0, 0.0, 0.0), Vec3::new(2.5, 0.5, 0.5)),
        );
        let rep_found =
            inspect_geometry("deep_foundation", &deep_foundation, 0.0, false, &[]).unwrap();
        assert_eq!(rep_found.topology_health.floating_components, 0);
        let micro_bounds = BoundsReport {
            min: [0.0, 0.0, 0.0],
            max: [5e-7, 5e-7, 5e-7],
            size: [5e-7, 5e-7, 5e-7],
            centroid: [2.5e-7, 2.5e-7, 2.5e-7],
        };
        let resolved_micro = InspectionOptions {
            profile: InspectionProfile::Auto,
            ..Default::default()
        }
        .resolve(Some(&micro_bounds));
        assert!(resolved_micro.contact_tolerance < 1e-4);
        assert!(resolved_micro.min_triangle_area < 1e-13);

        // 10. Regression M4: Degenerate face populates topology_focus_bounds & primary_focus_bounds!
        let sliver = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(3.0, 1.0, 2.0),
                Vec3::new(3.1, 1.0, 2.0),
                Vec3::new(3.2, 1.0, 2.0),
            ],
            &[vec![0, 1, 2]],
        )
        .unwrap();
        let rep_sliver = inspect_geometry("sliver", &sliver, 0.0, false, &[]).unwrap();
        assert_eq!(rep_sliver.topology_health.degenerate_faces, 1);
        assert!(rep_sliver.topology_focus_bounds.is_some());
        assert!(rep_sliver.primary_focus_bounds().is_some());
        let val_sliver = build_validation_report(&rep_sliver);
        assert!(val_sliver.errors[0].suggested_focus_bounds.is_some());
        assert!(val_sliver.primary_focus_bounds.is_some());

        // 2. Overlapping cubes penetrating by 40 mm: caught with localized focus bounds!
        let overlap = merge_two(
            box_mesh(Vec3::ZERO, Vec3::splat(0.10)),
            box_mesh(Vec3::new(0.06, 0.06, 0.0), Vec3::new(0.16, 0.16, 0.10)),
        );
        let rep_ov = inspect_geometry_with_options(
            "overlap",
            &overlap,
            None,
            0.0,
            false,
            &["intersecting_pairs == 1".to_string()],
            &opts,
        )
        .unwrap();
        assert_eq!(rep_ov.topology_health.intersecting_pairs, 1);
        assert!(rep_ov.assertions_passed);
        assert!(rep_ov.primary_focus_bounds().is_some());

        // 3. Tiered ValidationReport classifies intersection as warning (`passed=true, strict_passed=false`)
        let val = build_validation_report(&rep_ov);
        assert!(val.passed);
        assert!(!val.strict_passed);
        assert_eq!(val.summary.error_count, 0);
        assert!(
            val.warnings
                .iter()
                .any(|w| w.code == "component_intersection")
        );
        assert!(val.primary_focus_bounds.is_some());

        // 4. Regression R-H2: Equal-height `+`-joint crossing beams are detected!
        let cross_beams = merge_two(
            box_mesh(Vec3::new(-1.0, 0.0, -0.1), Vec3::new(1.0, 0.1, 0.1)),
            box_mesh(Vec3::new(-0.1, 0.0, -1.0), Vec3::new(0.1, 0.1, 1.0)),
        );
        let rep_cross = inspect_geometry_with_options(
            "cross_beams",
            &cross_beams,
            None,
            0.0,
            false,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(rep_cross.topology_health.intersecting_pairs, 1);

        // 5. Regression R-M3: Zero-volume double-sided triangle card near a separate small box => 0 intersections!
        let double_card = (
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 1.0),
            ],
            vec![vec![0u32, 1, 2], vec![0u32, 2, 1]],
        );
        let card_and_box = merge_two(
            double_card,
            box_mesh(Vec3::new(0.2, 0.2, 0.05), Vec3::new(0.3, 0.3, 0.12)),
        );
        let rep_card = inspect_geometry_with_options(
            "card_and_box",
            &card_and_box,
            None,
            0.0,
            false,
            &[],
            &opts,
        )
        .unwrap();
        assert_eq!(
            rep_card.topology_health.intersecting_pairs, 0,
            "{:?}",
            rep_card.intersecting_pairs
        );

        // 6. Regression R-L2: Warning focus bounds preempt Hint focus bounds in build_validation_report!
        let mut mixed_rep = rep_ov.clone();
        let hint_fb = BoundsReport {
            min: [9.0, 9.0, 9.0],
            max: [10.0, 10.0, 10.0],
            size: [1.0, 1.0, 1.0],
            centroid: [9.5, 9.5, 9.5],
        };
        let warn_fb = BoundsReport {
            min: [1.0, 1.0, 1.0],
            max: [2.0, 2.0, 2.0],
            size: [1.0, 1.0, 1.0],
            centroid: [1.5, 1.5, 1.5],
        };
        mixed_rep.floating_details.clear();
        mixed_rep.intersecting_pairs.clear();
        mixed_rep.topology_focus_bounds = None;
        mixed_rep.craft_hints = vec![
            CraftHint {
                code: "micro_floating_gap".into(),
                message: "hint".into(),
                suggestion: "fix".into(),
                focus_bounds: Some(hint_fb),
            },
            CraftHint {
                code: "coplanar_overlapping_faces".into(),
                message: "warn".into(),
                suggestion: "fix".into(),
                focus_bounds: Some(warn_fb),
            },
        ];
        let mixed_val = build_validation_report(&mixed_rep);
        assert_eq!(mixed_val.primary_focus_bounds, Some(warn_fb));

        // 7. Regression P3: Assertion DSL supports abs(), min/max, floor/ceil/round/sqrt, and + - * / arithmetic!
        let grounded_box = Geometry::from_points_and_polygons(
            box_mesh(Vec3::new(-0.5, -0.0001, -0.5), Vec3::new(0.5, 0.9999, 0.5)).0,
            &box_mesh(Vec3::new(-0.5, -0.0001, -0.5), Vec3::new(0.5, 0.9999, 0.5)).1,
        )
        .unwrap();
        let math_assertions = vec![
            "abs(bounds.min.y) <= 0.00025".to_string(),
            "abs(bbox.centroid.x) + abs(bbox.centroid.z) <= 1e-6".to_string(),
            "bbox.max.y - bbox.min.y == 1.0".to_string(),
            "min(bbox.size.x, bbox.size.y, bbox.size.z) >= 0.99".to_string(),
            "max(bbox.size.x, bbox.size.y) <= 1.01".to_string(),
            "sqrt(4.0) == 2.0 && floor(1.9) == 1.0 && ceil(1.1) == 2.0 && round(1.6) == 2.0"
                .to_string(),
            "-bbox.min.y >= 0.0 && (bbox.size.x + bbox.size.z) * 0.5 == 1.0".to_string(),
            "!(false && (1 / 0 == 0))".to_string(),
        ];
        let rep_math = inspect_geometry(
            "math_assertions",
            &grounded_box,
            0.0,
            false,
            &math_assertions,
        )
        .unwrap();
        assert!(
            rep_math.assertions_passed,
            "{:?}",
            rep_math.assertion_results
        );
        assert_eq!(
            assertions::referenced_metrics("abs(bounds.min.y) <= 0.00025"),
            vec!["bounds.min.y".to_string()]
        );
        assert!(assertions::eval_single_assertion(&rep_math, "1 / 0 == 0").is_err());
        assert!(assertions::eval_single_assertion(&rep_math, "bogus(1) == 1").is_err());
        assert!(assertions::eval_single_assertion(&rep_math, "sqrt(-1) == 0").is_err());

        // 8. Regression PR#2 P1: Intersection detection reports explicit `intersections_truncated: true`
        //    when intersecting component pairs exceed `MAX_INTERSECTING_PAIRS` (64), and omits it when <= 64.
        assert!(!rep_ov.topology_health.intersections_truncated);

        let mut many_pts = Vec::new();
        let mut many_polys: Vec<Vec<u32>> = Vec::new();
        for idx in 0..15usize {
            let off = Vec3::new(idx as f32 * 0.004, idx as f32 * 0.002, 0.0);
            let (bp, bf) = box_mesh(off, off + Vec3::splat(0.10));
            let base = many_pts.len() as u32;
            many_pts.extend(bp);
            for poly in bf {
                many_polys.push(poly.into_iter().map(|v| v + base).collect());
            }
        }
        let many_geo = Geometry::from_points_and_polygons(many_pts, &many_polys).unwrap();
        let rep_many = inspect_geometry_with_options(
            "many_overlaps",
            &many_geo,
            None,
            0.0,
            false,
            &[
                "intersecting_pairs == 64".to_string(),
                "intersections_truncated == true".to_string(),
            ],
            &opts,
        )
        .unwrap();
        assert_eq!(rep_many.topology_health.intersecting_pairs, 64);
        assert!(rep_many.topology_health.intersections_truncated);
        assert!(rep_many.assertions_passed);
        let many_val = build_validation_report(&rep_many);
        assert!(
            many_val
                .warnings
                .iter()
                .any(|w| w.code == "intersections_truncated")
        );
    }

    #[test]
    fn batch3_adversarial_inspector_regressions() {
        let box_mesh = |min: Vec3, max: Vec3| -> (Vec<Vec3>, Vec<Vec<u32>>) {
            let pts = vec![
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(min.x, max.y, max.z),
            ];
            let faces = vec![
                vec![0, 3, 2, 1],
                vec![4, 5, 6, 7],
                vec![0, 1, 5, 4],
                vec![3, 7, 6, 2],
                vec![0, 4, 7, 3],
                vec![1, 2, 6, 5],
            ];
            (pts, faces)
        };

        // Helper: closed UV-sphere with >256 triangles (e.g. 16x12 = 352 triangles) so ray-cast path triggers.
        let closed_sphere =
            |center: Vec3, radius: f32, segs: usize, rings: usize| -> (Vec<Vec3>, Vec<Vec<u32>>) {
                let mut pts = Vec::new();
                let mut faces = Vec::new();
                pts.push(center + Vec3::new(0.0, radius, 0.0)); // top pole = 0
                for r in 1..rings {
                    let phi = std::f32::consts::PI * (r as f32) / (rings as f32);
                    let y = radius * phi.cos();
                    let ring_r = radius * phi.sin();
                    for s in 0..segs {
                        let theta = std::f32::consts::TAU * (s as f32) / (segs as f32);
                        pts.push(center + Vec3::new(ring_r * theta.cos(), y, ring_r * theta.sin()));
                    }
                }
                let bottom_idx = pts.len() as u32;
                pts.push(center + Vec3::new(0.0, -radius, 0.0));
                for s in 0..segs {
                    let next = (s + 1) % segs;
                    faces.push(vec![0, 1 + next as u32, 1 + s as u32]);
                }
                for r in 0..(rings - 2) {
                    let row0 = 1 + (r * segs) as u32;
                    let row1 = 1 + ((r + 1) * segs) as u32;
                    for s in 0..segs {
                        let next = (s + 1) % segs;
                        faces.push(vec![
                            row0 + s as u32,
                            row0 + next as u32,
                            row1 + next as u32,
                        ]);
                        faces.push(vec![row0 + s as u32, row1 + next as u32, row1 + s as u32]);
                    }
                }
                let last_row = 1 + ((rings - 2) * segs) as u32;
                for s in 0..segs {
                    let next = (s + 1) % segs;
                    faces.push(vec![
                        last_row + s as u32,
                        last_row + next as u32,
                        bottom_idx,
                    ]);
                }
                (pts, faces)
            };

        // 1. P1-C2: Closed >256-tri sphere enclosing a cube far from origin (both small & large diag).
        for (center, sphere_r, cube_half) in [
            (Vec3::new(2.0, 0.0, 0.0), 0.05, 0.02),
            (Vec3::new(200.0, 0.0, 0.0), 0.5, 0.2),
        ] {
            let (mut pts, mut faces) = closed_sphere(center, sphere_r, 16, 12);
            let base = pts.len() as u32;
            let (bp, bf) = box_mesh(
                center - Vec3::splat(cube_half),
                center + Vec3::splat(cube_half),
            );
            pts.extend(bp);
            for f in bf {
                faces.push(f.into_iter().map(|v| v + base).collect());
            }
            let geo = Geometry::from_points_and_polygons(pts, &faces).unwrap();
            let opts = InspectionOptions {
                detect_intersections: true,
                ..Default::default()
            };
            let rep = inspect_geometry_with_options(
                "sphere_enclosing_cube",
                &geo,
                None,
                0.0,
                false,
                &["intersecting_pairs == 1".to_string()],
                &opts,
            )
            .unwrap();
            assert_eq!(
                rep.topology_health.intersecting_pairs, 1,
                "failed containment detection at center={center:?} r={sphere_r}"
            );
            assert!(rep.assertions_passed);
        }

        // 2. P1-C3: Skew segments, crossing polylines, closed polyline closing edge, empty group, NaN.
        let poly_pts = vec![
            // Open polyline A along X at y=0, z=0: (-1,0,0) -> (1,0,0)
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            // Open polyline B along Z at y=0.005, x=0: (0,0.005,-1) -> (0,0.005,1)
            Vec3::new(0.0, 0.005, -1.0),
            Vec3::new(0.0, 0.005, 1.0),
            // Closed triangle polyline C in XZ at y=0: (10,0,0), (12,0,0), (10,0,2)
            // Closing edge is (10,0,2) -> (10,0,0), midpoint (10,0,1)
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 2.0),
            // Probe point D near closing edge of C at (9.99, 0, 1.0) -> exact distance 0.01
            Vec3::new(9.99, 0.0, 1.0),
        ];
        let poly_topo = polyinvoker_geo::Topology::from_raw(
            vec![0, 1, 2, 3, 4, 5, 6],
            vec![0, 2, 4, 7],
            vec![
                PrimKind::Polyline { closed: false },
                PrimKind::Polyline { closed: false },
                PrimKind::Polyline { closed: true },
            ],
        )
        .unwrap();
        let mut poly_geo = Geometry::from_raw(poly_pts, poly_topo).unwrap();
        poly_geo
            .insert_group(
                "line_a",
                AttributeDomain::Primitive,
                vec![true, false, false],
            )
            .unwrap();
        poly_geo
            .insert_group(
                "line_b",
                AttributeDomain::Primitive,
                vec![false, true, false],
            )
            .unwrap();
        poly_geo
            .insert_group(
                "tri_loop",
                AttributeDomain::Primitive,
                vec![false, false, true],
            )
            .unwrap();
        poly_geo
            .insert_group(
                "probe_pt",
                AttributeDomain::Point,
                vec![false, false, false, false, false, false, false, true],
            )
            .unwrap();
        poly_geo
            .insert_group(
                "empty_grp",
                AttributeDomain::Primitive,
                vec![false, false, false],
            )
            .unwrap();

        let d_skew = compute_group_distance(&poly_geo, "line_a", "line_b").unwrap();
        assert!(
            (d_skew - 0.005).abs() < 1e-5,
            "skew polyline distance should be 0.005, got {d_skew}"
        );
        let d_closing = compute_group_distance(&poly_geo, "tri_loop", "probe_pt").unwrap();
        assert!(
            (d_closing - 0.01).abs() < 1e-5,
            "closed polyline closing edge distance should be 0.01, got {d_closing}"
        );
        let d_empty = compute_group_distance(&poly_geo, "empty_grp", "line_a").unwrap();
        assert!(d_empty.is_infinite());

        let rep_poly = inspect_geometry(
            "poly_dist",
            &poly_geo,
            0.0,
            false,
            &[
                "group_contacts(\"line_a\", \"line_b\") == true".to_string(),
                "group_contacts(\"empty_grp\", \"line_a\") == false".to_string(),
            ],
        )
        .unwrap();
        assert!(
            rep_poly.assertions_passed,
            "{:?}",
            rep_poly.assertion_results
        );
        // Empty group in group_distance must return a clear error rather than inf/NaN silently.
        let rep_empty_err = inspect_geometry(
            "poly_empty_dist",
            &poly_geo,
            0.0,
            false,
            &["group_distance(\"empty_grp\", \"line_a\") <= 1.0".to_string()],
        );
        assert!(
            rep_empty_err.is_err(),
            "empty group in group_distance must error cleanly"
        );

        // 3. P1-C4: effective_options_for_assertions promotes waived_* metrics from Fast / no-intersections.
        let fast_opts = InspectionOptions {
            level: InspectionLevel::Fast,
            detect_intersections: false,
            ..Default::default()
        };
        let eff_f = effective_options_for_assertions(
            &fast_opts,
            &["waived_floating_components == 0".to_string()],
        );
        assert!(matches!(
            eff_f.level,
            InspectionLevel::Standard | InspectionLevel::Full
        ));
        let eff_i = effective_options_for_assertions(
            &fast_opts,
            &["waived_intersecting_pairs == 0".to_string()],
        );
        assert!(matches!(
            eff_i.level,
            InspectionLevel::Standard | InspectionLevel::Full
        ));
        assert!(eff_i.detect_intersections);

        // 4. P1-C6: Bowtie UV quad flags flipped_faces >= 1, and concave L-hexagon computes exact coverage.
        for uv_quad in [
            vec![
                glam::Vec2::new(0.0, 0.0),
                glam::Vec2::new(1.0, 0.0),
                glam::Vec2::new(0.0, 1.0),
                glam::Vec2::new(1.0, 1.0),
            ],
            vec![
                glam::Vec2::new(0.0, 0.0),
                glam::Vec2::new(1.0, 0.0),
                glam::Vec2::new(0.0, 1.0),
                glam::Vec2::new(0.6, 0.5),
            ],
        ] {
            let mut g_bt = Geometry::from_points_and_polygons(
                vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 1.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ],
                &[vec![0, 1, 2, 3]],
            )
            .unwrap();
            g_bt.insert_attrib(
                AttributeDomain::Vertex,
                "uv",
                AttributeColumn::from_vec2(uv_quad),
            )
            .unwrap();
            let rep_bt = inspect_geometry("bowtie_uv", &g_bt, 0.0, false, &[]).unwrap();
            let uvs = rep_bt.uv_stats.unwrap();
            assert!(
                uvs.flipped_faces >= 1,
                "bowtie UV must be flagged as flipped: {uvs:?}"
            );
        }

        // Concave CCW L-shaped hexagon inside [0,1]^2: [0,0], [1,0], [1,0.2], [0.2,0.2], [0.2,1], [0,1]
        // Exact area = 1*0.2 + 0.2*0.8 = 0.36 (naive fan from vertex 0 would over-cover).
        let l_pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.2),
            Vec3::new(0.2, 0.0, 0.2),
            Vec3::new(0.2, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let mut g_l = Geometry::from_points_and_polygons(l_pts, &[vec![0, 1, 2, 3, 4, 5]]).unwrap();
        g_l.insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(vec![
                glam::Vec2::new(0.0, 0.0),
                glam::Vec2::new(1.0, 0.0),
                glam::Vec2::new(1.0, 0.2),
                glam::Vec2::new(0.2, 0.2),
                glam::Vec2::new(0.2, 1.0),
                glam::Vec2::new(0.0, 1.0),
            ]),
        )
        .unwrap();
        let rep_l = inspect_geometry("concave_l_uv", &g_l, 0.0, false, &[]).unwrap();
        let uvs_l = rep_l.uv_stats.unwrap();
        assert_eq!(uvs_l.flipped_faces, 0);
        assert!(
            (uvs_l.coverage - 0.36).abs() < 0.03,
            "concave L-polygon UV coverage should be ~0.36, got {}",
            uvs_l.coverage
        );

        // 5. P2-7: High-poly @allow_float component must NOT hijack main_root from a smaller grounded base.
        let (mut pts_w, mut faces_w) = closed_sphere(Vec3::new(0.0, 3.0, 0.0), 0.4, 16, 12);
        let sphere_prim_count = faces_w.len();
        let base_idx = pts_w.len() as u32;
        let (bp1, bf1) = box_mesh(Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 0.2, 0.5));
        pts_w.extend(bp1);
        for f in bf1 {
            faces_w.push(f.into_iter().map(|v| v + base_idx).collect());
        }
        let floater_idx = pts_w.len() as u32;
        let (bp2, bf2) = box_mesh(Vec3::new(2.0, 1.5, 0.0), Vec3::new(2.3, 1.8, 0.3));
        pts_w.extend(bp2);
        for f in bf2 {
            faces_w.push(f.into_iter().map(|v| v + floater_idx).collect());
        }
        let mut g_waiver = Geometry::from_points_and_polygons(pts_w, &faces_w).unwrap();
        let mut allow_float = vec![false; g_waiver.prim_count()];
        for flag in allow_float.iter_mut().take(sphere_prim_count) {
            *flag = true;
        }
        g_waiver
            .insert_attrib(
                AttributeDomain::Primitive,
                "allow_float",
                AttributeColumn::from_bool(allow_float),
            )
            .unwrap();
        let rep_w = inspect_geometry("waived_root_guard", &g_waiver, 0.0, false, &[]).unwrap();
        assert_eq!(rep_w.topology_health.waived_floating_components, 1);
        assert_eq!(
            rep_w.topology_health.floating_components, 1,
            "non-waived airborne box must still be flagged as floating"
        );
    }

    #[test]
    fn external_review_large_assembly_bvh_and_scoped_waivers() {
        use polyinvoker_geo::ElementGroup;
        let box_mesh = |lo: Vec3, hi: Vec3| -> (Vec<Vec3>, Vec<Vec<u32>>) {
            let p = vec![
                Vec3::new(lo.x, lo.y, lo.z),
                Vec3::new(hi.x, lo.y, lo.z),
                Vec3::new(hi.x, hi.y, lo.z),
                Vec3::new(lo.x, hi.y, lo.z),
                Vec3::new(lo.x, lo.y, hi.z),
                Vec3::new(hi.x, lo.y, hi.z),
                Vec3::new(hi.x, hi.y, hi.z),
                Vec3::new(lo.x, hi.y, hi.z),
            ];
            let f = vec![
                vec![0, 3, 2, 1],
                vec![4, 5, 6, 7],
                vec![0, 1, 5, 4],
                vec![3, 7, 6, 2],
                vec![0, 4, 7, 3],
                vec![1, 2, 6, 5],
            ];
            (p, f)
        };

        // 1. Over-2048 component assembly (3,603 components): buried 1 floating + 1 intersecting
        //    box must BOTH be detected (no silent skip at >2048 components!).
        let mut pts: Vec<Vec3> = Vec::new();
        let mut faces: Vec<Vec<u32>> = Vec::new();
        let mut push_box = |lo: Vec3, hi: Vec3| {
            let base = pts.len() as u32;
            let (bp, bf) = box_mesh(lo, hi);
            pts.extend(bp);
            for f in bf {
                faces.push(f.into_iter().map(|v| v + base).collect());
            }
        };
        // Grounded base slab [0..60, 0..0.1, 0..60]
        push_box(Vec3::new(0.0, 0.0, 0.0), Vec3::new(60.0, 0.1, 60.0));
        // 60 x 60 = 3,600 small cubes seated flush on top of the slab (Y in [0.1, 0.3])
        for ix in 0..60 {
            for iz in 0..60 {
                let x0 = ix as f32 + 0.2;
                let z0 = iz as f32 + 0.2;
                push_box(Vec3::new(x0, 0.1, z0), Vec3::new(x0 + 0.4, 0.3, z0 + 0.4));
            }
        }
        // 1 genuinely floating cube high above the slab
        push_box(Vec3::new(30.2, 2.5, 30.2), Vec3::new(30.6, 2.9, 30.6));
        // 1 genuinely intersecting cube penetrating deep into the slab (and clear of all grid cubes)
        push_box(Vec3::new(15.7, 0.04, 15.7), Vec3::new(15.9, 0.24, 15.9));

        let geo_big = Geometry::from_points_and_polygons(pts, &faces).unwrap();
        let opts_big = InspectionOptions {
            detect_intersections: true,
            ..Default::default()
        };
        let rep_big = inspect_geometry_with_options(
            "assembly_3603",
            &geo_big,
            None,
            0.0,
            false,
            &[
                "assembly_checks_skipped == false".to_string(),
                "floating_components == 0".to_string(),
                "intersecting_pairs == 0".to_string(),
            ],
            &opts_big,
        )
        .unwrap();
        assert_eq!(rep_big.topology_health.connected_components, 3603);
        assert!(
            !rep_big.topology_health.assembly_checks_skipped,
            "3,603-component assembly must NOT skip assembly checks"
        );
        assert_eq!(
            rep_big.topology_health.floating_components, 1,
            "buried floating box must be caught in 3,603-component assembly"
        );
        assert_eq!(
            rep_big.topology_health.intersecting_pairs, 1,
            "buried intersecting box must be caught in 3,603-component assembly"
        );
        assert!(rep_big.assertion_results[0].passed);
        assert!(!rep_big.assertion_results[1].passed);
        assert!(!rep_big.assertion_results[2].passed);

        // 2. Surgical scoped intersection waivers: `@allow_intersect_with` & `allow_intersect_pairs`
        let mut s_pts: Vec<Vec3> = Vec::new();
        let mut s_faces: Vec<Vec<u32>> = Vec::new();
        let mut add_part = |lo: Vec3, hi: Vec3| -> std::ops::Range<usize> {
            let start = s_faces.len();
            let base = s_pts.len() as u32;
            let (bp, bf) = box_mesh(lo, hi);
            s_pts.extend(bp);
            for f in bf {
                s_faces.push(f.into_iter().map(|v| v + base).collect());
            }
            start..s_faces.len()
        };
        // stringer on ground
        let r_stringer = add_part(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.2, 0.3, 1.0));
        // post penetrates stringer (intentional mortise) AND penetrates tread (accidental bug!)
        let r_post = add_part(Vec3::new(0.05, 0.15, 0.4), Vec3::new(0.15, 1.0, 0.5));
        // tread grounded via stringer contact, accidentally overlapping post at X in [0.10, 0.15]
        let r_tread = add_part(Vec3::new(0.10, 0.40, 0.3), Vec3::new(1.0, 0.50, 0.6));

        let mut geo_scoped = Geometry::from_points_and_polygons(s_pts, &s_faces).unwrap();
        let n_prims = geo_scoped.prim_count();
        let make_mask = |r: &std::ops::Range<usize>| -> Vec<bool> {
            (0..n_prims).map(|i| r.contains(&i)).collect()
        };
        geo_scoped.groups.insert(
            "stringers".to_string(),
            ElementGroup::new(AttributeDomain::Primitive, make_mask(&r_stringer)),
        );
        geo_scoped.groups.insert(
            "posts".to_string(),
            ElementGroup::new(AttributeDomain::Primitive, make_mask(&r_post)),
        );
        geo_scoped.groups.insert(
            "treads".to_string(),
            ElementGroup::new(AttributeDomain::Primitive, make_mask(&r_tread)),
        );

        // 2a. Scoped via `[inspection].allow_intersect_pairs = [["posts", "stringers"]]`
        let opts_pair = InspectionOptions {
            detect_intersections: true,
            allow_intersect_pairs: vec![["posts".to_string(), "stringers".to_string()]],
            ..Default::default()
        };
        let rep_pair = inspect_geometry_with_options(
            "scoped_pair",
            &geo_scoped,
            None,
            0.0,
            false,
            &[
                "group_count(\"posts\") == 6".to_string(),
                "group_count(\"nonexistent_group\") == 0".to_string(),
            ],
            &opts_pair,
        )
        .unwrap();
        assert!(
            rep_pair.assertions_passed,
            "{:?}",
            rep_pair.assertion_results
        );
        assert_eq!(rep_pair.topology_health.waived_intersecting_pairs, 1);
        assert_eq!(
            rep_pair.topology_health.intersecting_pairs, 1,
            "posts <-> treads collision MUST still be caught when only posts <-> stringers is waived"
        );

        // 2b. Scoped via `@allow_intersect_with = "stringers"` on `posts`
        let mut with_col = vec![String::new(); n_prims];
        for i in r_post.clone() {
            with_col[i] = "stringers".to_string();
        }
        geo_scoped
            .insert_attrib(
                AttributeDomain::Primitive,
                "allow_intersect_with",
                AttributeColumn::from_strings(with_col),
            )
            .unwrap();
        let rep_attr = inspect_geometry_with_options(
            "scoped_attr",
            &geo_scoped,
            None,
            0.0,
            false,
            &[],
            &opts_big,
        )
        .unwrap();
        assert_eq!(rep_attr.topology_health.waived_intersecting_pairs, 1);
        assert_eq!(
            rep_attr.topology_health.intersecting_pairs, 1,
            "@allow_intersect_with = \"stringers\" must waive posts<->stringers while still catching posts<->treads"
        );

        // 2c. Waiving both pairs clears intersecting_pairs cleanly
        let opts_both = InspectionOptions {
            detect_intersections: true,
            allow_intersect_pairs: vec![["posts".to_string(), "treads".to_string()]],
            ..Default::default()
        };
        let rep_both = inspect_geometry_with_options(
            "scoped_both",
            &geo_scoped,
            None,
            0.0,
            false,
            &[],
            &opts_both,
        )
        .unwrap();
        assert_eq!(rep_both.topology_health.waived_intersecting_pairs, 2);
        assert_eq!(rep_both.topology_health.intersecting_pairs, 0);

        // 3. `detail.*` assertion & `no_eligible_regions` warning emission
        let mut geo_empty_fe = geo_scoped.clone();
        geo_empty_fe
            .insert_attrib(
                AttributeDomain::Detail,
                "for_each_piece_count",
                AttributeColumn::from_i32(vec![0]),
            )
            .unwrap();
        geo_empty_fe
            .insert_attrib(
                AttributeDomain::Detail,
                "for_each_empty_node",
                AttributeColumn::from_strings(vec!["mounted_vents".to_string()]),
            )
            .unwrap();
        geo_empty_fe
            .insert_attrib(
                AttributeDomain::Detail,
                "for_each_empty_group",
                AttributeColumn::from_strings(vec!["usable_panels".to_string()]),
            )
            .unwrap();
        let rep_fe = inspect_geometry_with_options(
            "empty_fe",
            &geo_empty_fe,
            None,
            0.0,
            false,
            &["detail.for_each_piece_count == 0".to_string()],
            &InspectionOptions::default(),
        )
        .unwrap();
        assert!(rep_fe.assertions_passed);
        let val_fe = build_validation_report(&rep_fe);
        assert!(
            val_fe
                .warnings
                .iter()
                .any(|w| w.code == "no_eligible_regions"),
            "expected no_eligible_regions warning, got: {:?}",
            val_fe.warnings
        );
    }
}
