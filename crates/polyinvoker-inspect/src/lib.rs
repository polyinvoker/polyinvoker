//! Deterministic geometry telemetry (`GeoReport`), topology diagnostics, assertions, and headless 4-view PNG snapshots.

pub mod assertions;
pub mod error;
pub mod render;

use std::collections::{BTreeMap, HashMap, HashSet};

use glam::Vec3;
use parry3d::math::Vector as PVec;
use parry3d::query::{PointQuery, Ray, RayCast};
use parry3d::shape::TriMesh;
use polyinvoker_geo::{Aabb, AttributeDomain, AttributeType, Geometry, PrimKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::assertions::eval_single_assertion;
pub use crate::error::InspectError;
pub use crate::render::{
    RenderColorMode, RenderOptions, render_quad_sheet_png, render_quad_sheet_to_file,
};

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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FloatingComponentReport {
    pub component_index: usize,
    pub points: usize,
    pub primitives: usize,
    pub centroid: [f32; 3],
    pub nearest_distance: f32,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CraftHint {
    pub code: String,
    pub message: String,
    pub suggestion: String,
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

/// High-density structured geometry telemetry packet returned to AI Agents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeoReport {
    pub node: String,
    pub content_hash: String,
    pub eval_time_ms: f64,
    pub cache_hit: bool,
    pub counts: ElementCounts,
    pub bounds: Option<BoundsReport>,
    pub attributes: AttributesReport,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub attribute_stats: BTreeMap<String, AttributeFieldStats>,
    pub topology_health: TopologyHealth,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub floating_details: Vec<FloatingComponentReport>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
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
    kdtree: Option<KdTree>,
}

fn pairwise_component_distance(a: &CompGeometry, b: &CompGeometry) -> f32 {
    let mut best = f32::INFINITY;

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

    if a.trimesh.is_none() && b.trimesh.is_none() {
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

fn detect_floating_components(
    geo: &Geometry,
    pt_comp_id: &[Option<usize>],
    comp_count: usize,
) -> Vec<FloatingComponentReport> {
    if !(2..=512).contains(&comp_count) || geo.has_nan_or_inf() {
        return Vec::new();
    }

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

        if kind == PrimKind::Polygon && pts.len() >= 3 {
            let l0 = pt_local_idx[pts[0] as usize];
            for k in 1..(pts.len() - 1) {
                let l1 = pt_local_idx[pts[k] as usize];
                let l2 = pt_local_idx[pts[k + 1] as usize];
                if l0 != l1 && l1 != l2 && l2 != l0 {
                    comp_tris[cid].push([l0, l1, l2]);
                }
            }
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

    let mut comps: Vec<CompGeometry> = Vec::with_capacity(comp_count);
    for cid in 0..comp_count {
        let pts = std::mem::take(&mut comp_pts[cid]);
        let aabb = Aabb::from_points(&pts).unwrap_or_else(|| Aabb::new(Vec3::ZERO, Vec3::ZERO));
        let edges: Vec<(Vec3, Vec3)> = comp_edge_sets[cid]
            .iter()
            .map(|&(u, v)| (pts[u as usize], pts[v as usize]))
            .collect();
        let tris = std::mem::take(&mut comp_tris[cid]);
        let trimesh = if !tris.is_empty() {
            let pverts: Vec<PVec> = pts.iter().map(|p| PVec::new(p.x, p.y, p.z)).collect();
            TriMesh::new(pverts, tris).ok()
        } else {
            None
        };
        let kdtree = if trimesh.is_none() && pts.len() >= 32 {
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
            kdtree,
        });
    }

    const CONTACT_TOLERANCE: f32 = 0.01; // 1 cm assembly contact threshold
    let mut contact_dsu = DisjointSet::new(comp_count);

    // Phase 1: Union touching/intersecting components using exact AABB lower-bound + DSU pruning!
    for i in 0..comp_count {
        for j in (i + 1)..comp_count {
            if contact_dsu.find(i) == contact_dsu.find(j) {
                continue;
            }
            if aabb_distance(&comps[i].aabb, &comps[j].aabb) > CONTACT_TOLERANCE {
                continue;
            }
            if pairwise_component_distance(&comps[i], &comps[j]) <= CONTACT_TOLERANCE {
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
        return Vec::new();
    }

    let Some((&main_root, _)) = cluster_members.iter().max_by(|(_, a_list), (_, b_list)| {
        let a_prims: usize = a_list.iter().map(|&c| comps[c].prim_count).sum();
        let b_prims: usize = b_list.iter().map(|&c| comps[c].prim_count).sum();
        let a_pts: usize = a_list.iter().map(|&c| comps[c].points.len()).sum();
        let b_pts: usize = b_list.iter().map(|&c| comps[c].points.len()).sum();
        (a_prims, a_pts).cmp(&(b_prims, b_pts))
    }) else {
        return Vec::new();
    };

    let main_set = &cluster_members[&main_root];
    let mut floating = Vec::new();
    for cid in 0..comp_count {
        if contact_dsu.find(cid) == main_root {
            continue;
        }
        // Sort main_set candidates by AABB lower bound so exact BVH distance prunes distant parts
        let mut candidates: Vec<(f32, usize)> = main_set
            .iter()
            .map(|&m| (aabb_distance(&comps[cid].aabb, &comps[m].aabb), m))
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut nearest = f32::INFINITY;
        for (lb, m) in candidates {
            if lb >= nearest {
                break;
            }
            nearest = nearest.min(pairwise_component_distance(&comps[cid], &comps[m]));
        }
        floating.push(FloatingComponentReport {
            component_index: cid,
            points: comps[cid].points.len(),
            primitives: comps[cid].prim_count,
            centroid: comps[cid].aabb.centroid(),
            nearest_distance: (nearest * 10_000.0).round() / 10_000.0,
        });
    }

    floating
}

pub fn analyze_topology_health_with_details(
    geo: &Geometry,
) -> (TopologyHealth, Vec<FloatingComponentReport>) {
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

    for prim_idx in 0..prim_count {
        if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        polygon_count += 1;
        let pts = geo.topology.prim_points(prim_idx);
        let n = pts.len();
        if n < 3 {
            degenerate_faces += 1;
            continue;
        }

        let mut has_duplicate_adj = false;
        let mut newell = Vec3::ZERO;
        for i in 0..n {
            let u = pts[i];
            let v = pts[(i + 1) % n];
            let prev = pts[(i + n - 1) % n];
            if u == v {
                has_duplicate_adj = true;
                self_loop_edges += 1;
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
                let pu = positions[u as usize];
                let pv = positions[v as usize];
                newell.x += (pu.y - pv.y) * (pu.z + pv.z);
                newell.y += (pu.z - pv.z) * (pu.x + pv.x);
                newell.z += (pu.x - pv.x) * (pu.y + pv.y);
            }
        }

        let double_area = newell.length();
        if has_duplicate_adj || (!has_nan && double_area <= 1e-9) {
            degenerate_faces += 1;
        }
    }

    let mut boundary_edges = 0usize;
    let mut non_manifold_edges = self_loop_edges;
    for &(fwd, rev) in edge_counts.values() {
        let total = fwd + rev;
        if total == 1 {
            boundary_edges += 1;
        } else if total != 2 || fwd != 1 || rev != 1 {
            non_manifold_edges += 1;
        }
    }

    let mut non_manifold_vertices = 0usize;
    let mut nbr_first_corner: HashMap<u32, usize> = HashMap::new();
    for corners in &point_incident_poly_neighbors {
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
        }
    }

    let floating_details = detect_floating_components(geo, &pt_comp_id, connected_components);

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
        floating_components: floating_details.len(),
    };
    (health, floating_details)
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
                "P" | "N" | "uv" | "up" | "tangent" | "orient" | "scale"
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

fn compute_craft_hints(
    geo: &Geometry,
    bounds: Option<&BoundsReport>,
    health: &TopologyHealth,
    floating_details: &[FloatingComponentReport],
    attribute_stats: &BTreeMap<String, AttributeFieldStats>,
) -> Vec<CraftHint> {
    let mut hints = Vec::new();
    let poly_count = (0..geo.prim_count())
        .filter(|&p| geo.topology.prim_kind(p) == PrimKind::Polygon)
        .count();

    if poly_count > 0 && !health.has_nan {
        // 1. Micro-floating gaps (1–50 mm detached components or 2–80 mm ground-plane hover)
        let micro_floating: Vec<&FloatingComponentReport> = floating_details
            .iter()
            .filter(|f| f.nearest_distance >= 0.001 && f.nearest_distance <= 0.05)
            .collect();
        if !micro_floating.is_empty() {
            let min_gap_mm = micro_floating
                .iter()
                .map(|f| f.nearest_distance)
                .fold(f32::INFINITY, f32::min)
                * 1000.0;
            hints.push(CraftHint {
                code: "micro_floating_gap".to_string(),
                message: format!(
                    "{} detached component(s) hover {:.1} mm from the main mesh",
                    micro_floating.len(),
                    min_gap_mm
                ),
                suggestion: "Snap sub-parts slightly into contact (overlap 2-5 mm), clamp per-chunk explode offset, or blast stray tiny shards.".to_string(),
            });
        } else if let Some(b) = bounds
            && b.min[1] > 0.002
            && b.min[1] < 0.08
        {
            hints.push(CraftHint {
                code: "micro_floating_gap".to_string(),
                message: format!(
                    "mesh bottom hovers {:.1} mm above Y=0 ground plane (bbox.min.y = {:.4})",
                    b.min[1] * 1000.0,
                    b.min[1]
                ),
                suggestion: "Translate down to Y=0 or ground cleanly with clip(origin=[0,0,0], normal=[0,1,0], keep=\"front\").".to_string(),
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
                });
            }
        }

        // 3. Flat single-material uniform shading (zero material variety AND zero @Cd variation)
        if poly_count >= 24 {
            let unique_mats: HashSet<&str> = geo
                .get_attrib(AttributeDomain::Primitive, "material")
                .and_then(|c| c.as_strings())
                .map(|s| {
                    s.iter()
                        .map(|m| m.trim())
                        .filter(|m| !m.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            if unique_mats.len() <= 1 && !has_cd_variation(geo) {
                hints.push(CraftHint {
                    code: "flat_uniform_appearance".to_string(),
                    message: format!(
                        "polygon mesh ({poly_count} prims) uses <= 1 material and has no @Cd color variation"
                    ),
                    suggestion: "Split @material slots or bake attrib_occlusion + measure(curvature) into Point @Cd for crevice darkening and edge wear.".to_string(),
                });
            }
        }
    }

    // 4. Heavy instanced prototype check (warns before solid-blob canopies blow up GPU triangle budget)
    if geo.instance_count() >= 10 && !geo.prototypes.is_empty() {
        let mut counts = vec![0usize; geo.prototypes.len()];
        for p_idx in 0..geo.prim_count() {
            if let PrimKind::Instance { asset_id } = geo.topology.prim_kind(p_idx)
                && let Some(slot) = counts.get_mut(asset_id as usize)
            {
                *slot += 1;
            }
        }
        for (proto_id, &inst_cnt) in counts.iter().enumerate() {
            if inst_cnt < 10 {
                continue;
            }
            let proto = &geo.prototypes[proto_id];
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
                });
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
            });
        }
    }

    hints
}

pub fn analyze_topology_health(geo: &Geometry) -> TopologyHealth {
    analyze_topology_health_with_details(geo).0
}

/// Builds a [`GeoReport`] for a node's evaluated geometry and optionally evaluates assertions.
pub fn inspect_geometry(
    node_name: impl Into<String>,
    geo: &Geometry,
    eval_time_ms: f64,
    cache_hit: bool,
    assertions: &[String],
) -> Result<GeoReport, InspectError> {
    let bounds = geo
        .compute_bounds()
        .filter(Aabb::is_finite)
        .map(|b| BoundsReport {
            min: b.min,
            max: b.max,
            size: b.size(),
            centroid: b.centroid(),
        });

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

    let (topology_health, floating_details) = analyze_topology_health_with_details(geo);
    let attribute_stats = collect_attribute_stats(geo);
    let craft_hints = compute_craft_hints(
        geo,
        bounds.as_ref(),
        &topology_health,
        &floating_details,
        &attribute_stats,
    );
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

    let mut report = GeoReport {
        node: node_name.into(),
        content_hash: geo.content_hash().to_hex(),
        eval_time_ms: (eval_time_ms * 1000.0).round() / 1000.0,
        cache_hit,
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
        floating_details,
        craft_hints,
        markers,
        groups,
        assertions_passed: true,
        assertion_results: Vec::new(),
    };

    if !assertions.is_empty() {
        let mut all_passed = true;
        let mut results = Vec::with_capacity(assertions.len());
        for expr in assertions {
            let (passed, detail) = eval_single_assertion(&report, expr)?;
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
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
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
}
