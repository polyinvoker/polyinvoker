use std::collections::{BTreeMap, BTreeSet, VecDeque};

use glam::{Vec2, Vec3};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry, PrimKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::limits::EvalLimits;

// ============================================================================
// UV_UNWRAP (Deterministic Pure-Rust Chart Segmentation, Conformal Relaxation & MaxRects Atlas Packing)
// ============================================================================

/// Chart parameterization method for `uv_unwrap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UvUnwrapMethod {
    /// Area-weighted PCA tangent-plane projection per angle-segmented chart (fast, distortion-bounded).
    #[default]
    SmartProject,
    /// Boundary-pinned iterative harmonic/conformal UV relaxation initialized from PCA projection.
    Conformal,
}

fn default_angle_limit_deg() -> f32 {
    45.0
}

fn default_max_chart_angle_deg() -> f32 {
    70.0
}

fn default_true() -> bool {
    true
}

fn default_margin() -> f32 {
    0.008
}

fn default_target_attrib() -> String {
    "uv".to_string()
}

fn default_island_attrib() -> Option<String> {
    Some("uv_island".to_string())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UvUnwrapParams {
    /// Parameterization algorithm (`smart_project` default, or `conformal`).
    #[serde(default)]
    pub method: UvUnwrapMethod,
    /// Maximum dihedral angle in degrees across a shared edge within one UV chart (`5.0..=89.0`, default `45.0`).
    #[serde(default = "default_angle_limit_deg")]
    pub angle_limit_deg: f32,
    /// Maximum deviation in degrees from the chart's area-weighted average normal (`10.0..=170.0`, default `70.0`).
    #[serde(default = "default_max_chart_angle_deg")]
    pub max_chart_angle_deg: f32,
    /// Split UV charts across `@material` primitive boundaries (`true` default).
    #[serde(default = "default_true")]
    pub split_by_material: bool,
    /// Minimum UV gutter padding between packed islands in `[0, 1]` UV units (`0.0..=0.1`, default `0.008`).
    #[serde(default = "default_margin")]
    pub margin: f32,
    /// Allow 90-degree orientation-preserving rotations during MaxRects atlas packing (`true` default).
    #[serde(default = "default_true")]
    pub allow_rotate: bool,
    /// Maintain uniform world-space texel density across all packed UV charts (`true` default).
    #[serde(default = "default_true")]
    pub normalize_texel_density: bool,
    /// Target Vertex `Vec2` attribute name (`"uv"` default; e.g. `"uv2"` for lightmap `TEXCOORD_1`).
    #[serde(default = "default_target_attrib")]
    pub target_attrib: String,
    /// Optional Primitive `I32` attribute name recording each polygon's UV island ID (`Some("uv_island")` default).
    #[serde(default = "default_island_attrib")]
    pub island_attrib: Option<String>,
    /// Optional Primitive or Point group restricting which faces are unwrapped (unselected faces keep existing UVs).
    #[serde(default)]
    pub group: Option<String>,
}

impl Default for UvUnwrapParams {
    fn default() -> Self {
        Self {
            method: UvUnwrapMethod::SmartProject,
            angle_limit_deg: default_angle_limit_deg(),
            max_chart_angle_deg: default_max_chart_angle_deg(),
            split_by_material: true,
            margin: default_margin(),
            allow_rotate: true,
            normalize_texel_density: true,
            target_attrib: default_target_attrib(),
            island_attrib: default_island_attrib(),
            group: None,
        }
    }
}

#[derive(Debug, Clone)]
struct ProjectedChart {
    prims: Vec<usize>,
    min_prim_idx: usize,
    /// Local UV coordinates keyed by 3D point index, shifted so bbox min == (0, 0).
    uv_by_point: BTreeMap<u32, Vec2>,
    /// World-space metric bounding width and height (before global packing scale).
    width: f32,
    height: f32,
}

#[derive(Debug, Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

#[derive(Debug, Clone, Copy)]
struct PackedPlacement {
    x: f32,
    y: f32,
    rotated: bool,
}

#[inline]
fn signed_2d_double_area(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

#[inline]
fn vec3_length_libm(v: Vec3) -> f32 {
    libm::sqrtf(v.x * v.x + v.y * v.y + v.z * v.z)
}

#[inline]
fn normalize_vec3_libm(v: Vec3, fallback: Vec3) -> Vec3 {
    let len = vec3_length_libm(v);
    if len > 1e-12 && len.is_finite() {
        v / len
    } else {
        fallback
    }
}

fn compute_polygon_normal_and_area(positions: &[Vec3], pts: &[u32]) -> (Vec3, f32) {
    if pts.len() < 3 {
        return (Vec3::Y, 0.0);
    }
    let p0 = positions[pts[0] as usize];
    let mut sum = Vec3::ZERO;
    for k in 1..(pts.len() - 1) {
        let p1 = positions[pts[k] as usize];
        let p2 = positions[pts[k + 1] as usize];
        sum += (p1 - p0).cross(p2 - p0);
    }
    let len = vec3_length_libm(sum);
    if len > 1e-12 && len.is_finite() {
        (sum / len, 0.5 * len)
    } else {
        (Vec3::Y, 0.0)
    }
}

/// Computes an orthonormal right-handed PCA tangent frame `(u_axis, v_axis)` orthogonal to `avg_n`.
fn compute_chart_pca_frame(
    positions: &[Vec3],
    pts_set: &BTreeSet<u32>,
    avg_n: Vec3,
) -> (Vec3, Vec3) {
    let up_ref = if avg_n.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let t0 = normalize_vec3_libm(up_ref.cross(avg_n), Vec3::X);
    let t1 = normalize_vec3_libm(avg_n.cross(t0), Vec3::Z);

    if pts_set.len() < 2 {
        return (t0, t1);
    }

    let n = pts_set.len() as f32;
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    for &pt in pts_set {
        let p = positions[pt as usize];
        cx += p.dot(t0);
        cy += p.dot(t1);
    }
    cx /= n;
    cy /= n;

    let mut cxx = 0.0f32;
    let mut cxy = 0.0f32;
    let mut cyy = 0.0f32;
    for &pt in pts_set {
        let p = positions[pt as usize];
        let dx = p.dot(t0) - cx;
        let dy = p.dot(t1) - cy;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }

    let phi = 0.5 * libm::atan2f(2.0 * cxy, cxx - cyy);
    let c = libm::cosf(phi);
    let s = libm::sinf(phi);
    let u_axis = normalize_vec3_libm(t0 * c + t1 * s, t0);
    let v_axis = normalize_vec3_libm(avg_n.cross(u_axis), t1);
    (u_axis, v_axis)
}

/// Splits a subset of primitives into connected components using the precomputed adjacency list.
fn split_into_connected_components(prims: &[usize], adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let prim_set: BTreeSet<usize> = prims.iter().copied().collect();
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut comps = Vec::new();
    for &start in &prim_set {
        if visited.contains(&start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            for &nbr in &adj[cur] {
                if prim_set.contains(&nbr) && !visited.contains(&nbr) {
                    visited.insert(nbr);
                    queue.push_back(nbr);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

/// Projects a chart using area-weighted normal + 2D PCA, recursively splitting any folded/backfacing
/// polygons into clean sub-charts so zero inverted UV faces occur.
fn project_and_split_chart(
    geo: &Geometry,
    prims: Vec<usize>,
    face_normals: &[Vec3],
    face_areas: &[f32],
    adj: &[Vec<usize>],
    out_charts: &mut Vec<ProjectedChart>,
) {
    if prims.is_empty() {
        return;
    }
    let positions = geo.positions();

    // Area-weighted average normal for the chart.
    let mut n_sum = Vec3::ZERO;
    for &pi in &prims {
        n_sum += face_normals[pi] * face_areas[pi].max(1e-8);
    }
    let avg_n = normalize_vec3_libm(n_sum, face_normals[prims[0]]);

    let mut pts_set: BTreeSet<u32> = BTreeSet::new();
    for &pi in &prims {
        for &pt in geo.topology.prim_points(pi) {
            pts_set.insert(pt);
        }
    }

    let (u_axis, v_axis) = compute_chart_pca_frame(positions, &pts_set, avg_n);

    let mut uv_by_point: BTreeMap<u32, Vec2> = BTreeMap::new();
    for &pt in &pts_set {
        let p = positions[pt as usize];
        uv_by_point.insert(pt, Vec2::new(p.dot(u_axis), p.dot(v_axis)));
    }

    // Detect any polygon with negative or near-zero projected 2D signed area (folded/backfacing).
    if prims.len() > 1 {
        let mut good_prims = Vec::new();
        let mut bad_prims = Vec::new();
        for &pi in &prims {
            let pts = geo.topology.prim_points(pi);
            let p0_idx = pts[0];
            let p0 = positions[p0_idx as usize];
            let uv0 = uv_by_point[&p0_idx];
            let mut folded = false;
            for k in 1..(pts.len() - 1) {
                let p1_idx = pts[k];
                let p2_idx = pts[k + 1];
                let p1 = positions[p1_idx as usize];
                let p2 = positions[p2_idx as usize];
                let area3d_2 = vec3_length_libm((p1 - p0).cross(p2 - p0));
                if area3d_2 > 1e-10 {
                    let s2a =
                        signed_2d_double_area(uv0, uv_by_point[&p1_idx], uv_by_point[&p2_idx]);
                    if s2a <= 1e-3 * area3d_2 {
                        folded = true;
                        break;
                    }
                }
            }
            if folded {
                bad_prims.push(pi);
            } else {
                good_prims.push(pi);
            }
        }

        if !bad_prims.is_empty() {
            if good_prims.is_empty() {
                // Partition by hemisphere against the first face's normal (guaranteed strict progress).
                let ref_n = face_normals[prims[0]];
                let mut front = Vec::new();
                let mut back = Vec::new();
                for &pi in &prims {
                    if face_normals[pi].dot(ref_n) > 0.25 {
                        front.push(pi);
                    } else {
                        back.push(pi);
                    }
                }
                if front.is_empty() || back.is_empty() {
                    // Extreme fallback: isolate each face cleanly.
                    for pi in prims {
                        project_and_split_chart(
                            geo,
                            vec![pi],
                            face_normals,
                            face_areas,
                            adj,
                            out_charts,
                        );
                    }
                } else {
                    for comp in split_into_connected_components(&front, adj) {
                        project_and_split_chart(
                            geo,
                            comp,
                            face_normals,
                            face_areas,
                            adj,
                            out_charts,
                        );
                    }
                    for comp in split_into_connected_components(&back, adj) {
                        project_and_split_chart(
                            geo,
                            comp,
                            face_normals,
                            face_areas,
                            adj,
                            out_charts,
                        );
                    }
                }
                return;
            } else {
                for comp in split_into_connected_components(&good_prims, adj) {
                    project_and_split_chart(geo, comp, face_normals, face_areas, adj, out_charts);
                }
                for comp in split_into_connected_components(&bad_prims, adj) {
                    project_and_split_chart(geo, comp, face_normals, face_areas, adj, out_charts);
                }
                return;
            }
        }
    }

    let mut min_uv = Vec2::splat(f32::INFINITY);
    let mut max_uv = Vec2::splat(f32::NEG_INFINITY);
    for &uv in uv_by_point.values() {
        min_uv = min_uv.min(uv);
        max_uv = max_uv.max(uv);
    }
    if !min_uv.is_finite() || !max_uv.is_finite() {
        min_uv = Vec2::ZERO;
        max_uv = Vec2::ZERO;
    }
    for uv in uv_by_point.values_mut() {
        *uv -= min_uv;
    }
    let width = (max_uv.x - min_uv.x).max(1e-6);
    let height = (max_uv.y - min_uv.y).max(1e-6);
    let min_prim_idx = *prims.iter().min().unwrap_or(&0);

    out_charts.push(ProjectedChart {
        prims,
        min_prim_idx,
        uv_by_point,
        width,
        height,
    });
}

/// Runs deterministic boundary-pinned iterative conformal/harmonic UV relaxation (clamped cotangent
/// weights, 25 iterations) on a single chart. Reverts to the initial PCA projection if any triangle
/// would invert or become degenerate.
fn relax_chart_conformal(geo: &Geometry, chart: &mut ProjectedChart) {
    let n_pts = chart.uv_by_point.len();
    if n_pts < 4 || chart.prims.len() < 2 {
        return;
    }

    let positions = geo.positions();
    let pt_ids: Vec<u32> = chart.uv_by_point.keys().copied().collect();
    let mut pt_to_local: BTreeMap<u32, usize> = BTreeMap::new();
    for (i, &pt) in pt_ids.iter().enumerate() {
        pt_to_local.insert(pt, i);
    }

    // Identify boundary edges (shared by != 2 polygons within this chart) and collect fan triangles.
    let mut edge_use: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for &pi in &chart.prims {
        let pts = geo.topology.prim_points(pi);
        let n = pts.len();
        for k in 0..n {
            let u = pt_to_local[&pts[k]];
            let v = pt_to_local[&pts[(k + 1) % n]];
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_use.entry(key).or_insert(0) += 1;
        }
        let i0 = pt_to_local[&pts[0]];
        for k in 1..(n - 1) {
            let i1 = pt_to_local[&pts[k]];
            let i2 = pt_to_local[&pts[k + 1]];
            if i0 != i1 && i1 != i2 && i2 != i0 {
                tris.push([i0, i1, i2]);
            }
        }
    }

    let mut is_boundary = vec![false; n_pts];
    for (&(u, v), &cnt) in &edge_use {
        if cnt != 2 {
            is_boundary[u] = true;
            is_boundary[v] = true;
        }
    }

    if is_boundary.iter().all(|&b| b) {
        return;
    }

    // Accumulate positive-clamped cotangent (harmonic/conformal) weights on triangle edges.
    let mut edge_weights: BTreeMap<(usize, usize), f32> = BTreeMap::new();
    let mut initial_areas: Vec<f32> = Vec::with_capacity(tris.len());
    let mut uv: Vec<Vec2> = pt_ids.iter().map(|pt| chart.uv_by_point[pt]).collect();

    for &[a, b, c] in &tris {
        initial_areas.push(signed_2d_double_area(uv[a], uv[b], uv[c]));
        let pa = positions[pt_ids[a] as usize];
        let pb = positions[pt_ids[b] as usize];
        let pc = positions[pt_ids[c] as usize];

        let cot = |o: Vec3, p1: Vec3, p2: Vec3| -> f32 {
            let e1 = p1 - o;
            let e2 = p2 - o;
            let cross_len = vec3_length_libm(e1.cross(e2));
            if cross_len > 1e-8 && cross_len.is_finite() {
                (e1.dot(e2) / cross_len).clamp(0.05, 50.0)
            } else {
                0.05
            }
        };

        let w_ab = cot(pc, pa, pb);
        let w_bc = cot(pa, pb, pc);
        let w_ca = cot(pb, pc, pa);
        for ((u, v), w) in [((a, b), w_ab), ((b, c), w_bc), ((c, a), w_ca)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_weights.entry(key).or_insert(0.0) += w;
        }
    }

    let mut nbrs: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_pts];
    for (&(u, v), &w) in &edge_weights {
        nbrs[u].push((v, w));
        nbrs[v].push((u, w));
    }
    for list in &mut nbrs {
        let sum: f32 = list.iter().map(|&(_, w)| w).sum();
        if sum > 1e-12 {
            for (_, w) in list.iter_mut() {
                *w /= sum;
            }
        }
    }

    let mut uv_next = uv.clone();
    const ITERATIONS: usize = 25;
    for _ in 0..ITERATIONS {
        for i in 0..n_pts {
            if is_boundary[i] || nbrs[i].is_empty() {
                uv_next[i] = uv[i];
                continue;
            }
            let mut acc = Vec2::ZERO;
            for &(nb, w) in &nbrs[i] {
                acc += uv[nb] * w;
            }
            uv_next[i] = acc;
        }
        std::mem::swap(&mut uv, &mut uv_next);
    }

    // Verify zero triangle inversions before accepting the relaxed coordinates.
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let area = signed_2d_double_area(uv[a], uv[b], uv[c]);
        let init_a = initial_areas[ti];
        if !area.is_finite() || (init_a > 1e-10 && area <= (1e-4 * init_a).max(1e-11)) {
            return;
        }
    }

    // Re-normalize chart bbox origin to (0, 0).
    let mut min_uv = Vec2::splat(f32::INFINITY);
    let mut max_uv = Vec2::splat(f32::NEG_INFINITY);
    for &p in &uv {
        min_uv = min_uv.min(p);
        max_uv = max_uv.max(p);
    }
    if !min_uv.is_finite() || !max_uv.is_finite() {
        return;
    }
    for (i, &pt) in pt_ids.iter().enumerate() {
        chart.uv_by_point.insert(pt, uv[i] - min_uv);
    }
    chart.width = (max_uv.x - min_uv.x).max(1e-6);
    chart.height = (max_uv.y - min_uv.y).max(1e-6);
}

#[inline]
fn rect_contains(outer: Rect, inner: Rect) -> bool {
    const EPS: f32 = 1e-6;
    inner.x >= outer.x - EPS
        && inner.y >= outer.y - EPS
        && inner.x + inner.w <= outer.x + outer.w + EPS
        && inner.y + inner.h <= outer.y + outer.h + EPS
}

/// Deterministic MaxRects (Best Short Side Fit) packer into `[0, 1] x [0, 1]`.
/// `rects` are `(padded_w, padded_h)` in deterministic pack order.
fn maxrects_bssf_pack(rects: &[(f32, f32)], allow_rotate: bool) -> Option<Vec<PackedPlacement>> {
    const EPS: f32 = 1e-7;
    const MAX_FREE_RECTS: usize = 512;

    let mut free_rects = vec![Rect {
        x: 0.0,
        y: 0.0,
        w: 1.0,
        h: 1.0,
    }];
    let mut placements = Vec::with_capacity(rects.len());

    for &(pw, ph) in rects {
        if pw > 1.0 + EPS || ph > 1.0 + EPS {
            return None;
        }
        let mut best: Option<(f32, f32, f32, f32, bool, Rect)> = None;

        for &fr in &free_rects {
            // Unrotated candidate
            if pw <= fr.w + EPS && ph <= fr.h + EPS {
                let rem_x = (fr.w - pw).max(0.0);
                let rem_y = (fr.h - ph).max(0.0);
                let short_s = rem_x.min(rem_y);
                let long_s = rem_x.max(rem_y);
                let cand = (
                    short_s,
                    long_s,
                    fr.y,
                    fr.x,
                    false,
                    Rect {
                        x: fr.x,
                        y: fr.y,
                        w: pw,
                        h: ph,
                    },
                );
                if best.is_none_or(|b| {
                    cand.0
                        .total_cmp(&b.0)
                        .then_with(|| cand.1.total_cmp(&b.1))
                        .then_with(|| cand.2.total_cmp(&b.2))
                        .then_with(|| cand.3.total_cmp(&b.3))
                        .then_with(|| cand.4.cmp(&b.4))
                        .is_lt()
                }) {
                    best = Some(cand);
                }
            }
            // 90-degree rotated candidate
            if allow_rotate && ph <= fr.w + EPS && pw <= fr.h + EPS {
                let rem_x = (fr.w - ph).max(0.0);
                let rem_y = (fr.h - pw).max(0.0);
                let short_s = rem_x.min(rem_y);
                let long_s = rem_x.max(rem_y);
                let cand = (
                    short_s,
                    long_s,
                    fr.y,
                    fr.x,
                    true,
                    Rect {
                        x: fr.x,
                        y: fr.y,
                        w: ph,
                        h: pw,
                    },
                );
                if best.is_none_or(|b| {
                    cand.0
                        .total_cmp(&b.0)
                        .then_with(|| cand.1.total_cmp(&b.1))
                        .then_with(|| cand.2.total_cmp(&b.2))
                        .then_with(|| cand.3.total_cmp(&b.3))
                        .then_with(|| cand.4.cmp(&b.4))
                        .is_lt()
                }) {
                    best = Some(cand);
                }
            }
        }

        let (_, _, _, _, rotated, placed) = best?;
        // Strict containment check inside [0, 1]^2
        if placed.x + placed.w > 1.0 + 1e-5 || placed.y + placed.h > 1.0 + 1e-5 {
            return None;
        }
        placements.push(PackedPlacement {
            x: placed.x,
            y: placed.y,
            rotated,
        });

        // Split all intersecting free rectangles around `placed`.
        let mut next_free: Vec<Rect> = Vec::with_capacity(free_rects.len() + 4);
        for fr in free_rects {
            let disjoint = placed.x >= fr.x + fr.w - EPS
                || placed.x + placed.w <= fr.x + EPS
                || placed.y >= fr.y + fr.h - EPS
                || placed.y + placed.h <= fr.y + EPS;
            if disjoint {
                next_free.push(fr);
                continue;
            }
            if placed.x > fr.x + EPS {
                next_free.push(Rect {
                    x: fr.x,
                    y: fr.y,
                    w: placed.x - fr.x,
                    h: fr.h,
                });
            }
            if placed.x + placed.w < fr.x + fr.w - EPS {
                let nx = placed.x + placed.w;
                next_free.push(Rect {
                    x: nx,
                    y: fr.y,
                    w: (fr.x + fr.w) - nx,
                    h: fr.h,
                });
            }
            if placed.y > fr.y + EPS {
                next_free.push(Rect {
                    x: fr.x,
                    y: fr.y,
                    w: fr.w,
                    h: placed.y - fr.y,
                });
            }
            if placed.y + placed.h < fr.y + fr.h - EPS {
                let ny = placed.y + placed.h;
                next_free.push(Rect {
                    x: fr.x,
                    y: ny,
                    w: fr.w,
                    h: (fr.y + fr.h) - ny,
                });
            }
        }

        // Prune redundant rectangles contained within other free rectangles.
        let mut keep = vec![true; next_free.len()];
        for i in 0..next_free.len() {
            if !keep[i] {
                continue;
            }
            for j in (i + 1)..next_free.len() {
                if !keep[j] {
                    continue;
                }
                if rect_contains(next_free[j], next_free[i]) {
                    keep[i] = false;
                    break;
                }
                if rect_contains(next_free[i], next_free[j]) {
                    keep[j] = false;
                }
            }
        }
        free_rects = next_free
            .into_iter()
            .zip(keep)
            .filter_map(|(r, k)| k.then_some(r))
            .collect();

        // Keep free_rects bounded deterministically for huge island counts.
        if free_rects.len() > MAX_FREE_RECTS {
            free_rects.sort_by(|a, b| {
                (b.w * b.h)
                    .total_cmp(&(a.w * a.h))
                    .then_with(|| a.y.total_cmp(&b.y))
                    .then_with(|| a.x.total_cmp(&b.x))
            });
            free_rects.truncate(MAX_FREE_RECTS);
        }
    }

    Some(placements)
}

/// Evaluates Operator #43 (`uv_unwrap`): deterministic pure-Rust chart segmentation,
/// optional conformal relaxation, and MaxRects atlas packing into `[0, 1] x [0, 1]`.
pub fn eval_uv_unwrap(input: &Geometry, params: &UvUnwrapParams) -> Result<Geometry, OpError> {
    EvalLimits::require_range_f32(
        "uv_unwrap",
        "angle_limit_deg",
        params.angle_limit_deg,
        5.0,
        89.0,
    )?;
    EvalLimits::require_range_f32(
        "uv_unwrap",
        "max_chart_angle_deg",
        params.max_chart_angle_deg,
        10.0,
        170.0,
    )?;
    EvalLimits::require_range_f32("uv_unwrap", "margin", params.margin, 0.0, 0.1)?;

    let target_attrib = params.target_attrib.trim();
    if target_attrib.is_empty() {
        return Err(OpError::InvalidParam {
            op: "uv_unwrap",
            param: "target_attrib",
            reason: "target_attrib must be non-empty".to_string(),
        });
    }
    let island_attrib = match &params.island_attrib {
        Some(name) => {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(OpError::InvalidParam {
                    op: "uv_unwrap",
                    param: "island_attrib",
                    reason: "island_attrib must be non-empty when provided".to_string(),
                });
            }
            Some(trimmed.to_string())
        }
        None => None,
    };

    let prim_filter: Option<Vec<bool>> = match &params.group {
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            match grp.domain {
                AttributeDomain::Primitive => Some(grp.mask.as_ref().clone()),
                _ => {
                    let pt_mask = input
                        .resolve_point_mask(gname)
                        .ok_or_else(|| OpError::group_not_found(input, gname))?;
                    Some(
                        (0..input.prim_count())
                            .map(|pi| {
                                input
                                    .topology
                                    .prim_points(pi)
                                    .iter()
                                    .all(|&pt| pt_mask[pt as usize])
                            })
                            .collect(),
                    )
                }
            }
        }
        None => None,
    };

    let existing_uv = input
        .get_attrib(AttributeDomain::Vertex, target_attrib)
        .and_then(AttributeColumn::as_vec2);
    let mut out_uv = match existing_uv {
        Some(prev) => prev.to_vec(),
        None => vec![Vec2::ZERO; input.vertex_count()],
    };
    let mut out_islands = vec![-1i32; input.prim_count()];

    // Collect selected polygon primitives.
    let mut selected_prims: Vec<usize> = Vec::new();
    let mut is_selected = vec![false; input.prim_count()];
    for pi in 0..input.prim_count() {
        if prim_filter.as_ref().is_none_or(|m| m[pi])
            && input.topology.prim_kind(pi) == PrimKind::Polygon
            && input.topology.prim_vertex_range(pi).len() >= 3
        {
            selected_prims.push(pi);
            is_selected[pi] = true;
        }
    }

    if selected_prims.is_empty() {
        let mut out = input.clone();
        out.insert_attrib(
            AttributeDomain::Vertex,
            target_attrib.to_string(),
            AttributeColumn::from_vec2(out_uv),
        )?;
        if let Some(iname) = island_attrib {
            out.insert_attrib(
                AttributeDomain::Primitive,
                iname,
                AttributeColumn::from_i32(out_islands),
            )?;
        }
        out.validate()?;
        return Ok(out);
    }

    let positions = input.positions();
    let prim_count = input.prim_count();
    let mut face_normals = vec![Vec3::Y; prim_count];
    let mut face_areas = vec![0.0f32; prim_count];
    for &pi in &selected_prims {
        let (n, area) = compute_polygon_normal_and_area(positions, input.topology.prim_points(pi));
        face_normals[pi] = n;
        face_areas[pi] = area;
    }

    let prim_materials = input
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings);
    let material_of = |pi: usize| -> &str {
        prim_materials
            .and_then(|s| s.get(pi))
            .map(String::as_str)
            .unwrap_or("")
    };

    // Build deterministic manifold face adjacency across oppositely oriented shared edges.
    let mut edge_faces: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    for &pi in &selected_prims {
        let pts = input.topology.prim_points(pi);
        let n = pts.len();
        for k in 0..n {
            let u = pts[k];
            let v = pts[(k + 1) % n];
            if u == v {
                continue;
            }
            let (key, fwd) = if u < v {
                ((u, v), true)
            } else {
                ((v, u), false)
            };
            edge_faces.entry(key).or_default().push((pi, fwd));
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); prim_count];
    for inc in edge_faces.values() {
        if inc.len() == 2 && inc[0].0 != inc[1].0 && inc[0].1 != inc[1].1 {
            let (a, b) = (inc[0].0, inc[1].0);
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    // Stage 1: Grow connected charts respecting dihedral limit, max chart angle, and material splits.
    let cos_angle_limit = libm::cosf(params.angle_limit_deg.to_radians());
    let cos_max_chart = libm::cosf(params.max_chart_angle_deg.to_radians());
    let mut visited = vec![false; prim_count];
    let mut raw_charts: Vec<Vec<usize>> = Vec::new();

    for &seed_pi in &selected_prims {
        if visited[seed_pi] {
            continue;
        }
        visited[seed_pi] = true;
        let seed_mat = material_of(seed_pi);
        let mut chart_prims = vec![seed_pi];
        let mut chart_n_sum = face_normals[seed_pi] * face_areas[seed_pi].max(1e-8);
        let mut queue = VecDeque::from([seed_pi]);

        while let Some(cur) = queue.pop_front() {
            let chart_avg_n = normalize_vec3_libm(chart_n_sum, face_normals[seed_pi]);
            for &nbr in &adj[cur] {
                if visited[nbr] || !is_selected[nbr] {
                    continue;
                }
                if params.split_by_material && material_of(nbr) != seed_mat {
                    continue;
                }
                if face_normals[cur].dot(face_normals[nbr]) < cos_angle_limit {
                    continue;
                }
                if face_normals[nbr].dot(chart_avg_n) < cos_max_chart {
                    continue;
                }
                visited[nbr] = true;
                chart_prims.push(nbr);
                chart_n_sum += face_normals[nbr] * face_areas[nbr].max(1e-8);
                queue.push_back(nbr);
            }
        }
        chart_prims.sort_unstable();
        raw_charts.push(chart_prims);
    }

    // Stage 2: Project each chart via PCA + split any folded/backfacing faces cleanly.
    let mut charts: Vec<ProjectedChart> = Vec::with_capacity(raw_charts.len());
    for raw in raw_charts {
        project_and_split_chart(input, raw, &face_normals, &face_areas, &adj, &mut charts);
    }

    // Stage 3: Optional conformal/harmonic relaxation per chart (reverts individually if any flip).
    if params.method == UvUnwrapMethod::Conformal {
        for chart in &mut charts {
            relax_chart_conformal(input, chart);
        }
    }

    // Assign deterministic island IDs ordered by `min_prim_idx`.
    charts.sort_by_key(|c| c.min_prim_idx);
    let num_charts = charts.len();

    // Base unscaled chart dimensions: world-space metric when `normalize_texel_density = true`,
    // or equalized chart area when `normalize_texel_density = false`.
    let base_dims: Vec<(f32, f32, f32)> = charts
        .iter()
        .map(|c| {
            if params.normalize_texel_density {
                (c.width, c.height, 1.0f32)
            } else {
                let s = 1.0 / libm::sqrtf((c.width * c.height).max(1e-12));
                (c.width * s, c.height * s, s)
            }
        })
        .collect();

    // Build deterministic pack order: largest max-side, then largest area, then min_prim_idx.
    let mut pack_order: Vec<usize> = (0..num_charts).collect();
    pack_order.sort_by(|&a, &b| {
        let (wa, ha, _) = base_dims[a];
        let (wb, hb, _) = base_dims[b];
        wb.max(hb)
            .total_cmp(&wa.max(ha))
            .then_with(|| (wb * hb).total_cmp(&(wa * ha)))
            .then_with(|| charts[a].min_prim_idx.cmp(&charts[b].min_prim_idx))
    });

    // Ensure margin alone can never exceed [0, 1]^2 on extreme multi-thousand-island meshes.
    let max_safe_margin = if num_charts > 1 {
        0.5 / libm::sqrtf(num_charts as f32)
    } else {
        0.49
    };
    let eff_margin = params.margin.min(max_safe_margin);
    let pad = eff_margin * 0.5;

    // Stage 4: Binary search uniform global scale factor with MaxRects-BSSF packing.
    let total_base_area: f32 = base_dims.iter().map(|&(w, h, _)| w * h).sum();
    let max_base_dim: f32 = base_dims
        .iter()
        .map(|&(w, h, _)| w.max(h))
        .fold(1e-6f32, f32::max);
    let area_bound = (1.0 - eff_margin).max(1e-3) / libm::sqrtf(total_base_area.max(1e-12));
    let dim_bound = (1.0 - eff_margin).max(1e-3) / max_base_dim;
    let mut s_hi = area_bound.min(dim_bound);
    let mut s_lo = 0.0f32;

    let build_padded_rects = |scale: f32| -> Vec<(f32, f32)> {
        pack_order
            .iter()
            .map(|&ci| {
                let (bw, bh, _) = base_dims[ci];
                (bw * scale + eff_margin, bh * scale + eff_margin)
            })
            .collect()
    };

    let (best_scale, best_placements) =
        if let Some(p) = maxrects_bssf_pack(&build_padded_rects(s_hi), params.allow_rotate) {
            (s_hi, p)
        } else {
            let mut best_s = 0.0f32;
            let mut best_p: Option<Vec<PackedPlacement>> = None;
            for _ in 0..24 {
                let mid = 0.5 * (s_lo + s_hi);
                if let Some(p) = maxrects_bssf_pack(&build_padded_rects(mid), params.allow_rotate) {
                    best_s = mid;
                    best_p = Some(p);
                    s_lo = mid;
                } else {
                    s_hi = mid;
                }
            }
            if let Some(p) = best_p {
                (best_s, p)
            } else {
                // Guaranteed non-overlapping uniform grid fallback.
                let cols = libm::ceilf(libm::sqrtf(num_charts as f32)) as usize;
                let cell = 1.0 / cols.max(1) as f32;
                let inner = (cell - eff_margin).max(cell * 0.5);
                let fallback_scale = inner / max_base_dim;
                let mut fallback_p = Vec::with_capacity(num_charts);
                for slot in 0..num_charts {
                    let gx = slot % cols;
                    let gy = slot / cols;
                    fallback_p.push(PackedPlacement {
                        x: gx as f32 * cell,
                        y: gy as f32 * cell,
                        rotated: false,
                    });
                }
                (fallback_scale, fallback_p)
            }
        };

    // Write final packed UVs and optional Primitive island IDs.
    for (slot_idx, &chart_idx) in pack_order.iter().enumerate() {
        let chart = &charts[chart_idx];
        let (_, _, per_chart_norm) = base_dims[chart_idx];
        let scale = best_scale * per_chart_norm;
        let place = best_placements[slot_idx];
        let scaled_h = chart.height * scale;

        for &pi in &chart.prims {
            out_islands[pi] = chart_idx as i32;
            let range = input.topology.prim_vertex_range(pi);
            for v in range {
                let pt = input.topology.vertex_to_point[v];
                let local = chart.uv_by_point[&pt] * scale;
                // Proper 90-degree CCW rotation (det = +1) preserves face winding (zero flipped faces).
                let positioned = if place.rotated {
                    Vec2::new(scaled_h - local.y, local.x)
                } else {
                    local
                };
                let final_uv = Vec2::new(
                    (place.x + pad + positioned.x).clamp(0.0, 1.0),
                    (place.y + pad + positioned.y).clamp(0.0, 1.0),
                );
                out_uv[v] = final_uv;
            }
        }
    }

    let mut out = input.clone();
    out.insert_attrib(
        AttributeDomain::Vertex,
        target_attrib.to_string(),
        AttributeColumn::from_vec2(out_uv),
    )?;
    if let Some(iname) = island_attrib {
        out.insert_attrib(
            AttributeDomain::Primitive,
            iname,
            AttributeColumn::from_i32(out_islands),
        )?;
    }
    out.validate()?;
    Ok(out)
}
