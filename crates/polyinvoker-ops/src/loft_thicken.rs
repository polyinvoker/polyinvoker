use std::collections::{BTreeMap, HashMap, HashSet};

use glam::Vec3;
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, ElementGroup, Geometry, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::normals::{NormalsMode, NormalsParams, eval_normals, polygon_newell_twice_area_vec};

// ============================================================================
// 1. LOFT / SKIN / BRIDGE (Multi-Profile Cross-Section Skinning & Loop Bridge)
// ============================================================================

/// Longitudinal interpolation mode across lofted profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LoftInterpolation {
    /// Smooth Catmull-Rom spline skin passing directly through all profile curves.
    #[default]
    CatmullRom,
    /// Straight polyhedral segments between consecutive profiles.
    Linear,
}

fn default_loft_subdivs() -> u32 {
    4
}

fn default_true() -> bool {
    true
}

fn default_crease_angle() -> f32 {
    42.0
}

/// Parameters for `loft` (`aliases: skin, bridge`): skins across `2+` profile curves
/// (including heterogeneous vertex counts such as square -> octagon -> circle) or bridges
/// open polygon loops / selected face groups into a watertight manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoftParams {
    /// Longitudinal interpolation between profiles (`catmull_rom` default, or `linear`).
    #[serde(default)]
    pub interpolation: LoftInterpolation,
    /// Number of quad-ring subdivisions per span between consecutive profiles (`1..=128`, default `4`).
    #[serde(default = "default_loft_subdivs")]
    pub subdivisions: u32,
    /// Optional uniform vertex count per profile (`3..=512`). When omitted, preserves exact vertices if all profiles match or arc-length resamples to `max_vertices.max(12)` when counts differ.
    #[serde(default)]
    pub profile_samples: Option<u32>,
    /// Connect the last profile back to the first profile into a closed longitudinal loop (`default = false`).
    #[serde(default)]
    pub closed: bool,
    /// Triangulate planar end caps on closed-profile lofts when `closed = false` (`default = true`) to produce a watertight solid.
    #[serde(default = "default_true")]
    pub caps: bool,
    /// Automatically co-orient profile winding and cyclically shift start vertices to minimize twist (`default = true`).
    #[serde(default = "default_true")]
    pub align_profiles: bool,
    /// Optional `Primitive` group on polygon mesh input(s): removes the selected cap patches and bridges a welded watertight tunnel between their boundary loops.
    #[serde(default)]
    pub bridge_group: Option<String>,
    /// Auto-smooth Face-Weighted Normal (`Vertex` `@N`) crease threshold in degrees (`default = 42.0`).
    #[serde(default = "default_crease_angle")]
    pub crease_angle_deg: f32,
    /// Optional Primitive `@material` tag assigned to generated loft/bridge faces.
    #[serde(default)]
    pub material: Option<String>,
}

impl Default for LoftParams {
    fn default() -> Self {
        Self {
            interpolation: LoftInterpolation::CatmullRom,
            subdivisions: default_loft_subdivs(),
            profile_samples: None,
            closed: false,
            caps: true,
            align_profiles: true,
            bridge_group: None,
            crease_angle_deg: default_crease_angle(),
            material: None,
        }
    }
}

#[derive(Clone)]
struct ProfileCurve {
    pts: Vec<Vec3>,
    closed: bool,
}

fn resample_profile_curve(pts: &[Vec3], closed: bool, target_count: usize) -> Vec<Vec3> {
    if pts.len() == target_count || pts.len() < 2 || target_count < 2 {
        return pts.to_vec();
    }
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    let mut cum = Vec::with_capacity(seg_count + 1);
    cum.push(0.0f32);
    let mut total = 0.0f32;
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        total += a.distance(b);
        cum.push(total);
    }
    if total <= 1e-8 {
        return vec![pts[0]; target_count];
    }

    let denom = if closed {
        target_count as f32
    } else {
        (target_count - 1) as f32
    };
    let mut out = Vec::with_capacity(target_count);
    for k in 0..target_count {
        let target_s = (k as f32 / denom) * total;
        let seg = match cum.binary_search_by(|v| v.total_cmp(&target_s)) {
            Ok(idx) => idx.min(seg_count - 1),
            Err(ins) => ins.saturating_sub(1).min(seg_count - 1),
        };
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let alpha = ((target_s - s0) / (s1 - s0).max(1e-8)).clamp(0.0, 1.0);
        let a = pts[seg];
        let b = pts[(seg + 1) % pts.len()];
        out.push(a.lerp(b, alpha));
    }
    out
}

fn loop_centroid(pts: &[Vec3]) -> Vec3 {
    if pts.is_empty() {
        Vec3::ZERO
    } else {
        pts.iter().copied().sum::<Vec3>() / (pts.len() as f32)
    }
}

fn loop_area_normal(pts: &[Vec3]) -> Vec3 {
    let n = pts.len();
    if n < 3 {
        return Vec3::ZERO;
    }
    let c = loop_centroid(pts);
    let mut acc = Vec3::ZERO;
    for i in 0..n {
        let a = pts[i] - c;
        let b = pts[(i + 1) % n] - c;
        acc += a.cross(b);
    }
    acc.normalize_or_zero()
}

fn best_cyclic_shift_and_orient(
    prev: &[Vec3],
    curr: &[Vec3],
    closed: bool,
    allow_reverse: bool,
) -> Vec<Vec3> {
    let m = curr.len();
    if m != prev.len() || m < 2 {
        return curr.to_vec();
    }
    let c_prev = loop_centroid(prev);
    let c_curr = loop_centroid(curr);
    let rel_prev: Vec<Vec3> = prev.iter().map(|&p| p - c_prev).collect();

    if !closed {
        let fwd_cost: f32 = (0..m)
            .map(|i| rel_prev[i].distance_squared(curr[i] - c_curr))
            .sum();
        if !allow_reverse {
            return curr.to_vec();
        }
        let rev_cost: f32 = (0..m)
            .map(|i| rel_prev[i].distance_squared(curr[m - 1 - i] - c_curr))
            .sum();
        return if rev_cost + 1e-6 < fwd_cost {
            curr.iter().rev().copied().collect()
        } else {
            curr.to_vec()
        };
    }

    let n_prev = loop_area_normal(prev);
    let mut candidates: Vec<Vec<Vec3>> = vec![curr.to_vec()];
    if allow_reverse {
        let mut rev = curr.to_vec();
        rev.reverse();
        // If both loops have well-defined plane normals, prefer the winding whose normal aligns with `n_prev`!
        let n_fwd = loop_area_normal(curr);
        if n_prev != Vec3::ZERO && n_fwd != Vec3::ZERO {
            if n_prev.dot(n_fwd) < -0.05 {
                candidates = vec![rev];
            } else if n_prev.dot(n_fwd) > 0.05 {
                candidates = vec![curr.to_vec()];
            } else {
                candidates.push(rev);
            }
        } else {
            candidates.push(rev);
        }
    }

    let mut best_loop = curr.to_vec();
    let mut best_cost = f32::INFINITY;
    for cand in &candidates {
        for shift in 0..m {
            let cost: f32 = (0..m)
                .map(|i| rel_prev[i].distance_squared(cand[(i + shift) % m] - c_curr))
                .sum();
            if cost < best_cost {
                best_cost = cost;
                best_loop = (0..m).map(|i| cand[(i + shift) % m]).collect();
            }
        }
    }
    best_loop
}

fn catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn point_in_tri_2d(p: (f32, f32), a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> bool {
    let cross = |u: (f32, f32), v: (f32, f32), w: (f32, f32)| -> f32 {
        (v.0 - u.0) * (w.1 - u.1) - (v.1 - u.1) * (w.0 - u.0)
    };
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    let has_neg = (c1 < -1e-6) || (c2 < -1e-6) || (c3 < -1e-6);
    let has_pos = (c1 > 1e-6) || (c2 > 1e-6) || (c3 > 1e-6);
    !(has_neg && has_pos)
}

pub(crate) fn triangulate_planar_loop_3d(positions: &[Vec3], ring: &[u32]) -> Vec<[u32; 3]> {
    let n = ring.len();
    if n < 3 {
        return Vec::new();
    }
    let mut plane_n = polygon_newell_twice_area_vec(positions, ring).normalize_or_zero();
    if plane_n == Vec3::ZERO {
        plane_n = Vec3::Y;
    }
    let ref_up = if plane_n.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let tangent = ref_up.cross(plane_n).normalize();
    let bitangent = plane_n.cross(tangent).normalize();
    let origin = positions[ring[0] as usize];

    let pts_2d: Vec<(f32, f32)> = ring
        .iter()
        .map(|&idx| {
            let d = positions[idx as usize] - origin;
            (d.dot(tangent), d.dot(bitangent))
        })
        .collect();

    // Preserve exact `ring` winding so perimeter edges always pair oppositely with extruded/lofted walls!
    let mut rem: Vec<usize> = (0..n).collect();

    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    while rem.len() > 3 && guard < n * n + 8 {
        guard += 1;
        let m = rem.len();
        let mut best_ear: Option<(usize, f32)> = None;
        let mut fallback_ear: Option<(usize, f32)> = None;

        for i in 0..m {
            let i_prev = rem[(i + m - 1) % m];
            let i_curr = rem[i];
            let i_next = rem[(i + 1) % m];
            let a = pts_2d[i_prev];
            let b = pts_2d[i_curr];
            let c = pts_2d[i_next];
            let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if fallback_ear.is_none_or(|(_, best_c)| cross > best_c) {
                fallback_ear = Some((i, cross));
            }
            if cross <= 1e-8 {
                continue;
            }
            let has_inside = rem.iter().any(|&other| {
                if other == i_prev || other == i_curr || other == i_next {
                    return false;
                }
                let p = pts_2d[other];
                let near_corner = ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2) < 1e-10)
                    || ((p.0 - b.0).powi(2) + (p.1 - b.1).powi(2) < 1e-10)
                    || ((p.0 - c.0).powi(2) + (p.1 - c.1).powi(2) < 1e-10);
                !near_corner && point_in_tri_2d(p, a, b, c)
            });
            if !has_inside {
                let ab2 = (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
                let bc2 = (c.0 - b.0).powi(2) + (c.1 - b.1).powi(2);
                let ca2 = (a.0 - c.0).powi(2) + (a.1 - c.1).powi(2);
                let quality = cross / (ab2 + bc2 + ca2).max(1e-12);
                if best_ear.is_none_or(|(_, best_q)| quality > best_q) {
                    best_ear = Some((i, quality));
                }
            }
        }

        if let Some((pick, _)) = best_ear.or(fallback_ear) {
            let i_prev = rem[(pick + m - 1) % m];
            let i_curr = rem[pick];
            let i_next = rem[(pick + 1) % m];
            tris.push([ring[i_prev], ring[i_curr], ring[i_next]]);
            rem.remove(pick);
        } else {
            break;
        }
    }
    if rem.len() == 3 {
        tris.push([ring[rem[0]], ring[rem[1]], ring[rem[2]]]);
    }
    tris
}

#[inline]
fn signed_area_2d_f64(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum
}

#[inline]
fn cross_2d_f64(u: (f64, f64), v: (f64, f64), w: (f64, f64)) -> f64 {
    (v.0 - u.0) * (w.1 - u.1) - (v.1 - u.1) * (w.0 - u.0)
}

#[inline]
fn point_in_tri_2d_f64(
    p: (f64, f64),
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    eps: f64,
) -> bool {
    let d1 = cross_2d_f64(a, b, p);
    let d2 = cross_2d_f64(b, c, p);
    let d3 = cross_2d_f64(c, a, p);
    let has_neg = d1 < -eps || d2 < -eps || d3 < -eps;
    let has_pos = d1 > eps || d2 > eps || d3 > eps;
    !(has_neg && has_pos)
}

/// Even-odd point-in-polygon test in 2D (`true` iff `p` is strictly inside `ring`).
fn point_strictly_inside_ring_2d(p: (f64, f64), ring: &[(f64, f64)], eps: f64) -> bool {
    let n = ring.len();
    let mut inside = false;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len2 = dx * dx + dy * dy;
        if len2 > 0.0 {
            let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2;
            if (-1e-9..=1.0 + 1e-9).contains(&t) {
                let px = a.0 + t.clamp(0.0, 1.0) * dx;
                let py = a.1 + t.clamp(0.0, 1.0) * dy;
                if (p.0 - px).hypot(p.1 - py) <= eps {
                    return false;
                }
            }
        }
        if ((a.1 > p.1) != (b.1 > p.1)) && (p.0 < a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1)) {
            inside = !inside;
        }
    }
    inside
}

fn segments_intersect_2d(
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    d: (f64, f64),
    eps_area: f64,
    eps_coord: f64,
) -> bool {
    if a.0.max(b.0) + eps_coord < c.0.min(d.0) - eps_coord
        || c.0.max(d.0) + eps_coord < a.0.min(b.0) - eps_coord
        || a.1.max(b.1) + eps_coord < c.1.min(d.1) - eps_coord
        || c.1.max(d.1) + eps_coord < a.1.min(b.1) - eps_coord
    {
        return false;
    }
    let o1 = cross_2d_f64(a, b, c);
    let o2 = cross_2d_f64(a, b, d);
    let o3 = cross_2d_f64(c, d, a);
    let o4 = cross_2d_f64(c, d, b);
    if (o1 > eps_area && o2 < -eps_area || o1 < -eps_area && o2 > eps_area)
        && (o3 > eps_area && o4 < -eps_area || o3 < -eps_area && o4 > eps_area)
    {
        return true;
    }
    let on_seg = |u: (f64, f64), v: (f64, f64), p: (f64, f64)| -> bool {
        p.0 >= u.0.min(v.0) - eps_coord
            && p.0 <= u.0.max(v.0) + eps_coord
            && p.1 >= u.1.min(v.1) - eps_coord
            && p.1 <= u.1.max(v.1) + eps_coord
    };
    (o1.abs() <= eps_area && on_seg(a, b, c))
        || (o2.abs() <= eps_area && on_seg(a, b, d))
        || (o3.abs() <= eps_area && on_seg(c, d, a))
        || (o4.abs() <= eps_area && on_seg(c, d, b))
}

fn rings_edges_intersect_2d(
    r1: &[(f64, f64)],
    r2: &[(f64, f64)],
    eps_area: f64,
    eps_coord: f64,
) -> bool {
    for i in 0..r1.len() {
        let a = r1[i];
        let b = r1[(i + 1) % r1.len()];
        for j in 0..r2.len() {
            let c = r2[j];
            let d = r2[(j + 1) % r2.len()];
            if segments_intersect_2d(a, b, c, d, eps_area, eps_coord) {
                return true;
            }
        }
    }
    false
}

/// Tests whether `curr -> target` lies inside the CCW interior angular wedge `(prev -> curr -> next)`.
fn in_vertex_cone_2d(
    prev: (f64, f64),
    curr: (f64, f64),
    next: (f64, f64),
    target: (f64, f64),
    eps_area: f64,
) -> bool {
    let left_in = cross_2d_f64(prev, curr, target);
    let left_out = cross_2d_f64(curr, next, target);
    let turn = cross_2d_f64(prev, curr, next);
    if turn >= -eps_area {
        left_in >= -eps_area && left_out >= -eps_area
    } else {
        left_in >= -eps_area || left_out >= -eps_area
    }
}

/// Triangulates a planar 3D outer loop (`CCW` relative to `plane_n`) containing zero or more
/// coplanar inner hole loops (`CW` relative to `plane_n`) using pure-Rust Eberly bridge-hole
/// elimination + scale-adaptive `f64` ear clipping.
pub(crate) fn triangulate_planar_loop_with_holes_3d(
    positions: &[Vec3],
    outer: &[u32],
    holes: &[Vec<u32>],
    plane_n: Vec3,
) -> Result<Vec<[u32; 3]>, OpError> {
    if outer.len() < 3 {
        return Err(OpError::InvalidParam {
            op: "extrude",
            param: "inputs",
            reason: "outer profile curve must have at least 3 points".to_string(),
        });
    }
    if holes.is_empty() {
        return Ok(triangulate_planar_loop_3d(positions, outer));
    }

    let n = plane_n.normalize_or_zero();
    let plane_n = if n == Vec3::ZERO { Vec3::Y } else { n };
    let ref_up = if plane_n.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let tangent = ref_up.cross(plane_n).normalize().as_dvec3();
    let bitangent = plane_n.as_dvec3().cross(tangent).normalize_or_zero();
    let origin = positions[outer[0] as usize].as_dvec3();

    let project = |idx: u32| -> (f64, f64) {
        let d = positions[idx as usize].as_dvec3() - origin;
        (d.dot(tangent), d.dot(bitangent))
    };

    let mut poly: Vec<u32> = outer.to_vec();
    let mut outer_2d: Vec<(f64, f64)> = poly.iter().map(|&i| project(i)).collect();
    if signed_area_2d_f64(&outer_2d) < 0.0 {
        poly.reverse();
        outer_2d.reverse();
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &outer_2d {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let scale = ((max_x - min_x).hypot(max_y - min_y)).max(1e-6);
    let eps_coord = scale * 1e-9;
    let eps_area = scale * scale * 1e-13;

    struct HoleWork {
        ring: Vec<u32>,
        ring_2d: Vec<(f64, f64)>,
        m_pos: usize,
        m_xy: (f64, f64),
    }
    let mut work_holes: Vec<HoleWork> = Vec::with_capacity(holes.len());
    for hole in holes {
        if hole.len() < 3 {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "hole profile curve must have at least 3 points".to_string(),
            });
        }
        let mut h = hole.clone();
        let mut h2d: Vec<(f64, f64)> = h.iter().map(|&i| project(i)).collect();
        let area = signed_area_2d_f64(&h2d);
        if area.abs() <= eps_area {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "hole profile curve has zero area in the outer profile plane".to_string(),
            });
        }
        if area > 0.0 {
            h.reverse();
            h2d.reverse();
        }
        if !h2d
            .iter()
            .all(|&pt| point_strictly_inside_ring_2d(pt, &outer_2d, eps_coord))
            || rings_edges_intersect_2d(&h2d, &outer_2d, eps_area, eps_coord)
        {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "hole profile curve must lie strictly inside the outer profile curve without touching or crossing it".to_string(),
            });
        }
        for prev in &work_holes {
            if rings_edges_intersect_2d(&h2d, &prev.ring_2d, eps_area, eps_coord)
                || point_strictly_inside_ring_2d(h2d[0], &prev.ring_2d, eps_coord)
                || point_strictly_inside_ring_2d(prev.ring_2d[0], &h2d, eps_coord)
            {
                return Err(OpError::InvalidParam {
                    op: "extrude",
                    param: "inputs",
                    reason: "hole profile curves must be pairwise disjoint and non-nested"
                        .to_string(),
                });
            }
        }
        let mut best_i = 0usize;
        let mut best_xy = h2d[0];
        for (i, &xy) in h2d.iter().enumerate().skip(1) {
            if xy.0 > best_xy.0 + eps_coord
                || ((xy.0 - best_xy.0).abs() <= eps_coord && xy.1 > best_xy.1)
            {
                best_i = i;
                best_xy = xy;
            }
        }
        work_holes.push(HoleWork {
            ring: h,
            ring_2d: h2d,
            m_pos: best_i,
            m_xy: best_xy,
        });
    }

    work_holes.sort_by(|a, b| {
        b.m_xy
            .0
            .total_cmp(&a.m_xy.0)
            .then_with(|| b.m_xy.1.total_cmp(&a.m_xy.1))
    });

    for hw in work_holes {
        let m = hw.m_xy;
        let pn = poly.len();
        let poly_xy: Vec<(f64, f64)> = poly.iter().map(|&id| project(id)).collect();

        let resolve_cone_occurrence = |cand_pos: usize| -> usize {
            let target_id = poly[cand_pos];
            let prev = poly_xy[(cand_pos + pn - 1) % pn];
            let curr = poly_xy[cand_pos];
            let next = poly_xy[(cand_pos + 1) % pn];
            if in_vertex_cone_2d(prev, curr, next, m, eps_area) {
                return cand_pos;
            }
            for k in 0..pn {
                if poly[k] == target_id {
                    let kp = poly_xy[(k + pn - 1) % pn];
                    let kc = poly_xy[k];
                    let kn = poly_xy[(k + 1) % pn];
                    if in_vertex_cone_2d(kp, kc, kn, m, eps_area) {
                        return k;
                    }
                }
            }
            cand_pos
        };

        // Shoot +X ray against UPWARD edges only (`a.1 <= m.1 && b.1 > m.1`), so downward backside
        // edges of earlier hole bridges are never hit from the wrong side!
        let mut best_ix = f64::INFINITY;
        let mut best_edge_start: Option<usize> = None;
        let mut exact_vertex_hit: Option<usize> = None;

        for i in 0..pn {
            let a = poly_xy[i];
            let b = poly_xy[(i + 1) % pn];
            if a.1 <= m.1 && b.1 > m.1 {
                let t = (m.1 - a.1) / (b.1 - a.1);
                let ix = a.0 + t * (b.0 - a.0);
                if ix >= m.0 - eps_coord && ix < best_ix - eps_coord {
                    best_ix = ix;
                    if (a.1 - m.1).abs() <= eps_coord {
                        exact_vertex_hit = Some(i);
                        best_edge_start = None;
                    } else {
                        best_edge_start = Some(i);
                        exact_vertex_hit = None;
                    }
                }
            } else if (a.1 - m.1).abs() <= eps_coord && a.0 >= m.0 - eps_coord {
                let prev = poly_xy[(i + pn - 1) % pn];
                if in_vertex_cone_2d(prev, a, b, m, eps_area) && a.0 < best_ix - eps_coord {
                    best_ix = a.0;
                    exact_vertex_hit = Some(i);
                    best_edge_start = None;
                }
            }
        }

        let vis_pos = if let Some(vi) = exact_vertex_hit {
            resolve_cone_occurrence(vi)
        } else if let Some(ei) = best_edge_start {
            let i0 = ei;
            let i1 = (ei + 1) % pn;
            let p_idx = if poly_xy[i0].0 >= poly_xy[i1].0 {
                i0
            } else {
                i1
            };
            let p_xy = poly_xy[p_idx];
            let i_xy = (best_ix, m.1);

            let mut best_reflex: Option<(usize, f64, f64)> = None;
            for j in 0..pn {
                if poly[j] == poly[p_idx] {
                    continue;
                }
                let r_xy = poly_xy[j];
                if (r_xy.0 - p_xy.0).hypot(r_xy.1 - p_xy.1) <= eps_coord {
                    continue;
                }
                let prev_xy = poly_xy[(j + pn - 1) % pn];
                let next_xy = poly_xy[(j + 1) % pn];
                let turn = cross_2d_f64(prev_xy, r_xy, next_xy);
                if turn > eps_area {
                    continue;
                }
                if point_in_tri_2d_f64(r_xy, m, i_xy, p_xy, eps_area)
                    && in_vertex_cone_2d(prev_xy, r_xy, next_xy, m, eps_area)
                {
                    let dx = r_xy.0 - m.0;
                    let dy = (r_xy.1 - m.1).abs();
                    let ang = dy.atan2(dx.max(0.0));
                    let d2 = dx * dx + dy * dy;
                    if best_reflex.is_none_or(|(_, ba, bd)| {
                        ang < ba - 1e-12 || ((ang - ba).abs() <= 1e-12 && d2 < bd)
                    }) {
                        best_reflex = Some((j, ang, d2));
                    }
                }
            }
            resolve_cone_occurrence(best_reflex.map_or(p_idx, |(j, _, _)| j))
        } else {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "hole profile curve must lie strictly inside the outer profile curve"
                    .to_string(),
            });
        };

        let v_id = poly[vis_pos];
        let k = hw.ring.len();
        let mut spliced = Vec::with_capacity(pn + k + 2);
        spliced.extend_from_slice(&poly[..=vis_pos]);
        for s in 0..k {
            spliced.push(hw.ring[(hw.m_pos + s) % k]);
        }
        spliced.push(hw.ring[hw.m_pos]);
        spliced.push(v_id);
        spliced.extend_from_slice(&poly[(vis_pos + 1)..]);
        poly = spliced;
    }

    let m_total = poly.len();
    let pts_2d: Vec<(f64, f64)> = poly.iter().map(|&id| project(id)).collect();
    let mut rem: Vec<usize> = (0..m_total).collect();
    let mut tris = Vec::with_capacity(m_total.saturating_sub(2));
    let mut guard = 0usize;
    let max_guard = m_total.saturating_mul(m_total).saturating_add(16);

    while rem.len() > 3 && guard < max_guard {
        guard += 1;
        let m = rem.len();
        let mut best_ear: Option<(usize, f64)> = None;
        let mut collinear_ear: Option<usize> = None;

        for i in 0..m {
            let i_prev = rem[(i + m - 1) % m];
            let i_curr = rem[i];
            let i_next = rem[(i + 1) % m];
            let id_a = poly[i_prev];
            let id_b = poly[i_curr];
            let id_c = poly[i_next];
            if id_a == id_b || id_b == id_c || id_c == id_a {
                collinear_ear = Some(i);
                continue;
            }
            let a = pts_2d[i_prev];
            let b = pts_2d[i_curr];
            let c = pts_2d[i_next];
            let cross = cross_2d_f64(a, b, c);
            if cross.abs() <= eps_area {
                if collinear_ear.is_none() {
                    collinear_ear = Some(i);
                }
                continue;
            }
            if cross < 0.0 {
                continue;
            }
            let has_inside = rem.iter().any(|&other| {
                if other == i_prev || other == i_curr || other == i_next {
                    return false;
                }
                let id_o = poly[other];
                if id_o == id_a || id_o == id_b || id_o == id_c {
                    return false;
                }
                let p = pts_2d[other];
                let near = (p.0 - a.0).hypot(p.1 - a.1) <= eps_coord
                    || (p.0 - b.0).hypot(p.1 - b.1) <= eps_coord
                    || (p.0 - c.0).hypot(p.1 - c.1) <= eps_coord;
                !near && point_in_tri_2d_f64(p, a, b, c, eps_area)
            });
            if !has_inside {
                let ab2 = (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
                let bc2 = (c.0 - b.0).powi(2) + (c.1 - b.1).powi(2);
                let ca2 = (a.0 - c.0).powi(2) + (a.1 - c.1).powi(2);
                let quality = cross / (ab2 + bc2 + ca2).max(eps_area);
                if best_ear.is_none_or(|(_, best_q)| quality > best_q) {
                    best_ear = Some((i, quality));
                }
            }
        }

        if let Some((pick, _)) = best_ear {
            let i_prev = rem[(pick + m - 1) % m];
            let i_curr = rem[pick];
            let i_next = rem[(pick + 1) % m];
            tris.push([poly[i_prev], poly[i_curr], poly[i_next]]);
            rem.remove(pick);
        } else if let Some(pick) = collinear_ear {
            rem.remove(pick);
        } else {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "failed to ear-clip perforated profile cleanly (check for self-intersecting outer or hole loops)".to_string(),
            });
        }
    }
    if rem.len() == 3 {
        let (id_a, id_b, id_c) = (poly[rem[0]], poly[rem[1]], poly[rem[2]]);
        if id_a != id_b && id_b != id_c && id_c != id_a {
            let cross = cross_2d_f64(pts_2d[rem[0]], pts_2d[rem[1]], pts_2d[rem[2]]);
            if cross > eps_area {
                tris.push([id_a, id_b, id_c]);
            }
        }
    }
    Ok(tris)
}

/// Extracts ordered closed loops from directed boundary half-edges `(u -> v)`.
fn extract_directed_loops(directed_edges: &[(u32, u32)]) -> Result<Vec<Vec<u32>>, OpError> {
    let mut next_map: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(u, v) in directed_edges {
        next_map.entry(u).or_default().push(v);
    }
    for list in next_map.values_mut() {
        list.reverse();
    }

    let mut visited_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut loops = Vec::new();

    for &(start_u, start_v) in directed_edges {
        if visited_edges.contains(&(start_u, start_v)) {
            continue;
        }
        let mut chain = vec![start_u];
        visited_edges.insert((start_u, start_v));
        let mut cur = start_v;
        let mut closed = false;

        while cur != start_u {
            chain.push(cur);
            let Some(candidates) = next_map.get(&cur) else {
                break;
            };
            let Some(&nxt) = candidates
                .iter()
                .find(|&&cand| !visited_edges.contains(&(cur, cand)))
            else {
                break;
            };
            visited_edges.insert((cur, nxt));
            cur = nxt;
            if cur == start_u {
                closed = true;
                break;
            }
        }

        if closed && chain.len() >= 3 {
            loops.push(chain);
        } else {
            return Err(OpError::InvalidParam {
                op: "loft",
                param: "bridge_group",
                reason: "selected bridge boundary does not form clean closed manifold loop(s)"
                    .to_string(),
            });
        }
    }

    Ok(loops)
}

/// Welded face-patch / open-hole bridge workflow (`loft` with `bridge_group` or open polygon boundary loops).
fn eval_polygon_bridge(
    inputs: &[&Geometry],
    params: &LoftParams,
    subdivs: usize,
    crease_deg: f32,
) -> Result<Geometry, OpError> {
    // Merge multiple mesh inputs first if 2+ polygon meshes were supplied
    let merged_holder: Geometry;
    let host = if inputs.len() == 1 {
        inputs[0]
    } else {
        merged_holder = crate::modeling::eval_merge(inputs)?;
        &merged_holder
    };

    let selected_prims: Vec<bool> = if let Some(gname) = &params.bridge_group {
        let grp = host
            .get_group(gname)
            .ok_or_else(|| OpError::group_not_found(host, gname))?;
        match grp.domain {
            AttributeDomain::Primitive => (0..host.prim_count())
                .map(|p| grp.mask[p] && host.topology.prim_kind(p) == PrimKind::Polygon)
                .collect(),
            _ => {
                let pt_mask = host
                    .resolve_point_mask(gname)
                    .ok_or_else(|| OpError::group_not_found(host, gname))?;
                (0..host.prim_count())
                    .map(|p| {
                        host.topology.prim_kind(p) == PrimKind::Polygon
                            && host
                                .topology
                                .prim_points(p)
                                .iter()
                                .all(|&pt| pt_mask[pt as usize])
                    })
                    .collect()
            }
        }
    } else {
        vec![false; host.prim_count()]
    };

    // Extract directed boundary loops oriented so the bridge tunnel's start edge `(a0 -> a1)` pairs
    // oppositely with the surviving host mesh's open boundary edge `(a1 -> a0)`!
    let loops: Vec<Vec<u32>> = if selected_prims.iter().any(|&b| b) {
        let mut sel_half_edges: HashSet<(u32, u32)> = HashSet::new();
        let mut ordered_sel: Vec<(u32, u32)> = Vec::new();
        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if !sel {
                continue;
            }
            let pts = host.topology.prim_points(p_idx);
            for i in 0..pts.len() {
                let u = pts[i];
                let v = pts[(i + 1) % pts.len()];
                if u != v {
                    sel_half_edges.insert((u, v));
                    ordered_sel.push((u, v));
                }
            }
        }
        let border: Vec<(u32, u32)> = ordered_sel
            .into_iter()
            .filter(|&(u, v)| !sel_half_edges.contains(&(v, u)))
            .collect();
        extract_directed_loops(&border)?
    } else {
        // Open holes on host mesh: surviving mesh has directed half-edge (u -> v) without twin (v -> u),
        // so the missing hole patch loop has opposite directed half-edges (v -> u)!
        let mut all_half_edges: HashSet<(u32, u32)> = HashSet::new();
        let mut ordered_all: Vec<(u32, u32)> = Vec::new();
        for p_idx in 0..host.prim_count() {
            if host.topology.prim_kind(p_idx) != PrimKind::Polygon {
                continue;
            }
            let pts = host.topology.prim_points(p_idx);
            for i in 0..pts.len() {
                let u = pts[i];
                let v = pts[(i + 1) % pts.len()];
                if u != v {
                    all_half_edges.insert((u, v));
                    ordered_all.push((u, v));
                }
            }
        }
        let hole_edges: Vec<(u32, u32)> = ordered_all
            .into_iter()
            .filter(|&(u, v)| !all_half_edges.contains(&(v, u)))
            .map(|(u, v)| (v, u))
            .collect();
        extract_directed_loops(&hole_edges)?
    };

    if loops.len() != 2 {
        return Err(OpError::InvalidParam {
            op: "loft",
            param: "bridge_group",
            reason: format!(
                "polygon bridge requires exactly 2 closed boundary loops, found {}",
                loops.len()
            ),
        });
    }
    if loops[0].len() != loops[1].len() {
        return Err(OpError::InvalidParam {
            op: "loft",
            param: "bridge_group",
            reason: format!(
                "polygon bridge requires matching loop vertex counts so topology welds cleanly without T-junctions ({} vs {})",
                loops[0].len(),
                loops[1].len()
            ),
        });
    }

    let loop_a = &loops[0];
    let m = loop_a.len();
    // Reverse loop_b so it is geometrically co-oriented with loop_a (`b_rev[i]` aligns spatially above `loop_a[i]`),
    // then cyclically shift `b_rev` to minimize total chord distance!
    let mut b_rev = loops[1].clone();
    b_rev.reverse();
    let positions = host.positions();
    let mut best_shift = 0usize;
    let mut best_cost = f32::INFINITY;
    for shift in 0..m {
        let cost: f32 = (0..m)
            .map(|i| {
                positions[loop_a[i] as usize]
                    .distance_squared(positions[b_rev[(i + shift) % m] as usize])
            })
            .sum();
        if cost < best_cost {
            best_cost = cost;
            best_shift = shift;
        }
    }
    let loop_b_aligned: Vec<u32> = (0..m).map(|i| b_rev[(i + best_shift) % m]).collect();

    let est_pts = host
        .point_count()
        .saturating_add(m.saturating_mul(subdivs.saturating_sub(1)));
    let est_prims = host.prim_count().saturating_add(m.saturating_mul(subdivs));
    crate::limits::EvalLimits::check_output_budget("loft", "subdivisions", est_pts, est_prims)?;

    let n_a = -polygon_newell_twice_area_vec(positions, loop_a).normalize_or_zero();
    let n_b = -polygon_newell_twice_area_vec(positions, &loops[1]).normalize_or_zero();
    let avg_chord = loop_centroid(
        &loop_a
            .iter()
            .map(|&idx| positions[idx as usize])
            .collect::<Vec<_>>(),
    )
    .distance(loop_centroid(
        &loop_b_aligned
            .iter()
            .map(|&idx| positions[idx as usize])
            .collect::<Vec<_>>(),
    ));
    let handle_len = avg_chord * 0.36;

    let mut new_positions = positions.to_vec();
    let mut pt_gather: Vec<usize> = (0..host.point_count()).collect();
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(subdivs + 1);
    rings.push(loop_a.clone());

    for step in 1..subdivs {
        let t = step as f32 / subdivs as f32;
        let mut ring = Vec::with_capacity(m);
        for i in 0..m {
            let pa = positions[loop_a[i] as usize];
            let pb = positions[loop_b_aligned[i] as usize];
            let p_mid = match params.interpolation {
                LoftInterpolation::Linear => pa.lerp(pb, t),
                LoftInterpolation::CatmullRom => {
                    // Cubic Hermite arch using outward patch normals (-n_a -> +n_b)
                    let t2 = t * t;
                    let t3 = t2 * t;
                    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                    let h10 = t3 - 2.0 * t2 + t;
                    let h01 = -2.0 * t3 + 3.0 * t2;
                    let h11 = t3 - t2;
                    let tan_a = -n_a * handle_len;
                    let tan_b = n_b * handle_len;
                    pa * h00 + tan_a * h10 + pb * h01 + tan_b * h11
                }
            };
            let id = new_positions.len() as u32;
            new_positions.push(p_mid);
            pt_gather.push(if t < 0.5 {
                loop_a[i] as usize
            } else {
                loop_b_aligned[i] as usize
            });
            ring.push(id);
        }
        rings.push(ring);
    }
    rings.push(loop_b_aligned);

    let mut new_v2p = Vec::new();
    let mut new_offsets = vec![0u32];
    let mut new_kinds = Vec::new();
    let mut prim_gather = Vec::new();
    let mut is_skin = Vec::new();
    let mut fallback_prim_idx = 0usize;

    for (p_idx, &sel) in selected_prims.iter().enumerate() {
        if sel {
            fallback_prim_idx = p_idx;
            continue;
        }
        let pts = host.topology.prim_points(p_idx);
        new_v2p.extend_from_slice(pts);
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(host.topology.prim_kind(p_idx));
        prim_gather.push(p_idx);
        is_skin.push(false);
    }

    for step in 0..subdivs {
        let r0 = &rings[step];
        let r1 = &rings[step + 1];
        for i in 0..m {
            let i_next = (i + 1) % m;
            new_v2p.extend_from_slice(&[r0[i], r0[i_next], r1[i_next], r1[i]]);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            prim_gather.push(fallback_prim_idx.min(host.prim_count().saturating_sub(1)));
            is_skin.push(true);
        }
    }

    let mut point_attribs = BTreeMap::new();
    for (k, col) in &host.point_attribs {
        if k != "P" {
            point_attribs.insert(k.clone(), col.gather(&pt_gather));
        }
    }
    point_attribs.insert("P".to_string(), AttributeColumn::from_vec3(new_positions));

    let mut prim_attribs: BTreeMap<String, AttributeColumn> = if host.prim_count() > 0 {
        host.prim_attribs
            .iter()
            .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
            .collect()
    } else {
        BTreeMap::new()
    };
    if let Some(mat_name) = &params.material {
        let total_prims = new_kinds.len();
        let mut mats = prim_attribs
            .get("material")
            .and_then(AttributeColumn::as_strings)
            .map_or_else(
                || vec!["default".to_string(); total_prims],
                <[String]>::to_vec,
            );
        for (pi, &skin) in is_skin.iter().enumerate() {
            if skin {
                mats[pi] = mat_name.clone();
            }
        }
        prim_attribs.insert("material".to_string(), AttributeColumn::from_strings(mats));
    }

    let mut groups = BTreeMap::new();
    for (gname, grp) in &host.groups {
        match grp.domain {
            AttributeDomain::Point => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Point,
                        pt_gather.iter().map(|&i| grp.mask[i]).collect(),
                    ),
                );
            }
            AttributeDomain::Primitive if host.prim_count() > 0 => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Primitive,
                        prim_gather
                            .iter()
                            .enumerate()
                            .map(|(out_p, &src_p)| !is_skin[out_p] && grp.mask[src_p])
                            .collect(),
                    ),
                );
            }
            AttributeDomain::Detail => {
                groups.insert(gname.clone(), grp.clone());
            }
            _ => {}
        }
    }
    let total_prims = new_kinds.len();
    groups.insert(
        "loft_skin".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, is_skin),
    );
    groups.insert(
        "loft_caps".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, vec![false; total_prims]),
    );

    let raw = Geometry {
        point_count: pt_gather.len(),
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs,
        vertex_attribs: BTreeMap::new(),
        prim_attribs,
        detail_attribs: host.detail_attribs.clone(),
        groups,
        prototypes: host.prototypes.clone(),
    };
    eval_normals(
        &raw,
        &NormalsParams {
            mode: NormalsMode::FaceWeighted,
            crease_angle_deg: crease_deg,
            weight_power: 2.0,
            ..Default::default()
        },
    )
}

/// Evaluates `op = "loft"` (`aliases: skin, bridge`).
pub fn eval_loft(inputs: &[&Geometry], params: &LoftParams) -> Result<Geometry, OpError> {
    if inputs.is_empty() {
        return Err(OpError::InputCountMismatch {
            op: "loft",
            expected: "1+ (2+ profile curves, 1 multi-polyline geometry, or polygon mesh with bridge_group/open holes)",
            actual: 0,
        });
    }
    let subdivs = crate::limits::EvalLimits::require_range_u32(
        "loft",
        "subdivisions",
        params.subdivisions,
        1,
        128,
    )? as usize;
    let crease_deg = crate::limits::EvalLimits::require_range_f32(
        "loft",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    if let Some(ps) = params.profile_samples {
        crate::limits::EvalLimits::require_range_u32("loft", "profile_samples", ps, 2, 512)?;
    }

    // Collect all polyline profiles across inputs
    let mut raw_profiles: Vec<ProfileCurve> = Vec::new();
    let mut any_polygons = false;
    for &geo in inputs {
        let pos = geo.positions();
        for p_idx in 0..geo.prim_count() {
            match geo.topology.prim_kind(p_idx) {
                PrimKind::Polyline { closed } => {
                    let pts_idx = geo.topology.prim_points(p_idx);
                    if pts_idx.len() >= 2 {
                        let mut pts: Vec<Vec3> = pts_idx.iter().map(|&i| pos[i as usize]).collect();
                        let mut is_closed = closed;
                        if pts.len() >= 4
                            && pts.first().unwrap().distance(*pts.last().unwrap()) < 1e-5
                        {
                            pts.pop();
                            is_closed = true;
                        }
                        if pts.len() >= 2 {
                            raw_profiles.push(ProfileCurve {
                                pts,
                                closed: is_closed,
                            });
                        }
                    }
                }
                PrimKind::Polygon => {
                    any_polygons = true;
                }
                PrimKind::Instance { .. } => {}
            }
        }
    }

    // Route to welded polygon bridge when `bridge_group` is set or inputs contain polygons without polylines
    if params.bridge_group.is_some() || (raw_profiles.is_empty() && any_polygons) {
        return eval_polygon_bridge(inputs, params, subdivs, crease_deg);
    }

    if raw_profiles.len() < 2 {
        return Err(OpError::InvalidParam {
            op: "loft",
            param: "inputs",
            reason: format!(
                "loft requires at least 2 profile curves (found {})",
                raw_profiles.len()
            ),
        });
    }

    let profile_closed = raw_profiles.iter().all(|p| p.closed);
    let all_same_len = raw_profiles
        .iter()
        .all(|p| p.pts.len() == raw_profiles[0].pts.len());
    let max_pts = raw_profiles.iter().map(|p| p.pts.len()).max().unwrap_or(4);
    let target_m = match params.profile_samples {
        Some(ps) => ps as usize,
        None if all_same_len => raw_profiles[0].pts.len(),
        None => {
            if profile_closed {
                max_pts.max(12)
            } else {
                max_pts
            }
        }
    };
    if profile_closed && target_m < 3 {
        return Err(OpError::InvalidParam {
            op: "loft",
            param: "profile_samples",
            reason: "closed profile loft requires at least 3 vertices per profile".to_string(),
        });
    }

    let mut profiles: Vec<Vec<Vec3>> = raw_profiles
        .iter()
        .map(|p| resample_profile_curve(&p.pts, p.closed, target_m))
        .collect();

    if params.align_profiles {
        for k in 1..profiles.len() {
            let aligned =
                best_cyclic_shift_and_orient(&profiles[k - 1], &profiles[k], profile_closed, true);
            profiles[k] = aligned;
        }
    }

    let num_ctrl = profiles.len();
    let num_spans = if params.closed {
        num_ctrl
    } else {
        num_ctrl - 1
    };
    let num_rings = if params.closed {
        num_spans * subdivs
    } else {
        num_spans * subdivs + 1
    };

    let segs_u = if profile_closed {
        target_m
    } else {
        target_m - 1
    };
    let skin_quads = num_spans.saturating_mul(subdivs).saturating_mul(segs_u);
    let cap_tris = if !params.closed && params.caps && profile_closed {
        (target_m.saturating_sub(2)) * 2
    } else {
        0
    };
    crate::limits::EvalLimits::check_output_budget(
        "loft",
        "subdivisions",
        num_rings.saturating_mul(target_m),
        skin_quads.saturating_add(cap_tris),
    )?;

    // Generate interpolated cross-section rings
    let mut out_positions: Vec<Vec3> = Vec::with_capacity(num_rings * target_m);
    let mut ring_indices: Vec<Vec<u32>> = Vec::with_capacity(num_rings);

    for span in 0..num_spans {
        let steps_this_span = if !params.closed && span == num_spans - 1 {
            subdivs + 1
        } else {
            subdivs
        };
        let i1 = span % num_ctrl;
        let i2 = (span + 1) % num_ctrl;
        let p1_loop = &profiles[i1];
        let p2_loop = &profiles[i2];

        for step in 0..steps_this_span {
            let t = step as f32 / subdivs as f32;
            let mut ring = Vec::with_capacity(target_m);
            for v in 0..target_m {
                let pos = if step == 0 {
                    p1_loop[v]
                } else if step == subdivs {
                    p2_loop[v]
                } else {
                    match params.interpolation {
                        LoftInterpolation::Linear => p1_loop[v].lerp(p2_loop[v], t),
                        LoftInterpolation::CatmullRom => {
                            let p0 = if params.closed {
                                profiles[(span + num_ctrl - 1) % num_ctrl][v]
                            } else if span == 0 {
                                2.0 * p1_loop[v] - p2_loop[v]
                            } else {
                                profiles[span - 1][v]
                            };
                            let p3 = if params.closed {
                                profiles[(span + 2) % num_ctrl][v]
                            } else if span + 2 >= num_ctrl {
                                2.0 * p2_loop[v] - p1_loop[v]
                            } else {
                                profiles[span + 2][v]
                            };
                            catmull_rom_vec3(p0, p1_loop[v], p2_loop[v], p3, t)
                        }
                    }
                };
                let id = out_positions.len() as u32;
                out_positions.push(pos);
                ring.push(id);
            }
            ring_indices.push(ring);
        }
    }

    // Verify outward winding on closed-profile tubes against radial outward vector from spine centroids!
    let total_ring_spans = num_spans * subdivs;
    let mut flip_skin_winding = false;
    if profile_closed && ring_indices.len() >= 2 {
        let mut radial_dot_sum = 0.0f32;
        for r_step in 0..total_ring_spans.min(4) {
            let r0 = &ring_indices[r_step];
            let r1 = &ring_indices[(r_step + 1) % ring_indices.len()];
            let c0: Vec3 = r0
                .iter()
                .map(|&idx| out_positions[idx as usize])
                .sum::<Vec3>()
                / target_m as f32;
            let c1: Vec3 = r1
                .iter()
                .map(|&idx| out_positions[idx as usize])
                .sum::<Vec3>()
                / target_m as f32;
            let spine_mid = 0.5 * (c0 + c1);
            for i in 0..target_m {
                let i_next = (i + 1) % target_m;
                let a = out_positions[r0[i] as usize];
                let b = out_positions[r0[i_next] as usize];
                let c = out_positions[r1[i_next] as usize];
                let d = out_positions[r1[i] as usize];
                let q_mid = 0.25 * (a + b + c + d);
                let q_n = (b - a).cross(d - a);
                radial_dot_sum += q_n.dot(q_mid - spine_mid);
            }
        }
        if radial_dot_sum < 0.0 {
            flip_skin_winding = true;
        }
    }

    let mut new_v2p: Vec<u32> = Vec::with_capacity(skin_quads * 4 + cap_tris * 3);
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::with_capacity(skin_quads + cap_tris);
    let mut is_skin: Vec<bool> = Vec::with_capacity(skin_quads + cap_tris);
    let mut is_cap: Vec<bool> = Vec::with_capacity(skin_quads + cap_tris);

    for r_step in 0..total_ring_spans {
        let r0 = &ring_indices[r_step];
        let r1 = &ring_indices[(r_step + 1) % ring_indices.len()];
        for i in 0..segs_u {
            let i_next = if profile_closed {
                (i + 1) % target_m
            } else {
                i + 1
            };
            let quad = if flip_skin_winding {
                [r0[i], r1[i], r1[i_next], r0[i_next]]
            } else {
                [r0[i], r0[i_next], r1[i_next], r1[i]]
            };
            new_v2p.extend_from_slice(&quad);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            is_skin.push(true);
            is_cap.push(false);
        }
    }

    // End caps on closed-profile open-ended lofts: match skin boundary half-edges in opposite direction!
    if !params.closed && params.caps && profile_closed && ring_indices.len() >= 2 {
        // Start ring `r_first`:
        // If `!flip_skin_winding`, skin quads use bottom edge `r_first[i] -> r_first[i+1]`,
        // so start cap MUST traverse `r_first` in REVERSED order (`r_first[i+1] -> r_first[i]`)!
        // If `flip_skin_winding`, skin quads use `r_first[i+1] -> r_first[i]`, so start cap uses FORWARD order!
        let mut start_loop = ring_indices[0].clone();
        if !flip_skin_winding {
            start_loop.reverse();
        }
        for tri in triangulate_planar_loop_3d(&out_positions, &start_loop) {
            new_v2p.extend_from_slice(&tri);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            is_skin.push(false);
            is_cap.push(true);
        }

        // End ring `r_last`:
        // If `!flip_skin_winding`, skin quads use top edge `r_last[i+1] -> r_last[i]`,
        // so end cap MUST traverse `r_last` in FORWARD order (`r_last[i] -> r_last[i+1]`)!
        let last_idx = ring_indices.len() - 1;
        let mut end_loop = ring_indices[last_idx].clone();
        if flip_skin_winding {
            end_loop.reverse();
        }
        for tri in triangulate_planar_loop_3d(&out_positions, &end_loop) {
            new_v2p.extend_from_slice(&tri);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            is_skin.push(false);
            is_cap.push(true);
        }
    }

    let mut raw = Geometry::from_raw(
        out_positions,
        Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
    )?;
    if let Some(mat) = &params.material {
        raw.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![mat.clone(); raw.prim_count()]),
        )?;
    }
    raw.insert_group("loft_skin", AttributeDomain::Primitive, is_skin)?;
    raw.insert_group("loft_caps", AttributeDomain::Primitive, is_cap)?;

    eval_normals(
        &raw,
        &NormalsParams {
            mode: NormalsMode::FaceWeighted,
            crease_angle_deg: crease_deg,
            weight_power: 2.0,
            ..Default::default()
        },
    )
}

// ============================================================================
// 2. THICKEN / SOLIDIFY / SHELL (Open Surface Manifold Shell Builder)
// ============================================================================

fn default_thickness() -> f32 {
    0.04
}

fn default_neg_one() -> f32 {
    -1.0
}

fn default_one_u32() -> u32 {
    1
}

/// Parameters for `thicken` (`aliases: solidify, shell`): extrudes open polygon sheets
/// into watertight 2-manifold thin-walled solids with miter-compensated even wall thickness
/// and semantic `shell_outer`, `shell_inner`, and `shell_rim` groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThickenParams {
    /// Wall thickness in meters (`>= 0.0`, default `0.04`).
    #[serde(default = "default_thickness")]
    pub thickness: f32,
    /// Optional `Point` or `Primitive` scalar (`F32`/`I32`) attribute multiplying `thickness` per vertex.
    #[serde(default)]
    pub thickness_attrib: Option<String>,
    /// Offset balance in `[-1.0, 1.0]` (`-1.0` default = offset inward keeping outer surface on input; `0.0` = centered; `+1.0` = offset outward).
    #[serde(default = "default_neg_one")]
    pub offset_ratio: f32,
    /// Compensate corner miter angles (`1 / cos(theta/2)` clamped safely) so angled folds maintain uniform perpendicular wall thickness (`true` default).
    #[serde(default = "default_true")]
    pub even_thickness: bool,
    /// Subdivisions across the boundary rim connecting outer and inner walls (`1..=16`, default `1`).
    #[serde(default = "default_one_u32")]
    pub rim_divisions: u32,
    /// Stitch open boundary loops with watertight rim quads (`true` default).
    #[serde(default = "default_true")]
    pub cap_rim: bool,
    /// Auto-smooth Face-Weighted Normal (`Vertex` `@N`) crease threshold in degrees (`default = 42.0`).
    #[serde(default = "default_crease_angle")]
    pub crease_angle_deg: f32,
    /// Optional `@material` override applied to newly generated `shell_inner` faces.
    #[serde(default)]
    pub inner_material: Option<String>,
    /// Optional `@material` override applied to newly generated `shell_rim` faces.
    #[serde(default)]
    pub rim_material: Option<String>,
}

impl Default for ThickenParams {
    fn default() -> Self {
        Self {
            thickness: default_thickness(),
            thickness_attrib: None,
            offset_ratio: default_neg_one(),
            even_thickness: true,
            rim_divisions: 1,
            cap_rim: true,
            crease_angle_deg: default_crease_angle(),
            inner_material: None,
            rim_material: None,
        }
    }
}

fn resolve_thickness_scale(
    input: &Geometry,
    attr_name: Option<&str>,
) -> Result<Option<Vec<f32>>, OpError> {
    let Some(name) = attr_name else {
        return Ok(None);
    };
    if let Some(col) = input.get_attrib(AttributeDomain::Point, name) {
        if let Some(vals) = col.as_f32() {
            for &v in vals {
                crate::limits::EvalLimits::require_finite_f32("thicken", "thickness_attrib", v)?;
            }
            return Ok(Some(vals.iter().map(|&v| v.max(0.0)).collect()));
        } else if let Some(vals) = col.as_i32() {
            return Ok(Some(vals.iter().map(|&v| (v as f32).max(0.0)).collect()));
        } else {
            return Err(OpError::InvalidParam {
                op: "thicken",
                param: "thickness_attrib",
                reason: format!("attribute '{name}' must be F32 or I32"),
            });
        }
    }
    if let Some(col) = input.get_attrib(AttributeDomain::Primitive, name) {
        let pvals: Vec<f32> = if let Some(vals) = col.as_f32() {
            for &v in vals {
                crate::limits::EvalLimits::require_finite_f32("thicken", "thickness_attrib", v)?;
            }
            vals.iter().map(|&v| v.max(0.0)).collect()
        } else if let Some(vals) = col.as_i32() {
            vals.iter().map(|&v| (v as f32).max(0.0)).collect()
        } else {
            return Err(OpError::InvalidParam {
                op: "thicken",
                param: "thickness_attrib",
                reason: format!("attribute '{name}' must be F32 or I32"),
            });
        };
        let mut sum = vec![0.0f32; input.point_count()];
        let mut cnt = vec![0u32; input.point_count()];
        for (p_idx, &pval) in pvals.iter().enumerate().take(input.prim_count()) {
            if input.topology.prim_kind(p_idx) == PrimKind::Polygon {
                for &pt in input.topology.prim_points(p_idx) {
                    sum[pt as usize] += pval;
                    cnt[pt as usize] += 1;
                }
            }
        }
        return Ok(Some(
            (0..input.point_count())
                .map(|i| {
                    if cnt[i] > 0 {
                        sum[i] / cnt[i] as f32
                    } else {
                        1.0
                    }
                })
                .collect(),
        ));
    }
    Err(OpError::attrib_not_found(
        input,
        "thicken",
        "thickness_attrib",
        None,
        name,
    ))
}

/// Evaluates `op = "thicken"` (`aliases: solidify, shell`).
pub fn eval_thicken(input: &Geometry, params: &ThickenParams) -> Result<Geometry, OpError> {
    let thickness = crate::limits::EvalLimits::require_range_f32(
        "thicken",
        "thickness",
        params.thickness,
        0.0,
        10_000.0,
    )?;
    let offset_ratio = crate::limits::EvalLimits::require_range_f32(
        "thicken",
        "offset_ratio",
        params.offset_ratio,
        -1.0,
        1.0,
    )?;
    let rim_divs = crate::limits::EvalLimits::require_range_u32(
        "thicken",
        "rim_divisions",
        params.rim_divisions,
        1,
        16,
    )? as usize;
    let crease_deg = crate::limits::EvalLimits::require_range_f32(
        "thicken",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;

    let thickness_scale = resolve_thickness_scale(input, params.thickness_attrib.as_deref())?;

    let mut poly_prims: Vec<usize> = Vec::new();
    for p_idx in 0..input.prim_count() {
        if input.topology.prim_kind(p_idx) == PrimKind::Polygon
            && input.topology.prim_points(p_idx).len() >= 3
        {
            poly_prims.push(p_idx);
        }
    }
    if poly_prims.is_empty() || thickness <= 1e-7 {
        let mut out = input.clone();
        let n_prims = out.prim_count();
        out.insert_group(
            "shell_outer",
            AttributeDomain::Primitive,
            vec![true; n_prims],
        )?;
        out.insert_group(
            "shell_inner",
            AttributeDomain::Primitive,
            vec![false; n_prims],
        )?;
        out.insert_group(
            "shell_rim",
            AttributeDomain::Primitive,
            vec![false; n_prims],
        )?;
        return Ok(out);
    }

    let positions = input.positions();
    let pt_count = input.point_count();

    // Compute distinct incident plane normals per vertex for exact bisector miter-compensated shell offset!
    let mut pt_distinct_normals: Vec<Vec<Vec3>> = vec![Vec::new(); pt_count];
    let mut half_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut ordered_half_edges: Vec<(u32, u32, usize)> = Vec::new();

    for &p_idx in &poly_prims {
        let pts = input.topology.prim_points(p_idx);
        let fn_unit = polygon_newell_twice_area_vec(positions, pts).normalize_or_zero();
        if fn_unit != Vec3::ZERO {
            for &pt in pts {
                let list = &mut pt_distinct_normals[pt as usize];
                if !list.iter().any(|&existing| existing.dot(fn_unit) > 0.999) {
                    list.push(fn_unit);
                }
            }
        }
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            if u != v {
                half_edges.insert((u, v));
                ordered_half_edges.push((u, v, p_idx));
            }
        }
    }

    let boundary_edges: Vec<(u32, u32, usize)> = if params.cap_rim {
        ordered_half_edges
            .into_iter()
            .filter(|&(u, v, _)| !half_edges.contains(&(v, u)))
            .collect()
    } else {
        Vec::new()
    };

    let mut boundary_pts_set: HashSet<u32> = HashSet::new();
    for &(u, v, _) in &boundary_edges {
        boundary_pts_set.insert(u);
        boundary_pts_set.insert(v);
    }

    let est_pts = pt_count.saturating_mul(2).saturating_add(
        boundary_pts_set
            .len()
            .saturating_mul(rim_divs.saturating_sub(1)),
    );
    let est_prims = input
        .prim_count()
        .saturating_add(poly_prims.len())
        .saturating_add(boundary_edges.len().saturating_mul(rim_divs));
    crate::limits::EvalLimits::check_output_budget("thicken", "rim_divisions", est_pts, est_prims)?;

    // `hi_frac > lo_frac`: `hi` is the `+N` outer surface (keeps original CCW winding),
    // `lo` is the `-N` inner surface (reverses winding so normals point outward into space!).
    let hi_frac = 0.5 * (offset_ratio + 1.0); // [-1..1] -> [0..1]
    let lo_frac = hi_frac - 1.0; // [-1..0]

    let mut shell_dirs: Vec<Vec3> = Vec::with_capacity(pt_count);
    for (pt_i, normals) in pt_distinct_normals.iter().enumerate() {
        if normals.is_empty() {
            shell_dirs.push(Vec3::ZERO);
            continue;
        }
        let bisector = normals.iter().copied().sum::<Vec3>().normalize_or_zero();
        let dir = if bisector == Vec3::ZERO {
            normals[0]
        } else {
            bisector
        };
        let miter = if params.even_thickness {
            let avg_proj =
                normals.iter().map(|&n| dir.dot(n).max(0.25)).sum::<f32>() / (normals.len() as f32);
            (1.0 / avg_proj.max(0.25)).clamp(1.0, 2.8)
        } else {
            1.0
        };
        let local_t = thickness * thickness_scale.as_ref().map_or(1.0, |s| s[pt_i]);
        shell_dirs.push(dir * (miter * local_t));
    }

    // Build point rings:
    // `[0..pt_count)` = outer (`hi_frac`), `[pt_count..2*pt_count)` = inner (`lo_frac`),
    // plus intermediate rim rings for boundary points when `rim_divs > 1`!
    let mut new_positions: Vec<Vec3> = Vec::with_capacity(est_pts);
    let mut pt_gather: Vec<usize> = Vec::with_capacity(est_pts);

    for i in 0..pt_count {
        new_positions.push(positions[i] + shell_dirs[i] * hi_frac);
        pt_gather.push(i);
    }
    for i in 0..pt_count {
        new_positions.push(positions[i] + shell_dirs[i] * lo_frac);
        pt_gather.push(i);
    }

    let mut rim_ring_maps: Vec<HashMap<u32, u32>> = Vec::with_capacity(rim_divs + 1);
    let mut top_map = HashMap::with_capacity(boundary_pts_set.len());
    let mut bot_map = HashMap::with_capacity(boundary_pts_set.len());
    let mut sorted_bpts: Vec<u32> = boundary_pts_set.into_iter().collect();
    sorted_bpts.sort_unstable();
    for &bpt in &sorted_bpts {
        top_map.insert(bpt, bpt);
        bot_map.insert(bpt, pt_count as u32 + bpt);
    }
    rim_ring_maps.push(top_map);
    for step in 1..rim_divs {
        let alpha = step as f32 / rim_divs as f32;
        let frac = hi_frac + (lo_frac - hi_frac) * alpha;
        let mut mid_map = HashMap::with_capacity(sorted_bpts.len());
        for &bpt in &sorted_bpts {
            let idx = new_positions.len() as u32;
            let bi = bpt as usize;
            new_positions.push(positions[bi] + shell_dirs[bi] * frac);
            pt_gather.push(bi);
            mid_map.insert(bpt, idx);
        }
        rim_ring_maps.push(mid_map);
    }
    rim_ring_maps.push(bot_map);

    let mut new_v2p: Vec<u32> = Vec::new();
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();
    let mut is_outer: Vec<bool> = Vec::new();
    let mut is_inner: Vec<bool> = Vec::new();
    let mut is_rim: Vec<bool> = Vec::new();

    // 1. Outer shell polygons (+ preserve non-polygon primitives untouched)
    for p_idx in 0..input.prim_count() {
        let kind = input.topology.prim_kind(p_idx);
        let pts = input.topology.prim_points(p_idx);
        if kind == PrimKind::Polygon && pts.len() < 3 {
            continue;
        }
        new_v2p.extend_from_slice(pts);
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(kind);
        prim_gather.push(p_idx);
        is_outer.push(kind == PrimKind::Polygon);
        is_inner.push(false);
        is_rim.push(false);
    }

    // 2. Inner shell polygons (reversed winding so normals point outward!)
    let inner_base = pt_count as u32;
    for &p_idx in &poly_prims {
        let pts = input.topology.prim_points(p_idx);
        for &pt in pts.iter().rev() {
            new_v2p.push(inner_base + pt);
        }
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(PrimKind::Polygon);
        prim_gather.push(p_idx);
        is_outer.push(false);
        is_inner.push(true);
        is_rim.push(false);
    }

    // 3. Watertight boundary rim quad strips `[hi(v), hi(u), lo(u), lo(v)]`
    // pairing oppositely with outer `(u -> v)` and inner `(v -> u)`!
    for &(u, v, owner_p) in &boundary_edges {
        for step in 0..rim_divs {
            let r_hi = &rim_ring_maps[step];
            let r_lo = &rim_ring_maps[step + 1];
            let hi_v = r_hi[&v];
            let hi_u = r_hi[&u];
            let lo_u = r_lo[&u];
            let lo_v = r_lo[&v];
            new_v2p.extend_from_slice(&[hi_v, hi_u, lo_u, lo_v]);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            prim_gather.push(owner_p);
            is_outer.push(false);
            is_inner.push(false);
            is_rim.push(true);
        }
    }

    let mut point_attribs = BTreeMap::new();
    for (k, col) in &input.point_attribs {
        if k != "P" {
            point_attribs.insert(k.clone(), col.gather(&pt_gather));
        }
    }
    point_attribs.insert("P".to_string(), AttributeColumn::from_vec3(new_positions));

    let mut prim_attribs: BTreeMap<String, AttributeColumn> = input
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
        .collect();

    if params.inner_material.is_some() || params.rim_material.is_some() {
        let total_prims = new_kinds.len();
        let mut mats = prim_attribs
            .get("material")
            .and_then(AttributeColumn::as_strings)
            .map_or_else(
                || vec!["default".to_string(); total_prims],
                <[String]>::to_vec,
            );
        if let Some(im) = &params.inner_material {
            for (pi, &inn) in is_inner.iter().enumerate() {
                if inn {
                    mats[pi] = im.clone();
                }
            }
        }
        if let Some(rm) = &params.rim_material {
            for (pi, &rim) in is_rim.iter().enumerate() {
                if rim {
                    mats[pi] = rm.clone();
                }
            }
        }
        prim_attribs.insert("material".to_string(), AttributeColumn::from_strings(mats));
    }

    let mut groups = BTreeMap::new();
    for (gname, grp) in &input.groups {
        match grp.domain {
            AttributeDomain::Point => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Point,
                        pt_gather.iter().map(|&i| grp.mask[i]).collect(),
                    ),
                );
            }
            AttributeDomain::Primitive => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Primitive,
                        prim_gather.iter().map(|&i| grp.mask[i]).collect(),
                    ),
                );
            }
            AttributeDomain::Detail => {
                groups.insert(gname.clone(), grp.clone());
            }
            AttributeDomain::Vertex => {}
        }
    }
    groups.insert(
        "shell_outer".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, is_outer),
    );
    groups.insert(
        "shell_inner".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, is_inner),
    );
    groups.insert(
        "shell_rim".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, is_rim),
    );

    let raw = Geometry {
        point_count: pt_gather.len(),
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs,
        vertex_attribs: BTreeMap::new(),
        prim_attribs,
        detail_attribs: input.detail_attribs.clone(),
        groups,
        prototypes: input.prototypes.clone(),
    };

    eval_normals(
        &raw,
        &NormalsParams {
            mode: NormalsMode::FaceWeighted,
            crease_angle_deg: crease_deg,
            weight_power: 2.0,
            ..Default::default()
        },
    )
}
