use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat3, Quat, Vec2, Vec3, Vec4};
use parry3d::math::Vector as PVec;
use parry3d::query::{PointQuery, PointQueryWithLocation, Ray, RayCast};
use parry3d::shape::TriMesh;
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, PrimKind, Topology, orient_from_normal_and_up,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::modeling::eval_merge;

#[inline]
fn to_pvec(v: Vec3) -> PVec {
    PVec::new(v.x, v.y, v.z)
}

#[inline]
fn from_pvec(v: PVec) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline]
fn pcg_u32(mut state: u32) -> u32 {
    state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn hash_f32_01(seed: u32, idx: u32, channel: u32) -> f32 {
    let h = pcg_u32(
        seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9))
            .wrapping_add(channel.wrapping_mul(0x85EB_CA6B)),
    );
    (h >> 8) as f32 / ((1u32 << 24) as f32)
}

struct ExtractedTri {
    pts: [u32; 3],
    vtx: [usize; 3],
    prim_idx: usize,
    area: f32,
}

fn build_surface_trimesh(
    geo: &Geometry,
    prim_filter: Option<&[bool]>,
) -> Result<(TriMesh, Vec<ExtractedTri>), OpError> {
    let positions = geo.positions();
    let p_verts: Vec<PVec> = positions.iter().copied().map(to_pvec).collect();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut meta: Vec<ExtractedTri> = Vec::new();

    for prim_idx in 0..geo.prim_count() {
        if prim_filter.is_some_and(|m| !m[prim_idx]) {
            continue;
        }
        if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        let range = geo.topology.prim_vertex_range(prim_idx);
        if range.len() < 3 {
            continue;
        }
        let v0 = range.start;
        let p0 = geo.topology.vertex_to_point[v0];
        for k in 1..(range.len() - 1) {
            let v1 = range.start + k;
            let v2 = range.start + k + 1;
            let p1 = geo.topology.vertex_to_point[v1];
            let p2 = geo.topology.vertex_to_point[v2];
            if p0 == p1 || p1 == p2 || p2 == p0 {
                continue;
            }
            let a = positions[p0 as usize];
            let b = positions[p1 as usize];
            let c = positions[p2 as usize];
            let area = 0.5 * (b - a).cross(c - a).length();
            if !area.is_finite()
                || area <= 1e-12
                || !a.is_finite()
                || !b.is_finite()
                || !c.is_finite()
            {
                continue;
            }
            indices.push([p0, p1, p2]);
            meta.push(ExtractedTri {
                pts: [p0, p1, p2],
                vtx: [v0, v1, v2],
                prim_idx,
                area,
            });
        }
    }

    if indices.is_empty() {
        return Err(OpError::InvalidParam {
            op: "bvh_build",
            param: "surface",
            reason: "target surface contains no non-degenerate polygon triangles".to_string(),
        });
    }

    let trimesh = TriMesh::new(p_verts, indices).map_err(|e| OpError::InvalidParam {
        op: "bvh_build",
        param: "surface",
        reason: format!("failed to build parry3d TriMesh BVH: {e}"),
    })?;
    Ok((trimesh, meta))
}

fn barycentric_coords(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> [f32; 3] {
    let v0 = glam::DVec3::new(
        f64::from(b.x) - f64::from(a.x),
        f64::from(b.y) - f64::from(a.y),
        f64::from(b.z) - f64::from(a.z),
    );
    let v1 = glam::DVec3::new(
        f64::from(c.x) - f64::from(a.x),
        f64::from(c.y) - f64::from(a.y),
        f64::from(c.z) - f64::from(a.z),
    );
    let v2 = glam::DVec3::new(
        f64::from(p.x) - f64::from(a.x),
        f64::from(p.y) - f64::from(a.y),
        f64::from(p.z) - f64::from(a.z),
    );
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if !denom.is_finite() || denom.abs() <= 1e-26 {
        return [1.0, 0.0, 0.0];
    }
    let v = ((d11 * d20 - d01 * d21) / denom).clamp(0.0, 1.0);
    let w = ((d00 * d21 - d01 * d20) / denom).clamp(0.0, 1.0);
    let u = (1.0 - v - w).max(0.0);
    let sum = u + v + w;
    if sum <= 0.0 || !sum.is_finite() {
        [1.0, 0.0, 0.0]
    } else {
        [(u / sum) as f32, (v / sum) as f32, (w / sum) as f32]
    }
}

/// Lightweight deterministic binary AABB-BVH for O(N log M) nearest-segment & nearest-point queries.
struct SimpleBvhNode {
    min: Vec3,
    max: Vec3,
    left: u32,  // when `count > 0`, start offset in `indices`
    right: u32, // unused for leaves
    count: u32, // > 0 => leaf
}

struct SimpleBvh {
    nodes: Vec<SimpleBvhNode>,
    indices: Vec<usize>,
}

impl SimpleBvh {
    fn build(items: &[(usize, Vec3, Vec3)]) -> Self {
        if items.is_empty() {
            return Self {
                nodes: Vec::new(),
                indices: Vec::new(),
            };
        }
        let mut entries: Vec<(usize, Vec3, Vec3, Vec3)> = items
            .iter()
            .map(|&(id, mn, mx)| (id, mn, mx, (mn + mx) * 0.5))
            .collect();
        let mut nodes = Vec::with_capacity(entries.len() * 2);
        let mut indices = Vec::with_capacity(entries.len());
        Self::build_rec(&mut entries, &mut nodes, &mut indices, 0);
        Self { nodes, indices }
    }

    fn build_rec(
        slice: &mut [(usize, Vec3, Vec3, Vec3)],
        nodes: &mut Vec<SimpleBvhNode>,
        indices: &mut Vec<usize>,
        depth: usize,
    ) -> u32 {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &(_, lo, hi, _) in slice.iter() {
            mn = mn.min(lo);
            mx = mx.max(hi);
        }
        let node_idx = nodes.len() as u32;
        if slice.len() <= 8 || depth >= 28 {
            let start = indices.len() as u32;
            for &(id, _, _, _) in slice.iter() {
                indices.push(id);
            }
            nodes.push(SimpleBvhNode {
                min: mn,
                max: mx,
                left: start,
                right: 0,
                count: slice.len() as u32,
            });
            return node_idx;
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
            let ca = a.3.to_array()[axis];
            let cb = b.3.to_array()[axis];
            ca.total_cmp(&cb).then_with(|| a.0.cmp(&b.0))
        });
        nodes.push(SimpleBvhNode {
            min: mn,
            max: mx,
            left: 0,
            right: 0,
            count: 0,
        });
        let (l_slice, r_slice) = slice.split_at_mut(mid);
        let l_idx = Self::build_rec(l_slice, nodes, indices, depth + 1);
        let r_idx = Self::build_rec(r_slice, nodes, indices, depth + 1);
        nodes[node_idx as usize].left = l_idx;
        nodes[node_idx as usize].right = r_idx;
        node_idx
    }

    #[inline]
    fn aabb_dist_sq(p: Vec3, mn: Vec3, mx: Vec3) -> f32 {
        let clamped = p.clamp(mn, mx);
        p.distance_squared(clamped)
    }

    fn query_nearest<F>(&self, q: Vec3, best_d2: &mut f32, mut visit: F)
    where
        F: FnMut(usize, &mut f32),
    {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        if Self::aabb_dist_sq(q, self.nodes[0].min, self.nodes[0].max) <= *best_d2 {
            stack[sp] = 0;
            sp += 1;
        }
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let node = &self.nodes[ni];
            if Self::aabb_dist_sq(q, node.min, node.max) > *best_d2 {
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
                let dl = Self::aabb_dist_sq(q, self.nodes[l].min, self.nodes[l].max);
                let dr = Self::aabb_dist_sq(q, self.nodes[r].min, self.nodes[r].max);
                // Visit closer child first to tighten `best_d2` rapidly.
                if dl <= dr {
                    if dr <= *best_d2 && sp < stack.len() {
                        stack[sp] = node.right;
                        sp += 1;
                    }
                    if dl <= *best_d2 && sp < stack.len() {
                        stack[sp] = node.left;
                        sp += 1;
                    }
                } else {
                    if dl <= *best_d2 && sp < stack.len() {
                        stack[sp] = node.left;
                        sp += 1;
                    }
                    if dr <= *best_d2 && sp < stack.len() {
                        stack[sp] = node.right;
                        sp += 1;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1. SCATTER (Area-weighted Stratified Sampling + Blue-Noise Surface Relax)
// ============================================================================

fn default_scatter_count() -> u32 {
    32
}

fn default_seed() -> u32 {
    42
}

fn default_relax_iters() -> u32 {
    5
}

#[inline]
fn validate_scale_range(op: &'static str, range: Option<[f32; 2]>) -> Result<(), OpError> {
    if let Some([min_s, max_s]) = range
        && (!min_s.is_finite() || !max_s.is_finite() || min_s < 0.0 || max_s < min_s)
    {
        return Err(OpError::InvalidParam {
            op,
            param: "scale_range",
            reason: format!("scale_range requires finite 0 <= min <= max, got [{min_s}, {max_s}]"),
        });
    }
    Ok(())
}

/// Samples deterministic per-point yaw/tilt rotation jitter around `axis` and uniform scale multiplier.
fn sample_jitter_transform(
    base_rot: Quat,
    axis: Vec3,
    seed: u32,
    idx: u32,
    yaw_jitter_deg: f32,
    tilt_jitter_deg: f32,
    scale_range: Option<[f32; 2]>,
) -> (Quat, Vec3, f32) {
    let n = {
        let len_sq = axis.length_squared();
        if len_sq > 1e-10 {
            axis / len_sq.sqrt()
        } else {
            Vec3::Y
        }
    };
    let mut jitter_q = Quat::IDENTITY;
    if tilt_jitter_deg.abs() > 1e-5 {
        let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t0 = up.cross(n).normalize_or_zero();
        let b0 = n.cross(t0).normalize_or_zero();
        let azimuth = hash_f32_01(seed, idx, 11) * std::f32::consts::TAU;
        let tilt_axis = (t0 * libm::cosf(azimuth) + b0 * libm::sinf(azimuth)).normalize_or_zero();
        let tilt_rad = (hash_f32_01(seed, idx, 12) * tilt_jitter_deg.abs()).to_radians();
        if tilt_axis.length_squared() > 1e-8 && tilt_rad > 1e-7 {
            jitter_q = Quat::from_axis_angle(tilt_axis, tilt_rad) * jitter_q;
        }
    }
    let tilted_n = (jitter_q * n).normalize_or_zero();
    if yaw_jitter_deg.abs() > 1e-5 {
        let yaw_rad = ((hash_f32_01(seed, idx, 13) * 2.0 - 1.0) * yaw_jitter_deg).to_radians();
        jitter_q = Quat::from_axis_angle(tilted_n, yaw_rad) * jitter_q;
    }
    let scale_mul = match scale_range {
        Some([min_s, max_s]) => min_s + (max_s - min_s) * hash_f32_01(seed, idx, 14),
        None => 1.0,
    };
    ((jitter_q * base_rot).normalize(), tilted_n, scale_mul)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScatterParams {
    #[serde(default = "default_scatter_count")]
    pub count: u32,
    #[serde(default)]
    pub density: Option<f32>,
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub density_attrib: Option<String>,
    #[serde(default = "default_relax_iters")]
    pub relax_iterations: u32,
    /// Optional random spin around surface normal (`[-deg, +deg]`), writing `@orient` on points.
    #[serde(default)]
    pub yaw_jitter_deg: f32,
    /// Optional random cone tilt off surface normal (`[0, deg]`), perturbing `@N` and `@orient`.
    #[serde(default)]
    pub tilt_jitter_deg: f32,
    /// Optional `[min, max]` uniform `@pscale` range generated deterministically per point.
    #[serde(default)]
    pub scale_range: Option<[f32; 2]>,
}

impl Default for ScatterParams {
    fn default() -> Self {
        Self {
            count: 32,
            density: None,
            seed: 42,
            group: None,
            density_attrib: None,
            relax_iterations: 5,
            yaw_jitter_deg: 0.0,
            tilt_jitter_deg: 0.0,
            scale_range: None,
        }
    }
}

pub fn eval_scatter(surface: &Geometry, params: &ScatterParams) -> Result<Geometry, OpError> {
    validate_scale_range("scatter", params.scale_range)?;
    crate::limits::EvalLimits::require_range_u32(
        "scatter",
        "relax_iterations",
        params.relax_iterations,
        0,
        crate::limits::EvalLimits::MAX_SCATTER_RELAX_ITERS,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "scatter",
        "yaw_jitter_deg",
        params.yaw_jitter_deg,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "scatter",
        "tilt_jitter_deg",
        params.tilt_jitter_deg,
    )?;
    if let Some(dens) = params.density {
        crate::limits::EvalLimits::require_finite_f32("scatter", "density", dens)?;
        if dens < 0.0 {
            return Err(OpError::InvalidParam {
                op: "scatter",
                param: "density",
                reason: format!("density must be >= 0, got {dens}"),
            });
        }
    } else if (params.count as usize) > crate::limits::EvalLimits::MAX_SCATTER_COUNT {
        return Err(OpError::InvalidParam {
            op: "scatter",
            param: "count",
            reason: format!(
                "count ({}) exceeds safety limit ({})",
                params.count,
                crate::limits::EvalLimits::MAX_SCATTER_COUNT
            ),
        });
    }
    let prim_filter: Option<Vec<bool>> = match &params.group {
        None => None,
        Some(gname) => {
            let grp = surface
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(surface, gname))?;
            match grp.domain {
                AttributeDomain::Primitive => Some(grp.mask.as_ref().clone()),
                _ => {
                    let pt_mask = surface
                        .resolve_point_mask(gname)
                        .ok_or_else(|| OpError::group_not_found(surface, gname))?;
                    Some(
                        (0..surface.prim_count())
                            .map(|p| {
                                surface
                                    .topology
                                    .prim_points(p)
                                    .iter()
                                    .all(|&pt| pt_mask[pt as usize])
                            })
                            .collect(),
                    )
                }
            }
        }
    };

    let (trimesh, tris) = build_surface_trimesh(surface, prim_filter.as_deref())?;

    let pt_weights = params
        .density_attrib
        .as_ref()
        .and_then(|n| surface.get_attrib(AttributeDomain::Point, n))
        .and_then(AttributeColumn::as_f32);
    let prim_weights = params
        .density_attrib
        .as_ref()
        .and_then(|n| surface.get_attrib(AttributeDomain::Primitive, n))
        .and_then(AttributeColumn::as_f32);

    if params.density_attrib.is_some() && pt_weights.is_none() && prim_weights.is_none() {
        return Err(OpError::attrib_not_found(
            surface,
            "scatter",
            "density_attrib",
            None,
            params.density_attrib.as_deref().unwrap_or(""),
        ));
    }

    let mut cdf = Vec::with_capacity(tris.len());
    let mut total_weighted_area = 0.0f32;
    let mut total_raw_area = 0.0f32;
    for t in &tris {
        let w = if let Some(pw) = pt_weights {
            ((pw[t.pts[0] as usize] + pw[t.pts[1] as usize] + pw[t.pts[2] as usize]) / 3.0).max(0.0)
        } else if let Some(prw) = prim_weights {
            prw[t.prim_idx].max(0.0)
        } else {
            1.0
        };
        total_raw_area += t.area;
        total_weighted_area += t.area * w;
        cdf.push(total_weighted_area);
    }

    if !total_weighted_area.is_finite() {
        return Err(OpError::InvalidParam {
            op: "scatter",
            param: "inputs[0]",
            reason: "surface weighted triangle area overflowed to non-finite value".to_string(),
        });
    }

    let target_count = if let Some(dens) = params.density {
        let est = ((total_weighted_area as f64) * (dens as f64)).round();
        if !est.is_finite() || est > crate::limits::EvalLimits::MAX_SCATTER_COUNT as f64 {
            return Err(OpError::InvalidParam {
                op: "scatter",
                param: "density",
                reason: format!(
                    "density ({dens}) on weighted area ({total_weighted_area:.3}) produces {est:.0} points, exceeding safety limit ({})",
                    crate::limits::EvalLimits::MAX_SCATTER_COUNT
                ),
            });
        }
        est as usize
    } else {
        params.count as usize
    };
    crate::limits::EvalLimits::check_output_budget("scatter", "count", target_count, 0)?;

    if target_count == 0 || total_weighted_area <= 1e-12 {
        return Ok(Geometry::new());
    }

    let positions = surface.positions();
    let mut sample_pts: Vec<Vec3> = Vec::with_capacity(target_count);
    let mut sample_tri_bary: Vec<(usize, [f32; 3])> = Vec::with_capacity(target_count);

    for i in 0..target_count {
        // Stratified quantile along triangle area CDF
        let q = ((i as f32 + hash_f32_01(params.seed, i as u32, 0)) / target_count as f32)
            * total_weighted_area;
        let tri_idx = cdf.partition_point(|&c| c < q).min(tris.len() - 1);
        let t = &tris[tri_idx];

        let r1 = hash_f32_01(params.seed, i as u32, 1).sqrt();
        let r2 = hash_f32_01(params.seed, i as u32, 2);
        let b0 = 1.0 - r1;
        let b1 = r1 * (1.0 - r2);
        let b2 = r1 * r2;

        let p = positions[t.pts[0] as usize] * b0
            + positions[t.pts[1] as usize] * b1
            + positions[t.pts[2] as usize] * b2;
        sample_pts.push(p);
        sample_tri_bary.push((tri_idx, [b0, b1, b2]));
    }

    // Blue-noise repulsion relaxation with exact BVH surface projection.
    // When `density_attrib` is active, scale local repulsion radius inversely with sqrt(density)
    // and prevent points from drifting out of noise-masked clusters into zero-density regions!
    let relax_iters = params.relax_iterations;
    let has_density_field = pt_weights.is_some() || prim_weights.is_some();
    let sample_density_weight = |tri_idx: usize, bary: [f32; 3]| -> f32 {
        let t = &tris[tri_idx];
        if let Some(pw) = pt_weights {
            (pw[t.pts[0] as usize] * bary[0]
                + pw[t.pts[1] as usize] * bary[1]
                + pw[t.pts[2] as usize] * bary[2])
                .max(0.0)
        } else if let Some(prw) = prim_weights {
            prw[t.prim_idx].max(0.0)
        } else {
            1.0
        }
    };
    if relax_iters > 0 && target_count > 1 {
        let base_radius = ((total_raw_area / target_count as f32).sqrt() * 1.15).max(1e-4);
        let mean_weight = if has_density_field && total_raw_area > 1e-12 {
            (total_weighted_area / total_raw_area).max(1e-6)
        } else {
            1.0
        };
        let max_radius = if has_density_field {
            base_radius * 1.85
        } else {
            base_radius
        };
        let inv_cell = 1.0 / max_radius as f64;

        for _ in 0..relax_iters {
            let local_weights: Vec<f32> = if has_density_field {
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| sample_density_weight(ti, b))
                    .collect()
            } else {
                Vec::new()
            };
            let local_radii: Vec<f32> = if has_density_field {
                local_weights
                    .iter()
                    .map(|&w| {
                        let rel = (w / mean_weight).max(0.15);
                        (base_radius / rel.sqrt()).clamp(base_radius * 0.28, max_radius)
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
            for (idx, &p) in sample_pts.iter().enumerate() {
                let cell = (
                    (p.x as f64 * inv_cell).floor() as i64,
                    (p.y as f64 * inv_cell).floor() as i64,
                    (p.z as f64 * inv_cell).floor() as i64,
                );
                grid.entry(cell).or_default().push(idx);
            }

            let mut next_pts = sample_pts.clone();
            for (i, &pi) in sample_pts.iter().enumerate() {
                let ri = if has_density_field {
                    local_radii[i]
                } else {
                    base_radius
                };
                let cx = (pi.x as f64 * inv_cell).floor() as i64;
                let cy = (pi.y as f64 * inv_cell).floor() as i64;
                let cz = (pi.z as f64 * inv_cell).floor() as i64;
                let mut push = Vec3::ZERO;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let (Some(nx), Some(ny), Some(nz)) =
                                (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                                && let Some(bucket) = grid.get(&(nx, ny, nz))
                            {
                                for &j in bucket {
                                    if i == j {
                                        continue;
                                    }
                                    let r_pair = if has_density_field {
                                        0.5 * (ri + local_radii[j])
                                    } else {
                                        base_radius
                                    };
                                    let diff = pi - sample_pts[j];
                                    let d2 = diff.length_squared();
                                    if d2 < r_pair * r_pair && d2 > 1e-12 {
                                        let d = d2.sqrt();
                                        let w = 1.0 - (d / r_pair);
                                        push += (diff / d) * (w * r_pair * 0.25);
                                    }
                                }
                            }
                        }
                    }
                }
                if push.length_squared() > 1e-12 {
                    let candidate = pi + push;
                    let proj = trimesh.project_local_point(to_pvec(candidate), false);
                    let landed = from_pvec(proj.point);
                    let tri_id = (proj.subshape as usize).min(tris.len() - 1);
                    let t = &tris[tri_id];
                    let bary = barycentric_coords(
                        landed,
                        positions[t.pts[0] as usize],
                        positions[t.pts[1] as usize],
                        positions[t.pts[2] as usize],
                    );
                    let keep_move = if has_density_field {
                        let w_old = local_weights[i];
                        let w_new = sample_density_weight(tri_id, bary);
                        w_new > 1e-4 && w_new >= w_old * 0.25
                    } else {
                        true
                    };
                    if keep_move {
                        next_pts[i] = landed;
                        sample_tri_bary[i] = (tri_id, bary);
                    }
                }
            }
            sample_pts = next_pts;
        }
    }

    // Interpolate @N, @uv, and @Cd onto scattered points
    let vtx_n = surface
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3);
    let pt_n = surface
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);

    let vtx_uv = surface
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(AttributeColumn::as_vec2);
    let pt_uv = surface
        .get_attrib(AttributeDomain::Point, "uv")
        .and_then(AttributeColumn::as_vec2);

    let vtx_cd4 = surface
        .get_attrib(AttributeDomain::Vertex, "Cd")
        .and_then(AttributeColumn::as_vec4);
    let pt_cd4 = surface
        .get_attrib(AttributeDomain::Point, "Cd")
        .and_then(AttributeColumn::as_vec4);
    let prim_cd4 = surface
        .get_attrib(AttributeDomain::Primitive, "Cd")
        .and_then(AttributeColumn::as_vec4);

    let mut out_normals = Vec::with_capacity(target_count);
    let mut out_uvs = if vtx_uv.is_some() || pt_uv.is_some() {
        Some(Vec::with_capacity(target_count))
    } else {
        None
    };
    let mut out_cds = if vtx_cd4.is_some() || pt_cd4.is_some() || prim_cd4.is_some() {
        Some(Vec::with_capacity(target_count))
    } else {
        None
    };

    for &(tri_idx, [b0, b1, b2]) in &sample_tri_bary {
        let t = &tris[tri_idx];
        let n = if let Some(vn) = vtx_n {
            (vn[t.vtx[0]] * b0 + vn[t.vtx[1]] * b1 + vn[t.vtx[2]] * b2).normalize_or_zero()
        } else if let Some(pn) = pt_n {
            (pn[t.pts[0] as usize] * b0 + pn[t.pts[1] as usize] * b1 + pn[t.pts[2] as usize] * b2)
                .normalize_or_zero()
        } else {
            let a = positions[t.pts[0] as usize];
            let b = positions[t.pts[1] as usize];
            let c = positions[t.pts[2] as usize];
            (b - a).cross(c - a).normalize_or_zero()
        };
        out_normals.push(if n == Vec3::ZERO { Vec3::Y } else { n });

        if let Some(uv_vec) = &mut out_uvs {
            let uv = if let Some(vuv) = vtx_uv {
                vuv[t.vtx[0]] * b0 + vuv[t.vtx[1]] * b1 + vuv[t.vtx[2]] * b2
            } else if let Some(puv) = pt_uv {
                puv[t.pts[0] as usize] * b0
                    + puv[t.pts[1] as usize] * b1
                    + puv[t.pts[2] as usize] * b2
            } else {
                Vec2::ZERO
            };
            uv_vec.push(uv);
        }

        if let Some(cd_vec) = &mut out_cds {
            let cd = if let Some(vcd) = vtx_cd4 {
                vcd[t.vtx[0]] * b0 + vcd[t.vtx[1]] * b1 + vcd[t.vtx[2]] * b2
            } else if let Some(pcd) = pt_cd4 {
                pcd[t.pts[0] as usize] * b0
                    + pcd[t.pts[1] as usize] * b1
                    + pcd[t.pts[2] as usize] * b2
            } else if let Some(prcd) = prim_cd4 {
                prcd[t.prim_idx]
            } else {
                Vec4::ZERO
            };
            cd_vec.push(cd);
        }
    }

    let mut out = Geometry::with_points(sample_pts);
    out.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(out_normals),
    )?;
    if let Some(uvs) = out_uvs {
        out.insert_attrib(
            AttributeDomain::Point,
            "uv",
            AttributeColumn::from_vec2(uvs),
        )?;
    }
    if let Some(cds) = out_cds {
        out.insert_attrib(
            AttributeDomain::Point,
            "Cd",
            AttributeColumn::from_vec4(cds),
        )?;
    }
    // Generically barycentric-interpolate any other custom Point attributes (e.g. @root_dist, @branch_depth, @pscale)
    for (name, col) in &surface.point_attribs {
        if matches!(name.as_str(), "P" | "N" | "uv" | "Cd") {
            continue;
        }
        let dominant_idx = |t: &ExtractedTri, b: [f32; 3]| -> usize {
            if b[0] >= b[1] && b[0] >= b[2] {
                t.pts[0] as usize
            } else if b[1] >= b[2] {
                t.pts[1] as usize
            } else {
                t.pts[2] as usize
            }
        };
        let interp = match col {
            AttributeColumn::F32(v) => AttributeColumn::from_f32(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| {
                        let t = &tris[ti];
                        v[t.pts[0] as usize] * b[0]
                            + v[t.pts[1] as usize] * b[1]
                            + v[t.pts[2] as usize] * b[2]
                    })
                    .collect(),
            ),
            AttributeColumn::I32(v) => AttributeColumn::from_i32(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| v[dominant_idx(&tris[ti], b)])
                    .collect(),
            ),
            AttributeColumn::Bool(v) => AttributeColumn::from_bool(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| v[dominant_idx(&tris[ti], b)])
                    .collect(),
            ),
            AttributeColumn::Vec2(v) => AttributeColumn::from_vec2(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| {
                        let t = &tris[ti];
                        v[t.pts[0] as usize] * b[0]
                            + v[t.pts[1] as usize] * b[1]
                            + v[t.pts[2] as usize] * b[2]
                    })
                    .collect(),
            ),
            AttributeColumn::Vec3(v) => AttributeColumn::from_vec3(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| {
                        let t = &tris[ti];
                        v[t.pts[0] as usize] * b[0]
                            + v[t.pts[1] as usize] * b[1]
                            + v[t.pts[2] as usize] * b[2]
                    })
                    .collect(),
            ),
            AttributeColumn::Vec4(v) => AttributeColumn::from_vec4(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| {
                        let t = &tris[ti];
                        v[t.pts[0] as usize] * b[0]
                            + v[t.pts[1] as usize] * b[1]
                            + v[t.pts[2] as usize] * b[2]
                    })
                    .collect(),
            ),
            AttributeColumn::Quat(v) => AttributeColumn::from_quat(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| {
                        let t = &tris[ti];
                        let q0 = v[t.pts[0] as usize];
                        let mut q1 = v[t.pts[1] as usize];
                        let mut q2 = v[t.pts[2] as usize];
                        if q0.dot(q1) < 0.0 {
                            q1 = -q1;
                        }
                        if q0.dot(q2) < 0.0 {
                            q2 = -q2;
                        }
                        polyinvoker_geo::normalize_quat_safe(q0 * b[0] + q1 * b[1] + q2 * b[2])
                    })
                    .collect(),
            ),
            AttributeColumn::String(v) => AttributeColumn::from_strings(
                sample_tri_bary
                    .iter()
                    .map(|&(ti, b)| v[dominant_idx(&tris[ti], b)].clone())
                    .collect(),
            ),
        };
        out.insert_attrib(AttributeDomain::Point, name.clone(), interp)?;
    }

    // Also transfer custom Primitive attributes (e.g. Primitive-domain noise fields, @material, @piece_id)
    // onto scattered points when not already provided on the Point domain.
    for (name, col) in &surface.prim_attribs {
        if matches!(name.as_str(), "P" | "N" | "uv" | "Cd")
            || out.get_attrib(AttributeDomain::Point, name).is_some()
        {
            continue;
        }
        let gather_prims: Vec<usize> = sample_tri_bary
            .iter()
            .map(|&(ti, _)| tris[ti].prim_idx)
            .collect();
        out.insert_attrib(
            AttributeDomain::Point,
            name.clone(),
            col.gather(&gather_prims),
        )?;
    }

    if params.yaw_jitter_deg.abs() > 1e-5
        || params.tilt_jitter_deg.abs() > 1e-5
        || params.scale_range.is_some()
    {
        let n_points = out.point_count();
        let existing_n = out
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(AttributeColumn::as_vec3)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![Vec3::Y; n_points]);
        let existing_orients = out
            .get_attrib(AttributeDomain::Point, "orient")
            .and_then(AttributeColumn::as_quat)
            .map(|s| s.to_vec());
        let existing_pscale = out
            .get_attrib(AttributeDomain::Point, "pscale")
            .and_then(AttributeColumn::as_f32)
            .map(|s| s.to_vec());

        let has_rot_jitter =
            params.yaw_jitter_deg.abs() > 1e-5 || params.tilt_jitter_deg.abs() > 1e-5;
        let mut new_normals = existing_n.clone();
        let mut new_orients = if has_rot_jitter {
            Some(Vec::with_capacity(n_points))
        } else {
            None
        };
        let mut new_pscale = if params.scale_range.is_some() {
            Some(Vec::with_capacity(n_points))
        } else {
            None
        };

        for idx in 0..n_points {
            let base_n = existing_n[idx];
            let base_rot = existing_orients
                .as_ref()
                .map_or_else(|| orient_from_normal_and_up(base_n, Vec3::Y), |o| o[idx]);
            let (rot, tilted_n, scale_mul) = sample_jitter_transform(
                base_rot,
                base_n,
                params.seed,
                idx as u32,
                params.yaw_jitter_deg,
                params.tilt_jitter_deg,
                params.scale_range,
            );
            new_normals[idx] = tilted_n;
            if let Some(ov) = &mut new_orients {
                ov.push(rot);
            }
            if let Some(psv) = &mut new_pscale {
                let base_ps = existing_pscale.as_ref().map_or(1.0, |p| p[idx]);
                psv.push(base_ps * scale_mul);
            }
        }

        if has_rot_jitter {
            out.insert_attrib(
                AttributeDomain::Point,
                "N",
                AttributeColumn::from_vec3(new_normals),
            )?;
            if let Some(ov) = new_orients {
                out.insert_attrib(
                    AttributeDomain::Point,
                    "orient",
                    AttributeColumn::from_quat(ov),
                )?;
            }
        }
        if let Some(psv) = new_pscale {
            out.insert_attrib(
                AttributeDomain::Point,
                "pscale",
                AttributeColumn::from_f32(psv),
            )?;
        }
    }

    Ok(out)
}

// ============================================================================
// 2. RAY_PROJECT (BVH Raycast Surface Snapping)
// ============================================================================

fn default_max_ray_dist() -> f32 {
    100.0
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RayProjectParams {
    /// Explicit projection direction (default `[0.0, -1.0, 0.0]` unless `use_point_normal = true`).
    #[serde(default)]
    pub direction: Option<[f32; 3]>,
    /// Project along `-@N` of each source point instead of a fixed vector.
    #[serde(default)]
    pub use_point_normal: bool,
    /// Also probe `-dir` if `+dir` misses (useful when points straddle an undulating terrain surface).
    #[serde(default = "default_true")]
    pub bidirectional: bool,
    #[serde(default = "default_max_ray_dist")]
    pub max_distance: f32,
    #[serde(default)]
    pub offset: f32,
    #[serde(default = "default_true")]
    pub align_normal: bool,
    /// When `true` (default), move hit points onto the surface; set `false` for non-destructive probe-only mode.
    #[serde(default = "default_true")]
    pub snap_position: bool,
    /// Optional `Point` group name populated with points that hit the target within `max_distance`.
    #[serde(default)]
    pub hit_group: Option<String>,
    /// Optional `Point` `F32` attribute name receiving hit distance (`-1.0` on miss).
    #[serde(default)]
    pub dist_attrib: Option<String>,
    /// Optional target `Point` or `Primitive` attribute names to sample from the hit triangle onto hit source points.
    #[serde(default)]
    pub transfer_attribs: Vec<String>,
    #[serde(default)]
    pub group: Option<String>,
}

impl Default for RayProjectParams {
    fn default() -> Self {
        Self {
            direction: None,
            use_point_normal: false,
            bidirectional: true,
            max_distance: 100.0,
            offset: 0.0,
            align_normal: true,
            snap_position: true,
            hit_group: None,
            dist_attrib: None,
            transfer_attribs: Vec::new(),
            group: None,
        }
    }
}

pub fn eval_ray_project(
    source: &Geometry,
    target_surface: &Geometry,
    params: &RayProjectParams,
) -> Result<Geometry, OpError> {
    if !params.max_distance.is_finite() || params.max_distance <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "ray_project",
            param: "max_distance",
            reason: format!(
                "max_distance must be finite and > 0, got {}",
                params.max_distance
            ),
        });
    }
    crate::limits::EvalLimits::require_finite_f32("ray_project", "offset", params.offset)?;
    if let Some(d) = params.direction {
        crate::limits::EvalLimits::require_finite_vec3("ray_project", "direction", d)?;
    }

    let pt_mask = match &params.group {
        Some(gname) => Some(
            source
                .resolve_point_mask(gname)
                .ok_or_else(|| OpError::group_not_found(source, gname))?,
        ),
        None => None,
    };

    let (trimesh, tri_meta) = build_surface_trimesh(target_surface, None)?;
    let fixed_dir = params
        .direction
        .map_or(Vec3::NEG_Y, |d| Vec3::from_array(d).normalize_or_zero());
    let fixed_dir = if fixed_dir == Vec3::ZERO {
        Vec3::NEG_Y
    } else {
        fixed_dir
    };

    let src_normals: Option<Vec<Vec3>> = if params.use_point_normal {
        Some(
            if let Some(pn) = source
                .get_attrib(AttributeDomain::Point, "N")
                .and_then(AttributeColumn::as_vec3)
            {
                pn.to_vec()
            } else {
                source.compute_point_normals()
            },
        )
    } else {
        None
    };

    let pt_count = source.point_count();
    let mut out = source.clone();
    let mut new_normals: Vec<Vec3> = if params.align_normal {
        if let Some(pn) = out
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(AttributeColumn::as_vec3)
        {
            pn.to_vec()
        } else {
            vec![Vec3::Y; pt_count]
        }
    } else {
        Vec::new()
    };

    let mut hit_mask = vec![false; pt_count];
    let mut hit_dists = vec![-1.0f32; pt_count];
    let mut hit_records: Vec<Option<SampleHit>> = if params.transfer_attribs.is_empty() {
        Vec::new()
    } else {
        vec![None; pt_count]
    };

    let target_pos = target_surface.positions();
    let max_d = params.max_distance;
    let positions = out.positions_mut();

    for (idx, p) in positions.iter_mut().enumerate() {
        if pt_mask.as_ref().is_some_and(|m| !m[idx]) || !p.is_finite() {
            continue;
        }
        let dir = if let Some(ns) = &src_normals {
            let n = ns[idx].normalize_or_zero();
            if n == Vec3::ZERO { fixed_dir } else { -n }
        } else {
            fixed_dir
        };

        let ray_fwd = Ray::new(to_pvec(*p), to_pvec(dir));
        let hit_fwd = trimesh.cast_local_ray_and_get_normal(&ray_fwd, max_d, false);

        let chosen = if params.bidirectional {
            let ray_rev = Ray::new(to_pvec(*p), to_pvec(-dir));
            let hit_rev = trimesh.cast_local_ray_and_get_normal(&ray_rev, max_d, false);
            match (hit_fwd, hit_rev) {
                (Some(hf), Some(hr)) => {
                    if hf.time_of_impact <= hr.time_of_impact {
                        Some((dir, hf))
                    } else {
                        Some((-dir, hr))
                    }
                }
                (Some(hf), None) => Some((dir, hf)),
                (None, Some(hr)) => Some((-dir, hr)),
                (None, None) => None,
            }
        } else {
            hit_fwd.map(|hf| (dir, hf))
        };

        if let Some((cast_dir, hit)) = chosen {
            let mut hit_n = from_pvec(hit.normal).normalize_or_zero();
            // Ensure hit normal faces against the primary downward/inward projection direction!
            if hit_n.dot(dir) > 0.0 {
                hit_n = -hit_n;
            }
            if hit_n == Vec3::ZERO {
                hit_n = -dir;
            }
            let surf_pt = *p + cast_dir * hit.time_of_impact;
            let landed = surf_pt + hit_n * params.offset;
            hit_mask[idx] = true;
            hit_dists[idx] = hit.time_of_impact;
            if !hit_records.is_empty()
                && let Some(tm) = tri_meta.get(hit.subshape as usize)
            {
                let a = target_pos[tm.pts[0] as usize];
                let b = target_pos[tm.pts[1] as usize];
                let c = target_pos[tm.pts[2] as usize];
                let w = barycentric_coords(surf_pt, a, b, c);
                hit_records[idx] = Some(SampleHit {
                    pos: surf_pt,
                    normal: hit_n,
                    dist: hit.time_of_impact,
                    prim_idx: Some(tm.prim_idx),
                    tri_pts: Some([tm.pts[0] as usize, tm.pts[1] as usize, tm.pts[2] as usize]),
                    bary: w,
                });
            }
            if params.snap_position {
                *p = landed;
            }
            if params.align_normal {
                new_normals[idx] = hit_n;
            }
        }
    }

    if params.align_normal {
        out.insert_attrib(
            AttributeDomain::Point,
            "N",
            AttributeColumn::from_vec3(new_normals),
        )?;
    }
    if let Some(hg) = params
        .hit_group
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.insert_group(hg.to_string(), AttributeDomain::Point, hit_mask)?;
    }
    if let Some(da) = params
        .dist_attrib
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.insert_attrib(
            AttributeDomain::Point,
            da.to_string(),
            AttributeColumn::from_f32(hit_dists),
        )?;
    }
    if !params.transfer_attribs.is_empty() {
        apply_transferred_attribs_and_groups(
            &mut out,
            target_surface,
            AttributeDomain::Point,
            &hit_records,
            &params.transfer_attribs,
            &[],
        )?;
    }
    Ok(out)
}

// ============================================================================
// 3. ATTRIB_OCCLUSION (Rayon-Parallel Multi-Ray AO & Sky Occlusion Baking)
// ============================================================================

fn default_ao_samples() -> u32 {
    20
}

fn default_ao_max_dist() -> f32 {
    1.2
}

fn default_ao_bias() -> f32 {
    0.004
}

fn default_sky_cone_deg() -> f32 {
    45.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribOcclusionParams {
    #[serde(default = "default_ao_samples")]
    pub samples: u32,
    #[serde(default = "default_ao_max_dist")]
    pub max_distance: f32,
    #[serde(default = "default_ao_bias")]
    pub bias: f32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default = "default_true")]
    pub compute_sky_occlusion: bool,
    #[serde(default = "default_sky_cone_deg")]
    pub sky_cone_deg: f32,
    /// When `true` and a 2nd context occluder input is provided, writes nearest distance to context geometry into `@contact_dist`.
    #[serde(default)]
    pub compute_contact_dist: bool,
}

impl Default for AttribOcclusionParams {
    fn default() -> Self {
        Self {
            samples: 20,
            max_distance: 1.2,
            bias: 0.004,
            seed: 42,
            compute_sky_occlusion: true,
            sky_cone_deg: 45.0,
            compute_contact_dist: false,
        }
    }
}

fn build_tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t = up.cross(n).normalize_or_zero();
    let b = n.cross(t).normalize_or_zero();
    (t, b)
}

fn combine_trimeshes(a: &Geometry, b: Option<&Geometry>) -> Result<TriMesh, OpError> {
    let mut p_verts: Vec<PVec> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut append_geo = |geo: &Geometry| {
        let base = p_verts.len() as u32;
        let positions = geo.positions();
        p_verts.extend(positions.iter().copied().map(to_pvec));
        for prim_idx in 0..geo.prim_count() {
            if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                continue;
            }
            let pts = geo.topology.prim_points(prim_idx);
            if pts.len() < 3 {
                continue;
            }
            let a_pt = pts[0];
            let pa = positions[a_pt as usize];
            for i in 1..(pts.len() - 1) {
                let b_pt = pts[i];
                let c_pt = pts[i + 1];
                let pb = positions[b_pt as usize];
                let pc = positions[c_pt as usize];
                if (pb - pa).cross(pc - pa).length_squared() > 1e-12 {
                    indices.push([base + a_pt, base + b_pt, base + c_pt]);
                }
            }
        }
    };
    append_geo(a);
    if let Some(other) = b {
        append_geo(other);
    }
    if indices.is_empty() {
        return Err(OpError::InvalidParam {
            op: "attrib_occlusion",
            param: "surface",
            reason: "target or context geometry must contain at least one non-degenerate polygon triangle".to_string(),
        });
    }
    TriMesh::new(p_verts, indices).map_err(|e| OpError::InvalidParam {
        op: "attrib_occlusion",
        param: "surface",
        reason: format!("failed to build parry3d TriMesh BVH: {e}"),
    })
}

pub fn eval_attrib_occlusion(
    inputs: &[&Geometry],
    params: &AttribOcclusionParams,
) -> Result<Geometry, OpError> {
    if inputs.is_empty() || inputs.len() > 2 {
        return Err(OpError::InputCountMismatch {
            op: "attrib_occlusion",
            expected: "1 or 2 (target_geo[, context_occluder])",
            actual: inputs.len(),
        });
    }
    let input = inputs[0];
    let context_occluder = inputs.get(1).copied();
    let pt_count = input.point_count();
    if pt_count == 0 {
        return Ok(input.clone());
    }
    let samples = crate::limits::EvalLimits::require_range_u32(
        "attrib_occlusion",
        "samples",
        params.samples,
        crate::limits::EvalLimits::MIN_OCCLUSION_SAMPLES,
        crate::limits::EvalLimits::MAX_OCCLUSION_SAMPLES,
    )?;
    if !params.max_distance.is_finite() || params.max_distance <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "attrib_occlusion",
            param: "max_distance",
            reason: format!(
                "max_distance must be finite and > 0, got {}",
                params.max_distance
            ),
        });
    }
    if !params.bias.is_finite() || params.bias < 0.0 {
        return Err(OpError::InvalidParam {
            op: "attrib_occlusion",
            param: "bias",
            reason: format!("bias must be finite and >= 0, got {}", params.bias),
        });
    }
    let sky_deg = crate::limits::EvalLimits::require_range_f32(
        "attrib_occlusion",
        "sky_cone_deg",
        params.sky_cone_deg,
        5.0,
        89.0,
    )?;
    let max_dist = params.max_distance;
    let bias = params.bias.max(1e-6);

    let trimesh = combine_trimeshes(input, context_occluder)?;
    let ctx_trimesh: Option<TriMesh> = if params.compute_contact_dist {
        context_occluder.and_then(|ctx| build_surface_trimesh(ctx, None).ok().map(|(tm, _)| tm))
    } else {
        None
    };
    let positions = input.positions();

    // Collect distinct outward normals per point so sharp 90° convex corners never shoot rays into their own interior!
    let mut per_point_normals: Vec<Vec<Vec3>> = vec![Vec::new(); pt_count];
    if let Some(vn) = input
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3)
    {
        for (v_idx, &pt) in input.topology.vertex_to_point.iter().enumerate() {
            let n = vn[v_idx].normalize_or_zero();
            if n == Vec3::ZERO {
                continue;
            }
            let list = &mut per_point_normals[pt as usize];
            if list.len() < 6 && !list.iter().any(|existing| existing.dot(n) > 0.98) {
                list.push(n);
            }
        }
    } else if let Some(pn) = input
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3)
    {
        for (i, &n) in pn.iter().enumerate() {
            let nn = n.normalize_or_zero();
            per_point_normals[i].push(if nn == Vec3::ZERO { Vec3::Y } else { nn });
        }
    } else {
        let computed = input.compute_point_normals();
        for (i, n) in computed.into_iter().enumerate() {
            per_point_normals[i].push(if n == Vec3::ZERO { Vec3::Y } else { n });
        }
    }
    for list in &mut per_point_normals {
        if list.is_empty() {
            list.push(Vec3::Y);
        }
    }

    let cos_sky_max = libm::cosf(sky_deg.to_radians());
    let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());

    let eval_pt = |pt_idx: usize| -> (f32, f32, f32) {
        let p = positions[pt_idx];
        let normals = &per_point_normals[pt_idx];
        let rot_jitter = hash_f32_01(params.seed, pt_idx as u32, 0) * std::f32::consts::TAU;

        let mut ao_accum = 0.0f32;
        let mut ao_weight = 0.0f32;

        for s in 0..samples {
            let n = normals[(s as usize) % normals.len()];
            let (t_axis, b_axis) = build_tangent_basis(n);

            // Cosine-weighted Fibonacci hemisphere (polar cap <= 82° to avoid grazing self-hits)
            let u = ((s as f32 + 0.5) / samples as f32) * 0.96;
            let r = u.sqrt();
            let z = (1.0 - u).sqrt();
            let phi = (s as f32) * golden_angle + rot_jitter;
            let dir = (t_axis * (r * libm::cosf(phi)) + b_axis * (r * libm::sinf(phi)) + n * z)
                .normalize_or_zero();

            // Skip any ray that points behind any co-located sharp corner face plane
            if normals.len() > 1 && normals.iter().any(|other_n| dir.dot(*other_n) < -0.15) {
                continue;
            }

            let origin = p + n * bias + dir * (bias * 0.5);
            let ray = Ray::new(to_pvec(origin), to_pvec(dir));
            let w = z.max(0.1);
            ao_weight += w;
            if let Some(toi) = trimesh.cast_local_ray(&ray, max_dist, false) {
                let falloff = (1.0 - (toi / max_dist)).clamp(0.0, 1.0);
                ao_accum += w * falloff;
            }
        }

        let ao = if ao_weight > 0.0 {
            (ao_accum / ao_weight).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let sky_occ = if params.compute_sky_occlusion {
            let sky_samples = (samples / 2).max(6);
            let avg_n = normals.iter().copied().sum::<Vec3>().normalize_or_zero();
            let origin = p + avg_n * bias + Vec3::Y * (bias * 0.5);
            let mut sky_hits = 0.0f32;
            let mut sky_total = 0.0f32;

            for s in 0..sky_samples {
                let frac = (s as f32 + 0.5) / sky_samples as f32;
                let cos_theta = 1.0 - frac * (1.0 - cos_sky_max);
                let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                let phi = (s as f32) * golden_angle + rot_jitter;
                let dir = Vec3::new(
                    sin_theta * libm::cosf(phi),
                    cos_theta,
                    sin_theta * libm::sinf(phi),
                )
                .normalize_or_zero();

                // Only count sky rays on the exterior side of the surface
                if normals.iter().all(|fn_n| dir.dot(*fn_n) < -0.05) {
                    continue;
                }
                sky_total += 1.0;
                let ray = Ray::new(to_pvec(origin), to_pvec(dir));
                if let Some(toi) = trimesh.cast_local_ray(&ray, max_dist * 1.5, false) {
                    sky_hits += (1.0 - (toi / (max_dist * 1.5))).clamp(0.15, 1.0);
                }
            }
            if sky_total > 0.0 {
                (sky_hits / sky_total).clamp(0.0, 1.0)
            } else {
                1.0
            }
        } else {
            0.0
        };

        let contact_dist = if let Some(ctx_tm) = &ctx_trimesh {
            let proj = ctx_tm.project_local_point(to_pvec(p), false);
            from_pvec(proj.point).distance(p)
        } else {
            max_dist
        };

        (ao, sky_occ, contact_dist)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let results: Vec<(f32, f32, f32)> = (0..pt_count).into_par_iter().map(eval_pt).collect();
    #[cfg(target_arch = "wasm32")]
    let results: Vec<(f32, f32, f32)> = (0..pt_count).map(eval_pt).collect();

    let ao_col: Vec<f32> = results.iter().map(|r| r.0).collect();
    let mut out = input.clone();
    out.insert_attrib(
        AttributeDomain::Point,
        "ao",
        AttributeColumn::from_f32(ao_col),
    )?;
    if params.compute_sky_occlusion {
        let sky_col: Vec<f32> = results.iter().map(|r| r.1).collect();
        out.insert_attrib(
            AttributeDomain::Point,
            "sky_occlusion",
            AttributeColumn::from_f32(sky_col),
        )?;
    }
    if params.compute_contact_dist {
        let dist_col: Vec<f32> = results.iter().map(|r| r.2).collect();
        out.insert_attrib(
            AttributeDomain::Point,
            "contact_dist",
            AttributeColumn::from_f32(dist_col),
        )?;
    }
    Ok(out)
}

// ============================================================================
// 4. COPY_TO_POINTS (Merged Geometry OR Node-Level Shared-Mesh Packed Instancing)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CopyToPointsParams {
    #[serde(default = "default_true")]
    pub align_to_normal: bool,
    /// When `true`, outputs lightweight [`PrimKind::Instance`] primitives sharing prototype `GltfMesh`es on `.glb` export!
    #[serde(default)]
    pub pack_instances: bool,
    #[serde(default)]
    pub group: Option<String>,
    /// Optional Point attribute name selecting which input prototype index (`0..num_protos`) each target point receives.
    /// Defaults to reading `"variant"` if present on points, or deterministically hashing point index via `seed`.
    #[serde(default)]
    pub variant_attrib: Option<String>,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Optional deterministic random rotation (`[-deg, +deg]`) around each target point's normal/up axis.
    #[serde(default)]
    pub yaw_jitter_deg: f32,
    /// Optional deterministic random tilt (`[0, deg]`) off each target point's normal/up axis.
    #[serde(default)]
    pub tilt_jitter_deg: f32,
    /// Optional `[min, max]` uniform scale multiplier applied per target point alongside `@pscale`.
    #[serde(default)]
    pub scale_range: Option<[f32; 2]>,
    /// Optional target `Point` attribute (`F32` uniform or `Vec3` per-axis) multiplying instance scale.
    #[serde(default)]
    pub scale_attrib: Option<String>,
    /// Optional target `Point` attribute (`Vec3` or `Vec4`) tinting each instance's color
    /// (exported to `EXT_mesh_gpu_instancing._COLOR_0` when `pack_instances = true`, or multiplying `@Cd` when expanded).
    #[serde(default)]
    pub color_attrib: Option<String>,
}

impl Default for CopyToPointsParams {
    fn default() -> Self {
        Self {
            align_to_normal: true,
            pack_instances: false,
            group: None,
            variant_attrib: None,
            seed: 42,
            yaw_jitter_deg: 0.0,
            tilt_jitter_deg: 0.0,
            scale_range: None,
            scale_attrib: None,
            color_attrib: None,
        }
    }
}

struct LeafInstanceTemplate {
    leaf_geo: Arc<Geometry>,
    local_mat: glam::Mat4,
}

fn extract_non_instance_subgeo(geo: &Geometry) -> Result<Option<Geometry>, OpError> {
    let mut non_inst_pt = vec![false; geo.point_count()];
    let mut inst_pt = vec![false; geo.point_count()];
    let mut kept_prims: Vec<usize> = Vec::new();
    for pi in 0..geo.prim_count() {
        if matches!(geo.topology.prim_kind(pi), PrimKind::Instance { .. }) {
            for &pt in geo.topology.prim_points(pi) {
                if let Some(slot) = inst_pt.get_mut(pt as usize) {
                    *slot = true;
                }
            }
        } else {
            kept_prims.push(pi);
            for &pt in geo.topology.prim_points(pi) {
                if let Some(slot) = non_inst_pt.get_mut(pt as usize) {
                    *slot = true;
                }
            }
        }
    }

    let mut kept_pts: Vec<usize> = Vec::new();
    let mut pt_remap = vec![0u32; geo.point_count()];
    for pt_idx in 0..geo.point_count() {
        if non_inst_pt[pt_idx] || !inst_pt[pt_idx] {
            pt_remap[pt_idx] = kept_pts.len() as u32;
            kept_pts.push(pt_idx);
        }
    }
    if kept_prims.is_empty() && kept_pts.is_empty() {
        return Ok(None);
    }

    let mut v2p = Vec::new();
    let mut offsets = vec![0u32];
    let mut kinds = Vec::with_capacity(kept_prims.len());
    let mut vtx_gather = Vec::new();
    for &pi in &kept_prims {
        for v_idx in geo.topology.prim_vertex_range(pi) {
            let old_pt = geo.topology.vertex_to_point[v_idx] as usize;
            v2p.push(pt_remap[old_pt]);
            vtx_gather.push(v_idx);
        }
        offsets.push(v2p.len() as u32);
        kinds.push(geo.topology.prim_kind(pi));
    }

    let point_attribs = geo
        .point_attribs
        .iter()
        .map(|(k, c)| (k.clone(), c.gather(&kept_pts)))
        .collect();
    let vertex_attribs = geo
        .vertex_attribs
        .iter()
        .map(|(k, c)| (k.clone(), c.gather(&vtx_gather)))
        .collect();
    let prim_attribs = geo
        .prim_attribs
        .iter()
        .map(|(k, c)| (k.clone(), c.gather(&kept_prims)))
        .collect();
    let mut groups = std::collections::BTreeMap::new();
    for (gname, grp) in &geo.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => polyinvoker_geo::ElementGroup::new(
                AttributeDomain::Point,
                kept_pts.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Vertex => polyinvoker_geo::ElementGroup::new(
                AttributeDomain::Vertex,
                vtx_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Primitive => polyinvoker_geo::ElementGroup::new(
                AttributeDomain::Primitive,
                kept_prims.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Detail => grp.clone(),
        };
        groups.insert(gname.clone(), mapped);
    }

    let sub = Geometry {
        point_count: kept_pts.len(),
        topology: Topology::from_raw(v2p, offsets, kinds)?,
        point_attribs,
        vertex_attribs,
        prim_attribs,
        detail_attribs: geo.detail_attribs.clone(),
        groups,
        prototypes: Vec::new(),
    };
    sub.validate()?;
    Ok(Some(sub))
}

fn collect_flattened_proto_templates(
    proto: &Geometry,
    cur_mat: glam::Mat4,
    depth: usize,
    out: &mut Vec<LeafInstanceTemplate>,
) -> Result<(), OpError> {
    if depth > polyinvoker_geo::MAX_PROTOTYPE_DEPTH {
        return Err(OpError::InvalidParam {
            op: "copy_to_points",
            param: "inputs",
            reason: format!(
                "nested packed prototype depth exceeds safety limit ({})",
                polyinvoker_geo::MAX_PROTOTYPE_DEPTH
            ),
        });
    }
    let has_instances = (0..proto.prim_count())
        .any(|i| matches!(proto.topology.prim_kind(i), PrimKind::Instance { .. }));
    if !has_instances {
        if proto.point_count() > 0 || proto.prim_count() > 0 {
            if out.len() >= crate::limits::EvalLimits::MAX_COPY_INSTANCES {
                return Err(OpError::InvalidParam {
                    op: "copy_to_points",
                    param: "pack_instances",
                    reason: format!(
                        "flattened prototype instance count exceeds safety limit ({})",
                        crate::limits::EvalLimits::MAX_COPY_INSTANCES
                    ),
                });
            }
            let mut clean = proto.clone();
            clean.prototypes.clear();
            out.push(LeafInstanceTemplate {
                leaf_geo: Arc::new(clean),
                local_mat: cur_mat,
            });
        }
        return Ok(());
    }

    if let Some(direct) = extract_non_instance_subgeo(proto)? {
        if out.len() >= crate::limits::EvalLimits::MAX_COPY_INSTANCES {
            return Err(OpError::InvalidParam {
                op: "copy_to_points",
                param: "pack_instances",
                reason: format!(
                    "flattened prototype instance count exceeds safety limit ({})",
                    crate::limits::EvalLimits::MAX_COPY_INSTANCES
                ),
            });
        }
        out.push(LeafInstanceTemplate {
            leaf_geo: Arc::new(direct),
            local_mat: cur_mat,
        });
    }

    for pi in 0..proto.prim_count() {
        if let Some((asset_id, t, r, s)) = proto.instance_trs(pi)
            && let Some(child) = proto.prototypes.get(asset_id as usize)
        {
            let child_mat = cur_mat * glam::Mat4::from_scale_rotation_translation(s, r, t);
            if !child_mat.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "copy_to_points",
                    param: "inputs",
                    reason: "composed nested instance transform overflowed to non-finite matrix"
                        .to_string(),
                });
            }
            collect_flattened_proto_templates(child, child_mat, depth + 1, out)?;
        }
    }
    Ok(())
}

pub fn eval_copy_to_points(
    inputs: &[&Geometry],
    params: &CopyToPointsParams,
) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_f32(
        "copy_to_points",
        "yaw_jitter_deg",
        params.yaw_jitter_deg,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "copy_to_points",
        "tilt_jitter_deg",
        params.tilt_jitter_deg,
    )?;
    validate_scale_range("copy_to_points", params.scale_range)?;
    if inputs.len() < 2 {
        return Err(OpError::InputCountMismatch {
            op: "copy_to_points",
            expected: ">= 2 (prototype_0, ..., target_points)",
            actual: inputs.len(),
        });
    }
    let prototypes = &inputs[..inputs.len() - 1];
    let target_points = inputs[inputs.len() - 1];
    if target_points.point_count() == 0 {
        return Ok(Geometry::new());
    }
    let num_protos = prototypes.len();

    let pt_mask = match &params.group {
        Some(gname) => Some(
            target_points
                .resolve_point_mask(gname)
                .ok_or_else(|| OpError::group_not_found(target_points, gname))?,
        ),
        None => None,
    };

    let tgt_pos = target_points.positions();
    let tgt_orient = target_points
        .get_attrib(AttributeDomain::Point, "orient")
        .and_then(AttributeColumn::as_quat);
    let tgt_normals = target_points
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let tgt_up = target_points
        .get_attrib(AttributeDomain::Point, "up")
        .and_then(AttributeColumn::as_vec3);
    let tgt_pscale = target_points
        .get_attrib(AttributeDomain::Point, "pscale")
        .and_then(AttributeColumn::as_f32);
    let tgt_scale = target_points
        .get_attrib(AttributeDomain::Point, "scale")
        .and_then(AttributeColumn::as_vec3);

    enum ScaleAttribSrc<'a> {
        F32(&'a [f32]),
        Vec3(&'a [Vec3]),
    }
    let scale_attr_src = if let Some(sname) = params.scale_attrib.as_deref() {
        let col = target_points
            .get_attrib(AttributeDomain::Point, sname)
            .ok_or_else(|| {
                OpError::attrib_not_found(
                    target_points,
                    "copy_to_points",
                    "scale_attrib",
                    Some(AttributeDomain::Point),
                    sname,
                )
            })?;
        if let Some(f) = col.as_f32() {
            for &v in f {
                crate::limits::EvalLimits::require_finite_f32("copy_to_points", "scale_attrib", v)?;
            }
            Some(ScaleAttribSrc::F32(f))
        } else if let Some(v3) = col.as_vec3() {
            for &v in v3 {
                crate::limits::EvalLimits::require_finite_vec3(
                    "copy_to_points",
                    "scale_attrib",
                    v.to_array(),
                )?;
            }
            Some(ScaleAttribSrc::Vec3(v3))
        } else {
            return Err(OpError::InvalidParam {
                op: "copy_to_points",
                param: "scale_attrib",
                reason: format!("attribute '{sname}' must be F32 or Vec3"),
            });
        }
    } else {
        None
    };

    let color_attr_rgba: Option<Vec<Vec4>> = if let Some(cname) = params.color_attrib.as_deref() {
        let col = target_points
            .get_attrib(AttributeDomain::Point, cname)
            .ok_or_else(|| {
                OpError::attrib_not_found(
                    target_points,
                    "copy_to_points",
                    "color_attrib",
                    Some(AttributeDomain::Point),
                    cname,
                )
            })?;
        if let Some(v4) = col.as_vec4() {
            Some(v4.to_vec())
        } else if let Some(v3) = col.as_vec3() {
            Some(v3.iter().map(|c| c.extend(1.0)).collect())
        } else {
            return Err(OpError::InvalidParam {
                op: "copy_to_points",
                param: "color_attrib",
                reason: format!("attribute '{cname}' must be Vec3 or Vec4"),
            });
        }
    } else {
        None
    };

    enum VariantSource<'a> {
        I32(&'a [i32]),
        F32(&'a [f32]),
        Hash,
    }
    let var_attr_name = params.variant_attrib.as_deref().unwrap_or("variant");
    let variant_src = if num_protos == 1 {
        VariantSource::Hash
    } else if let Some(col) = target_points.get_attrib(AttributeDomain::Point, var_attr_name) {
        if let Some(s) = col.as_i32() {
            VariantSource::I32(s)
        } else if let Some(s) = col.as_f32() {
            VariantSource::F32(s)
        } else {
            return Err(OpError::InvalidParam {
                op: "copy_to_points",
                param: "variant_attrib",
                reason: format!("attribute '{var_attr_name}' must be I32 or F32"),
            });
        }
    } else if params.variant_attrib.is_some() {
        return Err(OpError::attrib_not_found(
            target_points,
            "copy_to_points",
            "variant_attrib",
            Some(AttributeDomain::Point),
            var_attr_name,
        ));
    } else {
        VariantSource::Hash
    };

    let resolve_variant = |pt_idx: usize| -> usize {
        if num_protos == 1 {
            return 0;
        }
        let raw = match variant_src {
            VariantSource::I32(arr) => arr[pt_idx],
            VariantSource::F32(arr) => arr[pt_idx].round() as i32,
            VariantSource::Hash => {
                (pcg_u32(params.seed ^ (pt_idx as u32).wrapping_mul(0x9E37_79B9))
                    % num_protos as u32) as i32
            }
        };
        raw.rem_euclid(num_protos as i32) as usize
    };

    let selected_indices: Vec<usize> = (0..target_points.point_count())
        .filter(|&i| pt_mask.as_ref().is_none_or(|m| m[i]))
        .collect();

    if selected_indices.is_empty() {
        return Ok(Geometry::new());
    }

    let count = selected_indices.len();
    if count > crate::limits::EvalLimits::MAX_COPY_INSTANCES {
        return Err(OpError::InvalidParam {
            op: "copy_to_points",
            param: "inputs",
            reason: format!(
                "instance count ({count}) exceeds safety limit ({})",
                crate::limits::EvalLimits::MAX_COPY_INSTANCES
            ),
        });
    }
    let mut proto_templates: Vec<Vec<LeafInstanceTemplate>> = Vec::with_capacity(num_protos);
    for proto in prototypes {
        let mut templates = Vec::new();
        collect_flattened_proto_templates(proto, glam::Mat4::IDENTITY, 0, &mut templates)?;
        proto_templates.push(templates);
    }

    if !params.pack_instances {
        let mut total_est_pts: usize = 0;
        let mut total_est_prims: usize = 0;
        for &pt_idx in &selected_indices {
            let var_id = resolve_variant(pt_idx);
            for tmpl in &proto_templates[var_id] {
                total_est_pts = total_est_pts.saturating_add(tmpl.leaf_geo.point_count());
                total_est_prims = total_est_prims.saturating_add(tmpl.leaf_geo.prim_count());
            }
        }
        crate::limits::EvalLimits::check_output_budget(
            "copy_to_points",
            "pack_instances",
            total_est_pts,
            total_est_prims,
        )?;
    }

    let resolve_trs = |pt_idx: usize| -> (Vec3, Quat, Vec3, f32) {
        let pos = tgt_pos[pt_idx];
        let base_rot = if let Some(orients) = tgt_orient {
            polyinvoker_geo::normalize_quat_safe(orients[pt_idx])
        } else if params.align_to_normal
            && let Some(ns) = tgt_normals
        {
            let up = tgt_up.map_or(Vec3::Y, |u| u[pt_idx]);
            orient_from_normal_and_up(ns[pt_idx], up)
        } else {
            Quat::IDENTITY
        };
        let axis = base_rot * Vec3::Y;
        let (rot, _, jitter_scale) = sample_jitter_transform(
            base_rot,
            axis,
            params.seed,
            pt_idx as u32,
            params.yaw_jitter_deg,
            params.tilt_jitter_deg,
            params.scale_range,
        );
        let mut scale = tgt_scale.map_or(Vec3::ONE, |s| s[pt_idx]);
        let mut pscale = tgt_pscale.map_or(1.0, |ps| ps[pt_idx]) * jitter_scale;
        if let Some(ref sa) = scale_attr_src {
            match sa {
                ScaleAttribSrc::F32(arr) => pscale *= arr[pt_idx].max(0.0),
                ScaleAttribSrc::Vec3(arr) => scale *= arr[pt_idx].max(Vec3::ZERO),
            }
        }
        (pos, rot, scale, pscale)
    };

    if params.pack_instances {
        let mut dedup_protos: Vec<Arc<Geometry>> = Vec::new();
        let mut proto_hash_to_id: HashMap<[u8; 32], u32> = HashMap::new();
        let mut register_leaf = |leaf: &Arc<Geometry>| -> u32 {
            let h = *leaf.content_hash().as_bytes();
            *proto_hash_to_id.entry(h).or_insert_with(|| {
                let id = dedup_protos.len() as u32;
                dedup_protos.push(Arc::clone(leaf));
                id
            })
        };

        let mut inst_pos = Vec::with_capacity(count);
        let mut inst_orient = Vec::with_capacity(count);
        let mut inst_scale = Vec::with_capacity(count);
        let mut inst_pscale = Vec::with_capacity(count);
        let mut kinds = Vec::with_capacity(count);
        let mut gather_src_pts = Vec::with_capacity(count);

        for &pt_idx in &selected_indices {
            let (p, r, s, ps) = resolve_trs(pt_idx);
            let var_id = resolve_variant(pt_idx);
            let templates = &proto_templates[var_id];
            if templates.is_empty() {
                continue;
            }
            if inst_pos.len().saturating_add(templates.len())
                > crate::limits::EvalLimits::MAX_COPY_INSTANCES
            {
                return Err(OpError::InvalidParam {
                    op: "copy_to_points",
                    param: "pack_instances",
                    reason: format!(
                        "flattened packed instance count exceeds safety limit ({})",
                        crate::limits::EvalLimits::MAX_COPY_INSTANCES
                    ),
                });
            }

            if templates.len() == 1 && templates[0].local_mat == glam::Mat4::IDENTITY {
                let asset_id = register_leaf(&templates[0].leaf_geo);
                inst_pos.push(p);
                inst_orient.push(r);
                inst_scale.push(s);
                inst_pscale.push(ps);
                kinds.push(PrimKind::Instance { asset_id });
                gather_src_pts.push(pt_idx);
            } else {
                let outer_mat = glam::Mat4::from_scale_rotation_translation(s * ps, r, p);
                for tmpl in templates {
                    let composed = outer_mat * tmpl.local_mat;
                    if !composed.is_finite() {
                        return Err(OpError::InvalidParam {
                            op: "copy_to_points",
                            param: "pack_instances",
                            reason: "composed instance transform overflowed to non-finite matrix"
                                .to_string(),
                        });
                    }
                    let (ct, cr, cs) = crate::modeling::decompose_trs_safe(composed);
                    let asset_id = register_leaf(&tmpl.leaf_geo);
                    inst_pos.push(ct);
                    inst_orient.push(cr);
                    inst_scale.push(cs);
                    inst_pscale.push(1.0);
                    kinds.push(PrimKind::Instance { asset_id });
                    gather_src_pts.push(pt_idx);
                }
            }
        }

        if inst_pos.is_empty() {
            return Ok(Geometry::new());
        }
        let emitted = inst_pos.len();
        let v2p: Vec<u32> = (0..emitted as u32).collect();
        let offsets: Vec<u32> = (0..=emitted as u32).collect();
        let topo = Topology::from_raw(v2p, offsets, kinds)?;

        let mut out = Geometry::from_raw(inst_pos, topo)?;
        out.prototypes = dedup_protos;
        out.insert_attrib(
            AttributeDomain::Point,
            "orient",
            AttributeColumn::from_quat(inst_orient),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "scale",
            AttributeColumn::from_vec3(inst_scale),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "pscale",
            AttributeColumn::from_f32(inst_pscale),
        )?;
        if let Some(ref rgba) = color_attr_rgba {
            let tints: Vec<Vec4> = gather_src_pts.iter().map(|&i| rgba[i]).collect();
            out.insert_attrib(
                AttributeDomain::Point,
                "instance_tint",
                AttributeColumn::from_vec4(tints),
            )?;
        }
        // Carry over non-transform custom Point attributes (such as @node_name, @Cd, @root_dist)
        for (name, col) in &target_points.point_attribs {
            if matches!(
                name.as_str(),
                "P" | "orient" | "scale" | "pscale" | "N" | "up" | "instance_tint"
            ) {
                continue;
            }
            out.insert_attrib(
                AttributeDomain::Point,
                name.clone(),
                col.gather(&gather_src_pts),
            )?;
        }
        out.validate()?;
        return Ok(out);
    }

    // Expanded merged copies, propagating non-conflicting target Point attributes (e.g. @root_dist, @Cd, @node_name)
    let mut copies: Vec<Geometry> = Vec::with_capacity(selected_indices.len());
    for &pt_idx in &selected_indices {
        let (pos, rot, scale3, pscale) = resolve_trs(pt_idx);
        let outer_mat = glam::Mat4::from_scale_rotation_translation(scale3 * pscale, rot, pos);
        let templates = &proto_templates[resolve_variant(pt_idx)];

        for tmpl in templates {
            let world_mat = outer_mat * tmpl.local_mat;
            if !world_mat.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "copy_to_points",
                    param: "inputs",
                    reason: "instance transform overflowed to non-finite matrix".to_string(),
                });
            }
            let linear = Mat3::from_mat4(world_mat);
            let trans = world_mat.w_axis.truncate();
            let det = linear.determinant();
            let normal_mat = if det.abs() > 1e-10 {
                linear.inverse().transpose()
            } else {
                linear
            };

            let mut copy = (*tmpl.leaf_geo).clone();
            for p in copy.positions_mut() {
                *p = trans + linear * *p;
            }
            for domain in [
                AttributeDomain::Point,
                AttributeDomain::Vertex,
                AttributeDomain::Primitive,
            ] {
                if let Some(col) = copy.get_attrib_mut(domain, "N")
                    && let Some(ns) = col.make_mut_vec3()
                {
                    for n in ns {
                        *n = (normal_mat * *n).normalize_or_zero();
                    }
                }
            }
            if let Some(ref rgba) = color_attr_rgba {
                let tint = rgba[pt_idx];
                let tint3 = tint.truncate();
                if let Some(col) = copy.get_attrib_mut(AttributeDomain::Point, "Cd") {
                    if let Some(v4s) = col.make_mut_vec4() {
                        for c in v4s {
                            *c *= tint;
                        }
                    } else if let Some(v3s) = col.make_mut_vec3() {
                        for c in v3s {
                            *c *= tint3;
                        }
                    }
                } else if let Some(col) = copy.get_attrib_mut(AttributeDomain::Vertex, "Cd") {
                    if let Some(v4s) = col.make_mut_vec4() {
                        for c in v4s {
                            *c *= tint;
                        }
                    } else if let Some(v3s) = col.make_mut_vec3() {
                        for c in v3s {
                            *c *= tint3;
                        }
                    }
                } else {
                    copy.insert_attrib(
                        AttributeDomain::Point,
                        "Cd",
                        AttributeColumn::from_vec3(vec![tint3; copy.point_count()]),
                    )?;
                }
            }
            for (name, col) in &target_points.point_attribs {
                if matches!(
                    name.as_str(),
                    "P" | "N" | "up" | "orient" | "scale" | "pscale" | "variant"
                ) || copy.point_attribs.contains_key(name)
                {
                    continue;
                }
                if let Some(val) = col.get_value(pt_idx) {
                    copy.insert_attrib(
                        AttributeDomain::Point,
                        name.clone(),
                        AttributeColumn::filled_value(&val, copy.point_count()),
                    )?;
                    if name == "node_name"
                        && copy.prim_count() > 0
                        && !copy.prim_attribs.contains_key(name)
                    {
                        copy.insert_attrib(
                            AttributeDomain::Primitive,
                            name.clone(),
                            AttributeColumn::filled_value(&val, copy.prim_count()),
                        )?;
                    }
                }
            }
            copies.push(copy);
        }
    }

    if copies.is_empty() {
        return Ok(Geometry::new());
    }
    let refs: Vec<&Geometry> = copies.iter().collect();
    eval_merge(&refs)
}

// ============================================================================
// 5. Semantic Proximity / Distance Falloff Brush (`attrib_falloff`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FalloffBlendMode {
    #[default]
    Set,
    Add,
    Subtract,
    Max,
    Min,
    Multiply,
}

fn default_falloff_name() -> String {
    "falloff".to_string()
}

fn default_point_domain() -> AttributeDomain {
    AttributeDomain::Point
}

fn default_falloff_radius() -> f32 {
    0.5
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_noise_freq() -> f32 {
    3.0
}

/// Parameters for `attrib_falloff` (aliases: `attrib_proximity`, `proximity_mask`, `semantic_mask`):
/// evaluates distance from each target element (`Point` or `Primitive` centroid) to a semantic source
/// geometry (mesh, curve/polyline, point cloud/markers, or single-input `source_group`) and blends a
/// smooth noise-broken falloff mask (`set`, `add`, `subtract`, `max`, `min`, `multiply`) onto `@<name>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribFalloffParams {
    #[serde(default = "default_falloff_name")]
    pub name: String,
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    #[serde(default)]
    pub mode: FalloffBlendMode,
    #[serde(default)]
    pub inner_radius: f32,
    #[serde(default = "default_falloff_radius")]
    pub radius: f32,
    #[serde(default = "default_one_f32")]
    pub strength: f32,
    #[serde(default = "default_one_f32")]
    pub exponent: f32,
    #[serde(default)]
    pub noise_amplitude: f32,
    #[serde(default = "default_noise_freq")]
    pub noise_frequency: f32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default = "default_true")]
    pub clamp_zero_to_one: bool,
    /// Optional target group on input 0 restricting which elements are modified.
    #[serde(default)]
    pub group: Option<String>,
    /// Optional group on the semantic source (input 1 when 2 inputs are given, or required on input 0 when 1 input is given).
    #[serde(default)]
    pub source_group: Option<String>,
    /// Optional attribute name to also store raw nearest Euclidean distance (`f32`).
    #[serde(default)]
    pub distance_attrib: Option<String>,
}

impl Default for AttribFalloffParams {
    fn default() -> Self {
        Self {
            name: default_falloff_name(),
            domain: AttributeDomain::Point,
            mode: FalloffBlendMode::Set,
            inner_radius: 0.0,
            radius: default_falloff_radius(),
            strength: 1.0,
            exponent: 1.0,
            noise_amplitude: 0.0,
            noise_frequency: default_noise_freq(),
            seed: default_seed(),
            clamp_zero_to_one: true,
            group: None,
            source_group: None,
            distance_attrib: None,
        }
    }
}

struct FalloffDistanceQuery {
    trimesh: Option<TriMesh>,
    segments: Vec<(Vec3, Vec3)>,
    points: Vec<Vec3>,
}

impl FalloffDistanceQuery {
    fn build(src: &Geometry, source_group: Option<&str>) -> Result<Self, OpError> {
        let positions = src.positions();
        let mut p_verts: Vec<PVec> = Vec::new();
        let mut tri_indices: Vec<[u32; 3]> = Vec::new();
        let mut segments: Vec<(Vec3, Vec3)> = Vec::new();
        let mut points: Vec<Vec3> = Vec::new();

        if let Some(gname) = source_group {
            let grp = src
                .groups
                .get(gname)
                .ok_or_else(|| OpError::group_not_found(src, gname))?;
            match grp.domain {
                AttributeDomain::Point => {
                    for (pi, &sel) in grp.mask.iter().enumerate() {
                        if sel && pi < positions.len() {
                            points.push(positions[pi]);
                        }
                    }
                }
                AttributeDomain::Primitive => {
                    p_verts.extend(positions.iter().copied().map(to_pvec));
                    for (prim_idx, &sel) in grp.mask.iter().enumerate() {
                        if !sel || prim_idx >= src.prim_count() {
                            continue;
                        }
                        Self::collect_primitive(
                            src,
                            positions,
                            prim_idx,
                            &mut tri_indices,
                            &mut segments,
                            &mut points,
                        );
                    }
                }
                other => {
                    return Err(OpError::InvalidParam {
                        op: "attrib_falloff",
                        param: "source_group",
                        reason: format!(
                            "source_group '{gname}' must be a Point or Primitive group, got {other:?}"
                        ),
                    });
                }
            }
        } else {
            p_verts.extend(positions.iter().copied().map(to_pvec));
            let mut covered_pts = vec![false; positions.len()];
            for prim_idx in 0..src.prim_count() {
                let before_tris = tri_indices.len();
                let before_segs = segments.len();
                Self::collect_primitive(
                    src,
                    positions,
                    prim_idx,
                    &mut tri_indices,
                    &mut segments,
                    &mut points,
                );
                if tri_indices.len() > before_tris || segments.len() > before_segs {
                    for &pt in src.topology.prim_points(prim_idx) {
                        if let Some(slot) = covered_pts.get_mut(pt as usize) {
                            *slot = true;
                        }
                    }
                }
            }
            for (pi, &covered) in covered_pts.iter().enumerate() {
                if !covered {
                    points.push(positions[pi]);
                }
            }
        }

        let trimesh = if !tri_indices.is_empty() {
            Some(
                TriMesh::new(p_verts, tri_indices).map_err(|e| OpError::InvalidParam {
                    op: "attrib_falloff",
                    param: "source",
                    reason: format!("failed to build parry3d TriMesh BVH for source: {e}"),
                })?,
            )
        } else {
            None
        };

        if trimesh.is_none() && segments.is_empty() && points.is_empty() {
            return Err(OpError::InvalidParam {
                op: "attrib_falloff",
                param: "source",
                reason: "semantic source geometry (or source_group) contains no points, curves, or polygons"
                    .to_string(),
            });
        }

        Ok(Self {
            trimesh,
            segments,
            points,
        })
    }

    fn collect_primitive(
        src: &Geometry,
        positions: &[Vec3],
        prim_idx: usize,
        tri_indices: &mut Vec<[u32; 3]>,
        segments: &mut Vec<(Vec3, Vec3)>,
        points: &mut Vec<Vec3>,
    ) {
        let pts = src.topology.prim_points(prim_idx);
        match src.topology.prim_kind(prim_idx) {
            PrimKind::Polygon => {
                if pts.len() >= 3 {
                    let a_pt = pts[0];
                    let pa = positions[a_pt as usize];
                    let mut added = false;
                    for i in 1..(pts.len() - 1) {
                        let b_pt = pts[i];
                        let c_pt = pts[i + 1];
                        let pb = positions[b_pt as usize];
                        let pc = positions[c_pt as usize];
                        if (pb - pa).cross(pc - pa).length_squared() > 1e-12 {
                            tri_indices.push([a_pt, b_pt, c_pt]);
                            added = true;
                        }
                    }
                    if !added {
                        for &pt in pts {
                            points.push(positions[pt as usize]);
                        }
                    }
                } else {
                    for &pt in pts {
                        points.push(positions[pt as usize]);
                    }
                }
            }
            PrimKind::Polyline { closed } => {
                if pts.len() >= 2 {
                    for w in pts.windows(2) {
                        let pa = positions[w[0] as usize];
                        let pb = positions[w[1] as usize];
                        if (pb - pa).length_squared() > 1e-12 {
                            segments.push((pa, pb));
                        } else {
                            points.push(pa);
                        }
                    }
                    if closed && pts.len() >= 3 {
                        let pa = positions[*pts.last().unwrap() as usize];
                        let pb = positions[pts[0] as usize];
                        if (pb - pa).length_squared() > 1e-12 {
                            segments.push((pa, pb));
                        }
                    }
                } else if pts.len() == 1 {
                    points.push(positions[pts[0] as usize]);
                }
            }
            PrimKind::Instance { .. } => {
                for &pt in pts {
                    points.push(positions[pt as usize]);
                }
            }
        }
    }

    #[inline]
    fn nearest_distance(&self, p: Vec3) -> f32 {
        let mut best_sq = f32::INFINITY;
        if let Some(ref tm) = self.trimesh {
            let proj = tm.project_local_point(to_pvec(p), false);
            best_sq = best_sq.min(from_pvec(proj.point).distance_squared(p));
        }
        for &(a, b) in &self.segments {
            let ab = b - a;
            let len_sq = ab.length_squared();
            let closest = if len_sq > 1e-12 {
                let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
                a + ab * t
            } else {
                a
            };
            best_sq = best_sq.min(closest.distance_squared(p));
        }
        for &q in &self.points {
            best_sq = best_sq.min(q.distance_squared(p));
        }
        best_sq.max(0.0).sqrt()
    }
}

pub fn eval_attrib_falloff(
    inputs: &[&Geometry],
    params: &AttribFalloffParams,
) -> Result<Geometry, OpError> {
    if inputs.is_empty() || inputs.len() > 2 {
        return Err(OpError::InputCountMismatch {
            op: "attrib_falloff",
            expected: "1 or 2 (target_geo[, semantic_source_geo])",
            actual: inputs.len(),
        });
    }
    let target = inputs[0];
    let attr_name = params.name.trim();
    if attr_name.is_empty() || attr_name == "P" {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "name",
            reason: "target scalar attribute name must be non-empty and cannot overwrite 'P'"
                .to_string(),
        });
    }
    if !matches!(
        params.domain,
        AttributeDomain::Point | AttributeDomain::Primitive
    ) {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "domain",
            reason: format!(
                "attrib_falloff supports Point or Primitive domain, got {:?}",
                params.domain
            ),
        });
    }
    if !params.radius.is_finite() || params.radius <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "radius",
            reason: format!("radius must be finite and > 0, got {}", params.radius),
        });
    }
    if !params.inner_radius.is_finite()
        || params.inner_radius < 0.0
        || params.inner_radius > params.radius
    {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "inner_radius",
            reason: format!(
                "inner_radius must be in 0.0..=radius ({}), got {}",
                params.radius, params.inner_radius
            ),
        });
    }
    if !params.strength.is_finite() {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "strength",
            reason: "strength must be finite".to_string(),
        });
    }
    let exponent = crate::limits::EvalLimits::require_range_f32(
        "attrib_falloff",
        "exponent",
        params.exponent,
        0.05,
        16.0,
    )?;
    if !params.noise_amplitude.is_finite() || params.noise_amplitude < 0.0 {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "noise_amplitude",
            reason: format!(
                "noise_amplitude must be finite and >= 0, got {}",
                params.noise_amplitude
            ),
        });
    }
    if !params.noise_frequency.is_finite() || params.noise_frequency <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "attrib_falloff",
            param: "noise_frequency",
            reason: format!(
                "noise_frequency must be finite and > 0, got {}",
                params.noise_frequency
            ),
        });
    }
    if let Some(ref dist_name) = params.distance_attrib {
        let dn = dist_name.trim();
        if dn.is_empty() || dn == "P" || dn == attr_name {
            return Err(OpError::InvalidParam {
                op: "attrib_falloff",
                param: "distance_attrib",
                reason: "distance_attrib must be non-empty and distinct from 'P' and 'name'"
                    .to_string(),
            });
        }
    }

    let src_geo = if inputs.len() == 2 {
        inputs[1]
    } else {
        if params.source_group.is_none() {
            return Err(OpError::InvalidParam {
                op: "attrib_falloff",
                param: "source_group",
                reason: "single-input attrib_falloff requires 'source_group' (or provide a 2nd semantic source geometry input)".to_string(),
            });
        }
        target
    };

    let elem_count = match params.domain {
        AttributeDomain::Point => target.point_count(),
        AttributeDomain::Primitive => target.prim_count(),
        _ => unreachable!(),
    };
    if elem_count == 0 {
        return Ok(target.clone());
    }

    let target_mask: Option<Vec<bool>> = if let Some(ref gname) = params.group {
        let grp = target
            .groups
            .get(gname)
            .ok_or_else(|| OpError::group_not_found(target, gname))?;
        if grp.domain != params.domain {
            return Err(OpError::InvalidParam {
                op: "attrib_falloff",
                param: "group",
                reason: format!(
                    "target group '{gname}' is on {:?} domain, expected {:?}",
                    grp.domain, params.domain
                ),
            });
        }
        Some(grp.mask.to_vec())
    } else {
        None
    };

    let prev_vals: Vec<f32> = if let Some(col) = target.get_attrib(params.domain, attr_name) {
        let Some(slice) = col.as_f32() else {
            return Err(OpError::InvalidParam {
                op: "attrib_falloff",
                param: "name",
                reason: format!(
                    "existing attribute '{attr_name}' on {:?} domain has type {:?}, expected F32",
                    params.domain,
                    col.data_type()
                ),
            });
        };
        slice.to_vec()
    } else {
        vec![0.0; elem_count]
    };

    let query = FalloffDistanceQuery::build(src_geo, params.source_group.as_deref())?;
    let positions = target.positions();
    let span = (params.radius - params.inner_radius).max(0.0);

    let mut out_vals = Vec::with_capacity(elem_count);
    let mut dist_vals = params
        .distance_attrib
        .as_ref()
        .map(|_| Vec::with_capacity(elem_count));

    for idx in 0..elem_count {
        let sample_pos = match params.domain {
            AttributeDomain::Point => positions[idx],
            AttributeDomain::Primitive => {
                let pts = target.topology.prim_points(idx);
                if pts.is_empty() {
                    Vec3::ZERO
                } else {
                    let sum: Vec3 = pts.iter().map(|&pi| positions[pi as usize]).sum();
                    sum / (pts.len() as f32)
                }
            }
            _ => unreachable!(),
        };

        let raw_dist = query.nearest_distance(sample_pos);
        if let Some(ref mut dv) = dist_vals {
            dv.push(raw_dist);
        }

        if target_mask.as_ref().is_some_and(|m| !m[idx]) {
            out_vals.push(prev_vals[idx]);
            continue;
        }

        let eff_dist = if params.noise_amplitude > 0.0 && span > 1e-6 {
            let n = crate::noise_measure::sample_fbm_3d(
                sample_pos * params.noise_frequency,
                3,
                params.seed,
            );
            (raw_dist + n * params.noise_amplitude * span).max(0.0)
        } else {
            raw_dist
        };

        let u = if span <= 1e-6 {
            if eff_dist <= params.radius { 0.0 } else { 1.0 }
        } else {
            ((eff_dist - params.inner_radius) / span).clamp(0.0, 1.0)
        };
        let smooth = 1.0 - (u * u * (3.0 - 2.0 * u));
        let shaped = if smooth <= 0.0 {
            0.0
        } else if (exponent - 1.0).abs() <= 1e-6 {
            smooth
        } else {
            libm::powf(smooth, exponent)
        };
        let delta = shaped * params.strength;
        let prev = prev_vals[idx];
        let mut val = match params.mode {
            FalloffBlendMode::Set => delta,
            FalloffBlendMode::Add => prev + delta,
            FalloffBlendMode::Subtract => prev - delta,
            FalloffBlendMode::Max => prev.max(delta),
            FalloffBlendMode::Min => prev.min(delta),
            FalloffBlendMode::Multiply => prev * delta,
        };
        if params.clamp_zero_to_one {
            val = val.clamp(0.0, 1.0);
        }
        out_vals.push(val);
    }

    let mut out = target.clone();
    out.insert_attrib(
        params.domain,
        attr_name.to_string(),
        AttributeColumn::from_f32(out_vals),
    )?;
    if let (Some(dist_name), Some(dv)) = (&params.distance_attrib, dist_vals) {
        out.insert_attrib(
            params.domain,
            dist_name.trim().to_string(),
            AttributeColumn::from_f32(dv),
        )?;
    }
    Ok(out)
}

// ============================================================================
// 6. SURFACE_SAMPLE (Closest-Point Query & Arbitrary Attribute/Group Transfer)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct SampleHit {
    pos: Vec3,
    normal: Vec3,
    dist: f32,
    prim_idx: Option<usize>,
    tri_pts: Option<[usize; 3]>,
    bary: [f32; 3],
}

fn dominant_bary_index(pts: [usize; 3], w: [f32; 3]) -> usize {
    if w[0] >= w[1] && w[0] >= w[2] {
        pts[0]
    } else if w[1] >= w[2] {
        pts[1]
    } else {
        pts[2]
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurfaceSampleParams {
    /// Element domain on the source geometry to query (`point` default, or `primitive` using face centroids).
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    /// Optional source group restricting which elements are sampled.
    #[serde(default)]
    pub group: Option<String>,
    /// Optional target `Primitive` group restricting which target surface triangles/elements can be matched.
    #[serde(default)]
    pub target_group: Option<String>,
    /// Optional cutoff distance in meters; elements farther than `max_distance` count as misses.
    #[serde(default)]
    pub max_distance: Option<f32>,
    /// When `true` on `point` domain, snaps `@P` to `@closest_P + @closest_N * offset`.
    #[serde(default)]
    pub snap_position: bool,
    /// Surface normal offset in meters applied when `snap_position = true`.
    #[serde(default)]
    pub offset: f32,
    /// When `true`, writes sampled target surface normal into `@N`.
    #[serde(default)]
    pub align_normal: bool,
    /// Write closest point coordinates into `@closest_P` (`default = true`).
    #[serde(default = "default_true")]
    pub write_closest_pos: bool,
    /// Write sampled surface normal into `@closest_N` (`default = true`).
    #[serde(default = "default_true")]
    pub write_closest_normal: bool,
    /// Write Euclidean closest distance into `@closest_dist` (`-1.0` on miss; `default = true`).
    #[serde(default = "default_true")]
    pub write_closest_dist: bool,
    /// Write matched target primitive index into `@closest_prim` (`-1` on miss; `default = false`).
    #[serde(default)]
    pub write_closest_prim: bool,
    /// Optional group name created on `domain` marking elements that matched within `max_distance`.
    #[serde(default)]
    pub hit_group: Option<String>,
    /// Target `Point` or `Primitive` attribute names to transfer onto `source` (supports `"*"` for all custom attributes).
    #[serde(default)]
    pub transfer_attribs: Vec<String>,
    /// Target `Primitive` or `Point` group names to transfer onto `source`.
    #[serde(default)]
    pub transfer_groups: Vec<String>,
}

impl Default for SurfaceSampleParams {
    fn default() -> Self {
        Self {
            domain: AttributeDomain::Point,
            group: None,
            target_group: None,
            max_distance: None,
            snap_position: false,
            offset: 0.0,
            align_normal: false,
            write_closest_pos: true,
            write_closest_normal: true,
            write_closest_dist: true,
            write_closest_prim: false,
            hit_group: None,
            transfer_attribs: Vec::new(),
            transfer_groups: Vec::new(),
        }
    }
}

fn apply_transferred_attribs_and_groups(
    out: &mut Geometry,
    target: &Geometry,
    domain: AttributeDomain,
    hits: &[Option<SampleHit>],
    transfer_attribs: &[String],
    transfer_groups: &[String],
) -> Result<(), OpError> {
    let elem_count = hits.len();
    let wildcard = transfer_attribs.iter().any(|s| s.trim() == "*");
    let mut attr_names: Vec<String> = Vec::new();
    if wildcard {
        for k in target.point_attribs.keys() {
            if k != "P" && k != "N" && !attr_names.contains(k) {
                attr_names.push(k.clone());
            }
        }
        for k in target.prim_attribs.keys() {
            if !attr_names.contains(k) {
                attr_names.push(k.clone());
            }
        }
    } else {
        for raw in transfer_attribs {
            let t = raw.trim();
            if !t.is_empty() && !attr_names.iter().any(|x| x == t) {
                attr_names.push(t.to_string());
            }
        }
    }

    for attr_name in attr_names {
        // Prefer matching domain on target, else fall back between Point <-> Primitive.
        let (src_domain, src_col) = match domain {
            AttributeDomain::Primitive => {
                if let Some(c) = target.get_attrib(AttributeDomain::Primitive, &attr_name) {
                    (AttributeDomain::Primitive, c)
                } else if let Some(c) = target.get_attrib(AttributeDomain::Point, &attr_name) {
                    (AttributeDomain::Point, c)
                } else {
                    continue;
                }
            }
            _ => {
                if let Some(c) = target.get_attrib(AttributeDomain::Point, &attr_name) {
                    (AttributeDomain::Point, c)
                } else if let Some(c) = target.get_attrib(AttributeDomain::Primitive, &attr_name) {
                    (AttributeDomain::Primitive, c)
                } else {
                    continue;
                }
            }
        };

        let existing = out.get_attrib(domain, &attr_name);
        let new_col = match src_col {
            AttributeColumn::F32(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_f32)
                    .map_or_else(|| vec![0.0f32; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[pts[0]] * h.bary[0]
                                + src[pts[1]] * h.bary[1]
                                + src[pts[2]] * h.bary[2];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_f32(vals)
            }
            AttributeColumn::I32(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_i32)
                    .map_or_else(|| vec![0i32; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[dominant_bary_index(pts, h.bary)];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_i32(vals)
            }
            AttributeColumn::Bool(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_bool)
                    .map_or_else(|| vec![false; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[dominant_bary_index(pts, h.bary)];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_bool(vals)
            }
            AttributeColumn::Vec2(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_vec2)
                    .map_or_else(|| vec![Vec2::ZERO; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[pts[0]] * h.bary[0]
                                + src[pts[1]] * h.bary[1]
                                + src[pts[2]] * h.bary[2];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_vec2(vals)
            }
            AttributeColumn::Vec3(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_vec3)
                    .map_or_else(|| vec![Vec3::ZERO; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[pts[0]] * h.bary[0]
                                + src[pts[1]] * h.bary[1]
                                + src[pts[2]] * h.bary[2];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_vec3(vals)
            }
            AttributeColumn::Vec4(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_vec4)
                    .map_or_else(|| vec![Vec4::ZERO; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[pts[0]] * h.bary[0]
                                + src[pts[1]] * h.bary[1]
                                + src[pts[2]] * h.bary[2];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_vec4(vals)
            }
            AttributeColumn::Quat(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_quat)
                    .map_or_else(|| vec![Quat::IDENTITY; elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[dominant_bary_index(pts, h.bary)];
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi];
                    }
                }
                AttributeColumn::from_quat(vals)
            }
            AttributeColumn::String(src) => {
                let mut vals = existing
                    .and_then(AttributeColumn::as_strings)
                    .map_or_else(|| vec![String::new(); elem_count], |s| s.to_vec());
                for (i, hit_opt) in hits.iter().enumerate() {
                    let Some(h) = hit_opt else { continue };
                    if src_domain == AttributeDomain::Point {
                        if let Some(pts) = h.tri_pts {
                            vals[i] = src[dominant_bary_index(pts, h.bary)].clone();
                        }
                    } else if let Some(pi) = h.prim_idx
                        && pi < src.len()
                    {
                        vals[i] = src[pi].clone();
                    }
                }
                AttributeColumn::from_strings(vals)
            }
        };
        out.insert_attrib(domain, attr_name, new_col)?;
    }

    for raw_g in transfer_groups {
        let gname = raw_g.trim();
        if gname.is_empty() {
            continue;
        }
        let Some(tgrp) = target.get_group(gname) else {
            continue;
        };
        let mut mask = match out.get_group(gname) {
            Some(existing) if existing.domain == domain => existing.mask.as_ref().clone(),
            _ => vec![false; elem_count],
        };
        for (i, hit_opt) in hits.iter().enumerate() {
            let Some(h) = hit_opt else { continue };
            match tgrp.domain {
                AttributeDomain::Primitive => {
                    if let Some(pi) = h.prim_idx {
                        mask[i] = tgrp.contains(pi);
                    }
                }
                AttributeDomain::Point => {
                    if let Some(pts) = h.tri_pts {
                        mask[i] = tgrp.contains(dominant_bary_index(pts, h.bary));
                    }
                }
                AttributeDomain::Detail => {
                    mask[i] = tgrp.contains(0);
                }
                AttributeDomain::Vertex => {}
            }
        }
        out.insert_group(gname.to_string(), domain, mask)?;
    }

    Ok(())
}

pub fn eval_surface_sample(
    source: &Geometry,
    target: &Geometry,
    params: &SurfaceSampleParams,
) -> Result<Geometry, OpError> {
    if !matches!(
        params.domain,
        AttributeDomain::Point | AttributeDomain::Primitive
    ) {
        return Err(OpError::InvalidParam {
            op: "surface_sample",
            param: "domain",
            reason: "surface_sample supports 'point' or 'primitive' domain".to_string(),
        });
    }
    crate::limits::EvalLimits::require_finite_f32("surface_sample", "offset", params.offset)?;
    if let Some(md) = params.max_distance
        && (!md.is_finite() || md < 0.0)
    {
        return Err(OpError::InvalidParam {
            op: "surface_sample",
            param: "max_distance",
            reason: format!("max_distance must be finite and >= 0, got {md}"),
        });
    }

    let source_mask: Option<Vec<bool>> = match &params.group {
        Some(gname) => {
            let grp = source
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(source, gname))?;
            if grp.domain == params.domain {
                Some(grp.mask.as_ref().clone())
            } else {
                let pt_mask = source
                    .resolve_point_mask(gname)
                    .ok_or_else(|| OpError::group_not_found(source, gname))?;
                Some(match params.domain {
                    AttributeDomain::Point => pt_mask,
                    AttributeDomain::Primitive => (0..source.prim_count())
                        .map(|p| {
                            let pts = source.topology.prim_points(p);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect(),
                    _ => unreachable!(),
                })
            }
        }
        None => None,
    };

    let (target_prim_filter, target_pt_filter): (Option<Vec<bool>>, Option<Vec<bool>>) =
        match &params.target_group {
            Some(tg) => {
                let grp = target
                    .get_group(tg)
                    .ok_or_else(|| OpError::group_not_found(target, tg))?;
                let pt_mask = target
                    .resolve_point_mask(tg)
                    .ok_or_else(|| OpError::group_not_found(target, tg))?;
                let prim_mask = if grp.domain == AttributeDomain::Primitive {
                    grp.mask.as_ref().clone()
                } else {
                    (0..target.prim_count())
                        .map(|p| {
                            let pts = target.topology.prim_points(p);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect()
                };
                (Some(prim_mask), Some(pt_mask))
            }
            None => (None, None),
        };

    // Build target surface query (polygon TriMesh BVH preferred, else polyline segments, else point cloud).
    let target_pos = target.positions();
    let trimesh_opt = build_surface_trimesh(target, target_prim_filter.as_deref()).ok();
    let target_prim_normals = if trimesh_opt.is_some() {
        target.compute_prim_normals()
    } else {
        Vec::new()
    };
    let target_pt_normals = target
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);

    // Fallback segments & points for polyline / point-cloud targets.
    // Never fall back to unfiltered mesh vertices when `target_group` filtered out all mesh primitives!
    let mut fallback_segs: Vec<(usize, usize, usize)> = Vec::new();
    let mut fallback_pts: Vec<usize> = Vec::new();
    if trimesh_opt.is_none() {
        for prim_idx in 0..target.prim_count() {
            if target_prim_filter.as_ref().is_some_and(|m| !m[prim_idx]) {
                continue;
            }
            if let PrimKind::Polyline { closed } = target.topology.prim_kind(prim_idx) {
                let pts = target.topology.prim_points(prim_idx);
                if pts.len() >= 2 {
                    for i in 0..(pts.len() - 1) {
                        fallback_segs.push((pts[i] as usize, pts[i + 1] as usize, prim_idx));
                    }
                    if closed {
                        fallback_segs.push((
                            pts[pts.len() - 1] as usize,
                            pts[0] as usize,
                            prim_idx,
                        ));
                    }
                }
            }
        }
        if fallback_segs.is_empty() && target.prim_count() == 0 {
            fallback_pts = (0..target.point_count())
                .filter(|&pi| {
                    target_pos[pi].is_finite() && target_pt_filter.as_ref().is_none_or(|m| m[pi])
                })
                .collect();
        }
    }

    // If no `target_group` was supplied and target itself has zero sampleable elements, report an error.
    // If a valid `target_group` selected 0 elements, treat all queries as clean misses (hit_group=false, dist=-1).
    let empty_target_selection =
        trimesh_opt.is_none() && fallback_segs.is_empty() && fallback_pts.is_empty();
    if empty_target_selection && params.target_group.is_none() {
        return Err(OpError::InvalidParam {
            op: "surface_sample",
            param: "inputs",
            reason: "target geometry contains no sampleable polygons, polylines, or points"
                .to_string(),
        });
    }

    let seg_bvh = if trimesh_opt.is_none() && !fallback_segs.is_empty() {
        let items: Vec<(usize, Vec3, Vec3)> = fallback_segs
            .iter()
            .enumerate()
            .filter_map(|(si, &(ia, ib, _))| {
                let a = target_pos[ia];
                let b = target_pos[ib];
                (a.is_finite() && b.is_finite()).then_some((si, a.min(b), a.max(b)))
            })
            .collect();
        Some(SimpleBvh::build(&items))
    } else {
        None
    };
    let pt_bvh = if trimesh_opt.is_none() && fallback_segs.is_empty() && !fallback_pts.is_empty() {
        let items: Vec<(usize, Vec3, Vec3)> = fallback_pts
            .iter()
            .copied()
            .map(|pi| (pi, target_pos[pi], target_pos[pi]))
            .collect();
        Some(SimpleBvh::build(&items))
    } else {
        None
    };

    let elem_count = source.domain_len(params.domain);
    let src_pos = source.positions();
    let query_pts: Vec<Vec3> = match params.domain {
        AttributeDomain::Point => src_pos.to_vec(),
        AttributeDomain::Primitive => (0..source.prim_count())
            .map(|p| {
                let pts = source.topology.prim_points(p);
                if pts.is_empty() {
                    Vec3::ZERO
                } else {
                    pts.iter().map(|&i| src_pos[i as usize]).sum::<Vec3>() / pts.len() as f32
                }
            })
            .collect(),
        _ => unreachable!(),
    };

    let max_d = params.max_distance.unwrap_or(f32::INFINITY);

    let eval_one = |idx: usize| -> Option<SampleHit> {
        if source_mask.as_ref().is_some_and(|m| !m[idx]) {
            return None;
        }
        let q = query_pts[idx];
        if !q.is_finite() {
            return None;
        }
        if let Some((trimesh, tri_meta)) = &trimesh_opt {
            let (proj, (tri_id, _loc)) =
                trimesh.project_local_point_and_get_location(to_pvec(q), false);
            let cp = from_pvec(proj.point);
            let dist = q.distance(cp);
            if dist > max_d {
                return None;
            }
            let tm = &tri_meta[tri_id as usize];
            let a = target_pos[tm.pts[0] as usize];
            let b = target_pos[tm.pts[1] as usize];
            let c = target_pos[tm.pts[2] as usize];
            let w = barycentric_coords(cp, a, b, c);
            let mut n = if let Some(pns) = target_pt_normals {
                (pns[tm.pts[0] as usize] * w[0]
                    + pns[tm.pts[1] as usize] * w[1]
                    + pns[tm.pts[2] as usize] * w[2])
                    .normalize_or_zero()
            } else {
                Vec3::ZERO
            };
            if n == Vec3::ZERO {
                n = target_prim_normals
                    .get(tm.prim_idx)
                    .copied()
                    .unwrap_or(Vec3::Y)
                    .normalize_or_zero();
            }
            if n == Vec3::ZERO {
                n = (b - a).cross(c - a).normalize_or_zero();
            }
            if n == Vec3::ZERO {
                n = Vec3::Y;
            }
            Some(SampleHit {
                pos: cp,
                normal: n,
                dist,
                prim_idx: Some(tm.prim_idx),
                tri_pts: Some([tm.pts[0] as usize, tm.pts[1] as usize, tm.pts[2] as usize]),
                bary: w,
            })
        } else if let Some(bvh) = &seg_bvh {
            let mut best_d2 = max_d * max_d;
            let mut best: Option<SampleHit> = None;
            bvh.query_nearest(q, &mut best_d2, |si, cur_best_d2| {
                let (ia, ib, pi) = fallback_segs[si];
                let a = target_pos[ia];
                let b = target_pos[ib];
                let ab = b - a;
                let denom = ab.length_squared();
                let t = if denom > 1e-12 {
                    ((q - a).dot(ab) / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cp = a + ab * t;
                let d2 = q.distance_squared(cp);
                if d2 <= *cur_best_d2 {
                    *cur_best_d2 = d2;
                    let n = target_pt_normals
                        .map(|pns| (pns[ia] * (1.0 - t) + pns[ib] * t).normalize_or_zero())
                        .filter(|v| *v != Vec3::ZERO)
                        .unwrap_or(Vec3::Y);
                    best = Some(SampleHit {
                        pos: cp,
                        normal: n,
                        dist: d2.sqrt(),
                        prim_idx: Some(pi),
                        tri_pts: Some([ia, ib, ib]),
                        bary: [1.0 - t, t, 0.0],
                    });
                }
            });
            best
        } else if let Some(bvh) = &pt_bvh {
            let mut best_d2 = max_d * max_d;
            let mut best: Option<SampleHit> = None;
            bvh.query_nearest(q, &mut best_d2, |pi, cur_best_d2| {
                let p = target_pos[pi];
                let d2 = q.distance_squared(p);
                if d2 <= *cur_best_d2 {
                    *cur_best_d2 = d2;
                    let n = target_pt_normals
                        .and_then(|pns| pns.get(pi).copied())
                        .filter(|v| *v != Vec3::ZERO)
                        .unwrap_or(Vec3::Y);
                    best = Some(SampleHit {
                        pos: p,
                        normal: n,
                        dist: d2.sqrt(),
                        prim_idx: None,
                        tri_pts: Some([pi, pi, pi]),
                        bary: [1.0, 0.0, 0.0],
                    });
                }
            });
            best
        } else {
            None
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let hits: Vec<Option<SampleHit>> = if elem_count >= 512 {
        (0..elem_count).into_par_iter().map(eval_one).collect()
    } else {
        (0..elem_count).map(eval_one).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let hits: Vec<Option<SampleHit>> = (0..elem_count).map(eval_one).collect();

    let mut out = source.clone();

    if params.snap_position && params.domain == AttributeDomain::Point {
        let pos_mut = out.positions_mut();
        for (i, hit_opt) in hits.iter().enumerate() {
            if let Some(h) = hit_opt {
                pos_mut[i] = h.pos + h.normal * params.offset;
            }
        }
    }

    if params.align_normal {
        let mut norms = out
            .get_attrib(params.domain, "N")
            .and_then(AttributeColumn::as_vec3)
            .map_or_else(|| vec![Vec3::Y; elem_count], |s| s.to_vec());
        for (i, hit_opt) in hits.iter().enumerate() {
            if let Some(h) = hit_opt {
                norms[i] = h.normal;
            }
        }
        out.insert_attrib(params.domain, "N", AttributeColumn::from_vec3(norms))?;
    }

    if params.write_closest_pos {
        let cpos: Vec<Vec3> = hits
            .iter()
            .enumerate()
            .map(|(i, h)| h.map_or(query_pts[i], |hit| hit.pos))
            .collect();
        out.insert_attrib(params.domain, "closest_P", AttributeColumn::from_vec3(cpos))?;
    }
    if params.write_closest_normal {
        let cnorm: Vec<Vec3> = hits
            .iter()
            .map(|h| h.map_or(Vec3::Y, |hit| hit.normal))
            .collect();
        out.insert_attrib(
            params.domain,
            "closest_N",
            AttributeColumn::from_vec3(cnorm),
        )?;
    }
    if params.write_closest_dist {
        let cdist: Vec<f32> = hits
            .iter()
            .map(|h| h.map_or(-1.0, |hit| hit.dist))
            .collect();
        out.insert_attrib(
            params.domain,
            "closest_dist",
            AttributeColumn::from_f32(cdist),
        )?;
    }
    if params.write_closest_prim {
        let cprim: Vec<i32> = hits
            .iter()
            .map(|h| h.and_then(|hit| hit.prim_idx).map_or(-1, |pi| pi as i32))
            .collect();
        out.insert_attrib(
            params.domain,
            "closest_prim",
            AttributeColumn::from_i32(cprim),
        )?;
    }
    if let Some(hg) = params
        .hit_group
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mask: Vec<bool> = hits.iter().map(Option::is_some).collect();
        out.insert_group(hg.to_string(), params.domain, mask)?;
    }

    if !params.transfer_attribs.is_empty() || !params.transfer_groups.is_empty() {
        apply_transferred_attribs_and_groups(
            &mut out,
            target,
            params.domain,
            &hits,
            &params.transfer_attribs,
            &params.transfer_groups,
        )?;
    }

    Ok(out)
}
