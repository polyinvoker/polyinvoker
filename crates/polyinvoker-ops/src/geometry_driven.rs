//! Geometry-driven modeling operators:
//! - `#51 segment_regions` (`connectivity` / `planar_regions`): connected-component & coplanar region clustering with 2D OBB frames
//! - `#52 extract_curves` (`boundary_curves` / `feature_edges`): ordered polyline extraction from mesh boundaries, borders, creases, and plane sections
//! - `#53 orient_frame` (`polyframe` / `local_frame`): deterministic orthonormal frames + curve straight-run & corner analysis
//! - `#54 offset_curve` (`inset_curve` / `poly_offset_2d`): Clipper2-backed (via `manifold-rust::cross_section`) coplanar 2D offset & 2D boolean clipping

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use glam::{Mat3, Quat, Vec2, Vec3};
use manifold_rust::cross_section::CrossSection;
use manifold_rust::linalg::Vec2 as MVec2;
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, PrimKind, Topology, normalize_quat_safe,
    orient_from_normal_and_up,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

fn default_true() -> bool {
    true
}

/// Canonical right-handed orthonormal basis `(u, n, v)` with `u × n = v` (`+Y = n`, `+X = u`, `+Z = v`).
pub fn canonical_plane_basis(normal: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = {
        let l = normal.length();
        if l > 1e-10 { normal / l } else { Vec3::Y }
    };
    let ref_axis = if n.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::NEG_Z
    };
    let u = ref_axis.cross(n).normalize_or_zero();
    let u = if u == Vec3::ZERO { Vec3::X } else { u };
    let v = u.cross(n).normalize_or_zero();
    (u, n, v)
}

/// 2D convex hull via Andrew's monotone chain (CCW, deterministic).
fn convex_hull_2d(pts: &[Vec2]) -> Vec<Vec2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    sorted.dedup_by(|a, b| (*a - *b).length_squared() <= 1e-14);
    if sorted.len() <= 2 {
        return sorted;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f64 {
        (a.x as f64 - o.x as f64) * (b.y as f64 - o.y as f64)
            - (a.y as f64 - o.y as f64) * (b.x as f64 - o.x as f64)
    };
    let mut lower: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1e-12
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1e-12
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Result of fitting a planar right-handed OBB frame (`+X = u`, `+Y = normal`, `+Z = v`, `u × n = v`).
#[derive(Debug, Clone, Copy)]
pub struct PlanarObbFrame {
    pub centroid: Vec3,
    pub normal: Vec3,
    pub u_axis: Vec3,
    pub v_axis: Vec3,
    pub u_len: f32,
    pub v_len: f32,
    pub thickness: f32,
    pub orient: Quat,
}

/// Fits a deterministic minimum-area 2D oriented bounding box on a planar point set.
///
/// The returned frame strictly satisfies PolyInvoker's canonical right-handed convention:
/// local `+Y = normal`, local `+X = u_axis` (`u_len >= v_len`), local `+Z = v_axis = u_axis × normal`.
pub fn fit_planar_frame_obb(points: &[Vec3], normal_hint: Vec3) -> PlanarObbFrame {
    let (e1, n, e2) = canonical_plane_basis(normal_hint);
    if points.is_empty() {
        let orient = normalize_quat_safe(Quat::from_mat3(&Mat3::from_cols(e1, n, e2)));
        return PlanarObbFrame {
            centroid: Vec3::ZERO,
            normal: n,
            u_axis: e1,
            v_axis: e2,
            u_len: 0.0,
            v_len: 0.0,
            thickness: 0.0,
            orient,
        };
    }

    let mut min_n = f32::INFINITY;
    let mut max_n = f32::NEG_INFINITY;
    let mut pts_2d: Vec<Vec2> = Vec::with_capacity(points.len());
    for &p in points {
        let dn = p.dot(n);
        min_n = min_n.min(dn);
        max_n = max_n.max(dn);
        pts_2d.push(Vec2::new(p.dot(e1), p.dot(e2)));
    }
    let thickness = (max_n - min_n).max(0.0);
    let mid_n = 0.5 * (min_n + max_n);

    let hull = convex_hull_2d(&pts_2d);
    let mut best_area = f64::INFINITY;
    let mut best_angle = 0.0f64;
    let mut best_min_u = 0.0f64;
    let mut best_max_u = 0.0f64;
    let mut best_min_v = 0.0f64;
    let mut best_max_v = 0.0f64;

    let mut eval_angle = |ang: f64| {
        let (sa, ca) = libm::sincos(ang);
        let mut lo_u = f64::INFINITY;
        let mut hi_u = f64::NEG_INFINITY;
        let mut lo_v = f64::INFINITY;
        let mut hi_v = f64::NEG_INFINITY;
        for &p in &hull {
            let px = p.x as f64;
            let py = p.y as f64;
            let u = px * ca + py * sa;
            let v = -px * sa + py * ca;
            lo_u = lo_u.min(u);
            hi_u = hi_u.max(u);
            lo_v = lo_v.min(v);
            hi_v = hi_v.max(v);
        }
        let du = (hi_u - lo_u).max(0.0);
        let dv = (hi_v - lo_v).max(0.0);
        let area = du * dv;
        // Prefer world-aligned 0° on exact area ties (important for axis-aligned rectangles!).
        if area + 1e-10 < best_area {
            best_area = area;
            best_angle = ang;
            best_min_u = lo_u;
            best_max_u = hi_u;
            best_min_v = lo_v;
            best_max_v = hi_v;
        }
    };

    // Always test canonical 0° first so axis-aligned rectangles snap cleanly to world axes!
    eval_angle(0.0);
    if hull.len() >= 2 {
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let d = b - a;
            if d.length_squared() > 1e-12 {
                let ang = libm::atan2(d.y as f64, d.x as f64);
                eval_angle(ang);
            }
        }
    }

    let (sa, ca) = libm::sincos(best_angle);
    let mut u_axis = (e1 * ca as f32 + e2 * sa as f32).normalize_or_zero();
    let mut v_axis = (-e1 * sa as f32 + e2 * ca as f32).normalize_or_zero();
    let mut u_len = (best_max_u - best_min_u).max(0.0) as f32;
    let mut v_len = (best_max_v - best_min_v).max(0.0) as f32;
    let mut c_u = 0.5 * (best_min_u + best_max_u) as f32;
    let mut c_v = 0.5 * (best_min_v + best_max_v) as f32;

    // Ensure `u_axis` spans the longer dimension (`u_len >= v_len`), rotating by +90° in-plane if needed.
    if v_len > u_len + 1e-5 {
        let old_u = u_axis;
        let old_v = v_axis;
        u_axis = old_v;
        v_axis = -old_u;
        std::mem::swap(&mut u_len, &mut v_len);
        let old_cu = c_u;
        c_u = c_v;
        c_v = -old_cu;
    }

    // Break 180° in-plane sign ambiguity deterministically (prefer horizontal/world-aligned `+u`).
    let pref = if n.y.abs() < 0.85 {
        // On vertical/tilted side walls, prefer horizontal `+u` perpendicular to world Y,
        // or world `+Y` if the longer side is vertical.
        let horiz = Vec3::Y.cross(n).normalize_or_zero();
        if u_axis.dot(horiz).abs() >= u_axis.dot(Vec3::Y).abs() {
            horiz
        } else {
            Vec3::Y
        }
    } else {
        Vec3::X
    };
    let sign_dot = u_axis.dot(pref);
    let flip = if sign_dot.abs() > 1e-4 {
        sign_dot < 0.0
    } else if u_axis.x.abs() > 1e-4 {
        u_axis.x < 0.0
    } else if u_axis.z.abs() > 1e-4 {
        u_axis.z < 0.0
    } else {
        u_axis.y < 0.0
    };
    if flip {
        u_axis = -u_axis;
        v_axis = -v_axis;
        c_u = -c_u;
        c_v = -c_v;
    }

    // Enforce right-handed `u × n = v` so `Mat3::from_cols(u, n, v)` has determinant `+1`.
    let right_v = u_axis.cross(n).normalize_or_zero();
    let v_sign = if right_v.dot(v_axis) < 0.0 { -1.0 } else { 1.0 };
    v_axis = right_v;
    c_v *= v_sign;

    let centroid = n * mid_n + u_axis * c_u + v_axis * c_v;
    let orient = normalize_quat_safe(Quat::from_mat3(&Mat3::from_cols(u_axis, n, v_axis)));

    PlanarObbFrame {
        centroid,
        normal: n,
        u_axis,
        v_axis,
        u_len,
        v_len,
        thickness,
        orient,
    }
}

// ============================================================================
// 1. SEGMENT_REGIONS (Connected Shells & Coplanar Planar Patch Segmentation)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SegmentRegionsMode {
    /// Cluster edge-adjacent coplanar polygon faces into flat usable regions with 2D OBB frames.
    #[default]
    Planar,
    /// Cluster edge/vertex-connected shells into distinct parts (`@part_id`).
    Connected,
}

fn default_planar_angle_deg() -> f32 {
    5.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SegmentRegionsParams {
    #[serde(default)]
    pub mode: SegmentRegionsMode,
    /// Maximum dihedral angle (degrees) between adjacent faces in the same planar region (`default = 5.0`).
    #[serde(default = "default_planar_angle_deg")]
    pub angle_threshold_deg: f32,
    /// Maximum cumulative normal deviation (degrees) from a planar region's seed face (prevents curved surfaces from drifting into one patch; defaults to `angle_threshold_deg * 1.5`).
    #[serde(default)]
    pub max_plane_deviation_deg: Option<f32>,
    /// Prevent planar regions from crossing `@material` boundaries (`default = true`).
    #[serde(default = "default_true")]
    pub respect_material_seams: bool,
    /// Optional `Primitive` group restricting which faces participate in segmentation.
    #[serde(default)]
    pub group: Option<String>,
    /// Minimum surface area in `m^2` for a region to receive a valid non-negative ID (`default = 0.0`).
    #[serde(default)]
    pub min_area: f32,
    /// Optional override for the integer region ID attribute name (defaults to `"region_id"` in `planar` mode and `"part_id"` in `connected` mode).
    #[serde(default)]
    pub attrib_name: Option<String>,
    /// When `true`, emits a point cloud with 1 oriented center point per valid region (carrying `@P`, `@N`, `@orient`, `@region_size`, `@region_area`, `@region_id`) ready for `copy_to_points`.
    #[serde(default)]
    pub emit_centers: bool,
}

impl Default for SegmentRegionsParams {
    fn default() -> Self {
        Self {
            mode: SegmentRegionsMode::Planar,
            angle_threshold_deg: default_planar_angle_deg(),
            max_plane_deviation_deg: None,
            respect_material_seams: true,
            group: None,
            min_area: 0.0,
            attrib_name: None,
            emit_centers: false,
        }
    }
}

fn polygon_area_and_normal(positions: &[Vec3], pts: &[u32]) -> (f32, Vec3) {
    if pts.len() < 3 {
        return (0.0, Vec3::Y);
    }
    let origin = positions[pts[0] as usize];
    let mut sum = Vec3::ZERO;
    for i in 1..(pts.len() - 1) {
        let a = positions[pts[i] as usize] - origin;
        let b = positions[pts[i + 1] as usize] - origin;
        sum += a.cross(b);
    }
    let len = sum.length();
    if len <= 1e-12 {
        (0.0, Vec3::Y)
    } else {
        (0.5 * len, sum / len)
    }
}

pub fn eval_segment_regions(
    input: &Geometry,
    params: &SegmentRegionsParams,
) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_f32(
        "segment_regions",
        "angle_threshold_deg",
        params.angle_threshold_deg,
    )?;
    if params.angle_threshold_deg < 0.0 || params.angle_threshold_deg > 180.0 {
        return Err(OpError::InvalidParam {
            op: "segment_regions",
            param: "angle_threshold_deg",
            reason: "angle_threshold_deg must be in [0, 180]".to_string(),
        });
    }
    crate::limits::EvalLimits::require_finite_f32("segment_regions", "min_area", params.min_area)?;
    if params.min_area < 0.0 {
        return Err(OpError::InvalidParam {
            op: "segment_regions",
            param: "min_area",
            reason: "min_area must be >= 0".to_string(),
        });
    }

    let prim_count = input.prim_count();
    let id_attr = params
        .attrib_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(match params.mode {
            SegmentRegionsMode::Planar => "region_id",
            SegmentRegionsMode::Connected => "part_id",
        })
        .to_string();

    let prim_filter: Option<Vec<bool>> = match &params.group {
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            if grp.domain == AttributeDomain::Primitive {
                Some(grp.mask.as_ref().clone())
            } else {
                let pt_mask = input
                    .resolve_point_mask(gname)
                    .ok_or_else(|| OpError::group_not_found(input, gname))?;
                Some(
                    (0..prim_count)
                        .map(|p| {
                            let pts = input.topology.prim_points(p);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect(),
                )
            }
        }
        None => None,
    };

    let positions = input.positions();
    let mats = input
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings);

    let mut active_prims: Vec<usize> = Vec::new();
    let mut face_areas = vec![0.0f32; prim_count];
    let mut face_normals = vec![Vec3::Y; prim_count];
    let mut is_active = vec![false; prim_count];

    for p in 0..prim_count {
        if input.topology.prim_kind(p) != PrimKind::Polygon {
            continue;
        }
        if prim_filter.as_ref().is_some_and(|m| !m[p]) {
            continue;
        }
        let pts = input.topology.prim_points(p);
        if pts.len() < 3 {
            continue;
        }
        let (area, n) = polygon_area_and_normal(positions, pts);
        face_areas[p] = area;
        face_normals[p] = n;
        is_active[p] = true;
        active_prims.push(p);
    }

    // Build adjacency: edge-adjacency for Planar (and Connected), plus shared-vertex for Connected.
    let mut edge_to_prims: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let mut pt_to_prims: HashMap<u32, Vec<usize>> = HashMap::new();
    for &p in &active_prims {
        let pts = input.topology.prim_points(p);
        let k = pts.len();
        for i in 0..k {
            let u = pts[i];
            let v = pts[(i + 1) % k];
            let key = if u < v { (u, v) } else { (v, u) };
            edge_to_prims.entry(key).or_default().push(p);
            if params.mode == SegmentRegionsMode::Connected {
                pt_to_prims.entry(u).or_default().push(p);
            }
        }
    }

    let cos_step = libm::cosf(params.angle_threshold_deg.to_radians());
    let max_dev_deg = params
        .max_plane_deviation_deg
        .unwrap_or_else(|| (params.angle_threshold_deg * 1.5).min(180.0));
    let cos_seed = libm::cosf(max_dev_deg.to_radians());

    // Deterministic BFS clustering ordered by prim index
    let mut visited = vec![false; prim_count];
    let mut raw_clusters: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();

    for &seed in &active_prims {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        queue.clear();
        queue.push_back(seed);
        let seed_n = face_normals[seed];
        let seed_mat = mats.and_then(|m| m.get(seed)).map(String::as_str);
        let mut cluster = Vec::new();

        while let Some(cur) = queue.pop_front() {
            cluster.push(cur);
            let cur_n = face_normals[cur];
            let pts = input.topology.prim_points(cur);
            let k = pts.len();
            if params.mode == SegmentRegionsMode::Planar {
                for i in 0..k {
                    let u = pts[i];
                    let v = pts[(i + 1) % k];
                    let key = if u < v { (u, v) } else { (v, u) };
                    if let Some(nbrs) = edge_to_prims.get(&key) {
                        for &nb in nbrs {
                            if visited[nb] || !is_active[nb] {
                                continue;
                            }
                            if params.respect_material_seams {
                                let nb_mat = mats.and_then(|m| m.get(nb)).map(String::as_str);
                                if nb_mat != seed_mat {
                                    continue;
                                }
                            }
                            let nb_n = face_normals[nb];
                            if cur_n.dot(nb_n) >= cos_step && seed_n.dot(nb_n) >= cos_seed {
                                visited[nb] = true;
                                queue.push_back(nb);
                            }
                        }
                    }
                }
            } else {
                for &u in pts {
                    if let Some(nbrs) = pt_to_prims.get(&u) {
                        for &nb in nbrs {
                            if !visited[nb] && is_active[nb] {
                                visited[nb] = true;
                                queue.push_back(nb);
                            }
                        }
                    }
                }
            }
        }
        raw_clusters.push(cluster);
    }

    // Compute per-cluster metrics, filter by `min_area`, and sort deterministically by descending area
    // (tie-breaking on lowest prim index so IDs are 100% reproducible across native and wasm32).
    struct ClusterInfo {
        prims: Vec<usize>,
        min_prim: usize,
        area: f32,
        frame: PlanarObbFrame,
        aabb_size: Vec3,
        aabb_centroid: Vec3,
    }

    let mut clusters: Vec<ClusterInfo> = Vec::new();
    for mut prims in raw_clusters {
        prims.sort_unstable();
        let min_prim = prims[0];
        let mut total_area = 0.0f32;
        let mut weighted_n = Vec3::ZERO;
        let mut uniq_pts: BTreeSet<u32> = BTreeSet::new();
        for &p in &prims {
            let a = face_areas[p];
            total_area += a;
            weighted_n += face_normals[p] * a.max(1e-12);
            for &pt in input.topology.prim_points(p) {
                uniq_pts.insert(pt);
            }
        }
        if total_area + 1e-12 < params.min_area {
            continue;
        }
        let cluster_pts: Vec<Vec3> = uniq_pts.iter().map(|&pi| positions[pi as usize]).collect();
        let n_avg = weighted_n.normalize_or_zero();
        let frame = fit_planar_frame_obb(
            &cluster_pts,
            if n_avg == Vec3::ZERO { Vec3::Y } else { n_avg },
        );
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &pt in &cluster_pts {
            lo = lo.min(pt);
            hi = hi.max(pt);
        }
        let (aabb_size, aabb_centroid) = if lo.is_finite() && hi.is_finite() {
            (hi - lo, (lo + hi) * 0.5)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        clusters.push(ClusterInfo {
            prims,
            min_prim,
            area: total_area,
            frame,
            aabb_size,
            aabb_centroid,
        });
    }

    clusters.sort_by(|a, b| {
        let qa = (a.area * 1e5).round() as i64;
        let qb = (b.area * 1e5).round() as i64;
        qb.cmp(&qa).then_with(|| a.min_prim.cmp(&b.min_prim))
    });

    if params.emit_centers {
        let count = clusters.len();
        let mut pts = Vec::with_capacity(count);
        let mut norms = Vec::with_capacity(count);
        let mut orients = Vec::with_capacity(count);
        let mut ids = Vec::with_capacity(count);
        let mut areas = Vec::with_capacity(count);
        let mut sizes = Vec::with_capacity(count);
        let mut u_lens = Vec::with_capacity(count);
        let mut v_lens = Vec::with_capacity(count);
        let mut aspects = Vec::with_capacity(count);
        let mut u_axes = Vec::with_capacity(count);
        let mut v_axes = Vec::with_capacity(count);

        for (cid, cl) in clusters.iter().enumerate() {
            let pos = if params.mode == SegmentRegionsMode::Planar {
                cl.frame.centroid
            } else {
                cl.aabb_centroid
            };
            let sz = if params.mode == SegmentRegionsMode::Planar {
                Vec3::new(cl.frame.u_len, cl.frame.thickness, cl.frame.v_len)
            } else {
                cl.aabb_size
            };
            let aspect = if cl.frame.v_len > 1e-6 {
                cl.frame.u_len / cl.frame.v_len
            } else {
                1.0
            };
            pts.push(pos);
            norms.push(cl.frame.normal);
            orients.push(cl.frame.orient);
            ids.push(cid as i32);
            areas.push(cl.area);
            sizes.push(sz);
            u_lens.push(cl.frame.u_len);
            v_lens.push(cl.frame.v_len);
            aspects.push(aspect);
            u_axes.push(cl.frame.u_axis);
            v_axes.push(cl.frame.v_axis);
        }

        let mut out = Geometry::with_points(pts);
        out.insert_attrib(
            AttributeDomain::Point,
            "N",
            AttributeColumn::from_vec3(norms),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "orient",
            AttributeColumn::from_quat(orients),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            id_attr,
            AttributeColumn::from_i32(ids),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_area",
            AttributeColumn::from_f32(areas),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_size",
            AttributeColumn::from_vec3(sizes),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_u_len",
            AttributeColumn::from_f32(u_lens),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_v_len",
            AttributeColumn::from_f32(v_lens),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_aspect",
            AttributeColumn::from_f32(aspects),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_u",
            AttributeColumn::from_vec3(u_axes),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "region_v",
            AttributeColumn::from_vec3(v_axes),
        )?;
        out.insert_attrib(
            AttributeDomain::Detail,
            match params.mode {
                SegmentRegionsMode::Planar => "region_count",
                SegmentRegionsMode::Connected => "part_count",
            },
            AttributeColumn::from_i32(vec![count as i32]),
        )?;
        out.validate()?;
        return Ok(out);
    }

    let mut out = input.clone();
    let mut prim_ids = vec![-1i32; prim_count];
    let mut prim_areas = vec![0.0f32; prim_count];
    let mut prim_normals = vec![Vec3::Y; prim_count];
    let mut prim_centroids = vec![Vec3::ZERO; prim_count];
    let mut prim_sizes = vec![Vec3::ZERO; prim_count];
    let mut prim_u_lens = vec![0.0f32; prim_count];
    let mut prim_v_lens = vec![0.0f32; prim_count];
    let mut prim_aspects = vec![1.0f32; prim_count];
    let mut prim_orients = vec![Quat::IDENTITY; prim_count];
    let mut prim_u_axes = vec![Vec3::X; prim_count];
    let mut prim_v_axes = vec![Vec3::Z; prim_count];

    for (cid, cl) in clusters.iter().enumerate() {
        let aspect = if cl.frame.v_len > 1e-6 {
            cl.frame.u_len / cl.frame.v_len
        } else {
            1.0
        };
        let sz = if params.mode == SegmentRegionsMode::Planar {
            Vec3::new(cl.frame.u_len, cl.frame.thickness, cl.frame.v_len)
        } else {
            cl.aabb_size
        };
        let ctr = if params.mode == SegmentRegionsMode::Planar {
            cl.frame.centroid
        } else {
            cl.aabb_centroid
        };
        for &p in &cl.prims {
            prim_ids[p] = cid as i32;
            prim_areas[p] = cl.area;
            prim_normals[p] = cl.frame.normal;
            prim_centroids[p] = ctr;
            prim_sizes[p] = sz;
            prim_u_lens[p] = cl.frame.u_len;
            prim_v_lens[p] = cl.frame.v_len;
            prim_aspects[p] = aspect;
            prim_orients[p] = cl.frame.orient;
            prim_u_axes[p] = cl.frame.u_axis;
            prim_v_axes[p] = cl.frame.v_axis;
        }
    }

    out.insert_attrib(
        AttributeDomain::Primitive,
        id_attr,
        AttributeColumn::from_i32(prim_ids),
    )?;
    if params.mode == SegmentRegionsMode::Planar {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_area",
            AttributeColumn::from_f32(prim_areas),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_normal",
            AttributeColumn::from_vec3(prim_normals),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_centroid",
            AttributeColumn::from_vec3(prim_centroids),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_size",
            AttributeColumn::from_vec3(prim_sizes),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_u_len",
            AttributeColumn::from_f32(prim_u_lens),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_v_len",
            AttributeColumn::from_f32(prim_v_lens),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_aspect",
            AttributeColumn::from_f32(prim_aspects),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_orient",
            AttributeColumn::from_quat(prim_orients),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_u",
            AttributeColumn::from_vec3(prim_u_axes),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_v",
            AttributeColumn::from_vec3(prim_v_axes),
        )?;
        out.insert_attrib(
            AttributeDomain::Detail,
            "region_count",
            AttributeColumn::from_i32(vec![clusters.len() as i32]),
        )?;
    } else {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "part_area",
            AttributeColumn::from_f32(prim_areas),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "part_centroid",
            AttributeColumn::from_vec3(prim_centroids),
        )?;
        out.insert_attrib(
            AttributeDomain::Primitive,
            "part_size",
            AttributeColumn::from_vec3(prim_sizes),
        )?;
        out.insert_attrib(
            AttributeDomain::Detail,
            "part_count",
            AttributeColumn::from_i32(vec![clusters.len() as i32]),
        )?;
    }
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 2. EXTRACT_CURVES (Boundary Loops, Group/Region Borders, Creases & Sections)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExtractCurvesMode {
    /// Open boundary edges (edges incident to exactly 1 polygon face).
    #[default]
    Boundary,
    /// Outer/hole boundary contours of a selected `Primitive` `group`.
    GroupBorder,
    /// Edges separating faces with different `@material` values.
    MaterialSeam,
    /// Directed outer/hole boundary contours of each distinct integer/string `attrib` region (default `@region_id >= 0`).
    RegionBorder,
    /// Sharp dihedral crease edges (`angle >= angle_threshold_deg`).
    Crease,
    /// Exact planar cross-section contour slicing the mesh at `(plane_origin, plane_normal)`.
    Section,
}

fn default_crease_angle() -> f32 {
    35.0
}

fn default_plane_origin() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_plane_normal() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_simplify_collinear_deg() -> f32 {
    0.5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExtractCurvesParams {
    #[serde(default)]
    pub mode: ExtractCurvesMode,
    /// Primitive group name (required for `group_border`; optional face filter for other modes).
    #[serde(default)]
    pub group: Option<String>,
    /// Primitive attribute name for `region_border` mode (defaults to `"region_id"`).
    #[serde(default)]
    pub attrib: Option<String>,
    /// Minimum dihedral angle in degrees for `crease` mode (`default = 35.0`).
    #[serde(default = "default_crease_angle")]
    pub angle_threshold_deg: f32,
    /// Section plane origin for `section` mode.
    #[serde(default = "default_plane_origin")]
    pub plane_origin: [f32; 3],
    /// Section plane normal for `section` mode.
    #[serde(default = "default_plane_normal")]
    pub plane_normal: [f32; 3],
    /// Discard extracted polylines shorter than `min_length` meters (`default = 0.0`).
    #[serde(default)]
    pub min_length: f32,
    /// Merge consecutive nearly collinear curve segments within this angle tolerance in degrees (`default = 0.5`; set `0.0` to keep all mesh vertices).
    #[serde(default = "default_simplify_collinear_deg")]
    pub simplify_collinear_deg: f32,
}

impl Default for ExtractCurvesParams {
    fn default() -> Self {
        Self {
            mode: ExtractCurvesMode::Boundary,
            group: None,
            attrib: None,
            angle_threshold_deg: default_crease_angle(),
            plane_origin: default_plane_origin(),
            plane_normal: default_plane_normal(),
            min_length: 0.0,
            simplify_collinear_deg: default_simplify_collinear_deg(),
        }
    }
}

/// Stitches directed half-edges `(u -> v)` deterministically into ordered closed loops / open chains.
fn stitch_directed_edges(edges: &[(u32, u32)]) -> Vec<(Vec<u32>, bool)> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut adj: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut in_deg: HashMap<u32, usize> = HashMap::new();
    for (ei, &(u, v)) in edges.iter().enumerate() {
        adj.entry(u).or_default().push(ei);
        *in_deg.entry(v).or_insert(0) += 1;
    }
    for list in adj.values_mut() {
        list.sort_by_key(|&ei| edges[ei].1);
    }

    let mut used = vec![false; edges.len()];
    let mut chains: Vec<(Vec<u32>, bool)> = Vec::new();

    // First trace chains starting from open sources (`in_deg == 0`) or branch nodes (`out_deg != in_deg`).
    let starts: Vec<u32> = adj
        .keys()
        .copied()
        .filter(|u| in_deg.get(u).copied().unwrap_or(0) == 0)
        .collect();
    for start_u in starts {
        while let Some(first_e) = adj
            .get(&start_u)
            .and_then(|list| list.iter().copied().find(|&ei| !used[ei]))
        {
            used[first_e] = true;
            let mut chain = vec![edges[first_e].0, edges[first_e].1];
            let mut cur = edges[first_e].1;
            while let Some(next_e) = adj
                .get(&cur)
                .and_then(|list| list.iter().copied().find(|&ei| !used[ei]))
            {
                used[next_e] = true;
                cur = edges[next_e].1;
                if cur == chain[0] {
                    chains.push((chain, true));
                    chain = Vec::new();
                    break;
                }
                chain.push(cur);
            }
            if chain.len() >= 2 {
                chains.push((chain, false));
            }
        }
    }

    // Then trace remaining closed loops deterministically.
    for ei in 0..edges.len() {
        if used[ei] {
            continue;
        }
        used[ei] = true;
        let start = edges[ei].0;
        let mut chain = vec![start, edges[ei].1];
        let mut cur = edges[ei].1;
        let mut closed = false;
        while let Some(next_e) = adj
            .get(&cur)
            .and_then(|list| list.iter().copied().find(|&idx| !used[idx]))
        {
            used[next_e] = true;
            cur = edges[next_e].1;
            if cur == start {
                closed = true;
                break;
            }
            chain.push(cur);
        }
        if chain.len() >= 2 {
            chains.push((chain, closed));
        }
    }

    chains
}

/// Stitches undirected edges `(u, v)` deterministically into maximal chains/loops.
fn stitch_undirected_edges(edges: &[(u32, u32)]) -> Vec<(Vec<u32>, bool)> {
    if edges.is_empty() {
        return Vec::new();
    }
    let mut adj: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    for (ei, &(u, v)) in edges.iter().enumerate() {
        adj.entry(u).or_default().push((v, ei));
        adj.entry(v).or_default().push((u, ei));
    }
    for list in adj.values_mut() {
        list.sort_by_key(|&(nb, _)| nb);
    }

    let mut used = vec![false; edges.len()];
    let mut chains: Vec<(Vec<u32>, bool)> = Vec::new();

    // Start from degree != 2 endpoints first so open paths don't break mid-way.
    let endpoints: Vec<u32> = adj
        .iter()
        .filter(|(_, list)| list.len() != 2)
        .map(|(&u, _)| u)
        .collect();
    for start_u in endpoints {
        while let Some((nb, ei)) = adj
            .get(&start_u)
            .and_then(|list| list.iter().copied().find(|&(_, idx)| !used[idx]))
        {
            used[ei] = true;
            let mut chain = vec![start_u, nb];
            let mut cur = nb;
            let mut closed = false;
            loop {
                if cur == start_u {
                    closed = true;
                    chain.pop();
                    break;
                }
                // Stop at junctions of degree > 2 except when starting
                let deg = adj.get(&cur).map_or(0, Vec::len);
                if deg != 2 {
                    break;
                }
                let Some((next_v, next_e)) = adj
                    .get(&cur)
                    .and_then(|list| list.iter().copied().find(|&(_, idx)| !used[idx]))
                else {
                    break;
                };
                used[next_e] = true;
                cur = next_v;
                chain.push(cur);
            }
            if chain.len() >= 2 {
                chains.push((chain, closed));
            }
        }
    }

    // Remaining pure cycles (all degree 2)
    for ei in 0..edges.len() {
        if used[ei] {
            continue;
        }
        used[ei] = true;
        let start = edges[ei].0;
        let mut chain = vec![start, edges[ei].1];
        let mut cur = edges[ei].1;
        let mut closed = false;
        while let Some((next_v, next_e)) = adj
            .get(&cur)
            .and_then(|list| list.iter().copied().find(|&(_, idx)| !used[idx]))
        {
            used[next_e] = true;
            cur = next_v;
            if cur == start {
                closed = true;
                break;
            }
            chain.push(cur);
        }
        if chain.len() >= 2 {
            chains.push((chain, closed));
        }
    }
    chains
}

fn simplify_collinear_points(pts: Vec<Vec3>, closed: bool, tol_deg: f32) -> Vec<Vec3> {
    if tol_deg <= 0.0 || pts.len() < 3 {
        return pts;
    }
    let cos_tol = libm::cosf(tol_deg.to_radians());
    let mut cur = pts;
    // Two passes suffice cleanly even on closed loops wrapping across vertex 0.
    for _ in 0..2 {
        let n = cur.len();
        if n < 3 {
            break;
        }
        let mut kept = Vec::with_capacity(n);
        for i in 0..n {
            if !closed && (i == 0 || i + 1 == n) {
                kept.push(cur[i]);
                continue;
            }
            let prev = cur[(i + n - 1) % n];
            let p = cur[i];
            let next = cur[(i + 1) % n];
            let d1 = (p - prev).normalize_or_zero();
            let d2 = (next - p).normalize_or_zero();
            if d1 == Vec3::ZERO || d2 == Vec3::ZERO || d1.dot(d2) >= cos_tol {
                continue;
            }
            kept.push(p);
        }
        if kept.len() < 3 && closed {
            break;
        }
        if kept.len() == cur.len() {
            break;
        }
        cur = kept;
    }
    cur
}

fn polyline_length(pts: &[Vec3], closed: bool) -> f32 {
    if pts.len() < 2 {
        return 0.0;
    }
    let mut len = 0.0f32;
    for i in 0..(pts.len() - 1) {
        len += pts[i].distance(pts[i + 1]);
    }
    if closed {
        len += pts[pts.len() - 1].distance(pts[0]);
    }
    len
}

pub fn eval_extract_curves(
    input: &Geometry,
    params: &ExtractCurvesParams,
) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_f32(
        "extract_curves",
        "angle_threshold_deg",
        params.angle_threshold_deg,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "extract_curves",
        "min_length",
        params.min_length,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "extract_curves",
        "simplify_collinear_deg",
        params.simplify_collinear_deg,
    )?;

    let prim_count = input.prim_count();
    let positions = input.positions();

    let prim_filter: Option<Vec<bool>> = match &params.group {
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            if grp.domain == AttributeDomain::Primitive {
                Some(grp.mask.as_ref().clone())
            } else {
                let pt_mask = input
                    .resolve_point_mask(gname)
                    .ok_or_else(|| OpError::group_not_found(input, gname))?;
                Some(
                    (0..prim_count)
                        .map(|p| {
                            let pts = input.topology.prim_points(p);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect(),
                )
            }
        }
        None => None,
    };

    if params.mode == ExtractCurvesMode::GroupBorder && params.group.is_none() {
        return Err(OpError::InvalidParam {
            op: "extract_curves",
            param: "group",
            reason: "group_border mode requires a Primitive `group` name".to_string(),
        });
    }

    struct ExtractedCurve {
        pts: Vec<Vec3>,
        closed: bool,
        normal: Vec3,
        region_id: i32,
        material: String,
    }

    let mut extracted: Vec<ExtractedCurve> = Vec::new();
    let mats = input
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings);
    let region_ids_col = input
        .get_attrib(
            AttributeDomain::Primitive,
            params.attrib.as_deref().unwrap_or("region_id"),
        )
        .and_then(AttributeColumn::as_i32);

    let mut face_normals = vec![Vec3::Y; prim_count];
    for (p, slot) in face_normals.iter_mut().enumerate() {
        if input.topology.prim_kind(p) == PrimKind::Polygon {
            *slot = polygon_area_and_normal(positions, input.topology.prim_points(p)).1;
        }
    }

    match params.mode {
        ExtractCurvesMode::Boundary | ExtractCurvesMode::GroupBorder => {
            let mut directed_counts: HashMap<(u32, u32), usize> = HashMap::new();
            let mut edge_owner: HashMap<(u32, u32), usize> = HashMap::new();
            for p in 0..prim_count {
                if input.topology.prim_kind(p) != PrimKind::Polygon {
                    continue;
                }
                if prim_filter.as_ref().is_some_and(|m| !m[p]) {
                    continue;
                }
                let pts = input.topology.prim_points(p);
                let k = pts.len();
                for i in 0..k {
                    let u = pts[i];
                    let v = pts[(i + 1) % k];
                    if u != v {
                        *directed_counts.entry((u, v)).or_insert(0) += 1;
                        edge_owner.entry((u, v)).or_insert(p);
                    }
                }
            }
            let mut border_edges: Vec<(u32, u32)> = directed_counts
                .keys()
                .copied()
                .filter(|&(u, v)| !directed_counts.contains_key(&(v, u)))
                .collect();
            border_edges.sort_unstable();

            for (chain_idx, closed) in stitch_directed_edges(&border_edges) {
                let first_owner = chain_idx
                    .windows(2)
                    .find_map(|w| edge_owner.get(&(w[0], w[1])).copied())
                    .unwrap_or(0);
                let raw_pts: Vec<Vec3> = chain_idx.iter().map(|&i| positions[i as usize]).collect();
                let simp =
                    simplify_collinear_points(raw_pts, closed, params.simplify_collinear_deg);
                if simp.len() >= 2 && polyline_length(&simp, closed) >= params.min_length {
                    extracted.push(ExtractedCurve {
                        pts: simp,
                        closed,
                        normal: face_normals.get(first_owner).copied().unwrap_or(Vec3::Y),
                        region_id: region_ids_col
                            .and_then(|c| c.get(first_owner).copied())
                            .unwrap_or(-1),
                        material: mats
                            .and_then(|m| m.get(first_owner))
                            .cloned()
                            .unwrap_or_default(),
                    });
                }
            }
        }
        ExtractCurvesMode::RegionBorder => {
            let attr_name = params.attrib.as_deref().unwrap_or("region_id");
            let mut buckets: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
            if let Some(ints) = input
                .get_attrib(AttributeDomain::Primitive, attr_name)
                .and_then(AttributeColumn::as_i32)
            {
                for (p, &rid) in ints.iter().enumerate() {
                    if rid < 0 || input.topology.prim_kind(p) != PrimKind::Polygon {
                        continue;
                    }
                    if prim_filter.as_ref().is_some_and(|m| !m[p]) {
                        continue;
                    }
                    buckets.entry(rid).or_default().push(p);
                }
            } else {
                return Err(OpError::attrib_not_found(
                    input,
                    "extract_curves",
                    "attrib",
                    Some(AttributeDomain::Primitive),
                    attr_name,
                ));
            }

            for (rid, rprims) in buckets {
                let mut directed: HashSet<(u32, u32)> = HashSet::new();
                let mut n_acc = Vec3::ZERO;
                let mut mat_str = String::new();
                for &p in &rprims {
                    let (a, n) = polygon_area_and_normal(positions, input.topology.prim_points(p));
                    n_acc += n * a.max(1e-12);
                    if mat_str.is_empty()
                        && let Some(m) = mats.and_then(|ms| ms.get(p))
                    {
                        mat_str = m.clone();
                    }
                    let pts = input.topology.prim_points(p);
                    let k = pts.len();
                    for i in 0..k {
                        let u = pts[i];
                        let v = pts[(i + 1) % k];
                        if u != v {
                            directed.insert((u, v));
                        }
                    }
                }
                let reg_n = {
                    let nn = n_acc.normalize_or_zero();
                    if nn == Vec3::ZERO { Vec3::Y } else { nn }
                };
                let mut border_edges: Vec<(u32, u32)> = directed
                    .iter()
                    .copied()
                    .filter(|&(u, v)| !directed.contains(&(v, u)))
                    .collect();
                border_edges.sort_unstable();

                for (chain_idx, closed) in stitch_directed_edges(&border_edges) {
                    let raw_pts: Vec<Vec3> =
                        chain_idx.iter().map(|&i| positions[i as usize]).collect();
                    let simp =
                        simplify_collinear_points(raw_pts, closed, params.simplify_collinear_deg);
                    if simp.len() >= 2 && polyline_length(&simp, closed) >= params.min_length {
                        extracted.push(ExtractedCurve {
                            pts: simp,
                            closed,
                            normal: reg_n,
                            region_id: rid,
                            material: mat_str.clone(),
                        });
                    }
                }
            }
        }
        ExtractCurvesMode::MaterialSeam | ExtractCurvesMode::Crease => {
            let mut edge_prims: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
            for p in 0..prim_count {
                if input.topology.prim_kind(p) != PrimKind::Polygon {
                    continue;
                }
                if prim_filter.as_ref().is_some_and(|m| !m[p]) {
                    continue;
                }
                let pts = input.topology.prim_points(p);
                let k = pts.len();
                for i in 0..k {
                    let u = pts[i];
                    let v = pts[(i + 1) % k];
                    if u != v {
                        let key = if u < v { (u, v) } else { (v, u) };
                        edge_prims.entry(key).or_default().push(p);
                    }
                }
            }
            let cos_thresh = libm::cosf(params.angle_threshold_deg.to_radians());
            let mut feature_edges: Vec<(u32, u32)> = Vec::new();
            for (&edge, ps) in &edge_prims {
                if ps.len() < 2 {
                    continue;
                }
                let keep = match params.mode {
                    ExtractCurvesMode::MaterialSeam => {
                        if let Some(ms) = mats {
                            let m0 = &ms[ps[0]];
                            ps[1..].iter().any(|&p| &ms[p] != m0)
                        } else {
                            false
                        }
                    }
                    ExtractCurvesMode::Crease => {
                        let n0 = face_normals[ps[0]];
                        ps[1..]
                            .iter()
                            .any(|&p| n0.dot(face_normals[p]) <= cos_thresh)
                    }
                    _ => false,
                };
                if keep {
                    feature_edges.push(edge);
                }
            }

            for (chain_idx, closed) in stitch_undirected_edges(&feature_edges) {
                let raw_pts: Vec<Vec3> = chain_idx.iter().map(|&i| positions[i as usize]).collect();
                let simp =
                    simplify_collinear_points(raw_pts, closed, params.simplify_collinear_deg);
                if simp.len() >= 2 && polyline_length(&simp, closed) >= params.min_length {
                    extracted.push(ExtractedCurve {
                        pts: simp,
                        closed,
                        normal: Vec3::Y,
                        region_id: -1,
                        material: String::new(),
                    });
                }
            }
        }
        ExtractCurvesMode::Section => {
            let origin = crate::limits::EvalLimits::require_finite_vec3(
                "extract_curves",
                "plane_origin",
                params.plane_origin,
            )?;
            let pn_raw = crate::limits::EvalLimits::require_finite_vec3(
                "extract_curves",
                "plane_normal",
                params.plane_normal,
            )?;
            let pn = pn_raw.normalize_or_zero();
            if pn == Vec3::ZERO {
                return Err(OpError::InvalidParam {
                    op: "extract_curves",
                    param: "plane_normal",
                    reason: "plane_normal must be non-zero".to_string(),
                });
            }

            // Collect exact triangle-plane intersection segments and weld endpoints
            let mut weld_pts: Vec<Vec3> = Vec::new();
            let mut weld_map: HashMap<(i64, i64, i64), u32> = HashMap::new();
            let inv_grid = 1e5f32;
            let mut intern_pt = |p: Vec3| -> u32 {
                let key = (
                    (p.x * inv_grid).round() as i64,
                    (p.y * inv_grid).round() as i64,
                    (p.z * inv_grid).round() as i64,
                );
                *weld_map.entry(key).or_insert_with(|| {
                    let id = weld_pts.len() as u32;
                    weld_pts.push(p);
                    id
                })
            };

            let mut segs: Vec<(u32, u32)> = Vec::new();
            let mut seen_segs: HashSet<(u32, u32)> = HashSet::new();
            for p in 0..prim_count {
                if input.topology.prim_kind(p) != PrimKind::Polygon {
                    continue;
                }
                if prim_filter.as_ref().is_some_and(|m| !m[p]) {
                    continue;
                }
                let pts = input.topology.prim_points(p);
                if pts.len() < 3 {
                    continue;
                }
                let v0 = positions[pts[0] as usize];
                for k in 1..(pts.len() - 1) {
                    let tri = [
                        v0,
                        positions[pts[k] as usize],
                        positions[pts[k + 1] as usize],
                    ];
                    let d = [
                        (tri[0] - origin).dot(pn),
                        (tri[1] - origin).dot(pn),
                        (tri[2] - origin).dot(pn),
                    ];
                    let mut hits: Vec<Vec3> = Vec::with_capacity(3);
                    for i in 0..3 {
                        let j = (i + 1) % 3;
                        let di = d[i];
                        let dj = d[j];
                        if di.abs() <= 1e-6 {
                            hits.push(tri[i]);
                        } else if (di > 0.0 && dj < 0.0) || (di < 0.0 && dj > 0.0) {
                            let t = di / (di - dj);
                            hits.push(tri[i].lerp(tri[j], t));
                        }
                    }
                    // Deduplicate hit endpoints on this triangle
                    let mut uniq: Vec<u32> = Vec::with_capacity(2);
                    for h in hits {
                        let id = intern_pt(h);
                        if !uniq.contains(&id) {
                            uniq.push(id);
                        }
                    }
                    if uniq.len() == 2 {
                        let key = if uniq[0] < uniq[1] {
                            (uniq[0], uniq[1])
                        } else {
                            (uniq[1], uniq[0])
                        };
                        if seen_segs.insert(key) {
                            segs.push(key);
                        }
                    }
                }
            }
            segs.sort_unstable();

            for (chain_idx, closed) in stitch_undirected_edges(&segs) {
                let raw_pts: Vec<Vec3> = chain_idx.iter().map(|&i| weld_pts[i as usize]).collect();
                let simp =
                    simplify_collinear_points(raw_pts, closed, params.simplify_collinear_deg);
                if simp.len() >= 2 && polyline_length(&simp, closed) >= params.min_length {
                    extracted.push(ExtractedCurve {
                        pts: simp,
                        closed,
                        normal: pn,
                        region_id: -1,
                        material: String::new(),
                    });
                }
            }
        }
    }

    if extracted.is_empty() {
        let mut empty = Geometry::new();
        empty.detail_attribs = input.detail_attribs.clone();
        return Ok(empty);
    }

    let mut out_positions: Vec<Vec3> = Vec::new();
    let mut out_pt_normals: Vec<Vec3> = Vec::new();
    let mut out_curveu: Vec<f32> = Vec::new();
    let mut out_tangents: Vec<Vec3> = Vec::new();
    let mut vertex_to_point: Vec<u32> = Vec::new();
    let mut prim_offsets: Vec<u32> = vec![0];
    let mut prim_kinds: Vec<PrimKind> = Vec::with_capacity(extracted.len());
    let mut prim_region_ids: Vec<i32> = Vec::with_capacity(extracted.len());
    let mut prim_normals: Vec<Vec3> = Vec::with_capacity(extracted.len());
    let mut prim_mats: Vec<String> = Vec::with_capacity(extracted.len());

    for c in extracted {
        let n = c.pts.len();
        let total_len = polyline_length(&c.pts, c.closed).max(1e-8);
        let mut acc = 0.0f32;
        for i in 0..n {
            if i > 0 {
                acc += c.pts[i].distance(c.pts[i - 1]);
            }
            let prev = if i > 0 {
                c.pts[i - 1]
            } else if c.closed {
                c.pts[n - 1]
            } else {
                c.pts[0]
            };
            let next = if i + 1 < n {
                c.pts[i + 1]
            } else if c.closed {
                c.pts[0]
            } else {
                c.pts[n - 1]
            };
            let t = (next - prev).normalize_or_zero();
            let pid = out_positions.len() as u32;
            out_positions.push(c.pts[i]);
            out_pt_normals.push(c.normal);
            out_curveu.push((acc / total_len).clamp(0.0, 1.0));
            out_tangents.push(if t == Vec3::ZERO { Vec3::X } else { t });
            vertex_to_point.push(pid);
        }
        prim_offsets.push(vertex_to_point.len() as u32);
        prim_kinds.push(PrimKind::Polyline { closed: c.closed });
        prim_region_ids.push(c.region_id);
        prim_normals.push(c.normal);
        prim_mats.push(c.material);
    }

    let topo = Topology {
        vertex_to_point: Arc::new(vertex_to_point),
        prim_offsets: Arc::new(prim_offsets),
        prim_kinds: Arc::new(prim_kinds),
    };
    let mut out = Geometry::from_raw(out_positions, topo)?;
    out.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(out_pt_normals),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "curveu",
        AttributeColumn::from_f32(out_curveu),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "tangent",
        AttributeColumn::from_vec3(out_tangents),
    )?;
    out.insert_attrib(
        AttributeDomain::Primitive,
        "N",
        AttributeColumn::from_vec3(prim_normals),
    )?;
    if prim_region_ids.iter().any(|&r| r >= 0) {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_id",
            AttributeColumn::from_i32(prim_region_ids),
        )?;
    }
    if prim_mats.iter().any(|m| !m.is_empty()) {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(prim_mats),
        )?;
    }
    out.detail_attribs = input.detail_attribs.clone();
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 3. ORIENT_FRAME (Local Orthonormal Frames + Curve Straight-Run / Corner Analysis)
// ============================================================================

fn default_up_axis() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_straight_angle_tol() -> f32 {
    12.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrientFrameParams {
    /// Reference up vector (`default = [0, 1, 0]`) used to stabilize tangent/normal orientation.
    #[serde(default = "default_up_axis")]
    pub up_axis: [f32; 3],
    /// Use parallel-transport Bishop frames along 3D curves (`default = true`; `false` aligns `@N` strictly to `up_axis` / existing `@N`).
    #[serde(default = "default_true")]
    pub use_parallel_transport: bool,
    /// Maximum vertex turning angle (degrees) still considered part of a straight segment (`default = 12.0`); classifies `curve_straight` vs `curve_corners` and computes `@run_id` / `@run_length`.
    #[serde(default = "default_straight_angle_tol")]
    pub straight_angle_tol_deg: f32,
    /// Optional group restricting which elements receive frame recomputation.
    #[serde(default)]
    pub group: Option<String>,
}

impl Default for OrientFrameParams {
    fn default() -> Self {
        Self {
            up_axis: default_up_axis(),
            use_parallel_transport: true,
            straight_angle_tol_deg: default_straight_angle_tol(),
            group: None,
        }
    }
}

pub fn eval_orient_frame(
    input: &Geometry,
    params: &OrientFrameParams,
) -> Result<Geometry, OpError> {
    let up_raw =
        crate::limits::EvalLimits::require_finite_vec3("orient_frame", "up_axis", params.up_axis)?;
    let up = {
        let u = up_raw.normalize_or_zero();
        if u == Vec3::ZERO { Vec3::Y } else { u }
    };
    crate::limits::EvalLimits::require_finite_f32(
        "orient_frame",
        "straight_angle_tol_deg",
        params.straight_angle_tol_deg,
    )?;

    let pt_mask = match &params.group {
        Some(g) => Some(
            input
                .resolve_point_mask(g)
                .ok_or_else(|| OpError::group_not_found(input, g))?,
        ),
        None => None,
    };

    let pt_count = input.point_count();
    let positions = input.positions();
    let existing_n = input
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);

    let mut tangents = vec![Vec3::X; pt_count];
    let mut normals = existing_n.map_or_else(|| vec![up; pt_count], |s| s.to_vec());
    let mut bitangents = vec![Vec3::Z; pt_count];
    let mut orients = vec![Quat::IDENTITY; pt_count];
    let mut turn_angles = vec![0.0f32; pt_count];
    let mut seg_lens = vec![0.0f32; pt_count];
    let mut run_ids = vec![-1i32; pt_count];
    let mut run_lengths = vec![0.0f32; pt_count];
    let mut curveu = vec![0.0f32; pt_count];
    let mut straight_mask = vec![false; pt_count];
    let mut corner_mask = vec![false; pt_count];

    let mut has_polylines = false;
    let mut next_run_id = 0i32;

    for prim_idx in 0..input.prim_count() {
        let PrimKind::Polyline { closed } = input.topology.prim_kind(prim_idx) else {
            continue;
        };
        let pts = input.topology.prim_points(prim_idx);
        let n = pts.len();
        if n < 2 {
            continue;
        }
        has_polylines = true;

        // Edge directions & lengths
        let edge_count = if closed { n } else { n - 1 };
        let mut edge_dirs = Vec::with_capacity(edge_count);
        let mut edge_len = Vec::with_capacity(edge_count);
        let mut total_len = 0.0f32;
        for i in 0..edge_count {
            let a = positions[pts[i] as usize];
            let b = positions[pts[(i + 1) % n] as usize];
            let d = b - a;
            let l = d.length();
            total_len += l;
            edge_len.push(l);
            edge_dirs.push(if l > 1e-10 { d / l } else { Vec3::X });
        }

        // Per-vertex tangents, turn angles, local segment lengths, curveu
        let mut v_tangents = Vec::with_capacity(n);
        let mut v_is_corner = vec![false; n];
        let mut acc = 0.0f32;
        let denom = total_len.max(1e-8);
        for i in 0..n {
            if i > 0 {
                acc += edge_len[i - 1];
            }
            let pid = pts[i] as usize;
            curveu[pid] = (acc / denom).clamp(0.0, 1.0);

            let (d_in, d_out, l_local) = if closed {
                let prev_e = (i + n - 1) % n;
                (
                    edge_dirs[prev_e],
                    edge_dirs[i],
                    0.5 * (edge_len[prev_e] + edge_len[i]),
                )
            } else if i == 0 {
                (edge_dirs[0], edge_dirs[0], edge_len[0])
            } else if i + 1 == n {
                (edge_dirs[n - 2], edge_dirs[n - 2], edge_len[n - 2])
            } else {
                (
                    edge_dirs[i - 1],
                    edge_dirs[i],
                    0.5 * (edge_len[i - 1] + edge_len[i]),
                )
            };
            let dot = d_in.dot(d_out).clamp(-1.0, 1.0);
            let turn_deg = libm::acosf(dot).to_degrees();
            let t_avg = (d_in + d_out).normalize_or_zero();
            let t = if t_avg == Vec3::ZERO { d_out } else { t_avg };

            v_tangents.push(t);
            turn_angles[pid] = turn_deg;
            seg_lens[pid] = l_local;
            let is_corner = turn_deg > params.straight_angle_tol_deg;
            v_is_corner[i] = is_corner;
            if is_corner {
                corner_mask[pid] = true;
            } else {
                straight_mask[pid] = true;
            }
        }

        // Partition straight runs between corner vertices and compute each run's usable length
        let first_corner = v_is_corner.iter().position(|&c| c);
        let mut cur_run: Vec<usize> = Vec::new();
        let mut flush_run = |run_vertices: &mut Vec<usize>| {
            if run_vertices.is_empty() {
                return;
            }
            let rid = next_run_id;
            next_run_id += 1;
            let mut rlen = 0.0f32;
            for w in run_vertices.windows(2) {
                rlen += positions[pts[w[0]] as usize].distance(positions[pts[w[1]] as usize]);
            }
            if run_vertices.len() == 1 {
                let idx = run_vertices[0];
                rlen = seg_lens[pts[idx] as usize];
            } else if closed && run_vertices.len() == n {
                rlen = total_len;
            }
            for &vi in run_vertices.iter() {
                let pid = pts[vi] as usize;
                run_ids[pid] = rid;
                run_lengths[pid] = rlen;
            }
            run_vertices.clear();
        };

        if closed {
            if let Some(fc) = first_corner {
                // Walk starting right after a corner so straight runs never split across index 0
                for step in 1..=n {
                    let i = (fc + step) % n;
                    if v_is_corner[i] {
                        flush_run(&mut cur_run);
                    } else {
                        cur_run.push(i);
                    }
                }
                flush_run(&mut cur_run);
            } else {
                // Entire closed curve is smooth/straight
                for i in 0..n {
                    cur_run.push(i);
                }
                flush_run(&mut cur_run);
            }
        } else {
            for (i, &is_c) in v_is_corner.iter().enumerate() {
                if is_c {
                    flush_run(&mut cur_run);
                } else {
                    cur_run.push(i);
                }
            }
            flush_run(&mut cur_run);
        }

        // Transport orthonormal frame `(tangent -> +X, normal -> +Y, bitangent -> +Z)`
        let mut prev_t = v_tangents[0];
        let seed_up = existing_n
            .map(|ns| ns[pts[0] as usize].normalize_or_zero())
            .filter(|v| *v != Vec3::ZERO && v.dot(prev_t).abs() < 0.99)
            .unwrap_or(up);
        let init_ref = if prev_t.dot(seed_up).abs() < 0.99 {
            seed_up
        } else if prev_t.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let mut cur_b = prev_t.cross(init_ref).normalize_or_zero();
        if cur_b == Vec3::ZERO {
            cur_b = Vec3::Z;
        }
        let mut cur_n = cur_b.cross(prev_t).normalize_or_zero();

        for i in 0..n {
            let pid = pts[i] as usize;
            let t = v_tangents[i];
            if i > 0 {
                if params.use_parallel_transport {
                    let rot = Quat::from_rotation_arc(prev_t, t);
                    cur_n = (rot * cur_n).normalize_or_zero();
                    cur_b = t.cross(cur_n).normalize_or_zero();
                    if cur_b == Vec3::ZERO {
                        cur_b = Vec3::Z;
                    }
                    cur_n = cur_b.cross(t).normalize_or_zero();
                } else {
                    let local_up = existing_n
                        .map(|ns| ns[pid].normalize_or_zero())
                        .filter(|v| *v != Vec3::ZERO && v.dot(t).abs() < 0.99)
                        .unwrap_or(up);
                    let r = if t.dot(local_up).abs() < 0.99 {
                        local_up
                    } else {
                        Vec3::X
                    };
                    cur_b = t.cross(r).normalize_or_zero();
                    cur_n = cur_b.cross(t).normalize_or_zero();
                }
                prev_t = t;
            }
            if pt_mask.as_ref().is_some_and(|m| !m[pid]) {
                continue;
            }
            tangents[pid] = t;
            normals[pid] = cur_n;
            bitangents[pid] = cur_b;
            // Right-handed `[t, n, b]` (`t × n = b`, local `+X = tangent`, `+Y = normal`, `+Z = bitangent`)
            orients[pid] = normalize_quat_safe(Quat::from_mat3(&Mat3::from_cols(t, cur_n, cur_b)));
        }
    }

    if !has_polylines {
        // Polygon surface mode: compute per-point orthonormal tangent frames aligned with `up_axis`
        let surf_normals = existing_n
            .map(|s| s.to_vec())
            .unwrap_or_else(|| input.compute_point_normals());
        for pid in 0..pt_count {
            if pt_mask.as_ref().is_some_and(|m| !m[pid]) {
                continue;
            }
            let n = {
                let sn = surf_normals[pid].normalize_or_zero();
                if sn == Vec3::ZERO { up } else { sn }
            };
            let q = orient_from_normal_and_up(n, up);
            let t = q * Vec3::X;
            let b = q * Vec3::Z;
            tangents[pid] = t;
            normals[pid] = n;
            bitangents[pid] = b;
            orients[pid] = q;
        }
    }

    let mut out = input.clone();
    out.insert_attrib(
        AttributeDomain::Point,
        "tangent",
        AttributeColumn::from_vec3(tangents),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(normals),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "bitangent",
        AttributeColumn::from_vec3(bitangents),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "orient",
        AttributeColumn::from_quat(orients),
    )?;
    if has_polylines {
        out.insert_attrib(
            AttributeDomain::Point,
            "turn_angle",
            AttributeColumn::from_f32(turn_angles),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "seg_len",
            AttributeColumn::from_f32(seg_lens),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "run_id",
            AttributeColumn::from_i32(run_ids),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "run_length",
            AttributeColumn::from_f32(run_lengths),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "curveu",
            AttributeColumn::from_f32(curveu),
        )?;
        out.insert_group("curve_straight", AttributeDomain::Point, straight_mask)?;
        out.insert_group("curve_corners", AttributeDomain::Point, corner_mask)?;
    }
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 4. OFFSET_CURVE (Clipper2-Backed 2D Planar Polygon Offset & Boolean Clipping)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OffsetCurveMode {
    /// Offset input closed coplanar curves by `distance` (negative = inset, positive = outset).
    #[default]
    Offset,
    /// 2D coplanar union of input 0 and input 1 (then optional `distance` offset).
    Union,
    /// 2D coplanar difference (`input 0 - input 1`, then optional `distance` offset).
    Difference,
    /// 2D coplanar intersection (`input 0 ∩ input 1`, then optional `distance` offset) — ideal for clipping louvers to arbitrary trapezoids/hexagons/notched polygons!
    Intersect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OffsetJoinType {
    #[default]
    Miter,
    Bevel,
    Round,
    Square,
}

fn default_offset_distance() -> f32 {
    -0.05
}

fn default_miter_limit() -> f32 {
    3.0
}

fn default_arc_segments() -> u32 {
    8
}

fn default_simplify_eps() -> f32 {
    1e-5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OffsetCurveParams {
    /// Offset distance in meters (`< 0` insets inward, `> 0` expands outward, `0` performs cleanup / 2D boolean only; `default = -0.05`).
    #[serde(default = "default_offset_distance")]
    pub distance: f32,
    /// Operation mode (`offset` default; 2-input `union` / `difference` / `intersect` for coplanar 2D clipping).
    #[serde(default)]
    pub mode: OffsetCurveMode,
    /// Corner join style (`miter`, `bevel`, `round`, `square`).
    #[serde(default)]
    pub join_type: OffsetJoinType,
    /// Miter limit ratio (`default = 3.0`, used when `join_type = "miter"`).
    #[serde(default = "default_miter_limit")]
    pub miter_limit: f32,
    /// Circular arc segments for `round` joins (`default = 8`).
    #[serde(default = "default_arc_segments")]
    pub arc_segments: u32,
    /// Vertex collinear simplification tolerance in meters (`default = 1e-5`; `0` disables simplification).
    #[serde(default = "default_simplify_eps")]
    pub simplify_epsilon: f32,
    /// Optional explicit plane normal `[nx, ny, nz]`; when omitted, auto-fitted from input curves/polygons.
    #[serde(default)]
    pub plane_normal: Option<[f32; 3]>,
    /// Allow empty geometry output when negative inset collapses the entire contour (`default = true`).
    #[serde(default = "default_true")]
    pub allow_empty: bool,
    /// When `true` in `offset` mode, retains both the original outer curves and the offset curves in a single geometry (tagged `offset_original` vs `offset_result`).
    #[serde(default)]
    pub keep_original: bool,
}

impl Default for OffsetCurveParams {
    fn default() -> Self {
        Self {
            distance: default_offset_distance(),
            mode: OffsetCurveMode::Offset,
            join_type: OffsetJoinType::Miter,
            miter_limit: default_miter_limit(),
            arc_segments: default_arc_segments(),
            simplify_epsilon: default_simplify_eps(),
            plane_normal: None,
            allow_empty: true,
            keep_original: false,
        }
    }
}

fn collect_closed_loops_3d(geo: &Geometry) -> Vec<Vec<Vec3>> {
    let positions = geo.positions();
    let mut loops: Vec<Vec<Vec3>> = Vec::new();
    for p in 0..geo.prim_count() {
        match geo.topology.prim_kind(p) {
            PrimKind::Polyline { .. } | PrimKind::Polygon => {
                let pts = geo.topology.prim_points(p);
                if pts.len() >= 3 {
                    let mut ring: Vec<Vec3> = Vec::with_capacity(pts.len());
                    for &pi in pts {
                        let v = positions[pi as usize];
                        if ring
                            .last()
                            .is_none_or(|prev| prev.distance_squared(v) > 1e-12)
                        {
                            ring.push(v);
                        }
                    }
                    if ring.len() >= 2
                        && ring
                            .first()
                            .unwrap()
                            .distance_squared(*ring.last().unwrap())
                            <= 1e-12
                    {
                        ring.pop();
                    }
                    if ring.len() >= 3 {
                        loops.push(ring);
                    }
                }
            }
            PrimKind::Instance { .. } => {}
        }
    }
    loops
}

fn signed_area_2d(poly: &[MVec2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0f64;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area2 += a.x * b.y - b.x * a.y;
    }
    area2 * 0.5
}

fn loops_to_cross_section(
    loops: &[Vec<Vec3>],
    origin: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
) -> CrossSection {
    let mut polys: Vec<Vec<MVec2>> = Vec::with_capacity(loops.len());
    for ring in loops {
        let mut p2: Vec<MVec2> = ring
            .iter()
            .map(|&p| {
                let d = p - origin;
                MVec2::new(d.dot(u_axis) as f64, d.dot(v_axis) as f64)
            })
            .collect();
        // If there's only 1 loop (or every loop has negative area due to CW input winding), ensure
        // outer contours are CCW (+) for Clipper2 Positive fill rule!
        if loops.len() == 1 && signed_area_2d(&p2) < 0.0 {
            p2.reverse();
        }
        polys.push(p2);
    }
    if polys.len() > 1 && polys.iter().all(|p| signed_area_2d(p) < 0.0) {
        for p in &mut polys {
            p.reverse();
        }
    }
    CrossSection::new(polys)
}

pub fn eval_offset_curve(
    inputs: &[&Geometry],
    params: &OffsetCurveParams,
) -> Result<Geometry, OpError> {
    if inputs.is_empty() {
        return Err(OpError::InputCountMismatch {
            op: "offset_curve",
            expected: "1 or 2",
            actual: 0,
        });
    }
    crate::limits::EvalLimits::require_finite_f32("offset_curve", "distance", params.distance)?;
    crate::limits::EvalLimits::require_finite_f32(
        "offset_curve",
        "miter_limit",
        params.miter_limit,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "offset_curve",
        "simplify_epsilon",
        params.simplify_epsilon,
    )?;
    if params.miter_limit < 1.0 {
        return Err(OpError::InvalidParam {
            op: "offset_curve",
            param: "miter_limit",
            reason: "miter_limit must be >= 1.0".to_string(),
        });
    }
    if params.mode != OffsetCurveMode::Offset && inputs.len() < 2 {
        return Err(OpError::InputCountMismatch {
            op: "offset_curve",
            expected: "2 (for union/difference/intersect)",
            actual: inputs.len(),
        });
    }

    let primary = inputs[0];
    let loops_a = collect_closed_loops_3d(primary);
    if loops_a.is_empty() {
        if params.allow_empty {
            let mut empty = Geometry::new();
            empty.detail_attribs = primary.detail_attribs.clone();
            return Ok(empty);
        }
        return Err(OpError::InvalidParam {
            op: "offset_curve",
            param: "inputs",
            reason: "input geometry contains no closed coplanar curves or polygons".to_string(),
        });
    }

    // Fit projection plane `(origin, u, n, v)` from explicit `plane_normal`, primary `@N`, or Newell normal.
    let mut sum_pos = Vec3::ZERO;
    let mut cnt_pos = 0usize;
    let mut newell = Vec3::ZERO;
    for ring in &loops_a {
        let o = ring[0];
        for &p in ring {
            sum_pos += p;
            cnt_pos += 1;
        }
        for i in 1..(ring.len() - 1) {
            newell += (ring[i] - o).cross(ring[i + 1] - o);
        }
    }
    let origin = if cnt_pos > 0 {
        sum_pos / cnt_pos as f32
    } else {
        Vec3::ZERO
    };
    let n_hint = if let Some(pn) = params.plane_normal {
        let v = crate::limits::EvalLimits::require_finite_vec3("offset_curve", "plane_normal", pn)?
            .normalize_or_zero();
        if v == Vec3::ZERO { Vec3::Y } else { v }
    } else if let Some(pn_col) = primary
        .get_attrib(AttributeDomain::Primitive, "N")
        .or_else(|| primary.get_attrib(AttributeDomain::Point, "N"))
        .and_then(AttributeColumn::as_vec3)
        && let Some(&first_n) = pn_col.first()
        && first_n.length_squared() > 1e-8
    {
        first_n.normalize()
    } else {
        let nn = newell.normalize_or_zero();
        if nn == Vec3::ZERO { Vec3::Y } else { nn }
    };

    // Build orthonormal 2D plane basis `(u, v)` such that `u × v = +n_hint` so CCW in 2D maps
    // directly to CCW around `+n_hint` in 3D!
    let (u_raw, n_unit, v_raw) = canonical_plane_basis(n_hint);
    // Note: `canonical_plane_basis` gives `u_raw × n_unit = v_raw` => `u_raw × v_raw = -n_unit`.
    // Flip `v_2d = -v_raw` so `(u_raw, v_2d, n_unit)` is right-handed with `u_raw × v_2d = +n_unit`!
    let u_axis = u_raw;
    let v_axis = -v_raw;

    let cs_a = loops_to_cross_section(&loops_a, origin, u_axis, v_axis);
    let combined = match params.mode {
        OffsetCurveMode::Offset => cs_a,
        OffsetCurveMode::Union => {
            let loops_b = collect_closed_loops_3d(inputs[1]);
            let cs_b = loops_to_cross_section(&loops_b, origin, u_axis, v_axis);
            cs_a.union(&cs_b)
        }
        OffsetCurveMode::Difference => {
            let loops_b = collect_closed_loops_3d(inputs[1]);
            let cs_b = loops_to_cross_section(&loops_b, origin, u_axis, v_axis);
            cs_a.difference(&cs_b)
        }
        OffsetCurveMode::Intersect => {
            let loops_b = collect_closed_loops_3d(inputs[1]);
            let cs_b = loops_to_cross_section(&loops_b, origin, u_axis, v_axis);
            cs_a.intersection(&cs_b)
        }
    };

    let jt_code = match params.join_type {
        OffsetJoinType::Square => 0,
        OffsetJoinType::Round => 1,
        OffsetJoinType::Miter => 2,
        OffsetJoinType::Bevel => 3,
    };
    let shifted = if params.distance.abs() > 1e-9 {
        combined.offset_with_params(
            f64::from(params.distance),
            jt_code,
            f64::from(params.miter_limit),
            params.arc_segments.clamp(3, 64) as i32,
        )
    } else {
        combined
    };

    let cleaned = if params.simplify_epsilon > 0.0 {
        shifted.simplify(f64::from(params.simplify_epsilon))
    } else {
        shifted
    };

    let result_polys = cleaned.to_polygons();
    if result_polys.is_empty() && !params.keep_original {
        if params.allow_empty {
            let mut empty = Geometry::new();
            empty.detail_attribs = primary.detail_attribs.clone();
            empty.insert_group("offset_outer", AttributeDomain::Primitive, Vec::new())?;
            empty.insert_group("offset_hole", AttributeDomain::Primitive, Vec::new())?;
            return Ok(empty);
        }
        return Err(OpError::InvalidParam {
            op: "offset_curve",
            param: "distance",
            reason: "offset collapsed all contours to empty area".to_string(),
        });
    }

    let mut out_positions: Vec<Vec3> = Vec::new();
    let mut vertex_to_point: Vec<u32> = Vec::new();
    let mut prim_offsets: Vec<u32> = vec![0];
    let mut prim_kinds: Vec<PrimKind> = Vec::new();
    let mut is_outer: Vec<bool> = Vec::new();
    let mut is_hole: Vec<bool> = Vec::new();
    let mut is_orig: Vec<bool> = Vec::new();

    if params.keep_original {
        for ring in &loops_a {
            for &p in ring {
                let id = out_positions.len() as u32;
                out_positions.push(p);
                vertex_to_point.push(id);
            }
            prim_offsets.push(vertex_to_point.len() as u32);
            prim_kinds.push(PrimKind::Polyline { closed: true });
            is_outer.push(true);
            is_hole.push(false);
            is_orig.push(true);
        }
    }

    for poly2 in &result_polys {
        if poly2.len() < 3 {
            continue;
        }
        let area = signed_area_2d(poly2);
        let hole = area < 0.0;
        for pt2 in poly2 {
            let p3 = origin + u_axis * (pt2.x as f32) + v_axis * (pt2.y as f32);
            let id = out_positions.len() as u32;
            out_positions.push(p3);
            vertex_to_point.push(id);
        }
        prim_offsets.push(vertex_to_point.len() as u32);
        prim_kinds.push(PrimKind::Polyline { closed: true });
        is_outer.push(!hole);
        is_hole.push(hole);
        is_orig.push(false);
    }

    crate::limits::EvalLimits::check_output_budget(
        "offset_curve",
        "distance",
        out_positions.len(),
        prim_kinds.len(),
    )?;

    let pt_count = out_positions.len();
    let prim_count = prim_kinds.len();
    let topo = Topology {
        vertex_to_point: Arc::new(vertex_to_point),
        prim_offsets: Arc::new(prim_offsets),
        prim_kinds: Arc::new(prim_kinds),
    };
    let mut out = Geometry::from_raw(out_positions, topo)?;
    out.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(vec![n_unit; pt_count]),
    )?;
    out.insert_attrib(
        AttributeDomain::Primitive,
        "N",
        AttributeColumn::from_vec3(vec![n_unit; prim_count]),
    )?;
    out.insert_group("offset_outer", AttributeDomain::Primitive, is_outer)?;
    out.insert_group("offset_hole", AttributeDomain::Primitive, is_hole)?;
    if params.keep_original {
        let is_res: Vec<bool> = is_orig.iter().map(|&b| !b).collect();
        out.insert_group("offset_original", AttributeDomain::Primitive, is_orig)?;
        out.insert_group("offset_result", AttributeDomain::Primitive, is_res)?;
    }
    if let Some(rids) = primary
        .get_attrib(AttributeDomain::Primitive, "region_id")
        .and_then(AttributeColumn::as_i32)
        && let Some(&first_r) = rids.first()
    {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "region_id",
            AttributeColumn::from_i32(vec![first_r; prim_count]),
        )?;
    }
    out.detail_attribs = primary.detail_attribs.clone();
    out.validate()?;
    Ok(out)
}
