use std::collections::{BTreeMap, HashMap, HashSet};

use glam::{Vec2, Vec3, Vec4};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, ElementGroup, Geometry, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

// ============================================================================
// 1. ATTRIB_BLUR (Topological Laplacian Attribute Smoothing)
// ============================================================================

fn default_point_domain() -> AttributeDomain {
    AttributeDomain::Point
}

fn default_blur_iters() -> u32 {
    3
}

fn default_blur_weight() -> f32 {
    0.5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribBlurParams {
    pub name: String,
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    #[serde(default = "default_blur_iters")]
    pub iterations: u32,
    #[serde(default = "default_blur_weight")]
    pub weight: f32,
    #[serde(default)]
    pub group: Option<String>,
    /// Keep open mesh boundary vertices pinned (useful when smoothing `@P` on open terrain grids).
    #[serde(default)]
    pub pin_boundary: bool,
    /// Prevent smoothing across edges whose incident faces have different `@material` values.
    #[serde(default)]
    pub respect_material_seams: bool,
}

pub fn eval_attrib_blur(input: &Geometry, params: &AttribBlurParams) -> Result<Geometry, OpError> {
    if params.domain != AttributeDomain::Point && params.domain != AttributeDomain::Primitive {
        return Err(OpError::InvalidParam {
            op: "attrib_blur",
            param: "domain",
            reason: "attrib_blur supports 'point' and 'primitive' domains".to_string(),
        });
    }
    let col = input
        .get_attrib(params.domain, &params.name)
        .ok_or_else(|| {
            OpError::attrib_not_found(
                input,
                "attrib_blur",
                "name",
                Some(params.domain),
                &params.name,
            )
        })?;

    let iters = crate::limits::EvalLimits::require_range_u32(
        "attrib_blur",
        "iterations",
        params.iterations,
        0,
        256,
    )?;
    let weight = crate::limits::EvalLimits::require_range_f32(
        "attrib_blur",
        "weight",
        params.weight,
        0.0,
        1.0,
    )?;
    if iters == 0 || weight <= 1e-7 {
        return Ok(input.clone());
    }

    let elem_count = input.domain_len(params.domain);
    if elem_count <= 1 {
        return Ok(input.clone());
    }

    let mask: Option<Vec<bool>> = match &params.group {
        None => None,
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            if grp.domain == params.domain {
                Some(grp.mask.as_ref().clone())
            } else {
                let pt_mask = input
                    .resolve_point_mask(gname)
                    .ok_or_else(|| OpError::group_not_found(input, gname))?;
                match params.domain {
                    AttributeDomain::Point => Some(pt_mask),
                    AttributeDomain::Primitive => Some(
                        (0..input.prim_count())
                            .map(|p| {
                                let pts = input.topology.prim_points(p);
                                !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                            })
                            .collect(),
                    ),
                    _ => unreachable!(),
                }
            }
        }
    };

    let (neighbors, pinned) = match params.domain {
        AttributeDomain::Point => {
            build_point_blur_graph(input, params.pin_boundary, params.respect_material_seams)
        }
        AttributeDomain::Primitive => build_prim_blur_graph(input, params.respect_material_seams),
        _ => unreachable!(),
    };

    let mut active = vec![true; elem_count];
    for i in 0..elem_count {
        if pinned[i] || neighbors[i].is_empty() || mask.as_ref().is_some_and(|m| !m[i]) {
            active[i] = false;
        }
    }

    let blurred_col = match col {
        AttributeColumn::F32(src) => {
            let mut cur = src.as_ref().clone();
            let mut next = cur.clone();
            for _ in 0..iters {
                for i in 0..elem_count {
                    if !active[i] {
                        next[i] = cur[i];
                        continue;
                    }
                    let nbs = &neighbors[i];
                    let avg = nbs.iter().map(|&j| cur[j]).sum::<f32>() / nbs.len() as f32;
                    next[i] = cur[i] * (1.0 - weight) + avg * weight;
                }
                std::mem::swap(&mut cur, &mut next);
            }
            AttributeColumn::from_f32(cur)
        }
        AttributeColumn::Vec2(src) => {
            let mut cur = src.as_ref().clone();
            let mut next = cur.clone();
            for _ in 0..iters {
                for i in 0..elem_count {
                    if !active[i] {
                        next[i] = cur[i];
                        continue;
                    }
                    let nbs = &neighbors[i];
                    let avg = nbs.iter().map(|&j| cur[j]).sum::<Vec2>() / nbs.len() as f32;
                    next[i] = cur[i].lerp(avg, weight);
                }
                std::mem::swap(&mut cur, &mut next);
            }
            AttributeColumn::from_vec2(cur)
        }
        AttributeColumn::Vec3(src) => {
            let is_normal = params.name == "N";
            let mut cur = src.as_ref().clone();
            let mut next = cur.clone();
            for _ in 0..iters {
                for i in 0..elem_count {
                    if !active[i] {
                        next[i] = cur[i];
                        continue;
                    }
                    let nbs = &neighbors[i];
                    let avg = nbs.iter().map(|&j| cur[j]).sum::<Vec3>() / nbs.len() as f32;
                    let v = cur[i].lerp(avg, weight);
                    next[i] = if is_normal { v.normalize_or_zero() } else { v };
                }
                std::mem::swap(&mut cur, &mut next);
            }
            AttributeColumn::from_vec3(cur)
        }
        AttributeColumn::Vec4(src) => {
            let mut cur = src.as_ref().clone();
            let mut next = cur.clone();
            for _ in 0..iters {
                for i in 0..elem_count {
                    if !active[i] {
                        next[i] = cur[i];
                        continue;
                    }
                    let nbs = &neighbors[i];
                    let avg = nbs.iter().map(|&j| cur[j]).sum::<Vec4>() / nbs.len() as f32;
                    next[i] = cur[i].lerp(avg, weight);
                }
                std::mem::swap(&mut cur, &mut next);
            }
            AttributeColumn::from_vec4(cur)
        }
        other => {
            return Err(OpError::InvalidParam {
                op: "attrib_blur",
                param: "name",
                reason: format!(
                    "attribute '{}' has non-numeric type {:?} (supported: F32, Vec2, Vec3, Vec4)",
                    params.name,
                    other.data_type()
                ),
            });
        }
    };

    let mut out = input.clone();
    out.insert_attrib(params.domain, params.name.clone(), blurred_col)?;
    Ok(out)
}

fn build_point_blur_graph(
    geo: &Geometry,
    pin_boundary: bool,
    respect_material_seams: bool,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let pt_count = geo.point_count();
    let mats = if respect_material_seams {
        geo.get_attrib(AttributeDomain::Primitive, "material")
            .and_then(AttributeColumn::as_strings)
    } else {
        None
    };

    // Undirected edge -> (incident_face_count, same_material_across_faces)
    let mut edge_info: HashMap<(u32, u32), (u32, Option<&str>, bool)> = HashMap::new();
    let mut polyline_edges: Vec<(u32, u32)> = Vec::new();

    for prim_idx in 0..geo.prim_count() {
        let pts = geo.topology.prim_points(prim_idx);
        match geo.topology.prim_kind(prim_idx) {
            PrimKind::Polygon => {
                if pts.len() < 3 {
                    continue;
                }
                let mat = mats.map(|m| m[prim_idx].as_str());
                for i in 0..pts.len() {
                    let u = pts[i];
                    let v = pts[(i + 1) % pts.len()];
                    if u == v {
                        continue;
                    }
                    let key = if u < v { (u, v) } else { (v, u) };
                    edge_info
                        .entry(key)
                        .and_modify(|(cnt, first_mat, same_mat)| {
                            *cnt += 1;
                            if *first_mat != mat {
                                *same_mat = false;
                            }
                        })
                        .or_insert((1, mat, true));
                }
            }
            PrimKind::Polyline { closed } => {
                if pts.len() < 2 {
                    continue;
                }
                let segs = if closed { pts.len() } else { pts.len() - 1 };
                for i in 0..segs {
                    let u = pts[i];
                    let v = pts[(i + 1) % pts.len()];
                    if u != v {
                        polyline_edges.push(if u < v { (u, v) } else { (v, u) });
                    }
                }
            }
            PrimKind::Instance { .. } => {}
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pt_count];
    let mut pinned = vec![false; pt_count];

    for (&(u, v), &(cnt, _, same_mat)) in &edge_info {
        if pin_boundary && cnt == 1 {
            pinned[u as usize] = true;
            pinned[v as usize] = true;
        }
        if respect_material_seams && !same_mat {
            continue;
        }
        adj[u as usize].push(v as usize);
        adj[v as usize].push(u as usize);
    }

    for (u, v) in polyline_edges {
        adj[u as usize].push(v as usize);
        adj[v as usize].push(u as usize);
    }

    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    (adj, pinned)
}

fn build_prim_blur_graph(
    geo: &Geometry,
    respect_material_seams: bool,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let prim_count = geo.prim_count();
    let mats = if respect_material_seams {
        geo.get_attrib(AttributeDomain::Primitive, "material")
            .and_then(AttributeColumn::as_strings)
    } else {
        None
    };

    let mut edge_to_prims: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for p_idx in 0..prim_count {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_to_prims.entry(key).or_default().push(p_idx);
            }
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); prim_count];
    for faces in edge_to_prims.values() {
        for i in 0..faces.len() {
            for j in (i + 1)..faces.len() {
                let fa = faces[i];
                let fb = faces[j];
                if let Some(m) = mats
                    && m[fa] != m[fb]
                {
                    continue;
                }
                adj[fa].push(fb);
                adj[fb].push(fa);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    (adj, vec![false; prim_count])
}

// ============================================================================
// 2. SUBDIVIDE (Catmull-Clark Smooth & Bilinear Linear Subdivision)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubdivideMode {
    #[default]
    CatmullClark,
    Linear,
}

fn default_one_u32() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubdivideParams {
    #[serde(default)]
    pub mode: SubdivideMode,
    #[serde(default = "default_one_u32")]
    pub iterations: u32,
    /// Preserve crisp boundary edge creases on open sheets in Catmull-Clark mode.
    #[serde(default = "default_true")]
    pub crease_boundaries: bool,
}

impl Default for SubdivideParams {
    fn default() -> Self {
        Self {
            mode: SubdivideMode::CatmullClark,
            iterations: 1,
            crease_boundaries: true,
        }
    }
}

pub fn eval_subdivide(input: &Geometry, params: &SubdivideParams) -> Result<Geometry, OpError> {
    if params.iterations > 5 {
        return Err(OpError::InvalidParam {
            op: "subdivide",
            param: "iterations",
            reason: format!(
                "subdivide iterations must be <= 5 to prevent exponential mesh explosion, got {}",
                params.iterations
            ),
        });
    }
    if params.iterations == 0 {
        return Ok(input.clone());
    }

    let mut cur = input.clone();
    for _ in 0..params.iterations {
        cur = subdivide_once(&cur, params.mode, params.crease_boundaries)?;
    }
    Ok(cur)
}

fn average_point_attrib_column(
    col: &AttributeColumn,
    orig_count: usize,
    face_pts_list: &[&[u32]],
    edge_keys: &[(u32, u32)],
) -> AttributeColumn {
    let total = orig_count + face_pts_list.len() + edge_keys.len();
    match col {
        AttributeColumn::F32(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                let s: f32 = pts.iter().map(|&i| v[i as usize]).sum();
                out.push(s / pts.len() as f32);
            }
            for &(a, b) in edge_keys {
                out.push(0.5 * (v[a as usize] + v[b as usize]));
            }
            AttributeColumn::from_f32(out)
        }
        AttributeColumn::Vec2(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                let s: Vec2 = pts.iter().map(|&i| v[i as usize]).sum();
                out.push(s / pts.len() as f32);
            }
            for &(a, b) in edge_keys {
                out.push(0.5 * (v[a as usize] + v[b as usize]));
            }
            AttributeColumn::from_vec2(out)
        }
        AttributeColumn::Vec3(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                let s: Vec3 = pts.iter().map(|&i| v[i as usize]).sum();
                out.push(s / pts.len() as f32);
            }
            for &(a, b) in edge_keys {
                out.push(0.5 * (v[a as usize] + v[b as usize]));
            }
            AttributeColumn::from_vec3(out)
        }
        AttributeColumn::Vec4(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                let s: Vec4 = pts.iter().map(|&i| v[i as usize]).sum();
                out.push(s / pts.len() as f32);
            }
            for &(a, b) in edge_keys {
                out.push(0.5 * (v[a as usize] + v[b as usize]));
            }
            AttributeColumn::from_vec4(out)
        }
        AttributeColumn::I32(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                out.push(v[pts[0] as usize]);
            }
            for &(a, _) in edge_keys {
                out.push(v[a as usize]);
            }
            AttributeColumn::from_i32(out)
        }
        AttributeColumn::Bool(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                out.push(pts.iter().all(|&i| v[i as usize]));
            }
            for &(a, b) in edge_keys {
                out.push(v[a as usize] && v[b as usize]);
            }
            AttributeColumn::from_bool(out)
        }
        AttributeColumn::Quat(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(v);
            for pts in face_pts_list {
                out.push(v[pts[0] as usize]);
            }
            for &(a, b) in edge_keys {
                out.push(v[a as usize].slerp(v[b as usize], 0.5));
            }
            AttributeColumn::from_quat(out)
        }
        AttributeColumn::String(v) => {
            let mut out = Vec::with_capacity(total);
            out.extend(v.iter().cloned());
            for pts in face_pts_list {
                out.push(v[pts[0] as usize].clone());
            }
            for &(a, _) in edge_keys {
                out.push(v[a as usize].clone());
            }
            AttributeColumn::from_strings(out)
        }
    }
}

fn subdivide_once(
    geo: &Geometry,
    mode: SubdivideMode,
    crease_boundaries: bool,
) -> Result<Geometry, OpError> {
    let orig_pt_count = geo.point_count();
    let positions = geo.positions();

    // Collect valid polygon primitives
    let mut poly_prims: Vec<(usize, &[u32])> = Vec::new();
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) == PrimKind::Polygon {
            let pts = geo.topology.prim_points(p_idx);
            if pts.len() >= 3 {
                poly_prims.push((p_idx, pts));
            }
        }
    }
    if poly_prims.is_empty() {
        return Ok(geo.clone());
    }

    // 1. Face centroids (indices: orig_pt_count + f_idx)
    let face_count = poly_prims.len();
    let non_poly_prims = geo.prim_count().saturating_sub(face_count);
    let poly_corners: usize = poly_prims.iter().map(|(_, pts)| pts.len()).sum();
    let est_next_prims = non_poly_prims.saturating_add(poly_corners);
    crate::limits::EvalLimits::check_output_budget(
        "subdivide",
        "iterations",
        orig_pt_count.saturating_add(face_count),
        est_next_prims,
    )?;

    let mut face_centroids = Vec::with_capacity(face_count);
    let mut face_pts_slices = Vec::with_capacity(face_count);
    for &(_, pts) in &poly_prims {
        let sum: Vec3 = pts.iter().map(|&i| positions[i as usize]).sum();
        face_centroids.push(sum / pts.len() as f32);
        face_pts_slices.push(pts);
    }

    // 2. Undirected edges in deterministic BTreeMap order -> incident local face indices
    let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    let mut pt_incident_faces: Vec<Vec<usize>> = vec![Vec::new(); orig_pt_count];

    for (f_idx, &(_, pts)) in poly_prims.iter().enumerate() {
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            pt_incident_faces[u as usize].push(f_idx);
            let key = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push(f_idx);
        }
    }

    crate::limits::EvalLimits::check_output_budget(
        "subdivide",
        "iterations",
        orig_pt_count
            .saturating_add(face_count)
            .saturating_add(edge_faces.len()),
        est_next_prims,
    )?;

    let edge_base = orig_pt_count + face_count;
    let mut edge_keys: Vec<(u32, u32)> = Vec::with_capacity(edge_faces.len());
    let mut edge_idx_map: HashMap<(u32, u32), u32> = HashMap::with_capacity(edge_faces.len());
    let mut edge_points: Vec<Vec3> = Vec::with_capacity(edge_faces.len());
    let mut pt_incident_edges: Vec<Vec<usize>> = vec![Vec::new(); orig_pt_count];
    let mut pt_boundary_neighbors: Vec<Vec<u32>> = vec![Vec::new(); orig_pt_count];

    for (&(u, v), inc_faces) in &edge_faces {
        let e_local = edge_keys.len();
        edge_keys.push((u, v));
        edge_idx_map.insert((u, v), (edge_base + e_local) as u32);
        pt_incident_edges[u as usize].push(e_local);
        pt_incident_edges[v as usize].push(e_local);

        let mid = 0.5 * (positions[u as usize] + positions[v as usize]);
        let is_interior = inc_faces.len() == 2;
        if !is_interior {
            pt_boundary_neighbors[u as usize].push(v);
            pt_boundary_neighbors[v as usize].push(u);
        }

        let ep = match mode {
            SubdivideMode::Linear => mid,
            SubdivideMode::CatmullClark => {
                if is_interior {
                    0.25 * (positions[u as usize]
                        + positions[v as usize]
                        + face_centroids[inc_faces[0]]
                        + face_centroids[inc_faces[1]])
                } else {
                    mid
                }
            }
        };
        edge_points.push(ep);
    }

    // 3. Updated original point positions
    let mut new_positions: Vec<Vec3> = Vec::with_capacity(edge_base + edge_points.len());
    match mode {
        SubdivideMode::Linear => {
            new_positions.extend_from_slice(positions);
        }
        SubdivideMode::CatmullClark => {
            for pt in 0..orig_pt_count {
                let p_old = positions[pt];
                let inc_f = &pt_incident_faces[pt];
                let inc_e = &pt_incident_edges[pt];
                let b_nbs = &pt_boundary_neighbors[pt];

                if inc_f.is_empty() || inc_e.is_empty() {
                    new_positions.push(p_old);
                } else if !b_nbs.is_empty() {
                    if crease_boundaries && b_nbs.len() == 2 {
                        let p0 = positions[b_nbs[0] as usize];
                        let p1 = positions[b_nbs[1] as usize];
                        new_positions.push(0.75 * p_old + 0.125 * (p0 + p1));
                    } else {
                        new_positions.push(p_old);
                    }
                } else {
                    let n = inc_f.len() as f32;
                    let f_avg: Vec3 = inc_f.iter().map(|&fi| face_centroids[fi]).sum::<Vec3>() / n;
                    let r_avg: Vec3 = inc_e
                        .iter()
                        .map(|&ei| {
                            let (a, b) = edge_keys[ei];
                            0.5 * (positions[a as usize] + positions[b as usize])
                        })
                        .sum::<Vec3>()
                        / (inc_e.len() as f32);
                    new_positions.push((f_avg + 2.0 * r_avg + (n - 3.0) * p_old) / n);
                }
            }
        }
    }
    new_positions.extend_from_slice(&face_centroids);
    new_positions.extend_from_slice(&edge_points);

    // 4. Emit N child quads per N-gon (preserving CCW outward winding!)
    // For corner i (prev -> curr -> next): quad is [curr, edge(curr, next), face_center, edge(prev, curr)]!
    let mut new_v2p: Vec<u32> = Vec::new();
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();

    let src_vtx_n = if mode == SubdivideMode::Linear {
        geo.get_attrib(AttributeDomain::Vertex, "N")
            .and_then(AttributeColumn::as_vec3)
    } else {
        None
    };
    let mut new_vtx_n: Option<Vec<Vec3>> = src_vtx_n.map(|_| Vec::new());

    let mut poly_set: HashSet<usize> = HashSet::with_capacity(poly_prims.len());
    for (f_idx, &(orig_prim_idx, pts)) in poly_prims.iter().enumerate() {
        poly_set.insert(orig_prim_idx);
        let fc_idx = (orig_pt_count + f_idx) as u32;
        let k = pts.len();
        let v_range = geo.topology.prim_vertex_range(orig_prim_idx);
        let fc_n = src_vtx_n.map(|vn| {
            let sum: Vec3 = (0..k).map(|j| vn[v_range.start + j]).sum();
            let u = sum.normalize_or_zero();
            if u == Vec3::ZERO { Vec3::Y } else { u }
        });
        for i in 0..k {
            let i_prev = (i + k - 1) % k;
            let i_next = (i + 1) % k;
            let prev = pts[i_prev];
            let curr = pts[i];
            let next = pts[i_next];
            let e_next = edge_idx_map[&if curr < next {
                (curr, next)
            } else {
                (next, curr)
            }];
            let e_prev = edge_idx_map[&if prev < curr {
                (prev, curr)
            } else {
                (curr, prev)
            }];
            new_v2p.extend_from_slice(&[curr, e_next, fc_idx, e_prev]);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            prim_gather.push(orig_prim_idx);

            if let (Some(vn), Some(out_vn), Some(center_n)) = (src_vtx_n, &mut new_vtx_n, fc_n) {
                let n_prev = vn[v_range.start + i_prev];
                let n_curr = vn[v_range.start + i];
                let n_next = vn[v_range.start + i_next];
                let n_enext = (n_curr + n_next).normalize_or_zero();
                let n_eprev = (n_prev + n_curr).normalize_or_zero();
                out_vn.extend_from_slice(&[
                    n_curr,
                    if n_enext == Vec3::ZERO {
                        n_curr
                    } else {
                        n_enext
                    },
                    center_n,
                    if n_eprev == Vec3::ZERO {
                        n_curr
                    } else {
                        n_eprev
                    },
                ]);
            }
        }
    }

    // Preserve any non-polygon primitives (polylines, instances) at the end
    for p_idx in 0..geo.prim_count() {
        if !poly_set.contains(&p_idx) {
            let v_range = geo.topology.prim_vertex_range(p_idx);
            let pts = geo.topology.prim_points(p_idx);
            new_v2p.extend_from_slice(pts);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(geo.topology.prim_kind(p_idx));
            prim_gather.push(p_idx);
            if let (Some(vn), Some(out_vn)) = (src_vtx_n, &mut new_vtx_n) {
                out_vn.extend_from_slice(&vn[v_range]);
            }
        }
    }

    let mut vertex_attribs = BTreeMap::new();
    if let Some(out_vn) = new_vtx_n {
        vertex_attribs.insert("N".to_string(), AttributeColumn::from_vec3(out_vn));
    }

    let mut point_attribs = BTreeMap::new();
    for (name, col) in &geo.point_attribs {
        if name == "P" {
            point_attribs.insert(
                "P".to_string(),
                AttributeColumn::from_vec3(new_positions.clone()),
            );
        } else if name == "N" {
            // Recompute smooth point normals after building geometry below
            continue;
        } else {
            point_attribs.insert(
                name.clone(),
                average_point_attrib_column(col, orig_pt_count, &face_pts_slices, &edge_keys),
            );
        }
    }

    let prim_attribs = geo
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
        .collect();

    let mut groups = BTreeMap::new();
    for (gname, grp) in &geo.groups {
        if grp.domain == AttributeDomain::Primitive {
            groups.insert(
                gname.clone(),
                ElementGroup::new(
                    AttributeDomain::Primitive,
                    prim_gather.iter().map(|&i| grp.mask[i]).collect(),
                ),
            );
        } else if grp.domain == AttributeDomain::Detail {
            groups.insert(gname.clone(), grp.clone());
        }
    }

    let mut out = Geometry {
        point_count: new_positions.len(),
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs,
        vertex_attribs,
        prim_attribs,
        detail_attribs: geo.detail_attribs.clone(),
        groups,
        prototypes: geo.prototypes.clone(),
    };

    if mode == SubdivideMode::CatmullClark || geo.point_attribs.contains_key("N") {
        let smooth_n = out.compute_point_normals();
        out.insert_attrib(
            AttributeDomain::Point,
            "N",
            AttributeColumn::from_vec3(smooth_n),
        )?;
    }

    out.validate()?;
    Ok(out)
}
