use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, AttributeType, ElementGroup, Geometry, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

fn default_zero_3() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_one_3() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_one() -> f32 {
    1.0
}

/// Automatic bounding-box alignment mode applied after TRS in `op = "transform"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransformAlign {
    /// Shift along Y so `bounds.min.y == 0.0` (clean grounding).
    Ground,
    /// Shift X, Y, Z so bounding-box center sits at `(0.0, 0.0, 0.0)`.
    Center,
    /// Shift X and Z so horizontal bounding-box center sits at `(0.0, *, 0.0)` while preserving Y.
    CenterXz,
    /// Center X and Z at `0.0` AND seat `bounds.min.y == 0.0`.
    GroundCenter,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransformParams {
    #[serde(default = "default_zero_3")]
    pub translate: [f32; 3],
    #[serde(default = "default_zero_3")]
    pub rotate_deg: [f32; 3],
    #[serde(default = "default_one_3")]
    pub scale: [f32; 3],
    #[serde(default = "default_one")]
    pub uniform_scale: f32,
    #[serde(default = "default_zero_3")]
    pub pivot: [f32; 3],
    #[serde(default)]
    pub group: Option<String>,
    /// Optional post-TRS bounding-box alignment (`ground`, `center`, `center_xz`, `ground_center`).
    #[serde(default)]
    pub align: Option<TransformAlign>,
}

impl Default for TransformParams {
    fn default() -> Self {
        Self {
            translate: default_zero_3(),
            rotate_deg: default_zero_3(),
            scale: default_one_3(),
            uniform_scale: 1.0,
            pivot: default_zero_3(),
            group: None,
            align: None,
        }
    }
}

fn build_trs_matrix_quat(translate: Vec3, rot: Quat, scale: Vec3, pivot: Vec3) -> (Mat4, Quat) {
    let mat = Mat4::from_translation(translate + pivot)
        * Mat4::from_quat(rot)
        * Mat4::from_scale(scale)
        * Mat4::from_translation(-pivot);
    (mat, rot)
}

fn build_trs_matrix(translate: Vec3, rotate_deg: Vec3, scale: Vec3, pivot: Vec3) -> (Mat4, Quat) {
    let rot = Quat::from_euler(
        EulerRot::XYZ,
        rotate_deg.x.to_radians(),
        rotate_deg.y.to_radians(),
        rotate_deg.z.to_radians(),
    );
    build_trs_matrix_quat(translate, rot, scale, pivot)
}

pub(crate) fn decompose_trs_safe(mat: Mat4) -> (Vec3, Quat, Vec3) {
    let trans = mat.w_axis.truncate();
    let cx = mat.x_axis.truncate();
    let cy = mat.y_axis.truncate();
    let cz = mat.z_axis.truncate();
    let mut sx = cx.length();
    let sy = cy.length();
    let sz = cz.length();
    let det = Mat3::from_cols(cx, cy, cz).determinant();
    if det < 0.0 {
        sx = -sx;
    }
    if sx.abs() > 1e-8 && sy > 1e-8 && sz > 1e-8 {
        let rot_mat = Mat3::from_cols(cx / sx, cy / sy, cz / sz);
        let rot = polyinvoker_geo::normalize_quat_safe(Quat::from_mat3(&rot_mat));
        (trans, rot, Vec3::new(sx, sy, sz))
    } else {
        (trans, Quat::IDENTITY, Vec3::new(sx, sy, sz))
    }
}

pub(crate) fn apply_matrix_to_geometry(
    out: &mut Geometry,
    mat: Mat4,
    rot: Quat,
    scale: Vec3,
    pt_mask: Option<&[bool]>,
) {
    let linear = Mat3::from_mat4(mat);
    let det = linear.determinant();
    let normal_mat = if det.abs() > 1e-10 {
        linear.inverse().transpose()
    } else {
        linear
    };
    let has_rotation_or_non_uniform_scale = rot != Quat::IDENTITY
        || (scale.x - scale.y).abs() > 1e-6
        || (scale.y - scale.z).abs() > 1e-6
        || scale.x < 0.0;
    let has_non_unit_scale = (scale - Vec3::ONE).length_squared() > 1e-12;

    // Pre-collect packed instance anchor transforms before mutating `@P` so TRS composition is exact.
    let mut inst_anchor_updates: Vec<(usize, Vec3, Quat, Vec3)> = Vec::new();
    let mut is_inst_anchor = vec![false; out.point_count()];
    if !out.prototypes.is_empty() && (rot != Quat::IDENTITY || has_non_unit_scale) {
        for pi in 0..out.prim_count() {
            if let Some((_, t_i, r_i, s_i)) = out.instance_trs(pi)
                && let &[pt_raw] = out.topology.prim_points(pi)
            {
                let pt_idx = pt_raw as usize;
                if pt_idx < out.point_count()
                    && !is_inst_anchor[pt_idx]
                    && pt_mask.is_none_or(|m| m[pt_idx])
                {
                    is_inst_anchor[pt_idx] = true;
                    let composed = mat * Mat4::from_scale_rotation_translation(s_i, r_i, t_i);
                    let (nt, nr, ns) = decompose_trs_safe(composed);
                    inst_anchor_updates.push((pt_idx, nt, nr, ns));
                }
            }
        }
    }

    {
        let positions = out.positions_mut();
        match pt_mask {
            None => {
                for p in positions.iter_mut() {
                    *p = mat.transform_point3(*p);
                }
            }
            Some(mask) => {
                for (idx, p) in positions.iter_mut().enumerate() {
                    if mask[idx] {
                        *p = mat.transform_point3(*p);
                    }
                }
            }
        }
    }

    if rot != Quat::IDENTITY
        && let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "orient")
        && let Some(orients) = col.make_mut_quat()
    {
        for (idx, q) in orients.iter_mut().enumerate() {
            if !is_inst_anchor[idx] && pt_mask.is_none_or(|m| m[idx]) {
                *q = polyinvoker_geo::normalize_quat_safe(rot * *q);
            }
        }
    }

    if !inst_anchor_updates.is_empty() {
        let pt_len = out.point_count();
        {
            let pos = out.positions_mut();
            for &(idx, nt, _, _) in &inst_anchor_updates {
                pos[idx] = nt;
            }
        }
        if out.get_attrib(AttributeDomain::Point, "orient").is_none() {
            let _ = out.insert_attrib(
                AttributeDomain::Point,
                "orient",
                AttributeColumn::from_quat(vec![Quat::IDENTITY; pt_len]),
            );
        }
        if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "orient")
            && let Some(qs) = col.make_mut_quat()
        {
            for &(idx, _, nr, _) in &inst_anchor_updates {
                qs[idx] = nr;
            }
        }
        if out.get_attrib(AttributeDomain::Point, "scale").is_none() {
            let _ = out.insert_attrib(
                AttributeDomain::Point,
                "scale",
                AttributeColumn::from_vec3(vec![Vec3::ONE; pt_len]),
            );
        }
        if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "scale")
            && let Some(ss) = col.make_mut_vec3()
        {
            for &(idx, _, _, ns) in &inst_anchor_updates {
                ss[idx] = ns;
            }
        }
        if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "pscale")
            && let Some(ps) = col.make_mut_f32()
        {
            for &(idx, _, _, _) in &inst_anchor_updates {
                ps[idx] = 1.0;
            }
        }
    }

    if has_rotation_or_non_uniform_scale {
        if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "N")
            && let Some(normals) = col.make_mut_vec3()
        {
            for (idx, n) in normals.iter_mut().enumerate() {
                if pt_mask.is_none_or(|m| m[idx]) {
                    *n = (normal_mat * *n).normalize_or_zero();
                }
            }
        }

        if pt_mask.is_none() {
            for domain in [AttributeDomain::Vertex, AttributeDomain::Primitive] {
                if let Some(col) = out.get_attrib_mut(domain, "N")
                    && let Some(normals) = col.make_mut_vec3()
                {
                    for n in normals.iter_mut() {
                        *n = (normal_mat * *n).normalize_or_zero();
                    }
                }
            }
        } else if let Some(mask) = pt_mask {
            let v2p = Arc::clone(&out.topology.vertex_to_point);
            if let Some(col) = out.vertex_attribs.get_mut("N")
                && let Some(normals) = col.make_mut_vec3()
            {
                for (v_idx, n) in normals.iter_mut().enumerate() {
                    let pt = v2p[v_idx] as usize;
                    if mask[pt] {
                        *n = (normal_mat * *n).normalize_or_zero();
                    }
                }
            }
        }
    }
}

fn compute_masked_bounds(geo: &Geometry, mask: &[bool]) -> Option<polyinvoker_geo::Aabb> {
    use polyinvoker_geo::{Aabb, PrimKind};
    let positions = geo.positions();
    if geo.prototypes.is_empty() {
        let mut acc: Option<Aabb> = None;
        for (idx, &p) in positions.iter().enumerate() {
            if mask.get(idx).copied().unwrap_or(false) && p.is_finite() {
                let b = Aabb::new(p, p);
                acc = Some(acc.map_or(b, |cur| cur.union(&b)));
            }
        }
        return acc;
    }

    let mut instance_pts = vec![false; geo.point_count()];
    let mut non_instance_pts = vec![false; geo.point_count()];
    for prim_idx in 0..geo.prim_count() {
        if matches!(geo.topology.prim_kind(prim_idx), PrimKind::Instance { .. }) {
            for &pt in geo.topology.prim_points(prim_idx) {
                if let Some(slot) = instance_pts.get_mut(pt as usize) {
                    *slot = true;
                }
            }
        } else {
            for &pt in geo.topology.prim_points(prim_idx) {
                if let Some(slot) = non_instance_pts.get_mut(pt as usize) {
                    *slot = true;
                }
            }
        }
    }

    let mut acc: Option<Aabb> = None;
    for (idx, &p) in positions.iter().enumerate() {
        if mask.get(idx).copied().unwrap_or(false)
            && (non_instance_pts[idx] || !instance_pts[idx])
            && p.is_finite()
        {
            let b = Aabb::new(p, p);
            acc = Some(acc.map_or(b, |cur| cur.union(&b)));
        }
    }

    let proto_bounds: Vec<Option<Aabb>> = geo
        .prototypes
        .iter()
        .map(|g| g.compute_bounds().filter(Aabb::is_finite))
        .collect();
    for prim_idx in 0..geo.prim_count() {
        let pts = geo.topology.prim_points(prim_idx);
        let Some(&pt_raw) = pts.first() else {
            continue;
        };
        if !mask.get(pt_raw as usize).copied().unwrap_or(false) {
            continue;
        }
        if let Some((asset_id, t, r, s)) = geo.instance_trs(prim_idx) {
            if let Some(Some(pb)) = proto_bounds.get(asset_id as usize) {
                let lo = pb.min_vec();
                let hi = pb.max_vec();
                for cx in [lo.x, hi.x] {
                    for cy in [lo.y, hi.y] {
                        for cz in [lo.z, hi.z] {
                            let wp = t + r * (Vec3::new(cx, cy, cz) * s);
                            if wp.is_finite() {
                                let wb = Aabb::new(wp, wp);
                                acc = Some(acc.map_or(wb, |cur| cur.union(&wb)));
                            }
                        }
                    }
                }
            } else if t.is_finite() {
                let wb = Aabb::new(t, t);
                acc = Some(acc.map_or(wb, |cur| cur.union(&wb)));
            }
        }
    }
    acc
}

pub fn eval_transform(input: &Geometry, params: &TransformParams) -> Result<Geometry, OpError> {
    let translate =
        crate::limits::EvalLimits::require_finite_vec3("transform", "translate", params.translate)?;
    let rotate_deg = crate::limits::EvalLimits::require_finite_vec3(
        "transform",
        "rotate_deg",
        params.rotate_deg,
    )?;
    let raw_scale =
        crate::limits::EvalLimits::require_finite_vec3("transform", "scale", params.scale)?;
    let uniform_scale = crate::limits::EvalLimits::require_finite_f32(
        "transform",
        "uniform_scale",
        params.uniform_scale,
    )?;
    let pivot = crate::limits::EvalLimits::require_finite_vec3("transform", "pivot", params.pivot)?;
    let scale = raw_scale * uniform_scale;
    if !scale.is_finite() {
        return Err(OpError::InvalidParam {
            op: "transform",
            param: "scale",
            reason: "combined scale * uniform_scale overflowed to non-finite value".to_string(),
        });
    }

    let pt_mask = match &params.group {
        Some(group_name) => Some(
            input
                .resolve_point_mask(group_name)
                .ok_or_else(|| OpError::group_not_found(input, group_name))?,
        ),
        None => None,
    };

    let (mat, rot) = build_trs_matrix(translate, rotate_deg, scale, pivot);
    if !mat.is_finite() {
        return Err(OpError::InvalidParam {
            op: "transform",
            param: "translate/scale",
            reason: "transform matrix overflowed to non-finite values".to_string(),
        });
    }

    // Zero-copy clone of all Arc-backed attribute columns, CSR topology, and groups.
    let mut out = input.clone();
    apply_matrix_to_geometry(&mut out, mat, rot, scale, pt_mask.as_deref());
    if out.positions().iter().any(|p| !p.is_finite()) {
        return Err(OpError::InvalidParam {
            op: "transform",
            param: "scale/translate",
            reason: "transformed point positions overflowed to non-finite values".to_string(),
        });
    }

    if let Some(align) = params.align {
        let bounds_opt = if let Some(mask) = pt_mask.as_deref() {
            compute_masked_bounds(&out, mask)
        } else {
            out.compute_bounds()
        };
        if let Some(b) = bounds_opt {
            if !b.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "transform",
                    param: "align",
                    reason: "geometry bounds overflowed to non-finite values".to_string(),
                });
            }
            let lo = b.min_vec();
            let hi = b.max_vec();
            let center = lo * 0.5 + hi * 0.5;
            let delta = match align {
                TransformAlign::Ground => Vec3::new(0.0, -lo.y, 0.0),
                TransformAlign::Center => -center,
                TransformAlign::CenterXz => Vec3::new(-center.x, 0.0, -center.z),
                TransformAlign::GroundCenter => Vec3::new(-center.x, -lo.y, -center.z),
            };
            if !delta.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "transform",
                    param: "align",
                    reason: "alignment offset overflowed to non-finite values".to_string(),
                });
            }
            if delta.length_squared() > 0.0 {
                apply_matrix_to_geometry(
                    &mut out,
                    Mat4::from_translation(delta),
                    Quat::IDENTITY,
                    Vec3::ONE,
                    pt_mask.as_deref(),
                );
                if out.positions().iter().any(|p| !p.is_finite()) {
                    return Err(OpError::InvalidParam {
                        op: "transform",
                        param: "align",
                        reason: "aligned point positions overflowed to non-finite values"
                            .to_string(),
                    });
                }
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MergeParams {
    /// Optional `I32` attribute name stamped onto both `Primitive` and `Point` domains recording the 0-based input slot index of each merged part (e.g. `"source_id"`).
    #[serde(default)]
    pub source_attrib: Option<String>,
}

pub fn eval_merge(inputs: &[&Geometry]) -> Result<Geometry, OpError> {
    eval_merge_with_params(inputs, &MergeParams::default())
}

pub fn eval_merge_with_params(
    inputs: &[&Geometry],
    params: &MergeParams,
) -> Result<Geometry, OpError> {
    let source_attr = params
        .source_attrib
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(attr_name) = source_attr
        && matches!(attr_name, "P" | "N" | "uv" | "uv2" | "Cd")
    {
        return Err(OpError::InvalidParam {
            op: "merge",
            param: "source_attrib",
            reason: format!(
                "source_attrib '{attr_name}' cannot overwrite reserved geometry attribute"
            ),
        });
    }
    if inputs.is_empty() {
        let mut empty = Geometry::new();
        if let Some(attr_name) = source_attr {
            empty.insert_attrib(
                AttributeDomain::Primitive,
                attr_name.to_string(),
                AttributeColumn::from_i32(Vec::new()),
            )?;
            empty.insert_attrib(
                AttributeDomain::Point,
                attr_name.to_string(),
                AttributeColumn::from_i32(Vec::new()),
            )?;
        }
        return Ok(empty);
    }
    if inputs.len() == 1 {
        let mut out = inputs[0].clone();
        if let Some(attr_name) = source_attr {
            out.insert_attrib(
                AttributeDomain::Primitive,
                attr_name.to_string(),
                AttributeColumn::from_i32(vec![0i32; out.prim_count()]),
            )?;
            out.insert_attrib(
                AttributeDomain::Point,
                attr_name.to_string(),
                AttributeColumn::from_i32(vec![0i32; out.point_count()]),
            )?;
        }
        return Ok(out);
    }

    let total_points: usize = inputs
        .iter()
        .fold(0usize, |acc, g| acc.saturating_add(g.point_count()));
    let total_vertices: usize = inputs
        .iter()
        .fold(0usize, |acc, g| acc.saturating_add(g.vertex_count()));
    let total_prims: usize = inputs
        .iter()
        .fold(0usize, |acc, g| acc.saturating_add(g.prim_count()));
    crate::limits::EvalLimits::check_output_budget("merge", "inputs", total_points, total_prims)?;
    if total_vertices > u32::MAX as usize {
        return Err(OpError::InvalidParam {
            op: "merge",
            param: "inputs",
            reason: format!("merged vertex count ({total_vertices}) exceeds u32::MAX index limit"),
        });
    }

    let mut vertex_to_point = Vec::with_capacity(total_vertices);
    let mut prim_offsets = Vec::with_capacity(total_prims + 1);
    prim_offsets.push(0);
    let mut prim_kinds = Vec::with_capacity(total_prims);

    let mut pt_offset = 0u32;
    let mut vtx_offset = 0u32;
    let mut merged_prototypes: Vec<Arc<Geometry>> = Vec::new();
    let mut proto_dedup: HashMap<[u8; 32], u32> = HashMap::new();

    for g in inputs {
        let mut local_proto_remap = Vec::with_capacity(g.prototypes.len());
        for proto in &g.prototypes {
            let h = *proto.content_hash().as_bytes();
            let mapped_id = *proto_dedup.entry(h).or_insert_with(|| {
                let id = merged_prototypes.len() as u32;
                merged_prototypes.push(Arc::clone(proto));
                id
            });
            local_proto_remap.push(mapped_id);
        }

        for &pt in g.topology.vertex_to_point.iter() {
            vertex_to_point.push(pt + pt_offset);
        }
        for &off in &g.topology.prim_offsets[1..] {
            prim_offsets.push(off + vtx_offset);
        }
        for &kind in g.topology.prim_kinds.iter() {
            let remapped_kind = match kind {
                PrimKind::Instance { asset_id } => PrimKind::Instance {
                    asset_id: local_proto_remap[asset_id as usize],
                },
                other => other,
            };
            prim_kinds.push(remapped_kind);
        }
        pt_offset += g.point_count() as u32;
        vtx_offset += g.vertex_count() as u32;
    }

    let mut out = Geometry {
        point_count: total_points,
        topology: Topology {
            vertex_to_point: Arc::new(vertex_to_point),
            prim_offsets: Arc::new(prim_offsets),
            prim_kinds: Arc::new(prim_kinds),
        },
        point_attribs: merge_domain_attribs(inputs, AttributeDomain::Point, source_attr)?,
        vertex_attribs: merge_domain_attribs(inputs, AttributeDomain::Vertex, None)?,
        prim_attribs: merge_domain_attribs(inputs, AttributeDomain::Primitive, source_attr)?,
        detail_attribs: merge_detail_attribs(inputs),
        groups: merge_groups(inputs)?,
        prototypes: merged_prototypes,
    };

    if !out.point_attribs.contains_key("P") {
        out.point_attribs.insert(
            "P".to_string(),
            AttributeColumn::from_vec3(vec![Vec3::ZERO; total_points]),
        );
    }

    if let Some(attr_name) = source_attr {
        let mut prim_ids = Vec::with_capacity(total_prims);
        let mut pt_ids = Vec::with_capacity(total_points);
        for (idx, g) in inputs.iter().enumerate() {
            let id = idx as i32;
            prim_ids.resize(prim_ids.len() + g.prim_count(), id);
            pt_ids.resize(pt_ids.len() + g.point_count(), id);
        }
        out.insert_attrib(
            AttributeDomain::Primitive,
            attr_name.to_string(),
            AttributeColumn::from_i32(prim_ids),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            attr_name.to_string(),
            AttributeColumn::from_i32(pt_ids),
        )?;
    }

    out.validate()?;
    Ok(out)
}

fn merge_domain_attribs(
    inputs: &[&Geometry],
    domain: AttributeDomain,
    skip_attr: Option<&str>,
) -> Result<BTreeMap<String, AttributeColumn>, OpError> {
    let mut schema: BTreeMap<String, AttributeType> = BTreeMap::new();
    for g in inputs {
        for (name, col) in g.attribs(domain) {
            if skip_attr == Some(name.as_str()) {
                continue;
            }
            let dt = col.data_type();
            if let Some(&existing) = schema.get(name) {
                if existing != dt {
                    return Err(OpError::Geo(
                        polyinvoker_geo::GeoError::AttributeTypeMismatch {
                            name: name.clone(),
                            expected: existing,
                            actual: dt,
                        },
                    ));
                }
            } else {
                schema.insert(name.clone(), dt);
            }
        }
    }

    let mut merged = BTreeMap::new();
    for (name, dt) in schema {
        let mut combined = AttributeColumn::filled_default(dt, &name, 0);
        for g in inputs {
            let count = g.domain_len(domain);
            if let Some(col) = g.get_attrib(domain, &name) {
                combined.extend_from(&name, col)?;
            } else if name == "N" && dt == AttributeType::Vec3 && count > 0 {
                // Never backfill missing `@N` with `[0, 0, 0]` when merging meshes that have
                // explicit `Vertex`/`Point`/`Primitive` normals (e.g. `box`/`boolean`) with
                // meshes that omit them (e.g. `sweep`/`loft`/`sphere`/`revolve`).
                let fallback_n: Vec<Vec3> = match domain {
                    AttributeDomain::Vertex => {
                        let empty_hard = std::collections::HashSet::new();
                        let fwn = crate::normals::compute_polygon_vertex_normals(
                            g,
                            crate::normals::NormalsMode::FaceWeighted,
                            42.0,
                            2.0,
                            &empty_hard,
                        );
                        if let Some(pt_n) = g
                            .get_attrib(AttributeDomain::Point, "N")
                            .and_then(AttributeColumn::as_vec3)
                        {
                            g.topology
                                .vertex_to_point
                                .iter()
                                .enumerate()
                                .map(|(vi, &pt)| {
                                    let pn = pt_n[pt as usize].normalize_or_zero();
                                    if pn != Vec3::ZERO { pn } else { fwn[vi] }
                                })
                                .collect()
                        } else {
                            fwn
                        }
                    }
                    AttributeDomain::Point => g
                        .compute_point_normals()
                        .into_iter()
                        .map(|n| {
                            let u = n.normalize_or_zero();
                            if u == Vec3::ZERO { Vec3::Y } else { u }
                        })
                        .collect(),
                    AttributeDomain::Primitive => g
                        .compute_prim_normals()
                        .into_iter()
                        .map(|n| {
                            let u = n.normalize_or_zero();
                            if u == Vec3::ZERO { Vec3::Y } else { u }
                        })
                        .collect(),
                    _ => vec![Vec3::Y; count],
                };
                combined.extend_from(&name, &AttributeColumn::from_vec3(fallback_n))?;
            } else {
                combined.extend_default(&name, count);
            }
        }
        merged.insert(name, combined);
    }
    Ok(merged)
}

fn merge_detail_attribs(inputs: &[&Geometry]) -> BTreeMap<String, AttributeColumn> {
    let mut merged = BTreeMap::new();
    for g in inputs {
        for (name, col) in &g.detail_attribs {
            merged.entry(name.clone()).or_insert_with(|| col.clone());
        }
    }
    merged
}

fn merge_groups(inputs: &[&Geometry]) -> Result<BTreeMap<String, ElementGroup>, OpError> {
    let mut group_domains: BTreeMap<String, AttributeDomain> = BTreeMap::new();
    for g in inputs {
        for (name, grp) in &g.groups {
            if let Some(&existing) = group_domains.get(name) {
                if existing != grp.domain {
                    return Err(OpError::GroupDomainConflict {
                        name: name.clone(),
                        first: existing,
                        second: grp.domain,
                    });
                }
            } else {
                group_domains.insert(name.clone(), grp.domain);
            }
        }
    }

    let mut merged = BTreeMap::new();
    for (name, domain) in group_domains {
        if domain == AttributeDomain::Detail {
            let any_true = inputs
                .iter()
                .any(|g| g.groups.get(&name).is_some_and(|grp| grp.contains(0)));
            merged.insert(
                name,
                ElementGroup::new(AttributeDomain::Detail, vec![any_true]),
            );
            continue;
        }
        let total_len: usize = inputs.iter().map(|g| g.domain_len(domain)).sum();
        let mut mask = Vec::with_capacity(total_len);
        for g in inputs {
            let count = g.domain_len(domain);
            if let Some(grp) = g.groups.get(&name) {
                mask.extend_from_slice(&grp.mask);
            } else {
                mask.resize(mask.len() + count, false);
            }
        }
        merged.insert(name, ElementGroup::new(domain, mask));
    }
    Ok(merged)
}

fn default_neg_one_3() -> [f32; 3] {
    [-1.0, -1.0, -1.0]
}

fn default_point_domain() -> AttributeDomain {
    AttributeDomain::Point
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupByBoundsParams {
    pub group_name: String,
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    #[serde(default = "default_neg_one_3")]
    pub min: [f32; 3],
    #[serde(default = "default_one_3")]
    pub max: [f32; 3],
    #[serde(default)]
    pub invert: bool,
}

pub fn eval_group_by_bounds(
    input: &Geometry,
    params: &GroupByBoundsParams,
) -> Result<Geometry, OpError> {
    if params.group_name.trim().is_empty() {
        return Err(OpError::InvalidParam {
            op: "group_by_bounds",
            param: "group_name",
            reason: "group_name must not be empty".to_string(),
        });
    }
    let min = crate::limits::EvalLimits::require_finite_vec3("group_by_bounds", "min", params.min)?;
    let max = crate::limits::EvalLimits::require_finite_vec3("group_by_bounds", "max", params.max)?;
    let inside = |p: Vec3| -> bool {
        let hit = p.x >= min.x
            && p.x <= max.x
            && p.y >= min.y
            && p.y <= max.y
            && p.z >= min.z
            && p.z <= max.z;
        if params.invert { !hit } else { hit }
    };

    let positions = input.positions();
    let mask: Vec<bool> = match params.domain {
        AttributeDomain::Point => positions.iter().map(|&p| inside(p)).collect(),
        AttributeDomain::Vertex => input
            .topology
            .vertex_to_point
            .iter()
            .map(|&pt| inside(positions[pt as usize]))
            .collect(),
        AttributeDomain::Primitive => (0..input.prim_count())
            .map(|prim_idx| {
                let pts = input.topology.prim_points(prim_idx);
                if pts.is_empty() {
                    return params.invert;
                }
                let sum: Vec3 = pts.iter().map(|&pt| positions[pt as usize]).sum();
                let centroid = sum / (pts.len() as f32);
                inside(centroid)
            })
            .collect(),
        AttributeDomain::Detail => {
            return Err(OpError::InvalidParam {
                op: "group_by_bounds",
                param: "domain",
                reason: "detail domain is not supported for spatial bounds grouping".to_string(),
            });
        }
    };

    let mut out = input.clone();
    out.insert_group(params.group_name.clone(), params.domain, mask)?;
    Ok(out)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TriangulateParams {}

pub fn eval_triangulate(input: &Geometry) -> Result<Geometry, OpError> {
    let mut needs_triangulation = false;
    for prim_idx in 0..input.prim_count() {
        if input.topology.prim_kind(prim_idx) == PrimKind::Polygon
            && input.topology.prim_points(prim_idx).len() > 3
        {
            needs_triangulation = true;
            break;
        }
    }
    if !needs_triangulation {
        return Ok(input.clone());
    }

    let mut predicted_prims: usize = 0;
    let mut predicted_verts: usize = 0;
    for prim_idx in 0..input.prim_count() {
        let len = input.topology.prim_vertex_range(prim_idx).len();
        if input.topology.prim_kind(prim_idx) == PrimKind::Polygon && len > 3 {
            let tris = len - 2;
            predicted_prims = predicted_prims.saturating_add(tris);
            predicted_verts = predicted_verts.saturating_add(tris.saturating_mul(3));
        } else {
            predicted_prims = predicted_prims.saturating_add(1);
            predicted_verts = predicted_verts.saturating_add(len);
        }
    }
    crate::limits::EvalLimits::check_output_budget(
        "triangulate",
        "inputs[0]",
        input.point_count(),
        predicted_prims,
    )?;
    if predicted_verts > u32::MAX as usize {
        return Err(OpError::InvalidParam {
            op: "triangulate",
            param: "inputs[0]",
            reason: "triangulated vertex count exceeds u32::MAX".to_string(),
        });
    }

    let mut new_v2p: Vec<u32> = Vec::with_capacity(predicted_verts);
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut vtx_gather: Vec<usize> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();

    for prim_idx in 0..input.prim_count() {
        let kind = input.topology.prim_kind(prim_idx);
        let range = input.topology.prim_vertex_range(prim_idx);
        let len = range.len();
        if kind == PrimKind::Polygon && len > 3 {
            let v0 = range.start;
            let p0 = input.topology.vertex_to_point[v0];
            for i in 1..(len - 1) {
                let v1 = range.start + i;
                let v2 = range.start + i + 1;
                new_v2p.extend_from_slice(&[
                    p0,
                    input.topology.vertex_to_point[v1],
                    input.topology.vertex_to_point[v2],
                ]);
                new_offsets.push(new_v2p.len() as u32);
                new_kinds.push(PrimKind::Polygon);
                vtx_gather.extend_from_slice(&[v0, v1, v2]);
                prim_gather.push(prim_idx);
            }
        } else {
            for v in range {
                new_v2p.push(input.topology.vertex_to_point[v]);
                vtx_gather.push(v);
            }
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(kind);
            prim_gather.push(prim_idx);
        }
    }

    let vertex_attribs = input
        .vertex_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&vtx_gather)))
        .collect();
    let prim_attribs = input
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
        .collect();

    let mut groups = BTreeMap::new();
    for (name, grp) in &input.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point | AttributeDomain::Detail => grp.clone(),
            AttributeDomain::Vertex => ElementGroup::new(
                AttributeDomain::Vertex,
                vtx_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Primitive => ElementGroup::new(
                AttributeDomain::Primitive,
                prim_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
        };
        groups.insert(name.clone(), mapped);
    }

    let out = Geometry {
        point_count: input.point_count,
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs: input.point_attribs.clone(),
        vertex_attribs,
        prim_attribs,
        detail_attribs: input.detail_attribs.clone(),
        groups,
        prototypes: input.prototypes.clone(),
    };
    out.validate()?;
    Ok(out)
}

fn default_fuse_distance() -> f32 {
    1e-5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FuseParams {
    #[serde(default = "default_fuse_distance")]
    pub distance: f32,
}

impl Default for FuseParams {
    fn default() -> Self {
        Self {
            distance: default_fuse_distance(),
        }
    }
}

pub fn eval_fuse(input: &Geometry, params: &FuseParams) -> Result<Geometry, OpError> {
    if !params.distance.is_finite() || params.distance < 0.0 {
        return Err(OpError::InvalidParam {
            op: "fuse",
            param: "distance",
            reason: format!("distance must be finite and >= 0, got {}", params.distance),
        });
    }
    if input.point_count() <= 1 {
        return Ok(input.clone());
    }

    let positions = input.positions();
    let mut point_remap = vec![0u32; input.point_count()];
    let mut kept_point_indices: Vec<usize> = Vec::with_capacity(input.point_count());

    if params.distance == 0.0 {
        let mut exact_map: HashMap<(u32, u32, u32), u32> =
            HashMap::with_capacity(input.point_count());
        for (idx, &p) in positions.iter().enumerate() {
            if !p.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "fuse",
                    param: "inputs[0]",
                    reason: "cannot fuse geometry containing non-finite point positions"
                        .to_string(),
                });
            }
            let canon = |f: f32| if f == 0.0 { 0u32 } else { f.to_bits() };
            let key = (canon(p.x), canon(p.y), canon(p.z));
            if let Some(&existing) = exact_map.get(&key) {
                point_remap[idx] = existing;
            } else {
                let new_idx = kept_point_indices.len() as u32;
                kept_point_indices.push(idx);
                point_remap[idx] = new_idx;
                exact_map.insert(key, new_idx);
            }
        }
    } else {
        let dist = params.distance;
        let dist_sq = dist * dist;
        let inv_cell = 1.0 / (dist as f64);
        const CELL_LO: f64 = (i64::MIN + 2) as f64;
        const CELL_HI: f64 = (i64::MAX - 2) as f64;
        let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();

        for (idx, &p) in positions.iter().enumerate() {
            let fx = (p.x as f64 * inv_cell).floor();
            let fy = (p.y as f64 * inv_cell).floor();
            let fz = (p.z as f64 * inv_cell).floor();
            if !fx.is_finite()
                || !fy.is_finite()
                || !fz.is_finite()
                || !(CELL_LO..=CELL_HI).contains(&fx)
                || !(CELL_LO..=CELL_HI).contains(&fy)
                || !(CELL_LO..=CELL_HI).contains(&fz)
            {
                return Err(OpError::InvalidParam {
                    op: "fuse",
                    param: "distance",
                    reason:
                        "point coordinates divided by fuse distance overflow spatial grid bounds"
                            .to_string(),
                });
            }
            let cx = fx as i64;
            let cy = fy as i64;
            let cz = fz as i64;

            let mut matched: Option<u32> = None;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let (Some(nx), Some(ny), Some(nz)) =
                            (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                            && let Some(bucket) = grid.get(&(nx, ny, nz))
                        {
                            for &cand_new_idx in bucket {
                                let orig_idx = kept_point_indices[cand_new_idx as usize];
                                if positions[orig_idx].distance_squared(p) <= dist_sq {
                                    matched = Some(cand_new_idx);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(existing) = matched {
                point_remap[idx] = existing;
            } else {
                let new_idx = kept_point_indices.len() as u32;
                kept_point_indices.push(idx);
                point_remap[idx] = new_idx;
                grid.entry((cx, cy, cz)).or_default().push(new_idx);
            }
        }
    }

    if kept_point_indices.len() == input.point_count() {
        return Ok(input.clone());
    }

    // Remap vertices and drop polygons that collapsed below 3 distinct points.
    let mut new_v2p: Vec<u32> = Vec::with_capacity(input.vertex_count());
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::with_capacity(input.prim_count());
    let mut vtx_gather: Vec<usize> = Vec::with_capacity(input.vertex_count());
    let mut prim_gather: Vec<usize> = Vec::with_capacity(input.prim_count());

    for prim_idx in 0..input.prim_count() {
        let kind = input.topology.prim_kind(prim_idx);
        let range = input.topology.prim_vertex_range(prim_idx);
        if kind == PrimKind::Polygon {
            let mut dedup_pts: Vec<u32> = Vec::with_capacity(range.len());
            let mut dedup_vtx: Vec<usize> = Vec::with_capacity(range.len());
            for v in range {
                let mapped = point_remap[input.topology.vertex_to_point[v] as usize];
                if dedup_pts.last().copied() != Some(mapped) {
                    dedup_pts.push(mapped);
                    dedup_vtx.push(v);
                }
            }
            if dedup_pts.len() > 1 && dedup_pts.first() == dedup_pts.last() {
                dedup_pts.pop();
                dedup_vtx.pop();
            }
            let unique: BTreeSet<u32> = dedup_pts.iter().copied().collect();
            if dedup_pts.len() >= 3 && unique.len() >= 3 {
                new_v2p.extend_from_slice(&dedup_pts);
                vtx_gather.extend_from_slice(&dedup_vtx);
                new_offsets.push(new_v2p.len() as u32);
                new_kinds.push(PrimKind::Polygon);
                prim_gather.push(prim_idx);
            }
        } else {
            for v in range {
                new_v2p.push(point_remap[input.topology.vertex_to_point[v] as usize]);
                vtx_gather.push(v);
            }
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(kind);
            prim_gather.push(prim_idx);
        }
    }

    build_remapped_geometry(
        input,
        Some(&kept_point_indices),
        new_v2p,
        new_offsets,
        new_kinds,
        &vtx_gather,
        &prim_gather,
    )
}

fn build_remapped_geometry(
    input: &Geometry,
    kept_points: Option<&[usize]>,
    new_v2p: Vec<u32>,
    new_offsets: Vec<u32>,
    new_kinds: Vec<PrimKind>,
    vtx_gather: &[usize],
    prim_gather: &[usize],
) -> Result<Geometry, OpError> {
    let (point_count, point_attribs) = match kept_points {
        Some(pts) => (
            pts.len(),
            input
                .point_attribs
                .iter()
                .map(|(k, col)| (k.clone(), col.gather(pts)))
                .collect(),
        ),
        None => (input.point_count(), input.point_attribs.clone()),
    };
    let vertex_attribs = input
        .vertex_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(vtx_gather)))
        .collect();
    let prim_attribs = input
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(prim_gather)))
        .collect();

    let mut groups = BTreeMap::new();
    for (name, grp) in &input.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => match kept_points {
                Some(pts) => ElementGroup::new(
                    AttributeDomain::Point,
                    pts.iter().map(|&i| grp.mask[i]).collect(),
                ),
                None => grp.clone(),
            },
            AttributeDomain::Vertex => ElementGroup::new(
                AttributeDomain::Vertex,
                vtx_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Primitive => ElementGroup::new(
                AttributeDomain::Primitive,
                prim_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Detail => grp.clone(),
        };
        groups.insert(name.clone(), mapped);
    }

    let out = Geometry {
        point_count,
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs,
        vertex_attribs,
        prim_attribs,
        detail_attribs: input.detail_attribs.clone(),
        groups,
        prototypes: input.prototypes.clone(),
    };
    out.validate()?;
    Ok(out)
}

fn default_true() -> bool {
    true
}

fn convert_group_mask(
    input: &Geometry,
    mask: &[bool],
    src_domain: AttributeDomain,
    dst_domain: AttributeDomain,
    require_all: bool,
) -> Result<Vec<bool>, OpError> {
    if src_domain == dst_domain {
        return Ok(mask.to_vec());
    }
    if src_domain == AttributeDomain::Detail || dst_domain == AttributeDomain::Detail {
        return Err(OpError::InvalidParam {
            op: "group_combine",
            param: "domain",
            reason: "detail domain cannot be promoted to or from element domains".to_string(),
        });
    }

    // First bridge Vertex masks onto Point or Primitive if needed.
    match (src_domain, dst_domain) {
        (AttributeDomain::Point, AttributeDomain::Primitive) => Ok((0..input.prim_count())
            .map(|prim_idx| {
                let pts = input.topology.prim_points(prim_idx);
                if pts.is_empty() {
                    false
                } else if require_all {
                    pts.iter().all(|&pt| mask[pt as usize])
                } else {
                    pts.iter().any(|&pt| mask[pt as usize])
                }
            })
            .collect()),
        (AttributeDomain::Primitive, AttributeDomain::Point) => {
            let mut touched = vec![false; input.point_count()];
            let mut out = vec![require_all; input.point_count()];
            for (prim_idx, &prim_hit) in mask.iter().enumerate().take(input.prim_count()) {
                for &pt in input.topology.prim_points(prim_idx) {
                    let i = pt as usize;
                    touched[i] = true;
                    if require_all {
                        out[i] &= prim_hit;
                    } else {
                        out[i] |= prim_hit;
                    }
                }
            }
            if require_all {
                for (i, flag) in out.iter_mut().enumerate() {
                    if !touched[i] {
                        *flag = false;
                    }
                }
            }
            Ok(out)
        }
        (AttributeDomain::Point, AttributeDomain::Vertex) => Ok(input
            .topology
            .vertex_to_point
            .iter()
            .map(|&pt| mask[pt as usize])
            .collect()),
        (AttributeDomain::Primitive, AttributeDomain::Vertex) => {
            let mut out = vec![false; input.vertex_count()];
            for (prim_idx, &hit) in mask.iter().enumerate().take(input.prim_count()) {
                if hit {
                    for v in input.topology.prim_vertex_range(prim_idx) {
                        out[v] = true;
                    }
                }
            }
            Ok(out)
        }
        (AttributeDomain::Vertex, AttributeDomain::Point) => {
            let mut touched = vec![false; input.point_count()];
            let mut out = vec![require_all; input.point_count()];
            for (v_idx, &pt) in input.topology.vertex_to_point.iter().enumerate() {
                let i = pt as usize;
                touched[i] = true;
                if require_all {
                    out[i] &= mask[v_idx];
                } else {
                    out[i] |= mask[v_idx];
                }
            }
            if require_all {
                for (i, flag) in out.iter_mut().enumerate() {
                    if !touched[i] {
                        *flag = false;
                    }
                }
            }
            Ok(out)
        }
        (AttributeDomain::Vertex, AttributeDomain::Primitive) => Ok((0..input.prim_count())
            .map(|prim_idx| {
                let range = input.topology.prim_vertex_range(prim_idx);
                if range.is_empty() {
                    false
                } else if require_all {
                    range.into_iter().all(|v| mask[v])
                } else {
                    range.into_iter().any(|v| mask[v])
                }
            })
            .collect()),
        _ => unreachable!(),
    }
}

/// Delete (or keep-only) selected points, vertices, or primitives while compacting attributes & groups.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlastParams {
    /// Existing group name to blast (optional when `expr` is provided).
    #[serde(default)]
    pub group: Option<String>,
    /// Optional boolean expression selecting elements to blast (when combined with `group`, intersects both).
    #[serde(default)]
    pub expr: Option<String>,
    /// Target element domain (`point`, `vertex`, `primitive`); defaults to `group`'s domain or `primitive`.
    #[serde(default)]
    pub domain: Option<AttributeDomain>,
    /// When `true` (Delete Non-Selected), keeps only matching elements and deletes the rest.
    #[serde(default, alias = "delete_non_selected", alias = "invert")]
    pub keep_selected: bool,
    /// When blasting primitives, removes points no longer referenced by any surviving primitive.
    #[serde(default = "default_true")]
    pub remove_unused_points: bool,
}

pub fn eval_blast(input: &Geometry, params: &BlastParams) -> Result<Geometry, OpError> {
    if params.group.is_none() && params.expr.is_none() {
        return Err(OpError::InvalidParam {
            op: "blast",
            param: "group",
            reason: "either 'group' or 'expr' must be provided".to_string(),
        });
    }

    let group_entry = match &params.group {
        Some(name) => {
            if name.trim().is_empty() {
                return Err(OpError::InvalidParam {
                    op: "blast",
                    param: "group",
                    reason: "group name must not be empty".to_string(),
                });
            }
            Some(
                input
                    .groups
                    .get(name)
                    .ok_or_else(|| OpError::group_not_found(input, name))?,
            )
        }
        None => None,
    };

    let target_domain = params.domain.unwrap_or_else(|| {
        group_entry
            .map(|g| g.domain)
            .unwrap_or(AttributeDomain::Primitive)
    });

    if target_domain == AttributeDomain::Detail {
        return Err(OpError::InvalidParam {
            op: "blast",
            param: "domain",
            reason: "detail domain cannot be blasted".to_string(),
        });
    }

    let mut selected = if let Some(grp) = group_entry {
        convert_group_mask(input, &grp.mask, grp.domain, target_domain, false)?
    } else {
        vec![true; input.domain_len(target_domain)]
    };

    if let Some(expr_str) = &params.expr {
        let tmp_name = "__polyinvoker_blast_tmp";
        let expr_geo = crate::expr::eval_group_by_expr(
            input,
            &crate::expr::GroupByExprParams {
                group_name: tmp_name.to_string(),
                domain: target_domain,
                expr: expr_str.clone(),
            },
        )?;
        let expr_mask = &expr_geo.groups[tmp_name].mask;
        for (dst, &hit) in selected.iter_mut().zip(expr_mask.iter()) {
            *dst &= hit;
        }
    }

    let keep_mask: Vec<bool> = selected
        .iter()
        .map(|&sel| if params.keep_selected { sel } else { !sel })
        .collect();

    match target_domain {
        AttributeDomain::Point => {
            let mut kept_point_indices = Vec::new();
            let mut point_remap: Vec<Option<u32>> = vec![None; input.point_count()];
            for (pt_idx, &keep) in keep_mask.iter().enumerate() {
                if keep {
                    let new_idx = kept_point_indices.len() as u32;
                    kept_point_indices.push(pt_idx);
                    point_remap[pt_idx] = Some(new_idx);
                }
            }

            let mut new_v2p = Vec::new();
            let mut new_offsets = vec![0u32];
            let mut new_kinds = Vec::new();
            let mut vtx_gather = Vec::new();
            let mut prim_gather = Vec::new();

            for prim_idx in 0..input.prim_count() {
                let range = input.topology.prim_vertex_range(prim_idx);
                let all_kept = range
                    .clone()
                    .all(|v| point_remap[input.topology.vertex_to_point[v] as usize].is_some());
                if !all_kept {
                    continue;
                }
                for v in range {
                    let mapped = point_remap[input.topology.vertex_to_point[v] as usize]
                        .ok_or_else(|| OpError::InvalidParam {
                            op: "blast",
                            param: "inputs",
                            reason: "internal point remap missing during blast".to_string(),
                        })?;
                    new_v2p.push(mapped);
                    vtx_gather.push(v);
                }
                new_offsets.push(new_v2p.len() as u32);
                new_kinds.push(input.topology.prim_kind(prim_idx));
                prim_gather.push(prim_idx);
            }

            build_remapped_geometry(
                input,
                Some(&kept_point_indices),
                new_v2p,
                new_offsets,
                new_kinds,
                &vtx_gather,
                &prim_gather,
            )
        }
        AttributeDomain::Primitive | AttributeDomain::Vertex => {
            let kept_prims: Vec<usize> = match target_domain {
                AttributeDomain::Primitive => {
                    (0..input.prim_count()).filter(|&p| keep_mask[p]).collect()
                }
                AttributeDomain::Vertex => (0..input.prim_count())
                    .filter(|&p| {
                        let range = input.topology.prim_vertex_range(p);
                        range.into_iter().all(|v| keep_mask[v])
                    })
                    .collect(),
                _ => unreachable!(),
            };

            let compact_points = params.remove_unused_points && input.prim_count() > 0;
            let (kept_points_opt, point_remap): (Option<Vec<usize>>, Vec<u32>) = if compact_points {
                let mut used = vec![false; input.point_count()];
                for &prim_idx in &kept_prims {
                    for &pt in input.topology.prim_points(prim_idx) {
                        used[pt as usize] = true;
                    }
                }
                let mut kept = Vec::new();
                let mut remap = vec![0u32; input.point_count()];
                for (pt_idx, &is_used) in used.iter().enumerate() {
                    if is_used {
                        remap[pt_idx] = kept.len() as u32;
                        kept.push(pt_idx);
                    }
                }
                (Some(kept), remap)
            } else {
                (None, (0..input.point_count() as u32).collect())
            };

            let mut new_v2p = Vec::new();
            let mut new_offsets = vec![0u32];
            let mut new_kinds = Vec::with_capacity(kept_prims.len());
            let mut vtx_gather = Vec::new();

            for &prim_idx in &kept_prims {
                let range = input.topology.prim_vertex_range(prim_idx);
                for v in range {
                    new_v2p.push(point_remap[input.topology.vertex_to_point[v] as usize]);
                    vtx_gather.push(v);
                }
                new_offsets.push(new_v2p.len() as u32);
                new_kinds.push(input.topology.prim_kind(prim_idx));
            }

            build_remapped_geometry(
                input,
                kept_points_opt.as_deref(),
                new_v2p,
                new_offsets,
                new_kinds,
                &vtx_gather,
                &kept_prims,
            )
        }
        AttributeDomain::Detail => unreachable!(),
    }
}

/// Boolean / domain-promotion operation for [`GroupCombineParams`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupCombineMode {
    Union,
    Intersect,
    Subtract,
    Invert,
}

/// Combine existing element groups with boolean set algebra and optional domain promotion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupCombineParams {
    /// Destination group name.
    pub group: String,
    /// Set operation (`union`, `intersect`, `subtract`, `invert`).
    #[serde(alias = "operation")]
    pub mode: GroupCombineMode,
    /// First source group name.
    #[serde(alias = "a", alias = "group_a")]
    pub source_a: String,
    /// Second source group name (required for `union`, `intersect`, `subtract`).
    #[serde(default, alias = "b", alias = "group_b")]
    pub source_b: Option<String>,
    /// Evaluation domain (defaults to `source_a`'s domain).
    #[serde(default)]
    pub domain: Option<AttributeDomain>,
    /// Optional domain to promote the resulting group mask to (`point`, `vertex`, `primitive`).
    #[serde(default)]
    pub promote_domain: Option<AttributeDomain>,
    /// When promoting from lower/connected elements, require all constituent elements to match.
    #[serde(default)]
    pub promote_require_all: bool,
}

pub fn eval_group_combine(
    input: &Geometry,
    params: &GroupCombineParams,
) -> Result<Geometry, OpError> {
    if params.group.trim().is_empty() {
        return Err(OpError::InvalidParam {
            op: "group_combine",
            param: "group",
            reason: "group must not be empty".to_string(),
        });
    }
    let grp_a = input
        .groups
        .get(&params.source_a)
        .ok_or_else(|| OpError::group_not_found(input, &params.source_a))?;
    let eval_domain = params.domain.unwrap_or(grp_a.domain);
    let mask_a = convert_group_mask(
        input,
        &grp_a.mask,
        grp_a.domain,
        eval_domain,
        params.promote_require_all,
    )?;

    let combined: Vec<bool> = match params.mode {
        GroupCombineMode::Invert => mask_a.into_iter().map(|v| !v).collect(),
        GroupCombineMode::Union | GroupCombineMode::Intersect | GroupCombineMode::Subtract => {
            let b_name = params.source_b.as_deref().ok_or(OpError::InvalidParam {
                op: "group_combine",
                param: "source_b",
                reason: "source_b is required for union, intersect, and subtract".to_string(),
            })?;
            let grp_b = input
                .groups
                .get(b_name)
                .ok_or_else(|| OpError::group_not_found(input, b_name))?;
            let mask_b = convert_group_mask(
                input,
                &grp_b.mask,
                grp_b.domain,
                eval_domain,
                params.promote_require_all,
            )?;
            mask_a
                .into_iter()
                .zip(mask_b)
                .map(|(a, b)| match params.mode {
                    GroupCombineMode::Union => a || b,
                    GroupCombineMode::Intersect => a && b,
                    GroupCombineMode::Subtract => a && !b,
                    GroupCombineMode::Invert => unreachable!(),
                })
                .collect()
        }
    };

    let final_domain = params.promote_domain.unwrap_or(eval_domain);
    let final_mask = convert_group_mask(
        input,
        &combined,
        eval_domain,
        final_domain,
        params.promote_require_all,
    )?;

    let mut out = input.clone();
    out.insert_group(params.group.clone(), final_domain, final_mask)?;
    Ok(out)
}

fn default_dup_count() -> u32 {
    2
}

fn default_up_axis() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

/// Linear, radial, or spiral array duplication with `@copynum` & `@copyratio` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DuplicateParams {
    /// Total number of copies to output (copy 0 is un-transformed when `cumulative` is true/false).
    #[serde(default = "default_dup_count")]
    pub count: u32,
    #[serde(default = "default_zero_3")]
    pub translate: [f32; 3],
    /// Optional total linear displacement spanned evenly across all `count` copies (overrides per-step `translate`).
    #[serde(default)]
    pub total_translate: Option<[f32; 3]>,
    #[serde(default = "default_zero_3")]
    pub rotate_deg: [f32; 3],
    /// Optional total rotation in degrees around `radial_axis` & `pivot` (`360.0` divides cleanly into a closed ring without overlapping copy 0).
    #[serde(default)]
    pub radial_total_deg: Option<f32>,
    /// Axis used when `radial_total_deg` is set (default: Y-up `[0, 1, 0]`).
    #[serde(default = "default_up_axis")]
    pub radial_axis: [f32; 3],
    #[serde(default = "default_one_3")]
    pub scale: [f32; 3],
    #[serde(default = "default_one")]
    pub uniform_scale: f32,
    #[serde(default = "default_zero_3")]
    pub pivot: [f32; 3],
    /// Compound each step transform (`true`, spirals/rings around pivot) or apply linearly (`false`).
    #[serde(default = "default_true")]
    pub cumulative: bool,
}

impl Default for DuplicateParams {
    fn default() -> Self {
        Self {
            count: default_dup_count(),
            translate: default_zero_3(),
            total_translate: None,
            rotate_deg: default_zero_3(),
            radial_total_deg: None,
            radial_axis: default_up_axis(),
            scale: default_one_3(),
            uniform_scale: 1.0,
            pivot: default_zero_3(),
            cumulative: true,
        }
    }
}

pub fn eval_duplicate(input: &Geometry, params: &DuplicateParams) -> Result<Geometry, OpError> {
    if params.count == 0 {
        return Err(OpError::InvalidParam {
            op: "duplicate",
            param: "count",
            reason: "count must be >= 1".to_string(),
        });
    }
    if params.count > crate::limits::EvalLimits::MAX_DUPLICATE_COUNT {
        return Err(OpError::InvalidParam {
            op: "duplicate",
            param: "count",
            reason: format!(
                "count ({}) exceeds safety limit ({})",
                params.count,
                crate::limits::EvalLimits::MAX_DUPLICATE_COUNT
            ),
        });
    }
    let count_usize = params.count as usize;
    let pred_pts = input.point_count().saturating_mul(count_usize);
    let pred_prims = input.prim_count().saturating_mul(count_usize);
    crate::limits::EvalLimits::check_output_budget("duplicate", "count", pred_pts, pred_prims)?;
    crate::limits::EvalLimits::require_finite_vec3("duplicate", "translate", params.translate)?;
    if let Some(tot) = params.total_translate {
        crate::limits::EvalLimits::require_finite_vec3("duplicate", "total_translate", tot)?;
    }
    crate::limits::EvalLimits::require_finite_vec3("duplicate", "rotate_deg", params.rotate_deg)?;
    crate::limits::EvalLimits::require_finite_vec3("duplicate", "scale", params.scale)?;
    crate::limits::EvalLimits::require_finite_f32(
        "duplicate",
        "uniform_scale",
        params.uniform_scale,
    )?;
    crate::limits::EvalLimits::require_finite_vec3("duplicate", "pivot", params.pivot)?;
    crate::limits::EvalLimits::require_finite_vec3("duplicate", "radial_axis", params.radial_axis)?;
    if let Some(rad) = params.radial_total_deg {
        crate::limits::EvalLimits::require_finite_f32("duplicate", "radial_total_deg", rad)?;
    }

    let linear_denom = params.count.saturating_sub(1).max(1) as f32;
    let step_t = params.total_translate.map_or_else(
        || Vec3::from_array(params.translate),
        |tot| Vec3::from_array(tot) / linear_denom,
    );
    let step_r = Vec3::from_array(params.rotate_deg);
    let euler_step_rot = Quat::from_euler(
        EulerRot::XYZ,
        step_r.x.to_radians(),
        step_r.y.to_radians(),
        step_r.z.to_radians(),
    );
    let radial_step_angle_rad = params.radial_total_deg.map(|deg| {
        let step_deg = if (deg.abs() - 360.0).abs() <= 1e-3 {
            deg / params.count as f32
        } else {
            deg / linear_denom
        };
        step_deg.to_radians()
    });
    let radial_axis = {
        let a = Vec3::from_array(params.radial_axis).normalize_or_zero();
        if a == Vec3::ZERO { Vec3::Y } else { a }
    };
    let step_rot = match radial_step_angle_rad {
        Some(rad) => Quat::from_axis_angle(radial_axis, rad) * euler_step_rot,
        None => euler_step_rot,
    };

    let step_s = Vec3::from_array(params.scale) * params.uniform_scale;
    let pivot = Vec3::from_array(params.pivot);
    let (step_mat, step_rot) = build_trs_matrix_quat(step_t, step_rot, step_s, pivot);

    let mut copies = Vec::with_capacity(count_usize);
    let mut cur_mat = Mat4::IDENTITY;
    let mut cur_rot = Quat::IDENTITY;
    let mut cur_scale = Vec3::ONE;

    for i in 0..params.count {
        let ratio = if params.count > 1 {
            i as f32 / (params.count - 1) as f32
        } else {
            0.0
        };

        let mut copy = input.clone();
        if i > 0 {
            if params.cumulative {
                cur_mat = step_mat * cur_mat;
                cur_rot = (step_rot * cur_rot).normalize();
                cur_scale *= step_s;
            } else {
                let i_f = i as f32;
                cur_scale = Vec3::new(
                    libm::powf(step_s.x, i_f),
                    libm::powf(step_s.y, i_f),
                    libm::powf(step_s.z, i_f),
                );
                let step_i_rot = match radial_step_angle_rad {
                    Some(rad) => {
                        Quat::from_axis_angle(radial_axis, rad * i_f)
                            * Quat::from_euler(
                                EulerRot::XYZ,
                                (step_r.x * i_f).to_radians(),
                                (step_r.y * i_f).to_radians(),
                                (step_r.z * i_f).to_radians(),
                            )
                    }
                    None => Quat::from_euler(
                        EulerRot::XYZ,
                        (step_r.x * i_f).to_radians(),
                        (step_r.y * i_f).to_radians(),
                        (step_r.z * i_f).to_radians(),
                    ),
                };
                let (m, r) = build_trs_matrix_quat(step_t * i_f, step_i_rot, cur_scale, pivot);
                cur_mat = m;
                cur_rot = r;
            }
            apply_matrix_to_geometry(&mut copy, cur_mat, cur_rot, cur_scale, None);
        }

        let pt_len = copy.point_count();
        copy.insert_attrib(
            AttributeDomain::Point,
            "copynum",
            AttributeColumn::from_i32(vec![i as i32; pt_len]),
        )?;
        copy.insert_attrib(
            AttributeDomain::Point,
            "copyratio",
            AttributeColumn::from_f32(vec![ratio; pt_len]),
        )?;
        if copy.prim_count() > 0 {
            let prim_len = copy.prim_count();
            copy.insert_attrib(
                AttributeDomain::Primitive,
                "copynum",
                AttributeColumn::from_i32(vec![i as i32; prim_len]),
            )?;
            copy.insert_attrib(
                AttributeDomain::Primitive,
                "copyratio",
                AttributeColumn::from_f32(vec![ratio; prim_len]),
            )?;
        }
        copies.push(copy);
    }

    let refs: Vec<&Geometry> = copies.iter().collect();
    eval_merge(&refs)
}
