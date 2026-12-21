//! Per-piece / per-region DAG subgraph iteration (`op = "for_each"`, #55).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use glam::{Quat, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, ElementGroup, Geometry, PrimKind, Topology,
    normalize_quat_safe,
};
use polyinvoker_ops::{
    ForEachEmptyPolicy, ForEachErrorPolicy, ForEachParams, PlanarFrameAlignment, PlanarObbFrame,
    eval_merge, fit_planar_frame_with_alignment, limits::EvalLimits,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde_json::Value;

use crate::DagEngine;
use crate::error::DagError;
use crate::ir::GraphIr;

pub(crate) const MAX_FOR_EACH_DEPTH: usize = 4;
pub(crate) const MAX_FOR_EACH_TOTAL_ITERATIONS: usize = 4_096;

/// Shared atomic execution budget across nested `for_each` invocations to prevent
/// exponential CPU DoS (`1024^4`) and unbounded memory accumulation.
pub(crate) struct ForEachBudget {
    pub(crate) total_iterations: AtomicUsize,
    pub(crate) aborted: AtomicBool,
}

impl ForEachBudget {
    pub(crate) fn new() -> Self {
        Self {
            total_iterations: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PieceKey {
    Int(i32),
    Str(String),
}

/// Extracts a compacted sub-geometry containing strictly the listed `prim_indices`, preserving
/// all attributes across all 4 domains, all groups, and referenced prototypes.
fn extract_prim_subset(geo: &Geometry, prim_indices: &[usize]) -> Result<Geometry, DagError> {
    if prim_indices.is_empty() {
        let mut empty = Geometry::new();
        empty.detail_attribs = geo.detail_attribs.clone();
        return Ok(empty);
    }

    let mut pt_remap: HashMap<u32, u32> = HashMap::new();
    let mut kept_points: Vec<usize> = Vec::new();
    let mut kept_vertices: Vec<usize> = Vec::new();
    let mut vertex_to_point: Vec<u32> = Vec::new();
    let mut prim_offsets: Vec<u32> = Vec::with_capacity(prim_indices.len() + 1);
    prim_offsets.push(0);
    let mut prim_kinds: Vec<PrimKind> = Vec::with_capacity(prim_indices.len());

    for &p in prim_indices {
        let range = geo.topology.prim_vertex_range(p);
        for vi in range {
            kept_vertices.push(vi);
            let old_pt = geo.topology.vertex_to_point[vi];
            let new_pt = *pt_remap.entry(old_pt).or_insert_with(|| {
                let id = kept_points.len() as u32;
                kept_points.push(old_pt as usize);
                id
            });
            vertex_to_point.push(new_pt);
        }
        prim_offsets.push(vertex_to_point.len() as u32);
        prim_kinds.push(geo.topology.prim_kind(p));
    }

    let mut point_attribs = BTreeMap::new();
    for (k, col) in &geo.point_attribs {
        point_attribs.insert(k.clone(), col.gather(&kept_points));
    }
    let mut vertex_attribs = BTreeMap::new();
    for (k, col) in &geo.vertex_attribs {
        vertex_attribs.insert(k.clone(), col.gather(&kept_vertices));
    }
    let mut prim_attribs = BTreeMap::new();
    for (k, col) in &geo.prim_attribs {
        prim_attribs.insert(k.clone(), col.gather(prim_indices));
    }

    let mut groups = BTreeMap::new();
    for (gname, grp) in &geo.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => {
                let m: Vec<bool> = kept_points.iter().map(|&op| grp.contains(op)).collect();
                ElementGroup::new(AttributeDomain::Point, m)
            }
            AttributeDomain::Vertex => {
                let m: Vec<bool> = kept_vertices.iter().map(|&ov| grp.contains(ov)).collect();
                ElementGroup::new(AttributeDomain::Vertex, m)
            }
            AttributeDomain::Primitive => {
                let m: Vec<bool> = prim_indices.iter().map(|&op| grp.contains(op)).collect();
                ElementGroup::new(AttributeDomain::Primitive, m)
            }
            AttributeDomain::Detail => grp.clone(),
        };
        groups.insert(gname.clone(), mapped);
    }

    let out = Geometry {
        point_count: kept_points.len(),
        topology: Topology {
            vertex_to_point: Arc::new(vertex_to_point),
            prim_offsets: Arc::new(prim_offsets),
            prim_kinds: Arc::new(prim_kinds),
        },
        point_attribs,
        vertex_attribs,
        prim_attribs,
        detail_attribs: geo.detail_attribs.clone(),
        groups,
        prototypes: geo.prototypes.clone(),
    };
    out.validate().map_err(|e| DagError::NodeEval {
        node: "for_each".to_string(),
        source: polyinvoker_ops::OpError::Geo(e),
    })?;
    Ok(out)
}

/// Computes or reads the canonical planar OBB frame + surface area for a piece.
fn resolve_piece_frame_and_area(
    piece: &Geometry,
    piece_attrib: &str,
    frame_alignment: PlanarFrameAlignment,
) -> (PlanarObbFrame, f32) {
    // Compute actual polygon area sum and area-weighted normal sum (`2 * area_i * n_i`)
    let positions = piece.positions();
    let mut total_area = 0.0f32;
    let mut weighted_n = Vec3::ZERO;
    for p in 0..piece.prim_count() {
        if piece.topology.prim_kind(p) != PrimKind::Polygon {
            continue;
        }
        let pts = piece.topology.prim_points(p);
        if pts.len() < 3 {
            continue;
        }
        let o = positions[pts[0] as usize];
        let mut n = Vec3::ZERO;
        for i in 1..(pts.len() - 1) {
            n += (positions[pts[i] as usize] - o).cross(positions[pts[i + 1] as usize] - o);
        }
        let l = n.length();
        if l.is_finite() && l > 1e-12 {
            total_area += 0.5 * l;
            weighted_n += n;
        }
    }

    let has_clear_poly_normal =
        weighted_n.is_finite() && weighted_n.length() > 1e-4 * (2.0 * total_area).max(1e-8);

    // Reuse `segment_regions` planar frame attributes ONLY when iterating by `region_id`,
    // all stored fields are finite/positive, and the piece has not been subsetted/bent away
    // from the original region (e.g. via an upstream `group` filter).
    if piece_attrib == "region_id"
        && piece.prim_count() > 0
        && let (Some(orients), Some(centroids), Some(normals), Some(u_lens), Some(v_lens)) = (
            piece
                .get_attrib(AttributeDomain::Primitive, "region_orient")
                .and_then(AttributeColumn::as_quat),
            piece
                .get_attrib(AttributeDomain::Primitive, "region_centroid")
                .and_then(AttributeColumn::as_vec3),
            piece
                .get_attrib(AttributeDomain::Primitive, "region_normal")
                .and_then(AttributeColumn::as_vec3),
            piece
                .get_attrib(AttributeDomain::Primitive, "region_u_len")
                .and_then(AttributeColumn::as_f32),
            piece
                .get_attrib(AttributeDomain::Primitive, "region_v_len")
                .and_then(AttributeColumn::as_f32),
        )
        && centroids[0].is_finite()
        && normals[0].is_finite()
        && orients[0].is_finite()
        && u_lens[0].is_finite()
        && v_lens[0].is_finite()
        && u_lens[0] > 0.0
        && v_lens[0] > 0.0
    {
        let q = normalize_quat_safe(orients[0]);
        let n = normals[0].normalize_or_zero();
        let stored_area = piece
            .get_attrib(AttributeDomain::Primitive, "region_area")
            .and_then(AttributeColumn::as_f32)
            .and_then(|a| a.first().copied())
            .filter(|&a| a.is_finite() && a > 0.0);
        let area_matches = match stored_area {
            Some(sa) if total_area > 0.0 => (total_area - sa).abs() <= 0.02 * sa,
            _ => true,
        };
        let normal_matches = if has_clear_poly_normal && n != Vec3::ZERO {
            weighted_n.normalize().dot(n) >= 0.996
        } else {
            n != Vec3::ZERO
        };

        if area_matches && normal_matches {
            let u_axis = (q * Vec3::X).normalize_or_zero();
            let v_axis = (q * Vec3::Z).normalize_or_zero();
            let alignment_matches = match frame_alignment {
                PlanarFrameAlignment::WorldUp => n.y.abs() >= 0.95 || u_axis.y.abs() <= 1e-3,
                PlanarFrameAlignment::LongestEdge => u_lens[0] + 1e-4 >= v_lens[0],
            };
            if alignment_matches {
                let area = stored_area.unwrap_or(total_area);
                let thickness = piece
                    .get_attrib(AttributeDomain::Primitive, "region_size")
                    .and_then(AttributeColumn::as_vec3)
                    .and_then(|s| s.first().map(|v| v.y))
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                return (
                    PlanarObbFrame {
                        centroid: centroids[0],
                        normal: n,
                        u_axis,
                        v_axis,
                        u_len: u_lens[0],
                        v_len: v_lens[0],
                        thickness,
                        orient: q,
                    },
                    area,
                );
            }
        }
    }

    // For planar polyline pieces (including vertical XY/YZ loops), compute Newell normal.
    let mut polyline_newell = Vec3::ZERO;
    if total_area == 0.0 {
        for p in 0..piece.prim_count() {
            if !matches!(piece.topology.prim_kind(p), PrimKind::Polyline { .. }) {
                continue;
            }
            let pts = piece.topology.prim_points(p);
            if pts.len() < 3 {
                continue;
            }
            let mut acc = Vec3::ZERO;
            for i in 0..pts.len() {
                let a = positions[pts[i] as usize];
                let b = positions[pts[(i + 1) % pts.len()] as usize];
                acc.x += (a.y - b.y) * (a.z + b.z);
                acc.y += (a.z - b.z) * (a.x + b.x);
                acc.z += (a.x - b.x) * (a.y + b.y);
            }
            if acc.is_finite() {
                polyline_newell += acc;
            }
        }
    }

    let first_attr_n = piece
        .get_attrib(AttributeDomain::Primitive, "N")
        .or_else(|| piece.get_attrib(AttributeDomain::Point, "N"))
        .and_then(AttributeColumn::as_vec3)
        .and_then(|pn| pn.first().copied())
        .filter(|n| n.is_finite() && n.length_squared() > 1e-8)
        .map(Vec3::normalize);

    let n_hint = if has_clear_poly_normal {
        weighted_n.normalize()
    } else if polyline_newell.is_finite() && polyline_newell.length_squared() > 1e-10 {
        let mut n = polyline_newell.normalize();
        if let Some(an) = first_attr_n
            && n.dot(an) < -1e-4
        {
            n = -n;
        }
        n
    } else if let Some(an) = first_attr_n {
        an
    } else {
        Vec3::Y
    };
    let frame = fit_planar_frame_with_alignment(positions, n_hint, frame_alignment);
    (frame, total_area)
}

/// Applies a pure rigid transform (`p' = rot * (p + pre_offset) + post_offset`) to `geo`,
/// transporting all positions, normals, tangents, bitangents, `@up`, packed instances, and `@orient` quaternions cleanly.
fn apply_rigid_transform(geo: &mut Geometry, pre_offset: Vec3, rot: Quat, post_offset: Vec3) {
    let q = normalize_quat_safe(rot);

    // Pre-collect packed `PrimKind::Instance` anchor orientations before mutating `@P` / `@N` / `@up`.
    let mut inst_orients: Vec<(usize, Quat)> = Vec::new();
    let mut is_inst_anchor = vec![false; geo.point_count()];
    if !geo.prototypes.is_empty() && q != Quat::IDENTITY {
        for pi in 0..geo.prim_count() {
            if let Some((_, _, r_i, _)) = geo.instance_trs(pi)
                && let &[pt_raw] = geo.topology.prim_points(pi)
            {
                let pt_idx = pt_raw as usize;
                if pt_idx < geo.point_count() && !is_inst_anchor[pt_idx] {
                    is_inst_anchor[pt_idx] = true;
                    inst_orients.push((pt_idx, normalize_quat_safe(q * r_i)));
                }
            }
        }
    }

    for p in geo.positions_mut() {
        *p = post_offset + q * (*p + pre_offset);
    }
    let dir_attrs = [
        "N",
        "up",
        "tangent",
        "bitangent",
        "region_normal",
        "region_u",
        "region_v",
    ];
    for domain in [
        AttributeDomain::Point,
        AttributeDomain::Vertex,
        AttributeDomain::Primitive,
    ] {
        for aname in dir_attrs {
            if let Some(col) = geo.get_attrib_mut(domain, aname)
                && let Some(vs) = col.make_mut_vec3()
            {
                for v in vs.iter_mut() {
                    *v = (q * *v).normalize_or_zero();
                }
            }
        }
        for qname in ["orient", "region_orient"] {
            if let Some(col) = geo.get_attrib_mut(domain, qname)
                && let Some(qs) = col.make_mut_quat()
            {
                for (idx, o) in qs.iter_mut().enumerate() {
                    if domain == AttributeDomain::Point
                        && qname == "orient"
                        && idx < is_inst_anchor.len()
                        && is_inst_anchor[idx]
                    {
                        continue;
                    }
                    *o = normalize_quat_safe(q * *o);
                }
            }
        }
        if let Some(col) = geo.get_attrib_mut(domain, "region_centroid")
            && let Some(cs) = col.make_mut_vec3()
        {
            for c in cs.iter_mut() {
                *c = post_offset + q * (*c + pre_offset);
            }
        }
    }

    if !inst_orients.is_empty() {
        let pt_len = geo.point_count();
        if geo.get_attrib(AttributeDomain::Point, "orient").is_none() {
            let _ = geo.insert_attrib(
                AttributeDomain::Point,
                "orient",
                AttributeColumn::from_quat(vec![Quat::IDENTITY; pt_len]),
            );
        }
        if let Some(col) = geo.get_attrib_mut(AttributeDomain::Point, "orient")
            && let Some(qs) = col.make_mut_quat()
        {
            for &(idx, nr) in &inst_orients {
                if idx < qs.len() {
                    qs[idx] = nr;
                }
            }
        }
    }
}

fn inject_piece_detail_metadata(
    piece: &mut Geometry,
    key: &PieceKey,
    piece_idx: usize,
    piece_count: usize,
    frame: &PlanarObbFrame,
    area: f32,
) {
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_index",
        AttributeColumn::from_i32(vec![piece_idx as i32]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_count",
        AttributeColumn::from_i32(vec![piece_count as i32]),
    );
    match key {
        PieceKey::Int(v) => {
            let _ = piece.insert_attrib(
                AttributeDomain::Detail,
                "piece_id",
                AttributeColumn::from_i32(vec![*v]),
            );
        }
        PieceKey::Str(s) => {
            let _ = piece.insert_attrib(
                AttributeDomain::Detail,
                "piece_id",
                AttributeColumn::from_strings(vec![s.clone()]),
            );
        }
    }
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_area",
        AttributeColumn::from_f32(vec![area]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_u_len",
        AttributeColumn::from_f32(vec![frame.u_len]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_v_len",
        AttributeColumn::from_f32(vec![frame.v_len]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_size",
        AttributeColumn::from_vec3(vec![Vec3::new(frame.u_len, frame.thickness, frame.v_len)]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_centroid",
        AttributeColumn::from_vec3(vec![frame.centroid]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_normal",
        AttributeColumn::from_vec3(vec![frame.normal]),
    );
    let _ = piece.insert_attrib(
        AttributeDomain::Detail,
        "piece_orient",
        AttributeColumn::from_quat(vec![frame.orient]),
    );
}

fn build_auto_piece_params(
    key: &PieceKey,
    piece_idx: usize,
    piece_count: usize,
    frame: &PlanarObbFrame,
    area: f32,
) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("piece_index".to_string(), Value::from(piece_idx as i64));
    m.insert("piece_count".to_string(), Value::from(piece_count as i64));
    match key {
        PieceKey::Int(v) => {
            m.insert("piece_id".to_string(), Value::from(*v));
        }
        PieceKey::Str(s) => {
            m.insert("piece_id".to_string(), Value::String(s.clone()));
        }
    }
    if let Some(n) = serde_json::Number::from_f64(f64::from(frame.u_len)) {
        m.insert("piece_u_len".to_string(), Value::Number(n));
    }
    if let Some(n) = serde_json::Number::from_f64(f64::from(frame.v_len)) {
        m.insert("piece_v_len".to_string(), Value::Number(n));
    }
    if let Some(n) = serde_json::Number::from_f64(f64::from(area)) {
        m.insert("piece_area".to_string(), Value::Number(n));
    }
    m
}

impl DagEngine {
    pub(crate) fn eval_for_each_node(
        &self,
        parent_graph: &GraphIr,
        node_name: &str,
        params: &ForEachParams,
        input_geos: &[Arc<Geometry>],
        depth: usize,
        budget: &ForEachBudget,
    ) -> Result<Geometry, DagError> {
        if depth >= MAX_FOR_EACH_DEPTH {
            return Err(DagError::Subgraph {
                node: node_name.to_string(),
                message: format!("for_each exceeded maximum nesting depth ({MAX_FOR_EACH_DEPTH})"),
            });
        }
        if input_geos.is_empty() {
            return Err(DagError::NodeEval {
                node: node_name.to_string(),
                source: polyinvoker_ops::OpError::InputCountMismatch {
                    op: "for_each",
                    expected: "1+ (partitioned_geometry, optional_context_inputs...)",
                    actual: 0,
                },
            });
        }

        let max_allowed = (params.max_pieces as usize).min(EvalLimits::MAX_FOR_EACH_PIECES);
        if max_allowed == 0 {
            return Err(DagError::NodeEval {
                node: node_name.to_string(),
                source: polyinvoker_ops::OpError::InvalidParam {
                    op: "for_each",
                    param: "max_pieces",
                    reason: "max_pieces must be >= 1".to_string(),
                },
            });
        }

        // Resolve & validate the target subgraph ONCE prior to iterating (prevents per-piece
        // duplicate disk reads / TOCTOU races and validates target & args even on 0-piece inputs).
        let resolved_target = parent_graph.resolve_for_each_target(node_name, params)?;

        let primary = input_geos[0].as_ref();
        let prim_count = primary.prim_count();

        let group_mask: Option<Vec<bool>> = match &params.group {
            Some(gname) => {
                let grp = primary.get_group(gname).ok_or_else(|| DagError::NodeEval {
                    node: node_name.to_string(),
                    source: polyinvoker_ops::OpError::group_not_found(primary, gname),
                })?;
                if grp.domain == AttributeDomain::Primitive {
                    Some(grp.mask.as_ref().clone())
                } else {
                    let pt_mask =
                        primary
                            .resolve_point_mask(gname)
                            .ok_or_else(|| DagError::NodeEval {
                                node: node_name.to_string(),
                                source: polyinvoker_ops::OpError::group_not_found(primary, gname),
                            })?;
                    Some(
                        (0..prim_count)
                            .map(|p| {
                                let pts = primary.topology.prim_points(p);
                                !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                            })
                            .collect(),
                    )
                }
            }
            None => None,
        };

        let attr_name = params.piece_attrib.trim();
        let mut buckets: BTreeMap<PieceKey, Vec<usize>> = BTreeMap::new();
        let mut unselected_prims: Vec<usize> = Vec::new();

        if attr_name == "__prim" {
            for p in 0..prim_count {
                if group_mask.as_ref().is_some_and(|m| !m[p]) {
                    unselected_prims.push(p);
                    continue;
                }
                buckets.insert(PieceKey::Int(p as i32), vec![p]);
            }
        } else {
            let col = primary
                .get_attrib(AttributeDomain::Primitive, attr_name)
                .ok_or_else(|| DagError::NodeEval {
                    node: node_name.to_string(),
                    source: polyinvoker_ops::OpError::attrib_not_found(
                        primary,
                        "for_each",
                        "piece_attrib",
                        Some(AttributeDomain::Primitive),
                        attr_name,
                    ),
                })?;
            match col {
                AttributeColumn::I32(vals) => {
                    for (p, &v) in vals.iter().enumerate() {
                        if v < 0 || group_mask.as_ref().is_some_and(|m| !m[p]) {
                            unselected_prims.push(p);
                            continue;
                        }
                        buckets.entry(PieceKey::Int(v)).or_default().push(p);
                    }
                }
                AttributeColumn::String(vals) => {
                    for (p, s) in vals.iter().enumerate() {
                        if s.is_empty() || group_mask.as_ref().is_some_and(|m| !m[p]) {
                            unselected_prims.push(p);
                            continue;
                        }
                        buckets.entry(PieceKey::Str(s.clone())).or_default().push(p);
                    }
                }
                other => {
                    return Err(DagError::NodeEval {
                        node: node_name.to_string(),
                        source: polyinvoker_ops::OpError::InvalidParam {
                            op: "for_each",
                            param: "piece_attrib",
                            reason: format!(
                                "piece_attrib '{attr_name}' must be I32 or String on Primitive domain, got {:?}",
                                other.data_type()
                            ),
                        },
                    });
                }
            }
        }

        if buckets.len() > max_allowed {
            return Err(DagError::NodeEval {
                node: node_name.to_string(),
                source: polyinvoker_ops::OpError::InvalidParam {
                    op: "for_each",
                    param: "max_pieces",
                    reason: format!(
                        "piece count ({}) exceeds max_pieces limit ({max_allowed})",
                        buckets.len()
                    ),
                },
            });
        }

        let pieces: Vec<(PieceKey, Vec<usize>)> = buckets.into_iter().collect();
        let piece_count = pieces.len();

        let stamp_for_each_detail =
            |geo: &mut Geometry, processed: usize, skipped_ids: &[String]| {
                let _ = geo.insert_attrib(
                    AttributeDomain::Detail,
                    "for_each_piece_count",
                    AttributeColumn::from_i32(vec![piece_count as i32]),
                );
                let _ = geo.insert_attrib(
                    AttributeDomain::Detail,
                    "for_each_processed_count",
                    AttributeColumn::from_i32(vec![processed as i32]),
                );
                let _ = geo.insert_attrib(
                    AttributeDomain::Detail,
                    "for_each_skipped_count",
                    AttributeColumn::from_i32(vec![skipped_ids.len() as i32]),
                );
                if piece_count == 0 {
                    let _ = geo.insert_attrib(
                        AttributeDomain::Detail,
                        "for_each_empty_node",
                        AttributeColumn::from_strings(vec![node_name.to_string()]),
                    );
                    let empty_grp = params
                        .group
                        .clone()
                        .unwrap_or_else(|| attr_name.to_string());
                    let _ = geo.insert_attrib(
                        AttributeDomain::Detail,
                        "for_each_empty_group",
                        AttributeColumn::from_strings(vec![empty_grp]),
                    );
                }
                if !skipped_ids.is_empty() {
                    let _ = geo.insert_attrib(
                        AttributeDomain::Detail,
                        "for_each_skipped_ids",
                        AttributeColumn::from_strings(vec![skipped_ids.join(",")]),
                    );
                }
            };

        if piece_count == 0 {
            if params.on_empty == ForEachEmptyPolicy::Error {
                let grp_desc = params
                    .group
                    .as_deref()
                    .map(|g| format!("group='{g}'"))
                    .unwrap_or_else(|| "group=<none>".to_string());
                return Err(DagError::Subgraph {
                    node: node_name.to_string(),
                    message: format!(
                        "no_eligible_regions: node '{node_name}' selected 0 pieces \
                         (piece_attrib='{attr_name}', {grp_desc}, input_prims={prim_count}). \
                         Suggestion: reduce minimum region width/area thresholds, check planar segmentation, or select a smaller kit."
                    ),
                });
            }
            let mut out_empty = if params.keep_unselected && !unselected_prims.is_empty() {
                extract_prim_subset(primary, &unselected_prims)?
            } else if params.keep_unselected
                && prim_count == 0
                && primary.point_count() > 0
                && group_mask.is_none()
            {
                primary.clone()
            } else {
                let mut empty = Geometry::new();
                empty.detail_attribs = primary.detail_attribs.clone();
                empty
            };
            stamp_for_each_detail(&mut out_empty, 0, &[]);
            return Ok(out_empty);
        }

        let level_points = AtomicUsize::new(0);
        let level_prims = AtomicUsize::new(0);

        enum PieceOutcome {
            Ok(Geometry),
            Skipped { piece_label: String },
        }

        let eval_piece = |(piece_idx, (key, prim_indices)): (usize, &(PieceKey, Vec<usize>))| -> Result<PieceOutcome, DagError> {
            if budget.aborted.load(Ordering::Relaxed) {
                return Err(DagError::Subgraph {
                    node: node_name.to_string(),
                    message: "for_each aborted after exceeding safety budget".to_string(),
                });
            }
            let total_iters = budget.total_iterations.fetch_add(1, Ordering::Relaxed) + 1;
            if total_iters > MAX_FOR_EACH_TOTAL_ITERATIONS {
                budget.aborted.store(true, Ordering::Relaxed);
                return Err(DagError::Subgraph {
                    node: node_name.to_string(),
                    message: format!(
                        "for_each exceeded total nested iteration budget ({MAX_FOR_EACH_TOTAL_ITERATIONS})"
                    ),
                });
            }

            let piece_label = match key {
                PieceKey::Int(v) => v.to_string(),
                PieceKey::Str(s) => s.clone(),
            };
            let mut piece_geo = extract_prim_subset(primary, prim_indices)?;
            let (frame, area) =
                resolve_piece_frame_and_area(&piece_geo, attr_name, params.frame_alignment);
            if params.align_to_local_frame {
                apply_rigid_transform(
                    &mut piece_geo,
                    -frame.centroid,
                    frame.orient.inverse(),
                    Vec3::ZERO,
                );
            }
            inject_piece_detail_metadata(&mut piece_geo, key, piece_idx, piece_count, &frame, area);

            let auto_params = build_auto_piece_params(key, piece_idx, piece_count, &frame, area);
            let mut placeholder_names = Vec::with_capacity(input_geos.len());
            let mut preloaded: HashMap<String, Arc<Geometry>> =
                HashMap::with_capacity(input_geos.len());
            let in0_name = "__fe_in_0".to_string();
            preloaded.insert(in0_name.clone(), Arc::new(piece_geo));
            placeholder_names.push(in0_name);
            for (k, extra) in input_geos.iter().enumerate().skip(1) {
                let pname = format!("__fe_in_{k}");
                preloaded.insert(pname.clone(), Arc::clone(extra));
                placeholder_names.push(pname);
            }

            let piece_eval_res: Result<Arc<Geometry>, DagError> = (|| {
                let iter_graph = parent_graph.instantiate_for_each_iteration_from_resolved(
                    &resolved_target,
                    &params.args,
                    &placeholder_names,
                    &auto_params,
                )?;
                let iter_target = iter_graph
                    .output
                    .as_ref()
                    .map(|o| o.target.as_str())
                    .ok_or(DagError::MissingOutputTarget)?;

                self.eval_expanded_with_preloaded(
                    &iter_graph,
                    iter_target,
                    &preloaded,
                    depth + 1,
                    budget,
                )
            })();

            let result_arc = match piece_eval_res {
                Ok(arc) => arc,
                Err(err) => {
                    // Safety budget aborts must never be silently swallowed by `on_error = "skip"`.
                    if budget.aborted.load(Ordering::Relaxed) {
                        return Err(err);
                    }
                    if params.on_error == ForEachErrorPolicy::Skip {
                        return Ok(PieceOutcome::Skipped { piece_label });
                    }
                    let c = frame.centroid;
                    return Err(DagError::Subgraph {
                        node: node_name.to_string(),
                        message: format!(
                            "piece_index={piece_idx} ({attr_name}={piece_label}, prims={}, area={area:.4}m^2, centroid=[{:.3}, {:.3}, {:.3}]) failed: {err}",
                            prim_indices.len(),
                            c.x,
                            c.y,
                            c.z
                        ),
                    });
                }
            };

            let pts = result_arc.point_count();
            let prims = result_arc.prim_count();
            let acc_pts = level_points.fetch_add(pts, Ordering::Relaxed) + pts;
            let acc_prims = level_prims.fetch_add(prims, Ordering::Relaxed) + prims;
            if let Err(source) =
                EvalLimits::check_output_budget("for_each", "max_pieces", acc_prims, acc_pts)
            {
                budget.aborted.store(true, Ordering::Relaxed);
                return Err(DagError::NodeEval {
                    node: node_name.to_string(),
                    source,
                });
            }

            let mut piece_out = (*result_arc).clone();
            if params.align_to_local_frame {
                apply_rigid_transform(&mut piece_out, Vec3::ZERO, frame.orient, frame.centroid);
            }
            if params.tag_piece_index && piece_out.prim_count() > 0 {
                let _ = piece_out.insert_attrib(
                    AttributeDomain::Primitive,
                    "for_each_index",
                    AttributeColumn::from_i32(vec![piece_idx as i32; piece_out.prim_count()]),
                );
            }
            Ok(PieceOutcome::Ok(piece_out))
        };

        #[cfg(not(target_arch = "wasm32"))]
        let outcomes: Vec<PieceOutcome> = if piece_count >= 2 {
            pieces
                .iter()
                .enumerate()
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(eval_piece)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            pieces
                .iter()
                .enumerate()
                .map(eval_piece)
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(target_arch = "wasm32")]
        let outcomes: Vec<PieceOutcome> = pieces
            .iter()
            .enumerate()
            .map(eval_piece)
            .collect::<Result<Vec<_>, _>>()?;

        let mut results: Vec<Geometry> = Vec::with_capacity(outcomes.len() + 1);
        let mut skipped_ids: Vec<String> = Vec::new();
        let mut processed_count = 0usize;
        for outcome in outcomes {
            match outcome {
                PieceOutcome::Ok(geo) => {
                    processed_count += 1;
                    results.push(geo);
                }
                PieceOutcome::Skipped { piece_label } => {
                    skipped_ids.push(piece_label);
                }
            }
        }

        if params.keep_unselected {
            if !unselected_prims.is_empty() {
                let kept = extract_prim_subset(primary, &unselected_prims)?;
                results.insert(0, kept);
            } else if prim_count == 0 && primary.point_count() > 0 && group_mask.is_none() {
                results.insert(0, primary.clone());
            }
        }

        let non_empty: Vec<&Geometry> = results
            .iter()
            .filter(|g| g.point_count() > 0 || g.prim_count() > 0)
            .collect();
        let mut out_geo = if non_empty.is_empty() {
            let mut empty = Geometry::new();
            empty.detail_attribs = primary.detail_attribs.clone();
            empty
        } else {
            eval_merge(&non_empty).map_err(|source| DagError::NodeEval {
                node: node_name.to_string(),
                source,
            })?
        };
        stamp_for_each_detail(&mut out_geo, processed_count, &skipped_ids);
        Ok(out_geo)
    }
}
