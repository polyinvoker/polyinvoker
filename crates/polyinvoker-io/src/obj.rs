use std::borrow::Cow;
use std::fmt::Write as _;

use glam::{Mat3, Vec2, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, MAX_PROTOTYPE_DEPTH, PrimKind, Topology,
};

use crate::error::IoError;

const MAX_OBJ_EXPORT_POINTS: usize = 2_000_000;
const MAX_OBJ_EXPORT_PRIMS: usize = 2_000_000;

/// Exports a [`Geometry`] to Wavefront `.obj` ASCII format with strict non-finite and instance-expansion budget checks.
pub fn try_to_obj_string(geo: &Geometry) -> Result<String, IoError> {
    if geo.has_nan_or_inf() {
        return Err(IoError::NonFiniteGeometry(
            "cannot export non-finite (NaN/Inf) geometry to .obj".to_string(),
        ));
    }
    let resolved = bake_instances_for_obj(geo)?;
    Ok(format_obj_direct(resolved.as_ref()))
}

/// Exports a [`Geometry`] to Wavefront `.obj` ASCII format, preserving quads, N-gons, polylines, UVs, normals, and primitive groups,
/// and baking packed instances within the safety budget.
pub fn to_obj_string(geo: &Geometry) -> String {
    match bake_instances_for_obj(geo) {
        Ok(resolved) => format_obj_direct(resolved.as_ref()),
        Err(_) => format_obj_direct(geo),
    }
}

struct ObjBakeAccum {
    positions: Vec<Vec3>,
    v2p: Vec<u32>,
    offsets: Vec<u32>,
    kinds: Vec<PrimKind>,
    vtx_uvs: Vec<Vec2>,
    vtx_normals: Vec<Vec3>,
    saw_uv: bool,
    saw_normal: bool,
    group_masks: Vec<(String, Vec<bool>)>,
}

#[allow(clippy::too_many_arguments)]
fn expand_geo_into_obj(
    geo: &Geometry,
    world_offset: Vec3,
    linear_mat: Mat3,
    normal_mat: Mat3,
    flip_winding: bool,
    inherited_groups: &[bool],
    depth: usize,
    acc: &mut ObjBakeAccum,
) -> Result<(), IoError> {
    if depth > MAX_PROTOTYPE_DEPTH {
        return Err(IoError::ExportBudgetExceeded(format!(
            "instance nesting exceeds maximum .obj export depth ({MAX_PROTOTYPE_DEPTH})"
        )));
    }

    let mut non_inst_pt = vec![false; geo.point_count()];
    let mut inst_pt = vec![false; geo.point_count()];
    for pi in 0..geo.prim_count() {
        let is_inst = matches!(geo.topology.prim_kind(pi), PrimKind::Instance { .. });
        for &pt in geo.topology.prim_points(pi) {
            if let Some(slot) = if is_inst {
                inst_pt.get_mut(pt as usize)
            } else {
                non_inst_pt.get_mut(pt as usize)
            } {
                *slot = true;
            }
        }
    }

    let in_pos = geo.positions();
    let mut pt_remap: Vec<Option<u32>> = vec![None; geo.point_count()];
    for (idx, &p) in in_pos.iter().enumerate() {
        if non_inst_pt[idx] || !inst_pt[idx] {
            if acc.positions.len() >= MAX_OBJ_EXPORT_POINTS {
                return Err(IoError::ExportBudgetExceeded(format!(
                    "expanded .obj point count exceeds {MAX_OBJ_EXPORT_POINTS} budget; export to .glb or .usda for compact instancing"
                )));
            }
            let mapped = u32::try_from(acc.positions.len()).map_err(|_| {
                IoError::ExportBudgetExceeded("expanded .obj point index exceeds u32::MAX".into())
            })?;
            acc.positions.push(world_offset + linear_mat * p);
            pt_remap[idx] = Some(mapped);
        }
    }

    let vtx_uv = geo
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(AttributeColumn::as_vec2);
    let pt_uv = geo
        .get_attrib(AttributeDomain::Point, "uv")
        .and_then(AttributeColumn::as_vec2);
    let vtx_n = geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3);
    let pt_n = geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    if vtx_uv.is_some() || pt_uv.is_some() {
        acc.saw_uv = true;
    }
    if vtx_n.is_some() || pt_n.is_some() {
        acc.saw_normal = true;
    }
    let face_normals = if vtx_n.is_none() && pt_n.is_none() {
        Some(geo.compute_prim_normals())
    } else {
        None
    };

    for pi in 0..geo.prim_count() {
        let mut active_groups: Vec<bool> = inherited_groups.to_vec();
        if depth == 0 {
            for (gi, (gname, _)) in acc.group_masks.iter().enumerate() {
                if let Some(grp) = geo.get_group(gname)
                    && grp.domain == AttributeDomain::Primitive
                    && grp.mask.get(pi).copied().unwrap_or(false)
                {
                    active_groups[gi] = true;
                }
            }
        }

        let range = geo.topology.prim_vertex_range(pi);
        match geo.topology.prim_kind(pi) {
            PrimKind::Polygon => {
                if range.len() < 3 {
                    continue;
                }
                if acc.kinds.len() >= MAX_OBJ_EXPORT_PRIMS {
                    return Err(IoError::ExportBudgetExceeded(format!(
                        "expanded .obj primitive count exceeds {MAX_OBJ_EXPORT_PRIMS} budget; export to .glb or .usda for compact instancing"
                    )));
                }
                let v_indices: Vec<usize> = if flip_winding {
                    let mut v: Vec<usize> = range.collect();
                    v[1..].reverse();
                    v
                } else {
                    range.collect()
                };
                for v_idx in v_indices {
                    let orig_pt = geo.topology.vertex_to_point[v_idx] as usize;
                    let Some(new_pt) = pt_remap[orig_pt] else {
                        continue;
                    };
                    acc.v2p.push(new_pt);
                    let uv = vtx_uv
                        .and_then(|u| u.get(v_idx).copied())
                        .or_else(|| pt_uv.and_then(|u| u.get(orig_pt).copied()))
                        .unwrap_or(Vec2::ZERO);
                    acc.vtx_uvs.push(uv);
                    let local_n = vtx_n
                        .and_then(|n| n.get(v_idx).copied())
                        .or_else(|| pt_n.and_then(|n| n.get(orig_pt).copied()))
                        .or_else(|| face_normals.as_ref().and_then(|fn_v| fn_v.get(pi).copied()))
                        .unwrap_or(Vec3::Y);
                    let mut wn = (normal_mat * local_n).normalize_or_zero();
                    if flip_winding && vtx_n.is_none() && pt_n.is_none() {
                        wn = -wn;
                    }
                    acc.vtx_normals.push(wn);
                }
                let next_off = u32::try_from(acc.v2p.len()).map_err(|_| {
                    IoError::ExportBudgetExceeded(
                        "expanded .obj vertex count exceeds u32::MAX".into(),
                    )
                })?;
                acc.offsets.push(next_off);
                acc.kinds.push(PrimKind::Polygon);
                for (gi, (_, mask)) in acc.group_masks.iter_mut().enumerate() {
                    mask.push(active_groups[gi]);
                }
            }
            PrimKind::Polyline { closed } => {
                if range.len() < 2 {
                    continue;
                }
                if acc.kinds.len() >= MAX_OBJ_EXPORT_PRIMS {
                    return Err(IoError::ExportBudgetExceeded(format!(
                        "expanded .obj primitive count exceeds {MAX_OBJ_EXPORT_PRIMS} budget"
                    )));
                }
                for v_idx in range {
                    let orig_pt = geo.topology.vertex_to_point[v_idx] as usize;
                    let Some(new_pt) = pt_remap[orig_pt] else {
                        continue;
                    };
                    acc.v2p.push(new_pt);
                    acc.vtx_uvs.push(Vec2::ZERO);
                    acc.vtx_normals.push(Vec3::ZERO);
                }
                let next_off = u32::try_from(acc.v2p.len()).map_err(|_| {
                    IoError::ExportBudgetExceeded(
                        "expanded .obj vertex count exceeds u32::MAX".into(),
                    )
                })?;
                acc.offsets.push(next_off);
                acc.kinds.push(PrimKind::Polyline { closed });
                for (gi, (_, mask)) in acc.group_masks.iter_mut().enumerate() {
                    mask.push(active_groups[gi]);
                }
            }
            PrimKind::Instance { .. } => {
                if let Some((asset_id, t, r, s)) = geo.instance_trs(pi)
                    && let Some(proto) = geo.prototypes.get(asset_id as usize)
                {
                    let inst_linear = linear_mat * (Mat3::from_quat(r) * Mat3::from_diagonal(s));
                    let det = inst_linear.determinant();
                    let inst_normal = if det.abs() > 1e-10 {
                        inst_linear.inverse().transpose()
                    } else {
                        inst_linear
                    };
                    let inst_offset = world_offset + linear_mat * t;
                    expand_geo_into_obj(
                        proto,
                        inst_offset,
                        inst_linear,
                        inst_normal,
                        det < 0.0,
                        &active_groups,
                        depth + 1,
                        acc,
                    )?;
                }
            }
        }
    }

    Ok(())
}

fn bake_instances_for_obj(geo: &Geometry) -> Result<Cow<'_, Geometry>, IoError> {
    let has_instances = (0..geo.prim_count())
        .any(|i| matches!(geo.topology.prim_kind(i), PrimKind::Instance { .. }));
    if !has_instances {
        return Ok(Cow::Borrowed(geo));
    }

    let root_prim_groups: Vec<(String, Vec<bool>)> = geo
        .groups
        .iter()
        .filter(|(_, g)| g.domain == AttributeDomain::Primitive)
        .map(|(k, _)| (k.clone(), Vec::new()))
        .collect();
    let init_groups = vec![false; root_prim_groups.len()];
    let mut acc = ObjBakeAccum {
        positions: Vec::new(),
        v2p: Vec::new(),
        offsets: vec![0],
        kinds: Vec::new(),
        vtx_uvs: Vec::new(),
        vtx_normals: Vec::new(),
        saw_uv: false,
        saw_normal: false,
        group_masks: root_prim_groups,
    };

    expand_geo_into_obj(
        geo,
        Vec3::ZERO,
        Mat3::IDENTITY,
        Mat3::IDENTITY,
        false,
        &init_groups,
        0,
        &mut acc,
    )?;

    let topo = Topology::from_raw(acc.v2p, acc.offsets, acc.kinds)?;
    let mut baked = Geometry::from_raw(acc.positions, topo)?;
    if acc.saw_uv {
        baked.insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(acc.vtx_uvs),
        )?;
    }
    if acc.saw_normal {
        baked.insert_attrib(
            AttributeDomain::Vertex,
            "N",
            AttributeColumn::from_vec3(acc.vtx_normals),
        )?;
    }
    for (gname, mask) in acc.group_masks {
        baked.insert_group(gname, AttributeDomain::Primitive, mask)?;
    }
    Ok(Cow::Owned(baked))
}

fn fmt_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn format_obj_direct(geo: &Geometry) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Generated by PolyInvoker v0.1.0");
    let _ = writeln!(
        out,
        "# Points: {}, Vertices: {}, Primitives: {}",
        geo.point_count(),
        geo.vertex_count(),
        geo.prim_count()
    );

    for p in geo.positions() {
        let _ = writeln!(
            out,
            "v {:.6} {:.6} {:.6}",
            fmt_f32(p.x),
            fmt_f32(p.y),
            fmt_f32(p.z)
        );
    }

    #[derive(Clone, Copy)]
    enum AttrSource {
        None,
        Vertex,
        Point,
        PrimitiveComputed,
    }

    let uv_source = if geo
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(|c| c.as_vec2())
        .is_some()
    {
        AttrSource::Vertex
    } else if geo
        .get_attrib(AttributeDomain::Point, "uv")
        .and_then(|c| c.as_vec2())
        .is_some()
    {
        AttrSource::Point
    } else {
        AttrSource::None
    };

    match uv_source {
        AttrSource::Vertex => {
            for uv in geo
                .get_attrib(AttributeDomain::Vertex, "uv")
                .unwrap()
                .as_vec2()
                .unwrap()
            {
                let _ = writeln!(out, "vt {:.6} {:.6}", uv.x, uv.y);
            }
        }
        AttrSource::Point => {
            for uv in geo
                .get_attrib(AttributeDomain::Point, "uv")
                .unwrap()
                .as_vec2()
                .unwrap()
            {
                let _ = writeln!(out, "vt {:.6} {:.6}", uv.x, uv.y);
            }
        }
        AttrSource::None | AttrSource::PrimitiveComputed => {}
    }

    let has_polygons =
        (0..geo.prim_count()).any(|i| geo.topology.prim_kind(i) == PrimKind::Polygon);
    let n_source = if geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(|c| c.as_vec3())
        .is_some()
    {
        AttrSource::Vertex
    } else if geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(|c| c.as_vec3())
        .is_some()
    {
        AttrSource::Point
    } else if has_polygons {
        AttrSource::PrimitiveComputed
    } else {
        AttrSource::None
    };

    match n_source {
        AttrSource::Vertex => {
            for n in geo
                .get_attrib(AttributeDomain::Vertex, "N")
                .unwrap()
                .as_vec3()
                .unwrap()
            {
                let _ = writeln!(out, "vn {:.6} {:.6} {:.6}", n.x, n.y, n.z);
            }
        }
        AttrSource::Point => {
            for n in geo
                .get_attrib(AttributeDomain::Point, "N")
                .unwrap()
                .as_vec3()
                .unwrap()
            {
                let _ = writeln!(out, "vn {:.6} {:.6} {:.6}", n.x, n.y, n.z);
            }
        }
        AttrSource::PrimitiveComputed => {
            for n in geo.compute_prim_normals() {
                let _ = writeln!(out, "vn {:.6} {:.6} {:.6}", n.x, n.y, n.z);
            }
        }
        AttrSource::None => {}
    }

    let prim_groups: Vec<(&str, &[bool])> = geo
        .groups
        .iter()
        .filter(|(_, g)| g.domain == AttributeDomain::Primitive)
        .map(|(k, g)| (k.as_str(), g.mask.as_slice()))
        .collect();
    let mut active_group_tag = String::new();

    for prim_idx in 0..geo.prim_count() {
        if !prim_groups.is_empty() {
            let mut member_names = Vec::new();
            for &(gname, mask) in &prim_groups {
                if mask[prim_idx] {
                    member_names.push(gname);
                }
            }
            let tag = if member_names.is_empty() {
                "default".to_string()
            } else {
                member_names.join(" ")
            };
            if tag != active_group_tag {
                let _ = writeln!(out, "g {tag}");
                active_group_tag = tag;
            }
        }

        let range = geo.topology.prim_vertex_range(prim_idx);
        match geo.topology.prim_kind(prim_idx) {
            PrimKind::Polygon => {
                if range.len() < 3 {
                    continue;
                }
                let _ = write!(out, "f");
                for v_idx in range {
                    let pt_1 = geo.topology.vertex_to_point[v_idx] as usize + 1;
                    let uv_1 = match uv_source {
                        AttrSource::Vertex => Some(v_idx + 1),
                        AttrSource::Point => Some(pt_1),
                        _ => None,
                    };
                    let n_1 = match n_source {
                        AttrSource::Vertex => Some(v_idx + 1),
                        AttrSource::Point => Some(pt_1),
                        AttrSource::PrimitiveComputed => Some(prim_idx + 1),
                        AttrSource::None => None,
                    };
                    match (uv_1, n_1) {
                        (Some(t), Some(n)) => {
                            let _ = write!(out, " {pt_1}/{t}/{n}");
                        }
                        (Some(t), None) => {
                            let _ = write!(out, " {pt_1}/{t}");
                        }
                        (None, Some(n)) => {
                            let _ = write!(out, " {pt_1}//{n}");
                        }
                        (None, None) => {
                            let _ = write!(out, " {pt_1}");
                        }
                    }
                }
                let _ = writeln!(out);
            }
            PrimKind::Polyline { closed } => {
                if range.len() < 2 {
                    continue;
                }
                let first_pt = geo.topology.vertex_to_point[range.start] + 1;
                let _ = write!(out, "l");
                for v_idx in range {
                    let pt_1 = geo.topology.vertex_to_point[v_idx] + 1;
                    let _ = write!(out, " {pt_1}");
                }
                if closed {
                    let _ = write!(out, " {first_pt}");
                }
                let _ = writeln!(out);
            }
            PrimKind::Instance { .. } => {}
        }
    }

    out
}
