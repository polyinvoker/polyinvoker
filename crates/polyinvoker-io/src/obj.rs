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
    let _ = writeln!(
        out,
        "# Generated by PolyInvoker v{}",
        env!("CARGO_PKG_VERSION")
    );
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

/// Parses a Wavefront `.obj` string into a [`Geometry`] with default `1e-5` coincident-vertex seam welding.
pub fn import_obj_str(src: &str) -> Result<Geometry, IoError> {
    import_obj_str_with_weld(src, 1e-5)
}

/// Parses a Wavefront `.obj` string into a [`Geometry`], deriving seam-welding tolerance
/// from the raw vertex bounding-box diagonal (`(diag * 2.5e-6).clamp(1e-7, 1e-5)`).
pub fn import_obj_str_with_auto_weld(src: &str) -> Result<Geometry, IoError> {
    import_obj_str_impl(src, 0.0, true)
}

/// Parses a Wavefront `.obj` string into a [`Geometry`], supporting triangles, quads, arbitrary n-gons,
/// polylines (`l`), `v/vt/vn` / `v//vn` / `v/vt`, negative relative indices (`-1`), `usemtl`, and `o`/`g`.
pub fn import_obj_str_with_weld(src: &str, weld_distance: f32) -> Result<Geometry, IoError> {
    import_obj_str_impl(src, weld_distance, false)
}

fn import_obj_str_impl(
    src: &str,
    weld_distance: f32,
    auto_weld: bool,
) -> Result<Geometry, IoError> {
    use std::collections::HashMap;

    let mut raw_positions: Vec<Vec3> = Vec::new();
    let mut raw_uvs: Vec<Vec2> = Vec::new();
    let mut raw_normals: Vec<Vec3> = Vec::new();

    let mut v2p: Vec<u32> = Vec::new();
    let mut offsets: Vec<u32> = vec![0];
    let mut kinds: Vec<PrimKind> = Vec::new();
    let mut vtx_uvs: Vec<Vec2> = Vec::new();
    let mut vtx_normals: Vec<Vec3> = Vec::new();
    let mut any_vtx_uv = false;
    let mut any_vtx_n = false;

    let mut cur_material = "default".to_string();
    let mut cur_node_name: Option<String> = None;
    let mut prim_materials: Vec<String> = Vec::new();
    let mut prim_nodes: Vec<String> = Vec::new();
    let mut saw_any_material = false;
    let mut saw_any_node = false;

    let resolve_idx =
        |tok: &str, len: usize, label: &str, line_no: usize| -> Result<usize, IoError> {
            let raw: isize = tok.parse().map_err(|_| {
                IoError::ObjImport(format!(
                    "line {}: invalid {label} index '{tok}'",
                    line_no + 1
                ))
            })?;
            let idx = if raw > 0 {
                (raw as usize).checked_sub(1)
            } else if raw < 0 {
                let back = (-raw) as usize;
                len.checked_sub(back)
            } else {
                None
            };
            match idx {
                Some(i) if i < len => Ok(i),
                _ => Err(IoError::ObjImport(format!(
                    "line {}: {label} index {raw} out of bounds (count = {len})",
                    line_no + 1
                ))),
            }
        };

    for (line_no, raw_line) in src.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(cmd) = parts.next() else {
            continue;
        };

        match cmd {
            "v" => {
                let x: f32 = parts
                    .next()
                    .ok_or_else(|| {
                        IoError::ObjImport(format!("line {}: missing v.x", line_no + 1))
                    })?
                    .parse()
                    .map_err(|_| {
                        IoError::ObjImport(format!("line {}: invalid v.x", line_no + 1))
                    })?;
                let y: f32 = parts
                    .next()
                    .ok_or_else(|| {
                        IoError::ObjImport(format!("line {}: missing v.y", line_no + 1))
                    })?
                    .parse()
                    .map_err(|_| {
                        IoError::ObjImport(format!("line {}: invalid v.y", line_no + 1))
                    })?;
                let z: f32 = parts
                    .next()
                    .ok_or_else(|| {
                        IoError::ObjImport(format!("line {}: missing v.z", line_no + 1))
                    })?
                    .parse()
                    .map_err(|_| {
                        IoError::ObjImport(format!("line {}: invalid v.z", line_no + 1))
                    })?;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err(IoError::ObjImport(format!(
                        "line {}: non-finite vertex coordinate",
                        line_no + 1
                    )));
                }
                if raw_positions.len() >= MAX_OBJ_EXPORT_POINTS {
                    return Err(IoError::ExportBudgetExceeded(format!(
                        "OBJ vertex count exceeds {MAX_OBJ_EXPORT_POINTS} safety budget"
                    )));
                }
                raw_positions.push(Vec3::new(x, y, z));
            }
            "vt" => {
                let u: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                if u.is_finite() && v.is_finite() {
                    raw_uvs.push(Vec2::new(u, v));
                } else {
                    raw_uvs.push(Vec2::ZERO);
                }
            }
            "vn" => {
                let nx: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let ny: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
                let nz: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let n = Vec3::new(nx, ny, nz);
                raw_normals.push(if n.is_finite() {
                    n.normalize_or_zero()
                } else {
                    Vec3::Y
                });
            }
            "usemtl" => {
                if let Some(m) = parts.next()
                    && !m.is_empty()
                {
                    cur_material = m.to_string();
                    saw_any_material = true;
                }
            }
            "o" | "g" => {
                if let Some(name) = parts.next()
                    && !name.is_empty()
                {
                    cur_node_name = Some(name.to_string());
                    saw_any_node = true;
                }
            }
            "f" => {
                if kinds.len() >= MAX_OBJ_EXPORT_PRIMS {
                    return Err(IoError::ExportBudgetExceeded(format!(
                        "OBJ face count exceeds {MAX_OBJ_EXPORT_PRIMS} safety budget"
                    )));
                }
                let mut face_corners: Vec<(u32, Vec2, Vec3)> = Vec::with_capacity(4);
                for corner in parts {
                    let mut segs = corner.split('/');
                    let v_tok = segs.next().unwrap_or("");
                    let p_idx = resolve_idx(v_tok, raw_positions.len(), "vertex", line_no)? as u32;
                    let uv = if let Some(vt_tok) = segs.next()
                        && !vt_tok.is_empty()
                    {
                        any_vtx_uv = true;
                        let ti = resolve_idx(vt_tok, raw_uvs.len(), "texcoord", line_no)?;
                        raw_uvs[ti]
                    } else {
                        Vec2::ZERO
                    };
                    let norm = if let Some(vn_tok) = segs.next()
                        && !vn_tok.is_empty()
                    {
                        any_vtx_n = true;
                        let ni = resolve_idx(vn_tok, raw_normals.len(), "normal", line_no)?;
                        raw_normals[ni]
                    } else {
                        Vec3::ZERO
                    };
                    face_corners.push((p_idx, uv, norm));
                }
                if face_corners.len() < 3 {
                    continue;
                }
                for (p_idx, uv, norm) in face_corners {
                    v2p.push(p_idx);
                    vtx_uvs.push(uv);
                    vtx_normals.push(norm);
                }
                offsets.push(v2p.len() as u32);
                kinds.push(PrimKind::Polygon);
                prim_materials.push(cur_material.clone());
                prim_nodes.push(cur_node_name.clone().unwrap_or_default());
            }
            "l" => {
                let mut line_pts: Vec<u32> = Vec::new();
                for tok in parts {
                    let v_tok = tok.split('/').next().unwrap_or("");
                    let p_idx = resolve_idx(v_tok, raw_positions.len(), "vertex", line_no)? as u32;
                    line_pts.push(p_idx);
                }
                if line_pts.len() >= 2 {
                    let closed = line_pts.len() >= 4 && line_pts.first() == line_pts.last();
                    if closed {
                        line_pts.pop();
                    }
                    for p_idx in line_pts {
                        v2p.push(p_idx);
                        vtx_uvs.push(Vec2::ZERO);
                        vtx_normals.push(Vec3::ZERO);
                    }
                    offsets.push(v2p.len() as u32);
                    kinds.push(PrimKind::Polyline { closed });
                    prim_materials.push(cur_material.clone());
                    prim_nodes.push(cur_node_name.clone().unwrap_or_default());
                }
            }
            _ => {}
        }
    }

    // Optional spatial-grid vertex welding (preserves per-corner Vertex @uv and @N!)
    let effective_weld = if auto_weld && !raw_positions.is_empty() {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &p in &raw_positions {
            if p.is_finite() {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let diag = if lo.is_finite() && hi.is_finite() {
            (hi - lo).length()
        } else {
            0.0
        };
        if diag.is_finite() && diag > 0.0 {
            (diag * 2.5e-6).clamp(1e-7, 1e-5)
        } else {
            1e-7
        }
    } else {
        weld_distance
    };

    let mut point_was_welded: Vec<bool> = Vec::new();
    let mut final_positions = if effective_weld > 0.0 && !raw_positions.is_empty() {
        const CELL_LO: f64 = -1.0e15;
        const CELL_HI: f64 = 1.0e15;
        let tol_d = effective_weld.max(0.0) as f64;
        let inv = 1.0 / tol_d.max(1e-12);
        let mut cell_map: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        let mut welded_pos: Vec<Vec3> = Vec::with_capacity(raw_positions.len());
        let mut remap: Vec<u32> = Vec::with_capacity(raw_positions.len());
        point_was_welded.reserve(raw_positions.len());
        let tol_sq = tol_d * tol_d;

        for &p in &raw_positions {
            let pd = p.as_dvec3();
            let sx = pd.x * inv;
            let sy = pd.y * inv;
            let sz = pd.z * inv;
            if !p.is_finite()
                || !sx.is_finite()
                || !sy.is_finite()
                || !sz.is_finite()
                || !(CELL_LO..=CELL_HI).contains(&sx)
                || !(CELL_LO..=CELL_HI).contains(&sy)
                || !(CELL_LO..=CELL_HI).contains(&sz)
            {
                let id = welded_pos.len() as u32;
                welded_pos.push(p);
                point_was_welded.push(false);
                remap.push(id);
                continue;
            }
            let cx = sx.round() as i64;
            let cy = sy.round() as i64;
            let cz = sz.round() as i64;
            let mut found = None;
            'nbr: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let (Some(nx), Some(ny), Some(nz)) =
                            (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                            && let Some(bucket) = cell_map.get(&(nx, ny, nz))
                        {
                            for &cand in bucket {
                                if welded_pos[cand as usize].as_dvec3().distance_squared(pd)
                                    <= tol_sq
                                {
                                    found = Some(cand);
                                    break 'nbr;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(existing) = found {
                point_was_welded[existing as usize] = true;
                remap.push(existing);
            } else {
                let id = welded_pos.len() as u32;
                welded_pos.push(p);
                point_was_welded.push(false);
                cell_map.entry((cx, cy, cz)).or_default().push(id);
                remap.push(id);
            }
        }
        for pt in &mut v2p {
            *pt = remap[*pt as usize];
        }
        welded_pos
    } else {
        raw_positions
    };

    // Strip any degenerate collapsed faces after welding (e.g. duplicate corners within one face)
    let mut clean_v2p = Vec::with_capacity(v2p.len());
    let mut clean_offsets = vec![0u32];
    let mut clean_kinds = Vec::with_capacity(kinds.len());
    let mut clean_uvs = Vec::with_capacity(vtx_uvs.len());
    let mut clean_normals = Vec::with_capacity(vtx_normals.len());
    let mut clean_mats = Vec::with_capacity(prim_materials.len());
    let mut clean_nodes = Vec::with_capacity(prim_nodes.len());

    for (pi, &kind) in kinds.iter().enumerate() {
        let s = offsets[pi] as usize;
        let e = offsets[pi + 1] as usize;
        match kind {
            PrimKind::Polygon => {
                let mut corners: Vec<usize> = Vec::with_capacity(e - s);
                for vi in s..e {
                    if corners
                        .last()
                        .is_none_or(|&prev_vi| v2p[prev_vi] != v2p[vi])
                    {
                        corners.push(vi);
                    }
                }
                while corners.len() > 2
                    && v2p[*corners.first().unwrap()] == v2p[*corners.last().unwrap()]
                {
                    corners.pop();
                }
                if corners.len() < 3 {
                    continue;
                }
                for vi in corners {
                    clean_v2p.push(v2p[vi]);
                    if any_vtx_uv {
                        clean_uvs.push(vtx_uvs[vi]);
                    }
                    if any_vtx_n {
                        clean_normals.push(vtx_normals[vi]);
                    }
                }
                clean_offsets.push(clean_v2p.len() as u32);
                clean_kinds.push(PrimKind::Polygon);
                clean_mats.push(prim_materials[pi].clone());
                clean_nodes.push(prim_nodes[pi].clone());
            }
            _ => {
                for vi in s..e {
                    clean_v2p.push(v2p[vi]);
                    if any_vtx_uv {
                        clean_uvs.push(vtx_uvs[vi]);
                    }
                    if any_vtx_n {
                        clean_normals.push(vtx_normals[vi]);
                    }
                }
                clean_offsets.push(clean_v2p.len() as u32);
                clean_kinds.push(kind);
                clean_mats.push(prim_materials[pi].clone());
                clean_nodes.push(prim_nodes[pi].clone());
            }
        }
    }

    // Split any non-manifold edges or pinch vertices introduced when distinct shells kiss under welding.
    if effective_weld > 0.0 && !clean_kinds.is_empty() && !point_was_welded.is_empty() {
        crate::weld::resolve_non_manifold_polygons(
            &mut final_positions,
            &mut clean_v2p,
            &clean_offsets,
            &clean_kinds,
            &point_was_welded,
            2_000_000,
        )?;
    }

    let topo = Topology::from_raw(clean_v2p, clean_offsets, clean_kinds)?;
    let mut geo = Geometry::from_raw(final_positions, topo)?;
    if any_vtx_uv {
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(clean_uvs),
        )?;
    }
    if any_vtx_n {
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "N",
            AttributeColumn::from_vec3(clean_normals),
        )?;
    }
    if saw_any_material && !clean_mats.is_empty() {
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(clean_mats),
        )?;
    }
    if saw_any_node && !clean_nodes.is_empty() {
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "node_name",
            AttributeColumn::from_strings(clean_nodes),
        )?;
    }
    geo.validate()?;
    Ok(geo)
}

/// Reads and parses a Wavefront `.obj` file from disk into a [`Geometry`] with default `1e-5` m welding.
pub fn import_obj_file(path: impl AsRef<std::path::Path>) -> Result<Geometry, IoError> {
    import_obj_file_with_weld(path, 1e-5)
}

/// Reads and parses a Wavefront `.obj` file from disk into a [`Geometry`] with adaptive AABB-scaled welding.
pub fn import_obj_file_auto_weld(path: impl AsRef<std::path::Path>) -> Result<Geometry, IoError> {
    let p = path.as_ref();
    let meta = std::fs::metadata(p).map_err(|source| IoError::Fs {
        path: p.to_path_buf(),
        source,
    })?;
    if meta.len() > 256 * 1024 * 1024 {
        return Err(IoError::ExportBudgetExceeded(format!(
            "OBJ file '{}' ({} bytes) exceeds 256 MiB safety cap",
            p.display(),
            meta.len()
        )));
    }
    let text = std::fs::read_to_string(p).map_err(|source| IoError::Fs {
        path: p.to_path_buf(),
        source,
    })?;
    import_obj_str_with_auto_weld(&text)
}

/// Reads and parses a Wavefront `.obj` file from disk into a [`Geometry`] with explicit vertex welding tolerance.
pub fn import_obj_file_with_weld(
    path: impl AsRef<std::path::Path>,
    weld_distance: f32,
) -> Result<Geometry, IoError> {
    let p = path.as_ref();
    let meta = std::fs::metadata(p).map_err(|source| IoError::Fs {
        path: p.to_path_buf(),
        source,
    })?;
    if meta.len() > 256 * 1024 * 1024 {
        return Err(IoError::ExportBudgetExceeded(format!(
            "OBJ file '{}' ({} bytes) exceeds 256 MiB safety cap",
            p.display(),
            meta.len()
        )));
    }
    let text = std::fs::read_to_string(p).map_err(|source| IoError::Fs {
        path: p.to_path_buf(),
        source,
    })?;
    import_obj_str_with_weld(&text, weld_distance)
}

#[cfg(test)]
mod obj_import_tests {
    use super::*;

    #[test]
    fn obj_import_supports_ngons_negative_indices_normals_uvs_and_roundtrips() {
        let src = r#"
            # Simple quad + triangle pyramid with negative indices
            o pyramid_part
            usemtl stone
            v -0.5 0.0 -0.5
            v  0.5 0.0 -0.5
            v  0.5 0.0  0.5
            v -0.5 0.0  0.5
            v  0.0 1.0  0.0
            vt 0.0 0.0
            vt 1.0 0.0
            vn 0.0 -1.0 0.0
            f 4/1/1 3/2/1 2/1/1 1/2/1
            f -5 -4 -1
            f 2 3 5
            f 3 4 5
            f 4 1 5
        "#;
        let geo = import_obj_str(src).unwrap();
        assert_eq!(geo.point_count(), 5);
        assert_eq!(geo.prim_count(), 5);
        let exported = try_to_obj_string(&geo).unwrap();
        let reimported = import_obj_str(&exported).unwrap();
        assert_eq!(reimported.point_count(), 5);
        assert_eq!(reimported.prim_count(), 5);
    }
}
