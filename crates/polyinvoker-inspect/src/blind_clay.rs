//! Double-blind Clay mesh normalizer for format-agnostic visual evaluation.

use glam::{Mat3, Quat, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, MAX_PROTOTYPE_DEPTH, PrimKind, Topology,
};

use crate::error::InspectError;

fn is_collider_prim_at(geo: &Geometry, p_idx: usize) -> bool {
    for attr_name in ["collider", "extra_collider"] {
        if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, attr_name) {
            if let Some(iv) = col.as_i32()
                && iv.get(p_idx).copied().unwrap_or(0) != 0
            {
                return true;
            }
            if let Some(fv) = col.as_f32()
                && fv.get(p_idx).copied().unwrap_or(0.0).abs() > 1e-6
            {
                return true;
            }
            if let Some(bv) = col.as_bool()
                && bv.get(p_idx).copied().unwrap_or(false)
            {
                return true;
            }
        }
    }
    if let Some(names) = geo
        .get_attrib(AttributeDomain::Primitive, "node_name")
        .and_then(AttributeColumn::as_strings)
        && let Some(raw) = names.get(p_idx)
    {
        let lower = raw.trim().to_ascii_lowercase();
        if lower.starts_with("collider")
            || lower.starts_with("ucx_")
            || lower.ends_with("-convcolonly")
        {
            return true;
        }
    }
    false
}

const MAX_EXPANDED_BLIND_POLYS: usize = 250_000;

struct ExpandedVisualAccum {
    positions: Vec<Vec3>,
    v2p: Vec<u32>,
    offsets: Vec<u32>,
    kinds: Vec<PrimKind>,
    vtx_normals: Vec<Vec3>,
    all_have_normals: bool,
}

fn collect_visual_polygons_recursive(
    geo: &Geometry,
    offset: Vec3,
    linear: Mat3,
    normal_mat: Mat3,
    flip_winding: bool,
    depth: usize,
    acc: &mut ExpandedVisualAccum,
) {
    if depth > MAX_PROTOTYPE_DEPTH || acc.kinds.len() >= MAX_EXPANDED_BLIND_POLYS {
        return;
    }

    let in_pos = geo.positions();
    let vtx_n = geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3);
    let pt_n = geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let has_local_n = vtx_n.is_some() || pt_n.is_some();

    let mut pt_remap: Vec<Option<u32>> = vec![None; geo.point_count()];

    let orient_col = geo
        .get_attrib(AttributeDomain::Point, "orient")
        .and_then(AttributeColumn::as_quat);
    let pscale_col = geo
        .get_attrib(AttributeDomain::Point, "pscale")
        .and_then(AttributeColumn::as_f32);
    let scale_col = geo
        .get_attrib(AttributeDomain::Point, "scale")
        .and_then(AttributeColumn::as_vec3);

    for p_idx in 0..geo.prim_count() {
        if acc.kinds.len() >= MAX_EXPANDED_BLIND_POLYS {
            break;
        }
        if is_collider_prim_at(geo, p_idx) {
            continue;
        }
        match geo.topology.prim_kind(p_idx) {
            PrimKind::Polygon => {
                let v_range = geo.topology.prim_vertex_range(p_idx);
                if v_range.len() < 3 {
                    continue;
                }
                if !has_local_n {
                    acc.all_have_normals = false;
                }
                let mut v_indices: Vec<usize> = v_range.collect();
                if flip_winding {
                    v_indices[1..].reverse();
                }
                for vi in v_indices {
                    let orig_pt = geo.topology.vertex_to_point[vi] as usize;
                    let mapped_pt = match pt_remap[orig_pt] {
                        Some(id) => id,
                        None => {
                            let id = acc.positions.len() as u32;
                            acc.positions.push(offset + linear * in_pos[orig_pt]);
                            pt_remap[orig_pt] = Some(id);
                            id
                        }
                    };
                    acc.v2p.push(mapped_pt);
                    if let Some(vn) = vtx_n {
                        acc.vtx_normals
                            .push((normal_mat * vn[vi]).normalize_or_zero());
                    } else if let Some(pn) = pt_n {
                        acc.vtx_normals
                            .push((normal_mat * pn[orig_pt]).normalize_or_zero());
                    } else {
                        acc.vtx_normals.push(Vec3::ZERO);
                    }
                }
                acc.offsets.push(acc.v2p.len() as u32);
                acc.kinds.push(PrimKind::Polygon);
            }
            PrimKind::Instance { asset_id } => {
                let Some(proto) = geo.prototypes.get(asset_id as usize) else {
                    continue;
                };
                let Some(&pt_u32) = geo.topology.prim_points(p_idx).first() else {
                    continue;
                };
                let pt = pt_u32 as usize;
                let t = in_pos.get(pt).copied().unwrap_or(Vec3::ZERO);
                let q = orient_col
                    .and_then(|c| c.get(pt).copied())
                    .unwrap_or(Quat::IDENTITY);
                let q_norm = if q.length_squared() > 1e-12 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                };
                let pscale = pscale_col.and_then(|c| c.get(pt).copied()).unwrap_or(1.0);
                let s_vec = scale_col
                    .and_then(|c| c.get(pt).copied())
                    .unwrap_or(Vec3::ONE)
                    * pscale;
                let local_lin = Mat3::from_quat(q_norm) * Mat3::from_diagonal(s_vec);
                let next_lin = linear * local_lin;
                let det = next_lin.determinant();
                if det.abs() < 1e-10 {
                    continue;
                }
                let next_flip = det < 0.0;
                let next_nmat = next_lin.inverse().transpose();
                let next_off = offset + linear * t;
                collect_visual_polygons_recursive(
                    proto,
                    next_off,
                    next_lin,
                    next_nmat,
                    next_flip,
                    depth + 1,
                    acc,
                );
            }
            PrimKind::Polyline { .. } => {}
        }
    }
}

/// Computes `42°` area-squared Face-Weighted `Vertex` `@N` directly on a pure polygon `Geometry`.
fn compute_standard_fwn_vertex_normals(
    geo: &mut Geometry,
    crease_deg: f32,
) -> Result<(), InspectError> {
    let prim_count = geo.prim_count();
    let vtx_count = geo.vertex_count();
    if prim_count == 0 || vtx_count == 0 {
        return Ok(());
    }
    let positions = geo.positions();
    let cos_thresh = crease_deg.to_radians().cos();

    let mut face_unit_n = vec![Vec3::Y; prim_count];
    let mut face_weighted_n = vec![Vec3::ZERO; prim_count];
    let mut pt_incident_faces: Vec<Vec<u32>> = vec![Vec::new(); geo.point_count()];

    for p_idx in 0..prim_count {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        let mut newell = Vec3::ZERO;
        for i in 0..pts.len() {
            let a = positions[pts[i] as usize];
            let b = positions[pts[(i + 1) % pts.len()] as usize];
            newell.x += (a.y - b.y) * (a.z + b.z);
            newell.y += (a.z - b.z) * (a.x + b.x);
            newell.z += (a.x - b.x) * (a.y + b.y);
        }
        let twice_area = newell.length();
        if twice_area > 1e-10 {
            let n = newell / twice_area;
            let area = 0.5 * twice_area;
            face_unit_n[p_idx] = n;
            face_weighted_n[p_idx] = n * (area * area).max(1e-12);
        }
        for &pt in pts {
            pt_incident_faces[pt as usize].push(p_idx as u32);
        }
    }

    let mut out_vtx_n = vec![Vec3::Y; vtx_count];
    for p_idx in 0..prim_count {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let n_self = face_unit_n[p_idx];
        let v_range = geo.topology.prim_vertex_range(p_idx);
        for vi in v_range {
            let pt = geo.topology.vertex_to_point[vi] as usize;
            let mut acc = Vec3::ZERO;
            for &other_p in &pt_incident_faces[pt] {
                let oi = other_p as usize;
                if oi == p_idx || n_self.dot(face_unit_n[oi]) >= cos_thresh {
                    acc += face_weighted_n[oi];
                }
            }
            let norm = acc.normalize_or_zero();
            out_vtx_n[vi] = if norm == Vec3::ZERO { n_self } else { norm };
        }
    }

    geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(out_vtx_n),
    )?;
    Ok(())
}

/// Strips all metadata, colors, materials, UVs, and invisible physics colliders from `geo`,
/// expands instances into visual polygons, assigns uniform `"white_model"` plaster material,
/// and computes standard `42°` Face-Weighted Vertex `@N` when custom normals are absent.
///
/// Guarantees **zero renderer or format fingerprint leakage** in double-blind visual judging.
pub fn normalize_for_double_blind_clay(geo: &Geometry) -> Result<Geometry, InspectError> {
    let mut acc = ExpandedVisualAccum {
        positions: Vec::new(),
        v2p: Vec::new(),
        offsets: vec![0],
        kinds: Vec::new(),
        vtx_normals: Vec::new(),
        all_have_normals: true,
    };
    collect_visual_polygons_recursive(
        geo,
        Vec3::ZERO,
        Mat3::IDENTITY,
        Mat3::IDENTITY,
        false,
        0,
        &mut acc,
    );

    let poly_count = acc.kinds.len();
    let topo = Topology::from_raw(acc.v2p, acc.offsets, acc.kinds)?;
    let mut blind = Geometry::from_raw(acc.positions, topo)?;

    if poly_count > 0 {
        blind.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec!["white_model".to_string(); poly_count]),
        )?;
        let has_valid_existing_n = acc.all_have_normals
            && acc.vtx_normals.len() == blind.vertex_count()
            && acc.vtx_normals.iter().any(|n| n.length_squared() > 0.25);
        if has_valid_existing_n {
            if acc.vtx_normals.iter().all(|n| n.length_squared() > 0.25) {
                blind.insert_attrib(
                    AttributeDomain::Vertex,
                    "N",
                    AttributeColumn::from_vec3(acc.vtx_normals),
                )?;
            } else {
                // Preserve valid authored vertex normals and repair only zero/degenerate entries.
                compute_standard_fwn_vertex_normals(&mut blind, 42.0)?;
                let fallback = blind
                    .get_attrib(AttributeDomain::Vertex, "N")
                    .and_then(AttributeColumn::as_vec3)
                    .map(<[Vec3]>::to_vec)
                    .unwrap_or_else(|| vec![Vec3::Y; blind.vertex_count()]);
                let repaired: Vec<Vec3> = acc
                    .vtx_normals
                    .into_iter()
                    .zip(fallback)
                    .map(|(n, fb)| if n.length_squared() > 0.25 { n } else { fb })
                    .collect();
                blind.insert_attrib(
                    AttributeDomain::Vertex,
                    "N",
                    AttributeColumn::from_vec3(repaired),
                )?;
            }
        } else {
            compute_standard_fwn_vertex_normals(&mut blind, 42.0)?;
        }
    }
    Ok(blind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blind_normalizer_strips_colliders_and_assigns_uniform_white_model() {
        let mut geo = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            &[vec![0, 1, 2], vec![0, 2, 3]],
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "collider",
            AttributeColumn::from_i32(vec![0, 1]),
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Point,
            "Cd",
            AttributeColumn::from_vec3(vec![Vec3::X; 4]),
        )
        .unwrap();

        let blind = normalize_for_double_blind_clay(&geo).unwrap();
        assert_eq!(blind.prim_count(), 1);
        assert!(blind.get_attrib(AttributeDomain::Point, "Cd").is_none());
        assert!(blind.get_attrib(AttributeDomain::Vertex, "N").is_some());
        let mats = blind
            .get_attrib(AttributeDomain::Primitive, "material")
            .and_then(AttributeColumn::as_strings)
            .unwrap();
        assert_eq!(mats, &["white_model".to_string()]);
    }
}
