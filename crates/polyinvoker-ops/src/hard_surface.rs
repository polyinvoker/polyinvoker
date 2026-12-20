use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use glam::{Vec2, Vec3};
use manifold_rust::linalg::Vec3 as MVec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::Error as MError;
use parry3d::math::Vector as PVec;
use parry3d::query::PointQuery;
use parry3d::shape::TriMesh;
use parry3d::transformation::convex_hull;
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry, PrimKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::boolean_sdf::compute_autosmooth_vertex_normals;
use crate::error::OpError;

// ============================================================================
// 1. BEVEL (Manifold Dihedral Edge Chamfer / Multi-Segment Fillet)
// ============================================================================

fn default_bevel_width() -> f32 {
    0.04
}

fn default_bevel_segments() -> u32 {
    1
}

fn default_bevel_angle() -> f32 {
    35.0
}

fn default_bevel_profile() -> f32 {
    0.5
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BevelParams {
    /// Inset width in meters along faces bordering selected sharp edges.
    #[serde(default = "default_bevel_width")]
    pub width: f32,
    /// Optional `Point` or `Primitive` scalar (`F32`/`I32`) attribute multiplying `width` per vertex
    /// (clamped `>= 0.0`, skipping edges where both endpoints evaluate to `0` so protected zones stay crisp).
    #[serde(default)]
    pub width_attrib: Option<String>,
    /// Number of chamfer/fillet divisions across each beveled edge (`1` = flat chamfer, `2..=8` = curved/profiled strip).
    #[serde(default = "default_bevel_segments")]
    pub segments: u32,
    /// Cross-section profile curvature in `[0.0, 1.0]` (`0.5` default = smooth convex fillet; `0.0..0.2` = concave classical cove molding; `0.25` = flat chamfer; `0.75..1.0` = tight superellipse hard-edge catchlight).
    #[serde(default = "default_bevel_profile")]
    pub profile: f32,
    /// Optional recessed panel-groove depth in meters (`default = 0.0`; positive values carve an inward V/U panel seam channel when `segments >= 2`, negative values raise a proud weld rib).
    #[serde(default)]
    pub groove_depth: f32,
    /// Minimum dihedral angle (degrees) between adjacent polygon normals to bevel (`35.0` default).
    #[serde(default = "default_bevel_angle")]
    pub angle_threshold_deg: f32,
    /// Optional `Point` or `Primitive` group restricting which edges are beveled.
    #[serde(default)]
    pub group: Option<String>,
    /// When `true` with a `Primitive` `group`, bevel ONLY the boundary seam edges of `group` (even on coplanar `0°` surfaces, ignoring `angle_threshold_deg`).
    #[serde(default)]
    pub only_group_border: bool,
    /// When `true`, bevel ONLY edges where adjacent faces have different `@material` tags (even on coplanar `0°` surfaces, ignoring `angle_threshold_deg`).
    #[serde(default)]
    pub only_material_seams: bool,
    /// Optional `@material` override applied specifically to newly created `bevel_faces`.
    #[serde(default)]
    pub bevel_material: Option<String>,
    /// Clamp per-corner inset distance safely below adjacent edge lengths to prevent foldovers.
    #[serde(default = "default_true")]
    pub clamp_overlap: bool,
    /// When `true`, newly generated `bevel_faces` strips also inherit upstream `Primitive` groups from their source face (default `false`: upstream groups stay strictly on the original shrunk faces while strips belong to `bevel_faces`).
    #[serde(default)]
    pub inherit_groups_on_bevel: bool,
}

impl Default for BevelParams {
    fn default() -> Self {
        Self {
            width: default_bevel_width(),
            width_attrib: None,
            segments: default_bevel_segments(),
            profile: default_bevel_profile(),
            groove_depth: 0.0,
            angle_threshold_deg: default_bevel_angle(),
            group: None,
            only_group_border: false,
            only_material_seams: false,
            bevel_material: None,
            clamp_overlap: true,
            inherit_groups_on_bevel: false,
        }
    }
}

#[inline]
fn sorted_u32_pair(u: u32, v: u32) -> (u32, u32) {
    if u < v { (u, v) } else { (v, u) }
}

pub fn eval_bevel(input: &Geometry, params: &BevelParams) -> Result<Geometry, OpError> {
    if !params.width.is_finite() || params.width < 0.0 {
        return Err(OpError::InvalidParam {
            op: "bevel",
            param: "width",
            reason: "width must be >= 0".to_string(),
        });
    }
    if params.segments == 0 || params.segments > 8 {
        return Err(OpError::InvalidParam {
            op: "bevel",
            param: "segments",
            reason: "segments must be in 1..=8".to_string(),
        });
    }

    if params.width <= 1e-6 || input.prim_count() == 0 {
        let mut out = input.clone();
        out.insert_group(
            "bevel_faces",
            AttributeDomain::Primitive,
            vec![false; out.prim_count()],
        )?;
        return Ok(out);
    }

    // Collect non-degenerate polygon faces (deduplicate consecutive duplicate vertex refs)
    let positions = input.positions();
    let mut polys: Vec<Vec<u32>> = Vec::new();
    let mut orig_prim_indices: Vec<usize> = Vec::new();
    for prim_idx in 0..input.prim_count() {
        if input.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = input.topology.prim_points(prim_idx);
        let mut clean: Vec<u32> = Vec::with_capacity(pts.len());
        for &pt in pts {
            if clean.last().copied() != Some(pt) {
                clean.push(pt);
            }
        }
        if clean.len() > 1 && clean.first() == clean.last() {
            clean.pop();
        }
        // Only treat polygons whose vertex indices are distinct as bevelable faces
        let all_distinct = (0..clean.len()).all(|i| !clean[(i + 1)..].contains(&clean[i]));
        if clean.len() >= 3 && all_distinct {
            polys.push(clean);
            orig_prim_indices.push(prim_idx);
        }
    }
    if polys.is_empty() {
        let mut out = input.clone();
        out.insert_group(
            "bevel_faces",
            AttributeDomain::Primitive,
            vec![false; out.prim_count()],
        )?;
        return Ok(out);
    }

    let num_faces = polys.len();
    let mut face_normals: Vec<Vec3> = Vec::with_capacity(num_faces);
    for poly in &polys {
        let mut n = Vec3::ZERO;
        let k = poly.len();
        let origin = positions[poly[0] as usize];
        for i in 0..k {
            let p0 = positions[poly[i] as usize] - origin;
            let p1 = positions[poly[(i + 1) % k] as usize] - origin;
            n += p0.cross(p1);
        }
        let nn = n.normalize_or_zero();
        face_normals.push(if nn == Vec3::ZERO { Vec3::Y } else { nn });
    }

    // Resolve optional Point / Primitive group mask mapped to local face indices
    let (group_prim_mask, group_pt_mask): (Option<Vec<bool>>, Option<Vec<bool>>) =
        match &params.group {
            Some(gname) => {
                let grp = input
                    .get_group(gname)
                    .ok_or_else(|| OpError::group_not_found(input, gname))?;
                match grp.domain {
                    AttributeDomain::Primitive => {
                        let mask = orig_prim_indices.iter().map(|&pi| grp.mask[pi]).collect();
                        (Some(mask), None)
                    }
                    AttributeDomain::Point => (None, Some(grp.mask.as_ref().clone())),
                    _ => (None, input.resolve_point_mask(gname)),
                }
            }
            None => (None, None),
        };

    // Map directed half-edge (u -> v) -> (local_face_idx, corner_idx); mark any duplicate directed edges as non-manifold.
    let mut half_edge_map: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
    let mut duplicate_directed_edges: HashSet<(u32, u32)> = HashSet::new();
    type EdgeFaceRecords = Vec<(usize, u32, u32)>;
    let mut edge_faces: BTreeMap<(u32, u32), EdgeFaceRecords> = BTreeMap::new();
    for (f_idx, poly) in polys.iter().enumerate() {
        let k = poly.len();
        for c in 0..k {
            let u = poly[c];
            let v = poly[(c + 1) % k];
            if half_edge_map.insert((u, v), (f_idx, c)).is_some() {
                duplicate_directed_edges.insert((u, v));
            }
            edge_faces
                .entry(sorted_u32_pair(u, v))
                .or_default()
                .push((f_idx, u, v));
        }
    }

    let profile =
        crate::limits::EvalLimits::require_range_f32("bevel", "profile", params.profile, 0.0, 1.0)?;
    let groove_depth = crate::limits::EvalLimits::require_range_f32(
        "bevel",
        "groove_depth",
        params.groove_depth,
        -100.0,
        100.0,
    )?;
    let angle_deg = crate::limits::EvalLimits::require_range_f32(
        "bevel",
        "angle_threshold_deg",
        params.angle_threshold_deg,
        0.0,
        179.9,
    )?;
    let angle_cos_thresh = libm::cosf(angle_deg.to_radians());
    let src_mats = input
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings);

    // Resolve optional per-vertex width scale from Point or Primitive attribute (`width_attrib`)
    let per_vertex_width_scale: Option<Vec<f32>> =
        if let Some(wname) = params.width_attrib.as_deref() {
            if let Some(col) = input.get_attrib(AttributeDomain::Point, wname) {
                if let Some(vals) = col.as_f32() {
                    for &v in vals {
                        crate::limits::EvalLimits::require_finite_f32("bevel", "width_attrib", v)?;
                    }
                    Some(vals.iter().map(|&v| v.max(0.0)).collect())
                } else if let Some(vals) = col.as_i32() {
                    Some(vals.iter().map(|&v| (v as f32).max(0.0)).collect())
                } else {
                    return Err(OpError::InvalidParam {
                        op: "bevel",
                        param: "width_attrib",
                        reason: format!("attribute '{wname}' must be F32 or I32"),
                    });
                }
            } else if let Some(col) = input.get_attrib(AttributeDomain::Primitive, wname) {
                let prim_vals: Vec<f32> = if let Some(vals) = col.as_f32() {
                    for &v in vals {
                        crate::limits::EvalLimits::require_finite_f32("bevel", "width_attrib", v)?;
                    }
                    vals.iter().map(|&v| v.max(0.0)).collect()
                } else if let Some(vals) = col.as_i32() {
                    vals.iter().map(|&v| (v as f32).max(0.0)).collect()
                } else {
                    return Err(OpError::InvalidParam {
                        op: "bevel",
                        param: "width_attrib",
                        reason: format!("attribute '{wname}' must be F32 or I32"),
                    });
                };
                let mut sum = vec![0.0f32; positions.len()];
                let mut cnt = vec![0u32; positions.len()];
                for (f_idx, poly) in polys.iter().enumerate() {
                    let pv = prim_vals[orig_prim_indices[f_idx]];
                    for &pt in poly {
                        sum[pt as usize] += pv;
                        cnt[pt as usize] += 1;
                    }
                }
                Some(
                    (0..positions.len())
                        .map(|i| {
                            if cnt[i] > 0 {
                                sum[i] / cnt[i] as f32
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                )
            } else {
                return Err(OpError::attrib_not_found(
                    input,
                    "bevel",
                    "width_attrib",
                    None,
                    wname,
                ));
            }
        } else {
            None
        };

    // Select manifold interior edges exceeding angle threshold & group filter
    let mut beveled_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    for (&ekey, faces) in &edge_faces {
        if faces.len() != 2 {
            continue;
        }
        let fa = faces[0].0;
        let fb = faces[1].0;
        let (ua, va) = (faces[0].1, faces[0].2);
        let (ub, vb) = (faces[1].1, faces[1].2);
        // Require opposite half-edge orientations without duplicate directed edges
        if (ua, va) != (vb, ub)
            || duplicate_directed_edges.contains(&(ua, va))
            || duplicate_directed_edges.contains(&(ub, vb))
        {
            continue;
        }
        if let Some(pm) = &group_prim_mask {
            if params.only_group_border {
                if pm[fa] == pm[fb] {
                    continue;
                }
            } else if !pm[fa] && !pm[fb] {
                continue;
            }
        } else if params.only_group_border {
            continue;
        }
        if params.only_material_seams {
            let ma = src_mats
                .map(|m| m[orig_prim_indices[fa]].as_str())
                .unwrap_or("default");
            let mb = src_mats
                .map(|m| m[orig_prim_indices[fb]].as_str())
                .unwrap_or("default");
            if ma == mb {
                continue;
            }
        }
        if let Some(ptm) = &group_pt_mask
            && !(ptm[ekey.0 as usize] && ptm[ekey.1 as usize])
        {
            continue;
        }
        if let Some(ws) = &per_vertex_width_scale
            && ws[ekey.0 as usize] <= 1e-4
            && ws[ekey.1 as usize] <= 1e-4
        {
            continue;
        }
        let is_explicit_seam = params.only_group_border || params.only_material_seams;
        let dot = face_normals[fa].dot(face_normals[fb]).clamp(-1.0, 1.0);
        if is_explicit_seam || dot <= angle_cos_thresh {
            beveled_edges.insert(ekey);
        }
    }

    if beveled_edges.is_empty() {
        let mut out = input.clone();
        out.insert_group(
            "bevel_faces",
            AttributeDomain::Primitive,
            vec![false; out.prim_count()],
        )?;
        return Ok(out);
    }

    let segs = params.segments as usize;
    let est_pts = input.point_count().saturating_add(
        beveled_edges
            .len()
            .saturating_mul(segs.saturating_add(1))
            .saturating_mul(2),
    );
    let est_prims = input
        .prim_count()
        .saturating_add(beveled_edges.len().saturating_mul(segs.saturating_add(2)));
    crate::limits::EvalLimits::check_output_budget("bevel", "segments", est_pts, est_prims)?;

    // Build incident faces around each vertex in cyclic order
    let mut pt_incident_faces: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
    for (f_idx, poly) in polys.iter().enumerate() {
        for &pt in poly {
            pt_incident_faces[pt as usize].push(f_idx);
        }
    }

    let mut corner_pt_map: HashMap<(usize, u32), u32> = HashMap::new(); // (face_idx, orig_pt) -> new_pt_idx
    let mut new_positions: Vec<Vec3> = Vec::new();
    let mut new_pt_src: Vec<usize> = Vec::new();
    // Per vertex with K >= 3 slots (or K == 2), record corner runs for corner patch & arc sharing!
    struct VertexCornerData {
        slots: Vec<(Vec<usize>, u32)>, // ordered runs of faces around V -> new corner point index
        orig_pos: Vec3,
        out_normal: Vec3,
    }
    let mut vertex_corner_data: BTreeMap<u32, VertexCornerData> = BTreeMap::new();

    for (v_usize, inc_faces) in pt_incident_faces.iter().enumerate() {
        let v = v_usize as u32;
        if inc_faces.is_empty() {
            continue;
        }

        // Order incident faces cyclically around V by walking twin outgoing/incoming half-edges
        let mut cyclic_faces: Vec<usize> = Vec::with_capacity(inc_faces.len());
        let mut visited: HashSet<usize> = HashSet::new();
        let mut cur_f = inc_faces[0];
        let mut topology_valid = true;
        loop {
            if !visited.insert(cur_f) {
                break;
            }
            cyclic_faces.push(cur_f);
            let poly = &polys[cur_f];
            let Some(pos_in_poly) = poly.iter().position(|&p| p == v) else {
                topology_valid = false;
                break;
            };
            let prev_v = poly[(pos_in_poly + poly.len() - 1) % poly.len()];
            if duplicate_directed_edges.contains(&(v, prev_v)) {
                topology_valid = false;
                break;
            }
            // Twin of (prev_v -> v) is (v -> prev_v) in adjacent face CCW around v
            if let Some(&(next_f, _)) = half_edge_map.get(&(v, prev_v)) {
                cur_f = next_f;
            } else {
                break;
            }
        }

        // If vertex isn't closed manifold (or disconnected fans), keep vertex un-split cleanly
        let is_closed_fan = topology_valid
            && cyclic_faces.len() == inc_faces.len()
            && cyclic_faces.len() >= 2
            && cyclic_faces
                .last()
                .and_then(|&last_f| {
                    let poly = &polys[last_f];
                    poly.iter().position(|&p| p == v).map(|pos| {
                        let prev_v = poly[(pos + poly.len() - 1) % poly.len()];
                        !duplicate_directed_edges.contains(&(v, prev_v))
                            && half_edge_map
                                .get(&(v, prev_v))
                                .is_some_and(|&(nf, _)| nf == cyclic_faces[0])
                    })
                })
                .unwrap_or(false);

        if !is_closed_fan {
            let new_idx = new_positions.len() as u32;
            new_positions.push(positions[v_usize]);
            new_pt_src.push(v_usize);
            for &fi in inc_faces {
                corner_pt_map.insert((fi, v), new_idx);
            }
            continue;
        }

        // Find outgoing edge separating cyclic_faces[i] -> cyclic_faces[(i+1)%m]
        let m = cyclic_faces.len();
        let mut boundary_beveled: Vec<bool> = Vec::with_capacity(m);
        let mut min_inc_len = f32::INFINITY;
        let mut min_unbeveled_len = f32::INFINITY;
        let mut min_bev_len = f32::INFINITY;
        for &fi in &cyclic_faces {
            let poly = &polys[fi];
            let pos = poly
                .iter()
                .position(|&p| p == v)
                .ok_or_else(|| OpError::InvalidParam {
                    op: "bevel",
                    param: "inputs",
                    reason: format!("vertex {v} missing from incident polygon {fi}"),
                })?;
            let prev_v = poly[(pos + poly.len() - 1) % poly.len()];
            let next_v = poly[(pos + 1) % poly.len()];
            let d_prev = positions[v_usize].distance(positions[prev_v as usize]);
            let d_next = positions[v_usize].distance(positions[next_v as usize]);
            min_inc_len = min_inc_len.min(d_prev).min(d_next);
            let prev_is_bev = beveled_edges.contains(&sorted_u32_pair(v, prev_v));
            let next_is_bev = beveled_edges.contains(&sorted_u32_pair(v, next_v));
            if prev_is_bev {
                min_bev_len = min_bev_len.min(d_prev);
            } else {
                min_unbeveled_len = min_unbeveled_len.min(d_prev);
            }
            if next_is_bev {
                min_bev_len = min_bev_len.min(d_next);
            } else {
                min_unbeveled_len = min_unbeveled_len.min(d_next);
            }
            boundary_beveled.push(prev_is_bev);
        }

        let Some(first_sep) = boundary_beveled.iter().position(|&b| b) else {
            let new_idx = new_positions.len() as u32;
            new_positions.push(positions[v_usize]);
            new_pt_src.push(v_usize);
            for &fi in &cyclic_faces {
                corner_pt_map.insert((fi, v), new_idx);
            }
            continue;
        };
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut cur_run: Vec<usize> = Vec::new();
        for step in 1..=m {
            let idx = (first_sep + step) % m;
            cur_run.push(cyclic_faces[idx]);
            if boundary_beveled[idx] {
                runs.push(std::mem::take(&mut cur_run));
            }
        }

        let p_v = positions[v_usize];
        // On a smooth curved rim (2 beveled edges nearly collinear along a subdivided arc/circle),
        // bevel displacement runs perpendicular to the rim along unbeveled wall/cap edges, not along
        // the tiny chord segment between arc samples. Bound by both `min_unbeveled_len` and the
        // discrete curvature diameter (`min_bev_len / tan(turn/2) ≈ 2*R`) so curved rims keep a
        // uniform bevel width without inverting caps when `width > R`.
        let clamp_ref_len = if runs.len() == 2 && min_unbeveled_len.is_finite() {
            let f0 = runs[0][0];
            let f1 = *runs[0].last().unwrap();
            let p0 = &polys[f0];
            let p1 = &polys[f1];
            let idx0 = p0.iter().position(|&p| p == v).unwrap_or(0);
            let idx1 = p1.iter().position(|&p| p == v).unwrap_or(0);
            let e_in = (positions[p0[(idx0 + 1) % p0.len()] as usize] - p_v).normalize_or_zero();
            let e_out = (positions[p1[(idx1 + p1.len() - 1) % p1.len()] as usize] - p_v)
                .normalize_or_zero();
            if e_in.dot(e_out) < -0.5 {
                let cos_turn = (-e_in.dot(e_out)).clamp(-1.0, 1.0);
                let rim_diam = if cos_turn < 1.0 - 1e-6 && min_bev_len.is_finite() {
                    let tan_half = ((1.0 - cos_turn) / (1.0 + cos_turn).max(1e-6)).sqrt();
                    min_bev_len / tan_half.max(1e-6)
                } else {
                    f32::INFINITY
                };
                min_unbeveled_len.min(rim_diam)
            } else {
                min_inc_len
            }
        } else {
            min_inc_len
        };
        let max_offset = if params.clamp_overlap && clamp_ref_len.is_finite() {
            clamp_ref_len * 0.42
        } else {
            f32::MAX
        };
        let min_active_width = (params.width * 0.02)
            .clamp(1e-4, 2e-3)
            .min(max_offset * 0.25);
        let local_width = match &per_vertex_width_scale {
            Some(ws) => (params.width * ws[v_usize]).clamp(min_active_width, max_offset),
            None => params.width.min(max_offset),
        };

        let mut slots = Vec::with_capacity(runs.len());
        if runs.len() == 1 {
            // Single beveled edge terminates cleanly at vertex `v`: keep the un-split vertex
            // pinned at `p_v` so the chamfer strip pinches watertightly to a manifold fan.
            let new_idx = new_positions.len() as u32;
            new_positions.push(p_v);
            new_pt_src.push(v_usize);
            for &fi in &runs[0] {
                corner_pt_map.insert((fi, v), new_idx);
            }
            slots.push((runs[0].clone(), new_idx));
        } else {
            for run in &runs {
                let f_first = run[0];
                let f_last = *run.last().unwrap();
                let fn_v = face_normals[f_first];
                let run_all_coplanar =
                    run.len() == 1 || run.iter().all(|&fi| face_normals[fi].dot(fn_v) >= 0.999);

                let offset_pos = if run_all_coplanar {
                    // Single face OR coplanar triangulated face run (e.g. extruded closed curves /
                    // perforated plates) flanked by 2 beveled edges: intersect the two offset
                    // beveled edge lines inside the shared plane using exact CCW half-edge normals!
                    let poly_first = &polys[f_first];
                    let k_first = poly_first.len();
                    let pos_first = poly_first.iter().position(|&p| p == v).ok_or_else(|| {
                        OpError::InvalidParam {
                            op: "bevel",
                            param: "inputs",
                            reason: format!("vertex {v} missing from polygon {f_first}"),
                        }
                    })?;
                    let poly_last = &polys[f_last];
                    let k_last = poly_last.len();
                    let pos_last = poly_last.iter().position(|&p| p == v).ok_or_else(|| {
                        OpError::InvalidParam {
                            op: "bevel",
                            param: "inputs",
                            reason: format!("vertex {v} missing from polygon {f_last}"),
                        }
                    })?;

                    // Entering beveled edge is `(v -> next_v)` on `f_first`; interior lies to its LEFT (`fn x e_next`).
                    let next_v = poly_first[(pos_first + 1) % k_first];
                    // Leaving beveled edge is `(prev_v -> v)` on `f_last`; interior lies to LEFT of `(prev_v -> v)` = `e_prev x fn`.
                    let prev_v = poly_last[(pos_last + k_last - 1) % k_last];
                    let e_next = (positions[next_v as usize] - p_v).normalize_or_zero();
                    let e_prev = (positions[prev_v as usize] - p_v).normalize_or_zero();

                    let in1 = fn_v.cross(e_next).normalize_or_zero();
                    let in2 = e_prev.cross(fn_v).normalize_or_zero();

                    let w = local_width;
                    let b_ortho = fn_v.cross(in1).normalize_or_zero();
                    let c1 = in2.dot(in1);
                    let c2 = in2.dot(b_ortho);
                    let raw_disp = if c2.abs() > 1e-4 {
                        in1 * w + b_ortho * (w * (1.0 - c1) / c2)
                    } else if c1 >= 0.0 {
                        // Collinear 180-deg straight/subdivided beveled edge: offset straight inward!
                        in1 * w
                    } else {
                        let bis = (e_prev + e_next).normalize_or_zero();
                        let signed_bis = if c2 > 0.0 { -bis } else { bis };
                        let denom = signed_bis.dot(in1).abs().max(0.25);
                        signed_bis * (w / denom)
                    };
                    let clamped_len = raw_disp.length().min(max_offset);
                    p_v + raw_disp.normalize_or_zero() * clamped_len
                } else {
                    // Non-coplanar run of >= 2 faces (e.g. smooth curved cylinder wall quads meeting
                    // a beveled cap rim): slide cleanly along the shared interior ridge/generator edge.
                    let poly0 = &polys[f_first];
                    let k0 = poly0.len();
                    let pos0 = poly0.iter().position(|&p| p == v).ok_or_else(|| {
                        OpError::InvalidParam {
                            op: "bevel",
                            param: "inputs",
                            reason: format!("vertex {v} missing from polygon {f_first}"),
                        }
                    })?;
                    let shared_prev = poly0[(pos0 + k0 - 1) % k0];
                    let slide_dir = (positions[shared_prev as usize] - p_v).normalize_or_zero();
                    let e_bev =
                        (positions[poly0[(pos0 + 1) % k0] as usize] - p_v).normalize_or_zero();
                    let sin_ang = slide_dir.cross(e_bev).length().clamp(0.25, 1.0);
                    let dist = (local_width / sin_ang).min(max_offset);
                    p_v + slide_dir * dist
                };

                let new_idx = new_positions.len() as u32;
                new_positions.push(offset_pos);
                new_pt_src.push(v_usize);
                for &fi in run {
                    corner_pt_map.insert((fi, v), new_idx);
                }
                slots.push((run.clone(), new_idx));
            }
        }

        let v_out_n = cyclic_faces
            .iter()
            .map(|&fi| face_normals[fi])
            .sum::<Vec3>()
            .normalize_or_zero();
        vertex_corner_data.insert(
            v,
            VertexCornerData {
                slots,
                orig_pos: p_v,
                out_normal: if v_out_n == Vec3::ZERO {
                    Vec3::Y
                } else {
                    v_out_n
                },
            },
        );
    }

    // Build output polygons & track provenance + `bevel_faces` group
    let mut out_polys: Vec<Vec<u32>> = Vec::with_capacity(num_faces * 2);
    let mut is_bevel: Vec<bool> = Vec::new();
    let mut prim_src: Vec<usize> = Vec::new(); // primary source face index in `orig_prim_indices`
    let mut prim_incident_srcs: Vec<Vec<usize>> = Vec::new(); // all incident source faces for order-independent group inheritance

    // 1. Original shrunk faces (keeping exact vertex ordering & provenance!)
    for (f_idx, poly) in polys.iter().enumerate() {
        let mut loop_pts: Vec<u32> = Vec::with_capacity(poly.len());
        for &pt in poly {
            let Some(&mapped) = corner_pt_map.get(&(f_idx, pt)) else {
                return Err(OpError::InvalidParam {
                    op: "bevel",
                    param: "inputs",
                    reason: format!("missing corner mapping for face {f_idx}, vertex {pt}"),
                });
            };
            if loop_pts.last().copied() != Some(mapped) {
                loop_pts.push(mapped);
            }
        }
        if loop_pts.len() > 1 && loop_pts.first() == loop_pts.last() {
            loop_pts.pop();
        }
        if loop_pts.len() >= 3 {
            out_polys.push(loop_pts);
            is_bevel.push(false);
            prim_src.push(f_idx);
            prim_incident_srcs.push(vec![f_idx]);
        }
    }

    let segs = params.segments as usize;
    // Cache arc subdivisions between directed corner pair (c_left, c_right, orig_v) -> Vec<u32> of len segs + 1
    let mut corner_arc_cache: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
    let get_corner_arc = |new_positions: &mut Vec<Vec3>,
                          new_pt_src: &mut Vec<usize>,
                          cache: &mut HashMap<(u32, u32, u32), Vec<u32>>,
                          c_left: u32,
                          c_right: u32,
                          orig_v: u32|
     -> Vec<u32> {
        if segs <= 1 {
            return vec![c_left, c_right];
        }
        if c_left == c_right {
            return vec![c_left; segs + 1];
        }
        if let Some(cached) = cache.get(&(c_left, c_right, orig_v)) {
            return cached.clone();
        }
        if let Some(rev) = cache.get(&(c_right, c_left, orig_v)) {
            let mut r = rev.clone();
            r.reverse();
            return r;
        }
        let p0 = new_positions[c_left as usize];
        let p2 = new_positions[c_right as usize];
        let mid = 0.5 * (p0 + p2);
        let (apex, v_norm) = vertex_corner_data
            .get(&orig_v)
            .map_or((mid, Vec3::Y), |d| (d.orig_pos, d.out_normal));
        let (ctrl, weight) = if profile >= 0.5 {
            let s = (profile - 0.5) * 2.0;
            (apex, 1.0 + 6.0 * s * s)
        } else if profile >= 0.25 {
            let s = (profile - 0.25) * 4.0;
            (mid.lerp(apex, s), 1.0)
        } else {
            // Concave classical cove molding (`profile in [0.0, 0.25)`)
            let s = (0.25 - profile) * 4.0;
            (mid - (apex - mid) * s, 1.0)
        };
        let mut pts = Vec::with_capacity(segs + 1);
        pts.push(c_left);
        for s in 1..segs {
            let t = s as f32 / segs as f32;
            let omt = 1.0 - t;
            let b0 = omt * omt;
            let b1 = 2.0 * weight * omt * t;
            let b2 = t * t;
            let denom = (b0 + b1 + b2).max(1e-8);
            let mut pos = (p0 * b0 + ctrl * b1 + p2 * b2) / denom;
            if groove_depth.abs() > 1e-7 {
                let channel = libm::sinf(std::f32::consts::PI * t);
                pos -= v_norm * (groove_depth * channel);
            }
            let idx = new_positions.len() as u32;
            new_positions.push(pos);
            new_pt_src.push(orig_v as usize);
            pts.push(idx);
        }
        pts.push(c_right);
        cache.insert((c_left, c_right, orig_v), pts.clone());
        pts
    };

    // 2. Beveled edge strips across every selected edge
    for &ekey in &beveled_edges {
        let Some(faces) = edge_faces.get(&ekey) else {
            continue;
        };
        if faces.len() != 2 {
            continue;
        }
        let (fa, ua, va) = faces[0];
        let (fb, ub, vb) = faces[1];
        let (Some(&ca_u), Some(&ca_v), Some(&cb_u), Some(&cb_v)) = (
            corner_pt_map.get(&(fa, ua)),
            corner_pt_map.get(&(fa, va)),
            corner_pt_map.get(&(fb, vb)),
            corner_pt_map.get(&(fb, ub)),
        ) else {
            return Err(OpError::InvalidParam {
                op: "bevel",
                param: "inputs",
                reason: format!(
                    "incomplete bevel corner mapping on edge ({}, {})",
                    ekey.0, ekey.1
                ),
            });
        };

        let arc_u = get_corner_arc(
            &mut new_positions,
            &mut new_pt_src,
            &mut corner_arc_cache,
            ca_u,
            cb_u,
            ua,
        );
        let arc_v = get_corner_arc(
            &mut new_positions,
            &mut new_pt_src,
            &mut corner_arc_cache,
            ca_v,
            cb_v,
            va,
        );

        for s in 0..segs {
            let p_a_v = arc_v[s];
            let p_a_u = arc_u[s];
            let p_b_u = arc_u[s + 1];
            let p_b_v = arc_v[s + 1];
            let quad = [p_a_v, p_a_u, p_b_u, p_b_v];
            let mut clean: Vec<u32> = Vec::with_capacity(4);
            for pt in quad {
                if clean.last().copied() != Some(pt) {
                    clean.push(pt);
                }
            }
            if clean.len() > 1 && clean.first() == clean.last() {
                clean.pop();
            }
            if clean.len() >= 3 {
                out_polys.push(clean);
                is_bevel.push(true);
                prim_src.push(fa);
                prim_incident_srcs.push(vec![fa, fb]);
            }
        }
    }

    // 3. Corner patches where K >= 3 beveled edges meet at one vertex
    for (orig_v, cdata) in &vertex_corner_data {
        let k = cdata.slots.len();
        if k < 3 {
            continue;
        }
        let mut ring_loop: Vec<u32> = Vec::with_capacity(k * segs);
        for i in 0..k {
            let ca = cdata.slots[i].1;
            let cb = cdata.slots[(i + 1) % k].1;
            let arc = get_corner_arc(
                &mut new_positions,
                &mut new_pt_src,
                &mut corner_arc_cache,
                ca,
                cb,
                *orig_v,
            );
            for &pt in &arc[..arc.len() - 1] {
                if ring_loop.last().copied() != Some(pt) {
                    ring_loop.push(pt);
                }
            }
        }
        if ring_loop.len() > 1 && ring_loop.first() == ring_loop.last() {
            ring_loop.pop();
        }
        if ring_loop.len() < 3 {
            continue;
        }

        // `cdata.slots` is ordered cyclically around `orig_v` so `ring_loop` always traverses
        // each perimeter arc as the exact opposite twin half-edge of its adjacent bevel strip
        // (preserving 2-manifoldness across convex, concave, and overhanging saddle corners).
        let center: Vec3 = ring_loop
            .iter()
            .map(|&pi| new_positions[pi as usize])
            .sum::<Vec3>()
            / ring_loop.len() as f32;

        let Some(src_face) = cdata
            .slots
            .first()
            .and_then(|(run, _)| run.first().copied())
        else {
            continue;
        };
        let mut corner_srcs: Vec<usize> = Vec::new();
        for (run, _) in &cdata.slots {
            for &f in run {
                if !corner_srcs.contains(&f) {
                    corner_srcs.push(f);
                }
            }
        }
        if segs <= 1 {
            out_polys.push(ring_loop);
            is_bevel.push(true);
            prim_src.push(src_face);
            prim_incident_srcs.push(corner_srcs);
        } else {
            // Smooth spherical/Bezier apex fan connecting cleanly to all perimeter arc vertices
            let push = if profile >= 0.25 {
                ((profile - 0.25) / 0.25) * 0.65
            } else {
                -((0.25 - profile) / 0.25) * 0.55
            }
            .clamp(-0.55, 0.90);
            let mut center_pos = center + (cdata.orig_pos - center) * push;
            if groove_depth.abs() > 1e-7 {
                center_pos -= cdata.out_normal * groove_depth;
            }
            let c_idx = new_positions.len() as u32;
            new_positions.push(center_pos);
            new_pt_src.push(*orig_v as usize);
            let rl = ring_loop.len();
            for i in 0..rl {
                let a = ring_loop[i];
                let b = ring_loop[(i + 1) % rl];
                if a != b {
                    out_polys.push(vec![c_idx, a, b]);
                    is_bevel.push(true);
                    prim_src.push(src_face);
                    prim_incident_srcs.push(corner_srcs.clone());
                }
            }
        }
    }

    // Post-construction exact budget check (corner apex fans can emit up to 3 * segs faces per edge)
    crate::limits::EvalLimits::check_output_budget(
        "bevel",
        "segments",
        new_positions.len(),
        out_polys.len(),
    )?;

    // Build output topology & compute Face-Weighted (`area^2`) auto-smooth vertex normals
    let mut out_geo = Geometry::from_points_and_polygons(new_positions, &out_polys)?;
    let normal_crease_deg = if groove_depth.abs() > 1e-7 || profile < 0.25 {
        38.0
    } else if segs == 1 {
        params.angle_threshold_deg.clamp(38.0, 44.0)
    } else {
        params.angle_threshold_deg.max(52.0)
    };
    let out_vtx_normals = crate::normals::compute_polygon_vertex_normals(
        &out_geo,
        crate::normals::NormalsMode::FaceWeighted,
        normal_crease_deg,
        2.0,
        &HashSet::new(),
    );
    out_geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(out_vtx_normals),
    )?;

    // Gather point attributes (e.g. `@Cd`, `@ao`, custom point fields) from original split corners
    for (name, col) in &input.point_attribs {
        if name == "P" || name == "N" {
            continue;
        }
        let gathered = col.gather(&new_pt_src);
        out_geo.insert_attrib(AttributeDomain::Point, name.clone(), gathered)?;
    }

    // Gather primitive attributes from source faces & apply optional `bevel_material`
    let gather_orig: Vec<usize> = prim_src.iter().map(|&lf| orig_prim_indices[lf]).collect();
    for (name, col) in &input.prim_attribs {
        let gathered = col.gather(&gather_orig);
        out_geo.insert_attrib(AttributeDomain::Primitive, name.clone(), gathered)?;
    }
    if let Some(bmat) = &params.bevel_material
        && !bmat.trim().is_empty()
    {
        let trim_m = bmat.trim().to_string();
        let mut mats = out_geo
            .get_attrib(AttributeDomain::Primitive, "material")
            .and_then(AttributeColumn::as_strings)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![String::new(); out_polys.len()]);
        for (i, &bev) in is_bevel.iter().enumerate() {
            if bev {
                mats[i] = trim_m.clone();
            }
        }
        out_geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(mats),
        )?;
    }
    out_geo.detail_attribs = input.detail_attribs.clone();

    // Propagate upstream groups across bevel topology (preserving original face semantics!)
    for (gname, grp) in &input.groups {
        if gname == "bevel_faces" {
            continue;
        }
        match grp.domain {
            AttributeDomain::Point => {
                let mask: Vec<bool> = new_pt_src.iter().map(|&sp| grp.contains(sp)).collect();
                out_geo.insert_group(gname.clone(), AttributeDomain::Point, mask)?;
            }
            AttributeDomain::Primitive => {
                let mask: Vec<bool> = prim_incident_srcs
                    .iter()
                    .enumerate()
                    .map(|(i, srcs)| {
                        if !is_bevel[i] {
                            grp.contains(orig_prim_indices[prim_src[i]])
                        } else if params.inherit_groups_on_bevel {
                            srcs.iter().any(|&lf| grp.contains(orig_prim_indices[lf]))
                        } else {
                            false
                        }
                    })
                    .collect();
                out_geo.insert_group(gname.clone(), AttributeDomain::Primitive, mask)?;
            }
            AttributeDomain::Vertex => {
                let pt_mask = input.resolve_point_mask(gname).unwrap_or_default();
                let mut vmask = Vec::with_capacity(out_geo.vertex_count());
                for &pt in out_geo.topology.vertex_to_point.iter() {
                    let src_pt = new_pt_src[pt as usize];
                    vmask.push(pt_mask.get(src_pt).copied().unwrap_or(false));
                }
                out_geo.insert_group(gname.clone(), AttributeDomain::Vertex, vmask)?;
            }
            AttributeDomain::Detail => {
                out_geo.insert_group(gname.clone(), AttributeDomain::Detail, grp.mask.to_vec())?;
            }
        }
    }

    out_geo.insert_group("bevel_faces", AttributeDomain::Primitive, is_bevel)?;
    out_geo.validate()?;
    Ok(out_geo)
}

// ============================================================================
// 2. UV_PROJECT (Box / Triplanar / Planar / Cylindrical / Spherical `@uv`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UvProjectMode {
    #[default]
    Box,
    Triplanar,
    Planar,
    Cylindrical,
    Spherical,
}

fn default_uv_scale() -> f32 {
    1.0
}

fn default_up_3() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_zero_2() -> [f32; 2] {
    [0.0, 0.0]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UvProjectParams {
    #[serde(default)]
    pub mode: UvProjectMode,
    /// UV tile scale factor in inverse meters (`1.0` = 1 UV unit per 1 meter).
    #[serde(default = "default_uv_scale")]
    pub scale: f32,
    /// Projection normal / polar axis for `planar`, `cylindrical`, and `spherical` modes (`[0, 1, 0]` default).
    #[serde(default = "default_up_3")]
    pub axis: [f32; 3],
    /// Constant UV offset added after scaling.
    #[serde(default = "default_zero_2")]
    pub offset: [f32; 2],
    /// Optional Primitive group name restricting which faces have `@uv` recomputed.
    #[serde(default)]
    pub group: Option<String>,
}

impl Default for UvProjectParams {
    fn default() -> Self {
        Self {
            mode: UvProjectMode::Box,
            scale: default_uv_scale(),
            axis: default_up_3(),
            offset: default_zero_2(),
            group: None,
        }
    }
}

pub fn eval_uv_project(input: &Geometry, params: &UvProjectParams) -> Result<Geometry, OpError> {
    if !params.scale.is_finite() || params.scale.abs() < 1e-6 {
        return Err(OpError::InvalidParam {
            op: "uv_project",
            param: "scale",
            reason: "scale must be finite and non-zero".to_string(),
        });
    }
    let axis_v = crate::limits::EvalLimits::require_finite_vec3("uv_project", "axis", params.axis)?;
    if !params.offset[0].is_finite() || !params.offset[1].is_finite() {
        return Err(OpError::InvalidParam {
            op: "uv_project",
            param: "offset",
            reason: format!("offset must be finite, got {:?}", params.offset),
        });
    }
    let planar_n = axis_v.normalize_or_zero();
    if matches!(
        params.mode,
        UvProjectMode::Planar | UvProjectMode::Cylindrical | UvProjectMode::Spherical
    ) && planar_n == Vec3::ZERO
    {
        return Err(OpError::InvalidParam {
            op: "uv_project",
            param: "axis",
            reason: "projection axis must be non-zero".to_string(),
        });
    }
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

    let up_ref = if planar_n.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let planar_u = if planar_n == Vec3::ZERO {
        Vec3::X
    } else {
        up_ref.cross(planar_n).normalize()
    };
    let planar_v = planar_n.cross(planar_u).normalize();

    let positions = input.positions();
    let existing_vtx_uv = input
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(AttributeColumn::as_vec2);
    let offset = Vec2::from_array(params.offset);

    // Compute selected-geometry AABB center & axial height bounds for cylindrical / spherical projection.
    let (proj_center, h_min, h_span) = if matches!(
        params.mode,
        UvProjectMode::Cylindrical | UvProjectMode::Spherical
    ) {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut has_any = false;
        for prim_idx in 0..input.prim_count() {
            let selected = prim_filter.as_ref().is_none_or(|m| m[prim_idx]);
            if !selected || input.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                continue;
            }
            for &pt in input.topology.prim_points(prim_idx) {
                let p = positions[pt as usize];
                bmin = bmin.min(p);
                bmax = bmax.max(p);
                has_any = true;
            }
        }
        if has_any {
            let center = (bmin + bmax) * 0.5;
            let mut mn_h = f32::INFINITY;
            let mut mx_h = f32::NEG_INFINITY;
            for prim_idx in 0..input.prim_count() {
                let selected = prim_filter.as_ref().is_none_or(|m| m[prim_idx]);
                if !selected || input.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                    continue;
                }
                for &pt in input.topology.prim_points(prim_idx) {
                    let h = (positions[pt as usize] - center).dot(planar_n);
                    mn_h = mn_h.min(h);
                    mx_h = mx_h.max(h);
                }
            }
            (center, mn_h, (mx_h - mn_h).max(1e-6))
        } else {
            (Vec3::ZERO, 0.0, 1.0)
        }
    } else {
        (Vec3::ZERO, 0.0, 1.0)
    };

    let mut out_uv = vec![Vec2::ZERO; input.vertex_count()];
    for prim_idx in 0..input.prim_count() {
        let range = input.topology.prim_vertex_range(prim_idx);
        let selected = prim_filter.as_ref().is_none_or(|m| m[prim_idx]);
        if !selected || input.topology.prim_kind(prim_idx) != PrimKind::Polygon || range.len() < 3 {
            if let Some(prev) = existing_vtx_uv {
                for v in range {
                    out_uv[v] = prev[v];
                }
            }
            continue;
        }

        if matches!(
            params.mode,
            UvProjectMode::Cylindrical | UvProjectMode::Spherical
        ) {
            let n = range.len();
            let mut raw_uv: Vec<Vec2> = Vec::with_capacity(n);
            let mut is_pole: Vec<bool> = Vec::with_capacity(n);
            for v in range.clone() {
                let p = positions[input.topology.vertex_to_point[v] as usize];
                let rel = p - proj_center;
                let rx = rel.dot(planar_u);
                let ry = rel.dot(planar_v);
                let rh = rel.dot(planar_n);
                let r2 = rx * rx + ry * ry;
                let pole = r2 <= 1e-10;
                is_pole.push(pole);
                let u = if pole {
                    0.5
                } else {
                    libm::atan2f(ry, rx) / std::f32::consts::TAU + 0.5
                };
                let vv = match params.mode {
                    UvProjectMode::Cylindrical => (rh - h_min) / h_span,
                    UvProjectMode::Spherical => {
                        let len = rel.length();
                        if len > 1e-8 {
                            libm::asinf((rh / len).clamp(-1.0, 1.0)) / std::f32::consts::PI + 0.5
                        } else {
                            0.5
                        }
                    }
                    _ => 0.0,
                };
                raw_uv.push(Vec2::new(u, vv));
            }

            // Per-polygon seam unwrap across u = 0 <-> 1 so straddling triangles never wrap backwards.
            if let Some(first_non_pole) = is_pole.iter().position(|&p| !p) {
                let u_ref = raw_uv[first_non_pole].x;
                let mut u_min = u_ref;
                let mut u_sum = 0.0f32;
                let mut non_pole_cnt = 0usize;
                for i in 0..n {
                    if !is_pole[i] {
                        let du = raw_uv[i].x - u_ref;
                        if du > 0.5 {
                            raw_uv[i].x -= 1.0;
                        } else if du < -0.5 {
                            raw_uv[i].x += 1.0;
                        }
                        u_min = u_min.min(raw_uv[i].x);
                        u_sum += raw_uv[i].x;
                        non_pole_cnt += 1;
                    }
                }
                let shift = if u_min < 0.0 { 1.0 } else { 0.0 };
                let u_avg = (u_sum / non_pole_cnt as f32) + shift;
                for i in 0..n {
                    if is_pole[i] {
                        raw_uv[i].x = u_avg;
                    } else {
                        raw_uv[i].x += shift;
                    }
                }
            }

            for (i, v) in range.enumerate() {
                out_uv[v] = raw_uv[i] * params.scale + offset;
            }
            continue;
        }

        // Compute geometric face normal consistently (translated relative to vertex 0 to avoid
        // floating-point cancellation on small triangles far from the origin).
        let pts = input.topology.prim_points(prim_idx);
        let p_ref = positions[pts[0] as usize];
        let mut fn_v = Vec3::ZERO;
        for i in 1..(pts.len() - 1) {
            let e1 = positions[pts[i] as usize] - p_ref;
            let e2 = positions[pts[i + 1] as usize] - p_ref;
            fn_v += e1.cross(e2);
        }
        fn_v = fn_v.normalize_or_zero();
        if fn_v == Vec3::ZERO {
            fn_v = Vec3::Y;
        }

        let ax = fn_v.x.abs();
        let ay = fn_v.y.abs();
        let az = fn_v.z.abs();
        let sx = fn_v.x.signum();
        let sy = fn_v.y.signum();
        let sz = fn_v.z.signum();
        // Orthonormal per-face tangent basis (`u × v = +fn_v`) guarantees non-canceling,
        // positive-winding, isometric UV projection across arbitrary 45° bevels/slopes.
        let (tri_u, tri_v) = if matches!(params.mode, UvProjectMode::Triplanar) {
            let (u_raw, _, v_raw) = crate::geometry_driven::canonical_plane_basis(fn_v);
            (u_raw, -v_raw)
        } else {
            (Vec3::X, Vec3::Z)
        };

        for v in range {
            let p = positions[input.topology.vertex_to_point[v] as usize];
            let uv = match params.mode {
                UvProjectMode::Planar => Vec2::new(p.dot(planar_u), p.dot(planar_v)),
                UvProjectMode::Box => {
                    if ax >= ay && ax >= az {
                        Vec2::new(-p.z * sx, p.y)
                    } else if ay >= ax && ay >= az {
                        Vec2::new(p.x, -p.z * sy)
                    } else {
                        Vec2::new(p.x * sz, p.y)
                    }
                }
                UvProjectMode::Triplanar => Vec2::new(p.dot(tri_u), p.dot(tri_v)),
                UvProjectMode::Cylindrical | UvProjectMode::Spherical => unreachable!(),
            };
            out_uv[v] = uv * params.scale + offset;
        }
    }

    let mut out = input.clone();
    out.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(out_uv),
    )?;
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 3. CONVEX_DECOMPOSITION (Pure-Rust Concavity Plane-Splitting + Parry3D Hulls)
// ============================================================================

fn default_max_hulls() -> u32 {
    12
}

fn default_concavity_thresh() -> f32 {
    0.06
}

fn default_max_hull_verts() -> u32 {
    32
}

fn default_collider_prefix() -> String {
    "collider".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConvexDecompositionParams {
    /// Maximum number of convex hull pieces to generate (`1..=64`).
    #[serde(default = "default_max_hulls")]
    pub max_hulls: u32,
    /// Stop splitting when maximum surface concavity falls below this threshold in meters.
    #[serde(default = "default_concavity_thresh")]
    pub concavity_threshold: f32,
    /// Target maximum vertex count per decomposed convex hull (`4..=256`).
    #[serde(default = "default_max_hull_verts")]
    pub max_vertices_per_hull: u32,
    /// Node name prefix assigned to `@node_name` (`{prefix}_{i}`) when `tag_node_names` is true.
    #[serde(default = "default_collider_prefix")]
    pub prefix: String,
    /// When `true` (default), sets `@node_name = "{prefix}_{i}"` so `.glb`/`.usda` emit individual physics nodes.
    #[serde(default = "default_true")]
    pub tag_node_names: bool,
}

impl Default for ConvexDecompositionParams {
    fn default() -> Self {
        Self {
            max_hulls: default_max_hulls(),
            concavity_threshold: default_concavity_thresh(),
            max_vertices_per_hull: default_max_hull_verts(),
            prefix: default_collider_prefix(),
            tag_node_names: true,
        }
    }
}

#[inline]
fn to_pvec(v: Vec3) -> PVec {
    PVec::new(v.x, v.y, v.z)
}

#[inline]
fn from_pvec(v: PVec) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn clip_tri_against_halfspace(
    tri: [Vec3; 3],
    origin: Vec3,
    normal: Vec3,
    keep_positive: bool,
) -> Vec<[Vec3; 3]> {
    const EPS: f32 = 1e-5;
    let sign = if keep_positive { 1.0 } else { -1.0 };
    let mut poly: Vec<Vec3> = Vec::with_capacity(4);
    for i in 0..3 {
        let a = tri[i];
        let b = tri[(i + 1) % 3];
        let da = (a - origin).dot(normal) * sign;
        let db = (b - origin).dot(normal) * sign;
        let a_in = da >= -EPS;
        let b_in = db >= -EPS;
        if a_in {
            poly.push(a);
        }
        if a_in != b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-8 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            poly.push(a.lerp(b, t));
        }
    }
    let mut dedup: Vec<Vec3> = Vec::with_capacity(poly.len());
    for p in poly {
        if dedup
            .last()
            .is_none_or(|prev| prev.distance_squared(p) > 1e-10)
        {
            dedup.push(p);
        }
    }
    if dedup.len() > 1
        && let (Some(&first), Some(&last)) = (dedup.first(), dedup.last())
        && first.distance_squared(last) <= 1e-10
    {
        dedup.pop();
    }
    let mut out = Vec::new();
    if dedup.len() >= 3 {
        for i in 1..(dedup.len() - 1) {
            let t = [dedup[0], dedup[i], dedup[i + 1]];
            if (t[1] - t[0]).cross(t[2] - t[0]).length_squared() > 1e-12 {
                out.push(t);
            }
        }
    }
    out
}

fn compute_part_concavity(tris: &[[Vec3; 3]], surf_trimesh: &TriMesh) -> (f32, Vec3, Vec3) {
    let mut raw_pts: Vec<PVec> = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        raw_pts.push(to_pvec(t[0]));
        raw_pts.push(to_pvec(t[1]));
        raw_pts.push(to_pvec(t[2]));
    }
    if raw_pts.len() < 4 {
        return (0.0, Vec3::ZERO, Vec3::ZERO);
    }
    // Verify non-zero 3D extent before calling parry3d convex_hull
    let mut pmin = Vec3::splat(f32::MAX);
    let mut pmax = Vec3::splat(f32::MIN);
    for t in tris {
        for &p in t {
            pmin = pmin.min(p);
            pmax = pmax.max(p);
        }
    }
    let span = pmax - pmin;
    if span.min_element() < 1e-4 {
        return (0.0, (pmin + pmax) * 0.5, (pmin + pmax) * 0.5);
    }

    let (h_verts, h_tris) = convex_hull(&raw_pts);
    if h_tris.is_empty() || h_verts.len() < 4 {
        return (0.0, Vec3::ZERO, Vec3::ZERO);
    }

    let mut max_dist = 0.0f32;
    let mut best_hull_q = from_pvec(h_verts[0]);
    let mut best_surf_q = best_hull_q;

    for &[i0, i1, i2] in &h_tris {
        let a = from_pvec(h_verts[i0 as usize]);
        let b = from_pvec(h_verts[i1 as usize]);
        let c = from_pvec(h_verts[i2 as usize]);
        let centroid = (a + b + c) / 3.0;
        let ab = (a + b) * 0.5;
        let bc = (b + c) * 0.5;
        let ca = (c + a) * 0.5;
        for q in [centroid, ab, bc, ca] {
            let proj = surf_trimesh.project_local_point(to_pvec(q), false);
            let sq = from_pvec(proj.point);
            let d = sq.distance(q);
            if d > max_dist {
                max_dist = d;
                best_hull_q = q;
                best_surf_q = sq;
            }
        }
    }
    (max_dist, best_hull_q, best_surf_q)
}

fn hull_geometry_from_tris(
    tris: &[[Vec3; 3]],
    max_verts: usize,
    part_id: i32,
    prefix: &str,
    tag_node_names: bool,
) -> Result<Option<Geometry>, OpError> {
    if tris.is_empty() {
        return Ok(None);
    }
    let mut pmin = Vec3::splat(f32::MAX);
    let mut pmax = Vec3::splat(f32::MIN);
    let mut unique_pts: Vec<Vec3> = Vec::new();
    let mut dedup_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    const INV_DEDUP: f64 = 100_000.0; // 1e-5 spatial cell width -> distance_squared < 1e-10
    const CELL_LO: f64 = (i64::MIN + 2) as f64;
    const CELL_HI: f64 = (i64::MAX - 2) as f64;
    for t in tris {
        for &p in t {
            if !p.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "convex_decomposition",
                    param: "inputs[0]",
                    reason: "input geometry contains non-finite vertex positions".to_string(),
                });
            }
            pmin = pmin.min(p);
            pmax = pmax.max(p);
            let fx = (p.x as f64 * INV_DEDUP).floor();
            let fy = (p.y as f64 * INV_DEDUP).floor();
            let fz = (p.z as f64 * INV_DEDUP).floor();
            if !(CELL_LO..=CELL_HI).contains(&fx)
                || !(CELL_LO..=CELL_HI).contains(&fy)
                || !(CELL_LO..=CELL_HI).contains(&fz)
            {
                return Err(OpError::InvalidParam {
                    op: "convex_decomposition",
                    param: "inputs[0]",
                    reason: "input coordinate magnitude exceeds convex hull spatial bounds"
                        .to_string(),
                });
            }
            let cx = fx as i64;
            let cy = fy as i64;
            let cz = fz as i64;
            let mut is_dup = false;
            'dup: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let (Some(nx), Some(ny), Some(nz)) =
                            (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                            && let Some(bucket) = dedup_grid.get(&(nx, ny, nz))
                        {
                            for &ui in bucket {
                                if unique_pts[ui].distance_squared(p) < 1e-10 {
                                    is_dup = true;
                                    break 'dup;
                                }
                            }
                        }
                    }
                }
            }
            if !is_dup {
                let idx = unique_pts.len();
                unique_pts.push(p);
                dedup_grid.entry((cx, cy, cz)).or_default().push(idx);
            }
        }
    }
    if unique_pts.len() < 4 {
        return Ok(None);
    }
    // If partition is nearly flat (degenerate slab cut), pad slightly to valid thin hull box
    let span = pmax - pmin;
    if !span.is_finite() || !span.length().is_finite() {
        return Err(OpError::InvalidParam {
            op: "convex_decomposition",
            param: "inputs[0]",
            reason: "input bounding box span overflowed to non-finite value".to_string(),
        });
    }
    if span.min_element() < 1e-4 {
        return Ok(None);
    }

    let mut cur_pts: Vec<PVec> = unique_pts.iter().copied().map(to_pvec).collect();
    let (mut h_verts, mut h_tris) = convex_hull(&cur_pts);

    // Decimate vertices if hull exceeds `max_vertices_per_hull` via spatial quantization
    let mut step = (span.length() / (max_verts as f32).sqrt().max(2.0)).max(1e-3);
    for _attempt in 0..5 {
        if h_verts.len() <= max_verts || h_verts.len() <= 4 {
            break;
        }
        let mut grid: BTreeMap<(i64, i64, i64), Vec3> = BTreeMap::new();
        let inv = 1.0 / step;
        for &v in &h_verts {
            let p = from_pvec(v);
            let k = (
                (p.x * inv).round() as i64,
                (p.y * inv).round() as i64,
                (p.z * inv).round() as i64,
            );
            grid.entry(k).or_insert(p);
        }
        let next_pts: Vec<PVec> = grid.into_values().map(to_pvec).collect();
        if next_pts.len() >= 4 && {
            let mut nmin = Vec3::splat(f32::MAX);
            let mut nmax = Vec3::splat(f32::MIN);
            for &pv in &next_pts {
                let v = from_pvec(pv);
                nmin = nmin.min(v);
                nmax = nmax.max(v);
            }
            (nmax - nmin).min_element() > 1e-4
        } {
            cur_pts = next_pts;
            let (nv, nt) = convex_hull(&cur_pts);
            if nv.len() >= 4 && !nt.is_empty() {
                h_verts = nv;
                h_tris = nt;
            }
        }
        step *= 1.65;
    }

    if h_verts.len() < 4 || h_tris.is_empty() {
        return Ok(None);
    }

    // Build mathematically closed watertight 2-manifold convex hull via Manifold::hull + simplify
    let m_pts: Vec<MVec3> = h_verts
        .iter()
        .map(|v| MVec3::new(v.x as f64, v.y as f64, v.z as f64))
        .collect();
    let mut hull_m = Manifold::hull(&m_pts);
    if hull_m.status() != MError::NoError || hull_m.is_empty() {
        return Ok(None);
    }
    let simplified = hull_m.simplify((hull_m.get_tolerance() * 64.0).max(5e-4));
    if simplified.status() == MError::NoError && !simplified.is_empty() {
        hull_m = simplified;
    }

    let out_gl = hull_m.get_mesh_gl(-1);
    let num_vert = out_gl.num_vert();
    let num_tri = out_gl.num_tri();
    let stride = out_gl.num_prop as usize;
    if num_vert < 4 || num_tri < 4 {
        return Ok(None);
    }

    let mut positions = Vec::with_capacity(num_vert);
    for v in 0..num_vert {
        let off = v * stride;
        positions.push(Vec3::new(
            out_gl.vert_properties[off],
            out_gl.vert_properties[off + 1],
            out_gl.vert_properties[off + 2],
        ));
    }
    let mut clean_tris: Vec<[u32; 3]> = Vec::with_capacity(num_tri);
    let mut polys: Vec<Vec<u32>> = Vec::with_capacity(num_tri);
    for t in 0..num_tri {
        let a = out_gl.tri_verts[3 * t];
        let b = out_gl.tri_verts[3 * t + 1];
        let c = out_gl.tri_verts[3 * t + 2];
        clean_tris.push([a, b, c]);
        polys.push(vec![a, b, c]);
    }

    let vtx_normals = compute_autosmooth_vertex_normals(&positions, &clean_tris, 30.0);
    let mut geo = Geometry::from_points_and_polygons(positions, &polys)?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vtx_normals),
    )?;
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "collider",
        AttributeColumn::from_i32(vec![1; geo.prim_count()]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "collider_part",
        AttributeColumn::from_i32(vec![part_id; geo.prim_count()]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "collider_part",
        AttributeColumn::from_i32(vec![part_id; geo.point_count()]),
    )?;
    if tag_node_names {
        let name = format!("{prefix}_{part_id}");
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "node_name",
            AttributeColumn::from_strings(vec![name; geo.prim_count()]),
        )?;
    }
    Ok(Some(geo))
}

pub fn eval_convex_decomposition(
    input: &Geometry,
    params: &ConvexDecompositionParams,
) -> Result<Geometry, OpError> {
    let max_hulls = crate::limits::EvalLimits::require_range_u32(
        "convex_decomposition",
        "max_hulls",
        params.max_hulls,
        1,
        crate::limits::EvalLimits::MAX_VHACD_HULLS,
    )? as usize;
    let max_verts = crate::limits::EvalLimits::require_range_u32(
        "convex_decomposition",
        "max_vertices_per_hull",
        params.max_vertices_per_hull,
        4,
        crate::limits::EvalLimits::MAX_VHACD_VERTS_PER_HULL,
    )? as usize;
    if !params.concavity_threshold.is_finite() || params.concavity_threshold <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "convex_decomposition",
            param: "concavity_threshold",
            reason: format!(
                "concavity_threshold must be finite and > 0, got {}",
                params.concavity_threshold
            ),
        });
    }
    let thresh = params.concavity_threshold;
    let prefix = if params.prefix.trim().is_empty() {
        "collider"
    } else {
        params.prefix.trim()
    };

    let positions = input.positions();
    if positions
        .iter()
        .any(|p| !p.is_finite() || p.abs().max_element() > 1.0e13)
    {
        return Err(OpError::InvalidParam {
            op: "convex_decomposition",
            param: "inputs[0]",
            reason: "input geometry contains non-finite or extreme (>1e13) coordinates".to_string(),
        });
    }
    let mut all_tris: Vec<[Vec3; 3]> = Vec::new();
    let mut tm_indices: Vec<[u32; 3]> = Vec::new();
    for prim_idx in 0..input.prim_count() {
        if input.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = input.topology.prim_points(prim_idx);
        if pts.len() < 3 {
            continue;
        }
        let a = pts[0];
        let pa = positions[a as usize];
        for i in 1..(pts.len() - 1) {
            let b = pts[i];
            let c = pts[i + 1];
            let pb = positions[b as usize];
            let pc = positions[c as usize];
            let area_sq = (pb - pa).cross(pc - pa).length_squared();
            if area_sq.is_finite() && area_sq > 1e-12 {
                all_tris.push([pa, pb, pc]);
                tm_indices.push([a, b, c]);
            }
        }
    }
    if all_tris.is_empty() {
        return Err(OpError::InvalidParam {
            op: "convex_decomposition",
            param: "inputs[0]",
            reason: "input geometry contains no non-degenerate polygon faces".to_string(),
        });
    }

    let p_verts: Vec<PVec> = positions.iter().copied().map(to_pvec).collect();
    let surf_trimesh = TriMesh::new(p_verts, tm_indices).map_err(|e| OpError::InvalidParam {
        op: "convex_decomposition",
        param: "inputs[0]",
        reason: format!("failed to build surface TriMesh: {e}"),
    })?;

    struct PartCluster {
        tris: Vec<[Vec3; 3]>,
        concavity: f32,
        hull_q: Vec3,
        surf_q: Vec3,
    }

    let (c0, hq0, sq0) = compute_part_concavity(&all_tris, &surf_trimesh);
    let mut clusters = vec![PartCluster {
        tris: all_tris,
        concavity: c0,
        hull_q: hq0,
        surf_q: sq0,
    }];

    while clusters.len() < max_hulls {
        // Pick cluster with largest concavity exceeding threshold
        let mut worst_idx = None;
        let mut worst_conc = thresh;
        for (idx, cl) in clusters.iter().enumerate() {
            if cl.concavity > worst_conc && cl.tris.len() >= 4 {
                worst_conc = cl.concavity;
                worst_idx = Some(idx);
            }
        }
        let Some(pick) = worst_idx else {
            break;
        };

        let cl = clusters.swap_remove(pick);
        let mut pmin = Vec3::splat(f32::MAX);
        let mut pmax = Vec3::splat(f32::MIN);
        for t in &cl.tris {
            for &p in t {
                pmin = pmin.min(p);
                pmax = pmax.max(p);
            }
        }
        let mid_pt = (pmin + pmax) * 0.5;
        let diag_dir = (cl.hull_q - cl.surf_q).normalize_or_zero();
        // Candidate split planes through deepest surface concavity `surf_q` (or midpoint) along X/Y/Z and diagonal normal
        let mut candidates = vec![
            (cl.surf_q, Vec3::X),
            (cl.surf_q, Vec3::Y),
            (cl.surf_q, Vec3::Z),
            (mid_pt, Vec3::X),
            (mid_pt, Vec3::Y),
            (mid_pt, Vec3::Z),
        ];
        if diag_dir != Vec3::ZERO {
            // Orthogonal tangent planes through `surf_q` perpendicular to concavity vector cut cleanly into concave corners
            let up = if diag_dir.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            };
            let tan_a = up.cross(diag_dir).normalize_or_zero();
            if tan_a != Vec3::ZERO {
                candidates.push((cl.surf_q, tan_a));
                candidates.push((cl.surf_q, diag_dir.cross(tan_a).normalize_or_zero()));
            }
        }

        type ConvexSplitCandidate = (Vec<[Vec3; 3]>, Vec<[Vec3; 3]>, f32);
        let mut best_split: Option<ConvexSplitCandidate> = None;
        for (origin, normal) in candidates {
            if normal == Vec3::ZERO {
                continue;
            }
            let mut pos_tris = Vec::new();
            let mut neg_tris = Vec::new();
            for &tri in &cl.tris {
                pos_tris.extend(clip_tri_against_halfspace(tri, origin, normal, true));
                neg_tris.extend(clip_tri_against_halfspace(tri, origin, normal, false));
            }
            if pos_tris.len() < 4 || neg_tris.len() < 4 {
                continue;
            }
            // Score split by balanced volume sum of child bounding boxes
            let bbox_vol = |ts: &[[Vec3; 3]]| -> f32 {
                let mut lo = Vec3::splat(f32::MAX);
                let mut hi = Vec3::splat(f32::MIN);
                for t in ts {
                    for &p in t {
                        lo = lo.min(p);
                        hi = hi.max(p);
                    }
                }
                let s = (hi - lo).max(Vec3::splat(1e-4));
                s.x * s.y * s.z
            };
            let score = bbox_vol(&pos_tris) + bbox_vol(&neg_tris);
            if best_split.as_ref().is_none_or(|b| score < b.2) {
                best_split = Some((pos_tris, neg_tris, score));
            }
        }

        if let Some((pos_tris, neg_tris, _)) = best_split {
            let (cp, hqp, sqp) = compute_part_concavity(&pos_tris, &surf_trimesh);
            let (cn, hqn, sqn) = compute_part_concavity(&neg_tris, &surf_trimesh);
            clusters.push(PartCluster {
                tris: pos_tris,
                concavity: cp,
                hull_q: hqp,
                surf_q: sqp,
            });
            clusters.push(PartCluster {
                tris: neg_tris,
                concavity: cn,
                hull_q: hqn,
                surf_q: sqn,
            });
        } else {
            // Unsplittable further: mark zero concavity and put back
            clusters.push(PartCluster {
                concavity: 0.0,
                ..cl
            });
            break;
        }
    }

    let mut hull_geos: Vec<Geometry> = Vec::with_capacity(clusters.len());
    for cl in &clusters {
        let pid = hull_geos.len() as i32;
        if let Some(hg) =
            hull_geometry_from_tris(&cl.tris, max_verts, pid, prefix, params.tag_node_names)?
        {
            hull_geos.push(hg);
        }
    }
    if hull_geos.is_empty() {
        return Err(OpError::InvalidParam {
            op: "convex_decomposition",
            param: "inputs[0]",
            reason: "failed to generate any non-degenerate convex collision hulls".to_string(),
        });
    }
    let refs: Vec<&Geometry> = hull_geos.iter().collect();
    crate::modeling::eval_merge(&refs)
}
