use std::collections::{BTreeMap, HashMap, HashSet};

use glam::Vec3;
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, ElementGroup, Geometry, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

/// Shading normal weighting & splitting strategy for `op = "normals"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NormalsMode {
    /// Face-area-weighted auto-smooth vertex normals (`A^weight_power`, eliminating shading gradients on beveled flat panels).
    #[default]
    FaceWeighted,
    /// Corner-interior-angle-weighted auto-smooth vertex normals (tessellation-invariant smooth shading with hard creases).
    AngleWeighted,
    /// Continuous smooth `Point` `@N` across all connected faces (drops split `Vertex` `@N`).
    Smooth,
    /// Faceted per-polygon flat `Vertex` `@N` (every edge rendered sharp).
    Flat,
}

fn default_crease_angle() -> f32 {
    42.0
}

fn default_weight_power() -> f32 {
    2.0
}

/// Parameters for `normals` (`aliases: autosmooth, facet, cusp_normals`):
/// recomputes clean `Vertex` or `Point` `@N` with Face-Weighted Normals (FWN), dihedral crease splitting,
/// explicit hard-edge seam groups, and optional winding reversal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalsParams {
    /// Normal computation mode (`face_weighted`, `angle_weighted`, `smooth`, `flat`).
    #[serde(default)]
    pub mode: NormalsMode,
    /// Dihedral angle threshold in degrees (`0.0..=180.0`, default `42.0`) above which adjacent polygon normals split cleanly.
    #[serde(default = "default_crease_angle")]
    pub crease_angle_deg: f32,
    /// Exponent `p` applied to polygon area (`area^p`, `0.0..=8.0`, default `2.0`) in `face_weighted` mode so large planar faces stay flat next to narrow bevels.
    #[serde(default = "default_weight_power")]
    pub weight_power: f32,
    /// Optional `Primitive` or `Point` group marking forced hard-edge creases (group border edges for `Primitive` groups; edges with both endpoints selected for `Point` groups).
    #[serde(default)]
    pub hard_group: Option<String>,
    /// Optional `Primitive` or `Point` group restricting which polygons are reversed or recomputed.
    #[serde(default)]
    pub group: Option<String>,
    /// Reverse polygon vertex winding (and polyline point order) and flip resulting normals.
    #[serde(default)]
    pub reverse: bool,
    /// Repair inconsistent or inverted polygon winding per connected component (orients closed shells outward via signed volume).
    #[serde(default)]
    pub fix_winding: bool,
}

impl Default for NormalsParams {
    fn default() -> Self {
        Self {
            mode: NormalsMode::FaceWeighted,
            crease_angle_deg: default_crease_angle(),
            weight_power: default_weight_power(),
            hard_group: None,
            group: None,
            reverse: false,
            fix_winding: false,
        }
    }
}

#[inline]
fn sorted_edge(u: u32, v: u32) -> (u32, u32) {
    if u < v { (u, v) } else { (v, u) }
}

/// Computes Newell area-vector (`2 * area * unit_normal`) for a polygon loop.
pub(crate) fn polygon_newell_twice_area_vec(positions: &[Vec3], pts: &[u32]) -> Vec3 {
    let n = pts.len();
    if n < 3 {
        return Vec3::ZERO;
    }
    let mut newell = Vec3::ZERO;
    for i in 0..n {
        let pu = positions[pts[i] as usize];
        let pv = positions[pts[(i + 1) % n] as usize];
        newell.x += (pu.y - pv.y) * (pu.z + pv.z);
        newell.y += (pu.z - pv.z) * (pu.x + pv.x);
        newell.z += (pu.x - pv.x) * (pu.y + pv.y);
    }
    newell
}

fn resolve_prim_selection(
    geo: &Geometry,
    group_name: Option<&str>,
) -> Result<Option<Vec<bool>>, OpError> {
    let Some(gname) = group_name else {
        return Ok(None);
    };
    let grp = geo
        .get_group(gname)
        .ok_or_else(|| OpError::group_not_found(geo, gname))?;
    match grp.domain {
        AttributeDomain::Primitive => Ok(Some(grp.mask.as_ref().clone())),
        _ => {
            let pt_mask = geo
                .resolve_point_mask(gname)
                .ok_or_else(|| OpError::group_not_found(geo, gname))?;
            let mask = (0..geo.prim_count())
                .map(|p_idx| {
                    let pts = geo.topology.prim_points(p_idx);
                    !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                })
                .collect();
            Ok(Some(mask))
        }
    }
}

fn resolve_hard_edges(
    geo: &Geometry,
    hard_group_name: Option<&str>,
) -> Result<HashSet<(u32, u32)>, OpError> {
    let mut hard = HashSet::new();
    let Some(gname) = hard_group_name else {
        return Ok(hard);
    };
    let grp = geo
        .get_group(gname)
        .ok_or_else(|| OpError::group_not_found(geo, gname))?;

    match grp.domain {
        AttributeDomain::Primitive => {
            // Border edges where adjacent polygons have differing group membership (or open border of selected faces)
            let mut edge_membership: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
            for p_idx in 0..geo.prim_count() {
                if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
                    continue;
                }
                let pts = geo.topology.prim_points(p_idx);
                if pts.len() < 3 {
                    continue;
                }
                let sel = grp.mask[p_idx];
                for i in 0..pts.len() {
                    let u = pts[i];
                    let v = pts[(i + 1) % pts.len()];
                    if u == v {
                        continue;
                    }
                    let entry = edge_membership.entry(sorted_edge(u, v)).or_insert((0, 0));
                    if sel {
                        entry.0 += 1;
                    } else {
                        entry.1 += 1;
                    }
                }
            }
            for (ekey, (in_cnt, out_cnt)) in edge_membership {
                if in_cnt > 0 && out_cnt > 0 {
                    hard.insert(ekey);
                }
            }
        }
        _ => {
            let pt_mask = geo
                .resolve_point_mask(gname)
                .ok_or_else(|| OpError::group_not_found(geo, gname))?;
            for p_idx in 0..geo.prim_count() {
                if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
                    continue;
                }
                let pts = geo.topology.prim_points(p_idx);
                if pts.len() < 3 {
                    continue;
                }
                for i in 0..pts.len() {
                    let u = pts[i];
                    let v = pts[(i + 1) % pts.len()];
                    if u != v && pt_mask[u as usize] && pt_mask[v as usize] {
                        hard.insert(sorted_edge(u, v));
                    }
                }
            }
        }
    }

    Ok(hard)
}

fn reverse_selected_primitives(
    geo: &Geometry,
    sel_mask: Option<&[bool]>,
) -> Result<Geometry, OpError> {
    let mut new_v2p = Vec::with_capacity(geo.vertex_count());
    let mut new_offsets = Vec::with_capacity(geo.prim_count() + 1);
    new_offsets.push(0);
    let mut new_kinds = Vec::with_capacity(geo.prim_count());
    let mut vtx_gather = Vec::with_capacity(geo.vertex_count());

    for p_idx in 0..geo.prim_count() {
        let kind = geo.topology.prim_kind(p_idx);
        let range = geo.topology.prim_vertex_range(p_idx);
        let should_rev = sel_mask.is_none_or(|m| m[p_idx])
            && matches!(kind, PrimKind::Polygon | PrimKind::Polyline { .. });
        if should_rev {
            for v in range.rev() {
                new_v2p.push(geo.topology.vertex_to_point[v]);
                vtx_gather.push(v);
            }
        } else {
            for v in range {
                new_v2p.push(geo.topology.vertex_to_point[v]);
                vtx_gather.push(v);
            }
        }
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(kind);
    }

    let vertex_attribs = geo
        .vertex_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&vtx_gather)))
        .collect();

    let mut groups = BTreeMap::new();
    for (gname, grp) in &geo.groups {
        if grp.domain == AttributeDomain::Vertex {
            groups.insert(
                gname.clone(),
                ElementGroup::new(
                    AttributeDomain::Vertex,
                    vtx_gather.iter().map(|&i| grp.mask[i]).collect(),
                ),
            );
        } else {
            groups.insert(gname.clone(), grp.clone());
        }
    }

    let out = Geometry {
        point_count: geo.point_count,
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs: geo.point_attribs.clone(),
        vertex_attribs,
        prim_attribs: geo.prim_attribs.clone(),
        detail_attribs: geo.detail_attribs.clone(),
        groups,
        prototypes: geo.prototypes.clone(),
    };
    out.validate()?;
    Ok(out)
}

fn fix_consistent_winding(geo: &Geometry, sel_mask: Option<&[bool]>) -> Result<Geometry, OpError> {
    let prim_count = geo.prim_count();
    let mut is_target_poly = vec![false; prim_count];
    // Use BTreeMap so adjacency order is 100% deterministic across processes (critical for SHA-256 caching).
    let mut edge_inc: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    let mut any_poly = false;

    for p_idx in 0..prim_count {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        if sel_mask.is_some_and(|m| !m[p_idx]) {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        // Skip degenerate polygons with fewer than 3 distinct vertex indices (e.g. `[a, b, a]`)
        // so they cannot pollute neighbor edge incidence counts.
        let mut distinct = 0usize;
        for (i, &p) in pts.iter().enumerate() {
            if !pts[..i].contains(&p) {
                distinct += 1;
                if distinct >= 3 {
                    break;
                }
            }
        }
        if distinct < 3 {
            continue;
        }
        is_target_poly[p_idx] = true;
        any_poly = true;
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            if u == v {
                continue;
            }
            let (ekey, is_fwd) = if u < v {
                ((u, v), true)
            } else {
                ((v, u), false)
            };
            edge_inc.entry(ekey).or_default().push((p_idx, is_fwd));
        }
    }
    if !any_poly {
        return Ok(geo.clone());
    }

    // Build deterministic manifold 2-face adjacency list (skipping non-manifold >2-face edges for safety).
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); prim_count];
    for inc in edge_inc.values() {
        if inc.len() == 2 && inc[0].0 != inc[1].0 {
            let (f0, d0) = inc[0];
            let (f1, d1) = inc[1];
            // Adjacent faces are consistently oriented iff their shared edge runs in opposite directions.
            let same_dir = d0 == d1;
            adj[f0].push((f1, same_dir));
            adj[f1].push((f0, same_dir));
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    let positions = geo.positions();
    let mut visited = vec![false; prim_count];
    let mut flip = vec![false; prim_count];
    let mut in_comp = vec![false; prim_count];
    let mut queue = std::collections::VecDeque::new();
    let mut comp_faces = Vec::new();

    for seed in 0..prim_count {
        if !is_target_poly[seed] || visited[seed] {
            continue;
        }
        visited[seed] = true;
        flip[seed] = false;
        queue.clear();
        comp_faces.clear();
        queue.push_back(seed);

        while let Some(cur) = queue.pop_front() {
            comp_faces.push(cur);
            in_comp[cur] = true;
            for &(nbr, same_dir) in &adj[cur] {
                if !visited[nbr] {
                    visited[nbr] = true;
                    flip[nbr] = flip[cur] ^ same_dir;
                    queue.push_back(nbr);
                }
            }
        }

        // Check whether THIS component is closed and consistently 2-manifold after `flip`,
        // filtering edge incidences to `comp_faces` so two closed shells touching at a shared
        // non-manifold edge still orient outward independently.
        let mut is_closed_consistent = true;
        'closed_check: for &fi in &comp_faces {
            let pts = geo.topology.prim_points(fi);
            for i in 0..pts.len() {
                let u = pts[i];
                let v = pts[(i + 1) % pts.len()];
                if u == v {
                    continue;
                }
                let ekey = sorted_edge(u, v);
                let Some(inc) = edge_inc.get(&ekey) else {
                    is_closed_consistent = false;
                    break 'closed_check;
                };
                let mut c0: Option<(usize, bool)> = None;
                let mut c1: Option<(usize, bool)> = None;
                let mut count = 0usize;
                for &(f, d) in inc {
                    if in_comp[f] {
                        count += 1;
                        if count == 1 {
                            c0 = Some((f, d));
                        } else if count == 2 {
                            c1 = Some((f, d));
                        } else {
                            break;
                        }
                    }
                }
                if count != 2 {
                    is_closed_consistent = false;
                    break 'closed_check;
                }
                let (f0, d0) = c0.unwrap();
                let (f1, d1) = c1.unwrap();
                if f0 == f1 || (d0 ^ flip[f0]) == (d1 ^ flip[f1]) {
                    is_closed_consistent = false;
                    break 'closed_check;
                }
            }
        }

        if is_closed_consistent {
            let seed_pts = geo.topology.prim_points(seed);
            let origin = positions[seed_pts[0] as usize].as_dvec3();
            let mut vol6 = 0.0f64;
            for &fi in &comp_faces {
                let pts = geo.topology.prim_points(fi);
                let a = positions[pts[0] as usize].as_dvec3() - origin;
                let sign = if flip[fi] { -1.0 } else { 1.0 };
                for k in 1..(pts.len() - 1) {
                    let b = positions[pts[k] as usize].as_dvec3() - origin;
                    let c = positions[pts[k + 1] as usize].as_dvec3() - origin;
                    vol6 += sign * a.dot(b.cross(c));
                }
            }
            if vol6.is_finite() && vol6 < -1e-17 {
                for &fi in &comp_faces {
                    flip[fi] = !flip[fi];
                }
            }
        } else {
            // For open sheets, preserve the majority input orientation so only minority flipped faces reverse.
            let flipped_cnt = comp_faces.iter().filter(|&&fi| flip[fi]).count();
            if flipped_cnt * 2 > comp_faces.len() {
                for &fi in &comp_faces {
                    flip[fi] = !flip[fi];
                }
            }
        }

        for &fi in &comp_faces {
            in_comp[fi] = false;
        }
    }

    if flip.iter().any(|&f| f) {
        reverse_selected_primitives(geo, Some(&flip))
    } else {
        Ok(geo.clone())
    }
}

/// Evaluates `op = "normals"` (`autosmooth` / `facet` / `cusp_normals`).
pub fn eval_normals(input: &Geometry, params: &NormalsParams) -> Result<Geometry, OpError> {
    let crease_deg = crate::limits::EvalLimits::require_range_f32(
        "normals",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    let weight_power = crate::limits::EvalLimits::require_range_f32(
        "normals",
        "weight_power",
        params.weight_power,
        0.0,
        8.0,
    )?;

    let prim_sel = resolve_prim_selection(input, params.group.as_deref())?;
    let wound = if params.fix_winding {
        fix_consistent_winding(input, prim_sel.as_deref())?
    } else {
        input.clone()
    };
    let mut work = if params.reverse {
        reverse_selected_primitives(&wound, prim_sel.as_deref())?
    } else {
        wound
    };

    let hard_edges = resolve_hard_edges(&work, params.hard_group.as_deref())?;
    let has_polygons = (0..work.prim_count()).any(|p| {
        work.topology.prim_kind(p) == PrimKind::Polygon && work.topology.prim_points(p).len() >= 3
    });

    if !has_polygons {
        // On point clouds / polylines without polygons, flip existing `@N` if `reverse = true`.
        if params.reverse {
            let pt_sel = match &params.group {
                Some(g) => Some(
                    work.resolve_point_mask(g)
                        .ok_or_else(|| OpError::group_not_found(&work, g))?,
                ),
                None => None,
            };
            if let Some(col) = work.get_attrib_mut(AttributeDomain::Point, "N")
                && let Some(ns) = col.make_mut_vec3()
            {
                for (i, n) in ns.iter_mut().enumerate() {
                    if pt_sel.as_ref().is_none_or(|m| m[i]) {
                        *n = -*n;
                    }
                }
            }
        }
        return Ok(work);
    }

    match params.mode {
        NormalsMode::Smooth => {
            let new_pt_n = compute_weighted_point_normals(&work, weight_power);
            let existing_pt_n = work
                .get_attrib(AttributeDomain::Point, "N")
                .and_then(AttributeColumn::as_vec3)
                .map(<[Vec3]>::to_vec);
            let final_pt_n = if let Some(sel) = &prim_sel {
                let mut touched_pt = vec![false; work.point_count()];
                for (p_idx, &is_sel) in sel.iter().enumerate() {
                    if is_sel && work.topology.prim_kind(p_idx) == PrimKind::Polygon {
                        for &pt in work.topology.prim_points(p_idx) {
                            touched_pt[pt as usize] = true;
                        }
                    }
                }
                let fallback = existing_pt_n.unwrap_or_else(|| work.compute_point_normals());
                (0..work.point_count())
                    .map(|i| {
                        if touched_pt[i] {
                            new_pt_n[i]
                        } else {
                            fallback[i]
                        }
                    })
                    .collect()
            } else {
                // Preserve non-polygon scatter/marker point normals if present
                merge_polygon_point_normals(&work, new_pt_n, existing_pt_n.as_deref())
            };
            if let Some(sel) = &prim_sel {
                // If `Vertex @N` already exists (e.g. from `box`/`bevel`), update the selected
                // polygons' vertex normals from `final_pt_n` so stale/inverted vertex `@N` does
                // not override smooth normals during export or rendering.
                if let Some(vcol) = work.vertex_attribs.get_mut("N")
                    && let Some(vns) = vcol.make_mut_vec3()
                {
                    let topo = &work.topology;
                    for (p_idx, &is_sel) in sel.iter().enumerate() {
                        if is_sel && topo.prim_kind(p_idx) == PrimKind::Polygon {
                            let range = topo.prim_vertex_range(p_idx);
                            for v_idx in range {
                                let pt = topo.vertex_to_point[v_idx] as usize;
                                vns[v_idx] = final_pt_n[pt];
                            }
                        }
                    }
                }
            } else {
                work.vertex_attribs.remove("N");
            }
            work.insert_attrib(
                AttributeDomain::Point,
                "N",
                AttributeColumn::from_vec3(final_pt_n),
            )?;
        }
        NormalsMode::Flat | NormalsMode::FaceWeighted | NormalsMode::AngleWeighted => {
            let eff_crease = if params.mode == NormalsMode::Flat {
                0.0
            } else {
                crease_deg
            };
            let computed_vtx_n = compute_polygon_vertex_normals(
                &work,
                params.mode,
                eff_crease,
                weight_power,
                &hard_edges,
            );

            let final_vtx_n = if let Some(sel) = &prim_sel {
                let prev_vtx_n = extract_fallback_vertex_normals(&work);
                let mut out_vn = prev_vtx_n;
                for (p_idx, &is_sel) in sel.iter().enumerate() {
                    if is_sel {
                        let range = work.topology.prim_vertex_range(p_idx);
                        out_vn[range.clone()].copy_from_slice(&computed_vtx_n[range]);
                    }
                }
                out_vn
            } else {
                computed_vtx_n
            };

            work.insert_attrib(
                AttributeDomain::Vertex,
                "N",
                AttributeColumn::from_vec3(final_vtx_n.clone()),
            )?;

            // Keep Point `@N` synchronized if already present so downstream `@N` point expressions never read stale pre-deform normals
            if work.get_attrib(AttributeDomain::Point, "N").is_some() {
                let synced_pt_n = average_vertex_normals_to_points(&work, &final_vtx_n);
                work.insert_attrib(
                    AttributeDomain::Point,
                    "N",
                    AttributeColumn::from_vec3(synced_pt_n),
                )?;
            }
        }
    }

    if work.get_attrib(AttributeDomain::Primitive, "N").is_some() {
        let prim_n = work.compute_prim_normals();
        work.insert_attrib(
            AttributeDomain::Primitive,
            "N",
            AttributeColumn::from_vec3(prim_n),
        )?;
    }

    work.validate()?;
    Ok(work)
}

/// Automatically heals stale `Vertex`/`Point`/`Primitive` `@N` after an operator deforms `@P` on polygon geometry.
/// Isolated non-polygon points (such as scatter clouds or markers) preserve their existing `Point` `@N`.
pub(crate) fn refresh_deformed_normals(
    geo: &mut Geometry,
    crease_angle_deg: f32,
    weight_power: f32,
) -> Result<(), OpError> {
    let has_polygons = (0..geo.prim_count()).any(|p| {
        geo.topology.prim_kind(p) == PrimKind::Polygon && geo.topology.prim_points(p).len() >= 3
    });
    if !has_polygons {
        return Ok(());
    }

    let had_vtx_n = geo.get_attrib(AttributeDomain::Vertex, "N").is_some();
    let had_pt_n = geo.get_attrib(AttributeDomain::Point, "N").is_some();
    let had_prim_n = geo.get_attrib(AttributeDomain::Primitive, "N").is_some();

    if !had_vtx_n && !had_pt_n && !had_prim_n {
        return Ok(());
    }

    if had_vtx_n {
        let empty_hard = HashSet::new();
        let new_vn = compute_polygon_vertex_normals(
            geo,
            NormalsMode::FaceWeighted,
            crease_angle_deg,
            weight_power,
            &empty_hard,
        );
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "N",
            AttributeColumn::from_vec3(new_vn.clone()),
        )?;
        if had_pt_n {
            let synced_pt = average_vertex_normals_to_points(geo, &new_vn);
            geo.insert_attrib(
                AttributeDomain::Point,
                "N",
                AttributeColumn::from_vec3(synced_pt),
            )?;
        }
    } else if had_pt_n {
        let old_pt = geo
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(AttributeColumn::as_vec3)
            .map(<[Vec3]>::to_vec);
        let new_pt = compute_weighted_point_normals(geo, 1.0);
        let merged = merge_polygon_point_normals(geo, new_pt, old_pt.as_deref());
        geo.insert_attrib(
            AttributeDomain::Point,
            "N",
            AttributeColumn::from_vec3(merged),
        )?;
    }

    if had_prim_n {
        let prim_n = geo.compute_prim_normals();
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "N",
            AttributeColumn::from_vec3(prim_n),
        )?;
    }

    Ok(())
}

fn compute_weighted_point_normals(geo: &Geometry, weight_power: f32) -> Vec<Vec3> {
    let positions = geo.positions();
    let mut acc = vec![Vec3::ZERO; geo.point_count()];
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        let twice_area_vec = polygon_newell_twice_area_vec(positions, pts);
        let area = 0.5 * twice_area_vec.length();
        let unit = twice_area_vec.normalize_or_zero();
        if unit == Vec3::ZERO {
            continue;
        }
        let w = if (weight_power - 1.0).abs() < 1e-6 {
            area.max(1e-12)
        } else if weight_power <= 1e-6 {
            1.0
        } else {
            libm::powf(area.max(1e-12), weight_power)
        };
        let contrib = unit * w;
        for &pt in pts {
            acc[pt as usize] += contrib;
        }
    }
    for n in &mut acc {
        let u = n.normalize_or_zero();
        *n = if u == Vec3::ZERO { Vec3::Y } else { u };
    }
    acc
}

fn merge_polygon_point_normals(
    geo: &Geometry,
    poly_pt_normals: Vec<Vec3>,
    old_pt_normals: Option<&[Vec3]>,
) -> Vec<Vec3> {
    let Some(old) = old_pt_normals else {
        return poly_pt_normals;
    };
    let mut in_poly = vec![false; geo.point_count()];
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) == PrimKind::Polygon {
            for &pt in geo.topology.prim_points(p_idx) {
                in_poly[pt as usize] = true;
            }
        }
    }
    poly_pt_normals
        .into_iter()
        .enumerate()
        .map(|(i, n)| if in_poly[i] { n } else { old[i] })
        .collect()
}

fn average_vertex_normals_to_points(geo: &Geometry, vtx_normals: &[Vec3]) -> Vec<Vec3> {
    let old_pt = geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let mut acc = vec![Vec3::ZERO; geo.point_count()];
    let mut has_poly_vtx = vec![false; geo.point_count()];
    for p_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let range = geo.topology.prim_vertex_range(p_idx);
        if range.len() < 3 {
            continue;
        }
        for v_idx in range {
            let pt = geo.topology.vertex_to_point[v_idx] as usize;
            acc[pt] += vtx_normals[v_idx];
            has_poly_vtx[pt] = true;
        }
    }
    (0..geo.point_count())
        .map(|i| {
            if has_poly_vtx[i] {
                let u = acc[i].normalize_or_zero();
                if u == Vec3::ZERO { Vec3::Y } else { u }
            } else if let Some(old) = old_pt {
                old[i]
            } else {
                Vec3::Y
            }
        })
        .collect()
}

fn extract_fallback_vertex_normals(geo: &Geometry) -> Vec<Vec3> {
    if let Some(vn) = geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3)
    {
        return vn.to_vec();
    }
    if let Some(pn) = geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3)
    {
        return geo
            .topology
            .vertex_to_point
            .iter()
            .map(|&pt| pn[pt as usize])
            .collect();
    }
    let prim_n = geo.compute_prim_normals();
    let mut out = vec![Vec3::Y; geo.vertex_count()];
    for (p_idx, &n) in prim_n.iter().enumerate() {
        let range = geo.topology.prim_vertex_range(p_idx);
        for v in range {
            out[v] = n;
        }
    }
    out
}

#[derive(Clone, Default)]
struct InlineEdgePolys {
    inline: [u32; 2],
    len: u8,
    extra: Vec<u32>,
}

impl InlineEdgePolys {
    #[inline]
    fn push_unique(&mut self, p: u32) {
        if self
            .inline
            .iter()
            .take(self.len.min(2) as usize)
            .any(|&v| v == p)
        {
            return;
        }
        if self.extra.contains(&p) {
            return;
        }
        if self.len < 2 {
            self.inline[self.len as usize] = p;
            self.len += 1;
        } else {
            self.extra.push(p);
            self.len = self.len.saturating_add(1);
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize)) {
        for &v in self.inline.iter().take(self.len.min(2) as usize) {
            f(v as usize);
        }
        for &p in &self.extra {
            f(p as usize);
        }
    }
}

#[inline]
fn packed_edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = sorted_edge(a, b);
    ((lo as u64) << 32) | (hi as u64)
}

pub(crate) fn compute_polygon_vertex_normals(
    geo: &Geometry,
    mode: NormalsMode,
    crease_angle_deg: f32,
    weight_power: f32,
    hard_edges: &HashSet<(u32, u32)>,
) -> Vec<Vec3> {
    let positions = geo.positions();
    let prim_count = geo.prim_count();
    let pt_count = geo.point_count();
    let cos_thresh = libm::cosf(crease_angle_deg.clamp(0.0, 180.0).to_radians());

    let existing_vtx_n = geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3);

    let mut face_unit_n = vec![Vec3::Y; prim_count];
    let mut face_raw_area = vec![0.0f64; prim_count];
    let mut face_valid_area = vec![false; prim_count];
    let is_flat = mode == NormalsMode::Flat || crease_angle_deg <= 1e-4;

    if is_flat {
        let mut out_vtx_n = vec![Vec3::Y; geo.vertex_count()];
        for p_idx in 0..prim_count {
            let range = geo.topology.prim_vertex_range(p_idx);
            if geo.topology.prim_kind(p_idx) != PrimKind::Polygon || range.len() < 3 {
                if let Some(vn) = existing_vtx_n {
                    out_vtx_n[range.clone()].copy_from_slice(&vn[range]);
                }
                continue;
            }
            let pts = geo.topology.prim_points(p_idx);
            let unit = polygon_newell_twice_area_vec(positions, pts).normalize_or_zero();
            let n_self = if unit == Vec3::ZERO { Vec3::Y } else { unit };
            for v in range {
                out_vtx_n[v] = n_self;
            }
        }
        return out_vtx_n;
    }

    let mut pt_incident_polys: Vec<Vec<u32>> = vec![Vec::new(); pt_count];
    let mut edge_to_polys: HashMap<u64, InlineEdgePolys> =
        HashMap::with_capacity(geo.vertex_count() / 2 + 16);

    for p_idx in 0..prim_count {
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        let twice_area_vec = polygon_newell_twice_area_vec(positions, pts);
        let area = 0.5 * twice_area_vec.length();
        let unit = twice_area_vec.normalize_or_zero();
        let is_valid = unit != Vec3::ZERO && area > 1e-12;
        face_unit_n[p_idx] = if is_valid { unit } else { Vec3::Y };
        face_raw_area[p_idx] = if is_valid { area as f64 } else { 0.0 };
        face_valid_area[p_idx] = is_valid;

        let p_u32 = p_idx as u32;
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            let inc = &mut pt_incident_polys[u as usize];
            if !inc.contains(&p_u32) {
                inc.push(p_u32);
            }
            // Skip degenerate zero-area slivers when building edge adjacency so they cannot
            // bump manifold edge degree to 3 and block coplanar patch merging.
            if is_valid && u != v {
                edge_to_polys
                    .entry(packed_edge_key(u, v))
                    .or_default()
                    .push_unique(p_u32);
            }
        }
    }

    // For FaceWeighted mode, group edge-adjacent coplanar polygons (dihedral <= 1.5 deg relative
    // to BOTH neighbor and patch seed, preventing chain drift on high-segment cylinders!) into
    // planar patches. Each patch is weighted once per vertex fan using scale-normalized `f64`
    // `(patch_area / max_patch_area)^weight_power` (zero overflow/underflow for all `p in [0, 8]`
    // and 100% tessellation-invariant!).
    let mut prim_patch_id = vec![u32::MAX; prim_count];
    let mut patch_unit_n: Vec<Vec3> = Vec::new();
    let mut patch_weight: Vec<f32> = Vec::new();

    if mode == NormalsMode::FaceWeighted {
        const COPLANAR_COS: f32 = 0.99965; // ~1.51 degrees
        let mut patch_areas: Vec<f64> = Vec::new();
        let mut patch_queue: Vec<usize> = Vec::with_capacity(16);
        let mut max_patch_area = 0.0f64;

        for seed in 0..prim_count {
            if prim_patch_id[seed] != u32::MAX
                || geo.topology.prim_kind(seed) != PrimKind::Polygon
                || geo.topology.prim_points(seed).len() < 3
            {
                continue;
            }
            let pid = patch_areas.len() as u32;
            prim_patch_id[seed] = pid;
            let n_seed = face_unit_n[seed];
            if !face_valid_area[seed] || weight_power <= 1e-6 {
                patch_areas.push(face_raw_area[seed]);
                patch_unit_n.push(n_seed);
                max_patch_area = max_patch_area.max(face_raw_area[seed]);
                continue;
            }

            patch_queue.clear();
            patch_queue.push(seed);
            let mut total_area = 0.0f64;
            let mut area_n_sum = glam::DVec3::ZERO;

            while let Some(cur) = patch_queue.pop() {
                let a = face_raw_area[cur];
                total_area += a;
                area_n_sum += face_unit_n[cur].as_dvec3() * a;
                let n_cur = face_unit_n[cur];
                let pts = geo.topology.prim_points(cur);
                for i in 0..pts.len() {
                    let u = pts[i];
                    let v = pts[(i + 1) % pts.len()];
                    if u == v || hard_edges.contains(&sorted_edge(u, v)) {
                        continue;
                    }
                    if let Some(ep) = edge_to_polys.get(&packed_edge_key(u, v))
                        && ep.len == 2
                    {
                        ep.for_each(|nbr| {
                            if prim_patch_id[nbr] == u32::MAX
                                && face_valid_area[nbr]
                                && n_cur.dot(face_unit_n[nbr]) >= COPLANAR_COS
                                && n_seed.dot(face_unit_n[nbr]) >= COPLANAR_COS
                            {
                                prim_patch_id[nbr] = pid;
                                patch_queue.push(nbr);
                            }
                        });
                    }
                }
            }

            let avg_n = area_n_sum.normalize_or_zero().as_vec3();
            patch_unit_n.push(if avg_n == Vec3::ZERO { n_seed } else { avg_n });
            patch_areas.push(total_area);
            max_patch_area = max_patch_area.max(total_area);
        }

        let norm_denom = max_patch_area.max(1e-30);
        patch_weight.reserve(patch_areas.len());
        for area in patch_areas {
            let w = if weight_power <= 1e-6 {
                1.0f32
            } else {
                let rel = (area / norm_denom).clamp(1e-12, 1.0);
                let wp = libm::pow(rel, weight_power as f64);
                (wp as f32).max(1e-30)
            };
            patch_weight.push(w);
        }
    }

    let mut pt_touches_hard = vec![false; pt_count];
    for &(u, v) in hard_edges {
        if (u as usize) < pt_count {
            pt_touches_hard[u as usize] = true;
        }
        if (v as usize) < pt_count {
            pt_touches_hard[v as usize] = true;
        }
    }

    let mut out_vtx_n = vec![Vec3::Y; geo.vertex_count()];
    let mut visited_buf: Vec<usize> = Vec::with_capacity(12);
    let mut stack_buf: Vec<usize> = Vec::with_capacity(12);
    let mut seen_patches: Vec<u32> = Vec::with_capacity(8);

    // Precompute per-point shared normal whenever all incident faces around `pt` are mutually smooth
    // and connected through shared edges (eliminates 4x redundant corner fan walks on >90% of vertices!).
    let mut fast_pt_normal: Vec<Option<Vec3>> = vec![None; pt_count];
    if matches!(mode, NormalsMode::FaceWeighted | NormalsMode::Smooth) {
        for pt in 0..pt_count {
            if pt_touches_hard[pt] {
                continue;
            }
            let inc = &pt_incident_polys[pt];
            if inc.is_empty() {
                continue;
            }
            if inc.len() == 1 {
                fast_pt_normal[pt] = Some(face_unit_n[inc[0] as usize]);
                continue;
            }
            if inc.len() <= 8 {
                let mut all_pairs_smooth = true;
                'pairs: for i in 0..inc.len() {
                    let ni = face_unit_n[inc[i] as usize];
                    for j in (i + 1)..inc.len() {
                        if ni.dot(face_unit_n[inc[j] as usize]) < cos_thresh {
                            all_pairs_smooth = false;
                            break 'pairs;
                        }
                    }
                }
                if all_pairs_smooth {
                    collect_smooth_fan_around_vertex(
                        geo,
                        pt as u32,
                        inc[0] as usize,
                        &face_unit_n,
                        cos_thresh,
                        hard_edges,
                        &edge_to_polys,
                        &mut visited_buf,
                        &mut stack_buf,
                    );
                    if visited_buf.len() == inc.len() {
                        let mut sum = Vec3::ZERO;
                        if mode == NormalsMode::FaceWeighted {
                            seen_patches.clear();
                            for &f_u32 in inc {
                                let pid = prim_patch_id[f_u32 as usize];
                                if pid != u32::MAX && !seen_patches.contains(&pid) {
                                    seen_patches.push(pid);
                                    sum += patch_unit_n[pid as usize] * patch_weight[pid as usize];
                                }
                            }
                        } else {
                            for &f_u32 in inc {
                                sum += face_unit_n[f_u32 as usize];
                            }
                        }
                        let unit = sum.normalize_or_zero();
                        fast_pt_normal[pt] = Some(if unit == Vec3::ZERO {
                            face_unit_n[inc[0] as usize]
                        } else {
                            unit
                        });
                    }
                }
            }
        }
    }

    for p_idx in 0..prim_count {
        let range = geo.topology.prim_vertex_range(p_idx);
        if geo.topology.prim_kind(p_idx) != PrimKind::Polygon || range.len() < 3 {
            if let Some(vn) = existing_vtx_n {
                out_vtx_n[range.clone()].copy_from_slice(&vn[range]);
            }
            continue;
        }

        let n_self = face_unit_n[p_idx];
        let pts = geo.topology.prim_points(p_idx);
        for (local_c, &pt) in pts.iter().enumerate() {
            let v_global = range.start + local_c;
            if let Some(fast_n) = fast_pt_normal[pt as usize] {
                out_vtx_n[v_global] = fast_n;
                continue;
            }

            let inc = &pt_incident_polys[pt as usize];
            if !pt_touches_hard[pt as usize] && inc.len() <= 2 {
                let mut sum = Vec3::ZERO;
                if mode == NormalsMode::FaceWeighted {
                    seen_patches.clear();
                    for &other_u32 in inc {
                        let other_f = other_u32 as usize;
                        if other_f == p_idx || n_self.dot(face_unit_n[other_f]) >= cos_thresh {
                            let pid = prim_patch_id[other_f];
                            if pid != u32::MAX && !seen_patches.contains(&pid) {
                                seen_patches.push(pid);
                                sum += patch_unit_n[pid as usize] * patch_weight[pid as usize];
                            }
                        }
                    }
                } else {
                    for &other_u32 in inc {
                        let other_f = other_u32 as usize;
                        if other_f == p_idx || n_self.dot(face_unit_n[other_f]) >= cos_thresh {
                            let w = match mode {
                                NormalsMode::AngleWeighted => corner_angle_at_point(
                                    positions,
                                    geo.topology.prim_points(other_f),
                                    pt,
                                ),
                                _ => 1.0,
                            };
                            sum += face_unit_n[other_f] * w;
                        }
                    }
                }
                let unit = sum.normalize_or_zero();
                out_vtx_n[v_global] = if unit == Vec3::ZERO { n_self } else { unit };
                continue;
            }

            collect_smooth_fan_around_vertex(
                geo,
                pt,
                p_idx,
                &face_unit_n,
                cos_thresh,
                hard_edges,
                &edge_to_polys,
                &mut visited_buf,
                &mut stack_buf,
            );

            let mut sum = Vec3::ZERO;
            if mode == NormalsMode::FaceWeighted {
                seen_patches.clear();
                for &other_f in &visited_buf {
                    let pid = prim_patch_id[other_f];
                    if pid != u32::MAX && !seen_patches.contains(&pid) {
                        seen_patches.push(pid);
                        sum += patch_unit_n[pid as usize] * patch_weight[pid as usize];
                    }
                }
            } else {
                for &other_f in &visited_buf {
                    let w = match mode {
                        NormalsMode::AngleWeighted => {
                            corner_angle_at_point(positions, geo.topology.prim_points(other_f), pt)
                        }
                        _ => 1.0,
                    };
                    sum += face_unit_n[other_f] * w;
                }
            }
            let unit = sum.normalize_or_zero();
            out_vtx_n[v_global] = if unit == Vec3::ZERO { n_self } else { unit };
        }
    }

    out_vtx_n
}

#[allow(clippy::too_many_arguments)]
fn collect_smooth_fan_around_vertex(
    geo: &Geometry,
    pt: u32,
    seed_prim: usize,
    face_unit_n: &[Vec3],
    cos_thresh: f32,
    hard_edges: &HashSet<(u32, u32)>,
    edge_to_polys: &HashMap<u64, InlineEdgePolys>,
    visited: &mut Vec<usize>,
    stack: &mut Vec<usize>,
) {
    visited.clear();
    stack.clear();
    visited.push(seed_prim);
    stack.push(seed_prim);
    let n_seed = face_unit_n[seed_prim];

    while let Some(cur_f) = stack.pop() {
        let pts = geo.topology.prim_points(cur_f);
        let m = pts.len();
        for i in 0..m {
            if pts[i] != pt {
                continue;
            }
            let prev = pts[(i + m - 1) % m];
            let next = pts[(i + 1) % m];
            for nb_pt in [prev, next] {
                if nb_pt == pt {
                    continue;
                }
                if !hard_edges.is_empty() && hard_edges.contains(&sorted_edge(pt, nb_pt)) {
                    continue;
                }
                if let Some(adj_faces) = edge_to_polys.get(&packed_edge_key(pt, nb_pt)) {
                    adj_faces.for_each(|adj_f| {
                        if !visited.contains(&adj_f)
                            && face_unit_n[cur_f].dot(face_unit_n[adj_f]) >= cos_thresh
                            && n_seed.dot(face_unit_n[adj_f]) >= cos_thresh
                        {
                            visited.push(adj_f);
                            stack.push(adj_f);
                        }
                    });
                }
            }
        }
    }
}

fn corner_angle_at_point(positions: &[Vec3], poly_pts: &[u32], target_pt: u32) -> f32 {
    let m = poly_pts.len();
    if m < 3 {
        return 0.0;
    }
    let mut total_angle = 0.0f32;
    let p_curr = positions[target_pt as usize];
    for i in 0..m {
        if poly_pts[i] != target_pt {
            continue;
        }
        let prev = poly_pts[(i + m - 1) % m];
        let next = poly_pts[(i + 1) % m];
        let e0 = (positions[prev as usize] - p_curr).normalize_or_zero();
        let e1 = (positions[next as usize] - p_curr).normalize_or_zero();
        if e0 != Vec3::ZERO && e1 != Vec3::ZERO {
            total_angle += libm::acosf(e0.dot(e1).clamp(-1.0, 1.0)).max(1e-4);
        }
    }
    total_angle.max(1e-4)
}
