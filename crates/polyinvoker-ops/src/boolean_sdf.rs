use std::collections::{BTreeMap, HashMap};

use glam::{DVec3, Quat, Vec2, Vec3, Vec4};
use manifold_rust::linalg::Vec3 as MVec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::{Box as MBBox, Error as MError, MeshGL, OpType};
use parry3d::math::Vector as PVec;
use parry3d::query::PointQuery;
use parry3d::shape::{TriMesh, TriMeshFlags};
use polyinvoker_geo::{Aabb, AttributeColumn, AttributeDomain, AttributeType, Geometry, PrimKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::noise_measure::{
    AttribNoiseParams, FloatOrVec3, NoiseType, sample_fbm_3d, sample_noise_scalar,
};

/// Computes coplanar-patch Face-Weighted (`A^2`) auto-smooth `Vertex` domain normals `@N`:
/// coplanar triangles on flat machined panels share their full planar patch area so sliver
/// triangles never bend toward adjacent bevels or curved bores, while edges sharper than
/// `crease_angle_deg` stay crisp.
pub fn compute_autosmooth_vertex_normals(
    positions: &[Vec3],
    tris: &[[u32; 3]],
    crease_angle_deg: f32,
) -> Vec<Vec3> {
    if tris.is_empty() {
        return Vec::new();
    }
    if let Ok(geo) = Geometry::from_points_and_polygons(positions.to_vec(), tris) {
        let empty_hard = std::collections::HashSet::new();
        return crate::normals::compute_polygon_vertex_normals(
            &geo,
            crate::normals::NormalsMode::FaceWeighted,
            crease_angle_deg,
            2.0,
            &empty_hard,
        );
    }
    vec![Vec3::Y; tris.len() * 3]
}

// ============================================================================
// 1. BOOLEAN (Exact Manifold CSG with Face/Material Provenance & boolean_cut Group)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BooleanMode {
    #[default]
    #[serde(alias = "add")]
    Union,
    #[serde(alias = "difference", alias = "sub")]
    Subtract,
    #[serde(alias = "intersection")]
    Intersect,
}

impl BooleanMode {
    fn to_manifold_op(self) -> OpType {
        match self {
            Self::Union => OpType::Add,
            Self::Subtract => OpType::Subtract,
            Self::Intersect => OpType::Intersect,
        }
    }
}

fn default_crease_angle() -> f32 {
    40.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BooleanParams {
    #[serde(default)]
    pub mode: BooleanMode,
    /// Optional `@material` override applied specifically to newly exposed cut cross-section faces (`boolean_cut`).
    #[serde(default)]
    pub cut_material: Option<String>,
    /// Auto-smooth crease angle in degrees for output `Vertex` `@N` (sharp edges stay crisp, curved holes stay smooth).
    #[serde(default = "default_crease_angle")]
    pub crease_angle_deg: f32,
}

impl Default for BooleanParams {
    fn default() -> Self {
        Self {
            mode: BooleanMode::Union,
            cut_material: None,
            crease_angle_deg: 40.0,
        }
    }
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Converts a PolyInvoker [`Geometry`] into a [`Manifold`] stamped with `original_id` and per-polygon `face_id`!
/// Automatically handles multi-component self-overlapping assemblies by unioning connected sub-solids.
fn geometry_to_manifold(
    geo: &Geometry,
    original_id: u32,
    op_label: &'static str,
) -> Result<Manifold, OpError> {
    let positions = geo.positions();
    let mut all_tris: Vec<([u32; 3], u32)> = Vec::new();
    let mut dsu = DisjointSet::new(positions.len());

    for prim_idx in 0..geo.prim_count() {
        if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(prim_idx);
        if pts.len() < 3 {
            continue;
        }
        let p0 = pts[0];
        for k in 1..(pts.len() - 1) {
            let p1 = pts[k];
            let p2 = pts[k + 1];
            if p0 != p1 && p1 != p2 && p2 != p0 {
                dsu.union(p0 as usize, p1 as usize);
                dsu.union(p0 as usize, p2 as usize);
                all_tris.push(([p0, p1, p2], prim_idx as u32));
            }
        }
    }

    if all_tris.is_empty() {
        return Err(OpError::InvalidParam {
            op: op_label,
            param: "inputs",
            reason: "boolean operand contains no polygon faces".to_string(),
        });
    }

    let build_mesh_gl = |pts_subset: &[u32], tris_subset: &[([u32; 3], u32)]| -> MeshGL {
        let mut vert_properties = Vec::with_capacity(pts_subset.len() * 3);
        let mut global_to_local: HashMap<u32, u32> = HashMap::with_capacity(pts_subset.len());
        for (local_idx, &gpt) in pts_subset.iter().enumerate() {
            global_to_local.insert(gpt, local_idx as u32);
            let p = positions[gpt as usize];
            vert_properties.extend_from_slice(&[p.x, p.y, p.z]);
        }
        let mut tri_verts = Vec::with_capacity(tris_subset.len() * 3);
        let mut face_id = Vec::with_capacity(tris_subset.len());
        for &([a, b, c], fid) in tris_subset {
            tri_verts.extend_from_slice(&[
                global_to_local[&a],
                global_to_local[&b],
                global_to_local[&c],
            ]);
            face_id.push(fid);
        }
        MeshGL {
            num_prop: 3,
            vert_properties,
            tri_verts,
            run_original_id: vec![original_id],
            face_id,
            ..Default::default()
        }
    };

    // Group by connected components so multi-part overlapping assemblies (e.g. merged bricks/pillars)
    // and meshes with unreferenced points are each imported cleanly and unioned into a valid solid!
    let mut comp_tris: BTreeMap<usize, Vec<([u32; 3], u32)>> = BTreeMap::new();
    for &(tri, fid) in &all_tris {
        let root = dsu.find(tri[0] as usize);
        comp_tris.entry(root).or_default().push((tri, fid));
    }

    let mut part_manifolds = Vec::with_capacity(comp_tris.len());
    for tris_list in comp_tris.into_values() {
        let mut pts_vec: Vec<u32> = tris_list
            .iter()
            .flat_map(|(t, _)| t.iter().copied())
            .collect();
        pts_vec.sort_unstable();
        pts_vec.dedup();
        let sub_gl = build_mesh_gl(&pts_vec, &tris_list);
        let mut m = Manifold::from_mesh_gl(&sub_gl);
        if m.status() != MError::NoError || m.is_empty() {
            m = Manifold::from_mesh_gl_robust(&sub_gl);
        }
        if m.status() != MError::NoError {
            return Err(OpError::InvalidParam {
                op: op_label,
                param: "inputs",
                reason: format!(
                    "boolean requires closed watertight/orientable input solids, got Manifold error {:?}",
                    m.status()
                ),
            });
        }
        part_manifolds.push(m);
    }

    if part_manifolds.is_empty() {
        Err(OpError::InvalidParam {
            op: op_label,
            param: "inputs",
            reason: "boolean operand contains no valid manifold components".to_string(),
        })
    } else if part_manifolds.len() == 1 {
        part_manifolds
            .into_iter()
            .next()
            .ok_or_else(|| OpError::InvalidParam {
                op: op_label,
                param: "inputs",
                reason: "boolean operand contains no valid manifold components".to_string(),
            })
    } else {
        let unioned = Manifold::batch_boolean(&part_manifolds, OpType::Add);
        if unioned.status() != MError::NoError {
            return Err(OpError::InvalidParam {
                op: op_label,
                param: "inputs",
                reason: format!(
                    "failed to union multi-component boolean operand ({:?})",
                    unioned.status()
                ),
            });
        }
        Ok(unioned)
    }
}

fn empty_with_csg_metadata(
    source_geos: &[&Geometry],
    extra_prim_groups: &[&str],
) -> Result<Geometry, OpError> {
    let mut empty = Geometry::new();
    for g in source_geos {
        for (name, col) in &g.detail_attribs {
            empty
                .detail_attribs
                .entry(name.clone())
                .or_insert_with(|| col.clone());
        }
    }
    let mut group_domains: BTreeMap<String, AttributeDomain> = BTreeMap::new();
    for g in source_geos {
        for (gname, grp) in &g.groups {
            if extra_prim_groups.contains(&gname.as_str()) {
                continue;
            }
            if let Some(&existing) = group_domains.get(gname) {
                if existing != grp.domain {
                    return Err(OpError::GroupDomainConflict {
                        name: gname.clone(),
                        first: existing,
                        second: grp.domain,
                    });
                }
            } else {
                group_domains.insert(gname.clone(), grp.domain);
            }
        }
    }
    for (gname, domain) in group_domains {
        let mask = match domain {
            AttributeDomain::Detail => {
                let any_sel = source_geos.iter().any(|g| {
                    g.groups
                        .get(&gname)
                        .is_some_and(|grp| grp.domain == AttributeDomain::Detail && grp.contains(0))
                });
                vec![any_sel]
            }
            _ => Vec::new(),
        };
        empty.insert_group(gname, domain, mask)?;
    }
    for &gname in extra_prim_groups {
        empty.insert_group(gname.to_string(), AttributeDomain::Primitive, Vec::new())?;
    }
    Ok(empty)
}

pub fn eval_boolean(inputs: &[&Geometry], params: &BooleanParams) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_range_f32(
        "boolean",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    if inputs.len() < 2 {
        return Err(OpError::InputCountMismatch {
            op: "boolean",
            expected: "at least 2",
            actual: inputs.len(),
        });
    }

    let base_orig_id = Manifold::reserve_ids(inputs.len() as u32);
    let mut orig_id_to_input_idx: HashMap<u32, usize> = HashMap::with_capacity(inputs.len());
    let mut manifolds = Vec::with_capacity(inputs.len());

    for (idx, &g) in inputs.iter().enumerate() {
        let oid = base_orig_id + idx as u32;
        orig_id_to_input_idx.insert(oid, idx);
        manifolds.push(geometry_to_manifold(g, oid, "boolean")?);
    }

    let op = params.mode.to_manifold_op();
    let mut result = manifolds[0].clone();
    for rhs in &manifolds[1..] {
        result = result.boolean(rhs, op);
        if result.status() != MError::NoError {
            return Err(OpError::InvalidParam {
                op: "boolean",
                param: "inputs",
                reason: format!(
                    "manifold boolean kernel returned error {:?}",
                    result.status()
                ),
            });
        }
    }

    if result.is_empty() {
        return empty_with_csg_metadata(inputs, &["boolean_cut", "boolean_keep"]);
    }

    // Collapse sub-f32-epsilon sliver/collinear triangles inside Manifold's topology-preserving simplifier
    // while strictly retaining closed 2-manifold pairing and face/material provenance!
    manifold_to_geometry_with_provenance(
        result,
        &orig_id_to_input_idx,
        inputs,
        params.cut_material.as_deref(),
        "boolean_cut",
        Some("boolean_keep"),
        params.crease_angle_deg,
    )
}

fn manifold_to_geometry_with_provenance(
    mut result: Manifold,
    orig_id_to_input_idx: &HashMap<u32, usize>,
    source_geos: &[&Geometry],
    cut_material: Option<&str>,
    cut_group_name: &'static str,
    keep_group_name: Option<&'static str>,
    crease_angle_deg: f32,
) -> Result<Geometry, OpError> {
    let init_gl = result.get_mesh_gl(-1);
    let init_stride = init_gl.num_prop as usize;
    let mut bmin = Vec3::splat(f32::MAX);
    let mut bmax = Vec3::splat(f32::MIN);
    for v in 0..init_gl.num_vert() {
        let off = v * init_stride;
        let p = Vec3::new(
            init_gl.vert_properties[off],
            init_gl.vert_properties[off + 1],
            init_gl.vert_properties[off + 2],
        );
        if p.is_finite() {
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
    }
    let diag = if bmin.x <= bmax.x {
        let d = (bmax - bmin).length();
        if d.is_finite() && d > 1e-4 { d } else { 1.0 }
    } else {
        1.0
    };
    // Scale-aware double-area threshold (`2 * min_triangle_area`):
    // matches `standard` (`>= 1e-9` double-area) from ~32mm sub-parts upward so sub-parts merged
    // into larger assemblies pass `standard` validation cleanly, while scaling quadratically down
    // to `2.5e-12` (safely above `mechanical`'s `2e-12` floor) for mm-scale parts.
    let sliver_double_area: f32 =
        ((diag as f64) * (diag as f64) * 1e-6).clamp(2.5e-12, 2e-9) as f32;
    let sliver_cross_sq: f32 = sliver_double_area * sliver_double_area;
    // Strictly scale-bounded simplify tolerance (`<= 1e-5 * diag`, capped at 0.1mm) so
    // Manifold cleans sub-micron boolean slivers without ever collapsing real mm-scale CAD
    // features (such as M3 hex sockets, threads, or 0.3mm chamfers).
    let max_simplify_tol = ((diag as f64) * 1e-5).clamp(1e-7, 1e-4);
    let base_tol = (result.get_tolerance() * 8.0)
        .max((diag as f64) * 1e-7)
        .min(max_simplify_tol);
    let pass_tols = [
        base_tol,
        ((diag as f64) * 1e-6).clamp(base_tol, max_simplify_tol),
        ((diag as f64) * 5e-6).clamp(base_tol, max_simplify_tol),
        max_simplify_tol,
    ];
    let mut prev_tol = -1.0f64;
    for pass_tol in pass_tols {
        if (pass_tol - prev_tol).abs() <= 1e-12 {
            continue;
        }
        prev_tol = pass_tol;
        let simplified = result.simplify(pass_tol);
        if simplified.status() == MError::NoError && !simplified.is_empty() {
            result = simplified;
        } else {
            break;
        }
        let gl_check = result.get_mesh_gl(-1);
        let st = gl_check.num_prop as usize;
        let has_sliver = (0..gl_check.num_tri()).any(|t| {
            let a = gl_check.tri_verts[3 * t] as usize * st;
            let b = gl_check.tri_verts[3 * t + 1] as usize * st;
            let c = gl_check.tri_verts[3 * t + 2] as usize * st;
            let pa = Vec3::new(
                gl_check.vert_properties[a],
                gl_check.vert_properties[a + 1],
                gl_check.vert_properties[a + 2],
            );
            let pb = Vec3::new(
                gl_check.vert_properties[b],
                gl_check.vert_properties[b + 1],
                gl_check.vert_properties[b + 2],
            );
            let pc = Vec3::new(
                gl_check.vert_properties[c],
                gl_check.vert_properties[c + 1],
                gl_check.vert_properties[c + 2],
            );
            (pb - pa).cross(pc - pa).length_squared() <= sliver_cross_sq
        });
        if !has_sliver {
            break;
        }
    }

    let out_gl = result.get_mesh_gl(-1);
    let num_vert = out_gl.num_vert();
    let num_tri = out_gl.num_tri();
    crate::limits::EvalLimits::check_output_budget(cut_group_name, "inputs", num_vert, num_tri)?;
    let stride = out_gl.num_prop as usize;

    let mut out_positions = Vec::with_capacity(num_vert);
    for v in 0..num_vert {
        let off = v * stride;
        out_positions.push(Vec3::new(
            out_gl.vert_properties[off],
            out_gl.vert_properties[off + 1],
            out_gl.vert_properties[off + 2],
        ));
    }

    let mut out_tris: Vec<[u32; 3]> = Vec::with_capacity(num_tri);
    for t in 0..num_tri {
        out_tris.push([
            out_gl.tri_verts[3 * t],
            out_gl.tri_verts[3 * t + 1],
            out_gl.tri_verts[3 * t + 2],
        ]);
    }

    // Map each output triangle -> (source_input_idx, source_prim_idx) using run_index + run_original_id + face_id!
    let mut tri_provenance: Vec<(usize, usize)> = vec![(0, 0); num_tri];
    if out_gl.run_index.len() >= 2 && !out_gl.run_original_id.is_empty() {
        for r in 0..out_gl.run_original_id.len() {
            if r + 1 >= out_gl.run_index.len() {
                break;
            }
            let tri_start = (out_gl.run_index[r] as usize) / 3;
            let tri_end = ((out_gl.run_index[r + 1] as usize) / 3).min(num_tri);
            let oid = out_gl.run_original_id[r];
            let inp_idx = orig_id_to_input_idx.get(&oid).copied().unwrap_or(1);
            let max_prim = source_geos
                .get(inp_idx)
                .map_or(0, |g| g.prim_count().saturating_sub(1));

            for (t, slot) in tri_provenance
                .iter_mut()
                .enumerate()
                .take(tri_end)
                .skip(tri_start)
            {
                let fid = out_gl.face_id.get(t).copied().unwrap_or(0) as usize;
                *slot = (inp_idx, fid.min(max_prim));
            }
        }
    }

    // Repair any zero-area degenerate sliver triangles emitted during Manifold's f64->f32
    // MeshGL quantization via exact manifold-preserving longest-edge flips or link-safe edge collapses.
    repair_degenerate_triangles_manifold(
        &mut out_positions,
        &mut out_tris,
        &mut tri_provenance,
        sliver_double_area,
        diag,
    );

    let is_cut_mask: Vec<bool> = tri_provenance
        .iter()
        .map(|&(inp_idx, _)| inp_idx > 0)
        .collect();
    let is_keep_mask: Vec<bool> = is_cut_mask.iter().map(|&c| !c).collect();

    let mut out_geo = Geometry::from_points_and_polygons(out_positions, &out_tris)?;
    let empty_hard = std::collections::HashSet::new();
    let vtx_normals = crate::normals::compute_polygon_vertex_normals(
        &out_geo,
        crate::normals::NormalsMode::FaceWeighted,
        crease_angle_deg,
        2.0,
        &empty_hard,
    );
    out_geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vtx_normals),
    )?;

    // Reconstruct union of all Primitive domain attributes across source geometries via exact provenance!
    let mut prim_schema = BTreeMap::new();
    for g in source_geos {
        for (k, col) in &g.prim_attribs {
            prim_schema
                .entry(k.clone())
                .or_insert_with(|| col.data_type());
        }
    }
    if cut_material.is_some() {
        prim_schema
            .entry("material".to_string())
            .or_insert(polyinvoker_geo::AttributeType::String);
    }

    for (attr_name, dt) in prim_schema {
        let mut col = AttributeColumn::filled_default(dt, &attr_name, 0);
        for (t_idx, &(inp_idx, src_prim)) in tri_provenance.iter().enumerate() {
            if attr_name == "material"
                && is_cut_mask[t_idx]
                && let Some(override_mat) = cut_material
                && !override_mat.trim().is_empty()
            {
                let single = AttributeColumn::from_strings(vec![override_mat.trim().to_string()]);
                col.extend_from(&attr_name, &single)?;
                continue;
            }
            if let Some(src_geo) = source_geos.get(inp_idx)
                && let Some(src_col) = src_geo.get_attrib(AttributeDomain::Primitive, &attr_name)
                && src_prim < src_col.len()
            {
                col.extend_from(&attr_name, &src_col.gather(&[src_prim]))?;
            } else {
                col.extend_default(&attr_name, 1);
            }
        }
        out_geo.insert_attrib(AttributeDomain::Primitive, attr_name, col)?;
    }

    // Propagate upstream Detail attributes (first-wins across source_geos, matching `merge`).
    for g in source_geos {
        for (name, col) in &g.detail_attribs {
            out_geo
                .detail_attribs
                .entry(name.clone())
                .or_insert_with(|| col.clone());
        }
    }

    // Propagate upstream Primitive, Vertex & Detail groups across CSG topology via exact `tri_provenance`.
    let mut group_domains: BTreeMap<String, AttributeDomain> = BTreeMap::new();
    for g in source_geos {
        for (gname, grp) in &g.groups {
            if gname == cut_group_name || keep_group_name == Some(gname.as_str()) {
                continue;
            }
            if let Some(&existing) = group_domains.get(gname) {
                if existing != grp.domain {
                    return Err(OpError::GroupDomainConflict {
                        name: gname.clone(),
                        first: existing,
                        second: grp.domain,
                    });
                }
            } else {
                group_domains.insert(gname.clone(), grp.domain);
            }
        }
    }
    for (gname, domain) in &group_domains {
        match domain {
            AttributeDomain::Primitive => {
                let mut mask = vec![false; out_tris.len()];
                for (t_idx, &(inp_idx, src_prim)) in tri_provenance.iter().enumerate() {
                    if let Some(src_geo) = source_geos.get(inp_idx)
                        && let Some(src_grp) = src_geo.groups.get(gname)
                        && src_grp.domain == AttributeDomain::Primitive
                        && src_grp.contains(src_prim)
                    {
                        mask[t_idx] = true;
                    }
                }
                out_geo.insert_group(gname.clone(), AttributeDomain::Primitive, mask)?;
            }
            AttributeDomain::Vertex => {
                let mut vmask = vec![false; out_tris.len() * 3];
                for (t_idx, &(inp_idx, src_prim)) in tri_provenance.iter().enumerate() {
                    if let Some(src_geo) = source_geos.get(inp_idx)
                        && let Some(src_grp) = src_geo.groups.get(gname)
                        && src_grp.domain == AttributeDomain::Vertex
                    {
                        let r = src_geo.topology.prim_vertex_range(src_prim);
                        let src_any = r.clone().any(|vi| src_grp.contains(vi));
                        if src_any {
                            vmask[t_idx * 3] = true;
                            vmask[t_idx * 3 + 1] = true;
                            vmask[t_idx * 3 + 2] = true;
                        }
                    }
                }
                out_geo.insert_group(gname.clone(), AttributeDomain::Vertex, vmask)?;
            }
            AttributeDomain::Detail => {
                let any_sel = source_geos.iter().any(|g| {
                    g.groups
                        .get(gname)
                        .is_some_and(|grp| grp.domain == AttributeDomain::Detail && grp.contains(0))
                });
                out_geo.insert_group(gname.clone(), AttributeDomain::Detail, vec![any_sel])?;
            }
            AttributeDomain::Point => {}
        }
    }

    out_geo.insert_group(cut_group_name, AttributeDomain::Primitive, is_cut_mask)?;
    if let Some(keep_name) = keep_group_name {
        out_geo.insert_group(keep_name, AttributeDomain::Primitive, is_keep_mask)?;
    }

    // Reconstruct union of all Point domain attributes (e.g. @Cd, @ao, @wear) and Point groups
    // across source geometries via per-triangle provenance barycentric interpolation + wave BFS.
    let (transferred_point_attribs, transferred_point_groups) =
        transfer_point_attribs_and_groups_by_provenance(
            out_geo.positions(),
            &out_tris,
            &tri_provenance,
            source_geos,
            &group_domains,
        );
    for (attr_name, col) in transferred_point_attribs {
        out_geo.insert_attrib(AttributeDomain::Point, attr_name, col)?;
    }
    for (gname, mask) in transferred_point_groups {
        out_geo.insert_group(gname, AttributeDomain::Point, mask)?;
    }

    // Weld any sub-epsilon rounding duplicates produced when Manifold exports f64 -> f32 MeshGL
    // so collapsed sliver triangles drop cleanly, while scaling weld distances to mesh size and
    // rolling back if welding would pinch a tight manifold feature into defects.
    let (raw_deg, raw_nm_e, raw_nm_v, raw_bnd) =
        manifold_mesh_defects(&out_geo, sliver_double_area);
    let mut final_geo = out_geo;
    let mut fused_changed = false;
    if raw_deg > 0 || raw_nm_e > 0 || raw_nm_v > 0 || raw_bnd > 0 {
        let mut best_score = (raw_nm_e + raw_nm_v + raw_bnd, raw_deg);
        let raw_geo = final_geo.clone();
        let fuse_hi = (diag * 2e-5).clamp(1e-7, 2e-5);
        let fuse_lo = (diag * 1e-6).clamp(1e-8, 1e-6);
        for dist in [fuse_hi, fuse_lo] {
            let cand = crate::modeling::eval_fuse(
                &raw_geo,
                &crate::modeling::FuseParams { distance: dist },
            )?;
            let (deg, nm_e, nm_v, bnd) = manifold_mesh_defects(&cand, sliver_double_area);
            let cand_score = (nm_e + nm_v + bnd, deg);
            if cand_score < best_score {
                final_geo = cand;
                best_score = cand_score;
                fused_changed = true;
                if best_score == (0, 0) {
                    break;
                }
            }
        }
    }
    if fused_changed {
        let empty_hard = std::collections::HashSet::new();
        let healed_vn = crate::normals::compute_polygon_vertex_normals(
            &final_geo,
            crate::normals::NormalsMode::FaceWeighted,
            crease_angle_deg,
            2.0,
            &empty_hard,
        );
        final_geo.insert_attrib(
            AttributeDomain::Vertex,
            "N",
            AttributeColumn::from_vec3(healed_vn),
        )?;
    }
    final_geo.validate()?;
    Ok(final_geo)
}

#[inline]
fn tri_double_area_robust(pos: &[Vec3], [a, b, c]: [u32; 3]) -> f32 {
    if a == b || b == c || c == a {
        return 0.0;
    }
    let pa = pos[a as usize];
    let pb = pos[b as usize];
    let pc = pos[c as usize];
    let abx = pb.x as f64 - pa.x as f64;
    let aby = pb.y as f64 - pa.y as f64;
    let abz = pb.z as f64 - pa.z as f64;
    let acx = pc.x as f64 - pa.x as f64;
    let acy = pc.y as f64 - pa.y as f64;
    let acz = pc.z as f64 - pa.z as f64;
    let cx = aby * acz - abz * acy;
    let cy = abz * acx - abx * acz;
    let cz = abx * acy - aby * acx;
    let da = (cx * cx + cy * cy + cz * cz).sqrt();
    if !da.is_finite() { 0.0 } else { da as f32 }
}

fn repair_degenerate_triangles_manifold(
    positions: &mut Vec<Vec3>,
    tris: &mut Vec<[u32; 3]>,
    provenance: &mut Vec<(usize, usize)>,
    area_eps: f32,
    mesh_diag: f32,
) {
    let area_eps = area_eps.max(2.5e-12);
    let safe_diag = if mesh_diag.is_finite() && mesh_diag > 0.0 {
        mesh_diag
    } else {
        1.0
    };
    let max_collapse_len_sq = (safe_diag * 1e-3).clamp(1e-6, 5e-3).powi(2);
    if !tris
        .iter()
        .any(|&t| tri_double_area_robust(positions, t) <= area_eps)
    {
        return;
    }

    let mut collapsed_any = false;
    for _pass in 0..256 {
        // Collect ALL degenerate triangles and sort ascending by area so true zero-area needles
        // are always repaired first (and one unfixable small triangle never starves the rest!).
        let mut candidates: Vec<(usize, f32)> = tris
            .iter()
            .enumerate()
            .filter_map(|(ti, &t)| {
                let da = tri_double_area_robust(positions, t);
                (da <= area_eps).then_some((ti, da))
            })
            .collect();
        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

        // Build halfedge map and vertex neighbor sets for the current mesh.
        let mut he_map: BTreeMap<(u32, u32), Option<usize>> = BTreeMap::new();
        let mut undirected_edges: std::collections::BTreeSet<(u32, u32)> =
            std::collections::BTreeSet::new();
        let mut vert_nbrs: Vec<std::collections::BTreeSet<u32>> =
            vec![std::collections::BTreeSet::new(); positions.len()];
        let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];

        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                he_map
                    .entry((u, v))
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(ti));
                let uk = if u < v { (u, v) } else { (v, u) };
                undirected_edges.insert(uk);
                vert_nbrs[u as usize].insert(v);
                vert_nbrs[v as usize].insert(u);
            }
            vert_tris[a as usize].push(ti);
            vert_tris[b as usize].push(ti);
            vert_tris[c as usize].push(ti);
        }

        let mut fixed = false;
        for (t_idx, _) in candidates {
            let [a, b, c] = tris[t_idx];
            let mut edges = [
                (
                    a,
                    b,
                    c,
                    (positions[a as usize] - positions[b as usize]).length_squared(),
                ),
                (
                    b,
                    c,
                    a,
                    (positions[b as usize] - positions[c as usize]).length_squared(),
                ),
                (
                    c,
                    a,
                    b,
                    (positions[c as usize] - positions[a as usize]).length_squared(),
                ),
            ];

            // Strategy 1: Longest-edge diagonal flip (eliminates collinear/obtuse cap slivers with zero displacement).
            edges.sort_by(|x, y| y.3.total_cmp(&x.3));
            for &(u, v, w, _) in &edges {
                if he_map.get(&(u, v)).copied() != Some(Some(t_idx)) {
                    continue;
                }
                if let Some(Some(t_opp)) = he_map.get(&(v, u)).copied()
                    && t_opp != t_idx
                {
                    let opp = tris[t_opp];
                    let d = if opp[0] != u && opp[0] != v {
                        opp[0]
                    } else if opp[1] != u && opp[1] != v {
                        opp[1]
                    } else {
                        opp[2]
                    };
                    if d == w || d == u || d == v {
                        continue;
                    }
                    let diag_key = if w < d { (w, d) } else { (d, w) };
                    if undirected_edges.contains(&diag_key) {
                        continue;
                    }
                    let t1 = [u, d, w];
                    let t2 = [d, v, w];
                    if tri_double_area_robust(positions, t1) > area_eps
                        && tri_double_area_robust(positions, t2) > area_eps
                    {
                        // Guard against flipping across a sharp non-coplanar dihedral crease or folding into a fin.
                        let opp_da = tri_double_area_robust(positions, opp);
                        let opp_n = (positions[opp[1] as usize] - positions[opp[0] as usize])
                            .cross(positions[opp[2] as usize] - positions[opp[0] as usize])
                            .normalize_or_zero();
                        let n1 = (positions[t1[1] as usize] - positions[t1[0] as usize])
                            .cross(positions[t1[2] as usize] - positions[t1[0] as usize])
                            .normalize_or_zero();
                        let n2 = (positions[t2[1] as usize] - positions[t2[0] as usize])
                            .cross(positions[t2[2] as usize] - positions[t2[0] as usize])
                            .normalize_or_zero();
                        if (opp_da > area_eps && (opp_n.dot(n1) < 0.25 || opp_n.dot(n2) < 0.25))
                            || (opp_da <= area_eps && n1.dot(n2) < 0.25)
                        {
                            continue;
                        }
                        tris[t_idx] = t1;
                        tris[t_opp] = t2;
                        if opp_da > area_eps {
                            provenance[t_idx] = provenance[t_opp];
                        }
                        fixed = true;
                        break;
                    }
                }
            }
            if fixed {
                break;
            }

            // Strategy 2: Link-safe shortest-edge collapse (eliminates tiny-edge slivers while preserving 2-manifoldness).
            edges.reverse();
            for &(u, v, w1, edge_len_sq) in &edges {
                if edge_len_sq > max_collapse_len_sq
                    || he_map.get(&(u, v)).copied() != Some(Some(t_idx))
                {
                    continue;
                }
                let Some(Some(t_opp)) = he_map.get(&(v, u)).copied() else {
                    continue;
                };
                if t_opp == t_idx {
                    continue;
                }
                let opp = tris[t_opp];
                let w2 = if opp[0] != u && opp[0] != v {
                    opp[0]
                } else if opp[1] != u && opp[1] != v {
                    opp[1]
                } else {
                    opp[2]
                };
                if w1 == w2 || w2 == u || w2 == v {
                    continue;
                }
                // Exact topological link condition: N(u) ∩ N(v) == {w1, w2}, and both w1/w2 have degree >= 4.
                let common_count = vert_nbrs[u as usize]
                    .intersection(&vert_nbrs[v as usize])
                    .count();
                if common_count != 2
                    || !vert_nbrs[u as usize].contains(&w1)
                    || !vert_nbrs[u as usize].contains(&w2)
                    || !vert_nbrs[v as usize].contains(&w1)
                    || !vert_nbrs[v as usize].contains(&w2)
                    || vert_nbrs[w1 as usize].len() < 4
                    || vert_nbrs[w2 as usize].len() < 4
                {
                    continue;
                }

                // Collect all triangles incident to u or v except the two being collapsed.
                let mut inc_tris: Vec<usize> = Vec::new();
                for &ti in &vert_tris[u as usize] {
                    if ti != t_idx && ti != t_opp {
                        inc_tris.push(ti);
                    }
                }
                for &ti in &vert_tris[v as usize] {
                    if ti != t_idx && ti != t_opp {
                        inc_tris.push(ti);
                    }
                }
                inc_tris.sort_unstable();
                inc_tris.dedup();

                let old_metrics: Vec<(f32, Vec3)> = inc_tris
                    .iter()
                    .map(|&ti| {
                        let t = tris[ti];
                        let da = tri_double_area_robust(positions, t);
                        let n = (positions[t[1] as usize] - positions[t[0] as usize])
                            .cross(positions[t[2] as usize] - positions[t[0] as usize])
                            .normalize_or_zero();
                        (da, n)
                    })
                    .collect();

                let pu = positions[u as usize];
                let pv = positions[v as usize];
                let candidates_p = [pv, pu, (pu + pv) * 0.5];
                let mut best_p: Option<(f32, Vec3)> = None;

                for cand_p in candidates_p {
                    let old_pv = positions[v as usize];
                    positions[v as usize] = cand_p;
                    let mut min_healthy_area = f32::INFINITY;
                    let mut ok = true;
                    for (idx_in_inc, &ti) in inc_tris.iter().enumerate() {
                        let old_t = tris[ti];
                        let (old_da, old_n) = old_metrics[idx_in_inc];
                        let new_t = [
                            if old_t[0] == u { v } else { old_t[0] },
                            if old_t[1] == u { v } else { old_t[1] },
                            if old_t[2] == u { v } else { old_t[2] },
                        ];
                        let new_da = tri_double_area_robust(positions, new_t);
                        if old_da > area_eps {
                            let new_n = (positions[new_t[1] as usize]
                                - positions[new_t[0] as usize])
                                .cross(positions[new_t[2] as usize] - positions[new_t[0] as usize])
                                .normalize_or_zero();
                            if new_da <= area_eps || old_n.dot(new_n) < 0.25 {
                                ok = false;
                                break;
                            }
                            min_healthy_area = min_healthy_area.min(new_da);
                        } else if new_da < old_da * 0.5 {
                            // Neighbor was already a sliver (to be cleaned on the next pass);
                            // only reject if this collapse shrinks it further.
                            ok = false;
                            break;
                        }
                    }
                    positions[v as usize] = old_pv;
                    if ok && best_p.is_none_or(|(ba, _)| min_healthy_area > ba) {
                        best_p = Some((min_healthy_area, cand_p));
                    }
                }

                if let Some((_, cand_p)) = best_p {
                    positions[v as usize] = cand_p;
                    for tri in tris.iter_mut() {
                        for idx in tri.iter_mut() {
                            if *idx == u {
                                *idx = v;
                            }
                        }
                    }
                    let hi = t_idx.max(t_opp);
                    let lo = t_idx.min(t_opp);
                    tris.swap_remove(hi);
                    provenance.swap_remove(hi);
                    tris.swap_remove(lo);
                    provenance.swap_remove(lo);
                    collapsed_any = true;
                    fixed = true;
                    break;
                }
            }
            if fixed {
                break;
            }
        }

        if !fixed {
            break;
        }
    }

    if collapsed_any {
        let mut used = vec![false; positions.len()];
        for &[a, b, c] in tris.iter() {
            used[a as usize] = true;
            used[b as usize] = true;
            used[c as usize] = true;
        }
        let mut remap = vec![0u32; positions.len()];
        let mut new_positions = Vec::with_capacity(positions.len());
        for (old_idx, &is_used) in used.iter().enumerate() {
            if is_used {
                remap[old_idx] = new_positions.len() as u32;
                new_positions.push(positions[old_idx]);
            }
        }
        for tri in tris.iter_mut() {
            tri[0] = remap[tri[0] as usize];
            tri[1] = remap[tri[1] as usize];
            tri[2] = remap[tri[2] as usize];
        }
        *positions = new_positions;
    }
}

fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn manifold_mesh_defects(geo: &Geometry, double_area_eps: f32) -> (usize, usize, usize, usize) {
    let pos = geo.positions();
    let pt_count = geo.point_count();
    let mut deg = 0usize;
    let mut self_loops = 0usize;
    let mut edge_counts: HashMap<(u32, u32), (u32, u32)> =
        HashMap::with_capacity(geo.prim_count() * 2);
    let mut pt_corners: Vec<Vec<(u32, u32)>> = vec![Vec::new(); pt_count];

    for pi in 0..geo.prim_count() {
        if geo.topology.prim_kind(pi) != PrimKind::Polygon {
            continue;
        }
        let pts = geo.topology.prim_points(pi);
        let n = pts.len();
        if n < 3 {
            deg += 1;
            continue;
        }
        let mut has_dup_adj = false;
        let p0 = pos[pts[0] as usize];
        let mut newell_x = 0.0f64;
        let mut newell_y = 0.0f64;
        let mut newell_z = 0.0f64;
        for k in 0..n {
            let u = pts[k];
            let v = pts[(k + 1) % n];
            let prev = pts[(k + n - 1) % n];
            if u == v {
                has_dup_adj = true;
                self_loops += 1;
            } else {
                let (key, fwd) = if u < v {
                    ((u, v), true)
                } else {
                    ((v, u), false)
                };
                let entry = edge_counts.entry(key).or_insert((0, 0));
                if fwd {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
            pt_corners[u as usize].push((prev, v));

            let pu = pos[u as usize];
            let pv = pos[v as usize];
            let ux = pu.x as f64 - p0.x as f64;
            let uy = pu.y as f64 - p0.y as f64;
            let uz = pu.z as f64 - p0.z as f64;
            let vx = pv.x as f64 - p0.x as f64;
            let vy = pv.y as f64 - p0.y as f64;
            let vz = pv.z as f64 - p0.z as f64;
            newell_x += (uy - vy) * (uz + vz);
            newell_y += (uz - vz) * (ux + vx);
            newell_z += (ux - vx) * (uy + vy);
        }
        let newell_len = (newell_x * newell_x + newell_y * newell_y + newell_z * newell_z).sqrt();
        if has_dup_adj || !newell_len.is_finite() || newell_len <= double_area_eps as f64 {
            deg += 1;
        }
    }

    let mut nm_edges = self_loops;
    let mut bnd = 0usize;
    for &(fwd, rev) in edge_counts.values() {
        let total = fwd + rev;
        if total == 1 {
            bnd += 1;
        } else if total != 2 || fwd != 1 || rev != 1 {
            nm_edges += 1;
        }
    }

    let mut nm_verts = 0usize;
    let mut nbr_first: HashMap<u32, usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    for corners in &pt_corners {
        if corners.len() <= 1 {
            continue;
        }
        nbr_first.clear();
        parent.clear();
        parent.extend(0..corners.len());
        for (i, &(a, b)) in corners.iter().enumerate() {
            for nbr in [a, b] {
                if let Some(&prev_i) = nbr_first.get(&nbr) {
                    let ra = dsu_find(&mut parent, prev_i);
                    let rb = dsu_find(&mut parent, i);
                    if ra != rb {
                        parent[rb] = ra;
                    }
                } else {
                    nbr_first.insert(nbr, i);
                }
            }
        }
        let first_root = dsu_find(&mut parent, 0);
        if (1..corners.len()).any(|i| dsu_find(&mut parent, i) != first_root) {
            nm_verts += 1;
        }
    }

    (deg, nm_edges, nm_verts, bnd)
}

#[derive(Clone, Copy)]
struct VertBaryHit {
    inp_idx: usize,
    pts: [usize; 3],
    weights: [f32; 3],
    dist_sq: f32,
}

/// Exact closest-point-on-triangle barycentric projection (Ericson 7-region Voronoi test).
/// Always returns non-negative weights summing to 1.0 and squared distance without NaNs.
fn closest_point_barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> ([f32; 3], f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], (p - a).length_squared());
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], (p - b).length_squared());
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        if denom.abs() > 1e-20 {
            let v = (d1 / denom).clamp(0.0, 1.0);
            let q = a + ab * v;
            return ([1.0 - v, v, 0.0], (p - q).length_squared());
        }
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], (p - c).length_squared());
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        if denom.abs() > 1e-20 {
            let w = (d2 / denom).clamp(0.0, 1.0);
            let q = a + ac * w;
            return ([1.0 - w, 0.0, w], (p - q).length_squared());
        }
    }

    let va = d3 * d6 - d5 * d4;
    let edge_bc_1 = d4 - d3;
    let edge_bc_2 = d5 - d6;
    if va <= 0.0 && edge_bc_1 >= 0.0 && edge_bc_2 >= 0.0 {
        let denom = edge_bc_1 + edge_bc_2;
        if denom.abs() > 1e-20 {
            let w = (edge_bc_1 / denom).clamp(0.0, 1.0);
            let q = b + (c - b) * w;
            return ([0.0, 1.0 - w, w], (p - q).length_squared());
        }
    }

    let denom = va + vb + vc;
    if denom.abs() > 1e-20 {
        let v = (vb / denom).clamp(0.0, 1.0);
        let w = (vc / denom).clamp(0.0, 1.0);
        let u = (1.0 - v - w).clamp(0.0, 1.0);
        let sum = u + v + w;
        let weights = if sum > 1e-20 {
            [u / sum, v / sum, w / sum]
        } else {
            [1.0, 0.0, 0.0]
        };
        let q = a * weights[0] + b * weights[1] + c * weights[2];
        return (weights, (p - q).length_squared());
    }

    // Degenerate triangle fallback: pick nearest corner
    let da = (p - a).length_squared();
    let db = (p - b).length_squared();
    let dc = (p - c).length_squared();
    if da <= db && da <= dc {
        ([1.0, 0.0, 0.0], da)
    } else if db <= dc {
        ([0.0, 1.0, 0.0], db)
    } else {
        ([0.0, 0.0, 1.0], dc)
    }
}

fn closest_barycentric_on_polygon(
    p: Vec3,
    src_positions: &[Vec3],
    poly_pts: &[u32],
) -> ([usize; 3], [f32; 3], f32) {
    let p0 = poly_pts[0] as usize;
    let a = src_positions[p0];
    let mut best_pts = [p0, poly_pts[1] as usize, poly_pts[2] as usize];
    let mut best_w = [1.0, 0.0, 0.0];
    let mut best_d2 = f32::INFINITY;
    for k in 1..(poly_pts.len() - 1) {
        let p1 = poly_pts[k] as usize;
        let p2 = poly_pts[k + 1] as usize;
        let (w, d2) = closest_point_barycentric(p, a, src_positions[p1], src_positions[p2]);
        if d2 < best_d2 {
            best_d2 = d2;
            best_pts = [p0, p1, p2];
            best_w = w;
        }
    }
    (best_pts, best_w, best_d2)
}

fn dominant_corner(pts: [usize; 3], weights: [f32; 3]) -> usize {
    if weights[0] >= weights[1] && weights[0] >= weights[2] {
        pts[0]
    } else if weights[1] >= weights[2] {
        pts[1]
    } else {
        pts[2]
    }
}

fn build_vertex_adjacency(num_vert: usize, out_tris: &[[u32; 3]]) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_vert];
    for &[a, b, c] in out_tris {
        let (a, b, c) = (a as usize, b as usize, c as usize);
        adj[a].push(b);
        adj[a].push(c);
        adj[b].push(a);
        adj[b].push(c);
        adj[c].push(a);
        adj[c].push(b);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    adj
}

fn propagate_wave_bfs<T, F>(
    values: &mut [T],
    resolved: &mut [bool],
    adj: &[Vec<usize>],
    mut combine: F,
) where
    T: Clone,
    F: FnMut(&[usize], &[T]) -> T,
{
    let num_vert = values.len();
    let mut wave: Vec<usize> = (0..num_vert).filter(|&v| resolved[v]).collect();
    if wave.is_empty() || wave.len() == num_vert {
        return;
    }
    let mut queued = vec![false; num_vert];
    let mut resolved_nbrs: Vec<usize> = Vec::new();
    while !wave.is_empty() {
        let mut next_wave: Vec<usize> = Vec::new();
        for &v in &wave {
            for &u in &adj[v] {
                if !resolved[u] && !queued[u] {
                    queued[u] = true;
                    next_wave.push(u);
                }
            }
        }
        if next_wave.is_empty() {
            break;
        }
        next_wave.sort_unstable();
        let mut updates: Vec<(usize, T)> = Vec::with_capacity(next_wave.len());
        for &u in &next_wave {
            resolved_nbrs.clear();
            for &nb in &adj[u] {
                if resolved[nb] {
                    resolved_nbrs.push(nb);
                }
            }
            if !resolved_nbrs.is_empty() {
                updates.push((u, combine(&resolved_nbrs, values)));
            }
        }
        for (u, val) in updates {
            values[u] = val;
            resolved[u] = true;
        }
        wave = next_wave;
    }
}

type TransferredPointData = (Vec<(String, AttributeColumn)>, Vec<(String, Vec<bool>)>);

fn transfer_point_attribs_and_groups_by_provenance(
    out_positions: &[Vec3],
    out_tris: &[[u32; 3]],
    tri_provenance: &[(usize, usize)],
    source_geos: &[&Geometry],
    group_domains: &BTreeMap<String, AttributeDomain>,
) -> TransferredPointData {
    let mut point_schema: BTreeMap<String, AttributeType> = BTreeMap::new();
    for g in source_geos {
        for (k, col) in &g.point_attribs {
            if k == "P" || k == "N" {
                continue;
            }
            let dt = col.data_type();
            point_schema
                .entry(k.clone())
                .and_modify(|existing| {
                    if *existing == AttributeType::Vec3 && dt == AttributeType::Vec4 {
                        *existing = AttributeType::Vec4;
                    }
                })
                .or_insert(dt);
        }
    }
    let point_group_names: Vec<String> = group_domains
        .iter()
        .filter(|&(_, dom)| *dom == AttributeDomain::Point)
        .map(|(name, _)| name.clone())
        .collect();
    if (point_schema.is_empty() && point_group_names.is_empty()) || out_positions.is_empty() {
        let empty_groups = point_group_names
            .into_iter()
            .map(|n| (n, vec![false; out_positions.len()]))
            .collect();
        return (Vec::new(), empty_groups);
    }

    let num_vert = out_positions.len();
    let mut primary_hit: Vec<Option<VertBaryHit>> = vec![None; num_vert];
    let mut extra_hits: HashMap<usize, Vec<VertBaryHit>> = HashMap::new();

    for (t_idx, &[a, b, c]) in out_tris.iter().enumerate() {
        let (inp_idx, src_prim) = tri_provenance[t_idx];
        let Some(&src_geo) = source_geos.get(inp_idx) else {
            continue;
        };
        if src_prim >= src_geo.prim_count() {
            continue;
        }
        let src_pts = src_geo.topology.prim_points(src_prim);
        if src_pts.len() < 3 {
            continue;
        }
        let src_pos = src_geo.positions();
        for v in [a as usize, b as usize, c as usize] {
            let (pts, weights, dist_sq) =
                closest_barycentric_on_polygon(out_positions[v], src_pos, src_pts);
            let hit = VertBaryHit {
                inp_idx,
                pts,
                weights,
                dist_sq,
            };
            match primary_hit[v] {
                None => primary_hit[v] = Some(hit),
                Some(prev) if prev.inp_idx == inp_idx => {
                    if hit.dist_sq < prev.dist_sq {
                        primary_hit[v] = Some(hit);
                    }
                }
                Some(_) => {
                    let list = extra_hits.entry(v).or_default();
                    if let Some(slot) = list.iter_mut().find(|h| h.inp_idx == inp_idx) {
                        if hit.dist_sq < slot.dist_sq {
                            *slot = hit;
                        }
                    } else {
                        list.push(hit);
                    }
                }
            }
        }
    }

    let mut adj_cache: Option<Vec<Vec<usize>>> = None;
    let mut out_cols: Vec<(String, AttributeColumn)> = Vec::with_capacity(point_schema.len());

    for (attr_name, dt) in point_schema {
        let best_hit_for_vert = |v: usize| -> Option<VertBaryHit> {
            let mut best: Option<VertBaryHit> = None;
            let mut consider = |h: VertBaryHit| {
                let Some(col) =
                    source_geos[h.inp_idx].get_attrib(AttributeDomain::Point, &attr_name)
                else {
                    return;
                };
                let col_dt = col.data_type();
                let compat =
                    col_dt == dt || (dt == AttributeType::Vec4 && col_dt == AttributeType::Vec3);
                if !compat {
                    return;
                }
                match best {
                    None => best = Some(h),
                    Some(prev) => {
                        let diff = h.dist_sq - prev.dist_sq;
                        if diff < -1e-8 || (diff.abs() <= 1e-8 && h.inp_idx < prev.inp_idx) {
                            best = Some(h);
                        }
                    }
                }
            };
            if let Some(h) = primary_hit[v] {
                consider(h);
            }
            if let Some(extras) = extra_hits.get(&v) {
                for &h in extras {
                    consider(h);
                }
            }
            best
        };

        let mut resolved = vec![false; num_vert];
        let mut any_resolved = false;
        let mut any_unresolved = false;

        let col = match dt {
            AttributeType::F32 => {
                let mut vals = vec![0.0f32; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_f32)
                    {
                        vals[v] = src[h.pts[0]] * h.weights[0]
                            + src[h.pts[1]] * h.weights[1]
                            + src[h.pts[2]] * h.weights[2];
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| {
                        let sum: f32 = nbrs.iter().map(|&i| cur[i]).sum();
                        sum / (nbrs.len() as f32)
                    });
                }
                AttributeColumn::from_f32(vals)
            }
            AttributeType::I32 => {
                let mut vals = vec![0i32; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_i32)
                    {
                        vals[v] = src[dominant_corner(h.pts, h.weights)];
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| cur[nbrs[0]]);
                }
                AttributeColumn::from_i32(vals)
            }
            AttributeType::Bool => {
                let mut vals = vec![false; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_bool)
                    {
                        vals[v] = src[dominant_corner(h.pts, h.weights)];
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| cur[nbrs[0]]);
                }
                AttributeColumn::from_bool(vals)
            }
            AttributeType::Vec2 => {
                let mut vals = vec![Vec2::ZERO; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_vec2)
                    {
                        vals[v] = src[h.pts[0]] * h.weights[0]
                            + src[h.pts[1]] * h.weights[1]
                            + src[h.pts[2]] * h.weights[2];
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| {
                        let sum: Vec2 = nbrs.iter().map(|&i| cur[i]).sum();
                        sum / (nbrs.len() as f32)
                    });
                }
                AttributeColumn::from_vec2(vals)
            }
            AttributeType::Vec3 => {
                let mut vals = vec![Vec3::ZERO; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_vec3)
                    {
                        vals[v] = src[h.pts[0]] * h.weights[0]
                            + src[h.pts[1]] * h.weights[1]
                            + src[h.pts[2]] * h.weights[2];
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| {
                        let sum: Vec3 = nbrs.iter().map(|&i| cur[i]).sum();
                        sum / (nbrs.len() as f32)
                    });
                }
                AttributeColumn::from_vec3(vals)
            }
            AttributeType::Vec4 => {
                let mut vals = vec![Vec4::ZERO; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(col) =
                            source_geos[h.inp_idx].get_attrib(AttributeDomain::Point, &attr_name)
                    {
                        if let Some(src) = col.as_vec4() {
                            vals[v] = src[h.pts[0]] * h.weights[0]
                                + src[h.pts[1]] * h.weights[1]
                                + src[h.pts[2]] * h.weights[2];
                            resolved[v] = true;
                            any_resolved = true;
                        } else if let Some(src) = col.as_vec3() {
                            let rgb = src[h.pts[0]] * h.weights[0]
                                + src[h.pts[1]] * h.weights[1]
                                + src[h.pts[2]] * h.weights[2];
                            vals[v] = rgb.extend(1.0);
                            resolved[v] = true;
                            any_resolved = true;
                        } else {
                            any_unresolved = true;
                        }
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| {
                        let sum: Vec4 = nbrs.iter().map(|&i| cur[i]).sum();
                        sum / (nbrs.len() as f32)
                    });
                }
                AttributeColumn::from_vec4(vals)
            }
            AttributeType::Quat => {
                let mut vals = vec![Quat::IDENTITY; num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_quat)
                    {
                        let q0 = src[h.pts[0]];
                        let mut q1 = src[h.pts[1]];
                        if q0.dot(q1) < 0.0 {
                            q1 = -q1;
                        }
                        let mut q2 = src[h.pts[2]];
                        if q0.dot(q2) < 0.0 {
                            q2 = -q2;
                        }
                        let blended = Vec4::from(q0) * h.weights[0]
                            + Vec4::from(q1) * h.weights[1]
                            + Vec4::from(q2) * h.weights[2];
                        let len = blended.length();
                        vals[v] = if len > 1e-12 {
                            Quat::from_vec4(blended / len)
                        } else {
                            Quat::IDENTITY
                        };
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| {
                        let base = cur[nbrs[0]];
                        let mut acc = Vec4::ZERO;
                        for &i in nbrs {
                            let mut q = cur[i];
                            if base.dot(q) < 0.0 {
                                q = -q;
                            }
                            acc += Vec4::from(q);
                        }
                        let len = acc.length();
                        if len > 1e-12 {
                            Quat::from_vec4(acc / len)
                        } else {
                            Quat::IDENTITY
                        }
                    });
                }
                AttributeColumn::from_quat(vals)
            }
            AttributeType::String => {
                let mut vals = vec![String::new(); num_vert];
                for v in 0..num_vert {
                    if let Some(h) = best_hit_for_vert(v)
                        && let Some(src) = source_geos[h.inp_idx]
                            .get_attrib(AttributeDomain::Point, &attr_name)
                            .and_then(AttributeColumn::as_strings)
                    {
                        vals[v] = src[dominant_corner(h.pts, h.weights)].clone();
                        resolved[v] = true;
                        any_resolved = true;
                    } else {
                        any_unresolved = true;
                    }
                }
                if any_resolved && any_unresolved {
                    let adj =
                        adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
                    propagate_wave_bfs(&mut vals, &mut resolved, adj, |nbrs, cur| {
                        cur[nbrs[0]].clone()
                    });
                }
                AttributeColumn::from_strings(vals)
            }
        };

        out_cols.push((attr_name, col));
    }

    let mut out_groups: Vec<(String, Vec<bool>)> = Vec::with_capacity(point_group_names.len());
    for gname in point_group_names {
        let mut mask = vec![false; num_vert];
        let mut resolved = vec![false; num_vert];
        let mut any_resolved = false;
        let mut any_unresolved = false;
        for (v, slot) in mask.iter_mut().enumerate() {
            let mut best: Option<VertBaryHit> = None;
            let mut consider = |h: VertBaryHit| {
                let Some(grp) = source_geos[h.inp_idx].groups.get(&gname) else {
                    return;
                };
                if grp.domain != AttributeDomain::Point {
                    return;
                }
                match best {
                    None => best = Some(h),
                    Some(prev) => {
                        let diff = h.dist_sq - prev.dist_sq;
                        if diff < -1e-8 || (diff.abs() <= 1e-8 && h.inp_idx < prev.inp_idx) {
                            best = Some(h);
                        }
                    }
                }
            };
            if let Some(h) = primary_hit[v] {
                consider(h);
            }
            if let Some(extras) = extra_hits.get(&v) {
                for &h in extras {
                    consider(h);
                }
            }
            if let Some(h) = best
                && let Some(grp) = source_geos[h.inp_idx].groups.get(&gname)
            {
                let mut sel_w = 0.0f32;
                for c in 0..3 {
                    if grp.contains(h.pts[c]) {
                        sel_w += h.weights[c];
                    }
                }
                *slot = sel_w >= 0.5 || grp.contains(dominant_corner(h.pts, h.weights));
                resolved[v] = true;
                any_resolved = true;
            } else {
                any_unresolved = true;
            }
        }
        if any_resolved && any_unresolved {
            let adj = adj_cache.get_or_insert_with(|| build_vertex_adjacency(num_vert, out_tris));
            propagate_wave_bfs(&mut mask, &mut resolved, adj, |nbrs, cur| {
                let ones = nbrs.iter().filter(|&&i| cur[i]).count();
                ones * 2 >= nbrs.len()
            });
        }
        out_groups.push((gname, mask));
    }

    (out_cols, out_groups)
}

// ============================================================================
// 1b. CLIP (Watertight Planar / Rough-FBM Half-Space Cut & Split)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ClipKeep {
    /// Keeps the region on the `+normal` side of the plane (`(p - origin).dot(normal) >= 0`).
    #[default]
    Front,
    /// Keeps the region on the `-normal` side of the plane (`(p - origin).dot(normal) <= 0`).
    Back,
    /// Keeps both watertight halves merged with `@piece_id` (`0` = front, `1` = back) and `clip_cut`.
    Both,
}

fn default_zero_3() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_up_3() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

/// Surface cleavage style for rough `clip` and `voronoi_fracture` interior cut planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FractureRoughnessStyle {
    /// Smooth multi-octave organic FBM displacement (default).
    #[default]
    Fbm,
    /// Sharp ridged multifractal fracture facets suited to concrete and rock cleavage.
    Ridge,
    /// Stratified stepped cleavage shelves combined with micro-ridges (layered concrete / slate).
    Stepped,
}

fn default_roughness_detail() -> u32 {
    1
}

fn sample_fracture_roughness(
    p: Vec3,
    freq: f32,
    amp: f32,
    octaves: u32,
    style: FractureRoughnessStyle,
    seed: u32,
) -> f32 {
    match style {
        FractureRoughnessStyle::Fbm => {
            let cfg = AttribNoiseParams {
                noise_type: NoiseType::Fbm,
                frequency: FloatOrVec3::Scalar(freq),
                amplitude: amp,
                octaves,
                seed,
                ..Default::default()
            };
            sample_noise_scalar(p, &cfg, seed)
        }
        FractureRoughnessStyle::Ridge => {
            let cfg = AttribNoiseParams {
                noise_type: NoiseType::Ridge,
                frequency: FloatOrVec3::Scalar(freq),
                amplitude: 1.0,
                octaves,
                seed,
                ..Default::default()
            };
            (sample_noise_scalar(p, &cfg, seed) * 2.0 - 1.0) * amp
        }
        FractureRoughnessStyle::Stepped => {
            let f = sample_fbm_3d(p * freq, octaves, seed);
            let scaled = f * 3.0;
            let fl = scaled.floor();
            let fr = scaled - fl;
            let st = ((fr - 0.14) / 0.72).clamp(0.0, 1.0);
            let terrace = (fl + st * st * (3.0 - 2.0 * st)) / 3.0;
            let ridge_cfg = AttribNoiseParams {
                noise_type: NoiseType::Ridge,
                frequency: FloatOrVec3::Scalar(freq * 1.45),
                amplitude: 1.0,
                octaves,
                seed: seed.wrapping_add(7919),
                ..Default::default()
            };
            let r = sample_noise_scalar(p, &ridge_cfg, seed.wrapping_add(7919)) * 2.0 - 1.0;
            (terrace * 0.72 + r * 0.28) * amp
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClipParams {
    #[serde(default = "default_zero_3")]
    pub origin: [f32; 3],
    #[serde(default = "default_up_3")]
    pub normal: [f32; 3],
    #[serde(default)]
    pub keep: ClipKeep,
    /// Optional 3D noise displacement amplitude (meters) along the cut plane (`0.0` = flat plane).
    #[serde(default)]
    pub roughness_amplitude: f32,
    #[serde(default = "default_noise_freq")]
    pub roughness_frequency: f32,
    /// Fracture surface cleavage noise style (`fbm`, `ridge`, or `stepped`).
    #[serde(default)]
    pub roughness_style: FractureRoughnessStyle,
    /// Cut-surface mesh subdivision detail level (`1..=3`, default `1`).
    #[serde(default = "default_roughness_detail")]
    pub roughness_detail: u32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Optional `@material` override applied to the newly capped `clip_cut` faces.
    #[serde(default)]
    pub cut_material: Option<String>,
    #[serde(default = "default_crease_angle")]
    pub crease_angle_deg: f32,
}

impl Default for ClipParams {
    fn default() -> Self {
        Self {
            origin: default_zero_3(),
            normal: default_up_3(),
            keep: ClipKeep::Front,
            roughness_amplitude: 0.0,
            roughness_frequency: default_noise_freq(),
            roughness_style: FractureRoughnessStyle::Fbm,
            roughness_detail: default_roughness_detail(),
            seed: default_seed(),
            cut_material: None,
            crease_angle_deg: default_crease_angle(),
        }
    }
}

struct HalfspaceSlabCfg {
    origin: Vec3,
    normal: Vec3,
    roughness_amp: f32,
    roughness_freq: f32,
    roughness_style: FractureRoughnessStyle,
    roughness_detail: u32,
    seed: u32,
    cut_oid: u32,
}

fn build_halfspace_slab_manifold(
    bounds: &Aabb,
    cfg: &HalfspaceSlabCfg,
) -> Result<Manifold, OpError> {
    let HalfspaceSlabCfg {
        origin,
        normal,
        roughness_amp,
        roughness_freq,
        roughness_style,
        roughness_detail,
        seed,
        cut_oid,
    } = *cfg;
    let min_v = Vec3::from_array(bounds.min);
    let max_v = Vec3::from_array(bounds.max);
    let center = min_v * 0.5 + max_v * 0.5;
    let diag = (max_v - min_v).length().max(0.25);
    // By Cauchy-Schwarz, every point `p` in `bounds` satisfies `|(p - plane_center)·t_u| <= 0.5 * diag`,
    // so `0.62 * diag + 0.25` strictly encloses 100% of `bounds` without wasting 95% of grid cells in empty air!
    let half_w = diag * 0.62 + 0.25;
    let height = diag * 1.8 + 1.5;
    if !center.is_finite() || !half_w.is_finite() || !height.is_finite() {
        return Err(OpError::InvalidParam {
            op: "clip",
            param: "inputs[0]",
            reason: "input bounding box is too large for halfspace slab construction".to_string(),
        });
    }

    let up_ref = if normal.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let t_u = up_ref.cross(normal).normalize();
    let t_v = normal.cross(t_u).normalize();
    let plane_center = center - normal * (center - origin).dot(normal);

    let res: usize = if roughness_amp.abs() > 1e-5 {
        20 * (roughness_detail as usize)
    } else {
        1
    };
    let octaves = 2 + roughness_detail;
    let mut verts: Vec<Vec3> = Vec::with_capacity((res + 1) * (res + 1) * 2 + 1);
    let mut tris: Vec<[u32; 3]> = Vec::new();

    // Bottom cutting grid lying on plane facing `-normal` (so slab interior extends along `+normal`)
    for j in 0..=res {
        let v_f = -half_w + (2.0 * half_w) * (j as f32 / res as f32);
        for i in 0..=res {
            let u_f = -half_w + (2.0 * half_w) * (i as f32 / res as f32);
            let mut p = plane_center + t_u * u_f + t_v * v_f;
            if roughness_amp.abs() > 1e-5 {
                let n = sample_fracture_roughness(
                    p,
                    roughness_freq,
                    roughness_amp,
                    octaves,
                    roughness_style,
                    seed,
                );
                p += normal * n;
            }
            verts.push(p);
        }
    }

    let stride = res + 1;
    // Bottom triangles wound so cross product points along `-normal` (`(p10 - p00) x (p01 - p00)`? Note `t_u x t_v == +normal`,
    // so `(0,0) -> (0,1) -> (1,0)` gives `t_v x t_u == -normal`!)
    for j in 0..res {
        for i in 0..res {
            let v00 = (j * stride + i) as u32;
            let v10 = v00 + 1;
            let v01 = ((j + 1) * stride + i) as u32;
            let v11 = v01 + 1;
            tris.push([v00, v01, v11]);
            tris.push([v00, v11, v10]);
        }
    }

    // Perimeter ring indices on bottom sheet in CCW order when viewed along `+normal` (bottom -> +u -> +v -> -u -> -v)
    let mut bot_ring = Vec::with_capacity(4 * res);
    for i in 0..res {
        bot_ring.push(i as u32);
    }
    for j in 0..res {
        bot_ring.push((j * stride + res) as u32);
    }
    for i in (1..=res).rev() {
        bot_ring.push((res * stride + i) as u32);
    }
    for j in (1..=res).rev() {
        bot_ring.push((j * stride) as u32);
    }

    let top_base = verts.len() as u32;
    for j in 0..=res {
        let v_f = -half_w + (2.0 * half_w) * (j as f32 / res as f32);
        for i in 0..=res {
            let u_f = -half_w + (2.0 * half_w) * (i as f32 / res as f32);
            if i == 0 || i == res || j == 0 || j == res {
                let p = plane_center + t_u * u_f + t_v * v_f + normal * height;
                verts.push(p);
            }
        }
    }
    // Map boundary coordinates directly cleanly for top ring matching `bot_ring`:
    verts.truncate(top_base as usize);
    let mut top_ring = Vec::with_capacity(bot_ring.len());
    for &b_idx in &bot_ring {
        let bp = verts[b_idx as usize];
        let proj_plane = bp - normal * (bp - plane_center).dot(normal);
        let top_idx = verts.len() as u32;
        verts.push(proj_plane + normal * height);
        top_ring.push(top_idx);
    }
    let top_center_idx = verts.len() as u32;
    verts.push(plane_center + normal * height);

    let rn = bot_ring.len();
    for k in 0..rn {
        let k_next = (k + 1) % rn;
        let b0 = bot_ring[k];
        let b1 = bot_ring[k_next];
        let t0 = top_ring[k];
        let t1 = top_ring[k_next];
        // Outward side wall faces outward when walking CCW on bottom ring: [b0, b1, t1], [b0, t1, t0]
        tris.push([b0, b1, t1]);
        tris.push([b0, t1, t0]);
        // Top cap facing +normal: [top_center, t0, t1]
        tris.push([top_center_idx, t0, t1]);
    }

    let mut vert_props = Vec::with_capacity(verts.len() * 3);
    for p in verts {
        vert_props.extend_from_slice(&[p.x, p.y, p.z]);
    }
    let num_slab_tris = tris.len();
    let mut tri_verts = Vec::with_capacity(num_slab_tris * 3);
    for [a, b, c] in tris {
        tri_verts.extend_from_slice(&[a, b, c]);
    }
    let gl = MeshGL {
        num_prop: 3,
        vert_properties: vert_props,
        tri_verts,
        run_original_id: vec![cut_oid],
        face_id: vec![0; num_slab_tris],
        ..Default::default()
    };
    let mut m = Manifold::from_mesh_gl(&gl);
    if m.status() != MError::NoError || m.is_empty() {
        m = Manifold::from_mesh_gl_robust(&gl);
    }
    if m.status() != MError::NoError {
        return Err(OpError::InvalidParam {
            op: "clip",
            param: "normal",
            reason: format!("failed to construct clip plane cutter ({:?})", m.status()),
        });
    }
    Ok(m)
}

pub fn eval_clip(input: &Geometry, params: &ClipParams) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_range_f32(
        "clip",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    let raw_norm = crate::limits::EvalLimits::require_finite_vec3("clip", "normal", params.normal)?;
    let origin = crate::limits::EvalLimits::require_finite_vec3("clip", "origin", params.origin)?;
    crate::limits::EvalLimits::require_finite_f32(
        "clip",
        "roughness_amplitude",
        params.roughness_amplitude,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "clip",
        "roughness_frequency",
        params.roughness_frequency,
    )?;
    crate::limits::EvalLimits::require_range_u32(
        "clip",
        "roughness_detail",
        params.roughness_detail,
        1,
        3,
    )?;
    let norm = raw_norm.normalize_or_zero();
    if norm == Vec3::ZERO {
        return Err(OpError::InvalidParam {
            op: "clip",
            param: "normal",
            reason: "clip plane normal must be non-zero".to_string(),
        });
    }
    let Some(bounds) = input.compute_bounds() else {
        return Ok(input.clone());
    };

    // Fast exact plane-band partitioning for multi-component assemblies when keeping a single half-space:
    // closed components strictly outside the clip plane band (`|d| > band`) never intersect the cutter
    // slab, so discarded components drop in O(1) and untouched kept components bypass Manifold CSG!
    if params.keep != ClipKeep::Both
        && input.prim_count() > 0
        && (0..input.prim_count()).all(|p| input.topology.prim_kind(p) == PrimKind::Polygon)
        && let Some(partitioned) = try_partitioned_halfspace_clip(input, params, origin, norm)?
    {
        return Ok(partitioned);
    }

    eval_clip_manifold_core(input, &bounds, params, origin, norm)
}

fn ensure_vertex_normals_for_clip_merge(
    geo: &mut Geometry,
    crease_angle_deg: f32,
) -> Result<(), OpError> {
    if geo.get_attrib(AttributeDomain::Vertex, "N").is_some() || geo.prim_count() == 0 {
        return Ok(());
    }
    let vtx_n = crate::normals::compute_polygon_vertex_normals(
        geo,
        crate::normals::NormalsMode::FaceWeighted,
        crease_angle_deg,
        1.0,
        &std::collections::HashSet::new(),
    );
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vtx_n),
    )?;
    Ok(())
}

fn subset_polygon_primitives(
    input: &Geometry,
    keep_prim_mask: &[bool],
) -> Result<Geometry, OpError> {
    let mut pt_remap: Vec<u32> = vec![u32::MAX; input.point_count()];
    let mut pt_gather: Vec<usize> = Vec::new();
    let mut new_v2p: Vec<u32> = Vec::new();
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut vtx_gather: Vec<usize> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();

    for (p_idx, &keep) in keep_prim_mask.iter().enumerate() {
        if !keep {
            continue;
        }
        let range = input.topology.prim_vertex_range(p_idx);
        for v in range {
            let old_pt = input.topology.vertex_to_point[v] as usize;
            let mapped = if pt_remap[old_pt] != u32::MAX {
                pt_remap[old_pt]
            } else {
                let id = pt_gather.len() as u32;
                pt_remap[old_pt] = id;
                pt_gather.push(old_pt);
                id
            };
            new_v2p.push(mapped);
            vtx_gather.push(v);
        }
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(input.topology.prim_kind(p_idx));
        prim_gather.push(p_idx);
    }

    let point_attribs = input
        .point_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&pt_gather)))
        .collect();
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
    for (gname, grp) in &input.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => polyinvoker_geo::ElementGroup::new(
                AttributeDomain::Point,
                pt_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Vertex => polyinvoker_geo::ElementGroup::new(
                AttributeDomain::Vertex,
                vtx_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Primitive => polyinvoker_geo::ElementGroup::new(
                AttributeDomain::Primitive,
                prim_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Detail => grp.clone(),
        };
        groups.insert(gname.clone(), mapped);
    }

    let out = Geometry {
        point_count: pt_gather.len(),
        topology: polyinvoker_geo::Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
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

fn try_partitioned_halfspace_clip(
    input: &Geometry,
    params: &ClipParams,
    origin: Vec3,
    norm: Vec3,
) -> Result<Option<Geometry>, OpError> {
    let positions = input.positions();
    let pt_len = positions.len();
    let prim_len = input.prim_count();
    if pt_len == 0 || prim_len == 0 {
        return Ok(None);
    }

    let mut dsu = DisjointSet::new(pt_len);
    for p_idx in 0..prim_len {
        let pts = input.topology.prim_points(p_idx);
        if pts.len() < 3 {
            return Ok(None);
        }
        let p0 = pts[0] as usize;
        for &pk in &pts[1..] {
            dsu.union(p0, pk as usize);
        }
    }

    let mut root_to_cid: HashMap<usize, usize> = HashMap::new();
    let mut prim_cid: Vec<usize> = Vec::with_capacity(prim_len);
    let mut comp_min_d: Vec<f32> = Vec::new();
    let mut comp_max_d: Vec<f32> = Vec::new();
    let mut comp_aabb_min: Vec<Vec3> = Vec::new();
    let mut comp_aabb_max: Vec<Vec3> = Vec::new();

    for p_idx in 0..prim_len {
        let pts = input.topology.prim_points(p_idx);
        let root = dsu.find(pts[0] as usize);
        let cid = if let Some(&id) = root_to_cid.get(&root) {
            id
        } else {
            let id = comp_min_d.len();
            root_to_cid.insert(root, id);
            comp_min_d.push(f32::INFINITY);
            comp_max_d.push(f32::NEG_INFINITY);
            comp_aabb_min.push(Vec3::splat(f32::INFINITY));
            comp_aabb_max.push(Vec3::splat(f32::NEG_INFINITY));
            id
        };
        prim_cid.push(cid);
        for &pt in pts {
            let p = positions[pt as usize];
            let d = (p - origin).dot(norm);
            comp_min_d[cid] = comp_min_d[cid].min(d);
            comp_max_d[cid] = comp_max_d[cid].max(d);
            comp_aabb_min[cid] = comp_aabb_min[cid].min(p);
            comp_aabb_max[cid] = comp_aabb_max[cid].max(p);
        }
    }

    let comp_count = comp_min_d.len();
    let band = params.roughness_amplitude.abs() * 2.5 + 2.5e-3;
    // 0 = discard, 1 = kept untouched, 2 = straddling plane
    let mut comp_state = vec![2u8; comp_count];
    let mut n_discard = 0usize;
    let mut n_untouched = 0usize;
    let mut n_straddle = 0usize;

    for cid in 0..comp_count {
        let min_d = comp_min_d[cid];
        let max_d = comp_max_d[cid];
        match params.keep {
            ClipKeep::Front => {
                if max_d < -band {
                    comp_state[cid] = 0;
                    n_discard += 1;
                } else if min_d > band {
                    comp_state[cid] = 1;
                    n_untouched += 1;
                } else {
                    n_straddle += 1;
                }
            }
            ClipKeep::Back => {
                if min_d > band {
                    comp_state[cid] = 0;
                    n_discard += 1;
                } else if max_d < -band {
                    comp_state[cid] = 1;
                    n_untouched += 1;
                } else {
                    n_straddle += 1;
                }
            }
            ClipKeep::Both => unreachable!(),
        }
    }

    if n_discard == 0 && n_untouched == 0 {
        return Ok(None);
    }

    // Ensure untouched components do not overlap any straddling component's AABB near the cut
    // (if an untouched component overlaps a straddling component AND we're running CSG, pull overlapping
    // neighbors into `straddle` only if their AABBs intersect within `band` of the plane — wait: since
    // `min_d > band` on untouched components, their AABBs CANNOT overlap ANY point within `[-band, +band]`!).
    if n_straddle == 0 && n_untouched == 0 {
        return Ok(Some(empty_with_csg_metadata(&[input], &["clip_cut"])?));
    }

    if n_straddle == 0 && n_discard == 0 {
        // Every single component is strictly on the kept side — verify input is manifold-valid only if small,
        // or check zero boundary/non-manifold defects so non-watertight inputs still error consistently!
        let (_, nm_e, _, bnd) = manifold_mesh_defects(input, 2.5e-12);
        if nm_e > 0 || bnd > 0 {
            return Ok(None);
        }
        let mut kept = input.clone();
        ensure_vertex_normals_for_clip_merge(&mut kept, params.crease_angle_deg)?;
        kept.insert_group(
            "clip_cut",
            AttributeDomain::Primitive,
            vec![false; kept.prim_count()],
        )?;
        return Ok(Some(kept));
    }

    // Verify untouched components have 0 boundary/non-manifold edges before bypassing Manifold validation
    let untouched_mask: Vec<bool> = (0..prim_len)
        .map(|p| comp_state[prim_cid[p]] == 1)
        .collect();
    let straddle_mask: Vec<bool> = (0..prim_len)
        .map(|p| comp_state[prim_cid[p]] == 2)
        .collect();

    let mut pieces: Vec<Geometry> = Vec::with_capacity(2);
    if n_untouched > 0 {
        let mut untouched_geo = subset_polygon_primitives(input, &untouched_mask)?;
        let (_, nm_e, _, bnd) = manifold_mesh_defects(&untouched_geo, 2.5e-12);
        if nm_e > 0 || bnd > 0 {
            // Fall back to full Manifold path so `from_mesh_gl_robust` or error reporting runs identically
            return Ok(None);
        }
        ensure_vertex_normals_for_clip_merge(&mut untouched_geo, params.crease_angle_deg)?;
        untouched_geo.insert_group(
            "clip_cut",
            AttributeDomain::Primitive,
            vec![false; untouched_geo.prim_count()],
        )?;
        pieces.push(untouched_geo);
    }

    if n_straddle > 0 {
        let straddle_geo = subset_polygon_primitives(input, &straddle_mask)?;
        if let Some(sb) = straddle_geo.compute_bounds() {
            let clipped_straddle =
                eval_clip_manifold_core(&straddle_geo, &sb, params, origin, norm)?;
            if clipped_straddle.prim_count() > 0 {
                pieces.push(clipped_straddle);
            }
        }
    }

    if pieces.is_empty() {
        Ok(Some(empty_with_csg_metadata(&[input], &["clip_cut"])?))
    } else if pieces.len() == 1 {
        Ok(Some(pieces.into_iter().next().unwrap()))
    } else {
        let refs: Vec<&Geometry> = pieces.iter().collect();
        Ok(Some(crate::modeling::eval_merge(&refs)?))
    }
}

fn eval_clip_manifold_core(
    input: &Geometry,
    bounds: &Aabb,
    params: &ClipParams,
    origin: Vec3,
    norm: Vec3,
) -> Result<Geometry, OpError> {
    let base_oid = Manifold::reserve_ids(2);
    let input_oid = base_oid;
    let cut_oid = base_oid + 1;
    let mut id_map = HashMap::new();
    id_map.insert(input_oid, 0);
    id_map.insert(cut_oid, 1);

    let solid = geometry_to_manifold(input, input_oid, "clip")?;

    let extract_half = |m: Manifold| -> Result<Geometry, OpError> {
        if m.is_empty() {
            return empty_with_csg_metadata(&[input], &["clip_cut"]);
        }
        manifold_to_geometry_with_provenance(
            m,
            &id_map,
            &[input],
            params.cut_material.as_deref(),
            "clip_cut",
            None,
            params.crease_angle_deg,
        )
    };

    let run_clip_at = |plane_origin: Vec3| -> Result<(Geometry, (usize, usize)), OpError> {
        let slab = build_halfspace_slab_manifold(
            bounds,
            &HalfspaceSlabCfg {
                origin: plane_origin,
                normal: norm,
                roughness_amp: params.roughness_amplitude,
                roughness_freq: params.roughness_frequency,
                roughness_style: params.roughness_style,
                roughness_detail: params.roughness_detail,
                seed: params.seed,
                cut_oid,
            },
        )?;
        let out = match params.keep {
            ClipKeep::Front => extract_half(solid.boolean(&slab, OpType::Intersect))?,
            ClipKeep::Back => extract_half(solid.boolean(&slab, OpType::Subtract))?,
            ClipKeep::Both => {
                let mut front = extract_half(solid.boolean(&slab, OpType::Intersect))?;
                let mut back = extract_half(solid.boolean(&slab, OpType::Subtract))?;
                let mut pieces = Vec::new();
                for (pid, g) in [(0i32, &mut front), (1i32, &mut back)] {
                    if g.prim_count() > 0 {
                        insert_piece_metadata(g, pid)?;
                        pieces.push(&*g);
                    }
                }
                if pieces.is_empty() {
                    empty_with_csg_metadata(&[input], &["clip_cut"])?
                } else if pieces.len() == 1 {
                    pieces[0].clone()
                } else {
                    crate::modeling::eval_merge(&[&front, &back])?
                }
            }
        };
        let clip_diag = out
            .compute_bounds()
            .map(|b| (b.max_vec() - b.min_vec()).length())
            .filter(|d| d.is_finite() && *d > 1e-4)
            .unwrap_or(1.0);
        let clip_eps = ((clip_diag as f64) * (clip_diag as f64) * 1e-8).clamp(2.5e-12, 2e-9) as f32;
        let (deg, nm_e, nm_v, bnd) = manifold_mesh_defects(&out, clip_eps);
        Ok((out, (nm_e + nm_v + bnd, deg)))
    };

    let (mut best_geo, mut best_score) = run_clip_at(origin)?;
    if best_score != (0, 0) {
        // When a thin solid grazes the clip plane tangentially, Manifold's f64->f32 cut cap can
        // emit zero-area slivers or pinch vertices; retry with tiny deterministic normal offsets
        // (preferring the inward direction of the kept halfspace so e.g. Y=0 ground clips never
        // dip below the plane).
        let sign = match params.keep {
            ClipKeep::Back => -1.0_f32,
            ClipKeep::Front | ClipKeep::Both => 1.0_f32,
        };
        for &eps in &[
            1e-4_f32 * sign,
            -1e-4 * sign,
            2.5e-4 * sign,
            -2.5e-4 * sign,
            5e-4 * sign,
            -5e-4 * sign,
            1e-3 * sign,
            -1e-3 * sign,
        ] {
            let (cand_geo, cand_score) = run_clip_at(origin + norm * eps)?;
            if cand_score < best_score {
                best_geo = cand_geo;
                best_score = cand_score;
                if best_score == (0, 0) {
                    break;
                }
            }
        }
    }
    Ok(best_geo)
}

fn insert_piece_metadata(geo: &mut Geometry, pid: i32) -> Result<(), OpError> {
    let (centroid, extent) = geo.compute_bounds().map_or((Vec3::ZERO, 0.0), |b| {
        (b.centroid_vec(), Vec3::from_array(b.size()).length())
    });
    let n_prims = geo.prim_count();
    let n_pts = geo.point_count();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "piece_id",
        AttributeColumn::from_i32(vec![pid; n_prims]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "piece_id",
        AttributeColumn::from_i32(vec![pid; n_pts]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "piece_centroid",
        AttributeColumn::from_vec3(vec![centroid; n_prims]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "piece_centroid",
        AttributeColumn::from_vec3(vec![centroid; n_pts]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "piece_extent",
        AttributeColumn::from_f32(vec![extent; n_prims]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "piece_extent",
        AttributeColumn::from_f32(vec![extent; n_pts]),
    )?;
    Ok(())
}

// ============================================================================
// 1c. VORONOI_FRACTURE (Watertight Convex Voronoi Cell Slicing via Manifold)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoronoiFractureParams {
    /// Gap in meters shrunk inward along each Voronoi cell wall (`0.0` = tight interlocking fit).
    #[serde(default)]
    pub cell_gap: f32,
    /// Optional 3D world-space roughness amplitude on interior fracture planes (`0.0` = planar).
    #[serde(default)]
    pub roughness_amplitude: f32,
    #[serde(default = "default_noise_freq")]
    pub roughness_frequency: f32,
    /// Fracture surface cleavage noise style (`fbm`, `ridge`, or `stepped`).
    #[serde(default)]
    pub roughness_style: FractureRoughnessStyle,
    /// Interior fracture plane subdivision detail level (`1..=3`, default `1`).
    #[serde(default = "default_roughness_detail")]
    pub roughness_detail: u32,
    #[serde(default = "default_seed")]
    pub seed: u32,
    /// Optional `@material` override applied specifically to `fracture_interior` cut faces.
    #[serde(default)]
    pub cut_material: Option<String>,
    #[serde(default = "default_crease_angle")]
    pub crease_angle_deg: f32,
}

impl Default for VoronoiFractureParams {
    fn default() -> Self {
        Self {
            cell_gap: 0.0,
            roughness_amplitude: 0.0,
            roughness_frequency: default_noise_freq(),
            roughness_style: FractureRoughnessStyle::Fbm,
            roughness_detail: default_roughness_detail(),
            seed: default_seed(),
            cut_material: None,
            crease_angle_deg: default_crease_angle(),
        }
    }
}

fn clip_convex_polyhedron_halfspace(
    faces: Vec<Vec<DVec3>>,
    plane_origin: DVec3,
    plane_normal: DVec3,
) -> Vec<Vec<DVec3>> {
    if faces.is_empty() {
        return faces;
    }
    const EPS: f64 = 1e-7;
    let mut all_in = true;
    let mut all_out = true;
    for face in &faces {
        for &p in face {
            let d = (p - plane_origin).dot(plane_normal);
            if d < -EPS {
                all_in = false;
            }
            if d > EPS {
                all_out = false;
            }
        }
    }
    if all_in {
        return faces;
    }
    if all_out {
        return Vec::new();
    }

    let mut out_faces = Vec::with_capacity(faces.len() + 1);
    let mut cut_ring_pts: Vec<DVec3> = Vec::new();

    for face in faces {
        let n = face.len();
        if n < 3 {
            continue;
        }
        let mut clipped: Vec<DVec3> = Vec::with_capacity(n + 2);
        for i in 0..n {
            let a = face[i];
            let b = face[(i + 1) % n];
            let da = (a - plane_origin).dot(plane_normal);
            let db = (b - plane_origin).dot(plane_normal);
            let a_in = da >= -EPS;
            let b_in = db >= -EPS;
            if a_in && b_in {
                clipped.push(b);
            } else if a_in && !b_in {
                let t = (da / (da - db)).clamp(0.0, 1.0);
                let inter = a + (b - a) * t;
                clipped.push(inter);
                cut_ring_pts.push(inter);
            } else if !a_in && b_in {
                let t = (da / (da - db)).clamp(0.0, 1.0);
                let inter = a + (b - a) * t;
                clipped.push(inter);
                clipped.push(b);
                cut_ring_pts.push(inter);
            }
        }
        // Deduplicate near-identical consecutive clipped vertices
        let mut dedup: Vec<DVec3> = Vec::with_capacity(clipped.len());
        for p in clipped {
            if dedup
                .last()
                .is_none_or(|prev| prev.distance_squared(p) > 1e-12)
            {
                dedup.push(p);
            }
        }
        if dedup.len() > 1
            && let (Some(&first), Some(&last)) = (dedup.first(), dedup.last())
            && first.distance_squared(last) <= 1e-12
        {
            dedup.pop();
        }
        if dedup.len() >= 3 {
            out_faces.push(dedup);
        }
    }

    // Deduplicate cut vertices & order CCW around `-plane_normal` to seal the clipped cap face cleanly
    let mut cap_pts: Vec<DVec3> = Vec::new();
    for p in cut_ring_pts {
        if !cap_pts.iter().any(|q| q.distance_squared(p) <= 1e-10) {
            cap_pts.push(p);
        }
    }
    if cap_pts.len() >= 3 && !out_faces.is_empty() {
        let cap_normal = -plane_normal;
        let center: DVec3 = cap_pts.iter().copied().sum::<DVec3>() / (cap_pts.len() as f64);
        let ref_u = (cap_pts[0] - center).normalize_or_zero();
        let ref_v = cap_normal.cross(ref_u).normalize_or_zero();
        cap_pts.sort_by(|a, b| {
            let va = *a - center;
            let vb = *b - center;
            let ang_a = libm::atan2(va.dot(ref_v), va.dot(ref_u));
            let ang_b = libm::atan2(vb.dot(ref_v), vb.dot(ref_u));
            ang_a.total_cmp(&ang_b)
        });
        out_faces.push(cap_pts);
    }

    out_faces
}

fn build_bbox_convex_faces(min_v: DVec3, max_v: DVec3) -> Vec<Vec<DVec3>> {
    let p000 = DVec3::new(min_v.x, min_v.y, min_v.z);
    let p100 = DVec3::new(max_v.x, min_v.y, min_v.z);
    let p110 = DVec3::new(max_v.x, max_v.y, min_v.z);
    let p010 = DVec3::new(min_v.x, max_v.y, min_v.z);
    let p001 = DVec3::new(min_v.x, min_v.y, max_v.z);
    let p101 = DVec3::new(max_v.x, min_v.y, max_v.z);
    let p111 = DVec3::new(max_v.x, max_v.y, max_v.z);
    let p011 = DVec3::new(min_v.x, max_v.y, max_v.z);
    vec![
        vec![p001, p101, p111, p011], // +Z
        vec![p100, p000, p010, p110], // -Z
        vec![p101, p100, p110, p111], // +X
        vec![p000, p001, p011, p010], // -X
        vec![p011, p111, p110, p010], // +Y
        vec![p000, p100, p101, p001], // -Y
    ]
}

struct VoronoiCellManifoldCfg {
    roughness_amp: f32,
    roughness_freq: f32,
    roughness_style: FractureRoughnessStyle,
    roughness_detail: u32,
    seed: u32,
    min_seed_spacing: f32,
    bbox_min: DVec3,
    bbox_max: DVec3,
    cut_oid: u32,
}

fn polyhedron_faces_to_manifold(
    faces: &[Vec<DVec3>],
    cfg: &VoronoiCellManifoldCfg,
) -> Option<Manifold> {
    let VoronoiCellManifoldCfg {
        roughness_amp,
        roughness_freq,
        roughness_style,
        roughness_detail,
        seed,
        min_seed_spacing,
        bbox_min,
        bbox_max,
        cut_oid,
    } = *cfg;
    let mut pos: Vec<Vec3> = Vec::new();
    let mut pt_map: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();

    let mut get_or_insert = |p: DVec3| -> u32 {
        let key = (
            (p.x * 1e5).round() as i64,
            (p.y * 1e5).round() as i64,
            (p.z * 1e5).round() as i64,
        );
        if let Some(&idx) = pt_map.get(&key) {
            return idx;
        }
        let idx = pos.len() as u32;
        pos.push(p.as_vec3());
        pt_map.insert(key, idx);
        idx
    };

    for f in faces {
        if f.len() < 3 {
            continue;
        }
        let i0 = get_or_insert(f[0]);
        for k in 1..(f.len() - 1) {
            let i1 = get_or_insert(f[k]);
            let i2 = get_or_insert(f[k + 1]);
            if i0 != i1 && i1 != i2 && i2 != i0 {
                tris.push([i0, i1, i2]);
            }
        }
    }
    if tris.is_empty() {
        return None;
    }

    // Optional midpoint subdivision + continuous world-space 3D cleavage displacement so fractured chunks interlock cleanly!
    if roughness_amp.abs() > 1e-5 {
        let diag = (bbox_max - bbox_min).length() as f32;
        let (div, min_edge, max_passes, octaves) = match roughness_detail {
            1 => (14.0, 0.06, 3usize, 2u32),
            2 => (24.0, 0.035, 4usize, 3u32),
            _ => (36.0, 0.022, 5usize, 4u32),
        };
        let max_edge = (diag / div).max(min_edge);
        const MAX_CELL_TRIS: usize = 65_536;
        for _pass in 0..max_passes {
            if tris.len() >= MAX_CELL_TRIS {
                break;
            }
            let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
            for &[a, b, c] in &tris {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    if !edge_mid.contains_key(&key)
                        && pos[u as usize].distance(pos[v as usize]) > max_edge
                    {
                        let idx = pos.len() as u32;
                        pos.push((pos[u as usize] + pos[v as usize]) * 0.5);
                        edge_mid.insert(key, idx);
                    }
                }
            }
            if edge_mid.is_empty() {
                break;
            }
            let mut next_tris = Vec::with_capacity(tris.len() * 2);
            for &[a, b, c] in &tris {
                let se = |x: u32, y: u32| if x < y { (x, y) } else { (y, x) };
                let mab = edge_mid.get(&se(a, b)).copied();
                let mbc = edge_mid.get(&se(b, c)).copied();
                let mca = edge_mid.get(&se(c, a)).copied();
                match (mab, mbc, mca) {
                    (None, None, None) => next_tris.push([a, b, c]),
                    (Some(m), None, None) => {
                        next_tris.push([a, m, c]);
                        next_tris.push([m, b, c]);
                    }
                    (None, Some(m), None) => {
                        next_tris.push([a, b, m]);
                        next_tris.push([a, m, c]);
                    }
                    (None, None, Some(m)) => {
                        next_tris.push([a, b, m]);
                        next_tris.push([m, b, c]);
                    }
                    (Some(m0), Some(m1), None) => {
                        next_tris.push([m0, b, m1]);
                        next_tris.push([a, m0, m1]);
                        next_tris.push([a, m1, c]);
                    }
                    (None, Some(m1), Some(m2)) => {
                        next_tris.push([m1, c, m2]);
                        next_tris.push([a, b, m1]);
                        next_tris.push([a, m1, m2]);
                    }
                    (Some(m0), None, Some(m2)) => {
                        next_tris.push([a, m0, m2]);
                        next_tris.push([m0, b, c]);
                        next_tris.push([m0, c, m2]);
                    }
                    (Some(m0), Some(m1), Some(m2)) => {
                        next_tris.push([a, m0, m2]);
                        next_tris.push([m0, b, m1]);
                        next_tris.push([m2, m1, c]);
                        next_tris.push([m0, m1, m2]);
                    }
                }
            }
            tris = next_tris;
        }

        let safe_amp = roughness_amp.min(min_seed_spacing * 0.22);
        let bmin = bbox_min.as_vec3();
        let bmax = bbox_max.as_vec3();
        for p in &mut pos {
            // Keep outer bbox enclosure stationary so cuts remain bounded cleanly
            let on_outer = (p.x - bmin.x).abs() < 1e-3
                || (p.x - bmax.x).abs() < 1e-3
                || (p.y - bmin.y).abs() < 1e-3
                || (p.y - bmax.y).abs() < 1e-3
                || (p.z - bmin.z).abs() < 1e-3
                || (p.z - bmax.z).abs() < 1e-3;
            if !on_outer {
                let dx = sample_fracture_roughness(
                    *p,
                    roughness_freq,
                    safe_amp,
                    octaves,
                    roughness_style,
                    seed,
                );
                let dy = sample_fracture_roughness(
                    *p + Vec3::new(31.7, 17.3, 43.1),
                    roughness_freq,
                    safe_amp,
                    octaves,
                    roughness_style,
                    seed,
                );
                let dz = sample_fracture_roughness(
                    *p + Vec3::new(73.1, 59.9, 11.7),
                    roughness_freq,
                    safe_amp,
                    octaves,
                    roughness_style,
                    seed,
                );
                *p += Vec3::new(dx, dy, dz);
            }
        }
    }

    let mut vert_props = Vec::with_capacity(pos.len() * 3);
    for p in &pos {
        vert_props.extend_from_slice(&[p.x, p.y, p.z]);
    }
    let mut tri_verts = Vec::with_capacity(tris.len() * 3);
    for [a, b, c] in &tris {
        tri_verts.extend_from_slice(&[*a, *b, *c]);
    }
    let gl = MeshGL {
        num_prop: 3,
        vert_properties: vert_props,
        tri_verts,
        run_original_id: vec![cut_oid],
        face_id: vec![0; tris.len()],
        ..Default::default()
    };
    let mut m = Manifold::from_mesh_gl(&gl);
    if m.status() != MError::NoError || m.is_empty() {
        m = Manifold::from_mesh_gl_robust(&gl);
    }
    (m.status() == MError::NoError && !m.is_empty()).then_some(m)
}

pub fn eval_voronoi_fracture(
    inputs: &[&Geometry],
    params: &VoronoiFractureParams,
) -> Result<Geometry, OpError> {
    if inputs.len() != 2 {
        return Err(OpError::InputCountMismatch {
            op: "voronoi_fracture",
            expected: "2 (target_solid, seed_points)",
            actual: inputs.len(),
        });
    }
    let target = inputs[0];
    let seeds_geo = inputs[1];
    let Some(bounds) = target.compute_bounds() else {
        return Ok(target.clone());
    };

    crate::limits::EvalLimits::require_range_f32(
        "voronoi_fracture",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "voronoi_fracture",
        "roughness_frequency",
        params.roughness_frequency,
    )?;
    crate::limits::EvalLimits::require_range_u32(
        "voronoi_fracture",
        "roughness_detail",
        params.roughness_detail,
        1,
        3,
    )?;
    if !params.cell_gap.is_finite() || params.cell_gap < 0.0 {
        return Err(OpError::InvalidParam {
            op: "voronoi_fracture",
            param: "cell_gap",
            reason: format!("cell_gap must be finite and >= 0, got {}", params.cell_gap),
        });
    }

    // Deduplicate finite Voronoi seeds in O(N) via 1e-3 spatial hash grid and check MAX_VORONOI_SEEDS on the fly!
    let mut seeds: Vec<Vec3> = Vec::new();
    let mut seed_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    const INV_SEED_CELL: f64 = 1_000.0; // 1e-3 cell width -> distance_squared < 1e-6
    const CELL_LO: f64 = (i64::MIN + 2) as f64;
    const CELL_HI: f64 = (i64::MAX - 2) as f64;
    for &p in seeds_geo.positions() {
        if !p.is_finite() {
            continue;
        }
        let fx = (p.x as f64 * INV_SEED_CELL).floor();
        let fy = (p.y as f64 * INV_SEED_CELL).floor();
        let fz = (p.z as f64 * INV_SEED_CELL).floor();
        if !(CELL_LO..=CELL_HI).contains(&fx)
            || !(CELL_LO..=CELL_HI).contains(&fy)
            || !(CELL_LO..=CELL_HI).contains(&fz)
        {
            return Err(OpError::InvalidParam {
                op: "voronoi_fracture",
                param: "inputs[1]",
                reason: "Voronoi seed coordinates exceed spatial bounds".to_string(),
            });
        }
        let cx = fx as i64;
        let cy = fy as i64;
        let cz = fz as i64;
        let mut is_dup = false;
        'sdup: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let (Some(nx), Some(ny), Some(nz)) =
                        (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                        && let Some(bucket) = seed_grid.get(&(nx, ny, nz))
                    {
                        for &si in bucket {
                            if seeds[si].distance_squared(p) < 1e-6 {
                                is_dup = true;
                                break 'sdup;
                            }
                        }
                    }
                }
            }
        }
        if !is_dup {
            if seeds.len() >= crate::limits::EvalLimits::MAX_VORONOI_SEEDS {
                return Err(OpError::InvalidParam {
                    op: "voronoi_fracture",
                    param: "inputs[1]",
                    reason: format!(
                        "unique Voronoi seed count exceeds safety limit ({})",
                        crate::limits::EvalLimits::MAX_VORONOI_SEEDS
                    ),
                });
            }
            let idx = seeds.len();
            seeds.push(p);
            seed_grid.entry((cx, cy, cz)).or_default().push(idx);
        }
    }
    if seeds.is_empty() {
        return Err(OpError::InvalidParam {
            op: "voronoi_fracture",
            param: "inputs[1]",
            reason: "seed_points input must contain at least 1 finite point".to_string(),
        });
    }
    crate::limits::EvalLimits::require_finite_f32(
        "voronoi_fracture",
        "roughness_amplitude",
        params.roughness_amplitude,
    )?;
    if seeds.len() == 1 {
        let mut out = target.clone();
        insert_piece_metadata(&mut out, 0)?;
        out.insert_group(
            "fracture_interior",
            AttributeDomain::Primitive,
            vec![false; out.prim_count()],
        )?;
        return Ok(out);
    }

    let base_oid = Manifold::reserve_ids(1 + seeds.len() as u32);
    let input_oid = base_oid;
    let solid = geometry_to_manifold(target, input_oid, "voronoi_fracture")?;

    let bmin = Vec3::from_array(bounds.min);
    let bmax = Vec3::from_array(bounds.max);
    let diag = (bmax - bmin).length().max(1.0);
    let pad =
        Vec3::splat(diag * 0.35 + params.cell_gap.abs() + params.roughness_amplitude.abs() + 0.5);
    let pad_min = (bmin - pad).as_dvec3();
    let pad_max = (bmax + pad).as_dvec3();

    let mut min_seed_spacing = diag;
    for i in 0..seeds.len() {
        for j in (i + 1)..seeds.len() {
            min_seed_spacing = min_seed_spacing.min(seeds[i].distance(seeds[j]));
        }
    }

    let target_min = bounds.min_vec().as_dvec3();
    let target_max = bounds.max_vec().as_dvec3();
    let mut cum_pts: usize = 0;
    let mut cum_prims: usize = 0;
    let mut piece_geos: Vec<Geometry> = Vec::with_capacity(seeds.len());
    for (i, &si) in seeds.iter().enumerate() {
        let mut faces = build_bbox_convex_faces(pad_min, pad_max);
        let mut neighbors: Vec<(f32, Vec3)> = seeds
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, &sj)| (si.distance_squared(sj), sj))
            .collect();
        neighbors.sort_by(|a, b| a.0.total_cmp(&b.0));

        let si_d = si.as_dvec3();
        let half_gap = (params.cell_gap * 0.5) as f64;
        let mut max_radius_sq = f64::INFINITY;
        for (_, sj) in neighbors {
            let sj_d = sj.as_dvec3();
            let diff = si_d - sj_d;
            let len = diff.length();
            if len <= 1e-8 {
                continue;
            }
            let plane_dist = len * 0.5 - half_gap;
            if plane_dist > 0.0 && plane_dist * plane_dist > max_radius_sq {
                // Sorted neighbors: no further neighbor halfspace can intersect this bounded Voronoi cell!
                break;
            }
            let n = diff / len;
            let mid = (si_d + sj_d) * 0.5 + n * half_gap;
            faces = clip_convex_polyhedron_halfspace(faces, mid, n);
            if faces.is_empty() {
                break;
            }
            max_radius_sq = faces
                .iter()
                .flat_map(|f| f.iter())
                .map(|v| (*v - si_d).length_squared())
                .fold(0.0_f64, f64::max);
        }
        if faces.is_empty() {
            continue;
        }

        // Skip expensive 3D CSG boolean when the Voronoi cell AABB (padded by roughness) does not overlap target bounds
        let mut cmin = glam::DVec3::splat(f64::INFINITY);
        let mut cmax = glam::DVec3::splat(f64::NEG_INFINITY);
        for f in &faces {
            for &v in f {
                cmin = cmin.min(v);
                cmax = cmax.max(v);
            }
        }
        let rough_pad = params.roughness_amplitude.abs() as f64 + 1e-4;
        if cmax.x + rough_pad < target_min.x
            || cmin.x - rough_pad > target_max.x
            || cmax.y + rough_pad < target_min.y
            || cmin.y - rough_pad > target_max.y
            || cmax.z + rough_pad < target_min.z
            || cmin.z - rough_pad > target_max.z
        {
            continue;
        }

        let cut_oid = base_oid + 1 + i as u32;
        let Some(cell_manifold) = polyhedron_faces_to_manifold(
            &faces,
            &VoronoiCellManifoldCfg {
                roughness_amp: params.roughness_amplitude,
                roughness_freq: params.roughness_frequency,
                roughness_style: params.roughness_style,
                roughness_detail: params.roughness_detail,
                seed: params.seed,
                min_seed_spacing,
                bbox_min: pad_min,
                bbox_max: pad_max,
                cut_oid,
            },
        ) else {
            continue;
        };

        let piece_m = solid.boolean(&cell_manifold, OpType::Intersect);
        if piece_m.status() != MError::NoError || piece_m.is_empty() {
            continue;
        }

        let mut id_map = HashMap::new();
        id_map.insert(input_oid, 0);
        id_map.insert(cut_oid, 1);
        let mut piece_geo = manifold_to_geometry_with_provenance(
            piece_m,
            &id_map,
            &[target],
            params.cut_material.as_deref(),
            "fracture_interior",
            None,
            params.crease_angle_deg,
        )?;
        cum_pts = cum_pts.saturating_add(piece_geo.point_count());
        cum_prims = cum_prims.saturating_add(piece_geo.prim_count());
        crate::limits::EvalLimits::check_output_budget(
            "voronoi_fracture",
            "inputs",
            cum_pts,
            cum_prims,
        )?;
        let pid = piece_geos.len() as i32;
        insert_piece_metadata(&mut piece_geo, pid)?;
        piece_geos.push(piece_geo);
    }

    if piece_geos.is_empty() {
        return empty_with_csg_metadata(inputs, &["fracture_interior"]);
    }
    let refs: Vec<&Geometry> = piece_geos.iter().collect();
    crate::modeling::eval_merge(&refs)
}

// ============================================================================
// 2. SDF_REMESH (Oriented BVH Signed Distance + Smooth Union + 3D Noise + BCC LevelSet)
// ============================================================================

fn default_voxel_size() -> f32 {
    0.06
}

fn default_blend_radius() -> f32 {
    0.10
}

fn default_noise_freq() -> f32 {
    2.2
}

fn default_noise_octaves() -> u32 {
    3
}

fn default_seed() -> u32 {
    42
}

fn default_sdf_crease() -> f32 {
    45.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SdfRemeshParams {
    /// Target voxel / BCC edge spacing in meters (must be `>= 0.005`).
    #[serde(default = "default_voxel_size")]
    pub voxel_size: f32,
    /// Polynomial smooth-minimum (`smin`) fusion radius across distinct input components (`0.0` = sharp union).
    #[serde(default = "default_blend_radius")]
    pub blend_radius: f32,
    /// Signed surface dilation (`> 0` expands volume outward, `< 0` erodes inward).
    #[serde(default)]
    pub iso_offset: f32,
    /// 3D volumetric FBM displacement amplitude applied in SDF space (`0.0` = disabled).
    #[serde(default)]
    pub noise_amplitude: f32,
    #[serde(default = "default_noise_freq")]
    pub noise_frequency: f32,
    #[serde(default = "default_noise_octaves")]
    pub noise_octaves: u32,
    #[serde(default = "default_seed")]
    pub noise_seed: u32,
    /// Optional horizontal ground plane `Y` clipping the bottom of the SDF volume flush (`y >= ground_clip_y`).
    #[serde(default)]
    pub ground_clip_y: Option<f32>,
    /// Optional skirt transition height above `ground_clip_y` (or `0.0`) written to Point `@skirt` (`0..1`).
    #[serde(default)]
    pub skirt_height: Option<f32>,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default = "default_sdf_crease")]
    pub crease_angle_deg: f32,
}

impl Default for SdfRemeshParams {
    fn default() -> Self {
        Self {
            voxel_size: 0.06,
            blend_radius: 0.10,
            iso_offset: 0.0,
            noise_amplitude: 0.0,
            noise_frequency: 2.2,
            noise_octaves: 3,
            noise_seed: 42,
            ground_clip_y: None,
            skirt_height: None,
            material: None,
            crease_angle_deg: 45.0,
        }
    }
}

struct SdfPart {
    aabb: Aabb,
    trimesh: TriMesh,
    is_closed: bool,
    shell_half_thickness: f32,
}

#[inline]
fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn point_aabb_lower_bound(p: Vec3, b: &Aabb) -> f32 {
    let lo = b.min_vec();
    let hi = b.max_vec();
    let dx = (lo.x - p.x).max(p.x - hi.x).max(0.0);
    let dy = (lo.y - p.y).max(p.y - hi.y).max(0.0);
    let dz = (lo.z - p.z).max(p.z - hi.z).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

pub fn eval_sdf_remesh(
    inputs: &[&Geometry],
    params: &SdfRemeshParams,
) -> Result<Geometry, OpError> {
    if inputs.is_empty() {
        return Err(OpError::InputCountMismatch {
            op: "sdf_remesh",
            expected: "at least 1",
            actual: 0,
        });
    }
    if !params.voxel_size.is_finite() || params.voxel_size < 0.005 {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "voxel_size",
            reason: format!("voxel_size must be >= 0.005, got {}", params.voxel_size),
        });
    }

    let mut parts: Vec<SdfPart> = Vec::new();
    let mut global_aabb: Option<Aabb> = None;

    for &geo in inputs {
        let positions = geo.positions();
        let mut dsu = DisjointSet::new(positions.len());
        let mut all_tris: Vec<[u32; 3]> = Vec::new();

        for prim_idx in 0..geo.prim_count() {
            if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                continue;
            }
            let pts = geo.topology.prim_points(prim_idx);
            if pts.len() < 3 {
                continue;
            }
            let p0 = pts[0];
            for k in 1..(pts.len() - 1) {
                let p1 = pts[k];
                let p2 = pts[k + 1];
                if p0 != p1 && p1 != p2 && p2 != p0 {
                    dsu.union(p0 as usize, p1 as usize);
                    dsu.union(p0 as usize, p2 as usize);
                    all_tris.push([p0, p1, p2]);
                }
            }
        }

        let mut comp_tris: BTreeMap<usize, Vec<[u32; 3]>> = BTreeMap::new();
        for tri in all_tris {
            comp_tris
                .entry(dsu.find(tri[0] as usize))
                .or_default()
                .push(tri);
        }

        for tris in comp_tris.into_values() {
            let mut unique_pts: Vec<u32> = tris.iter().flat_map(|t| t.iter().copied()).collect();
            unique_pts.sort_unstable();
            unique_pts.dedup();

            let mut remap: HashMap<u32, u32> = HashMap::with_capacity(unique_pts.len());
            let mut local_vec3: Vec<Vec3> = Vec::with_capacity(unique_pts.len());
            let mut local_pvec: Vec<PVec> = Vec::with_capacity(unique_pts.len());
            for (li, &gpt) in unique_pts.iter().enumerate() {
                remap.insert(gpt, li as u32);
                let p = positions[gpt as usize];
                local_vec3.push(p);
                local_pvec.push(PVec::new(p.x, p.y, p.z));
            }

            let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
            let mut local_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
            for [a, b, c] in tris {
                let la = remap[&a];
                let lb = remap[&b];
                let lc = remap[&c];
                local_tris.push([la, lb, lc]);
                for (u, v) in [(la, lb), (lb, lc), (lc, la)] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    *edge_counts.entry(key).or_insert(0) += 1;
                }
            }
            let is_closed = edge_counts.values().all(|&cnt| cnt == 2);

            let flags = if is_closed {
                TriMeshFlags::ORIENTED
            } else {
                TriMeshFlags::empty()
            };
            let trimesh = TriMesh::with_flags(local_pvec.clone(), local_tris.clone(), flags)
                .or_else(|_| TriMesh::new(local_pvec, local_tris))
                .map_err(|e| OpError::InvalidParam {
                    op: "sdf_remesh",
                    param: "inputs",
                    reason: format!("failed to build SDF BVH for component: {e}"),
                })?;

            let part_aabb =
                Aabb::from_points(&local_vec3).ok_or_else(|| OpError::InvalidParam {
                    op: "sdf_remesh",
                    param: "inputs",
                    reason: "empty triangle component in sdf_remesh".to_string(),
                })?;
            global_aabb = Some(global_aabb.map_or(part_aabb, |acc| acc.union(&part_aabb)));
            parts.push(SdfPart {
                aabb: part_aabb,
                trimesh,
                is_closed,
                shell_half_thickness: params.voxel_size * 0.85,
            });
        }
    }

    let Some(base_aabb) = global_aabb else {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "inputs",
            reason: "sdf_remesh inputs contain no polygon geometry".to_string(),
        });
    };

    if !params.blend_radius.is_finite() || params.blend_radius < 0.0 {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "blend_radius",
            reason: format!(
                "blend_radius must be finite and >= 0, got {}",
                params.blend_radius
            ),
        });
    }
    let noise_octaves = crate::limits::EvalLimits::require_range_u32(
        "sdf_remesh",
        "noise_octaves",
        params.noise_octaves,
        1,
        8,
    )?;
    crate::limits::EvalLimits::require_range_f32(
        "sdf_remesh",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    crate::limits::EvalLimits::require_finite_f32("sdf_remesh", "iso_offset", params.iso_offset)?;
    crate::limits::EvalLimits::require_finite_f32(
        "sdf_remesh",
        "noise_amplitude",
        params.noise_amplitude,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "sdf_remesh",
        "noise_frequency",
        params.noise_frequency,
    )?;
    if let Some(gy) = params.ground_clip_y {
        crate::limits::EvalLimits::require_finite_f32("sdf_remesh", "ground_clip_y", gy)?;
    }
    if let Some(sh) = params.skirt_height
        && (!sh.is_finite() || sh <= 1e-5)
    {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "skirt_height",
            reason: format!("skirt_height must be finite and > 0.00001, got {sh}"),
        });
    }

    let pad = params.blend_radius
        + params.iso_offset.max(0.0)
        + params.noise_amplitude.abs()
        + params.voxel_size * 2.5;
    let mut b_min = base_aabb.min_vec() - Vec3::splat(pad);
    let b_max = base_aabb.max_vec() + Vec3::splat(pad);
    if !b_min.is_finite() || !b_max.is_finite() {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "voxel_size",
            reason: "SDF bounding box is non-finite".to_string(),
        });
    }
    if let Some(gy) = params.ground_clip_y {
        b_min.y = b_min.y.max(gy - params.voxel_size * 2.0);
    }
    if b_min.x >= b_max.x || b_min.y >= b_max.y || b_min.z >= b_max.z {
        return Ok(Geometry::new());
    }

    let span = b_max - b_min;
    let vs = params.voxel_size.max(1e-5) as f64;
    let nx = (span.x as f64 / vs).ceil();
    let ny = (span.y as f64 / vs).ceil();
    let nz = (span.z as f64 / vs).ceil();
    let est_cells_f64 = nx * ny * nz;
    if !est_cells_f64.is_finite()
        || nx > 4096.0
        || ny > 4096.0
        || nz > 4096.0
        || est_cells_f64 > crate::limits::EvalLimits::MAX_SDF_VOXELS as f64
    {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "voxel_size",
            reason: format!(
                "SDF grid ({nx:.0}x{ny:.0}x{nz:.0} = {est_cells_f64:.0} voxels) exceeds {}M safety budget (or 4096 single-axis cap); increase voxel_size",
                crate::limits::EvalLimits::MAX_SDF_VOXELS / 1_000_000
            ),
        });
    }
    let gx = (nx as usize).saturating_add(3);
    let gy_pow2 = (ny as usize).saturating_add(3).next_power_of_two();
    let gz_pow2 = (nz as usize).saturating_add(3).next_power_of_two();
    let bcc_slots = 2usize
        .saturating_mul(gx)
        .saturating_mul(gy_pow2)
        .saturating_mul(gz_pow2);
    if bcc_slots > crate::limits::EvalLimits::MAX_SDF_VOXELS * 4 {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "voxel_size",
            reason: format!(
                "SDF BCC lattice allocation ({bcc_slots} slots) exceeds memory budget; increase voxel_size"
            ),
        });
    }

    let noise_cfg = AttribNoiseParams {
        noise_type: NoiseType::Fbm,
        seed: params.noise_seed,
        frequency: FloatOrVec3::Scalar(params.noise_frequency),
        octaves: noise_octaves,
        amplitude: params.noise_amplitude,
        ..Default::default()
    };
    let blend_k = params.blend_radius;
    let iso_off = params.iso_offset;
    let use_noise = params.noise_amplitude.abs() > 1e-6;
    let ground_y = params.ground_clip_y;

    let m_bounds = MBBox::from_points(
        MVec3::new(b_min.x as f64, b_min.y as f64, b_min.z as f64),
        MVec3::new(b_max.x as f64, b_max.y as f64, b_max.z as f64),
    );

    // Evaluate SDF in parallel on BCC grid (Manifold convention: > 0 inside, < 0 outside!)
    let remeshed = Manifold::level_set(
        |mp| {
            let p = Vec3::new(mp.x as f32, mp.y as f32, mp.z as f32);
            let mut d = f32::INFINITY;

            for part in &parts {
                let lb = point_aabb_lower_bound(p, &part.aabb);
                if d.is_finite() && lb > d + blend_k + part.shell_half_thickness {
                    continue;
                }
                let pd = if part.is_closed {
                    let proj = part
                        .trimesh
                        .project_local_point(PVec::new(p.x, p.y, p.z), true);
                    let dist = p.distance(Vec3::new(proj.point.x, proj.point.y, proj.point.z));
                    if proj.is_inside { -dist } else { dist }
                } else {
                    let proj = part
                        .trimesh
                        .project_local_point(PVec::new(p.x, p.y, p.z), false);
                    let dist = p.distance(Vec3::new(proj.point.x, proj.point.y, proj.point.z));
                    dist - part.shell_half_thickness
                };
                d = if !d.is_finite() {
                    pd
                } else {
                    smin_poly(d, pd, blend_k)
                };
            }

            d -= iso_off;
            if use_noise {
                d += sample_noise_scalar(p, &noise_cfg, params.noise_seed);
            }
            if let Some(gy) = ground_y {
                // Intersect with half-space y >= gy (standard SDF: gy - p.y <= 0 when p.y >= gy)
                d = d.max(gy - p.y);
            }

            if d.is_finite() { -(d as f64) } else { -1.0 }
        },
        m_bounds,
        params.voxel_size as f64,
    );

    if remeshed.status() != MError::NoError {
        return Err(OpError::InvalidParam {
            op: "sdf_remesh",
            param: "inputs",
            reason: format!("SDF level-set extraction failed: {:?}", remeshed.status()),
        });
    }
    if remeshed.is_empty() {
        return Ok(Geometry::new());
    }

    let mut remeshed = remeshed;
    let sdf_simplify_tol = ((params.voxel_size as f64) * 1e-3).max(2e-5);
    let simplified = remeshed.simplify(sdf_simplify_tol);
    if simplified.status() == MError::NoError && !simplified.is_empty() {
        remeshed = simplified;
    }

    let out_gl = remeshed.get_mesh_gl(-1);
    let num_vert = out_gl.num_vert();
    let num_tri = out_gl.num_tri();
    crate::limits::EvalLimits::check_output_budget("sdf_remesh", "voxel_size", num_vert, num_tri)?;
    let stride = out_gl.num_prop as usize;

    let mut out_positions = Vec::with_capacity(num_vert);
    for v in 0..num_vert {
        let off = v * stride;
        out_positions.push(Vec3::new(
            out_gl.vert_properties[off],
            out_gl.vert_properties[off + 1],
            out_gl.vert_properties[off + 2],
        ));
    }
    let mut out_tris = Vec::with_capacity(num_tri);
    for t in 0..num_tri {
        out_tris.push([
            out_gl.tri_verts[3 * t],
            out_gl.tri_verts[3 * t + 1],
            out_gl.tri_verts[3 * t + 2],
        ]);
    }

    let vtx_normals =
        compute_autosmooth_vertex_normals(&out_positions, &out_tris, params.crease_angle_deg);

    let mut out_geo = Geometry::from_points_and_polygons(out_positions, &out_tris)?;
    out_geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vtx_normals),
    )?;

    if let Some(mat) = &params.material
        && !mat.trim().is_empty()
    {
        out_geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![mat.trim().to_string(); num_tri]),
        )?;
    } else if let Some(first_mats) = inputs[0]
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings)
        && let Some(first_mat) = first_mats.first()
        && !first_mat.is_empty()
    {
        out_geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![first_mat.clone(); num_tri]),
        )?;
    }

    if let Some(sh) = params.skirt_height
        && sh > 1e-5
    {
        let gy = params.ground_clip_y.unwrap_or(0.0);
        let skirt: Vec<f32> = out_geo
            .positions()
            .iter()
            .map(|p| {
                let t = (1.0 - ((p.y - gy) / sh)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            })
            .collect();
        out_geo.insert_attrib(
            AttributeDomain::Point,
            "skirt",
            AttributeColumn::from_f32(skirt),
        )?;
    }

    out_geo.validate()?;
    Ok(out_geo)
}
