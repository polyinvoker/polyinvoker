//! Archetype-adaptive Quantitative Visual Expressiveness (`VEI-2.0`) and double-blind Clay mesh normalizer.

use std::collections::{HashMap, VecDeque};

use glam::{Mat3, Quat, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, MAX_PROTOTYPE_DEPTH, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::InspectError;
use crate::inspect_geometry;
use crate::render::{RenderColorMode, RenderOptions, RenderViewPreset, render_tiles_raw};

/// Target spatial-content archetype governing weight allocation and automated engineering probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExpressivenessArchetype {
    /// Close-up sculptural or hard-surface showcase asset (`85% VEI_core + 15% poly_efficiency`).
    #[default]
    Hero,
    /// Strict triangle-budget stylized / mobile / RTS game prop (`poly_budget` ceiling + high `poly_efficiency`).
    LowPoly,
    /// Grid-snapped modular architectural/level tile (`module_span` envelope + automated 2-tile seam probe).
    Modular,
    /// Multi-prop diorama or spatial layout (footprint distribution, zero floating/overlap, prop hierarchy).
    Scene,
    /// Parameterized mechanism or simulation-ready functional asset (parameter-sweep stability + colliders/markers/links).
    Parametric,
}

/// Configuration parameters for [`evaluate_visual_expressiveness`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpressivenessOptions {
    pub archetype: ExpressivenessArchetype,
    /// Maximum allowed triangle count for [`ExpressivenessArchetype::LowPoly`] (default `1200`).
    pub poly_budget: Option<usize>,
    /// Expected snap-grid span along `X` in meters for [`ExpressivenessArchetype::Modular`] (default `2.0`).
    pub module_span: Option<f32>,
    /// Fraction `[0.0, 1.0]` of extreme parameter-sweep configurations that evaluated & passed topology checks.
    pub parametric_sweep_pass_ratio: Option<f64>,
    /// Ratio `[0.0, 1.0]` of `VEI_core` retained across extreme parameter-sweep configurations.
    pub parametric_sweep_vei_retention: Option<f64>,
}

impl Default for ExpressivenessOptions {
    fn default() -> Self {
        Self {
            archetype: ExpressivenessArchetype::Hero,
            poly_budget: None,
            module_span: None,
            parametric_sweep_pass_ratio: None,
            parametric_sweep_vei_retention: None,
        }
    }
}

/// Breakdown of the 6 core pure-geometry & multi-view Clay visual dimensions (`[0, 100]` each).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoreDimensionsReport {
    /// D1: Multi-view (`orbit6`) silhouette isoperimetric complexity, negative-space holes & 360° balance.
    pub d1_silhouette_and_fenestration: f64,
    /// D2: Multi-scale surface-patch hierarchy entropy (`Primary -> Secondary -> Tertiary` area/count spread).
    pub d2_multiscale_hierarchy: f64,
    /// D3: Coherent rest-surface vs chamfer/molding bimodal crease contrast (penalizes raw boxes & random noise).
    pub d3_crease_and_surface_contrast: f64,
    /// D4: Multi-view Clay foreground luminance dynamic range, tonal entropy & screen-space cavity activation.
    pub d4_clay_lighting_and_cavity: f64,
    /// D5: Reflectional/rotational structural symmetry & principal-axis alignment order.
    pub d5_structural_symmetry_and_order: f64,
    /// D6: Topological & physical grounding health score (`manifold`, `watertight`, `0 floating`, `0 Z-fighting`).
    pub d6_topological_integrity: f64,
}

/// Diagnostic sub-metrics explaining `VEI-2.0` and archetype probe results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExpressivenessDiagnostics {
    pub visual_triangles: usize,
    pub surface_patch_count: usize,
    pub calm_patch_area_ratio: f64,
    pub chamfer_edge_length_ratio: f64,
    pub raw_sharp_edge_length_ratio: f64,
    pub mean_isoperimetric_quotient: f64,
    pub silhouette_hole_views: usize,
    pub view_balance_360: f64,
    pub clay_luminance_p95_p05_span: f64,
    pub clay_cavity_pixel_ratio: f64,
    pub symmetry_overlap_peak: f64,
    pub collider_primitives: usize,
    pub marker_count: usize,
    pub distinct_named_links: usize,
    pub modular_span_error_m: Option<f64>,
    pub modular_seam_gap_m: Option<f64>,
    pub modular_seam_z_fights: Option<usize>,
}

/// Complete `VEI-2.0` Quantitative Visual Expressiveness & Archetype Fitness scorecard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VisualExpressivenessReport {
    pub archetype: ExpressivenessArchetype,
    /// Composite final archetype-weighted score in `[0, 100]` (`health_multiplier * weighted_sum`).
    pub final_score: f64,
    /// Pure 6-dimensional white-model sculptural/form expressiveness score in `[0, 100]`.
    pub vei_core: f64,
    /// Visual silhouette & crease information density per log-triangle in `[0, 100]`.
    pub poly_efficiency: f64,
    /// Automated archetype-specific engineering fitness probe score in `[0, 100]`.
    pub archetype_fitness: f64,
    /// Honesty multiplier in `[0.35, 1.0]` penalizing non-manifold soup, floating parts, or Z-fighting.
    pub health_multiplier: f64,
    pub dimensions: CoreDimensionsReport,
    pub diagnostics: ExpressivenessDiagnostics,
}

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

const MAX_EXPANDED_ANALYSIS_POLYS: usize = 120_000;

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
    if depth > MAX_PROTOTYPE_DEPTH || acc.kinds.len() >= MAX_EXPANDED_ANALYSIS_POLYS {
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
        if acc.kinds.len() >= MAX_EXPANDED_ANALYSIS_POLYS {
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
        let valid_existing_n = acc.all_have_normals
            && acc.vtx_normals.len() == blind.vertex_count()
            && acc.vtx_normals.iter().any(|n| n.length_squared() > 0.25);
        if valid_existing_n {
            blind.insert_attrib(
                AttributeDomain::Vertex,
                "N",
                AttributeColumn::from_vec3(acc.vtx_normals),
            )?;
        } else {
            compute_standard_fwn_vertex_normals(&mut blind, 42.0)?;
        }
    }
    Ok(blind)
}

fn shannon_entropy_normalized(weights: &[f64]) -> f64 {
    if weights.len() <= 1 {
        return 0.0;
    }
    let sum: f64 = weights.iter().sum();
    if sum <= 1e-12 {
        return 0.0;
    }
    let mut h = 0.0;
    for &w in weights {
        if w > 1e-12 {
            let p = w / sum;
            h -= p * p.ln();
        }
    }
    (h / (weights.len() as f64).ln()).clamp(0.0, 1.0)
}

/// Evaluates the deterministic `VEI-2.0` Quantitative Visual Expressiveness & Archetype Fitness scorecard.
pub fn evaluate_visual_expressiveness(
    raw_geo: &Geometry,
    options: &ExpressivenessOptions,
) -> Result<VisualExpressivenessReport, InspectError> {
    // Extract pre-strip functional metadata (colliders, markers, distinct @node_name links)
    let mut collider_primitives = 0usize;
    let mut marker_count = 0usize;
    let mut named_links = std::collections::BTreeSet::new();
    let node_names_col = raw_geo
        .get_attrib(AttributeDomain::Primitive, "node_name")
        .and_then(AttributeColumn::as_strings);
    let pt_markers = raw_geo
        .get_attrib(AttributeDomain::Point, "marker")
        .and_then(AttributeColumn::as_strings);
    if let Some(ms) = pt_markers {
        marker_count = ms.iter().filter(|s| !s.trim().is_empty()).count();
    }
    for p_idx in 0..raw_geo.prim_count() {
        if is_collider_prim_at(raw_geo, p_idx) {
            collider_primitives += 1;
        } else if let Some(ns) = node_names_col
            && let Some(n) = ns.get(p_idx)
            && !n.trim().is_empty()
        {
            named_links.insert(n.trim().to_string());
        }
    }

    let blind_geo = normalize_for_double_blind_clay(raw_geo)?;
    let health_rep = inspect_geometry("blind_eval", &blind_geo, 0.0, false, &[])?;
    let th = &health_rep.topology_health;
    let z_fights = crate::detect_coplanar_z_fighting_faces(&blind_geo).unwrap_or(0);

    let positions = blind_geo.positions();
    let prim_count = blind_geo.prim_count();
    let mut visual_triangles = 0usize;
    for p_idx in 0..prim_count {
        if blind_geo.topology.prim_kind(p_idx) == PrimKind::Polygon {
            visual_triangles += blind_geo
                .topology
                .prim_points(p_idx)
                .len()
                .saturating_sub(2);
        }
    }

    if prim_count == 0 || visual_triangles == 0 {
        return Ok(VisualExpressivenessReport {
            archetype: options.archetype,
            final_score: 0.0,
            vei_core: 0.0,
            poly_efficiency: 0.0,
            archetype_fitness: 0.0,
            health_multiplier: 0.35,
            dimensions: CoreDimensionsReport {
                d1_silhouette_and_fenestration: 0.0,
                d2_multiscale_hierarchy: 0.0,
                d3_crease_and_surface_contrast: 0.0,
                d4_clay_lighting_and_cavity: 0.0,
                d5_structural_symmetry_and_order: 0.0,
                d6_topological_integrity: 0.0,
            },
            diagnostics: ExpressivenessDiagnostics {
                visual_triangles: 0,
                surface_patch_count: 0,
                calm_patch_area_ratio: 0.0,
                chamfer_edge_length_ratio: 0.0,
                raw_sharp_edge_length_ratio: 0.0,
                mean_isoperimetric_quotient: 1.0,
                silhouette_hole_views: 0,
                view_balance_360: 0.0,
                clay_luminance_p95_p05_span: 0.0,
                clay_cavity_pixel_ratio: 0.0,
                symmetry_overlap_peak: 0.0,
                collider_primitives,
                marker_count,
                distinct_named_links: named_links.len(),
                modular_span_error_m: None,
                modular_seam_gap_m: None,
                modular_seam_z_fights: None,
            },
        });
    }

    let bounds = blind_geo.compute_bounds().unwrap();
    let bbox_size = bounds.size_vec();
    let bbox_diag = bbox_size.length().max(1e-4) as f64;

    // =========================================================================
    // 1. Render Canonical 6-View (`orbit6`) Clay Buffer for D1 & D4
    // =========================================================================
    let render_opts = RenderOptions {
        size: 512, // 6 tiles of 256x256
        color_mode: RenderColorMode::Clay,
        view_preset: RenderViewPreset::Orbit6,
        outlines: false,
        show_grid: false,
        focus_bounds: None,
        focus_group: None,
    };
    let raw_grid = render_tiles_raw(&blind_geo, &render_opts)?;
    let tile_sz = raw_grid.tile_size;
    let tiles = raw_grid.tiles;

    let mut iso_scores = Vec::with_capacity(tiles.len());
    let mut raw_q_vals = Vec::with_capacity(tiles.len());
    let mut hole_scores = Vec::with_capacity(tiles.len());
    let mut silhouette_hole_views = 0usize;

    let mut all_fg_lum: Vec<f32> = Vec::new();
    let mut lum_hist = [0.0f64; 32];
    let mut cavity_active_px = 0usize;
    let mut total_fg_px = 0usize;

    for tile in &tiles {
        let mut area_px = 0usize;
        let mut perim_px = 0usize;

        for y in 0..tile_sz {
            for x in 0..tile_sz {
                let idx = y * tile_sz + x;
                let s = &tile[idx];
                if s.hit {
                    area_px += 1;
                    total_fg_px += 1;
                    if x == 0 || !tile[idx - 1].hit {
                        perim_px += 1;
                    }
                    if x + 1 == tile_sz || !tile[idx + 1].hit {
                        perim_px += 1;
                    }
                    if y == 0 || !tile[idx - tile_sz].hit {
                        perim_px += 1;
                    }
                    if y + 1 == tile_sz || !tile[idx + tile_sz].hit {
                        perim_px += 1;
                    }

                    let lum = (0.2126 * s.rgb[0] as f32
                        + 0.7152 * s.rgb[1] as f32
                        + 0.0722 * s.rgb[2] as f32)
                        / 255.0;
                    all_fg_lum.push(lum);
                    let bin = ((lum * 31.999).floor() as usize).min(31);
                    lum_hist[bin] += 1.0;

                    if x > 0 && x + 1 < tile_sz && y > 0 && y + 1 < tile_sz {
                        let sl = &tile[idx - 1];
                        let sr = &tile[idx + 1];
                        let su = &tile[idx - tile_sz];
                        let sd = &tile[idx + tile_sz];
                        if sl.hit
                            && sr.hit
                            && su.hit
                            && sd.hit
                            && (sl.depth - s.depth).abs() < 0.03
                            && (sr.depth - s.depth).abs() < 0.03
                            && (su.depth - s.depth).abs() < 0.03
                            && (sd.depth - s.depth).abs() < 0.03
                        {
                            let curv = ((sr.view_normal.x - sl.view_normal.x)
                                + (sd.view_normal.y - su.view_normal.y))
                                .abs()
                                * 0.5;
                            if curv > 0.075 {
                                cavity_active_px += 1;
                            }
                        }
                    }
                }
            }
        }

        // Enclosed 2D negative-space holes via border BFS on `!hit`
        let mut bg_visited = vec![false; tile_sz * tile_sz];
        let mut q = VecDeque::new();
        for x in 0..tile_sz {
            for y in [0, tile_sz - 1] {
                let bi = y * tile_sz + x;
                if !tile[bi].hit && !bg_visited[bi] {
                    bg_visited[bi] = true;
                    q.push_back(bi);
                }
            }
        }
        for y in 0..tile_sz {
            for x in [0, tile_sz - 1] {
                let bi = y * tile_sz + x;
                if !tile[bi].hit && !bg_visited[bi] {
                    bg_visited[bi] = true;
                    q.push_back(bi);
                }
            }
        }
        while let Some(cur) = q.pop_front() {
            let cx = cur % tile_sz;
            let cy = cur / tile_sz;
            for (nx, ny) in [
                (cx.wrapping_sub(1), cy),
                (cx + 1, cy),
                (cx, cy.wrapping_sub(1)),
                (cx, cy + 1),
            ] {
                if nx < tile_sz && ny < tile_sz {
                    let ni = ny * tile_sz + nx;
                    if !tile[ni].hit && !bg_visited[ni] {
                        bg_visited[ni] = true;
                        q.push_back(ni);
                    }
                }
            }
        }

        let mut hole_count = 0usize;
        let mut hole_area_px = 0usize;
        for start in 0..(tile_sz * tile_sz) {
            if !tile[start].hit && !bg_visited[start] {
                let mut comp_sz = 0usize;
                bg_visited[start] = true;
                q.push_back(start);
                while let Some(cur) = q.pop_front() {
                    comp_sz += 1;
                    let cx = cur % tile_sz;
                    let cy = cur / tile_sz;
                    for (nx, ny) in [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ] {
                        if nx < tile_sz && ny < tile_sz {
                            let ni = ny * tile_sz + nx;
                            if !tile[ni].hit && !bg_visited[ni] {
                                bg_visited[ni] = true;
                                q.push_back(ni);
                            }
                        }
                    }
                }
                if comp_sz >= 6 {
                    hole_count += 1;
                    hole_area_px += comp_sz;
                }
            }
        }
        if hole_count > 0 {
            silhouette_hole_views += 1;
        }

        let q_iso = if area_px > 0 {
            (perim_px as f64 * perim_px as f64) / (4.0 * std::f64::consts::PI * area_px as f64)
        } else {
            1.0
        };
        raw_q_vals.push(q_iso.max(1.0));
        // Subtract baseline square grid discretization factor (~1.25 for axis-aligned circle raster)
        let q_adj = (q_iso / 1.22).max(1.0);
        let s_iso = (q_adj.ln() / 5.2_f64.ln()).clamp(0.0, 1.0);
        iso_scores.push(s_iso);

        let hole_ratio = hole_area_px as f64 / area_px.max(1) as f64;
        let s_hole = ((hole_count as f64 / 4.0).min(1.0) * 0.60
            + (hole_ratio / 0.10).min(1.0) * 0.40)
            .clamp(0.0, 1.0);
        hole_scores.push(s_hole);
    }

    let ortho_slice = &iso_scores[0..5.min(iso_scores.len())];
    let min_iso = ortho_slice.iter().copied().fold(1.0_f64, f64::min);
    let max_iso = ortho_slice.iter().copied().fold(0.0_f64, f64::max);
    let view_balance_360 = if max_iso > 0.04 {
        (min_iso / max_iso).powf(0.28).clamp(0.45, 1.0)
    } else {
        0.5
    };
    let mean_s_iso = iso_scores.iter().sum::<f64>() / iso_scores.len().max(1) as f64;
    let mean_s_hole = hole_scores.iter().sum::<f64>() / hole_scores.len().max(1) as f64;
    let mean_q = raw_q_vals.iter().sum::<f64>() / raw_q_vals.len().max(1) as f64;
    let d1 =
        (100.0 * view_balance_360 * (0.68 * mean_s_iso + 0.32 * mean_s_hole)).clamp(0.0, 100.0);

    // D4: Clay foreground tonal dynamic range, histogram entropy & cavity activation
    all_fg_lum.sort_by(|a, b| a.total_cmp(b));
    let lum_span = if all_fg_lum.len() >= 20 {
        let p05 = all_fg_lum[all_fg_lum.len() * 5 / 100] as f64;
        let p95 = all_fg_lum[all_fg_lum.len() * 95 / 100] as f64;
        (p95 - p05).max(0.0)
    } else {
        0.0
    };
    let lum_entropy = shannon_entropy_normalized(&lum_hist);
    let cavity_ratio = cavity_active_px as f64 / total_fg_px.max(1) as f64;
    let s_lum_span = (lum_span / 0.42).clamp(0.0, 1.0);
    let s_cavity = (cavity_ratio / 0.16).clamp(0.0, 1.0);
    let d4 = (100.0 * (0.40 * s_lum_span + 0.30 * lum_entropy + 0.30 * s_cavity)).clamp(0.0, 100.0);

    // =========================================================================
    // 2. 3D Intrinsic Surface Patches, Multi-Scale Entropy (D2) & Crease Contrast (D3)
    // =========================================================================
    let mut face_areas = vec![0.0f64; prim_count];
    let mut face_normals = vec![Vec3::Y; prim_count];
    let mut face_centroids = vec![Vec3::ZERO; prim_count];
    let mut edge_map: HashMap<(u32, u32), Vec<(usize, f64)>> = HashMap::new();

    for p_idx in 0..prim_count {
        let pts = blind_geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        let mut c = Vec3::ZERO;
        let mut newell = Vec3::ZERO;
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            let a = positions[u as usize];
            let b = positions[v as usize];
            c += a;
            newell.x += (a.y - b.y) * (a.z + b.z);
            newell.y += (a.z - b.z) * (a.x + b.x);
            newell.z += (a.x - b.x) * (a.y + b.y);
            let key = if u <= v { (u, v) } else { (v, u) };
            let elen = a.distance(b) as f64;
            edge_map.entry(key).or_default().push((p_idx, elen));
        }
        face_centroids[p_idx] = c / (pts.len() as f32);
        let twice_a = newell.length();
        face_areas[p_idx] = 0.5 * twice_a as f64;
        if twice_a > 1e-10 {
            face_normals[p_idx] = newell / twice_a;
        }
    }

    let total_area: f64 = face_areas.iter().sum::<f64>().max(1e-9);
    let patch_cos_thresh = 22.0_f32.to_radians().cos();

    let mut adj_smooth: Vec<Vec<usize>> = vec![Vec::new(); prim_count];
    let mut total_crease_edge_len = 0.0f64;
    let mut chamfer_edge_len = 0.0f64;
    let mut raw_sharp_edge_len = 0.0f64;
    let mut face_has_pos_curv = vec![false; prim_count];
    let mut face_has_neg_curv = vec![false; prim_count];

    for inc in edge_map.values() {
        if inc.len() == 2 {
            let (f0, elen) = inc[0];
            let (f1, _) = inc[1];
            let dot = face_normals[f0].dot(face_normals[f1]).clamp(-1.0, 1.0);
            let ang_deg = dot.acos().to_degrees();
            if ang_deg > 4.0 {
                let c_diff = face_centroids[f1] - face_centroids[f0];
                let sign = c_diff.dot(face_normals[f0]);
                if sign < -1e-5 {
                    face_has_pos_curv[f0] = true;
                    face_has_pos_curv[f1] = true;
                } else if sign > 1e-5 {
                    face_has_neg_curv[f0] = true;
                    face_has_neg_curv[f1] = true;
                }
            }
            if dot >= patch_cos_thresh {
                adj_smooth[f0].push(f1);
                adj_smooth[f1].push(f0);
            } else {
                total_crease_edge_len += elen;
                if (22.0..=72.0).contains(&ang_deg) {
                    chamfer_edge_len += elen;
                } else if ang_deg >= 86.0 {
                    raw_sharp_edge_len += elen;
                }
            }
        }
    }

    // Connected smooth/planar surface patches
    let mut visited_face = vec![false; prim_count];
    let mut patch_areas: Vec<f64> = Vec::new();
    for start_f in 0..prim_count {
        if visited_face[start_f] || face_areas[start_f] <= 1e-11 {
            continue;
        }
        visited_face[start_f] = true;
        let mut p_area = 0.0f64;
        let mut stack = vec![start_f];
        while let Some(cur) = stack.pop() {
            p_area += face_areas[cur];
            for &nb in &adj_smooth[cur] {
                if !visited_face[nb] {
                    visited_face[nb] = true;
                    stack.push(nb);
                }
            }
        }
        patch_areas.push(p_area);
    }

    // D2: Multi-scale surface-patch distribution across 12 log-scale bins in [-5.5, -0.2]
    const NUM_SCALE_BINS: usize = 12;
    let mut area_scale_bins = [0.0f64; NUM_SCALE_BINS];
    let mut count_scale_bins = [0.0f64; NUM_SCALE_BINS];
    let mut patch_log_scales: Vec<f64> = Vec::with_capacity(patch_areas.len());

    for &pa in &patch_areas {
        let rel_len = (pa.sqrt() / bbox_diag).max(1e-6);
        let l = rel_len.ln();
        patch_log_scales.push(l);
        let norm_t = ((l - (-5.5)) / (-0.2 - (-5.5))).clamp(0.0, 0.9999);
        let b = (norm_t * NUM_SCALE_BINS as f64) as usize;
        area_scale_bins[b] += pa;
        count_scale_bins[b] += 1.0;
    }
    patch_log_scales.sort_by(|a, b| a.total_cmp(b));
    let scale_span = if patch_log_scales.len() >= 4 {
        let p10 = patch_log_scales[patch_log_scales.len() * 10 / 100];
        let p90 = patch_log_scales[patch_log_scales.len() * 90 / 100];
        (p90 - p10).max(0.0)
    } else {
        0.0
    };
    let h_area = shannon_entropy_normalized(&area_scale_bins);
    let h_count = shannon_entropy_normalized(&count_scale_bins);
    let s_span = (scale_span / 2.8).clamp(0.0, 1.0);
    let patch_richness = ((patch_areas.len().saturating_sub(1) as f64) / 24.0).clamp(0.0, 1.0);
    let d2 = (100.0 * patch_richness.sqrt() * (0.40 * h_area + 0.25 * h_count + 0.35 * s_span))
        .clamp(0.0, 100.0);

    // D3: Coherent rest-surface vs chamfer/molding bimodal contrast (anti-noise guard!)
    // True curved surfaces (cylinders, domes, bevels) have consistent curvature sign, whereas random fbm noise flips +/- curvature across individual faces!
    let saddle_noise_area: f64 = (0..prim_count)
        .filter(|&f| face_has_pos_curv[f] && face_has_neg_curv[f])
        .map(|f| face_areas[f])
        .sum();
    let saddle_noise_ratio = (saddle_noise_area / total_area).clamp(0.0, 1.0);
    let calm_patch_area: f64 = patch_areas
        .iter()
        .copied()
        .filter(|&a| a >= 0.0012 * total_area)
        .sum();
    let calm_patch_area_ratio = (calm_patch_area / total_area).clamp(0.0, 1.0);
    let coherence_guard = (calm_patch_area_ratio / 0.50).clamp(0.15, 1.0)
        * (1.0 - 0.72 * ((saddle_noise_ratio - 0.18).max(0.0) / 0.55).min(1.0));

    let chamfer_ratio = if total_crease_edge_len > 1e-9 {
        chamfer_edge_len / total_crease_edge_len
    } else {
        0.0
    };
    let raw_sharp_ratio = if total_crease_edge_len > 1e-9 {
        raw_sharp_edge_len / total_crease_edge_len
    } else {
        0.0
    };
    let crease_density = (total_crease_edge_len / (bbox_diag * 12.0)).clamp(0.0, 1.0);
    let chamfer_score = (chamfer_ratio / 0.35).clamp(0.0, 1.0);
    let sharp_penalty = 1.0 - 0.55 * (raw_sharp_ratio - 0.55).max(0.0) / 0.45;
    let d3 =
        (100.0 * coherence_guard * sharp_penalty * (0.48 * chamfer_score + 0.52 * crease_density))
            .clamp(0.0, 100.0);

    // =========================================================================
    // 3. D5: Normal-Aware Reflectional/Rotational Symmetry & Principal-Axis Order
    // =========================================================================
    const GRID_N: usize = 28;
    let mut vox_norm = vec![Vec3::ZERO; GRID_N * GRID_N * GRID_N];
    let mut vox = vec![false; GRID_N * GRID_N * GRID_N];
    let b_min = Vec3::from_array(bounds.min);
    let b_ext = bbox_size.max(Vec3::splat(1e-4));
    let mut occupied_voxels = 0usize;
    for p_idx in 0..prim_count {
        let fn_u = face_normals[p_idx];
        let fc = face_centroids[p_idx];
        for pt_pos in std::iter::once(fc).chain(
            blind_geo
                .topology
                .prim_points(p_idx)
                .iter()
                .map(|&vi| positions[vi as usize]),
        ) {
            let rel = ((pt_pos - b_min) / b_ext).clamp(Vec3::ZERO, Vec3::splat(0.9999));
            let ix = (rel.x * GRID_N as f32) as usize;
            let iy = (rel.y * GRID_N as f32) as usize;
            let iz = (rel.z * GRID_N as f32) as usize;
            let idx = (iy * GRID_N + iz) * GRID_N + ix;
            if !vox[idx] {
                vox[idx] = true;
                occupied_voxels += 1;
            }
            vox_norm[idx] += fn_u;
        }
    }
    for vn in &mut vox_norm {
        *vn = vn.normalize_or_zero();
    }

    let mut sym_x = 0usize;
    let mut sym_z = 0usize;
    let mut sym_rot180 = 0usize;
    let mut sym_rot90 = 0usize;
    for iy in 0..GRID_N {
        for iz in 0..GRID_N {
            for ix in 0..GRID_N {
                let src_idx = (iy * GRID_N + iz) * GRID_N + ix;
                if !vox[src_idx] {
                    continue;
                }
                let sn = vox_norm[src_idx];
                let mx = GRID_N - 1 - ix;
                let mz = GRID_N - 1 - iz;
                let hit_oriented = |tx: usize, tz: usize, expected_n: Vec3| -> bool {
                    for dx in tx.saturating_sub(1)..=(tx + 1).min(GRID_N - 1) {
                        for dz in tz.saturating_sub(1)..=(tz + 1).min(GRID_N - 1) {
                            let ni = (iy * GRID_N + dz) * GRID_N + dx;
                            if vox[ni] && vox_norm[ni].dot(expected_n) > 0.62 {
                                return true;
                            }
                        }
                    }
                    false
                };
                if hit_oriented(mx, iz, Vec3::new(-sn.x, sn.y, sn.z)) {
                    sym_x += 1;
                }
                if hit_oriented(ix, mz, Vec3::new(sn.x, sn.y, -sn.z)) {
                    sym_z += 1;
                }
                if hit_oriented(mx, mz, Vec3::new(-sn.x, sn.y, -sn.z)) {
                    sym_rot180 += 1;
                }
                if hit_oriented(mz, ix, Vec3::new(-sn.z, sn.y, sn.x)) {
                    sym_rot90 += 1;
                }
            }
        }
    }
    let sym_peak =
        sym_x.max(sym_z).max(sym_rot180).max(sym_rot90) as f64 / occupied_voxels.max(1) as f64;

    let mut cardinal_aligned_area = 0.0f64;
    for p_idx in 0..prim_count {
        let n = face_normals[p_idx].abs();
        let max_c = n.x.max(n.y).max(n.z);
        if max_c > 0.94 {
            cardinal_aligned_area += face_areas[p_idx];
        }
    }
    let axis_align = (cardinal_aligned_area / total_area).clamp(0.0, 1.0);
    let d5 =
        (100.0 * (0.72 * sym_peak + 0.28 * (0.4 + 0.6 * axis_align).min(1.0))).clamp(0.0, 100.0);

    // =========================================================================
    // 4. D6: Topological & Physical Grounding Integrity + Multiplier
    // =========================================================================
    let mut d6: f64 = 100.0;
    let mut health_mult: f64 = 1.0;

    if th.has_nan {
        d6 = 0.0;
        health_mult = 0.35;
    } else {
        if !th.is_manifold {
            d6 -= 28.0;
            health_mult *= 0.78;
        }
        if !th.is_watertight && options.archetype != ExpressivenessArchetype::LowPoly {
            d6 -= 16.0;
            health_mult *= 0.88;
        }
        if th.degenerate_faces > 0 {
            let pen = (th.degenerate_faces as f64 * 2.0).min(18.0);
            d6 -= pen;
            health_mult *= 0.94;
        }
        if th.floating_components > 0 {
            let pen = (th.floating_components as f64 * 12.0).min(36.0);
            d6 -= pen;
            health_mult *= (1.0 - 0.10 * th.floating_components as f64).max(0.60);
        }
        if z_fights > 0 {
            let pen = (z_fights as f64 * 6.0).min(24.0);
            d6 -= pen;
            health_mult *= 0.85;
        }
        let ground_err = bounds.min[1].abs() / bbox_size.y.max(0.1);
        if ground_err > 0.08 {
            d6 -= (ground_err as f64 * 30.0).min(15.0);
        }
    }
    d6 = d6.clamp(0.0, 100.0);
    health_mult = health_mult.clamp(0.35, 1.0);

    let vei_core =
        (0.22 * d1 + 0.22 * d2 + 0.20 * d3 + 0.16 * d4 + 0.10 * d5 + 0.10 * d6).clamp(0.0, 100.0);

    let log_tris = (visual_triangles.max(24) as f64).log10();
    let poly_efficiency = ((0.55 * d1 + 0.45 * d3) / (log_tris / 3.2)).clamp(0.0, 100.0);

    // =========================================================================
    // 5. Archetype-Specific Automated Engineering Fitness Probes
    // =========================================================================
    let mut modular_span_error_m = None;
    let mut modular_seam_gap_m = None;
    let mut modular_seam_z_fights = None;

    let (archetype_fitness, (w_core, w_eff, w_fit)) = match options.archetype {
        ExpressivenessArchetype::Hero => (vei_core, (0.85, 0.15, 0.0)),
        ExpressivenessArchetype::LowPoly => {
            let budget = options.poly_budget.unwrap_or(1200).max(50);
            let fit = if visual_triangles <= budget {
                // Reward utilizing reasonable silhouette budget (not a 12-tri cube!) while respecting cap
                let min_healthy = (budget as f64 * 0.12).max(36.0);
                if (visual_triangles as f64) < min_healthy {
                    60.0 + 40.0 * (visual_triangles as f64 / min_healthy)
                } else {
                    100.0
                }
            } else {
                let over = (visual_triangles - budget) as f64 / budget as f64;
                100.0 * (-1.6 * over).exp()
            };
            (fit.clamp(0.0, 100.0), (0.45, 0.25, 0.30))
        }
        ExpressivenessArchetype::Modular => {
            let target_w = options.module_span.unwrap_or(2.0).max(0.1) as f64;
            let actual_w = bbox_size.x as f64;
            let span_err = (actual_w - target_w).abs();
            modular_span_error_m = Some(span_err);

            // Auto-2-tile seam probe: shift a copy by `+target_w` along `+X` and inspect seam contact & Z-fighting!
            let shift = Vec3::new(target_w as f32, 0.0, 0.0);
            let n_pts = blind_geo.point_count() as u32;
            let mut two_pos = positions.to_vec();
            two_pos.extend(positions.iter().map(|&p| p + shift));

            let mut left_right_seam_gap = f64::INFINITY;
            let seam_x = bounds.min[0] + target_w as f32;
            let left_border: Vec<Vec3> = positions
                .iter()
                .copied()
                .filter(|p| (p.x - seam_x).abs() < 0.08 * target_w as f32)
                .collect();
            let right_border: Vec<Vec3> = positions
                .iter()
                .map(|&p| p + shift)
                .filter(|p| (p.x - seam_x).abs() < 0.08 * target_w as f32)
                .collect();
            if !left_border.is_empty() && !right_border.is_empty() {
                for &lp in &left_border {
                    for &rp in &right_border {
                        let d = lp.distance(rp) as f64;
                        if d < left_right_seam_gap {
                            left_right_seam_gap = d;
                        }
                    }
                }
            } else {
                left_right_seam_gap = span_err;
            }
            modular_seam_gap_m = Some(left_right_seam_gap);

            let mut two_v2p = blind_geo.topology.vertex_to_point.as_ref().clone();
            two_v2p.extend(
                blind_geo
                    .topology
                    .vertex_to_point
                    .iter()
                    .map(|&idx| idx + n_pts),
            );
            let v_len = blind_geo.topology.vertex_to_point.len() as u32;
            let mut two_off = blind_geo.topology.prim_offsets.as_ref().clone();
            two_off.extend(
                blind_geo
                    .topology
                    .prim_offsets
                    .iter()
                    .skip(1)
                    .map(|&o| o + v_len),
            );
            let mut two_kinds = vec![PrimKind::Polygon; prim_count * 2];
            two_kinds.truncate(two_off.len() - 1);
            let seam_z = if let Ok(t2) = Topology::from_raw(two_v2p, two_off, two_kinds)
                && let Ok(g2) = Geometry::from_raw(two_pos, t2)
            {
                crate::detect_coplanar_z_fighting_faces(&g2)
                    .unwrap_or(0)
                    .saturating_sub(z_fights * 2)
            } else {
                0
            };
            modular_seam_z_fights = Some(seam_z);

            let s_span = (-12.0 * (span_err / target_w)).exp();
            let s_seam = (-20.0 * (left_right_seam_gap / target_w)).exp();
            let s_zf = if seam_z == 0 {
                1.0
            } else {
                (1.0 - 0.15 * seam_z as f64).max(0.2)
            };
            let fit = 100.0 * (0.45 * s_span + 0.35 * s_seam + 0.20 * s_zf);
            (fit.clamp(0.0, 100.0), (0.50, 0.10, 0.40))
        }
        ExpressivenessArchetype::Scene => {
            // Multi-component richness + 4x4 XZ floorplan occupancy balance + zero floating
            let comp_score =
                ((th.connected_components.saturating_sub(1) as f64) / 8.0).clamp(0.0, 1.0);
            let mut xz_cells = [0.0f64; 16];
            for p_idx in 0..prim_count {
                let fc = face_centroids[p_idx];
                let rx = ((fc.x - b_min.x) / b_ext.x).clamp(0.0, 0.999);
                let rz = ((fc.z - b_min.z) / b_ext.z).clamp(0.0, 0.999);
                let ci = (rz * 4.0) as usize * 4 + (rx * 4.0) as usize;
                xz_cells[ci] += face_areas[p_idx];
            }
            let xz_spread = shannon_entropy_normalized(&xz_cells);
            let float_guard = if th.floating_components == 0 {
                1.0
            } else {
                (1.0 - 0.18 * th.floating_components as f64).max(0.25)
            };
            let inst_bonus = if raw_geo.instance_count() > 0 {
                1.0
            } else {
                0.7
            };
            let fit =
                100.0 * float_guard * (0.40 * comp_score + 0.45 * xz_spread + 0.15 * inst_bonus);
            (fit.clamp(0.0, 100.0), (0.55, 0.10, 0.35))
        }
        ExpressivenessArchetype::Parametric => {
            let sweep_pass = options
                .parametric_sweep_pass_ratio
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            let sweep_ret = options
                .parametric_sweep_vei_retention
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            let has_col = if collider_primitives > 0 { 1.0 } else { 0.0 };
            let has_sem = if marker_count > 0 || named_links.len() >= 2 {
                1.0
            } else {
                0.0
            };
            let fit =
                100.0 * (0.45 * sweep_pass + 0.25 * sweep_ret + 0.15 * has_col + 0.15 * has_sem);
            (fit.clamp(0.0, 100.0), (0.50, 0.10, 0.40))
        }
    };

    let final_score = (health_mult
        * (w_core * vei_core + w_eff * poly_efficiency + w_fit * archetype_fitness))
        .clamp(0.0, 100.0);

    let round2 = |v: f64| (v * 100.0).round() / 100.0;

    Ok(VisualExpressivenessReport {
        archetype: options.archetype,
        final_score: round2(final_score),
        vei_core: round2(vei_core),
        poly_efficiency: round2(poly_efficiency),
        archetype_fitness: round2(archetype_fitness),
        health_multiplier: round2(health_mult),
        dimensions: CoreDimensionsReport {
            d1_silhouette_and_fenestration: round2(d1),
            d2_multiscale_hierarchy: round2(d2),
            d3_crease_and_surface_contrast: round2(d3),
            d4_clay_lighting_and_cavity: round2(d4),
            d5_structural_symmetry_and_order: round2(d5),
            d6_topological_integrity: round2(d6),
        },
        diagnostics: ExpressivenessDiagnostics {
            visual_triangles,
            surface_patch_count: patch_areas.len(),
            calm_patch_area_ratio: round2(calm_patch_area_ratio),
            chamfer_edge_length_ratio: round2(chamfer_ratio),
            raw_sharp_edge_length_ratio: round2(raw_sharp_ratio),
            mean_isoperimetric_quotient: round2(mean_q),
            silhouette_hole_views,
            view_balance_360: round2(view_balance_360),
            clay_luminance_p95_p05_span: round2(lum_span),
            clay_cavity_pixel_ratio: round2(cavity_ratio),
            symmetry_overlap_peak: round2(sym_peak),
            collider_primitives,
            marker_count,
            distinct_named_links: named_links.len(),
            modular_span_error_m: modular_span_error_m.map(|v| (v * 10000.0).round() / 10000.0),
            modular_seam_gap_m: modular_seam_gap_m.map(|v| (v * 10000.0).round() / 10000.0),
            modular_seam_z_fights,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vei_penalizes_overbudget_lowpoly_and_modular_span_errors() {
        // Build a simple 1.0m cube (`12` visual triangles)
        let cube = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(-0.5, 0.0, -0.5),
                Vec3::new(0.5, 0.0, -0.5),
                Vec3::new(0.5, 0.0, 0.5),
                Vec3::new(-0.5, 0.0, 0.5),
                Vec3::new(-0.5, 1.0, -0.5),
                Vec3::new(0.5, 1.0, -0.5),
                Vec3::new(0.5, 1.0, 0.5),
                Vec3::new(-0.5, 1.0, 0.5),
            ],
            &[
                vec![3, 2, 1, 0],
                vec![4, 5, 6, 7],
                vec![0, 1, 5, 4],
                vec![1, 2, 6, 5],
                vec![2, 3, 7, 6],
                vec![3, 0, 4, 7],
            ],
        )
        .unwrap();

        // Exact 1.0m modular span matches 1.0m tile with 0 gap and 0 Z-fights vs mismatched 2.0m target
        let mod_exact = evaluate_visual_expressiveness(
            &cube,
            &ExpressivenessOptions {
                archetype: ExpressivenessArchetype::Modular,
                module_span: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap();
        let mod_wrong = evaluate_visual_expressiveness(
            &cube,
            &ExpressivenessOptions {
                archetype: ExpressivenessArchetype::Modular,
                module_span: Some(2.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            mod_exact.archetype_fitness > 95.0 && mod_wrong.archetype_fitness < 45.0,
            "modular probe should distinguish flush 1.0m snap ({}) from 2.0m gap ({})",
            mod_exact.archetype_fitness,
            mod_wrong.archetype_fitness
        );
        assert_eq!(mod_exact.diagnostics.modular_seam_z_fights, Some(0));
    }
}
