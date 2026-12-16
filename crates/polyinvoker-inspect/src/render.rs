use std::fs;
use std::path::Path;

use glam::{Mat3, Vec2, Vec3, Vec4};
use polyinvoker_geo::{Aabb, AttributeColumn, AttributeDomain, Geometry, PrimKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::InspectError;

/// Shading mode for the headless 4-view software rasterizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RenderColorMode {
    #[default]
    Material,
    Clay,
    CdRgb,
    CdA,
    Normal,
    UvChecker,
}

impl RenderColorMode {
    pub fn badge_text(self) -> &'static str {
        match self {
            Self::Material => "MAT",
            Self::Clay => "CLAY",
            Self::CdRgb => "CD_RGB",
            Self::CdA => "CD_A",
            Self::Normal => "NORM",
            Self::UvChecker => "UV",
        }
    }
}

/// Multi-view contact-sheet layout preset for [`render_quad_sheet_png`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RenderViewPreset {
    /// Standard `2x2` architectural/orthographic sheet (`F`, `R`, `T`, `ISO`).
    #[default]
    Quad,
    /// `2x2` `360°` 4-corner isometric turntable (`NE`, `NW`, `SW`, `SE`) eliminating rear/left blind spots in 1 image.
    Turntable,
    /// `3x2` 6-view all-around blueprint (`F`, `B`, `T` over `L`, `R`, `ISO`).
    #[serde(alias = "all_around")]
    Orbit6,
    /// `2x2` multi-mode diagnostic sheet (`ISO CLAY`, `REAR CLAY`, `ISO NORM`, `ISO MAT`/`UV`) in a single render pass.
    #[serde(alias = "clay_ab")]
    Diagnostic,
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// Output resolution in pixels (default `768` -> `384x384` tiles; `orbit6` emits `3x2` tiles at `1.5 * size x size`).
    pub size: u32,
    pub color_mode: RenderColorMode,
    pub view_preset: RenderViewPreset,
    pub outlines: bool,
    pub show_grid: bool,
    /// Optional 3D world-space section/framing box `[min, max]` for close-up inspection (clips occluding geometry outside box).
    pub focus_bounds: Option<Aabb>,
    /// Optional group name whose selected elements' AABB defines the close-up 3D section/framing box.
    pub focus_group: Option<String>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            size: 768,
            color_mode: RenderColorMode::Material,
            view_preset: RenderViewPreset::Quad,
            outlines: true,
            show_grid: true,
            focus_bounds: None,
            focus_group: None,
        }
    }
}

#[derive(Clone, Copy)]
struct RenderTri {
    p: [Vec3; 3],
    n: [Vec3; 3],
    cd: [Vec4; 3],
    uv: [Vec2; 3],
    uv_island: Option<i32>,
    has_uv: bool,
    mat_rgb: Vec3,
    emissive_rgb: Vec3,
    metallic: f32,
    roughness: f32,
    has_cd: bool,
    has_explicit_base_color: bool,
}

#[derive(Clone, Copy)]
struct RenderLine {
    a: Vec3,
    b: Vec3,
    rgb: Vec3,
}

fn material_palette_rgb(name: &str) -> Vec3 {
    let slot = name.trim().to_ascii_lowercase();
    match slot.as_str() {
        "concrete" => Vec3::new(0.67, 0.68, 0.70),
        "concrete_floor" => Vec3::new(0.50, 0.53, 0.57),
        "brick" => Vec3::new(0.74, 0.35, 0.27),
        "plaster" | "white_model" | "white_clay" | "sculpt_clay" | "alabaster" | "gypsum"
        | "porcelain" | "chalk" => Vec3::new(0.84, 0.82, 0.77),
        "tile" => Vec3::new(0.54, 0.71, 0.73),
        "asphalt" => Vec3::new(0.30, 0.32, 0.35),
        "rust" => Vec3::new(0.66, 0.35, 0.21),
        "painted_rust" => Vec3::new(0.28, 0.56, 0.53),
        "bark" => Vec3::new(0.47, 0.31, 0.18),
        "wood" => Vec3::new(0.70, 0.50, 0.28),
        "ground" => Vec3::new(0.42, 0.48, 0.31),
        "glass" => Vec3::new(0.48, 0.81, 0.88),
        "water" => Vec3::new(0.23, 0.52, 0.80),
        "" | "default" => Vec3::new(0.72, 0.74, 0.78),
        other => {
            let mut h: u32 = 2166136261;
            for b in other.bytes() {
                h ^= b as u32;
                h = h.wrapping_mul(16777619);
            }
            let r = 0.35 + ((h & 0xFF) as f32 / 255.0) * 0.45;
            let g = 0.35 + (((h >> 8) & 0xFF) as f32 / 255.0) * 0.45;
            let b = 0.35 + (((h >> 16) & 0xFF) as f32 / 255.0) * 0.45;
            Vec3::new(r, g, b)
        }
    }
}

const MAX_RENDER_INSTANCE_DEPTH: usize = 16;
const MAX_RENDER_TRIS: usize = 2_500_000;
const MAX_RENDER_LINES: usize = 1_500_000;

#[derive(Clone, Copy)]
struct RenderXform {
    offset: Vec3,
    linear: Mat3,
    normal: Mat3,
    tint_rgb: Vec3,
}

fn collect_renderables(
    geo: &Geometry,
    xform: RenderXform,
    depth: usize,
    tris_out: &mut Vec<RenderTri>,
    lines_out: &mut Vec<RenderLine>,
) -> Result<(), InspectError> {
    let world_offset = xform.offset;
    let linear_mat = xform.linear;
    let normal_mat = xform.normal;
    let tint_rgb = xform.tint_rgb;
    if depth > MAX_RENDER_INSTANCE_DEPTH {
        return Err(InspectError::RenderBudgetExceeded(format!(
            "instance nesting exceeds maximum render depth ({MAX_RENDER_INSTANCE_DEPTH})"
        )));
    }
    let positions = geo.positions();
    let vtx_n = geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3);
    let pt_n = geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let prim_n = geo
        .get_attrib(AttributeDomain::Primitive, "N")
        .and_then(AttributeColumn::as_vec3);

    let vtx_cd4 = geo
        .get_attrib(AttributeDomain::Vertex, "Cd")
        .and_then(AttributeColumn::as_vec4);
    let vtx_cd3 = geo
        .get_attrib(AttributeDomain::Vertex, "Cd")
        .and_then(AttributeColumn::as_vec3);
    let pt_cd4 = geo
        .get_attrib(AttributeDomain::Point, "Cd")
        .and_then(AttributeColumn::as_vec4);
    let pt_cd3 = geo
        .get_attrib(AttributeDomain::Point, "Cd")
        .and_then(AttributeColumn::as_vec3);
    let prim_cd4 = geo
        .get_attrib(AttributeDomain::Primitive, "Cd")
        .and_then(AttributeColumn::as_vec4);
    let prim_cd3 = geo
        .get_attrib(AttributeDomain::Primitive, "Cd")
        .and_then(AttributeColumn::as_vec3);

    let has_cd = vtx_cd4.is_some()
        || vtx_cd3.is_some()
        || pt_cd4.is_some()
        || pt_cd3.is_some()
        || prim_cd4.is_some()
        || prim_cd3.is_some();

    let vtx_uv = geo
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(AttributeColumn::as_vec2);
    let pt_uv = geo
        .get_attrib(AttributeDomain::Point, "uv")
        .and_then(AttributeColumn::as_vec2);
    let has_uv = vtx_uv.is_some() || pt_uv.is_some();
    let prim_uv_island = geo
        .get_attrib(AttributeDomain::Primitive, "uv_island")
        .and_then(AttributeColumn::as_i32);

    let mats = geo
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings);
    let prim_bc_col = geo
        .get_attrib(AttributeDomain::Primitive, "base_color")
        .or_else(|| geo.get_attrib(AttributeDomain::Primitive, "material_color"));
    let prim_bc4 = prim_bc_col.and_then(AttributeColumn::as_vec4);
    let prim_bc3 = prim_bc_col.and_then(AttributeColumn::as_vec3);
    let prim_emissive = geo
        .get_attrib(AttributeDomain::Primitive, "emissive")
        .and_then(AttributeColumn::as_vec3);
    let prim_metallic = geo
        .get_attrib(AttributeDomain::Primitive, "metallic")
        .and_then(AttributeColumn::as_f32);
    let prim_roughness = geo
        .get_attrib(AttributeDomain::Primitive, "roughness")
        .and_then(AttributeColumn::as_f32);

    let flip = linear_mat.determinant() < 0.0;

    for prim_idx in 0..geo.prim_count() {
        let range = geo.topology.prim_vertex_range(prim_idx);
        match geo.topology.prim_kind(prim_idx) {
            PrimKind::Polygon => {
                if range.len() < 3 {
                    continue;
                }
                let explicit_rgb = prim_bc4
                    .and_then(|v| v.get(prim_idx).copied())
                    .filter(|c| {
                        c.is_finite() && (c.w > 1e-6 || c.truncate().length_squared() > 1e-8)
                    })
                    .map(|c| c.truncate().clamp(Vec3::ZERO, Vec3::ONE))
                    .or_else(|| {
                        prim_bc3
                            .and_then(|v| v.get(prim_idx).copied())
                            .filter(|c| c.is_finite() && c.length_squared() > 1e-8)
                            .map(|c| c.clamp(Vec3::ZERO, Vec3::ONE))
                    });
                let has_explicit_base_color = explicit_rgb.is_some();
                let mat_rgb = explicit_rgb.unwrap_or_else(|| {
                    mats.and_then(|m| m.get(prim_idx))
                        .map_or_else(|| material_palette_rgb(""), |s| material_palette_rgb(s))
                }) * tint_rgb;
                let emissive_rgb = prim_emissive
                    .and_then(|v| v.get(prim_idx).copied())
                    .filter(|c| c.is_finite() && c.length_squared() > 1e-8)
                    .map(|c| c.clamp(Vec3::ZERO, Vec3::splat(4.0)))
                    .unwrap_or(Vec3::ZERO);
                let metallic = prim_metallic
                    .and_then(|v| v.get(prim_idx).copied())
                    .filter(|v| v.is_finite())
                    .map_or(0.0, |v| v.clamp(0.0, 1.0));
                let roughness = prim_roughness
                    .and_then(|v| v.get(prim_idx).copied())
                    .filter(|v| v.is_finite())
                    .map_or(0.85, |v| v.clamp(0.04, 1.0));

                let v0 = range.start;
                for k in 1..(range.len() - 1) {
                    let (v1, v2) = if flip {
                        (range.start + k + 1, range.start + k)
                    } else {
                        (range.start + k, range.start + k + 1)
                    };
                    let vs = [v0, v1, v2];
                    let pts = vs.map(|v| geo.topology.vertex_to_point[v] as usize);
                    let wp = pts.map(|pt| world_offset + linear_mat * positions[pt]);
                    let face_n = (wp[1] - wp[0]).cross(wp[2] - wp[0]).normalize_or_zero();

                    let wn = [0, 1, 2].map(|c| {
                        let v_idx = vs[c];
                        let pt_idx = pts[c];
                        let local_n = if let Some(vn) = vtx_n {
                            vn[v_idx]
                        } else if let Some(pn) = pt_n {
                            pn[pt_idx]
                        } else if let Some(prn) = prim_n {
                            prn[prim_idx]
                        } else {
                            return if face_n == Vec3::ZERO {
                                Vec3::Y
                            } else {
                                face_n
                            };
                        };
                        let tn = (normal_mat * local_n).normalize_or_zero();
                        if tn == Vec3::ZERO {
                            if face_n == Vec3::ZERO {
                                Vec3::Y
                            } else {
                                face_n
                            }
                        } else {
                            tn
                        }
                    });

                    let wcd = [0, 1, 2].map(|c| {
                        let v_idx = vs[c];
                        let pt_idx = pts[c];
                        let raw_cd = if let Some(c4) = vtx_cd4 {
                            c4[v_idx]
                        } else if let Some(c3) = vtx_cd3 {
                            c3[v_idx].extend(0.0)
                        } else if let Some(c4) = pt_cd4 {
                            c4[pt_idx]
                        } else if let Some(c3) = pt_cd3 {
                            c3[pt_idx].extend(0.0)
                        } else if let Some(c4) = prim_cd4 {
                            c4[prim_idx]
                        } else if let Some(c3) = prim_cd3 {
                            c3[prim_idx].extend(0.0)
                        } else {
                            Vec4::ZERO
                        };
                        Vec4::new(
                            raw_cd.x * tint_rgb.x,
                            raw_cd.y * tint_rgb.y,
                            raw_cd.z * tint_rgb.z,
                            raw_cd.w,
                        )
                    });

                    let wuv = [0, 1, 2].map(|c| {
                        if let Some(vuv) = vtx_uv {
                            vuv[vs[c]]
                        } else if let Some(puv) = pt_uv {
                            puv[pts[c]]
                        } else {
                            Vec2::ZERO
                        }
                    });
                    let uv_island = prim_uv_island
                        .and_then(|col| col.get(prim_idx).copied())
                        .filter(|&id| id >= 0);

                    let tri_has_cd = has_cd
                        && wcd
                            .iter()
                            .any(|c| c.w > 1e-4 || c.truncate().length_squared() > 1e-6);
                    if tris_out.len() >= MAX_RENDER_TRIS {
                        return Err(InspectError::RenderBudgetExceeded(format!(
                            "expanded renderable triangle count exceeds safety cap ({MAX_RENDER_TRIS})"
                        )));
                    }
                    tris_out.push(RenderTri {
                        p: wp,
                        n: wn,
                        cd: wcd,
                        uv: wuv,
                        uv_island,
                        has_uv,
                        mat_rgb,
                        emissive_rgb,
                        metallic,
                        roughness,
                        has_cd: tri_has_cd,
                        has_explicit_base_color,
                    });
                }
            }
            PrimKind::Polyline { closed } => {
                if range.len() < 2 {
                    continue;
                }
                let line_rgb = Vec3::new(0.92, 0.72, 0.30);
                let pts: Vec<Vec3> = range
                    .map(|v| {
                        let pt = geo.topology.vertex_to_point[v] as usize;
                        world_offset + linear_mat * positions[pt]
                    })
                    .collect();
                for w in pts.windows(2) {
                    if lines_out.len() >= MAX_RENDER_LINES {
                        return Err(InspectError::RenderBudgetExceeded(format!(
                            "expanded renderable line count exceeds safety cap ({MAX_RENDER_LINES})"
                        )));
                    }
                    lines_out.push(RenderLine {
                        a: w[0],
                        b: w[1],
                        rgb: line_rgb,
                    });
                }
                if closed {
                    if lines_out.len() >= MAX_RENDER_LINES {
                        return Err(InspectError::RenderBudgetExceeded(format!(
                            "expanded renderable line count exceeds safety cap ({MAX_RENDER_LINES})"
                        )));
                    }
                    lines_out.push(RenderLine {
                        a: *pts.last().unwrap(),
                        b: pts[0],
                        rgb: line_rgb,
                    });
                }
            }
            PrimKind::Instance { .. } => {
                if let Some((asset_id, t, r, s)) = geo.instance_trs(prim_idx)
                    && let Some(proto) = geo.prototypes.get(asset_id as usize)
                {
                    let inst_linear = linear_mat * (Mat3::from_quat(r) * Mat3::from_diagonal(s));
                    let det = inst_linear.determinant();
                    let inst_normal_mat = if det.abs() > 1e-10 {
                        inst_linear.inverse().transpose()
                    } else {
                        inst_linear
                    };
                    let inst_offset = world_offset + linear_mat * t;
                    let local_tint = geo
                        .get_attrib(AttributeDomain::Point, "instance_tint")
                        .and_then(AttributeColumn::as_vec4)
                        .and_then(|ts| {
                            geo.topology
                                .prim_points(prim_idx)
                                .first()
                                .and_then(|&pt| ts.get(pt as usize))
                                .map(|c| c.truncate())
                        })
                        .unwrap_or(Vec3::ONE);
                    collect_renderables(
                        proto,
                        RenderXform {
                            offset: inst_offset,
                            linear: inst_linear,
                            normal: inst_normal_mat,
                            tint_rgb: tint_rgb * local_tint,
                        },
                        depth + 1,
                        tris_out,
                        lines_out,
                    )?;
                }
            }
        }
    }

    // Emit high-visibility 3D diamond/axis crosshair gizmos for gameplay empty markers (`@marker`)
    if let Some(marker_names) = geo
        .get_attrib(AttributeDomain::Point, "marker")
        .and_then(AttributeColumn::as_strings)
    {
        let orients = geo
            .get_attrib(AttributeDomain::Point, "orient")
            .and_then(AttributeColumn::as_quat);
        let arm = geo
            .compute_bounds()
            .map(|b| (b.size_vec().max_element() * 0.024).clamp(0.08, 0.45))
            .unwrap_or(0.18);
        let cyan = Vec3::new(0.20, 0.92, 0.96);
        let coral = Vec3::new(1.0, 0.40, 0.52);

        for (pt_idx, mname) in marker_names.iter().enumerate() {
            if mname.trim().is_empty() || pt_idx >= positions.len() {
                continue;
            }
            let c = world_offset + linear_mat * positions[pt_idx];
            let q = orients.map_or(glam::Quat::IDENTITY, |qs| {
                polyinvoker_geo::normalize_quat_safe(qs[pt_idx])
            });
            let ax = linear_mat * (q * Vec3::X) * arm;
            let ay = linear_mat * (q * Vec3::Y) * arm;
            let az = linear_mat * (q * Vec3::Z) * arm;

            // Diamond ring + positive Y stem in cyan; negative Y probe axis in coral (shows wall-inward -Y)
            for (a, b, rgb) in [
                (c - ax, c + ax, cyan),
                (c - az, c + az, cyan),
                (c, c + ay, cyan),
                (c, c - ay * 1.35, coral),
                (c + ax, c + az, cyan),
                (c + az, c - ax, cyan),
                (c - ax, c - az, cyan),
                (c - az, c + ax, cyan),
            ] {
                if lines_out.len() >= MAX_RENDER_LINES {
                    return Err(InspectError::RenderBudgetExceeded(format!(
                        "expanded renderable line count exceeds safety cap ({MAX_RENDER_LINES})"
                    )));
                }
                lines_out.push(RenderLine { a, b, rgb });
            }
        }
    }
    Ok(())
}

struct ViewBasis {
    label: &'static str,
    right: Vec3,
    up: Vec3,
    forward_towards_cam: Vec3,
    is_ortho_axis: bool,
    mode_override: Option<RenderColorMode>,
}

fn make_iso_basis(
    label: &'static str,
    dir: Vec3,
    mode_override: Option<RenderColorMode>,
) -> ViewBasis {
    let fwd = dir.normalize();
    let right = Vec3::Y.cross(fwd).normalize();
    let up = fwd.cross(right).normalize();
    ViewBasis {
        label,
        right,
        up,
        forward_towards_cam: fwd,
        is_ortho_axis: false,
        mode_override,
    }
}

fn build_views_for_preset(
    preset: RenderViewPreset,
    base_mode: RenderColorMode,
) -> (usize, usize, Vec<ViewBasis>) {
    match preset {
        RenderViewPreset::Quad => (
            2,
            2,
            vec![
                ViewBasis {
                    label: "F",
                    right: Vec3::X,
                    up: Vec3::Y,
                    forward_towards_cam: Vec3::Z,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                ViewBasis {
                    label: "R",
                    right: Vec3::NEG_Z,
                    up: Vec3::Y,
                    forward_towards_cam: Vec3::X,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                ViewBasis {
                    label: "T",
                    right: Vec3::X,
                    up: Vec3::NEG_Z,
                    forward_towards_cam: Vec3::Y,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                make_iso_basis("ISO", Vec3::new(1.0, 0.76, 1.0), None),
            ],
        ),
        RenderViewPreset::Turntable => (
            2,
            2,
            vec![
                make_iso_basis("NE", Vec3::new(1.0, 0.70, 1.0), None),
                make_iso_basis("NW", Vec3::new(-1.0, 0.70, 1.0), None),
                make_iso_basis("SW", Vec3::new(-1.0, 0.70, -1.0), None),
                make_iso_basis("SE", Vec3::new(1.0, 0.70, -1.0), None),
            ],
        ),
        RenderViewPreset::Orbit6 => (
            3,
            2,
            vec![
                ViewBasis {
                    label: "F",
                    right: Vec3::X,
                    up: Vec3::Y,
                    forward_towards_cam: Vec3::Z,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                ViewBasis {
                    label: "B",
                    right: Vec3::NEG_X,
                    up: Vec3::Y,
                    forward_towards_cam: Vec3::NEG_Z,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                ViewBasis {
                    label: "T",
                    right: Vec3::X,
                    up: Vec3::NEG_Z,
                    forward_towards_cam: Vec3::Y,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                ViewBasis {
                    label: "L",
                    right: Vec3::Z,
                    up: Vec3::Y,
                    forward_towards_cam: Vec3::NEG_X,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                ViewBasis {
                    label: "R",
                    right: Vec3::NEG_Z,
                    up: Vec3::Y,
                    forward_towards_cam: Vec3::X,
                    is_ortho_axis: true,
                    mode_override: None,
                },
                make_iso_basis("ISO", Vec3::new(1.0, 0.76, 1.0), None),
            ],
        ),
        RenderViewPreset::Diagnostic => {
            let fourth_mode = if base_mode == RenderColorMode::UvChecker {
                RenderColorMode::UvChecker
            } else {
                RenderColorMode::Material
            };
            (
                2,
                2,
                vec![
                    make_iso_basis(
                        "ISO",
                        Vec3::new(1.0, 0.74, 1.0),
                        Some(RenderColorMode::Clay),
                    ),
                    make_iso_basis(
                        "REAR",
                        Vec3::new(-0.92, 0.66, -1.0),
                        Some(RenderColorMode::Clay),
                    ),
                    make_iso_basis(
                        "ISO",
                        Vec3::new(1.0, 0.74, 1.0),
                        Some(RenderColorMode::Normal),
                    ),
                    make_iso_basis("ISO", Vec3::new(1.0, 0.74, 1.0), Some(fourth_mode)),
                ],
            )
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PixelSample {
    pub(crate) rgb: [u8; 3],
    pub(crate) depth: f32,
    pub(crate) normal: Vec3,
    pub(crate) view_normal: Vec3,
    pub(crate) hit: bool,
}

const SHADOW_MAP_RES: usize = 512;

struct KeyLightShadowMap {
    key_dir: Vec3,
    right: Vec3,
    up: Vec3,
    center_2d: Vec2,
    half_span: f32,
    span: f32,
    z_min: f32,
    z_span: f32,
    depth: Vec<f32>,
}

impl KeyLightShadowMap {
    fn build(tris: &[RenderTri], bounds: Option<Aabb>, clip_box: Option<Aabb>) -> Option<Self> {
        let b = bounds.filter(Aabb::is_finite)?;
        if tris.is_empty() {
            return None;
        }
        let key_dir = Vec3::new(0.52, 0.76, 0.39).normalize();
        let right = Vec3::Y.cross(key_dir).normalize();
        let up = key_dir.cross(right).normalize();

        let mut lo = b.min_vec();
        let mut hi = b.max_vec();
        let pad_xz = (b.size_vec().max_element() * 0.55).max(0.15);
        lo.x -= pad_xz;
        hi.x += pad_xz;
        lo.z -= pad_xz;
        hi.z += pad_xz;
        lo.y = lo.y.min(0.0) - 0.05;

        let mut smin = Vec3::splat(f32::INFINITY);
        let mut smax = Vec3::splat(f32::NEG_INFINITY);
        for cx in [lo.x, hi.x] {
            for cy in [lo.y, hi.y] {
                for cz in [lo.z, hi.z] {
                    let wp = Vec3::new(cx, cy, cz);
                    let sp = Vec3::new(wp.dot(right), wp.dot(up), wp.dot(key_dir));
                    smin = smin.min(sp);
                    smax = smax.max(sp);
                }
            }
        }
        let center_2d = Vec2::new(0.5 * (smin.x + smax.x), 0.5 * (smin.y + smax.y));
        let span = (smax.x - smin.x).max(smax.y - smin.y).max(1e-3) * 1.06;
        let half_span = span * 0.5;
        let z_min = smin.z;
        let z_span = (smax.z - smin.z).max(1e-3);
        if !span.is_finite() || !center_2d.is_finite() {
            return None;
        }

        let mut depth = vec![f32::NEG_INFINITY; SHADOW_MAP_RES * SHADOW_MAP_RES];
        let project = |wp: Vec3| -> Vec3 {
            let lx = wp.dot(right);
            let ly = wp.dot(up);
            let lz = (wp.dot(key_dir) - z_min) / z_span;
            let px = ((lx - (center_2d.x - half_span)) / span) * SHADOW_MAP_RES as f32;
            let py = (1.0 - (ly - (center_2d.y - half_span)) / span) * SHADOW_MAP_RES as f32;
            Vec3::new(px, py, lz)
        };

        for tri in tris {
            if let Some(cb) = &clip_box {
                let tri_min = tri.p[0].min(tri.p[1]).min(tri.p[2]);
                let tri_max = tri.p[0].max(tri.p[1]).max(tri.p[2]);
                let cmin = cb.min_vec();
                let cmax = cb.max_vec();
                if tri_max.x < cmin.x
                    || tri_min.x > cmax.x
                    || tri_max.y < cmin.y
                    || tri_min.y > cmax.y
                    || tri_max.z < cmin.z
                    || tri_min.z > cmax.z
                {
                    continue;
                }
            }
            let s0 = project(tri.p[0]);
            let s1 = project(tri.p[1]);
            let s2 = project(tri.p[2]);
            let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as usize;
            let max_x =
                s0.x.max(s1.x)
                    .max(s2.x)
                    .ceil()
                    .min((SHADOW_MAP_RES - 1) as f32)
                    .max(0.0) as usize;
            let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as usize;
            let max_y =
                s0.y.max(s1.y)
                    .max(s2.y)
                    .ceil()
                    .min((SHADOW_MAP_RES - 1) as f32)
                    .max(0.0) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let area2 = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
            if area2.abs() < 1e-5 {
                continue;
            }
            let inv_area2 = 1.0 / area2;
            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = ((s1.x - fx) * (s2.y - fy) - (s1.y - fy) * (s2.x - fx)) * inv_area2;
                    let w1 = ((s2.x - fx) * (s0.y - fy) - (s2.y - fy) * (s0.x - fx)) * inv_area2;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                        continue;
                    }
                    if let Some(cb) = &clip_box {
                        let wp = tri.p[0] * w0 + tri.p[1] * w1 + tri.p[2] * w2;
                        if !cb.contains(wp) {
                            continue;
                        }
                    }
                    let lz = s0.z * w0 + s1.z * w1 + s2.z * w2;
                    let slot = &mut depth[py * SHADOW_MAP_RES + px];
                    if lz > *slot {
                        *slot = lz;
                    }
                }
            }
        }

        Some(Self {
            key_dir,
            right,
            up,
            center_2d,
            half_span,
            span,
            z_min,
            z_span,
            depth,
        })
    }

    fn sample(&self, wp: Vec3, world_n: Vec3) -> f32 {
        let raw_ndotl = world_n.dot(self.key_dir);
        if raw_ndotl <= 0.001 {
            return 0.0;
        }
        let ndotl = raw_ndotl.clamp(0.0, 1.0);
        let wp_biased = wp + world_n * (self.span * (0.0028 + 0.0055 * (1.0 - ndotl)));
        let lx = wp_biased.dot(self.right);
        let ly = wp_biased.dot(self.up);
        let lz = (wp_biased.dot(self.key_dir) - self.z_min) / self.z_span;
        let px = ((lx - (self.center_2d.x - self.half_span)) / self.span) * SHADOW_MAP_RES as f32;
        let py =
            (1.0 - (ly - (self.center_2d.y - self.half_span)) / self.span) * SHADOW_MAP_RES as f32;
        if px < 1.0
            || py < 1.0
            || px >= (SHADOW_MAP_RES - 1) as f32
            || py >= (SHADOW_MAP_RES - 1) as f32
        {
            return 1.0;
        }
        let bias = 0.0038 + 0.0075 * (1.0 - ndotl);
        const OFFSETS: [(f32, f32); 5] = [
            (0.0, 0.0),
            (-0.85, -0.35),
            (0.85, 0.35),
            (-0.35, 0.85),
            (0.35, -0.85),
        ];
        let mut lit = 0.0f32;
        for &(ox, oy) in &OFFSETS {
            let sx = (px + ox).floor().clamp(0.0, (SHADOW_MAP_RES - 1) as f32) as usize;
            let sy = (py + oy).floor().clamp(0.0, (SHADOW_MAP_RES - 1) as f32) as usize;
            let occ_z = self.depth[sy * SHADOW_MAP_RES + sx];
            if lz + bias >= occ_z {
                lit += 1.0;
            }
        }
        lit * 0.2
    }
}

fn srgb_u8(linear_or_val: Vec3) -> [u8; 3] {
    let c = linear_or_val.clamp(Vec3::ZERO, Vec3::ONE);
    [
        (c.x * 255.0).round() as u8,
        (c.y * 255.0).round() as u8,
        (c.z * 255.0).round() as u8,
    ]
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    static LUT: std::sync::OnceLock<[f32; 4097]> = std::sync::OnceLock::new();
    let table = LUT.get_or_init(|| {
        let mut arr = [0.0f32; 4097];
        for (i, slot) in arr.iter_mut().enumerate() {
            let x = i as f32 / 4096.0;
            *slot = if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * libm::powf(x, 1.0 / 2.4) - 0.055
            };
        }
        arr
    });
    let idx = (c.clamp(0.0, 1.0) * 4096.0 + 0.5) as usize;
    table[idx.min(4096)]
}

fn linear_to_srgb_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        linear_to_srgb_channel(v.x),
        linear_to_srgb_channel(v.y),
        linear_to_srgb_channel(v.z),
    )
}

fn island_pastel_tint(island_id: i32) -> Vec3 {
    let h = (island_id as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(0x9E37_79B9);
    let hue = ((h % 360) as f32) / 60.0;
    let c = 0.42f32;
    let x = c * (1.0 - (hue % 2.0 - 1.0).abs());
    let (r1, g1, b1) = match hue as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = 0.56f32;
    Vec3::new(r1 + m, g1 + m, b1 + m)
}

#[allow(clippy::too_many_arguments)]
fn shade_fragment(
    world_n: Vec3,
    view_dir: Vec3,
    key_shadow: f32,
    cd: Vec4,
    uv: Vec2,
    uv_island: Option<i32>,
    has_uv: bool,
    screen_xy: [usize; 2],
    mat_rgb: Vec3,
    emissive_rgb: Vec3,
    metallic: f32,
    roughness: f32,
    has_cd: bool,
    has_explicit_base_color: bool,
    mode: RenderColorMode,
) -> Vec3 {
    let n = world_n;
    let v = view_dir;
    const KEY_DIR: Vec3 = Vec3::new(0.51946247, 0.75921434, 0.38959685);
    const FILL_DIR: Vec3 = Vec3::new(-0.7690837, 0.3101144, -0.5582059);
    const RIM_DIR: Vec3 = Vec3::new(-0.24002741, 0.34003884, -0.9095156);
    let key_dir = KEY_DIR;
    let fill_dir = FILL_DIR;
    let rim_dir = RIM_DIR;
    let raw_key = n.dot(key_dir).max(0.0);
    let shadowed_key = raw_key * (0.16 + 0.84 * key_shadow);
    let fill = n.dot(fill_dir).max(0.0);
    let hemi = 0.26 + 0.12 * (n.y * 0.5 + 0.5);
    let lighting = (hemi + 0.62 * shadowed_key + 0.20 * fill).clamp(0.15, 1.15);

    match mode {
        RenderColorMode::Clay => {
            // Sculptor museum warm plaster: zero @Cd / @material camouflage, pure form & shadow contrast
            let plaster = Vec3::new(0.77, 0.75, 0.71);
            let sky_hemi =
                Vec3::new(0.24, 0.26, 0.30).lerp(Vec3::new(0.38, 0.40, 0.43), n.y * 0.5 + 0.5);
            let ground_bounce = Vec3::new(0.11, 0.095, 0.08) * (0.5 - 0.5 * n.y).max(0.0);
            let key_term = Vec3::new(1.03, 0.99, 0.94) * (0.68 * shadowed_key);
            let fill_term = Vec3::new(0.84, 0.91, 1.0) * (0.21 * fill);
            let rim_term = Vec3::new(0.90, 0.94, 1.0) * (0.12 * n.dot(rim_dir).max(0.0));

            let h_key = (key_dir + v).normalize_or_zero();
            let sheen = if raw_key > 0.0 {
                libm::powf(n.dot(h_key).max(0.0), 22.0) * 0.075 * key_shadow
            } else {
                0.0
            };
            let ndotv = n.dot(v).clamp(0.0, 1.0);
            let fresnel = libm::powf(1.0 - ndotv, 3.5) * 0.07;

            let lit = plaster * (sky_hemi + ground_bounce + key_term + fill_term + rim_term)
                + Vec3::splat(sheen + fresnel);
            lit.clamp(Vec3::ZERO, Vec3::ONE)
        }
        RenderColorMode::Material => {
            // Follow glTF 2.0 COLOR_0 / baseColorFactor convention (matching `glb.rs` and `polyi serve`):
            // - When `@Cd` is present and `@base_color` is omitted, `@Cd.rgb` (linear -> sRGB) IS the vertex albedo.
            // - When both `@base_color` and `@Cd` are set, multiply `base_color * @Cd.rgb`.
            // - When `@Cd` is absent, use explicit `@base_color` or the material-slot palette color.
            let albedo = if has_cd {
                let cd_srgb = linear_to_srgb_vec3(cd.truncate());
                if has_explicit_base_color {
                    mat_rgb * cd_srgb
                } else {
                    cd_srgb
                }
            } else {
                mat_rgb
            };
            let m = metallic.clamp(0.0, 1.0);
            let r = roughness.clamp(0.04, 1.0);
            let smoothness = 1.0 - r;
            let shininess = 4.0 + 92.0 * smoothness * smoothness;

            let h_key = (key_dir + v).normalize_or_zero();
            let h_fill = (fill_dir + v).normalize_or_zero();
            let spec_key = if raw_key > 0.0 {
                libm::powf(n.dot(h_key).max(0.0), shininess) * key_shadow
            } else {
                0.0
            };
            let spec_fill = if fill > 0.0 {
                libm::powf(n.dot(h_fill).max(0.0), shininess * 0.5)
            } else {
                0.0
            };

            let ndotv = n.dot(v).clamp(0.0, 1.0);
            let fresnel_pow = libm::powf(1.0 - ndotv, 5.0);
            let f0 = Vec3::splat(0.04).lerp(albedo, m);
            let fresnel = f0 + (Vec3::ONE - f0) * fresnel_pow;

            let spec_strength = (0.14 + 0.86 * smoothness * smoothness) * (0.35 + 0.65 * m);
            let spec_tint = Vec3::ONE.lerp(albedo * 1.15 + Vec3::splat(0.12), m);
            let spec_color = spec_tint * (spec_key * 0.95 + spec_fill * 0.30) * spec_strength;

            let env_hemi =
                Vec3::new(0.72, 0.78, 0.88).lerp(Vec3::new(1.0, 0.96, 0.90), n.y * 0.5 + 0.5);
            let rim_spec = fresnel
                * env_hemi
                * (0.10 + 0.42 * smoothness)
                * (0.15 + 0.85 * m)
                * (0.20 + 0.80 * fresnel_pow);

            let diffuse_scale = 1.0 - 0.38 * m;
            let lit = albedo * lighting * diffuse_scale + spec_color + rim_spec;
            let glow = if emissive_rgb.length_squared() > 1e-8 {
                linear_to_srgb_vec3(emissive_rgb.clamp(Vec3::ZERO, Vec3::ONE)) * 0.85
            } else {
                Vec3::ZERO
            };
            (lit + glow).clamp(Vec3::ZERO, Vec3::ONE)
        }
        RenderColorMode::CdRgb => {
            let raw = Vec3::new(cd.x, cd.y, cd.z).clamp(Vec3::ZERO, Vec3::ONE);
            // Keep faint shape shading when Cd.rgb is dark (0,0,0) so geometry silhouette & faces remain legible
            let base_floor = Vec3::splat(0.11) * lighting;
            (base_floor + raw * (0.78 + 0.22 * lighting)).clamp(Vec3::ZERO, Vec3::ONE)
        }
        RenderColorMode::CdA => {
            let a = cd.w.clamp(0.0, 1.0);
            let cold = Vec3::new(0.16, 0.19, 0.26);
            let moss = Vec3::new(0.22, 0.88, 0.36);
            (cold.lerp(moss, a) * (0.72 + 0.28 * lighting)).clamp(Vec3::ZERO, Vec3::ONE)
        }
        RenderColorMode::Normal => (n * 0.5 + Vec3::splat(0.5)).clamp(Vec3::ZERO, Vec3::ONE),
        RenderColorMode::UvChecker => {
            let form_light =
                (0.52 + 0.48 * (hemi + 0.55 * raw_key + 0.18 * fill)).clamp(0.42, 1.08);
            if !has_uv {
                let chk = (screen_xy[0] / 8 + screen_xy[1] / 8).is_multiple_of(2);
                let base = if chk {
                    Vec3::new(0.48, 0.08, 0.38)
                } else {
                    Vec3::new(0.15, 0.03, 0.13)
                };
                return (base * form_light).clamp(Vec3::ZERO, Vec3::ONE);
            }

            let u = uv.x;
            let v = uv.y;
            let oob = !u.is_finite()
                || !v.is_finite()
                || u < -1e-4
                || u > 1.0001
                || v < -1e-4
                || v > 1.0001;
            let su = if u.is_finite() { u } else { 0.0 };
            let sv = if v.is_finite() { v } else { 0.0 };
            let cells = 16.0f32;
            let cu = (su * cells).floor() as i32;
            let cv = (sv * cells).floor() as i32;
            let is_light = (cu + cv).rem_euclid(2) == 0;
            let mut col = if is_light {
                Vec3::new(0.88, 0.89, 0.91)
            } else {
                Vec3::new(0.30, 0.33, 0.38)
            };

            if let Some(isl) = uv_island {
                let pastel = island_pastel_tint(isl);
                col = col.lerp(col * pastel * 1.15, 0.58);
            }

            let fu = (su * cells).rem_euclid(1.0);
            let fv = (sv * cells).rem_euclid(1.0);
            let minor_line = fu < 0.055 || fu > 0.945 || fv < 0.055 || fv > 0.945;
            let mu = (su * 4.0).rem_euclid(1.0);
            let mv = (sv * 4.0).rem_euclid(1.0);
            let major_line = mu < 0.025 || mu > 0.975 || mv < 0.025 || mv > 0.975;
            if major_line {
                col = col * 0.42 + Vec3::new(0.05, 0.07, 0.10);
            } else if minor_line {
                col *= 0.74;
            }

            if oob {
                col = col.lerp(Vec3::new(0.96, 0.30, 0.12), 0.58);
            }
            (col * form_light).clamp(Vec3::ZERO, Vec3::ONE)
        }
    }
}

fn choose_grid_step(world_span: f32) -> f32 {
    let raw = (world_span / 8.0).max(0.05);
    let pow10 = 10.0_f32.powf(raw.log10().floor());
    let norm = raw / pow10;
    if norm < 2.0 {
        pow10
    } else if norm < 5.0 {
        2.0 * pow10
    } else {
        5.0 * pow10
    }
}

#[allow(clippy::too_many_arguments)]
fn render_tile(
    tile_size: [usize; 2],
    view: &ViewBasis,
    tris: &[RenderTri],
    lines: &[RenderLine],
    bounds: Option<Aabb>,
    clip_box: Option<Aabb>,
    shadow_map: Option<&KeyLightShadowMap>,
    options: &RenderOptions,
) -> Vec<PixelSample> {
    let [tile_w, tile_h] = tile_size;
    let tile_mode = view.mode_override.unwrap_or(options.color_mode);
    let bg = if tile_mode == RenderColorMode::Clay {
        [28u8, 31, 37]
    } else {
        [24u8, 27, 34]
    };
    let is_focused = clip_box.is_some();
    let mut buf = vec![
        PixelSample {
            rgb: bg,
            depth: f32::NEG_INFINITY,
            normal: Vec3::ZERO,
            view_normal: Vec3::ZERO,
            hit: false,
        };
        tile_w * tile_h
    ];

    let Some(b) = bounds.filter(Aabb::is_finite) else {
        draw_hud(&mut buf, tile_w, tile_h, view.label, tile_mode, is_focused);
        return buf;
    };

    // Project the 8 world AABB corners into view space to auto-frame with 12% margin!
    let lo = b.min_vec();
    let hi = b.max_vec();
    let mut vmin = Vec3::splat(f32::INFINITY);
    let mut vmax = Vec3::splat(f32::NEG_INFINITY);
    for cx in [lo.x, hi.x] {
        for cy in [lo.y, hi.y] {
            for cz in [lo.z, hi.z] {
                let wp = Vec3::new(cx, cy, cz);
                let vp = Vec3::new(
                    wp.dot(view.right),
                    wp.dot(view.up),
                    wp.dot(view.forward_towards_cam),
                );
                vmin = vmin.min(vp);
                vmax = vmax.max(vp);
            }
        }
    }

    let center_2d = Vec2::new(vmin.x * 0.5 + vmax.x * 0.5, vmin.y * 0.5 + vmax.y * 0.5);
    let span_x = (vmax.x - vmin.x).max(1e-3);
    let span_y = (vmax.y - vmin.y).max(1e-3);
    let span = span_x.max(span_y) * 1.18;
    if !span.is_finite() || !center_2d.is_finite() {
        draw_hud(&mut buf, tile_w, tile_h, view.label, tile_mode, is_focused);
        return buf;
    }
    let half_span = span * 0.5;
    let z_min = vmin.z;
    let z_span = (vmax.z - vmin.z).max(1e-3);

    // Draw background metric reference grid in orthographic F / R / T views
    if options.show_grid && view.is_ortho_axis {
        let step = choose_grid_step(span);
        let x_start = ((center_2d.x - half_span) / step).floor() as i32;
        let x_end = ((center_2d.x + half_span) / step).ceil() as i32;
        for gx in x_start..=x_end {
            let wx = gx as f32 * step;
            let sx = (((wx - (center_2d.x - half_span)) / span) * tile_w as f32).round() as i32;
            if sx >= 0 && (sx as usize) < tile_w {
                let col = if gx == 0 { [50, 58, 74] } else { [32, 36, 46] };
                for y in 0..tile_h {
                    buf[y * tile_w + sx as usize].rgb = col;
                }
            }
        }
        let y_start = ((center_2d.y - half_span) / step).floor() as i32;
        let y_end = ((center_2d.y + half_span) / step).ceil() as i32;
        for gy in y_start..=y_end {
            let wy = gy as f32 * step;
            let sy =
                ((1.0 - (wy - (center_2d.y - half_span)) / span) * tile_h as f32).round() as i32;
            if sy >= 0 && (sy as usize) < tile_h {
                let col = if gy == 0 { [50, 58, 74] } else { [32, 36, 46] };
                for x in 0..tile_w {
                    buf[sy as usize * tile_w + x].rgb = col;
                }
            }
        }
    }

    let project_pt = |wp: Vec3| -> Vec3 {
        let vx = wp.dot(view.right);
        let vy = wp.dot(view.up);
        let vz = (wp.dot(view.forward_towards_cam) - z_min) / z_span;
        let px = ((vx - (center_2d.x - half_span)) / span) * tile_w as f32;
        let py = (1.0 - (vy - (center_2d.y - half_span)) / span) * tile_h as f32;
        Vec3::new(px, py, vz)
    };

    // Pass 1: Compact Visibility Z-Buffer (deferred shading eliminates 4x-8x wasted shadow/shading overdraw!)
    #[derive(Clone, Copy)]
    struct VisPixel {
        depth: f32,
        tri_idx: u32,
        w0: f32,
        w1: f32,
    }
    let mut vis_buf = vec![
        VisPixel {
            depth: f32::NEG_INFINITY,
            tri_idx: u32::MAX,
            w0: 0.0,
            w1: 0.0,
        };
        tile_w * tile_h
    ];

    for (t_idx, tri) in tris.iter().enumerate() {
        if let Some(cb) = &clip_box {
            let tri_min = tri.p[0].min(tri.p[1]).min(tri.p[2]);
            let tri_max = tri.p[0].max(tri.p[1]).max(tri.p[2]);
            let cmin = cb.min_vec();
            let cmax = cb.max_vec();
            if tri_max.x < cmin.x
                || tri_min.x > cmax.x
                || tri_max.y < cmin.y
                || tri_min.y > cmax.y
                || tri_max.z < cmin.z
                || tri_min.z > cmax.z
            {
                continue;
            }
        }

        let s0 = project_pt(tri.p[0]);
        let s1 = project_pt(tri.p[1]);
        let s2 = project_pt(tri.p[2]);

        let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as usize;
        let max_x =
            s0.x.max(s1.x)
                .max(s2.x)
                .ceil()
                .min((tile_w - 1) as f32)
                .max(0.0) as usize;
        let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as usize;
        let max_y =
            s0.y.max(s1.y)
                .max(s2.y)
                .ceil()
                .min((tile_h - 1) as f32)
                .max(0.0) as usize;

        if min_x > max_x || min_y > max_y {
            continue;
        }

        let area2 = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
        if area2.abs() < 1e-5 {
            continue;
        }
        let inv_area2 = 1.0 / area2;

        // Incremental barycentric step coefficients (`w0 += dw0_dx`, `w1 += dw1_dx`)
        let dw0_dx = -(s2.y - s1.y) * inv_area2;
        let dw0_dy = (s2.x - s1.x) * inv_area2;
        let dw1_dx = -(s0.y - s2.y) * inv_area2;
        let dw1_dy = (s0.x - s2.x) * inv_area2;

        let fx_start = min_x as f32 + 0.5;
        let fy_start = min_y as f32 + 0.5;
        let mut w0_row = ((s1.x - fx_start) * (s2.y - fy_start)
            - (s1.y - fy_start) * (s2.x - fx_start))
            * inv_area2;
        let mut w1_row = ((s2.x - fx_start) * (s0.y - fy_start)
            - (s2.y - fy_start) * (s0.x - fx_start))
            * inv_area2;

        let dz02 = s0.z - s2.z;
        let dz12 = s1.z - s2.z;
        let z_base = s2.z;
        let t_u32 = t_idx as u32;

        for py in min_y..=max_y {
            let row_off = py * tile_w;
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            for px in min_x..=max_x {
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                    let z = z_base + dz02 * w0 + dz12 * w1;
                    let vslot = &mut vis_buf[row_off + px];
                    if z > vslot.depth {
                        let keep = if let Some(cb) = &clip_box {
                            cb.contains(tri.p[0] * w0 + tri.p[1] * w1 + tri.p[2] * w2)
                        } else {
                            true
                        };
                        if keep {
                            vslot.depth = z;
                            vslot.tri_idx = t_u32;
                            vslot.w0 = w0;
                            vslot.w1 = w1;
                        }
                    }
                }
                w0 += dw0_dx;
                w1 += dw1_dx;
            }
            w0_row += dw0_dy;
            w1_row += dw1_dy;
        }
    }

    // Pass 2: Deferred Shading (runs shadow-map PCF & lighting at most ONCE per visible pixel!)
    let view_fwd_norm = view.forward_towards_cam.normalize_or_zero();
    for py in 0..tile_h {
        let row_off = py * tile_w;
        for px in 0..tile_w {
            let vslot = vis_buf[row_off + px];
            if vslot.tri_idx == u32::MAX {
                continue;
            }
            let tri = &tris[vslot.tri_idx as usize];
            let w0 = vslot.w0;
            let w1 = vslot.w1;
            let w2 = 1.0 - w0 - w1;
            let mut interp_n = (tri.n[0] * w0 + tri.n[1] * w1 + tri.n[2] * w2).normalize_or_zero();
            if interp_n.dot(view_fwd_norm) < 0.0 && tile_mode != RenderColorMode::Normal {
                interp_n = -interp_n;
            }
            let use_shadow = matches!(tile_mode, RenderColorMode::Clay | RenderColorMode::Material);
            let key_shadow = if use_shadow {
                shadow_map.map_or(1.0, |sm| {
                    let wp = tri.p[0] * w0 + tri.p[1] * w1 + tri.p[2] * w2;
                    sm.sample(wp, interp_n)
                })
            } else {
                1.0
            };
            let interp_cd = tri.cd[0] * w0 + tri.cd[1] * w1 + tri.cd[2] * w2;
            let interp_uv = tri.uv[0] * w0 + tri.uv[1] * w1 + tri.uv[2] * w2;
            let shaded = shade_fragment(
                interp_n,
                view_fwd_norm,
                key_shadow,
                interp_cd,
                interp_uv,
                tri.uv_island,
                tri.has_uv,
                [px, py],
                tri.mat_rgb,
                tri.emissive_rgb,
                tri.metallic,
                tri.roughness,
                tri.has_cd,
                tri.has_explicit_base_color,
                tile_mode,
            );
            let slot = &mut buf[row_off + px];
            slot.depth = vslot.depth;
            slot.normal = interp_n;
            slot.view_normal = Vec3::new(
                interp_n.dot(view.right),
                interp_n.dot(view.up),
                interp_n.dot(view_fwd_norm),
            );
            slot.rgb = srgb_u8(shaded);
            slot.hit = true;
        }
    }

    // Matte ground-plane shadow catcher in ISO/T views + Screen-space AO & Signed Curvature Cavity in Clay mode
    if tile_mode == RenderColorMode::Clay {
        if let Some(sm) = shadow_map
            && view.forward_towards_cam.y.abs() > 0.18
            && clip_box.is_none()
        {
            let ground_y = lo.y;
            let foot_center = Vec2::new(0.5 * (lo.x + hi.x), 0.5 * (lo.z + hi.z));
            let max_foot_r = ((hi.x - lo.x).hypot(hi.z - lo.z) * 0.95).max(0.25);
            let cam_origin_base = b.centroid_vec();
            let base_vx = cam_origin_base.dot(view.right);
            let base_vy = cam_origin_base.dot(view.up);
            for py in 0..tile_h {
                let vy =
                    (center_2d.y - half_span) + (1.0 - (py as f32 + 0.5) / tile_h as f32) * span;
                for px in 0..tile_w {
                    let slot = &mut buf[py * tile_w + px];
                    if slot.hit {
                        continue;
                    }
                    let vx = (center_2d.x - half_span) + ((px as f32 + 0.5) / tile_w as f32) * span;
                    let ray_p =
                        cam_origin_base + view.right * (vx - base_vx) + view.up * (vy - base_vy);
                    let t = (ground_y - ray_p.y) / view.forward_towards_cam.y;
                    let hit_pt = ray_p + view.forward_towards_cam * t;
                    let dist = Vec2::new(hit_pt.x, hit_pt.z).distance(foot_center);
                    if dist < max_foot_r {
                        let sh = sm.sample(hit_pt + Vec3::Y * 0.002, Vec3::Y);
                        if sh < 0.99 {
                            let fade = (1.0 - (dist / max_foot_r)).clamp(0.0, 1.0);
                            let darken = 1.0 - 0.36 * (1.0 - sh) * fade.sqrt();
                            slot.rgb[0] = (slot.rgb[0] as f32 * darken).round() as u8;
                            slot.rgb[1] = (slot.rgb[1] as f32 * darken).round() as u8;
                            slot.rgb[2] = (slot.rgb[2] as f32 * darken).round() as u8;
                        }
                    }
                }
            }
        }

        apply_clay_ssao_and_cavity(&mut buf, tile_w, tile_h);
    }

    // Rasterize 3D polylines (e.g. curves / geodesic paths)
    for ln in lines {
        if !ln.a.is_finite() || !ln.b.is_finite() {
            continue;
        }
        let (seg_a, seg_b) = if let Some(cb) = &clip_box {
            let Some(clipped) = clip_segment_3d(ln.a, ln.b, cb) else {
                continue;
            };
            clipped
        } else {
            (ln.a, ln.b)
        };
        let raw_a = project_pt(seg_a);
        let raw_b = project_pt(seg_b);
        if !raw_a.is_finite() || !raw_b.is_finite() {
            continue;
        }
        let Some((a, b_pt)) = clip_segment_2d(raw_a, raw_b, tile_w as f32, tile_h as f32) else {
            continue;
        };
        let dx = b_pt.x - a.x;
        let dy = b_pt.y - a.y;
        let steps = (dx.abs().max(dy.abs()).ceil() as usize).clamp(1, tile_w * 2);
        let col = srgb_u8(ln.rgb);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let px = (a.x + dx * t).round() as i32;
            let py = (a.y + dy * t).round() as i32;
            let z = a.z + (b_pt.z - a.z) * t + 0.002;
            for oy in 0..=1 {
                for ox in 0..=1 {
                    let xx = px.saturating_add(ox);
                    let yy = py.saturating_add(oy);
                    if xx >= 0 && (xx as usize) < tile_w && yy >= 0 && (yy as usize) < tile_h {
                        let slot = &mut buf[yy as usize * tile_w + xx as usize];
                        if z >= slot.depth {
                            slot.depth = z;
                            slot.rgb = col;
                            slot.normal = view.forward_towards_cam;
                            slot.view_normal = Vec3::Z;
                            slot.hit = true;
                        }
                    }
                }
            }
        }
    }

    // Screen-space depth + normal discontinuity silhouette & crease outline pass
    if options.outlines {
        let snap = buf.clone();
        for y in 1..(tile_h - 1) {
            for x in 1..(tile_w - 1) {
                let cur = snap[y * tile_w + x];
                if !cur.hit {
                    continue;
                }
                let neighbors = [
                    snap[y * tile_w + (x - 1)],
                    snap[y * tile_w + (x + 1)],
                    snap[(y - 1) * tile_w + x],
                    snap[(y + 1) * tile_w + x],
                ];
                let mut edge_strength = 0.0f32;
                for nb in neighbors {
                    if !nb.hit {
                        edge_strength = 1.0;
                        break;
                    }
                    if (cur.depth - nb.depth).abs() > 0.022 {
                        edge_strength = edge_strength.max(0.85);
                    } else if cur.normal.dot(nb.normal) < 0.58 {
                        edge_strength = edge_strength.max(0.45);
                    }
                }
                if edge_strength > 0.0 {
                    let keep = 1.0 - 0.78 * edge_strength;
                    let dst = &mut buf[y * tile_w + x].rgb;
                    dst[0] = (dst[0] as f32 * keep) as u8;
                    dst[1] = (dst[1] as f32 * keep) as u8;
                    dst[2] = (dst[2] as f32 * keep) as u8;
                }
            }
        }

        // Edge-aware FXAA-lite smoothing along high-contrast diagonal silhouette steps
        if tile_w >= 64 && tile_h >= 64 {
            let post_outline: Vec<[u8; 3]> = buf.iter().map(|p| p.rgb).collect();
            let luma = |c: [u8; 3]| -> f32 {
                0.299 * f32::from(c[0]) + 0.587 * f32::from(c[1]) + 0.114 * f32::from(c[2])
            };
            for y in 1..(tile_h - 1) {
                for x in 1..(tile_w - 1) {
                    let idx = y * tile_w + x;
                    let c_m = post_outline[idx];
                    let c_n = post_outline[(y - 1) * tile_w + x];
                    let c_s = post_outline[(y + 1) * tile_w + x];
                    let c_w = post_outline[y * tile_w + (x - 1)];
                    let c_e = post_outline[y * tile_w + (x + 1)];
                    let lm = luma(c_m);
                    let ln = luma(c_n);
                    let ls = luma(c_s);
                    let lw = luma(c_w);
                    let le = luma(c_e);
                    let l_min = lm.min(ln).min(ls).min(lw).min(le);
                    let l_max = lm.max(ln).max(ls).max(lw).max(le);
                    let range = l_max - l_min;
                    if range < 36.0 {
                        continue;
                    }
                    // Blend slightly along the dominant tangent direction of the edge
                    let horiz = (ln + ls - 2.0 * lm).abs();
                    let vert = (lw + le - 2.0 * lm).abs();
                    let (nb0, nb1) = if horiz >= vert {
                        (c_w, c_e)
                    } else {
                        (c_n, c_s)
                    };
                    let blend = 0.24f32;
                    buf[idx].rgb = [
                        (f32::from(c_m[0]) * (1.0 - blend)
                            + 0.5 * (f32::from(nb0[0]) + f32::from(nb1[0])) * blend)
                            .round() as u8,
                        (f32::from(c_m[1]) * (1.0 - blend)
                            + 0.5 * (f32::from(nb0[1]) + f32::from(nb1[1])) * blend)
                            .round() as u8,
                        (f32::from(c_m[2]) * (1.0 - blend)
                            + 0.5 * (f32::from(nb0[2]) + f32::from(nb1[2])) * blend)
                            .round() as u8,
                    ];
                }
            }
        }
    }

    draw_hud(&mut buf, tile_w, tile_h, view.label, tile_mode, is_focused);
    buf
}

fn apply_clay_ssao_and_cavity(buf: &mut [PixelSample], tile_w: usize, tile_h: usize) {
    if tile_w < 8 || tile_h < 8 {
        return;
    }
    let snap = buf.to_vec();
    let scale = (tile_w.min(tile_h) as f32 / 384.0).clamp(0.5, 4.0);
    let r1 = (2.0 * scale).round().max(1.0) as isize;
    let r2 = (6.0 * scale).round().max(2.0) as isize;
    const DIRS: [(isize, isize); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ];

    for y in 2..(tile_h - 2) {
        for x in 2..(tile_w - 2) {
            let cur = snap[y * tile_w + x];
            if !cur.hit {
                continue;
            }

            // 1. Depth-gated screen-space signed curvature cavity (convex ridge catchlight + concave groove shadow)
            let sample_vn = |nx: usize, ny: usize| -> Vec3 {
                let nb = snap[ny * tile_w + nx];
                if nb.hit && (nb.depth - cur.depth).abs() < 0.032 {
                    nb.view_normal
                } else {
                    cur.view_normal
                }
            };
            let n_l = sample_vn(x - 1, y);
            let n_r = sample_vn(x + 1, y);
            let n_u = sample_vn(x, y - 1);
            let n_d = sample_vn(x, y + 1);
            let n_l2 = sample_vn(x - 2, y);
            let n_r2 = sample_vn(x + 2, y);
            let n_u2 = sample_vn(x, y - 2);
            let n_d2 = sample_vn(x, y + 2);
            let curv_fine = (n_r.x - n_l.x) + (n_u.y - n_d.y);
            let curv_wide = ((n_r2.x - n_l2.x) + (n_u2.y - n_d2.y)) * 0.5;
            let curv = ((curv_fine * 0.65 + curv_wide * 0.35) * 0.65).clamp(-1.0, 1.0);

            // 2. Dual-radius tangent-horizon screen-space contact AO
            let mut occ = 0.0f32;
            let mut valid = 0.0f32;
            let inv_nz = 1.0 / cur.view_normal.z.abs().max(0.28);
            let slope_kx = -cur.view_normal.x * inv_nz;
            let slope_ky = cur.view_normal.y * inv_nz;
            for &rad in &[r1, r2] {
                let z_step_scale = (rad as f32) / (tile_w as f32);
                for &(dx, dy) in &DIRS {
                    let sx = x as isize + dx * rad;
                    let sy = y as isize + dy * rad;
                    if sx < 0 || sy < 0 || sx >= tile_w as isize || sy >= tile_h as isize {
                        continue;
                    }
                    valid += 1.0;
                    let nb = snap[sy as usize * tile_w + sx as usize];
                    if !nb.hit {
                        continue;
                    }
                    let slope_dz = (slope_kx * (dx as f32) + slope_ky * (dy as f32)) * z_step_scale;
                    let excess_dz = (nb.depth - cur.depth) - slope_dz;
                    if excess_dz > 0.0045 && excess_dz < 0.14 {
                        let range_w = 1.0 - (excess_dz / 0.14) * 0.55;
                        occ += (excess_dz * 26.0).min(1.0) * range_w;
                    }
                }
            }
            let ao = if valid > 0.0 {
                (1.0 - 0.44 * (occ / valid)).clamp(0.48, 1.0)
            } else {
                1.0
            };

            let cavity_mul = if curv < 0.0 { 1.0 + 0.32 * curv } else { 1.0 };
            let ridge_add = if curv > 0.0 { 24.0 * curv } else { 0.0 };
            let factor = ao * cavity_mul;

            let dst = &mut buf[y * tile_w + x].rgb;
            dst[0] = (dst[0] as f32 * factor + ridge_add)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst[1] = (dst[1] as f32 * factor + ridge_add * 0.98)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst[2] = (dst[2] as f32 * factor + ridge_add * 0.94)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        _ => [0; 7],
    }
}

fn draw_text_scaled(
    buf: &mut [PixelSample],
    tile_size: [usize; 2],
    origin: [usize; 2],
    text: &str,
    scale: usize,
    rgb: [u8; 3],
) {
    let [tile_w, tile_h] = tile_size;
    let [x0, y0] = origin;
    let mut cursor_x = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cursor_x + rx * scale + sx;
                            let py = y0 + ry * scale + sy;
                            if px < tile_w && py < tile_h {
                                buf[py * tile_w + px].rgb = rgb;
                            }
                        }
                    }
                }
            }
        }
        cursor_x += 6 * scale;
    }
}

fn draw_hud(
    buf: &mut [PixelSample],
    tile_w: usize,
    tile_h: usize,
    view_label: &str,
    mode: RenderColorMode,
    is_focused: bool,
) {
    if tile_w < 64 || tile_h < 32 {
        return;
    }
    let sub_text = if is_focused {
        format!("{} [FOCUS]", mode.badge_text())
    } else {
        mode.badge_text().to_string()
    };
    let box_w = ((view_label.len() + 1) * 12 + sub_text.len() * 6 + 14).min(tile_w - 4);
    let box_h = 24usize.min(tile_h - 4);
    for y in 6..(6 + box_h) {
        for x in 6..(6 + box_w) {
            let cur = &mut buf[y * tile_w + x].rgb;
            cur[0] = ((cur[0] as u16 + 14) / 2) as u8;
            cur[1] = ((cur[1] as u16 + 16) / 2) as u8;
            cur[2] = ((cur[2] as u16 + 22) / 2) as u8;
        }
    }
    draw_text_scaled(
        buf,
        [tile_w, tile_h],
        [12, 11],
        view_label,
        2,
        [235, 240, 248],
    );
    let offset_x = 12 + (view_label.len() + 1) * 12;
    let badge_rgb = if is_focused {
        [246, 198, 104]
    } else {
        [148, 178, 214]
    };
    draw_text_scaled(
        buf,
        [tile_w, tile_h],
        [offset_x, 14],
        &sub_text,
        1,
        badge_rgb,
    );
}

fn resolve_focus_aabb(
    geo: &Geometry,
    options: &RenderOptions,
) -> Result<Option<Aabb>, InspectError> {
    if let Some(fb) = options.focus_bounds {
        return Ok(Some(fb));
    }
    let Some(gname) = &options.focus_group else {
        return Ok(None);
    };
    let mask = geo
        .resolve_point_mask(gname)
        .ok_or_else(|| InspectError::InvalidFocusGroup(gname.clone()))?;
    let positions = geo.positions();
    let selected_pts: Vec<Vec3> = positions
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| mask[i].then_some(p))
        .collect();
    let raw_box = Aabb::from_points(&selected_pts)
        .ok_or_else(|| InspectError::InvalidFocusGroup(gname.clone()))?;
    // Expand section box slightly (8% of max span, min 4 cm) so surface offset details like vines aren't sliced off
    let pad = (raw_box.size_vec().max_element() * 0.08).max(0.04);
    Ok(Some(Aabb::new(
        raw_box.min_vec() - Vec3::splat(pad),
        raw_box.max_vec() + Vec3::splat(pad),
    )))
}

fn clip_segment_3d(a: Vec3, b: Vec3, aabb: &Aabb) -> Option<(Vec3, Vec3)> {
    let lo = aabb.min_vec();
    let hi = aabb.max_vec();
    let d = b - a;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for axis in 0..3 {
        let p0 = a[axis];
        let dir = d[axis];
        let min_v = lo[axis];
        let max_v = hi[axis];
        if dir.abs() < 1e-12 {
            if p0 < min_v || p0 > max_v {
                return None;
            }
        } else {
            let inv = 1.0 / dir;
            let mut ta = (min_v - p0) * inv;
            let mut tb = (max_v - p0) * inv;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((a + d * t0, a + d * t1))
}

fn clip_segment_2d(a: Vec3, b: Vec3, w: f32, h: f32) -> Option<(Vec3, Vec3)> {
    let d = b - a;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for (p0, dir, min_v, max_v) in [(a.x, d.x, -2.0f32, w + 2.0), (a.y, d.y, -2.0f32, h + 2.0)] {
        if dir.abs() < 1e-12 {
            if p0 < min_v || p0 > max_v {
                return None;
            }
        } else {
            let inv = 1.0 / dir;
            let mut ta = (min_v - p0) * inv;
            let mut tb = (max_v - p0) * inv;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((a + d * t0, a + d * t1))
}

pub(crate) struct RawTileGrid {
    pub(crate) grid_cols: usize,
    pub(crate) grid_rows: usize,
    pub(crate) tile_size: usize,
    pub(crate) tiles: Vec<Vec<PixelSample>>,
}

pub(crate) fn render_tiles_raw(
    geo: &Geometry,
    options: &RenderOptions,
) -> Result<RawTileGrid, InspectError> {
    let total_size = options.size.clamp(128, 4096) as usize;
    let even_size = total_size & !1;
    let tile_size = even_size / 2;

    let mut tris = Vec::new();
    let mut lines = Vec::new();
    collect_renderables(
        geo,
        RenderXform {
            offset: Vec3::ZERO,
            linear: Mat3::IDENTITY,
            normal: Mat3::IDENTITY,
            tint_rgb: Vec3::ONE,
        },
        0,
        &mut tris,
        &mut lines,
    )?;
    let clip_box = resolve_focus_aabb(geo, options)?;
    let bounds = clip_box.or_else(|| geo.compute_bounds());
    let (grid_cols, grid_rows, views) =
        build_views_for_preset(options.view_preset, options.color_mode);
    let any_tile_uses_shadows = views.iter().any(|v| {
        matches!(
            v.mode_override.unwrap_or(options.color_mode),
            RenderColorMode::Clay | RenderColorMode::Material
        )
    });
    let shadow_map = if any_tile_uses_shadows {
        KeyLightShadowMap::build(&tris, bounds, clip_box)
    } else {
        None
    };

    #[cfg(not(target_arch = "wasm32"))]
    let tiles: Vec<Vec<PixelSample>> = std::thread::scope(|s| {
        let handles: Vec<_> = views
            .iter()
            .map(|v| {
                s.spawn(|| {
                    render_tile(
                        [tile_size, tile_size],
                        v,
                        &tris,
                        &lines,
                        bounds,
                        clip_box,
                        shadow_map.as_ref(),
                        options,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("render_tile worker panicked"))
            .collect()
    });

    #[cfg(target_arch = "wasm32")]
    let tiles: Vec<Vec<PixelSample>> = views
        .iter()
        .map(|v| {
            render_tile(
                [tile_size, tile_size],
                v,
                &tris,
                &lines,
                bounds,
                clip_box,
                shadow_map.as_ref(),
                options,
            )
        })
        .collect();

    Ok(RawTileGrid {
        grid_cols,
        grid_rows,
        tile_size,
        tiles,
    })
}

/// Renders a multi-view (`quad` `2x2`, `turntable` `2x2`, `orbit6` `3x2`, or `diagnostic` `2x2`) Z-buffer snapshot of `geo` into PNG bytes.
pub fn render_quad_sheet_png(
    geo: &Geometry,
    options: &RenderOptions,
) -> Result<Vec<u8>, InspectError> {
    let RawTileGrid {
        grid_cols,
        grid_rows,
        tile_size,
        tiles,
    } = render_tiles_raw(geo, options)?;

    let out_w = grid_cols * tile_size;
    let out_h = grid_rows * tile_size;
    let mut rgba = vec![255u8; out_w * out_h * 4];
    for (q_idx, tile) in tiles.iter().enumerate() {
        let qx = (q_idx % grid_cols) * tile_size;
        let qy = (q_idx / grid_cols) * tile_size;
        for ty in 0..tile_size {
            for tx in 0..tile_size {
                let dst_idx = ((qy + ty) * out_w + (qx + tx)) * 4;
                let rgb = tile[ty * tile_size + tx].rgb;
                rgba[dst_idx] = rgb[0];
                rgba[dst_idx + 1] = rgb[1];
                rgba[dst_idx + 2] = rgb[2];
                rgba[dst_idx + 3] = 255;
            }
        }
    }

    // Crisp 2px grid dividers between all viewport tiles
    let div_col = [68u8, 76, 94];
    for r in 1..grid_rows {
        let mid_y = r * tile_size;
        for x in 0..out_w {
            for dy in [mid_y.saturating_sub(1), mid_y] {
                if dy < out_h {
                    let h_idx = (dy * out_w + x) * 4;
                    rgba[h_idx..h_idx + 3].copy_from_slice(&div_col);
                }
            }
        }
    }
    for c in 1..grid_cols {
        let mid_x = c * tile_size;
        for y in 0..out_h {
            for dx in [mid_x.saturating_sub(1), mid_x] {
                if dx < out_w {
                    let v_idx = (y * out_w + dx) * 4;
                    rgba[v_idx..v_idx + 3].copy_from_slice(&div_col);
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, out_w as u32, out_h as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&rgba)?;
    }
    Ok(png_bytes)
}

/// Renders a `2x2` four-view PNG snapshot directly to disk (creating parent directories if needed).
pub fn render_quad_sheet_to_file(
    geo: &Geometry,
    path: impl AsRef<Path>,
    options: &RenderOptions,
) -> Result<(), InspectError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| InspectError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let bytes = render_quad_sheet_png(geo, options)?;
    fs::write(path, bytes).map_err(|source| InspectError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}
