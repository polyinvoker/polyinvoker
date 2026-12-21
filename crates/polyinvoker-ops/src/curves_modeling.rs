use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

use glam::{Quat, Vec2, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, ElementGroup, Geometry, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

// ============================================================================
// 1. CURVE / LINE
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveMode {
    Polyline,
    #[default]
    CatmullRom,
    Bezier,
    Arc,
    Helix,
    Catenary,
    RoundedRect,
    Ngon,
    Star,
    Gear,
}

fn default_catenary_sag() -> f32 {
    0.35
}

fn default_corner_radius() -> f32 {
    0.15
}

fn default_profile_sides() -> u32 {
    6
}

fn default_tooth_taper() -> f32 {
    0.25
}

fn default_samples() -> u32 {
    32
}

fn default_zero_3() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_line_end() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_half() -> f32 {
    0.5
}

fn default_one() -> f32 {
    1.0
}

fn default_360() -> f32 {
    360.0
}

/// Parameters for `curve`: creates polylines, splines, arcs, helices, hanging catenaries,
/// or closed architectural/mechanical profiles (`rounded_rect`, `ngon`, `star`, `gear`).
///
/// Orientation convention: `arc`, `rounded_rect`, `ngon`, `star`, and `gear` generate points in the
/// horizontal `XZ` plane centered at `center` (`rounded_rect`, `ngon`, `star`, and `gear` always emit closed profile loops);
/// apply `transform` to tilt into `XY`/`YZ`, or pipe directly into `extrude`, `loft`, or `sweep`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurveParams {
    #[serde(default)]
    pub mode: CurveMode,
    /// Control points for `polyline`, `catmull_rom`, or `bezier`. If empty, uses `[start, end]`.
    #[serde(default)]
    pub points: Vec<[f32; 3]>,
    #[serde(default = "default_zero_3")]
    pub start: [f32; 3],
    #[serde(default = "default_line_end")]
    pub end: [f32; 3],
    #[serde(default = "default_samples")]
    pub samples: u32,
    #[serde(default)]
    pub closed: bool,
    /// Center point for `arc`, `helix`, `rounded_rect`, `ngon`, `star`, and `gear`.
    #[serde(default = "default_zero_3")]
    pub center: [f32; 3],
    #[serde(default = "default_half")]
    pub radius: f32,
    #[serde(default)]
    pub radius_end: Option<f32>,
    #[serde(default = "default_one")]
    pub height: f32,
    #[serde(default = "default_one")]
    pub turns: f32,
    #[serde(default)]
    pub start_angle_deg: f32,
    #[serde(default = "default_360")]
    pub end_angle_deg: f32,
    /// Sag drop in meters for `catenary` mode (positive dips along `-Y`, negative arches upward).
    #[serde(default = "default_catenary_sag")]
    pub sag: f32,
    /// `X` span in meters for `rounded_rect` (`> 0`, default `1.0`).
    #[serde(default = "default_one")]
    pub width: f32,
    /// `Z` span in meters for `rounded_rect` (`> 0`, default `1.0`).
    #[serde(default = "default_one")]
    pub depth: f32,
    /// Corner fillet radius in meters for `rounded_rect` (`>= 0`, clamped to `0.5 * min(width, depth)`, default `0.15`).
    #[serde(default = "default_corner_radius")]
    pub corner_radius: f32,
    /// Vertex count for `ngon` (`3..=512`), point count for `star` (`3..=512`), or tooth count for `gear` (`3..=512`, default `6`).
    #[serde(default = "default_profile_sides")]
    pub sides: u32,
    /// Inner valley radius for `star` (default `0.5 * radius`) or dedendum root radius for `gear` (default `0.78 * radius`).
    #[serde(default)]
    pub inner_radius: Option<f32>,
    /// Involute tooth flank taper fraction (`0.0..=0.45`, default `0.25`) for `gear`.
    #[serde(default = "default_tooth_taper")]
    pub tooth_taper: f32,
}

impl Default for CurveParams {
    fn default() -> Self {
        Self {
            mode: CurveMode::Polyline,
            points: Vec::new(),
            start: default_zero_3(),
            end: default_line_end(),
            samples: 32,
            closed: false,
            center: default_zero_3(),
            radius: 0.5,
            radius_end: None,
            height: 1.0,
            turns: 1.0,
            start_angle_deg: 0.0,
            end_angle_deg: 360.0,
            sag: default_catenary_sag(),
            width: 1.0,
            depth: 1.0,
            corner_radius: default_corner_radius(),
            sides: default_profile_sides(),
            inner_radius: None,
            tooth_taper: default_tooth_taper(),
        }
    }
}

pub fn build_polyline_geometry(positions: Vec<Vec3>, closed: bool) -> Result<Geometry, OpError> {
    build_polylines_geometry(vec![positions], closed)
}

pub fn build_polylines_geometry(chains: Vec<Vec<Vec3>>, closed: bool) -> Result<Geometry, OpError> {
    if chains.is_empty() {
        return Err(OpError::InvalidParam {
            op: "curve",
            param: "points",
            reason: "polyline requires at least one chain".to_string(),
        });
    }
    let mut all_positions = Vec::new();
    let mut curveu = Vec::new();
    let mut tangents = Vec::new();
    let mut v2p = Vec::new();
    let mut offsets = vec![0u32];
    let mut kinds = Vec::with_capacity(chains.len());

    for positions in chains {
        if positions.len() < 2 {
            return Err(OpError::InvalidParam {
                op: "curve",
                param: "points",
                reason: "polyline requires at least 2 points".to_string(),
            });
        }
        let n = positions.len();
        let base_pt = all_positions.len() as u32;

        let mut cum_len = Vec::with_capacity(n);
        cum_len.push(0.0f32);
        let mut total_len = 0.0f32;
        for i in 1..n {
            total_len += positions[i].distance(positions[i - 1]);
            cum_len.push(total_len);
        }
        let total_denom = if closed {
            (total_len + positions[0].distance(positions[n - 1])).max(1e-8)
        } else {
            total_len.max(1e-8)
        };
        for s in cum_len {
            curveu.push((s / total_denom).clamp(0.0, 1.0));
        }
        for i in 0..n {
            let t = if closed {
                let prev = positions[(i + n - 1) % n];
                let next = positions[(i + 1) % n];
                (next - prev).normalize_or_zero()
            } else if i == 0 {
                (positions[1] - positions[0]).normalize_or_zero()
            } else if i == n - 1 {
                (positions[n - 1] - positions[n - 2]).normalize_or_zero()
            } else {
                let d0 = (positions[i] - positions[i - 1]).normalize_or_zero();
                let d1 = (positions[i + 1] - positions[i]).normalize_or_zero();
                (d0 + d1).normalize_or_zero()
            };
            tangents.push(if t == Vec3::ZERO { Vec3::Y } else { t });
            v2p.push(base_pt + i as u32);
        }
        all_positions.extend(positions);
        offsets.push(v2p.len() as u32);
        kinds.push(PrimKind::Polyline { closed });
    }

    let topo = Topology::from_raw(v2p, offsets, kinds)?;
    let mut geo = Geometry::from_raw(all_positions, topo)?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "curveu",
        AttributeColumn::from_f32(curveu),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "tangent",
        AttributeColumn::from_vec3(tangents),
    )?;
    Ok(geo)
}

fn catmull_rom_point(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn de_casteljau(ctrl: &[Vec3], t: f32) -> Vec3 {
    let mut buf = ctrl.to_vec();
    for k in (1..buf.len()).rev() {
        for i in 0..k {
            buf[i] = buf[i].lerp(buf[i + 1], t);
        }
    }
    buf[0]
}

fn sample_catenary_span(a: Vec3, b: Vec3, sag: f32, samples: usize) -> Vec<Vec3> {
    let k = 1.6_f32;
    let cosh_k = libm::coshf(k);
    let denom = (cosh_k - 1.0).max(1e-6);
    (0..samples)
        .map(|i| {
            let t = i as f32 / (samples - 1) as f32;
            let mut p = a.lerp(b, t);
            let drop = (libm::coshf(k * (2.0 * t - 1.0)) - cosh_k) / denom;
            p.y += sag * drop;
            p
        })
        .collect()
}

pub fn eval_curve(params: &CurveParams) -> Result<Geometry, OpError> {
    eval_curve_with_input(None, params)
}

pub fn eval_curve_with_input(
    input: Option<&Geometry>,
    params: &CurveParams,
) -> Result<Geometry, OpError> {
    let samples = crate::limits::EvalLimits::require_range_u32(
        "curve",
        "samples",
        params.samples,
        crate::limits::EvalLimits::MIN_CURVE_SAMPLES,
        crate::limits::EvalLimits::MAX_CURVE_SAMPLES,
    )? as usize;
    crate::limits::EvalLimits::require_finite_vec3("curve", "start", params.start)?;
    crate::limits::EvalLimits::require_finite_vec3("curve", "end", params.end)?;
    crate::limits::EvalLimits::require_finite_vec3("curve", "center", params.center)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "radius", params.radius)?;
    if let Some(re) = params.radius_end {
        crate::limits::EvalLimits::require_finite_f32("curve", "radius_end", re)?;
    }
    crate::limits::EvalLimits::require_finite_f32("curve", "height", params.height)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "turns", params.turns)?;
    crate::limits::EvalLimits::require_finite_f32(
        "curve",
        "start_angle_deg",
        params.start_angle_deg,
    )?;
    crate::limits::EvalLimits::require_finite_f32("curve", "end_angle_deg", params.end_angle_deg)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "sag", params.sag)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "width", params.width)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "depth", params.depth)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "corner_radius", params.corner_radius)?;
    crate::limits::EvalLimits::require_finite_f32("curve", "tooth_taper", params.tooth_taper)?;
    if let Some(ir) = params.inner_radius {
        crate::limits::EvalLimits::require_finite_f32("curve", "inner_radius", ir)?;
    }
    if params.points.len() > crate::limits::EvalLimits::MAX_CURVE_SAMPLES as usize {
        return Err(OpError::InvalidParam {
            op: "curve",
            param: "points",
            reason: format!(
                "control point count ({}) exceeds safety limit ({})",
                params.points.len(),
                crate::limits::EvalLimits::MAX_CURVE_SAMPLES
            ),
        });
    }
    for &pt in &params.points {
        crate::limits::EvalLimits::require_finite_vec3("curve", "points", pt)?;
    }
    if params.mode == CurveMode::Catenary {
        if let Some(geo) = input {
            let pos = geo.positions();
            let mut total_catenary_pts = 0usize;
            let mut spans: Vec<Vec<Vec3>> = Vec::new();
            let mut has_polyline = false;
            for prim_idx in 0..geo.prim_count() {
                if let PrimKind::Polyline { closed } = geo.topology.prim_kind(prim_idx) {
                    has_polyline = true;
                    let pts = geo.topology.prim_points(prim_idx);
                    if pts.len() >= 2 {
                        let segs = if closed { pts.len() } else { pts.len() - 1 };
                        total_catenary_pts =
                            total_catenary_pts.saturating_add(segs.saturating_mul(samples));
                        crate::limits::EvalLimits::check_output_budget(
                            "curve",
                            "samples",
                            total_catenary_pts,
                            spans.len().saturating_add(segs),
                        )?;
                        for i in 0..segs {
                            let a = pos[pts[i] as usize];
                            let b = pos[pts[(i + 1) % pts.len()] as usize];
                            spans.push(sample_catenary_span(a, b, params.sag, samples));
                        }
                    }
                }
            }
            if !has_polyline {
                let pairs = pos.len() / 2;
                crate::limits::EvalLimits::check_output_budget(
                    "curve",
                    "samples",
                    pairs.saturating_mul(samples),
                    pairs,
                )?;
                for pair in pos.as_chunks::<2>().0 {
                    spans.push(sample_catenary_span(pair[0], pair[1], params.sag, samples));
                }
            }
            if spans.is_empty() {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "inputs[0]",
                    reason: "catenary input requires at least one point pair or polyline"
                        .to_string(),
                });
            }
            return build_polylines_geometry(spans, false);
        }

        let ctrl: Vec<Vec3> = if params.points.is_empty() {
            vec![Vec3::from_array(params.start), Vec3::from_array(params.end)]
        } else {
            params
                .points
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect()
        };
        if ctrl.len() < 2 {
            return Err(OpError::InvalidParam {
                op: "curve",
                param: "points",
                reason: "catenary mode requires at least 2 control points".to_string(),
            });
        }
        let est_pts = (ctrl.len() - 1).saturating_mul(samples);
        crate::limits::EvalLimits::check_output_budget("curve", "samples", est_pts, 1)?;
        let mut positions = Vec::new();
        for seg in 0..(ctrl.len() - 1) {
            let span = sample_catenary_span(ctrl[seg], ctrl[seg + 1], params.sag, samples);
            if seg > 0 {
                positions.extend_from_slice(&span[1..]);
            } else {
                positions.extend_from_slice(&span);
            }
        }
        return build_polyline_geometry(positions, params.closed);
    }

    let ctrl: Vec<Vec3> = if params.points.is_empty() {
        vec![Vec3::from_array(params.start), Vec3::from_array(params.end)]
    } else {
        params
            .points
            .iter()
            .copied()
            .map(Vec3::from_array)
            .collect()
    };

    let positions: Vec<Vec3> = match params.mode {
        CurveMode::Polyline => {
            if params.points.is_empty() && samples > 2 {
                let a = ctrl[0];
                let b = ctrl[1];
                (0..samples)
                    .map(|i| a.lerp(b, i as f32 / (samples - 1) as f32))
                    .collect()
            } else {
                if ctrl.len() < 2 {
                    return Err(OpError::InvalidParam {
                        op: "curve",
                        param: "points",
                        reason: "polyline mode requires at least 2 control points".to_string(),
                    });
                }
                ctrl
            }
        }
        CurveMode::CatmullRom => {
            if ctrl.len() < 2 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "points",
                    reason: "catmull_rom requires at least 2 control points".to_string(),
                });
            }
            if ctrl.len() == 2 {
                (0..samples)
                    .map(|i| ctrl[0].lerp(ctrl[1], i as f32 / (samples - 1) as f32))
                    .collect()
            } else {
                let seg_count = if params.closed {
                    ctrl.len()
                } else {
                    ctrl.len() - 1
                };
                let denom = if params.closed { samples } else { samples - 1 };
                let mut out = Vec::with_capacity(samples);
                for s in 0..samples {
                    let u = (s as f32 / denom as f32) * seg_count as f32;
                    let seg = (u.floor() as usize).min(seg_count - 1);
                    let local_t = (u - seg as f32).clamp(0.0, 1.0);
                    let (p0, p1, p2, p3) = if params.closed {
                        let n = ctrl.len();
                        (
                            ctrl[(seg + n - 1) % n],
                            ctrl[seg % n],
                            ctrl[(seg + 1) % n],
                            ctrl[(seg + 2) % n],
                        )
                    } else {
                        let i1 = seg;
                        let i2 = seg + 1;
                        let p1 = ctrl[i1];
                        let p2 = ctrl[i2];
                        let p0 = if i1 == 0 { 2.0 * p1 - p2 } else { ctrl[i1 - 1] };
                        let p3 = if i2 + 1 >= ctrl.len() {
                            2.0 * p2 - p1
                        } else {
                            ctrl[i2 + 1]
                        };
                        (p0, p1, p2, p3)
                    };
                    out.push(catmull_rom_point(p0, p1, p2, p3, local_t));
                }
                out
            }
        }
        CurveMode::Bezier => {
            if ctrl.len() < 2 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "points",
                    reason: "bezier requires at least 2 control points".to_string(),
                });
            }
            if ctrl.len() > 256 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "points",
                    reason: format!(
                        "bezier control point count ({}) exceeds degree limit (256); use catmull_rom for large point lists",
                        ctrl.len()
                    ),
                });
            }
            (0..samples)
                .map(|i| de_casteljau(&ctrl, i as f32 / (samples - 1) as f32))
                .collect()
        }
        CurveMode::Arc => {
            let c = Vec3::from_array(params.center);
            let r0 = params.radius;
            let r1 = params.radius_end.unwrap_or(r0);
            let a0 = params.start_angle_deg.to_radians();
            let a1 = params.end_angle_deg.to_radians();
            let denom = if params.closed { samples } else { samples - 1 };
            (0..samples)
                .map(|i| {
                    let t = i as f32 / denom as f32;
                    let a = a0 + (a1 - a0) * t;
                    let r = r0 + (r1 - r0) * t;
                    c + Vec3::new(r * libm::cosf(a), 0.0, r * libm::sinf(a))
                })
                .collect()
        }
        CurveMode::Helix => {
            let c = Vec3::from_array(params.center);
            let r0 = params.radius;
            let r1 = params.radius_end.unwrap_or(r0);
            let a0 = params.start_angle_deg.to_radians();
            let total_ang = params.turns * std::f32::consts::TAU;
            (0..samples)
                .map(|i| {
                    let t = i as f32 / (samples - 1) as f32;
                    let a = a0 + total_ang * t;
                    let r = r0 + (r1 - r0) * t;
                    c + Vec3::new(r * libm::cosf(a), params.height * t, r * libm::sinf(a))
                })
                .collect()
        }
        CurveMode::RoundedRect => {
            if params.width <= 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "width",
                    reason: format!("rounded_rect width must be > 0, got {}", params.width),
                });
            }
            if params.depth <= 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "depth",
                    reason: format!("rounded_rect depth must be > 0, got {}", params.depth),
                });
            }
            if params.corner_radius < 0.0 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "corner_radius",
                    reason: format!(
                        "rounded_rect corner_radius must be >= 0, got {}",
                        params.corner_radius
                    ),
                });
            }
            let c = Vec3::from_array(params.center);
            let hx = 0.5 * params.width;
            let hz = 0.5 * params.depth;
            let r = params.corner_radius.min(hx.min(hz));
            let phase = params.start_angle_deg.to_radians();
            let (cos_p, sin_p) = (libm::cosf(phase), libm::sinf(phase));
            let rot_xz = |x: f32, z: f32| -> Vec3 {
                c + Vec3::new(x * cos_p - z * sin_p, 0.0, x * sin_p + z * cos_p)
            };
            let mut raw = Vec::new();
            if r <= 1e-6 {
                raw.push(rot_xz(hx, hz));
                raw.push(rot_xz(-hx, hz));
                raw.push(rot_xz(-hx, -hz));
                raw.push(rot_xz(hx, -hz));
            } else {
                let corner_segs = (samples / 4).max(2);
                let corners = [
                    (hx - r, hz - r, 0.0_f32),
                    (-hx + r, hz - r, std::f32::consts::FRAC_PI_2),
                    (-hx + r, -hz + r, std::f32::consts::PI),
                    (hx - r, -hz + r, 3.0 * std::f32::consts::FRAC_PI_2),
                ];
                for &(cx, cz, a_start) in &corners {
                    for s in 0..=corner_segs {
                        let a =
                            a_start + std::f32::consts::FRAC_PI_2 * (s as f32 / corner_segs as f32);
                        let pt = rot_xz(cx + r * libm::cosf(a), cz + r * libm::sinf(a));
                        if raw
                            .last()
                            .is_none_or(|prev: &Vec3| prev.distance_squared(pt) > 1e-10)
                        {
                            raw.push(pt);
                        }
                    }
                }
                while raw.len() > 3
                    && raw.first().unwrap().distance_squared(*raw.last().unwrap()) <= 1e-10
                {
                    raw.pop();
                }
            }
            raw
        }
        CurveMode::Ngon => {
            let k = crate::limits::EvalLimits::require_range_u32(
                "curve",
                "sides",
                params.sides,
                3,
                512,
            )? as usize;
            if params.radius <= 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "radius",
                    reason: format!("ngon radius must be > 0, got {}", params.radius),
                });
            }
            let c = Vec3::from_array(params.center);
            let phase = params.start_angle_deg.to_radians();
            (0..k)
                .map(|i| {
                    let a = phase + std::f32::consts::TAU * (i as f32 / k as f32);
                    c + Vec3::new(
                        params.radius * libm::cosf(a),
                        0.0,
                        params.radius * libm::sinf(a),
                    )
                })
                .collect()
        }
        CurveMode::Star => {
            let k = crate::limits::EvalLimits::require_range_u32(
                "curve",
                "sides",
                params.sides,
                3,
                512,
            )? as usize;
            if params.radius <= 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "radius",
                    reason: format!("star radius must be > 0, got {}", params.radius),
                });
            }
            let r_in = params.inner_radius.unwrap_or(0.5 * params.radius);
            if r_in <= 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "inner_radius",
                    reason: format!("star inner_radius must be > 0, got {r_in}"),
                });
            }
            let c = Vec3::from_array(params.center);
            let phase = params.start_angle_deg.to_radians();
            let total = 2 * k;
            (0..total)
                .map(|j| {
                    let a = phase + std::f32::consts::TAU * (j as f32 / total as f32);
                    let r = if j % 2 == 0 { params.radius } else { r_in };
                    c + Vec3::new(r * libm::cosf(a), 0.0, r * libm::sinf(a))
                })
                .collect()
        }
        CurveMode::Gear => {
            let teeth = crate::limits::EvalLimits::require_range_u32(
                "curve",
                "sides",
                params.sides,
                3,
                512,
            )? as usize;
            if params.radius <= 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "radius",
                    reason: format!("gear outer radius must be > 0, got {}", params.radius),
                });
            }
            let r_out = params.radius;
            let r_in = params.inner_radius.unwrap_or(0.78 * r_out);
            if r_in <= 1e-6 || r_in >= r_out - 1e-6 {
                return Err(OpError::InvalidParam {
                    op: "curve",
                    param: "inner_radius",
                    reason: format!("gear inner_radius ({r_in}) must be in (0, radius ({r_out}))"),
                });
            }
            let taper = crate::limits::EvalLimits::require_range_f32(
                "curve",
                "tooth_taper",
                params.tooth_taper,
                0.0,
                0.45,
            )?;
            let c = Vec3::from_array(params.center);
            let phase = params.start_angle_deg.to_radians();
            let d_theta = std::f32::consts::TAU / teeth as f32;
            let flank = taper * 0.25 * d_theta;
            let mut out = Vec::with_capacity(teeth * 6);
            for i in 0..teeth {
                let tc = phase + (i as f32) * d_theta;
                let a_root_l = tc - (0.25 * d_theta + flank);
                let a_tip_l = tc - (0.25 * d_theta - flank);
                let a_tip_m = tc;
                let a_tip_r = tc + (0.25 * d_theta - flank);
                let a_root_r = tc + (0.25 * d_theta + flank);
                let a_valley_m = tc + 0.5 * d_theta;
                for (r, a) in [
                    (r_in, a_root_l),
                    (r_out, a_tip_l),
                    (r_out, a_tip_m),
                    (r_out, a_tip_r),
                    (r_in, a_root_r),
                    (r_in, a_valley_m),
                ] {
                    out.push(c + Vec3::new(r * libm::cosf(a), 0.0, r * libm::sinf(a)));
                }
            }
            out
        }
        CurveMode::Catenary => unreachable!(),
    };

    let is_closed = matches!(
        params.mode,
        CurveMode::RoundedRect | CurveMode::Ngon | CurveMode::Star | CurveMode::Gear
    ) || params.closed;
    crate::limits::EvalLimits::check_output_budget("curve", "points/samples", positions.len(), 1)?;
    build_polyline_geometry(positions, is_closed)
}

/// Resamples polyline primitives to uniform arc-length steps while interpolating all Point attributes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResampleParams {
    /// Target arc-length spacing between vertices in meters (default `0.1` when `segments` is omitted).
    #[serde(default)]
    pub segment_length: Option<f32>,
    /// Fixed number of uniform segments per polyline primitive (overrides `segment_length` when set).
    #[serde(default)]
    pub segments: Option<u32>,
    /// Optional primitive group name restricting which polylines are resampled.
    #[serde(default)]
    pub group: Option<String>,
}

fn resample_attrib_column(
    col: &AttributeColumn,
    samples: &[(usize, usize, f32)],
) -> AttributeColumn {
    match col {
        AttributeColumn::F32(v) => AttributeColumn::from_f32(
            samples
                .iter()
                .map(|&(a, b, t)| v[a] + (v[b] - v[a]) * t)
                .collect(),
        ),
        AttributeColumn::I32(v) => AttributeColumn::from_i32(
            samples
                .iter()
                .map(|&(a, b, t)| if t < 0.5 { v[a] } else { v[b] })
                .collect(),
        ),
        AttributeColumn::Bool(v) => AttributeColumn::from_bool(
            samples
                .iter()
                .map(|&(a, b, t)| if t < 0.5 { v[a] } else { v[b] })
                .collect(),
        ),
        AttributeColumn::Vec2(v) => AttributeColumn::from_vec2(
            samples
                .iter()
                .map(|&(a, b, t)| v[a].lerp(v[b], t))
                .collect(),
        ),
        AttributeColumn::Vec3(v) => AttributeColumn::from_vec3(
            samples
                .iter()
                .map(|&(a, b, t)| v[a].lerp(v[b], t))
                .collect(),
        ),
        AttributeColumn::Vec4(v) => AttributeColumn::from_vec4(
            samples
                .iter()
                .map(|&(a, b, t)| v[a].lerp(v[b], t))
                .collect(),
        ),
        AttributeColumn::Quat(v) => AttributeColumn::from_quat(
            samples
                .iter()
                .map(|&(a, b, t)| {
                    let qa = v[a];
                    let qb = if qa.dot(v[b]) < 0.0 { -v[b] } else { v[b] };
                    polyinvoker_geo::normalize_quat_safe(qa.lerp(qb, t))
                })
                .collect(),
        ),
        AttributeColumn::String(v) => AttributeColumn::from_strings(
            samples
                .iter()
                .map(|&(a, b, t)| if t < 0.5 { v[a].clone() } else { v[b].clone() })
                .collect(),
        ),
    }
}

pub fn eval_resample(input: &Geometry, params: &ResampleParams) -> Result<Geometry, OpError> {
    if let Some(len) = params.segment_length
        && (!len.is_finite() || len <= 1e-5)
    {
        return Err(OpError::InvalidParam {
            op: "resample",
            param: "segment_length",
            reason: "segment_length must be > 0.00001".to_string(),
        });
    }
    if let Some(segs) = params.segments {
        crate::limits::EvalLimits::require_range_u32(
            "resample",
            "segments",
            segs,
            1,
            crate::limits::EvalLimits::MAX_RESAMPLE_SEGMENTS as u32,
        )?;
    }
    let prim_filter: Option<Vec<bool>> = match &params.group {
        Some(g) => {
            let grp = input
                .get_group(g)
                .ok_or_else(|| OpError::group_not_found(input, g))?;
            if grp.domain == AttributeDomain::Primitive {
                Some(grp.mask.as_ref().clone())
            } else {
                let pt_mask = input
                    .resolve_point_mask(g)
                    .ok_or_else(|| OpError::group_not_found(input, g))?;
                Some(
                    (0..input.prim_count())
                        .map(|pi| {
                            let pts = input.topology.prim_points(pi);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect(),
                )
            }
        }
        None => None,
    };
    if input.prim_count() == 0 {
        return Ok(input.clone());
    }

    let in_pos = input.positions();
    let custom_pt_cols: Vec<(&str, &AttributeColumn)> = input
        .point_attribs
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "P" | "curveu" | "tangent"))
        .map(|(k, v)| (k.as_str(), v))
        .collect();

    let mut out_positions = Vec::new();
    let mut out_curveu = Vec::new();
    let mut out_tangent = Vec::new();
    // Per custom point attribute: (orig_a, orig_b, alpha)
    let mut out_pt_interp: Vec<(usize, usize, f32)> = Vec::new();
    let mut v2p = Vec::new();
    let mut offsets = vec![0u32];
    let mut kinds = Vec::with_capacity(input.prim_count());
    let mut vtx_gather = Vec::new();
    let mut prim_gather = Vec::new();

    for prim_idx in 0..input.prim_count() {
        let kind = input.topology.prim_kind(prim_idx);
        let pts = input.topology.prim_points(prim_idx);
        let v_range = input.topology.prim_vertex_range(prim_idx);
        let selected = prim_filter.as_ref().is_none_or(|m| m[prim_idx]);

        if let PrimKind::Polyline { closed } = kind
            && selected
            && pts.len() >= 2
        {
            let segs_in = if closed { pts.len() } else { pts.len() - 1 };
            let mut cum = Vec::with_capacity(segs_in + 1);
            cum.push(0.0f32);
            let mut total_len = 0.0f32;
            for i in 0..segs_in {
                let a = in_pos[pts[i] as usize];
                let b = in_pos[pts[(i + 1) % pts.len()] as usize];
                total_len += a.distance(b);
                cum.push(total_len);
            }

            let target_segs = if let Some(s) = params.segments {
                s as usize
            } else {
                let step = params.segment_length.unwrap_or(0.1);
                let raw = ((total_len as f64) / (step as f64)).round();
                if !raw.is_finite() || raw > crate::limits::EvalLimits::MAX_RESAMPLE_SEGMENTS as f64
                {
                    return Err(OpError::InvalidParam {
                        op: "resample",
                        param: "segment_length",
                        reason: format!(
                            "segment_length ({step}) over length ({total_len:.3}) requires {raw:.0} segments, exceeding safety limit ({})",
                            crate::limits::EvalLimits::MAX_RESAMPLE_SEGMENTS
                        ),
                    });
                }
                (raw as usize).max(1)
            };
            let n_out = if closed { target_segs } else { target_segs + 1 };
            crate::limits::EvalLimits::check_output_budget(
                "resample",
                "segments",
                out_positions.len().saturating_add(n_out),
                kinds.len().saturating_add(1),
            )?;
            let next_pts = out_positions.len().saturating_add(pts.len());
            crate::limits::EvalLimits::check_output_budget(
                "resample",
                "inputs[0]",
                next_pts,
                kinds.len() + 1,
            )?;
            let base_pt = out_positions.len() as u32;
            let total_denom = total_len.max(1e-8);

            let mut seg_cursor = 0usize;
            let mut local_pts = Vec::with_capacity(n_out);
            for i in 0..n_out {
                let s = (i as f32 / target_segs as f32) * total_len;
                while seg_cursor + 1 < segs_in && cum[seg_cursor + 1] < s {
                    seg_cursor += 1;
                }
                let a_idx = pts[seg_cursor] as usize;
                let b_idx = pts[(seg_cursor + 1) % pts.len()] as usize;
                let seg_len = (cum[seg_cursor + 1] - cum[seg_cursor]).max(1e-8);
                let alpha = ((s - cum[seg_cursor]) / seg_len).clamp(0.0, 1.0);
                let pos = in_pos[a_idx].lerp(in_pos[b_idx], alpha);
                local_pts.push(pos);
                out_curveu.push((s / total_denom).clamp(0.0, 1.0));
                out_pt_interp.push((a_idx, b_idx, alpha));
                v2p.push(base_pt + i as u32);
                vtx_gather.push(v_range.start + (seg_cursor % pts.len()));
            }
            for i in 0..n_out {
                let t = if closed {
                    let p0 = local_pts[(i + n_out - 1) % n_out];
                    let p1 = local_pts[(i + 1) % n_out];
                    (p1 - p0).normalize_or_zero()
                } else if i == 0 {
                    (local_pts[1] - local_pts[0]).normalize_or_zero()
                } else if i + 1 == n_out {
                    (local_pts[n_out - 1] - local_pts[n_out - 2]).normalize_or_zero()
                } else {
                    (local_pts[i + 1] - local_pts[i - 1]).normalize_or_zero()
                };
                out_tangent.push(if t == Vec3::ZERO { Vec3::Y } else { t });
            }
            out_positions.extend(local_pts);
            offsets.push(v2p.len() as u32);
            kinds.push(kind);
            prim_gather.push(prim_idx);
        } else {
            let next_pts = out_positions.len().saturating_add(pts.len());
            crate::limits::EvalLimits::check_output_budget(
                "resample",
                "inputs[0]",
                next_pts,
                kinds.len() + 1,
            )?;
            let base_pt = out_positions.len() as u32;
            for (k, &pt) in pts.iter().enumerate() {
                let pt_u = pt as usize;
                out_positions.push(in_pos[pt_u]);
                out_curveu.push(0.0);
                out_tangent.push(Vec3::Y);
                out_pt_interp.push((pt_u, pt_u, 0.0));
                v2p.push(base_pt + k as u32);
                vtx_gather.push(v_range.start + k);
            }
            offsets.push(v2p.len() as u32);
            kinds.push(kind);
            prim_gather.push(prim_idx);
        }
    }

    let topo = Topology::from_raw(v2p, offsets, kinds)?;
    let mut out = Geometry::from_raw(out_positions, topo)?;
    for (name, col) in custom_pt_cols {
        let new_col = resample_attrib_column(col, &out_pt_interp);
        out.insert_attrib(AttributeDomain::Point, name, new_col)?;
    }
    out.insert_attrib(
        AttributeDomain::Point,
        "curveu",
        AttributeColumn::from_f32(out_curveu),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "tangent",
        AttributeColumn::from_vec3(out_tangent),
    )?;
    for (k, col) in &input.vertex_attribs {
        out.vertex_attribs
            .insert(k.clone(), col.gather(&vtx_gather));
    }
    for (k, col) in &input.prim_attribs {
        out.prim_attribs.insert(k.clone(), col.gather(&prim_gather));
    }
    out.detail_attribs = input.detail_attribs.clone();
    out.prototypes = input.prototypes.clone();
    for (name, grp) in &input.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => ElementGroup::new(
                AttributeDomain::Point,
                out_pt_interp
                    .iter()
                    .map(|&(a, b, alpha)| grp.mask[if alpha < 0.5 { a } else { b }])
                    .collect(),
            ),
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
        out.groups.insert(name.clone(), mapped);
    }
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 2. EXTRUDE
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExtrudeNormalMode {
    #[default]
    FaceNormal,
    AverageNormal,
    Direction,
}

fn default_extrude_dist() -> f32 {
    0.2
}

fn default_one_u32() -> u32 {
    1
}

fn default_up_3() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExtrudeParams {
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub mode: ExtrudeNormalMode,
    #[serde(default = "default_extrude_dist")]
    pub distance: f32,
    /// Optional `Primitive` or `Point` scalar (`F32`/`I32`) attribute multiplying `distance` per face/point.
    #[serde(default)]
    pub distance_attrib: Option<String>,
    #[serde(default)]
    pub inset: f32,
    /// Optional `Primitive` or `Point` scalar (`F32`/`I32`) attribute multiplying `inset` per face/point.
    #[serde(default)]
    pub inset_attrib: Option<String>,
    #[serde(default = "default_one_u32")]
    pub divisions: u32,
    #[serde(default = "default_up_3")]
    pub direction: [f32; 3],
    #[serde(default)]
    pub individual_faces: bool,
    /// Optional multi-step molding profile `[[inset_1, distance_1], [inset_2, distance_2], ...]`
    /// applied sequentially to the extruded front cap(s) (`1..=64` steps; overrides single-step `inset`/`distance` when non-empty).
    #[serde(default)]
    pub steps: Vec<[f32; 2]>,
}

impl Default for ExtrudeParams {
    fn default() -> Self {
        Self {
            group: None,
            mode: ExtrudeNormalMode::FaceNormal,
            distance: 0.2,
            distance_attrib: None,
            inset: 0.0,
            inset_attrib: None,
            divisions: 1,
            direction: [0.0, 1.0, 0.0],
            individual_faces: false,
            steps: Vec::new(),
        }
    }
}

fn read_scalar_column(
    col: &AttributeColumn,
    op: &'static str,
    param: &'static str,
) -> Result<Vec<f32>, OpError> {
    if let Some(vals) = col.as_f32() {
        for &v in vals {
            crate::limits::EvalLimits::require_finite_f32(op, param, v)?;
        }
        Ok(vals.to_vec())
    } else if let Some(vals) = col.as_i32() {
        Ok(vals.iter().map(|&v| v as f32).collect())
    } else {
        Err(OpError::InvalidParam {
            op,
            param,
            reason: format!("attribute must be F32 or I32, got {:?}", col.data_type()),
        })
    }
}

struct ExtrudeScalarField {
    per_prim: Option<Vec<f32>>,
    per_pt: Option<Vec<f32>>,
}

fn resolve_extrude_field(
    input: &Geometry,
    param_name: &'static str,
    attr_name: Option<&str>,
    selected_prims: &[bool],
    prefer_prim: bool,
) -> Result<ExtrudeScalarField, OpError> {
    let Some(name) = attr_name else {
        return Ok(ExtrudeScalarField {
            per_prim: None,
            per_pt: None,
        });
    };
    let prim_col = input.get_attrib(AttributeDomain::Primitive, name);
    let pt_col = input.get_attrib(AttributeDomain::Point, name);

    let (prim_vals, pt_vals) = if prefer_prim {
        if let Some(c) = prim_col {
            (Some(read_scalar_column(c, "extrude", param_name)?), None)
        } else if let Some(c) = pt_col {
            (None, Some(read_scalar_column(c, "extrude", param_name)?))
        } else {
            return Err(OpError::attrib_not_found(
                input, "extrude", param_name, None, name,
            ));
        }
    } else if let Some(c) = pt_col {
        (None, Some(read_scalar_column(c, "extrude", param_name)?))
    } else if let Some(c) = prim_col {
        (Some(read_scalar_column(c, "extrude", param_name)?), None)
    } else {
        return Err(OpError::attrib_not_found(
            input, "extrude", param_name, None, name,
        ));
    };

    if let Some(p_vals) = prim_vals {
        // Compute averaged per-point values over incident selected polygons for connected-patch mode
        let mut pt_sum = vec![0.0f32; input.point_count()];
        let mut pt_cnt = vec![0u32; input.point_count()];
        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if !sel {
                continue;
            }
            let v = p_vals[p_idx];
            for &pt in input.topology.prim_points(p_idx) {
                pt_sum[pt as usize] += v;
                pt_cnt[pt as usize] += 1;
            }
        }
        let per_pt: Vec<f32> = (0..input.point_count())
            .map(|i| {
                if pt_cnt[i] > 0 {
                    pt_sum[i] / pt_cnt[i] as f32
                } else {
                    1.0
                }
            })
            .collect();
        Ok(ExtrudeScalarField {
            per_prim: Some(p_vals),
            per_pt: Some(per_pt),
        })
    } else if let Some(v_pts) = pt_vals {
        // Compute averaged per-face values across polygon vertices for individual_faces mode
        let per_prim: Vec<f32> = (0..input.prim_count())
            .map(|p_idx| {
                let pts = input.topology.prim_points(p_idx);
                if pts.is_empty() {
                    1.0
                } else {
                    pts.iter().map(|&pt| v_pts[pt as usize]).sum::<f32>() / pts.len() as f32
                }
            })
            .collect();
        Ok(ExtrudeScalarField {
            per_prim: Some(per_prim),
            per_pt: Some(v_pts),
        })
    } else {
        Ok(ExtrudeScalarField {
            per_prim: None,
            per_pt: None,
        })
    }
}

/// Converts closed `Polyline` primitives into ear-clipped planar `Polygon` patches when `input`
/// contains no `Polygon` primitives, enabling direct 2-node `curve(closed=true) -> extrude` solid prisms.
fn cap_closed_polylines_for_extrude(
    input: &Geometry,
    group: Option<&str>,
    fixed_dir: Vec3,
) -> Result<Option<(Geometry, Option<String>)>, OpError> {
    let prim_count = input.prim_count();
    if (0..prim_count).any(|p| input.topology.prim_kind(p) == PrimKind::Polygon) {
        return Ok(None);
    }

    let selected_prims: Vec<bool> = match group {
        None => vec![true; prim_count],
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            match grp.domain {
                AttributeDomain::Primitive => grp.mask.as_ref().clone(),
                _ => {
                    let pt_mask = input
                        .resolve_point_mask(gname)
                        .ok_or_else(|| OpError::group_not_found(input, gname))?;
                    (0..prim_count)
                        .map(|p| {
                            let pts = input.topology.prim_points(p);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect()
                }
            }
        }
    };

    let positions = input.positions();
    let mut new_v2p: Vec<u32> = Vec::new();
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();
    let mut capped_mask: Vec<bool> = Vec::new();
    let mut converted_any = false;

    // Pre-collect selected closed polylines so coplanar nested loops (e.g. a perforated face's
    // outer + hole boundaries from `extract_curves`) are paired as outer + holes instead of
    // capping the hole as an overlapping solid disc.
    struct ClosedPolyCandidate {
        prim_idx: usize,
        ring: Vec<u32>,
        plane_n: Vec3,
        origin: Vec3,
        diag: f32,
    }
    let mut closed_cands: Vec<ClosedPolyCandidate> = Vec::new();
    let mut prim_to_cand: HashMap<usize, usize> = HashMap::new();
    for (p_idx, &sel) in selected_prims.iter().enumerate() {
        let kind = input.topology.prim_kind(p_idx);
        let pts = input.topology.prim_points(p_idx);
        if let PrimKind::Polyline { closed } = kind
            && sel
            && pts.len() >= 3
        {
            let implicitly_closed = pts.len() >= 4
                && positions[pts[0] as usize].distance(positions[*pts.last().unwrap() as usize])
                    < 1e-5;
            if closed || implicitly_closed {
                let mut ring: Vec<u32> = Vec::with_capacity(pts.len());
                for &pt in pts {
                    if ring.last().is_none_or(|&prev| {
                        positions[prev as usize].distance_squared(positions[pt as usize]) > 1e-12
                    }) {
                        ring.push(pt);
                    }
                }
                while ring.len() > 3
                    && positions[ring[0] as usize]
                        .distance_squared(positions[*ring.last().unwrap() as usize])
                        <= 1e-10
                {
                    ring.pop();
                }
                if ring.len() >= 3 {
                    let n_raw = crate::normals::polygon_newell_twice_area_vec(positions, &ring)
                        .normalize_or_zero();
                    if n_raw != Vec3::ZERO {
                        let pref = if fixed_dir.dot(n_raw).abs() > 1e-4 {
                            fixed_dir
                        } else if n_raw.z.abs() > 1e-4 {
                            Vec3::Z
                        } else if n_raw.y.abs() > 1e-4 {
                            Vec3::Y
                        } else {
                            Vec3::X
                        };
                        let plane_n = if n_raw.dot(pref) < 0.0 {
                            ring.reverse();
                            -n_raw
                        } else {
                            n_raw
                        };
                        let mut lo = Vec3::splat(f32::INFINITY);
                        let mut hi = Vec3::splat(f32::NEG_INFINITY);
                        for &idx in &ring {
                            let p = positions[idx as usize];
                            lo = lo.min(p);
                            hi = hi.max(p);
                        }
                        let diag = (hi - lo).length().max(1e-4);
                        let c_idx = closed_cands.len();
                        prim_to_cand.insert(p_idx, c_idx);
                        closed_cands.push(ClosedPolyCandidate {
                            prim_idx: p_idx,
                            origin: positions[ring[0] as usize],
                            ring,
                            plane_n,
                            diag,
                        });
                    }
                }
            }
        }
    }

    // Detect coplanar nesting among closed polyline candidates (`cand_holes[outer]` / `cand_is_hole`).
    let mut cand_is_hole = vec![false; closed_cands.len()];
    let mut cand_holes: Vec<Vec<usize>> = vec![Vec::new(); closed_cands.len()];
    if closed_cands.len() >= 2 {
        let mut visited = vec![false; closed_cands.len()];
        for seed in 0..closed_cands.len() {
            if visited[seed] {
                continue;
            }
            let base_n = closed_cands[seed].plane_n;
            let base_o = closed_cands[seed].origin;
            let mut plane_group = vec![seed];
            visited[seed] = true;
            for other in (seed + 1)..closed_cands.len() {
                if visited[other] {
                    continue;
                }
                let c = &closed_cands[other];
                let tol = (closed_cands[seed].diag.max(c.diag) * 1e-2).max(1e-3);
                if base_n.dot(c.plane_n).abs() >= 0.999
                    && (c.origin - base_o).dot(base_n).abs() <= tol
                {
                    visited[other] = true;
                    plane_group.push(other);
                }
            }
            if plane_group.len() < 2 {
                continue;
            }
            let (u_ax, _, v_ax) = crate::geometry_driven::canonical_plane_basis(base_n);
            let mut polys_2d: Vec<Vec<manifold_rust::linalg::Vec2>> =
                Vec::with_capacity(plane_group.len());
            for &ci in &plane_group {
                let p2 = closed_cands[ci]
                    .ring
                    .iter()
                    .map(|&pid| {
                        let d = positions[pid as usize] - base_o;
                        manifold_rust::linalg::Vec2::new(d.dot(u_ax) as f64, d.dot(v_ax) as f64)
                    })
                    .collect();
                polys_2d.push(p2);
            }
            let abs_areas: Vec<f64> = polys_2d
                .iter()
                .map(|p| crate::geometry_driven::signed_area_2d(p).abs())
                .collect();
            let mut depths = vec![0usize; plane_group.len()];
            for i in 0..plane_group.len() {
                let sample = polys_2d[i][0];
                let mut d = 0usize;
                for j in 0..plane_group.len() {
                    if i == j || abs_areas[j] <= abs_areas[i] + 1e-12 {
                        continue;
                    }
                    if crate::geometry_driven::point_in_poly_2d(sample, &polys_2d[j]) {
                        d += 1;
                    }
                }
                depths[i] = d;
            }
            for i in 0..plane_group.len() {
                if depths[i] % 2 == 1 {
                    // Find smallest enclosing outer loop at depth `depths[i] - 1`.
                    let sample = polys_2d[i][0];
                    let mut best_parent: Option<(usize, f64)> = None;
                    for j in 0..plane_group.len() {
                        if depths[j] + 1 == depths[i]
                            && abs_areas[j] > abs_areas[i] + 1e-12
                            && crate::geometry_driven::point_in_poly_2d(sample, &polys_2d[j])
                            && best_parent.is_none_or(|(_, ba)| abs_areas[j] < ba)
                        {
                            best_parent = Some((j, abs_areas[j]));
                        }
                    }
                    if let Some((parent_local, _)) = best_parent {
                        cand_is_hole[plane_group[i]] = true;
                        cand_holes[plane_group[parent_local]].push(plane_group[i]);
                    }
                }
            }
        }
    }

    for p_idx in 0..prim_count {
        let kind = input.topology.prim_kind(p_idx);
        let pts = input.topology.prim_points(p_idx);
        if let Some(&c_idx) = prim_to_cand.get(&p_idx) {
            if cand_is_hole[c_idx] {
                // Hole loop is triangulated together with its enclosing outer loop.
                converted_any = true;
                continue;
            }
            let cand = &closed_cands[c_idx];
            let tris = if cand_holes[c_idx].is_empty() {
                crate::loft_thicken::triangulate_planar_loop_3d(positions, &cand.ring)
            } else {
                let hole_rings: Vec<Vec<u32>> = cand_holes[c_idx]
                    .iter()
                    .map(|&hi| closed_cands[hi].ring.clone())
                    .collect();
                crate::loft_thicken::triangulate_planar_loop_with_holes_3d(
                    positions,
                    &cand.ring,
                    &hole_rings,
                    cand.plane_n,
                )?
            };
            if !tris.is_empty() {
                converted_any = true;
                for tri in tris {
                    new_v2p.extend_from_slice(&tri);
                    new_offsets.push(new_v2p.len() as u32);
                    new_kinds.push(PrimKind::Polygon);
                    prim_gather.push(cand.prim_idx);
                    capped_mask.push(true);
                }
                continue;
            }
        }
        new_v2p.extend_from_slice(pts);
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(kind);
        prim_gather.push(p_idx);
        capped_mask.push(false);
    }

    if !converted_any {
        return Ok(None);
    }

    crate::limits::EvalLimits::check_output_budget(
        "extrude",
        "inputs",
        input.point_count(),
        new_kinds.len(),
    )?;

    let prim_attribs = input
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
        .collect();
    let mut groups = BTreeMap::new();
    for (gname, grp) in &input.groups {
        match grp.domain {
            AttributeDomain::Point | AttributeDomain::Detail => {
                groups.insert(gname.clone(), grp.clone());
            }
            AttributeDomain::Primitive => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Primitive,
                        prim_gather.iter().map(|&i| grp.mask[i]).collect(),
                    ),
                );
            }
            AttributeDomain::Vertex => {}
        }
    }
    let has_uncapped = capped_mask.iter().any(|&c| !c);
    let override_group = if has_uncapped {
        groups.insert(
            "__extrude_capped".to_string(),
            ElementGroup::new(AttributeDomain::Primitive, capped_mask),
        );
        Some("__extrude_capped".to_string())
    } else {
        None
    };

    let sheet = Geometry {
        point_count: input.point_count(),
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs: input.point_attribs.clone(),
        vertex_attribs: BTreeMap::new(),
        prim_attribs,
        detail_attribs: input.detail_attribs.clone(),
        groups,
        prototypes: input.prototypes.clone(),
    };
    Ok(Some((sheet, override_group)))
}

fn extract_closed_polyline_loops(geo: &Geometry) -> Vec<Vec<Vec3>> {
    let positions = geo.positions();
    let mut loops = Vec::new();
    for p_idx in 0..geo.prim_count() {
        let PrimKind::Polyline { closed } = geo.topology.prim_kind(p_idx) else {
            continue;
        };
        let pts = geo.topology.prim_points(p_idx);
        if pts.len() < 3 {
            continue;
        }
        let is_loop = closed
            || positions[pts[0] as usize]
                .distance_squared(positions[*pts.last().unwrap() as usize])
                <= 1e-10;
        if !is_loop {
            continue;
        }
        let mut ring: Vec<Vec3> = Vec::with_capacity(pts.len());
        for &idx in pts {
            let p = positions[idx as usize];
            if ring
                .last()
                .is_none_or(|prev| prev.distance_squared(p) > 1e-10)
            {
                ring.push(p);
            }
        }
        while ring.len() >= 2 && ring[0].distance_squared(*ring.last().unwrap()) <= 1e-10 {
            ring.pop();
        }
        if ring.len() >= 3 {
            loops.push(ring);
        }
    }
    loops
}

/// Multi-input `extrude`: with 1 input behaves identically to [`eval_extrude`]; with 2+ inputs
/// treats `inputs[0]` as a closed outer profile curve and `inputs[1..]` as coplanar inner hole
/// curves, capping the perforated planar face with Eberly hole elimination and extruding into a
/// single watertight 2-manifold solid (with zero 3D CSG booleans!).
pub fn eval_extrude_with_holes(
    inputs: &[&Geometry],
    params: &ExtrudeParams,
) -> Result<Geometry, OpError> {
    if inputs.is_empty() {
        return Err(OpError::InputCountMismatch {
            op: "extrude",
            expected: "at least 1",
            actual: 0,
        });
    }
    if inputs.len() == 1 {
        return eval_extrude(inputs[0], params);
    }
    if params.group.is_some() {
        return Err(OpError::InvalidParam {
            op: "extrude",
            param: "group",
            reason: "group selection is not supported on multi-input hole-punched curve extrude"
                .to_string(),
        });
    }

    crate::limits::EvalLimits::require_finite_vec3("extrude", "direction", params.direction)?;
    let fixed_dir = {
        let d = Vec3::from_array(params.direction);
        if d.length_squared() > 1e-12 {
            d.normalize()
        } else {
            Vec3::Y
        }
    };

    let outer_loops = extract_closed_polyline_loops(inputs[0]);
    if outer_loops.is_empty() {
        return Err(OpError::InvalidParam {
            op: "extrude",
            param: "inputs",
            reason: "multi-input extrude with holes expects input 0 to contain at least 1 closed outer profile curve (found 0)".to_string(),
        });
    }

    // Collect non-empty hole curve sets from `inputs[1..]`.
    let mut extra_hole_sets: Vec<Vec<Vec<Vec3>>> = Vec::new();
    for hole_geo in &inputs[1..] {
        if hole_geo.point_count() == 0 && hole_geo.prim_count() == 0 {
            // Collapsed inset/boolean hole yields an empty geometry -> extrude solid blank plate.
            continue;
        }
        let loops = extract_closed_polyline_loops(hole_geo);
        if loops.is_empty() {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "hole input contains no closed polyline curves".to_string(),
            });
        }
        extra_hole_sets.push(loops);
    }

    // Pick reference plane from the largest-area closed loop in `inputs[0]`.
    let mut ref_idx = 0usize;
    let mut best_area2 = -1.0f32;
    let mut ref_n_raw = Vec3::ZERO;
    for (li, loop_pts) in outer_loops.iter().enumerate() {
        let ring: Vec<u32> = (0..loop_pts.len() as u32).collect();
        let n_vec = crate::normals::polygon_newell_twice_area_vec(loop_pts, &ring);
        let a2 = n_vec.length();
        if a2.is_finite() && a2 > best_area2 {
            best_area2 = a2;
            ref_idx = li;
            ref_n_raw = n_vec;
        }
    }
    let n_raw = ref_n_raw.normalize_or_zero();
    if n_raw == Vec3::ZERO {
        return Err(OpError::InvalidParam {
            op: "extrude",
            param: "inputs",
            reason: "outer profile curve is degenerate/collinear".to_string(),
        });
    }
    let pref = if fixed_dir.dot(n_raw).abs() > 1e-4 {
        fixed_dir
    } else if n_raw.z.abs() > 1e-4 {
        Vec3::Z
    } else if n_raw.y.abs() > 1e-4 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let plane_n = if n_raw.dot(pref) < 0.0 { -n_raw } else { n_raw };
    let plane_origin = outer_loops[ref_idx][0];
    let outer_diag = {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for loop_pts in &outer_loops {
            for &p in loop_pts {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        (hi - lo).length().max(1e-4)
    };
    let plane_tol = (outer_diag * 1e-2).max(1e-3);
    for loop_pts in &outer_loops {
        for &p in loop_pts {
            let d = (p - plane_origin).dot(plane_n).abs();
            if d > plane_tol {
                return Err(OpError::InvalidParam {
                    op: "extrude",
                    param: "inputs",
                    reason: format!(
                        "outer profile curve is non-planar (deviation {d:.4}m exceeds tolerance {plane_tol:.4}m)"
                    ),
                });
            }
        }
    }
    for hole_set in &extra_hole_sets {
        for loop_pts in hole_set {
            for &p in loop_pts {
                let signed_d = (p - plane_origin).dot(plane_n);
                if signed_d.abs() > plane_tol {
                    return Err(OpError::InvalidParam {
                        op: "extrude",
                        param: "inputs",
                        reason: format!(
                            "hole profile curve must be coplanar with outer curve (off-plane distance {:.4}m > tolerance {:.4}m)",
                            signed_d.abs(),
                            plane_tol
                        ),
                    });
                }
            }
        }
    }

    // Check whether any extra hole set itself contains nested loops (e.g. `offset_curve` of a
    // perforated face), which requires exact 2D boolean subtraction via Clipper2.
    let (u_ax, _, v_ax) = crate::geometry_driven::canonical_plane_basis(plane_n);
    let has_nested_holes = extra_hole_sets.iter().any(|hset| {
        if hset.len() <= 1 {
            return false;
        }
        let p2s: Vec<Vec<manifold_rust::linalg::Vec2>> = hset
            .iter()
            .map(|ring| {
                ring.iter()
                    .map(|&p| {
                        let d = p - plane_origin;
                        manifold_rust::linalg::Vec2::new(d.dot(u_ax) as f64, d.dot(v_ax) as f64)
                    })
                    .collect()
            })
            .collect();
        crate::geometry_driven::classify_loop_holes_2d(&p2s)
            .into_iter()
            .any(|is_h| is_h)
    });

    let (positions, tris) = if outer_loops.len() == 1 && !has_nested_holes {
        // Fast bit-exact path for single outer loop + simple disjoint hole loops.
        let mut positions: Vec<Vec3> = Vec::new();
        let mut outer_ring: Vec<u32> = Vec::with_capacity(outer_loops[0].len());
        for &p in &outer_loops[0] {
            outer_ring.push(positions.len() as u32);
            positions.push(p);
        }
        if n_raw.dot(pref) < 0.0 {
            outer_ring.reverse();
        }
        let mut hole_rings: Vec<Vec<u32>> = Vec::new();
        for hole_set in &extra_hole_sets {
            for loop_pts in hole_set {
                let mut ring = Vec::with_capacity(loop_pts.len());
                for &p in loop_pts {
                    let signed_d = (p - plane_origin).dot(plane_n);
                    let projected = p - plane_n * signed_d;
                    ring.push(positions.len() as u32);
                    positions.push(projected);
                }
                hole_rings.push(ring);
            }
        }
        let tris = crate::loft_thicken::triangulate_planar_loop_with_holes_3d(
            &positions,
            &outer_ring,
            &hole_rings,
            plane_n,
        )?;
        (positions, tris)
    } else {
        // Multi-loop / perforated-face path: evaluate exact 2D boolean difference
        // `(inputs[0] \ union(inputs[1..]))` via pure-Rust Clipper2, then triangulate every
        // resulting outer loop together with its immediate enclosed hole loops.
        let mut cs_result =
            crate::geometry_driven::loops_to_cross_section(&outer_loops, plane_origin, u_ax, v_ax);
        for hole_set in &extra_hole_sets {
            let cs_hole =
                crate::geometry_driven::loops_to_cross_section(hole_set, plane_origin, u_ax, v_ax);
            cs_result = cs_result.difference(&cs_hole);
        }
        let result_polys: Vec<Vec<manifold_rust::linalg::Vec2>> = cs_result
            .to_polygons()
            .into_iter()
            .filter(|p| p.len() >= 3 && crate::geometry_driven::signed_area_2d(p).abs() > 1e-10)
            .collect();
        if result_polys.is_empty() {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "inputs",
                reason: "perforated profile collapsed to empty area after subtracting hole curves"
                    .to_string(),
            });
        }
        let abs_areas: Vec<f64> = result_polys
            .iter()
            .map(|p| crate::geometry_driven::signed_area_2d(p).abs())
            .collect();
        let mut depths = vec![0usize; result_polys.len()];
        for i in 0..result_polys.len() {
            let sample = result_polys[i][0];
            let mut d = 0usize;
            for j in 0..result_polys.len() {
                if i == j || abs_areas[j] <= abs_areas[i] + 1e-12 {
                    continue;
                }
                if crate::geometry_driven::point_in_poly_2d(sample, &result_polys[j]) {
                    d += 1;
                }
            }
            depths[i] = d;
        }
        let mut child_holes: Vec<Vec<usize>> = vec![Vec::new(); result_polys.len()];
        for i in 0..result_polys.len() {
            if depths[i] % 2 == 1 {
                let sample = result_polys[i][0];
                let mut best_parent: Option<(usize, f64)> = None;
                for j in 0..result_polys.len() {
                    if depths[j] + 1 == depths[i]
                        && abs_areas[j] > abs_areas[i] + 1e-12
                        && crate::geometry_driven::point_in_poly_2d(sample, &result_polys[j])
                        && best_parent.is_none_or(|(_, ba)| abs_areas[j] < ba)
                    {
                        best_parent = Some((j, abs_areas[j]));
                    }
                }
                if let Some((p_idx, _)) = best_parent {
                    child_holes[p_idx].push(i);
                }
            }
        }

        let mut positions: Vec<Vec3> = Vec::new();
        let mut rings_3d: Vec<Vec<u32>> = Vec::with_capacity(result_polys.len());
        for poly in &result_polys {
            let mut ring = Vec::with_capacity(poly.len());
            for pt in poly {
                let p3 = plane_origin + u_ax * (pt.x as f32) + v_ax * (pt.y as f32);
                ring.push(positions.len() as u32);
                positions.push(p3);
            }
            rings_3d.push(ring);
        }

        let mut all_tris: Vec<[u32; 3]> = Vec::new();
        for i in 0..result_polys.len() {
            if !depths[i].is_multiple_of(2) {
                continue;
            }
            let mut outer_ring = rings_3d[i].clone();
            let rn = crate::normals::polygon_newell_twice_area_vec(&positions, &outer_ring)
                .normalize_or_zero();
            if rn != Vec3::ZERO && rn.dot(plane_n) < 0.0 {
                outer_ring.reverse();
            }
            let hole_rings: Vec<Vec<u32>> = child_holes[i]
                .iter()
                .map(|&hi| rings_3d[hi].clone())
                .collect();
            let sub_tris = crate::loft_thicken::triangulate_planar_loop_with_holes_3d(
                &positions,
                &outer_ring,
                &hole_rings,
                plane_n,
            )?;
            all_tris.extend(sub_tris);
        }
        (positions, all_tris)
    };
    if tris.is_empty() {
        return Err(OpError::InvalidParam {
            op: "extrude",
            param: "inputs",
            reason: "failed to triangulate perforated planar profile".to_string(),
        });
    }

    crate::limits::EvalLimits::check_output_budget(
        "extrude",
        "inputs",
        positions.len(),
        tris.len(),
    )?;
    let mut sheet = Geometry::from_points_and_polygons(positions, &tris)?;
    // Propagate any constant detail/prim material from outer curve if present.
    if let Some(mat_col) = inputs[0].get_attrib(AttributeDomain::Primitive, "material")
        && let Some(strs) = mat_col.as_strings()
        && let Some(first_mat) = strs.first()
    {
        sheet.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![first_mat.clone(); sheet.prim_count()]),
        )?;
    }

    let mut out = eval_extrude(&sheet, params)?;
    out = crate::normals::eval_normals(
        &out,
        &crate::normals::NormalsParams {
            mode: crate::normals::NormalsMode::FaceWeighted,
            crease_angle_deg: 42.0,
            weight_power: 2.0,
            ..Default::default()
        },
    )?;
    out.validate()?;
    Ok(out)
}

pub fn eval_extrude(input: &Geometry, params: &ExtrudeParams) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_vec3("extrude", "direction", params.direction)?;
    let fixed_dir = {
        let d = Vec3::from_array(params.direction);
        if d.length_squared() > 1e-12 {
            d.normalize()
        } else {
            Vec3::Y
        }
    };

    let capped_opt = cap_closed_polylines_for_extrude(input, params.group.as_deref(), fixed_dir)?;
    let from_closed_curve = capped_opt.is_some();
    let (working_input, first_group) = match &capped_opt {
        Some((sheet, Some(ovr))) => (sheet, Some(ovr.clone())),
        Some((sheet, None)) => (sheet, None),
        None => (input, params.group.clone()),
    };

    let mut out = if params.steps.is_empty() {
        let mut step_params = params.clone();
        step_params.group = first_group;
        eval_extrude_single(working_input, &step_params, false)?
    } else {
        if params.steps.len() > crate::limits::EvalLimits::MAX_EXTRUDE_DIVISIONS as usize {
            return Err(OpError::InvalidParam {
                op: "extrude",
                param: "steps",
                reason: format!(
                    "extrude steps count ({}) exceeds safety limit ({})",
                    params.steps.len(),
                    crate::limits::EvalLimits::MAX_EXTRUDE_DIVISIONS
                ),
            });
        }
        for &[s_inset, s_dist] in &params.steps {
            crate::limits::EvalLimits::require_finite_f32("extrude", "steps", s_inset)?;
            crate::limits::EvalLimits::require_finite_f32("extrude", "steps", s_dist)?;
            if s_inset.abs() <= 1e-7 && s_dist.abs() <= 1e-7 {
                return Err(OpError::InvalidParam {
                    op: "extrude",
                    param: "steps",
                    reason: "each extrude step [inset, distance] must have non-zero inset or distance to avoid zero-area faces".to_string(),
                });
            }
        }

        let mut cur: Option<Geometry> = None;
        let mut acc_side: Vec<bool> = Vec::new();
        for (step_idx, &[s_inset, s_dist]) in params.steps.iter().enumerate() {
            let mut step_params = params.clone();
            step_params.steps.clear();
            step_params.inset = s_inset;
            step_params.distance = s_dist;
            if step_idx == 0 {
                step_params.group = first_group.clone();
                let next = eval_extrude_single(working_input, &step_params, false)?;
                acc_side = next.get_group("extrude_side").map_or_else(
                    || vec![false; next.prim_count()],
                    |g| g.mask.as_ref().clone(),
                );
                cur = Some(next);
            } else {
                step_params.group = Some("extrude_front".to_string());
                step_params.distance_attrib = None;
                step_params.inset_attrib = None;
                let mut prev = cur.take().unwrap();
                prev.insert_group("__extrude_acc_side", AttributeDomain::Primitive, acc_side)?;
                let mut next = eval_extrude_single(&prev, &step_params, false)?;
                let mapped_prev = next.groups.remove("__extrude_acc_side").map_or_else(
                    || vec![false; next.prim_count()],
                    |g| g.mask.as_ref().clone(),
                );
                let step_side = next.get_group("extrude_side").map_or_else(
                    || vec![false; next.prim_count()],
                    |g| g.mask.as_ref().clone(),
                );
                acc_side = mapped_prev
                    .into_iter()
                    .zip(step_side)
                    .map(|(a, b)| a || b)
                    .collect();
                cur = Some(next);
            }
        }
        let mut finished = cur.unwrap();
        finished.insert_group("extrude_side", AttributeDomain::Primitive, acc_side)?;
        finished
    };

    out.groups.remove("__extrude_capped");
    let had_vtx_n = input.get_attrib(AttributeDomain::Vertex, "N").is_some();
    let had_pt_or_prim_n = out.get_attrib(AttributeDomain::Point, "N").is_some()
        || out.get_attrib(AttributeDomain::Primitive, "N").is_some();
    if from_closed_curve || had_vtx_n {
        out = crate::normals::eval_normals(
            &out,
            &crate::normals::NormalsParams {
                mode: crate::normals::NormalsMode::FaceWeighted,
                crease_angle_deg: 42.0,
                weight_power: 2.0,
                ..Default::default()
            },
        )?;
    } else if had_pt_or_prim_n {
        crate::normals::refresh_deformed_normals(&mut out, 42.0, 2.0)?;
    }
    out.validate()?;
    Ok(out)
}

fn eval_extrude_single(
    input: &Geometry,
    params: &ExtrudeParams,
    refresh_normals: bool,
) -> Result<Geometry, OpError> {
    let divs = crate::limits::EvalLimits::require_range_u32(
        "extrude",
        "divisions",
        params.divisions,
        1,
        crate::limits::EvalLimits::MAX_EXTRUDE_DIVISIONS,
    )? as usize;
    crate::limits::EvalLimits::require_finite_f32("extrude", "distance", params.distance)?;
    crate::limits::EvalLimits::require_finite_f32("extrude", "inset", params.inset)?;
    crate::limits::EvalLimits::require_finite_vec3("extrude", "direction", params.direction)?;
    let prim_count = input.prim_count();

    let selected_prims: Vec<bool> = match &params.group {
        None => (0..prim_count)
            .map(|p| input.topology.prim_kind(p) == PrimKind::Polygon)
            .collect(),
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            match grp.domain {
                AttributeDomain::Primitive => (0..prim_count)
                    .map(|p| grp.mask[p] && input.topology.prim_kind(p) == PrimKind::Polygon)
                    .collect(),
                _ => {
                    let pt_mask = input
                        .resolve_point_mask(gname)
                        .ok_or_else(|| OpError::group_not_found(input, gname))?;
                    (0..prim_count)
                        .map(|p| {
                            input.topology.prim_kind(p) == PrimKind::Polygon
                                && input
                                    .topology
                                    .prim_points(p)
                                    .iter()
                                    .all(|&pt| pt_mask[pt as usize])
                        })
                        .collect()
                }
            }
        }
    };

    let dist_field = resolve_extrude_field(
        input,
        "distance_attrib",
        params.distance_attrib.as_deref(),
        &selected_prims,
        params.individual_faces,
    )?;
    let inset_field = resolve_extrude_field(
        input,
        "inset_attrib",
        params.inset_attrib.as_deref(),
        &selected_prims,
        params.individual_faces,
    )?;
    let (dist_prim_scale, dist_pt_scale) = (dist_field.per_prim, dist_field.per_pt);
    let (inset_prim_scale, inset_pt_scale) = (inset_field.per_prim, inset_field.per_pt);

    if !selected_prims.iter().any(|&b| b) {
        let mut out = input.clone();
        out.insert_group(
            "extrude_front",
            AttributeDomain::Primitive,
            vec![false; prim_count],
        )?;
        out.insert_group(
            "extrude_side",
            AttributeDomain::Primitive,
            vec![false; prim_count],
        )?;
        return Ok(out);
    }

    let prim_normals = input.compute_prim_normals();
    let mut new_positions = input.positions().to_vec();
    let mut pt_gather: Vec<usize> = (0..input.point_count()).collect();

    let mut new_v2p: Vec<u32> = Vec::new();
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();
    let mut is_front_mask: Vec<bool> = Vec::new();
    let mut is_side_mask: Vec<bool> = Vec::new();

    // Copy unselected primitives untouched
    for (p_idx, &sel) in selected_prims.iter().enumerate() {
        if !sel {
            let pts = input.topology.prim_points(p_idx);
            new_v2p.extend_from_slice(pts);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(input.topology.prim_kind(p_idx));
            prim_gather.push(p_idx);
            is_front_mask.push(false);
            is_side_mask.push(false);
        }
    }

    let avg_selected_normal = {
        let mut sum = Vec3::ZERO;
        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if sel {
                sum += prim_normals[p_idx];
            }
        }
        let n = sum.normalize_or_zero();
        if n == Vec3::ZERO { Vec3::Y } else { n }
    };
    let fixed_dir = {
        let d = Vec3::from_array(params.direction);
        if d.length_squared() > 1e-12 {
            d.normalize()
        } else {
            Vec3::Y
        }
    };

    if params.individual_faces {
        let mut sel_faces = 0usize;
        let mut sel_corners = 0usize;
        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if sel {
                let len = input.topology.prim_points(p_idx).len();
                if len >= 3 {
                    sel_faces += 1;
                    sel_corners = sel_corners.saturating_add(len);
                }
            }
        }
        let est_pts = input
            .point_count()
            .saturating_add(sel_corners.saturating_mul(divs));
        let est_prims = input
            .prim_count()
            .saturating_add(sel_corners.saturating_mul(divs))
            .saturating_add(sel_faces);
        crate::limits::EvalLimits::check_output_budget("extrude", "divisions", est_pts, est_prims)?;

        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if !sel {
                continue;
            }
            let base_pts = input.topology.prim_points(p_idx);
            if base_pts.len() < 3 {
                continue;
            }
            let fn_dir = match params.mode {
                ExtrudeNormalMode::FaceNormal => prim_normals[p_idx],
                ExtrudeNormalMode::AverageNormal => avg_selected_normal,
                ExtrudeNormalMode::Direction => fixed_dir,
            };
            let centroid = base_pts
                .iter()
                .map(|&pt| input.positions()[pt as usize])
                .sum::<Vec3>()
                / base_pts.len() as f32;

            let mut rings: Vec<Vec<u32>> = Vec::with_capacity(divs + 1);
            rings.push(base_pts.to_vec());

            let face_dist = params.distance * dist_prim_scale.as_ref().map_or(1.0, |s| s[p_idx]);
            let face_inset = params.inset * inset_prim_scale.as_ref().map_or(1.0, |s| s[p_idx]);

            for step in 1..=divs {
                let frac = step as f32 / divs as f32;
                let mut ring = Vec::with_capacity(base_pts.len());
                for &orig_pt in base_pts {
                    let p0 = input.positions()[orig_pt as usize];
                    let to_center = centroid - p0;
                    let in_len = to_center.length();
                    let inset_vec = if in_len > 1e-6 {
                        (to_center / in_len)
                            * (face_inset * frac).clamp(-in_len * 0.95, in_len * 0.95)
                    } else {
                        Vec3::ZERO
                    };
                    let p_new = p0 + inset_vec + fn_dir * (face_dist * frac);
                    let idx = new_positions.len() as u32;
                    new_positions.push(p_new);
                    pt_gather.push(orig_pt as usize);
                    ring.push(idx);
                }
                rings.push(ring);
            }

            // Side quad strips
            let m = base_pts.len();
            for step in 0..divs {
                let r0 = &rings[step];
                let r1 = &rings[step + 1];
                for i in 0..m {
                    let i_next = (i + 1) % m;
                    new_v2p.extend_from_slice(&[r0[i], r0[i_next], r1[i_next], r1[i]]);
                    new_offsets.push(new_v2p.len() as u32);
                    new_kinds.push(PrimKind::Polygon);
                    prim_gather.push(p_idx);
                    is_front_mask.push(false);
                    is_side_mask.push(true);
                }
            }

            // Front cap
            let top_ring = rings.last().ok_or_else(|| OpError::InvalidParam {
                op: "extrude",
                param: "divisions",
                reason: "extrusion generated no rings".to_string(),
            })?;
            new_v2p.extend_from_slice(top_ring);
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            prim_gather.push(p_idx);
            is_front_mask.push(true);
            is_side_mask.push(false);
        }
    } else {
        // Connected-patch extrusion: find directed boundary half-edges of selected region.
        let mut selected_half_edges: HashSet<(u32, u32)> = HashSet::new();
        let mut half_edge_owner: HashMap<(u32, u32), usize> = HashMap::new();
        let mut pt_normal_acc: HashMap<u32, Vec3> = HashMap::new();
        let mut selected_pts_order: Vec<u32> = Vec::new();
        let mut seen_pts: HashSet<u32> = HashSet::new();

        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if !sel {
                continue;
            }
            let pts = input.topology.prim_points(p_idx);
            let n = pts.len();
            for i in 0..n {
                let u = pts[i];
                let v = pts[(i + 1) % n];
                selected_half_edges.insert((u, v));
                half_edge_owner.insert((u, v), p_idx);
                *pt_normal_acc.entry(u).or_insert(Vec3::ZERO) += prim_normals[p_idx];
                if seen_pts.insert(u) {
                    selected_pts_order.push(u);
                }
            }
        }

        // A directed half-edge (u -> v) on a selected face is on the patch boundary iff (v -> u) is NOT in selected_half_edges!
        let mut boundary_edges: Vec<(u32, u32, usize)> = Vec::new();
        for &(u, v) in &selected_half_edges {
            if !selected_half_edges.contains(&(v, u)) {
                let owner = half_edge_owner[&(u, v)];
                boundary_edges.push((u, v, owner));
            }
        }
        // Sort boundary edges deterministically BEFORE accumulating float inset vectors & first-edge refs!
        boundary_edges.sort_by_key(|&(u, v, p)| (p, u, v));

        let mut pt_inset_dir: HashMap<u32, Vec3> = HashMap::new();
        let mut pt_inset_first: HashMap<u32, Vec3> = HashMap::new();
        for &(u, v, owner) in &boundary_edges {
            // Inward in-plane direction perpendicular to boundary edge (u -> v) and face normal n: n x (P_v - P_u)
            let edge_dir =
                (input.positions()[v as usize] - input.positions()[u as usize]).normalize_or_zero();
            let inward = prim_normals[owner].cross(edge_dir).normalize_or_zero();
            *pt_inset_dir.entry(u).or_insert(Vec3::ZERO) += inward;
            *pt_inset_dir.entry(v).or_insert(Vec3::ZERO) += inward;
            if inward != Vec3::ZERO {
                pt_inset_first.entry(u).or_insert(inward);
                pt_inset_first.entry(v).or_insert(inward);
            }
        }

        let has_unselected_faces = selected_prims.iter().any(|&sel| !sel);
        let sel_face_count = selected_prims.iter().filter(|&&sel| sel).count();
        let bottom_cap_prims = if !has_unselected_faces && !boundary_edges.is_empty() {
            sel_face_count
        } else {
            0
        };
        let est_pts = input
            .point_count()
            .saturating_add(selected_pts_order.len().saturating_mul(divs));
        let est_prims = input
            .prim_count()
            .saturating_add(boundary_edges.len().saturating_mul(divs))
            .saturating_add(bottom_cap_prims);
        crate::limits::EvalLimits::check_output_budget("extrude", "divisions", est_pts, est_prims)?;

        // Build ring lookup: step 0 = original point; steps 1..=divs = extruded points
        let mut step_pt_maps: Vec<HashMap<u32, u32>> = Vec::with_capacity(divs + 1);
        let mut base_map = HashMap::with_capacity(selected_pts_order.len());
        for &pt in &selected_pts_order {
            base_map.insert(pt, pt);
        }
        step_pt_maps.push(base_map);

        for step in 1..=divs {
            let frac = step as f32 / divs as f32;
            let mut ring_map = HashMap::with_capacity(selected_pts_order.len());
            for &pt in &selected_pts_order {
                let p0 = input.positions()[pt as usize];
                let ext_dir = match params.mode {
                    ExtrudeNormalMode::FaceNormal => pt_normal_acc[&pt].normalize_or_zero(),
                    ExtrudeNormalMode::AverageNormal => avg_selected_normal,
                    ExtrudeNormalMode::Direction => fixed_dir,
                };
                let pt_dist =
                    params.distance * dist_pt_scale.as_ref().map_or(1.0, |s| s[pt as usize]);
                let pt_inset =
                    params.inset * inset_pt_scale.as_ref().map_or(1.0, |s| s[pt as usize]);
                let bisector = pt_inset_dir
                    .get(&pt)
                    .copied()
                    .unwrap_or(Vec3::ZERO)
                    .normalize_or_zero();
                let miter_scale = pt_inset_first
                    .get(&pt)
                    .map_or(1.0, |n0| 1.0 / bisector.dot(*n0).abs().max(0.45));
                let inset_vec = bisector * (pt_inset * frac * miter_scale);
                let p_new = p0 + inset_vec + ext_dir * (pt_dist * frac);
                let new_idx = new_positions.len() as u32;
                new_positions.push(p_new);
                pt_gather.push(pt as usize);
                ring_map.insert(pt, new_idx);
            }
            step_pt_maps.push(ring_map);
        }

        // If ALL polygons of an open sheet (like a single quad/grid) were extruded and there are NO unselected faces
        // sharing the base points, keep the base points anchored by emitting a reversed bottom cap so the extruded slab is watertight!
        let has_unselected_faces = selected_prims.iter().any(|&sel| !sel);
        if !has_unselected_faces && !boundary_edges.is_empty() {
            for (p_idx, &sel) in selected_prims.iter().enumerate() {
                if sel {
                    let rev: Vec<u32> = input
                        .topology
                        .prim_points(p_idx)
                        .iter()
                        .rev()
                        .copied()
                        .collect();
                    new_v2p.extend_from_slice(&rev);
                    new_offsets.push(new_v2p.len() as u32);
                    new_kinds.push(PrimKind::Polygon);
                    prim_gather.push(p_idx);
                    is_front_mask.push(false);
                    is_side_mask.push(false);
                }
            }
        }

        // Emit side quads along boundary half-edges
        for &(u, v, owner_p) in &boundary_edges {
            for step in 0..divs {
                let (Some(&b0), Some(&b1), Some(&t1), Some(&t0)) = (
                    step_pt_maps[step].get(&u),
                    step_pt_maps[step].get(&v),
                    step_pt_maps[step + 1].get(&v),
                    step_pt_maps[step + 1].get(&u),
                ) else {
                    return Err(OpError::InvalidParam {
                        op: "extrude",
                        param: "inputs",
                        reason: "non-manifold or incomplete boundary loop in extrude".to_string(),
                    });
                };
                new_v2p.extend_from_slice(&[b0, b1, t1, t0]);
                new_offsets.push(new_v2p.len() as u32);
                new_kinds.push(PrimKind::Polygon);
                prim_gather.push(owner_p);
                is_front_mask.push(false);
                is_side_mask.push(true);
            }
        }

        // Emit front caps on top ring
        let top_map = step_pt_maps.last().ok_or_else(|| OpError::InvalidParam {
            op: "extrude",
            param: "divisions",
            reason: "extrusion generated no step rings".to_string(),
        })?;
        for (p_idx, &sel) in selected_prims.iter().enumerate() {
            if !sel {
                continue;
            }
            let pts = input.topology.prim_points(p_idx);
            for &pt in pts {
                let mapped = *top_map.get(&pt).ok_or_else(|| OpError::InvalidParam {
                    op: "extrude",
                    param: "inputs",
                    reason: format!("missing top-ring mapping for point {pt}"),
                })?;
                new_v2p.push(mapped);
            }
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(PrimKind::Polygon);
            prim_gather.push(p_idx);
            is_front_mask.push(true);
            is_side_mask.push(false);
        }
    }

    let mut point_attribs = BTreeMap::new();
    for (k, col) in &input.point_attribs {
        if k == "P" {
            point_attribs.insert(
                "P".to_string(),
                AttributeColumn::from_vec3(new_positions.clone()),
            );
        } else {
            point_attribs.insert(k.clone(), col.gather(&pt_gather));
        }
    }

    let prim_attribs = input
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
        .collect();

    let mut groups = BTreeMap::new();
    for (gname, grp) in &input.groups {
        match grp.domain {
            AttributeDomain::Point => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Point,
                        pt_gather.iter().map(|&i| grp.mask[i]).collect(),
                    ),
                );
            }
            AttributeDomain::Primitive => {
                groups.insert(
                    gname.clone(),
                    ElementGroup::new(
                        AttributeDomain::Primitive,
                        prim_gather.iter().map(|&i| grp.mask[i]).collect(),
                    ),
                );
            }
            AttributeDomain::Detail => {
                groups.insert(gname.clone(), grp.clone());
            }
            AttributeDomain::Vertex => {}
        }
    }
    groups.insert(
        "extrude_front".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, is_front_mask),
    );
    groups.insert(
        "extrude_side".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, is_side_mask),
    );

    let mut out = Geometry {
        point_count: new_positions.len(),
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs,
        // Drop stale vertex normals/UVs since topology changed; recompute sharp or smooth normals on demand
        vertex_attribs: BTreeMap::new(),
        prim_attribs,
        detail_attribs: input.detail_attribs.clone(),
        groups,
        prototypes: input.prototypes.clone(),
    };
    let had_any_normals = input.get_attrib(AttributeDomain::Vertex, "N").is_some()
        || input.get_attrib(AttributeDomain::Point, "N").is_some()
        || input.get_attrib(AttributeDomain::Primitive, "N").is_some();
    if refresh_normals && had_any_normals {
        let empty_hard = HashSet::new();
        let vtx_n = crate::normals::compute_polygon_vertex_normals(
            &out,
            crate::normals::NormalsMode::FaceWeighted,
            42.0,
            2.0,
            &empty_hard,
        );
        out.insert_attrib(
            AttributeDomain::Vertex,
            "N",
            AttributeColumn::from_vec3(vtx_n),
        )?;
        if out.get_attrib(AttributeDomain::Point, "N").is_some()
            || out.get_attrib(AttributeDomain::Primitive, "N").is_some()
        {
            crate::normals::refresh_deformed_normals(&mut out, 42.0, 2.0)?;
        }
    }
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 3. PARALLEL-TRANSPORT (BISHOP FRAME) SWEEP
// ============================================================================

fn default_sweep_radius() -> f32 {
    0.04
}

fn default_sweep_sides() -> u32 {
    8
}

fn default_true() -> bool {
    true
}

/// Parameters for `sweep`: sweeps either a circular tube (1 input) or custom 2D cross-section profile (2 inputs) along backbone curves.
///
/// Frame convention for 2-input `sweep`: profile `+X` maps **inward** on counter-clockwise (CCW) closed horizontal paths
/// and **outward** on clockwise (CW) closed paths (with profile `+Y` aligned with `+Y`/frame up). For sharp closed corners,
/// chamfer corner points and `resample` the backbone for clean mitering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepParams {
    #[serde(default = "default_sweep_radius")]
    pub radius: f32,
    /// Optional backbone `Point` scalar (`F32`/`I32`) attribute multiplying cross-section radius per station.
    /// Defaults to reading implicit `@pscale` when omitted.
    #[serde(default)]
    pub radius_attrib: Option<String>,
    #[serde(default = "default_sweep_sides")]
    pub sides: u32,
    #[serde(default = "default_one")]
    pub scale_start: f32,
    #[serde(default = "default_one")]
    pub scale_end: f32,
    #[serde(default)]
    pub twist_deg: f32,
    /// Optional backbone `Point` scalar (`F32`/`I32`) attribute multiplying `twist_deg` per station
    /// (replacing linear `@curveu` ramp so twist can vary organically along roots, ropes, or fluted vines).
    #[serde(default)]
    pub twist_attrib: Option<String>,
    #[serde(default = "default_true")]
    pub caps: bool,
    #[serde(default)]
    pub material: Option<String>,
}

impl Default for SweepParams {
    fn default() -> Self {
        Self {
            radius: 0.04,
            radius_attrib: None,
            sides: 8,
            scale_start: 1.0,
            scale_end: 1.0,
            twist_deg: 0.0,
            twist_attrib: None,
            caps: true,
            material: None,
        }
    }
}

pub fn eval_sweep(
    backbone: &Geometry,
    cross_section: Option<&Geometry>,
    params: &SweepParams,
) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_f32("sweep", "scale_start", params.scale_start)?;
    crate::limits::EvalLimits::require_finite_f32("sweep", "scale_end", params.scale_end)?;
    crate::limits::EvalLimits::require_finite_f32("sweep", "twist_deg", params.twist_deg)?;
    // Extract 2D cross-section profile points (x, y) and whether profile loop is closed.
    let (profile_2d, profile_closed): (Vec<Vec2>, bool) = if let Some(cs) = cross_section {
        if cs.point_count() < 2 {
            return Err(OpError::InvalidParam {
                op: "sweep",
                param: "cross_section",
                reason: "second input cross-section must have at least 2 points".to_string(),
            });
        }
        if cs.point_count() > crate::limits::EvalLimits::MAX_SWEEP_PROFILE_POINTS {
            return Err(OpError::InvalidParam {
                op: "sweep",
                param: "cross_section",
                reason: format!(
                    "cross-section point count ({}) exceeds safety limit ({})",
                    cs.point_count(),
                    crate::limits::EvalLimits::MAX_SWEEP_PROFILE_POINTS
                ),
            });
        }
        let closed = if cs.prim_count() > 0 {
            match cs.topology.prim_kind(0) {
                PrimKind::Polygon => true,
                PrimKind::Polyline { closed } => closed,
                PrimKind::Instance { .. } => false,
            }
        } else {
            true
        };
        let cs_pos = cs.positions();
        // Use XY if Y extent > Z extent, else XZ
        let bounds = cs.compute_bounds().ok_or_else(|| OpError::InvalidParam {
            op: "sweep",
            param: "inputs",
            reason: "cross-section geometry has empty bounds".to_string(),
        })?;
        let size = bounds.size_vec();
        let use_xy = size.y >= size.z;
        let pts = if cs.prim_count() > 0 {
            cs.topology
                .prim_points(0)
                .iter()
                .map(|&i| {
                    let p = cs_pos[i as usize];
                    if use_xy {
                        Vec2::new(p.x, p.y)
                    } else {
                        Vec2::new(p.x, p.z)
                    }
                })
                .collect()
        } else {
            cs_pos
                .iter()
                .map(|&p| {
                    if use_xy {
                        Vec2::new(p.x, p.y)
                    } else {
                        Vec2::new(p.x, p.z)
                    }
                })
                .collect()
        };
        (pts, closed)
    } else {
        if params.sides < 3 || params.sides > crate::limits::EvalLimits::MAX_SWEEP_SIDES {
            return Err(OpError::InvalidParam {
                op: "sweep",
                param: "sides",
                reason: format!(
                    "sides must be in 3..={}, got {}",
                    crate::limits::EvalLimits::MAX_SWEEP_SIDES,
                    params.sides
                ),
            });
        }
        if !params.radius.is_finite() || params.radius <= 0.0 {
            return Err(OpError::InvalidParam {
                op: "sweep",
                param: "radius",
                reason: format!("radius must be > 0, got {}", params.radius),
            });
        }
        let k = params.sides as usize;
        let pts = (0..k)
            .map(|i| {
                let a = std::f32::consts::TAU * (i as f32 / k as f32);
                Vec2::new(params.radius * libm::cosf(a), params.radius * libm::sinf(a))
            })
            .collect();
        (pts, true)
    };

    // Collect polyline chains from backbone (or fallback to all points as 1 open polyline if 0 prims)
    let mut chains: Vec<(Vec<u32>, bool)> = Vec::new();
    for p_idx in 0..backbone.prim_count() {
        if let PrimKind::Polyline { closed } = backbone.topology.prim_kind(p_idx) {
            let pts = backbone.topology.prim_points(p_idx);
            if pts.len() >= 2 {
                chains.push((pts.to_vec(), closed));
            }
        }
    }
    if chains.is_empty() && backbone.point_count() >= 2 {
        chains.push(((0..backbone.point_count() as u32).collect(), false));
    }
    if chains.is_empty() {
        return Err(OpError::InvalidParam {
            op: "sweep",
            param: "inputs[0]",
            reason: "backbone input contains no polyline with >= 2 points".to_string(),
        });
    }

    let bb_pos = backbone.positions();
    let bb_radius_scale: Option<Vec<f32>> = if let Some(rname) = params.radius_attrib.as_deref() {
        let col = backbone
            .get_attrib(AttributeDomain::Point, rname)
            .ok_or_else(|| {
                OpError::attrib_not_found(
                    backbone,
                    "sweep",
                    "radius_attrib",
                    Some(AttributeDomain::Point),
                    rname,
                )
            })?;
        Some(read_scalar_column(col, "sweep", "radius_attrib")?)
    } else {
        backbone
            .get_attrib(AttributeDomain::Point, "pscale")
            .and_then(AttributeColumn::as_f32)
            .map(|s| s.to_vec())
    };
    let bb_twist_scale: Option<Vec<f32>> = if let Some(tname) = params.twist_attrib.as_deref() {
        let col = backbone
            .get_attrib(AttributeDomain::Point, tname)
            .ok_or_else(|| {
                OpError::attrib_not_found(
                    backbone,
                    "sweep",
                    "twist_attrib",
                    Some(AttributeDomain::Point),
                    tname,
                )
            })?;
        Some(read_scalar_column(col, "sweep", "twist_attrib")?)
    } else {
        None
    };
    let bb_normals = backbone
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);

    let mut out_positions: Vec<Vec3> = Vec::new();
    let mut out_normals: Vec<Vec3> = Vec::new();
    let mut out_curveu: Vec<f32> = Vec::new();
    let mut out_pt_src_backbone: Vec<usize> = Vec::new();
    let mut out_polys: Vec<Vec<u32>> = Vec::new();
    let mut out_vtx_uvs: Vec<Vec2> = Vec::new();

    let k_len = profile_2d.len();
    if k_len < 2 || (profile_closed && k_len < 3) {
        return Err(OpError::InvalidParam {
            op: "sweep",
            param: "cross_section",
            reason: format!(
                "cross-section primitive requires at least {} profile points, got {k_len}",
                if profile_closed { 3 } else { 2 }
            ),
        });
    }
    if k_len > crate::limits::EvalLimits::MAX_SWEEP_PROFILE_POINTS {
        return Err(OpError::InvalidParam {
            op: "sweep",
            param: "cross_section",
            reason: format!(
                "cross-section point count ({k_len}) exceeds safety limit ({})",
                crate::limits::EvalLimits::MAX_SWEEP_PROFILE_POINTS
            ),
        });
    }
    let seg_around = if profile_closed { k_len } else { k_len - 1 };
    let total_stations: usize = chains.iter().map(|(c, _)| c.len()).sum();
    let total_steps_along: usize = chains
        .iter()
        .map(|(c, closed)| {
            if *closed {
                c.len()
            } else {
                c.len().saturating_sub(1)
            }
        })
        .sum();
    let cap_prims = if params.caps && profile_closed {
        chains
            .iter()
            .filter(|(_, closed)| !*closed)
            .count()
            .saturating_mul(2)
    } else {
        0
    };
    let est_pts = total_stations.saturating_mul(k_len);
    let est_prims = total_steps_along
        .saturating_mul(seg_around)
        .saturating_add(cap_prims);
    crate::limits::EvalLimits::check_output_budget("sweep", "inputs", est_pts, est_prims)?;

    for (chain, path_closed) in chains {
        let m = chain.len();
        let path_pts: Vec<Vec3> = chain.iter().map(|&idx| bb_pos[idx as usize]).collect();

        // Compute normalized arc length along this chain
        let mut cum = vec![0.0f32; m];
        for i in 1..m {
            cum[i] = cum[i - 1] + path_pts[i].distance(path_pts[i - 1]);
        }
        let total_len = if path_closed {
            (cum[m - 1] + path_pts[0].distance(path_pts[m - 1])).max(1e-8)
        } else {
            cum[m - 1].max(1e-8)
        };
        let u_vals: Vec<f32> = cum
            .into_iter()
            .map(|s| (s / total_len).clamp(0.0, 1.0))
            .collect();

        // Compute smooth unit tangents along chain
        let mut tangents = Vec::with_capacity(m);
        for i in 0..m {
            let t = if path_closed {
                (path_pts[(i + 1) % m] - path_pts[(i + m - 1) % m]).normalize_or_zero()
            } else if i == 0 {
                (path_pts[1] - path_pts[0]).normalize_or_zero()
            } else if i == m - 1 {
                (path_pts[m - 1] - path_pts[m - 2]).normalize_or_zero()
            } else {
                let d0 = (path_pts[i] - path_pts[i - 1]).normalize_or_zero();
                let d1 = (path_pts[i + 1] - path_pts[i]).normalize_or_zero();
                (d0 + d1).normalize_or_zero()
            };
            tangents.push(if t == Vec3::ZERO { Vec3::Y } else { t });
        }

        // Parallel Transport (Bishop Frame) along tangents
        let mut u_axis = if let Some(ns) = bb_normals {
            let n0 = ns[chain[0] as usize];
            (n0 - tangents[0] * n0.dot(tangents[0])).normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        if u_axis == Vec3::ZERO {
            let ref_up = if tangents[0].y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            };
            u_axis = ref_up.cross(tangents[0]).normalize_or_zero();
        }

        let mut frames: Vec<(Vec3, Vec3, Vec3)> = Vec::with_capacity(m);
        for i in 0..m {
            if i > 0 {
                let rot = Quat::from_rotation_arc(tangents[i - 1], tangents[i]);
                u_axis = rot * u_axis;
                u_axis = (u_axis - tangents[i] * u_axis.dot(tangents[i])).normalize_or_zero();
                if u_axis == Vec3::ZERO {
                    let ref_up = if tangents[i].y.abs() < 0.9 {
                        Vec3::Y
                    } else {
                        Vec3::X
                    };
                    u_axis = ref_up.cross(tangents[i]).normalize_or_zero();
                }
            }
            let twist_factor = bb_twist_scale
                .as_ref()
                .map_or(u_vals[i], |tw| tw[chain[i] as usize]);
            let twist_rad = params.twist_deg.to_radians() * twist_factor;
            let twisted_u = if twist_rad.abs() > 1e-7 {
                Quat::from_axis_angle(tangents[i], twist_rad) * u_axis
            } else {
                u_axis
            };
            let v_axis = tangents[i].cross(twisted_u).normalize_or_zero();
            frames.push((twisted_u, v_axis, tangents[i]));
        }

        // Emit station rings (collapsing zero-scale tips into single watertight apex point!)
        let mut station_rings: Vec<Vec<u32>> = Vec::with_capacity(m);
        for i in 0..m {
            let u_param = u_vals[i];
            let taper = params.scale_start + (params.scale_end - params.scale_start) * u_param;
            let psc = bb_radius_scale
                .as_ref()
                .map_or(1.0, |ps| ps[chain[i] as usize]);
            let scale = (taper * psc).max(0.0);
            let (fu, fv, ft) = frames[i];

            if scale <= 1e-6 && !path_closed && (i == 0 || i == m - 1) {
                let apex_idx = out_positions.len() as u32;
                out_positions.push(path_pts[i]);
                out_normals.push(if i == 0 { -ft } else { ft });
                out_curveu.push(u_param);
                out_pt_src_backbone.push(chain[i] as usize);
                station_rings.push(vec![apex_idx; k_len]);
            } else {
                let mut ring = Vec::with_capacity(k_len);
                for &p2 in &profile_2d {
                    let radial = fu * p2.x + fv * p2.y;
                    let idx = out_positions.len() as u32;
                    out_positions.push(path_pts[i] + radial * scale);
                    out_normals.push(radial.normalize_or_zero());
                    out_curveu.push(u_param);
                    out_pt_src_backbone.push(chain[i] as usize);
                    ring.push(idx);
                }
                station_rings.push(ring);
            }
        }

        let steps_along = if path_closed { m } else { m - 1 };
        for s in 0..steps_along {
            let s_next = (s + 1) % m;
            let r0 = &station_rings[s];
            let r1 = &station_rings[s_next];
            let v0 = u_vals[s];
            let v1 = if path_closed && s + 1 == m {
                1.0
            } else {
                u_vals[s_next]
            };
            let r0_collapsed = r0.len() > 1 && r0[0] == r0[1];
            let r1_collapsed = r1.len() > 1 && r1[0] == r1[1];

            for j in 0..seg_around {
                let j_next = (j + 1) % k_len;
                let u0 = j as f32 / seg_around as f32;
                let u1 = (j + 1) as f32 / seg_around as f32;

                if r0_collapsed && r1_collapsed {
                    continue;
                } else if r0_collapsed {
                    out_polys.push(vec![r0[0], r1[j_next], r1[j]]);
                    out_vtx_uvs.extend_from_slice(&[
                        Vec2::new((u0 + u1) * 0.5, v0),
                        Vec2::new(u1, v1),
                        Vec2::new(u0, v1),
                    ]);
                } else if r1_collapsed {
                    out_polys.push(vec![r0[j], r0[j_next], r1[0]]);
                    out_vtx_uvs.extend_from_slice(&[
                        Vec2::new(u0, v0),
                        Vec2::new(u1, v0),
                        Vec2::new((u0 + u1) * 0.5, v1),
                    ]);
                } else {
                    out_polys.push(vec![r0[j], r0[j_next], r1[j_next], r1[j]]);
                    out_vtx_uvs.extend_from_slice(&[
                        Vec2::new(u0, v0),
                        Vec2::new(u1, v0),
                        Vec2::new(u1, v1),
                        Vec2::new(u0, v1),
                    ]);
                }
            }
        }

        if params.caps && profile_closed && !path_closed {
            // Compute 2D signed area of `profile_2d` so both start and end cap UVs always have
            // positive (+CCW) winding and never trigger `uv_flipped_faces` under `--strict`.
            let mut prof_area2 = 0.0f32;
            for i in 0..profile_2d.len() {
                let p0 = profile_2d[i];
                let p1 = profile_2d[(i + 1) % profile_2d.len()];
                prof_area2 += p0.x * p1.y - p1.x * p0.y;
            }
            let uv_scale = params.radius.max(1e-5) * 2.0;
            let first_ring = &station_rings[0];
            if first_ring.len() >= 3 && first_ring[0] != first_ring[1] {
                let cap: Vec<u32> = first_ring.iter().rev().copied().collect();
                let mirror_x = if prof_area2 >= 0.0 { -1.0 } else { 1.0 };
                for &p2 in profile_2d.iter().rev() {
                    let uv = Vec2::new(p2.x * mirror_x, p2.y) / uv_scale + Vec2::splat(0.5);
                    out_vtx_uvs.push(uv);
                }
                out_polys.push(cap);
            }
            let last_ring = &station_rings[m - 1];
            if last_ring.len() >= 3 && last_ring[0] != last_ring[1] {
                let cap = last_ring.clone();
                let mirror_x = if prof_area2 >= 0.0 { 1.0 } else { -1.0 };
                for &p2 in &profile_2d {
                    let uv = Vec2::new(p2.x * mirror_x, p2.y) / uv_scale + Vec2::splat(0.5);
                    out_vtx_uvs.push(uv);
                }
                out_polys.push(cap);
            }
        }
    }

    let prim_count = out_polys.len();
    let mut geo = Geometry::from_points_and_polygons(out_positions, &out_polys)?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(out_normals),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "curveu",
        AttributeColumn::from_f32(out_curveu),
    )?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(out_vtx_uvs),
    )?;
    if let Some(mat) = &params.material
        && !mat.trim().is_empty()
    {
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![mat.trim().to_string(); prim_count]),
        )?;
    }
    // Generically inherit all custom Point attributes (e.g. @root_dist, @branch_depth, @Cd)
    // and Point groups (e.g. `branch_twigs`, `branch_roots`) from the backbone curve onto swept vertices.
    // Skip `@pscale`, which `sweep` has already consumed into the tube cross-section radius (and may be
    // `0.0` at tapered twig tips, which would otherwise collapse downstream `scatter -> copy_to_points`!).
    for (attr_name, col) in &backbone.point_attribs {
        if matches!(attr_name.as_str(), "P" | "N" | "curveu" | "pscale") {
            continue;
        }
        geo.insert_attrib(
            AttributeDomain::Point,
            attr_name.clone(),
            col.gather(&out_pt_src_backbone),
        )?;
    }
    for (grp_name, grp) in &backbone.groups {
        if grp.domain == AttributeDomain::Point {
            let mask: Vec<bool> = out_pt_src_backbone
                .iter()
                .map(|&idx| grp.mask[idx])
                .collect();
            geo.insert_group(grp_name.clone(), AttributeDomain::Point, mask)?;
        }
    }
    Ok(geo)
}

// ============================================================================
// 4. SURFACE-MESH DIJKSTRA GEODESIC SHORTEST PATH
// ============================================================================

fn default_normal_offset() -> f32 {
    0.006
}

fn default_bridge_distance() -> f32 {
    0.06
}

fn default_bridge_penalty() -> f32 {
    2.5
}

fn default_smooth_iters() -> u32 {
    2
}

fn default_max_seg_len() -> f32 {
    0.06
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShortestPathParams {
    #[serde(default)]
    pub start_pos: Option<[f32; 3]>,
    #[serde(default)]
    pub end_pos: Option<[f32; 3]>,
    #[serde(default)]
    pub start_group: Option<String>,
    #[serde(default)]
    pub end_group: Option<String>,
    /// Optional ordered sequence of `>= 2` 3D waypoints routed sequentially into one continuous surface vine path.
    #[serde(default)]
    pub waypoints: Vec<[f32; 3]>,
    /// Optional Point `F32` attribute adding meandering cost (`edge_cost = len * (1 + cost_weight * max(0, cost))`).
    #[serde(default)]
    pub cost_attrib: Option<String>,
    #[serde(default = "default_one")]
    pub cost_weight: f32,
    /// Offset distance along surface normal `@N` so downstream swept vines sit cleanly on top of the surface.
    #[serde(default = "default_normal_offset")]
    pub normal_offset: f32,
    /// Spatial seam-bridging radius allowing paths to climb across multi-part assembly seams (`0.0` = strict mesh edges only).
    #[serde(default = "default_bridge_distance")]
    pub bridge_distance: f32,
    #[serde(default = "default_bridge_penalty")]
    pub bridge_penalty: f32,
    #[serde(default = "default_smooth_iters")]
    pub smooth_iterations: u32,
    /// Subdivides coarse CAD edges into uniform intervals (`<= 0.0` disables resampling) so downstream `attrib_noise` and `sweep` taper smoothly.
    #[serde(default = "default_max_seg_len")]
    pub max_segment_length: f32,
    /// Optional pre-refinement edge threshold on coarse input triangles before running Dijkstra (caps at 100k tris).
    #[serde(default)]
    pub prerefine_max_edge: Option<f32>,
}

impl Default for ShortestPathParams {
    fn default() -> Self {
        Self {
            start_pos: None,
            end_pos: None,
            start_group: None,
            end_group: None,
            waypoints: Vec::new(),
            cost_attrib: None,
            cost_weight: 1.0,
            normal_offset: default_normal_offset(),
            bridge_distance: default_bridge_distance(),
            bridge_penalty: default_bridge_penalty(),
            smooth_iterations: default_smooth_iters(),
            max_segment_length: default_max_seg_len(),
            prerefine_max_edge: None,
        }
    }
}

fn prerefine_surface_mesh(surface: &Geometry, max_edge: f32) -> Result<Geometry, OpError> {
    const MAX_PREREFINE_TRIS: usize = 100_000;
    const MAX_PASSES: usize = 8;

    let sorted_edge = |u: u32, v: u32| -> (u32, u32) { if u < v { (u, v) } else { (v, u) } };

    let mut positions = surface.positions().to_vec();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for prim_idx in 0..surface.prim_count() {
        if surface.topology.prim_kind(prim_idx) != PrimKind::Polygon {
            continue;
        }
        let pts = surface.topology.prim_points(prim_idx);
        if pts.len() < 3 {
            continue;
        }
        for i in 1..(pts.len() - 1) {
            tris.push([pts[0], pts[i], pts[i + 1]]);
        }
    }
    if tris.is_empty() {
        return Ok(surface.clone());
    }

    let mut point_split_pairs: Vec<(usize, usize)> = Vec::new();
    for _pass in 0..MAX_PASSES {
        if tris.len() * 2 >= MAX_PREREFINE_TRIS {
            break;
        }
        let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
        for &[a, b, c] in &tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = sorted_edge(u, v);
                if !edge_mid.contains_key(&key)
                    && positions[u as usize].distance(positions[v as usize]) > max_edge
                {
                    let m_idx = positions.len() as u32;
                    positions.push((positions[u as usize] + positions[v as usize]) * 0.5);
                    edge_mid.insert(key, m_idx);
                    point_split_pairs.push((u as usize, v as usize));
                }
            }
        }
        if edge_mid.is_empty() {
            break;
        }
        let mut next_tris = Vec::with_capacity((tris.len() * 2).min(MAX_PREREFINE_TRIS));
        for &[a, b, c] in &tris {
            let mab = edge_mid.get(&sorted_edge(a, b)).copied();
            let mbc = edge_mid.get(&sorted_edge(b, c)).copied();
            let mca = edge_mid.get(&sorted_edge(c, a)).copied();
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

    let polys: Vec<Vec<u32>> = tris.iter().map(|t| t.to_vec()).collect();
    let mut out = Geometry::from_points_and_polygons(positions, &polys)?;
    // Propagate Point attributes (`N`, `cost_attrib`, etc.) in chronological midpoint order.
    for (name, col) in &surface.point_attribs {
        if name == "P" {
            continue;
        }
        let mut new_col = col.clone();
        match &mut new_col {
            AttributeColumn::F32(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, b) in &point_split_pairs {
                    let mid = 0.5 * (v[a] + v[b]);
                    v.push(mid);
                }
            }
            AttributeColumn::I32(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, _) in &point_split_pairs {
                    let val = v[a];
                    v.push(val);
                }
            }
            AttributeColumn::Bool(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, b) in &point_split_pairs {
                    let val = v[a] && v[b];
                    v.push(val);
                }
            }
            AttributeColumn::Vec2(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, b) in &point_split_pairs {
                    let mid = 0.5 * (v[a] + v[b]);
                    v.push(mid);
                }
            }
            AttributeColumn::Vec3(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, b) in &point_split_pairs {
                    let mid = 0.5 * (v[a] + v[b]);
                    v.push(mid);
                }
            }
            AttributeColumn::Vec4(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, b) in &point_split_pairs {
                    let mid = 0.5 * (v[a] + v[b]);
                    v.push(mid);
                }
            }
            AttributeColumn::Quat(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, b) in &point_split_pairs {
                    let qa = v[a];
                    let qb = if qa.dot(v[b]) < 0.0 { -v[b] } else { v[b] };
                    let mid = polyinvoker_geo::normalize_quat_safe(qa.lerp(qb, 0.5));
                    v.push(mid);
                }
            }
            AttributeColumn::String(arc_v) => {
                let v = std::sync::Arc::make_mut(arc_v);
                for &(a, _) in &point_split_pairs {
                    let val = v[a].clone();
                    v.push(val);
                }
            }
        }
        out.insert_attrib(AttributeDomain::Point, name.clone(), new_col)?;
    }
    for (name, grp) in &surface.groups {
        if grp.domain == AttributeDomain::Point {
            let mut mask = grp.mask.as_ref().clone();
            for &(a, b) in &point_split_pairs {
                mask.push(mask[a] && mask[b]);
            }
            out.insert_group(name.clone(), AttributeDomain::Point, mask)?;
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq)]
struct HeapState {
    cost: f32,
    node: u32,
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn nearest_point_idx(positions: &[Vec3], query: Vec3) -> u32 {
    let mut best_idx = 0u32;
    let mut best_d2 = f32::MAX;
    for (i, &p) in positions.iter().enumerate() {
        let d2 = p.distance_squared(query);
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = i as u32;
        }
    }
    best_idx
}

fn run_dijkstra(
    adj: &[Vec<(u32, f32)>],
    sources: &[u32],
    targets: &HashSet<u32>,
) -> Option<Vec<u32>> {
    let n = adj.len();
    let mut dist = vec![f32::INFINITY; n];
    let mut prev = vec![u32::MAX; n];
    let mut heap = BinaryHeap::new();

    for &s in sources {
        dist[s as usize] = 0.0;
        heap.push(HeapState { cost: 0.0, node: s });
    }

    let mut reached_target: Option<u32> = None;
    while let Some(HeapState { cost, node }) = heap.pop() {
        if cost > dist[node as usize] {
            continue;
        }
        if targets.contains(&node) {
            reached_target = Some(node);
            break;
        }
        for &(next, w) in &adj[node as usize] {
            let next_cost = cost + w;
            if next_cost < dist[next as usize] {
                dist[next as usize] = next_cost;
                prev[next as usize] = node;
                heap.push(HeapState {
                    cost: next_cost,
                    node: next,
                });
            }
        }
    }

    let end = reached_target?;
    let mut path = Vec::new();
    let mut cur = end;
    let max_hops = adj.len();
    while cur != u32::MAX {
        if path.len() > max_hops {
            return None;
        }
        path.push(cur);
        cur = prev[cur as usize];
    }
    path.reverse();
    Some(path)
}

pub fn eval_shortest_path(
    surface: &Geometry,
    params: &ShortestPathParams,
) -> Result<Geometry, OpError> {
    if !params.cost_weight.is_finite() || params.cost_weight < 0.0 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "cost_weight",
            reason: format!(
                "cost_weight must be finite and >= 0, got {}",
                params.cost_weight
            ),
        });
    }
    if !params.bridge_distance.is_finite() || params.bridge_distance < 0.0 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "bridge_distance",
            reason: format!(
                "bridge_distance must be finite and >= 0, got {}",
                params.bridge_distance
            ),
        });
    }
    if !params.bridge_penalty.is_finite() || params.bridge_penalty < 1.0 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "bridge_penalty",
            reason: format!(
                "bridge_penalty must be finite and >= 1.0, got {}",
                params.bridge_penalty
            ),
        });
    }
    if !params.max_segment_length.is_finite() || params.max_segment_length < 0.0 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "max_segment_length",
            reason: format!(
                "max_segment_length must be finite and >= 0, got {}",
                params.max_segment_length
            ),
        });
    }
    crate::limits::EvalLimits::require_finite_f32(
        "shortest_path",
        "normal_offset",
        params.normal_offset,
    )?;
    let smooth_iters = crate::limits::EvalLimits::require_range_u32(
        "shortest_path",
        "smooth_iterations",
        params.smooth_iterations,
        0,
        16,
    )?;
    if params.waypoints.len() > 256 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "waypoints",
            reason: format!(
                "waypoints count ({}) exceeds safety limit (256)",
                params.waypoints.len()
            ),
        });
    }
    for &wp in &params.waypoints {
        crate::limits::EvalLimits::require_finite_vec3("shortest_path", "waypoints", wp)?;
    }
    if let Some(sp) = params.start_pos {
        crate::limits::EvalLimits::require_finite_vec3("shortest_path", "start_pos", sp)?;
    }
    if let Some(ep) = params.end_pos {
        crate::limits::EvalLimits::require_finite_vec3("shortest_path", "end_pos", ep)?;
    }

    let refined_holder: Geometry;
    let surface = if let Some(max_edge) = params.prerefine_max_edge {
        if !max_edge.is_finite() || max_edge <= 1e-4 {
            return Err(OpError::InvalidParam {
                op: "shortest_path",
                param: "prerefine_max_edge",
                reason: format!("prerefine_max_edge must be finite and > 0.0001, got {max_edge}"),
            });
        }
        refined_holder = prerefine_surface_mesh(surface, max_edge)?;
        &refined_holder
    } else {
        surface
    };
    let pt_count = surface.point_count();
    if pt_count < 2 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "inputs[0]",
            reason: "surface mesh must have at least 2 points".to_string(),
        });
    }

    let positions = surface.positions();
    let cost_col: Option<&[f32]> = match &params.cost_attrib {
        Some(cname) => Some(
            surface
                .get_attrib(AttributeDomain::Point, cname)
                .and_then(AttributeColumn::as_f32)
                .ok_or_else(|| {
                    OpError::attrib_not_found(
                        surface,
                        "shortest_path",
                        "cost_attrib",
                        Some(AttributeDomain::Point),
                        cname,
                    )
                })?,
        ),
        None => None,
    };

    // Build weighted adjacency list over mesh edges
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); pt_count];
    let mut existing_edges: HashSet<(u32, u32)> = HashSet::new();

    let edge_weight = |u: u32, v: u32, penalty: f32| -> f32 {
        let len = positions[u as usize]
            .distance(positions[v as usize])
            .max(1e-6);
        let extra = cost_col.map_or(0.0, |c| {
            params.cost_weight * (0.5 * (c[u as usize] + c[v as usize])).max(0.0)
        });
        len * penalty * (1.0 + extra)
    };

    for prim_idx in 0..surface.prim_count() {
        let pts = surface.topology.prim_points(prim_idx);
        let closed = match surface.topology.prim_kind(prim_idx) {
            PrimKind::Polygon => true,
            PrimKind::Polyline { closed } => closed,
            PrimKind::Instance { .. } => continue,
        };
        if pts.len() < 2 {
            continue;
        }
        let segs = if closed { pts.len() } else { pts.len() - 1 };
        for i in 0..segs {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if existing_edges.insert(key) {
                let w = edge_weight(u, v, 1.0);
                adj[u as usize].push((v, w));
                adj[v as usize].push((u, w));
            }
        }
    }

    // Optional spatial seam-bridging across nearby multi-part assembly components
    if params.bridge_distance > 0.0 {
        let r = params.bridge_distance;
        let r2 = r * r;
        let inv = 1.0 / r as f64;
        const CELL_LO: f64 = (i64::MIN + 2) as f64;
        const CELL_HI: f64 = (i64::MAX - 2) as f64;
        let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        for (idx, &p) in positions.iter().enumerate() {
            let fx = (p.x as f64 * inv).floor();
            let fy = (p.y as f64 * inv).floor();
            let fz = (p.z as f64 * inv).floor();
            if !fx.is_finite()
                || !fy.is_finite()
                || !fz.is_finite()
                || !(CELL_LO..=CELL_HI).contains(&fx)
                || !(CELL_LO..=CELL_HI).contains(&fy)
                || !(CELL_LO..=CELL_HI).contains(&fz)
            {
                return Err(OpError::InvalidParam {
                    op: "shortest_path",
                    param: "bridge_distance",
                    reason: "coordinates divided by bridge_distance overflow spatial grid bounds"
                        .to_string(),
                });
            }
            let cell = (fx as i64, fy as i64, fz as i64);
            grid.entry(cell).or_default().push(idx as u32);
        }

        let penalty = params.bridge_penalty;
        const MAX_BRIDGE_PAIR_CHECKS: usize = 20_000_000;
        let mut pair_checks: usize = 0;
        for (u_usize, &p) in positions.iter().enumerate() {
            let u = u_usize as u32;
            let cx = (p.x as f64 * inv).floor() as i64;
            let cy = (p.y as f64 * inv).floor() as i64;
            let cz = (p.z as f64 * inv).floor() as i64;

            let mut candidates: Vec<(f32, u32)> = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let (Some(nx), Some(ny), Some(nz)) =
                            (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                            && let Some(bucket) = grid.get(&(nx, ny, nz))
                        {
                            for &v in bucket {
                                if v <= u {
                                    continue;
                                }
                                pair_checks += 1;
                                if pair_checks > MAX_BRIDGE_PAIR_CHECKS {
                                    return Err(OpError::InvalidParam {
                                        op: "shortest_path",
                                        param: "bridge_distance",
                                        reason: "bridge_distance is too large for mesh density (exceeded spatial pair budget)".to_string(),
                                    });
                                }
                                let d2 = p.distance_squared(positions[v as usize]);
                                if d2 <= r2 && !existing_edges.contains(&(u, v)) {
                                    candidates.push((d2, v));
                                }
                            }
                        }
                    }
                }
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, v) in candidates.iter().take(6) {
                let w = edge_weight(u, v, penalty);
                adj[u as usize].push((v, w));
                adj[v as usize].push((u, w));
            }
        }
    }

    // Resolve path node indices either via multi-waypoint sequence or (start -> end)
    let path_indices: Vec<u32> = if params.waypoints.len() >= 2 {
        let wp_nodes: Vec<u32> = params
            .waypoints
            .iter()
            .map(|&w| nearest_point_idx(positions, Vec3::from_array(w)))
            .collect();
        let mut combined: Vec<u32> = Vec::new();
        for pair in wp_nodes.windows(2) {
            let mut targets = HashSet::new();
            targets.insert(pair[1]);
            let leg = run_dijkstra(&adj, &[pair[0]], &targets).ok_or_else(|| {
                OpError::InvalidParam {
                    op: "shortest_path",
                    param: "waypoints",
                    reason: format!(
                        "no surface path found between waypoint {:?} and {:?} (try increasing bridge_distance)",
                        positions[pair[0] as usize],
                        positions[pair[1] as usize]
                    ),
                }
            })?;
            if combined.is_empty() {
                combined.extend_from_slice(&leg);
            } else {
                combined.extend_from_slice(&leg[1..]);
            }
        }
        combined
    } else {
        let sources: Vec<u32> = if let Some(sg) = &params.start_group {
            let mask = surface
                .resolve_point_mask(sg)
                .ok_or_else(|| OpError::group_not_found(surface, sg))?;
            mask.iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i as u32))
                .collect()
        } else if let Some(sp) = params.start_pos {
            vec![nearest_point_idx(positions, Vec3::from_array(sp))]
        } else {
            return Err(OpError::InvalidParam {
                op: "shortest_path",
                param: "start_pos/start_group",
                reason: "must provide start_pos, start_group, or >= 2 waypoints".to_string(),
            });
        };

        let targets: HashSet<u32> = if let Some(eg) = &params.end_group {
            let mask = surface
                .resolve_point_mask(eg)
                .ok_or_else(|| OpError::group_not_found(surface, eg))?;
            mask.iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i as u32))
                .collect()
        } else if let Some(ep) = params.end_pos {
            let mut set = HashSet::new();
            set.insert(nearest_point_idx(positions, Vec3::from_array(ep)));
            set
        } else {
            return Err(OpError::InvalidParam {
                op: "shortest_path",
                param: "end_pos/end_group",
                reason: "must provide end_pos, end_group, or >= 2 waypoints".to_string(),
            });
        };

        if sources.is_empty() || targets.is_empty() {
            return Err(OpError::InvalidParam {
                op: "shortest_path",
                param: "start/end",
                reason: "start or end point set is empty".to_string(),
            });
        }

        run_dijkstra(&adj, &sources, &targets).ok_or_else(|| OpError::InvalidParam {
            op: "shortest_path",
            param: "start/end",
            reason: "target is unreachable along surface graph (try increasing bridge_distance)"
                .to_string(),
        })?
    };

    if path_indices.len() < 2 {
        return Err(OpError::InvalidParam {
            op: "shortest_path",
            param: "start/end",
            reason: "start and end resolved to the same mesh vertex".to_string(),
        });
    }

    // Gather surface normals at path vertices (promoting Vertex @N if Point @N is absent)
    let surface_normals: Vec<Vec3> = if let Some(pn) = surface
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3)
    {
        pn.to_vec()
    } else if let Some(vn) = surface
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3)
    {
        let mut acc = vec![Vec3::ZERO; pt_count];
        for (v_idx, &pt) in surface.topology.vertex_to_point.iter().enumerate() {
            acc[pt as usize] += vn[v_idx];
        }
        for n in &mut acc {
            *n = n.normalize_or_zero();
        }
        acc
    } else {
        surface.compute_point_normals()
    };

    let mut path_pos: Vec<Vec3> = path_indices
        .iter()
        .map(|&idx| positions[idx as usize])
        .collect();
    let mut path_n: Vec<Vec3> = path_indices
        .iter()
        .map(|&idx| {
            let n = surface_normals[idx as usize];
            if n == Vec3::ZERO { Vec3::Y } else { n }
        })
        .collect();

    // Resample long coarse CAD edges before smoothing so noise & taper have uniform density!
    if params.max_segment_length > 1e-4 {
        let max_len = params.max_segment_length;
        let mut res_pos = Vec::with_capacity(path_pos.len() * 2);
        let mut res_n = Vec::with_capacity(path_n.len() * 2);
        res_pos.push(path_pos[0]);
        res_n.push(path_n[0]);
        for i in 0..(path_pos.len() - 1) {
            let p0 = path_pos[i];
            let p1 = path_pos[i + 1];
            let n0 = path_n[i];
            let n1 = path_n[i + 1];
            let d = p0.distance(p1);
            let sub = ((d / max_len).ceil() as usize).clamp(1, 256);
            for s in 1..=sub {
                let t = s as f32 / sub as f32;
                res_pos.push(p0.lerp(p1, t));
                let interp_n = n0.lerp(n1, t).normalize_or_zero();
                res_n.push(if interp_n == Vec3::ZERO { n0 } else { interp_n });
            }
        }
        path_pos = res_pos;
        path_n = res_n;
    }

    // Optional Laplacian smoothing + normal offset lift so vines curve organically over sharp ledges
    for _ in 0..smooth_iters {
        if path_pos.len() >= 3 {
            let prev_pos = path_pos.clone();
            let prev_n = path_n.clone();
            for i in 1..(path_pos.len() - 1) {
                path_pos[i] = prev_pos[i] * 0.5 + (prev_pos[i - 1] + prev_pos[i + 1]) * 0.25;
                let sn =
                    (prev_n[i] * 0.5 + (prev_n[i - 1] + prev_n[i + 1]) * 0.25).normalize_or_zero();
                if sn != Vec3::ZERO {
                    path_n[i] = sn;
                }
            }
        }
    }

    if params.normal_offset.abs() > 1e-8 {
        for (p, &n) in path_pos.iter_mut().zip(path_n.iter()) {
            *p += n * params.normal_offset;
        }
    }

    crate::limits::EvalLimits::check_output_budget(
        "shortest_path",
        "max_segment_length",
        path_pos.len(),
        1,
    )?;
    let mut poly = build_polyline_geometry(path_pos, false)?;
    poly.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(path_n),
    )?;
    Ok(poly)
}

// ============================================================================
// 5. NATIVE REVOLVE (LATHE) OPERATOR
// ============================================================================

fn default_revolve_axis() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_revolve_segments() -> u32 {
    24
}

fn default_revolve_angle() -> f32 {
    360.0
}

fn default_revolve_crease() -> f32 {
    40.0
}

/// Parameters for `revolve` (lathe): revolves a profile curve around `axis` through `origin`.
///
/// Sweep direction convention: around the default `+Y` axis, positive `angle_deg` sweeps right-handedly
/// from `+X` around `+Y` into `-Z` (counter-clockwise when viewed from `+Y` looking down).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RevolveParams {
    /// Axis of revolution (normalized internally; defaults to `[0, 1, 0]`).
    #[serde(default = "default_revolve_axis")]
    pub axis: [f32; 3],
    /// Origin point on the revolution axis (defaults to `[0, 0, 0]`).
    #[serde(default)]
    pub origin: [f32; 3],
    /// Radial subdivisions around the revolution sweep (`3..=256`, default `24`).
    #[serde(default = "default_revolve_segments")]
    pub segments: u32,
    /// Total revolution angle in degrees (`1.0..=360.0`, default `360.0`). Partial angles sweep from `+X` around `+Y` into `-Z`.
    #[serde(default = "default_revolve_angle")]
    pub angle_deg: f32,
    /// Automatically cap open profile ends (for full 360° solids) or start/end radial planes (for partial `< 360°` sweeps) to produce a watertight solid.
    #[serde(default = "default_true")]
    pub caps: bool,
    /// Optional inward wall thickness (`> 0.0`) turning an open vessel/amphora/bottle profile into a closed watertight hollow shell.
    #[serde(default)]
    pub thickness: f32,
    /// Auto-smooth crease angle in degrees for output `Vertex` `@N` (`0..=180`, default `40.0`).
    #[serde(default = "default_revolve_crease")]
    pub crease_angle_deg: f32,
    /// Optional Primitive `@material` tag assigned to generated faces.
    #[serde(default)]
    pub material: Option<String>,
}

impl Default for RevolveParams {
    fn default() -> Self {
        Self {
            axis: default_revolve_axis(),
            origin: [0.0, 0.0, 0.0],
            segments: default_revolve_segments(),
            angle_deg: default_revolve_angle(),
            caps: true,
            thickness: 0.0,
            crease_angle_deg: default_revolve_crease(),
            material: None,
        }
    }
}

fn signed_area_2d(pts: &[(f32, f32)]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut a = 0.0f32;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

fn point_in_tri_2d(p: (f32, f32), a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> bool {
    let cross = |u: (f32, f32), v: (f32, f32), w: (f32, f32)| -> f32 {
        (v.0 - u.0) * (w.1 - u.1) - (v.1 - u.1) * (w.0 - u.0)
    };
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    let has_neg = (c1 < -1e-6) || (c2 < -1e-6) || (c3 < -1e-6);
    let has_pos = (c1 > 1e-6) || (c2 > 1e-6) || (c3 > 1e-6);
    !(has_neg && has_pos)
}

/// Simple deterministic ear-clipping triangulator for a 2D polygon loop returning local index triples.
fn ear_clip_2d(pts: &[(f32, f32)]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let ccw = signed_area_2d(pts) >= 0.0;
    let mut rem: Vec<usize> = if ccw {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    while rem.len() > 3 && guard < n * n + 8 {
        guard += 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let i_prev = rem[(i + m - 1) % m];
            let i_curr = rem[i];
            let i_next = rem[(i + 1) % m];
            let a = pts[i_prev];
            let b = pts[i_curr];
            let c = pts[i_next];
            let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if cross <= 1e-7 {
                continue;
            }
            let mut has_inside = false;
            for &other in &rem {
                if other == i_prev || other == i_curr || other == i_next {
                    continue;
                }
                if point_in_tri_2d(pts[other], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                tris.push([i_prev, i_curr, i_next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    }
    tris
}

fn compute_poly_autosmooth_normals(
    positions: &[Vec3],
    polygons: &[Vec<u32>],
    crease_angle_deg: f32,
) -> Vec<Vec3> {
    let cos_thresh = libm::cosf(crease_angle_deg.clamp(0.0, 180.0).to_radians());
    let mut face_area_n: Vec<Vec3> = Vec::with_capacity(polygons.len());
    let mut face_unit_n: Vec<Vec3> = Vec::with_capacity(polygons.len());
    let mut pt_faces: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];

    for (f_idx, poly) in polygons.iter().enumerate() {
        let mut area_n = Vec3::ZERO;
        if poly.len() >= 3 {
            let p0 = positions[poly[0] as usize];
            for k in 1..(poly.len() - 1) {
                let p1 = positions[poly[k] as usize];
                let p2 = positions[poly[k + 1] as usize];
                area_n += (p1 - p0).cross(p2 - p0);
            }
        }
        let unit = area_n.normalize_or_zero();
        face_area_n.push(area_n);
        face_unit_n.push(if unit == Vec3::ZERO { Vec3::Y } else { unit });
        for &pt in poly {
            pt_faces[pt as usize].push(f_idx);
        }
    }

    let total_verts: usize = polygons.iter().map(Vec::len).sum();
    let mut vtx_normals = Vec::with_capacity(total_verts);
    for (f_idx, poly) in polygons.iter().enumerate() {
        let n_self = face_unit_n[f_idx];
        for &pt in poly {
            let mut sum = Vec3::ZERO;
            for &other_f in &pt_faces[pt as usize] {
                if other_f == f_idx || n_self.dot(face_unit_n[other_f]) >= cos_thresh {
                    sum += face_area_n[other_f];
                }
            }
            let n = sum.normalize_or_zero();
            vtx_normals.push(if n == Vec3::ZERO { n_self } else { n });
        }
    }
    vtx_normals
}

fn build_thickened_profile(raw: &[(f32, f32)], thickness: f32) -> Vec<(f32, f32)> {
    let n = raw.len();
    if n < 2 {
        return raw.to_vec();
    }
    // Determine consistent travel direction so inward offset points toward the vessel interior.
    // For a standard bottom-to-top profile (h increases), interior is to the LEFT (-dr, +dh? No:
    // outward is (+dh, -dr), inward is (-dh, +dr)). Flip sign if profile descends top-to-bottom.
    let travel_sign = if raw[n - 1].1 >= raw[0].1 {
        1.0f32
    } else {
        -1.0f32
    };

    let mut seg_inward: Vec<(f32, f32)> = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let dr = raw[i + 1].0 - raw[i].0;
        let dh = raw[i + 1].1 - raw[i].1;
        let len = (dr * dr + dh * dh).sqrt().max(1e-8);
        seg_inward.push((-dh * travel_sign / len, dr * travel_sign / len));
    }

    let mut inner: Vec<(f32, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let (r, h) = raw[i];
        let (nr, nh) = if i == 0 {
            seg_inward[0]
        } else if i == n - 1 {
            seg_inward[n - 2]
        } else {
            let n0 = seg_inward[i - 1];
            let n1 = seg_inward[i];
            let sx = n0.0 + n1.0;
            let sy = n0.1 + n1.1;
            let slen = (sx * sx + sy * sy).sqrt();
            if slen < 1e-4 {
                n0
            } else {
                let ux = sx / slen;
                let uy = sy / slen;
                let dot = (ux * n0.0 + uy * n0.1).clamp(0.45, 1.0);
                let miter = (1.0 / dot).min(2.0);
                (ux * miter, uy * miter)
            }
        };

        if r <= 1e-5 {
            // Keep exact axis pole aligned on the revolution axis, offset purely along height!
            let h_off = if nh.abs() > 0.25 {
                nh.signum() * thickness
            } else if i == 0 {
                travel_sign * thickness
            } else {
                -travel_sign * thickness
            };
            inner.push((0.0, h + h_off));
        } else {
            let min_r = (r * 0.12).clamp(1e-3, 0.004);
            let r_in = (r + nr * thickness).max(min_r);
            let h_in = h + nh * thickness;
            inner.push((r_in, h_in));
        }
    }

    let mut combined = Vec::with_capacity(n * 2);
    combined.extend_from_slice(raw);
    for pt in inner.into_iter().rev() {
        combined.push(pt);
    }
    combined
}

/// Revolves a 2D/3D profile polyline around an axis (Lathe) to produce a watertight,
/// outward-oriented polygon mesh with cylindrical UVs, welded axis poles, crease normals,
/// optional wall `thickness`, and full or partial `angle_deg` sweep.
pub fn eval_revolve(profile_geo: &Geometry, params: &RevolveParams) -> Result<Geometry, OpError> {
    let segments = crate::limits::EvalLimits::require_range_u32(
        "revolve",
        "segments",
        params.segments,
        3,
        256,
    )? as usize;
    let angle_deg = crate::limits::EvalLimits::require_range_f32(
        "revolve",
        "angle_deg",
        params.angle_deg,
        1.0,
        360.0,
    )?;
    let crease_deg = crate::limits::EvalLimits::require_range_f32(
        "revolve",
        "crease_angle_deg",
        params.crease_angle_deg,
        0.0,
        180.0,
    )?;
    crate::limits::EvalLimits::require_finite_f32("revolve", "thickness", params.thickness)?;
    if params.thickness < 0.0 {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "thickness",
            reason: format!("thickness must be >= 0, got {}", params.thickness),
        });
    }
    let axis_raw = Vec3::from_array(params.axis);
    let origin = Vec3::from_array(params.origin);
    if !axis_raw.is_finite() || !origin.is_finite() {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "axis",
            reason: "axis and origin must contain finite floats".to_string(),
        });
    }
    let axis_dir = axis_raw.normalize_or_zero();
    if axis_dir == Vec3::ZERO {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "axis",
            reason: "axis must have non-zero length".to_string(),
        });
    }

    // Extract ordered profile points from first polyline or raw point list
    let src_positions = profile_geo.positions();
    let mut raw_pts_3d: Vec<Vec3> = Vec::new();
    let mut input_closed = false;
    for prim_idx in 0..profile_geo.prim_count() {
        if let PrimKind::Polyline { closed } = profile_geo.topology.prim_kind(prim_idx) {
            for &pt_i in profile_geo.topology.prim_points(prim_idx) {
                raw_pts_3d.push(src_positions[pt_i as usize]);
            }
            input_closed = closed;
            break;
        }
    }
    if raw_pts_3d.is_empty() {
        raw_pts_3d.extend_from_slice(src_positions);
    }
    if raw_pts_3d.len() < 2 {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "inputs",
            reason: "profile curve must contain at least 2 points".to_string(),
        });
    }

    // Build orthonormal radial basis (u_axis, v_axis, axis_dir) from first off-axis profile point
    let mut u_axis = Vec3::ZERO;
    for &p in &raw_pts_3d {
        let rel = p - origin;
        let perp = rel - axis_dir * rel.dot(axis_dir);
        if perp.length_squared() > 1e-10 {
            u_axis = perp.normalize();
            break;
        }
    }
    if u_axis == Vec3::ZERO {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "inputs",
            reason: "all profile points lie directly on the revolution axis (zero radius)"
                .to_string(),
        });
    }
    let v_axis = axis_dir.cross(u_axis).normalize();

    // Project to (r, h) pairs and deduplicate consecutive near-coincident samples
    let mut profile: Vec<(f32, f32)> = Vec::with_capacity(raw_pts_3d.len());
    for &p in &raw_pts_3d {
        let rel = p - origin;
        let h = rel.dot(axis_dir);
        let perp = rel - axis_dir * h;
        let r_raw = perp.length();
        let r = if r_raw < 1e-5 { 0.0 } else { r_raw };
        if let Some(&(pr, ph)) = profile.last()
            && ((r - pr).powi(2) + (h - ph).powi(2)) < 1e-10
        {
            continue;
        }
        profile.push((r, h));
    }
    if profile.len() >= 2 {
        let first = profile[0];
        let last = *profile.last().unwrap();
        if ((first.0 - last.0).powi(2) + (first.1 - last.1).powi(2)) < 1e-10 {
            profile.pop();
            input_closed = true;
        }
    }
    if profile.len() < 2 {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "inputs",
            reason: "profile curve has fewer than 2 distinct points".to_string(),
        });
    }

    let is_full_360 = (angle_deg - 360.0).abs() <= 1e-3;
    let mut profile_closed = input_closed;

    if params.thickness > 1e-6 && !profile_closed {
        profile = build_thickened_profile(&profile, params.thickness);
        // Thickened open vessel profile forms a single closed loop when neither end is on-axis,
        // or connects pole-to-pole cleanly when bottom is on-axis.
        let start_pole = profile[0].0 <= 1e-5;
        let end_pole = profile.last().unwrap().0 <= 1e-5;
        if !start_pole && !end_pole {
            profile_closed = true;
        }
    } else if params.caps && !profile_closed {
        if profile[0].0 > 1e-5 {
            profile.insert(0, (0.0, profile[0].1));
        }
        if profile.last().unwrap().0 > 1e-5 {
            let h_end = profile.last().unwrap().1;
            profile.push((0.0, h_end));
        }
    }

    let p_len = profile.len();
    let ring_cols = if is_full_360 { segments } else { segments + 1 };
    let est_pts = p_len.saturating_mul(ring_cols);
    let est_prims = p_len.saturating_mul(segments).saturating_add(p_len * 2);
    crate::limits::EvalLimits::check_output_budget("revolve", "segments", est_pts, est_prims)?;

    // Cumulative arc length along profile for distortion-free V texture coordinates
    let mut arc_v = Vec::with_capacity(p_len + 1);
    arc_v.push(0.0f32);
    let seg_count = if profile_closed { p_len } else { p_len - 1 };
    for i in 0..seg_count {
        let a = profile[i];
        let b = profile[(i + 1) % p_len];
        let d = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        arc_v.push(arc_v[i] + d);
    }
    let total_arc = arc_v.last().copied().unwrap_or(1.0).max(1e-6);
    for v in &mut arc_v {
        *v /= total_arc;
    }

    // Allocate 3D vertices (axis poles share 1 welded vertex!)
    let angle_rad = if is_full_360 {
        std::f32::consts::TAU
    } else {
        angle_deg.to_radians()
    };
    let mut out_positions: Vec<Vec3> = Vec::with_capacity(est_pts);
    enum RingPts {
        Pole(u32),
        Ring(Vec<u32>),
    }
    let mut rings: Vec<RingPts> = Vec::with_capacity(p_len);

    for &(r, h) in &profile {
        if r <= 1e-5 {
            let idx = out_positions.len() as u32;
            out_positions.push(origin + axis_dir * h);
            rings.push(RingPts::Pole(idx));
        } else {
            let mut ring = Vec::with_capacity(ring_cols);
            for k in 0..ring_cols {
                let theta = (k as f32 / segments as f32) * angle_rad;
                let dir = u_axis * libm::cosf(theta) + v_axis * libm::sinf(theta);
                let idx = out_positions.len() as u32;
                out_positions.push(origin + axis_dir * h + dir * r);
                ring.push(idx);
            }
            rings.push(RingPts::Ring(ring));
        }
    }

    let mut polygons: Vec<Vec<u32>> = Vec::with_capacity(est_prims);
    let mut poly_uvs: Vec<Vec<Vec2>> = Vec::with_capacity(est_prims);

    for i in 0..seg_count {
        let i_next = (i + 1) % p_len;
        let v0 = arc_v[i];
        let v1 = arc_v[i + 1];
        match (&rings[i], &rings[i_next]) {
            (RingPts::Pole(_), RingPts::Pole(_)) => {}
            (RingPts::Pole(p0), RingPts::Ring(r1)) => {
                for k in 0..segments {
                    let k_next = if is_full_360 {
                        (k + 1) % segments
                    } else {
                        k + 1
                    };
                    let u0 = k as f32 / segments as f32;
                    let u1 = (k + 1) as f32 / segments as f32;
                    polygons.push(vec![*p0, r1[k_next], r1[k]]);
                    poly_uvs.push(vec![
                        Vec2::new(0.5 * (u0 + u1), v0),
                        Vec2::new(u1, v1),
                        Vec2::new(u0, v1),
                    ]);
                }
            }
            (RingPts::Ring(r0), RingPts::Pole(p1)) => {
                for k in 0..segments {
                    let k_next = if is_full_360 {
                        (k + 1) % segments
                    } else {
                        k + 1
                    };
                    let u0 = k as f32 / segments as f32;
                    let u1 = (k + 1) as f32 / segments as f32;
                    polygons.push(vec![r0[k], r0[k_next], *p1]);
                    poly_uvs.push(vec![
                        Vec2::new(u0, v0),
                        Vec2::new(u1, v0),
                        Vec2::new(0.5 * (u0 + u1), v1),
                    ]);
                }
            }
            (RingPts::Ring(r0), RingPts::Ring(r1)) => {
                for k in 0..segments {
                    let k_next = if is_full_360 {
                        (k + 1) % segments
                    } else {
                        k + 1
                    };
                    let u0 = k as f32 / segments as f32;
                    let u1 = (k + 1) as f32 / segments as f32;
                    polygons.push(vec![r0[k], r0[k_next], r1[k_next], r1[k]]);
                    poly_uvs.push(vec![
                        Vec2::new(u0, v0),
                        Vec2::new(u1, v0),
                        Vec2::new(u1, v1),
                        Vec2::new(u0, v1),
                    ]);
                }
            }
        }
    }

    // For partial (< 360 deg) sweeps with caps=true, close start (k=0) and end (k=segments) radial planes!
    if !is_full_360 && params.caps && p_len >= 3 {
        let mut cap_pts_2d: Vec<(f32, f32)> = Vec::with_capacity(p_len);
        let mut start_indices: Vec<u32> = Vec::with_capacity(p_len);
        let mut end_indices: Vec<u32> = Vec::with_capacity(p_len);
        for (i, &(r, h)) in profile.iter().enumerate() {
            cap_pts_2d.push((r, h));
            match &rings[i] {
                RingPts::Pole(p) => {
                    start_indices.push(*p);
                    end_indices.push(*p);
                }
                RingPts::Ring(ring) => {
                    start_indices.push(ring[0]);
                    end_indices.push(ring[segments]);
                }
            }
        }
        let area_sign = signed_area_2d(&cap_pts_2d);
        let cap_tris = ear_clip_2d(&cap_pts_2d);
        let (r_max, h_min, h_max) = cap_pts_2d.iter().fold(
            (1e-4f32, f32::INFINITY, f32::NEG_INFINITY),
            |(rm, hlo, hhi), &(r, h)| (rm.max(r), hlo.min(h), hhi.max(h)),
        );
        let h_span = (h_max - h_min).max(1e-4);
        for [a, b, c] in cap_tris {
            // Match half-edge orientation of side quads along start (k=0) and end (k=segments):
            // side quads traverse i -> i+1 along k=0 as (r0[0] -> r1[0]) reversed, so start cap
            // needs opposite winding from end cap to keep strict outward 2-manifold edge pairing.
            let (s_tri, e_tri) = if area_sign >= 0.0 {
                ([a, b, c], [a, c, b])
            } else {
                ([a, c, b], [a, b, c])
            };
            polygons.push(vec![
                start_indices[s_tri[0]],
                start_indices[s_tri[1]],
                start_indices[s_tri[2]],
            ]);
            poly_uvs.push(
                s_tri
                    .iter()
                    .map(|&idx| {
                        Vec2::new(
                            cap_pts_2d[idx].0 / r_max,
                            (cap_pts_2d[idx].1 - h_min) / h_span,
                        )
                    })
                    .collect(),
            );
            polygons.push(vec![
                end_indices[e_tri[0]],
                end_indices[e_tri[1]],
                end_indices[e_tri[2]],
            ]);
            poly_uvs.push(
                e_tri
                    .iter()
                    .map(|&idx| {
                        Vec2::new(
                            cap_pts_2d[idx].0 / r_max,
                            (cap_pts_2d[idx].1 - h_min) / h_span,
                        )
                    })
                    .collect(),
            );
        }
    }

    if polygons.is_empty() {
        return Err(OpError::InvalidParam {
            op: "revolve",
            param: "inputs",
            reason: "revolve produced no non-degenerate faces".to_string(),
        });
    }

    // Guarantee consistent outward orientation on closed solids via signed volume test!
    let mut signed_vol6 = 0.0f64;
    for poly in &polygons {
        if poly.len() < 3 {
            continue;
        }
        let p0 = out_positions[poly[0] as usize].as_dvec3();
        for k in 1..(poly.len() - 1) {
            let p1 = out_positions[poly[k] as usize].as_dvec3();
            let p2 = out_positions[poly[k + 1] as usize].as_dvec3();
            signed_vol6 += p0.dot(p1.cross(p2));
        }
    }
    if signed_vol6 < -1e-9 {
        for (poly, uvs) in polygons.iter_mut().zip(poly_uvs.iter_mut()) {
            poly.reverse();
            uvs.reverse();
        }
    }

    let vtx_normals = compute_poly_autosmooth_normals(&out_positions, &polygons, crease_deg);
    let flat_uvs: Vec<Vec2> = poly_uvs.into_iter().flatten().collect();

    let mut geo = Geometry::from_points_and_polygons(out_positions, &polygons)?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vtx_normals),
    )?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(flat_uvs),
    )?;
    if let Some(mat) = &params.material
        && !mat.trim().is_empty()
    {
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec![mat.trim().to_string(); geo.prim_count()]),
        )?;
    }

    Ok(geo)
}
