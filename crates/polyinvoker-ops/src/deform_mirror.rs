use std::collections::{BTreeMap, HashMap};

use glam::{Mat3, Mat4, Quat, Vec3};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, ElementGroup, Geometry, PrimKind, Topology,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::modeling::decompose_trs_safe;

// ============================================================================
// 1. DEFORM (Bend / Twist / Taper / Bulge / Shear + 2-Input Curve Spline-Wrap)
// ============================================================================

/// Spatial deformation mode for `op = "deform"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeformMode {
    /// Circular arc bend along `axis` curving toward `up_axis` by `angle_deg`.
    #[default]
    Bend,
    /// Helical twist around `axis` rotating cross-sections by `angle_deg` over the capture span.
    Twist,
    /// Cross-section scaling from `scale_start` to `scale_end` (plus optional classical `entasis` belly) along `axis`.
    Taper,
    /// Smooth C1 bell radial swell/pinch (`1 + factor * 0.5 * (1 - cos(2*pi*t))`) along `axis`.
    Bulge,
    /// Linear shear offset along `up_axis` proportional to progress along `axis` (`factor * span_len * t`).
    Shear,
    /// 2-input spline-wrap deformation mapping `inputs[0]`'s `axis` onto `inputs[1]`'s 3D curve via Parallel-Transport Bishop Frames.
    Curve,
}

/// Longitudinal easing curve for `mode = "taper"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TaperProfile {
    #[default]
    Linear,
    Smooth,
    /// Classical column entasis progression (`t^1.35`, staying full in the lower shaft and tapering smoothly toward the neck).
    Entasis,
}

fn default_y_axis() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_x_axis() -> [f32; 3] {
    [1.0, 0.0, 0.0]
}

fn default_bend_angle() -> f32 {
    45.0
}

fn default_one() -> f32 {
    1.0
}

fn default_taper_end() -> f32 {
    0.65
}

fn default_factor() -> f32 {
    0.35
}

fn default_true() -> bool {
    true
}

/// Parameters for `deform` (`aliases: bend, twist, taper, curve_deform, spline_deform`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeformParams {
    /// Deformation mode (`bend`, `twist`, `taper`, `bulge`, `shear`, or 2-input `curve`).
    #[serde(default)]
    pub mode: DeformMode,
    /// Primary longitudinal progression axis (normalized internally; defaults to `+Y` `[0, 1, 0]`).
    #[serde(default = "default_y_axis")]
    pub axis: [f32; 3],
    /// Curvature / secondary cross-section reference direction (orthogonalized against `axis`; defaults to `+X` `[1, 0, 0]`).
    #[serde(default = "default_x_axis")]
    pub up_axis: [f32; 3],
    /// Optional world-space pivot origin. When omitted, automatically centers on the input AABB cross-section centroid at the start of `axis`.
    #[serde(default)]
    pub origin: Option<[f32; 3]>,
    /// Optional `[s_min, s_max]` capture interval along `axis` relative to `origin` (defaults to the full `[min, max]` extent of the input geometry).
    #[serde(default)]
    pub span: Option<[f32; 2]>,
    /// Total arc bend angle (`bend`), total helical rotation (`twist`), or progressive roll twist (`curve`) in degrees (`default = 45.0` for `bend`/`twist`; `0.0` default override not required when `twist_deg` is 0 in curve mode unless set).
    #[serde(default = "default_bend_angle")]
    pub angle_deg: f32,
    /// Additional twist angle in degrees applied along 2-input `curve` deformation (`default = 0.0`).
    #[serde(default)]
    pub curve_twist_deg: f32,
    /// Starting cross-section scale at `t = 0` for `mode = "taper"` (`default = 1.0`).
    #[serde(default = "default_one")]
    pub scale_start: f32,
    /// Ending cross-section scale at `t = 1` for `mode = "taper"` (`default = 0.65`).
    #[serde(default = "default_taper_end")]
    pub scale_end: f32,
    /// Longitudinal easing profile for `mode = "taper"` (`linear`, `smooth`, `entasis`).
    #[serde(default)]
    pub taper_profile: TaperProfile,
    /// Subtle mid-span convex swell amplitude (`sin(pi * t)`) added in `mode = "taper"` for classical architectural entasis (`default = 0.0`).
    #[serde(default)]
    pub entasis: f32,
    /// Amplitude / slope factor for `bulge` (radial scale delta) and `shear` (slope along `up_axis`, `default = 0.35`).
    #[serde(default = "default_factor")]
    pub factor: f32,
    /// In 2-input `curve` mode, stretch the mesh's `[s_min, s_max]` span across the full backbone curve length (`true` default) or map 1:1 metric distance starting at `curve_offset` (`false`).
    #[serde(default = "default_true")]
    pub stretch_to_fit: bool,
    /// Metric offset in meters along the backbone curve when `stretch_to_fit = false` (`default = 0.0`).
    #[serde(default)]
    pub curve_offset: f32,
    /// Optional `Point` or `Primitive` group restricting which points are deformed.
    #[serde(default)]
    pub group: Option<String>,
}

impl Default for DeformParams {
    fn default() -> Self {
        Self {
            mode: DeformMode::Bend,
            axis: default_y_axis(),
            up_axis: default_x_axis(),
            origin: None,
            span: None,
            angle_deg: default_bend_angle(),
            curve_twist_deg: 0.0,
            scale_start: 1.0,
            scale_end: default_taper_end(),
            taper_profile: TaperProfile::Linear,
            entasis: 0.0,
            factor: default_factor(),
            stretch_to_fit: true,
            curve_offset: 0.0,
            group: None,
        }
    }
}

struct BackboneSpline {
    pts: Vec<Vec3>,
    tangents: Vec<Vec3>,
    normals: Vec<Vec3>,
    binormals: Vec<Vec3>,
    pscales: Vec<f32>,
    cum_len: Vec<f32>,
    total_len: f32,
}

impl BackboneSpline {
    fn from_geometry(curve_geo: &Geometry, hint_up: Vec3) -> Result<Self, OpError> {
        let pos = curve_geo.positions();
        let mut chain_indices: Vec<usize> = Vec::new();
        for p_idx in 0..curve_geo.prim_count() {
            if let PrimKind::Polyline { closed } = curve_geo.topology.prim_kind(p_idx) {
                let prim_pts = curve_geo.topology.prim_points(p_idx);
                if prim_pts.len() >= 2 {
                    chain_indices.extend(prim_pts.iter().map(|&i| i as usize));
                    if closed && prim_pts.first() != prim_pts.last() {
                        chain_indices.push(prim_pts[0] as usize);
                    }
                    break;
                }
            }
        }
        if chain_indices.is_empty() {
            if pos.len() >= 2 {
                chain_indices = (0..pos.len()).collect();
            } else {
                return Err(OpError::InvalidParam {
                    op: "deform",
                    param: "inputs[1]",
                    reason: "backbone curve geometry must contain a polyline or >= 2 points"
                        .to_string(),
                });
            }
        }

        let pscale_col = curve_geo
            .get_attrib(AttributeDomain::Point, "pscale")
            .and_then(AttributeColumn::as_f32);

        let mut pts = Vec::with_capacity(chain_indices.len());
        let mut pscales = Vec::with_capacity(chain_indices.len());
        for &idx in &chain_indices {
            let p = pos[idx];
            if pts
                .last()
                .is_none_or(|&last: &Vec3| last.distance_squared(p) > 1e-12)
            {
                pts.push(p);
                pscales.push(pscale_col.map_or(1.0, |c| c[idx].max(1e-4)));
            }
        }
        if pts.len() < 2 {
            return Err(OpError::InvalidParam {
                op: "deform",
                param: "inputs[1]",
                reason: "backbone curve has zero arc length (all points coincident)".to_string(),
            });
        }

        let m = pts.len();
        let mut cum_len = Vec::with_capacity(m);
        cum_len.push(0.0f32);
        let mut total_len = 0.0f32;
        for i in 1..m {
            total_len += pts[i].distance(pts[i - 1]);
            cum_len.push(total_len);
        }
        if total_len <= 1e-6 {
            return Err(OpError::InvalidParam {
                op: "deform",
                param: "inputs[1]",
                reason: "backbone curve total length must be > 1e-6".to_string(),
            });
        }

        let mut tangents = Vec::with_capacity(m);
        for i in 0..m {
            let t = if i == 0 {
                (pts[1] - pts[0]).normalize_or_zero()
            } else if i == m - 1 {
                (pts[m - 1] - pts[m - 2]).normalize_or_zero()
            } else {
                let d0 = (pts[i] - pts[i - 1]).normalize_or_zero();
                let d1 = (pts[i + 1] - pts[i]).normalize_or_zero();
                (d0 + d1).normalize_or_zero()
            };
            tangents.push(if t == Vec3::ZERO { Vec3::Z } else { t });
        }

        // Parallel-Transport (Bishop) Frame initialized cleanly from `hint_up`
        let mut normals = Vec::with_capacity(m);
        let mut binormals = Vec::with_capacity(m);
        let t0 = tangents[0];
        let mut n_cur = (hint_up - t0 * hint_up.dot(t0)).normalize_or_zero();
        if n_cur == Vec3::ZERO {
            let alt = if t0.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            n_cur = (alt - t0 * alt.dot(t0)).normalize();
        }
        normals.push(n_cur);
        binormals.push(t0.cross(n_cur).normalize_or_zero());

        for i in 1..m {
            let t_prev = tangents[i - 1];
            let t_curr = tangents[i];
            let rot = Quat::from_rotation_arc(t_prev, t_curr);
            n_cur = (rot * n_cur).normalize_or_zero();
            n_cur = (n_cur - t_curr * n_cur.dot(t_curr)).normalize_or_zero();
            if n_cur == Vec3::ZERO {
                n_cur = normals[i - 1];
            }
            normals.push(n_cur);
            binormals.push(t_curr.cross(n_cur).normalize_or_zero());
        }

        Ok(Self {
            pts,
            tangents,
            normals,
            binormals,
            pscales,
            cum_len,
            total_len,
        })
    }

    fn sample_frame(&self, s_dist: f32) -> (Vec3, Vec3, Vec3, Vec3, f32) {
        let m = self.pts.len();
        if s_dist <= 0.0 {
            let pos = self.pts[0] + self.tangents[0] * s_dist;
            return (
                pos,
                self.tangents[0],
                self.normals[0],
                self.binormals[0],
                self.pscales[0],
            );
        }
        if s_dist >= self.total_len {
            let excess = s_dist - self.total_len;
            let pos = self.pts[m - 1] + self.tangents[m - 1] * excess;
            return (
                pos,
                self.tangents[m - 1],
                self.normals[m - 1],
                self.binormals[m - 1],
                self.pscales[m - 1],
            );
        }

        let seg = match self.cum_len.binary_search_by(|v| v.total_cmp(&s_dist)) {
            Ok(idx) => idx.min(m - 2),
            Err(ins) => ins.saturating_sub(1).min(m - 2),
        };
        let l0 = self.cum_len[seg];
        let l1 = self.cum_len[seg + 1];
        let alpha = ((s_dist - l0) / (l1 - l0).max(1e-8)).clamp(0.0, 1.0);

        let pos = self.pts[seg].lerp(self.pts[seg + 1], alpha);
        let t = self.tangents[seg]
            .lerp(self.tangents[seg + 1], alpha)
            .normalize_or_zero();
        let t = if t == Vec3::ZERO {
            self.tangents[seg]
        } else {
            t
        };
        let mut n = self.normals[seg].lerp(self.normals[seg + 1], alpha);
        n = (n - t * n.dot(t)).normalize_or_zero();
        if n == Vec3::ZERO {
            n = self.normals[seg];
        }
        let b = t.cross(n).normalize_or_zero();
        let pscale = self.pscales[seg] + (self.pscales[seg + 1] - self.pscales[seg]) * alpha;
        (pos, t, n, b, pscale)
    }
}

fn orthonormal_deform_basis(raw_axis: Vec3, raw_up: Vec3) -> Result<(Vec3, Vec3, Vec3), OpError> {
    let e_s = raw_axis.normalize_or_zero();
    if e_s == Vec3::ZERO {
        return Err(OpError::InvalidParam {
            op: "deform",
            param: "axis",
            reason: "axis vector must be non-zero".to_string(),
        });
    }
    let mut e_u = (raw_up - e_s * raw_up.dot(e_s)).normalize_or_zero();
    if e_u == Vec3::ZERO {
        let fallback = if e_s.x.abs() < 0.9 {
            Vec3::X
        } else if e_s.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        e_u = (fallback - e_s * fallback.dot(e_s)).normalize();
    }
    let e_v = e_s.cross(e_u).normalize();
    Ok((e_s, e_u, e_v))
}

/// Evaluates `op = "deform"` (`bend`, `twist`, `taper`, `bulge`, `shear`, and 2-input `curve` spline wrap).
pub fn eval_deform(inputs: &[&Geometry], params: &DeformParams) -> Result<Geometry, OpError> {
    if inputs.is_empty() || inputs.len() > 2 {
        return Err(OpError::InputCountMismatch {
            op: "deform",
            expected: "1 or 2",
            actual: inputs.len(),
        });
    }
    let eff_mode = if inputs.len() == 2 {
        DeformMode::Curve
    } else {
        if params.mode == DeformMode::Curve {
            return Err(OpError::InputCountMismatch {
                op: "deform",
                expected: "2 (detail_mesh, backbone_curve) for mode=\"curve\"",
                actual: inputs.len(),
            });
        }
        params.mode
    };

    let raw_axis = crate::limits::EvalLimits::require_finite_vec3("deform", "axis", params.axis)?;
    let raw_up =
        crate::limits::EvalLimits::require_finite_vec3("deform", "up_axis", params.up_axis)?;
    if let Some(orig) = params.origin {
        crate::limits::EvalLimits::require_finite_vec3("deform", "origin", orig)?;
    }
    if let Some(sp) = params.span {
        crate::limits::EvalLimits::require_finite_f32("deform", "span[0]", sp[0])?;
        crate::limits::EvalLimits::require_finite_f32("deform", "span[1]", sp[1])?;
        if sp[1] < sp[0] {
            return Err(OpError::InvalidParam {
                op: "deform",
                param: "span",
                reason: format!("span[1] ({}) must be >= span[0] ({})", sp[1], sp[0]),
            });
        }
    }
    crate::limits::EvalLimits::require_finite_f32("deform", "angle_deg", params.angle_deg)?;
    crate::limits::EvalLimits::require_finite_f32(
        "deform",
        "curve_twist_deg",
        params.curve_twist_deg,
    )?;
    let scale_start = crate::limits::EvalLimits::require_range_f32(
        "deform",
        "scale_start",
        params.scale_start,
        0.0,
        1000.0,
    )?;
    let scale_end = crate::limits::EvalLimits::require_range_f32(
        "deform",
        "scale_end",
        params.scale_end,
        0.0,
        1000.0,
    )?;
    crate::limits::EvalLimits::require_finite_f32("deform", "entasis", params.entasis)?;
    crate::limits::EvalLimits::require_finite_f32("deform", "factor", params.factor)?;
    crate::limits::EvalLimits::require_finite_f32("deform", "curve_offset", params.curve_offset)?;

    let input = inputs[0];
    if input.point_count() == 0 {
        return Ok(input.clone());
    }

    let pt_mask = match &params.group {
        Some(gname) => Some(
            input
                .resolve_point_mask(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?,
        ),
        None => None,
    };

    let (e_s, e_u, e_v) = orthonormal_deform_basis(raw_axis, raw_up)?;
    let positions = input.positions();

    // Determine pivot & [s0, s1] capture interval along `e_s`
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_selected = false;

    for (idx, &p) in positions.iter().enumerate() {
        if pt_mask.as_ref().is_some_and(|m| !m[idx]) {
            continue;
        }
        any_selected = true;
        let ps = p.dot(e_s);
        let pu = p.dot(e_u);
        let pv = p.dot(e_v);
        min_s = min_s.min(ps);
        max_s = max_s.max(ps);
        min_u = min_u.min(pu);
        max_u = max_u.max(pu);
        min_v = min_v.min(pv);
        max_v = max_v.max(pv);
    }
    if !any_selected {
        return Ok(input.clone());
    }

    let pivot = match params.origin {
        Some(o) => Vec3::from_array(o),
        None => {
            let mid_u = 0.5 * (min_u + max_u);
            let mid_v = 0.5 * (min_v + max_v);
            e_s * min_s + e_u * mid_u + e_v * mid_v
        }
    };
    let pivot_s = pivot.dot(e_s);
    let (s0, s1) = match params.span {
        Some([a, b]) => (a, b),
        None => (min_s - pivot_s, max_s - pivot_s),
    };
    let span_len = (s1 - s0).max(1e-5);

    let spline = if eff_mode == DeformMode::Curve {
        Some(BackboneSpline::from_geometry(inputs[1], e_u)?)
    } else {
        None
    };

    let map_point = |p: Vec3| -> Vec3 {
        let rel = p - pivot;
        let s = rel.dot(e_s);
        let u = rel.dot(e_u);
        let v = rel.dot(e_v);
        let t = ((s - s0) / span_len).clamp(0.0, 1.0);

        match eff_mode {
            DeformMode::Bend => {
                let theta = params.angle_deg.to_radians();
                if theta.abs() < 1e-5 {
                    return p;
                }
                let radius = span_len / theta;
                let r = radius - u;
                let (s_out, u_out) = if s < s0 {
                    // Tangential extension before s0 (angle = 0)
                    (s, u)
                } else if s > s1 {
                    // Tangential extension past s1 (angle = theta)
                    let excess = s - s1;
                    let (sin_t, cos_t) = (libm::sinf(theta), libm::cosf(theta));
                    (
                        s0 + r * sin_t + excess * cos_t,
                        (radius - r * cos_t) + excess * sin_t,
                    )
                } else {
                    let phi = ((s - s0) / span_len) * theta;
                    let (sin_p, cos_p) = (libm::sinf(phi), libm::cosf(phi));
                    (s0 + r * sin_p, radius - r * cos_p)
                };
                pivot + e_s * s_out + e_u * u_out + e_v * v
            }
            DeformMode::Twist => {
                let phi = t * params.angle_deg.to_radians();
                let (sin_p, cos_p) = (libm::sinf(phi), libm::cosf(phi));
                let u_out = u * cos_p - v * sin_p;
                let v_out = u * sin_p + v * cos_p;
                pivot + e_s * s + e_u * u_out + e_v * v_out
            }
            DeformMode::Taper => {
                let eased = match params.taper_profile {
                    TaperProfile::Linear => t,
                    TaperProfile::Smooth => t * t * (3.0 - 2.0 * t),
                    TaperProfile::Entasis => libm::powf(t, 1.35),
                };
                let swell = params.entasis * libm::sinf(std::f32::consts::PI * t);
                let k = (scale_start + (scale_end - scale_start) * eased + swell).max(0.0);
                pivot + e_s * s + (e_u * u + e_v * v) * k
            }
            DeformMode::Bulge => {
                let bell = 0.5 * (1.0 - libm::cosf(std::f32::consts::TAU * t));
                let k = (1.0 + params.factor * bell).max(0.0);
                pivot + e_s * s + (e_u * u + e_v * v) * k
            }
            DeformMode::Shear => {
                let u_out = u + params.factor * (t * span_len);
                pivot + e_s * s + e_u * u_out + e_v * v
            }
            DeformMode::Curve => {
                let sp = spline.as_ref().expect("spline initialized for Curve mode");
                let s_curve = if params.stretch_to_fit {
                    ((s - s0) / span_len) * sp.total_len
                } else {
                    (s - s0) + params.curve_offset
                };
                let (c_pos, c_t, c_n, c_b, c_pscale) = sp.sample_frame(s_curve);
                let twist_rad = t * params.curve_twist_deg.to_radians();
                let (u_rot, v_rot) = if twist_rad.abs() > 1e-6 {
                    let (sn, cs) = (libm::sinf(twist_rad), libm::cosf(twist_rad));
                    (u * cs - v * sn, u * sn + v * cs)
                } else {
                    (u, v)
                };
                let _ = c_t;
                c_pos + (c_n * u_rot + c_b * v_rot) * c_pscale
            }
        }
    };

    let eps = (span_len * 1e-3).clamp(1e-4, 0.02);
    let inv_2eps = 0.5 / eps;
    let jacobian_at = |p: Vec3| -> Mat3 {
        let dx = (map_point(p + Vec3::X * eps) - map_point(p - Vec3::X * eps)) * inv_2eps;
        let dy = (map_point(p + Vec3::Y * eps) - map_point(p - Vec3::Y * eps)) * inv_2eps;
        let dz = (map_point(p + Vec3::Z * eps) - map_point(p - Vec3::Z * eps)) * inv_2eps;
        Mat3::from_cols(dx, dy, dz)
    };
    let normal_mat_at = |j: Mat3| -> Mat3 {
        // Cofactor matrix adj(J)^T = det(J) * (J^-1)^T preserves orientation when det > 0 and handles anisotropic stretch cleanly
        let c0 = j.y_axis.cross(j.z_axis);
        let c1 = j.z_axis.cross(j.x_axis);
        let c2 = j.x_axis.cross(j.y_axis);
        let det = j.x_axis.dot(c0);
        if det.abs() > 1e-12 {
            let sign = if det < 0.0 { -1.0 } else { 1.0 };
            Mat3::from_cols(c0 * sign, c1 * sign, c2 * sign)
        } else {
            Mat3::IDENTITY
        }
    };

    let mut out = input.clone();
    let pt_count = out.point_count();
    let mut per_pt_normal_mat: Vec<Mat3> = Vec::with_capacity(pt_count);
    let mut new_positions: Vec<Vec3> = Vec::with_capacity(pt_count);

    for (idx, &p) in positions.iter().enumerate() {
        if pt_mask.as_ref().is_none_or(|m| m[idx]) {
            let mapped = map_point(p);
            if !mapped.is_finite() {
                return Err(OpError::InvalidParam {
                    op: "deform",
                    param: "angle_deg/factor/scale",
                    reason: "deformed point position overflowed to non-finite value".to_string(),
                });
            }
            new_positions.push(mapped);
            per_pt_normal_mat.push(normal_mat_at(jacobian_at(p)));
        } else {
            new_positions.push(p);
            per_pt_normal_mat.push(Mat3::IDENTITY);
        }
    }

    // Update packed instances (`@P`, `@orient`, `@scale`) via local Jacobian composition!
    if !out.prototypes.is_empty() {
        let mut inst_updates: Vec<(usize, Vec3, Quat, Vec3)> = Vec::new();
        for pi in 0..out.prim_count() {
            if let Some((_, t_i, r_i, s_i)) = out.instance_trs(pi)
                && let &[pt_raw] = out.topology.prim_points(pi)
            {
                let pt_idx = pt_raw as usize;
                if pt_idx < pt_count && pt_mask.as_ref().is_none_or(|m| m[pt_idx]) {
                    let j = jacobian_at(t_i);
                    let linear = j * (Mat3::from_quat(r_i) * Mat3::from_diagonal(s_i));
                    let composed = Mat4::from_cols(
                        linear.x_axis.extend(0.0),
                        linear.y_axis.extend(0.0),
                        linear.z_axis.extend(0.0),
                        new_positions[pt_idx].extend(1.0),
                    );
                    let (nt, nr, ns) = decompose_trs_safe(composed);
                    inst_updates.push((pt_idx, nt, nr, ns));
                }
            }
        }
        if !inst_updates.is_empty() {
            if out.get_attrib(AttributeDomain::Point, "orient").is_none() {
                out.insert_attrib(
                    AttributeDomain::Point,
                    "orient",
                    AttributeColumn::from_quat(vec![Quat::IDENTITY; pt_count]),
                )?;
            }
            if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "orient")
                && let Some(qs) = col.make_mut_quat()
            {
                for &(idx, _, nr, _) in &inst_updates {
                    qs[idx] = nr;
                }
            }
            if out.get_attrib(AttributeDomain::Point, "scale").is_none() {
                out.insert_attrib(
                    AttributeDomain::Point,
                    "scale",
                    AttributeColumn::from_vec3(vec![Vec3::ONE; pt_count]),
                )?;
            }
            if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "scale")
                && let Some(ss) = col.make_mut_vec3()
            {
                for &(idx, _, _, ns) in &inst_updates {
                    ss[idx] = ns;
                }
            }
            if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "pscale")
                && let Some(ps) = col.make_mut_f32()
            {
                for &(idx, _, _, _) in &inst_updates {
                    ps[idx] = 1.0;
                }
            }
        }
    }

    out.positions_mut().copy_from_slice(&new_positions);

    // Analytically transport existing Point & Vertex `@N` (preserving all hard creases & FWN weights!)
    if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "N")
        && let Some(normals) = col.make_mut_vec3()
    {
        for (idx, n) in normals.iter_mut().enumerate() {
            let tn = (per_pt_normal_mat[idx] * *n).normalize_or_zero();
            if tn != Vec3::ZERO {
                *n = tn;
            }
        }
    }
    {
        let v2p = out.topology.vertex_to_point.clone();
        if let Some(col) = out.vertex_attribs.get_mut("N")
            && let Some(normals) = col.make_mut_vec3()
        {
            for (v_idx, n) in normals.iter_mut().enumerate() {
                let pt = v2p[v_idx] as usize;
                let tn = (per_pt_normal_mat[pt] * *n).normalize_or_zero();
                if tn != Vec3::ZERO {
                    *n = tn;
                }
            }
        }
    }
    if out.get_attrib(AttributeDomain::Primitive, "N").is_some() {
        let prim_n = out.compute_prim_normals();
        out.insert_attrib(
            AttributeDomain::Primitive,
            "N",
            AttributeColumn::from_vec3(prim_n),
        )?;
    }

    out.validate()?;
    Ok(out)
}

// ============================================================================
// 2. MIRROR (Manifold Symmetry Plane Clip + Winding Flip + Seam Weld)
// ============================================================================

/// Convenience cardinal symmetry axis for `op = "mirror"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MirrorAxis {
    X,
    Y,
    Z,
}

fn default_zero_3() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_mirror_tol() -> f32 {
    1e-4
}

/// Parameters for `mirror` (`alias: symmetry`): clips geometry along a symmetry plane,
/// reflects across the plane with outward-CCW winding reversal, and welds the center seam
/// into a single watertight 2-manifold ready for downstream `bevel` and `subdivide`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MirrorParams {
    /// Optional cardinal symmetry axis shorthand (`"x"`, `"y"`, `"z"`). Overrides `normal` when set.
    #[serde(default)]
    pub axis: Option<MirrorAxis>,
    /// Point on the symmetry plane (`default = [0, 0, 0]`).
    #[serde(default = "default_zero_3")]
    pub origin: [f32; 3],
    /// Plane normal when `axis` is omitted (`default = [1, 0, 0]` YZ symmetry plane).
    #[serde(default = "default_x_axis")]
    pub normal: [f32; 3],
    /// Keep the positive `(P - origin) · normal >= 0` half-space (`true` default) and mirror into negative, or vice-versa (`false`).
    #[serde(default = "default_true")]
    pub keep_positive: bool,
    /// Slice polygons/polylines cleanly along the symmetry plane before mirroring (`true` default) to prevent overhanging self-intersections.
    #[serde(default = "default_true")]
    pub clip_plane: bool,
    /// Keep both original and mirrored halves (`true` default) or output only the reflected half (`false`).
    #[serde(default = "default_true")]
    pub merge_original: bool,
    /// Weld coincident vertices along the symmetry plane within `tolerance` (`true` default).
    #[serde(default = "default_true")]
    pub weld_seam: bool,
    /// Seam snapping & welding distance in meters (`default = 0.0001`).
    #[serde(default = "default_mirror_tol")]
    pub tolerance: f32,
}

impl Default for MirrorParams {
    fn default() -> Self {
        Self {
            axis: None,
            origin: default_zero_3(),
            normal: default_x_axis(),
            keep_positive: true,
            clip_plane: true,
            merge_original: true,
            weld_seam: true,
            tolerance: default_mirror_tol(),
        }
    }
}

#[inline]
fn reflect_vec(v: Vec3, plane_n: Vec3) -> Vec3 {
    v - 2.0 * v.dot(plane_n) * plane_n
}

#[inline]
fn reflect_point(p: Vec3, origin: Vec3, plane_n: Vec3) -> Vec3 {
    let d = (p - origin).dot(plane_n);
    p - 2.0 * d * plane_n
}

fn reflect_quat(q: Quat, plane_n: Vec3) -> Quat {
    let m = Mat3::from_quat(q);
    // Reflection matrix R = I - 2 n n^T; conjugate R * M * R keeps determinant +1 (proper rotation)!
    let rx = reflect_vec(m.x_axis, plane_n);
    let ry = reflect_vec(m.y_axis, plane_n);
    let rz = reflect_vec(m.z_axis, plane_n);
    // Apply R on the right as well: R * M * R
    let col0 = rx - 2.0 * plane_n.x * (rx * plane_n.x + ry * plane_n.y + rz * plane_n.z);
    let col1 = ry - 2.0 * plane_n.y * (rx * plane_n.x + ry * plane_n.y + rz * plane_n.z);
    let col2 = rz - 2.0 * plane_n.z * (rx * plane_n.x + ry * plane_n.y + rz * plane_n.z);
    polyinvoker_geo::normalize_quat_safe(Quat::from_mat3(&Mat3::from_cols(col0, col1, col2)))
}

#[derive(Clone, Copy)]
enum PointProvenance {
    Orig(usize),
    EdgeLerp(usize, usize, f32),
}

#[derive(Clone, Copy)]
enum VertexProvenance {
    Orig(usize),
    EdgeLerp(usize, usize, f32),
}

fn interpolate_point_column(col: &AttributeColumn, prov: &[PointProvenance]) -> AttributeColumn {
    let n = prov.len();
    match col {
        AttributeColumn::F32(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, t) => out.push(src[a] + (src[b] - src[a]) * t),
                }
            }
            AttributeColumn::from_f32(out)
        }
        AttributeColumn::I32(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, t) => {
                        out.push(if t < 0.5 { src[a] } else { src[b] })
                    }
                }
            }
            AttributeColumn::from_i32(out)
        }
        AttributeColumn::Bool(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, _) => out.push(src[a] && src[b]),
                }
            }
            AttributeColumn::from_bool(out)
        }
        AttributeColumn::Vec2(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, t) => out.push(src[a].lerp(src[b], t)),
                }
            }
            AttributeColumn::from_vec2(out)
        }
        AttributeColumn::Vec3(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, t) => out.push(src[a].lerp(src[b], t)),
                }
            }
            AttributeColumn::from_vec3(out)
        }
        AttributeColumn::Vec4(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, t) => out.push(src[a].lerp(src[b], t)),
                }
            }
            AttributeColumn::from_vec4(out)
        }
        AttributeColumn::Quat(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i]),
                    PointProvenance::EdgeLerp(a, b, t) => out.push(
                        polyinvoker_geo::normalize_quat_safe(src[a].slerp(src[b], t)),
                    ),
                }
            }
            AttributeColumn::from_quat(out)
        }
        AttributeColumn::String(src) => {
            let mut out = Vec::with_capacity(n);
            for &pr in prov {
                match pr {
                    PointProvenance::Orig(i) => out.push(src[i].clone()),
                    PointProvenance::EdgeLerp(a, b, t) => out.push(if t < 0.5 {
                        src[a].clone()
                    } else {
                        src[b].clone()
                    }),
                }
            }
            AttributeColumn::from_strings(out)
        }
    }
}

fn interpolate_vertex_column(
    col: &AttributeColumn,
    prov: &[VertexProvenance],
    is_normal: bool,
) -> AttributeColumn {
    let as_pt_prov: Vec<PointProvenance> = prov
        .iter()
        .map(|&p| match p {
            VertexProvenance::Orig(i) => PointProvenance::Orig(i),
            VertexProvenance::EdgeLerp(a, b, t) => PointProvenance::EdgeLerp(a, b, t),
        })
        .collect();
    let mut interp = interpolate_point_column(col, &as_pt_prov);
    if is_normal && let Some(ns) = interp.make_mut_vec3() {
        for n in ns.iter_mut() {
            let u = n.normalize_or_zero();
            if u != Vec3::ZERO {
                *n = u;
            }
        }
    }
    interp
}

fn slice_half_space(
    input: &Geometry,
    origin: Vec3,
    plane_n: Vec3,
    tol: f32,
) -> Result<Geometry, OpError> {
    let src_pos = input.positions();
    let orig_pt_count = input.point_count();
    let mut dists = Vec::with_capacity(orig_pt_count);
    let mut snapped_src_pos = Vec::with_capacity(orig_pt_count);

    for &p in src_pos {
        let d = (p - origin).dot(plane_n);
        if d.abs() <= tol {
            dists.push(0.0f32);
            snapped_src_pos.push(p - plane_n * d);
        } else {
            dists.push(d);
            snapped_src_pos.push(p);
        }
    }

    let mut new_positions: Vec<Vec3> = Vec::new();
    let mut pt_prov: Vec<PointProvenance> = Vec::new();
    let mut kept_pt_map: Vec<Option<u32>> = vec![None; orig_pt_count];
    let mut edge_cut_cache: HashMap<(u32, u32), u32> = HashMap::new();

    let get_or_insert_orig_pt = |pt: u32,
                                 kept_map: &mut [Option<u32>],
                                 out_pos: &mut Vec<Vec3>,
                                 prov: &mut Vec<PointProvenance>|
     -> u32 {
        if let Some(existing) = kept_map[pt as usize] {
            existing
        } else {
            let id = out_pos.len() as u32;
            out_pos.push(snapped_src_pos[pt as usize]);
            prov.push(PointProvenance::Orig(pt as usize));
            kept_map[pt as usize] = Some(id);
            id
        }
    };

    let get_or_insert_cut_pt = |u: u32,
                                v: u32,
                                cache: &mut HashMap<(u32, u32), u32>,
                                out_pos: &mut Vec<Vec3>,
                                prov: &mut Vec<PointProvenance>|
     -> (u32, f32) {
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        let da = dists[a as usize];
        let db = dists[b as usize];
        let t_ab = (da / (da - db)).clamp(0.0, 1.0);
        let t_uv = if u < v { t_ab } else { 1.0 - t_ab };
        if let Some(&id) = cache.get(&(a, b)) {
            return (id, t_uv);
        }
        let raw_cut = snapped_src_pos[a as usize].lerp(snapped_src_pos[b as usize], t_ab);
        // Project exact cut point cleanly onto the symmetry plane (`d == 0`)
        let exact_cut = raw_cut - plane_n * (raw_cut - origin).dot(plane_n);
        let id = out_pos.len() as u32;
        out_pos.push(exact_cut);
        prov.push(PointProvenance::EdgeLerp(a as usize, b as usize, t_ab));
        cache.insert((a, b), id);
        (id, t_uv)
    };

    let mut new_v2p: Vec<u32> = Vec::new();
    let mut new_offsets: Vec<u32> = vec![0];
    let mut new_kinds: Vec<PrimKind> = Vec::new();
    let mut vtx_prov: Vec<VertexProvenance> = Vec::new();
    let mut prim_gather: Vec<usize> = Vec::new();

    for p_idx in 0..input.prim_count() {
        let kind = input.topology.prim_kind(p_idx);
        let range = input.topology.prim_vertex_range(p_idx);
        match kind {
            PrimKind::Polygon => {
                if range.len() < 3 {
                    continue;
                }
                let verts: Vec<usize> = range.collect();
                let m = verts.len();
                let mut clipped_pts: Vec<u32> = Vec::with_capacity(m + 2);
                let mut clipped_vprov: Vec<VertexProvenance> = Vec::with_capacity(m + 2);

                for i in 0..m {
                    let v_curr = verts[i];
                    let v_next = verts[(i + 1) % m];
                    let p_curr = input.topology.vertex_to_point[v_curr];
                    let p_next = input.topology.vertex_to_point[v_next];
                    let d_curr = dists[p_curr as usize];
                    let d_next = dists[p_next as usize];

                    if d_curr >= 0.0 {
                        let mapped = get_or_insert_orig_pt(
                            p_curr,
                            &mut kept_pt_map,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        if clipped_pts.last().copied() != Some(mapped) {
                            clipped_pts.push(mapped);
                            clipped_vprov.push(VertexProvenance::Orig(v_curr));
                        }
                        if d_curr > 0.0 && d_next < 0.0 {
                            let (cut_pt, t_uv) = get_or_insert_cut_pt(
                                p_curr,
                                p_next,
                                &mut edge_cut_cache,
                                &mut new_positions,
                                &mut pt_prov,
                            );
                            if clipped_pts.last().copied() != Some(cut_pt) {
                                clipped_pts.push(cut_pt);
                                clipped_vprov
                                    .push(VertexProvenance::EdgeLerp(v_curr, v_next, t_uv));
                            }
                        }
                    } else if d_next > 0.0 {
                        let (cut_pt, t_uv) = get_or_insert_cut_pt(
                            p_curr,
                            p_next,
                            &mut edge_cut_cache,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        if clipped_pts.last().copied() != Some(cut_pt) {
                            clipped_pts.push(cut_pt);
                            clipped_vprov.push(VertexProvenance::EdgeLerp(v_curr, v_next, t_uv));
                        }
                    }
                }

                if clipped_pts.len() > 1 && clipped_pts.first() == clipped_pts.last() {
                    clipped_pts.pop();
                    clipped_vprov.pop();
                }
                if clipped_pts.len() >= 3 {
                    new_v2p.extend_from_slice(&clipped_pts);
                    vtx_prov.extend_from_slice(&clipped_vprov);
                    new_offsets.push(new_v2p.len() as u32);
                    new_kinds.push(PrimKind::Polygon);
                    prim_gather.push(p_idx);
                }
            }
            PrimKind::Polyline { closed } => {
                if range.len() < 2 {
                    continue;
                }
                let mut verts: Vec<usize> = range.collect();
                if closed {
                    verts.push(verts[0]);
                }
                let mut cur_chain_pts: Vec<u32> = Vec::new();
                let mut cur_chain_vprov: Vec<VertexProvenance> = Vec::new();

                for w in verts.windows(2) {
                    let (v0, v1) = (w[0], w[1]);
                    let p0 = input.topology.vertex_to_point[v0];
                    let p1 = input.topology.vertex_to_point[v1];
                    let d0 = dists[p0 as usize];
                    let d1 = dists[p1 as usize];

                    if d0 >= 0.0 && d1 >= 0.0 {
                        let m0 = get_or_insert_orig_pt(
                            p0,
                            &mut kept_pt_map,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        let m1 = get_or_insert_orig_pt(
                            p1,
                            &mut kept_pt_map,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        if cur_chain_pts.last().copied() != Some(m0) {
                            cur_chain_pts.push(m0);
                            cur_chain_vprov.push(VertexProvenance::Orig(v0));
                        }
                        if cur_chain_pts.last().copied() != Some(m1) {
                            cur_chain_pts.push(m1);
                            cur_chain_vprov.push(VertexProvenance::Orig(v1));
                        }
                    } else if d0 >= 0.0 && d1 < 0.0 {
                        let m0 = get_or_insert_orig_pt(
                            p0,
                            &mut kept_pt_map,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        if cur_chain_pts.last().copied() != Some(m0) {
                            cur_chain_pts.push(m0);
                            cur_chain_vprov.push(VertexProvenance::Orig(v0));
                        }
                        if d0 > 0.0 {
                            let (cut, t) = get_or_insert_cut_pt(
                                p0,
                                p1,
                                &mut edge_cut_cache,
                                &mut new_positions,
                                &mut pt_prov,
                            );
                            if cur_chain_pts.last().copied() != Some(cut) {
                                cur_chain_pts.push(cut);
                                cur_chain_vprov.push(VertexProvenance::EdgeLerp(v0, v1, t));
                            }
                        }
                        if cur_chain_pts.len() >= 2 {
                            new_v2p.extend_from_slice(&cur_chain_pts);
                            vtx_prov.extend_from_slice(&cur_chain_vprov);
                            new_offsets.push(new_v2p.len() as u32);
                            new_kinds.push(PrimKind::Polyline { closed: false });
                            prim_gather.push(p_idx);
                        }
                        cur_chain_pts.clear();
                        cur_chain_vprov.clear();
                    } else if d0 < 0.0 && d1 >= 0.0 {
                        if d1 > 0.0 {
                            let (cut, t) = get_or_insert_cut_pt(
                                p0,
                                p1,
                                &mut edge_cut_cache,
                                &mut new_positions,
                                &mut pt_prov,
                            );
                            cur_chain_pts.push(cut);
                            cur_chain_vprov.push(VertexProvenance::EdgeLerp(v0, v1, t));
                        }
                        let m1 = get_or_insert_orig_pt(
                            p1,
                            &mut kept_pt_map,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        if cur_chain_pts.last().copied() != Some(m1) {
                            cur_chain_pts.push(m1);
                            cur_chain_vprov.push(VertexProvenance::Orig(v1));
                        }
                    }
                }
                if cur_chain_pts.len() >= 2 {
                    let still_closed = closed
                        && cur_chain_pts.first() == cur_chain_pts.last()
                        && cur_chain_pts.len() > 3;
                    if still_closed {
                        cur_chain_pts.pop();
                        cur_chain_vprov.pop();
                    }
                    new_v2p.extend_from_slice(&cur_chain_pts);
                    vtx_prov.extend_from_slice(&cur_chain_vprov);
                    new_offsets.push(new_v2p.len() as u32);
                    new_kinds.push(PrimKind::Polyline {
                        closed: still_closed,
                    });
                    prim_gather.push(p_idx);
                }
            }
            PrimKind::Instance { .. } => {
                if range.len() == 1 {
                    let v0 = range.start;
                    let p0 = input.topology.vertex_to_point[v0];
                    if dists[p0 as usize] >= 0.0 {
                        let m0 = get_or_insert_orig_pt(
                            p0,
                            &mut kept_pt_map,
                            &mut new_positions,
                            &mut pt_prov,
                        );
                        new_v2p.push(m0);
                        vtx_prov.push(VertexProvenance::Orig(v0));
                        new_offsets.push(new_v2p.len() as u32);
                        new_kinds.push(kind);
                        prim_gather.push(p_idx);
                    }
                }
            }
        }
    }

    // Preserve standalone point clouds (`prim_count == 0`) filtered to `d >= 0`
    if input.prim_count() == 0 {
        for pt in 0..orig_pt_count as u32 {
            if dists[pt as usize] >= 0.0 {
                let _ =
                    get_or_insert_orig_pt(pt, &mut kept_pt_map, &mut new_positions, &mut pt_prov);
            }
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
            let mut interp = interpolate_point_column(col, &pt_prov);
            if k == "N"
                && let Some(ns) = interp.make_mut_vec3()
            {
                for n in ns.iter_mut() {
                    let u = n.normalize_or_zero();
                    if u != Vec3::ZERO {
                        *n = u;
                    }
                }
            }
            point_attribs.insert(k.clone(), interp);
        }
    }

    let vertex_attribs = input
        .vertex_attribs
        .iter()
        .map(|(k, col)| {
            (
                k.clone(),
                interpolate_vertex_column(col, &vtx_prov, k == "N"),
            )
        })
        .collect();

    let prim_attribs = input
        .prim_attribs
        .iter()
        .map(|(k, col)| (k.clone(), col.gather(&prim_gather)))
        .collect();

    let mut groups = BTreeMap::new();
    for (gname, grp) in &input.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => ElementGroup::new(
                AttributeDomain::Point,
                pt_prov
                    .iter()
                    .map(|&pr| match pr {
                        PointProvenance::Orig(i) => grp.mask[i],
                        PointProvenance::EdgeLerp(a, b, _) => grp.mask[a] && grp.mask[b],
                    })
                    .collect(),
            ),
            AttributeDomain::Vertex => ElementGroup::new(
                AttributeDomain::Vertex,
                vtx_prov
                    .iter()
                    .map(|&pr| match pr {
                        VertexProvenance::Orig(i) => grp.mask[i],
                        VertexProvenance::EdgeLerp(a, b, _) => grp.mask[a] && grp.mask[b],
                    })
                    .collect(),
            ),
            AttributeDomain::Primitive => ElementGroup::new(
                AttributeDomain::Primitive,
                prim_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Detail => grp.clone(),
        };
        groups.insert(gname.clone(), mapped);
    }

    let out = Geometry {
        point_count: new_positions.len(),
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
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

/// Evaluates `op = "mirror"` (`alias: symmetry`).
pub fn eval_mirror(input: &Geometry, params: &MirrorParams) -> Result<Geometry, OpError> {
    let origin = crate::limits::EvalLimits::require_finite_vec3("mirror", "origin", params.origin)?;
    let raw_normal = match params.axis {
        Some(MirrorAxis::X) => Vec3::X,
        Some(MirrorAxis::Y) => Vec3::Y,
        Some(MirrorAxis::Z) => Vec3::Z,
        None => crate::limits::EvalLimits::require_finite_vec3("mirror", "normal", params.normal)?,
    };
    let mut plane_n = raw_normal.normalize_or_zero();
    if plane_n == Vec3::ZERO {
        return Err(OpError::InvalidParam {
            op: "mirror",
            param: "normal",
            reason: "mirror plane normal must be non-zero".to_string(),
        });
    }
    if !params.keep_positive {
        plane_n = -plane_n;
    }
    let tol = crate::limits::EvalLimits::require_range_f32(
        "mirror",
        "tolerance",
        params.tolerance,
        0.0,
        10.0,
    )?;

    let est_mult = if params.merge_original {
        2usize
    } else {
        1usize
    };
    crate::limits::EvalLimits::check_output_budget(
        "mirror",
        "merge_original",
        input
            .point_count()
            .saturating_mul(est_mult)
            .saturating_add(input.prim_count() * 2),
        input.prim_count().saturating_mul(est_mult),
    )?;

    let base_holder: Geometry;
    let base = if params.clip_plane {
        base_holder = slice_half_space(input, origin, plane_n, tol)?;
        &base_holder
    } else {
        input
    };

    if base.point_count() == 0 {
        return Ok(base.clone());
    }

    // Mode A: Reflect-only (`merge_original = false`) — clean reflection with proper winding reversal!
    if !params.merge_original {
        let mut out = base.clone();
        for p in out.positions_mut().iter_mut() {
            *p = reflect_point(*p, origin, plane_n);
        }
        for attr_name in ["N", "tangent"] {
            if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, attr_name)
                && let Some(vs) = col.make_mut_vec3()
            {
                for v in vs.iter_mut() {
                    *v = reflect_vec(*v, plane_n);
                }
            }
            if let Some(col) = out.vertex_attribs.get_mut(attr_name)
                && let Some(vs) = col.make_mut_vec3()
            {
                for v in vs.iter_mut() {
                    *v = reflect_vec(*v, plane_n);
                }
            }
            if let Some(col) = out.prim_attribs.get_mut(attr_name)
                && let Some(vs) = col.make_mut_vec3()
            {
                for v in vs.iter_mut() {
                    *v = reflect_vec(*v, plane_n);
                }
            }
        }
        if let Some(col) = out.get_attrib_mut(AttributeDomain::Point, "orient")
            && let Some(qs) = col.make_mut_quat()
        {
            for q in qs.iter_mut() {
                *q = reflect_quat(*q, plane_n);
            }
        }

        // Reverse polygon winding so outward CCW normals stay valid!
        let mut new_v2p = Vec::with_capacity(out.vertex_count());
        let mut new_offsets = Vec::with_capacity(out.prim_count() + 1);
        new_offsets.push(0);
        let mut new_kinds = Vec::with_capacity(out.prim_count());
        let mut vtx_gather = Vec::with_capacity(out.vertex_count());
        for p_idx in 0..out.prim_count() {
            let kind = out.topology.prim_kind(p_idx);
            let range = out.topology.prim_vertex_range(p_idx);
            if kind == PrimKind::Polygon {
                for v in range.rev() {
                    new_v2p.push(out.topology.vertex_to_point[v]);
                    vtx_gather.push(v);
                }
            } else {
                for v in range {
                    new_v2p.push(out.topology.vertex_to_point[v]);
                    vtx_gather.push(v);
                }
            }
            new_offsets.push(new_v2p.len() as u32);
            new_kinds.push(kind);
        }
        out.vertex_attribs = out
            .vertex_attribs
            .iter()
            .map(|(k, col)| {
                let mut gathered = col.gather(&vtx_gather);
                if (k == "uv" || k == "uv2")
                    && let Some(uvs) = gathered.make_mut_vec2()
                {
                    for uv in uvs.iter_mut() {
                        uv.x = 1.0 - uv.x;
                    }
                }
                (k.clone(), gathered)
            })
            .collect();
        for grp in out.groups.values_mut() {
            if grp.domain == AttributeDomain::Vertex {
                *grp = ElementGroup::new(
                    AttributeDomain::Vertex,
                    vtx_gather.iter().map(|&i| grp.mask[i]).collect(),
                );
            }
        }
        out.topology = Topology::from_raw(new_v2p, new_offsets, new_kinds)?;
        out.insert_group(
            "mirrored_prims",
            AttributeDomain::Primitive,
            vec![true; out.prim_count()],
        )?;
        out.validate()?;
        return Ok(out);
    }

    // Mode B: Symmetrical Merge + Seam Welding (`merge_original = true`)
    let base_pos = base.positions();
    let base_pt_len = base.point_count();
    let mut out_positions = base_pos.to_vec();
    let mut mirrored_pt_idx = vec![0u32; base_pt_len];
    let mut is_seam_base_pt = vec![false; base_pt_len];
    let mut extra_pt_src: Vec<usize> = Vec::new();

    for (i, &p) in base_pos.iter().enumerate() {
        let d = (p - origin).dot(plane_n);
        if params.weld_seam && d.abs() <= tol {
            // Snap exact seam point onto the symmetry plane and share directly across both halves!
            out_positions[i] = p - plane_n * d;
            mirrored_pt_idx[i] = i as u32;
            is_seam_base_pt[i] = true;
        } else {
            let new_id = out_positions.len() as u32;
            out_positions.push(reflect_point(p, origin, plane_n));
            mirrored_pt_idx[i] = new_id;
            extra_pt_src.push(i);
        }
    }

    let total_pts = out_positions.len();
    let mut seam_mask = vec![false; total_pts];
    for (i, &is_seam) in is_seam_base_pt.iter().enumerate() {
        seam_mask[i] = is_seam;
    }

    let base_prim_len = base.prim_count();
    let mut new_v2p = Vec::with_capacity(base.vertex_count() * 2);
    let mut new_offsets = Vec::with_capacity(base_prim_len * 2 + 1);
    new_offsets.push(0);
    let mut new_kinds = Vec::with_capacity(base_prim_len * 2);
    let mut vtx_src: Vec<(usize, bool)> = Vec::with_capacity(base.vertex_count() * 2);
    let mut prim_src: Vec<usize> = Vec::with_capacity(base_prim_len * 2);
    let mut mirrored_prim_mask: Vec<bool> = Vec::with_capacity(base_prim_len * 2);

    // 1. Original half primitives
    for p_idx in 0..base_prim_len {
        let range = base.topology.prim_vertex_range(p_idx);
        for v in range {
            new_v2p.push(base.topology.vertex_to_point[v]);
            vtx_src.push((v, false));
        }
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(base.topology.prim_kind(p_idx));
        prim_src.push(p_idx);
        mirrored_prim_mask.push(false);
    }

    // 2. Mirrored half primitives (skipping primitives whose vertices ALL lie on the welded seam!)
    for p_idx in 0..base_prim_len {
        let kind = base.topology.prim_kind(p_idx);
        let range = base.topology.prim_vertex_range(p_idx);
        let all_on_seam = params.weld_seam
            && range
                .clone()
                .all(|v| is_seam_base_pt[base.topology.vertex_to_point[v] as usize]);
        if all_on_seam {
            continue;
        }
        match kind {
            PrimKind::Polygon => {
                for v in range.rev() {
                    let orig_pt = base.topology.vertex_to_point[v] as usize;
                    new_v2p.push(mirrored_pt_idx[orig_pt]);
                    vtx_src.push((v, true));
                }
            }
            PrimKind::Polyline { .. } | PrimKind::Instance { .. } => {
                for v in range {
                    let orig_pt = base.topology.vertex_to_point[v] as usize;
                    new_v2p.push(mirrored_pt_idx[orig_pt]);
                    vtx_src.push((v, true));
                }
            }
        }
        new_offsets.push(new_v2p.len() as u32);
        new_kinds.push(kind);
        prim_src.push(p_idx);
        mirrored_prim_mask.push(true);
    }

    crate::limits::EvalLimits::check_output_budget(
        "mirror",
        "merge_original",
        total_pts,
        new_kinds.len(),
    )?;

    // Gather & reflect Point attributes
    let mut pt_gather: Vec<usize> = (0..base_pt_len).collect();
    pt_gather.extend_from_slice(&extra_pt_src);

    let mut point_attribs = BTreeMap::new();
    let smooth_seam_cos = libm::cosf(42.0f32.to_radians());
    for (k, col) in &base.point_attribs {
        if k == "P" {
            point_attribs.insert(
                "P".to_string(),
                AttributeColumn::from_vec3(out_positions.clone()),
            );
        } else {
            let mut gathered = col.gather(&pt_gather);
            if (k == "N" || k == "tangent")
                && let Some(vs) = gathered.make_mut_vec3()
            {
                for v in &mut vs[base_pt_len..] {
                    *v = reflect_vec(*v, plane_n);
                }
                if k == "N" {
                    for i in 0..base_pt_len {
                        if is_seam_base_pt[i] {
                            let refl = reflect_vec(vs[i], plane_n);
                            if vs[i].dot(refl) >= smooth_seam_cos {
                                let avg = (vs[i] + refl).normalize_or_zero();
                                if avg != Vec3::ZERO {
                                    vs[i] = avg;
                                }
                            }
                        }
                    }
                }
            } else if k == "orient"
                && let Some(qs) = gathered.make_mut_quat()
            {
                for q in &mut qs[base_pt_len..] {
                    *q = reflect_quat(*q, plane_n);
                }
            }
            point_attribs.insert(k.clone(), gathered);
        }
    }

    // Gather & reflect Vertex attributes (smoothly projecting seam vertex normals tangent-continuous across plane when smooth!)
    let vtx_indices: Vec<usize> = vtx_src.iter().map(|&(v, _)| v).collect();
    let mut vertex_attribs = BTreeMap::new();
    for (k, col) in &base.vertex_attribs {
        let mut gathered = col.gather(&vtx_indices);
        if (k == "N" || k == "tangent")
            && let Some(vs) = gathered.make_mut_vec3()
        {
            for (out_v, &(_, is_mir)) in vtx_src.iter().enumerate() {
                let pt = new_v2p[out_v] as usize;
                let mut n_cur = if is_mir {
                    reflect_vec(vs[out_v], plane_n)
                } else {
                    vs[out_v]
                };
                if k == "N" && pt < base_pt_len && is_seam_base_pt[pt] {
                    let partner = reflect_vec(n_cur, plane_n);
                    if n_cur.dot(partner) >= smooth_seam_cos {
                        let avg = (n_cur + partner).normalize_or_zero();
                        if avg != Vec3::ZERO {
                            n_cur = avg;
                        }
                    }
                }
                vs[out_v] = n_cur;
            }
        } else if (k == "uv" || k == "uv2")
            && let Some(uvs) = gathered.make_mut_vec2()
        {
            for (out_v, &(_, is_mir)) in vtx_src.iter().enumerate() {
                if is_mir {
                    uvs[out_v].x = 1.0 - uvs[out_v].x;
                }
            }
        }
        vertex_attribs.insert(k.clone(), gathered);
    }

    // Gather & reflect Primitive attributes
    let mut prim_attribs = BTreeMap::new();
    for (k, col) in &base.prim_attribs {
        let mut gathered = col.gather(&prim_src);
        if (k == "N" || k == "tangent")
            && let Some(vs) = gathered.make_mut_vec3()
        {
            for (out_p, &is_mir) in mirrored_prim_mask.iter().enumerate() {
                if is_mir {
                    vs[out_p] = reflect_vec(vs[out_p], plane_n);
                }
            }
        }
        prim_attribs.insert(k.clone(), gathered);
    }

    let mut groups = BTreeMap::new();
    for (gname, grp) in &base.groups {
        let mapped = match grp.domain {
            AttributeDomain::Point => ElementGroup::new(
                AttributeDomain::Point,
                pt_gather.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Vertex => ElementGroup::new(
                AttributeDomain::Vertex,
                vtx_indices.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Primitive => ElementGroup::new(
                AttributeDomain::Primitive,
                prim_src.iter().map(|&i| grp.mask[i]).collect(),
            ),
            AttributeDomain::Detail => grp.clone(),
        };
        groups.insert(gname.clone(), mapped);
    }
    groups.insert(
        "mirrored_prims".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, mirrored_prim_mask),
    );
    groups.insert(
        "mirror_seam".to_string(),
        ElementGroup::new(AttributeDomain::Point, seam_mask),
    );

    let out = Geometry {
        point_count: total_pts,
        topology: Topology::from_raw(new_v2p, new_offsets, new_kinds)?,
        point_attribs,
        vertex_attribs,
        prim_attribs,
        detail_attribs: base.detail_attribs.clone(),
        groups,
        prototypes: base.prototypes.clone(),
    };
    out.validate()?;
    Ok(out)
}
