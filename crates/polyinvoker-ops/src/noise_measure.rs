use std::collections::BTreeMap;

use glam::Vec3;
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry, PrimKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

/// Scalar or 3-axis frequency specification (`frequency = 2.0` or `frequency = [2.0, 0.5, 2.0]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum FloatOrVec3 {
    Scalar(f32),
    Vec3([f32; 3]),
}

impl FloatOrVec3 {
    pub fn to_vec3(self) -> Vec3 {
        match self {
            Self::Scalar(s) => Vec3::splat(s),
            Self::Vec3(v) => Vec3::from_array(v),
        }
    }
}

impl Default for FloatOrVec3 {
    fn default() -> Self {
        Self::Scalar(1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NoiseType {
    #[default]
    Fbm,
    #[serde(alias = "perlin")]
    Simplex,
    Ridge,
    #[serde(alias = "cellular")]
    Worley,
}

fn default_point_domain() -> AttributeDomain {
    AttributeDomain::Point
}

fn default_p_name() -> String {
    "P".to_string()
}

fn default_seed() -> u32 {
    42
}

fn default_octaves() -> u32 {
    4
}

fn default_lacunarity() -> f32 {
    2.0
}

fn default_gain() -> f32 {
    0.5
}

fn default_amplitude() -> f32 {
    0.15
}

fn default_zero_3() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribNoiseParams {
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    #[serde(default = "default_p_name")]
    pub name: String,
    #[serde(default)]
    pub noise_type: NoiseType,
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default)]
    pub frequency: FloatOrVec3,
    #[serde(default = "default_octaves")]
    pub octaves: u32,
    #[serde(default = "default_lacunarity")]
    pub lacunarity: f32,
    #[serde(default = "default_gain")]
    pub gain: f32,
    #[serde(default = "default_amplitude")]
    pub amplitude: f32,
    #[serde(default = "default_zero_3")]
    pub offset: [f32; 3],
    #[serde(default)]
    pub bias: f32,
    /// When `name == "P"`, displace along `@N` if `true`, or apply 3D vector offset `(nx, ny, nz)` if `false`.
    #[serde(default = "default_true")]
    pub displace_along_normal: bool,
    /// When writing a non-`P` attribute, emit a `Vec3` column instead of `F32`.
    #[serde(default)]
    pub vector: bool,
    /// Remap signed `[-1, 1]` FBM/Simplex noise into `[0, 1]` before scaling by `amplitude`.
    #[serde(default)]
    pub remap_zero_to_one: bool,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub mask_attrib: Option<String>,
}

impl Default for AttribNoiseParams {
    fn default() -> Self {
        Self {
            domain: AttributeDomain::Point,
            name: default_p_name(),
            noise_type: NoiseType::Fbm,
            seed: 42,
            frequency: FloatOrVec3::Scalar(1.0),
            octaves: 4,
            lacunarity: 2.0,
            gain: 0.5,
            amplitude: 0.15,
            offset: [0.0, 0.0, 0.0],
            bias: 0.0,
            displace_along_normal: true,
            vector: false,
            remap_zero_to_one: false,
            group: None,
            mask_attrib: None,
        }
    }
}

#[inline]
fn hash_lattice(ix: i32, iy: i32, iz: i32, seed: u32) -> u32 {
    let mut h = seed.wrapping_mul(0x9E37_79B9);
    h ^= (ix as u32).wrapping_mul(0x85EB_CA6B);
    h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64);
    h ^= (iy as u32).wrapping_mul(0xC2B2_AE35);
    h = h.rotate_left(15).wrapping_mul(5).wrapping_add(0x1656_67B1);
    h ^= (iz as u32).wrapping_mul(0x27D4_EB2F);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// Deterministic 3D OpenSimplex / Perlin-style gradient noise in `[-1.0, 1.0]`.
fn grad_noise_3d(p: Vec3, seed: u32) -> f32 {
    const GRADS: [[f32; 3]; 16] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0],
        [0.0, -1.0, -1.0],
    ];

    if !p.is_finite() {
        return 0.0;
    }
    let p = if p.abs().max_element() > 1.0e7 {
        Vec3::new(
            p.x.rem_euclid(65536.0),
            p.y.rem_euclid(65536.0),
            p.z.rem_euclid(65536.0),
        )
    } else {
        p
    };
    let p0 = p.floor();
    let ix = p0.x as i32;
    let iy = p0.y as i32;
    let iz = p0.z as i32;
    let f = p - p0;
    // Quintic fade 6t^5 - 15t^4 + 10t^3
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let g = |dx: i32, dy: i32, dz: i32| -> f32 {
        let h = hash_lattice(
            ix.wrapping_add(dx),
            iy.wrapping_add(dy),
            iz.wrapping_add(dz),
            seed,
        ) & 15;
        let gr = Vec3::from_array(GRADS[h as usize]);
        gr.dot(f - Vec3::new(dx as f32, dy as f32, dz as f32))
    };

    let n000 = g(0, 0, 0);
    let n100 = g(1, 0, 0);
    let n010 = g(0, 1, 0);
    let n110 = g(1, 1, 0);
    let n001 = g(0, 0, 1);
    let n101 = g(1, 0, 1);
    let n011 = g(0, 1, 1);
    let n111 = g(1, 1, 1);

    let nx00 = n000 + (n100 - n000) * u.x;
    let nx10 = n010 + (n110 - n010) * u.x;
    let nx01 = n001 + (n101 - n001) * u.x;
    let nx11 = n011 + (n111 - n011) * u.x;

    let nxy0 = nx00 + (nx10 - nx00) * u.y;
    let nxy1 = nx01 + (nx11 - nx01) * u.y;

    (nxy0 + (nxy1 - nxy0) * u.z).clamp(-1.0, 1.0)
}

/// Deterministic 3D Worley / cellular F1 distance in `[0.0, 1.0]`.
fn worley_3d(p: Vec3, seed: u32) -> f32 {
    if !p.is_finite() {
        return 0.0;
    }
    let p = if p.abs().max_element() > 1.0e7 {
        Vec3::new(
            p.x.rem_euclid(65536.0),
            p.y.rem_euclid(65536.0),
            p.z.rem_euclid(65536.0),
        )
    } else {
        p
    };
    let cell = p.floor();
    let ix = cell.x as i32;
    let iy = cell.y as i32;
    let iz = cell.z as i32;

    let mut min_dist_sq = f32::MAX;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cx = ix.wrapping_add(dx);
                let cy = iy.wrapping_add(dy);
                let cz = iz.wrapping_add(dz);
                let hx = hash_lattice(cx, cy, cz, seed);
                let hy = hash_lattice(cx, cy, cz, seed.wrapping_add(0x517C_C1B7));
                let hz = hash_lattice(cx, cy, cz, seed.wrapping_add(0x9E37_79B9));
                let jitter = Vec3::new(
                    (hx & 0xFFFF) as f32 / 65535.0,
                    (hy & 0xFFFF) as f32 / 65535.0,
                    (hz & 0xFFFF) as f32 / 65535.0,
                );
                let feat = Vec3::new(cx as f32, cy as f32, cz as f32) + jitter;
                min_dist_sq = min_dist_sq.min(p.distance_squared(feat));
            }
        }
    }
    min_dist_sq.sqrt().min(1.0)
}

/// Deterministic 3D gradient noise in `[-1.0, 1.0]` for expression and growth-field evaluators.
pub(crate) fn sample_simplex_3d(p: Vec3, seed: u32) -> f32 {
    grad_noise_3d(p, seed)
}

/// Deterministic 3D fractal Brownian motion (FBM) noise in `[-1.0, 1.0]`.
pub(crate) fn sample_fbm_3d(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let oct = octaves.clamp(1, crate::limits::EvalLimits::MAX_NOISE_OCTAVES);
    let mut coord = p;
    let mut sum = 0.0f32;
    let mut amp = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..oct {
        sum += grad_noise_3d(coord, seed.wrapping_add(o.wrapping_mul(1013))) * amp;
        norm += amp;
        coord *= 2.0;
        amp *= 0.5;
    }
    if norm > 0.0 {
        (sum / norm).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Deterministic 3D Worley / cellular F1 distance in `[0.0, 1.0]`.
pub(crate) fn sample_worley_3d(p: Vec3, seed: u32) -> f32 {
    worley_3d(p, seed)
}

/// Deterministic divergence-free 3D curl noise vector field (computed via central differences
/// on three independently seeded 3D gradient-noise potentials).
pub(crate) fn sample_curl_3d(p: Vec3, seed: u32) -> Vec3 {
    if !p.is_finite() {
        return Vec3::ZERO;
    }
    const EPS: f32 = 0.01;
    const INV_2EPS: f32 = 1.0 / (2.0 * EPS);
    let sx = seed;
    let sy = seed.wrapping_add(0x517C_C1B7);
    let sz = seed.wrapping_add(0x9E37_79B9);

    let dx = Vec3::new(EPS, 0.0, 0.0);
    let dy = Vec3::new(0.0, EPS, 0.0);
    let dz = Vec3::new(0.0, 0.0, EPS);

    let dpz_dy = (grad_noise_3d(p + dy, sz) - grad_noise_3d(p - dy, sz)) * INV_2EPS;
    let dpy_dz = (grad_noise_3d(p + dz, sy) - grad_noise_3d(p - dz, sy)) * INV_2EPS;

    let dpx_dz = (grad_noise_3d(p + dz, sx) - grad_noise_3d(p - dz, sx)) * INV_2EPS;
    let dpz_dx = (grad_noise_3d(p + dx, sz) - grad_noise_3d(p - dx, sz)) * INV_2EPS;

    let dpy_dx = (grad_noise_3d(p + dx, sy) - grad_noise_3d(p - dx, sy)) * INV_2EPS;
    let dpx_dy = (grad_noise_3d(p + dy, sx) - grad_noise_3d(p - dy, sx)) * INV_2EPS;

    Vec3::new(dpz_dy - dpy_dz, dpx_dz - dpz_dx, dpy_dx - dpx_dy) * 0.5
}

pub fn sample_noise_scalar(p: Vec3, params: &AttribNoiseParams, seed: u32) -> f32 {
    let octaves = params
        .octaves
        .clamp(1, crate::limits::EvalLimits::MAX_NOISE_OCTAVES);
    let freq = params.frequency.to_vec3();
    let offset = Vec3::from_array(params.offset);
    let mut coord = (p + offset) * freq;

    let raw = match params.noise_type {
        NoiseType::Simplex => {
            let n = grad_noise_3d(coord, seed);
            if params.remap_zero_to_one {
                n * 0.5 + 0.5
            } else {
                n
            }
        }
        NoiseType::Fbm => {
            let mut sum = 0.0f32;
            let mut amp = 1.0f32;
            let mut norm = 0.0f32;
            for o in 0..octaves {
                sum += grad_noise_3d(coord, seed.wrapping_add(o * 1013)) * amp;
                norm += amp;
                coord *= params.lacunarity;
                amp *= params.gain;
            }
            let n = if norm > 0.0 { sum / norm } else { 0.0 };
            if params.remap_zero_to_one {
                n * 0.5 + 0.5
            } else {
                n
            }
        }
        NoiseType::Ridge => {
            let mut sum = 0.0f32;
            let mut amp = 0.5f32;
            let mut weight = 1.0f32;
            let mut norm = 0.0f32;
            for o in 0..octaves {
                let mut signal = 1.0 - grad_noise_3d(coord, seed.wrapping_add(o * 1619)).abs();
                signal *= signal;
                signal *= weight;
                weight = (signal * 2.0).clamp(0.0, 1.0);
                sum += signal * amp;
                norm += amp;
                coord *= params.lacunarity;
                amp *= params.gain;
            }
            if norm > 0.0 {
                (sum / norm).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
        NoiseType::Worley => {
            let mut sum = 0.0f32;
            let mut amp = 1.0f32;
            let mut norm = 0.0f32;
            for o in 0..octaves {
                sum += worley_3d(coord, seed.wrapping_add(o * 2749)) * amp;
                norm += amp;
                coord *= params.lacunarity;
                amp *= params.gain;
            }
            if norm > 0.0 {
                (sum / norm).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
    };

    raw * params.amplitude + params.bias
}

pub fn eval_attrib_noise(
    input: &Geometry,
    params: &AttribNoiseParams,
) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_range_u32(
        "attrib_noise",
        "octaves",
        params.octaves,
        1,
        crate::limits::EvalLimits::MAX_NOISE_OCTAVES,
    )?;
    if !params.frequency.to_vec3().is_finite() {
        return Err(OpError::InvalidParam {
            op: "attrib_noise",
            param: "frequency",
            reason: "frequency must be finite".to_string(),
        });
    }
    crate::limits::EvalLimits::require_finite_f32("attrib_noise", "lacunarity", params.lacunarity)?;
    crate::limits::EvalLimits::require_finite_f32("attrib_noise", "gain", params.gain)?;
    crate::limits::EvalLimits::require_finite_f32("attrib_noise", "amplitude", params.amplitude)?;
    crate::limits::EvalLimits::require_finite_f32("attrib_noise", "bias", params.bias)?;
    crate::limits::EvalLimits::require_finite_vec3("attrib_noise", "offset", params.offset)?;

    let mask: Option<Vec<bool>> = match &params.group {
        Some(gname) => {
            let grp = input
                .get_group(gname)
                .ok_or_else(|| OpError::group_not_found(input, gname))?;
            if grp.domain == params.domain {
                Some(grp.mask.as_ref().clone())
            } else {
                let pt_mask = input
                    .resolve_point_mask(gname)
                    .ok_or_else(|| OpError::group_not_found(input, gname))?;
                Some(match params.domain {
                    AttributeDomain::Point => pt_mask,
                    AttributeDomain::Vertex => input
                        .topology
                        .vertex_to_point
                        .iter()
                        .map(|&pt| pt_mask[pt as usize])
                        .collect(),
                    AttributeDomain::Primitive => (0..input.prim_count())
                        .map(|p| {
                            let pts = input.topology.prim_points(p);
                            !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
                        })
                        .collect(),
                    AttributeDomain::Detail => vec![true],
                })
            }
        }
        None => None,
    };

    let weights: Option<&[f32]> = match &params.mask_attrib {
        Some(wname) => Some(
            input
                .get_attrib(params.domain, wname)
                .and_then(AttributeColumn::as_f32)
                .ok_or_else(|| {
                    OpError::attrib_not_found(
                        input,
                        "attrib_noise",
                        "mask_attrib",
                        Some(params.domain),
                        wname,
                    )
                })?,
        ),
        None => None,
    };

    let len = input.domain_len(params.domain);
    let positions = input.positions();

    let sample_coords: Vec<Vec3> = match params.domain {
        AttributeDomain::Point => positions.to_vec(),
        AttributeDomain::Vertex => input
            .topology
            .vertex_to_point
            .iter()
            .map(|&pt| positions[pt as usize])
            .collect(),
        AttributeDomain::Primitive => (0..input.prim_count())
            .map(|p| {
                let pts = input.topology.prim_points(p);
                if pts.is_empty() {
                    Vec3::ZERO
                } else {
                    pts.iter().map(|&i| positions[i as usize]).sum::<Vec3>() / pts.len() as f32
                }
            })
            .collect(),
        AttributeDomain::Detail => vec![Vec3::ZERO],
    };

    let mut out = input.clone();

    if params.domain == AttributeDomain::Point && params.name == "P" {
        let normals: Vec<Vec3> = if params.displace_along_normal {
            if let Some(pn) = input
                .get_attrib(AttributeDomain::Point, "N")
                .and_then(AttributeColumn::as_vec3)
            {
                pn.to_vec()
            } else {
                let computed = input.compute_point_normals();
                let all_zero = computed.iter().all(|n| *n == Vec3::ZERO);
                if all_zero {
                    // Polyline / point cloud fallback: displace using 3D vector noise!
                    Vec::new()
                } else {
                    computed
                }
            }
        } else {
            Vec::new()
        };

        let pos_mut = out.positions_mut();
        for (i, p) in pos_mut.iter_mut().enumerate() {
            if mask.as_ref().is_some_and(|m| !m[i]) {
                continue;
            }
            let w = weights.map_or(1.0, |ws| ws[i]);
            let c = sample_coords[i];
            if !normals.is_empty() {
                let d = sample_noise_scalar(c, params, params.seed) * w;
                *p += normals[i] * d;
            } else {
                let dx = sample_noise_scalar(c, params, params.seed) * w;
                let dy = sample_noise_scalar(c, params, params.seed.wrapping_add(7919)) * w;
                let dz = sample_noise_scalar(c, params, params.seed.wrapping_add(15485863)) * w;
                *p += Vec3::new(dx, dy, dz);
            }
        }

        // Recompute smooth point normals if the mesh had point normals and polygons!
        let has_polys =
            (0..out.prim_count()).any(|i| out.topology.prim_kind(i) == PrimKind::Polygon);
        if has_polys && out.get_attrib(AttributeDomain::Point, "N").is_some() {
            let new_normals = out.compute_point_normals();
            out.insert_attrib(
                AttributeDomain::Point,
                "N",
                AttributeColumn::from_vec3(new_normals),
            )?;
        }
        return Ok(out);
    }

    if params.vector {
        let mut vals = match out
            .get_attrib(params.domain, &params.name)
            .and_then(AttributeColumn::as_vec3)
        {
            Some(existing) => existing.to_vec(),
            None => vec![Vec3::ZERO; len],
        };
        for i in 0..len {
            if mask.as_ref().is_some_and(|m| !m[i]) {
                continue;
            }
            let w = weights.map_or(1.0, |ws| ws[i]);
            let c = sample_coords[i];
            vals[i] = Vec3::new(
                sample_noise_scalar(c, params, params.seed) * w,
                sample_noise_scalar(c, params, params.seed.wrapping_add(7919)) * w,
                sample_noise_scalar(c, params, params.seed.wrapping_add(15485863)) * w,
            );
        }
        out.insert_attrib(
            params.domain,
            params.name.clone(),
            AttributeColumn::from_vec3(vals),
        )?;
    } else {
        let mut vals = match out
            .get_attrib(params.domain, &params.name)
            .and_then(AttributeColumn::as_f32)
        {
            Some(existing) => existing.to_vec(),
            None => vec![0.0; len],
        };
        for i in 0..len {
            if mask.as_ref().is_some_and(|m| !m[i]) {
                continue;
            }
            let w = weights.map_or(1.0, |ws| ws[i]);
            vals[i] = sample_noise_scalar(sample_coords[i], params, params.seed) * w;
        }
        out.insert_attrib(
            params.domain,
            params.name.clone(),
            AttributeColumn::from_f32(vals),
        )?;
    }

    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasureParams {
    #[serde(default = "default_true")]
    pub compute_area: bool,
    #[serde(default = "default_true")]
    pub compute_perimeter: bool,
    #[serde(default = "default_true")]
    pub compute_curvature: bool,
    /// Multiplier scaling signed dihedral angle normalized by `PI/2` before clamping to `[-1.0, 1.0]`.
    #[serde(default = "default_curvature_scale")]
    pub curvature_scale: f32,
}

fn default_curvature_scale() -> f32 {
    1.0
}

impl Default for MeasureParams {
    fn default() -> Self {
        Self {
            compute_area: true,
            compute_perimeter: true,
            compute_curvature: true,
            curvature_scale: 1.0,
        }
    }
}

/// Computes `@area` (Primitive `F32`), `@perimeter` (Primitive `F32`), and signed dihedral
/// `@curvature` (Point `F32`, `-1.0` concave crevice `.. +1.0` convex ridge, ignoring flat coplanar triangulation diagonals).
pub fn eval_measure(input: &Geometry, params: &MeasureParams) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_f32(
        "measure",
        "curvature_scale",
        params.curvature_scale,
    )?;
    let positions = input.positions();
    let prim_count = input.prim_count();
    let pt_count = input.point_count();

    let mut areas = if params.compute_area {
        Vec::with_capacity(prim_count)
    } else {
        Vec::new()
    };
    let mut perimeters = if params.compute_perimeter {
        Vec::with_capacity(prim_count)
    } else {
        Vec::new()
    };

    let mut prim_normals = vec![Vec3::ZERO; prim_count];
    let mut prim_centroids = vec![Vec3::ZERO; prim_count];

    // Undirected edge (min_pt, max_pt) -> up to 2 incident polygon indices (deterministic order)
    let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();

    for prim_idx in 0..prim_count {
        let kind = input.topology.prim_kind(prim_idx);
        let pts = input.topology.prim_points(prim_idx);
        match kind {
            PrimKind::Polygon => {
                let n = pts.len();
                if n < 3 {
                    if params.compute_area {
                        areas.push(0.0);
                    }
                    if params.compute_perimeter {
                        perimeters.push(0.0);
                    }
                    continue;
                }
                let mut newell = Vec3::ZERO;
                let mut perim = 0.0f32;
                let mut c_sum = Vec3::ZERO;

                for i in 0..n {
                    let u = pts[i];
                    let v = pts[(i + 1) % n];
                    let pu = positions[u as usize];
                    let pv = positions[v as usize];
                    c_sum += pu;
                    perim += pu.distance(pv);
                    newell.x += (pu.y - pv.y) * (pu.z + pv.z);
                    newell.y += (pu.z - pv.z) * (pu.x + pv.x);
                    newell.z += (pu.x - pv.x) * (pu.y + pv.y);

                    if params.compute_curvature && u != v {
                        let key = if u < v { (u, v) } else { (v, u) };
                        edge_faces.entry(key).or_default().push(prim_idx);
                    }
                }

                let len = newell.length();
                if params.compute_area {
                    areas.push(0.5 * len);
                }
                if params.compute_perimeter {
                    perimeters.push(perim);
                }
                if len > 1e-12 {
                    prim_normals[prim_idx] = newell / len;
                }
                prim_centroids[prim_idx] = c_sum / (n as f32);
            }
            PrimKind::Polyline { closed } => {
                if params.compute_area {
                    areas.push(0.0);
                }
                if params.compute_perimeter {
                    let mut len = 0.0f32;
                    if pts.len() >= 2 {
                        for w in pts.windows(2) {
                            len += positions[w[0] as usize].distance(positions[w[1] as usize]);
                        }
                        if closed && let Some(&last_pt) = pts.last() {
                            len += positions[last_pt as usize].distance(positions[pts[0] as usize]);
                        }
                    }
                    perimeters.push(len);
                }
            }
            PrimKind::Instance { .. } => {
                if params.compute_area {
                    areas.push(0.0);
                }
                if params.compute_perimeter {
                    perimeters.push(0.0);
                }
            }
        }
    }

    let mut out = input.clone();
    if params.compute_area {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "area",
            AttributeColumn::from_f32(areas),
        )?;
    }
    if params.compute_perimeter {
        out.insert_attrib(
            AttributeDomain::Primitive,
            "perimeter",
            AttributeColumn::from_f32(perimeters),
        )?;
    }

    if params.compute_curvature {
        let mut pt_weighted_curv = vec![0.0f32; pt_count];
        let mut pt_weight_sum = vec![0.0f32; pt_count];

        for (&(u, v), faces) in &edge_faces {
            if faces.len() != 2 {
                continue;
            }
            let fa = faces[0];
            let fb = faces[1];
            let na = prim_normals[fa];
            let nb = prim_normals[fb];
            if na == Vec3::ZERO || nb == Vec3::ZERO {
                continue;
            }

            let cos_theta = na.dot(nb).clamp(-1.0, 1.0);
            let theta = libm::acosf(cos_theta);
            // Skip coplanar triangulation diagonals so flat face splits never dilute bevel/edge curvature!
            if theta < 1e-3 {
                continue;
            }

            let pu = positions[u as usize];
            let pv = positions[v as usize];
            let mid = (pu + pv) * 0.5;
            let edge_len = pu.distance(pv).max(1e-6);

            let concavity_test =
                (prim_centroids[fb] - mid).dot(na) + (prim_centroids[fa] - mid).dot(nb);
            let sign = if concavity_test < 0.0 { 1.0 } else { -1.0 };

            // Normalize 90 degrees (PI / 2) -> 1.0
            let edge_curv = (sign * (theta / std::f32::consts::FRAC_PI_2) * params.curvature_scale)
                .clamp(-1.0, 1.0);

            for &pt in &[u as usize, v as usize] {
                pt_weighted_curv[pt] += edge_curv * edge_len;
                pt_weight_sum[pt] += edge_len;
            }
        }

        let curvature: Vec<f32> = (0..pt_count)
            .map(|i| {
                if pt_weight_sum[i] > 0.0 {
                    (pt_weighted_curv[i] / pt_weight_sum[i]).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();

        out.insert_attrib(
            AttributeDomain::Point,
            "curvature",
            AttributeColumn::from_f32(curvature),
        )?;
    }

    Ok(out)
}
