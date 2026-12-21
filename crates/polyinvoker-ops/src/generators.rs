use std::collections::BTreeMap;

use glam::{Vec2, Vec3};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

fn default_box_size() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_origin() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_divisions_3() -> [u32; 3] {
    [1, 1, 1]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BoxParams {
    #[serde(default = "default_box_size")]
    pub size: [f32; 3],
    #[serde(default = "default_origin")]
    pub center: [f32; 3],
    #[serde(default = "default_divisions_3")]
    pub divisions: [u32; 3],
}

impl Default for BoxParams {
    fn default() -> Self {
        Self {
            size: default_box_size(),
            center: default_origin(),
            divisions: default_divisions_3(),
        }
    }
}

pub fn eval_box(params: &BoxParams) -> Result<Geometry, OpError> {
    for (i, &s) in params.size.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 {
            return Err(OpError::InvalidParam {
                op: "box",
                param: "size",
                reason: format!("size[{i}] must be finite and > 0, got {s}"),
            });
        }
    }
    for (i, &d) in params.divisions.iter().enumerate() {
        if d == 0 || d > 1024 {
            return Err(OpError::InvalidParam {
                op: "box",
                param: "divisions",
                reason: format!("divisions[{i}] must be in 1..=1024, got {d}"),
            });
        }
    }

    let [nx, ny, nz] = params.divisions;
    let face_count_u64 =
        2u64 * ((nx as u64 * ny as u64) + (ny as u64 * nz as u64) + (nx as u64 * nz as u64));
    let pt_count_u64 = face_count_u64 + 2;
    crate::limits::EvalLimits::check_output_budget(
        "box",
        "divisions",
        usize::try_from(pt_count_u64).unwrap_or(usize::MAX),
        usize::try_from(face_count_u64).unwrap_or(usize::MAX),
    )?;
    let size = Vec3::from_array(params.size);
    let center = crate::limits::EvalLimits::require_finite_vec3("box", "center", params.center)?;
    let min = center - size * 0.5;

    let mut point_lookup: BTreeMap<(u32, u32, u32), u32> = BTreeMap::new();
    let mut positions: Vec<Vec3> = Vec::new();

    let mut get_point = |ix: u32, iy: u32, iz: u32| -> u32 {
        *point_lookup.entry((ix, iy, iz)).or_insert_with(|| {
            let fx = ix as f32 / nx as f32;
            let fy = iy as f32 / ny as f32;
            let fz = iz as f32 / nz as f32;
            let pos = min + Vec3::new(fx * size.x, fy * size.y, fz * size.z);
            let idx = positions.len() as u32;
            positions.push(pos);
            idx
        })
    };

    let face_count = 2 * ((nx * ny) + (ny * nz) + (nx * nz)) as usize;
    let mut quads: Vec<[u32; 4]> = Vec::with_capacity(face_count);
    let mut vertex_normals: Vec<Vec3> = Vec::with_capacity(face_count * 4);
    let mut vertex_uvs: Vec<Vec2> = Vec::with_capacity(face_count * 4);

    let mut push_quad = |pts: [u32; 4], normal: Vec3, uvs: [Vec2; 4]| {
        quads.push(pts);
        vertex_normals.extend_from_slice(&[normal, normal, normal, normal]);
        vertex_uvs.extend_from_slice(&uvs);
    };

    // +Z face (iz = nz)
    for iy in 0..ny {
        let v0 = iy as f32 / ny as f32;
        let v1 = (iy + 1) as f32 / ny as f32;
        for ix in 0..nx {
            let u0 = ix as f32 / nx as f32;
            let u1 = (ix + 1) as f32 / nx as f32;
            let pts = [
                get_point(ix, iy, nz),
                get_point(ix + 1, iy, nz),
                get_point(ix + 1, iy + 1, nz),
                get_point(ix, iy + 1, nz),
            ];
            push_quad(
                pts,
                Vec3::Z,
                [
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
            );
        }
    }

    // -Z face (iz = 0)
    for iy in 0..ny {
        let v0 = iy as f32 / ny as f32;
        let v1 = (iy + 1) as f32 / ny as f32;
        for ix in 0..nx {
            let u0 = 1.0 - (ix + 1) as f32 / nx as f32;
            let u1 = 1.0 - ix as f32 / nx as f32;
            let pts = [
                get_point(ix + 1, iy, 0),
                get_point(ix, iy, 0),
                get_point(ix, iy + 1, 0),
                get_point(ix + 1, iy + 1, 0),
            ];
            push_quad(
                pts,
                Vec3::NEG_Z,
                [
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
            );
        }
    }

    // +X face (ix = nx)
    for iy in 0..ny {
        let v0 = iy as f32 / ny as f32;
        let v1 = (iy + 1) as f32 / ny as f32;
        for iz in 0..nz {
            let u0 = 1.0 - (iz + 1) as f32 / nz as f32;
            let u1 = 1.0 - iz as f32 / nz as f32;
            let pts = [
                get_point(nx, iy, iz + 1),
                get_point(nx, iy, iz),
                get_point(nx, iy + 1, iz),
                get_point(nx, iy + 1, iz + 1),
            ];
            push_quad(
                pts,
                Vec3::X,
                [
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
            );
        }
    }

    // -X face (ix = 0)
    for iy in 0..ny {
        let v0 = iy as f32 / ny as f32;
        let v1 = (iy + 1) as f32 / ny as f32;
        for iz in 0..nz {
            let u0 = iz as f32 / nz as f32;
            let u1 = (iz + 1) as f32 / nz as f32;
            let pts = [
                get_point(0, iy, iz),
                get_point(0, iy, iz + 1),
                get_point(0, iy + 1, iz + 1),
                get_point(0, iy + 1, iz),
            ];
            push_quad(
                pts,
                Vec3::NEG_X,
                [
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
            );
        }
    }

    // +Y face (iy = ny)
    for iz in 0..nz {
        let v0 = 1.0 - (iz + 1) as f32 / nz as f32;
        let v1 = 1.0 - iz as f32 / nz as f32;
        for ix in 0..nx {
            let u0 = ix as f32 / nx as f32;
            let u1 = (ix + 1) as f32 / nx as f32;
            let pts = [
                get_point(ix, ny, iz + 1),
                get_point(ix + 1, ny, iz + 1),
                get_point(ix + 1, ny, iz),
                get_point(ix, ny, iz),
            ];
            push_quad(
                pts,
                Vec3::Y,
                [
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
            );
        }
    }

    // -Y face (iy = 0)
    for iz in 0..nz {
        let v0 = iz as f32 / nz as f32;
        let v1 = (iz + 1) as f32 / nz as f32;
        for ix in 0..nx {
            let u0 = ix as f32 / nx as f32;
            let u1 = (ix + 1) as f32 / nx as f32;
            let pts = [
                get_point(ix, 0, iz),
                get_point(ix + 1, 0, iz),
                get_point(ix + 1, 0, iz + 1),
                get_point(ix, 0, iz + 1),
            ];
            push_quad(
                pts,
                Vec3::NEG_Y,
                [
                    Vec2::new(u0, v0),
                    Vec2::new(u1, v0),
                    Vec2::new(u1, v1),
                    Vec2::new(u0, v1),
                ],
            );
        }
    }

    let mut geo = Geometry::from_points_and_polygons(positions, &quads)?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vertex_normals),
    )?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(vertex_uvs),
    )?;
    Ok(geo)
}

fn default_grid_size() -> [f32; 2] {
    [2.0, 2.0]
}

fn default_grid_res() -> u32 {
    10
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GridOrientation {
    #[default]
    #[serde(alias = "xz")]
    Zx,
    Xy,
    Yz,
}

/// Parameters for `grid`: creates an open planar quad sheet on the `zx` (`xz`), `xy`, or `yz` plane.
///
/// Note: `rows` and `cols` are **vertex counts** (`>= 2`), NOT segment counts (unlike `box.divisions`).
/// For example, `rows = 2, cols = 2` produces `1x1 = 1` quad (`4` vertices), while `rows = 5, cols = 5`
/// produces `4x4 = 16` quads (`25` vertices).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridParams {
    #[serde(default = "default_grid_size")]
    pub size: [f32; 2],
    #[serde(default = "default_origin")]
    pub center: [f32; 3],
    /// Vertex count along the second grid axis (`>= 2`; produces `rows - 1` quad spans, unlike `box.divisions` segment counts).
    #[serde(default = "default_grid_res")]
    pub rows: u32,
    /// Vertex count along the first grid axis (`>= 2`; produces `cols - 1` quad spans, unlike `box.divisions` segment counts).
    #[serde(default = "default_grid_res")]
    pub cols: u32,
    #[serde(default)]
    pub orientation: GridOrientation,
}

impl Default for GridParams {
    fn default() -> Self {
        Self {
            size: default_grid_size(),
            center: default_origin(),
            rows: default_grid_res(),
            cols: default_grid_res(),
            orientation: GridOrientation::default(),
        }
    }
}

pub fn eval_grid(params: &GridParams) -> Result<Geometry, OpError> {
    if !params.size[0].is_finite()
        || params.size[0] <= 0.0
        || !params.size[1].is_finite()
        || params.size[1] <= 0.0
    {
        return Err(OpError::InvalidParam {
            op: "grid",
            param: "size",
            reason: "grid size components must be finite and > 0".to_string(),
        });
    }
    if params.rows < 2 || params.rows > 4096 || params.cols < 2 || params.cols > 4096 {
        return Err(OpError::InvalidParam {
            op: "grid",
            param: "rows/cols",
            reason: format!(
                "rows ({}) and cols ({}) must be in 2..=4096",
                params.rows, params.cols
            ),
        });
    }

    let rows = params.rows;
    let cols = params.cols;
    let pt_count_u64 = rows as u64 * cols as u64;
    let prim_count_u64 = (rows - 1) as u64 * (cols - 1) as u64;
    crate::limits::EvalLimits::check_output_budget(
        "grid",
        "rows/cols",
        usize::try_from(pt_count_u64).unwrap_or(usize::MAX),
        usize::try_from(prim_count_u64).unwrap_or(usize::MAX),
    )?;
    let center = crate::limits::EvalLimits::require_finite_vec3("grid", "center", params.center)?;
    let [sx, sy] = params.size;

    let pt_count = (rows * cols) as usize;
    let mut positions = Vec::with_capacity(pt_count);
    let mut uvs = Vec::with_capacity(pt_count);

    let normal = match params.orientation {
        GridOrientation::Zx => Vec3::Y,
        GridOrientation::Xy => Vec3::Z,
        GridOrientation::Yz => Vec3::X,
    };

    for r in 0..rows {
        let v = r as f32 / (rows - 1) as f32;
        let c1 = (v - 0.5) * sy;
        for c in 0..cols {
            let u = c as f32 / (cols - 1) as f32;
            let c0 = (u - 0.5) * sx;
            let local = match params.orientation {
                GridOrientation::Zx => Vec3::new(c0, 0.0, c1),
                GridOrientation::Xy => Vec3::new(c0, c1, 0.0),
                GridOrientation::Yz => Vec3::new(0.0, c0, c1),
            };
            positions.push(center + local);
            uvs.push(Vec2::new(u, v));
        }
    }

    let quad_count = ((rows - 1) * (cols - 1)) as usize;
    let mut quads = Vec::with_capacity(quad_count);
    for r in 0..(rows - 1) {
        for c in 0..(cols - 1) {
            let i00 = r * cols + c;
            let i10 = r * cols + (c + 1);
            let i11 = (r + 1) * cols + (c + 1);
            let i01 = (r + 1) * cols + c;
            match params.orientation {
                // In XZ plane, +X cross +Z = -Y, so reverse winding for +Y outward normal!
                GridOrientation::Zx => quads.push([i00, i01, i11, i10]),
                GridOrientation::Xy | GridOrientation::Yz => quads.push([i00, i10, i11, i01]),
            }
        }
    }

    let mut geo = Geometry::from_points_and_polygons(positions, &quads)?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(vec![normal; pt_count]),
    )?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "uv",
        AttributeColumn::from_vec2(uvs),
    )?;
    Ok(geo)
}

fn default_radius() -> f32 {
    0.5
}

fn default_subdivisions() -> u32 {
    2
}

fn default_sphere_rows() -> u32 {
    16
}

fn default_sphere_cols() -> u32 {
    32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SphereKind {
    #[default]
    #[serde(alias = "ico")]
    Icosphere,
    #[serde(alias = "uv_sphere")]
    Uv,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SphereParams {
    #[serde(default = "default_radius")]
    pub radius: f32,
    #[serde(default = "default_origin")]
    pub center: [f32; 3],
    #[serde(default)]
    pub kind: SphereKind,
    #[serde(default = "default_subdivisions")]
    pub subdivisions: u32,
    #[serde(default = "default_sphere_rows")]
    pub rows: u32,
    #[serde(default = "default_sphere_cols")]
    pub cols: u32,
}

impl Default for SphereParams {
    fn default() -> Self {
        Self {
            radius: default_radius(),
            center: default_origin(),
            kind: SphereKind::default(),
            subdivisions: default_subdivisions(),
            rows: default_sphere_rows(),
            cols: default_sphere_cols(),
        }
    }
}

pub fn eval_sphere(params: &SphereParams) -> Result<Geometry, OpError> {
    if !params.radius.is_finite() || params.radius <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "sphere",
            param: "radius",
            reason: format!("radius must be finite and > 0, got {}", params.radius),
        });
    }

    let center = crate::limits::EvalLimits::require_finite_vec3("sphere", "center", params.center)?;
    match params.kind {
        SphereKind::Icosphere => eval_icosphere(center, params.radius, params.subdivisions),
        SphereKind::Uv => eval_uv_sphere(center, params.radius, params.rows, params.cols),
    }
}

fn eval_icosphere(center: Vec3, radius: f32, subdivisions: u32) -> Result<Geometry, OpError> {
    if subdivisions > 7 {
        return Err(OpError::InvalidParam {
            op: "sphere",
            param: "subdivisions",
            reason: format!("icosphere subdivisions must be <= 7, got {subdivisions}"),
        });
    }

    let t = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut unit_dirs = vec![
        Vec3::new(-1.0, t, 0.0).normalize(),
        Vec3::new(1.0, t, 0.0).normalize(),
        Vec3::new(-1.0, -t, 0.0).normalize(),
        Vec3::new(1.0, -t, 0.0).normalize(),
        Vec3::new(0.0, -1.0, t).normalize(),
        Vec3::new(0.0, 1.0, t).normalize(),
        Vec3::new(0.0, -1.0, -t).normalize(),
        Vec3::new(0.0, 1.0, -t).normalize(),
        Vec3::new(t, 0.0, -1.0).normalize(),
        Vec3::new(t, 0.0, 1.0).normalize(),
        Vec3::new(-t, 0.0, -1.0).normalize(),
        Vec3::new(-t, 0.0, 1.0).normalize(),
    ];

    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivisions {
        let mut midpoint_cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let mut mid = |i: u32, j: u32| -> u32 {
                let key = if i < j { (i, j) } else { (j, i) };
                *midpoint_cache.entry(key).or_insert_with(|| {
                    let dir = (unit_dirs[i as usize] + unit_dirs[j as usize]).normalize();
                    let idx = unit_dirs.len() as u32;
                    unit_dirs.push(dir);
                    idx
                })
            };
            let ab = mid(a, b);
            let bc = mid(b, c);
            let ca = mid(c, a);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let positions: Vec<Vec3> = unit_dirs.iter().map(|&d| center + d * radius).collect();
    let mut geo = Geometry::from_points_and_polygons(positions, &tris)?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(unit_dirs),
    )?;
    Ok(geo)
}

fn eval_uv_sphere(center: Vec3, radius: f32, rows: u32, cols: u32) -> Result<Geometry, OpError> {
    if !(3..=1024).contains(&rows) || !(3..=2048).contains(&cols) {
        return Err(OpError::InvalidParam {
            op: "sphere",
            param: "rows/cols",
            reason: format!("rows ({rows}) must be in 3..=1024 and cols ({cols}) in 3..=2048"),
        });
    }

    // Point 0 = top pole (+Y), rings 1..rows, last point = bottom pole (-Y).
    let pt_count = 2 + ((rows - 1) as usize).saturating_mul(cols as usize);
    let prim_count = (rows as usize).saturating_mul(cols as usize);
    crate::limits::EvalLimits::check_output_budget("sphere", "rows/cols", pt_count, prim_count)?;
    let mut positions = Vec::with_capacity(pt_count);
    let mut normals = Vec::with_capacity(pt_count);

    positions.push(center + Vec3::Y * radius);
    normals.push(Vec3::Y);

    for r in 1..rows {
        let phi = std::f32::consts::PI * (r as f32 / rows as f32);
        let sin_phi = libm::sinf(phi);
        let cos_phi = libm::cosf(phi);
        for c in 0..cols {
            let theta = std::f32::consts::TAU * (c as f32 / cols as f32);
            // Right-handed Y-up: c increases counter-clockwise around +Y when viewed from +Y:
            // x = sin(phi) * sin(theta), z = sin(phi) * cos(theta).
            let dir = Vec3::new(
                sin_phi * libm::sinf(theta),
                cos_phi,
                sin_phi * libm::cosf(theta),
            );
            positions.push(center + dir * radius);
            normals.push(dir);
        }
    }

    let bottom_idx = positions.len() as u32;
    positions.push(center + Vec3::NEG_Y * radius);
    normals.push(Vec3::NEG_Y);

    let mut polys: Vec<Vec<u32>> = Vec::with_capacity((rows * cols) as usize);
    let mut vertex_uvs: Vec<Vec2> = Vec::new();

    // Top cap triangles
    for c in 0..cols {
        let c_next = (c + 1) % cols;
        let i0 = 1 + c;
        let i1 = 1 + c_next;
        polys.push(vec![0, i0, i1]);
        let u0 = c as f32 / cols as f32;
        let u1 = (c + 1) as f32 / cols as f32;
        let v_top = 1.0;
        let v_ring = 1.0 - (1.0 / rows as f32);
        vertex_uvs.extend_from_slice(&[
            Vec2::new((u0 + u1) * 0.5, v_top),
            Vec2::new(u0, v_ring),
            Vec2::new(u1, v_ring),
        ]);
    }

    // Middle ring quads
    for r in 1..(rows - 1) {
        let ring0 = 1 + (r - 1) * cols;
        let ring1 = 1 + r * cols;
        let v0 = 1.0 - (r as f32 / rows as f32);
        let v1 = 1.0 - ((r + 1) as f32 / rows as f32);
        for c in 0..cols {
            let c_next = (c + 1) % cols;
            let p00 = ring0 + c;
            let p10 = ring0 + c_next;
            let p11 = ring1 + c_next;
            let p01 = ring1 + c;
            polys.push(vec![p00, p01, p11, p10]);
            let u0 = c as f32 / cols as f32;
            let u1 = (c + 1) as f32 / cols as f32;
            vertex_uvs.extend_from_slice(&[
                Vec2::new(u0, v0),
                Vec2::new(u0, v1),
                Vec2::new(u1, v1),
                Vec2::new(u1, v0),
            ]);
        }
    }

    // Bottom cap triangles
    let last_ring = 1 + (rows - 2) * cols;
    let v_last = 1.0 / rows as f32;
    for c in 0..cols {
        let c_next = (c + 1) % cols;
        let i0 = last_ring + c;
        let i1 = last_ring + c_next;
        polys.push(vec![i0, bottom_idx, i1]);
        let u0 = c as f32 / cols as f32;
        let u1 = (c + 1) as f32 / cols as f32;
        vertex_uvs.extend_from_slice(&[
            Vec2::new(u0, v_last),
            Vec2::new((u0 + u1) * 0.5, 0.0),
            Vec2::new(u1, v_last),
        ]);
    }

    let mut geo = Geometry::from_points_and_polygons(positions, &polys)?;
    geo.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(normals),
    )?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(vertex_uvs),
    )?;
    Ok(geo)
}

fn default_height() -> f32 {
    1.0
}

fn default_cyl_segments() -> u32 {
    24
}

fn default_one_u32() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CylinderParams {
    #[serde(default = "default_radius")]
    pub radius: f32,
    #[serde(default)]
    pub radius_top: Option<f32>,
    #[serde(default = "default_height")]
    pub height: f32,
    #[serde(default = "default_origin")]
    pub center: [f32; 3],
    #[serde(default = "default_cyl_segments")]
    pub segments: u32,
    #[serde(default = "default_one_u32")]
    pub height_segments: u32,
    #[serde(default = "default_true")]
    pub caps: bool,
}

impl Default for CylinderParams {
    fn default() -> Self {
        Self {
            radius: default_radius(),
            radius_top: None,
            height: default_height(),
            center: default_origin(),
            segments: default_cyl_segments(),
            height_segments: 1,
            caps: true,
        }
    }
}

pub fn eval_cylinder(params: &CylinderParams) -> Result<Geometry, OpError> {
    let r_bot = params.radius;
    let r_top = params.radius_top.unwrap_or(params.radius);
    if !r_bot.is_finite()
        || r_bot < 0.0
        || !r_top.is_finite()
        || r_top < 0.0
        || (r_bot == 0.0 && r_top == 0.0)
    {
        return Err(OpError::InvalidParam {
            op: "cylinder",
            param: "radius",
            reason: "radii must be finite, >= 0, and not both 0".to_string(),
        });
    }
    if !params.height.is_finite() || params.height <= 0.0 {
        return Err(OpError::InvalidParam {
            op: "cylinder",
            param: "height",
            reason: format!("height must be finite and > 0, got {}", params.height),
        });
    }
    if params.segments < 3 || params.segments > 2048 {
        return Err(OpError::InvalidParam {
            op: "cylinder",
            param: "segments",
            reason: format!("segments must be in 3..=2048, got {}", params.segments),
        });
    }
    if params.height_segments == 0 || params.height_segments > 1024 {
        return Err(OpError::InvalidParam {
            op: "cylinder",
            param: "height_segments",
            reason: format!(
                "height_segments must be in 1..=1024, got {}",
                params.height_segments
            ),
        });
    }

    let segs = params.segments;
    let h_segs = params.height_segments;
    let est_pts = ((h_segs as usize) + 1).saturating_mul(segs as usize);
    let est_prims = (h_segs as usize)
        .saturating_mul(segs as usize)
        .saturating_add(if params.caps { 2 } else { 0 });
    crate::limits::EvalLimits::check_output_budget(
        "cylinder",
        "segments/height_segments",
        est_pts,
        est_prims,
    )?;
    let center =
        crate::limits::EvalLimits::require_finite_vec3("cylinder", "center", params.center)?;
    let y0 = -params.height * 0.5;

    // Generate rings from bottom (h = 0) to top (h = h_segs).
    // If r_bot == 0 or r_top == 0, collapse that extreme ring into a single apex point!
    let mut positions: Vec<Vec3> = Vec::new();
    let mut ring_indices: Vec<Vec<u32>> = Vec::with_capacity((h_segs + 1) as usize);

    for h in 0..=h_segs {
        let t = h as f32 / h_segs as f32;
        let r = r_bot + (r_top - r_bot) * t;
        let y = y0 + params.height * t;
        if r == 0.0 && (h == 0 || h == h_segs) {
            let idx = positions.len() as u32;
            positions.push(center + Vec3::new(0.0, y, 0.0));
            ring_indices.push(vec![idx; segs as usize]);
        } else {
            let mut ring = Vec::with_capacity(segs as usize);
            for s in 0..segs {
                let theta = std::f32::consts::TAU * (s as f32 / segs as f32);
                let pos = center + Vec3::new(r * libm::sinf(theta), y, r * libm::cosf(theta));
                let idx = positions.len() as u32;
                positions.push(pos);
                ring.push(idx);
            }
            ring_indices.push(ring);
        }
    }

    let slope_y = (r_bot - r_top) / params.height;
    let mut polys: Vec<Vec<u32>> = Vec::new();
    let mut vertex_normals: Vec<Vec3> = Vec::new();

    for h in 0..h_segs {
        let r0 = &ring_indices[h as usize];
        let r1 = &ring_indices[(h + 1) as usize];
        let bot_collapsed = r0[0] == r0[1];
        let top_collapsed = r1[0] == r1[1];

        for s in 0..segs {
            let s_next = (s + 1) % segs;
            let theta0 = std::f32::consts::TAU * (s as f32 / segs as f32);
            let theta1 = std::f32::consts::TAU * (s_next as f32 / segs as f32);
            let n0 = Vec3::new(libm::sinf(theta0), slope_y, libm::cosf(theta0)).normalize();
            let n1 = Vec3::new(libm::sinf(theta1), slope_y, libm::cosf(theta1)).normalize();

            let b0 = r0[s as usize];
            let b1 = r0[s_next as usize];
            let t1 = r1[s_next as usize];
            let t0 = r1[s as usize];

            if bot_collapsed {
                // Bottom apex triangle: [b0, t1, t0]
                polys.push(vec![b0, t1, t0]);
                let n_mid = (n0 + n1).normalize_or_zero();
                vertex_normals.extend_from_slice(&[n_mid, n1, n0]);
            } else if top_collapsed {
                // Top apex triangle: [b0, b1, t0]
                polys.push(vec![b0, b1, t0]);
                let n_mid = (n0 + n1).normalize_or_zero();
                vertex_normals.extend_from_slice(&[n0, n1, n_mid]);
            } else {
                // Side quad: [b0, b1, t1, t0] (CCW outward)
                polys.push(vec![b0, b1, t1, t0]);
                vertex_normals.extend_from_slice(&[n0, n1, n1, n0]);
            }
        }
    }

    if params.caps {
        // Bottom cap (-Y outward normal: reverse ring order)
        let bot_ring = &ring_indices[0];
        if bot_ring[0] != bot_ring[1] {
            let cap: Vec<u32> = bot_ring.iter().rev().copied().collect();
            vertex_normals.resize(vertex_normals.len() + cap.len(), Vec3::NEG_Y);
            polys.push(cap);
        }
        // Top cap (+Y outward normal: forward ring order)
        let top_ring = &ring_indices[h_segs as usize];
        if top_ring[0] != top_ring[1] {
            let cap: Vec<u32> = top_ring.clone();
            vertex_normals.resize(vertex_normals.len() + cap.len(), Vec3::Y);
            polys.push(cap);
        }
    }

    let mut geo = Geometry::from_points_and_polygons(positions, &polys)?;
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "N",
        AttributeColumn::from_vec3(vertex_normals),
    )?;
    Ok(geo)
}

fn default_weld_distance() -> f32 {
    1e-5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportGlbParams {
    pub path: String,
    #[serde(default = "default_weld_distance")]
    pub weld_distance: f32,
    /// Optional single node name prefix whitelist (combined with `node_prefixes`).
    #[serde(default)]
    pub node_prefix: Option<String>,
    /// Optional list of node name prefixes to import.
    #[serde(default)]
    pub node_prefixes: Vec<String>,
    /// Optional single node name prefix to exclude (combined with `exclude_prefixes`).
    #[serde(default)]
    pub exclude_prefix: Option<String>,
    /// Optional list of node name prefixes to exclude.
    #[serde(default)]
    pub exclude_prefixes: Vec<String>,
    /// Optional `@material` slot filter (case-insensitive).
    #[serde(default)]
    pub material_filter: Vec<String>,
    /// Optional world-space minimum `[x, y, z]` bounds clip.
    #[serde(default)]
    pub bounds_min: Option<[f32; 3]>,
    /// Optional world-space maximum `[x, y, z]` bounds clip.
    #[serde(default)]
    pub bounds_max: Option<[f32; 3]>,
}

#[cfg(target_arch = "wasm32")]
pub fn eval_import_glb(_params: &ImportGlbParams) -> Result<Geometry, OpError> {
    Err(OpError::InvalidParam {
        op: "import_glb",
        param: "path",
        reason: "import_glb is unavailable in wasm32 builds (no local filesystem)".to_string(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn eval_import_glb(params: &ImportGlbParams) -> Result<Geometry, OpError> {
    if params.path.trim().is_empty() {
        return Err(OpError::InvalidParam {
            op: "import_glb",
            param: "path",
            reason: "path must not be empty".to_string(),
        });
    }
    let mut node_prefixes = params.node_prefixes.clone();
    if let Some(p) = &params.node_prefix
        && !p.trim().is_empty()
    {
        node_prefixes.push(p.trim().to_string());
    }
    let mut exclude_prefixes = params.exclude_prefixes.clone();
    if let Some(p) = &params.exclude_prefix
        && !p.trim().is_empty()
    {
        exclude_prefixes.push(p.trim().to_string());
    }
    crate::limits::EvalLimits::require_finite_f32(
        "import_glb",
        "weld_distance",
        params.weld_distance,
    )?;
    let bounds_clip = match (params.bounds_min, params.bounds_max) {
        (Some(lo), Some(hi)) => {
            let lo_v =
                crate::limits::EvalLimits::require_finite_vec3("import_glb", "bounds_min", lo)?;
            let hi_v =
                crate::limits::EvalLimits::require_finite_vec3("import_glb", "bounds_max", hi)?;
            Some((lo_v, hi_v))
        }
        (None, None) => None,
        _ => {
            return Err(OpError::InvalidParam {
                op: "import_glb",
                param: "bounds_min/bounds_max",
                reason: "specify both bounds_min and bounds_max when spatially clipping an import"
                    .to_string(),
            });
        }
    };

    let opts = polyinvoker_io::GlbImportOptions {
        weld_distance: params.weld_distance,
        auto_weld: false,
        exact_weld: false,
        node_prefixes,
        exclude_prefixes,
        material_filter: params.material_filter.clone(),
        bounds_clip,
    };
    let geo = polyinvoker_io::import_glb_file_with_options(&params.path, &opts)?;
    crate::limits::EvalLimits::check_output_budget(
        "import_glb",
        "path",
        geo.point_count(),
        geo.prim_count(),
    )?;
    Ok(geo)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportObjParams {
    pub path: String,
    /// Optional explicit vertex weld distance in meters. When omitted and `auto_weld = true`, uses scale-adaptive auto-welding.
    #[serde(default)]
    pub weld_distance: Option<f32>,
    /// Enable scale-adaptive vertex welding when `weld_distance` is omitted (`default = true`).
    #[serde(default = "default_true")]
    pub auto_weld: bool,
}

#[cfg(target_arch = "wasm32")]
pub fn eval_import_obj(_params: &ImportObjParams) -> Result<Geometry, OpError> {
    Err(OpError::InvalidParam {
        op: "import_obj",
        param: "path",
        reason: "import_obj is unavailable in wasm32 builds (no local filesystem)".to_string(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn eval_import_obj(params: &ImportObjParams) -> Result<Geometry, OpError> {
    if params.path.trim().is_empty() {
        return Err(OpError::InvalidParam {
            op: "import_obj",
            param: "path",
            reason: "path must not be empty".to_string(),
        });
    }
    let geo = if let Some(wd) = params.weld_distance {
        crate::limits::EvalLimits::require_finite_f32("import_obj", "weld_distance", wd)?;
        if wd < 0.0 {
            return Err(OpError::InvalidParam {
                op: "import_obj",
                param: "weld_distance",
                reason: format!("weld_distance must be >= 0, got {wd}"),
            });
        }
        polyinvoker_io::import_obj_file_with_weld(&params.path, wd)?
    } else if params.auto_weld {
        polyinvoker_io::import_obj_file_auto_weld(&params.path)?
    } else {
        polyinvoker_io::import_obj_file_with_weld(&params.path, 0.0)?
    };
    crate::limits::EvalLimits::check_output_budget(
        "import_obj",
        "path",
        geo.point_count(),
        geo.prim_count(),
    )?;
    Ok(geo)
}
