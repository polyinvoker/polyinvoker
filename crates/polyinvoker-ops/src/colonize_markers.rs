use std::collections::{BTreeMap, HashMap};

use glam::{Quat, Vec3};
use parry3d::math::Vector as PVec;
use parry3d::query::PointQuery;
use parry3d::shape::{TriMesh, TriMeshFlags};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, PrimKind, Topology, orient_from_normal_and_up,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::noise_measure::{
    AttribNoiseParams, FloatOrVec3, NoiseType, sample_curl_3d, sample_noise_scalar,
};

// ============================================================================
// 1. SPACE_COLONIZATION (3D Branching Roots / Trunks / Climbing Vines + Murray's Law)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ObstacleMode {
    /// Deflects growing branches outside and around closed obstacle volumes (e.g. roots wrapping a bus).
    #[default]
    Avoid,
    /// Projects growing branches onto the support mesh surface + `obstacle_clearance` (e.g. climbing ivy).
    Cling,
}

fn default_sc_iterations() -> u32 {
    64
}
fn default_sc_step_size() -> f32 {
    0.16
}
fn default_sc_influence() -> f32 {
    1.5
}
fn default_sc_kill() -> f32 {
    0.24
}
fn default_sc_inertia() -> f32 {
    0.35
}
fn default_sc_tropism() -> [f32; 3] {
    [0.0, 0.06, 0.0]
}
fn default_sc_murray() -> f32 {
    2.4
}
fn default_sc_tip_radius() -> f32 {
    0.03
}
fn default_sc_max_radius() -> f32 {
    1.25
}
fn default_sc_clearance() -> f32 {
    0.04
}
fn default_sc_smooth() -> u32 {
    2
}
fn default_sc_max_nodes() -> usize {
    4096
}
fn default_sc_noise_freq() -> f32 {
    0.85
}
fn default_sc_curl_freq() -> f32 {
    0.35
}
fn default_sc_seed() -> u32 {
    42
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpaceColonizationParams {
    #[serde(default)]
    pub seed_group: Option<String>,
    #[serde(default)]
    pub attractor_group: Option<String>,
    #[serde(default = "default_sc_iterations")]
    pub iterations: u32,
    #[serde(default = "default_sc_step_size")]
    pub step_size: f32,
    #[serde(default = "default_sc_influence")]
    pub influence_radius: f32,
    #[serde(default = "default_sc_kill")]
    pub kill_distance: f32,
    /// Directional momentum keeping branches flowing smoothly (`0.0 .. 0.9`).
    #[serde(default = "default_sc_inertia")]
    pub inertia: f32,
    /// Phototropism / gravitropism bias vector blended into growth directions each step.
    #[serde(default = "default_sc_tropism")]
    pub tropism: [f32; 3],
    /// 3D FBM gnarl/curl perturbation amplitude (`0.0` = straight botanical branches).
    #[serde(default)]
    pub gnarl_amplitude: f32,
    #[serde(default = "default_sc_noise_freq")]
    pub gnarl_frequency: f32,
    /// Divergence-free low-frequency 3D curl flow-field amplitude steering organic trunk/branch sweep (`0.0` = disabled).
    #[serde(default)]
    pub curl_amplitude: f32,
    #[serde(default = "default_sc_curl_freq")]
    pub curl_frequency: f32,
    /// Optional Point `F32` attribute name on `attractor_points` biasing growth toward high-weight noise/sunlight zones (also auto-uses `@weight` if present).
    #[serde(default)]
    pub attractor_weight_attrib: Option<String>,
    /// Optional initial guided trunk length (meters) grown smoothly through curl/tropism before canopy forking (`0.0` = disabled).
    #[serde(default)]
    pub trunk_height: f32,
    #[serde(default = "default_sc_seed")]
    pub seed: u32,
    /// Murray's Law pipe-model exponent `p` in `r_parent^p = sum(r_child^p)` (typically `2.0 .. 3.0`).
    #[serde(default = "default_sc_murray")]
    pub murray_exponent: f32,
    /// Terminal twig radius written to `@pscale` (meters when paired with `sweep(radius = 1.0)`).
    #[serde(default = "default_sc_tip_radius")]
    pub tip_radius: f32,
    /// Upper clamp on accumulated trunk/root radius before basal flare.
    #[serde(default = "default_sc_max_radius")]
    pub max_radius: f32,
    /// Extra fractional root-collar flare near seed nodes (`0.0` = disabled).
    #[serde(default)]
    pub basal_flare: f32,
    /// How the optional 3rd input mesh constrains growth (`avoid` wraps obstacles, `cling` hugs walls).
    #[serde(default)]
    pub obstacle_mode: ObstacleMode,
    /// Minimum surface clearance in meters from the optional 3rd input obstacle/support mesh.
    #[serde(default = "default_sc_clearance")]
    pub obstacle_clearance: f32,
    /// Polyline smoothing passes along extracted heavy-path chains (re-enforcing obstacle clearance).
    #[serde(default = "default_sc_smooth")]
    pub smooth_iterations: u32,
    /// Appends a zero-`@pscale` apex point to terminal twigs so `sweep` closes tips watertightly.
    #[serde(default = "default_true")]
    pub taper_tips: bool,
    #[serde(default = "default_sc_max_nodes")]
    pub max_nodes: usize,
}

impl Default for SpaceColonizationParams {
    fn default() -> Self {
        Self {
            seed_group: None,
            attractor_group: None,
            iterations: 64,
            step_size: 0.16,
            influence_radius: 1.5,
            kill_distance: 0.24,
            inertia: 0.35,
            tropism: [0.0, 0.06, 0.0],
            gnarl_amplitude: 0.0,
            gnarl_frequency: 0.85,
            curl_amplitude: 0.0,
            curl_frequency: 0.35,
            attractor_weight_attrib: None,
            trunk_height: 0.0,
            seed: 42,
            murray_exponent: 2.4,
            tip_radius: 0.03,
            max_radius: 1.25,
            basal_flare: 0.0,
            obstacle_mode: ObstacleMode::Avoid,
            obstacle_clearance: 0.04,
            smooth_iterations: 2,
            taper_tips: true,
            max_nodes: 4096,
        }
    }
}

struct ObstaclePart {
    trimesh: TriMesh,
    aabb_min: Vec3,
    aabb_max: Vec3,
    is_closed: bool,
}

#[inline]
fn point_aabb_dist_sq_vec(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    let clamped = p.clamp(lo, hi);
    p.distance_squared(clamped)
}

#[inline]
fn point_inside_aabb_vec(p: Vec3, lo: Vec3, hi: Vec3) -> bool {
    p.x >= lo.x - 1e-5
        && p.x <= hi.x + 1e-5
        && p.y >= lo.y - 1e-5
        && p.y <= hi.y + 1e-5
        && p.z >= lo.z - 1e-5
        && p.z <= hi.z + 1e-5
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

fn build_obstacle_parts(geo: &Geometry) -> Result<Vec<ObstaclePart>, OpError> {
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

    let mut parts = Vec::with_capacity(comp_tris.len());
    for tris in comp_tris.into_values() {
        let mut unique_pts: Vec<u32> = tris.iter().flat_map(|t| t.iter().copied()).collect();
        unique_pts.sort_unstable();
        unique_pts.dedup();

        let mut remap: HashMap<u32, u32> = HashMap::with_capacity(unique_pts.len());
        let mut local_pvec: Vec<PVec> = Vec::with_capacity(unique_pts.len());
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for (li, &gpt) in unique_pts.iter().enumerate() {
            remap.insert(gpt, li as u32);
            let p = positions[gpt as usize];
            aabb_min = aabb_min.min(p);
            aabb_max = aabb_max.max(p);
            local_pvec.push(PVec::new(p.x, p.y, p.z));
        }

        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
        let mut local_tris = Vec::with_capacity(tris.len());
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
                op: "space_colonization",
                param: "inputs[2]",
                reason: format!("failed to build obstacle BVH: {e}"),
            })?;
        parts.push(ObstaclePart {
            trimesh,
            aabb_min,
            aabb_max,
            is_closed,
        });
    }
    Ok(parts)
}

fn constrain_point_with_obstacles(
    mut p: Vec3,
    prev_p: Vec3,
    parts: &[ObstaclePart],
    mode: ObstacleMode,
    clearance: f32,
) -> Vec3 {
    if parts.is_empty() {
        return p;
    }
    let clear = clearance.max(0.0);
    let clear_sq = clear * clear;

    match mode {
        ObstacleMode::Avoid => {
            for part in parts {
                if point_aabb_dist_sq_vec(p, part.aabb_min, part.aabb_max) > clear_sq + 1e-7 {
                    continue;
                }
                let solid =
                    part.is_closed && point_inside_aabb_vec(p, part.aabb_min, part.aabb_max);
                let proj = part
                    .trimesh
                    .project_local_point(PVec::new(p.x, p.y, p.z), solid);
                let q = Vec3::new(proj.point.x, proj.point.y, proj.point.z);
                let delta = p - q;
                let dist = delta.length();
                if solid && proj.is_inside {
                    // Point penetrated inside closed obstacle -> push outside surface by `clear`!
                    let out_n = if dist > 1e-6 {
                        -delta / dist
                    } else {
                        (prev_p - q).normalize_or(Vec3::Y)
                    };
                    p = q + out_n * clear;
                } else if dist < clear {
                    let out_n = if dist > 1e-6 {
                        delta / dist
                    } else {
                        (prev_p - q).normalize_or(Vec3::Y)
                    };
                    p = q + out_n * clear;
                }
            }
            p
        }
        ObstacleMode::Cling => {
            let mut best_q = p;
            let mut best_n = Vec3::Y;
            let mut best_d = f32::INFINITY;
            let mut best_d_sq = f32::INFINITY;

            // Two-pass exact AABB branch-and-bound: probe parts whose AABB is within 12 cm of `p`
            // first so `best_d_sq` shrinks immediately, pruning ~97% of distant obstacle parts!
            const NEAR_AABB_SQ: f32 = 0.12 * 0.12;
            for pass in 0..2 {
                for part in parts {
                    let lb_sq = point_aabb_dist_sq_vec(p, part.aabb_min, part.aabb_max);
                    if pass == 0 {
                        if lb_sq > NEAR_AABB_SQ {
                            continue;
                        }
                    } else if lb_sq <= NEAR_AABB_SQ || lb_sq >= best_d_sq {
                        continue;
                    }
                    if lb_sq >= best_d_sq {
                        continue;
                    }
                    let solid =
                        part.is_closed && point_inside_aabb_vec(p, part.aabb_min, part.aabb_max);
                    let proj = part
                        .trimesh
                        .project_local_point(PVec::new(p.x, p.y, p.z), solid);
                    let q = Vec3::new(proj.point.x, proj.point.y, proj.point.z);
                    let delta = p - q;
                    let dist_sq = delta.length_squared();
                    if dist_sq < best_d_sq {
                        let dist = dist_sq.sqrt();
                        best_d_sq = dist_sq;
                        best_d = dist;
                        best_q = q;
                        best_n = if solid && proj.is_inside {
                            (-delta).normalize_or(Vec3::Y)
                        } else if dist > 1e-6 {
                            delta / dist
                        } else {
                            (prev_p - q).normalize_or(Vec3::Y)
                        };
                    }
                }
            }
            let _ = best_d;
            best_q + best_n * clear
        }
    }
}

struct ScNode {
    pos: Vec3,
    dir: Vec3,
    children: Vec<usize>,
    depth: i32,
}

pub fn eval_space_colonization(
    inputs: &[&Geometry],
    params: &SpaceColonizationParams,
) -> Result<Geometry, OpError> {
    if inputs.len() < 2 || inputs.len() > 3 {
        return Err(OpError::InputCountMismatch {
            op: "space_colonization",
            expected: "2 or 3 (seeds, attractors[, obstacles])",
            actual: inputs.len(),
        });
    }
    if !params.step_size.is_finite() || params.step_size <= 1e-4 {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "step_size",
            reason: "step_size must be > 0.0001".to_string(),
        });
    }
    if !params.kill_distance.is_finite() || params.kill_distance < 0.0 {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "kill_distance",
            reason: format!(
                "kill_distance must be finite and >= 0, got {}",
                params.kill_distance
            ),
        });
    }
    if !params.influence_radius.is_finite() || params.influence_radius <= params.kill_distance {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "influence_radius",
            reason: "influence_radius must be finite and greater than kill_distance".to_string(),
        });
    }
    let inertia = crate::limits::EvalLimits::require_range_f32(
        "space_colonization",
        "inertia",
        params.inertia,
        0.0,
        0.95,
    )?;
    if !params.obstacle_clearance.is_finite() || params.obstacle_clearance < 0.0 {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "obstacle_clearance",
            reason: format!(
                "obstacle_clearance must be finite and >= 0, got {}",
                params.obstacle_clearance
            ),
        });
    }
    let tropism = crate::limits::EvalLimits::require_finite_vec3(
        "space_colonization",
        "tropism",
        params.tropism,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "space_colonization",
        "gnarl_amplitude",
        params.gnarl_amplitude,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "space_colonization",
        "gnarl_frequency",
        params.gnarl_frequency,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "space_colonization",
        "curl_amplitude",
        params.curl_amplitude,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "space_colonization",
        "curl_frequency",
        params.curl_frequency,
    )?;
    crate::limits::EvalLimits::require_finite_f32(
        "space_colonization",
        "trunk_height",
        params.trunk_height,
    )?;
    if params.trunk_height < 0.0 {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "trunk_height",
            reason: format!("trunk_height must be >= 0, got {}", params.trunk_height),
        });
    }
    if !params.tip_radius.is_finite()
        || !params.murray_exponent.is_finite()
        || !params.max_radius.is_finite()
        || !params.basal_flare.is_finite()
    {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "params",
            reason: "numeric parameters must be finite".to_string(),
        });
    }
    if params.tip_radius <= 0.0 || params.murray_exponent <= 0.5 {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "tip_radius",
            reason: "tip_radius must be > 0 and murray_exponent must be > 0.5".to_string(),
        });
    }
    if params.max_radius < params.tip_radius {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "max_radius",
            reason: format!(
                "max_radius ({}) must be >= tip_radius ({})",
                params.max_radius, params.tip_radius
            ),
        });
    }
    if params.basal_flare < 0.0 {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "basal_flare",
            reason: format!("basal_flare must be >= 0, got {}", params.basal_flare),
        });
    }
    crate::limits::EvalLimits::require_range_u32(
        "space_colonization",
        "smooth_iterations",
        params.smooth_iterations,
        0,
        64,
    )?;
    if params.iterations > crate::limits::EvalLimits::MAX_COLONIZE_ITERATIONS {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "iterations",
            reason: format!(
                "iterations ({}) exceeds safety limit ({})",
                params.iterations,
                crate::limits::EvalLimits::MAX_COLONIZE_ITERATIONS
            ),
        });
    }
    if params.max_nodes == 0 || params.max_nodes > crate::limits::EvalLimits::MAX_COLONIZE_NODES {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "max_nodes",
            reason: format!(
                "max_nodes ({}) must be in 1..={}",
                params.max_nodes,
                crate::limits::EvalLimits::MAX_COLONIZE_NODES
            ),
        });
    }

    let seed_geo = inputs[0];
    let attr_geo = inputs[1];
    let obstacle_parts = if let Some(&obs) = inputs.get(2) {
        build_obstacle_parts(obs)?
    } else {
        Vec::new()
    };

    let seed_mask = match &params.seed_group {
        Some(g) => Some(
            seed_geo
                .resolve_point_mask(g)
                .ok_or_else(|| OpError::group_not_found(seed_geo, g))?,
        ),
        None => None,
    };
    let attr_mask = match &params.attractor_group {
        Some(g) => Some(
            attr_geo
                .resolve_point_mask(g)
                .ok_or_else(|| OpError::group_not_found(attr_geo, g))?,
        ),
        None => None,
    };

    let seed_pos = seed_geo.positions();
    let seed_normals = seed_geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let default_init_dir = if tropism.length_squared() > 1e-8 {
        tropism.normalize()
    } else {
        Vec3::Y
    };

    let mut nodes: Vec<ScNode> = Vec::new();
    let mut root_indices: Vec<usize> = Vec::new();
    for (i, &p) in seed_pos.iter().enumerate() {
        if seed_mask.as_ref().is_some_and(|m| !m[i]) || !p.is_finite() {
            continue;
        }
        let init_dir = seed_normals
            .and_then(|ns| {
                let d = ns[i].normalize_or_zero();
                (d != Vec3::ZERO).then_some(d)
            })
            .unwrap_or(default_init_dir);
        let idx = nodes.len();
        root_indices.push(idx);
        nodes.push(ScNode {
            pos: p,
            dir: init_dir,
            children: Vec::new(),
            depth: 0,
        });
    }

    if nodes.is_empty() {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "inputs[0]",
            reason: "seed input contains no selected seed points".to_string(),
        });
    }

    if nodes.len() >= params.max_nodes {
        return Err(OpError::InvalidParam {
            op: "space_colonization",
            param: "max_nodes",
            reason: format!(
                "max_nodes ({}) must exceed initial selected seed count ({})",
                params.max_nodes,
                nodes.len()
            ),
        });
    }

    let attr_weight_col = match &params.attractor_weight_attrib {
        Some(name) => Some(
            attr_geo
                .get_attrib(AttributeDomain::Point, name)
                .and_then(AttributeColumn::as_f32)
                .ok_or_else(|| {
                    OpError::attrib_not_found(
                        attr_geo,
                        "space_colonization",
                        "attractor_weight_attrib",
                        Some(AttributeDomain::Point),
                        name,
                    )
                })?,
        ),
        None => attr_geo
            .get_attrib(AttributeDomain::Point, "weight")
            .and_then(AttributeColumn::as_f32),
    };

    let mut attractors: Vec<(Vec3, f32)> = attr_geo
        .positions()
        .iter()
        .enumerate()
        .filter(|&(i, &p)| attr_mask.as_ref().is_none_or(|m| m[i]) && p.is_finite())
        .filter_map(|(i, &p)| {
            let w = attr_weight_col.map_or(1.0, |col| {
                let raw = col[i];
                if raw.is_finite() { raw.max(0.0) } else { 0.0 }
            });
            (w > 1e-6).then_some((p, w))
        })
        .collect();

    let noise_cfg = AttribNoiseParams {
        noise_type: NoiseType::Fbm,
        seed: params.seed,
        frequency: FloatOrVec3::Scalar(params.gnarl_frequency),
        octaves: 3,
        amplitude: params.gnarl_amplitude,
        ..Default::default()
    };
    let use_gnarl = params.gnarl_amplitude.abs() > 1e-6;
    let use_curl = params.curl_amplitude.abs() > 1e-6;
    let curl_seed = params.seed.wrapping_add(4099);
    let kill_sq = params.kill_distance * params.kill_distance;
    let infl_sq = params.influence_radius * params.influence_radius;
    let max_nodes = params.max_nodes;
    let inv_infl = 1.0 / (params.influence_radius as f64);
    let cell_of = |p: Vec3| -> Option<(i64, i64, i64)> {
        const LO: f64 = (i64::MIN + 2) as f64;
        const HI: f64 = (i64::MAX - 2) as f64;
        let fx = (p.x as f64 * inv_infl).floor();
        let fy = (p.y as f64 * inv_infl).floor();
        let fz = (p.z as f64 * inv_infl).floor();
        if fx.is_finite()
            && fy.is_finite()
            && fz.is_finite()
            && (LO..=HI).contains(&fx)
            && (LO..=HI).contains(&fy)
            && (LO..=HI).contains(&fz)
        {
            Some((fx as i64, fy as i64, fz as i64))
        } else {
            None
        }
    };

    // Optional guided trunk pre-growth steered smoothly by lateral curl flow + tropism + gnarl
    // before canopy forking. Only the crown-base tip(s) enter `node_grid`, preventing canopy
    // attractors from sprouting premature stray twigs near the ground collar.
    let mut seed_grid_nodes: Vec<usize> = root_indices.clone();
    if params.trunk_height > 1e-5 {
        let trunk_steps = (params.trunk_height / params.step_size).round().max(1.0) as usize;
        let mut active_tips: Vec<(usize, Vec3)> = root_indices
            .iter()
            .map(|&ri| (ri, nodes[ri].dir.normalize_or_zero()))
            .collect();
        let mut crown_anchors: Vec<usize> = Vec::new();
        for step in 0..trunk_steps {
            if nodes.len() >= max_nodes {
                break;
            }
            let mut next_tips = Vec::with_capacity(active_tips.len());
            for &(ni, trunk_up) in &active_tips {
                if nodes.len() >= max_nodes {
                    break;
                }
                let p_n = nodes[ni].pos;
                let mut dir = nodes[ni].dir * (0.45 + 0.35 * inertia) + trunk_up * 0.45 + tropism;
                if use_curl {
                    let c_raw = sample_curl_3d(p_n * params.curl_frequency, curl_seed);
                    // Keep curl steering primarily lateral so high curl_amplitude sweeps the trunk
                    // gracefully without ever curling it downward into the ground.
                    let c_lat = c_raw - trunk_up * (c_raw.dot(trunk_up) * 0.85);
                    dir += c_lat * params.curl_amplitude;
                }
                if use_gnarl {
                    let g_raw = Vec3::new(
                        sample_noise_scalar(p_n, &noise_cfg, params.seed),
                        sample_noise_scalar(p_n, &noise_cfg, params.seed.wrapping_add(1013)),
                        sample_noise_scalar(p_n, &noise_cfg, params.seed.wrapping_add(2027)),
                    );
                    let g_lat = g_raw - trunk_up * (g_raw.dot(trunk_up) * 0.85);
                    dir += g_lat * 0.5;
                }
                let mut dir_norm = dir.normalize_or_zero();
                if dir_norm == Vec3::ZERO {
                    continue;
                }
                let up_dot = dir_norm.dot(trunk_up);
                if up_dot < 0.52 {
                    dir_norm = (dir_norm + trunk_up * (0.52 - up_dot)).normalize_or_zero();
                }
                let raw_cand = p_n + dir_norm * params.step_size;
                let final_pos = constrain_point_with_obstacles(
                    raw_cand,
                    p_n,
                    &obstacle_parts,
                    params.obstacle_mode,
                    params.obstacle_clearance,
                );
                let final_dir = (final_pos - p_n).normalize_or_zero();
                if final_dir == Vec3::ZERO {
                    continue;
                }
                let new_idx = nodes.len();
                let next_depth = nodes[ni].depth + 1;
                nodes[ni].children.push(new_idx);
                nodes.push(ScNode {
                    pos: final_pos,
                    dir: final_dir,
                    children: Vec::new(),
                    depth: next_depth,
                });
                if step + 2 >= trunk_steps {
                    crown_anchors.push(new_idx);
                }
                next_tips.push((new_idx, trunk_up));
            }
            if next_tips.is_empty() {
                break;
            }
            active_tips = next_tips;
        }
        if !crown_anchors.is_empty() {
            seed_grid_nodes = crown_anchors;
        } else {
            seed_grid_nodes = active_tips.into_iter().map(|(idx, _)| idx).collect();
        }
    }

    let mut node_grid: std::collections::HashMap<(i64, i64, i64), Vec<usize>> =
        std::collections::HashMap::new();
    for ni in seed_grid_nodes {
        if let Some(c) = cell_of(nodes[ni].pos) {
            node_grid.entry(c).or_default().push(ni);
        }
    }

    let has_custom_weights = attr_weight_col.is_some();
    let max_attr_weight = if has_custom_weights {
        attractors
            .iter()
            .map(|a| a.1)
            .fold(0.0f32, f32::max)
            .max(1e-6)
    } else {
        1.0
    };

    for _iter in 0..params.iterations {
        if attractors.is_empty() || nodes.len() >= max_nodes {
            break;
        }

        // 1. Prune consumed attractors within kill_distance & associate survivors in 3x3x3 spatial cells (`O(N)`)
        let mut pull_sums = vec![Vec3::ZERO; nodes.len()];
        let mut pull_weights = vec![0.0f32; nodes.len()];
        let mut pull_counts = vec![0u32; nodes.len()];
        let mut next_attractors = Vec::with_capacity(attractors.len());

        for &(ap, aw) in &attractors {
            let Some((cx, cy, cz)) = cell_of(ap) else {
                continue;
            };
            let rel_w = if has_custom_weights {
                (aw / max_attr_weight).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let eff_infl_sq = infl_sq * rel_w;
            let mut killed = false;
            let mut best_idx: Option<usize> = None;
            let mut best_d2 = eff_infl_sq;
            'cells: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let (Some(nx), Some(ny), Some(nz)) =
                            (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                            && let Some(bucket) = node_grid.get(&(nx, ny, nz))
                        {
                            for &ni in bucket {
                                let d2 = nodes[ni].pos.distance_squared(ap);
                                if d2 <= kill_sq {
                                    killed = true;
                                    break 'cells;
                                }
                                if d2 < best_d2
                                    || (d2 <= best_d2 && best_idx.is_none_or(|prev| ni < prev))
                                {
                                    best_d2 = d2;
                                    best_idx = Some(ni);
                                }
                            }
                        }
                    }
                }
            }
            if killed {
                continue;
            }
            next_attractors.push((ap, aw));
            if let Some(ni) = best_idx {
                let dir = (ap - nodes[ni].pos).normalize_or_zero();
                if dir != Vec3::ZERO {
                    pull_sums[ni] += dir * aw;
                    pull_weights[ni] += aw;
                    pull_counts[ni] += 1;
                }
            }
        }
        attractors = next_attractors;
        if attractors.is_empty() {
            break;
        }

        // 3. Grow new child segments from pulled nodes
        let current_len = nodes.len();
        let mut grew_any = false;

        for ni in 0..current_len {
            if pull_counts[ni] == 0 || pull_weights[ni] <= 1e-6 || nodes.len() >= max_nodes {
                continue;
            }
            let avg_pull = (pull_sums[ni] / pull_weights[ni]).normalize_or_zero();
            if avg_pull == Vec3::ZERO {
                continue;
            }
            let local_step = if has_custom_weights {
                let mean_w = pull_weights[ni] / (pull_counts[ni] as f32);
                let vigor = (mean_w / max_attr_weight).clamp(0.0, 1.0).sqrt();
                if vigor < 0.22 {
                    continue;
                }
                params.step_size * (0.45 + 0.55 * vigor)
            } else {
                params.step_size
            };

            let p_n = nodes[ni].pos;
            let mut dir = avg_pull * (1.0 - inertia) + nodes[ni].dir * inertia + tropism;
            if use_curl {
                dir +=
                    sample_curl_3d(p_n * params.curl_frequency, curl_seed) * params.curl_amplitude;
            }
            if use_gnarl {
                dir += Vec3::new(
                    sample_noise_scalar(p_n, &noise_cfg, params.seed),
                    sample_noise_scalar(p_n, &noise_cfg, params.seed.wrapping_add(1013)),
                    sample_noise_scalar(p_n, &noise_cfg, params.seed.wrapping_add(2027)),
                );
            }
            let dir_norm = dir.normalize_or_zero();
            if dir_norm == Vec3::ZERO {
                continue;
            }

            let raw_cand = nodes[ni].pos + dir_norm * local_step;
            let cand = constrain_point_with_obstacles(
                raw_cand,
                nodes[ni].pos,
                &obstacle_parts,
                params.obstacle_mode,
                params.obstacle_clearance,
            );
            let step_vec = cand - nodes[ni].pos;
            let step_len = step_vec.length();
            if step_len <= local_step * 0.15 {
                continue;
            }
            let actual_dir = step_vec / step_len;

            // Ensure consistent spacing along local_step even after obstacle projection
            let final_pos = constrain_point_with_obstacles(
                nodes[ni].pos + actual_dir * local_step,
                nodes[ni].pos,
                &obstacle_parts,
                params.obstacle_mode,
                params.obstacle_clearance,
            );
            let final_dir = (final_pos - nodes[ni].pos).normalize_or_zero();
            if final_dir == Vec3::ZERO {
                continue;
            }

            // Skip if an existing child already branches in almost the exact same direction
            let duplicate_twig = nodes[ni].children.iter().any(|&ci| {
                let cd = (nodes[ci].pos - nodes[ni].pos).normalize_or_zero();
                cd.dot(final_dir) > 0.94
            });
            if duplicate_twig {
                continue;
            }

            let new_idx = nodes.len();
            let next_depth = nodes[ni].depth + 1;
            nodes[ni].children.push(new_idx);
            nodes.push(ScNode {
                pos: final_pos,
                dir: final_dir,
                children: Vec::new(),
                depth: next_depth,
            });
            if let Some(c) = cell_of(final_pos) {
                node_grid.entry(c).or_default().push(new_idx);
            }
            grew_any = true;
        }

        if !grew_any {
            break;
        }
    }

    // 4. Bottom-up Murray's Law pipe-model radius calculation (`r_parent^p = sum(r_child^p)`)
    let p_exp = params.murray_exponent;
    let inv_p = 1.0 / p_exp;
    let tip_pow = libm::powf(params.tip_radius, p_exp);
    let mut r_pow = vec![0.0f32; nodes.len()];
    let mut radii = vec![params.tip_radius; nodes.len()];

    for i in (0..nodes.len()).rev() {
        if nodes[i].children.is_empty() {
            r_pow[i] = tip_pow;
        } else {
            r_pow[i] = nodes[i].children.iter().map(|&c| r_pow[c]).sum();
        }
        let mut r = libm::powf(r_pow[i], inv_p).min(params.max_radius);
        if params.basal_flare > 0.0 && nodes[i].depth < 12 {
            let d = nodes[i].depth as f32;
            let fade = 1.0 - (d / 12.0);
            let flare = 1.0 + params.basal_flare * libm::expf(-0.52 * d) * fade * fade;
            r *= flare;
        }
        radii[i] = r;
    }

    // 4b. Compute normalized along-root path distance @root_dist (0.0 at root -> 1.0 at furthest tip per tree root)
    let mut node_root = vec![0usize; nodes.len()];
    let mut raw_root_dist = vec![0.0f32; nodes.len()];
    for &r in &root_indices {
        node_root[r] = r;
    }
    let mut root_max_dist: HashMap<usize, f32> = HashMap::new();
    for i in 0..nodes.len() {
        let r = node_root[i];
        let d0 = raw_root_dist[i];
        let cur_max = root_max_dist.entry(r).or_insert(0.0);
        if d0 > *cur_max {
            *cur_max = d0;
        }
        for &c in &nodes[i].children {
            node_root[c] = r;
            raw_root_dist[c] = d0 + nodes[c].pos.distance(nodes[i].pos);
        }
    }
    let root_dists: Vec<f32> = (0..nodes.len())
        .map(|i| {
            let max_d = root_max_dist.get(&node_root[i]).copied().unwrap_or(0.0);
            if max_d > 1e-6 {
                (raw_root_dist[i] / max_d).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let is_twig_node: Vec<bool> = (0..nodes.len())
        .map(|i| {
            let is_root = root_indices.contains(&i);
            let is_leaf = nodes[i].children.is_empty();
            let rd = root_dists[i];
            !is_root
                && (is_leaf || ((radii[i] <= params.tip_radius * 2.4 || rd >= 0.60) && rd >= 0.12))
        })
        .collect();

    // 5. Heavy-path decomposition into continuous polyline chains for watertight `sweep`!
    // Emitted in pre-order (parent chain before child chains) with exact `(parent_chain, station_idx)`
    // anchors so post-smoothing child branch roots stay 100% locked onto their smoothed parent's axis!
    #[derive(Clone, Copy)]
    struct ScChainPt {
        pos: Vec3,
        pscale: f32,
        depth: i32,
        root_dist: f32,
        is_root: bool,
        is_tip: bool,
        is_twig: bool,
    }

    let mut raw_chains: Vec<Vec<ScChainPt>> = Vec::new();
    let mut raw_anchors: Vec<Option<(usize, usize)>> = Vec::new();

    #[derive(Clone, Copy)]
    struct ChainWalkData<'a> {
        nodes: &'a [ScNode],
        radii: &'a [f32],
        root_dists: &'a [f32],
        is_twig_node: &'a [bool],
    }

    fn walk_heavy_chains(
        start_node: usize,
        parent_fork: Option<(usize, usize, usize)>, // (fork_node_idx, parent_chain_idx, parent_station_idx)
        data: ChainWalkData<'_>,
        out_chains: &mut Vec<Vec<ScChainPt>>,
        out_anchors: &mut Vec<Option<(usize, usize)>>,
    ) {
        let ChainWalkData {
            nodes,
            radii,
            root_dists,
            is_twig_node,
        } = data;
        let mut subtree_sizes = vec![1usize; nodes.len()];
        for i in (0..nodes.len()).rev() {
            for &c in &nodes[i].children {
                subtree_sizes[i] = subtree_sizes[i].saturating_add(subtree_sizes[c]);
            }
        }

        // Iterative explicit-stack pre-order chain decomposition (zero call-stack recursion overflow!)
        type ForkAnchor = (usize, usize, usize);
        let mut work_stack: Vec<(usize, Option<ForkAnchor>)> = vec![(start_node, parent_fork)];
        while let Some((cur_start, cur_fork)) = work_stack.pop() {
            let mut chain: Vec<ScChainPt> = Vec::new();
            let anchor_ref = if let Some((pf, p_ci, p_si)) = cur_fork {
                let anchored_r = (radii[cur_start] * 1.05).min(radii[pf] * 0.90);
                chain.push(ScChainPt {
                    pos: nodes[pf].pos,
                    pscale: anchored_r,
                    depth: nodes[pf].depth,
                    root_dist: root_dists[pf],
                    is_root: false,
                    is_tip: false,
                    is_twig: is_twig_node[pf],
                });
                Some((p_ci, p_si))
            } else {
                None
            };

            let mut pending_children: Vec<(usize, usize, usize)> = Vec::new();
            let mut curr = cur_start;
            loop {
                let is_root = cur_fork.is_none() && curr == cur_start;
                let is_leaf = nodes[curr].children.is_empty();
                let station_idx = chain.len();
                chain.push(ScChainPt {
                    pos: nodes[curr].pos,
                    pscale: radii[curr],
                    depth: nodes[curr].depth,
                    root_dist: root_dists[curr],
                    is_root,
                    is_tip: is_leaf,
                    is_twig: is_twig_node[curr],
                });

                if is_leaf {
                    break;
                }

                // Pick heaviest child (breaking radius ties by subtree descendant count)
                let mut heavy_child = nodes[curr].children[0];
                for &c in &nodes[curr].children[1..] {
                    if radii[c] > radii[heavy_child]
                        || (radii[c] == radii[heavy_child]
                            && subtree_sizes[c] > subtree_sizes[heavy_child])
                    {
                        heavy_child = c;
                    }
                }
                for &c in &nodes[curr].children {
                    if c != heavy_child {
                        pending_children.push((c, curr, station_idx));
                    }
                }
                curr = heavy_child;
            }

            if chain.len() >= 2 {
                let my_chain_idx = out_chains.len();
                out_chains.push(chain);
                out_anchors.push(anchor_ref);
                for (child_node, fork_node, station_idx) in pending_children.into_iter().rev() {
                    work_stack.push((child_node, Some((fork_node, my_chain_idx, station_idx))));
                }
            }
        }
    }

    let walk_data = ChainWalkData {
        nodes: &nodes,
        radii: &radii,
        root_dists: &root_dists,
        is_twig_node: &is_twig_node,
    };
    for &root_idx in &root_indices {
        walk_heavy_chains(root_idx, None, walk_data, &mut raw_chains, &mut raw_anchors);
    }

    if raw_chains.is_empty() {
        // Seeds did not grow any segments -> output seed points with tip_radius
        let pts: Vec<Vec3> = root_indices.iter().map(|&i| nodes[i].pos).collect();
        let n = pts.len();
        let mut out = Geometry::with_points(pts);
        out.insert_attrib(
            AttributeDomain::Point,
            "pscale",
            AttributeColumn::from_f32(vec![params.tip_radius; n]),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "branch_depth",
            AttributeColumn::from_i32(vec![0; n]),
        )?;
        out.insert_attrib(
            AttributeDomain::Point,
            "root_dist",
            AttributeColumn::from_f32(vec![0.0; n]),
        )?;
        let init_tangents: Vec<Vec3> = root_indices
            .iter()
            .map(|&i| nodes[i].dir.normalize_or(Vec3::Y))
            .collect();
        out.insert_attrib(
            AttributeDomain::Point,
            "branch_tangent",
            AttributeColumn::from_vec3(init_tangents),
        )?;
        out.insert_group("branch_roots", AttributeDomain::Point, vec![true; n])?;
        out.insert_group("branch_tips", AttributeDomain::Point, vec![true; n])?;
        out.insert_group("branch_twigs", AttributeDomain::Point, vec![false; n])?;
        return Ok(out);
    }

    // Smooth interior chain positions in pre-order (locking each child root onto its smoothed parent fork!)
    for ci in 0..raw_chains.len() {
        if let Some((p_ci, p_si)) = raw_anchors[ci] {
            raw_chains[ci][0].pos = raw_chains[p_ci][p_si].pos;
        }
        let chain = &mut raw_chains[ci];
        let len = chain.len();
        if len >= 3 && params.smooth_iterations > 0 {
            for _ in 0..params.smooth_iterations {
                let prev_pts: Vec<Vec3> = chain.iter().map(|c| c.pos).collect();
                for i in 1..(len - 1) {
                    let smoothed =
                        prev_pts[i - 1] * 0.22 + prev_pts[i] * 0.56 + prev_pts[i + 1] * 0.22;
                    chain[i].pos = constrain_point_with_obstacles(
                        smoothed,
                        prev_pts[i],
                        &obstacle_parts,
                        params.obstacle_mode,
                        params.obstacle_clearance,
                    );
                }
            }
        }

        if params.taper_tips && chain.len() >= 2 {
            let last = chain[chain.len() - 1];
            let prev = chain[chain.len() - 2];
            let tip_dir = (last.pos - prev.pos).normalize_or(Vec3::Y);
            // Move the branch_tip tag onto the tapered apex point
            if let Some(last_mut) = chain.last_mut() {
                last_mut.is_tip = false;
            }
            let apex_pos = constrain_point_with_obstacles(
                last.pos + tip_dir * (params.tip_radius * 1.6),
                last.pos,
                &obstacle_parts,
                params.obstacle_mode,
                params.obstacle_clearance,
            );
            chain.push(ScChainPt {
                pos: apex_pos,
                pscale: 0.0,
                depth: last.depth + 1,
                root_dist: 1.0_f32.min((last.root_dist + 0.02).max(last.root_dist)),
                is_root: false,
                is_tip: true,
                is_twig: true,
            });
        }
    }

    let mut out_positions = Vec::new();
    let mut out_pscale = Vec::new();
    let mut out_depth = Vec::new();
    let mut out_root_dist = Vec::new();
    let mut out_normals = Vec::new();
    let mut out_curveu = Vec::new();
    let mut is_root_mask = Vec::new();
    let mut is_tip_mask = Vec::new();
    let mut is_twig_mask = Vec::new();
    let mut v2p: Vec<u32> = Vec::new();
    let mut offsets: Vec<u32> = vec![0];
    let mut kinds: Vec<PrimKind> = Vec::new();

    let predicted_pts: usize = raw_chains.iter().map(Vec::len).sum();
    crate::limits::EvalLimits::check_output_budget(
        "space_colonization",
        "max_nodes",
        predicted_pts,
        raw_chains.len(),
    )?;

    for chain in raw_chains {
        let m = chain.len();
        let base_pt = out_positions.len() as u32;
        let mut cum = vec![0.0f32; m];
        for i in 1..m {
            cum[i] = cum[i - 1] + chain[i].pos.distance(chain[i - 1].pos);
        }
        let total = cum[m - 1].max(1e-6);

        for i in 0..m {
            let pt = chain[i];
            let tang = if i == 0 {
                (chain[1].pos - chain[0].pos).normalize_or(Vec3::Y)
            } else if i + 1 == m {
                (chain[m - 1].pos - chain[m - 2].pos).normalize_or(Vec3::Y)
            } else {
                (chain[i + 1].pos - chain[i - 1].pos).normalize_or(Vec3::Y)
            };
            out_positions.push(pt.pos);
            out_pscale.push(pt.pscale);
            out_depth.push(pt.depth);
            out_root_dist.push(pt.root_dist);
            out_normals.push(tang);
            out_curveu.push((cum[i] / total).clamp(0.0, 1.0));
            is_root_mask.push(pt.is_root);
            is_tip_mask.push(pt.is_tip);
            is_twig_mask.push(pt.is_twig);
            v2p.push(base_pt + i as u32);
        }
        offsets.push(v2p.len() as u32);
        kinds.push(PrimKind::Polyline { closed: false });
    }

    let topo = Topology::from_raw(v2p, offsets, kinds)?;
    let mut out = Geometry::from_raw(out_positions, topo)?;
    out.insert_attrib(
        AttributeDomain::Point,
        "pscale",
        AttributeColumn::from_f32(out_pscale),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "N",
        AttributeColumn::from_vec3(out_normals.clone()),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "branch_tangent",
        AttributeColumn::from_vec3(out_normals),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "branch_depth",
        AttributeColumn::from_i32(out_depth),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "root_dist",
        AttributeColumn::from_f32(out_root_dist),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "curveu",
        AttributeColumn::from_f32(out_curveu),
    )?;
    out.insert_group("branch_roots", AttributeDomain::Point, is_root_mask)?;
    out.insert_group("branch_tips", AttributeDomain::Point, is_tip_mask)?;
    out.insert_group("branch_twigs", AttributeDomain::Point, is_twig_mask)?;
    out.validate()?;
    Ok(out)
}

// ============================================================================
// 2. POINTS_TO_MARKERS (Gameplay Empty Node Anchors for glTF & OpenUSD)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MarkerOrientMode {
    /// Upright world orientation (`Quat::IDENTITY`, or preserves input `@orient` if present).
    #[default]
    Upright,
    /// Aligns local `+Y` to `@N` so local `-Y` points inward into host walls (e.g. vine/anchor seeds).
    AlignNormal,
    /// Rotates horizontally around `+Y` to face the XZ projection of `@N` while staying upright.
    HorizontalYaw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointsToMarkersParams {
    /// Marker base name or prefix (e.g. `"vine_root"`, `"tree_canopy"`, `"rope_anchor_a"`, `"beacon_01"`).
    pub prefix: String,
    /// When `true` (default), appends `_{start_index + i}` (`vine_root_0`, `vine_root_1`, ...).
    /// When `false` and 1 point is emitted, writes exact `prefix` (`tree_canopy`, `spawn_player`).
    #[serde(default = "default_true")]
    pub numbered: bool,
    #[serde(default)]
    pub start_index: u32,
    #[serde(default)]
    pub group: Option<String>,
    /// Optional cap on emitted markers (useful after sorting or filtering).
    #[serde(default)]
    pub max_points: Option<usize>,
    /// Sort candidate points from highest `+Y` to lowest before applying `max_points` (ideal for crown apexes!).
    #[serde(default)]
    pub pick_highest_y: bool,
    #[serde(default)]
    pub orient_mode: MarkerOrientMode,
    /// Displaces each marker along `@N` in meters (e.g. `0.05` so an anchor sits 5 cm outside a wall face).
    #[serde(default)]
    pub normal_offset: f32,
    /// Optional explicit `[sx, sy, sz]` scale override (otherwise uses input `@scale * @pscale` or `[1, 1, 1]`).
    #[serde(default)]
    pub scale: Option<[f32; 3]>,
    /// Optional JSON object string written to the exported empty node's `extras`.
    #[serde(default)]
    pub extras_json: Option<String>,
}

pub fn eval_points_to_markers(
    input: &Geometry,
    params: &PointsToMarkersParams,
) -> Result<Geometry, OpError> {
    crate::limits::EvalLimits::require_finite_f32(
        "points_to_markers",
        "normal_offset",
        params.normal_offset,
    )?;
    if let Some(sc) = params.scale {
        crate::limits::EvalLimits::require_finite_vec3("points_to_markers", "scale", sc)?;
    }
    let prefix = params.prefix.trim();
    if prefix.is_empty() {
        return Err(OpError::InvalidParam {
            op: "points_to_markers",
            param: "prefix",
            reason: "marker prefix must not be empty".to_string(),
        });
    }
    if let Some(ext) = &params.extras_json
        && !ext.trim().is_empty()
    {
        let parsed: serde_json::Value =
            serde_json::from_str(ext).map_err(|e| OpError::InvalidParam {
                op: "points_to_markers",
                param: "extras_json",
                reason: format!("extras_json must be valid JSON object: {e}"),
            })?;
        if !parsed.is_object() {
            return Err(OpError::InvalidParam {
                op: "points_to_markers",
                param: "extras_json",
                reason: "extras_json must be a JSON object '{...}'".to_string(),
            });
        }
    }

    let mask = match &params.group {
        Some(g) => Some(
            input
                .resolve_point_mask(g)
                .ok_or_else(|| OpError::group_not_found(input, g))?,
        ),
        None => None,
    };

    let src_pos = input.positions();
    let src_n = input
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let src_up = input
        .get_attrib(AttributeDomain::Point, "up")
        .and_then(AttributeColumn::as_vec3);
    let src_orient = input
        .get_attrib(AttributeDomain::Point, "orient")
        .and_then(AttributeColumn::as_quat);
    let src_scale = input
        .get_attrib(AttributeDomain::Point, "scale")
        .and_then(AttributeColumn::as_vec3);
    let src_pscale = input
        .get_attrib(AttributeDomain::Point, "pscale")
        .and_then(AttributeColumn::as_f32);

    let mut indices: Vec<usize> = (0..input.point_count())
        .filter(|&i| mask.as_ref().is_none_or(|m| m[i]))
        .collect();

    if params.pick_highest_y {
        indices.sort_by(|&a, &b| {
            src_pos[b]
                .y
                .total_cmp(&src_pos[a].y)
                .then_with(|| a.cmp(&b))
        });
    }
    if let Some(limit) = params.max_points {
        indices.truncate(limit);
    }

    let count = indices.len();
    let mut out_pos = Vec::with_capacity(count);
    let mut out_names = Vec::with_capacity(count);
    let mut out_orient = Vec::with_capacity(count);
    let mut out_scale = Vec::with_capacity(count);

    for (out_i, &pt_idx) in indices.iter().enumerate() {
        let n = src_n
            .map(|ns| ns[pt_idx].normalize_or_zero())
            .unwrap_or(Vec3::ZERO);
        let p = src_pos[pt_idx] + n * params.normal_offset;
        out_pos.push(p);

        let name = if !params.numbered && count == 1 {
            prefix.to_string()
        } else {
            format!("{prefix}_{}", (params.start_index as u64) + (out_i as u64))
        };
        out_names.push(name);

        let q = match params.orient_mode {
            MarkerOrientMode::Upright => src_orient
                .map(|qs| polyinvoker_geo::normalize_quat_safe(qs[pt_idx]))
                .unwrap_or(Quat::IDENTITY),
            MarkerOrientMode::AlignNormal => {
                if n != Vec3::ZERO {
                    let up = src_up.map_or(Vec3::Y, |u| u[pt_idx]);
                    orient_from_normal_and_up(n, up)
                } else {
                    Quat::IDENTITY
                }
            }
            MarkerOrientMode::HorizontalYaw => {
                let horiz = Vec3::new(n.x, 0.0, n.z).normalize_or_zero();
                if horiz != Vec3::ZERO {
                    let yaw = libm::atan2f(horiz.x, horiz.z);
                    Quat::from_rotation_y(yaw)
                } else {
                    Quat::IDENTITY
                }
            }
        };
        out_orient.push(q);

        let sc = if let Some(explicit) = params.scale {
            Vec3::from_array(explicit)
        } else {
            let s3 = src_scale.map_or(Vec3::ONE, |s| s[pt_idx]);
            // Note: do not inherit @pscale = 0.0 from tapered branch apex tips unless explicit!
            let ps = src_pscale
                .map(|ps| ps[pt_idx])
                .filter(|&v| v > 1e-5)
                .unwrap_or(1.0);
            s3 * ps
        };
        out_scale.push(sc);
    }

    let mut out = Geometry::with_points(out_pos);
    out.insert_attrib(
        AttributeDomain::Point,
        "marker",
        AttributeColumn::from_strings(out_names),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "orient",
        AttributeColumn::from_quat(out_orient),
    )?;
    out.insert_attrib(
        AttributeDomain::Point,
        "scale",
        AttributeColumn::from_vec3(out_scale),
    )?;
    if let Some(ext) = &params.extras_json
        && !ext.trim().is_empty()
    {
        out.insert_attrib(
            AttributeDomain::Point,
            "marker_extras",
            AttributeColumn::from_strings(vec![ext.trim().to_string(); count]),
        )?;
    }
    out.validate()?;
    Ok(out)
}
