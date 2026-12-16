use glam::{Vec3, Vec4};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry};

/// Default preview PBR parameters derived semantically from a material slot name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SemanticPbr {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
}

/// Explicit PBR material overrides authored on a geometry via `@base_color` / `@material_color`,
/// `@roughness`, `@metallic`, `@emissive`, `@double_sided`, `@alpha_cutoff`, and `@alpha_mode`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ExplicitPbr {
    pub base_color: Option<[f32; 4]>,
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    pub emissive: Option<[f32; 3]>,
    pub double_sided: Option<bool>,
    pub alpha_mode: Option<&'static str>,
    pub alpha_cutoff: Option<f32>,
}

impl ExplicitPbr {
    pub fn is_any_set(self) -> bool {
        self.base_color.is_some()
            || self.roughness.is_some()
            || self.metallic.is_some()
            || self.emissive.is_some()
            || self.double_sided.is_some()
            || self.alpha_mode.is_some()
            || self.alpha_cutoff.is_some()
    }
}

/// Maps common architectural, natural, and game-asset material names to physically plausible
/// preview PBR values (base color RGB, roughness, metallic).
pub(crate) fn semantic_material_pbr(slot: &str) -> SemanticPbr {
    let lower = slot.trim().to_ascii_lowercase();
    // 1. Exact legacy palette matches (keeps OpenUSD / existing preview colors stable)
    match lower.as_str() {
        "concrete" => {
            return SemanticPbr {
                base_color: [0.56, 0.57, 0.58],
                roughness: 0.85,
                metallic: 0.0,
            };
        }
        "concrete_floor" => {
            return SemanticPbr {
                base_color: [0.48, 0.50, 0.51],
                roughness: 0.82,
                metallic: 0.0,
            };
        }
        "brick" => {
            return SemanticPbr {
                base_color: [0.58, 0.27, 0.21],
                roughness: 0.86,
                metallic: 0.0,
            };
        }
        "plaster" => {
            return SemanticPbr {
                base_color: [0.76, 0.73, 0.67],
                roughness: 0.82,
                metallic: 0.0,
            };
        }
        "white_model" | "white_clay" | "sculpt_clay" | "gypsum" => {
            return SemanticPbr {
                base_color: [0.78, 0.76, 0.73],
                roughness: 0.78,
                metallic: 0.0,
            };
        }
        "tile" => {
            return SemanticPbr {
                base_color: [0.68, 0.72, 0.73],
                roughness: 0.42,
                metallic: 0.0,
            };
        }
        "asphalt" => {
            return SemanticPbr {
                base_color: [0.22, 0.23, 0.25],
                roughness: 0.88,
                metallic: 0.0,
            };
        }
        "rust" => {
            return SemanticPbr {
                base_color: [0.46, 0.24, 0.15],
                roughness: 0.80,
                metallic: 0.25,
            };
        }
        "painted_rust" => {
            return SemanticPbr {
                base_color: [0.32, 0.44, 0.42],
                roughness: 0.68,
                metallic: 0.20,
            };
        }
        "bark" => {
            return SemanticPbr {
                base_color: [0.34, 0.26, 0.19],
                roughness: 0.90,
                metallic: 0.0,
            };
        }
        "wood" => {
            return SemanticPbr {
                base_color: [0.48, 0.35, 0.22],
                roughness: 0.74,
                metallic: 0.0,
            };
        }
        "ground" => {
            return SemanticPbr {
                base_color: [0.30, 0.34, 0.22],
                roughness: 0.92,
                metallic: 0.0,
            };
        }
        "glass" => {
            return SemanticPbr {
                base_color: [0.62, 0.78, 0.84],
                roughness: 0.12,
                metallic: 0.0,
            };
        }
        "water" => {
            return SemanticPbr {
                base_color: [0.18, 0.38, 0.46],
                roughness: 0.08,
                metallic: 0.0,
            };
        }
        _ => {}
    }

    // 2. Semantic token matches (e.g. `aged_oak`, `wrought_iron`, `mossy_stone`, `cork_stopper`)
    for token in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        match token {
            // Metals
            "gold" | "gilt" => {
                return SemanticPbr {
                    base_color: [0.83, 0.68, 0.28],
                    roughness: 0.28,
                    metallic: 0.95,
                };
            }
            "brass" => {
                return SemanticPbr {
                    base_color: [0.74, 0.58, 0.25],
                    roughness: 0.34,
                    metallic: 0.90,
                };
            }
            "bronze" => {
                return SemanticPbr {
                    base_color: [0.56, 0.40, 0.22],
                    roughness: 0.40,
                    metallic: 0.85,
                };
            }
            "copper" => {
                return SemanticPbr {
                    base_color: [0.75, 0.42, 0.28],
                    roughness: 0.35,
                    metallic: 0.90,
                };
            }
            "chrome" | "silver" | "nickel" => {
                return SemanticPbr {
                    base_color: [0.80, 0.82, 0.84],
                    roughness: 0.18,
                    metallic: 0.95,
                };
            }
            "steel" | "metal" | "aluminum" | "aluminium" | "titanium" | "tin" => {
                return SemanticPbr {
                    base_color: [0.56, 0.59, 0.63],
                    roughness: 0.38,
                    metallic: 0.85,
                };
            }
            "iron" | "forged" | "wrought" | "cast" => {
                return SemanticPbr {
                    base_color: [0.30, 0.32, 0.35],
                    roughness: 0.48,
                    metallic: 0.82,
                };
            }
            "rust" | "rusted" | "corroded" => {
                return SemanticPbr {
                    base_color: [0.46, 0.24, 0.15],
                    roughness: 0.80,
                    metallic: 0.25,
                };
            }
            // Wood & organic
            "cork" => {
                return SemanticPbr {
                    base_color: [0.62, 0.48, 0.32],
                    roughness: 0.88,
                    metallic: 0.0,
                };
            }
            "wood" | "oak" | "cedar" | "pine" | "timber" | "plank" | "lumber" | "walnut"
            | "mahogany" => {
                return SemanticPbr {
                    base_color: [0.48, 0.35, 0.22],
                    roughness: 0.74,
                    metallic: 0.0,
                };
            }
            "bark" | "trunk" | "branch" | "root" | "roots" => {
                return SemanticPbr {
                    base_color: [0.34, 0.26, 0.19],
                    roughness: 0.90,
                    metallic: 0.0,
                };
            }
            "foliage" | "leaf" | "leaves" | "canopy" | "crown" | "ivy" | "vine" | "bush"
            | "hedge" | "needle" | "needles" => {
                return SemanticPbr {
                    base_color: [0.24, 0.44, 0.20],
                    roughness: 0.76,
                    metallic: 0.0,
                };
            }
            "moss" | "grass" | "turf" | "lichen" => {
                return SemanticPbr {
                    base_color: [0.29, 0.42, 0.21],
                    roughness: 0.88,
                    metallic: 0.0,
                };
            }
            "rope" | "hemp" | "twine" | "straw" | "thatch" => {
                return SemanticPbr {
                    base_color: [0.64, 0.54, 0.36],
                    roughness: 0.90,
                    metallic: 0.0,
                };
            }
            "leather" => {
                return SemanticPbr {
                    base_color: [0.36, 0.22, 0.14],
                    roughness: 0.62,
                    metallic: 0.0,
                };
            }
            "cloth" | "fabric" | "banner" | "canvas" | "sail" | "linen" => {
                return SemanticPbr {
                    base_color: [0.68, 0.62, 0.54],
                    roughness: 0.88,
                    metallic: 0.0,
                };
            }
            // Stone & masonry
            "marble" | "alabaster" => {
                return SemanticPbr {
                    base_color: [0.84, 0.83, 0.80],
                    roughness: 0.32,
                    metallic: 0.0,
                };
            }
            "sandstone" | "limestone" | "travertine" => {
                return SemanticPbr {
                    base_color: [0.72, 0.65, 0.52],
                    roughness: 0.84,
                    metallic: 0.0,
                };
            }
            "slate" | "basalt" | "obsidian" | "granite" => {
                return SemanticPbr {
                    base_color: [0.34, 0.36, 0.39],
                    roughness: 0.78,
                    metallic: 0.0,
                };
            }
            "brick" | "terracotta" | "clay" => {
                return SemanticPbr {
                    base_color: [0.58, 0.27, 0.21],
                    roughness: 0.86,
                    metallic: 0.0,
                };
            }
            "plaster" | "stucco" | "mortar" | "chalk" => {
                return SemanticPbr {
                    base_color: [0.76, 0.73, 0.67],
                    roughness: 0.82,
                    metallic: 0.0,
                };
            }
            "concrete" | "cement" | "stone" | "rock" | "boulder" | "masonry" | "rubble"
            | "core" | "cut" => {
                return SemanticPbr {
                    base_color: [0.56, 0.57, 0.58],
                    roughness: 0.85,
                    metallic: 0.0,
                };
            }
            "asphalt" | "tarmac" | "road" => {
                return SemanticPbr {
                    base_color: [0.22, 0.23, 0.25],
                    roughness: 0.88,
                    metallic: 0.0,
                };
            }
            "tile" | "ceramic" | "porcelain" | "glaze" => {
                return SemanticPbr {
                    base_color: [0.68, 0.72, 0.73],
                    roughness: 0.42,
                    metallic: 0.0,
                };
            }
            // Glass, liquids, terrain, accents
            "glass" | "crystal" | "bottle" | "window" | "lens" => {
                return SemanticPbr {
                    base_color: [0.62, 0.78, 0.84],
                    roughness: 0.12,
                    metallic: 0.0,
                };
            }
            "water" | "ice" | "pond" => {
                return SemanticPbr {
                    base_color: [0.18, 0.38, 0.46],
                    roughness: 0.08,
                    metallic: 0.0,
                };
            }
            "snow" => {
                return SemanticPbr {
                    base_color: [0.88, 0.90, 0.93],
                    roughness: 0.75,
                    metallic: 0.0,
                };
            }
            "sand" | "desert" => {
                return SemanticPbr {
                    base_color: [0.74, 0.66, 0.48],
                    roughness: 0.90,
                    metallic: 0.0,
                };
            }
            "dirt" | "soil" | "mud" | "earth" | "ground" => {
                return SemanticPbr {
                    base_color: [0.36, 0.29, 0.22],
                    roughness: 0.92,
                    metallic: 0.0,
                };
            }
            "wax" | "seal" | "crimson" | "red" => {
                return SemanticPbr {
                    base_color: [0.62, 0.20, 0.18],
                    roughness: 0.46,
                    metallic: 0.0,
                };
            }
            "amber" | "honey" => {
                return SemanticPbr {
                    base_color: [0.76, 0.48, 0.16],
                    roughness: 0.24,
                    metallic: 0.0,
                };
            }
            "emerald" | "green" => {
                return SemanticPbr {
                    base_color: [0.24, 0.52, 0.30],
                    roughness: 0.55,
                    metallic: 0.0,
                };
            }
            "cobalt" | "blue" | "azure" => {
                return SemanticPbr {
                    base_color: [0.24, 0.40, 0.64],
                    roughness: 0.55,
                    metallic: 0.0,
                };
            }
            _ => {}
        }
    }

    SemanticPbr {
        base_color: [0.62, 0.64, 0.67],
        roughness: 0.78,
        metallic: 0.0,
    }
}

fn clamp01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn extract_color4_from_domain(
    geo: &Geometry,
    prim_indices: &[usize],
    attr_name: &str,
) -> Option<[f32; 4]> {
    // 1. Primitive domain (preferred)
    if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, attr_name) {
        if let Some(v4s) = col.as_vec4() {
            let any_nonzero = v4s
                .iter()
                .any(|c| c.is_finite() && (c.w > 1e-6 || c.truncate().length_squared() > 1e-8));
            let mut sum = Vec4::ZERO;
            let mut count = 0usize;
            for &pi in prim_indices {
                if let Some(&c) = v4s.get(pi)
                    && c.is_finite()
                {
                    let is_set = c.w > 1e-6 || c.truncate().length_squared() > 1e-8;
                    if is_set || !any_nonzero {
                        sum += c;
                        count += 1;
                    }
                }
            }
            if count > 0 {
                let avg = sum / (count as f32);
                if any_nonzero || avg.w > 1e-6 {
                    let a = if avg.w <= 1e-6 { 1.0 } else { clamp01(avg.w) };
                    return Some([clamp01(avg.x), clamp01(avg.y), clamp01(avg.z), a]);
                }
            }
        } else if let Some(v3s) = col.as_vec3() {
            let any_nonzero = v3s
                .iter()
                .any(|c| c.is_finite() && c.length_squared() > 1e-8);
            let mut sum = Vec3::ZERO;
            let mut count = 0usize;
            for &pi in prim_indices {
                if let Some(&c) = v3s.get(pi)
                    && c.is_finite()
                    && (c.length_squared() > 1e-8 || !any_nonzero)
                {
                    sum += c;
                    count += 1;
                }
            }
            if count > 0 && any_nonzero {
                let avg = sum / (count as f32);
                return Some([clamp01(avg.x), clamp01(avg.y), clamp01(avg.z), 1.0]);
            }
        }
    }

    // 2. Point domain fallback (averaged over vertices referenced by `prim_indices`)
    if let Some(col) = geo.get_attrib(AttributeDomain::Point, attr_name) {
        if let Some(v4s) = col.as_vec4() {
            let any_nonzero = v4s
                .iter()
                .any(|c| c.is_finite() && (c.w > 1e-6 || c.truncate().length_squared() > 1e-8));
            let mut sum = Vec4::ZERO;
            let mut count = 0usize;
            for &pi in prim_indices {
                for &pt in geo.topology.prim_points(pi) {
                    if let Some(&c) = v4s.get(pt as usize)
                        && c.is_finite()
                    {
                        let is_set = c.w > 1e-6 || c.truncate().length_squared() > 1e-8;
                        if is_set || !any_nonzero {
                            sum += c;
                            count += 1;
                        }
                    }
                }
            }
            if count > 0 && any_nonzero {
                let avg = sum / (count as f32);
                let a = if avg.w <= 1e-6 { 1.0 } else { clamp01(avg.w) };
                return Some([clamp01(avg.x), clamp01(avg.y), clamp01(avg.z), a]);
            }
        } else if let Some(v3s) = col.as_vec3() {
            let any_nonzero = v3s
                .iter()
                .any(|c| c.is_finite() && c.length_squared() > 1e-8);
            let mut sum = Vec3::ZERO;
            let mut count = 0usize;
            for &pi in prim_indices {
                for &pt in geo.topology.prim_points(pi) {
                    if let Some(&c) = v3s.get(pt as usize)
                        && c.is_finite()
                        && c.length_squared() > 1e-8
                    {
                        sum += c;
                        count += 1;
                    }
                }
            }
            if count > 0 && any_nonzero {
                let avg = sum / (count as f32);
                return Some([clamp01(avg.x), clamp01(avg.y), clamp01(avg.z), 1.0]);
            }
        }
    }
    None
}

fn extract_scalar_from_domain(
    geo: &Geometry,
    prim_indices: &[usize],
    attr_name: &str,
) -> Option<f32> {
    if let Some(vals) = geo
        .get_attrib(AttributeDomain::Primitive, attr_name)
        .and_then(AttributeColumn::as_f32)
    {
        let any_nonzero = vals.iter().any(|&v| v.is_finite() && v.abs() > 1e-7);
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for &pi in prim_indices {
            if let Some(&v) = vals.get(pi)
                && v.is_finite()
                && (v.abs() > 1e-7 || !any_nonzero)
            {
                sum += v;
                count += 1;
            }
        }
        if count > 0 {
            return Some(clamp01(sum / (count as f32)));
        }
    }

    if let Some(vals) = geo
        .get_attrib(AttributeDomain::Point, attr_name)
        .and_then(AttributeColumn::as_f32)
    {
        let any_nonzero = vals.iter().any(|&v| v.is_finite() && v.abs() > 1e-7);
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for &pi in prim_indices {
            for &pt in geo.topology.prim_points(pi) {
                if let Some(&v) = vals.get(pt as usize)
                    && v.is_finite()
                    && (v.abs() > 1e-7 || !any_nonzero)
                {
                    sum += v;
                    count += 1;
                }
            }
        }
        if count > 0 {
            return Some(clamp01(sum / (count as f32)));
        }
    }

    None
}

fn extract_emissive_from_domain(
    geo: &Geometry,
    prim_indices: &[usize],
    attr_name: &str,
) -> Option<[f32; 3]> {
    if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, attr_name)
        && let Some(v3s) = col.as_vec3()
    {
        let mut sum = Vec3::ZERO;
        let mut count = 0usize;
        for &pi in prim_indices {
            if let Some(&c) = v3s.get(pi)
                && c.is_finite()
                && c.length_squared() > 1e-8
            {
                sum += c;
                count += 1;
            }
        }
        if count > 0 {
            let avg = sum / (count as f32);
            return Some([clamp01(avg.x), clamp01(avg.y), clamp01(avg.z)]);
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Point, attr_name)
        && let Some(v3s) = col.as_vec3()
    {
        let mut sum = Vec3::ZERO;
        let mut count = 0usize;
        for &pi in prim_indices {
            for &pt in geo.topology.prim_points(pi) {
                if let Some(&c) = v3s.get(pt as usize)
                    && c.is_finite()
                    && c.length_squared() > 1e-8
                {
                    sum += c;
                    count += 1;
                }
            }
        }
        if count > 0 {
            let avg = sum / (count as f32);
            return Some([clamp01(avg.x), clamp01(avg.y), clamp01(avg.z)]);
        }
    }
    None
}

fn extract_bool_true_from_domain(
    geo: &Geometry,
    prim_indices: &[usize],
    attr_name: &str,
) -> Option<bool> {
    if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, attr_name) {
        let hit = match col {
            AttributeColumn::Bool(v) => prim_indices
                .iter()
                .any(|&pi| v.get(pi).copied().unwrap_or(false)),
            AttributeColumn::I32(v) => prim_indices
                .iter()
                .any(|&pi| v.get(pi).copied().unwrap_or(0) != 0),
            AttributeColumn::F32(v) => prim_indices
                .iter()
                .any(|&pi| v.get(pi).copied().is_some_and(|x| x.is_finite() && x > 0.5)),
            _ => false,
        };
        if hit {
            return Some(true);
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Point, attr_name) {
        let hit = match col {
            AttributeColumn::Bool(v) => prim_indices.iter().any(|&pi| {
                geo.topology
                    .prim_points(pi)
                    .iter()
                    .any(|&pt| v.get(pt as usize).copied().unwrap_or(false))
            }),
            AttributeColumn::I32(v) => prim_indices.iter().any(|&pi| {
                geo.topology
                    .prim_points(pi)
                    .iter()
                    .any(|&pt| v.get(pt as usize).copied().unwrap_or(0) != 0)
            }),
            AttributeColumn::F32(v) => prim_indices.iter().any(|&pi| {
                geo.topology.prim_points(pi).iter().any(|&pt| {
                    v.get(pt as usize)
                        .copied()
                        .is_some_and(|x| x.is_finite() && x > 0.5)
                })
            }),
            _ => false,
        };
        if hit {
            return Some(true);
        }
    }
    None
}

fn extract_alpha_mode_from_domain(geo: &Geometry, prim_indices: &[usize]) -> Option<&'static str> {
    let parse = |raw: &str| -> Option<&'static str> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "MASK" => Some("MASK"),
            "BLEND" => Some("BLEND"),
            "OPAQUE" => Some("OPAQUE"),
            _ => None,
        }
    };
    if let Some(vals) = geo
        .get_attrib(AttributeDomain::Primitive, "alpha_mode")
        .and_then(AttributeColumn::as_strings)
    {
        for &pi in prim_indices {
            if let Some(s) = vals.get(pi)
                && let Some(mode) = parse(s)
            {
                return Some(mode);
            }
        }
    }
    if let Some(vals) = geo
        .get_attrib(AttributeDomain::Point, "alpha_mode")
        .and_then(AttributeColumn::as_strings)
    {
        for &pi in prim_indices {
            for &pt in geo.topology.prim_points(pi) {
                if let Some(s) = vals.get(pt as usize)
                    && let Some(mode) = parse(s)
                {
                    return Some(mode);
                }
            }
        }
    }
    None
}

/// Extracts explicit PBR material overrides for a material bucket of primitives.
pub(crate) fn extract_explicit_pbr(geo: &Geometry, prim_indices: &[usize]) -> ExplicitPbr {
    let base_color = extract_color4_from_domain(geo, prim_indices, "base_color")
        .or_else(|| extract_color4_from_domain(geo, prim_indices, "material_color"));
    let roughness = extract_scalar_from_domain(geo, prim_indices, "roughness");
    let metallic = extract_scalar_from_domain(geo, prim_indices, "metallic");
    let emissive = extract_emissive_from_domain(geo, prim_indices, "emissive");
    let double_sided = extract_bool_true_from_domain(geo, prim_indices, "double_sided");
    let raw_cutoff =
        extract_scalar_from_domain(geo, prim_indices, "alpha_cutoff").filter(|&c| c > 1e-6);
    let raw_mode = extract_alpha_mode_from_domain(geo, prim_indices);

    let (alpha_mode, alpha_cutoff) = match (raw_mode, raw_cutoff) {
        (Some("MASK"), c) => (Some("MASK"), Some(c.unwrap_or(0.5))),
        (Some("BLEND"), _) => (Some("BLEND"), None),
        (Some("OPAQUE"), _) => (None, None),
        (None, Some(c)) => (Some("MASK"), Some(c)),
        _ => (None, None),
    };

    ExplicitPbr {
        base_color,
        roughness,
        metallic,
        emissive,
        double_sided,
        alpha_mode,
        alpha_cutoff,
    }
}
