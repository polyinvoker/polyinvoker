use std::collections::{BTreeMap, HashMap};

use glam::{Quat, Vec2, Vec3, Vec4};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, PrimKind, orient_from_normal_and_up,
};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::IoError;
use crate::materials::{ExplicitPbr, extract_explicit_pbr, semantic_material_pbr};

/// Target game/web engine export preset controlling glTF 2.0 extension defaults and physics collider naming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineTarget {
    /// WebGL2 / WebGPU runtimes (Three.js, Babylon.js, React Three Fiber, PlayCanvas):
    /// `KHR_mesh_quantization` + `EXT_mesh_gpu_instancing` + standard `extras.collider = 1`.
    Web,
    /// Godot 4 native glTF importer:
    /// `KHR_mesh_quantization` + `-convcolonly` node suffix (zero-script auto `StaticBody3D` +
    /// `ConvexPolygonShape3D`), with shared-mesh nodes by default (enable `gpu_instancing = true`
    /// when paired with `integrations/godot/addons/polyinvoker/` `MultiMeshInstance3D` importer).
    Godot,
    /// Unity (`com.unity.cloud.gltfast` / URP):
    /// `KHR_mesh_quantization` + `EXT_mesh_gpu_instancing` (native in `glTFast`) +
    /// `UCX_` prefix & `extras.collider = 1` (for auto `MeshCollider(convex = true)`).
    Unity,
}

impl EngineTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Web => "web",
            Self::Godot => "godot",
            Self::Unity => "unity",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "web" | "threejs" | "three" | "babylon" => Some(Self::Web),
            "godot" | "godot4" => Some(Self::Godot),
            "unity" | "urp" => Some(Self::Unity),
            _ => None,
        }
    }
}

/// Naming convention applied to physics collider mesh nodes (`extras.collider == 1`) on `.glb`/`.gltf` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColliderNaming {
    /// Preserve exact node name (e.g. `collider_0`) alongside `node.extras.collider = 1`.
    #[default]
    Standard,
    /// Append Godot 4's `-convcolonly` suffix (e.g. `collider_0-convcolonly`) for zero-script convex physics import.
    GodotConvColOnly,
    /// Ensure `UCX_` prefix (e.g. `UCX_collider_0`) alongside `node.extras.collider = 1` for Unity/engine postprocessors.
    UnityUcx,
}

/// Configuration for binary `.glb` / `.gltf` asset serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlbExportOptions {
    /// Emit `UNSIGNED_SHORT (5123)` indices whenever primitive vertex count <= 65535 (Core glTF 2.0).
    pub auto_u16_indices: bool,
    /// Emit `COLOR_0` as normalized `UNSIGNED_BYTE (5121)` `VEC4` (4 bytes/vtx, Core glTF 2.0).
    pub compact_color_u8: bool,
    /// Omit `TEXCOORD_0` on any primitive whose UVs are identically `(0, 0)` across all vertices.
    pub prune_zero_uvs: bool,
    /// Enable full `KHR_mesh_quantization` (`POSITION` as 8-byte aligned `SHORT` `VEC3` normalized with
    /// uniform node decode TRS, `NORMAL` as 4-byte aligned `BYTE` `VEC3` normalized, and `[0,1]`/`[-1,1]`
    /// `TEXCOORD_0` as 4-byte `UNSIGNED_SHORT`/`SHORT` `VEC2` normalized).
    pub quantize_mesh: bool,
    /// Pack repeated shared-mesh instances into binary `EXT_mesh_gpu_instancing` attributes
    /// (`TRANSLATION`, `ROTATION`, `SCALE`, optional `_COLOR_0`) instead of verbose per-instance JSON nodes.
    pub gpu_instancing: bool,
    /// Naming convention applied to exported convex physics collider nodes.
    pub collider_naming: ColliderNaming,
}

impl Default for GlbExportOptions {
    fn default() -> Self {
        Self {
            auto_u16_indices: true,
            compact_color_u8: true,
            prune_zero_uvs: true,
            quantize_mesh: false,
            gpu_instancing: false,
            collider_naming: ColliderNaming::Standard,
        }
    }
}

impl GlbExportOptions {
    pub fn quantized() -> Self {
        Self {
            quantize_mesh: true,
            ..Self::default()
        }
    }

    pub fn compact_instanced() -> Self {
        Self {
            quantize_mesh: true,
            gpu_instancing: true,
            ..Self::default()
        }
    }

    /// Returns recommended `.glb`/`.gltf` export defaults for Web, Godot 4, or Unity.
    pub fn for_target(target: EngineTarget) -> Self {
        match target {
            EngineTarget::Web => Self {
                quantize_mesh: true,
                gpu_instancing: true,
                collider_naming: ColliderNaming::Standard,
                ..Self::default()
            },
            EngineTarget::Godot => Self {
                quantize_mesh: true,
                gpu_instancing: false,
                collider_naming: ColliderNaming::GodotConvColOnly,
                ..Self::default()
            },
            EngineTarget::Unity => Self {
                quantize_mesh: true,
                gpu_instancing: true,
                collider_naming: ColliderNaming::UnityUcx,
                ..Self::default()
            },
        }
    }
}

#[derive(Serialize)]
pub(crate) struct GltfRoot {
    asset: GltfAsset,
    #[serde(rename = "extensionsUsed", skip_serializing_if = "Vec::is_empty")]
    extensions_used: Vec<&'static str>,
    #[serde(rename = "extensionsRequired", skip_serializing_if = "Vec::is_empty")]
    extensions_required: Vec<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    scenes: Vec<GltfScene>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    nodes: Vec<GltfNode>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    materials: Vec<GltfMaterial>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    meshes: Vec<GltfMesh>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    accessors: Vec<GltfAccessor>,
    #[serde(rename = "bufferViews", skip_serializing_if = "Vec::is_empty")]
    buffer_views: Vec<GltfBufferView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    buffers: Vec<GltfBuffer>,
}

#[derive(Serialize)]
struct GltfAsset {
    version: &'static str,
    generator: &'static str,
}

#[derive(Serialize)]
struct GltfScene {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    nodes: Vec<usize>,
}

#[derive(Serialize)]
pub(crate) struct GltfNode {
    pub(crate) name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mesh: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) translation: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rotation: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) scale: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) extensions: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) extras: Option<Map<String, Value>>,
}

#[derive(Serialize)]
struct GltfPbrMetallicRoughness {
    #[serde(rename = "baseColorFactor", skip_serializing_if = "Option::is_none")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(rename = "metallicFactor", skip_serializing_if = "Option::is_none")]
    metallic_factor: Option<f32>,
    #[serde(rename = "roughnessFactor", skip_serializing_if = "Option::is_none")]
    roughness_factor: Option<f32>,
}

#[derive(Serialize)]
struct GltfMaterial {
    name: String,
    #[serde(
        rename = "pbrMetallicRoughness",
        skip_serializing_if = "Option::is_none"
    )]
    pbr_metallic_roughness: Option<GltfPbrMetallicRoughness>,
    #[serde(rename = "emissiveFactor", skip_serializing_if = "Option::is_none")]
    emissive_factor: Option<[f32; 3]>,
    #[serde(rename = "alphaMode", skip_serializing_if = "Option::is_none")]
    alpha_mode: Option<&'static str>,
    #[serde(rename = "alphaCutoff", skip_serializing_if = "Option::is_none")]
    alpha_cutoff: Option<f32>,
    #[serde(rename = "doubleSided", skip_serializing_if = "Option::is_none")]
    double_sided: Option<bool>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct MaterialCacheKey {
    name: String,
    base_color: Option<[u32; 4]>,
    metallic: Option<u32>,
    roughness: Option<u32>,
    emissive: Option<[u32; 3]>,
    alpha_mode: Option<&'static str>,
    alpha_cutoff: Option<u32>,
    double_sided: bool,
}

fn q01(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 10_000.0).round() as u32
}

#[derive(Serialize)]
struct GltfMesh {
    name: String,
    primitives: Vec<GltfPrimitive>,
}

#[derive(Serialize)]
struct GltfPrimitive {
    attributes: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indices: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    material: Option<usize>,
    mode: u32,
}

#[derive(Serialize)]
struct GltfAccessor {
    #[serde(rename = "bufferView")]
    buffer_view: usize,
    #[serde(rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    #[serde(skip_serializing_if = "is_false")]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<Vec<f32>>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Serialize)]
struct GltfBufferView {
    buffer: usize,
    #[serde(rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(rename = "byteStride", skip_serializing_if = "Option::is_none")]
    byte_stride: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<u32>,
}

#[derive(Serialize)]
struct GltfBuffer {
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    uri: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RenderVertexKey {
    pt_idx: u32,
    norm: [u32; 3],
    uv: [u32; 2],
    uv2: [u32; 2],
    color: [u32; 4],
}

fn color_lookup(geo: &Geometry, v_idx: usize, pt_idx: usize, prim_idx: usize) -> Option<Vec4> {
    if let Some(col) = geo.get_attrib(AttributeDomain::Vertex, "Cd") {
        if let Some(v4) = col.as_vec4() {
            return Some(v4[v_idx]);
        }
        if let Some(v3) = col.as_vec3() {
            return Some(v3[v_idx].extend(1.0));
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Point, "Cd") {
        if let Some(v4) = col.as_vec4() {
            return Some(v4[pt_idx]);
        }
        if let Some(v3) = col.as_vec3() {
            return Some(v3[pt_idx].extend(1.0));
        }
    }
    if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, "Cd") {
        if let Some(v4) = col.as_vec4() {
            return Some(v4[prim_idx]);
        }
        if let Some(v3) = col.as_vec3() {
            return Some(v3[prim_idx].extend(1.0));
        }
    }
    None
}

fn has_any_color(geo: &Geometry) -> bool {
    for d in [
        AttributeDomain::Vertex,
        AttributeDomain::Point,
        AttributeDomain::Primitive,
    ] {
        if let Some(c) = geo.get_attrib(d, "Cd")
            && (c.as_vec3().is_some() || c.as_vec4().is_some())
        {
            return true;
        }
    }
    false
}

fn parse_detail_extras(geo: &Geometry) -> Map<String, Value> {
    geo.gltf_extras_json()
        .and_then(|s| serde_json::from_str::<Map<String, Value>>(s).ok())
        .unwrap_or_default()
}

fn strip_extra_prefix(name: &str) -> Option<&str> {
    name.strip_prefix("extras:")
        .or_else(|| name.strip_prefix("extra:"))
        .or_else(|| name.strip_prefix("extras_"))
        .or_else(|| name.strip_prefix("extra_"))
        .filter(|s| !s.is_empty())
}

fn prim_extras_map(
    geo: &Geometry,
    prim_idx: usize,
    base: &Map<String, Value>,
) -> Map<String, Value> {
    let mut map = base.clone();
    // Standard physics collision tagging from `convex_decomposition`
    if let Some(col) = geo.get_attrib(AttributeDomain::Primitive, "collider") {
        let is_col = col
            .as_i32()
            .is_some_and(|v| v.get(prim_idx).copied().unwrap_or(0) > 0)
            || col
                .as_bool()
                .is_some_and(|v| v.get(prim_idx).copied().unwrap_or(false));
        if is_col {
            map.insert("collider".to_string(), Value::from(1));
            if let Some(part_id) = geo
                .get_attrib(AttributeDomain::Primitive, "collider_part")
                .and_then(AttributeColumn::as_i32)
                .and_then(|v| v.get(prim_idx).copied())
            {
                map.insert("collider_part".to_string(), Value::from(part_id));
            }
        }
    }
    // Generic pass-through for any user Primitive attribute named `extra_<key>` / `extras:<key>`
    for (attr_name, col) in geo.attribs(AttributeDomain::Primitive) {
        let Some(key) = strip_extra_prefix(attr_name) else {
            continue;
        };
        match col {
            AttributeColumn::I32(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val != 0
                {
                    map.insert(key.to_string(), Value::from(val));
                }
            }
            AttributeColumn::F32(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val.is_finite()
                    && val != 0.0
                {
                    map.insert(key.to_string(), serde_json::json!(val));
                }
            }
            AttributeColumn::Bool(v) => {
                if v.get(prim_idx).copied().unwrap_or(false) {
                    map.insert(key.to_string(), Value::Bool(true));
                }
            }
            AttributeColumn::String(v) => {
                if let Some(val) = v.get(prim_idx)
                    && !val.trim().is_empty()
                {
                    map.insert(key.to_string(), Value::String(val.trim().to_string()));
                }
            }
            AttributeColumn::Vec2(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val.is_finite()
                    && val != Vec2::ZERO
                {
                    map.insert(key.to_string(), serde_json::json!(val.to_array()));
                }
            }
            AttributeColumn::Vec3(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val.is_finite()
                    && val != Vec3::ZERO
                {
                    map.insert(key.to_string(), serde_json::json!(val.to_array()));
                }
            }
            AttributeColumn::Vec4(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val.is_finite()
                    && val != Vec4::ZERO
                {
                    map.insert(key.to_string(), serde_json::json!(val.to_array()));
                }
            }
            AttributeColumn::Quat(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val.is_finite()
                {
                    map.insert(key.to_string(), serde_json::json!(val.to_array()));
                }
            }
        }
    }
    map
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CompiledMesh {
    pub(crate) mesh_idx: usize,
    /// Optional uniform `KHR_mesh_quantization` decode transform `(center, half_extent)` such that
    /// `local_pos = center + half_extent * quantized_pos`.
    pub(crate) dequant: Option<(Vec3, f32)>,
}

impl CompiledMesh {
    pub(crate) fn compose_trs(self, t: Vec3, r: Quat, s: Vec3) -> (Vec3, Quat, Vec3) {
        if let Some((center, half_extent)) = self.dequant {
            (t + r * (s * center), r, s * half_extent)
        } else {
            (t, r, s)
        }
    }
}

pub(crate) struct GltfBuilder {
    pub(crate) options: GlbExportOptions,
    materials: Vec<GltfMaterial>,
    material_lookup: HashMap<MaterialCacheKey, usize>,
    meshes: Vec<GltfMesh>,
    pub(crate) nodes: Vec<GltfNode>,
    pub(crate) scene_nodes: Vec<usize>,
    accessors: Vec<GltfAccessor>,
    buffer_views: Vec<GltfBufferView>,
    bin: Vec<u8>,
    used_quantization_ext: bool,
    used_gpu_instancing_ext: bool,
}

impl GltfBuilder {
    pub(crate) fn new(options: GlbExportOptions) -> Self {
        Self {
            options,
            materials: Vec::new(),
            material_lookup: HashMap::new(),
            meshes: Vec::new(),
            nodes: Vec::new(),
            scene_nodes: Vec::new(),
            accessors: Vec::new(),
            buffer_views: Vec::new(),
            bin: Vec::new(),
            used_quantization_ext: false,
            used_gpu_instancing_ext: false,
        }
    }

    fn align4(&mut self) {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0x00);
        }
    }

    fn intern_material(
        &mut self,
        name: &str,
        explicit: ExplicitPbr,
        emit_colors: bool,
    ) -> Option<usize> {
        let trimmed = name.trim();
        if trimmed.is_empty() && !explicit.is_any_set() {
            return None;
        }
        let mat_label = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        let preview = semantic_material_pbr(mat_label);
        let base_color_factor = match explicit.base_color {
            Some(rgba) => Some(rgba),
            None if !emit_colors => Some([
                preview.base_color[0],
                preview.base_color[1],
                preview.base_color[2],
                1.0,
            ]),
            None => None,
        };
        let metallic_factor = Some(explicit.metallic.unwrap_or(preview.metallic));
        let roughness_factor = Some(explicit.roughness.unwrap_or(preview.roughness));
        let emissive_factor = explicit.emissive;
        let alpha_mode = explicit
            .alpha_mode
            .or_else(|| base_color_factor.and_then(|c| (c[3] < 0.999).then_some("BLEND")));
        let alpha_cutoff = if alpha_mode == Some("MASK") {
            Some(explicit.alpha_cutoff.unwrap_or(0.5))
        } else {
            None
        };
        let double_sided = explicit.double_sided.filter(|&d| d);

        let key = MaterialCacheKey {
            name: mat_label.to_string(),
            base_color: base_color_factor.map(|c| c.map(q01)),
            metallic: metallic_factor.map(q01),
            roughness: roughness_factor.map(q01),
            emissive: emissive_factor.map(|c| c.map(q01)),
            alpha_mode,
            alpha_cutoff: alpha_cutoff.map(q01),
            double_sided: double_sided.unwrap_or(false),
        };
        if let Some(&idx) = self.material_lookup.get(&key) {
            return Some(idx);
        }
        let idx = self.materials.len();
        self.materials.push(GltfMaterial {
            name: mat_label.to_string(),
            pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                base_color_factor,
                metallic_factor,
                roughness_factor,
            }),
            emissive_factor,
            alpha_mode,
            alpha_cutoff,
            double_sided,
        });
        self.material_lookup.insert(key, idx);
        Some(idx)
    }

    pub(crate) fn compile_polygon_mesh(
        &mut self,
        geo: &Geometry,
        prim_indices: &[usize],
        mesh_name: String,
    ) -> Option<CompiledMesh> {
        let positions = geo.positions();
        let vtx_normals = geo
            .get_attrib(AttributeDomain::Vertex, "N")
            .and_then(|c| c.as_vec3());
        let pt_normals = geo
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(|c| c.as_vec3());
        let prim_normals_attr = geo
            .get_attrib(AttributeDomain::Primitive, "N")
            .and_then(|c| c.as_vec3());
        let computed_prim_normals =
            if vtx_normals.is_none() && pt_normals.is_none() && prim_normals_attr.is_none() {
                Some(geo.compute_prim_normals())
            } else {
                None
            };

        let vtx_uvs = geo
            .get_attrib(AttributeDomain::Vertex, "uv")
            .and_then(|c| c.as_vec2());
        let pt_uvs = geo
            .get_attrib(AttributeDomain::Point, "uv")
            .and_then(|c| c.as_vec2());
        let has_uv_attr = vtx_uvs.is_some() || pt_uvs.is_some();

        let vtx_uv2s = geo
            .get_attrib(AttributeDomain::Vertex, "uv2")
            .and_then(|c| c.as_vec2());
        let pt_uv2s = geo
            .get_attrib(AttributeDomain::Point, "uv2")
            .and_then(|c| c.as_vec2());
        let has_uv2_attr = vtx_uv2s.is_some() || pt_uv2s.is_some();

        let emit_colors = has_any_color(geo);

        let mat_col = geo
            .get_attrib(AttributeDomain::Primitive, "material")
            .and_then(|c| c.as_strings());

        let mut by_material: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut mesh_min = Vec3::splat(f32::INFINITY);
        let mut mesh_max = Vec3::splat(f32::NEG_INFINITY);
        for &prim_idx in prim_indices {
            if geo.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                continue;
            }
            let range = geo.topology.prim_vertex_range(prim_idx);
            if range.len() < 3 {
                continue;
            }
            if self.options.quantize_mesh {
                for v_idx in range {
                    let pt_idx = geo.topology.vertex_to_point[v_idx] as usize;
                    let p = positions[pt_idx];
                    mesh_min = mesh_min.min(p);
                    mesh_max = mesh_max.max(p);
                }
            }
            let mat_name = mat_col
                .and_then(|m| m.get(prim_idx))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            by_material.entry(mat_name).or_default().push(prim_idx);
        }

        if by_material.is_empty() {
            return None;
        }

        // Uniform-cube KHR_mesh_quantization for POSITION (`SHORT normalized`, 8 bytes/vtx):
        // uniform scalar scale commutes cleanly with arbitrary instance TRS & preserves normals!
        // Fall back to lossless FLOAT32 POSITION if `i16` quantization would collapse any
        // non-degenerate fan triangle into a zero-area or collinear lattice triangle.
        let pos_dequant =
            if self.options.quantize_mesh && mesh_min.is_finite() && mesh_max.is_finite() {
                let center = (mesh_min + mesh_max) * 0.5;
                let half_extent = ((mesh_max - mesh_min) * 0.5).max_element();
                if half_extent.is_finite() && half_extent > 1e-6 && center.is_finite() {
                    let quantize_pt = |p: Vec3| -> [i16; 3] {
                        let q =
                            ((p - center) / half_extent).clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
                        [
                            (q.x * 32767.0).round() as i16,
                            (q.y * 32767.0).round() as i16,
                            (q.z * 32767.0).round() as i16,
                        ]
                    };
                    let mut collapses = false;
                    'check_quant: for prims in by_material.values() {
                        for &prim_idx in prims {
                            let pts = geo.topology.prim_points(prim_idx);
                            let n = pts.len();
                            if n < 3 {
                                continue;
                            }
                            let p0 = positions[pts[0] as usize];
                            let q0 = quantize_pt(p0);
                            for k in 1..(n - 1) {
                                let p1 = positions[pts[k] as usize];
                                let p2 = positions[pts[k + 1] as usize];
                                let src_cross = (p1 - p0).as_dvec3().cross((p2 - p0).as_dvec3());
                                if src_cross.length_squared() <= 0.0 {
                                    continue;
                                }
                                let q1 = quantize_pt(p1);
                                let q2 = quantize_pt(p2);
                                if q0 == q1 || q1 == q2 || q2 == q0 {
                                    collapses = true;
                                    break 'check_quant;
                                }
                                let e1 = [
                                    i64::from(q1[0]) - i64::from(q0[0]),
                                    i64::from(q1[1]) - i64::from(q0[1]),
                                    i64::from(q1[2]) - i64::from(q0[2]),
                                ];
                                let e2 = [
                                    i64::from(q2[0]) - i64::from(q0[0]),
                                    i64::from(q2[1]) - i64::from(q0[1]),
                                    i64::from(q2[2]) - i64::from(q0[2]),
                                ];
                                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                                if cx == 0 && cy == 0 && cz == 0 {
                                    collapses = true;
                                    break 'check_quant;
                                }
                            }
                        }
                    }
                    (!collapses).then_some((center, half_extent))
                } else {
                    None
                }
            } else {
                None
            };

        let mut gltf_primitives = Vec::with_capacity(by_material.len());

        for (mat_name, bucket_prims) in by_material {
            let explicit_pbr = extract_explicit_pbr(geo, &bucket_prims);
            let material_idx = self.intern_material(&mat_name, explicit_pbr, emit_colors);

            let mut dedup: HashMap<RenderVertexKey, u32> = HashMap::new();
            let mut out_pos: Vec<Vec3> = Vec::new();
            let mut out_norm: Vec<Vec3> = Vec::new();
            let mut out_raw_uv: Vec<Vec2> = Vec::new();
            let mut out_raw_uv2: Vec<Vec2> = Vec::new();
            let mut out_color: Vec<Vec4> = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            let mut saw_nonzero_uv = false;
            let mut saw_nonzero_uv2 = false;

            for prim_idx in bucket_prims {
                let range = geo.topology.prim_vertex_range(prim_idx);

                let mut resolve_vertex = |v_idx: usize| -> u32 {
                    let pt_idx = geo.topology.vertex_to_point[v_idx] as usize;
                    let p = positions[pt_idx];
                    let raw_n = if let Some(vn) = vtx_normals {
                        vn[v_idx]
                    } else if let Some(pn) = pt_normals {
                        pn[pt_idx]
                    } else if let Some(prn) = prim_normals_attr {
                        prn[prim_idx]
                    } else {
                        computed_prim_normals.as_ref().unwrap()[prim_idx]
                    };
                    let n_norm = raw_n.normalize_or_zero();
                    let n = if n_norm == Vec3::ZERO {
                        Vec3::Y
                    } else {
                        n_norm
                    };

                    let raw_uv = if let Some(vuv) = vtx_uvs {
                        vuv[v_idx]
                    } else if let Some(puv) = pt_uvs {
                        puv[pt_idx]
                    } else {
                        Vec2::ZERO
                    };
                    if raw_uv.x.abs() > 1e-7 || raw_uv.y.abs() > 1e-7 {
                        saw_nonzero_uv = true;
                    }

                    let raw_uv2 = if let Some(vuv2) = vtx_uv2s {
                        vuv2[v_idx]
                    } else if let Some(puv2) = pt_uv2s {
                        puv2[pt_idx]
                    } else {
                        Vec2::ZERO
                    };
                    if raw_uv2.x.abs() > 1e-7 || raw_uv2.y.abs() > 1e-7 {
                        saw_nonzero_uv2 = true;
                    }

                    let col = if emit_colors {
                        color_lookup(geo, v_idx, pt_idx, prim_idx).unwrap_or(Vec4::ZERO)
                    } else {
                        Vec4::ZERO
                    };

                    // Quantize normal/color keys to output precision so identical quantized vertices weld!
                    let norm_key = if self.options.quantize_mesh {
                        n.to_array()
                            .map(|c| ((c.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8) as u32)
                    } else {
                        n.to_array().map(f32::to_bits)
                    };
                    let col_key = if self.options.compact_color_u8 {
                        col.to_array()
                            .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u32)
                    } else {
                        col.to_array().map(f32::to_bits)
                    };

                    let key = RenderVertexKey {
                        pt_idx: pt_idx as u32,
                        norm: norm_key,
                        uv: raw_uv.to_array().map(f32::to_bits),
                        uv2: raw_uv2.to_array().map(f32::to_bits),
                        color: col_key,
                    };

                    *dedup.entry(key).or_insert_with(|| {
                        let idx = out_pos.len() as u32;
                        out_pos.push(p);
                        out_norm.push(n);
                        if has_uv_attr {
                            out_raw_uv.push(raw_uv);
                        }
                        if has_uv2_attr {
                            out_raw_uv2.push(raw_uv2);
                        }
                        if emit_colors {
                            out_color.push(col);
                        }
                        idx
                    })
                };

                let i0 = resolve_vertex(range.start);
                for k in 1..(range.len() - 1) {
                    let i1 = resolve_vertex(range.start + k);
                    let i2 = resolve_vertex(range.start + k + 1);
                    indices.extend_from_slice(&[i0, i1, i2]);
                }
            }

            if indices.is_empty() || out_pos.is_empty() {
                continue;
            }

            let emit_uvs = has_uv_attr && (!self.options.prune_zero_uvs || saw_nonzero_uv);
            let emit_uv2s = has_uv2_attr && (!self.options.prune_zero_uvs || saw_nonzero_uv2);
            let mut attributes: BTreeMap<String, usize> = BTreeMap::new();

            // 1. INDICES (auto-downgrade to UNSIGNED_SHORT 5123 when vertex count <= 65535!)
            self.align4();
            let idx_offset = self.bin.len();
            let use_u16 = self.options.auto_u16_indices && out_pos.len() <= 65535;
            let idx_comp_type = if use_u16 {
                for &idx in &indices {
                    self.bin.extend_from_slice(&(idx as u16).to_le_bytes());
                }
                5123 // UNSIGNED_SHORT
            } else {
                for &idx in &indices {
                    self.bin.extend_from_slice(&idx.to_le_bytes());
                }
                5125 // UNSIGNED_INT
            };
            let idx_len = self.bin.len() - idx_offset;
            self.buffer_views.push(GltfBufferView {
                buffer: 0,
                byte_offset: idx_offset,
                byte_length: idx_len,
                byte_stride: None,
                target: Some(34963), // ELEMENT_ARRAY_BUFFER
            });
            let indices_accessor_idx = self.accessors.len();
            self.accessors.push(GltfAccessor {
                buffer_view: self.buffer_views.len() - 1,
                byte_offset: 0,
                component_type: idx_comp_type,
                normalized: false,
                count: indices.len(),
                accessor_type: "SCALAR",
                min: None,
                max: None,
            });

            // 2. POSITION (FLOAT or KHR_mesh_quantization 8-byte-strided normalized SHORT VEC3)
            self.align4();
            let pos_offset = self.bin.len();
            if let Some((center, half_extent)) = pos_dequant {
                self.used_quantization_ext = true;
                let mut qmin = [i16::MAX; 3];
                let mut qmax = [i16::MIN; 3];
                for &p in &out_pos {
                    let q = ((p - center) / half_extent).clamp(Vec3::splat(-1.0), Vec3::splat(1.0));
                    let ix = (q.x * 32767.0).round() as i16;
                    let iy = (q.y * 32767.0).round() as i16;
                    let iz = (q.z * 32767.0).round() as i16;
                    qmin[0] = qmin[0].min(ix);
                    qmin[1] = qmin[1].min(iy);
                    qmin[2] = qmin[2].min(iz);
                    qmax[0] = qmax[0].max(ix);
                    qmax[1] = qmax[1].max(iy);
                    qmax[2] = qmax[2].max(iz);
                    self.bin.extend_from_slice(&ix.to_le_bytes());
                    self.bin.extend_from_slice(&iy.to_le_bytes());
                    self.bin.extend_from_slice(&iz.to_le_bytes());
                    self.bin.extend_from_slice(&0i16.to_le_bytes());
                }
                let pos_len = self.bin.len() - pos_offset;
                self.buffer_views.push(GltfBufferView {
                    buffer: 0,
                    byte_offset: pos_offset,
                    byte_length: pos_len,
                    byte_stride: Some(8),
                    target: Some(34962), // ARRAY_BUFFER
                });
                attributes.insert("POSITION".to_string(), self.accessors.len());
                self.accessors.push(GltfAccessor {
                    buffer_view: self.buffer_views.len() - 1,
                    byte_offset: 0,
                    component_type: 5122, // SHORT
                    normalized: true,
                    count: out_pos.len(),
                    accessor_type: "VEC3",
                    min: Some(vec![qmin[0] as f32, qmin[1] as f32, qmin[2] as f32]),
                    max: Some(vec![qmax[0] as f32, qmax[1] as f32, qmax[2] as f32]),
                });
            } else {
                let mut p_min = out_pos[0];
                let mut p_max = out_pos[0];
                for &p in &out_pos {
                    p_min = p_min.min(p);
                    p_max = p_max.max(p);
                    for c in p.to_array() {
                        self.bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let pos_len = self.bin.len() - pos_offset;
                self.buffer_views.push(GltfBufferView {
                    buffer: 0,
                    byte_offset: pos_offset,
                    byte_length: pos_len,
                    byte_stride: None,
                    target: Some(34962), // ARRAY_BUFFER
                });
                attributes.insert("POSITION".to_string(), self.accessors.len());
                self.accessors.push(GltfAccessor {
                    buffer_view: self.buffer_views.len() - 1,
                    byte_offset: 0,
                    component_type: 5126, // FLOAT
                    normalized: false,
                    count: out_pos.len(),
                    accessor_type: "VEC3",
                    min: Some(p_min.to_array().to_vec()),
                    max: Some(p_max.to_array().to_vec()),
                });
            }

            // 3. NORMAL (FLOAT or KHR_mesh_quantization 4-byte-strided BYTE VEC3!)
            self.align4();
            let norm_offset = self.bin.len();
            if self.options.quantize_mesh {
                self.used_quantization_ext = true;
                for &n in &out_norm {
                    let qx = (n.x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                    let qy = (n.y.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                    let qz = (n.z.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8;
                    self.bin.extend_from_slice(&[qx, qy, qz, 0]);
                }
                let norm_len = self.bin.len() - norm_offset;
                self.buffer_views.push(GltfBufferView {
                    buffer: 0,
                    byte_offset: norm_offset,
                    byte_length: norm_len,
                    byte_stride: Some(4),
                    target: Some(34962),
                });
                attributes.insert("NORMAL".to_string(), self.accessors.len());
                self.accessors.push(GltfAccessor {
                    buffer_view: self.buffer_views.len() - 1,
                    byte_offset: 0,
                    component_type: 5120, // BYTE
                    normalized: true,
                    count: out_norm.len(),
                    accessor_type: "VEC3",
                    min: None,
                    max: None,
                });
            } else {
                for &n in &out_norm {
                    for c in n.to_array() {
                        self.bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let norm_len = self.bin.len() - norm_offset;
                self.buffer_views.push(GltfBufferView {
                    buffer: 0,
                    byte_offset: norm_offset,
                    byte_length: norm_len,
                    byte_stride: None,
                    target: Some(34962),
                });
                attributes.insert("NORMAL".to_string(), self.accessors.len());
                self.accessors.push(GltfAccessor {
                    buffer_view: self.buffer_views.len() - 1,
                    byte_offset: 0,
                    component_type: 5126, // FLOAT
                    normalized: false,
                    count: out_norm.len(),
                    accessor_type: "VEC3",
                    min: None,
                    max: None,
                });
            }

            // 4. TEXCOORD_0 & optional TEXCOORD_1 (compact UNSIGNED_SHORT/SHORT normalized when in [0,1]/[-1,1], FLOAT for tiled UVs)
            for (attr_name, emit_chan, raw_uv_slice) in [
                ("TEXCOORD_0", emit_uvs, &out_raw_uv),
                ("TEXCOORD_1", emit_uv2s, &out_raw_uv2),
            ] {
                if !emit_chan {
                    continue;
                }
                self.align4();
                let uv_offset = self.bin.len();
                let mut all_in_01 = self.options.quantize_mesh;
                let mut all_in_m11 = self.options.quantize_mesh;
                if self.options.quantize_mesh {
                    for &raw in raw_uv_slice {
                        let u = raw.x;
                        let v = 1.0 - raw.y;
                        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                            all_in_01 = false;
                        }
                        if !(-1.0..=1.0).contains(&u) || !(-1.0..=1.0).contains(&v) {
                            all_in_m11 = false;
                            break;
                        }
                    }
                }
                let (uv_comp_type, uv_normalized) = if all_in_01 {
                    for &raw in raw_uv_slice {
                        let qu = (raw.x.clamp(0.0, 1.0) * 65535.0).round() as u16;
                        let qv = ((1.0 - raw.y).clamp(0.0, 1.0) * 65535.0).round() as u16;
                        self.bin.extend_from_slice(&qu.to_le_bytes());
                        self.bin.extend_from_slice(&qv.to_le_bytes());
                    }
                    (5123u32, true)
                } else if all_in_m11 {
                    self.used_quantization_ext = true;
                    for &raw in raw_uv_slice {
                        let qu = (raw.x.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        let qv = ((1.0 - raw.y).clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        self.bin.extend_from_slice(&qu.to_le_bytes());
                        self.bin.extend_from_slice(&qv.to_le_bytes());
                    }
                    (5122u32, true)
                } else {
                    for &raw in raw_uv_slice {
                        let gltf_uv = [raw.x, 1.0 - raw.y];
                        for c in gltf_uv {
                            self.bin.extend_from_slice(&c.to_le_bytes());
                        }
                    }
                    (5126u32, false)
                };
                let uv_len = self.bin.len() - uv_offset;
                self.buffer_views.push(GltfBufferView {
                    buffer: 0,
                    byte_offset: uv_offset,
                    byte_length: uv_len,
                    byte_stride: None,
                    target: Some(34962),
                });
                attributes.insert(attr_name.to_string(), self.accessors.len());
                self.accessors.push(GltfAccessor {
                    buffer_view: self.buffer_views.len() - 1,
                    byte_offset: 0,
                    component_type: uv_comp_type,
                    normalized: uv_normalized,
                    count: raw_uv_slice.len(),
                    accessor_type: "VEC2",
                    min: None,
                    max: None,
                });
            }

            // 5. COLOR_0 (Core glTF 2.0 normalized UNSIGNED_BYTE VEC4 4B/vtx or FLOAT 16B/vtx!)
            if emit_colors {
                self.align4();
                let col_offset = self.bin.len();
                if self.options.compact_color_u8 {
                    for &col in &out_color {
                        let bytes = col
                            .to_array()
                            .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
                        self.bin.extend_from_slice(&bytes);
                    }
                    let col_len = self.bin.len() - col_offset;
                    self.buffer_views.push(GltfBufferView {
                        buffer: 0,
                        byte_offset: col_offset,
                        byte_length: col_len,
                        byte_stride: None,
                        target: Some(34962),
                    });
                    attributes.insert("COLOR_0".to_string(), self.accessors.len());
                    self.accessors.push(GltfAccessor {
                        buffer_view: self.buffer_views.len() - 1,
                        byte_offset: 0,
                        component_type: 5121, // UNSIGNED_BYTE
                        normalized: true,
                        count: out_color.len(),
                        accessor_type: "VEC4",
                        min: None,
                        max: None,
                    });
                } else {
                    for &col in &out_color {
                        for c in col.to_array() {
                            self.bin.extend_from_slice(&c.to_le_bytes());
                        }
                    }
                    let col_len = self.bin.len() - col_offset;
                    self.buffer_views.push(GltfBufferView {
                        buffer: 0,
                        byte_offset: col_offset,
                        byte_length: col_len,
                        byte_stride: None,
                        target: Some(34962),
                    });
                    attributes.insert("COLOR_0".to_string(), self.accessors.len());
                    self.accessors.push(GltfAccessor {
                        buffer_view: self.buffer_views.len() - 1,
                        byte_offset: 0,
                        component_type: 5126,
                        normalized: false,
                        count: out_color.len(),
                        accessor_type: "VEC4",
                        min: None,
                        max: None,
                    });
                }
            }

            gltf_primitives.push(GltfPrimitive {
                attributes,
                indices: Some(indices_accessor_idx),
                material: material_idx,
                mode: 4, // TRIANGLES
            });
        }

        if gltf_primitives.is_empty() {
            return None;
        }

        let mesh_idx = self.meshes.len();
        self.meshes.push(GltfMesh {
            name: mesh_name,
            primitives: gltf_primitives,
        });
        Some(CompiledMesh {
            mesh_idx,
            dequant: pos_dequant,
        })
    }

    /// Emits either a single standard node (when `instances.len() == 1` and no per-instance tint)
    /// or a compact `EXT_mesh_gpu_instancing` node storing binary `TRANSLATION`, `ROTATION`, `SCALE`
    /// (and optional normalized `UNSIGNED_BYTE` `_COLOR_0`) buffers.
    pub(crate) fn emit_gpu_instanced_node(
        &mut self,
        name: String,
        compiled: CompiledMesh,
        instances: &[(Vec3, Quat, Vec3, Option<[f32; 4]>)],
        extras: Option<Map<String, Value>>,
    ) -> Option<usize> {
        if instances.is_empty() {
            return None;
        }
        let has_tint = instances.iter().any(|(_, _, _, tint)| tint.is_some());
        if instances.len() == 1 && !has_tint {
            let (t, r, s, _) = instances[0];
            let (tf, rf, sf) = compiled.compose_trs(t, r, s);
            let node_idx = self.nodes.len();
            self.nodes.push(GltfNode {
                name,
                mesh: Some(compiled.mesh_idx),
                translation: (tf.length_squared() > 1e-12).then(|| tf.to_array()),
                rotation: (rf.angle_between(Quat::IDENTITY) > 1e-6).then(|| rf.to_array()),
                scale: ((sf - Vec3::ONE).length_squared() > 1e-12).then(|| sf.to_array()),
                extensions: None,
                extras,
            });
            return Some(node_idx);
        }

        self.used_gpu_instancing_ext = true;
        let count = instances.len();
        let mut composed: Vec<(Vec3, Quat, Vec3)> = Vec::with_capacity(count);
        let mut t_min = Vec3::splat(f32::INFINITY);
        let mut t_max = Vec3::splat(f32::NEG_INFINITY);
        let mut s_min = Vec3::splat(f32::INFINITY);
        let mut s_max = Vec3::splat(f32::NEG_INFINITY);
        for &(t, r, s, _) in instances {
            let (tf, rf, sf) = compiled.compose_trs(t, polyinvoker_geo::normalize_quat_safe(r), s);
            t_min = t_min.min(tf);
            t_max = t_max.max(tf);
            s_min = s_min.min(sf);
            s_max = s_max.max(sf);
            composed.push((tf, rf, sf));
        }

        // TRANSLATION (VEC3 FLOAT, target = None per EXT_mesh_gpu_instancing spec)
        self.align4();
        let t_off = self.bin.len();
        for &(tf, _, _) in &composed {
            for c in tf.to_array() {
                self.bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let t_len = self.bin.len() - t_off;
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: t_off,
            byte_length: t_len,
            byte_stride: None,
            target: None,
        });
        let t_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: self.buffer_views.len() - 1,
            byte_offset: 0,
            component_type: 5126, // FLOAT
            normalized: false,
            count,
            accessor_type: "VEC3",
            min: Some(t_min.to_array().to_vec()),
            max: Some(t_max.to_array().to_vec()),
        });

        // ROTATION (VEC4 normalized SHORT when quantized, else FLOAT)
        self.align4();
        let r_off = self.bin.len();
        let (r_comp, r_norm) = if self.options.quantize_mesh {
            for &(_, rf, _) in &composed {
                for c in rf.to_array() {
                    let q = (c.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    self.bin.extend_from_slice(&q.to_le_bytes());
                }
            }
            (5122u32, true)
        } else {
            for &(_, rf, _) in &composed {
                for c in rf.to_array() {
                    self.bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            (5126u32, false)
        };
        let r_len = self.bin.len() - r_off;
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: r_off,
            byte_length: r_len,
            byte_stride: None,
            target: None,
        });
        let r_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: self.buffer_views.len() - 1,
            byte_offset: 0,
            component_type: r_comp,
            normalized: r_norm,
            count,
            accessor_type: "VEC4",
            min: None,
            max: None,
        });

        // SCALE (VEC3 FLOAT)
        self.align4();
        let s_off = self.bin.len();
        for &(_, _, sf) in &composed {
            for c in sf.to_array() {
                self.bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let s_len = self.bin.len() - s_off;
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: s_off,
            byte_length: s_len,
            byte_stride: None,
            target: None,
        });
        let s_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: self.buffer_views.len() - 1,
            byte_offset: 0,
            component_type: 5126, // FLOAT
            normalized: false,
            count,
            accessor_type: "VEC3",
            min: Some(s_min.to_array().to_vec()),
            max: Some(s_max.to_array().to_vec()),
        });

        let mut ext_attrs = Map::new();
        ext_attrs.insert("TRANSLATION".to_string(), Value::from(t_acc));
        ext_attrs.insert("ROTATION".to_string(), Value::from(r_acc));
        ext_attrs.insert("SCALE".to_string(), Value::from(s_acc));

        if has_tint {
            self.align4();
            let c_off = self.bin.len();
            for &(_, _, _, tint_opt) in instances {
                let rgba = tint_opt.unwrap_or([1.0, 1.0, 1.0, 1.0]);
                let bytes = rgba.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
                self.bin.extend_from_slice(&bytes);
            }
            let c_len = self.bin.len() - c_off;
            self.buffer_views.push(GltfBufferView {
                buffer: 0,
                byte_offset: c_off,
                byte_length: c_len,
                byte_stride: None,
                target: None,
            });
            let c_acc = self.accessors.len();
            self.accessors.push(GltfAccessor {
                buffer_view: self.buffer_views.len() - 1,
                byte_offset: 0,
                component_type: 5121, // UNSIGNED_BYTE
                normalized: true,
                count,
                accessor_type: "VEC4",
                min: None,
                max: None,
            });
            ext_attrs.insert("_COLOR_0".to_string(), Value::from(c_acc));
        }

        let mut inst_ext = Map::new();
        inst_ext.insert("attributes".to_string(), Value::Object(ext_attrs));
        let mut extensions = Map::new();
        extensions.insert(
            "EXT_mesh_gpu_instancing".to_string(),
            Value::Object(inst_ext),
        );

        let node_idx = self.nodes.len();
        self.nodes.push(GltfNode {
            name,
            mesh: Some(compiled.mesh_idx),
            translation: None,
            rotation: None,
            scale: None,
            extensions: Some(extensions),
            extras,
        });
        Some(node_idx)
    }

    pub(crate) fn finalize_with_scenes(
        self,
        scenes: Vec<(Option<String>, Vec<usize>)>,
    ) -> (GltfRoot, Vec<u8>) {
        let buffers = if self.bin.is_empty() {
            Vec::new()
        } else {
            vec![GltfBuffer {
                byte_length: self.bin.len(),
                uri: None,
            }]
        };

        let mut extensions_used = Vec::new();
        let mut extensions_required = Vec::new();
        if self.used_quantization_ext {
            extensions_used.push("KHR_mesh_quantization");
            extensions_required.push("KHR_mesh_quantization");
        }
        if self.used_gpu_instancing_ext {
            extensions_used.push("EXT_mesh_gpu_instancing");
        }

        let (scene, gltf_scenes) = if scenes.is_empty() || self.nodes.is_empty() {
            (None, Vec::new())
        } else {
            (
                Some(0),
                scenes
                    .into_iter()
                    .map(|(name, nodes)| GltfScene { name, nodes })
                    .collect(),
            )
        };

        let root = GltfRoot {
            asset: GltfAsset {
                version: "2.0",
                generator: concat!("PolyInvoker v", env!("CARGO_PKG_VERSION")),
            },
            extensions_used,
            extensions_required,
            scene,
            scenes: gltf_scenes,
            nodes: self.nodes,
            materials: self.materials,
            meshes: self.meshes,
            accessors: self.accessors,
            buffer_views: self.buffer_views,
            buffers,
        };
        (root, self.bin)
    }

    pub(crate) fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    pub(crate) fn material_count(&self) -> usize {
        self.materials.len()
    }

    fn compile_point_cloud(&mut self, geo: &Geometry, extras: Option<Map<String, Value>>) {
        let positions = geo.positions();
        if positions.is_empty() {
            return;
        }
        self.align4();
        let pos_offset = self.bin.len();
        let mut p_min = positions[0];
        let mut p_max = positions[0];
        for &p in positions {
            p_min = p_min.min(p);
            p_max = p_max.max(p);
            for c in p.to_array() {
                self.bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = self.bin.len() - pos_offset;
        self.buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset: pos_offset,
            byte_length: pos_len,
            byte_stride: None,
            target: Some(34962),
        });
        let pos_acc = self.accessors.len();
        self.accessors.push(GltfAccessor {
            buffer_view: self.buffer_views.len() - 1,
            byte_offset: 0,
            component_type: 5126,
            normalized: false,
            count: positions.len(),
            accessor_type: "VEC3",
            min: Some(p_min.to_array().to_vec()),
            max: Some(p_max.to_array().to_vec()),
        });

        let mut attributes = BTreeMap::new();
        attributes.insert("POSITION".to_string(), pos_acc);
        let mesh_idx = self.meshes.len();
        self.meshes.push(GltfMesh {
            name: "polyinvoker_points".to_string(),
            primitives: vec![GltfPrimitive {
                attributes,
                indices: None,
                material: None,
                mode: 0, // POINTS
            }],
        });
        let node_idx = self.nodes.len();
        self.nodes.push(GltfNode {
            name: "polyinvoker_points".to_string(),
            mesh: Some(mesh_idx),
            translation: None,
            rotation: None,
            scale: None,
            extensions: None,
            extras,
        });
        self.scene_nodes.push(node_idx);
    }
}

fn build_gltf_payload(geo: &Geometry, options: GlbExportOptions) -> (GltfRoot, Vec<u8>) {
    let mut builder = GltfBuilder::new(options);
    let root_extras = parse_detail_extras(geo);

    type PolyBucketEntry = (Option<String>, Map<String, Value>, Vec<usize>);
    let mut poly_buckets: BTreeMap<(String, String), PolyBucketEntry> = BTreeMap::new();
    let mut instance_prims: Vec<usize> = Vec::new();
    let prim_node_names = geo
        .get_attrib(AttributeDomain::Primitive, "node_name")
        .and_then(AttributeColumn::as_strings);
    let inst_pt_node_names = geo
        .get_attrib(AttributeDomain::Point, "node_name")
        .and_then(AttributeColumn::as_strings);

    for prim_idx in 0..geo.prim_count() {
        match geo.topology.prim_kind(prim_idx) {
            PrimKind::Polygon => {
                if geo.topology.prim_vertex_range(prim_idx).len() >= 3 {
                    let extras_map = prim_extras_map(geo, prim_idx, &root_extras);
                    let extras_key = serde_json::to_string(&extras_map).unwrap_or_default();
                    let explicit_node = prim_node_names
                        .and_then(|names| names.get(prim_idx))
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    let bucket_key = (explicit_node.clone().unwrap_or_default(), extras_key);
                    poly_buckets
                        .entry(bucket_key)
                        .or_insert_with(|| (explicit_node, extras_map, Vec::new()))
                        .2
                        .push(prim_idx);
                }
            }
            PrimKind::Instance { .. } => {
                instance_prims.push(prim_idx);
            }
            PrimKind::Polyline { .. } => {}
        }
    }

    let mut used_node_names: HashMap<String, usize> = HashMap::new();
    let mut unnamed_idx = 0usize;
    for (_, (explicit_name_opt, extras_map, prim_indices)) in poly_buckets {
        let raw_mesh_name = if let Some(explicit) = explicit_name_opt {
            let count = used_node_names.entry(explicit.clone()).or_insert(0);
            let chosen = if *count == 0 {
                explicit
            } else {
                format!("{explicit}_{}", *count)
            };
            *count += 1;
            chosen
        } else {
            let chosen = if unnamed_idx == 0 {
                "polyinvoker_mesh".to_string()
            } else {
                format!("polyinvoker_mesh_{unnamed_idx}")
            };
            unnamed_idx += 1;
            chosen
        };
        let is_collider = extras_map.get("collider").and_then(Value::as_i64) == Some(1);
        let mesh_name = if is_collider {
            match options.collider_naming {
                ColliderNaming::Standard => raw_mesh_name,
                ColliderNaming::GodotConvColOnly => {
                    if raw_mesh_name.ends_with("-convcolonly") {
                        raw_mesh_name
                    } else {
                        format!("{raw_mesh_name}-convcolonly")
                    }
                }
                ColliderNaming::UnityUcx => {
                    if raw_mesh_name.starts_with("UCX_") {
                        raw_mesh_name
                    } else {
                        format!("UCX_{raw_mesh_name}")
                    }
                }
            }
        } else {
            raw_mesh_name
        };
        if let Some(compiled) = builder.compile_polygon_mesh(geo, &prim_indices, mesh_name.clone())
        {
            let (tf, _, sf) = compiled.compose_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
            let node_idx = builder.nodes.len();
            builder.nodes.push(GltfNode {
                name: mesh_name,
                mesh: Some(compiled.mesh_idx),
                translation: (tf.length_squared() > 1e-12).then(|| tf.to_array()),
                rotation: None,
                scale: ((sf - Vec3::ONE).length_squared() > 1e-12).then(|| sf.to_array()),
                extensions: None,
                extras: if extras_map.is_empty() {
                    None
                } else {
                    Some(extras_map)
                },
            });
            builder.scene_nodes.push(node_idx);
        }
    }

    if !instance_prims.is_empty() {
        let mut compiled_protos: HashMap<u32, CompiledMesh> = HashMap::new();
        if options.gpu_instancing {
            type BatchKey = (u32, String);
            type BatchVal = (
                CompiledMesh,
                Map<String, Value>,
                Vec<(Vec3, Quat, Vec3, Option<[f32; 4]>)>,
            );
            let inst_tints = geo
                .get_attrib(AttributeDomain::Point, "instance_tint")
                .and_then(AttributeColumn::as_vec4);
            let mut batches: BTreeMap<BatchKey, BatchVal> = BTreeMap::new();
            for prim_idx in instance_prims {
                let Some((asset_id, translation, rotation, scale)) = geo.instance_trs(prim_idx)
                else {
                    continue;
                };
                let inst_color = inst_tints.and_then(|ts| {
                    geo.topology
                        .prim_points(prim_idx)
                        .first()
                        .and_then(|&pt| ts.get(pt as usize))
                        .map(|c| c.to_array())
                });
                let Some(proto_geo) = geo.prototypes.get(asset_id as usize) else {
                    continue;
                };
                let compiled = if let Some(&existing) = compiled_protos.get(&asset_id) {
                    existing
                } else {
                    let all_proto_prims: Vec<usize> = (0..proto_geo.prim_count()).collect();
                    let Some(c) = builder.compile_polygon_mesh(
                        proto_geo,
                        &all_proto_prims,
                        format!("polyinvoker_proto_{asset_id}"),
                    ) else {
                        continue;
                    };
                    compiled_protos.insert(asset_id, c);
                    c
                };
                let mut inst_extras = parse_detail_extras(proto_geo);
                for (k, v) in &root_extras {
                    inst_extras.insert(k.clone(), v.clone());
                }
                let inst_extras = prim_extras_map(geo, prim_idx, &inst_extras);
                let extras_key = serde_json::to_string(&inst_extras).unwrap_or_default();
                batches
                    .entry((asset_id, extras_key))
                    .or_insert_with(|| (compiled, inst_extras, Vec::new()))
                    .2
                    .push((translation, rotation, scale, inst_color));
            }
            for ((asset_id, _), (compiled, extras_map, insts)) in batches {
                if let Some(node_idx) = builder.emit_gpu_instanced_node(
                    format!("instanced_proto_{asset_id}"),
                    compiled,
                    &insts,
                    (!extras_map.is_empty()).then_some(extras_map),
                ) {
                    builder.scene_nodes.push(node_idx);
                }
            }
        } else {
            let inst_tints = geo
                .get_attrib(AttributeDomain::Point, "instance_tint")
                .and_then(AttributeColumn::as_vec4);
            for (inst_ordinal, prim_idx) in instance_prims.into_iter().enumerate() {
                let Some((asset_id, translation, rotation, scale)) = geo.instance_trs(prim_idx)
                else {
                    continue;
                };
                let Some(proto_geo) = geo.prototypes.get(asset_id as usize) else {
                    continue;
                };

                let compiled = if let Some(&existing) = compiled_protos.get(&asset_id) {
                    existing
                } else {
                    let all_proto_prims: Vec<usize> = (0..proto_geo.prim_count()).collect();
                    let Some(c) = builder.compile_polygon_mesh(
                        proto_geo,
                        &all_proto_prims,
                        format!("polyinvoker_proto_{asset_id}"),
                    ) else {
                        continue;
                    };
                    compiled_protos.insert(asset_id, c);
                    c
                };

                let pt_idx = geo
                    .topology
                    .prim_points(prim_idx)
                    .first()
                    .copied()
                    .unwrap_or(0) as usize;
                let mut inst_extras = parse_detail_extras(proto_geo);
                for (k, v) in &root_extras {
                    inst_extras.insert(k.clone(), v.clone());
                }
                let mut inst_extras = prim_extras_map(geo, prim_idx, &inst_extras);
                if let Some(tint) = inst_tints.and_then(|ts| ts.get(pt_idx)).copied() {
                    inst_extras.insert(
                        "instance_tint".to_string(),
                        serde_json::json!(tint.to_array()),
                    );
                }

                let (tf, rf, sf) = compiled.compose_trs(translation, rotation, scale);
                let t_opt = (tf.length_squared() > 1e-12).then(|| tf.to_array());
                let r_opt = (rf.angle_between(Quat::IDENTITY) > 1e-6).then(|| rf.to_array());
                let s_opt = ((sf - Vec3::ONE).length_squared() > 1e-12).then(|| sf.to_array());

                let inst_name = prim_node_names
                    .and_then(|s| s.get(prim_idx))
                    .or_else(|| inst_pt_node_names.and_then(|s| s.get(pt_idx)))
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("instance_{asset_id}_{inst_ordinal}"));

                let node_idx = builder.nodes.len();
                builder.nodes.push(GltfNode {
                    name: inst_name,
                    mesh: Some(compiled.mesh_idx),
                    translation: t_opt,
                    rotation: r_opt,
                    scale: s_opt,
                    extensions: None,
                    extras: if inst_extras.is_empty() {
                        None
                    } else {
                        Some(inst_extras)
                    },
                });
                builder.scene_nodes.push(node_idx);
            }
        }
    }

    // Emit meshless empty GltfNodes for gameplay semantic markers (`@marker` Point attribute)
    if let Some(marker_names) = geo
        .get_attrib(AttributeDomain::Point, "marker")
        .and_then(AttributeColumn::as_strings)
    {
        let positions = geo.positions();
        let orients = geo
            .get_attrib(AttributeDomain::Point, "orient")
            .and_then(AttributeColumn::as_quat);
        let normals = geo
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(AttributeColumn::as_vec3);
        let ups = geo
            .get_attrib(AttributeDomain::Point, "up")
            .and_then(AttributeColumn::as_vec3);
        let scales = geo
            .get_attrib(AttributeDomain::Point, "scale")
            .and_then(AttributeColumn::as_vec3);
        let pscales = geo
            .get_attrib(AttributeDomain::Point, "pscale")
            .and_then(AttributeColumn::as_f32);
        let marker_extras_col = geo
            .get_attrib(AttributeDomain::Point, "marker_extras")
            .and_then(AttributeColumn::as_strings);

        for (pt_idx, raw_name) in marker_names.iter().enumerate() {
            let trimmed = raw_name.trim();
            if trimmed.is_empty() || pt_idx >= positions.len() {
                continue;
            }
            let pos = positions[pt_idx];
            let rot = if let Some(qs) = orients {
                polyinvoker_geo::normalize_quat_safe(qs[pt_idx])
            } else if let Some(ns) = normals {
                let n = ns[pt_idx].normalize_or_zero();
                if n != Vec3::ZERO {
                    let up = ups.map_or(Vec3::Y, |u| u[pt_idx]);
                    orient_from_normal_and_up(n, up)
                } else {
                    Quat::IDENTITY
                }
            } else {
                Quat::IDENTITY
            };
            let s3 = scales.map_or(Vec3::ONE, |s| s[pt_idx]);
            let ps = pscales
                .map(|p| p[pt_idx])
                .filter(|&v| v > 1e-5)
                .unwrap_or(1.0);
            let full_scale = s3 * ps;

            let mut m_extras = root_extras.clone();
            if let Some(ext_strs) = marker_extras_col
                && let Some(raw_json) = ext_strs.get(pt_idx)
                && !raw_json.trim().is_empty()
                && let Ok(parsed) = serde_json::from_str::<Map<String, Value>>(raw_json)
            {
                for (k, v) in parsed {
                    m_extras.insert(k, v);
                }
            }

            let node_idx = builder.nodes.len();
            builder.nodes.push(GltfNode {
                name: trimmed.to_string(),
                mesh: None,
                translation: (pos.length_squared() > 1e-12).then(|| pos.to_array()),
                rotation: (rot.angle_between(Quat::IDENTITY) > 1e-6).then(|| rot.to_array()),
                scale: ((full_scale - Vec3::ONE).length_squared() > 1e-12)
                    .then(|| full_scale.to_array()),
                extensions: None,
                extras: (!m_extras.is_empty()).then_some(m_extras),
            });
            builder.scene_nodes.push(node_idx);
        }
    }

    if builder.meshes.is_empty() && builder.nodes.is_empty() && !geo.positions().is_empty() {
        let extras_opt = if root_extras.is_empty() {
            None
        } else {
            Some(root_extras)
        };
        builder.compile_point_cloud(geo, extras_opt);
    }

    let scene_nodes = std::mem::take(&mut builder.scene_nodes);
    let scenes = if scene_nodes.is_empty() {
        Vec::new()
    } else {
        vec![(None, scene_nodes)]
    };
    builder.finalize_with_scenes(scenes)
}

pub(crate) fn pack_gltf_root_to_glb_bytes(
    mut root: GltfRoot,
    mut bin_chunk: Vec<u8>,
) -> Result<Vec<u8>, IoError> {
    while !bin_chunk.len().is_multiple_of(4) {
        bin_chunk.push(0x00);
    }
    if let Some(buf) = root.buffers.first_mut() {
        buf.byte_length = bin_chunk.len();
    }

    let mut json_chunk = serde_json::to_vec(&root)?;
    while !json_chunk.len().is_multiple_of(4) {
        json_chunk.push(b' ');
    }

    let has_bin = !bin_chunk.is_empty();
    let total_length = 12 + 8 + json_chunk.len() + if has_bin { 8 + bin_chunk.len() } else { 0 };

    let mut glb = Vec::with_capacity(total_length);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_length as u32).to_le_bytes());

    glb.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_chunk);

    if has_bin {
        glb.extend_from_slice(&(bin_chunk.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
        glb.extend_from_slice(&bin_chunk);
    }

    Ok(glb)
}

/// Serializes a [`Geometry`] into a binary glTF 2.0 `.glb` byte buffer using default compact core options.
pub fn to_glb_bytes(geo: &Geometry) -> Result<Vec<u8>, IoError> {
    to_glb_bytes_with_options(geo, GlbExportOptions::default())
}

/// Serializes a [`Geometry`] into a binary glTF 2.0 `.glb` byte buffer with custom [`GlbExportOptions`].
pub fn to_glb_bytes_with_options(
    geo: &Geometry,
    options: GlbExportOptions,
) -> Result<Vec<u8>, IoError> {
    if geo.has_nan_or_inf() {
        return Err(IoError::NonFiniteGeometry(
            "cannot export non-finite (NaN/Inf) geometry to .glb".to_string(),
        ));
    }
    let (root, bin_chunk) = build_gltf_payload(geo, options);
    pack_gltf_root_to_glb_bytes(root, bin_chunk)
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Serializes a [`Geometry`] into a standalone single-file `.gltf` JSON string with embedded base64 buffer.
pub fn to_gltf_json_string(geo: &Geometry) -> Result<String, IoError> {
    to_gltf_json_string_with_options(geo, GlbExportOptions::default())
}

pub fn to_gltf_json_string_with_options(
    geo: &Geometry,
    options: GlbExportOptions,
) -> Result<String, IoError> {
    if geo.has_nan_or_inf() {
        return Err(IoError::NonFiniteGeometry(
            "cannot export non-finite (NaN/Inf) geometry to .gltf".to_string(),
        ));
    }
    let (mut root, bin) = build_gltf_payload(geo, options);
    if let Some(buf) = root.buffers.first_mut() {
        let encoded = base64_encode(&bin);
        buf.uri = Some(format!("data:application/octet-stream;base64,{encoded}"));
    }
    Ok(serde_json::to_string_pretty(&root)?)
}
