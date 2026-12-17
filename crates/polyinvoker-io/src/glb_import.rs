use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Component, Path};

pub const MAX_GLB_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GLB_TOTAL_DECODED_BYTES: usize = 512 * 1024 * 1024;
const MAX_GLB_ACCESSOR_COUNT: usize = 2_000_000;
const MAX_GLB_NODE_DEPTH: usize = 128;
const MAX_GLB_NODE_VISITS: usize = 200_000;
const MAX_GLB_IMPORT_POINTS: usize = 2_000_000;
const MAX_GLB_IMPORT_TRIS: usize = 2_000_000;
const MAX_GLB_EXTRA_KEYS: usize = 128;

use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use polyinvoker_geo::{Aabb, AttributeColumn, AttributeDomain, Geometry};
use serde::Deserialize;
use serde_json::Value;

use crate::error::IoError;

/// Configuration options for binary `.glb` import, including node/material/spatial filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbImportOptions {
    /// Seam welding tolerance in meters within each imported mesh node (`<= 0.0` disables welding).
    pub weld_distance: f32,
    /// When non-empty, only nodes whose name starts with any prefix here are imported.
    pub node_prefixes: Vec<String>,
    /// Any node whose name starts with any prefix here is skipped.
    pub exclude_prefixes: Vec<String>,
    /// When non-empty, only primitives matching these material slot names (case-insensitive) are imported.
    pub material_filter: Vec<String>,
    /// Optional world-space AABB clip (`min`, `max`): skips geometry outside this box.
    pub bounds_clip: Option<(Vec3, Vec3)>,
}

impl Default for GlbImportOptions {
    fn default() -> Self {
        Self {
            weld_distance: 1e-5,
            node_prefixes: Vec::new(),
            exclude_prefixes: Vec::new(),
            material_filter: Vec::new(),
            bounds_clip: None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct InGltfRoot {
    #[serde(default)]
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<InScene>,
    #[serde(default)]
    nodes: Vec<InNode>,
    #[serde(default)]
    meshes: Vec<InMesh>,
    #[serde(default)]
    materials: Vec<InMaterial>,
    #[serde(default)]
    accessors: Vec<InAccessor>,
    #[serde(default, rename = "bufferViews")]
    buffer_views: Vec<InBufferView>,
    #[serde(default)]
    buffers: Vec<InBuffer>,
}

#[derive(Debug, Deserialize)]
struct InBuffer {
    #[serde(default, rename = "byteLength")]
    byte_length: usize,
    #[serde(default)]
    uri: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InScene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct InNode {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    #[serde(default)]
    matrix: Option<[f32; 16]>,
    #[serde(default)]
    translation: Option<[f32; 3]>,
    #[serde(default)]
    rotation: Option<[f32; 4]>,
    #[serde(default)]
    scale: Option<[f32; 3]>,
    #[serde(default)]
    extensions: Option<Value>,
    #[serde(default)]
    extras: Option<Value>,
}

impl InNode {
    fn local_transform(&self) -> Result<Mat4, IoError> {
        if let Some(m) = self.matrix {
            if m.iter().any(|v| !v.is_finite()) {
                return Err(IoError::GlbImport(
                    "glTF node matrix contains non-finite values".to_string(),
                ));
            }
            Ok(Mat4::from_cols_array(&m))
        } else {
            let t = self.translation.map_or(Vec3::ZERO, Vec3::from_array);
            let s = self.scale.map_or(Vec3::ONE, Vec3::from_array);
            if !t.is_finite() || !s.is_finite() {
                return Err(IoError::GlbImport(
                    "glTF node translation/scale contains non-finite values".to_string(),
                ));
            }
            let r = match self.rotation {
                Some(q) => {
                    if q.iter().any(|v| !v.is_finite()) {
                        return Err(IoError::GlbImport(
                            "glTF node rotation contains non-finite values".to_string(),
                        ));
                    }
                    polyinvoker_geo::normalize_quat_safe(Quat::from_array(q))
                }
                None => Quat::IDENTITY,
            };
            let mat = Mat4::from_scale_rotation_translation(s, r, t);
            if !mat.is_finite() {
                return Err(IoError::GlbImport(
                    "glTF node local transform overflowed to non-finite matrix".to_string(),
                ));
            }
            Ok(mat)
        }
    }
}

#[derive(Debug, Deserialize)]
struct InMesh {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    primitives: Vec<InPrimitive>,
}

#[derive(Debug, Deserialize)]
struct InPrimitive {
    #[serde(default)]
    attributes: BTreeMap<String, usize>,
    #[serde(default)]
    indices: Option<usize>,
    #[serde(default)]
    material: Option<usize>,
    #[serde(default = "default_triangles_mode")]
    mode: u32,
}

fn default_triangles_mode() -> u32 {
    4
}

#[derive(Debug, Deserialize)]
struct InMaterial {
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InAccessor {
    #[serde(default, rename = "bufferView")]
    buffer_view: Option<usize>,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: String,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    sparse: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct InBufferView {
    #[serde(default)]
    buffer: Option<usize>,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(default, rename = "byteStride")]
    byte_stride: Option<usize>,
    #[serde(default)]
    extensions: Option<InBufferViewExtensions>,
}

#[derive(Debug, Deserialize)]
struct InBufferViewExtensions {
    #[serde(default, rename = "EXT_meshopt_compression")]
    ext_meshopt_compression: Option<ExtMeshoptCompression>,
}

#[derive(Debug, Deserialize)]
struct ExtMeshoptCompression {
    #[serde(default)]
    buffer: usize,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(rename = "byteStride")]
    byte_stride: usize,
    count: usize,
    mode: String,
    #[serde(default)]
    filter: Option<String>,
}

#[derive(Clone, Copy)]
enum ViewBacking {
    RawBuffer(usize),
    Decoded(usize),
}

struct BufferViewCache<'a> {
    root: &'a InGltfRoot,
    buffers: Vec<Cow<'a, [u8]>>,
    decoded: HashMap<usize, Vec<u8>>,
    total_decoded_bytes: usize,
}

impl<'a> BufferViewCache<'a> {
    fn new(
        root: &'a InGltfRoot,
        buffers: Vec<Cow<'a, [u8]>>,
        initial_decoded_bytes: usize,
    ) -> Self {
        Self {
            root,
            buffers,
            decoded: HashMap::new(),
            total_decoded_bytes: initial_decoded_bytes,
        }
    }

    fn ensure_view(
        &mut self,
        bv_idx: usize,
    ) -> Result<(Option<usize>, usize, usize, ViewBacking), IoError> {
        let bv = self.root.buffer_views.get(bv_idx).ok_or_else(|| {
            IoError::GlbImport(format!("bufferView index {bv_idx} out of bounds"))
        })?;
        if bv.byte_stride == Some(0) {
            return Err(IoError::GlbImport(format!(
                "bufferView {bv_idx} has invalid zero byteStride"
            )));
        }
        if let Some(ext) = bv
            .extensions
            .as_ref()
            .and_then(|e| e.ext_meshopt_compression.as_ref())
        {
            if !self.decoded.contains_key(&bv_idx) {
                let src_buf = self
                    .buffers
                    .get(ext.buffer)
                    .ok_or_else(|| {
                        IoError::GlbImport(format!(
                            "EXT_meshopt_compression buffer {} out of bounds",
                            ext.buffer
                        ))
                    })?
                    .as_ref();
                let remaining =
                    MAX_GLB_TOTAL_DECODED_BYTES.saturating_sub(self.total_decoded_bytes);
                let decoded_bytes = decode_meshopt_buffer_view(ext, src_buf, remaining)?;
                self.total_decoded_bytes = self
                    .total_decoded_bytes
                    .checked_add(decoded_bytes.len())
                    .filter(|&tot| tot <= MAX_GLB_TOTAL_DECODED_BYTES)
                    .ok_or_else(|| {
                        IoError::GlbImport(format!(
                            "total decoded EXT_meshopt_compression bytes exceed safety limit ({MAX_GLB_TOTAL_DECODED_BYTES} bytes)"
                        ))
                    })?;
                self.decoded.insert(bv_idx, decoded_bytes);
            }
            let decoded_len = self.decoded[&bv_idx].len();
            let stride = bv.byte_stride.or(Some(ext.byte_stride));
            if stride == Some(0) {
                return Err(IoError::GlbImport(format!(
                    "bufferView {bv_idx} has zero stride after meshopt decode"
                )));
            }
            return Ok((stride, 0, decoded_len, ViewBacking::Decoded(bv_idx)));
        }

        let buf_idx = bv.buffer.unwrap_or(0);
        let raw_buf = self.buffers.get(buf_idx).ok_or_else(|| {
            IoError::GlbImport(format!(
                "bufferView {bv_idx} references missing buffer {buf_idx}"
            ))
        })?;
        let end = bv.byte_offset.checked_add(bv.byte_length).ok_or_else(|| {
            IoError::GlbImport(format!("bufferView {bv_idx} byteOffset overflow"))
        })?;
        if end > raw_buf.len() {
            return Err(IoError::GlbImport(format!(
                "bufferView {bv_idx} exceeds buffer {buf_idx} length"
            )));
        }
        Ok((
            bv.byte_stride,
            bv.byte_offset,
            bv.byte_length,
            ViewBacking::RawBuffer(buf_idx),
        ))
    }

    fn view_slice(&self, backing: ViewBacking) -> &[u8] {
        match backing {
            ViewBacking::Decoded(bv_idx) => &self.decoded[&bv_idx],
            ViewBacking::RawBuffer(buf_idx) => self.buffers[buf_idx].as_ref(),
        }
    }
}

fn decode_meshopt_buffer_view(
    ext: &ExtMeshoptCompression,
    bin: &[u8],
    max_total_remaining: usize,
) -> Result<Vec<u8>, IoError> {
    let end = ext
        .byte_offset
        .checked_add(ext.byte_length)
        .ok_or_else(|| {
            IoError::GlbImport("EXT_meshopt_compression byteOffset overflow".to_string())
        })?;
    if end > bin.len() {
        return Err(IoError::GlbImport(
            "EXT_meshopt_compression compressed slice exceeds GLB BIN chunk".to_string(),
        ));
    }
    let out_len = ext.count.checked_mul(ext.byte_stride).ok_or_else(|| {
        IoError::GlbImport("EXT_meshopt_compression uncompressed size overflow".to_string())
    })?;
    if out_len > 512 * 1024 * 1024 || out_len > max_total_remaining {
        return Err(IoError::GlbImport(format!(
            "EXT_meshopt_compression buffer exceeds safety budget ({out_len} bytes, remaining cumulative budget {max_total_remaining} bytes)"
        )));
    }

    let src = &bin[ext.byte_offset..end];
    match ext.mode.as_str() {
        "ATTRIBUTES" => {
            if ext.byte_stride == 0 {
                return Err(IoError::GlbImport(
                    "EXT_meshopt_compression ATTRIBUTES byteStride must be > 0".to_string(),
                ));
            }
            let mut out = vec![0u8; out_len];
            meshoptimizer::decode_vertex_buffer(
                &mut out,
                ext.count,
                ext.byte_stride,
                src,
                src.len(),
            )
            .map_err(|e| IoError::GlbImport(format!("meshopt vertex decode failed: {e:?}")))?;

            match ext.filter.as_deref().unwrap_or("NONE") {
                "" | "NONE" => {}
                "OCTAHEDRAL" => {
                    meshoptimizer::decode_filter_oct(&mut out, ext.count, ext.byte_stride)
                        .map_err(|e| {
                            IoError::GlbImport(format!("meshopt OCTAHEDRAL filter failed: {e:?}"))
                        })?;
                }
                "QUATERNION" => {
                    meshoptimizer::decode_filter_quat(&mut out, ext.count, ext.byte_stride)
                        .map_err(|e| {
                            IoError::GlbImport(format!("meshopt QUATERNION filter failed: {e:?}"))
                        })?;
                }
                "EXPONENTIAL" => {
                    meshoptimizer::decode_filter_exp(&mut out, ext.count, ext.byte_stride)
                        .map_err(|e| {
                            IoError::GlbImport(format!("meshopt EXPONENTIAL filter failed: {e:?}"))
                        })?;
                }
                "COLOR" => {
                    meshoptimizer::decode_filter_color(&mut out, ext.count, ext.byte_stride)
                        .map_err(|e| {
                            IoError::GlbImport(format!("meshopt COLOR filter failed: {e:?}"))
                        })?;
                }
                other => {
                    return Err(IoError::GlbImport(format!(
                        "unsupported EXT_meshopt_compression filter '{other}'"
                    )));
                }
            }
            Ok(out)
        }
        "TRIANGLES" => match ext.byte_stride {
            2 => {
                let mut idxs = vec![0u16; ext.count];
                meshoptimizer::decode_index_buffer(&mut idxs, ext.count, src, src.len()).map_err(
                    |e| IoError::GlbImport(format!("meshopt index16 decode failed: {e:?}")),
                )?;
                let mut out = Vec::with_capacity(out_len);
                for v in idxs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            4 => {
                let mut idxs = vec![0u32; ext.count];
                meshoptimizer::decode_index_buffer(&mut idxs, ext.count, src, src.len()).map_err(
                    |e| IoError::GlbImport(format!("meshopt index32 decode failed: {e:?}")),
                )?;
                let mut out = Vec::with_capacity(out_len);
                for v in idxs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            other => Err(IoError::GlbImport(format!(
                "EXT_meshopt_compression TRIANGLES unsupported byteStride {other}"
            ))),
        },
        "INDICES" => match ext.byte_stride {
            2 => {
                let mut idxs = vec![0u16; ext.count];
                meshoptimizer::decode_index_sequence(&mut idxs, ext.count, src, src.len())
                    .map_err(|e| {
                        IoError::GlbImport(format!("meshopt seq16 decode failed: {e:?}"))
                    })?;
                let mut out = Vec::with_capacity(out_len);
                for v in idxs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            4 => {
                let mut idxs = vec![0u32; ext.count];
                meshoptimizer::decode_index_sequence(&mut idxs, ext.count, src, src.len())
                    .map_err(|e| {
                        IoError::GlbImport(format!("meshopt seq32 decode failed: {e:?}"))
                    })?;
                let mut out = Vec::with_capacity(out_len);
                for v in idxs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            other => Err(IoError::GlbImport(format!(
                "EXT_meshopt_compression INDICES unsupported byteStride {other}"
            ))),
        },
        other => Err(IoError::GlbImport(format!(
            "unsupported EXT_meshopt_compression mode '{other}'"
        ))),
    }
}

fn component_byte_size(component_type: u32) -> Result<usize, IoError> {
    match component_type {
        5120 | 5121 => Ok(1), // BYTE / UNSIGNED_BYTE
        5122 | 5123 => Ok(2), // SHORT / UNSIGNED_SHORT
        5125 | 5126 => Ok(4), // UNSIGNED_INT / FLOAT
        other => Err(IoError::GlbImport(format!(
            "unsupported glTF accessor componentType {other}"
        ))),
    }
}

fn type_num_components(accessor_type: &str) -> Result<usize, IoError> {
    match accessor_type {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        other => Err(IoError::GlbImport(format!(
            "unsupported glTF accessor type '{other}'"
        ))),
    }
}

fn decode_component_f32(bytes: &[u8], component_type: u32, normalized: bool) -> f32 {
    match component_type {
        5126 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        5120 => {
            let v = bytes[0] as i8;
            if normalized {
                (v as f32 / 127.0).max(-1.0)
            } else {
                v as f32
            }
        }
        5121 => {
            let v = bytes[0];
            if normalized {
                v as f32 / 255.0
            } else {
                v as f32
            }
        }
        5122 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]);
            if normalized {
                (v as f32 / 32767.0).max(-1.0)
            } else {
                v as f32
            }
        }
        5123 => {
            let v = u16::from_le_bytes([bytes[0], bytes[1]]);
            if normalized {
                v as f32 / 65535.0
            } else {
                v as f32
            }
        }
        5125 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        _ => 0.0,
    }
}

fn checked_accessor_span(
    acc_idx: usize,
    count: usize,
    acc_byte_offset: usize,
    stride: usize,
    elem_size: usize,
    bv_len: usize,
) -> Result<(), IoError> {
    if count > MAX_GLB_ACCESSOR_COUNT {
        return Err(IoError::GlbImport(format!(
            "accessor {acc_idx} count ({count}) exceeds safety limit ({MAX_GLB_ACCESSOR_COUNT})"
        )));
    }
    if stride < elem_size {
        return Err(IoError::GlbImport(format!(
            "accessor {acc_idx} bufferView stride ({stride}) is smaller than element size ({elem_size})"
        )));
    }
    if count == 0 {
        return Ok(());
    }
    let last_off = (count - 1)
        .checked_mul(stride)
        .and_then(|s| s.checked_add(elem_size))
        .and_then(|s| acc_byte_offset.checked_add(s))
        .ok_or_else(|| IoError::GlbImport(format!("accessor {acc_idx} byte range overflow")))?;
    if last_off > bv_len {
        return Err(IoError::GlbImport(format!(
            "accessor {acc_idx} exceeds bufferView bounds ({last_off} > {bv_len})"
        )));
    }
    Ok(())
}

fn read_accessor_floats<const N: usize>(
    root: &InGltfRoot,
    cache: &mut BufferViewCache<'_>,
    acc_idx: usize,
) -> Result<Vec<[f32; N]>, IoError> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| IoError::GlbImport(format!("accessor index {acc_idx} out of bounds")))?;
    if acc.sparse.is_some() {
        return Err(IoError::GlbImport(format!(
            "accessor {acc_idx} uses unsupported glTF sparse accessor"
        )));
    }
    if acc.count > MAX_GLB_ACCESSOR_COUNT {
        return Err(IoError::GlbImport(format!(
            "accessor {acc_idx} count ({}) exceeds safety limit ({MAX_GLB_ACCESSOR_COUNT})",
            acc.count
        )));
    }
    let comps = type_num_components(&acc.accessor_type)?;
    if comps < N {
        return Err(IoError::GlbImport(format!(
            "accessor {acc_idx} has {comps} components, expected at least {N}"
        )));
    }
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(vec![[0.0; N]; acc.count]);
    };
    let (bv_stride, bv_off, bv_len, backing) = cache.ensure_view(bv_idx)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let elem_size = comp_size
        .checked_mul(comps)
        .ok_or_else(|| IoError::GlbImport(format!("accessor {acc_idx} element size overflow")))?;
    let stride = bv_stride.unwrap_or(elem_size);
    checked_accessor_span(
        acc_idx,
        acc.count,
        acc.byte_offset,
        stride,
        elem_size,
        bv_len,
    )?;
    let base = bv_off
        .checked_add(acc.byte_offset)
        .ok_or_else(|| IoError::GlbImport(format!("accessor {acc_idx} base offset overflow")))?;
    let slice = cache.view_slice(backing);

    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let start = base + i * stride;
        let mut arr = [0.0f32; N];
        for (c, slot) in arr.iter_mut().enumerate() {
            let c_start = start + c * comp_size;
            *slot = decode_component_f32(
                &slice[c_start..(c_start + comp_size)],
                acc.component_type,
                acc.normalized,
            );
        }
        out.push(arr);
    }
    Ok(out)
}

fn read_accessor_colors(
    root: &InGltfRoot,
    cache: &mut BufferViewCache<'_>,
    acc_idx: usize,
) -> Result<Vec<Vec4>, IoError> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| IoError::GlbImport(format!("accessor index {acc_idx} out of bounds")))?;
    if acc.sparse.is_some() {
        return Err(IoError::GlbImport(format!(
            "COLOR_0 accessor {acc_idx} uses unsupported glTF sparse accessor"
        )));
    }
    if acc.count > MAX_GLB_ACCESSOR_COUNT {
        return Err(IoError::GlbImport(format!(
            "COLOR_0 accessor {acc_idx} count ({}) exceeds safety limit ({MAX_GLB_ACCESSOR_COUNT})",
            acc.count
        )));
    }
    let comps = type_num_components(&acc.accessor_type)?;
    // Per glTF 2.0 spec, integer COLOR_0 accessors (UNSIGNED_BYTE / UNSIGNED_SHORT) are always normalized.
    let norm = acc.normalized || acc.component_type == 5121 || acc.component_type == 5123;
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(vec![Vec4::ZERO; acc.count]);
    };
    let (bv_stride, bv_off, bv_len, backing) = cache.ensure_view(bv_idx)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let elem_size = comp_size
        .checked_mul(comps)
        .ok_or_else(|| IoError::GlbImport(format!("COLOR_0 accessor {acc_idx} size overflow")))?;
    let stride = bv_stride.unwrap_or(elem_size);
    checked_accessor_span(
        acc_idx,
        acc.count,
        acc.byte_offset,
        stride,
        elem_size,
        bv_len,
    )?;
    let base = bv_off
        .checked_add(acc.byte_offset)
        .ok_or_else(|| IoError::GlbImport(format!("COLOR_0 accessor {acc_idx} offset overflow")))?;
    let slice = cache.view_slice(backing);

    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let start = base + i * stride;
        let mut c = [0.0f32; 4];
        for (k, slot) in c.iter_mut().enumerate().take(comps.min(4)) {
            let c_start = start + k * comp_size;
            *slot = decode_component_f32(
                &slice[c_start..(c_start + comp_size)],
                acc.component_type,
                norm,
            );
        }
        out.push(Vec4::from_array(c));
    }
    Ok(out)
}

fn read_accessor_indices(
    root: &InGltfRoot,
    cache: &mut BufferViewCache<'_>,
    acc_idx: usize,
) -> Result<Vec<u32>, IoError> {
    let acc = root
        .accessors
        .get(acc_idx)
        .ok_or_else(|| IoError::GlbImport(format!("accessor index {acc_idx} out of bounds")))?;
    if acc.sparse.is_some() {
        return Err(IoError::GlbImport(format!(
            "index accessor {acc_idx} uses unsupported glTF sparse accessor"
        )));
    }
    if acc.count > MAX_GLB_ACCESSOR_COUNT {
        return Err(IoError::GlbImport(format!(
            "index accessor {acc_idx} count ({}) exceeds safety limit ({MAX_GLB_ACCESSOR_COUNT})",
            acc.count
        )));
    }
    if acc.accessor_type != "SCALAR" {
        return Err(IoError::GlbImport(format!(
            "index accessor {acc_idx} must have type 'SCALAR', got '{}'",
            acc.accessor_type
        )));
    }
    let Some(bv_idx) = acc.buffer_view else {
        return Ok((0..acc.count as u32).collect());
    };
    let (bv_stride, bv_off, bv_len, backing) = cache.ensure_view(bv_idx)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let stride = bv_stride.unwrap_or(comp_size);
    checked_accessor_span(
        acc_idx,
        acc.count,
        acc.byte_offset,
        stride,
        comp_size,
        bv_len,
    )?;
    let base = bv_off
        .checked_add(acc.byte_offset)
        .ok_or_else(|| IoError::GlbImport(format!("index accessor {acc_idx} offset overflow")))?;
    let slice = cache.view_slice(backing);

    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let start = base + i * stride;
        let val = match acc.component_type {
            5121 => slice[start] as u32,
            5123 => u16::from_le_bytes([slice[start], slice[start + 1]]) as u32,
            5125 => u32::from_le_bytes([
                slice[start],
                slice[start + 1],
                slice[start + 2],
                slice[start + 3],
            ]),
            other => {
                return Err(IoError::GlbImport(format!(
                    "unsupported index componentType {other}"
                )));
            }
        };
        out.push(val);
    }
    Ok(out)
}

/// Imports a glTF 2.0 `.glb` or `.gltf` file from disk into a PolyInvoker [`Geometry`].
pub fn import_glb_file(path: impl AsRef<Path>, weld_distance: f32) -> Result<Geometry, IoError> {
    import_glb_file_with_options(
        path,
        &GlbImportOptions {
            weld_distance,
            ..Default::default()
        },
    )
}

pub fn import_glb_file_with_options(
    path: impl AsRef<Path>,
    options: &GlbImportOptions,
) -> Result<Geometry, IoError> {
    let path = path.as_ref();
    let meta = fs::metadata(path).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.len() > MAX_GLB_FILE_BYTES {
        return Err(IoError::GlbImport(format!(
            "glTF/GLB file size ({} bytes) exceeds safety limit ({MAX_GLB_FILE_BYTES} bytes)",
            meta.len()
        )));
    }
    let bytes = fs::read(path).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })?;
    import_gltf_or_glb_bytes(&bytes, Some(path), options)
}

pub fn import_glb_bytes(bytes: &[u8], weld_distance: f32) -> Result<Geometry, IoError> {
    import_glb_bytes_with_options(
        bytes,
        &GlbImportOptions {
            weld_distance,
            ..Default::default()
        },
    )
}

fn decode_base64_data_uri(uri: &str, max_bytes: usize) -> Result<Vec<u8>, IoError> {
    let (_, b64) = uri.split_once(";base64,").ok_or_else(|| {
        IoError::GlbImport("unsupported data: URI in glTF buffer (expected ';base64,')".to_string())
    })?;
    let mut out = Vec::new();
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut pad = 0usize;
    let mut finished = false;

    for raw_b in b64.bytes() {
        if raw_b.is_ascii_whitespace() {
            continue;
        }
        if finished {
            return Err(IoError::GlbImport(
                "unexpected base64 data after '=' padding".to_string(),
            ));
        }
        let val = match raw_b {
            b'A'..=b'Z' => raw_b - b'A',
            b'a'..=b'z' => raw_b - b'a' + 26,
            b'0'..=b'9' => raw_b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pad += 1;
                if pad > 2 || qlen < 2 {
                    return Err(IoError::GlbImport(
                        "invalid base64 padding in glTF data: URI".to_string(),
                    ));
                }
                0
            }
            _ => {
                return Err(IoError::GlbImport(
                    "invalid base64 character in glTF data: URI".to_string(),
                ));
            }
        };
        if pad > 0 && raw_b != b'=' {
            return Err(IoError::GlbImport(
                "unexpected base64 data after '=' padding".to_string(),
            ));
        }
        quad[qlen] = val;
        qlen += 1;
        if qlen == 4 {
            let emit = 3 - pad;
            if out.len().saturating_add(emit) > max_bytes {
                return Err(IoError::GlbImport(format!(
                    "decoded glTF data: URI exceeds safety budget ({max_bytes} bytes)"
                )));
            }
            let triple = ((quad[0] as u32) << 18)
                | ((quad[1] as u32) << 12)
                | ((quad[2] as u32) << 6)
                | (quad[3] as u32);
            out.push(((triple >> 16) & 0xFF) as u8);
            if emit >= 2 {
                out.push(((triple >> 8) & 0xFF) as u8);
            }
            if emit >= 3 {
                out.push((triple & 0xFF) as u8);
            }
            qlen = 0;
            if pad > 0 {
                finished = true;
            }
            pad = 0;
        }
    }
    if qlen != 0 {
        return Err(IoError::GlbImport(
            "truncated base64 payload in glTF data: URI".to_string(),
        ));
    }
    Ok(out)
}

fn load_same_dir_gltf_bin(
    gltf_path: &Path,
    uri: &str,
    max_remaining: usize,
) -> Result<Vec<u8>, IoError> {
    if uri.is_empty()
        || uri.contains('\0')
        || uri.contains(':')
        || uri.contains('/')
        || uri.contains('\\')
    {
        return Err(IoError::GlbImport(format!(
            "external glTF buffer URI '{uri}' rejected (only embedded data: base64 or same-directory .bin filename is allowed)"
        )));
    }
    let rel = Path::new(uri);
    let mut comps = rel.components();
    if !matches!(comps.next(), Some(Component::Normal(_))) || comps.next().is_some() {
        return Err(IoError::GlbImport(format!(
            "external glTF buffer URI '{uri}' must be a single normal filename"
        )));
    }
    let is_bin = rel
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bin"));
    if !is_bin {
        return Err(IoError::GlbImport(format!(
            "external glTF buffer URI '{uri}' must have '.bin' extension"
        )));
    }
    let parent = gltf_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canon_dir = fs::canonicalize(parent).map_err(|source| IoError::Fs {
        path: parent.to_path_buf(),
        source,
    })?;
    let cand = canon_dir.join(rel);
    let canon_bin = fs::canonicalize(&cand).map_err(|source| IoError::Fs { path: cand, source })?;
    if canon_bin.parent() != Some(canon_dir.as_path()) {
        return Err(IoError::GlbImport(format!(
            "external glTF buffer '{uri}' escapes directory of '{}'",
            gltf_path.display()
        )));
    }
    let meta = fs::metadata(&canon_bin).map_err(|source| IoError::Fs {
        path: canon_bin.clone(),
        source,
    })?;
    if !meta.is_file() {
        return Err(IoError::GlbImport(format!(
            "external glTF buffer '{uri}' is not a regular file"
        )));
    }
    if meta.len() > MAX_GLB_FILE_BYTES || (meta.len() as usize) > max_remaining {
        return Err(IoError::GlbImport(format!(
            "external glTF buffer '{uri}' ({} bytes) exceeds safety budget",
            meta.len()
        )));
    }
    fs::read(&canon_bin).map_err(|source| IoError::Fs {
        path: canon_bin,
        source,
    })
}

/// Parses binary glTF 2.0 `.glb` or JSON `.gltf` (embedded `data:` URI) bytes into a single world-space PolyInvoker [`Geometry`]
/// with optional node-prefix, material-slot, and spatial bounds filtering plus `EXT_meshopt_compression` decoding.
pub fn import_glb_bytes_with_options(
    bytes: &[u8],
    options: &GlbImportOptions,
) -> Result<Geometry, IoError> {
    import_gltf_or_glb_bytes(bytes, None, options)
}

fn import_gltf_or_glb_bytes(
    bytes: &[u8],
    source_path: Option<&Path>,
    options: &GlbImportOptions,
) -> Result<Geometry, IoError> {
    if !options.weld_distance.is_finite() {
        return Err(IoError::GlbImport(
            "weld_distance must be finite".to_string(),
        ));
    }
    if let Some((lo, hi)) = options.bounds_clip
        && (!lo.is_finite() || !hi.is_finite())
    {
        return Err(IoError::GlbImport("bounds_clip must be finite".to_string()));
    }

    let is_binary_glb = bytes.len() >= 4 && &bytes[0..4] == b"glTF";
    let first_non_ws = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());

    let (root, glb_bin_opt): (InGltfRoot, Option<&[u8]>) = if is_binary_glb {
        if bytes.len() < 20 {
            return Err(IoError::GlbImport(
                "file too short for GLB header".to_string(),
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != 2 {
            return Err(IoError::GlbImport(format!(
                "unsupported GLB version {version} (expected 2)"
            )));
        }

        let mut offset = 12usize;
        let mut json_slice: Option<&[u8]> = None;
        let mut bin_slice: Option<&[u8]> = None;

        while offset + 8 <= bytes.len() {
            let chunk_len = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            let chunk_type = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]);
            offset += 8;
            if offset
                .checked_add(chunk_len)
                .is_none_or(|end| end > bytes.len())
            {
                return Err(IoError::GlbImport(
                    "GLB chunk exceeds file size".to_string(),
                ));
            }
            let data = &bytes[offset..(offset + chunk_len)];
            offset += chunk_len;
            match chunk_type {
                0x4E4F_534A => json_slice = Some(data), // JSON
                0x004E_4942 => bin_slice = Some(data),  // BIN\0
                _ => {}
            }
        }

        let json_bytes = json_slice
            .ok_or_else(|| IoError::GlbImport("missing JSON chunk in GLB".to_string()))?;
        let parsed_root: InGltfRoot = serde_json::from_slice(json_bytes)?;
        (parsed_root, bin_slice)
    } else if first_non_ws == Some(b'{') {
        let parsed_root: InGltfRoot = serde_json::from_slice(bytes)?;
        (parsed_root, None)
    } else if bytes.len() < 20 {
        return Err(IoError::GlbImport(
            "file too short for GLB header".to_string(),
        ));
    } else {
        return Err(IoError::GlbImport(
            "invalid GLB/glTF magic (expected binary 'glTF' or JSON '{')".to_string(),
        ));
    };

    let mut resolved_buffers: Vec<Cow<'_, [u8]>> = Vec::with_capacity(root.buffers.len().max(1));
    let mut uri_decoded_bytes: usize = 0;
    if root.buffers.is_empty() {
        if let Some(bin) = glb_bin_opt {
            resolved_buffers.push(Cow::Borrowed(bin));
        }
    } else {
        for (b_idx, buf_def) in root.buffers.iter().enumerate() {
            match &buf_def.uri {
                None => {
                    if let Some(bin) = glb_bin_opt {
                        if b_idx == 0 {
                            resolved_buffers.push(Cow::Borrowed(bin));
                        } else {
                            // `EXT_meshopt_compression` fallback buffers have no URI and 0 stored bytes in GLB;
                            // any non-meshopt bufferView attempting to read >0 bytes from them fails bounds checks in `ensure_view`.
                            resolved_buffers.push(Cow::Borrowed(&[]));
                        }
                    } else {
                        return Err(IoError::GlbImport(format!(
                            "glTF buffer {b_idx} has no URI and no GLB BIN chunk"
                        )));
                    }
                }
                Some(uri) if uri.starts_with("data:") => {
                    let rem = MAX_GLB_TOTAL_DECODED_BYTES.saturating_sub(uri_decoded_bytes);
                    let decoded = decode_base64_data_uri(uri, rem)?;
                    if decoded.len() < buf_def.byte_length {
                        return Err(IoError::GlbImport(format!(
                            "decoded data: URI for buffer {b_idx} ({} bytes) shorter than byteLength ({})",
                            decoded.len(),
                            buf_def.byte_length
                        )));
                    }
                    uri_decoded_bytes = uri_decoded_bytes.saturating_add(decoded.len());
                    resolved_buffers.push(Cow::Owned(decoded));
                }
                Some(uri) => {
                    let Some(src_path) = source_path.filter(|_| glb_bin_opt.is_none()) else {
                        return Err(IoError::GlbImport(format!(
                            "external buffer URI '{uri}' rejected (only embedded data: base64 or same-directory .bin in file-based .gltf is supported)"
                        )));
                    };
                    let rem = MAX_GLB_TOTAL_DECODED_BYTES.saturating_sub(uri_decoded_bytes);
                    let data = load_same_dir_gltf_bin(src_path, uri, rem)?;
                    if data.len() < buf_def.byte_length {
                        return Err(IoError::GlbImport(format!(
                            "external buffer '{uri}' ({} bytes) shorter than byteLength ({})",
                            data.len(),
                            buf_def.byte_length
                        )));
                    }
                    uri_decoded_bytes = uri_decoded_bytes.saturating_add(data.len());
                    resolved_buffers.push(Cow::Owned(data));
                }
            }
        }
    }

    // Enforce glTF 2.0 Section 3.3 strict disjoint-tree forest invariant (`in_degree <= 1`, no cycles or multi-parent DAGs)
    let mut in_degree = vec![0u8; root.nodes.len()];
    for (p_idx, nd) in root.nodes.iter().enumerate() {
        for &c in &nd.children {
            if c >= root.nodes.len() {
                return Err(IoError::GlbImport(format!(
                    "node {p_idx} child index {c} out of bounds"
                )));
            }
            if c == p_idx {
                return Err(IoError::GlbImport(format!(
                    "self-cycle detected at glTF node {c}"
                )));
            }
            in_degree[c] = in_degree[c].saturating_add(1);
            if in_degree[c] > 1 {
                return Err(IoError::GlbImport(format!(
                    "glTF node {c} has multiple parents; glTF 2.0 requires strict disjoint trees"
                )));
            }
        }
    }

    let root_nodes: Vec<usize> = if !root.scenes.is_empty() {
        let s_idx = root.scene.unwrap_or(0);
        let scene_roots = &root
            .scenes
            .get(s_idx)
            .ok_or_else(|| IoError::GlbImport(format!("scene index {s_idx} out of bounds")))?
            .nodes;
        let mut seen_root = BTreeSet::new();
        for &r in scene_roots {
            if r >= root.nodes.len() {
                return Err(IoError::GlbImport(format!(
                    "scene root node index {r} out of bounds"
                )));
            }
            if in_degree[r] > 0 || !seen_root.insert(r) {
                return Err(IoError::GlbImport(format!(
                    "scene root node {r} is duplicated or also referenced as a child"
                )));
            }
        }
        scene_roots.clone()
    } else {
        (0..root.nodes.len())
            .filter(|&i| in_degree[i] == 0)
            .collect()
    };
    if !root.nodes.is_empty() && root_nodes.is_empty() {
        return Err(IoError::GlbImport(
            "cycle detected in glTF node hierarchy (no root nodes)".to_string(),
        ));
    }

    let mut bv_cache = BufferViewCache::new(&root, resolved_buffers, uri_decoded_bytes);

    let strip_mat_slot = |name: &str| -> String {
        let lower = name.trim().to_ascii_lowercase();
        if let Some((stem, suffix)) = lower.rsplit_once('.')
            && !suffix.is_empty()
            && suffix.chars().all(|c| c.is_ascii_digit())
        {
            return stem.to_string();
        }
        lower
    };
    let mat_whitelist: Vec<String> = options
        .material_filter
        .iter()
        .map(|s| strip_mat_slot(s))
        .filter(|s| !s.is_empty())
        .collect();
    let clip_box = options
        .bounds_clip
        .map(|(lo, hi)| Aabb::new(lo.min(hi), lo.max(hi)));

    let mut all_positions: Vec<Vec3> = Vec::new();
    let mut all_tris: Vec<[u32; 3]> = Vec::new();
    let mut all_vtx_normals: Vec<Vec3> = Vec::new();
    let mut all_vtx_uvs: Vec<Vec2> = Vec::new();
    let mut all_vtx_uv2s: Vec<Vec2> = Vec::new();
    let mut all_vtx_colors: Vec<Vec4> = Vec::new();
    let mut all_prim_materials: Vec<String> = Vec::new();
    let mut all_prim_names: Vec<String> = Vec::new();
    let mut extras_arena: Vec<BTreeMap<String, Value>> = vec![BTreeMap::new()];
    let mut all_prim_extra_ids: Vec<u32> = Vec::new();

    let mut saw_any_uv = false;
    let mut saw_any_uv2 = false;
    let mut saw_any_color = false;
    let mut imported_markers: Vec<(String, Vec3, Quat, Vec3, Option<Value>)> = Vec::new();

    struct InstanceVisit {
        node_idx: usize,
        depth: usize,
        world_mat: Mat4,
        inherited_extras: BTreeMap<String, Value>,
        ancestor_included: bool,
        ancestor_excluded: bool,
    }
    enum WalkStep {
        Enter(InstanceVisit),
        Exit(usize),
    }

    let mut stack: Vec<WalkStep> = root_nodes
        .into_iter()
        .rev()
        .map(|node_idx| {
            WalkStep::Enter(InstanceVisit {
                node_idx,
                depth: 0,
                world_mat: Mat4::IDENTITY,
                inherited_extras: BTreeMap::new(),
                ancestor_included: false,
                ancestor_excluded: false,
            })
        })
        .collect();
    let mut ancestors: BTreeSet<usize> = BTreeSet::new();
    let mut node_visits: usize = 0;

    while let Some(step) = stack.pop() {
        let visit = match step {
            WalkStep::Exit(idx) => {
                ancestors.remove(&idx);
                continue;
            }
            WalkStep::Enter(v) => v,
        };
        if visit.depth > MAX_GLB_NODE_DEPTH {
            return Err(IoError::GlbImport(format!(
                "glTF node hierarchy exceeds maximum depth ({MAX_GLB_NODE_DEPTH})"
            )));
        }
        node_visits += 1;
        if node_visits > MAX_GLB_NODE_VISITS {
            return Err(IoError::GlbImport(format!(
                "glTF node traversal exceeded safety budget ({MAX_GLB_NODE_VISITS} visits)"
            )));
        }
        let nd = root.nodes.get(visit.node_idx).ok_or_else(|| {
            IoError::GlbImport(format!("node index {} out of bounds", visit.node_idx))
        })?;
        if !ancestors.insert(visit.node_idx) {
            return Err(IoError::GlbImport(format!(
                "cycle detected at glTF node {}",
                visit.node_idx
            )));
        }
        stack.push(WalkStep::Exit(visit.node_idx));

        let world_mat = visit.world_mat * nd.local_transform()?;
        if !world_mat.is_finite() {
            return Err(IoError::GlbImport(format!(
                "world transform at glTF node {} overflowed to non-finite matrix",
                visit.node_idx
            )));
        }
        let mut node_extras = visit.inherited_extras.clone();
        if let Some(obj) = nd.extras.as_ref().and_then(|v| v.as_object()) {
            for (k, v) in obj {
                node_extras.insert(k.clone(), v.clone());
            }
        }
        if node_extras.len() > MAX_GLB_EXTRA_KEYS {
            return Err(IoError::GlbImport(format!(
                "glTF node {} extras key count ({}) exceeds safety limit ({MAX_GLB_EXTRA_KEYS})",
                visit.node_idx,
                node_extras.len()
            )));
        }

        let nd_name = nd.name.as_deref().unwrap_or("");
        let this_excluded = !options.exclude_prefixes.is_empty()
            && options
                .exclude_prefixes
                .iter()
                .any(|p| !p.is_empty() && nd_name.starts_with(p));
        let this_included = options.node_prefixes.is_empty()
            || options
                .node_prefixes
                .iter()
                .any(|p| !p.is_empty() && nd_name.starts_with(p));
        let node_excluded = visit.ancestor_excluded || this_excluded;
        let node_included = visit.ancestor_included || this_included;

        for &child_idx in nd.children.iter().rev() {
            stack.push(WalkStep::Enter(InstanceVisit {
                node_idx: child_idx,
                depth: visit.depth + 1,
                world_mat,
                inherited_extras: node_extras.clone(),
                ancestor_included: node_included,
                ancestor_excluded: node_excluded,
            }));
        }

        let Some(mesh_idx) = nd.mesh else {
            if nd.children.is_empty()
                && !node_excluded
                && node_included
                && let Some(raw_name) = &nd.name
                && !raw_name.trim().is_empty()
            {
                let trans = world_mat.w_axis.truncate();
                let col_x = world_mat.x_axis.truncate();
                let col_y = world_mat.y_axis.truncate();
                let col_z = world_mat.z_axis.truncate();
                let det3 = Mat3::from_cols(col_x, col_y, col_z).determinant();
                let (scale, rot) = if det3.is_finite() && det3.abs() > 1e-12 {
                    let (s, r, _) = world_mat.to_scale_rotation_translation();
                    (s, polyinvoker_geo::normalize_quat_safe(r))
                } else {
                    (
                        Vec3::new(col_x.length(), col_y.length(), col_z.length()),
                        Quat::IDENTITY,
                    )
                };
                if !trans.is_finite() || !scale.is_finite() {
                    return Err(IoError::GlbImport(
                        "glTF marker node has non-finite world transform".to_string(),
                    ));
                }
                let inside_clip = clip_box.is_none_or(|cb| cb.contains(trans));
                if inside_clip {
                    if all_positions.len().saturating_add(imported_markers.len())
                        >= MAX_GLB_IMPORT_POINTS
                    {
                        return Err(IoError::GlbImport(format!(
                            "imported point/marker count exceeds safety budget ({MAX_GLB_IMPORT_POINTS})"
                        )));
                    }
                    imported_markers.push((
                        raw_name.trim().to_string(),
                        trans,
                        rot,
                        scale,
                        nd.extras.clone(),
                    ));
                }
            }
            continue;
        };
        let mesh = root
            .meshes
            .get(mesh_idx)
            .ok_or_else(|| IoError::GlbImport(format!("mesh index {mesh_idx} out of bounds")))?;
        let part_name = nd
            .name
            .clone()
            .or_else(|| mesh.name.clone())
            .unwrap_or_else(|| format!("node_{}", visit.node_idx));

        let final_excluded = node_excluded
            || (!options.exclude_prefixes.is_empty()
                && options
                    .exclude_prefixes
                    .iter()
                    .any(|p| !p.is_empty() && part_name.starts_with(p)));
        let final_included = node_included
            || options.node_prefixes.is_empty()
            || options
                .node_prefixes
                .iter()
                .any(|p| !p.is_empty() && part_name.starts_with(p));
        if final_excluded || !final_included {
            continue;
        }

        let node_extra_id: u32 = if node_extras.is_empty() {
            0
        } else {
            let id = u32::try_from(extras_arena.len())
                .map_err(|_| IoError::GlbImport("glTF extras arena index overflow".to_string()))?;
            extras_arena.push(node_extras);
            id
        };

        // Expand EXT_mesh_gpu_instancing if present on this node (bounded by safety node-visit budget).
        let instance_mats: Vec<Mat4> = if let Some(ext_attrs) = nd
            .extensions
            .as_ref()
            .and_then(|e| e.get("EXT_mesh_gpu_instancing"))
            .and_then(|g| g.get("attributes"))
            .and_then(|a| a.as_object())
        {
            let trans = match ext_attrs.get("TRANSLATION").and_then(|v| v.as_u64()) {
                Some(acc) => Some(read_accessor_floats::<3>(
                    &root,
                    &mut bv_cache,
                    acc as usize,
                )?),
                None => None,
            };
            let rots = match ext_attrs.get("ROTATION").and_then(|v| v.as_u64()) {
                Some(acc) => Some(read_accessor_floats::<4>(
                    &root,
                    &mut bv_cache,
                    acc as usize,
                )?),
                None => None,
            };
            let scales = match ext_attrs.get("SCALE").and_then(|v| v.as_u64()) {
                Some(acc) => Some(read_accessor_floats::<3>(
                    &root,
                    &mut bv_cache,
                    acc as usize,
                )?),
                None => None,
            };
            let count = trans
                .as_ref()
                .map(Vec::len)
                .or_else(|| rots.as_ref().map(Vec::len))
                .or_else(|| scales.as_ref().map(Vec::len))
                .unwrap_or(0);
            if count > MAX_GLB_NODE_VISITS {
                return Err(IoError::GlbImport(format!(
                    "EXT_mesh_gpu_instancing count ({count}) exceeds safety budget ({MAX_GLB_NODE_VISITS})"
                )));
            }
            let mut mats = Vec::with_capacity(count);
            for i in 0..count {
                let t = trans
                    .as_ref()
                    .and_then(|v| v.get(i))
                    .map_or(Vec3::ZERO, |&a| Vec3::from_array(a));
                let r = rots
                    .as_ref()
                    .and_then(|v| v.get(i))
                    .map_or(Quat::IDENTITY, |&a| {
                        polyinvoker_geo::normalize_quat_safe(Quat::from_array(a))
                    });
                let s = scales
                    .as_ref()
                    .and_then(|v| v.get(i))
                    .map_or(Vec3::ONE, |&a| Vec3::from_array(a));
                let m = world_mat * Mat4::from_scale_rotation_translation(s, r, t);
                if !m.is_finite() {
                    return Err(IoError::GlbImport(
                        "EXT_mesh_gpu_instancing transform contains non-finite values".to_string(),
                    ));
                }
                mats.push(m);
            }
            mats
        } else {
            vec![world_mat]
        };

        for inst_world_mat in instance_mats {
            let linear = Mat3::from_mat4(inst_world_mat);
            let det = linear.determinant();
            let flip_winding = det < 0.0;
            let normal_mat = if det.abs() > 1e-12 {
                linear.inverse().transpose()
            } else {
                linear
            };
            let mut node_weld_grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();

            for prim in &mesh.primitives {
                if prim.mode != 4 {
                    continue; // Only import TRIANGLES surfaces into polygon mesh
                }
                let mat_name = prim
                    .material
                    .and_then(|m| root.materials.get(m))
                    .and_then(|m| m.name.clone())
                    .unwrap_or_else(|| "default".to_string());
                if !mat_whitelist.is_empty() {
                    let slot = strip_mat_slot(&mat_name);
                    if !mat_whitelist.contains(&slot) {
                        continue;
                    }
                }

                let Some(&pos_acc) = prim.attributes.get("POSITION") else {
                    continue;
                };
                let raw_pos = read_accessor_floats::<3>(&root, &mut bv_cache, pos_acc)?;
                if raw_pos.is_empty() {
                    continue;
                }
                if raw_pos
                    .iter()
                    .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
                {
                    return Err(IoError::GlbImport(
                        "POSITION accessor contains non-finite coordinates".to_string(),
                    ));
                }

                // Transform positions to world space early so `bounds_clip` skips reading unused attributes
                let world_positions: Vec<Vec3> = raw_pos
                    .iter()
                    .map(|&p| inst_world_mat.transform_point3(Vec3::from_array(p)))
                    .collect();
                if world_positions.iter().any(|wp| !wp.is_finite()) {
                    return Err(IoError::GlbImport(
                        "transformed world POSITION coordinates are non-finite".to_string(),
                    ));
                }
                if let Some(cb) = &clip_box
                    && !world_positions.iter().any(|&wp| cb.contains(wp))
                {
                    continue;
                }

                let raw_norm = match prim.attributes.get("NORMAL") {
                    Some(&acc) => {
                        let v = read_accessor_floats::<3>(&root, &mut bv_cache, acc)?;
                        if v.len() < raw_pos.len() {
                            return Err(IoError::GlbImport(format!(
                                "NORMAL accessor ({}) has fewer elements ({}) than POSITION ({})",
                                acc,
                                v.len(),
                                raw_pos.len()
                            )));
                        }
                        Some(v)
                    }
                    None => None,
                };
                let raw_uv = match prim.attributes.get("TEXCOORD_0") {
                    Some(&acc) => {
                        let v = read_accessor_floats::<2>(&root, &mut bv_cache, acc)?;
                        if v.len() < raw_pos.len() {
                            return Err(IoError::GlbImport(format!(
                                "TEXCOORD_0 accessor ({}) has fewer elements ({}) than POSITION ({})",
                                acc,
                                v.len(),
                                raw_pos.len()
                            )));
                        }
                        saw_any_uv = true;
                        Some(v)
                    }
                    None => None,
                };
                let raw_uv2 = match prim.attributes.get("TEXCOORD_1") {
                    Some(&acc) => {
                        let v = read_accessor_floats::<2>(&root, &mut bv_cache, acc)?;
                        if v.len() < raw_pos.len() {
                            return Err(IoError::GlbImport(format!(
                                "TEXCOORD_1 accessor ({}) has fewer elements ({}) than POSITION ({})",
                                acc,
                                v.len(),
                                raw_pos.len()
                            )));
                        }
                        saw_any_uv2 = true;
                        Some(v)
                    }
                    None => None,
                };
                let raw_col = match prim.attributes.get("COLOR_0") {
                    Some(&acc) => {
                        let v = read_accessor_colors(&root, &mut bv_cache, acc)?;
                        if v.len() < raw_pos.len() {
                            return Err(IoError::GlbImport(format!(
                                "COLOR_0 accessor ({}) has fewer elements ({}) than POSITION ({})",
                                acc,
                                v.len(),
                                raw_pos.len()
                            )));
                        }
                        saw_any_color = true;
                        Some(v)
                    }
                    None => None,
                };

                let indices = match prim.indices {
                    Some(idx_acc) => read_accessor_indices(&root, &mut bv_cache, idx_acc)?,
                    None => (0..raw_pos.len() as u32).collect(),
                };

                let weld_dist = options.weld_distance;
                let mut prim_point_remap: Vec<Option<u32>> = vec![None; world_positions.len()];
                let resolve_point = |rv_idx: usize,
                                     all_pos: &mut Vec<Vec3>,
                                     remap: &mut [Option<u32>],
                                     weld_grid: &mut HashMap<(i64, i64, i64), Vec<u32>>|
                 -> Result<u32, IoError> {
                    if let Some(pt) = remap[rv_idx] {
                        return Ok(pt);
                    }
                    let wp = world_positions[rv_idx];
                    let pt_idx = if weld_dist > 0.0 {
                        let dist = weld_dist.max(1e-8);
                        let dist_sq = dist * dist;
                        let inv_cell = 1.0 / dist as f64;
                        let fx = (wp.x as f64 * inv_cell).floor();
                        let fy = (wp.y as f64 * inv_cell).floor();
                        let fz = (wp.z as f64 * inv_cell).floor();
                        const CELL_LO: f64 = (i64::MIN + 2) as f64;
                        const CELL_HI: f64 = (i64::MAX - 2) as f64;
                        if !fx.is_finite()
                            || !fy.is_finite()
                            || !fz.is_finite()
                            || !(CELL_LO..=CELL_HI).contains(&fx)
                            || !(CELL_LO..=CELL_HI).contains(&fy)
                            || !(CELL_LO..=CELL_HI).contains(&fz)
                        {
                            return Err(IoError::GlbImport(
                                "coordinate magnitude exceeds weld spatial grid range".to_string(),
                            ));
                        }
                        let cx = fx as i64;
                        let cy = fy as i64;
                        let cz = fz as i64;
                        let mut found: Option<u32> = None;
                        'probe: for dx in -1..=1 {
                            for dy in -1..=1 {
                                for dz in -1..=1 {
                                    if let (Some(nx), Some(ny), Some(nz)) =
                                        (cx.checked_add(dx), cy.checked_add(dy), cz.checked_add(dz))
                                        && let Some(bucket) = weld_grid.get(&(nx, ny, nz))
                                    {
                                        for &cand_global_pt in bucket {
                                            if all_pos[cand_global_pt as usize].distance_squared(wp)
                                                <= dist_sq
                                            {
                                                found = Some(cand_global_pt);
                                                break 'probe;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(existing) = found {
                            existing
                        } else {
                            if all_pos.len().saturating_add(imported_markers.len())
                                >= MAX_GLB_IMPORT_POINTS
                            {
                                return Err(IoError::GlbImport(format!(
                                    "imported vertex count exceeds safety budget ({MAX_GLB_IMPORT_POINTS})"
                                )));
                            }
                            let new_pt = u32::try_from(all_pos.len()).map_err(|_| {
                                IoError::GlbImport("imported point count exceeds u32::MAX".into())
                            })?;
                            all_pos.push(wp);
                            weld_grid.entry((cx, cy, cz)).or_default().push(new_pt);
                            new_pt
                        }
                    } else {
                        if all_pos.len().saturating_add(imported_markers.len())
                            >= MAX_GLB_IMPORT_POINTS
                        {
                            return Err(IoError::GlbImport(format!(
                                "imported vertex count exceeds safety budget ({MAX_GLB_IMPORT_POINTS})"
                            )));
                        }
                        let new_pt = u32::try_from(all_pos.len()).map_err(|_| {
                            IoError::GlbImport("imported point count exceeds u32::MAX".into())
                        })?;
                        all_pos.push(wp);
                        new_pt
                    };
                    remap[rv_idx] = Some(pt_idx);
                    Ok(pt_idx)
                };

                for tri in indices.as_chunks::<3>().0 {
                    let (r0, r1, r2) = if flip_winding {
                        (tri[0] as usize, tri[2] as usize, tri[1] as usize)
                    } else {
                        (tri[0] as usize, tri[1] as usize, tri[2] as usize)
                    };
                    if r0 >= prim_point_remap.len()
                        || r1 >= prim_point_remap.len()
                        || r2 >= prim_point_remap.len()
                    {
                        return Err(IoError::GlbImport(
                            "triangle vertex index out of bounds".to_string(),
                        ));
                    }
                    if let Some(cb) = &clip_box {
                        let wp0 = world_positions[r0];
                        let wp1 = world_positions[r1];
                        let wp2 = world_positions[r2];
                        let centroid = (wp0 + wp1 + wp2) / 3.0;
                        if !cb.contains(centroid)
                            && !cb.contains(wp0)
                            && !cb.contains(wp1)
                            && !cb.contains(wp2)
                        {
                            continue;
                        }
                    }

                    let p0 = resolve_point(
                        r0,
                        &mut all_positions,
                        &mut prim_point_remap,
                        &mut node_weld_grid,
                    )?;
                    let p1 = resolve_point(
                        r1,
                        &mut all_positions,
                        &mut prim_point_remap,
                        &mut node_weld_grid,
                    )?;
                    let p2 = resolve_point(
                        r2,
                        &mut all_positions,
                        &mut prim_point_remap,
                        &mut node_weld_grid,
                    )?;
                    if p0 == p1 || p1 == p2 || p2 == p0 {
                        continue; // Skip collapsed degenerate triangles after welding
                    }
                    if all_tris.len() >= MAX_GLB_IMPORT_TRIS {
                        return Err(IoError::GlbImport(format!(
                            "imported triangle count exceeds safety budget ({MAX_GLB_IMPORT_TRIS})"
                        )));
                    }

                    all_tris.push([p0, p1, p2]);

                    let fallback_n = (all_positions[p1 as usize] - all_positions[p0 as usize])
                        .cross(all_positions[p2 as usize] - all_positions[p0 as usize])
                        .normalize_or_zero();

                    for rv in [r0, r1, r2] {
                        let wn = match &raw_norm {
                            Some(norms) => {
                                (normal_mat * Vec3::from_array(norms[rv])).normalize_or_zero()
                            }
                            None => fallback_n,
                        };
                        all_vtx_normals.push(if wn == Vec3::ZERO { fallback_n } else { wn });

                        let uv = match &raw_uv {
                            Some(uvs) => Vec2::new(uvs[rv][0], 1.0 - uvs[rv][1]),
                            None => Vec2::ZERO,
                        };
                        all_vtx_uvs.push(uv);

                        let uv2 = match &raw_uv2 {
                            Some(uvs) => Vec2::new(uvs[rv][0], 1.0 - uvs[rv][1]),
                            None => Vec2::ZERO,
                        };
                        all_vtx_uv2s.push(uv2);

                        let col = match &raw_col {
                            Some(cols) => cols[rv],
                            None => Vec4::ZERO,
                        };
                        all_vtx_colors.push(col);
                    }

                    all_prim_materials.push(mat_name.clone());
                    all_prim_names.push(part_name.clone());
                    all_prim_extra_ids.push(node_extra_id);
                }
            }
        }
    }

    // Spatial welding can fuse two separate watertight shells that kiss at a corner (pinch vertex)
    // or flush along a shared edge/face (4-face non-manifold edge). Use cyclic half-edge pairing
    // around non-manifold edges and split multi-fan vertices so each kissing shell stays a clean
    // 2-manifold while hard-edge seams within each shell remain watertight.
    if options.weld_distance > 0.0 && !all_tris.is_empty() {
        resolve_non_manifold_welds(&mut all_positions, &mut all_tris, imported_markers.len())?;
    }

    let mesh_pt_count = all_positions.len();
    for (_, pos, _, _, _) in &imported_markers {
        all_positions.push(*pos);
    }

    let mut geo = Geometry::from_points_and_polygons(all_positions, &all_tris)?;
    if !imported_markers.is_empty() {
        let total_pts = geo.point_count();
        let mut marker_names = vec![String::new(); total_pts];
        let mut marker_orients = vec![Quat::IDENTITY; total_pts];
        let mut marker_scales = vec![Vec3::ONE; total_pts];
        let mut marker_extras = vec![String::new(); total_pts];
        let mut saw_marker_extras = false;

        for (idx, (name, _, rot, scale, ext_opt)) in imported_markers.into_iter().enumerate() {
            let pt_idx = mesh_pt_count + idx;
            marker_names[pt_idx] = name;
            marker_orients[pt_idx] = rot;
            marker_scales[pt_idx] = scale;
            if let Some(ext) = ext_opt
                && ext.as_object().is_some_and(|m| !m.is_empty())
                && let Ok(s) = serde_json::to_string(&ext)
            {
                marker_extras[pt_idx] = s;
                saw_marker_extras = true;
            }
        }

        geo.insert_attrib(
            AttributeDomain::Point,
            "marker",
            AttributeColumn::from_strings(marker_names),
        )?;
        geo.insert_attrib(
            AttributeDomain::Point,
            "orient",
            AttributeColumn::from_quat(marker_orients),
        )?;
        geo.insert_attrib(
            AttributeDomain::Point,
            "scale",
            AttributeColumn::from_vec3(marker_scales),
        )?;
        if saw_marker_extras {
            geo.insert_attrib(
                AttributeDomain::Point,
                "marker_extras",
                AttributeColumn::from_strings(marker_extras),
            )?;
        }
    }
    if !all_vtx_normals.is_empty() {
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "N",
            AttributeColumn::from_vec3(all_vtx_normals),
        )?;
    }
    if saw_any_uv {
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(all_vtx_uvs),
        )?;
    }
    if saw_any_uv2 {
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "uv2",
            AttributeColumn::from_vec2(all_vtx_uv2s),
        )?;
    }
    if saw_any_color {
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "Cd",
            AttributeColumn::from_vec4(all_vtx_colors),
        )?;
    }
    if !all_prim_materials.is_empty() {
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(all_prim_materials),
        )?;
    }
    if !all_prim_names.is_empty() {
        geo.insert_attrib(
            AttributeDomain::Primitive,
            "name",
            AttributeColumn::from_strings(all_prim_names),
        )?;
    }

    // Generic pass-through: materialize all glTF node.extras entries as Primitive `extra_<key>` attributes
    let mut extra_keys: BTreeSet<String> = BTreeSet::new();
    for map in &extras_arena[1..] {
        for k in map.keys() {
            extra_keys.insert(k.clone());
        }
    }
    if extra_keys.len() > MAX_GLB_EXTRA_KEYS {
        return Err(IoError::GlbImport(format!(
            "total distinct glTF node.extras keys ({}) exceeds safety limit ({MAX_GLB_EXTRA_KEYS})",
            extra_keys.len()
        )));
    }
    let prim_len = geo.prim_count();
    for key in extra_keys {
        let attr_name = format!("extra_{key}");
        let mut all_int = true;
        let mut all_num = true;
        let mut all_bool = true;
        for map in &extras_arena[1..] {
            if let Some(val) = map.get(&key) {
                match val {
                    Value::Bool(_) => {
                        all_int = false;
                        all_num = false;
                    }
                    Value::Number(n) => {
                        all_bool = false;
                        if n.as_i64().is_none_or(|i| i32::try_from(i).is_err()) {
                            all_int = false;
                        }
                    }
                    _ => {
                        all_int = false;
                        all_num = false;
                        all_bool = false;
                    }
                }
            }
        }
        let col = if all_bool {
            let vals: Vec<bool> = all_prim_extra_ids
                .iter()
                .map(|&eid| {
                    extras_arena[eid as usize]
                        .get(&key)
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                })
                .collect();
            AttributeColumn::from_bool(vals)
        } else if all_int {
            let vals: Vec<i32> = all_prim_extra_ids
                .iter()
                .map(|&eid| {
                    extras_arena[eid as usize]
                        .get(&key)
                        .and_then(Value::as_i64)
                        .and_then(|v| i32::try_from(v).ok())
                        .unwrap_or(0)
                })
                .collect();
            AttributeColumn::from_i32(vals)
        } else if all_num {
            let vals: Vec<f32> = all_prim_extra_ids
                .iter()
                .map(|&eid| {
                    extras_arena[eid as usize]
                        .get(&key)
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0) as f32
                })
                .collect();
            AttributeColumn::from_f32(vals)
        } else {
            let mut vals = vec![String::new(); prim_len];
            for (idx, &eid) in all_prim_extra_ids.iter().enumerate() {
                if idx < prim_len
                    && let Some(v) = extras_arena[eid as usize].get(&key)
                {
                    vals[idx] = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                }
            }
            AttributeColumn::from_strings(vals)
        };
        geo.insert_attrib(AttributeDomain::Primitive, attr_name, col)?;
    }

    Ok(geo)
}

/// Resolves non-manifold edges and pinch vertices introduced by spatial welding when distinct
/// watertight shells kiss at a corner, edge, or coplanar face.
///
/// For any edge with `> 2` incident triangles, incident faces are sorted cyclically around the
/// edge axis so each reverse/forward half-edge pair bounding the same solid interior is linked,
/// and each vertex's incident triangles are partitioned into edge-paired manifold fans (splitting
/// points with `> 1` fan into distinct vertices at the same position).
fn resolve_non_manifold_welds(
    positions: &mut Vec<Vec3>,
    tris: &mut [[u32; 3]],
    reserved_markers: usize,
) -> Result<(), IoError> {
    let pt_count = positions.len();
    let tri_count = tris.len();
    if tri_count == 0 {
        return Ok(());
    }

    // 1. Collect all half-edges keyed by canonical undirected edge `(min(u,v), max(u,v))`.
    //    Each entry stores `(tri_idx, is_forward, opposite_pt)`.
    type EdgeHalfIncidence = (usize, bool, u32);
    let mut edge_map: HashMap<(u32, u32), Vec<EdgeHalfIncidence>> =
        HashMap::with_capacity(tri_count * 2);
    for (ti, &[p0, p1, p2]) in tris.iter().enumerate() {
        for (u, v, opp) in [(p0, p1, p2), (p1, p2, p0), (p2, p0, p1)] {
            if u < v {
                edge_map.entry((u, v)).or_default().push((ti, true, opp));
            } else if v < u {
                edge_map.entry((v, u)).or_default().push((ti, false, opp));
            }
        }
    }

    // 2. Build manifold-paired triangle adjacency per triangle edge:
    //    `paired_nbrs[ti]` lists `(other_tri, u, v)` for edges that cleanly pair two triangles
    //    belonging to the same manifold sheet/shell.
    let mut has_non_manifold_edge = false;
    let mut edge_pairs: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(edge_map.len());
    for (&(u, v), inc) in &edge_map {
        if inc.len() == 2 {
            let (t0, f0, _) = inc[0];
            let (t1, f1, _) = inc[1];
            if f0 != f1 && t0 != t1 {
                edge_pairs.push((t0, t1, u, v));
            } else {
                has_non_manifold_edge = true;
            }
        } else if inc.len() > 2 {
            has_non_manifold_edge = true;
            let pu = positions[u as usize];
            let pv = positions[v as usize];
            let axis = (pv - pu).normalize_or_zero();
            if axis == Vec3::ZERO {
                continue;
            }
            let up_ref = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let basis_x = up_ref.cross(axis).normalize_or_zero();
            let basis_y = axis.cross(basis_x).normalize_or_zero();

            // Sort cyclically around `axis` (`u -> v`):
            // - reverse half-edge (`!is_fwd`) has solid interior on the `+theta` side
            // - forward half-edge (`is_fwd`) has solid interior on the `-theta` side
            // At identical angle (coplanar kissing faces with opposing normals), `fwd` must
            // precede `rev` so each `(rev, next fwd)` pair encloses its own solid interior!
            let mut radial: Vec<(f32, bool, usize)> = Vec::with_capacity(inc.len());
            for &(ti, is_fwd, opp) in inc {
                let d = positions[opp as usize] - pu;
                let perp = d - axis * d.dot(axis);
                let ang = perp.dot(basis_y).atan2(perp.dot(basis_x));
                radial.push((ang, is_fwd, ti));
            }
            radial.sort_by(|a, b| {
                a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)) // true (fwd) before false (rev) at same angle
            });

            let m = radial.len();
            let mut used = vec![false; m];
            for i in 0..m {
                if !used[i] && !radial[i].1 {
                    let next = (i + 1) % m;
                    if !used[next] && radial[next].1 && radial[i].2 != radial[next].2 {
                        used[i] = true;
                        used[next] = true;
                        edge_pairs.push((radial[i].2, radial[next].2, u, v));
                    }
                }
            }
        }
    }

    // 3. Build per-point incident corner list `(tri_idx, corner_slot)` and union incident
    //    triangles at each point strictly along `edge_pairs`!
    let mut incident: Vec<Vec<(usize, usize)>> = vec![Vec::new(); pt_count];
    for (ti, &[p0, p1, p2]) in tris.iter().enumerate() {
        incident[p0 as usize].push((ti, 0));
        incident[p1 as usize].push((ti, 1));
        incident[p2 as usize].push((ti, 2));
    }

    // Index triangle-to-local-slot per vertex only when needed, or build per-vertex adjacency lists.
    let mut vert_links: Vec<Vec<(usize, usize)>> = vec![Vec::new(); pt_count];
    for &(ta, tb, u, v) in &edge_pairs {
        vert_links[u as usize].push((ta, tb));
        vert_links[v as usize].push((ta, tb));
    }

    let mut tri_to_local: HashMap<usize, usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut root_to_pt: HashMap<usize, u32> = HashMap::new();

    fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for pt_idx in 0..pt_count {
        let corners = &incident[pt_idx];
        if corners.len() <= 1 {
            continue;
        }
        // Fast path: if no non-manifold edges exist globally and all incident triangles form 1 fan,
        // this loop still runs in O(deg) and catches isolated pinch vertices too.
        let _ = has_non_manifold_edge;
        tri_to_local.clear();
        parent.clear();
        for (i, &(ti, _)) in corners.iter().enumerate() {
            tri_to_local.insert(ti, i);
            parent.push(i);
        }

        for &(ta, tb) in &vert_links[pt_idx] {
            if let (Some(&ia), Some(&ib)) = (tri_to_local.get(&ta), tri_to_local.get(&tb)) {
                let ra = dsu_find(&mut parent, ia);
                let rb = dsu_find(&mut parent, ib);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }

        root_to_pt.clear();
        let mut first_root = None;
        for i in 0..corners.len() {
            let r = dsu_find(&mut parent, i);
            if first_root.is_none() {
                first_root = Some(r);
                root_to_pt.insert(r, pt_idx as u32);
            } else if let std::collections::hash_map::Entry::Vacant(e) = root_to_pt.entry(r) {
                if positions.len().saturating_add(reserved_markers) >= MAX_GLB_IMPORT_POINTS {
                    return Err(IoError::GlbImport(format!(
                        "imported vertex count exceeds safety budget ({MAX_GLB_IMPORT_POINTS})"
                    )));
                }
                let new_pt = u32::try_from(positions.len()).map_err(|_| {
                    IoError::GlbImport("imported point count exceeds u32::MAX".into())
                })?;
                positions.push(positions[pt_idx]);
                e.insert(new_pt);
            }
        }

        if root_to_pt.len() > 1 {
            for (i, &(ti, slot)) in corners.iter().enumerate() {
                let r = dsu_find(&mut parent, i);
                let assigned = root_to_pt[&r];
                if assigned != pt_idx as u32 {
                    tris[ti][slot] = assigned;
                }
            }
        }
    }

    Ok(())
}
