//! Minimal zero-glue WebAssembly ABI for evaluating PolyInvoker Graph IR recipes
//! directly inside a browser or Web Worker (producing compact `.glb` bytes with optional
//! `KHR_mesh_quantization` and `EXT_mesh_gpu_instancing`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::slice;
use std::sync::Arc;

use glam::{EulerRot, Quat, Vec3};
use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_geo::Geometry;
use polyinvoker_io::{
    GlbExportOptions, PackedAssetEntry, ScenePlacement, compile_shared_scene_glb,
    to_glb_bytes_with_options,
};
use serde::Deserialize;
use serde_json::Value;

struct WasmState {
    engine: DagEngine,
    last_glb: Vec<u8>,
    last_report: Vec<u8>,
    last_error: Vec<u8>,
}

impl WasmState {
    fn new() -> Self {
        Self {
            engine: DagEngine::new(),
            last_glb: Vec::new(),
            last_report: Vec::new(),
            last_error: Vec::new(),
        }
    }
}

thread_local! {
    static STATE: RefCell<WasmState> = RefCell::new(WasmState::new());
}

fn glb_options_from_flags(flags: u32) -> GlbExportOptions {
    GlbExportOptions {
        quantize_mesh: (flags & 1) != 0,
        gpu_instancing: (flags & 2) != 0,
        ..GlbExportOptions::default()
    }
}

/// Evaluates a single Graph IR TOML/JSON string with optional JSON parameter overrides
/// and returns `(glb_bytes, report_json_bytes)`.
pub fn eval_graph_to_glb(
    engine: &DagEngine,
    recipe_str: &str,
    params_json: &str,
    flags: u32,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let trimmed = recipe_str.trim_start();
    let mut ir = if trimmed.starts_with('{') {
        GraphIr::from_json_str(recipe_str).map_err(|e| format!("parse JSON graph: {e}"))?
    } else {
        GraphIr::from_toml_str(recipe_str).map_err(|e| format!("parse TOML graph: {e}"))?
    };

    if !params_json.trim().is_empty() {
        let overrides: BTreeMap<String, Value> =
            serde_json::from_str(params_json).map_err(|e| format!("parse params JSON: {e}"))?;
        if !overrides.is_empty() {
            ir.set_params(&overrides)
                .map_err(|e| format!("apply params: {e}"))?;
        }
    }

    let eval_out = engine
        .eval_graph(&ir)
        .map_err(|e| format!("eval graph: {e}"))?;
    let glb = to_glb_bytes_with_options(&eval_out.geometry, glb_options_from_flags(flags))
        .map_err(|e| format!("export glb: {e}"))?;
    let report = serde_json::to_vec(&eval_out.report).map_err(|e| format!("encode report: {e}"))?;
    Ok((glb, report))
}

#[derive(Deserialize)]
struct WasmPackRequest {
    recipes: BTreeMap<String, String>,
    assets: Vec<WasmPackAsset>,
    placements: Vec<WasmPackPlacement>,
}

#[derive(Deserialize)]
struct WasmPackAsset {
    id: String,
    graph: String,
    #[serde(default)]
    node: Option<String>,
    #[serde(default)]
    params: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct WasmPackPlacement {
    asset: String,
    #[serde(default)]
    translate: [f32; 3],
    #[serde(default)]
    rotate_deg: [f32; 3],
    #[serde(default = "default_one")]
    scale: [f32; 3],
    #[serde(default)]
    tint: Option<[f32; 4]>,
}

fn default_one() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Evaluates an entire multi-variant scene pack in-memory inside WASM, deduplicating shared meshes
/// and prototypes across all variants and returning `(packed_glb_bytes, stats_json_bytes)`.
pub fn eval_pack_to_glb(
    engine: &DagEngine,
    request_json: &str,
    flags: u32,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let req: WasmPackRequest =
        serde_json::from_str(request_json).map_err(|e| format!("parse pack JSON: {e}"))?;

    let mut evaluated: Vec<(String, Arc<Geometry>)> = Vec::with_capacity(req.assets.len());
    for asset in &req.assets {
        let raw_recipe = req
            .recipes
            .get(&asset.graph)
            .ok_or_else(|| format!("missing recipe '{}' for asset '{}'", asset.graph, asset.id))?;
        let trimmed = raw_recipe.trim_start();
        let mut ir = if trimmed.starts_with('{') {
            GraphIr::from_json_str(raw_recipe)
                .map_err(|e| format!("parse '{}': {e}", asset.graph))?
        } else {
            GraphIr::from_toml_str(raw_recipe)
                .map_err(|e| format!("parse '{}': {e}", asset.graph))?
        };
        if !asset.params.is_empty() {
            ir.set_params(&asset.params)
                .map_err(|e| format!("params for '{}': {e}", asset.id))?;
        }
        let eval_out = if let Some(target_node) = &asset.node {
            engine
                .eval_node(&ir, target_node, &[])
                .map_err(|e| format!("eval '{}': {e}", asset.id))?
        } else {
            engine
                .eval_graph(&ir)
                .map_err(|e| format!("eval '{}': {e}", asset.id))?
        };
        evaluated.push((asset.id.clone(), eval_out.geometry));
    }

    let entries: Vec<PackedAssetEntry<'_>> = evaluated
        .iter()
        .map(|(id, g)| PackedAssetEntry {
            id: id.clone(),
            geometry: g.as_ref(),
        })
        .collect();
    let placements: Vec<ScenePlacement> = req
        .placements
        .iter()
        .map(|p| ScenePlacement {
            asset_id: p.asset.clone(),
            translation: Vec3::from_array(p.translate),
            rotation: Quat::from_euler(
                EulerRot::XYZ,
                p.rotate_deg[0].to_radians(),
                p.rotate_deg[1].to_radians(),
                p.rotate_deg[2].to_radians(),
            ),
            scale: Vec3::from_array(p.scale),
            tint: p.tint,
        })
        .collect();

    let (glb, stats) =
        compile_shared_scene_glb(&entries, &placements, glb_options_from_flags(flags))
            .map_err(|e| format!("compile shared pack glb: {e}"))?;
    let report = serde_json::to_vec(&stats).map_err(|e| format!("encode pack stats: {e}"))?;
    Ok((glb, report))
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// # Safety
/// `ptr` must have been allocated by [`polyi_alloc`] with the same `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn polyi_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len);
        }
    }
}

/// Evaluates a Graph IR UTF-8 buffer with optional JSON params buffer into the internal `.glb` buffer.
/// Returns `0` on success, `-1` on error (read `polyi_error_ptr/len`).
///
/// # Safety
/// Pointers must refer to valid UTF-8 byte ranges allocated inside WASM linear memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn polyi_eval_glb(
    recipe_ptr: *const u8,
    recipe_len: usize,
    params_ptr: *const u8,
    params_len: usize,
    flags: u32,
) -> i32 {
    let recipe_bytes = if recipe_ptr.is_null() || recipe_len == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(recipe_ptr, recipe_len) }
    };
    let params_bytes = if params_ptr.is_null() || params_len == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(params_ptr, params_len) }
    };

    let Ok(recipe_str) = std::str::from_utf8(recipe_bytes) else {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.last_error = b"recipe is not valid UTF-8".to_vec();
        });
        return -1;
    };
    let Ok(params_str) = std::str::from_utf8(params_bytes) else {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.last_error = b"params JSON is not valid UTF-8".to_vec();
        });
        return -1;
    };

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        match eval_graph_to_glb(&st.engine, recipe_str, params_str, flags) {
            Ok((glb, report)) => {
                st.last_glb = glb;
                st.last_report = report;
                st.last_error.clear();
                0
            }
            Err(err) => {
                st.last_glb.clear();
                st.last_report.clear();
                st.last_error = err.into_bytes();
                -1
            }
        }
    })
}

/// Evaluates a JSON pack payload `{ recipes, assets, placements }` into a single shared `.glb`.
///
/// # Safety
/// `req_ptr` must refer to a valid UTF-8 byte range of length `req_len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn polyi_pack_scene_glb(
    req_ptr: *const u8,
    req_len: usize,
    flags: u32,
) -> i32 {
    let req_bytes = if req_ptr.is_null() || req_len == 0 {
        &[][..]
    } else {
        unsafe { slice::from_raw_parts(req_ptr, req_len) }
    };
    let Ok(req_str) = std::str::from_utf8(req_bytes) else {
        STATE.with(|s| {
            let mut st = s.borrow_mut();
            st.last_error = b"pack request is not valid UTF-8".to_vec();
        });
        return -1;
    };

    STATE.with(|s| {
        let mut st = s.borrow_mut();
        match eval_pack_to_glb(&st.engine, req_str, flags) {
            Ok((glb, report)) => {
                st.last_glb = glb;
                st.last_report = report;
                st.last_error.clear();
                0
            }
            Err(err) => {
                st.last_glb.clear();
                st.last_report.clear();
                st.last_error = err.into_bytes();
                -1
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_result_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().last_glb.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_result_len() -> usize {
    STATE.with(|s| s.borrow().last_glb.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_report_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().last_report.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_report_len() -> usize {
    STATE.with(|s| s.borrow().last_report.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_error_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().last_error.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_error_len() -> usize {
    STATE.with(|s| s.borrow().last_error.len())
}

#[unsafe(no_mangle)]
pub extern "C" fn polyi_clear_cache() {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        st.engine = DagEngine::new();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_entry_points_eval_single_graph_and_shared_pack() {
        let engine = DagEngine::new();
        let recipe = r#"
[params]
size_x = 1.2

[nodes.b]
op = "box"
size = ["$size_x", 1.0, 1.0]

[output]
target = "b"
"#;
        let (glb, report_bytes) =
            eval_graph_to_glb(&engine, recipe, r#"{"size_x": 2.4}"#, 3).unwrap();
        assert!(glb.starts_with(b"glTF"));
        let rep: Value = serde_json::from_slice(&report_bytes).unwrap();
        assert!((rep["bounds"]["size"][0].as_f64().unwrap() - 2.4).abs() < 1e-3);

        let pack_req = serde_json::json!({
            "recipes": { "box.toml": recipe },
            "assets": [
                { "id": "b1", "graph": "box.toml", "params": { "size_x": 1.0 } },
                { "id": "b2", "graph": "box.toml", "params": { "size_x": 1.0 } }
            ],
            "placements": [
                { "asset": "b1", "translate": [0.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] },
                { "asset": "b2", "translate": [3.0, 0.0, 0.0], "rotate_deg": [0.0, 45.0, 0.0], "scale": [1.0, 1.0, 1.0] }
            ]
        });
        let (pack_glb, stats_bytes) = eval_pack_to_glb(&engine, &pack_req.to_string(), 3).unwrap();
        assert!(pack_glb.starts_with(b"glTF"));
        let stats: Value = serde_json::from_slice(&stats_bytes).unwrap();
        assert_eq!(stats["unique_meshes"], 1);
        assert_eq!(stats["deduplicated_mesh_hits"], 1);
        assert_eq!(stats["total_gpu_instances"], 2);
    }
}
