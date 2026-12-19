//! Asset importers and exporters (`.obj`, `.glb` / `.gltf`, `.usda`) for PolyInvoker `Geometry`.

pub mod error;
pub mod glb;
#[cfg(not(target_arch = "wasm32"))]
pub mod glb_import;
mod materials;
pub mod obj;
pub mod pack;
pub mod usda;
mod weld;

use std::fs;
use std::path::Path;

use polyinvoker_geo::Geometry;

pub use crate::error::IoError;
pub use crate::glb::{
    ColliderNaming, EngineTarget, GlbExportOptions, to_glb_bytes, to_glb_bytes_with_options,
    to_gltf_json_string, to_gltf_json_string_with_options,
};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::glb_import::{
    GlbImportOptions, import_glb_bytes, import_glb_bytes_with_options, import_glb_file,
    import_glb_file_with_options,
};
pub use crate::obj::{
    import_obj_file, import_obj_file_auto_weld, import_obj_file_with_weld, import_obj_str,
    import_obj_str_with_auto_weld, import_obj_str_with_weld, to_obj_string, try_to_obj_string,
};
pub use crate::pack::{
    PackedAssetEntry, ScenePlacement, SharedPackStats, compile_shared_scene_glb,
};
pub use crate::usda::to_usda_string;

/// Imports a mesh file (`.glb`, `.gltf`, or `.obj`) from `path` into a [`Geometry`]
/// using the default `1e-5` m vertex welding tolerance.
#[cfg(not(target_arch = "wasm32"))]
pub fn import_mesh_file(path: impl AsRef<Path>) -> Result<Geometry, IoError> {
    import_mesh_file_with_weld(path, 1e-5)
}

/// Imports a mesh file (`.glb`, `.gltf`, or `.obj`) from `path` into a [`Geometry`]
/// with an explicit seam-welding tolerance in meters (`<= 0.0` disables welding).
#[cfg(not(target_arch = "wasm32"))]
pub fn import_mesh_file_with_weld(
    path: impl AsRef<Path>,
    weld_distance: f32,
) -> Result<Geometry, IoError> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" | "gltf" => import_glb_file(p, weld_distance),
        "obj" => import_obj_file_with_weld(p, weld_distance),
        _ => Err(IoError::UnsupportedFormat(p.to_path_buf())),
    }
}

/// Imports a mesh file (`.glb`, `.gltf`, or `.obj`) from `path` into a [`Geometry`],
/// deriving seam-welding tolerance from the raw vertex AABB diagonal before welding.
#[cfg(not(target_arch = "wasm32"))]
pub fn import_mesh_file_auto_weld(path: impl AsRef<Path>) -> Result<Geometry, IoError> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" | "gltf" => import_glb_file_with_options(
            p,
            &GlbImportOptions {
                auto_weld: true,
                ..Default::default()
            },
        ),
        "obj" => import_obj_file_auto_weld(p),
        _ => Err(IoError::UnsupportedFormat(p.to_path_buf())),
    }
}

/// Supported export formats inferred from file extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Obj,
    Glb,
    Gltf,
    Usda,
}

impl ExportFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "obj" => Some(Self::Obj),
            "glb" => Some(Self::Glb),
            "gltf" => Some(Self::Gltf),
            "usda" => Some(Self::Usda),
            _ => None,
        }
    }
}

/// Exports `geo` to `path`, inferring `.obj`, `.glb`, `.gltf`, or `.usda` from the file extension.
pub fn export_geometry(geo: &Geometry, path: impl AsRef<Path>) -> Result<ExportFormat, IoError> {
    export_geometry_with_options(geo, path, GlbExportOptions::default())
}

/// Exports `geo` to `path` with explicit [`GlbExportOptions`] (e.g. `KHR_mesh_quantization`).
pub fn export_geometry_with_options(
    geo: &Geometry,
    path: impl AsRef<Path>,
    glb_options: GlbExportOptions,
) -> Result<ExportFormat, IoError> {
    let path = path.as_ref();
    let format = ExportFormat::from_path(path)
        .ok_or_else(|| IoError::UnsupportedFormat(path.to_path_buf()))?;

    let bytes = match format {
        ExportFormat::Obj => try_to_obj_string(geo)?.into_bytes(),
        ExportFormat::Glb => to_glb_bytes_with_options(geo, glb_options)?,
        ExportFormat::Gltf => to_gltf_json_string_with_options(geo, glb_options)?.into_bytes(),
        ExportFormat::Usda => {
            if geo.has_nan_or_inf() {
                return Err(IoError::NonFiniteGeometry(
                    "cannot export non-finite (NaN/Inf) geometry to .usda".to_string(),
                ));
            }
            to_usda_string(geo).into_bytes()
        }
    };

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| IoError::Fs {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    fs::write(path, bytes).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })?;

    Ok(format)
}
