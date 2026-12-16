use std::path::PathBuf;

use polyinvoker_geo::GeoError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error on '{path}': {source}")]
    Fs {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON serialization/parsing error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid GLB/glTF asset: {0}")]
    GlbImport(String),

    #[error("invalid Wavefront OBJ asset: {0}")]
    ObjImport(String),

    #[error("geometry validation error: {0}")]
    Geo(#[from] GeoError),

    #[error("non-finite geometry cannot be exported: {0}")]
    NonFiniteGeometry(String),

    #[error("export safety budget exceeded: {0}")]
    ExportBudgetExceeded(String),

    #[error("unsupported export file extension for '{0}' (supported: .obj, .glb, .gltf, .usda)")]
    UnsupportedFormat(PathBuf),
}
