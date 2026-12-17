use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum InspectError {
    #[error("assertion syntax error in '{expr}': {reason}")]
    AssertionSyntax { expr: String, reason: String },

    #[error("unknown metric '{metric}' in assertion '{expr}'")]
    UnknownMetric { expr: String, metric: String },

    #[error("type mismatch in assertion '{expr}': cannot compare {left} with {right}")]
    AssertionTypeMismatch {
        expr: String,
        left: String,
        right: String,
    },

    #[error("PNG encoding error: {0}")]
    Png(#[from] png::EncodingError),

    #[error("I/O error writing snapshot '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("focus group '{0}' not found or selected 0 points")]
    InvalidFocusGroup(String),

    #[error("render safety budget exceeded: {0}")]
    RenderBudgetExceeded(String),

    #[error("invalid inspection option: {0}")]
    InvalidInspectionOption(String),

    #[error("geometry construction error: {0}")]
    Geo(#[from] polyinvoker_geo::GeoError),
}
