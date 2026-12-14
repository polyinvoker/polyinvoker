use thiserror::Error;

use crate::attr::{AttributeDomain, AttributeType};

#[derive(Debug, Error, Clone, PartialEq)]
pub enum GeoError {
    #[error("missing required point position attribute 'P' (Vec3)")]
    MissingPositions,

    #[error("attribute '{name}' on domain {domain:?} has length {actual}, expected {expected}")]
    AttributeLengthMismatch {
        domain: AttributeDomain,
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("attribute '{name}' type mismatch: expected {expected:?}, got {actual:?}")]
    AttributeTypeMismatch {
        name: String,
        expected: AttributeType,
        actual: AttributeType,
    },

    #[error("group '{name}' on domain {domain:?} has mask length {actual}, expected {expected}")]
    GroupLengthMismatch {
        domain: AttributeDomain,
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error(
        "vertex {vertex_idx} references out-of-bounds point index {point_idx} (point_count = {point_count})"
    )]
    PointIndexOutOfBounds {
        vertex_idx: usize,
        point_idx: u32,
        point_count: usize,
    },

    #[error("invalid CSR topology: {0}")]
    InvalidTopology(String),
}
