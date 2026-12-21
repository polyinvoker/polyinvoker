//! Centralized execution safety budgets and finite-value validation helpers.

use glam::Vec3;

use crate::error::OpError;

/// Shared resource and recursion budgets protecting long-lived MCP / HTTP servers and CLI runs
/// against untrusted graphs (deep expression nesting, integer/float overflows, or OOM counts).
pub struct EvalLimits;

impl EvalLimits {
    pub const MAX_OUTPUT_POINTS: usize = 2_000_000;
    pub const MAX_OUTPUT_PRIMS: usize = 2_000_000;
    pub const MAX_EXPR_BYTES: usize = 65_536;
    pub const MAX_EXPR_TOKENS: usize = 8_192;
    pub const MAX_EXPR_DEPTH: usize = 64;
    pub const MAX_DUPLICATE_COUNT: u32 = 100_000;
    pub const MAX_COPY_INSTANCES: usize = 200_000;
    pub const MAX_VORONOI_SEEDS: usize = 4_096;
    pub const MAX_COLONIZE_ITERATIONS: u32 = 20_000;
    pub const MAX_COLONIZE_NODES: usize = 500_000;
    pub const MAX_SDF_VOXELS: usize = 16_000_000;
    pub const MAX_SCATTER_COUNT: usize = 200_000;
    pub const MAX_SCATTER_RELAX_ITERS: u32 = 32;
    pub const MIN_OCCLUSION_SAMPLES: u32 = 4;
    pub const MAX_OCCLUSION_SAMPLES: u32 = 256;
    pub const MIN_CURVE_SAMPLES: u32 = 2;
    pub const MAX_CURVE_SAMPLES: u32 = 8_192;
    pub const MAX_RESAMPLE_SEGMENTS: usize = 16_384;
    pub const MAX_EXTRUDE_DIVISIONS: u32 = 256;
    pub const MAX_SWEEP_SIDES: u32 = 512;
    pub const MAX_SWEEP_PROFILE_POINTS: usize = 2_048;
    pub const MAX_VHACD_HULLS: u32 = 64;
    pub const MAX_VHACD_VERTS_PER_HULL: u32 = 256;
    pub const MAX_NOISE_OCTAVES: u32 = 12;
    pub const MAX_FOR_EACH_PIECES: usize = 1_024;

    /// Ensures an integer parameter falls within `[min, max]` without silent clamping.
    pub fn require_range_u32(
        op: &'static str,
        param: &'static str,
        v: u32,
        min: u32,
        max: u32,
    ) -> Result<u32, OpError> {
        if !(min..=max).contains(&v) {
            return Err(OpError::InvalidParam {
                op,
                param,
                reason: format!("must be in {min}..={max}, got {v}"),
            });
        }
        Ok(v)
    }

    /// Ensures a scalar float parameter is finite (not `NaN` or `±Inf`).
    pub fn require_finite_f32(
        op: &'static str,
        param: &'static str,
        v: f32,
    ) -> Result<f32, OpError> {
        if !v.is_finite() {
            return Err(OpError::InvalidParam {
                op,
                param,
                reason: format!("must be finite, got {v}"),
            });
        }
        Ok(v)
    }

    /// Ensures a scalar float parameter is finite and within `[min, max]` without silent clamping.
    pub fn require_range_f32(
        op: &'static str,
        param: &'static str,
        v: f32,
        min: f32,
        max: f32,
    ) -> Result<f32, OpError> {
        if !v.is_finite() || !(min..=max).contains(&v) {
            return Err(OpError::InvalidParam {
                op,
                param,
                reason: format!("must be finite and in {min}..={max}, got {v}"),
            });
        }
        Ok(v)
    }

    /// Ensures all three components of a `[f32; 3]` parameter are finite.
    pub fn require_finite_vec3(
        op: &'static str,
        param: &'static str,
        arr: [f32; 3],
    ) -> Result<Vec3, OpError> {
        if !arr[0].is_finite() || !arr[1].is_finite() || !arr[2].is_finite() {
            return Err(OpError::InvalidParam {
                op,
                param,
                reason: format!("all vector components must be finite, got {arr:?}"),
            });
        }
        Ok(Vec3::from_array(arr))
    }

    /// Ensures prospective point and primitive counts stay within shared safety limits.
    pub fn check_output_budget(
        op: &'static str,
        param: &'static str,
        points: usize,
        prims: usize,
    ) -> Result<(), OpError> {
        if points > Self::MAX_OUTPUT_POINTS {
            return Err(OpError::InvalidParam {
                op,
                param,
                reason: format!(
                    "predicted point count ({points}) exceeds safety limit ({})",
                    Self::MAX_OUTPUT_POINTS
                ),
            });
        }
        if prims > Self::MAX_OUTPUT_PRIMS {
            return Err(OpError::InvalidParam {
                op,
                param,
                reason: format!(
                    "predicted primitive count ({prims}) exceeds safety limit ({})",
                    Self::MAX_OUTPUT_PRIMS
                ),
            });
        }
        Ok(())
    }
}
