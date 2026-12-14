use std::ops::Range;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::GeoError;
use crate::hash::ContentHasher;

/// Primitive kind tag for CSR topology entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrimKind {
    Polygon,
    Polyline { closed: bool },
    Instance { asset_id: u32 },
}

/// Compressed Sparse Row (CSR) topology supporting triangles, quads, N-gons, polylines, and instances.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    /// Point index referenced by each vertex (`len == vertex_count`).
    pub vertex_to_point: Arc<Vec<u32>>,
    /// CSR start offset of each primitive into `vertex_to_point` (`len == prim_count + 1`).
    pub prim_offsets: Arc<Vec<u32>>,
    /// Primitive kind per primitive (`len == prim_count`).
    pub prim_kinds: Arc<Vec<PrimKind>>,
}

impl Default for Topology {
    fn default() -> Self {
        Self::new()
    }
}

impl Topology {
    pub fn new() -> Self {
        Self {
            vertex_to_point: Arc::new(Vec::new()),
            prim_offsets: Arc::new(vec![0]),
            prim_kinds: Arc::new(Vec::new()),
        }
    }

    pub fn from_raw(
        vertex_to_point: Vec<u32>,
        prim_offsets: Vec<u32>,
        prim_kinds: Vec<PrimKind>,
    ) -> Result<Self, GeoError> {
        let topo = Self {
            vertex_to_point: Arc::new(vertex_to_point),
            prim_offsets: Arc::new(prim_offsets),
            prim_kinds: Arc::new(prim_kinds),
        };
        topo.validate_csr_structure()?;
        Ok(topo)
    }

    pub fn from_polygons<P: AsRef<[u32]>>(polygons: &[P]) -> Self {
        let total_vertices: usize = polygons.iter().map(|p| p.as_ref().len()).sum();
        let mut vertex_to_point = Vec::with_capacity(total_vertices);
        let mut prim_offsets = Vec::with_capacity(polygons.len() + 1);
        prim_offsets.push(0);
        for poly in polygons {
            let slice = poly.as_ref();
            vertex_to_point.extend_from_slice(slice);
            let next_off = u32::try_from(vertex_to_point.len())
                .expect("polygon topology vertex count exceeds u32::MAX");
            prim_offsets.push(next_off);
        }
        let prim_kinds = vec![PrimKind::Polygon; polygons.len()];
        Self {
            vertex_to_point: Arc::new(vertex_to_point),
            prim_offsets: Arc::new(prim_offsets),
            prim_kinds: Arc::new(prim_kinds),
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertex_to_point.len()
    }

    #[inline]
    pub fn prim_count(&self) -> usize {
        self.prim_kinds.len()
    }

    #[inline]
    pub fn prim_vertex_range(&self, prim_idx: usize) -> Range<usize> {
        let start = self.prim_offsets[prim_idx] as usize;
        let end = self.prim_offsets[prim_idx + 1] as usize;
        start..end
    }

    #[inline]
    pub fn prim_points(&self, prim_idx: usize) -> &[u32] {
        let range = self.prim_vertex_range(prim_idx);
        &self.vertex_to_point[range]
    }

    #[inline]
    pub fn prim_kind(&self, prim_idx: usize) -> PrimKind {
        self.prim_kinds[prim_idx]
    }

    pub fn validate_csr_structure(&self) -> Result<(), GeoError> {
        if self.prim_offsets.is_empty() {
            return Err(GeoError::InvalidTopology(
                "prim_offsets must contain at least [0]".to_string(),
            ));
        }
        if self.prim_offsets[0] != 0 {
            return Err(GeoError::InvalidTopology(format!(
                "prim_offsets[0] must be 0, got {}",
                self.prim_offsets[0]
            )));
        }
        if self.prim_offsets.len() != self.prim_kinds.len() + 1 {
            return Err(GeoError::InvalidTopology(format!(
                "prim_offsets length ({}) must equal prim_kinds length ({}) + 1",
                self.prim_offsets.len(),
                self.prim_kinds.len()
            )));
        }
        for w in self.prim_offsets.windows(2) {
            if w[1] < w[0] {
                return Err(GeoError::InvalidTopology(format!(
                    "prim_offsets is non-monotonic: {} > {}",
                    w[0], w[1]
                )));
            }
        }
        let last = *self
            .prim_offsets
            .last()
            .ok_or_else(|| GeoError::InvalidTopology("empty prim_offsets".to_string()))?
            as usize;
        if last != self.vertex_to_point.len() {
            return Err(GeoError::InvalidTopology(format!(
                "last prim_offset ({last}) does not match vertex_to_point length ({})",
                self.vertex_to_point.len()
            )));
        }
        Ok(())
    }

    pub fn validate(&self, point_count: usize) -> Result<(), GeoError> {
        if point_count > u32::MAX as usize {
            return Err(GeoError::InvalidTopology(format!(
                "point_count ({point_count}) exceeds u32::MAX"
            )));
        }
        if self.vertex_to_point.len() > u32::MAX as usize {
            return Err(GeoError::InvalidTopology(format!(
                "vertex_count ({}) exceeds u32::MAX",
                self.vertex_to_point.len()
            )));
        }
        self.validate_csr_structure()?;
        for (v_idx, &pt_idx) in self.vertex_to_point.iter().enumerate() {
            if (pt_idx as usize) >= point_count {
                return Err(GeoError::PointIndexOutOfBounds {
                    vertex_idx: v_idx,
                    point_idx: pt_idx,
                    point_count,
                });
            }
        }
        for (prim_idx, &kind) in self.prim_kinds.iter().enumerate() {
            if matches!(kind, PrimKind::Instance { .. }) {
                let arity = self.prim_points(prim_idx).len();
                if arity != 1 {
                    return Err(GeoError::InvalidTopology(format!(
                        "instance primitive {prim_idx} must reference exactly 1 anchor point, got {arity}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.vertex_to_point.len() * std::mem::size_of::<u32>()
            + self.prim_offsets.len() * std::mem::size_of::<u32>()
            + self.prim_kinds.len() * std::mem::size_of::<PrimKind>()
    }

    pub fn hash_into(&self, hasher: &mut ContentHasher) {
        hasher.update(&(self.vertex_to_point.len() as u64).to_le_bytes());
        for &pt in self.vertex_to_point.iter() {
            hasher.update(&pt.to_le_bytes());
        }
        hasher.update(&(self.prim_offsets.len() as u64).to_le_bytes());
        for &off in self.prim_offsets.iter() {
            hasher.update(&off.to_le_bytes());
        }
        hasher.update(&(self.prim_kinds.len() as u64).to_le_bytes());
        for kind in self.prim_kinds.iter() {
            match *kind {
                PrimKind::Polygon => {
                    hasher.update(&[0]);
                }
                PrimKind::Polyline { closed } => {
                    hasher.update(&[1, u8::from(closed)]);
                }
                PrimKind::Instance { asset_id } => {
                    hasher.update(&[2]);
                    hasher.update(&asset_id.to_le_bytes());
                }
            }
        }
    }
}
