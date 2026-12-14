use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Axis-aligned 3D bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self {
            min: min.to_array(),
            max: max.to_array(),
        }
    }

    pub fn from_points(points: &[Vec3]) -> Option<Self> {
        let first = *points.first()?;
        let mut min = first;
        let mut max = first;
        for &p in &points[1..] {
            min = min.min(p);
            max = max.max(p);
        }
        Some(Self::new(min, max))
    }

    #[inline]
    pub fn min_vec(&self) -> Vec3 {
        Vec3::from_array(self.min)
    }

    #[inline]
    pub fn max_vec(&self) -> Vec3 {
        Vec3::from_array(self.max)
    }

    #[inline]
    pub fn size_vec(&self) -> Vec3 {
        self.max_vec() - self.min_vec()
    }

    #[inline]
    pub fn size(&self) -> [f32; 3] {
        self.size_vec().to_array()
    }

    #[inline]
    pub fn centroid_vec(&self) -> Vec3 {
        self.min_vec() * 0.5 + self.max_vec() * 0.5
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        self.min_vec().is_finite()
            && self.max_vec().is_finite()
            && self.size_vec().is_finite()
            && self.centroid_vec().is_finite()
    }

    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        self.centroid_vec().to_array()
    }

    #[inline]
    pub fn contains(&self, p: Vec3) -> bool {
        let min = self.min_vec();
        let max = self.max_vec();
        p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y && p.z >= min.z && p.z <= max.z
    }

    pub fn union(&self, other: &Self) -> Self {
        Self::new(
            self.min_vec().min(other.min_vec()),
            self.max_vec().max(other.max_vec()),
        )
    }
}
