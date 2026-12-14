//! Core 4-domain SoA CoW `Geometry` attribute table and CSR `Topology` kernel.

pub mod attr;
pub mod bounds;
pub mod error;
pub mod hash;
pub mod topology;

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{Quat, Vec3};

pub use crate::attr::{AttributeColumn, AttributeDomain, AttributeType, AttributeValue};
pub use crate::bounds::Aabb;
pub use crate::error::GeoError;
pub use crate::hash::{ContentHash, ContentHasher};
pub use crate::topology::{PrimKind, Topology};

/// Reserved Detail-domain string attribute storing a JSON object for root `GltfNode.extras`.
pub const DETAIL_GLTF_EXTRAS_ATTR: &str = "gltf_extras";

/// Named element selection group backed by a CoW boolean mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementGroup {
    pub domain: AttributeDomain,
    pub mask: Arc<Vec<bool>>,
}

impl ElementGroup {
    pub fn new(domain: AttributeDomain, mask: Vec<bool>) -> Self {
        Self {
            domain,
            mask: Arc::new(mask),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mask.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mask.is_empty()
    }

    pub fn selected_count(&self) -> usize {
        self.mask.iter().filter(|&&b| b).count()
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        self.mask.get(idx).copied().unwrap_or(false)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.mask.len() * std::mem::size_of::<bool>()
    }

    pub fn hash_into(&self, hasher: &mut ContentHasher) {
        hasher.update(&[self.domain as u8]);
        hasher.update(&(self.mask.len() as u64).to_le_bytes());
        for &b in self.mask.iter() {
            hasher.update(&[u8::from(b)]);
        }
    }
}

/// Core immutable / Copy-on-Write geometry packet flowing through the PolyInvoker DAG.
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    pub point_count: usize,
    pub topology: Topology,
    pub point_attribs: BTreeMap<String, AttributeColumn>,
    pub vertex_attribs: BTreeMap<String, AttributeColumn>,
    pub prim_attribs: BTreeMap<String, AttributeColumn>,
    pub detail_attribs: BTreeMap<String, AttributeColumn>,
    pub groups: BTreeMap<String, ElementGroup>,
    /// Shared prototype geometries referenced by [`PrimKind::Instance`] (`asset_id`).
    pub prototypes: Vec<Arc<Geometry>>,
}

impl Default for Geometry {
    fn default() -> Self {
        Self::new()
    }
}

impl Geometry {
    /// Creates an empty geometry with 0 points, 0 primitives, and an empty `"P"` column.
    pub fn new() -> Self {
        let mut point_attribs = BTreeMap::new();
        point_attribs.insert("P".to_string(), AttributeColumn::from_vec3(Vec::new()));
        Self {
            point_count: 0,
            topology: Topology::new(),
            point_attribs,
            vertex_attribs: BTreeMap::new(),
            prim_attribs: BTreeMap::new(),
            detail_attribs: BTreeMap::new(),
            groups: BTreeMap::new(),
            prototypes: Vec::new(),
        }
    }

    /// Creates a point cloud geometry with no primitives.
    pub fn with_points(positions: Vec<Vec3>) -> Self {
        let point_count = positions.len();
        let mut point_attribs = BTreeMap::new();
        point_attribs.insert("P".to_string(), AttributeColumn::from_vec3(positions));
        Self {
            point_count,
            topology: Topology::new(),
            point_attribs,
            vertex_attribs: BTreeMap::new(),
            prim_attribs: BTreeMap::new(),
            detail_attribs: BTreeMap::new(),
            groups: BTreeMap::new(),
            prototypes: Vec::new(),
        }
    }

    /// Creates a validated geometry from positions and CSR topology.
    pub fn from_raw(positions: Vec<Vec3>, topology: Topology) -> Result<Self, GeoError> {
        let point_count = positions.len();
        topology.validate(point_count)?;
        let mut point_attribs = BTreeMap::new();
        point_attribs.insert("P".to_string(), AttributeColumn::from_vec3(positions));
        Ok(Self {
            point_count,
            topology,
            point_attribs,
            vertex_attribs: BTreeMap::new(),
            prim_attribs: BTreeMap::new(),
            detail_attribs: BTreeMap::new(),
            groups: BTreeMap::new(),
            prototypes: Vec::new(),
        })
    }

    /// Creates a validated polygon mesh from positions and polygon index lists.
    pub fn from_points_and_polygons<P: AsRef<[u32]>>(
        positions: Vec<Vec3>,
        polygons: &[P],
    ) -> Result<Self, GeoError> {
        let topology = Topology::from_polygons(polygons);
        Self::from_raw(positions, topology)
    }

    #[inline]
    pub fn point_count(&self) -> usize {
        self.point_count
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.topology.vertex_count()
    }

    #[inline]
    pub fn prim_count(&self) -> usize {
        self.topology.prim_count()
    }

    pub fn instance_count(&self) -> usize {
        self.topology
            .prim_kinds
            .iter()
            .filter(|k| matches!(k, PrimKind::Instance { .. }))
            .count()
    }

    pub fn domain_len(&self, domain: AttributeDomain) -> usize {
        match domain {
            AttributeDomain::Point => self.point_count,
            AttributeDomain::Vertex => self.vertex_count(),
            AttributeDomain::Primitive => self.prim_count(),
            AttributeDomain::Detail => 1,
        }
    }

    /// Returns point positions `@P`.
    pub fn positions(&self) -> &[Vec3] {
        self.point_attribs
            .get("P")
            .and_then(AttributeColumn::as_vec3)
            .expect("Geometry invariant violated: missing Vec3 point attribute 'P'")
    }

    /// Returns a Copy-on-Write mutable slice for `@P` without cloning untouched attributes.
    pub fn positions_mut(&mut self) -> &mut [Vec3] {
        self.point_attribs
            .get_mut("P")
            .and_then(AttributeColumn::make_mut_vec3)
            .expect("Geometry invariant violated: missing Vec3 point attribute 'P'")
    }

    pub fn attribs(&self, domain: AttributeDomain) -> &BTreeMap<String, AttributeColumn> {
        match domain {
            AttributeDomain::Point => &self.point_attribs,
            AttributeDomain::Vertex => &self.vertex_attribs,
            AttributeDomain::Primitive => &self.prim_attribs,
            AttributeDomain::Detail => &self.detail_attribs,
        }
    }

    pub fn attribs_mut(
        &mut self,
        domain: AttributeDomain,
    ) -> &mut BTreeMap<String, AttributeColumn> {
        match domain {
            AttributeDomain::Point => &mut self.point_attribs,
            AttributeDomain::Vertex => &mut self.vertex_attribs,
            AttributeDomain::Primitive => &mut self.prim_attribs,
            AttributeDomain::Detail => &mut self.detail_attribs,
        }
    }

    pub fn get_attrib(&self, domain: AttributeDomain, name: &str) -> Option<&AttributeColumn> {
        self.attribs(domain).get(name)
    }

    pub fn get_attrib_mut(
        &mut self,
        domain: AttributeDomain,
        name: &str,
    ) -> Option<&mut AttributeColumn> {
        self.attribs_mut(domain).get_mut(name)
    }

    pub fn insert_attrib(
        &mut self,
        domain: AttributeDomain,
        name: impl Into<String>,
        col: AttributeColumn,
    ) -> Result<(), GeoError> {
        let name = name.into();
        let expected = self.domain_len(domain);
        let actual = col.len();
        if actual != expected {
            return Err(GeoError::AttributeLengthMismatch {
                domain,
                name,
                expected,
                actual,
            });
        }
        if domain == AttributeDomain::Point && name == "P" && col.data_type() != AttributeType::Vec3
        {
            return Err(GeoError::AttributeTypeMismatch {
                name,
                expected: AttributeType::Vec3,
                actual: col.data_type(),
            });
        }
        self.attribs_mut(domain).insert(name, col);
        Ok(())
    }

    pub fn set_gltf_extras_json(&mut self, json_object: impl Into<String>) {
        self.detail_attribs.insert(
            DETAIL_GLTF_EXTRAS_ATTR.to_string(),
            AttributeColumn::from_strings(vec![json_object.into()]),
        );
    }

    pub fn gltf_extras_json(&self) -> Option<&str> {
        self.detail_attribs
            .get(DETAIL_GLTF_EXTRAS_ATTR)
            .and_then(AttributeColumn::as_strings)
            .and_then(|s| s.first())
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty())
    }

    pub fn insert_group(
        &mut self,
        name: impl Into<String>,
        domain: AttributeDomain,
        mask: Vec<bool>,
    ) -> Result<(), GeoError> {
        let name = name.into();
        let expected = self.domain_len(domain);
        let actual = mask.len();
        if actual != expected {
            return Err(GeoError::GroupLengthMismatch {
                domain,
                name,
                expected,
                actual,
            });
        }
        self.groups.insert(name, ElementGroup::new(domain, mask));
        Ok(())
    }

    pub fn get_group(&self, name: &str) -> Option<&ElementGroup> {
        self.groups.get(name)
    }

    /// Resolves any named group (`Point`, `Vertex`, `Primitive`, or `Detail`) into a point selection mask.
    pub fn resolve_point_mask(&self, group_name: &str) -> Option<Vec<bool>> {
        let grp = self.groups.get(group_name)?;
        match grp.domain {
            AttributeDomain::Point => Some(grp.mask.as_ref().clone()),
            AttributeDomain::Vertex => {
                let mut pt_mask = vec![false; self.point_count];
                for (v_idx, &selected) in grp.mask.iter().enumerate() {
                    if selected {
                        pt_mask[self.topology.vertex_to_point[v_idx] as usize] = true;
                    }
                }
                Some(pt_mask)
            }
            AttributeDomain::Primitive => {
                let mut pt_mask = vec![false; self.point_count];
                for (prim_idx, &selected) in grp.mask.iter().enumerate() {
                    if selected {
                        for &pt in self.topology.prim_points(prim_idx) {
                            pt_mask[pt as usize] = true;
                        }
                    }
                }
                Some(pt_mask)
            }
            AttributeDomain::Detail => {
                let all = grp.mask.first().copied().unwrap_or(false);
                Some(vec![all; self.point_count])
            }
        }
    }

    /// Resolves `(translation, rotation, scale)` for a [`PrimKind::Instance`] primitive.
    pub fn instance_trs(&self, prim_idx: usize) -> Option<(u32, Vec3, Quat, Vec3)> {
        let PrimKind::Instance { asset_id } = self.topology.prim_kind(prim_idx) else {
            return None;
        };
        let &[pt_raw] = self.topology.prim_points(prim_idx) else {
            return None;
        };
        let pt_idx = pt_raw as usize;
        let translation = self.positions().get(pt_idx).copied()?;

        let rotation = if let Some(orients) = self
            .get_attrib(AttributeDomain::Point, "orient")
            .and_then(AttributeColumn::as_quat)
        {
            normalize_quat_safe(orients.get(pt_idx).copied().unwrap_or(Quat::IDENTITY))
        } else if let Some(normals) = self
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(AttributeColumn::as_vec3)
        {
            let n = normals
                .get(pt_idx)
                .copied()
                .unwrap_or(Vec3::Y)
                .normalize_or_zero();
            let up = self
                .get_attrib(AttributeDomain::Point, "up")
                .and_then(AttributeColumn::as_vec3)
                .and_then(|u| u.get(pt_idx).copied())
                .unwrap_or(Vec3::Y);
            orient_from_normal_and_up(n, up)
        } else {
            Quat::IDENTITY
        };

        let base_scale = self
            .get_attrib(AttributeDomain::Point, "scale")
            .and_then(AttributeColumn::as_vec3)
            .and_then(|s| s.get(pt_idx).copied())
            .unwrap_or(Vec3::ONE);
        let pscale = self
            .get_attrib(AttributeDomain::Point, "pscale")
            .and_then(AttributeColumn::as_f32)
            .and_then(|s| s.get(pt_idx).copied())
            .unwrap_or(1.0);

        Some((asset_id, translation, rotation, base_scale * pscale))
    }

    pub fn compute_bounds(&self) -> Option<Aabb> {
        let mut memo = std::collections::HashMap::new();
        self.compute_bounds_memo(&mut memo, 0)
    }

    fn compute_bounds_memo(
        &self,
        memo: &mut std::collections::HashMap<usize, Option<Aabb>>,
        depth: usize,
    ) -> Option<Aabb> {
        if depth > MAX_PROTOTYPE_DEPTH {
            return None;
        }
        let positions = self.positions();
        let mut result: Option<Aabb> = if self.prototypes.is_empty() {
            Aabb::from_points(positions)
        } else {
            // Include non-instance point positions (and unreferenced points) plus expanded instance prototype bounds.
            let mut instance_pts = vec![false; self.point_count];
            let mut non_instance_pts = vec![false; self.point_count];
            for prim_idx in 0..self.prim_count() {
                if matches!(self.topology.prim_kind(prim_idx), PrimKind::Instance { .. }) {
                    for &pt in self.topology.prim_points(prim_idx) {
                        if let Some(slot) = instance_pts.get_mut(pt as usize) {
                            *slot = true;
                        }
                    }
                } else {
                    for &pt in self.topology.prim_points(prim_idx) {
                        if let Some(slot) = non_instance_pts.get_mut(pt as usize) {
                            *slot = true;
                        }
                    }
                }
            }
            let mut acc: Option<Aabb> = None;
            for (idx, &p) in positions.iter().enumerate() {
                if non_instance_pts[idx] || !instance_pts[idx] {
                    let b = Aabb::new(p, p);
                    acc = Some(acc.map_or(b, |cur| cur.union(&b)));
                }
            }
            let proto_bounds: Vec<Option<Aabb>> = self
                .prototypes
                .iter()
                .map(|g| {
                    let key = Arc::as_ptr(g) as usize;
                    if let Some(&cached) = memo.get(&key) {
                        cached
                    } else {
                        let b = g.compute_bounds_memo(memo, depth + 1);
                        memo.insert(key, b);
                        b
                    }
                })
                .collect();
            for prim_idx in 0..self.prim_count() {
                if let Some((asset_id, t, r, s)) = self.instance_trs(prim_idx) {
                    if let Some(Some(pb)) = proto_bounds.get(asset_id as usize) {
                        let lo = pb.min_vec();
                        let hi = pb.max_vec();
                        for cx in [lo.x, hi.x] {
                            for cy in [lo.y, hi.y] {
                                for cz in [lo.z, hi.z] {
                                    let wp = t + r * (Vec3::new(cx, cy, cz) * s);
                                    let wb = Aabb::new(wp, wp);
                                    acc = Some(acc.map_or(wb, |cur| cur.union(&wb)));
                                }
                            }
                        }
                    } else {
                        let wb = Aabb::new(t, t);
                        acc = Some(acc.map_or(wb, |cur| cur.union(&wb)));
                    }
                }
            }
            acc
        };
        if result.is_none() && !positions.is_empty() {
            result = Aabb::from_points(positions);
        }
        result
    }

    /// Computes outward face normals for every primitive using Newell's method (robust for quads & N-gons).
    pub fn compute_prim_normals(&self) -> Vec<Vec3> {
        let positions = self.positions();
        let mut normals = Vec::with_capacity(self.prim_count());
        for prim_idx in 0..self.prim_count() {
            if self.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                normals.push(Vec3::ZERO);
                continue;
            }
            let pts = self.topology.prim_points(prim_idx);
            if pts.len() < 3 {
                normals.push(Vec3::ZERO);
                continue;
            }
            let mut n = Vec3::ZERO;
            for i in 0..pts.len() {
                let curr = positions[pts[i] as usize];
                let next = positions[pts[(i + 1) % pts.len()] as usize];
                n.x += (curr.y - next.y) * (curr.z + next.z);
                n.y += (curr.z - next.z) * (curr.x + next.x);
                n.z += (curr.x - next.x) * (curr.y + next.y);
            }
            normals.push(n.normalize_or_zero());
        }
        normals
    }

    /// Computes smooth area-weighted point normals across incident polygons.
    pub fn compute_point_normals(&self) -> Vec<Vec3> {
        let positions = self.positions();
        let mut accum = vec![Vec3::ZERO; self.point_count];
        for prim_idx in 0..self.prim_count() {
            if self.topology.prim_kind(prim_idx) != PrimKind::Polygon {
                continue;
            }
            let pts = self.topology.prim_points(prim_idx);
            if pts.len() < 3 {
                continue;
            }
            let mut n = Vec3::ZERO;
            for i in 0..pts.len() {
                let curr = positions[pts[i] as usize];
                let next = positions[pts[(i + 1) % pts.len()] as usize];
                n.x += (curr.y - next.y) * (curr.z + next.z);
                n.y += (curr.z - next.z) * (curr.x + next.x);
                n.z += (curr.x - next.x) * (curr.y + next.y);
            }
            for &pt_idx in pts {
                accum[pt_idx as usize] += n;
            }
        }
        for n in &mut accum {
            *n = n.normalize_or_zero();
        }
        accum
    }

    /// Returns `true` if any floating-point attribute contains `NaN` or `Infinity`.
    pub fn has_nan_or_inf(&self) -> bool {
        let mut visited = std::collections::HashSet::new();
        self.has_nan_or_inf_memo(&mut visited, 0)
    }

    fn has_nan_or_inf_memo(
        &self,
        visited: &mut std::collections::HashSet<usize>,
        depth: usize,
    ) -> bool {
        if depth > MAX_PROTOTYPE_DEPTH {
            return false;
        }
        for domain in [
            AttributeDomain::Point,
            AttributeDomain::Vertex,
            AttributeDomain::Primitive,
            AttributeDomain::Detail,
        ] {
            if self
                .attribs(domain)
                .values()
                .any(AttributeColumn::has_non_finite)
            {
                return true;
            }
        }
        for p in &self.prototypes {
            let key = Arc::as_ptr(p) as usize;
            if visited.insert(key) && p.has_nan_or_inf_memo(visited, depth + 1) {
                return true;
            }
        }
        false
    }

    /// Validates all structural invariants across topology, attribute tables, groups, and prototypes.
    pub fn validate(&self) -> Result<(), GeoError> {
        let mut validated = std::collections::HashSet::new();
        self.validate_memo(&mut validated, 0)
    }

    fn validate_memo(
        &self,
        validated: &mut std::collections::HashSet<usize>,
        depth: usize,
    ) -> Result<(), GeoError> {
        if depth > MAX_PROTOTYPE_DEPTH {
            return Err(GeoError::InvalidTopology(format!(
                "prototype nesting depth exceeds safety limit ({MAX_PROTOTYPE_DEPTH})"
            )));
        }
        match self.point_attribs.get("P") {
            Some(col) => {
                if col.data_type() != AttributeType::Vec3 {
                    return Err(GeoError::AttributeTypeMismatch {
                        name: "P".to_string(),
                        expected: AttributeType::Vec3,
                        actual: col.data_type(),
                    });
                }
                if col.len() != self.point_count {
                    return Err(GeoError::AttributeLengthMismatch {
                        domain: AttributeDomain::Point,
                        name: "P".to_string(),
                        expected: self.point_count,
                        actual: col.len(),
                    });
                }
            }
            None => return Err(GeoError::MissingPositions),
        }

        self.topology.validate(self.point_count)?;

        for &kind in self.topology.prim_kinds.iter() {
            if let PrimKind::Instance { asset_id } = kind
                && (asset_id as usize) >= self.prototypes.len()
            {
                return Err(GeoError::InvalidTopology(format!(
                    "instance references asset_id {asset_id}, but geometry has only {} prototypes",
                    self.prototypes.len()
                )));
            }
        }

        for domain in [
            AttributeDomain::Point,
            AttributeDomain::Vertex,
            AttributeDomain::Primitive,
            AttributeDomain::Detail,
        ] {
            let expected = self.domain_len(domain);
            for (name, col) in self.attribs(domain) {
                if col.len() != expected {
                    return Err(GeoError::AttributeLengthMismatch {
                        domain,
                        name: name.clone(),
                        expected,
                        actual: col.len(),
                    });
                }
            }
        }

        for (name, grp) in &self.groups {
            let expected = self.domain_len(grp.domain);
            if grp.len() != expected {
                return Err(GeoError::GroupLengthMismatch {
                    domain: grp.domain,
                    name: name.clone(),
                    expected,
                    actual: grp.len(),
                });
            }
        }

        for proto in &self.prototypes {
            let key = Arc::as_ptr(proto) as usize;
            // Always validate depth along path, and skip re-validating leaf body if already checked at <= depth.
            if depth + 1 > MAX_PROTOTYPE_DEPTH {
                return Err(GeoError::InvalidTopology(format!(
                    "prototype nesting depth exceeds safety limit ({MAX_PROTOTYPE_DEPTH})"
                )));
            }
            if validated.insert(key) || !proto.prototypes.is_empty() {
                proto.validate_memo(validated, depth + 1)?;
            }
        }

        Ok(())
    }

    /// Computes a deterministic 256-bit SHA-256 content hash across topology, all four attribute tables, groups, and prototypes.
    pub fn content_hash(&self) -> ContentHash {
        let mut memo = std::collections::HashMap::new();
        self.content_hash_memo(&mut memo, 0)
    }

    fn content_hash_memo(
        &self,
        memo: &mut std::collections::HashMap<usize, ContentHash>,
        depth: usize,
    ) -> ContentHash {
        let mut hasher = ContentHasher::new();
        hasher.update(b"POLYINVOKER_GEO_V2");
        hasher.update(&(self.point_count as u64).to_le_bytes());
        self.topology.hash_into(&mut hasher);

        for domain in [
            AttributeDomain::Point,
            AttributeDomain::Vertex,
            AttributeDomain::Primitive,
            AttributeDomain::Detail,
        ] {
            let map = self.attribs(domain);
            hasher.update(&(map.len() as u64).to_le_bytes());
            for (name, col) in map {
                hasher.update(&(name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
                col.hash_into(&mut hasher);
            }
        }

        hasher.update(&(self.groups.len() as u64).to_le_bytes());
        for (name, grp) in &self.groups {
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            grp.hash_into(&mut hasher);
        }

        hasher.update(&(self.prototypes.len() as u64).to_le_bytes());
        if depth <= MAX_PROTOTYPE_DEPTH {
            for proto in &self.prototypes {
                let key = Arc::as_ptr(proto) as usize;
                let h = if let Some(&cached) = memo.get(&key) {
                    cached
                } else {
                    let computed = proto.content_hash_memo(memo, depth + 1);
                    memo.insert(key, computed);
                    computed
                };
                hasher.update(h.as_bytes());
            }
        }

        hasher.finalize()
    }

    /// Estimates heap memory used across topology, attribute columns, groups, and embedded prototypes.
    pub fn estimated_bytes(&self) -> usize {
        let mut visited = std::collections::HashSet::new();
        self.estimated_bytes_memo(&mut visited, 0)
    }

    fn estimated_bytes_memo(
        &self,
        visited: &mut std::collections::HashSet<usize>,
        depth: usize,
    ) -> usize {
        let mut total = std::mem::size_of::<Self>() + self.topology.estimated_bytes();
        for domain in [
            AttributeDomain::Point,
            AttributeDomain::Vertex,
            AttributeDomain::Primitive,
            AttributeDomain::Detail,
        ] {
            for (k, col) in self.attribs(domain) {
                total = total
                    .saturating_add(k.len())
                    .saturating_add(col.estimated_bytes());
            }
        }
        for (k, grp) in &self.groups {
            total = total
                .saturating_add(k.len())
                .saturating_add(grp.estimated_bytes());
        }
        if depth <= MAX_PROTOTYPE_DEPTH {
            for proto in &self.prototypes {
                let key = Arc::as_ptr(proto) as usize;
                if visited.insert(key) {
                    total = total.saturating_add(proto.estimated_bytes_memo(visited, depth + 1));
                }
            }
        }
        total
    }
}

/// Maximum allowed prototype nesting depth for [`PrimKind::Instance`] hierarchies.
pub const MAX_PROTOTYPE_DEPTH: usize = 16;

/// Safely normalizes a quaternion, returning [`Quat::IDENTITY`] for zero-length or non-finite inputs.
#[inline]
pub fn normalize_quat_safe(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Computes an orientation quaternion aligning local `+Y` to `normal` (with `up` hint for twist).
pub fn orient_from_normal_and_up(normal: Vec3, up_hint: Vec3) -> Quat {
    let y = normal.normalize_or_zero();
    if y == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let hint = up_hint.normalize_or_zero();
    let ref_axis = if hint != Vec3::ZERO && y.dot(hint).abs() < 0.99 {
        hint
    } else if y.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let x = ref_axis.cross(y).normalize_or_zero();
    if x == Vec3::ZERO {
        return Quat::from_rotation_arc(Vec3::Y, y);
    }
    let z = x.cross(y).normalize_or_zero();
    normalize_quat_safe(Quat::from_mat3(&glam::Mat3::from_cols(x, y, z)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    #[test]
    fn cow_sharing_preserves_untouched_columns_and_topology() {
        let mut geo = Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            &[vec![0, 1, 2]],
        )
        .unwrap();
        geo.insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
            ]),
        )
        .unwrap();

        let mut cloned = geo.clone();
        assert_eq!(
            geo.get_attrib(AttributeDomain::Point, "P")
                .unwrap()
                .arc_data_ptr(),
            cloned
                .get_attrib(AttributeDomain::Point, "P")
                .unwrap()
                .arc_data_ptr()
        );

        for p in cloned.positions_mut() {
            p.y += 2.0;
        }

        assert_ne!(
            geo.get_attrib(AttributeDomain::Point, "P")
                .unwrap()
                .arc_data_ptr(),
            cloned
                .get_attrib(AttributeDomain::Point, "P")
                .unwrap()
                .arc_data_ptr()
        );
        assert!(Arc::ptr_eq(
            &geo.topology.vertex_to_point,
            &cloned.topology.vertex_to_point
        ));
        assert_eq!(
            geo.get_attrib(AttributeDomain::Vertex, "uv")
                .unwrap()
                .arc_data_ptr(),
            cloned
                .get_attrib(AttributeDomain::Vertex, "uv")
                .unwrap()
                .arc_data_ptr()
        );
        assert_eq!(geo.positions()[0].y, 0.0);
        assert_eq!(cloned.positions()[0].y, 2.0);
    }

    #[test]
    fn content_hash_is_deterministic_and_normalizes_negative_zero() {
        let g1 = Geometry::with_points(vec![Vec3::new(0.0, 1.0, 2.0)]);
        let g2 = Geometry::with_points(vec![Vec3::new(-0.0, 1.0, 2.0)]);
        assert_eq!(g1.content_hash(), g2.content_hash());

        let g3 = Geometry::with_points(vec![Vec3::new(0.0, 1.0001, 2.0)]);
        assert_ne!(g1.content_hash(), g3.content_hash());
    }

    #[test]
    fn validation_catches_bad_indices_and_lengths() {
        let err = Geometry::from_points_and_polygons(vec![Vec3::ZERO, Vec3::X], &[vec![0, 1, 5]])
            .unwrap_err();
        assert!(matches!(err, GeoError::PointIndexOutOfBounds { .. }));

        let mut g = Geometry::with_points(vec![Vec3::ZERO, Vec3::X]);
        let err = g
            .insert_attrib(
                AttributeDomain::Point,
                "pscale",
                AttributeColumn::from_f32(vec![1.0]),
            )
            .unwrap_err();
        assert!(matches!(err, GeoError::AttributeLengthMismatch { .. }));

        // Instance primitive must reference exactly 1 anchor point
        let bad_inst_topo =
            Topology::from_raw(vec![], vec![0, 0], vec![PrimKind::Instance { asset_id: 0 }])
                .unwrap();
        assert!(bad_inst_topo.validate(1).is_err());
    }

    #[test]
    fn shared_prototype_dag_memoizes_in_linear_time_and_zero_quat_is_safe() {
        let leaf = Arc::new(
            Geometry::from_points_and_polygons(
                vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                &[vec![0, 1, 2]],
            )
            .unwrap(),
        );
        let mut prev = leaf;
        // Build a 14-level shared prototype diamond DAG (2^14 paths, only 15 unique Arcs)
        for _ in 0..14 {
            let topo = Topology::from_raw(
                vec![0, 1],
                vec![0, 1, 2],
                vec![
                    PrimKind::Instance { asset_id: 0 },
                    PrimKind::Instance { asset_id: 1 },
                ],
            )
            .unwrap();
            let mut next = Geometry::from_raw(vec![Vec3::ZERO, Vec3::X], topo).unwrap();
            next.prototypes = vec![Arc::clone(&prev), Arc::clone(&prev)];
            next.insert_attrib(
                AttributeDomain::Point,
                "orient",
                AttributeColumn::from_quat(vec![
                    Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                    Quat::IDENTITY,
                ]),
            )
            .unwrap();
            prev = Arc::new(next);
        }

        prev.validate().unwrap();
        let bounds = prev.compute_bounds().unwrap();
        assert!(bounds.is_finite());
        let (_, _, r0, _) = prev.instance_trs(0).unwrap();
        assert!(r0.is_finite());
        assert!(!prev.has_nan_or_inf());
        let h1 = prev.content_hash();
        let h2 = prev.content_hash();
        assert_eq!(h1, h2);
        // Memoized estimated_bytes counts each unique Arc once (< 64 KiB, not 2^14 * leaf)
        assert!(prev.estimated_bytes() < 64 * 1024);
    }
}
