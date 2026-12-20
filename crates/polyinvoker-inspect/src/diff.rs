//! Node-to-node geometry diffing (`NodeDiffReport`) for AI-agent regression attribution.

use std::collections::{BTreeSet, HashMap};

use glam::Vec3;
use polyinvoker_geo::{AttributeDomain, Geometry};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{BoundsReport, GeoReport, padded_focus_bounds};

/// Change summary for a named element group whose selection count changed between two nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GroupDiffEntry {
    pub name: String,
    pub domain: AttributeDomain,
    pub before_count: usize,
    pub after_count: usize,
    pub delta: isize,
}

/// Structured diff between two DAG nodes (`before` -> `after`) highlighting topology regressions,
/// lost semantic groups/attributes, and the localized 3D bounding box of the affected region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeDiffReport {
    pub before_node: String,
    pub after_node: String,
    pub before_hash: String,
    pub after_hash: String,
    pub identical: bool,
    pub delta_points: isize,
    pub delta_primitives: isize,
    pub delta_components: isize,
    pub new_degenerate_faces: isize,
    pub new_non_manifold_edges: isize,
    pub new_non_manifold_vertices: isize,
    pub new_boundary_edges: isize,
    pub new_floating_components: isize,
    pub new_intersecting_pairs: isize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lost_groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed_groups: Vec<GroupDiffEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lost_attribs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added_attribs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affected_region: Option<BoundsReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_focus_bounds: Option<BoundsReport>,
    pub regressed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regression_reasons: Vec<String>,
}

fn union_bounds(a: Option<(Vec3, Vec3)>, b: &BoundsReport) -> Option<(Vec3, Vec3)> {
    let bmin = Vec3::from_array(b.min);
    let bmax = Vec3::from_array(b.max);
    if !bmin.is_finite() || !bmax.is_finite() {
        return a;
    }
    Some(match a {
        Some((lo, hi)) => (lo.min(bmin), hi.max(bmax)),
        None => (bmin, bmax),
    })
}

fn compute_point_symmetric_diff_bounds(
    before: &Geometry,
    after: &Geometry,
) -> Option<(Vec3, Vec3)> {
    let b_pos = before.positions();
    let a_pos = after.positions();
    if b_pos.is_empty() && a_pos.is_empty() {
        return None;
    }
    // Quantize positions relative to combined scene scale so minor float noise doesn't inflate diff bounds.
    let mut scale_lo = Vec3::splat(f32::INFINITY);
    let mut scale_hi = Vec3::splat(f32::NEG_INFINITY);
    for p in b_pos.iter().chain(a_pos.iter()) {
        if p.is_finite() {
            scale_lo = scale_lo.min(*p);
            scale_hi = scale_hi.max(*p);
        }
    }
    let diag = if scale_lo.is_finite() && scale_hi.is_finite() {
        (scale_hi - scale_lo).length()
    } else {
        1.0
    };
    let cell = (diag * 1e-4).clamp(1e-6, 1e-3);
    let inv = 1.0 / cell;
    let quant = |p: Vec3| -> (i64, i64, i64) {
        (
            (p.x * inv).round() as i64,
            (p.y * inv).round() as i64,
            (p.z * inv).round() as i64,
        )
    };

    let mut before_counts: HashMap<(i64, i64, i64), i32> = HashMap::with_capacity(b_pos.len());
    for &p in b_pos {
        if p.is_finite() {
            *before_counts.entry(quant(p)).or_insert(0) += 1;
        }
    }

    let mut diff_lo = Vec3::splat(f32::INFINITY);
    let mut diff_hi = Vec3::splat(f32::NEG_INFINITY);
    let mut any_diff = false;

    for &p in a_pos {
        if !p.is_finite() {
            continue;
        }
        let q = quant(p);
        let entry = before_counts.entry(q).or_insert(0);
        if *entry > 0 {
            *entry -= 1;
        } else {
            diff_lo = diff_lo.min(p);
            diff_hi = diff_hi.max(p);
            any_diff = true;
        }
    }
    // Also mark points removed from `before` that still have leftover positive count.
    if before_counts.values().any(|&c| c > 0) {
        let mut remaining = before_counts;
        for &p in b_pos {
            if !p.is_finite() {
                continue;
            }
            let q = quant(p);
            if let Some(cnt) = remaining.get_mut(&q)
                && *cnt > 0
            {
                *cnt -= 1;
                diff_lo = diff_lo.min(p);
                diff_hi = diff_hi.max(p);
                any_diff = true;
            }
        }
    }

    any_diff.then_some((diff_lo, diff_hi))
}

fn collect_attrib_keys(rep: &GeoReport) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for k in rep.attributes.point.keys() {
        out.insert(format!("point:{k}"));
    }
    for k in rep.attributes.vertex.keys() {
        out.insert(format!("vertex:{k}"));
    }
    for k in rep.attributes.primitive.keys() {
        out.insert(format!("primitive:{k}"));
    }
    for k in rep.attributes.detail.keys() {
        out.insert(format!("detail:{k}"));
    }
    out
}

/// Computes a deterministic [`NodeDiffReport`] comparing `before` and `after` geometries and telemetry.
pub fn compare_geometries(
    before_name: &str,
    before_geo: &Geometry,
    before_rep: &GeoReport,
    after_name: &str,
    after_geo: &Geometry,
    after_rep: &GeoReport,
) -> NodeDiffReport {
    let identical = before_rep.content_hash == after_rep.content_hash;
    let bh = before_rep.topology_health;
    let ah = after_rep.topology_health;

    let delta_points = after_rep.counts.points as isize - before_rep.counts.points as isize;
    let delta_primitives =
        after_rep.counts.primitives as isize - before_rep.counts.primitives as isize;
    let delta_components = ah.connected_components as isize - bh.connected_components as isize;

    let new_degenerate_faces = ah.degenerate_faces as isize - bh.degenerate_faces as isize;
    let new_non_manifold_edges = ah.non_manifold_edges as isize - bh.non_manifold_edges as isize;
    let new_non_manifold_vertices =
        ah.non_manifold_vertices as isize - bh.non_manifold_vertices as isize;
    let new_boundary_edges = ah.boundary_edges as isize - bh.boundary_edges as isize;
    let new_floating_components = ah.floating_components as isize - bh.floating_components as isize;
    let new_intersecting_pairs = ah.intersecting_pairs as isize - bh.intersecting_pairs as isize;

    // Group changes (lost, added, or count delta)
    let mut lost_groups = Vec::new();
    let mut added_groups = Vec::new();
    let mut changed_groups = Vec::new();

    for (gname, bg) in &before_rep.groups {
        match after_rep.groups.get(gname) {
            None => lost_groups.push(gname.clone()),
            Some(ag) => {
                if bg.selected_count > 0 && ag.selected_count == 0 {
                    lost_groups.push(gname.clone());
                }
                if bg.selected_count != ag.selected_count {
                    changed_groups.push(GroupDiffEntry {
                        name: gname.clone(),
                        domain: ag.domain,
                        before_count: bg.selected_count,
                        after_count: ag.selected_count,
                        delta: ag.selected_count as isize - bg.selected_count as isize,
                    });
                }
            }
        }
    }
    for gname in after_rep.groups.keys() {
        if !before_rep.groups.contains_key(gname) {
            added_groups.push(gname.clone());
        }
    }

    // Attribute schema diffs across all 4 domains
    let before_attrs = collect_attrib_keys(before_rep);
    let after_attrs = collect_attrib_keys(after_rep);
    let lost_attribs: Vec<String> = before_attrs.difference(&after_attrs).cloned().collect();
    let added_attribs: Vec<String> = after_attrs.difference(&before_attrs).cloned().collect();

    // Regression summary
    let mut regression_reasons = Vec::new();
    if ah.has_nan && !bh.has_nan {
        regression_reasons.push("introduced NaN/Inf coordinates".to_string());
    }
    if new_degenerate_faces > 0 {
        regression_reasons.push(format!(
            "introduced {new_degenerate_faces} new degenerate face(s)"
        ));
    }
    if new_non_manifold_edges > 0 {
        regression_reasons.push(format!(
            "introduced {new_non_manifold_edges} new non-manifold edge(s)"
        ));
    }
    if new_non_manifold_vertices > 0 {
        regression_reasons.push(format!(
            "introduced {new_non_manifold_vertices} new non-manifold vertex/vertices"
        ));
    }
    if new_floating_components > 0 {
        regression_reasons.push(format!(
            "introduced {new_floating_components} new floating component(s)"
        ));
    }
    if new_intersecting_pairs > 0 {
        regression_reasons.push(format!(
            "introduced {new_intersecting_pairs} new intersecting component pair(s)"
        ));
    }
    if !lost_groups.is_empty() {
        regression_reasons.push(format!("lost group(s): {}", lost_groups.join(", ")));
    }

    // Spatial localization: prioritize newly introduced defect bounds, else point symmetric diff.
    let mut defect_box: Option<(Vec3, Vec3)> = None;
    if (new_degenerate_faces > 0 || new_non_manifold_edges > 0 || new_non_manifold_vertices > 0)
        && let Some(tfb) = &after_rep.topology_focus_bounds
    {
        defect_box = union_bounds(defect_box, tfb);
    }
    if new_floating_components > 0 {
        for f in &after_rep.floating_details {
            if let Some(b) = &f.bounds {
                defect_box = union_bounds(defect_box, b);
            }
        }
    }
    if new_intersecting_pairs > 0 {
        for p in &after_rep.intersecting_pairs {
            defect_box = union_bounds(defect_box, &p.intersection_bounds);
        }
    }

    let raw_region = defect_box.or_else(|| {
        if identical {
            None
        } else {
            compute_point_symmetric_diff_bounds(before_geo, after_geo)
        }
    });

    let affected_region = raw_region.map(|(lo, hi)| BoundsReport {
        min: lo.to_array(),
        max: hi.to_array(),
        size: (hi - lo).to_array(),
        centroid: ((lo + hi) * 0.5).to_array(),
    });
    let suggested_focus_bounds = raw_region.map(|(lo, hi)| padded_focus_bounds(lo, hi, 0.0));

    NodeDiffReport {
        before_node: before_name.to_string(),
        after_node: after_name.to_string(),
        before_hash: before_rep.content_hash.clone(),
        after_hash: after_rep.content_hash.clone(),
        identical,
        delta_points,
        delta_primitives,
        delta_components,
        new_degenerate_faces,
        new_non_manifold_edges,
        new_non_manifold_vertices,
        new_boundary_edges,
        new_floating_components,
        new_intersecting_pairs,
        lost_groups,
        added_groups,
        changed_groups,
        lost_attribs,
        added_attribs,
        affected_region,
        suggested_focus_bounds,
        regressed: !regression_reasons.is_empty(),
        regression_reasons,
    }
}
