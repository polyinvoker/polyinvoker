//! Manifold-preserving non-manifold edge & pinch-vertex weld resolution shared by glTF and OBJ importers.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::f64::consts::TAU;

use glam::{DVec3, Vec3};
use polyinvoker_geo::PrimKind;

use crate::error::IoError;

const EPS_ANG: f64 = 1e-4;

#[derive(Clone, Copy)]
struct EdgeSlot {
    t0: u32,
    opp0: u32,
    t1: u32,
    opp1: u32,
    f0: bool,
    f1: bool,
    /// `1`, `2`, or `3` (saturated: `> 2` incident faces, stored in `overflow_edges`).
    count: u8,
}

type EdgeHalfIncidence = (u32, bool, u32);

/// View over either flat triangle slices (`.glb`/`.gltf`) or indexed polygon arrays (`.obj`).
pub(crate) enum FaceTopology<'a> {
    #[cfg(not(target_arch = "wasm32"))]
    Tris(&'a mut [[u32; 3]]),
    Polys {
        v2p: &'a mut [u32],
        offsets: &'a [u32],
        kinds: &'a [PrimKind],
    },
}

impl FaceTopology<'_> {
    fn face_count(&self) -> usize {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tris(tris) => tris.len(),
            Self::Polys { kinds, .. } => kinds.len(),
        }
    }

    fn face_pts(&self, fi: usize) -> &[u32] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tris(tris) => &tris[fi],
            Self::Polys {
                v2p,
                offsets,
                kinds,
            } => {
                if kinds[fi] != PrimKind::Polygon {
                    return &[];
                }
                &v2p[offsets[fi] as usize..offsets[fi + 1] as usize]
            }
        }
    }

    fn set_corner(&mut self, fi: usize, slot: usize, new_pt: u32) {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tris(tris) => tris[fi][slot] = new_pt,
            Self::Polys { v2p, offsets, .. } => v2p[offsets[fi] as usize + slot] = new_pt,
        }
    }
}

/// Picks a corner vertex on `pts` that is distinct from `(u, v)` and has the largest perpendicular
/// distance from edge `u -> v` (handles n-gons with collinear boundary points cleanly).
fn pick_opposite_pt(positions: &[Vec3], pts: &[u32], next_idx: usize, u: u32, v: u32) -> u32 {
    if pts.len() == 3 {
        return pts[next_idx];
    }
    let pu = positions[u as usize].as_dvec3();
    let axis = (positions[v as usize].as_dvec3() - pu).normalize_or_zero();
    let mut best_pt = pts[next_idx];
    let mut best_sq = -1.0f64;
    for k in 0..pts.len() {
        let cand = pts[(next_idx + k) % pts.len()];
        if cand == u || cand == v {
            continue;
        }
        let d = positions[cand as usize].as_dvec3() - pu;
        let perp = d - axis * d.dot(axis);
        let sq = perp.length_squared();
        if sq > best_sq {
            best_sq = sq;
            best_pt = cand;
            if sq > 1e-12 {
                break;
            }
        }
    }
    best_pt
}

/// Resolves non-manifold edges and pinch vertices introduced by spatial welding when distinct
/// watertight shells kiss at a corner, edge, or coplanar face.
///
/// Uses a zero-per-edge-`Vec`, zero-per-vertex-`HashMap` fast path for clean meshes, and falls
/// back to `[0, 2π)` angularly clustered cyclic half-edge stack pairing on edges with `> 2` faces.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_non_manifold_tris(
    positions: &mut Vec<Vec3>,
    tris: &mut [[u32; 3]],
    point_was_welded: &[bool],
    reserved_markers: usize,
    max_points: usize,
) -> Result<(), IoError> {
    let mut topo = FaceTopology::Tris(tris);
    resolve_non_manifold_welds_impl(
        positions,
        &mut topo,
        point_was_welded,
        reserved_markers,
        max_points,
        true,
    )
}

pub(crate) fn resolve_non_manifold_polygons(
    positions: &mut Vec<Vec3>,
    v2p: &mut [u32],
    offsets: &[u32],
    kinds: &[PrimKind],
    point_was_welded: &[bool],
    max_points: usize,
) -> Result<(), IoError> {
    let mut topo = FaceTopology::Polys {
        v2p,
        offsets,
        kinds,
    };
    resolve_non_manifold_welds_impl(positions, &mut topo, point_was_welded, 0, max_points, false)
}

struct AngleCluster {
    anchor: f64,
    items: Vec<(f64, bool, u32)>,
}

/// Orders incident half-edges around `u -> v` into `[0, 2π)`, clusters coplanar angles within
/// `EPS_ANG` (including wraparound across `2π -> 0`) with `fwd` preceding `rev` inside each cluster,
/// and pairs each `rev` (`+theta` interior) with the nearest unmatched following `fwd` (`-theta`).
fn pair_radial_half_edges(
    positions: &[Vec3],
    u: u32,
    v: u32,
    inc: &[EdgeHalfIncidence],
    out_pairs: &mut Vec<(u32, u32, u32, u32)>,
) {
    let pu = positions[u as usize].as_dvec3();
    let pv = positions[v as usize].as_dvec3();
    let axis = (pv - pu).normalize_or_zero();
    if axis == DVec3::ZERO {
        return;
    }
    let up_ref = if axis.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let basis_x = up_ref.cross(axis).normalize_or_zero();
    let basis_y = axis.cross(basis_x).normalize_or_zero();

    let mut radial: Vec<(f64, bool, u32)> = Vec::with_capacity(inc.len());
    for &(ti, is_fwd, opp) in inc {
        let d = positions[opp as usize].as_dvec3() - pu;
        let perp = d - axis * d.dot(axis);
        let mut ang = perp.dot(basis_y).atan2(perp.dot(basis_x));
        if ang < 0.0 {
            ang += TAU;
        }
        if ang >= TAU {
            ang = 0.0;
        }
        if !ang.is_finite() {
            continue;
        }
        radial.push((ang, is_fwd, ti));
    }
    if radial.len() < 2 {
        return;
    }

    radial.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    // Group nearly-coplanar faces into angular clusters anchored at the first angle in each cluster.
    let mut clusters: Vec<AngleCluster> = Vec::with_capacity(radial.len());
    for item in radial {
        if let Some(last) = clusters.last_mut()
            && (item.0 - last.anchor) <= EPS_ANG
        {
            last.items.push(item);
        } else {
            clusters.push(AngleCluster {
                anchor: item.0,
                items: vec![item],
            });
        }
    }

    // Merge wraparound clusters straddling `2π -> 0` so coplanar kissing faces along `+basis_x`
    // always order `fwd` before `rev` regardless of 1-ULP float jitter.
    while clusters.len() >= 2 {
        let tail_anchor = clusters.last().unwrap().anchor;
        let head_anchor = clusters[0].anchor;
        if (TAU - tail_anchor) + head_anchor <= EPS_ANG {
            let tail = clusters.pop().unwrap();
            clusters[0].items.extend(tail.items);
        } else {
            break;
        }
    }

    let mut ordered: Vec<(bool, u32)> = Vec::with_capacity(inc.len());
    for mut cluster in clusters {
        // Order `fwd` ascending by face index and `rev` descending by face index so LIFO
        // `stack.pop()` matches co-angled shells FIFO (`rev_box1 <-> fwd_box1`, `rev_box2 <-> fwd_box2`).
        cluster.items.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| if a.1 { a.2.cmp(&b.2) } else { b.2.cmp(&a.2) })
        });
        for (_, is_fwd, ti) in cluster.items {
            ordered.push((is_fwd, ti));
        }
    }

    // Cyclic parenthesis/stack pairing: `!is_fwd` (`rev`) opens solid on `+theta`, `is_fwd` (`fwd`) closes it.
    let m = ordered.len();
    let mut used = vec![false; m];
    let mut stack: Vec<usize> = Vec::new();
    for (idx, &(is_fwd, ti)) in ordered.iter().enumerate() {
        if !is_fwd {
            stack.push(idx);
        } else if let Some(&open_idx) = stack.last()
            && ordered[open_idx].1 != ti
        {
            stack.pop();
            used[open_idx] = true;
            used[idx] = true;
            out_pairs.push((ordered[open_idx].1, ti, u, v));
        }
    }
    for (idx, &(is_fwd, ti)) in ordered.iter().enumerate() {
        if !used[idx]
            && is_fwd
            && let Some(&open_idx) = stack.last()
            && ordered[open_idx].1 != ti
        {
            stack.pop();
            used[open_idx] = true;
            used[idx] = true;
            out_pairs.push((ordered[open_idx].1, ti, u, v));
        }
    }
}

#[inline]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn resolve_non_manifold_welds_impl(
    positions: &mut Vec<Vec3>,
    topo: &mut FaceTopology<'_>,
    point_was_welded: &[bool],
    reserved_markers: usize,
    max_points: usize,
    is_glb: bool,
) -> Result<(), IoError> {
    let pt_count = positions.len();
    let face_count = topo.face_count();
    if face_count == 0 || pt_count == 0 || !point_was_welded.iter().any(|&w| w) {
        return Ok(());
    }

    let make_err = |msg: String| {
        if is_glb {
            IoError::GlbImport(msg)
        } else {
            IoError::ObjImport(msg)
        }
    };

    // 1. Collect half-edges with inline 2-face slots (zero per-edge Vec allocations on clean meshes).
    let mut edge_slots: HashMap<(u32, u32), EdgeSlot> = HashMap::with_capacity(face_count * 2);
    let mut overflow_edges: HashMap<(u32, u32), Vec<EdgeHalfIncidence>> = HashMap::new();
    let mut has_non_manifold_edge = false;

    for fi in 0..face_count {
        let pts = topo.face_pts(fi);
        let n = pts.len();
        if n < 3 {
            continue;
        }
        let fi_u32 =
            u32::try_from(fi).map_err(|_| make_err("face count exceeds u32::MAX".into()))?;
        for i in 0..n {
            let u = pts[i];
            let v = pts[(i + 1) % n];
            if u == v {
                continue;
            }
            let opp = pick_opposite_pt(positions, pts, (i + 2) % n, u, v);
            let (key, is_fwd) = if u < v {
                ((u, v), true)
            } else {
                ((v, u), false)
            };
            match edge_slots.entry(key) {
                Entry::Vacant(e) => {
                    e.insert(EdgeSlot {
                        t0: fi_u32,
                        opp0: opp,
                        t1: 0,
                        opp1: 0,
                        f0: is_fwd,
                        f1: false,
                        count: 1,
                    });
                }
                Entry::Occupied(mut e) => {
                    let s = e.get_mut();
                    match s.count {
                        1 => {
                            s.t1 = fi_u32;
                            s.opp1 = opp;
                            s.f1 = is_fwd;
                            s.count = 2;
                            if s.f0 == s.f1 || s.t0 == s.t1 {
                                has_non_manifold_edge = true;
                            }
                        }
                        2 => {
                            has_non_manifold_edge = true;
                            let v_list = overflow_edges.entry(key).or_insert_with(|| {
                                vec![(s.t0, s.f0, s.opp0), (s.t1, s.f1, s.opp1)]
                            });
                            v_list.push((fi_u32, is_fwd, opp));
                            s.count = 3;
                        }
                        _ => {
                            if let Some(v_list) = overflow_edges.get_mut(&key) {
                                v_list.push((fi_u32, is_fwd, opp));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Build CSR incident corners per vertex `(face_idx, corner_slot)` without `Vec<Vec<...>>`.
    let mut vert_counts = vec![0u32; pt_count];
    let mut total_corners = 0usize;
    for fi in 0..face_count {
        let pts = topo.face_pts(fi);
        if pts.len() < 3 {
            continue;
        }
        total_corners += pts.len();
        for &p in pts {
            vert_counts[p as usize] += 1;
        }
    }
    let mut vert_offsets = vec![0usize; pt_count + 1];
    for i in 0..pt_count {
        vert_offsets[i + 1] = vert_offsets[i] + vert_counts[i] as usize;
    }
    let mut vert_corners: Vec<(u32, u32)> = vec![(0, 0); total_corners];
    let mut write_cursor = vert_offsets[..pt_count].to_vec();
    for fi in 0..face_count {
        let pts = topo.face_pts(fi);
        if pts.len() < 3 {
            continue;
        }
        let fi_u32 = fi as u32;
        for (slot, &p) in pts.iter().enumerate() {
            let pos = write_cursor[p as usize];
            vert_corners[pos] = (fi_u32, slot as u32);
            write_cursor[p as usize] = pos + 1;
        }
    }

    // 3. Collect overflow-edge radial pairs when any edge has `> 2` incident faces.
    let mut overflow_pairs: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut overflow_vert_pairs: HashMap<u32, Vec<(u32, u32, u32)>> = HashMap::new();
    if has_non_manifold_edge && !overflow_edges.is_empty() {
        for (&(u, v), inc) in &overflow_edges {
            pair_radial_half_edges(positions, u, v, inc, &mut overflow_pairs);
        }
        for &(ta, tb, u, v) in &overflow_pairs {
            overflow_vert_pairs.entry(u).or_default().push((ta, tb, v));
            overflow_vert_pairs.entry(v).or_default().push((ta, tb, u));
        }
    }

    // 4. Check & split multi-fan vertices (ONLY on vertices actually merged by spatial welding,
    //    so genuine non-manifold errors in external `.obj`/`.glb` assets remain intact for `validate`!).
    //    Also keep 2-face conflicting-winding edges (`count == 2 && f0 == f1`) linked rather than
    //    ripping a single flipped face into a detached open triangle.
    let mut visited: Vec<bool> = Vec::new();
    let mut bfs_stack: Vec<usize> = Vec::new();
    let mut edge_corner_map: HashMap<(u32, u32), usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut root_to_pt: HashMap<usize, u32> = HashMap::new();
    let mut pending_updates: Vec<(u32, u32, u32)> = Vec::new();

    for pt_idx in 0..pt_count {
        if !point_was_welded.get(pt_idx).copied().unwrap_or(false) {
            continue;
        }
        let start = vert_offsets[pt_idx];
        let end = vert_offsets[pt_idx + 1];
        let corners = &vert_corners[start..end];
        let deg = corners.len();
        if deg <= 1 {
            continue;
        }
        let pt_u32 = pt_idx as u32;

        // Fast manifold check when this vertex has no `> 2`-face overflow edge.
        let has_overflow_here = has_non_manifold_edge && overflow_vert_pairs.contains_key(&pt_u32);
        if !has_overflow_here {
            visited.clear();
            visited.resize(deg, false);
            bfs_stack.clear();
            visited[0] = true;
            bfs_stack.push(0);
            let mut seen = 1usize;

            let use_map = deg > 16;
            if use_map {
                edge_corner_map.clear();
                for (i, &(fi, slot)) in corners.iter().enumerate() {
                    let pts = topo.face_pts(fi as usize);
                    let n = pts.len();
                    let s = slot as usize;
                    edge_corner_map.insert((fi, pts[(s + n - 1) % n]), i);
                    edge_corner_map.insert((fi, pts[(s + 1) % n]), i);
                }
            }

            while let Some(ci) = bfs_stack.pop() {
                let (fi, slot) = corners[ci];
                let pts = topo.face_pts(fi as usize);
                let n = pts.len();
                let s = slot as usize;
                let prev_pt = pts[(s + n - 1) % n];
                let next_pt = pts[(s + 1) % n];
                for nbr_pt in [prev_pt, next_pt] {
                    if nbr_pt == pt_u32 {
                        continue;
                    }
                    let key = if pt_u32 < nbr_pt {
                        (pt_u32, nbr_pt)
                    } else {
                        (nbr_pt, pt_u32)
                    };
                    if let Some(es) = edge_slots.get(&key)
                        && es.count == 2
                        && es.t0 != es.t1
                    {
                        let other_fi = if es.t0 == fi {
                            es.t1
                        } else if es.t1 == fi {
                            es.t0
                        } else {
                            continue;
                        };
                        let other_ci = if use_map {
                            edge_corner_map.get(&(other_fi, nbr_pt)).copied()
                        } else {
                            corners.iter().position(|&(cf, c_slot)| {
                                if cf != other_fi {
                                    return false;
                                }
                                let cpts = topo.face_pts(cf as usize);
                                let cn = cpts.len();
                                let cs = c_slot as usize;
                                cpts[(cs + cn - 1) % cn] == nbr_pt || cpts[(cs + 1) % cn] == nbr_pt
                            })
                        };
                        if let Some(oci) = other_ci
                            && !visited[oci]
                        {
                            visited[oci] = true;
                            seen += 1;
                            bfs_stack.push(oci);
                        }
                    }
                }
            }

            if seen == deg {
                continue;
            }
        }

        // Slow path: vertex has `> 1` manifold fan (pinch vertex or kissing non-manifold edge).
        // Key by `(face_idx, neighbor_pt)` so figure-8 OBJ n-gons hitting `pt_u32` twice never alias.
        edge_corner_map.clear();
        parent.clear();
        for (i, &(fi, slot)) in corners.iter().enumerate() {
            let pts = topo.face_pts(fi as usize);
            let n = pts.len();
            let s = slot as usize;
            edge_corner_map.insert((fi, pts[(s + n - 1) % n]), i);
            edge_corner_map.insert((fi, pts[(s + 1) % n]), i);
            parent.push(i);
        }

        // Union across 2-face edges incident to `pt_u32`.
        for (i, &(fi, slot)) in corners.iter().enumerate() {
            let pts = topo.face_pts(fi as usize);
            let n = pts.len();
            let s = slot as usize;
            let prev_pt = pts[(s + n - 1) % n];
            let next_pt = pts[(s + 1) % n];
            for nbr_pt in [prev_pt, next_pt] {
                if nbr_pt == pt_u32 {
                    continue;
                }
                let key = if pt_u32 < nbr_pt {
                    (pt_u32, nbr_pt)
                } else {
                    (nbr_pt, pt_u32)
                };
                if let Some(es) = edge_slots.get(&key)
                    && es.count == 2
                    && es.t0 != es.t1
                {
                    let other_fi = if es.t0 == fi {
                        es.t1
                    } else if es.t1 == fi {
                        es.t0
                    } else {
                        continue;
                    };
                    if let Some(&other_i) = edge_corner_map.get(&(other_fi, nbr_pt)) {
                        let ra = dsu_find(&mut parent, i);
                        let rb = dsu_find(&mut parent, other_i);
                        if ra != rb {
                            parent[rb] = ra;
                        }
                    }
                }
            }
        }

        // Union across radial-paired overflow edges incident to `pt_u32`.
        if let Some(extra) = overflow_vert_pairs.get(&pt_u32) {
            for &(ta, tb, edge_nbr) in extra {
                if let (Some(&ia), Some(&ib)) = (
                    edge_corner_map.get(&(ta, edge_nbr)),
                    edge_corner_map.get(&(tb, edge_nbr)),
                ) {
                    let ra = dsu_find(&mut parent, ia);
                    let rb = dsu_find(&mut parent, ib);
                    if ra != rb {
                        parent[rb] = ra;
                    }
                }
            }
        }

        root_to_pt.clear();
        let mut first_root = None;
        for i in 0..deg {
            let r = dsu_find(&mut parent, i);
            if first_root.is_none() {
                first_root = Some(r);
                root_to_pt.insert(r, pt_u32);
            } else if let Entry::Vacant(e) = root_to_pt.entry(r) {
                if positions.len().saturating_add(reserved_markers) >= max_points {
                    return Err(make_err(format!(
                        "imported vertex count exceeds safety budget ({max_points})"
                    )));
                }
                let new_pt = u32::try_from(positions.len())
                    .map_err(|_| make_err("imported point count exceeds u32::MAX".into()))?;
                positions.push(positions[pt_idx]);
                e.insert(new_pt);
            }
        }

        if root_to_pt.len() > 1 {
            for (i, &(fi, slot)) in corners.iter().enumerate() {
                let r = dsu_find(&mut parent, i);
                let assigned = root_to_pt[&r];
                if assigned != pt_u32 {
                    pending_updates.push((fi, slot, assigned));
                }
            }
        }
    }

    for (fi, slot, assigned) in pending_updates {
        topo.set_corner(fi as usize, slot as usize, assigned);
    }

    Ok(())
}
