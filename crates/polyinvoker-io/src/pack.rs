use std::collections::{BTreeMap, HashMap};

use glam::{Quat, Vec3};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, ContentHash, Geometry, PrimKind};
use serde::Serialize;

use crate::error::IoError;
use crate::glb::{
    CompiledMesh, GlbExportOptions, GltfBuilder, GltfNode, pack_gltf_root_to_glb_bytes,
};

/// A compiled geometry archetype registered into a shared multi-variant scene pack.
#[derive(Debug, Clone)]
pub struct PackedAssetEntry<'a> {
    pub id: String,
    pub geometry: &'a Geometry,
}

/// One scene placement of a registered archetype inside a shared multi-variant `.glb`.
#[derive(Debug, Clone)]
pub struct ScenePlacement {
    pub asset_id: String,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub tint: Option<[f32; 4]>,
}

/// Telemetry returned by [`compile_shared_scene_glb`] summarizing deduplication and GPU batching.
#[derive(Debug, Clone, Serialize)]
pub struct SharedPackStats {
    pub unique_meshes: usize,
    pub unique_materials: usize,
    pub deduplicated_mesh_hits: usize,
    pub total_placements: usize,
    pub total_gpu_instances: usize,
    pub draw_call_batches: usize,
    pub glb_bytes: usize,
}

struct PackedProtoInstance {
    compiled: CompiledMesh,
    name: String,
    translation: Vec3,
    rotation: Quat,
    scale: Vec3,
    tint: Option<[f32; 4]>,
}

struct CompiledAssetParts {
    direct_mesh: Option<(CompiledMesh, String)>,
    proto_instances: Vec<PackedProtoInstance>,
}

/// Compiles multiple procedural asset variants and scene placements into a single compact `.glb`
/// where identical meshes and packed prototypes across ALL variants are deduplicated by
/// [`ContentHash`] and batched into `EXT_mesh_gpu_instancing` draw calls.
///
/// Emits two glTF scenes sharing the exact same mesh buffers:
/// - `scenes[0]` (`"scene"`): the full placed courtyard/environment with GPU instancing.
/// - `scenes[1]` (`"prototypes"`): each unique deduplicated mesh laid out in a clean row for inspection.
pub fn compile_shared_scene_glb(
    assets: &[PackedAssetEntry<'_>],
    placements: &[ScenePlacement],
    options: GlbExportOptions,
) -> Result<(Vec<u8>, SharedPackStats), IoError> {
    let mut builder = GltfBuilder::new(options);
    let mut hash_to_mesh: HashMap<ContentHash, (CompiledMesh, String, Vec3)> = HashMap::new();
    let mut compiled_assets: HashMap<String, CompiledAssetParts> = HashMap::new();
    let mut unique_gallery: Vec<(CompiledMesh, String, Vec3)> = Vec::new();
    let mut dedup_hits = 0usize;

    for entry in assets {
        if entry.geometry.has_nan_or_inf() {
            return Err(IoError::NonFiniteGeometry(format!(
                "cannot pack non-finite geometry for asset '{}'",
                entry.id
            )));
        }
        let geo = entry.geometry;
        let mut poly_prims: Vec<usize> = Vec::new();
        let mut inst_prims: Vec<usize> = Vec::new();
        for prim_idx in 0..geo.prim_count() {
            match geo.topology.prim_kind(prim_idx) {
                PrimKind::Polygon => {
                    if geo.topology.prim_vertex_range(prim_idx).len() >= 3 {
                        poly_prims.push(prim_idx);
                    }
                }
                PrimKind::Instance { .. } => inst_prims.push(prim_idx),
                PrimKind::Polyline { .. } => {}
            }
        }

        // 1. Direct polygon surface (deduplicated by content hash when identical across variants)
        let direct_mesh = if !poly_prims.is_empty() {
            let key = geo.content_hash();
            if let Some(&(existing, ref name, _)) = hash_to_mesh.get(&key) {
                dedup_hits += 1;
                Some((existing, name.clone()))
            } else if let Some(compiled) =
                builder.compile_polygon_mesh(geo, &poly_prims, entry.id.clone())
            {
                let size = geo
                    .compute_bounds()
                    .map_or(Vec3::ONE, |b| Vec3::from_array(b.size()));
                hash_to_mesh.insert(key, (compiled, entry.id.clone(), size));
                unique_gallery.push((compiled, entry.id.clone(), size));
                Some((compiled, entry.id.clone()))
            } else {
                None
            }
        } else {
            None
        };

        // 2. Nested packed prototypes (e.g. foliage card clusters shared across all tree archetypes!)
        let inst_tints = geo
            .get_attrib(AttributeDomain::Point, "instance_tint")
            .and_then(AttributeColumn::as_vec4);
        let mut local_proto_compiled: HashMap<u32, (CompiledMesh, String)> = HashMap::new();
        let mut proto_instances = Vec::with_capacity(inst_prims.len());
        for prim_idx in inst_prims {
            let Some((proto_id, t, r, s)) = geo.instance_trs(prim_idx) else {
                continue;
            };
            let local_tint = inst_tints.and_then(|ts| {
                geo.topology
                    .prim_points(prim_idx)
                    .first()
                    .and_then(|&pt| ts.get(pt as usize))
                    .map(|c| c.to_array())
            });
            let Some(proto_geo) = geo.prototypes.get(proto_id as usize) else {
                continue;
            };
            let (compiled, name) = if let Some(found) = local_proto_compiled.get(&proto_id) {
                found.clone()
            } else {
                let p_hash = proto_geo.content_hash();
                if let Some(&(existing, ref existing_name, _)) = hash_to_mesh.get(&p_hash) {
                    dedup_hits += 1;
                    let pair = (existing, existing_name.clone());
                    local_proto_compiled.insert(proto_id, pair.clone());
                    pair
                } else {
                    let all_prims: Vec<usize> = (0..proto_geo.prim_count()).collect();
                    let pname = format!("{}_proto_{}", entry.id, proto_id);
                    let Some(c) =
                        builder.compile_polygon_mesh(proto_geo, &all_prims, pname.clone())
                    else {
                        continue;
                    };
                    let size = proto_geo
                        .compute_bounds()
                        .map_or(Vec3::ONE, |b| Vec3::from_array(b.size()));
                    hash_to_mesh.insert(p_hash, (c, pname.clone(), size));
                    unique_gallery.push((c, pname.clone(), size));
                    let pair = (c, pname);
                    local_proto_compiled.insert(proto_id, pair.clone());
                    pair
                }
            };
            proto_instances.push(PackedProtoInstance {
                compiled,
                name,
                translation: t,
                rotation: r,
                scale: s,
                tint: local_tint,
            });
        }

        compiled_assets.insert(
            entry.id.clone(),
            CompiledAssetParts {
                direct_mesh,
                proto_instances,
            },
        );
    }

    // Batch every placed occurrence of every unique mesh across the entire scene!
    type BatchEntry = (
        CompiledMesh,
        String,
        Vec<(Vec3, Quat, Vec3, Option<[f32; 4]>)>,
    );
    let mut batches: BTreeMap<usize, BatchEntry> = BTreeMap::new();
    let mut total_gpu_instances = 0usize;

    for placement in placements {
        let Some(parts) = compiled_assets.get(&placement.asset_id) else {
            continue;
        };
        let tp = placement.translation;
        let rp = polyinvoker_geo::normalize_quat_safe(placement.rotation);
        let sp = placement.scale;

        if let Some((compiled, ref name)) = parts.direct_mesh {
            batches
                .entry(compiled.mesh_idx)
                .or_insert_with(|| (compiled, name.clone(), Vec::new()))
                .2
                .push((tp, rp, sp, placement.tint));
            total_gpu_instances += 1;
        }
        for inst in &parts.proto_instances {
            let tw = tp + rp * (sp * inst.translation);
            let rw = polyinvoker_geo::normalize_quat_safe(rp * inst.rotation);
            let sw = sp * inst.scale;
            let combined_tint = match (placement.tint, inst.tint) {
                (Some(a), Some(b)) => Some([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            batches
                .entry(inst.compiled.mesh_idx)
                .or_insert_with(|| (inst.compiled, inst.name.clone(), Vec::new()))
                .2
                .push((tw, rw, sw, combined_tint));
            total_gpu_instances += 1;
        }
    }

    let mut main_scene_nodes = Vec::new();
    let mut draw_call_batches = 0usize;
    for (_, (compiled, name, instances)) in batches {
        if options.gpu_instancing {
            if let Some(node_idx) =
                builder.emit_gpu_instanced_node(name, compiled, &instances, None)
            {
                main_scene_nodes.push(node_idx);
                draw_call_batches += 1;
            }
        } else {
            for (idx, (t, r, s, _)) in instances.into_iter().enumerate() {
                let (tf, rf, sf) = compiled.compose_trs(t, r, s);
                let node_idx = builder.nodes.len();
                builder.nodes.push(GltfNode {
                    name: format!("{name}_{idx}"),
                    mesh: Some(compiled.mesh_idx),
                    translation: (tf.length_squared() > 1e-12).then(|| tf.to_array()),
                    rotation: (rf.angle_between(Quat::IDENTITY) > 1e-6).then(|| rf.to_array()),
                    scale: ((sf - Vec3::ONE).length_squared() > 1e-12).then(|| sf.to_array()),
                    extensions: None,
                    extras: None,
                });
                main_scene_nodes.push(node_idx);
                draw_call_batches += 1;
            }
        }
    }

    // Build Scene 1 ("prototypes"): zero extra binary geometry bytes, lays out all unique deduplicated meshes!
    let mut gallery_nodes = Vec::with_capacity(unique_gallery.len());
    let mut cursor_x = 0.0f32;
    for (compiled, name, size) in unique_gallery {
        let span = size.x.max(size.z).clamp(0.8, 8.0);
        let pos = Vec3::new(cursor_x + span * 0.5, 0.0, 0.0);
        cursor_x += span + 1.4;
        let (tf, rf, sf) = compiled.compose_trs(pos, Quat::IDENTITY, Vec3::ONE);
        let node_idx = builder.nodes.len();
        builder.nodes.push(GltfNode {
            name: format!("proto_gallery_{name}"),
            mesh: Some(compiled.mesh_idx),
            translation: (tf.length_squared() > 1e-12).then(|| tf.to_array()),
            rotation: (rf.angle_between(Quat::IDENTITY) > 1e-6).then(|| rf.to_array()),
            scale: ((sf - Vec3::ONE).length_squared() > 1e-12).then(|| sf.to_array()),
            extensions: None,
            extras: None,
        });
        gallery_nodes.push(node_idx);
    }

    let unique_meshes = builder.mesh_count();
    let unique_materials = builder.material_count();
    let mut scenes = Vec::new();
    if !main_scene_nodes.is_empty() {
        scenes.push((Some("scene".to_string()), main_scene_nodes));
    }
    if !gallery_nodes.is_empty() {
        scenes.push((Some("prototypes".to_string()), gallery_nodes));
    }
    let (root, bin) = builder.finalize_with_scenes(scenes);
    let glb_bytes = pack_gltf_root_to_glb_bytes(root, bin)?;

    let stats = SharedPackStats {
        unique_meshes,
        unique_materials,
        deduplicated_mesh_hits: dedup_hits,
        total_placements: placements.len(),
        total_gpu_instances,
        draw_call_batches,
        glb_bytes: glb_bytes.len(),
    };
    Ok((glb_bytes, stats))
}
