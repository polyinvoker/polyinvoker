use std::sync::Arc;

use glam::{Quat, Vec2, Vec3, Vec4};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry, PrimKind, Topology};
use polyinvoker_io::*;

fn sample_quad_geo() -> Geometry {
    let mut geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, -1.0),
        ],
        &[vec![0, 1, 2, 3]],
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
        ]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Point,
        "Cd",
        AttributeColumn::from_vec4(vec![Vec4::new(0.4, 0.2, 0.7, 0.1); 4]),
    )
    .unwrap();
    geo
}

#[test]
fn obj_export_writes_vertices_uvs_normals_and_quad_face() {
    let geo = sample_quad_geo();
    let obj = to_obj_string(&geo);
    assert!(obj.contains("v -1.000000 0.000000 -1.000000"));
    assert!(obj.contains("vt 1.000000 1.000000"));
    assert!(obj.contains("vn 0.000000 1.000000 0.000000"));
    assert!(obj.contains("f 1/1/1 2/2/1 3/3/1 4/4/1"));
}

#[test]
fn glb_omits_color0_when_no_cd_and_splits_materials_and_roundtrips() {
    let mut geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
        ],
        &[vec![0, 2, 1], vec![1, 2, 3]],
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "material",
        AttributeColumn::from_strings(vec!["concrete".to_string(), "rust".to_string()]),
    )
    .unwrap();
    geo.set_gltf_extras_json(r#"{"custom_flag":1}"#);

    let glb = to_glb_bytes(&geo).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_val: serde_json::Value = serde_json::from_slice(&glb[20..(20 + json_len)]).unwrap();

    // No @Cd -> COLOR_0 MUST be omitted!
    assert!(json_val["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"].is_null());
    // 2 material slots -> 2 materials & 2 GltfPrimitives!
    assert_eq!(json_val["materials"].as_array().unwrap().len(), 2);
    assert_eq!(
        json_val["meshes"][0]["primitives"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    // Detail gltf_extras JSON merges cleanly onto node.extras
    assert_eq!(json_val["nodes"][0]["extras"]["custom_flag"], 1);

    // Round-trip via import_glb_bytes preserves welded points, materials, and generic `extra_*` attrs!
    let reimported = import_glb_bytes(&glb, 1e-5).unwrap();
    reimported.validate().unwrap();
    assert_eq!(reimported.point_count(), 4);
    assert_eq!(reimported.prim_count(), 2);
    assert_eq!(
        reimported
            .get_attrib(AttributeDomain::Primitive, "extra_custom_flag")
            .and_then(AttributeColumn::as_i32),
        Some(&[1, 1][..])
    );
    let mats = reimported
        .get_attrib(AttributeDomain::Primitive, "material")
        .unwrap()
        .as_strings()
        .unwrap();
    assert!(mats.contains(&"concrete".to_string()));
    assert!(mats.contains(&"rust".to_string()));
    assert!(
        reimported
            .get_attrib(AttributeDomain::Vertex, "Cd")
            .is_none()
    );
}

#[test]
fn glb_exports_packed_instances_sharing_single_prototype_mesh() {
    let mut proto = sample_quad_geo();
    proto
        .insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec!["concrete".to_string()]),
        )
        .unwrap();

    let topo = Topology::from_raw(
        vec![0, 1, 2],
        vec![0, 1, 2, 3],
        vec![PrimKind::Instance { asset_id: 0 }; 3],
    )
    .unwrap();
    let mut inst_geo = Geometry::from_raw(
        vec![
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        ],
        topo,
    )
    .unwrap();
    inst_geo.prototypes.push(Arc::new(proto));
    inst_geo
        .insert_attrib(
            AttributeDomain::Point,
            "pscale",
            AttributeColumn::from_f32(vec![0.5, 1.0, 1.5]),
        )
        .unwrap();
    inst_geo
        .insert_attrib(
            AttributeDomain::Point,
            "orient",
            AttributeColumn::from_quat(vec![
                Quat::IDENTITY,
                Quat::from_rotation_y(0.5),
                Quat::IDENTITY,
            ]),
        )
        .unwrap();

    let glb = to_glb_bytes(&inst_geo).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_val: serde_json::Value = serde_json::from_slice(&glb[20..(20 + json_len)]).unwrap();

    assert_eq!(json_val["meshes"].as_array().unwrap().len(), 1);
    assert_eq!(json_val["nodes"].as_array().unwrap().len(), 3);
    for nd in json_val["nodes"].as_array().unwrap() {
        assert_eq!(nd["mesh"], 0);
    }
}

#[test]
fn glb_compact_u16_u8color_and_khr_quantized_normals_roundtrip() {
    let geo = sample_quad_geo();
    let uncomp = to_glb_bytes_with_options(
        &geo,
        GlbExportOptions {
            auto_u16_indices: false,
            compact_color_u8: false,
            prune_zero_uvs: false,
            quantize_mesh: false,
            gpu_instancing: false,
            ..GlbExportOptions::default()
        },
    )
    .unwrap();
    let core_compact = to_glb_bytes(&geo).unwrap();
    let quantized = to_glb_bytes_with_options(&geo, GlbExportOptions::quantized()).unwrap();

    assert!(core_compact.len() < uncomp.len());

    let q_jlen = u32::from_le_bytes(quantized[12..16].try_into().unwrap()) as usize;
    let q_json: serde_json::Value = serde_json::from_slice(&quantized[20..(20 + q_jlen)]).unwrap();
    assert_eq!(q_json["extensionsUsed"][0], "KHR_mesh_quantization");
    // Indices accessor uses UNSIGNED_SHORT (5123)
    assert_eq!(q_json["accessors"][0]["componentType"], 5123);
    // POSITION accessor uses SHORT (5122) normalized with byteStride = 8
    assert_eq!(q_json["accessors"][1]["componentType"], 5122);
    assert_eq!(q_json["accessors"][1]["normalized"], true);
    assert_eq!(q_json["bufferViews"][1]["byteStride"], 8);
    // Normal accessor uses BYTE (5120) normalized with byteStride = 4
    assert_eq!(q_json["accessors"][2]["componentType"], 5120);
    assert_eq!(q_json["accessors"][2]["normalized"], true);
    assert_eq!(q_json["bufferViews"][2]["byteStride"], 4);
    // TEXCOORD_0 accessor uses UNSIGNED_SHORT (5123) normalized (all UVs in [0,1])
    assert_eq!(q_json["accessors"][3]["componentType"], 5123);
    assert_eq!(q_json["accessors"][3]["normalized"], true);
    // COLOR_0 accessor uses UNSIGNED_BYTE (5121) normalized
    assert_eq!(q_json["accessors"][4]["componentType"], 5121);
    assert_eq!(q_json["accessors"][4]["normalized"], true);

    // Round-trip via import_glb_bytes decodes quantized positions, normals, UVs & u8 colors accurately!
    let reimported = import_glb_bytes(&quantized, 1e-4).unwrap();
    assert_eq!(reimported.point_count(), 4);
    let bounds = reimported.compute_bounds().unwrap();
    assert!((bounds.min[0] - (-1.0)).abs() < 1e-3 && (bounds.max[0] - 1.0).abs() < 1e-3);
    assert!((bounds.min[2] - (-1.0)).abs() < 1e-3 && (bounds.max[2] - 1.0).abs() < 1e-3);
    let norms = reimported
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    assert!((norms[0].y - 1.0).abs() < 0.02);
    let cds = reimported
        .get_attrib(AttributeDomain::Vertex, "Cd")
        .unwrap()
        .as_vec4()
        .unwrap();
    assert!((cds[0].x - 0.4).abs() < 0.01);
    assert!((cds[0].w - 0.1).abs() < 0.01);
}

#[test]
fn glb_gpu_instancing_and_position_quantization_roundtrip() {
    let proto = sample_quad_geo();
    let topo = Topology::from_raw(
        vec![0, 1, 2],
        vec![0, 1, 2, 3],
        vec![
            PrimKind::Instance { asset_id: 0 },
            PrimKind::Instance { asset_id: 0 },
            PrimKind::Instance { asset_id: 0 },
        ],
    )
    .unwrap();
    let mut geo = Geometry::from_raw(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.0, 1.0, 0.0),
            Vec3::new(-2.0, 0.5, 4.0),
        ],
        topo,
    )
    .unwrap();
    geo.prototypes.push(Arc::new(proto));

    let bytes = to_glb_bytes_with_options(&geo, GlbExportOptions::compact_instanced()).unwrap();
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&bytes[20..(20 + jlen)]).unwrap();
    assert_eq!(json["meshes"].as_array().unwrap().len(), 1);
    assert_eq!(json["nodes"].as_array().unwrap().len(), 1);
    let ext = &json["nodes"][0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
    assert!(ext["TRANSLATION"].is_u64());
    assert!(ext["ROTATION"].is_u64());
    assert!(ext["SCALE"].is_u64());
    let used: Vec<&str> = json["extensionsUsed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(used.contains(&"KHR_mesh_quantization"));
    assert!(used.contains(&"EXT_mesh_gpu_instancing"));

    let reimported = import_glb_bytes(&bytes, 1e-4).unwrap();
    assert_eq!(reimported.prim_count(), 6); // 3 instances * 2 tris/quad
    let bounds = reimported.compute_bounds().unwrap();
    assert!((bounds.min[0] - (-3.0)).abs() < 1e-2);
    assert!((bounds.max[0] - 4.0).abs() < 1e-2);
    assert!((bounds.max[2] - 5.0).abs() < 1e-2);
}

#[test]
fn glb_empty_markers_roundtrip_and_usda_exports_mesh_instancer_and_markers() {
    let mut proto = sample_quad_geo();
    proto
        .insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec!["bark".to_string()]),
        )
        .unwrap();

    // Build a geometry with 1 polygon face, 1 packed instance, and 2 gameplay empty markers!
    let topo = Topology::from_raw(
        vec![0, 1, 2, 3, 4],
        vec![0, 4, 5],
        vec![PrimKind::Polygon, PrimKind::Instance { asset_id: 0 }],
    )
    .unwrap();
    let mut geo = Geometry::from_raw(
        vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(0.0, 1.5, 0.0),  // packed instance anchor
            Vec3::new(-2.5, 0.2, 1.2), // ivy_seed_0 marker
            Vec3::new(0.0, 9.0, 0.0),  // tree_canopy_bus marker
        ],
        topo,
    )
    .unwrap();
    geo.prototypes.push(Arc::new(proto));
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "material",
        AttributeColumn::from_strings(vec!["asphalt".to_string(), String::new()]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Point,
        "marker",
        AttributeColumn::from_strings(vec![
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            "ivy_seed_0".to_string(),
            "tree_canopy_bus".to_string(),
        ]),
    )
    .unwrap();
    let wall_rot = Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
    geo.insert_attrib(
        AttributeDomain::Point,
        "orient",
        AttributeColumn::from_quat(vec![
            Quat::IDENTITY,
            Quat::IDENTITY,
            Quat::IDENTITY,
            Quat::IDENTITY,
            Quat::from_rotation_y(0.4),
            wall_rot,
            Quat::IDENTITY,
        ]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Point,
        "scale",
        AttributeColumn::from_vec3(vec![
            Vec3::ONE,
            Vec3::ONE,
            Vec3::ONE,
            Vec3::ONE,
            Vec3::splat(1.2),
            Vec3::ONE,
            Vec3::splat(1.4),
        ]),
    )
    .unwrap();

    // 1. Verify .glb export creates meshless empty GltfNodes for ivy_seed_0 & tree_canopy_bus
    let glb = to_glb_bytes(&geo).unwrap();
    let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..(20 + jlen)]).unwrap();
    let nodes = gltf["nodes"].as_array().unwrap();
    // 1 asphalt mesh node + 1 packed instance node + 2 empty marker nodes = 4 nodes
    assert_eq!(nodes.len(), 4);
    let ivy_node = nodes.iter().find(|n| n["name"] == "ivy_seed_0").unwrap();
    assert!(
        ivy_node["mesh"].is_null(),
        "marker node must NOT have a mesh"
    );
    assert!(ivy_node["rotation"].is_array());
    let canopy_node = nodes
        .iter()
        .find(|n| n["name"] == "tree_canopy_bus")
        .unwrap();
    assert!(canopy_node["mesh"].is_null());
    assert_eq!(canopy_node["translation"][1], 9.0);

    // Round-trip via import_glb_bytes recovers empty marker points!
    let reimported = import_glb_bytes(&glb, 1e-5).unwrap();
    let rem_markers = reimported
        .get_attrib(AttributeDomain::Point, "marker")
        .unwrap()
        .as_strings()
        .unwrap();
    assert!(rem_markers.contains(&"ivy_seed_0".to_string()));
    assert!(rem_markers.contains(&"tree_canopy_bus".to_string()));

    // 2. Verify .usda ASCII OpenUSD output contains UsdPreviewSurface, Mesh, PointInstancer, and Xform markers
    let usda = to_usda_string(&geo);
    assert!(usda.starts_with("#usda 1.0"));
    assert!(usda.contains("upAxis = \"Y\""));
    assert!(usda.contains("def Material \"asphalt\""));
    assert!(usda.contains("def Material \"bark\""));
    assert!(usda.contains("def PointInstancer \"Instances\""));
    assert!(usda.contains("quath[] orientations ="));
    assert!(usda.contains("def Xform \"ivy_seed_0\""));
    assert!(usda.contains("def Xform \"tree_canopy_bus\""));
    assert!(usda.contains("custom string polyinvoker:marker = \"tree_canopy_bus\""));
}

#[test]
fn glb_decodes_ext_meshopt_compression_filters_nodes_and_splits_node_names() {
    // 1. Build a 2-node geometry split cleanly via generic Primitive `@node_name`
    let mut g = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(11.0, 0.0, 0.0),
            Vec3::new(10.5, 1.0, 0.0),
        ],
        &[vec![0, 3, 2, 1], vec![4, 5, 6]],
    )
    .unwrap();
    g.insert_attrib(
        AttributeDomain::Primitive,
        "node_name",
        AttributeColumn::from_strings(vec!["variant_0".to_string(), "variant_1".to_string()]),
    )
    .unwrap();
    g.insert_attrib(
        AttributeDomain::Primitive,
        "material",
        AttributeColumn::from_strings(vec!["concrete".to_string(), "brick".to_string()]),
    )
    .unwrap();

    let exported_glb = to_glb_bytes(&g).unwrap();
    let jlen = u32::from_le_bytes(exported_glb[12..16].try_into().unwrap()) as usize;
    let gltf_val: serde_json::Value =
        serde_json::from_slice(&exported_glb[20..(20 + jlen)]).unwrap();
    let node_names: Vec<&str> = gltf_val["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n["name"].as_str().unwrap())
        .collect();
    assert_eq!(node_names, vec!["variant_0", "variant_1"]);

    // Test node_prefix & bounds_clip filtering
    let filtered_node = import_glb_bytes_with_options(
        &exported_glb,
        &GlbImportOptions {
            weld_distance: 1e-5,
            node_prefixes: vec!["variant_1".to_string()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(filtered_node.prim_count(), 1);
    assert_eq!(filtered_node.positions()[0].x.round(), 10.0);

    let filtered_bounds = import_glb_bytes_with_options(
        &exported_glb,
        &GlbImportOptions {
            weld_distance: 1e-5,
            bounds_clip: Some((Vec3::new(-1.0, -1.0, -1.0), Vec3::new(2.0, 2.0, 2.0))),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(filtered_bounds.prim_count(), 2); // Quad split into 2 tris!

    // 2. Construct a real EXT_meshopt_compression GLB (compressed POSITION/NORMAL with OCTAHEDRAL + TRIANGLES)
    // Layout: 3 verts forming a triangle (0,0,0), (1,0,0), (0,1,0) with +Z normals in OCTAHEDRAL i8x4
    let raw_pos_f32: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut raw_pos_bytes = Vec::new();
    for f in raw_pos_f32 {
        raw_pos_bytes.extend_from_slice(&f.to_le_bytes());
    }
    let mut enc_pos = vec![0u8; meshoptimizer::encode_vertex_buffer_bound(3, 12).unwrap()];
    let pos_cap = enc_pos.len();
    let enc_pos_len =
        meshoptimizer::encode_vertex_buffer(&mut enc_pos, pos_cap, &raw_pos_bytes, 3, 12).unwrap();
    enc_pos.truncate(enc_pos_len);

    // Normal (0, 0, 1) -> OCTAHEDRAL i8x4: [0, 0, 127, 0]
    let raw_norm_bytes = vec![0u8, 0, 127, 0, 0, 0, 127, 0, 0, 0, 127, 0];
    let mut enc_norm = vec![0u8; meshoptimizer::encode_vertex_buffer_bound(3, 4).unwrap()];
    let norm_cap = enc_norm.len();
    let enc_norm_len =
        meshoptimizer::encode_vertex_buffer(&mut enc_norm, norm_cap, &raw_norm_bytes, 3, 4)
            .unwrap();
    enc_norm.truncate(enc_norm_len);

    let raw_indices: [u16; 3] = [0, 1, 2];
    let mut enc_idx = vec![0u8; meshoptimizer::encode_index_buffer_bound(3, 3).unwrap()];
    let idx_cap = enc_idx.len();
    let enc_idx_len =
        meshoptimizer::encode_index_buffer(&mut enc_idx, idx_cap, &raw_indices, 3).unwrap();
    enc_idx.truncate(enc_idx_len);

    let mut bin = Vec::new();
    let pos_off = bin.len();
    bin.extend_from_slice(&enc_pos);
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let norm_off = bin.len();
    bin.extend_from_slice(&enc_norm);
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let idx_off = bin.len();
    bin.extend_from_slice(&enc_idx);
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let meshopt_gltf = serde_json::json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["EXT_meshopt_compression", "KHR_mesh_quantization"],
        "extensionsRequired": ["EXT_meshopt_compression", "KHR_mesh_quantization"],
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "compressed_tri", "mesh": 0 }],
        "materials": [{ "name": "concrete" }],
        "meshes": [{
            "name": "compressed_tri",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0,
                "mode": 4
            }]
        }],
        "accessors": [
            { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "byteOffset": 0, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "byteOffset": 0, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "bufferViews": [
            {
                "buffer": 1, "byteOffset": 0, "byteLength": 36, "byteStride": 12, "target": 34962,
                "extensions": { "EXT_meshopt_compression": { "buffer": 0, "byteOffset": pos_off, "byteLength": enc_pos.len(), "byteStride": 12, "count": 3, "mode": "ATTRIBUTES" } }
            },
            {
                "buffer": 1, "byteOffset": 0, "byteLength": 12, "byteStride": 4, "target": 34962,
                "extensions": { "EXT_meshopt_compression": { "buffer": 0, "byteOffset": norm_off, "byteLength": enc_norm.len(), "byteStride": 4, "count": 3, "mode": "ATTRIBUTES", "filter": "OCTAHEDRAL" } }
            },
            {
                "buffer": 1, "byteOffset": 0, "byteLength": 6, "target": 34963,
                "extensions": { "EXT_meshopt_compression": { "buffer": 0, "byteOffset": idx_off, "byteLength": enc_idx.len(), "byteStride": 2, "count": 3, "mode": "TRIANGLES" } }
            }
        ],
        "buffers": [{ "byteLength": bin.len() }, { "byteLength": 54 }]
    });
    let mut json_bytes = serde_json::to_vec(&meshopt_gltf).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut meshopt_glb = Vec::with_capacity(total);
    meshopt_glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    meshopt_glb.extend_from_slice(&2u32.to_le_bytes());
    meshopt_glb.extend_from_slice(&(total as u32).to_le_bytes());
    meshopt_glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    meshopt_glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    meshopt_glb.extend_from_slice(&json_bytes);
    meshopt_glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    meshopt_glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    meshopt_glb.extend_from_slice(&bin);

    let decoded = import_glb_bytes(&meshopt_glb, 1e-5).unwrap();
    decoded.validate().unwrap();
    assert_eq!(decoded.point_count(), 3);
    assert_eq!(decoded.prim_count(), 1);
    let n0 = decoded
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap()[0];
    assert!(
        (n0.z - 1.0).abs() < 0.02,
        "expected octahedral +Z normal, got {n0:?}"
    );
}

#[test]
fn sim_ready_colliders_export_physics_in_glb_and_usda() {
    let mut geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        &[vec![0, 1, 2, 3]],
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "collider",
        AttributeColumn::from_i32(vec![1]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "collider_part",
        AttributeColumn::from_i32(vec![2]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "node_name",
        AttributeColumn::from_strings(vec!["collider_2".to_string()]),
    )
    .unwrap();

    let glb = to_glb_bytes(&geo).unwrap();
    let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..(20 + jlen)]).unwrap();
    let node = &gltf["nodes"][0];
    assert_eq!(node["name"], "collider_2");
    assert_eq!(node["extras"]["collider"], 1);
    assert_eq!(node["extras"]["collider_part"], 2);

    let usda = to_usda_string(&geo);
    assert!(usda.contains("def Mesh \"collider_2\""));
    assert!(usda.contains("PhysicsCollisionAPI"));
    assert!(usda.contains("PhysicsMeshCollisionAPI"));
    assert!(usda.contains("physics:approximation = \"convexHull\""));
    assert!(usda.contains("polyinvoker:collider_part = 2"));
}

fn wrap_gltf_json_and_bin_as_glb(gltf: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(gltf).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin_padded);
    out
}

#[test]
fn glb_importer_rejects_malformed_cycles_short_attributes_oob_and_zero_stride() {
    // 1. Node hierarchy cycle
    let cyclic = wrap_gltf_json_and_bin_as_glb(
        &serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "children": [1] },
                { "children": [0] }
            ]
        }),
        &[],
    );
    assert!(import_glb_bytes(&cyclic, 0.0).is_err());

    // Build shared 3-vertex triangle buffer: 36B POSITION + 24B short NORMAL + 6B INDICES = 66B
    let mut bin = Vec::new();
    for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for f in v {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    for v in [[0.0f32, 0.0, 1.0], [0.0, 0.0, 1.0]] {
        for f in v {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    for idx in [0u16, 1, 2] {
        bin.extend_from_slice(&idx.to_le_bytes());
    }

    // 2. Mismatched / short NORMAL attribute count (< POSITION count)
    let short_normal = wrap_gltf_json_and_bin_as_glb(
        &serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 }, "indices": 2 }] }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 24 },
                { "buffer": 0, "byteOffset": 60, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        }),
        &bin,
    );
    assert!(import_glb_bytes(&short_normal, 0.0).is_err());

    // 3. Out-of-bounds accessor byteOffset + span against bufferView.byteLength
    let oob_accessor = wrap_gltf_json_and_bin_as_glb(
        &serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 60, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        }),
        &bin,
    );
    assert!(import_glb_bytes(&oob_accessor, 0.0).is_err());

    // 4. Invalid zero byteStride
    let zero_stride = wrap_gltf_json_and_bin_as_glb(
        &serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36, "byteStride": 0 },
                { "buffer": 0, "byteOffset": 60, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        }),
        &bin,
    );
    assert!(import_glb_bytes(&zero_stride, 0.0).is_err());
}

#[test]
fn usda_escapes_quotes_and_newlines_and_roundtrips_generic_extras() {
    let mut geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        &[vec![0, 1, 2, 3]],
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "extra_note",
        AttributeColumn::from_strings(vec!["line1\n\"quoted\"".to_string()]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "extra_nocollide",
        AttributeColumn::from_i32(vec![1]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Point,
        "marker",
        AttributeColumn::from_strings(vec!["door\"a\nb".to_string(); 4]),
    )
    .unwrap();

    let usda = to_usda_string(&geo);
    assert!(
        usda.contains(r#"polyinvoker:note = "line1\n\"quoted\"""#),
        "{usda}"
    );
    assert!(usda.contains("polyinvoker:nocollide = 1"), "{usda}");
    assert!(
        usda.contains(r#"polyinvoker:marker = "door\"a\nb""#),
        "{usda}"
    );

    // Ensure GLB <-> import_glb_bytes round-trips arbitrary extra_* attributes generically
    let glb = to_glb_bytes(&geo).unwrap();
    let reimported = import_glb_bytes(&glb, 0.0).unwrap();
    assert_eq!(
        reimported
            .get_attrib(AttributeDomain::Primitive, "extra_nocollide")
            .unwrap()
            .as_i32()
            .unwrap()[0],
        1
    );
    assert_eq!(
        reimported
            .get_attrib(AttributeDomain::Primitive, "extra_note")
            .unwrap()
            .as_strings()
            .unwrap()[0],
        "line1\n\"quoted\""
    );
}

#[test]
fn glb_importer_rejects_excessive_cumulative_meshopt_decoded_bytes() {
    // View 0 legitimately encodes 100_000 zero vertices at byteStride=256 (25.6 MB uncompressed),
    // leaving 536_870_912 - 25_600_000 = 511_270_912 bytes in the 512 MiB cumulative budget.
    let v0_count = 100_000usize;
    let v0_stride = 256usize;
    let raw_pos = vec![0u8; v0_count * v0_stride];
    let mut enc_pos =
        vec![0u8; meshoptimizer::encode_vertex_buffer_bound(v0_count, v0_stride).unwrap()];
    let cap = enc_pos.len();
    let enc_len =
        meshoptimizer::encode_vertex_buffer(&mut enc_pos, cap, &raw_pos, v0_count, v0_stride)
            .unwrap();
    enc_pos.truncate(enc_len);

    // View 1 asks for 2_000_000 * 256 = 512_000_000 bytes (< 512 MiB single view limit, <= 2M count),
    // exceeding remaining cumulative budget after View 0 without allocating 512 MB!
    let glb = wrap_gltf_json_and_bin_as_glb(
        &serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["EXT_meshopt_compression"],
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [{ "mesh": 0 }, { "mesh": 1 }],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0 } }] },
                { "primitives": [{ "attributes": { "POSITION": 1 } }] }
            ],
            "bufferViews": [
                {
                    "buffer": 1, "byteOffset": 0, "byteLength": v0_count * v0_stride, "byteStride": v0_stride,
                    "extensions": { "EXT_meshopt_compression": { "buffer": 0, "byteOffset": 0, "byteLength": enc_pos.len(), "byteStride": v0_stride, "count": v0_count, "mode": "ATTRIBUTES" } }
                },
                {
                    "buffer": 1, "byteOffset": 0, "byteLength": 512_000_000u64, "byteStride": 256,
                    "extensions": { "EXT_meshopt_compression": { "buffer": 0, "byteOffset": 0, "byteLength": enc_pos.len(), "byteStride": 256, "count": 2_000_000, "mode": "ATTRIBUTES" } }
                }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": v0_count, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 2_000_000, "type": "VEC3" }
            ],
            "buffers": [{ "byteLength": enc_pos.len() }, { "byteLength": 512_000_000u64 }]
        }),
        &enc_pos,
    );
    let err = import_glb_bytes(&glb, 0.0).unwrap_err().to_string();
    assert!(err.contains("remaining cumulative budget"), "got: {err}");
}

#[test]
fn gltf_json_roundtrips_and_importer_rejects_multiparent_dag_and_obj_expands_instances() {
    let tri = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        &[vec![0, 1, 2]],
    )
    .unwrap();

    // 1. Standalone JSON `.gltf` (embedded data: base64 URI) round-trips cleanly through `import_glb_bytes`
    let gltf_json = polyinvoker_io::to_gltf_json_string(&tri).unwrap();
    let reimported = import_glb_bytes(gltf_json.as_bytes(), 1e-5).unwrap();
    assert_eq!(reimported.point_count(), 3);
    assert_eq!(reimported.prim_count(), 1);

    // 2. Non-finite geometry is rejected on GLB/glTF/OBJ export rather than emitting invalid `null` JSON
    let nan_geo = Geometry::with_points(vec![Vec3::NAN]);
    assert!(to_glb_bytes(&nan_geo).is_err());
    assert!(polyinvoker_io::to_gltf_json_string(&nan_geo).is_err());
    assert!(polyinvoker_io::try_to_obj_string(&nan_geo).is_err());

    // 3. Multi-parent diamond DAG in glTF node hierarchy (`children: [1, 1]`) is rejected per glTF 2.0 Section 3.3
    let raw_pos: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut bin = Vec::with_capacity(36);
    for f in raw_pos {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let dag_glb = wrap_gltf_json_and_bin_as_glb(
        &serde_json::json!({
            "asset": { "version": "2.0" },
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "children": [1, 1] },
                { "mesh": 0 }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
            "buffers": [{ "byteLength": 36 }]
        }),
        &bin,
    );
    assert!(import_glb_bytes(&dag_glb, 0.0).is_err());

    // 4. `.obj` export bakes `PrimKind::Instance` primitives and omits pure anchor points
    let inst_topo = polyinvoker_geo::Topology::from_raw(
        vec![0, 1],
        vec![0, 1, 2],
        vec![
            polyinvoker_geo::PrimKind::Instance { asset_id: 0 },
            polyinvoker_geo::PrimKind::Instance { asset_id: 0 },
        ],
    )
    .unwrap();
    let mut packed =
        Geometry::from_raw(vec![Vec3::ZERO, Vec3::new(5.0, 0.0, 0.0)], inst_topo).unwrap();
    packed.prototypes = vec![std::sync::Arc::new(tri)];
    let obj_txt = polyinvoker_io::try_to_obj_string(&packed).unwrap();
    let v_count = obj_txt.lines().filter(|l| l.starts_with("v ")).count();
    let f_count = obj_txt.lines().filter(|l| l.starts_with("f ")).count();
    assert_eq!(v_count, 6);
    assert_eq!(f_count, 2);

    // 5. `.usda` uses untyped `def "Prototypes"` container (no double-drawn Scope)
    let usda_txt = polyinvoker_io::to_usda_string(&packed);
    assert!(usda_txt.contains("def \"Prototypes\""));
    assert!(!usda_txt.contains("def Scope \"Prototypes\""));
}

#[test]
fn glb_and_usda_export_pbr_materials_and_avoid_color0_double_darkening() {
    // 1. Named materials without @Cd get semantic PBR baseColorFactor / roughnessFactor / metallicFactor
    let mut named_geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
        ],
        &[vec![0, 2, 1], vec![1, 2, 3]],
    )
    .unwrap();
    named_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec!["oak_wood".to_string(), "wrought_iron".to_string()]),
        )
        .unwrap();

    let glb1 = to_glb_bytes(&named_geo).unwrap();
    let jlen1 = u32::from_le_bytes(glb1[12..16].try_into().unwrap()) as usize;
    let gltf1: serde_json::Value = serde_json::from_slice(&glb1[20..(20 + jlen1)]).unwrap();
    let mats1 = gltf1["materials"].as_array().unwrap();
    assert_eq!(mats1.len(), 2);
    let oak = mats1.iter().find(|m| m["name"] == "oak_wood").unwrap();
    let iron = mats1.iter().find(|m| m["name"] == "wrought_iron").unwrap();
    let oak_pbr = &oak["pbrMetallicRoughness"];
    let iron_pbr = &iron["pbrMetallicRoughness"];
    assert!(oak_pbr["baseColorFactor"][0].as_f64().unwrap() > 0.4);
    assert!(oak_pbr["metallicFactor"].as_f64().unwrap() < 0.05);
    assert!(oak_pbr["roughnessFactor"].as_f64().unwrap() > 0.6);
    assert!(iron_pbr["metallicFactor"].as_f64().unwrap() > 0.75);
    assert!(iron_pbr["roughnessFactor"].as_f64().unwrap() < 0.6);

    let usda1 = to_usda_string(&named_geo);
    assert!(usda1.contains("def Material \"oak_wood\""));
    assert!(usda1.contains("def Material \"wrought_iron\""));
    assert!(usda1.contains("float inputs:metallic = 0.820"));

    // 2. Explicit @base_color (Vec4 with alpha < 1), @roughness, @metallic, @emissive on prim 0,
    // while prim 1 has default-filled zeros (as produced by `merge`) -> prim 1 falls back cleanly to semantic PBR!
    let mut explicit_geo = named_geo.clone();
    explicit_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "base_color",
            AttributeColumn::from_vec4(vec![Vec4::new(0.15, 0.55, 0.75, 0.65), Vec4::ZERO]),
        )
        .unwrap();
    explicit_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "roughness",
            AttributeColumn::from_f32(vec![0.12, 0.0]),
        )
        .unwrap();
    explicit_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "metallic",
            AttributeColumn::from_f32(vec![0.0, 0.92]),
        )
        .unwrap();
    explicit_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "emissive",
            AttributeColumn::from_vec3(vec![Vec3::new(0.1, 0.2, 0.3), Vec3::ZERO]),
        )
        .unwrap();

    let glb2 = to_glb_bytes(&explicit_geo).unwrap();
    let jlen2 = u32::from_le_bytes(glb2[12..16].try_into().unwrap()) as usize;
    let gltf2: serde_json::Value = serde_json::from_slice(&glb2[20..(20 + jlen2)]).unwrap();
    let mats2 = gltf2["materials"].as_array().unwrap();
    let m0 = mats2.iter().find(|m| m["name"] == "oak_wood").unwrap();
    let m1 = mats2.iter().find(|m| m["name"] == "wrought_iron").unwrap();
    assert!(
        (m0["pbrMetallicRoughness"]["baseColorFactor"][2]
            .as_f64()
            .unwrap()
            - 0.75)
            .abs()
            < 1e-3
    );
    assert!(
        (m0["pbrMetallicRoughness"]["baseColorFactor"][3]
            .as_f64()
            .unwrap()
            - 0.65)
            .abs()
            < 1e-3
    );
    assert_eq!(m0["alphaMode"], "BLEND");
    assert!(
        (m0["pbrMetallicRoughness"]["roughnessFactor"]
            .as_f64()
            .unwrap()
            - 0.12)
            .abs()
            < 1e-3
    );
    assert!((m0["emissiveFactor"][2].as_f64().unwrap() - 0.3).abs() < 1e-3);
    // Prim 1 (`wrought_iron`) had default Vec4::ZERO base_color & 0.0 roughness -> falls back to iron preview, NOT black/mirror!
    assert!(
        m1["pbrMetallicRoughness"]["baseColorFactor"][0]
            .as_f64()
            .unwrap()
            > 0.25
    );
    assert!(
        m1["pbrMetallicRoughness"]["roughnessFactor"]
            .as_f64()
            .unwrap()
            > 0.4
    );
    assert!(
        (m1["pbrMetallicRoughness"]["metallicFactor"]
            .as_f64()
            .unwrap()
            - 0.92)
            .abs()
            < 1e-3
    );

    let usda2 = to_usda_string(&explicit_geo);
    assert!(usda2.contains("float inputs:opacity = 0.650"));
    assert!(usda2.contains("color3f inputs:emissiveColor = (0.100, 0.200, 0.300)"));

    // 3. Mesh WITH @Cd (COLOR_0) and NO explicit @base_color MUST omit baseColorFactor (no double-darkening!)
    // while still emitting physically accurate roughnessFactor/metallicFactor.
    let mut cd_geo = sample_quad_geo();
    cd_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec!["concrete".to_string()]),
        )
        .unwrap();
    let glb3 = to_glb_bytes(&cd_geo).unwrap();
    let jlen3 = u32::from_le_bytes(glb3[12..16].try_into().unwrap()) as usize;
    let gltf3: serde_json::Value = serde_json::from_slice(&glb3[20..(20 + jlen3)]).unwrap();
    assert!(gltf3["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"].is_number());
    let cd_mat_pbr = &gltf3["materials"][0]["pbrMetallicRoughness"];
    assert!(
        cd_mat_pbr["baseColorFactor"].is_null(),
        "COLOR_0 material without explicit @base_color must omit baseColorFactor so viewers do not double-darken"
    );
    assert!((cd_mat_pbr["metallicFactor"].as_f64().unwrap() - 0.0).abs() < 1e-4);
    assert!((cd_mat_pbr["roughnessFactor"].as_f64().unwrap() - 0.85).abs() < 1e-4);

    // 4. Unnamed mesh WITH explicit @base_color creates a default PBR material cleanly
    let mut unnamed =
        Geometry::from_points_and_polygons(vec![Vec3::ZERO, Vec3::X, Vec3::Z], &[vec![0, 2, 1]])
            .unwrap();
    unnamed
        .insert_attrib(
            AttributeDomain::Primitive,
            "base_color",
            AttributeColumn::from_vec3(vec![Vec3::new(0.8, 0.3, 0.2)]),
        )
        .unwrap();
    let glb4 = to_glb_bytes(&unnamed).unwrap();
    let jlen4 = u32::from_le_bytes(glb4[12..16].try_into().unwrap()) as usize;
    let gltf4: serde_json::Value = serde_json::from_slice(&glb4[20..(20 + jlen4)]).unwrap();
    assert_eq!(gltf4["materials"][0]["name"], "default");
    assert!(
        (gltf4["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0]
            .as_f64()
            .unwrap()
            - 0.8)
            .abs()
            < 1e-3
    );

    // 5. Production foliage-card / cutout material attributes (@double_sided + @alpha_cutoff)
    // isolate cleanly to the cutout slot without contaminating merged opaque materials.
    let mut cutout_geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        ],
        &[vec![0, 1, 2], vec![3, 4, 5]],
    )
    .unwrap();
    cutout_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "material",
            AttributeColumn::from_strings(vec!["bark".to_string(), "foliage_cards".to_string()]),
        )
        .unwrap();
    cutout_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "double_sided",
            AttributeColumn::from_bool(vec![false, true]),
        )
        .unwrap();
    cutout_geo
        .insert_attrib(
            AttributeDomain::Primitive,
            "alpha_cutoff",
            AttributeColumn::from_f32(vec![0.0, 0.45]),
        )
        .unwrap();

    let glb5 = to_glb_bytes(&cutout_geo).unwrap();
    let jlen5 = u32::from_le_bytes(glb5[12..16].try_into().unwrap()) as usize;
    let gltf5: serde_json::Value = serde_json::from_slice(&glb5[20..(20 + jlen5)]).unwrap();
    let mats5 = gltf5["materials"].as_array().unwrap();
    let bark = mats5.iter().find(|m| m["name"] == "bark").unwrap();
    let cards = mats5.iter().find(|m| m["name"] == "foliage_cards").unwrap();
    assert!(bark["doubleSided"].is_null());
    assert!(bark["alphaMode"].is_null());
    assert!(bark["alphaCutoff"].is_null());
    assert_eq!(cards["doubleSided"], true);
    assert_eq!(cards["alphaMode"], "MASK");
    assert!((cards["alphaCutoff"].as_f64().unwrap() - 0.45).abs() < 1e-3);

    let usda5 = to_usda_string(&cutout_geo);
    assert!(usda5.contains("float inputs:opacityThreshold = 0.450"));
    assert!(usda5.contains("uniform bool doubleSided = true"));
    // Only the foliage_cards mesh (not bark) should carry doubleSided = true
    assert_eq!(usda5.matches("uniform bool doubleSided = true").count(), 1);
}

#[test]
fn shared_scene_pack_deduplicates_prototypes_across_variants_and_emits_dual_scenes() {
    let shared_card = Arc::new(sample_quad_geo());

    // Two distinct "tree" assets sharing the exact same foliage card prototype!
    let make_tree = |height: f32| {
        let topo = Topology::from_raw(
            vec![0, 1, 2, 3, 4],
            vec![0, 3, 4, 5],
            vec![
                PrimKind::Polygon,
                PrimKind::Instance { asset_id: 0 },
                PrimKind::Instance { asset_id: 0 },
            ],
        )
        .unwrap();
        let mut g = Geometry::from_raw(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.2, 0.0, 0.0),
                Vec3::new(0.1, height, 0.0),
                Vec3::new(0.0, height, 0.0),
                Vec3::new(0.4, height + 0.5, 0.0),
            ],
            topo,
        )
        .unwrap();
        g.prototypes.push(Arc::clone(&shared_card));
        g
    };

    let tree_a = make_tree(2.0);
    let tree_b = make_tree(3.2);
    let assets = vec![
        PackedAssetEntry {
            id: "tree_a".to_string(),
            geometry: &tree_a,
        },
        PackedAssetEntry {
            id: "tree_b".to_string(),
            geometry: &tree_b,
        },
    ];
    let placements = vec![
        ScenePlacement {
            asset_id: "tree_a".to_string(),
            translation: Vec3::new(-2.0, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            tint: Some([1.0, 0.9, 0.9, 1.0]),
        },
        ScenePlacement {
            asset_id: "tree_a".to_string(),
            translation: Vec3::new(2.0, 0.0, 0.0),
            rotation: Quat::from_rotation_y(1.0),
            scale: Vec3::splat(1.1),
            tint: None,
        },
        ScenePlacement {
            asset_id: "tree_b".to_string(),
            translation: Vec3::new(0.0, 0.0, 3.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            tint: None,
        },
    ];

    let (bytes, stats) =
        compile_shared_scene_glb(&assets, &placements, GlbExportOptions::compact_instanced())
            .unwrap();
    // 2 unique trunks + 1 deduplicated shared foliage card prototype = 3 unique meshes (not 4!)
    assert_eq!(stats.unique_meshes, 3);
    assert_eq!(stats.deduplicated_mesh_hits, 1);
    assert_eq!(stats.total_placements, 3);
    // 3 trunks + (3 * 2) foliage cards = 9 total GPU instances across 3 draw-call batches
    assert_eq!(stats.total_gpu_instances, 9);
    assert_eq!(stats.draw_call_batches, 3);

    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..(20 + jlen)]).unwrap();
    assert_eq!(gltf["scenes"].as_array().unwrap().len(), 2);
    assert_eq!(gltf["scenes"][0]["name"], "scene");
    assert_eq!(gltf["scenes"][1]["name"], "prototypes");
    assert_eq!(gltf["scenes"][1]["nodes"].as_array().unwrap().len(), 3);
}

#[test]
fn glb_exports_instance_tint_attribute_to_ext_mesh_gpu_instancing_color0() {
    let proto = Arc::new(
        Geometry::from_points_and_polygons(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.2, 0.0, 0.0),
                Vec3::new(0.1, 0.2, 0.0),
            ],
            &[vec![0, 1, 2]],
        )
        .unwrap(),
    );
    let topo = Topology::from_raw(
        vec![0, 1],
        vec![0, 1, 2],
        vec![
            PrimKind::Instance { asset_id: 0 },
            PrimKind::Instance { asset_id: 0 },
        ],
    )
    .unwrap();
    let mut geo = Geometry::from_raw(
        vec![Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)],
        topo,
    )
    .unwrap();
    geo.prototypes.push(proto);
    geo.insert_attrib(
        AttributeDomain::Point,
        "instance_tint",
        AttributeColumn::from_vec4(vec![
            glam::Vec4::new(0.2, 0.9, 0.3, 1.0),
            glam::Vec4::new(0.9, 0.4, 0.1, 1.0),
        ]),
    )
    .unwrap();

    let glb = to_glb_bytes_with_options(&geo, GlbExportOptions::compact_instanced()).unwrap();
    let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&glb[20..(20 + jlen)]).unwrap();
    let inst_attrs = &gltf["nodes"][0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
    assert!(
        inst_attrs.get("_COLOR_0").is_some(),
        "expected _COLOR_0 in EXT_mesh_gpu_instancing, got {inst_attrs}"
    );

    // Non-GPU-instancing fallback (Godot / Unity / default eval) must preserve `instance_tint` in node extras.
    let std_glb = to_glb_bytes_with_options(&geo, GlbExportOptions::default()).unwrap();
    let std_jlen = u32::from_le_bytes(std_glb[12..16].try_into().unwrap()) as usize;
    let std_gltf: serde_json::Value =
        serde_json::from_slice(&std_glb[20..(20 + std_jlen)]).unwrap();
    assert!(
        std_gltf["nodes"][0]["extras"]["instance_tint"].is_array(),
        "expected node.extras.instance_tint in standard multi-node export, got {}",
        std_gltf["nodes"][0]
    );
}

#[test]
fn engine_target_presets_format_web_godot_and_unity_colliders_and_instancing() {
    // Build a mesh containing both a visual polygon and a convex collider polygon tagged with collider=1 + node_name="collider_0"
    let mut geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        &[vec![0, 1, 2], vec![0, 3, 1]],
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "collider",
        AttributeColumn::from_i32(vec![0, 1]),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Primitive,
        "node_name",
        AttributeColumn::from_strings(vec!["pillar_visual".to_string(), "collider_0".to_string()]),
    )
    .unwrap();

    let parse_node_names = |opts: GlbExportOptions| -> Vec<String> {
        let glb = to_glb_bytes_with_options(&geo, opts).unwrap();
        let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&glb[20..(20 + jlen)]).unwrap();
        gltf["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|n| n["name"].as_str().map(String::from))
            .collect()
    };

    // 1. Web preset: quantized + gpu_instancing + standard collider name
    let web_opts = GlbExportOptions::for_target(EngineTarget::Web);
    assert!(web_opts.quantize_mesh && web_opts.gpu_instancing);
    let web_names = parse_node_names(web_opts);
    assert!(web_names.contains(&"collider_0".to_string()));
    assert!(web_names.contains(&"pillar_visual".to_string()));

    // 2. Godot 4 preset: quantized + shared-mesh default (gpu_instancing=false) + `-convcolonly` suffix!
    let godot_opts = GlbExportOptions::for_target(EngineTarget::Godot);
    assert!(godot_opts.quantize_mesh && !godot_opts.gpu_instancing);
    let godot_names = parse_node_names(godot_opts);
    assert!(
        godot_names.contains(&"collider_0-convcolonly".to_string()),
        "expected Godot -convcolonly suffix, got {godot_names:?}"
    );
    assert!(godot_names.contains(&"pillar_visual".to_string()));

    // 3. Unity preset: quantized + gpu_instancing (glTFast native) + `UCX_` prefix!
    let unity_opts = GlbExportOptions::for_target(EngineTarget::Unity);
    assert!(unity_opts.quantize_mesh && unity_opts.gpu_instancing);
    let unity_names = parse_node_names(unity_opts);
    assert!(
        unity_names.contains(&"UCX_collider_0".to_string()),
        "expected Unity UCX_ prefix, got {unity_names:?}"
    );
    assert!(unity_names.contains(&"pillar_visual".to_string()));
}

#[test]
fn glb_and_usda_dual_uv_channels_texcoord0_texcoord1_roundtrip_and_split_seams() {
    // Two triangles sharing an interior edge (pts 1-2) with continuous @uv,
    // but a SPLIT lightmap seam on @uv2 (left tri in [0.05..0.45], right tri in [0.55..0.95])!
    let mut geo = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        &[vec![0, 2, 1], vec![0, 3, 2]],
    )
    .unwrap();
    let src_uv = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(2.0, 2.0), // tiled > 1.0 so TEXCOORD_0 stays FLOAT even when quantized
        Vec2::new(2.0, 0.0),
        Vec2::new(0.0, 0.0),
        Vec2::new(0.0, 2.0),
        Vec2::new(2.0, 2.0),
    ];
    let src_uv2 = vec![
        Vec2::new(0.05, 0.10),
        Vec2::new(0.45, 0.90),
        Vec2::new(0.45, 0.10),
        // Second triangle uses a distinct lightmap island in [0.55..0.95] at shared points 0 and 2!
        Vec2::new(0.55, 0.10),
        Vec2::new(0.55, 0.90),
        Vec2::new(0.95, 0.90),
    ];
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv",
        AttributeColumn::from_vec2(src_uv.clone()),
    )
    .unwrap();
    geo.insert_attrib(
        AttributeDomain::Vertex,
        "uv2",
        AttributeColumn::from_vec2(src_uv2.clone()),
    )
    .unwrap();

    // 1. Standard GLB export + import round-trip
    let std_glb = to_glb_bytes(&geo).unwrap();
    let jlen = u32::from_le_bytes(std_glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&std_glb[20..(20 + jlen)]).unwrap();
    let attrs = &gltf["meshes"][0]["primitives"][0]["attributes"];
    let uv0_acc = attrs["TEXCOORD_0"].as_u64().expect("TEXCOORD_0 present") as usize;
    let uv1_acc = attrs["TEXCOORD_1"].as_u64().expect("TEXCOORD_1 present") as usize;
    // Because points 0 and 2 have DIFFERENT @uv2 values across the two triangles, RenderVertexKey MUST keep all 6 vertices split!
    assert_eq!(gltf["accessors"][uv0_acc]["count"], 6);
    assert_eq!(gltf["accessors"][uv1_acc]["count"], 6);
    assert_eq!(gltf["accessors"][uv0_acc]["componentType"], 5126);
    assert_eq!(gltf["accessors"][uv1_acc]["componentType"], 5126);

    let reimp_std = import_glb_bytes(&std_glb, 1e-5).unwrap();
    reimp_std.validate().unwrap();
    assert_eq!(reimp_std.point_count(), 4);
    assert_eq!(reimp_std.prim_count(), 2);
    let got_uv = reimp_std
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    let got_uv2 = reimp_std
        .get_attrib(AttributeDomain::Vertex, "uv2")
        .unwrap()
        .as_vec2()
        .unwrap();
    assert_eq!(got_uv.len(), 6);
    assert_eq!(got_uv2.len(), 6);
    for (a, b) in got_uv.iter().zip(&src_uv) {
        assert!((*a - *b).length() < 1e-5, "uv mismatch: {a:?} vs {b:?}");
    }
    for (a, b) in got_uv2.iter().zip(&src_uv2) {
        assert!((*a - *b).length() < 1e-5, "uv2 mismatch: {a:?} vs {b:?}");
    }

    // 2. Quantized GLB export + import round-trip:
    //    tiled @uv stays FLOAT (5126), while [0,1] @uv2 quantizes cleanly to UNSIGNED_SHORT (5123) normalized!
    let q_glb = to_glb_bytes_with_options(&geo, GlbExportOptions::quantized()).unwrap();
    let q_jlen = u32::from_le_bytes(q_glb[12..16].try_into().unwrap()) as usize;
    let q_gltf: serde_json::Value = serde_json::from_slice(&q_glb[20..(20 + q_jlen)]).unwrap();
    let q_attrs = &q_gltf["meshes"][0]["primitives"][0]["attributes"];
    let q_uv0_acc = q_attrs["TEXCOORD_0"].as_u64().unwrap() as usize;
    let q_uv1_acc = q_attrs["TEXCOORD_1"].as_u64().unwrap() as usize;
    assert_eq!(q_gltf["accessors"][q_uv0_acc]["componentType"], 5126);
    assert_eq!(q_gltf["accessors"][q_uv1_acc]["componentType"], 5123);
    assert_eq!(q_gltf["accessors"][q_uv1_acc]["normalized"], true);

    let reimp_q = import_glb_bytes(&q_glb, 1e-4).unwrap();
    reimp_q.validate().unwrap();
    let q_got_uv = reimp_q
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    let q_got_uv2 = reimp_q
        .get_attrib(AttributeDomain::Vertex, "uv2")
        .unwrap()
        .as_vec2()
        .unwrap();
    for (a, b) in q_got_uv.iter().zip(&src_uv) {
        assert!((*a - *b).length() < 1e-4, "q_uv mismatch: {a:?} vs {b:?}");
    }
    for (a, b) in q_got_uv2.iter().zip(&src_uv2) {
        assert!((*a - *b).length() < 1e-3, "q_uv2 mismatch: {a:?} vs {b:?}");
    }

    // 3. OpenUSD `.usda` exports both `primvars:st` and `primvars:st1` as faceVarying texCoord2f[]
    let usda = to_usda_string(&geo);
    assert!(usda.contains("texCoord2f[] primvars:st = ["));
    assert!(usda.contains("texCoord2f[] primvars:st1 = ["));
    assert!(usda.contains("(0.55000, 0.10000)"));
    assert!(usda.contains("interpolation = \"faceVarying\""));
}

#[test]
fn glb_roundtrip_preserves_manifoldness_for_kissing_shells_and_micro_edges() {
    fn make_box_mesh(min: Vec3, max: Vec3) -> (Vec<Vec3>, Vec<[u32; 4]>) {
        let pts = vec![
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        let quads = vec![
            [0, 3, 2, 1], // -Z
            [4, 5, 6, 7], // +Z
            [0, 1, 5, 4], // -Y
            [2, 3, 7, 6], // +Y
            [0, 4, 7, 3], // -X
            [1, 2, 6, 5], // +X
        ];
        (pts, quads)
    }

    fn merge_boxes(a: (Vec<Vec3>, Vec<[u32; 4]>), b: (Vec<Vec3>, Vec<[u32; 4]>)) -> Geometry {
        let offset = a.0.len() as u32;
        let mut pts = a.0;
        pts.extend(b.0);
        let mut quads = a.1;
        for q in b.1 {
            quads.push([q[0] + offset, q[1] + offset, q[2] + offset, q[3] + offset]);
        }
        Geometry::from_points_and_polygons(pts, &quads).unwrap()
    }

    // 1. Two watertight cubes touching corner-to-corner at (1, 1, 1):
    //    Exporting and re-importing with default welding must NOT fuse the shared corner into a
    //    non-manifold pinch vertex (so the re-imported mesh keeps 16 distinct points, 8 per cube).
    let kissing = merge_boxes(
        make_box_mesh(Vec3::ZERO, Vec3::ONE),
        make_box_mesh(Vec3::ONE, Vec3::splat(2.0)),
    );
    assert_eq!(kissing.point_count(), 16);

    for opts in [GlbExportOptions::default(), GlbExportOptions::quantized()] {
        let glb = to_glb_bytes_with_options(&kissing, opts).unwrap();
        let reimp = import_glb_bytes(&glb, 1e-5).unwrap();
        assert_eq!(
            reimp.point_count(),
            16,
            "kissing shells fused corner into a pinch vertex (quantize={})",
            opts.quantize_mesh
        );
        assert_eq!(reimp.prim_count(), 24);
    }

    // 2. Precision micro-part (5 µm cube) paired with a 1.0 m body:
    //    i16 quantization step (~1.8e-5 m) would collapse the micro-part's edges, so quantized export
    //    must automatically fall back to lossless FLOAT32 POSITION instead of emitting collapsed triangles.
    let mixed = merge_boxes(
        make_box_mesh(Vec3::ZERO, Vec3::ONE),
        make_box_mesh(
            Vec3::new(0.5, 1.2, 0.5),
            Vec3::new(0.500005, 1.200005, 0.500005),
        ),
    );
    let q_glb = to_glb_bytes_with_options(&mixed, GlbExportOptions::quantized()).unwrap();
    let q_jlen = u32::from_le_bytes(q_glb[12..16].try_into().unwrap()) as usize;
    let q_gltf: serde_json::Value = serde_json::from_slice(&q_glb[20..(20 + q_jlen)]).unwrap();
    let pos_acc = q_gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .unwrap() as usize;
    assert_eq!(
        q_gltf["accessors"][pos_acc]["componentType"], 5126,
        "micro-edge mesh must fall back to FLOAT32 POSITION to prevent edge collapse"
    );
    let reimp_mixed = import_glb_bytes(&q_glb, 1e-6).unwrap();
    assert_eq!(reimp_mixed.point_count(), 16);
    assert_eq!(reimp_mixed.prim_count(), 24);
}

#[test]
fn review_regressions_coplanar_kissing_shells_collinear_quantization_and_obj_safety() {
    use std::collections::HashMap;

    fn make_box_mesh(min: Vec3, max: Vec3) -> (Vec<Vec3>, Vec<[u32; 4]>) {
        let pts = vec![
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        let quads = vec![
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ];
        (pts, quads)
    }

    fn assert_watertight_manifold(geo: &Geometry, label: &str) {
        let mut edges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        for pi in 0..geo.prim_count() {
            let pts = geo.topology.prim_points(pi);
            let n = pts.len();
            for i in 0..n {
                let u = pts[i];
                let v = pts[(i + 1) % n];
                assert_ne!(u, v, "{label}: self-loop edge");
                let (key, fwd) = if u < v {
                    ((u, v), true)
                } else {
                    ((v, u), false)
                };
                let e = edges.entry(key).or_insert((0, 0));
                if fwd {
                    e.0 += 1;
                } else {
                    e.1 += 1;
                }
            }
        }
        assert!(!edges.is_empty(), "{label}: empty mesh");
        for (&(u, v), &(fwd, rev)) in &edges {
            assert_eq!(
                (fwd, rev),
                (1, 1),
                "{label}: non-manifold edge ({u}, {v}) has fwd={fwd}, rev={rev}"
            );
        }
    }

    // 1. Regression C2: Coplanar kissing boxes with asymmetric opposite vertices & tiny float offset
    //    must stay watertight 2-manifold after BOTH GLB and OBJ weld round-trips!
    let (mut pts, mut quads) = make_box_mesh(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
    let (pts2, quads2) = make_box_mesh(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0 + 3e-7, 1.73, 1.0), // asymmetric height & sub-weld X jitter (hits ±π and 1-ULP ordering!)
    );
    let off = pts.len() as u32;
    pts.extend(pts2);
    for q in quads2 {
        quads.push(q.map(|i| i + off));
    }
    let kissing = Geometry::from_points_and_polygons(pts, &quads).unwrap();
    let glb = to_glb_bytes_with_options(&kissing, GlbExportOptions::default()).unwrap();
    let reimp_glb = import_glb_bytes(&glb, 1e-5).unwrap();
    assert_watertight_manifold(&reimp_glb, "glb_kissing_asymmetric");

    let obj = to_obj_string(&kissing);
    let reimp_obj = import_obj_str_with_weld(&obj, 1e-5).unwrap();
    assert_watertight_manifold(&reimp_obj, "obj_kissing_asymmetric");

    // 2. Regression H5: Collinear 3-distinct-lattice-point i16 quantization must fall back to FLOAT32!
    let s = 1.0 / 32767.0;
    let collinear_pts = vec![
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(s, s + 2e-6, 0.0), // rounds to (1, 1, 0), collinear with (0,0,0) and (2,2,0)
        Vec3::new(2.0 * s, 2.0 * s, 0.0),
    ];
    let collinear_geo =
        Geometry::from_points_and_polygons(collinear_pts, &[vec![0u32, 1, 2], vec![3u32, 4, 5]])
            .unwrap();
    let cq_glb = to_glb_bytes_with_options(&collinear_geo, GlbExportOptions::quantized()).unwrap();
    let cq_jlen = u32::from_le_bytes(cq_glb[12..16].try_into().unwrap()) as usize;
    let cq_gltf: serde_json::Value = serde_json::from_slice(&cq_glb[20..(20 + cq_jlen)]).unwrap();
    let pos_acc = cq_gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .unwrap() as usize;
    assert_eq!(
        cq_gltf["accessors"][pos_acc]["componentType"], 5126,
        "collinear i16 lattice collapse must fall back to FLOAT32 POSITION"
    );

    // 3. Regression H5: Extreme OBJ coordinates must never overflow/panic in debug builds!
    let extreme_obj = "v 1e30 0 0\nv 1e30 1 0\nv 1e30 0 1\nf 1 2 3\n";
    let extreme_geo = import_obj_str_with_weld(extreme_obj, 1e-5).unwrap();
    assert_eq!(extreme_geo.prim_count(), 1);

    // 4. Regression R-C1: Co-angled overlapping boxes sharing a face (`Z=0`) must NOT cross-pair via LIFO stack!
    let (mut op, mut oq) = make_box_mesh(Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0));
    let (op2, oq2) = make_box_mesh(Vec3::ZERO, Vec3::new(1.0, 1.0, 2.0));
    let off_ov = op.len() as u32;
    op.extend(op2);
    for q in oq2 {
        oq.push(q.map(|i| i + off_ov));
    }
    let overlapping_coplanar = Geometry::from_points_and_polygons(op, &oq).unwrap();
    let ov_glb =
        to_glb_bytes_with_options(&overlapping_coplanar, GlbExportOptions::default()).unwrap();
    let reimp_ov_glb = import_glb_bytes(&ov_glb, 1e-5).unwrap();
    assert_watertight_manifold(&reimp_ov_glb, "glb_overlapping_coplanar_lifo");
    assert_eq!(reimp_ov_glb.point_count(), 16);

    let ov_obj = to_obj_string(&overlapping_coplanar);
    let reimp_ov_obj = import_obj_str_with_weld(&ov_obj, 1e-5).unwrap();
    assert_watertight_manifold(&reimp_ov_obj, "obj_overlapping_coplanar_lifo");
    assert_eq!(reimp_ov_obj.point_count(), 16);

    // 5. Regression R-C2: Unwelded OBJ with an explicitly flipped face must NOT be silently split into manifold pieces!
    let bad_tet_obj = "\
v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
f 1 2 3
f 1 2 4
f 1 4 3
f 2 3 4
";
    let bad_tet = import_obj_str_with_weld(bad_tet_obj, 1e-5).unwrap();
    assert_eq!(bad_tet.point_count(), 4);
    let mut bad_edges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    for pi in 0..bad_tet.prim_count() {
        let pts = bad_tet.topology.prim_points(pi);
        for i in 0..pts.len() {
            let (u, v) = (pts[i], pts[(i + 1) % pts.len()]);
            let (k, f) = if u < v {
                ((u, v), true)
            } else {
                ((v, u), false)
            };
            let e = bad_edges.entry(k).or_insert((0, 0));
            if f {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
        }
    }
    assert!(
        bad_edges.values().any(|&(f, r)| f != 1 || r != 1),
        "unwelded flipped-face OBJ must preserve non-manifold edge errors"
    );

    // 6. Regression R-H3: `auto_weld` preserves sub-micrometer/1.5um micro-edges without collapsing!
    let micro_obj = to_obj_string(
        &Geometry::from_points_and_polygons(
            make_box_mesh(Vec3::ZERO, Vec3::splat(1.5e-6)).0,
            &make_box_mesh(Vec3::ZERO, Vec3::splat(1.5e-6)).1,
        )
        .unwrap(),
    );
    let micro_geo = import_obj_str_with_auto_weld(&micro_obj).unwrap();
    assert_eq!(micro_geo.point_count(), 8);
    assert_eq!(micro_geo.prim_count(), 6);
    assert_watertight_manifold(&micro_geo, "micro_auto_weld_obj");

    // 7. Regression R-M2: Figure-8 OBJ n-gon sharing a welded non-adjacent vertex keeps 2 clean lobe fans!
    let fig8_obj = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0.000001 0 0
v -1 0 0
v -1 1 0
f 1 2 3 4 5 6
f 2 1 6
f 5 4 3
";
    let fig8 = import_obj_str_with_weld(fig8_obj, 1e-5).unwrap();
    assert_eq!(fig8.point_count(), 6);
    // Verify the two lobe fans split cleanly into disjoint manifold loops (zero non-manifold edges).
    let mut fig8_edges: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
    for pi in 0..fig8.prim_count() {
        let pts = fig8.topology.prim_points(pi);
        for i in 0..pts.len() {
            let (u, v) = (pts[i], pts[(i + 1) % pts.len()]);
            let (k, f) = if u < v {
                ((u, v), true)
            } else {
                ((v, u), false)
            };
            let e = fig8_edges.entry(k).or_insert((0, 0));
            if f {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
        }
    }
    assert!(
        fig8_edges.values().all(|&(f, r)| f <= 1 && r <= 1),
        "figure-8 welded n-gon must split cleanly with zero non-manifold edges: {fig8_edges:?}"
    );
    let f0_pts = fig8.topology.prim_points(0);
    assert_eq!(f0_pts.len(), 6);
    let unique_f0: std::collections::HashSet<u32> = f0_pts.iter().copied().collect();
    assert_eq!(
        unique_f0.len(),
        6,
        "figure-8 n-gon must no longer alias the welded pinch vertex: {f0_pts:?}"
    );
    for &(u, v) in fig8_edges.keys() {
        if u == 0 || v == 0 || u == 5 || v == 5 {
            assert_eq!(
                fig8_edges[&(u, v)],
                (1, 1),
                "split lobe spoke edge ({u}, {v}) must be oppositely paired"
            );
        }
    }
}
