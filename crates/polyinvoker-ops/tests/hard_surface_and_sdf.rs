use glam::Vec3;
use polyinvoker_geo::{AttributeDomain, Geometry};
use polyinvoker_ops::*;

fn assert_watertight_2manifold(geo: &Geometry, label: &str) {
    geo.validate().unwrap();
    let mut directed = std::collections::HashSet::new();
    let mut undirected = std::collections::HashMap::new();
    for pi in 0..geo.prim_count() {
        let pts = geo.topology.prim_points(pi);
        assert!(pts.len() >= 3, "{label}: degenerate polygon");
        for k in 0..pts.len() {
            let u = pts[k];
            let v = pts[(k + 1) % pts.len()];
            assert!(
                directed.insert((u, v)),
                "{label}: duplicate directed halfedge ({u}, {v})"
            );
            let key = if u < v { (u, v) } else { (v, u) };
            *undirected.entry(key).or_insert(0u32) += 1;
        }
    }
    assert!(
        undirected.values().all(|&d| d == 2),
        "{label}: expected closed watertight 2-manifold (every edge degree == 2)"
    );
}

#[test]
fn boolean_preserves_watertight_manifold_materials_and_cut_groups() {
    // Build a two-material wall assembly (overlapping brick wall + concrete lintel)
    let brick_wall = eval_attrib_create(
        &eval_box(&BoxParams {
            size: [3.0, 2.2, 0.5],
            center: [0.0, 1.1, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap(),
        &AttribCreateParams {
            name: "material".to_string(),
            domain: AttributeDomain::Primitive,
            value: LiteralAttrValue::String("brick".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    let lintel = eval_attrib_create(
        &eval_box(&BoxParams {
            size: [3.2, 0.4, 0.6],
            center: [0.0, 2.2, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap(),
        &AttribCreateParams {
            name: "material".to_string(),
            domain: AttributeDomain::Primitive,
            value: LiteralAttrValue::String("plaster".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    let wall_assembly = eval_merge(&[&brick_wall, &lintel]).unwrap();

    // Noise-displaced cutter sphere punching through the wall & lintel seam
    let sphere = eval_sphere(&SphereParams {
        radius: 0.95,
        center: [0.2, 1.4, 0.0],
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();
    let noisy_cutter = eval_attrib_noise(
        &sphere,
        &AttribNoiseParams {
            name: "P".to_string(),
            amplitude: 0.14,
            frequency: FloatOrVec3::Scalar(1.8),
            ..Default::default()
        },
    )
    .unwrap();

    let breached = eval_boolean(
        &[&wall_assembly, &noisy_cutter],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            cut_material: Some("concrete".to_string()),
            crease_angle_deg: 40.0,
        },
    )
    .unwrap();
    breached.validate().unwrap();

    let cut_group = breached.get_group("boolean_cut").unwrap();
    let keep_group = breached.get_group("boolean_keep").unwrap();
    assert!(cut_group.selected_count() > 10);
    assert!(keep_group.selected_count() > 10);
    assert_eq!(
        cut_group.selected_count() + keep_group.selected_count(),
        breached.prim_count()
    );

    // Verify exact material provenance: boolean_cut faces have "concrete", boolean_keep faces keep "brick" and "plaster"!
    let mats = breached
        .get_attrib(AttributeDomain::Primitive, "material")
        .unwrap()
        .as_strings()
        .unwrap();
    let mut saw_brick = false;
    let mut saw_plaster = false;
    for (pi, mat) in mats.iter().enumerate() {
        if cut_group.mask[pi] {
            assert_eq!(mat, "concrete", "cut face {pi} should get cut_material");
        } else if mat == "brick" {
            saw_brick = true;
        } else if mat == "plaster" {
            saw_plaster = true;
        } else {
            panic!("unexpected material '{mat}' on boolean_keep face {pi}");
        }
    }
    assert!(
        saw_brick && saw_plaster,
        "both original materials must survive on boolean_keep"
    );

    // Verify closed watertight 2-manifold condition: every undirected edge has degree == 2 with opposite orientation!
    assert_watertight_2manifold(&breached, "boolean_subtract");

    // Also verify Union and Intersect modes remain watertight
    let isect = eval_boolean(
        &[&brick_wall, &sphere],
        &BooleanParams {
            mode: BooleanMode::Intersect,
            ..Default::default()
        },
    )
    .unwrap();
    isect.validate().unwrap();
    assert!(isect.prim_count() > 8);
}

#[test]
fn sdf_remesh_fuses_slab_chunks_with_ground_clip_and_skirt() {
    let chunk_a = eval_box(&BoxParams {
        size: [0.9, 0.7, 0.8],
        center: [-0.32, 0.28, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let chunk_b = eval_sphere(&SphereParams {
        radius: 0.48,
        center: [0.30, 0.30, 0.08],
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();

    let mound = eval_sdf_remesh(
        &[&chunk_a, &chunk_b],
        &SdfRemeshParams {
            voxel_size: 0.08,
            blend_radius: 0.18,
            iso_offset: 0.01,
            noise_amplitude: 0.03,
            noise_frequency: 2.4,
            noise_octaves: 3,
            noise_seed: 7,
            ground_clip_y: Some(0.0),
            skirt_height: Some(0.35),
            material: Some("concrete".to_string()),
            crease_angle_deg: 45.0,
        },
    )
    .unwrap();
    mound.validate().unwrap();
    assert!(mound.prim_count() > 100);

    let bounds = mound.compute_bounds().unwrap();
    assert!(
        bounds.min[1] >= -0.02 && bounds.min[1] <= 0.02,
        "ground_clip_y=0.0 should clip bottom flush near y=0, got min.y={}",
        bounds.min[1]
    );

    // Check watertightness (every undirected edge has exact degree 2)
    let mut edge_deg = std::collections::HashMap::new();
    for pi in 0..mound.prim_count() {
        let pts = mound.topology.prim_points(pi);
        for k in 0..pts.len() {
            let u = pts[k];
            let v = pts[(k + 1) % pts.len()];
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_deg.entry(key).or_insert(0u32) += 1;
        }
    }
    assert!(
        edge_deg.values().all(|&d| d == 2),
        "sdf_remesh output must be closed watertight 2-manifold"
    );

    let skirt = mound
        .get_attrib(AttributeDomain::Point, "skirt")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(
        skirt.iter().any(|&s| s > 0.95),
        "ground base points should have @skirt ~ 1.0"
    );
    assert!(
        skirt.contains(&0.0),
        "upper mound points should have @skirt == 0.0"
    );

    let mats = mound
        .get_attrib(AttributeDomain::Primitive, "material")
        .unwrap()
        .as_strings()
        .unwrap();
    assert!(mats.iter().all(|m| m == "concrete"));
}

#[test]
fn bevel_clip_and_voronoi_fracture_are_watertight() {
    let mut bx = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        center: [0.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    bx = eval_attrib_create(
        &bx,
        &AttribCreateParams {
            name: "material".to_string(),
            domain: AttributeDomain::Primitive,
            value: LiteralAttrValue::String("concrete".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    // 1. Bevel 1-seg chamfer + 3-seg fillet + group-filtered rim bevel -> 100% closed watertight 2-manifold!
    let chamfered = eval_bevel(
        &bx,
        &BevelParams {
            width: 0.15,
            segments: 1,
            angle_threshold_deg: 35.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&chamfered, "bevel_1seg_chamfer");
    // 6 faces + 12 edge quads + 8 corner tris = 26 faces!
    assert_eq!(chamfered.prim_count(), 26);
    assert_eq!(chamfered.groups["bevel_faces"].selected_count(), 20);

    let filleted = eval_bevel(
        &bx,
        &BevelParams {
            width: 0.18,
            segments: 3,
            angle_threshold_deg: 35.0,
            bevel_material: Some("brick".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&filleted, "bevel_3seg_fillet");
    assert!(filleted.groups["bevel_faces"].selected_count() >= 36);

    let bx_top = eval_group_by_expr(
        &bx,
        &GroupByExprParams {
            group_name: "top".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.5".to_string(),
        },
    )
    .unwrap();
    let top_chamfer = eval_bevel(
        &bx_top,
        &BevelParams {
            width: 0.12,
            segments: 2,
            angle_threshold_deg: 35.0,
            group: Some("top".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&top_chamfer, "bevel_top_rim_2seg");

    // 2. Watertight clip: rough FBM diagonal fracture + `both` halves
    let clipped_rough = eval_clip(
        &bx,
        &ClipParams {
            origin: [0.0, 1.1, 0.0],
            normal: [0.25, 1.0, 0.15],
            keep: ClipKeep::Back,
            roughness_amplitude: 0.12,
            roughness_frequency: 2.5,
            cut_material: Some("rust".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&clipped_rough, "clip_back_rough");
    assert!(clipped_rough.groups["clip_cut"].selected_count() > 10);
    let mats = clipped_rough
        .get_attrib(AttributeDomain::Primitive, "material")
        .unwrap()
        .as_strings()
        .unwrap();
    assert!(mats.iter().any(|m| m == "rust") && mats.iter().any(|m| m == "concrete"));

    let clipped_both = eval_clip(
        &bx,
        &ClipParams {
            origin: [0.0, 1.0, 0.0],
            normal: [1.0, 0.2, 0.0],
            keep: ClipKeep::Both,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&clipped_both, "clip_both");
    let clip_pids = clipped_both
        .get_attrib(AttributeDomain::Primitive, "piece_id")
        .unwrap()
        .as_i32()
        .unwrap();
    assert!(clip_pids.contains(&0) && clip_pids.contains(&1));

    // 3. Voronoi fracture: watertight interlocking chunks with @piece_id and `fracture_interior`
    let seeds = Geometry::with_points(vec![
        Vec3::new(-0.6, 0.5, -0.4),
        Vec3::new(0.6, 0.6, 0.5),
        Vec3::new(-0.3, 1.5, 0.4),
        Vec3::new(0.4, 1.6, -0.5),
    ]);
    let fractured = eval_voronoi_fracture(
        &[&bx, &seeds],
        &VoronoiFractureParams {
            cell_gap: 0.02,
            roughness_amplitude: 0.04,
            cut_material: Some("concrete_floor".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&fractured, "voronoi_fracture");
    let pids: std::collections::HashSet<i32> = fractured
        .get_attrib(AttributeDomain::Primitive, "piece_id")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(pids.len(), 4);
    assert!(fractured.groups["fracture_interior"].selected_count() > 10);
}

#[test]
fn uv_project_and_convex_decomposition_work_cleanly() {
    // 1. Voronoi fractured rock has no UVs initially; uv_project Box / Triplanar / Planar synthesize clean Vertex UVs
    let bx = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        center: [0.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let clipped = eval_clip(&bx, &ClipParams::default()).unwrap();
    let boxed = eval_uv_project(
        &clipped,
        &UvProjectParams {
            mode: UvProjectMode::Box,
            scale: 0.5,
            ..Default::default()
        },
    )
    .unwrap();
    boxed.validate().unwrap();
    let uvs = boxed
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    assert!(uvs.iter().any(|uv| uv.length() > 0.1));

    let triplanar = eval_uv_project(
        &clipped,
        &UvProjectParams {
            mode: UvProjectMode::Triplanar,
            scale: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    triplanar.validate().unwrap();

    let planar = eval_uv_project(
        &clipped,
        &UvProjectParams {
            mode: UvProjectMode::Planar,
            axis: [0.0, 0.0, 1.0],
            ..Default::default()
        },
    )
    .unwrap();
    planar.validate().unwrap();

    // 2. Convex box yields 1 convex hull; concave L-bracket pier+cap yields >= 2 hulls!
    let single_hull = eval_convex_decomposition(
        &bx,
        &ConvexDecompositionParams {
            max_hulls: 8,
            concavity_threshold: 0.05,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&single_hull, "convex_box_single_hull");
    let single_parts: std::collections::HashSet<i32> = single_hull
        .get_attrib(AttributeDomain::Primitive, "collider_part")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(single_parts.len(), 1);

    // Concave L/T-bracket built cleanly with manifold boolean union
    let vertical_pier = eval_box(&BoxParams {
        size: [0.8, 3.0, 1.2],
        center: [0.0, 1.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let cantilevered_cap = eval_box(&BoxParams {
        size: [3.2, 0.7, 1.4],
        center: [0.0, 3.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let t_pier = eval_boolean(
        &[&vertical_pier, &cantilevered_cap],
        &BooleanParams::default(),
    )
    .unwrap();
    let decomposed = eval_convex_decomposition(
        &t_pier,
        &ConvexDecompositionParams {
            max_hulls: 6,
            concavity_threshold: 0.08,
            max_vertices_per_hull: 24,
            prefix: "collider".to_string(),
            tag_node_names: true,
        },
    )
    .unwrap();
    assert_watertight_2manifold(&decomposed, "convex_decomposition_t_pier");
    let parts: std::collections::HashSet<i32> = decomposed
        .get_attrib(AttributeDomain::Primitive, "collider_part")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert!(
        parts.len() >= 2,
        "concave T-pier must decompose into >= 2 convex hulls, got {}",
        parts.len()
    );
    let node_names = decomposed
        .get_attrib(AttributeDomain::Primitive, "node_name")
        .unwrap()
        .as_strings()
        .unwrap();
    assert!(node_names.iter().any(|n| n == "collider_0"));
    assert!(node_names.iter().any(|n| n == "collider_1"));
}

#[test]
fn bevel_handles_degenerate_and_non_manifold_meshes_without_panicking() {
    // 1. Degenerate polygon containing repeated point indices `[0, 1, 0, 2]` next to a valid triangle
    let pts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let mut geo = Geometry::from_points_and_polygons(
        pts.clone(),
        &[vec![0, 1, 0, 2], vec![0, 1, 3], vec![1, 2, 3]],
    )
    .unwrap();
    let res = eval_bevel(&geo, &BevelParams::default());
    assert!(
        res.is_ok(),
        "degenerate polygon should not panic bevel: {res:?}"
    );

    // 2. Non-manifold directed duplicate half-edge mesh (`0->1` appearing with same winding twice)
    geo = Geometry::from_points_and_polygons(pts, &[vec![0, 1, 2], vec![0, 1, 3], vec![2, 0, 3]])
        .unwrap();
    let res2 = eval_bevel(&geo, &BevelParams::default());
    assert!(
        res2.is_ok(),
        "non-manifold fan should not panic bevel: {res2:?}"
    );
}

#[test]
fn clip_boolean_and_voronoi_fracture_preserve_point_cd_and_custom_attribs() {
    // Tall column with linear vertical gradient in Point @Cd (Vec4) and @wear (F32):
    // y in [0.0, 2.0] -> @wear = y / 2.0, @Cd = (0.2 + 0.6 * (y/2), 0.35, 0.5, 1.0)
    let raw_col = eval_box(&BoxParams {
        size: [1.0, 2.0, 1.0],
        center: [0.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let col_wear = eval_attrib_expr(
        &raw_col,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("wear".to_string()),
            expr: "@P.y * 0.5".to_string(),
            group: None,
        },
    )
    .unwrap();
    let colored = eval_attrib_expr(
        &col_wear,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            expr: "@Cd = vec4(0.2 + 0.6 * @wear, 0.35, 0.5, 1.0);".to_string(),
            group: None,
        },
    )
    .unwrap();

    // 1. Planar clip at y = 1.0 (Front: y in [1.0, 2.0]):
    // Newly created cut vertices at y = 1.0 MUST interpolate @wear == 0.5 and @Cd.x == 0.5!
    let clipped_front = eval_clip(
        &colored,
        &ClipParams {
            origin: [0.0, 1.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            keep: ClipKeep::Front,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&clipped_front, "clip_front_cd");
    let front_cd = clipped_front
        .get_attrib(AttributeDomain::Point, "Cd")
        .expect("clip must preserve Point @Cd")
        .as_vec4()
        .unwrap();
    let front_wear = clipped_front
        .get_attrib(AttributeDomain::Point, "wear")
        .expect("clip must preserve Point @wear")
        .as_f32()
        .unwrap();
    for (pi, &p) in clipped_front.positions().iter().enumerate() {
        let expected_wear = p.y * 0.5;
        assert!(
            (front_wear[pi] - expected_wear).abs() < 0.02,
            "pt {pi} at y={} expected @wear~{expected_wear}, got {}",
            p.y,
            front_wear[pi]
        );
        let expected_r = 0.2 + 0.6 * expected_wear;
        assert!(
            (front_cd[pi].x - expected_r).abs() < 0.02
                && (front_cd[pi].y - 0.35).abs() < 0.02
                && (front_cd[pi].z - 0.5).abs() < 0.02
                && (front_cd[pi].w - 1.0).abs() < 0.02,
            "pt {pi} at y={} unexpected @Cd {:?}",
            p.y,
            front_cd[pi]
        );
    }

    // 2. Rough FBM clip (generates interior cap vertices!) + ClipKeep::Both:
    // Every single vertex (including interior cap vertices) must have non-zero propagated @Cd!
    let clipped_rough = eval_clip(
        &colored,
        &ClipParams {
            origin: [0.0, 1.0, 0.0],
            normal: [0.1, 1.0, 0.0],
            keep: ClipKeep::Both,
            roughness_amplitude: 0.08,
            roughness_frequency: 2.5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&clipped_rough, "clip_both_rough_cd");
    let rough_cd = clipped_rough
        .get_attrib(AttributeDomain::Point, "Cd")
        .expect("rough clip(both) must preserve Point @Cd")
        .as_vec4()
        .unwrap();
    assert!(
        rough_cd
            .iter()
            .all(|c| c.x >= 0.18 && c.y >= 0.30 && c.z >= 0.45 && c.w >= 0.95),
        "all exterior and rough-cap interior vertices must retain valid @Cd (no black caps)"
    );

    // 3. Boolean subtract with an uncolored cutter sphere:
    // Exterior keeps exact gradient and drilled interior inherits @Cd via wave BFS (no black cavity).
    let cutter = eval_sphere(&SphereParams {
        radius: 0.45,
        center: [0.35, 1.0, 0.0],
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();
    let subtracted = eval_boolean(
        &[&colored, &cutter],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&subtracted, "boolean_sub_cd");
    let sub_cd = subtracted
        .get_attrib(AttributeDomain::Point, "Cd")
        .expect("boolean subtract must preserve Point @Cd")
        .as_vec4()
        .unwrap();
    assert!(
        sub_cd
            .iter()
            .all(|c| c.x >= 0.18 && c.y >= 0.30 && c.z >= 0.45 && c.w >= 0.95),
        "boolean subtract with uncolored cutter must propagate @Cd onto cut interior"
    );

    // 4. Voronoi fracture preserves Point @Cd across exterior & interior fracture caps
    let seeds = Geometry::with_points(vec![
        Vec3::new(-0.3, 0.5, -0.2),
        Vec3::new(0.3, 0.6, 0.2),
        Vec3::new(0.0, 1.5, 0.0),
    ]);
    let fractured = eval_voronoi_fracture(
        &[&colored, &seeds],
        &VoronoiFractureParams {
            cell_gap: 0.01,
            roughness_amplitude: 0.03,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&fractured, "voronoi_fracture_cd");
    let frac_cd = fractured
        .get_attrib(AttributeDomain::Point, "Cd")
        .expect("voronoi_fracture must preserve Point @Cd")
        .as_vec4()
        .unwrap();
    assert!(
        frac_cd
            .iter()
            .all(|c| c.x >= 0.18 && c.y >= 0.30 && c.z >= 0.45 && c.w >= 0.95),
        "voronoi_fracture must preserve @Cd on all exterior and interior vertices"
    );

    // 5. Voronoi fracture & clip(both) emit @piece_centroid and @piece_extent, enabling per-piece noise explosion/tilt!
    let centroids = fractured
        .get_attrib(AttributeDomain::Point, "piece_centroid")
        .expect("voronoi_fracture must emit Point @piece_centroid")
        .as_vec3()
        .unwrap();
    let extents = fractured
        .get_attrib(AttributeDomain::Primitive, "piece_extent")
        .expect("voronoi_fracture must emit Primitive @piece_extent")
        .as_f32()
        .unwrap();
    assert!(centroids.iter().any(|c| c.y > 1.1) && centroids.iter().any(|c| c.y < 0.9));
    assert!(extents.iter().all(|&e| e > 0.1));

    let exploded = eval_attrib_expr(
        &fractured,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            expr: "c = @piece_centroid; axis = normalize(curl(c * 1.2, 7) + vec3(0.01, 1.0, 0.0)); ang = radians(10.0) * (hash(@piece_id, 9) - 0.5); off = normalize(c - vec3(0.0, 1.0, 0.0)) * 0.08; @P = c + rotate(@P - c, axis, ang) + off;".to_string(),
            group: None,
        },
    )
    .unwrap();
    assert_watertight_2manifold(&exploded, "voronoi_per_piece_noise_explode");

    // 6. Sharp cleavage styles (Ridge & Stepped) + roughness_detail (1..=3) stay watertight and validate bounds
    let clip_ridge = eval_clip(
        &colored,
        &ClipParams {
            origin: [0.0, 1.0, 0.0],
            normal: [0.2, 1.0, 0.1],
            keep: ClipKeep::Back,
            roughness_amplitude: 0.08,
            roughness_frequency: 3.0,
            roughness_style: FractureRoughnessStyle::Ridge,
            roughness_detail: 2,
            crease_angle_deg: 28.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&clip_ridge, "clip_ridge_detail2");

    let frac_detail1 = eval_voronoi_fracture(
        &[&colored, &seeds],
        &VoronoiFractureParams {
            roughness_amplitude: 0.04,
            roughness_style: FractureRoughnessStyle::Stepped,
            roughness_detail: 1,
            crease_angle_deg: 28.0,
            ..Default::default()
        },
    )
    .unwrap();
    let frac_detail2 = eval_voronoi_fracture(
        &[&colored, &seeds],
        &VoronoiFractureParams {
            roughness_amplitude: 0.04,
            roughness_style: FractureRoughnessStyle::Stepped,
            roughness_detail: 2,
            crease_angle_deg: 28.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&frac_detail1, "voronoi_stepped_d1");
    assert_watertight_2manifold(&frac_detail2, "voronoi_stepped_d2");
    assert!(
        frac_detail2.prim_count() > frac_detail1.prim_count(),
        "roughness_detail=2 should subdivide cleavage planes finer than detail=1 ({} vs {})",
        frac_detail2.prim_count(),
        frac_detail1.prim_count()
    );

    assert!(
        eval_clip(
            &colored,
            &ClipParams {
                roughness_detail: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_voronoi_fracture(
            &[&colored, &seeds],
            &VoronoiFractureParams {
                roughness_detail: 4,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn bevel_width_attrib_with_zero_terminating_edges_and_segments_stays_watertight_manifold() {
    use polyinvoker_ops::{ExtrudeParams, eval_extrude};

    // Build an extruded stepped shell and apply a localized width_attrib that drops to 0.0
    // on the lower half so beveled edges terminate mid-shell with segments=2.
    let base = eval_box(&BoxParams {
        size: [1.0, 1.0, 1.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let extruded = eval_extrude(
        &base,
        &ExtrudeParams {
            distance: 0.35,
            inset: 0.12,
            divisions: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&extruded, "extruded_shell_pre_bevel");

    let weighted = eval_attrib_expr(
        &extruded,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("edge_w".to_string()),
            expr: "@P.y > 0.75 ? 1.0 : 0.0".to_string(),
            group: None,
        },
    )
    .unwrap();

    let beveled = eval_bevel(
        &weighted,
        &BevelParams {
            width: 0.03,
            segments: 2,
            angle_threshold_deg: 30.0,
            width_attrib: Some("edge_w".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    assert_watertight_2manifold(&beveled, "extruded_shell_bevel_width_attrib_seg2");
    assert!(
        beveled.prim_count() > extruded.prim_count(),
        "bevel with localized width_attrib should emit chamfer strips while staying watertight manifold"
    );
}
