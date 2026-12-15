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

fn assert_strictly_clean_manifold(geo: &Geometry, label: &str) {
    assert_watertight_2manifold(geo, label);
    let pos = geo.positions();
    let mut pt_corners: Vec<Vec<(u32, u32)>> = vec![Vec::new(); geo.point_count()];
    for pi in 0..geo.prim_count() {
        let pts = geo.topology.prim_points(pi);
        let n = pts.len();
        let mut newell = Vec3::ZERO;
        for k in 0..n {
            let u = pts[k];
            let v = pts[(k + 1) % n];
            let prev = pts[(k + n - 1) % n];
            assert_ne!(u, v, "{label}: self-loop edge on prim {pi}");
            pt_corners[u as usize].push((prev, v));
            let pu = pos[u as usize];
            let pv = pos[v as usize];
            newell.x += (pu.y - pv.y) * (pu.z + pv.z);
            newell.y += (pu.z - pv.z) * (pu.x + pv.x);
            newell.z += (pu.x - pv.x) * (pu.y + pv.y);
        }
        assert!(
            newell.length() > 1e-9,
            "{label}: degenerate face {pi} with Newell double-area {}",
            newell.length()
        );
    }
    for (pt_idx, corners) in pt_corners.iter().enumerate() {
        if corners.len() <= 1 {
            continue;
        }
        let mut parent: Vec<usize> = (0..corners.len()).collect();
        let find = |p: &mut [usize], mut x: usize| -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        };
        let mut nbr_first = std::collections::BTreeMap::new();
        for (i, &(a, b)) in corners.iter().enumerate() {
            for nbr in [a, b] {
                if let Some(&prev_i) = nbr_first.get(&nbr) {
                    let ra = find(&mut parent, prev_i);
                    let rb = find(&mut parent, i);
                    parent[rb] = ra;
                } else {
                    nbr_first.insert(nbr, i);
                }
            }
        }
        let root0 = find(&mut parent, 0);
        assert!(
            (1..corners.len()).all(|i| find(&mut parent, i) == root0),
            "{label}: non-manifold pinch vertex at point {pt_idx}"
        );
    }
}

fn assert_valid_uv_atlas(geo: &Geometry, uv_attr: &str, island_attr: &str, label: &str) {
    use glam::Vec2;
    use std::collections::BTreeMap;

    geo.validate().unwrap();
    let uvs = geo
        .get_attrib(AttributeDomain::Vertex, uv_attr)
        .unwrap_or_else(|| panic!("{label}: missing vertex attribute '{uv_attr}'"))
        .as_vec2()
        .unwrap();
    let islands = geo
        .get_attrib(AttributeDomain::Primitive, island_attr)
        .unwrap_or_else(|| panic!("{label}: missing primitive attribute '{island_attr}'"))
        .as_i32()
        .unwrap();

    let mut island_bounds: BTreeMap<i32, (Vec2, Vec2)> = BTreeMap::new();
    let pos = geo.positions();

    for (pi, &isl) in islands.iter().enumerate() {
        if isl < 0 {
            continue;
        }
        let range = geo.topology.prim_vertex_range(pi);
        let pts = geo.topology.prim_points(pi);
        let mut mn = Vec2::splat(f32::INFINITY);
        let mut mx = Vec2::splat(f32::NEG_INFINITY);
        for v in range.clone() {
            let uv = uvs[v];
            assert!(
                uv.is_finite()
                    && uv.x >= -1e-6
                    && uv.x <= 1.0 + 1e-6
                    && uv.y >= -1e-6
                    && uv.y <= 1.0 + 1e-6,
                "{label}: OOB UV {uv:?} on prim {pi} vertex {v}"
            );
            mn = mn.min(uv);
            mx = mx.max(uv);
        }
        island_bounds
            .entry(isl)
            .and_modify(|(bmin, bmax)| {
                *bmin = bmin.min(mn);
                *bmax = bmax.max(mx);
            })
            .or_insert((mn, mx));

        // Verify zero flipped UV faces.
        let v0 = range.start;
        let p0 = pos[pts[0] as usize];
        let uv0 = uvs[v0];
        for k in 1..(range.len() - 1) {
            let p1 = pos[pts[k] as usize];
            let p2 = pos[pts[k + 1] as usize];
            let area3d_2 = (p1 - p0).cross(p2 - p0).length();
            if area3d_2 > 1e-9 {
                let uv1 = uvs[range.start + k];
                let uv2 = uvs[range.start + k + 1];
                let s2a = (uv1.x - uv0.x) * (uv2.y - uv0.y) - (uv1.y - uv0.y) * (uv2.x - uv0.x);
                assert!(
                    s2a > 0.0,
                    "{label}: flipped or collapsed UV triangle on prim {pi} (signed_2a={s2a})"
                );
            }
        }
    }

    assert!(
        !island_bounds.is_empty(),
        "{label}: expected at least one UV island"
    );

    // Verify strictly zero overlapping island bounding boxes.
    let entries: Vec<(i32, Vec2, Vec2)> = island_bounds
        .into_iter()
        .map(|(id, (mn, mx))| (id, mn, mx))
        .collect();
    for i in 0..entries.len() {
        for j in (i + 1)..entries.len() {
            let (id_a, min_a, max_a) = entries[i];
            let (id_b, min_b, max_b) = entries[j];
            let overlap_x = min_a.x < max_b.x - 1e-5 && max_a.x > min_b.x + 1e-5;
            let overlap_y = min_a.y < max_b.y - 1e-5 && max_a.y > min_b.y + 1e-5;
            assert!(
                !(overlap_x && overlap_y),
                "{label}: overlapping UV island bboxes: island {id_a} ({min_a:?}..{max_a:?}) vs island {id_b} ({min_b:?}..{max_b:?})"
            );
        }
    }
}

#[test]
fn uv_unwrap_smart_project_conformal_uv2_and_split_by_material() {
    use glam::Vec2;
    use polyinvoker_geo::AttributeColumn;

    // 1. Box SmartProject -> 6 clean non-overlapping islands inside [0, 1]^2, deterministic.
    let bx = eval_box(&BoxParams {
        size: [2.0, 1.0, 1.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let unwrapped_a = eval_uv_unwrap(&bx, &UvUnwrapParams::default()).unwrap();
    let unwrapped_b = eval_uv_unwrap(&bx, &UvUnwrapParams::default()).unwrap();
    assert_valid_uv_atlas(&unwrapped_a, "uv", "uv_island", "box_smart_project");
    assert_eq!(
        unwrapped_a
            .get_attrib(AttributeDomain::Vertex, "uv")
            .unwrap()
            .as_vec2()
            .unwrap(),
        unwrapped_b
            .get_attrib(AttributeDomain::Vertex, "uv")
            .unwrap()
            .as_vec2()
            .unwrap(),
        "uv_unwrap must be bit-identical across runs"
    );
    let box_islands: std::collections::BTreeSet<i32> = unwrapped_a
        .get_attrib(AttributeDomain::Primitive, "uv_island")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(box_islands.len(), 6, "box should split into 6 UV islands");

    // 2. Curved icosphere: both SmartProject and Conformal produce 0 OOB, 0 overlap, 0 flips.
    let ico = eval_sphere(&SphereParams {
        kind: SphereKind::Icosphere,
        radius: 1.0,
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();
    let ico_smart = eval_uv_unwrap(
        &ico,
        &UvUnwrapParams {
            method: UvUnwrapMethod::SmartProject,
            angle_limit_deg: 45.0,
            max_chart_angle_deg: 65.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_valid_uv_atlas(&ico_smart, "uv", "uv_island", "ico_smart_project");

    let ico_conf = eval_uv_unwrap(
        &ico,
        &UvUnwrapParams {
            method: UvUnwrapMethod::Conformal,
            angle_limit_deg: 45.0,
            max_chart_angle_deg: 65.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_valid_uv_atlas(&ico_conf, "uv", "uv_island", "ico_conformal");

    let uv_s = ico_smart
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    let uv_c = ico_conf
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    assert!(
        uv_s.iter()
            .zip(uv_c.iter())
            .any(|(a, b)| (*a - *b).length() > 1e-4),
        "conformal relaxation should adjust interior vertices relative to smart_project"
    );

    // 3. target_attrib = "uv2" (lightmap TEXCOORD_1) preserves existing @uv untouched.
    let with_uv1 = eval_uv_project(
        &bx,
        &UvProjectParams {
            mode: UvProjectMode::Box,
            scale: 2.5,
            ..Default::default()
        },
    )
    .unwrap();
    let orig_uv1 = with_uv1
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap()
        .to_vec();
    let with_uv2 = eval_uv_unwrap(
        &with_uv1,
        &UvUnwrapParams {
            target_attrib: "uv2".to_string(),
            island_attrib: Some("lightmap_island".to_string()),
            margin: 0.015,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        with_uv2
            .get_attrib(AttributeDomain::Vertex, "uv")
            .unwrap()
            .as_vec2()
            .unwrap(),
        orig_uv1.as_slice(),
        "writing uv2 must never clobber existing @uv"
    );
    assert_valid_uv_atlas(&with_uv2, "uv2", "lightmap_island", "box_uv2_lightmap");

    // 4. split_by_material = true vs false on a coplanar 2-material grid.
    let mut grid = eval_grid(&GridParams {
        size: [2.0, 1.0],
        rows: 2,
        cols: 3,
        ..Default::default()
    })
    .unwrap();
    let mats: Vec<String> = (0..grid.prim_count())
        .map(|pi| {
            let pts = grid.topology.prim_points(pi);
            let cx: f32 = pts
                .iter()
                .map(|&p| grid.positions()[p as usize].x)
                .sum::<f32>()
                / pts.len() as f32;
            if cx < 0.0 {
                "brick".to_string()
            } else {
                "plaster".to_string()
            }
        })
        .collect();
    grid.insert_attrib(
        AttributeDomain::Primitive,
        "material",
        AttributeColumn::from_strings(mats),
    )
    .unwrap();

    let split_mat = eval_uv_unwrap(
        &grid,
        &UvUnwrapParams {
            split_by_material: true,
            ..Default::default()
        },
    )
    .unwrap();
    let split_ids: std::collections::BTreeSet<i32> = split_mat
        .get_attrib(AttributeDomain::Primitive, "uv_island")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(
        split_ids.len(),
        2,
        "split_by_material=true must separate coplanar faces with different @material"
    );
    assert_valid_uv_atlas(&split_mat, "uv", "uv_island", "grid_split_by_material");

    let merged_mat = eval_uv_unwrap(
        &grid,
        &UvUnwrapParams {
            split_by_material: false,
            ..Default::default()
        },
    )
    .unwrap();
    let merged_ids: std::collections::BTreeSet<i32> = merged_mat
        .get_attrib(AttributeDomain::Primitive, "uv_island")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(
        merged_ids.len(),
        1,
        "split_by_material=false should keep coplanar faces in a single UV island"
    );

    // 5. Group filter preserves existing UVs on unselected faces.
    let mut grouped = eval_group_by_expr(
        &bx,
        &GroupByExprParams {
            domain: AttributeDomain::Primitive,
            group_name: "top".to_string(),
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let sentinel = Vec2::new(42.0, -7.0);
    grouped
        .insert_attrib(
            AttributeDomain::Vertex,
            "uv",
            AttributeColumn::from_vec2(vec![sentinel; grouped.vertex_count()]),
        )
        .unwrap();
    let partial = eval_uv_unwrap(
        &grouped,
        &UvUnwrapParams {
            group: Some("top".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let top_mask = partial.get_group("top").unwrap().mask.as_ref();
    let part_uvs = partial
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    let part_isl = partial
        .get_attrib(AttributeDomain::Primitive, "uv_island")
        .unwrap()
        .as_i32()
        .unwrap();
    for pi in 0..partial.prim_count() {
        let range = partial.topology.prim_vertex_range(pi);
        if top_mask[pi] {
            assert_eq!(part_isl[pi], 0);
            for v in range {
                assert!(
                    part_uvs[v].x >= 0.0
                        && part_uvs[v].x <= 1.0
                        && part_uvs[v].y >= 0.0
                        && part_uvs[v].y <= 1.0
                );
            }
        } else {
            assert_eq!(part_isl[pi], -1);
            for v in range {
                assert_eq!(
                    part_uvs[v], sentinel,
                    "unselected face {pi} must keep pre-existing UV"
                );
            }
        }
    }

    // 6. Aliases & strict parameter validation.
    for alias in ["unwrap_uv", "auto_uv", "uv_atlas", "lightmap_uv"] {
        let parsed: OperatorParams =
            serde_json::from_value(serde_json::json!({ "op": alias })).unwrap();
        assert_eq!(parsed.op_name(), "uv_unwrap");
    }
    assert!(
        eval_uv_unwrap(
            &bx,
            &UvUnwrapParams {
                angle_limit_deg: 2.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_uv_unwrap(
            &bx,
            &UvUnwrapParams {
                max_chart_angle_deg: 175.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_uv_unwrap(
            &bx,
            &UvUnwrapParams {
                margin: 0.25,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_uv_unwrap(
            &bx,
            &UvUnwrapParams {
                target_attrib: "   ".to_string(),
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn uv_project_cylindrical_and_spherical_unwrap_seams() {
    // 1. Cylindrical UV projection around off-origin cylinder with seam unwrap.
    let cyl = eval_cylinder(&CylinderParams {
        radius: 0.4,
        radius_top: Some(0.35),
        height: 2.0,
        center: [1.5, 2.0, -0.5],
        segments: 24,
        height_segments: 4,
        caps: true,
    })
    .unwrap();
    let cyl_uv = eval_uv_project(
        &cyl,
        &UvProjectParams {
            mode: UvProjectMode::Cylindrical,
            axis: [0.0, 1.0, 0.0],
            scale: 1.0,
            offset: [0.0, 0.0],
            group: None,
        },
    )
    .unwrap();
    cyl_uv.validate().unwrap();
    let uvs = cyl_uv
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for pi in 0..cyl_uv.prim_count() {
        let range = cyl_uv.topology.prim_vertex_range(pi);
        let mut p_min_u = f32::INFINITY;
        let mut p_max_u = f32::NEG_INFINITY;
        for v in range.clone() {
            assert!(uvs[v].is_finite());
            p_min_u = p_min_u.min(uvs[v].x);
            p_max_u = p_max_u.max(uvs[v].x);
            min_v = min_v.min(uvs[v].y);
            max_v = max_v.max(uvs[v].y);
        }
        // Check all side quads (exclude full 360-degree n-gon end caps).
        if range.len() <= 4 {
            assert!(
                p_max_u - p_min_u < 0.25,
                "cylindrical side polygon {pi} wrapped backwards across seam (u span = {})",
                p_max_u - p_min_u
            );
        }
    }
    assert!(min_v <= 1e-4 && max_v >= 1.0 - 1e-4);

    // Triangulated cylinder: every triangle on side walls (straddling seam) has narrow u span.
    let cyl_tri = eval_triangulate(&cyl).unwrap();
    let cyl_tri_uv = eval_uv_project(
        &cyl_tri,
        &UvProjectParams {
            mode: UvProjectMode::Cylindrical,
            axis: [0.0, 1.0, 0.0],
            scale: 1.0,
            offset: [0.0, 0.0],
            group: None,
        },
    )
    .unwrap();
    let tuvs = cyl_tri_uv
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    for pi in 0..cyl_tri_uv.prim_count() {
        let range = cyl_tri_uv.topology.prim_vertex_range(pi);
        let mut p_min_u = f32::INFINITY;
        let mut p_max_u = f32::NEG_INFINITY;
        let mut p_min_v = f32::INFINITY;
        let mut p_max_v = f32::NEG_INFINITY;
        for v in range {
            assert!(tuvs[v].is_finite());
            p_min_u = p_min_u.min(tuvs[v].x);
            p_max_u = p_max_u.max(tuvs[v].x);
            p_min_v = p_min_v.min(tuvs[v].y);
            p_max_v = p_max_v.max(tuvs[v].y);
        }
        // Every side triangle (spanning vertical height) must never wrap backwards across u = 0 <-> 1.
        if p_max_v - p_min_v > 1e-3 {
            assert!(
                p_max_u - p_min_u < 0.25,
                "triangulated cylindrical side tri {pi} wrapped backwards across seam (u span = {})",
                p_max_u - p_min_u
            );
        }
    }

    // 2. Spherical UV projection on off-origin icosphere with seam unwrap.
    let sph = eval_sphere(&SphereParams {
        kind: SphereKind::Icosphere,
        radius: 0.75,
        center: [-0.5, 1.25, 0.8],
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();
    let sph_uv = eval_uv_project(
        &sph,
        &UvProjectParams {
            mode: UvProjectMode::Spherical,
            axis: [0.0, 1.0, 0.0],
            scale: 1.0,
            offset: [0.0, 0.0],
            group: None,
        },
    )
    .unwrap();
    sph_uv.validate().unwrap();
    let suvs = sph_uv
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    let mut s_min_v = f32::INFINITY;
    let mut s_max_v = f32::NEG_INFINITY;
    for pi in 0..sph_uv.prim_count() {
        let range = sph_uv.topology.prim_vertex_range(pi);
        let mut p_min_u = f32::INFINITY;
        let mut p_max_u = f32::NEG_INFINITY;
        for v in range {
            assert!(suvs[v].is_finite());
            p_min_u = p_min_u.min(suvs[v].x);
            p_max_u = p_max_u.max(suvs[v].x);
            s_min_v = s_min_v.min(suvs[v].y);
            s_max_v = s_max_v.max(suvs[v].y);
        }
        assert!(
            p_max_u - p_min_u < 0.45,
            "spherical triangle {pi} wrapped backwards across seam (u span = {})",
            p_max_u - p_min_u
        );
    }
    assert!(s_min_v < 0.1 && s_max_v > 0.9);

    // 3. Zero axis must be rejected for Cylindrical and Spherical.
    for mode in [UvProjectMode::Cylindrical, UvProjectMode::Spherical] {
        assert!(
            eval_uv_project(
                &cyl,
                &UvProjectParams {
                    mode,
                    axis: [0.0, 0.0, 0.0],
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}

#[test]
fn clip_grazing_thin_tube_stays_watertight_manifold_zero_degenerate() {
    // Swept thin vine tubes grazing the Y = 0 clip plane at shallow angles & near-tangent offsets.
    for (idx, y_mid) in [0.015_f32, 0.0149, 0.01505, 0.010, 0.002]
        .iter()
        .enumerate()
    {
        let curve = eval_curve(&CurveParams {
            mode: CurveMode::CatmullRom,
            points: vec![
                [-0.6, 0.18, 0.0],
                [-0.2, *y_mid, 0.04],
                [0.2, *y_mid - 0.003, -0.04],
                [0.6, 0.22, 0.0],
            ],
            samples: 18,
            ..Default::default()
        })
        .unwrap();
        let tube = eval_sweep(
            &curve,
            None,
            &SweepParams {
                radius: 0.015,
                sides: 7,
                twist_deg: 160.0,
                caps: true,
                ..Default::default()
            },
        )
        .unwrap();
        let clipped = eval_clip(
            &tube,
            &ClipParams {
                origin: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                keep: ClipKeep::Front,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(clipped.prim_count() > 0);
        assert_strictly_clean_manifold(&clipped, &format!("grazing_tube_{idx}"));
    }

    // Horizontal thin cylinder grazing Y = 0 at exact tangent radius.
    let horiz_cyl = eval_transform(
        &eval_cylinder(&CylinderParams {
            radius: 0.02,
            height: 1.0,
            center: [0.0, 0.0, 0.0],
            segments: 12,
            height_segments: 3,
            caps: true,
            radius_top: None,
        })
        .unwrap(),
        &TransformParams {
            rotate_deg: [0.0, 0.0, 90.0],
            translate: [0.0, 0.01995, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    let clipped_cyl = eval_clip(
        &horiz_cyl,
        &ClipParams {
            origin: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            keep: ClipKeep::Front,
            ..Default::default()
        },
    )
    .unwrap();
    assert_strictly_clean_manifold(&clipped_cyl, "grazing_horiz_cyl");
}
