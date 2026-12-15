use std::sync::Arc;

use glam::Vec3;
use polyinvoker_geo::{AttributeColumn, AttributeDomain};
use polyinvoker_ops::*;

#[test]
fn box_is_welded_and_outward_oriented() {
    let geo = eval_box(&BoxParams {
        size: [2.0, 4.0, 6.0],
        center: [0.0, 2.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    geo.validate().unwrap();
    assert_eq!(geo.point_count(), 8);
    assert_eq!(geo.prim_count(), 6);
    assert_eq!(geo.vertex_count(), 24);

    let bounds = geo.compute_bounds().unwrap();
    assert_eq!(bounds.min, [-1.0, 0.0, -3.0]);
    assert_eq!(bounds.max, [1.0, 4.0, 3.0]);

    // Verify every face normal computed from vertex positions points outward from center!
    let center = Vec3::new(0.0, 2.0, 0.0);
    let prim_normals = geo.compute_prim_normals();
    let pos = geo.positions();
    for (prim_idx, &n) in prim_normals.iter().enumerate() {
        let pts = geo.topology.prim_points(prim_idx);
        let centroid: Vec3 =
            pts.iter().map(|&i| pos[i as usize]).sum::<Vec3>() / (pts.len() as f32);
        assert!(
            (centroid - center).dot(n) > 0.9,
            "face {prim_idx} normal {n:?} does not point outward"
        );
    }
}

#[test]
fn sphere_icosphere_and_uv_have_outward_normals() {
    let ico = eval_sphere(&SphereParams {
        radius: 1.0,
        kind: SphereKind::Icosphere,
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();
    ico.validate().unwrap();
    assert_eq!(ico.prim_count(), 20 * 16);
    assert_eq!(ico.point_count(), 162);

    let uv = eval_sphere(&SphereParams {
        radius: 1.0,
        kind: SphereKind::Uv,
        rows: 8,
        cols: 16,
        ..Default::default()
    })
    .unwrap();
    uv.validate().unwrap();
    let pos = uv.positions();
    for (prim_idx, &n) in uv.compute_prim_normals().iter().enumerate() {
        let pts = uv.topology.prim_points(prim_idx);
        let centroid: Vec3 =
            pts.iter().map(|&i| pos[i as usize]).sum::<Vec3>() / (pts.len() as f32);
        assert!(
            centroid.dot(n) > 0.0,
            "uv sphere face {prim_idx} normal inverted"
        );
    }
}

#[test]
fn transform_is_zero_copy_on_topology_and_supports_groups() {
    let base = eval_box(&BoxParams::default()).unwrap();
    let grouped = eval_group_by_bounds(
        &base,
        &GroupByBoundsParams {
            group_name: "top".to_string(),
            domain: AttributeDomain::Point,
            min: [-1.0, 0.1, -1.0],
            max: [1.0, 1.0, 1.0],
            invert: false,
        },
    )
    .unwrap();

    let moved = eval_transform(
        &grouped,
        &TransformParams {
            translate: [0.0, 1.0, 0.0],
            group: Some("top".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    assert!(Arc::ptr_eq(
        &base.topology.vertex_to_point,
        &moved.topology.vertex_to_point
    ));
    assert_eq!(
        base.get_attrib(AttributeDomain::Vertex, "uv")
            .unwrap()
            .arc_data_ptr(),
        moved
            .get_attrib(AttributeDomain::Vertex, "uv")
            .unwrap()
            .arc_data_ptr()
    );
    let bounds = moved.compute_bounds().unwrap();
    assert!((bounds.min[1] - (-0.5)).abs() < 1e-6);
    assert!((bounds.max[1] - 1.5).abs() < 1e-6);
}

#[test]
fn merge_pads_missing_attributes_with_semantic_defaults() {
    let mut a = eval_box(&BoxParams::default()).unwrap();
    a.insert_attrib(
        AttributeDomain::Point,
        "Cd",
        AttributeColumn::from_vec3(vec![Vec3::new(1.0, 0.0, 0.0); a.point_count()]),
    )
    .unwrap();
    let b = eval_grid(&GridParams {
        rows: 2,
        cols: 2,
        ..Default::default()
    })
    .unwrap();

    let merged = eval_merge(&[&a, &b]).unwrap();
    assert_eq!(merged.point_count(), 8 + 4);
    assert_eq!(merged.prim_count(), 6 + 1);
    let cd = merged
        .get_attrib(AttributeDomain::Point, "Cd")
        .unwrap()
        .as_vec3()
        .unwrap();
    assert_eq!(cd[0], Vec3::new(1.0, 0.0, 0.0));
    // Grid lacked @Cd -> semantic default for Cd is white [1, 1, 1]
    assert_eq!(cd[8], Vec3::ONE);
}

#[test]
fn triangulate_and_fuse_work_cleanly() {
    let b = eval_box(&BoxParams::default()).unwrap();
    let tri = eval_triangulate(&b).unwrap();
    assert_eq!(tri.point_count(), 8);
    assert_eq!(tri.prim_count(), 12);

    // Merge two identical boxes and fuse them back down to 8 points
    let dup = eval_merge(&[&b, &b]).unwrap();
    assert_eq!(dup.point_count(), 16);
    let fused = eval_fuse(&dup, &FuseParams { distance: 1e-4 }).unwrap();
    assert_eq!(fused.point_count(), 8);
}

#[test]
fn measure_expr_noise_and_promote_pipeline() {
    // Subdivided box: 8 corner points have +1.0 convex curvature, flat face center points have 0.0!
    let b = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        center: [0.0, 1.0, 0.0],
        divisions: [2, 2, 2],
    })
    .unwrap();
    let measured = eval_measure(&b, &MeasureParams::default()).unwrap();
    let curv = measured
        .get_attrib(AttributeDomain::Point, "curvature")
        .unwrap()
        .as_f32()
        .unwrap();
    let pos = measured.positions();
    for (i, &p) in pos.iter().enumerate() {
        let on_x = (p.x.abs() - 1.0).abs() < 1e-5;
        let on_y = p.y.abs() < 1e-5 || (p.y - 2.0).abs() < 1e-5;
        let on_z = (p.z.abs() - 1.0).abs() < 1e-5;
        let boundary_axes = usize::from(on_x) + usize::from(on_y) + usize::from(on_z);
        if boundary_axes >= 2 {
            // Edge or corner of box -> positive convex curvature ~ 1.0
            assert!(
                curv[i] > 0.95,
                "expected convex curvature ~1.0 at {p:?}, got {}",
                curv[i]
            );
        } else {
            // Interior face center -> flat 0.0 curvature!
            assert!(
                curv[i].abs() < 1e-5,
                "expected 0 curvature at flat face center {p:?}, got {}",
                curv[i]
            );
        }
    }

    // Group top faces via group_by_expr and assign material + 4-channel weathering @Cd
    let grouped = eval_group_by_expr(
        &measured,
        &GroupByExprParams {
            domain: AttributeDomain::Primitive,
            group_name: "top_faces".to_string(),
            expr: "@N.y > 0.9 && @P.y > 1.9".to_string(),
        },
    )
    .unwrap();
    assert_eq!(grouped.get_group("top_faces").unwrap().selected_count(), 4);

    let with_mat = eval_attrib_create(
        &grouped,
        &AttribCreateParams {
            name: "material".to_string(),
            domain: AttributeDomain::Primitive,
            value: LiteralAttrValue::String("concrete".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    let weathered = eval_attrib_expr(
        &with_mat,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            expr: r#"
                let h = clamp(1.0 - @P.y / 0.5, 0.0, 1.0);
                let wear = clamp(max(0.0, @curvature), 0.0, 1.0);
                @Cd = vec4(h * 0.6, 0.2 * (1.0 - abs(@N.y)), wear, 0.0);
            "#
            .to_string(),
            group: None,
        },
    )
    .unwrap();
    let cd = weathered
        .get_attrib(AttributeDomain::Point, "Cd")
        .unwrap()
        .as_vec4()
        .unwrap();
    assert!(cd.iter().any(|c| c.z > 0.95));
    assert!(cd.iter().all(|c| c.w == 0.0));

    // Test attrib_promote Primitive @area -> Detail sum (= surface area of 2x2x2 cube = 24.0)
    let promoted = eval_attrib_promote(
        &weathered,
        &AttribPromoteParams {
            name: "area".to_string(),
            from_domain: AttributeDomain::Primitive,
            to_domain: AttributeDomain::Detail,
            new_name: Some("total_area".to_string()),
            method: PromoteMethod::Sum,
            delete_original: false,
        },
    )
    .unwrap();
    let total_area = promoted
        .get_attrib(AttributeDomain::Detail, "total_area")
        .unwrap()
        .as_f32()
        .unwrap()[0];
    assert!((total_area - 24.0).abs() < 1e-4);

    // Test deterministic attrib_noise
    let noisy1 = eval_attrib_noise(&b, &AttribNoiseParams::default()).unwrap();
    let noisy2 = eval_attrib_noise(&b, &AttribNoiseParams::default()).unwrap();
    assert_eq!(noisy1.content_hash(), noisy2.content_hash());
}

#[test]
fn subdivide_and_attrib_blur_preserve_manifold_and_diffuse_curvature() {
    // 1. Subdivide unit cube twice via Catmull-Clark -> 6 * 16 = 96 quads, rounded sphere-like corners, outward normals!
    let cube = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        ..Default::default()
    })
    .unwrap();
    let subdiv = eval_subdivide(
        &cube,
        &SubdivideParams {
            mode: SubdivideMode::CatmullClark,
            iterations: 2,
            crease_boundaries: true,
            ..Default::default()
        },
    )
    .unwrap();
    subdiv.validate().unwrap();
    assert_eq!(subdiv.prim_count(), 96);
    assert_eq!(subdiv.point_count(), 98);
    // Original cube corner was at length sqrt(3) = 1.732; Catmull-Clark rounds corners inward (< 1.4)
    let max_r = subdiv
        .positions()
        .iter()
        .map(|p| p.length())
        .fold(0.0f32, f32::max);
    assert!(max_r < 1.4 && max_r > 0.9);

    // 2. Linear subdivision on cube + measure + attrib_blur diffuses edge @curvature onto flat face centers!
    let lin = eval_subdivide(
        &cube,
        &SubdivideParams {
            mode: SubdivideMode::Linear,
            iterations: 1,
            crease_boundaries: true,
            ..Default::default()
        },
    )
    .unwrap();
    let measured = eval_measure(&lin, &MeasureParams::default()).unwrap();
    let before_curv = measured
        .get_attrib(AttributeDomain::Point, "curvature")
        .unwrap()
        .as_f32()
        .unwrap();
    // Face center points (indices 8..14) have 0.0 curvature before blur
    assert!(before_curv[8].abs() < 1e-6);

    let blurred = eval_attrib_blur(
        &measured,
        &AttribBlurParams {
            name: "curvature".to_string(),
            domain: AttributeDomain::Point,
            iterations: 3,
            weight: 0.5,
            group: None,
            pin_boundary: false,
            respect_material_seams: false,
        },
    )
    .unwrap();
    let after_curv = blurred
        .get_attrib(AttributeDomain::Point, "curvature")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(
        after_curv[8] > 0.25 && after_curv[8] < 0.95,
        "expected diffused positive curvature at face center, got {}",
        after_curv[8]
    );
}

#[test]
fn blast_group_combine_and_duplicate_work_cleanly() {
    // Box has 8 points and 6 faces. Group top/right faces and test group_combine + blast.
    let mut bx = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        center: [0.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    bx = eval_group_by_expr(
        &bx,
        &GroupByExprParams {
            group_name: "top".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.5".to_string(),
        },
    )
    .unwrap();
    bx = eval_group_by_bounds(
        &bx,
        &GroupByBoundsParams {
            group_name: "upper_pts".to_string(),
            domain: AttributeDomain::Point,
            min: [-2.0, 1.5, -2.0],
            max: [2.0, 2.5, 2.0],
            invert: false,
        },
    )
    .unwrap();

    // group_combine: promote upper_pts -> primitive require_all => matches ONLY the top face!
    let combined = eval_group_combine(
        &bx,
        &GroupCombineParams {
            group: "upper_all_prim".to_string(),
            mode: GroupCombineMode::Invert,
            source_a: "upper_pts".to_string(),
            source_b: None,
            domain: None,
            promote_domain: Some(AttributeDomain::Primitive),
            promote_require_all: true,
        },
    )
    .unwrap();
    // Inverted upper_pts selects lower 4 points; require_all prims = ONLY bottom face (1 face).
    assert_eq!(combined.groups["upper_all_prim"].selected_count(), 1);

    let unioned = eval_group_combine(
        &combined,
        &GroupCombineParams {
            group: "top_and_bot".to_string(),
            mode: GroupCombineMode::Union,
            source_a: "top".to_string(),
            source_b: Some("upper_all_prim".to_string()),
            domain: Some(AttributeDomain::Primitive),
            promote_domain: None,
            promote_require_all: false,
        },
    )
    .unwrap();
    assert_eq!(unioned.groups["top_and_bot"].selected_count(), 2);

    // blast keep_selected = true (Delete Non-Selected) keeps only top_and_bot (2 faces, 8 pts).
    let caps_only = eval_blast(
        &unioned,
        &BlastParams {
            group: Some("top_and_bot".to_string()),
            expr: None,
            domain: None,
            keep_selected: true,
            remove_unused_points: true,
        },
    )
    .unwrap();
    caps_only.validate().unwrap();
    assert_eq!(caps_only.prim_count(), 2);
    assert_eq!(caps_only.point_count(), 8);

    // blast delete alias check via serde + blasting only top leaves 1 face, 4 pts!
    let alias_parsed: OperatorParams =
        serde_json::from_str(r#"{"op":"delete","group":"top","delete_non_selected":false}"#)
            .unwrap();
    let bottom_only = execute_op(&alias_parsed, &[&caps_only]).unwrap();
    assert_eq!(bottom_only.prim_count(), 1);
    assert_eq!(bottom_only.point_count(), 4);

    // Point blast on point cloud preserves points cleanly without dropping primless pts.
    let pts_only = eval_scatter(
        &bottom_only,
        &ScatterParams {
            count: 10,
            seed: 7,
            group: None,
            density: None,
            density_attrib: None,
            relax_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let pts_half = eval_blast(
        &pts_only,
        &BlastParams {
            group: None,
            expr: Some("@P.x > 0.0".to_string()),
            domain: Some(AttributeDomain::Point),
            keep_selected: false,
            remove_unused_points: true,
        },
    )
    .unwrap();
    assert!(pts_half.point_count() > 0 && pts_half.point_count() < 10);

    // Duplicate: 4 copies around Y pivot -> radial clump with @copynum and @copyratio
    let unit = eval_box(&BoxParams {
        size: [0.2, 1.0, 0.2],
        center: [1.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let ring = eval_duplicate(
        &unit,
        &DuplicateParams {
            count: 4,
            translate: [0.0, 0.0, 0.0],
            rotate_deg: [0.0, 90.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            uniform_scale: 1.0,
            pivot: [0.0, 0.0, 0.0],
            cumulative: true,
            ..Default::default()
        },
    )
    .unwrap();
    ring.validate().unwrap();
    assert_eq!(ring.prim_count(), 24);
    let copynum = ring
        .get_attrib(AttributeDomain::Point, "copynum")
        .unwrap()
        .as_i32()
        .unwrap();
    assert_eq!(copynum[0], 0);
    assert_eq!(copynum[24], 3);
    let copyratio = ring
        .get_attrib(AttributeDomain::Point, "copyratio")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!((copyratio[24] - 1.0).abs() < 1e-5);
    // Copy 2 (rotated 180 deg around origin) puts center near [-1.0, 0.5, 0.0].
    assert!(ring.positions()[16].x < -0.5);

    // Non-cumulative linear array keeps straight-line translate while rotating locally.
    let stair = eval_duplicate(
        &unit,
        &DuplicateParams {
            count: 3,
            translate: [1.0, 0.0, 0.0],
            rotate_deg: [0.0, 45.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            uniform_scale: 1.0,
            pivot: [1.0, 0.5, 0.0],
            cumulative: false,
            ..Default::default()
        },
    )
    .unwrap();
    let copy2_z_sum: f32 = stair.positions()[16..24].iter().map(|p| p.z).sum::<f32>() / 8.0;
    let copy2_x_sum: f32 = stair.positions()[16..24].iter().map(|p| p.x).sum::<f32>() / 8.0;
    assert!((copy2_x_sum - 3.0).abs() < 1e-4);
    assert!(copy2_z_sum.abs() < 1e-4);
}
