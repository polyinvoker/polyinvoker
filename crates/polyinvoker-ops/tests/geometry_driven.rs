use glam::Vec3;
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry, PrimKind};
use polyinvoker_ops::{
    AttribCreateParams, AttribExprParams, BoxParams, CurveMode, CurveParams, CylinderParams,
    ExtractCurvesMode, ExtractCurvesParams, ExtrudeParams, GroupByExprParams, LiteralAttrValue,
    OffsetCurveMode, OffsetCurveParams, OffsetJoinType, OrientFrameParams, RayProjectParams,
    ResampleParams, SegmentRegionsMode, SegmentRegionsParams, SurfaceSampleParams, TransformParams,
    eval_attrib_create, eval_attrib_expr, eval_box, eval_curve, eval_cylinder, eval_extract_curves,
    eval_extrude_with_holes, eval_group_by_expr, eval_merge, eval_offset_curve, eval_orient_frame,
    eval_ray_project, eval_resample, eval_segment_regions, eval_surface_sample, eval_transform,
    eval_triangulate,
};

#[test]
fn surface_sample_and_ray_project_v2_transfer_attribs_and_groups() {
    let target = eval_box(&BoxParams {
        size: [2.0, 0.5, 2.0],
        center: [0.0, 0.25, 0.0],
        divisions: [2, 1, 2],
    })
    .unwrap();
    let target = eval_attrib_create(
        &target,
        &AttribCreateParams {
            name: "material".to_string(),
            domain: AttributeDomain::Primitive,
            value: LiteralAttrValue::String("armor_plate".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();
    let target = eval_attrib_expr(
        &target,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("temp".to_string()),
            expr: "@P.x + 10.0".to_string(),
            group: None,
        },
    )
    .unwrap();
    let target = eval_group_by_expr(
        &target,
        &GroupByExprParams {
            group_name: "top_deck".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();

    // Two probe points: one 0.2m above top deck (hit), one far away at X=5.0 (miss under max_distance=0.5)
    let probes = Geometry::with_points(vec![Vec3::new(0.4, 0.7, 0.0), Vec3::new(5.0, 0.7, 0.0)]);
    let sampled = eval_surface_sample(
        &probes,
        &target,
        &SurfaceSampleParams {
            max_distance: Some(0.5),
            snap_position: true,
            offset: 0.01,
            align_normal: true,
            hit_group: Some("sample_hit".to_string()),
            transfer_attribs: vec!["temp".to_string(), "material".to_string()],
            transfer_groups: vec!["top_deck".to_string()],
            ..Default::default()
        },
    )
    .unwrap();

    let hit_grp = sampled.get_group("sample_hit").unwrap();
    assert!(hit_grp.contains(0));
    assert!(!hit_grp.contains(1));

    // Snapped Y = 0.5 + 0.01 = 0.51; miss stays at Y = 0.7
    assert!((sampled.positions()[0].y - 0.51).abs() < 1e-3);
    assert!((sampled.positions()[1].y - 0.7).abs() < 1e-4);

    let dists = sampled
        .get_attrib(AttributeDomain::Point, "closest_dist")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    assert!((dists[0] - 0.2).abs() < 1e-3);
    assert!(dists[1] < 0.0);

    let temp = sampled
        .get_attrib(AttributeDomain::Point, "temp")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    assert!((temp[0] - 10.4).abs() < 1e-2);

    let mats = sampled
        .get_attrib(AttributeDomain::Point, "material")
        .and_then(AttributeColumn::as_strings)
        .unwrap();
    assert_eq!(mats[0], "armor_plate");

    let deck = sampled.get_group("top_deck").unwrap();
    assert!(deck.contains(0));
    assert!(!deck.contains(1));

    // Enhanced ray_project in probe-only mode (`snap_position = false`)
    let ray_probed = eval_ray_project(
        &probes,
        &target,
        &RayProjectParams {
            direction: Some([0.0, -1.0, 0.0]),
            bidirectional: false,
            max_distance: 1.0,
            snap_position: false,
            hit_group: Some("ray_hit".to_string()),
            dist_attrib: Some("hit_dist".to_string()),
            transfer_attribs: vec!["material".to_string(), "temp".to_string()],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (ray_probed.positions()[0].y - 0.7).abs() < 1e-5,
        "probe-only must not move @P"
    );
    assert!(ray_probed.get_group("ray_hit").unwrap().contains(0));
    assert!(!ray_probed.get_group("ray_hit").unwrap().contains(1));
    let hd = ray_probed
        .get_attrib(AttributeDomain::Point, "hit_dist")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    assert!((hd[0] - 0.2).abs() < 1e-3);
    assert!(hd[1] < 0.0);
    assert_eq!(
        ray_probed
            .get_attrib(AttributeDomain::Point, "material")
            .and_then(AttributeColumn::as_strings)
            .unwrap()[0],
        "armor_plate"
    );
}

#[test]
fn segment_regions_planar_obb_and_connected_shells() {
    // Subdivided + triangulated + rotated box must still segment into exactly 6 clean planar regions!
    let b = eval_box(&BoxParams {
        size: [1.6, 0.8, 1.0],
        center: [0.0, 0.4, 0.0],
        divisions: [3, 2, 2],
    })
    .unwrap();
    let b = eval_triangulate(&b).unwrap();
    let b = eval_transform(
        &b,
        &TransformParams {
            rotate_deg: [23.0, 37.0, -14.0],
            ..Default::default()
        },
    )
    .unwrap();

    let seg = eval_segment_regions(
        &b,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Planar,
            angle_threshold_deg: 5.0,
            ..Default::default()
        },
    )
    .unwrap();

    let rcount = seg
        .get_attrib(AttributeDomain::Detail, "region_count")
        .and_then(AttributeColumn::as_i32)
        .unwrap()[0];
    assert_eq!(rcount, 6, "triangulated rotated box has 6 planar regions");

    // Emit centers must produce 6 oriented points with exact largest face dimensions 1.6 x 1.0
    let centers = eval_segment_regions(
        &b,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Planar,
            angle_threshold_deg: 5.0,
            emit_centers: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(centers.point_count(), 6);
    let u_lens = centers
        .get_attrib(AttributeDomain::Point, "region_u_len")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    let v_lens = centers
        .get_attrib(AttributeDomain::Point, "region_v_len")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    // Largest regions are the 1.6 x 1.0 faces (sorted descending by area)
    assert!((u_lens[0] - 1.6).abs() < 1e-3, "got u_len={}", u_lens[0]);
    assert!((v_lens[0] - 1.0).abs() < 1e-3, "got v_len={}", v_lens[0]);

    // Verify canonical frame: orient * +Y == region normal!
    let orients = centers
        .get_attrib(AttributeDomain::Point, "orient")
        .and_then(AttributeColumn::as_quat)
        .unwrap();
    let norms = centers
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3)
        .unwrap();
    for i in 0..6 {
        let local_y = orients[i] * Vec3::Y;
        assert!(
            local_y.dot(norms[i]) > 0.999,
            "orient +Y must match region normal"
        );
    }

    // Connected mode on 3 separate boxes
    let s0 = eval_box(&BoxParams {
        size: [0.4, 0.4, 0.4],
        center: [-2.0, 0.2, 0.0],
        ..Default::default()
    })
    .unwrap();
    let s1 = eval_box(&BoxParams {
        size: [0.4, 0.4, 0.4],
        center: [0.0, 0.2, 0.0],
        ..Default::default()
    })
    .unwrap();
    let s2 = eval_box(&BoxParams {
        size: [0.4, 0.4, 0.4],
        center: [2.0, 0.2, 0.0],
        ..Default::default()
    })
    .unwrap();
    let merged = eval_merge(&[&s0, &s1, &s2]).unwrap();
    let conn = eval_segment_regions(
        &merged,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Connected,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        conn.get_attrib(AttributeDomain::Detail, "part_count")
            .and_then(AttributeColumn::as_i32)
            .unwrap()[0],
        3
    );
}

#[test]
fn extract_curves_region_borders_creases_and_sections() {
    let b = eval_box(&BoxParams {
        size: [1.2, 0.6, 0.8],
        center: [0.0, 0.3, 0.0],
        divisions: [3, 2, 2],
    })
    .unwrap();
    let b = eval_triangulate(&b).unwrap();
    let seg = eval_segment_regions(&b, &SegmentRegionsParams::default()).unwrap();

    // Extracting region borders with collinear simplification recovers 6 clean 4-vertex closed rectangles!
    let borders = eval_extract_curves(
        &seg,
        &ExtractCurvesParams {
            mode: ExtractCurvesMode::RegionBorder,
            simplify_collinear_deg: 0.5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(borders.prim_count(), 6);
    for p in 0..6 {
        assert_eq!(
            borders.topology.prim_kind(p),
            PrimKind::Polyline { closed: true }
        );
        assert_eq!(borders.topology.prim_points(p).len(), 4);
    }

    // Plane section slicing a vertical cylinder at Y = 0.5 yields 1 closed circle loop
    let cyl = eval_cylinder(&CylinderParams {
        radius: 0.5,
        height: 2.0,
        center: [0.0, 1.0, 0.0],
        segments: 24,
        ..Default::default()
    })
    .unwrap();
    let sec = eval_extract_curves(
        &cyl,
        &ExtractCurvesParams {
            mode: ExtractCurvesMode::Section,
            plane_origin: [0.0, 0.5, 0.0],
            plane_normal: [0.0, 1.0, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sec.prim_count(), 1);
    assert_eq!(
        sec.topology.prim_kind(0),
        PrimKind::Polyline { closed: true }
    );
    for &pt in sec.positions() {
        assert!((pt.y - 0.5).abs() < 1e-4);
        assert!((Vec3::new(pt.x, 0.0, pt.z).length() - 0.5).abs() < 0.02);
    }
}

#[test]
fn orient_frame_classifies_straight_runs_and_corners_on_contour() {
    // 2.0m x 1.0m rectangular contour resampled to 0.2m spacing -> 4 sharp 90° corners + 4 straight runs
    let rect = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let resampled = eval_resample(
        &rect,
        &ResampleParams {
            segment_length: Some(0.25),
            segments: None,
            group: None,
        },
    )
    .unwrap();
    let framed = eval_orient_frame(
        &resampled,
        &OrientFrameParams {
            straight_angle_tol_deg: 15.0,
            ..Default::default()
        },
    )
    .unwrap();

    let corners = framed.get_group("curve_corners").unwrap();
    let straight = framed.get_group("curve_straight").unwrap();
    assert_eq!(corners.selected_count(), 4, "rectangle has 4 corners");
    assert!(straight.selected_count() > 8, "straight segments detected");

    let run_lengths = framed
        .get_attrib(AttributeDomain::Point, "run_length")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    let max_run = run_lengths.iter().copied().fold(0.0f32, f32::max);
    assert!(
        max_run > 1.2 && max_run <= 2.01,
        "long edge straight run length expected ~1.5..2.0, got {max_run}"
    );
}

#[test]
fn offset_curve_handles_trapezoid_hexagon_l_notch_tilted_and_2d_clipping() {
    // L-shaped notched concave polygon tilted at 35 deg in 3D space!
    let l_poly = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-0.40, 0.0, -0.30],
            [0.40, 0.0, -0.30],
            [0.40, 0.0, 0.05],
            [0.05, 0.0, 0.05],
            [0.05, 0.0, 0.30],
            [-0.40, 0.0, 0.30],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let tilted_l = eval_transform(
        &l_poly,
        &TransformParams {
            rotate_deg: [35.0, 22.0, -11.0],
            translate: [0.3, 0.8, -0.2],
            ..Default::default()
        },
    )
    .unwrap();

    let inset_l = eval_offset_curve(
        &[&tilted_l],
        &OffsetCurveParams {
            distance: -0.04,
            join_type: OffsetJoinType::Miter,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(inset_l.prim_count(), 1);
    assert_eq!(
        inset_l.topology.prim_kind(0),
        PrimKind::Polyline { closed: true }
    );

    // Multi-input hole-punched extrude `[outer, inset]` produces a watertight solid frame directly!
    let frame = eval_extrude_with_holes(
        &[&tilted_l, &inset_l],
        &ExtrudeParams {
            distance: 0.03,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(frame.prim_count() > 20);
    let mut directed_edges: std::collections::HashMap<(u32, u32), usize> =
        std::collections::HashMap::new();
    for p in 0..frame.prim_count() {
        let pts = frame.topology.prim_points(p);
        for i in 0..pts.len() {
            let u = pts[i];
            let v = pts[(i + 1) % pts.len()];
            *directed_edges.entry((u, v)).or_insert(0) += 1;
        }
    }
    for (&(u, v), &cnt) in &directed_edges {
        assert_eq!(
            cnt, 1,
            "non-manifold directed edge ({u} -> {v}) count={cnt}"
        );
        assert_eq!(
            directed_edges.get(&(v, u)).copied().unwrap_or(0),
            1,
            "open boundary / mismatched twin edge ({u} -> {v})"
        );
    }

    // 2D Boolean Intersect: clip a horizontal louver bar against the L-shaped notched polygon!
    let louver_bar = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-0.50, 0.0, 0.14],
            [0.50, 0.0, 0.14],
            [0.50, 0.0, 0.20],
            [-0.50, 0.0, 0.20],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let clipped = eval_offset_curve(
        &[&louver_bar, &l_poly],
        &OffsetCurveParams {
            distance: 0.0,
            mode: OffsetCurveMode::Intersect,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(clipped.prim_count(), 1);
    let cb = clipped.compute_bounds().unwrap();
    // Inside the L-notch at Z in [0.14, 0.20], X must be clipped strictly to [-0.40, +0.05]!
    assert!(
        (cb.min[0] - (-0.40)).abs() < 1e-3,
        "got min_x={}",
        cb.min[0]
    );
    assert!((cb.max[0] - 0.05).abs() < 1e-3, "got max_x={}", cb.max[0]);

    // Over-inset collapse returns valid empty geometry gracefully when `allow_empty = true`
    let collapsed = eval_offset_curve(
        &[&l_poly],
        &OffsetCurveParams {
            distance: -5.0,
            allow_empty: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(collapsed.prim_count(), 0);
}
