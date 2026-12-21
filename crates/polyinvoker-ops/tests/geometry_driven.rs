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
            distance: Some(-0.04),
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
            distance: Some(0.0),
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
            distance: Some(-5.0),
            allow_empty: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(collapsed.prim_count(), 0);
}

#[test]
fn batch2_adversarial_geometry_regressions() {
    use polyinvoker_geo::{AttributeColumn, ElementGroup, Geometry, Topology};
    use polyinvoker_ops::{
        AttribExprParams, BevelParams, BoxParams, CylinderParams, MergeParams, UvProjectMode,
        UvProjectParams, eval_attrib_expr, eval_bevel, eval_box, eval_cylinder, eval_merge,
        eval_param_expr, eval_uv_project,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // P1-A1: vertical XY-plane closed loop carrying misleading `@N = Vec3::Y` must NOT flatten to empty
    let mut xy_loop = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    xy_loop
        .insert_attrib(
            AttributeDomain::Primitive,
            "N",
            AttributeColumn::from_vec3(vec![Vec3::Y]),
        )
        .unwrap();
    let xy_inset = eval_offset_curve(
        &[&xy_loop],
        &OffsetCurveParams {
            distance: Some(-0.1),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        xy_inset.prim_count(),
        1,
        "vertical XY loop must not flatten"
    );
    let xy_b = xy_inset.compute_bounds().unwrap();
    assert!((xy_b.size()[0] - 0.8).abs() < 1e-3);
    assert!((xy_b.size()[1] - 0.8).abs() < 1e-3);

    // P1-A2: CW outer + CCW inner hole must survive offset_curve with both outer and hole preserved
    let cw_outer = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-1.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let ccw_hole = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-0.4, 0.0, -0.4],
            [0.4, 0.0, -0.4],
            [0.4, 0.0, 0.4],
            [-0.4, 0.0, 0.4],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let ring_geo = eval_merge(&[&cw_outer, &ccw_hole]).unwrap();
    let ring_off = eval_offset_curve(
        &[&ring_geo],
        &OffsetCurveParams {
            distance: Some(-0.05),
            plane_normal: Some([0.0, 1.0, 0.0]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        ring_off.prim_count(),
        2,
        "CW outer + CCW hole must retain both outer and hole rings"
    );

    // P1-A2b: two cylinders sliced via Section -> offset_curve must retain BOTH loops
    let c1 = eval_cylinder(&CylinderParams {
        radius: 0.3,
        height: 1.0,
        segments: 16,
        center: [-0.6, 0.5, 0.0],
        ..Default::default()
    })
    .unwrap();
    let c2 = eval_cylinder(&CylinderParams {
        radius: 0.3,
        height: 1.0,
        segments: 16,
        center: [0.6, 0.5, 0.0],
        ..Default::default()
    })
    .unwrap();
    let both_cyls = eval_merge(&[&c1, &c2]).unwrap();
    let sec = eval_extract_curves(
        &both_cyls,
        &ExtractCurvesParams {
            mode: ExtractCurvesMode::Section,
            plane_origin: [0.0, 0.5, 0.0],
            plane_normal: [0.0, 1.0, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sec.prim_count(), 2);
    let sec_off = eval_offset_curve(
        &[&sec],
        &OffsetCurveParams {
            distance: Some(-0.05),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        sec_off.prim_count(),
        2,
        "Section -> offset_curve must keep both disconnected loops"
    );

    // P1-A3: offset_curve boolean mode with default `distance: None` must NOT apply -0.05 inset
    let thin_bar = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-0.5, 0.0, -0.03],
            [0.5, 0.0, -0.03],
            [0.5, 0.0, 0.03],
            [-0.5, 0.0, 0.03],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let clip_box = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-0.25, 0.0, -0.5],
            [0.25, 0.0, -0.5],
            [0.25, 0.0, 0.5],
            [-0.25, 0.0, 0.5],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let bool_default = eval_offset_curve(
        &[&thin_bar, &clip_box],
        &OffsetCurveParams {
            mode: OffsetCurveMode::Intersect,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(bool_default.prim_count(), 1);
    let bb = bool_default.compute_bounds().unwrap();
    assert!((bb.size()[0] - 0.50).abs() < 1e-3);
    assert!((bb.size()[2] - 0.06).abs() < 1e-3);

    // P1-A4: libm-deterministic Round join works for both outset and inset
    let round_out = eval_offset_curve(
        &[&clip_box],
        &OffsetCurveParams {
            distance: Some(0.08),
            join_type: OffsetJoinType::Round,
            arc_segments: 8,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(round_out.prim_count(), 1);
    assert!(round_out.point_count() > 16);
    let rb = round_out.compute_bounds().unwrap();
    assert!((rb.size()[0] - 0.66).abs() < 5e-3);

    // P1-A5: surface_sample with empty target_group on a polygon mesh must produce 0 hits
    let mut target_mesh = eval_box(&BoxParams::default()).unwrap();
    target_mesh
        .insert_group(
            "empty_pad",
            AttributeDomain::Primitive,
            vec![false; target_mesh.prim_count()],
        )
        .unwrap();
    let probe = Geometry::with_points(vec![Vec3::new(0.0, 0.6, 0.0)]);
    let sampled = eval_surface_sample(
        &probe,
        &target_mesh,
        &SurfaceSampleParams {
            target_group: Some("empty_pad".to_string()),
            hit_group: Some("hit".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!sampled.get_group("hit").unwrap().contains(0));

    // P1-A6: smooth 400-segment 180-degree arc must NOT collapse to 2-point chord
    let n_arc = 400usize;
    let mut arc_pts = Vec::with_capacity(n_arc + 1);
    for i in 0..=n_arc {
        let ang = std::f32::consts::PI * (i as f32) / (n_arc as f32);
        arc_pts.push(Vec3::new(libm::cosf(ang), 0.0, libm::sinf(ang)));
    }
    // Build a thin open strip along the arc and extract Boundary
    let mut strip_pos = Vec::with_capacity((n_arc + 1) * 2);
    for &p in &arc_pts {
        strip_pos.push(p);
        strip_pos.push(p + Vec3::new(0.0, 0.1, 0.0));
    }
    let mut strip_polys = Vec::with_capacity(n_arc);
    for i in 0..n_arc {
        let a = (i * 2) as u32;
        let b = (i * 2 + 2) as u32;
        let c = (i * 2 + 3) as u32;
        let d = (i * 2 + 1) as u32;
        strip_polys.push(vec![a, b, c, d]);
    }
    let strip = Geometry::from_points_and_polygons(strip_pos, &strip_polys).unwrap();
    let arc_curves = eval_extract_curves(&strip, &ExtractCurvesParams::default()).unwrap();
    assert!(
        arc_curves.point_count() > 50,
        "400-seg smooth 180-deg arc must not collapse to a chord (got {} pts)",
        arc_curves.point_count()
    );

    // P1-A8: orient_frame with use_parallel_transport=false & up_axis=[1,0,0] along +X must stay orthonormal
    let x_line = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        closed: false,
        ..Default::default()
    })
    .unwrap();
    let f_x = eval_orient_frame(
        &x_line,
        &OrientFrameParams {
            up_axis: [1.0, 0.0, 0.0],
            use_parallel_transport: false,
            ..Default::default()
        },
    )
    .unwrap();
    let fn_col = f_x
        .get_attrib(AttributeDomain::Point, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    let fb_col = f_x
        .get_attrib(AttributeDomain::Point, "bitangent")
        .unwrap()
        .as_vec3()
        .unwrap();
    for i in 0..3 {
        assert!((fn_col[i].length() - 1.0).abs() < 1e-4);
        assert!((fb_col[i].length() - 1.0).abs() < 1e-4);
    }

    // P1-A8 duplicate points: vertical polyline with duplicate point must have 0 fake corners
    let dup_poly = Geometry::from_raw(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ],
        Topology {
            vertex_to_point: Arc::new(vec![0, 1, 2, 3]),
            prim_offsets: Arc::new(vec![0, 4]),
            prim_kinds: Arc::new(vec![PrimKind::Polyline { closed: false }]),
        },
    )
    .unwrap();
    let f_dup = eval_orient_frame(&dup_poly, &OrientFrameParams::default()).unwrap();
    assert_eq!(
        f_dup
            .get_group("curve_corners")
            .unwrap()
            .mask
            .iter()
            .filter(|&&v| v)
            .count(),
        0
    );

    // P1-A9: uv_project(Triplanar) on beveled box has zero degenerate/negative UV faces (including -Z 45 deg bevels)
    let b = eval_box(&BoxParams::default()).unwrap();
    let bev = eval_bevel(
        &b,
        &BevelParams {
            width: 0.1,
            segments: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let uvd = eval_uv_project(
        &bev,
        &UvProjectParams {
            mode: UvProjectMode::Triplanar,
            ..Default::default()
        },
    )
    .unwrap();
    let uv_col = uvd
        .get_attrib(AttributeDomain::Vertex, "uv")
        .unwrap()
        .as_vec2()
        .unwrap();
    for p in 0..uvd.prim_count() {
        let r = uvd.topology.prim_vertex_range(p);
        let vs: Vec<_> = r.map(|vi| uv_col[vi]).collect();
        let mut area2 = 0.0f32;
        for i in 0..vs.len() {
            let a = vs[i];
            let b2 = vs[(i + 1) % vs.len()];
            area2 += a.x * b2.y - b2.x * a.y;
        }
        assert!(
            area2 > 1e-6,
            "Triplanar UV face {p} collapsed or flipped: area2={area2}"
        );
    }

    // P1-A10 & P3-20: dynamic in_group(g), detail() staged write, and $eval rejecting in_group
    let mut b_grp = eval_box(&BoxParams::default()).unwrap();
    let mut last_face = vec![false; b_grp.prim_count()];
    *last_face.last_mut().unwrap() = true;
    b_grp.groups.insert(
        "bottom_last".to_string(),
        ElementGroup::new(AttributeDomain::Primitive, last_face),
    );
    let dyn_out = eval_attrib_expr(
        &b_grp,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("hit".to_string()),
            expr: "let g = \"bottom_last\"; in_group(g)".to_string(),
            group: None,
        },
    )
    .unwrap();
    let hit_vals = dyn_out
        .get_attrib(AttributeDomain::Point, "hit")
        .unwrap()
        .as_f32()
        .unwrap();
    assert_eq!(hit_vals.iter().filter(|&&v| v > 0.5).count(), 4);

    let det_out = eval_attrib_expr(
        &b_grp,
        &AttribExprParams {
            domain: AttributeDomain::Detail,
            name: None,
            expr: "@x = 5.0; @y = detail(\"x\");".to_string(),
            group: None,
        },
    )
    .unwrap();
    assert_eq!(
        det_out
            .get_attrib(AttributeDomain::Detail, "y")
            .unwrap()
            .as_f32()
            .unwrap()[0],
        5.0
    );
    assert!(eval_param_expr("in_group(\"bottom_last\")", &BTreeMap::new()).is_err());

    // P2-15: bevel(inherit_groups_on_bevel = true) inherits bevel strips even for highest-indexed face
    let bev_inh = eval_bevel(
        &b_grp,
        &BevelParams {
            width: 0.08,
            segments: 1,
            inherit_groups_on_bevel: true,
            ..Default::default()
        },
    )
    .unwrap();
    let inh_cnt = bev_inh
        .get_group("bottom_last")
        .unwrap()
        .mask
        .iter()
        .filter(|&&v| v)
        .count();
    assert!(
        inh_cnt >= 5,
        "highest-indexed face must inherit its 4 edge bevel strips (got {inh_cnt})"
    );

    // P2-17: merge.source_attrib must not fail on conflicting upstream types of the overwritten column
    let mut b1 = eval_box(&BoxParams::default()).unwrap();
    b1.insert_attrib(
        AttributeDomain::Primitive,
        "src_id",
        AttributeColumn::from_strings(vec!["a".to_string(); b1.prim_count()]),
    )
    .unwrap();
    let mut b2 = eval_box(&BoxParams::default()).unwrap();
    b2.insert_attrib(
        AttributeDomain::Primitive,
        "src_id",
        AttributeColumn::from_i32(vec![1; b2.prim_count()]),
    )
    .unwrap();
    let merged = polyinvoker_ops::eval_merge_with_params(
        &[&b1, &b2],
        &MergeParams {
            source_attrib: Some("src_id".to_string()),
        },
    )
    .expect("merge.source_attrib must skip conflicting upstream types before overwriting");
    assert_eq!(merged.prim_count(), 12);
}

#[test]
fn external_review_planarity_world_up_and_holed_faces() {
    use polyinvoker_geo::{AttributeDomain, Geometry};
    use polyinvoker_ops::{
        CylinderParams, ExtrudeNormalMode, ExtrudeParams, PlanarFrameAlignment, eval_cylinder,
        eval_extrude, eval_extrude_with_holes,
    };

    // 1. External Review 2 P1: 48-sided large cylinder (7.5 deg dihedral < 8.0 deg threshold)
    //    must split cleanly into 48 individual side facets when `max_plane_distance = 0.0005` is set,
    //    and report accurate `@region_max_plane_error`, `@region_rms_plane_error`, `@region_planarity`.
    let cyl48 = eval_cylinder(&CylinderParams {
        radius: 10.0,
        height: 4.0,
        segments: 48,
        center: [0.0, 2.0, 0.0],
        ..Default::default()
    })
    .unwrap();
    let seg_angle_only = eval_segment_regions(
        &cyl48,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Planar,
            angle_threshold_deg: 8.0,
            max_plane_deviation_deg: Some(15.0),
            max_plane_distance: None,
            ..Default::default()
        },
    )
    .unwrap();
    let max_errs_merged = seg_angle_only
        .get_attrib(AttributeDomain::Primitive, "region_max_plane_error")
        .unwrap()
        .as_f32()
        .unwrap();
    let planarity_merged = seg_angle_only
        .get_attrib(AttributeDomain::Primitive, "region_planarity")
        .unwrap()
        .as_f32()
        .unwrap();
    let worst_merged_err = max_errs_merged.iter().copied().fold(0.0f32, f32::max);
    let worst_merged_planarity = planarity_merged.iter().copied().fold(1.0f32, f32::min);
    assert!(
        worst_merged_err > 0.005,
        "without max_plane_distance, merged 48-gon strips must show high plane error (got {worst_merged_err})"
    );
    assert!(
        worst_merged_planarity < 0.99,
        "merged curved strips should have reduced planarity (got {worst_merged_planarity})"
    );

    let seg_planar = eval_segment_regions(
        &cyl48,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Planar,
            angle_threshold_deg: 8.0,
            max_plane_deviation_deg: Some(15.0),
            max_plane_distance: Some(0.0005),
            ..Default::default()
        },
    )
    .unwrap();
    let rids = seg_planar
        .get_attrib(AttributeDomain::Primitive, "region_id")
        .unwrap()
        .as_i32()
        .unwrap();
    let unique_rids: std::collections::BTreeSet<i32> =
        rids.iter().copied().filter(|&r| r >= 0).collect();
    assert_eq!(
        unique_rids.len(),
        50,
        "48 side facets + top + bottom must yield 50 planar regions under max_plane_distance=0.0005 (got {})",
        unique_rids.len()
    );
    let max_errs_split = seg_planar
        .get_attrib(AttributeDomain::Primitive, "region_max_plane_error")
        .unwrap()
        .as_f32()
        .unwrap();
    let rms_errs_split = seg_planar
        .get_attrib(AttributeDomain::Primitive, "region_rms_plane_error")
        .unwrap()
        .as_f32()
        .unwrap();
    let planarity_split = seg_planar
        .get_attrib(AttributeDomain::Primitive, "region_planarity")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(max_errs_split.iter().all(|&e| e <= 1e-4));
    assert!(rms_errs_split.iter().all(|&e| e <= 1e-4));
    assert!(planarity_split.iter().all(|&p| p >= 0.999));

    // 2. External Review 1: Tall narrow gable wall keeps horizontal `+X` (`u_axis.y == 0`) under
    //    default `frame_alignment = WorldUp`, while `LongestEdge` tracks the longer vertical span.
    let gable_pts = vec![
        Vec3::new(-0.5, 0.0, 0.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(0.5, 2.2, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(-0.5, 2.2, 0.0),
    ];
    let gable =
        Geometry::from_points_and_polygons(gable_pts, &[vec![0, 1, 2, 4], vec![4, 2, 3]]).unwrap();
    let gable_wu = eval_segment_regions(
        &gable,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Planar,
            frame_alignment: PlanarFrameAlignment::WorldUp,
            ..Default::default()
        },
    )
    .unwrap();
    let q_wu = gable_wu
        .get_attrib(AttributeDomain::Primitive, "region_orient")
        .unwrap()
        .as_quat()
        .unwrap()[0];
    let u_wu = q_wu * Vec3::X;
    assert!(
        u_wu.y.abs() < 1e-5,
        "WorldUp must keep gable u_axis strictly horizontal (got {u_wu:?})"
    );
    let u_len_wu = gable_wu
        .get_attrib(AttributeDomain::Primitive, "region_u_len")
        .unwrap()
        .as_f32()
        .unwrap()[0];
    let v_len_wu = gable_wu
        .get_attrib(AttributeDomain::Primitive, "region_v_len")
        .unwrap()
        .as_f32()
        .unwrap()[0];
    assert!((u_len_wu - 1.0).abs() < 1e-3 && (v_len_wu - 3.0).abs() < 1e-3);

    let gable_le = eval_segment_regions(
        &gable,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Planar,
            frame_alignment: PlanarFrameAlignment::LongestEdge,
            ..Default::default()
        },
    )
    .unwrap();
    let u_len_le = gable_le
        .get_attrib(AttributeDomain::Primitive, "region_u_len")
        .unwrap()
        .as_f32()
        .unwrap()[0];
    let v_len_le = gable_le
        .get_attrib(AttributeDomain::Primitive, "region_v_len")
        .unwrap()
        .as_f32()
        .unwrap()[0];
    assert!(
        u_len_le >= v_len_le,
        "LongestEdge must satisfy u_len >= v_len"
    );

    // 3. External Review 1: Perforated/holed planar face in `extract_curves` (`@loop_role`, `outer_only`)
    //    AND single-input + multi-input `extrude`!
    let holed_pts = vec![
        // Outer 4x3 rectangle on XZ plane (Y = 0)
        Vec3::new(-2.0, 0.0, -1.5), // 0
        Vec3::new(2.0, 0.0, -1.5),  // 1
        Vec3::new(2.0, 0.0, 1.5),   // 2
        Vec3::new(-2.0, 0.0, 1.5),  // 3
        // Inner 1x1 window hole
        Vec3::new(-0.5, 0.0, -0.5), // 4
        Vec3::new(0.5, 0.0, -0.5),  // 5
        Vec3::new(0.5, 0.0, 0.5),   // 6
        Vec3::new(-0.5, 0.0, 0.5),  // 7
    ];
    let holed_face = Geometry::from_points_and_polygons(
        holed_pts,
        &[
            vec![0, 4, 5, 1],
            vec![1, 5, 6, 2],
            vec![2, 6, 7, 3],
            vec![3, 7, 4, 0],
        ],
    )
    .unwrap();
    let bnd_all = eval_extract_curves(
        &holed_face,
        &ExtractCurvesParams {
            mode: ExtractCurvesMode::Boundary,
            outer_only: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        bnd_all.prim_count(),
        2,
        "holed face has 1 outer + 1 hole loop"
    );
    let roles = bnd_all
        .get_attrib(AttributeDomain::Primitive, "loop_role")
        .unwrap()
        .as_strings()
        .unwrap();
    assert_eq!(roles.iter().filter(|r| r.as_str() == "outer").count(), 1);
    assert_eq!(roles.iter().filter(|r| r.as_str() == "hole").count(), 1);

    let bnd_outer = eval_extract_curves(
        &holed_face,
        &ExtractCurvesParams {
            mode: ExtractCurvesMode::Boundary,
            outer_only: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        bnd_outer.prim_count(),
        1,
        "outer_only=true must drop inner hole loop"
    );

    // Helper verifying closed 2-manifold topology (every undirected edge shared by 2 oppositely oriented faces).
    let assert_closed_2_manifold = |g: &Geometry, label: &str| {
        assert!(g.prim_count() > 0, "{label}: empty output");
        assert!(!g.has_nan_or_inf(), "{label}: NaN/Inf detected");
        let mut dir_edges: std::collections::HashMap<(u32, u32), usize> =
            std::collections::HashMap::new();
        for p in 0..g.prim_count() {
            let pts = g.topology.prim_points(p);
            for i in 0..pts.len() {
                let a = pts[i];
                let b = pts[(i + 1) % pts.len()];
                *dir_edges.entry((a, b)).or_insert(0) += 1;
            }
        }
        for (&(a, b), &cnt) in &dir_edges {
            assert_eq!(cnt, 1, "{label}: duplicate directed edge ({a},{b})");
            assert_eq!(
                dir_edges.get(&(b, a)).copied().unwrap_or(0),
                1,
                "{label}: boundary or non-manifold edge ({a},{b})"
            );
        }
    };

    // 3a. Single-input `extrude` directly on the 2-loop holed boundary produces a watertight perforated solid
    let ext_params = ExtrudeParams {
        mode: ExtrudeNormalMode::Direction,
        direction: [0.0, 1.0, 0.0],
        distance: 0.1,
        ..Default::default()
    };
    let solid_single = eval_extrude(&bnd_all, &ext_params).unwrap();
    assert_closed_2_manifold(&solid_single, "holed_single");

    // 3b. Multi-input `extrude` with holed `inputs[0]` AND offset inner aperture `inputs[1]`
    let inset_holes = eval_offset_curve(
        &[&bnd_all],
        &OffsetCurveParams {
            distance: Some(-0.15),
            plane_normal: Some([0.0, 1.0, 0.0]),
            ..Default::default()
        },
    )
    .unwrap();
    let solid_multi = eval_extrude_with_holes(&[&bnd_all, &inset_holes], &ext_params).unwrap();
    assert_closed_2_manifold(&solid_multi, "holed_multi");
    let shells_multi = eval_segment_regions(
        &solid_multi,
        &SegmentRegionsParams {
            mode: SegmentRegionsMode::Connected,
            ..Default::default()
        },
    )
    .unwrap();
    let part_ids: std::collections::BTreeSet<i32> = shells_multi
        .get_attrib(AttributeDomain::Primitive, "part_id")
        .unwrap()
        .as_i32()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(
        part_ids.len(),
        2,
        "outer bezel frame + window trim bezel frame = 2 clean watertight shells (got {:?})",
        part_ids
    );
}
