use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry};
use polyinvoker_ops::{
    AttribCreateParams, AttribExprParams, BevelParams, BooleanMode, BooleanParams, BoxParams,
    ClipKeep, ClipParams, CylinderParams, ExtrudeParams, GridParams, GroupByExprParams,
    ImportObjParams, LiteralAttrValue, MergeParams, VoronoiFractureParams, eval_attrib_create,
    eval_attrib_expr, eval_bevel, eval_boolean, eval_box, eval_clip, eval_cylinder, eval_extrude,
    eval_grid, eval_group_by_expr, eval_import_obj, eval_merge_with_params, eval_voronoi_fracture,
};

#[test]
fn boolean_preserves_upstream_prim_point_groups_and_detail_attribs() {
    let base = eval_box(&BoxParams {
        size: [2.0, 1.0, 2.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let base = eval_group_by_expr(
        &base,
        &GroupByExprParams {
            group_name: "top_armor".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let base = eval_group_by_expr(
        &base,
        &GroupByExprParams {
            group_name: "upper_pts".to_string(),
            domain: AttributeDomain::Point,
            expr: "@P.y > 0.8".to_string(),
        },
    )
    .unwrap();
    let base = eval_attrib_create(
        &base,
        &AttribCreateParams {
            name: "asset_code".to_string(),
            domain: AttributeDomain::Detail,
            value: LiteralAttrValue::String("hull_v5".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    let cutter = eval_cylinder(&CylinderParams {
        radius: 0.35,
        height: 1.5,
        center: [0.0, 0.5, 0.0],
        segments: 16,
        ..Default::default()
    })
    .unwrap();
    let cutter = eval_group_by_expr(
        &cutter,
        &GroupByExprParams {
            group_name: "cutter_wall".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "abs(@N.y) < 0.2".to_string(),
        },
    )
    .unwrap();

    let res = eval_boolean(
        &[&base, &cutter],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            cut_material: Some("machined".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let top = res.get_group("top_armor").expect("top_armor preserved");
    assert_eq!(top.domain, AttributeDomain::Primitive);
    assert!(top.selected_count() > 0, "top_armor faces survived boolean");

    let cwall = res.get_group("cutter_wall").expect("cutter_wall preserved");
    assert!(
        cwall.selected_count() > 0,
        "cutter_wall propagated onto cut bore"
    );

    let upts = res.get_group("upper_pts").expect("upper_pts preserved");
    assert_eq!(upts.domain, AttributeDomain::Point);
    assert!(upts.selected_count() > 0);
    assert!(upts.selected_count() < res.point_count());

    assert!(res.get_group("boolean_cut").unwrap().selected_count() > 0);
    assert!(res.get_group("boolean_keep").unwrap().selected_count() > 0);

    let code = res
        .get_attrib(AttributeDomain::Detail, "asset_code")
        .and_then(AttributeColumn::as_strings)
        .expect("detail attrib preserved");
    assert_eq!(code[0], "hull_v5");
}

#[test]
fn clip_and_voronoi_preserve_upstream_groups_and_detail() {
    let base = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        center: [0.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let base = eval_group_by_expr(
        &base,
        &GroupByExprParams {
            group_name: "roof".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let base = eval_attrib_create(
        &base,
        &AttribCreateParams {
            name: "revision".to_string(),
            domain: AttributeDomain::Detail,
            value: LiteralAttrValue::I32(5),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    let clipped = eval_clip(
        &base,
        &ClipParams {
            origin: [0.0, 1.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            keep: ClipKeep::Front,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(clipped.get_group("roof").unwrap().selected_count() > 0);
    assert!(clipped.get_group("clip_cut").unwrap().selected_count() > 0);
    assert_eq!(
        clipped
            .get_attrib(AttributeDomain::Detail, "revision")
            .and_then(AttributeColumn::as_i32)
            .unwrap()[0],
        5
    );

    let seeds = Geometry::with_points(vec![
        glam::Vec3::new(-0.5, 1.0, 0.0),
        glam::Vec3::new(0.5, 1.0, 0.0),
    ]);
    let fractured =
        eval_voronoi_fracture(&[&base, &seeds], &VoronoiFractureParams::default()).unwrap();
    assert!(fractured.get_group("roof").unwrap().selected_count() > 0);
    assert!(
        fractured
            .get_group("fracture_interior")
            .unwrap()
            .selected_count()
            > 0
    );
}

#[test]
fn bevel_preserves_groups_and_point_attribs_with_isolation_policy() {
    let base = eval_box(&BoxParams {
        size: [1.0, 1.0, 1.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let base = eval_group_by_expr(
        &base,
        &GroupByExprParams {
            group_name: "top_face".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let base = eval_group_by_expr(
        &base,
        &GroupByExprParams {
            group_name: "top_pts".to_string(),
            domain: AttributeDomain::Point,
            expr: "@P.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let base = eval_attrib_expr(
        &base,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("wear".to_string()),
            expr: "@P.y".to_string(),
            group: None,
        },
    )
    .unwrap();

    // Default policy: bevel_faces do NOT steal `top_face` group
    let bev_isolated = eval_bevel(
        &base,
        &BevelParams {
            width: 0.08,
            segments: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let top_iso = bev_isolated.get_group("top_face").unwrap();
    let bev_grp = bev_isolated.get_group("bevel_faces").unwrap();
    assert_eq!(top_iso.selected_count(), 1);
    assert!(bev_grp.selected_count() > 0);
    for p in 0..bev_isolated.prim_count() {
        assert!(!(top_iso.contains(p) && bev_grp.contains(p)));
    }
    let wear = bev_isolated
        .get_attrib(AttributeDomain::Point, "wear")
        .and_then(AttributeColumn::as_f32)
        .expect("@wear point attrib preserved across bevel");
    assert!(wear.iter().any(|&v| (v - 1.0).abs() < 1e-4));
    assert!(wear.iter().any(|&v| v.abs() < 1e-4));
    let top_pts = bev_isolated.get_group("top_pts").unwrap();
    assert!(top_pts.selected_count() > 0);
    assert!(top_pts.selected_count() < bev_isolated.point_count());

    // Opt-in policy: bevel strips adjacent to top_face inherit `top_face`
    let bev_inherited = eval_bevel(
        &base,
        &BevelParams {
            width: 0.08,
            segments: 1,
            inherit_groups_on_bevel: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        bev_inherited
            .get_group("top_face")
            .unwrap()
            .selected_count()
            > 1,
        "inherit_groups_on_bevel propagates group onto adjacent bevel strips"
    );
}

#[test]
fn full_chain_with_in_group_rel_p_bbox_detail_and_merge_source_id() {
    let b0 = eval_box(&BoxParams {
        size: [2.0, 1.0, 1.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let b1 = eval_box(&BoxParams {
        size: [1.0, 2.0, 1.0],
        center: [2.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();

    let merged = eval_merge_with_params(
        &[&b0, &b1],
        &MergeParams {
            source_attrib: Some("source_id".to_string()),
        },
    )
    .unwrap();
    let prim_src = merged
        .get_attrib(AttributeDomain::Primitive, "source_id")
        .and_then(AttributeColumn::as_i32)
        .unwrap();
    assert_eq!(prim_src.iter().filter(|&&id| id == 0).count(), 6);
    assert_eq!(prim_src.iter().filter(|&&id| id == 1).count(), 6);

    let tagged = eval_attrib_create(
        &merged,
        &AttribCreateParams {
            name: "panel_scale".to_string(),
            domain: AttributeDomain::Detail,
            value: LiteralAttrValue::F32(2.5),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();
    let grouped = eval_group_by_expr(
        &tagged,
        &GroupByExprParams {
            group_name: "upper_half".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@rel_P.y > 0.5 && @bbox_size.x > 2.5".to_string(),
        },
    )
    .unwrap();
    assert!(grouped.get_group("upper_half").unwrap().selected_count() > 0);

    let beveled = eval_bevel(
        &grouped,
        &BevelParams {
            width: 0.05,
            segments: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let selected = eval_group_by_expr(
        &beveled,
        &GroupByExprParams {
            group_name: "refined_target".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "in_group(\"upper_half\") && !in_group(\"bevel_faces\") && !in_group(\"nonexistent\") && detail(\"panel_scale\") > 2.0".to_string(),
        },
    )
    .unwrap();
    assert!(
        selected
            .get_group("refined_target")
            .unwrap()
            .selected_count()
            > 0
    );

    let computed = eval_attrib_expr(
        &selected,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("scaled_h".to_string()),
            expr: "@rel_P.y * detail(\"panel_scale\") + detail(\"missing_key\", 10.0)".to_string(),
            group: None,
        },
    )
    .unwrap();
    let sh = computed
        .get_attrib(AttributeDomain::Point, "scaled_h")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    assert!(sh.iter().all(|v| v.is_finite()));
    assert!((sh.iter().copied().fold(f32::INFINITY, f32::min) - 10.0).abs() < 1e-3);
    assert!((sh.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 12.5).abs() < 1e-3);

    // Flat 2D grid: @rel_P.y on zero-thickness axis must evaluate cleanly to 0.5 (never NaN!)
    let flat = eval_grid(&GridParams::default()).unwrap();
    let flat_rel = eval_attrib_expr(
        &flat,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: Some("ry".to_string()),
            expr: "@rel_P.y".to_string(),
            group: None,
        },
    )
    .unwrap();
    let ry = flat_rel
        .get_attrib(AttributeDomain::Point, "ry")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    assert!(ry.iter().all(|&v| (v - 0.5).abs() < 1e-6));

    // Extrude still preserves upstream group while creating extrude_front / extrude_side
    let ext = eval_extrude(
        &selected,
        &ExtrudeParams {
            group: Some("refined_target".to_string()),
            distance: 0.1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(ext.get_group("extrude_front").unwrap().selected_count() > 0);
    assert!(ext.get_group("extrude_side").unwrap().selected_count() > 0);
    assert!(ext.get_group("upper_half").unwrap().selected_count() > 0);
}

#[test]
fn import_obj_roundtrip_loads_mesh_cleanly() {
    let cube = eval_box(&BoxParams::default()).unwrap();
    let obj_str = polyinvoker_io::try_to_obj_string(&cube).unwrap();
    let tmp = std::env::temp_dir().join("polyinvoker_v05_import_obj_test.obj");
    std::fs::write(&tmp, obj_str).unwrap();

    let imported = eval_import_obj(&ImportObjParams {
        path: tmp.to_string_lossy().into_owned(),
        weld_distance: None,
        auto_weld: true,
    })
    .unwrap();
    let _ = std::fs::remove_file(&tmp);

    assert_eq!(imported.point_count(), 8);
    assert_eq!(imported.prim_count(), 6);
}
