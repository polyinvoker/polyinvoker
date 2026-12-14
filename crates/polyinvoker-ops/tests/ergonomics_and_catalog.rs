use polyinvoker_geo::AttributeDomain;
use polyinvoker_ops::{catalog, *};

#[test]
fn catalog_matches_operator_params_and_resolves_aliases_and_focused_schemas() {
    let full = serde_json::to_value(schemars::schema_for!(OperatorParams)).unwrap();
    let schema_ops: std::collections::BTreeSet<String> = full["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            v["properties"]["op"]["enum"][0]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();

    let catalog = catalog::operator_catalog();
    assert_eq!(catalog.len(), schema_ops.len());
    let cat_ops: std::collections::BTreeSet<String> =
        catalog.iter().map(|e| e.op.to_string()).collect();
    assert_eq!(cat_ops, schema_ops);

    // Every catalog minimal_example and every alias MUST deserialize into OperatorParams cleanly!
    for entry in &catalog {
        let parsed: OperatorParams = serde_json::from_value(entry.example.clone())
            .unwrap_or_else(|e| panic!("catalog example for '{}' failed: {e}", entry.op));
        assert_eq!(parsed.op_name(), entry.op);

        for &alias in entry.aliases {
            let mut aliased = entry.example.clone();
            aliased
                .as_object_mut()
                .unwrap()
                .insert("op".to_string(), serde_json::json!(alias));
            let parsed_alias: OperatorParams = serde_json::from_value(aliased)
                .unwrap_or_else(|e| panic!("alias '{alias}' -> '{}' failed: {e}", entry.op));
            assert_eq!(parsed_alias.op_name(), entry.op);
            assert_eq!(catalog::resolve_operator_name(alias), Some(entry.op));
        }
    }

    // Verify focused single-operator schema extracts both variant and sub-definitions (e.g. VoronoiFracture / Bevel / Delete alias)
    let del_schema = catalog::operator_schema_for("delete").unwrap();
    assert_eq!(del_schema["op"], "blast");
    assert!(!del_schema["schema"]["properties"]["keep_selected"].is_null());

    let bevel_schema = catalog::operator_schema_for("bevel").unwrap();
    assert_eq!(bevel_schema["op"], "bevel");
    assert!(!bevel_schema["schema"]["properties"]["width"].is_null());
    assert_eq!(
        bevel_schema["input_roles"],
        serde_json::json!(["solid_mesh"])
    );

    // Multi-input operators surface exact ordered input_roles so agents never invert port order
    let copy_schema = catalog::operator_schema_for("copy_to_points").unwrap();
    assert_eq!(
        copy_schema["input_roles"],
        serde_json::json!([
            "prototype_0..N (geometry to copy)",
            "target_points (placement points; last input)"
        ])
    );
    let col_schema = catalog::operator_schema_for("space_colonization").unwrap();
    assert_eq!(
        col_schema["input_roles"],
        serde_json::json!([
            "seed_root_points",
            "attractor_points",
            "optional_obstacle_mesh"
        ])
    );
    let frac_schema = catalog::operator_schema_for("voronoi_fracture").unwrap();
    assert_eq!(
        frac_schema["input_roles"],
        serde_json::json!(["target_solid", "seed_points"])
    );

    // Unknown operator suggests closest match
    let err = catalog::operator_schema_for("bevl")
        .unwrap_err()
        .to_string();
    assert!(err.contains("did you mean 'bevel'"), "got: {err}");
}

#[test]
fn duplicate_fitted_radial_and_scatter_copy_jitter_work_cleanly() {
    // 1. Fitted linear duplicate: 5 treads spanning [0, 2.0, 4.0]
    let step = eval_box(&BoxParams {
        size: [1.0, 0.2, 0.5],
        center: [0.0, 0.1, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let stairs = eval_duplicate(
        &step,
        &DuplicateParams {
            count: 5,
            total_translate: Some([0.0, 2.0, 4.0]),
            ..Default::default()
        },
    )
    .unwrap();
    let bounds = stairs.compute_bounds().unwrap();
    assert!((bounds.max[1] - 2.2).abs() < 1e-4);
    assert!((bounds.max[2] - 4.25).abs() < 1e-4);

    // 2. Full-circle 360° radial duplicate places 4 symmetric blades around Y axis
    let fin = eval_box(&BoxParams {
        size: [0.2, 0.5, 0.1],
        center: [1.0, 0.25, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let ring = eval_duplicate(
        &fin,
        &DuplicateParams {
            count: 4,
            radial_total_deg: Some(360.0),
            ..Default::default()
        },
    )
    .unwrap();
    let ring_bounds = ring.compute_bounds().unwrap();
    assert!((ring_bounds.min[0] - (-1.1)).abs() < 1e-3);
    assert!((ring_bounds.max[0] - 1.1).abs() < 1e-3);
    assert!((ring_bounds.min[2] - (-1.1)).abs() < 1e-3);
    assert!((ring_bounds.max[2] - 1.1).abs() < 1e-3);

    // 3. Built-in scatter + copy_to_points jitter produces non-uniform @pscale, @orient, and varied heights without attrib_expr
    let ground = eval_grid(&GridParams {
        size: [4.0, 4.0],
        rows: 4,
        cols: 4,
        ..Default::default()
    })
    .unwrap();
    let pts = eval_scatter(
        &ground,
        &ScatterParams {
            count: 16,
            seed: 9,
            yaw_jitter_deg: 180.0,
            tilt_jitter_deg: 15.0,
            scale_range: Some([0.6, 1.4]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(pts.get_attrib(AttributeDomain::Point, "orient").is_some());
    let pscales = pts
        .get_attrib(AttributeDomain::Point, "pscale")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(pscales.iter().any(|&v| v < 0.95));
    assert!(pscales.iter().any(|&v| v > 1.05));

    let cone = eval_cylinder(&CylinderParams {
        radius: 0.2,
        radius_top: Some(0.05),
        height: 1.0,
        center: [0.0, 0.5, 0.0],
        ..Default::default()
    })
    .unwrap();
    let instanced = eval_copy_to_points(
        &[&cone, &pts],
        &CopyToPointsParams {
            pack_instances: true,
            yaw_jitter_deg: 45.0,
            scale_range: Some([0.8, 1.2]),
            seed: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(instanced.prim_count(), 16);
}

#[test]
fn diagnostic_errors_suggest_closest_groups_and_attributes() {
    let bx = eval_box(&BoxParams::default()).unwrap();
    let grouped = eval_group_by_bounds(
        &bx,
        &GroupByBoundsParams {
            group_name: "top_cap".to_string(),
            domain: AttributeDomain::Primitive,
            min: [-1.0, 0.4, -1.0],
            max: [1.0, 1.0, 1.0],
            invert: false,
        },
    )
    .unwrap();

    let grp_err = eval_blast(
        &grouped,
        &BlastParams {
            group: Some("top_cpa".to_string()),
            ..Default::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(grp_err.contains("available groups:"), "got: {grp_err}");
    assert!(grp_err.contains("'top_cap'"), "got: {grp_err}");
    assert!(grp_err.contains("did you mean 'top_cap'"), "got: {grp_err}");

    let attr_err = eval_attrib_promote(
        &grouped,
        &AttribPromoteParams {
            name: "P_typo".to_string(),
            from_domain: AttributeDomain::Point,
            to_domain: AttributeDomain::Primitive,
            new_name: None,
            method: PromoteMethod::Average,
            delete_original: false,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(attr_err.contains("available:"), "got: {attr_err}");
    assert!(attr_err.contains("'P'"), "got: {attr_err}");
}

#[test]
fn safety_limits_reject_hostile_expressions_budgets_and_non_finite_inputs() {
    let unit_box: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "box" })).unwrap();
    let unit_geo = execute_op(&unit_box, &[]).unwrap();

    // 1. Deeply nested expression AST (parens, chained binary ops, grouped chains, and postfix chains)
    // is cleanly rejected by AST depth cap rather than overflowing stack.
    let deep_expr = format!("{}1{}", "(".repeat(100), ")".repeat(100));
    let expr_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "attrib_expr",
        "domain": "point",
        "name": "x",
        "expr": deep_expr
    }))
    .unwrap();
    assert!(execute_op(&expr_op, &[&unit_geo]).is_err());

    let chained_add = format!("1{}", " + 1".repeat(2500));
    for hostile in [
        chained_add.clone(),
        format!("1{}", " * 1 + 1".repeat(100)),
        format!("@P{}", ".x".repeat(100)),
        {
            let mut s = format!("1{}", " + 1".repeat(50));
            for _ in 0..4 {
                s = format!("({s}){}", " + 1".repeat(50));
            }
            s
        },
    ] {
        let chain_op: OperatorParams = serde_json::from_value(serde_json::json!({
            "op": "attrib_expr",
            "domain": "point",
            "name": "x",
            "expr": hostile
        }))
        .unwrap();
        let err = execute_op(&chain_op, &[&unit_geo]).unwrap_err().to_string();
        assert!(
            err.contains("maximum depth"),
            "expected depth error, got: {err}"
        );
    }

    let group_chain_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "group_by_expr",
        "domain": "point",
        "group_name": "g",
        "expr": chained_add
    }))
    .unwrap();
    let group_err = execute_op(&group_chain_op, &[&unit_geo])
        .unwrap_err()
        .to_string();
    assert!(group_err.contains("maximum depth"), "got: {group_err}");

    // Right at AST depth limit (64 = 1 leaf + 63 additions) still succeeds cleanly.
    let max_valid_chain = format!("1{}", " + 1".repeat(63));
    let ok_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "attrib_expr",
        "domain": "point",
        "name": "x",
        "expr": max_valid_chain
    }))
    .unwrap();
    let ok_geo = execute_op(&ok_op, &[&unit_geo]).unwrap();
    let x_vals = ok_geo
        .get_attrib(polyinvoker_geo::AttributeDomain::Point, "x")
        .and_then(|c| c.as_f32())
        .unwrap();
    assert_eq!(x_vals[0], 64.0);

    // 2. Duplicate array budget cap rejects huge instance counts cleanly.
    let dup_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "duplicate",
        "count": u32::MAX
    }))
    .unwrap();
    assert!(execute_op(&dup_op, &[&unit_geo]).is_err());

    // 3. Voronoi fracture rejects excessive seed point clouds cleanly.
    let dense_seeds: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "grid",
        "rows": 70,
        "cols": 71
    }))
    .unwrap();
    let dense_geo = execute_op(&dense_seeds, &[]).unwrap();
    let voronoi_op: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "voronoi_fracture" })).unwrap();
    assert!(execute_op(&voronoi_op, &[&unit_geo, &dense_geo]).is_err());

    // 4. SDF remesh rejects extreme sub-atomic voxel sizes cleanly without OOM or u64 wrap.
    let sdf_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "sdf_remesh",
        "voxel_size": 1e-12
    }))
    .unwrap();
    assert!(execute_op(&sdf_op, &[&unit_geo]).is_err());

    // 5. Box generator rejects non-finite coordinates and excessive triangle/point budgets.
    let nan_box = eval_box(&BoxParams {
        size: [f32::NAN, 1.0, 1.0],
        center: [0.0, 0.0, 0.0],
        divisions: [1, 1, 1],
    });
    assert!(nan_box.is_err());

    let huge_box = eval_box(&BoxParams {
        size: [1024.0, 1024.0, 1024.0],
        center: [0.0, 0.0, 0.0],
        divisions: [1000, 1000, 1000],
    });
    assert!(huge_box.is_err());
}

#[test]
fn bevel_and_convex_decomposition_are_deterministic_across_repeated_runs() {
    let bx: OperatorParams = serde_json::from_value(serde_json::json!({ "op": "box" })).unwrap();
    let box_geo = execute_op(&bx, &[]).unwrap();

    let bevel_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "bevel",
        "width": 0.12,
        "segments": 2
    }))
    .unwrap();
    let b0 = execute_op(&bevel_op, &[&box_geo]).unwrap();
    for _ in 0..3 {
        let bi = execute_op(&bevel_op, &[&box_geo]).unwrap();
        assert_eq!(b0, bi, "bevel output must be bit-identical across runs");
    }

    let offset_bx: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "box",
        "size": [1.0, 0.6, 0.6],
        "center": [0.7, 0.2, 0.0]
    }))
    .unwrap();
    let offset_geo = execute_op(&offset_bx, &[]).unwrap();
    let merge_op: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "merge" })).unwrap();
    let merged = execute_op(&merge_op, &[&box_geo, &offset_geo]).unwrap();

    let vhacd_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "convex_decomposition",
        "max_hulls": 6,
        "concavity_threshold": 0.05
    }))
    .unwrap();
    let h0 = execute_op(&vhacd_op, &[&merged]).unwrap();
    for _ in 0..3 {
        let hi = execute_op(&vhacd_op, &[&merged]).unwrap();
        assert_eq!(
            h0, hi,
            "convex_decomposition output must be bit-identical across runs"
        );
    }
}

#[test]
fn operator_reference_docs_match_schema_variants_and_fields() {
    fn extract_backticks(cell: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = cell;
        while let Some(start) = rest.find('`') {
            let after_start = &rest[start + 1..];
            let Some(end) = after_start.find('`') else {
                break;
            };
            out.push(after_start[..end].trim().to_string());
            rest = &after_start[end + 1..];
        }
        out
    }

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let catalog_ops: std::collections::BTreeSet<String> = catalog::operator_catalog()
        .into_iter()
        .map(|e| e.op.to_string())
        .collect();

    let doc_rel_paths = [
        "docs/operator-reference.md",
        "docs/zh-CN/operator-reference.md",
    ];

    for rel in doc_rel_paths {
        let full = workspace_root.join(rel);
        if !full.exists() {
            // Standalone crates.io `.crate` unpacks do not include workspace-level `../../docs/`.
            continue;
        }
        let text = std::fs::read_to_string(&full)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", full.display()));

        let mut doc_ops = std::collections::BTreeSet::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with("| `") {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('|').collect();
            assert!(
                cols.len() >= 6,
                "{rel}: expected 4 markdown table columns in line: {trimmed}"
            );
            let op_names = extract_backticks(cols[1]);
            assert_eq!(
                op_names.len(),
                1,
                "{rel}: expected single operator name in col 1: {trimmed}"
            );
            let op = &op_names[0];
            assert!(
                doc_ops.insert(op.clone()),
                "{rel}: duplicate documented operator '{op}'"
            );

            let schema_info = catalog::operator_schema_for(op)
                .unwrap_or_else(|e| panic!("{rel}: unknown documented operator '{op}': {e}"));
            let props = schema_info["schema"]["properties"]
                .as_object()
                .unwrap_or_else(|| panic!("{rel}: schema for '{op}' missing properties"));

            for field in extract_backticks(cols[4]) {
                assert!(
                    props.contains_key(&field),
                    "{rel}: documented field '{field}' for operator '{op}' does not exist in schema properties ({:?})",
                    props.keys().collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(
            doc_ops, catalog_ops,
            "{rel}: documented operators do not match catalog"
        );
    }
}

#[test]
fn strict_limits_reject_clamped_counts_and_heavy_generator_budgets() {
    let unit_box: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "box" })).unwrap();
    let box_geo = execute_op(&unit_box, &[]).unwrap();

    // 1. Operators must reject out-of-range counts/samples with InvalidParam instead of silently clamping.
    for bad_op in [
        serde_json::json!({ "op": "scatter", "count": 999_999 }),
        serde_json::json!({ "op": "scatter", "density": 1_000_000.0 }),
        serde_json::json!({ "op": "scatter", "relax_iterations": 100 }),
        serde_json::json!({ "op": "attrib_occlusion", "samples": 2 }),
        serde_json::json!({ "op": "attrib_occlusion", "samples": 512 }),
        serde_json::json!({ "op": "curve", "samples": 1 }),
        serde_json::json!({ "op": "curve", "samples": 20_000 }),
        serde_json::json!({ "op": "extrude", "divisions": 0 }),
        serde_json::json!({ "op": "extrude", "divisions": 300 }),
        serde_json::json!({ "op": "convex_decomposition", "max_hulls": 0 }),
        serde_json::json!({ "op": "convex_decomposition", "max_hulls": 128 }),
        serde_json::json!({ "op": "convex_decomposition", "max_vertices_per_hull": 2 }),
        serde_json::json!({ "op": "convex_decomposition", "max_vertices_per_hull": 512 }),
        serde_json::json!({ "op": "attrib_noise", "name": "n", "octaves": 0 }),
        serde_json::json!({ "op": "attrib_noise", "name": "n", "octaves": 16 }),
    ] {
        let op_name = bad_op["op"].as_str().unwrap().to_string();
        let parsed: OperatorParams = serde_json::from_value(bad_op).unwrap();
        let inputs: Vec<&polyinvoker_geo::Geometry> = if matches!(op_name.as_str(), "curve") {
            vec![]
        } else {
            vec![&box_geo]
        };
        assert!(
            execute_op(&parsed, &inputs).is_err(),
            "expected InvalidParam error for out-of-range {op_name}"
        );
    }

    // Resample segment limits (explicit segments and derived segment_length)
    let line: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "curve",
        "mode": "polyline",
        "points": [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
        "samples": 2
    }))
    .unwrap();
    let line_geo = execute_op(&line, &[]).unwrap();
    let bad_resample_segs: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "resample",
        "segments": 20_000
    }))
    .unwrap();
    assert!(execute_op(&bad_resample_segs, &[&line_geo]).is_err());

    let bad_resample_len: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "resample",
        "segment_length": 0.001
    }))
    .unwrap();
    assert!(execute_op(&bad_resample_len, &[&line_geo]).is_err());

    // 2. Shared EvalLimits output budget guards subdivide, extrude, sweep, and bevel before huge allocation.
    let grid_100: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "grid",
        "rows": 100,
        "cols": 100
    }))
    .unwrap();
    let grid_100_geo = execute_op(&grid_100, &[]).unwrap();
    let heavy_subdiv: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "subdivide",
        "iterations": 4
    }))
    .unwrap();
    assert!(execute_op(&heavy_subdiv, &[&grid_100_geo]).is_err());

    let grid_120: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "grid",
        "rows": 120,
        "cols": 120
    }))
    .unwrap();
    let grid_120_geo = execute_op(&grid_120, &[]).unwrap();
    let heavy_extrude: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "extrude",
        "divisions": 40,
        "individual_faces": true
    }))
    .unwrap();
    assert!(execute_op(&heavy_extrude, &[&grid_120_geo]).is_err());

    let dense_backbone: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "curve",
        "mode": "catmull_rom",
        "points": [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        "samples": 5_000
    }))
    .unwrap();
    let backbone_geo = execute_op(&dense_backbone, &[]).unwrap();
    let heavy_sweep: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "sweep",
        "sides": 512
    }))
    .unwrap();
    assert!(execute_op(&heavy_sweep, &[&backbone_geo]).is_err());

    let custom_heavy_cs = eval_grid(&GridParams {
        rows: 50,
        cols: 50,
        ..Default::default()
    })
    .unwrap();
    let sweep_ok_backbone: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "curve",
        "mode": "polyline",
        "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "samples": 4
    }))
    .unwrap();
    let ok_bb_geo = execute_op(&sweep_ok_backbone, &[]).unwrap();
    let default_sweep: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "sweep" })).unwrap();
    assert!(execute_op(&default_sweep, &[&ok_bb_geo, &custom_heavy_cs]).is_err());

    // Dense beveled grid: 480 * 480 = 230,400 quads -> >460k interior edges * (8+2) > 4.6M > 2M prims
    let grid_480: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "grid",
        "rows": 480,
        "cols": 480
    }))
    .unwrap();
    let grid_480_geo = execute_op(&grid_480, &[]).unwrap();
    let heavy_bevel: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "bevel",
        "width": 0.01,
        "segments": 8,
        "angle_threshold_deg": 0.0
    }))
    .unwrap();
    assert!(execute_op(&heavy_bevel, &[&grid_480_geo]).is_err());
}

#[test]
fn nested_packed_flattening_orient_quat_and_operator_hardening_guards() {
    let unit_box: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "box" })).unwrap();
    let box_geo = execute_op(&unit_box, &[]).unwrap();

    // 1. Nested `copy_to_points(pack_instances = true)` flattens cleanly into 1-level prototypes (Option B)
    let pts_a: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "curve",
        "mode": "polyline",
        "points": [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "samples": 2
    }))
    .unwrap();
    let pts_a_geo = execute_op(&pts_a, &[]).unwrap();
    let pack_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "copy_to_points",
        "pack_instances": true
    }))
    .unwrap();
    let level1 = execute_op(&pack_op, &[&box_geo, &pts_a_geo]).unwrap();
    assert_eq!(level1.prim_count(), 2);
    assert_eq!(level1.prototypes.len(), 1);

    let pts_b: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "curve",
        "mode": "polyline",
        "points": [[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 6.0, 0.0]],
        "samples": 3
    }))
    .unwrap();
    let pts_b_geo = execute_op(&pts_b, &[]).unwrap();
    let level2 = execute_op(&pack_op, &[&level1, &pts_b_geo]).unwrap();
    // 3 outer points * 2 inner instances = 6 flat instances sharing 1 leaf prototype (depth == 1!)
    assert_eq!(level2.prim_count(), 6);
    assert_eq!(level2.prototypes.len(), 1);
    assert!(level2.prototypes[0].prototypes.is_empty());

    // Transform on packed instances scales `@scale` as well as `@P`
    let xform_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "transform",
        "uniform_scale": 2.0
    }))
    .unwrap();
    let scaled_packed = execute_op(&xform_op, &[&level2]).unwrap();
    let (_, _, _, s0) = scaled_packed.instance_trs(0).unwrap();
    assert!((s0.x - 2.0).abs() < 1e-4);

    // 2. `attrib_expr` writing `@orient` preserves `AttributeColumn::Quat` and unselected group elements
    let grp_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "group_by_bounds",
        "group_name": "half",
        "min": [0.0, -10.0, -10.0],
        "max": [10.0, 10.0, 10.0]
    }))
    .unwrap();
    let grouped_pts = execute_op(&grp_op, &[&pts_a_geo]).unwrap();
    let orient_expr: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "attrib_expr",
        "group": "half",
        "expr": "@orient = vec4(0.0, 0.7071068, 0.0, 0.7071068);"
    }))
    .unwrap();
    let oriented_pts = execute_op(&orient_expr, &[&grouped_pts]).unwrap();
    let quats = oriented_pts
        .get_attrib(polyinvoker_geo::AttributeDomain::Point, "orient")
        .and_then(|c| c.as_quat())
        .expect("@orient must stay Quat");
    assert_eq!(quats.len(), 2);
    assert!((quats[0] - glam::Quat::IDENTITY).length() < 1e-4);

    // Missing ';' between statements and non-finite `@P` are rejected
    let bad_semi: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "group_by_expr",
        "group_name": "g",
        "expr": "@P.y == 1.0 0.0"
    }))
    .unwrap();
    assert!(execute_op(&bad_semi, &[&box_geo]).is_err());

    let bad_nan_p: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "attrib_expr",
        "expr": "@P = vec3(1e30 / 1e-19, 0.0, 0.0);"
    }))
    .unwrap();
    assert!(execute_op(&bad_nan_p, &[&box_geo]).is_err());

    // 3. `resample` with a Point-domain group mask converts cleanly instead of panicking on `m[prim_idx]`
    let tri_op: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "triangulate" })).unwrap();
    let tri_box = execute_op(&tri_op, &[&box_geo]).unwrap(); // 8 pts, 12 prims
    let tri_grouped = execute_op(&grp_op, &[&tri_box]).unwrap();
    let res_op: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "resample",
        "group": "half",
        "segments": 4
    }))
    .unwrap();
    assert!(execute_op(&res_op, &[&tri_grouped]).is_ok());

    // 4. `sweep` rejects 1-point `Instance` cross-section without `0usize - 1` underflow
    let sweep_op: OperatorParams =
        serde_json::from_value(serde_json::json!({ "op": "sweep" })).unwrap();
    assert!(execute_op(&sweep_op, &[&pts_b_geo, &level1]).is_err());

    // 5. `shortest_path` rejects negative `cost_weight`
    let sp_bad: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "shortest_path",
        "start_pos": [-0.5, -0.5, -0.5],
        "end_pos": [0.5, 0.5, 0.5],
        "cost_weight": -2.0
    }))
    .unwrap();
    assert!(execute_op(&sp_bad, &[&box_geo]).is_err());

    // 6. `sdf_remesh` with `ground_clip_y > b_max.y` returns empty geometry cleanly instead of flipping bounds
    let huge_xform: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "transform",
        "scale": [10000.0, 1.0, 10000.0]
    }))
    .unwrap();
    let huge_slab = execute_op(&huge_xform, &[&box_geo]).unwrap();
    let sdf_above: OperatorParams = serde_json::from_value(serde_json::json!({
        "op": "sdf_remesh",
        "voxel_size": 0.05,
        "ground_clip_y": 50.0
    }))
    .unwrap();
    let clipped_empty = execute_op(&sdf_above, &[&huge_slab]).unwrap();
    assert_eq!(clipped_empty.point_count(), 0);
}
