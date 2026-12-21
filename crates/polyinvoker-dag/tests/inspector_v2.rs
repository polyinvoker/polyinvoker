use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_inspect::InspectionOptions;

#[test]
fn semantic_waivers_allow_float_and_allow_intersect() {
    let toml_waived = r#"
[nodes.base]
op = "box"
size = [1.0, 0.2, 1.0]
center = [0.0, 0.1, 0.0]

[nodes.drone]
op = "box"
size = [0.3, 0.3, 0.3]
center = [0.0, 1.5, 0.0]

[nodes.drone_tagged]
op = "attrib_create"
inputs = ["drone"]
domain = "primitive"
name = "allow_float"
value = true

[nodes.pin]
op = "box"
size = [0.2, 0.5, 0.2]
center = [0.0, 0.2, 0.0]

[nodes.pin_tagged]
op = "attrib_create"
inputs = ["pin"]
domain = "primitive"
name = "allow_intersect"
value = true

[nodes.asm]
op = "merge"
inputs = ["base", "drone_tagged", "pin_tagged"]

[output]
target = "asm"
assertions = [
    "floating_components == 0",
    "waived_floating_components == 1",
    "intersecting_pairs == 0",
    "waived_intersecting_pairs == 1",
]
"#;

    let ir = GraphIr::parse_auto(toml_waived).unwrap();
    let engine = DagEngine::new();
    let opts = InspectionOptions {
        detect_intersections: true,
        ..Default::default()
    };
    let out = engine.eval_graph_with_inspection(&ir, &opts).unwrap();
    assert!(
        out.report.assertions_passed,
        "waiver assertions failed: {:?}",
        out.report.assertion_results
    );
    assert_eq!(out.report.topology_health.floating_components, 0);
    assert_eq!(out.report.topology_health.waived_floating_components, 1);
    assert_eq!(out.report.topology_health.intersecting_pairs, 0);
    assert_eq!(out.report.topology_health.waived_intersecting_pairs, 1);
}

#[test]
fn group_distance_and_group_contacts_assertions() {
    let toml_src = r#"
[nodes.a]
op = "box"
size = [1.0, 1.0, 1.0]
center = [0.0, 0.5, 0.0]

[nodes.a_g]
op = "group_by_expr"
inputs = ["a"]
domain = "primitive"
group_name = "part_a"
expr = "true"

[nodes.b]
op = "box"
size = [1.0, 1.0, 1.0]
center = [1.0, 0.5, 0.0]

[nodes.b_g]
op = "group_by_expr"
inputs = ["b"]
domain = "primitive"
group_name = "part_b"
expr = "true"

[nodes.c]
op = "box"
size = [1.0, 1.0, 1.0]
center = [2.2, 0.5, 0.0]

[nodes.c_g]
op = "group_by_expr"
inputs = ["c"]
domain = "primitive"
group_name = "part_c"
expr = "true"

[nodes.all]
op = "merge"
inputs = ["a_g", "b_g", "c_g"]

[output]
target = "all"
assertions = [
    "group_contacts(\"part_a\", \"part_b\") == true",
    "group_distance(\"part_a\", \"part_b\") <= 0.0005",
    "group_contacts(\"part_b\", \"part_c\") == false",
    "abs(group_distance(\"part_b\", \"part_c\") - 0.2) < 0.002",
]
"#;

    let ir = GraphIr::parse_auto(toml_src).unwrap();
    let engine = DagEngine::new();
    let out = engine.eval_graph(&ir).unwrap();
    assert!(
        out.report.assertions_passed,
        "group_distance assertions failed: {:?}",
        out.report.assertion_results
    );
    // Re-evaluate on warm report cache hit to confirm geo-backed assertions still pass!
    let out2 = engine.eval_graph(&ir).unwrap();
    assert!(out2.report.report_cache_hit);
    assert!(out2.report.assertions_passed);
}

#[test]
fn compare_nodes_and_find_first_regression_pinpoint_exact_node() {
    let toml_src = r#"
[nodes.n1_base]
op = "box"
size = [2.0, 0.4, 2.0]
center = [0.0, 0.2, 0.0]

[nodes.n2_tag]
op = "group_by_expr"
inputs = ["n1_base"]
domain = "primitive"
group_name = "mount_zone"
expr = "@N.y > 0.9"

[nodes.n3_bevel]
op = "bevel"
inputs = ["n2_tag"]
width = 0.04
segments = 1

[nodes.n4_floater_part]
op = "box"
size = [0.3, 0.3, 0.3]
center = [0.0, 1.8, 0.0]

[nodes.n5_bad_merge]
op = "merge"
inputs = ["n3_bevel", "n4_floater_part"]

[nodes.n6_final_shift]
op = "transform"
inputs = ["n5_bad_merge"]
translate = [0.1, 0.0, 0.0]

[output]
target = "n6_final_shift"
"#;

    let ir = GraphIr::parse_auto(toml_src).unwrap();
    let engine = DagEngine::new();
    let opts = InspectionOptions::default();

    // 1. compare_nodes between clean bevel and floating merge
    let (diff, _geo) = engine
        .compare_nodes(&ir, "n3_bevel", "n5_bad_merge", &opts)
        .unwrap();
    assert!(diff.regressed);
    assert_eq!(diff.new_floating_components, 1);
    assert!(
        diff.lost_groups.is_empty(),
        "mount_zone survived bevel and merge"
    );
    let region = diff
        .affected_region
        .expect("affected_region should localize the new floater");
    assert!(
        region.centroid[1] > 1.5,
        "affected region centers on floater"
    );
    assert!(diff.suggested_focus_bounds.is_some());

    // 2. find_first_regression under strict mode must pinpoint n5_bad_merge (NOT n6_final_shift!)
    let (reg, reg_geo) = engine
        .find_first_regression(
            &ir,
            "n6_final_shift",
            &opts,
            &["mount_zone".to_string()],
            true,
        )
        .unwrap();
    assert!(reg.regressed);
    assert_eq!(reg.first_regression_node.as_deref(), Some("n5_bad_merge"));
    assert_eq!(reg.op.as_deref(), Some("merge"));
    assert!(reg.diff.is_some());
    assert!(reg_geo.is_some());

    // 3. Test watched-group loss detection via sdf_remesh (which voxelizes and drops groups)
    let toml_group_loss = r#"
[nodes.a]
op = "box"
size = [1.0, 1.0, 1.0]
center = [0.0, 0.5, 0.0]

[nodes.b_tag]
op = "group_by_expr"
inputs = ["a"]
domain = "primitive"
group_name = "important_face"
expr = "@N.y > 0.9"

[nodes.c_remesh]
op = "sdf_remesh"
inputs = ["b_tag"]
voxel_size = 0.15

[nodes.d_shift]
op = "transform"
inputs = ["c_remesh"]
translate = [0.0, 0.0, 0.0]

[output]
target = "d_shift"
"#;
    let ir2 = GraphIr::parse_auto(toml_group_loss).unwrap();
    let (reg2, _) = engine
        .find_first_regression(
            &ir2,
            "d_shift",
            &opts,
            &["important_face".to_string()],
            false,
        )
        .unwrap();
    assert!(reg2.regressed);
    assert_eq!(reg2.first_regression_node.as_deref(), Some("c_remesh"));
    assert!(
        reg2.reasons
            .iter()
            .any(|r| r.contains("lost watched group 'important_face'"))
    );
}

#[test]
fn find_first_regression_ignores_transient_scatter_and_clean_kits() {
    let engine = DagEngine::new();
    let opts = InspectionOptions::default();

    // 1. P1-C1: Real production kits with upstream scatter / array must NOT false-positive under strict mode.
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    for rel in [
        "examples/kits/stylized_tree.toml",
        "examples/kits/staircase.toml",
    ] {
        let path = repo_root.join(rel);
        let src = std::fs::read_to_string(&path).unwrap();
        let mut ir = GraphIr::parse_auto(&src).unwrap();
        ir.base_dir = path.parent().map(std::path::Path::to_path_buf);
        let target = ir.output.as_ref().unwrap().target.clone();
        let (reg, _geo) = engine
            .find_first_regression(&ir, &target, &opts, &[], true)
            .unwrap();
        assert!(
            !reg.regressed,
            "clean kit {rel} must not report strict regression, got node={:?} reasons={:?}",
            reg.first_regression_node, reg.reasons
        );
    }

    // 2. P1-C1 + P2-8: DAG with upstream scatter (transient floating points) + real downstream floater
    //    must pinpoint the real downstream merge, NOT the upstream scatter, and emit suggested_focus_bounds.
    let toml_scatter_then_defect = r#"
[nodes.pad]
op = "box"
size = [2.0, 0.2, 2.0]
center = [0.0, 0.1, 0.0]

[nodes.seeds]
op = "scatter"
inputs = ["pad"]
count = 16
seed = 7

[nodes.stud]
op = "box"
size = [0.1, 0.2, 0.1]
center = [0.0, 0.1, 0.0]

[nodes.studs_on_pad]
op = "copy_to_points"
inputs = ["stud", "seeds"]

[nodes.base_ok]
op = "merge"
inputs = ["pad", "studs_on_pad"]

[nodes.airborne]
op = "box"
size = [0.3, 0.3, 0.3]
center = [0.0, 2.0, 0.0]

[nodes.bad_merge]
op = "merge"
inputs = ["base_ok", "airborne"]

[output]
target = "bad_merge"
"#;
    let ir_sc = GraphIr::parse_auto(toml_scatter_then_defect).unwrap();
    let (reg_sc, _) = engine
        .find_first_regression(&ir_sc, "bad_merge", &opts, &[], true)
        .unwrap();
    assert!(reg_sc.regressed);
    assert_eq!(
        reg_sc.first_regression_node.as_deref(),
        Some("bad_merge"),
        "must blame bad_merge, not upstream scatter seeds; got {:?}",
        reg_sc
    );
    assert!(
        reg_sc.suggested_focus_bounds.is_some(),
        "RegressionReport should populate suggested_focus_bounds"
    );
}

#[test]
fn group_distance_handles_skew_bars_instances_and_empty_group_diff() {
    // 1. P1-C3: Two skew 2m bars 5mm apart in Y (vertices > 1m apart, segment-segment dist = 0.005)
    //    plus a packed Instance group touching bar_a.
    let toml_src = r#"
[nodes.bar_a]
op = "box"
size = [2.0, 0.02, 0.02]
center = [0.0, 0.01, 0.0]

[nodes.bar_a_g]
op = "group_by_expr"
inputs = ["bar_a"]
domain = "primitive"
group_name = "bar_a"
expr = "true"

[nodes.bar_b]
op = "box"
size = [0.02, 0.02, 2.0]
center = [0.0, 0.035, 0.0]

[nodes.bar_b_g]
op = "group_by_expr"
inputs = ["bar_b"]
domain = "primitive"
group_name = "bar_b"
expr = "true"

[nodes.cap_proto]
op = "box"
size = [0.1, 0.1, 0.1]
center = [0.0, 0.05, 0.0]

[nodes.cap_pt]
op = "grid"
size = [0.001, 0.001]
rows = 2
cols = 2

[nodes.cap_pt_one]
op = "transform"
inputs = ["cap_pt"]
translate = [0.95, 0.02, 0.0]

[nodes.cap_inst]
op = "copy_to_points"
inputs = ["cap_proto", "cap_pt_one"]
pack_instances = true

[nodes.cap_g]
op = "group_by_expr"
inputs = ["cap_inst"]
domain = "primitive"
group_name = "packed_cap"
expr = "true"

[nodes.empty_g]
op = "group_by_expr"
inputs = ["bar_a_g"]
domain = "primitive"
group_name = "never_matched"
expr = "@P.y > 999.0"

[nodes.asm]
op = "merge"
inputs = ["empty_g", "bar_b_g", "cap_g"]

[output]
target = "asm"
assertions = [
    "abs(group_distance(\"bar_a\", \"bar_b\") - 0.005) < 0.001",
    "group_contacts(\"bar_a\", \"bar_b\") == true",
    "group_distance(\"bar_a\", \"packed_cap\") < 0.005",
    "group_contacts(\"bar_a\", \"packed_cap\") == true",
    "group_contacts(\"never_matched\", \"bar_a\") == false",
]
"#;
    let ir = GraphIr::parse_auto(toml_src).unwrap();
    let engine = DagEngine::new();
    let out = engine.eval_graph(&ir).unwrap();
    assert!(
        out.report.assertions_passed,
        "skew/instance group_distance failed: {:?}",
        out.report.assertion_results
    );

    // 2. P2-9: compare_nodes with an empty group present in before & absent/empty in after
    //    must NOT falsely report that empty group in lost_groups.
    let (diff, _) = engine
        .compare_nodes(&ir, "empty_g", "bar_b_g", &InspectionOptions::default())
        .unwrap();
    assert!(
        !diff.lost_groups.contains(&"never_matched".to_string()),
        "empty 0-selected group should not be reported as lost: {:?}",
        diff.lost_groups
    );
}

#[test]
fn compare_nodes_freezes_auto_profile_tolerance_across_scale_change() {
    // P2-10: Two tiny blocks 0.8mm apart: standalone diag ~0.04m -> Auto contact_tol ~0.00008m (floating);
    // after merging a 2m frame, target diag ~3.5m -> Auto contact_tol ~0.007m (connected).
    // Freezing Auto tolerances from `after` prevents false scale-drift regressions or mismatches.
    let toml_src = r#"
[nodes.a]
op = "box"
size = [0.02, 0.02, 0.02]
center = [0.0, 0.01, 0.0]

[nodes.b]
op = "box"
size = [0.02, 0.02, 0.02]
center = [0.0, 0.0308, 0.0]

[nodes.pair]
op = "merge"
inputs = ["a", "b"]

[nodes.big]
op = "box"
size = [2.0, 0.02, 2.0]
center = [0.0, 0.01, 0.0]

[nodes.scene]
op = "merge"
inputs = ["pair", "big"]

[output]
target = "scene"
"#;
    let ir = GraphIr::parse_auto(toml_src).unwrap();
    let engine = DagEngine::new();
    let opts = InspectionOptions {
        profile: polyinvoker_inspect::InspectionProfile::Auto,
        ..Default::default()
    };
    let (diff, _) = engine.compare_nodes(&ir, "pair", "scene", &opts).unwrap();
    // Both before & after are inspected with scene's frozen tolerance (~0.006m > 0.0008m gap),
    // so neither side sees floating components.
    assert_eq!(diff.new_floating_components, 0);
    assert!(!diff.regressed);

    // Reverse direction (scene -> pair): both inspected with pair's frozen tight tolerance (~0.00008m),
    // so the 0.8mm gap is already present on both sides and produces zero spurious delta.
    let (diff_rev, _) = engine.compare_nodes(&ir, "scene", "pair", &opts).unwrap();
    assert_eq!(diff_rev.new_floating_components, 0);
    assert!(!diff_rev.regressed);
}
