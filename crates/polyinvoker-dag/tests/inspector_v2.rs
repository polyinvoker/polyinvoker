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
