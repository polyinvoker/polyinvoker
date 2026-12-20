use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_inspect::InspectionOptions;

#[test]
fn for_each_align_to_local_frame_outfits_tilted_hexagonal_frustum_hull() {
    let toml_src = r#"
[subgraphs.bezel_frame]
input_ports = ["region"]
[subgraphs.bezel_frame.params]
margin = 0.04
depth = 0.025
piece_u_len = 0.5
piece_v_len = 0.5

[subgraphs.bezel_frame.nodes.outer]
op = "extract_curves"
inputs = ["$region"]
mode = "boundary"
simplify_collinear_deg = 0.5

[subgraphs.bezel_frame.nodes.inner]
op = "offset_curve"
inputs = ["outer"]
distance = "$eval(-margin)"
join_type = "miter"

[subgraphs.bezel_frame.nodes.frame]
op = "extrude"
inputs = ["outer", "inner"]
distance = "$depth"

[subgraphs.bezel_frame.nodes.tagged]
op = "attrib_expr"
inputs = ["frame"]
domain = "primitive"
name = "panel_span"
expr = "detail(\"piece_u_len\")"

[subgraphs.bezel_frame.output]
target = "tagged"

[nodes.hull_raw]
op = "cylinder"
radius = 0.65
radius_top = 0.45
height = 0.90
segments = 6
center = [0.0, 0.45, 0.0]

[nodes.hull_tri]
op = "triangulate"
inputs = ["hull_raw"]

[nodes.regions]
op = "segment_regions"
inputs = ["hull_tri"]
mode = "planar"
angle_threshold_deg = 5.0
min_area = 0.1

[nodes.usable]
op = "group_by_expr"
inputs = ["regions"]
domain = "primitive"
group_name = "armor_faces"
expr = "@region_normal.y > -0.5 && @region_area > 0.25"

[nodes.bezels]
op = "for_each"
inputs = ["usable"]
piece_attrib = "region_id"
group = "armor_faces"
subgraph = "bezel_frame"
align_to_local_frame = true
args = { margin = 0.045, depth = 0.024 }

[nodes.combined]
op = "merge"
inputs = ["hull_tri", "bezels"]

[output]
target = "combined"
assertions = [
    "is_manifold == true",
    "is_watertight == true",
    "degenerate_faces == 0",
    "floating_components == 0",
    "intersecting_pairs == 0",
]
"#;

    let ir = GraphIr::parse_auto(toml_src).unwrap();
    let engine = DagEngine::new();
    let opts = InspectionOptions {
        detect_intersections: true,
        ..Default::default()
    };

    let out1 = engine.eval_graph_with_inspection(&ir, &opts).unwrap();
    assert!(
        out1.report.assertions_passed,
        "for_each hull outfitting failed assertions: {:?}",
        out1.report.assertion_results
    );
    // 6 trapezoidal side walls + 1 hexagonal top cap = 7 fitted bezels + 1 hull = 8 connected components
    assert_eq!(out1.report.topology_health.connected_components, 8);
    assert_eq!(out1.report.topology_health.floating_components, 0);
    assert_eq!(out1.report.topology_health.intersecting_pairs, 0);

    // Determinism check: a fresh engine produces the exact same SHA-256 content hash!
    let engine2 = DagEngine::new();
    let out2 = engine2.eval_graph_with_inspection(&ir, &opts).unwrap();
    assert_eq!(out1.report.content_hash, out2.report.content_hash);
}

#[test]
fn for_each_auto_injects_piece_params_and_enforces_max_pieces() {
    let toml_src = r#"
[subgraphs.adaptive_bar]
input_ports = ["piece"]
[subgraphs.adaptive_bar.params]
piece_u_len = 1.0
piece_v_len = 1.0

[subgraphs.adaptive_bar.nodes.bar]
op = "box"
size = ["$eval(piece_u_len * 0.5)", 0.05, "$eval(piece_v_len * 0.5)"]
center = [0.0, 0.025, 0.0]

[subgraphs.adaptive_bar.output]
target = "bar"

[nodes.box_a]
op = "box"
size = [2.0, 0.2, 1.0]
center = [0.0, 0.1, 0.0]

[nodes.seg]
op = "segment_regions"
inputs = ["box_a"]
mode = "planar"

[nodes.top_only]
op = "group_by_expr"
inputs = ["seg"]
domain = "primitive"
group_name = "top_face"
expr = "@region_normal.y > 0.9"

[nodes.placed]
op = "for_each"
inputs = ["top_only"]
piece_attrib = "region_id"
group = "top_face"
subgraph = "adaptive_bar"
align_to_local_frame = true
keep_unselected = false

[output]
target = "placed"
"#;

    let ir = GraphIr::parse_auto(toml_src).unwrap();
    let engine = DagEngine::new();
    let out = engine.eval_graph(&ir).unwrap();
    let b = out.report.bounds.unwrap();
    // Top face is 2.0 x 1.0 at Y = 0.2 -> bar should be 1.0 x 0.05 x 0.5 sitting flush at Y in [0.20, 0.25]!
    assert!((b.size[0] - 1.0).abs() < 1e-3, "got size={:?}", b.size);
    assert!((b.size[1] - 0.05).abs() < 1e-3, "got size={:?}", b.size);
    assert!((b.size[2] - 0.5).abs() < 1e-3, "got size={:?}", b.size);
    assert!((b.min[1] - 0.2).abs() < 1e-3, "got min={:?}", b.min);

    // Budget guard: 6 faces with max_pieces = 2 must fail cleanly
    let toml_over = toml_src.replace("group = \"top_face\"", "max_pieces = 2");
    let ir_over = GraphIr::parse_auto(&toml_over).unwrap();
    assert!(engine.eval_graph(&ir_over).is_err());
}

#[test]
fn for_each_handles_deep_chain_without_stack_overflow_and_caps_nested_iterations() {
    // P0-1: Deep linear node chain inside a parallel (>=2 pieces) for_each subgraph must not stack-overflow
    let mut nodes_toml = String::new();
    nodes_toml.push_str("[subgraphs.deep_chain]\ninput_ports = [\"p\"]\n");
    nodes_toml.push_str("[subgraphs.deep_chain.nodes.n0]\nop = \"transform\"\ninputs = [\"$p\"]\ntranslate = [0.0, 0.0, 0.0]\n");
    let chain_len = 600usize;
    for i in 1..chain_len {
        nodes_toml.push_str(&format!(
            "[subgraphs.deep_chain.nodes.n{i}]\nop = \"transform\"\ninputs = [\"n{}\"]\ntranslate = [0.0, 0.0, 0.0]\n",
            i - 1
        ));
    }
    nodes_toml.push_str(&format!(
        "[subgraphs.deep_chain.output]\ntarget = \"n{}\"\n",
        chain_len - 1
    ));
    nodes_toml.push_str(
        r#"
[nodes.b]
op = "box"
size = [1.0, 1.0, 1.0]

[nodes.fe]
op = "for_each"
inputs = ["b"]
piece_attrib = "__prim"
subgraph = "deep_chain"

[output]
target = "fe"
"#,
    );
    let ir = GraphIr::from_toml_str(&nodes_toml).unwrap();
    let engine = DagEngine::new();
    let out = engine
        .eval_graph(&ir)
        .expect("deep chain inside for_each must succeed iteratively");
    assert_eq!(out.geometry.prim_count(), 6);

    // P0-2: Nested 2-level for_each exceeding total iteration budget (4096) must fail cleanly
    // Grid 12x12 = 121 prims outer * 49 prims inner = 5,929 > 4,096 (varying per piece to bypass Tier-2 cache)
    let nested_dos = r#"
[subgraphs.inner]
input_ports = ["p"]
[subgraphs.inner.params]
offset = 0.0
[subgraphs.inner.nodes.k]
op = "transform"
inputs = ["$p"]
translate = [0.0, "$offset", 0.0]
[subgraphs.inner.output]
target = "k"

[subgraphs.outer]
input_ports = ["p"]
[subgraphs.outer.params]
piece_index = 0
[subgraphs.outer.nodes.g]
op = "grid"
size = [1.0, 1.0]
rows = 8
cols = 8
[subgraphs.outer.nodes.fe2]
op = "for_each"
inputs = ["g"]
piece_attrib = "__prim"
subgraph = "inner"
args = { offset = "$eval(piece_index * 0.001)" }
[subgraphs.outer.output]
target = "fe2"

[nodes.g1]
op = "grid"
size = [1.0, 1.0]
rows = 12
cols = 12

[nodes.fe1]
op = "for_each"
inputs = ["g1"]
piece_attrib = "__prim"
subgraph = "outer"

[output]
target = "fe1"
"#;
    let ir_dos = GraphIr::from_toml_str(nested_dos).unwrap();
    let err = engine
        .eval_graph(&ir_dos)
        .expect_err("nested for_each exceeding 4096 total iterations must fail");
    assert!(
        err.to_string().contains("budget"),
        "unexpected error: {err}"
    );
}

#[test]
fn for_each_relative_path_module_local_subgraphs_and_cache_isolation() {
    use std::fs;
    let base = std::env::temp_dir().join(format!("polyi_fe_batch1_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let sub_a = base.join("dir_a");
    let sub_b = base.join("dir_b");
    fs::create_dir_all(&sub_a).unwrap();
    fs::create_dir_all(&sub_b).unwrap();

    // P1-B2 + P1-B3: relative for_each.path with nested module-local [subgraphs.*]
    let child_toml = r#"
input_ports = ["p"]

[subgraphs.local_bump]
input_ports = ["x"]
[subgraphs.local_bump.nodes.t]
op = "transform"
inputs = ["$x"]
translate = [0.0, 0.5, 0.0]
[subgraphs.local_bump.output]
target = "t"

[nodes.fe_inner]
op = "for_each"
inputs = ["$p"]
piece_attrib = "__prim"
subgraph = "local_bump"

[output]
target = "fe_inner"
"#;
    fs::write(sub_a.join("child.toml"), child_toml).unwrap();

    let parent_toml = r#"
[nodes.b]
op = "box"
size = [1.0, 1.0, 1.0]
center = [0.0, 0.5, 0.0]

[nodes.fe]
op = "for_each"
inputs = ["b"]
piece_attrib = "__prim"
path = "child.toml"

[output]
target = "fe"
"#;
    let parent_file = sub_a.join("parent.toml");
    fs::write(&parent_file, parent_toml).unwrap();

    // Load using a relative path from `base` so `base_dir` is relative (`dir_a`)
    let rel_ir = GraphIr::from_toml_str(parent_toml)
        .unwrap()
        .with_base_dir(&sub_a);
    let engine = DagEngine::new();
    let out = engine
        .eval_graph(&rel_ir)
        .expect("relative for_each.path + module-local subgraph must succeed without double-join");
    assert!((out.report.bounds.unwrap().min[1] - 0.5).abs() < 1e-4);

    // P1-B3: invoking a module with inline for_each via `op = "subgraph"` must NOT be shadowed by caller!
    let kit_mod = r#"
[subgraphs.shared_name]
input_ports = ["x"]
[subgraphs.shared_name.nodes.t]
op = "transform"
inputs = ["$x"]
translate = [0.0, 2.0, 0.0]
[subgraphs.shared_name.output]
target = "t"

[nodes.b]
op = "box"
size = [1.0, 1.0, 1.0]
center = [0.0, 0.5, 0.0]

[nodes.fe]
op = "for_each"
inputs = ["b"]
piece_attrib = "__prim"
subgraph = "shared_name"

[output]
target = "fe"
"#;
    fs::write(sub_a.join("kit_mod.toml"), kit_mod).unwrap();
    let caller_toml = r#"
[subgraphs.shared_name]
input_ports = ["x"]
[subgraphs.shared_name.nodes.t]
op = "transform"
inputs = ["$x"]
translate = [0.0, 99.0, 0.0]
[subgraphs.shared_name.output]
target = "t"

[nodes.call]
op = "subgraph"
path = "kit_mod.toml"

[output]
target = "call"
"#;
    let caller_ir = GraphIr::from_toml_str(caller_toml)
        .unwrap()
        .with_base_dir(&sub_a);
    let out_mod = engine
        .eval_graph(&caller_ir)
        .expect("subgraph containing for_each(inline) must preserve lexical scope");
    assert!(
        (out_mod.report.bounds.unwrap().min[1] - 2.0).abs() < 1e-4,
        "must execute module's own shared_name (+2.0), not caller's (+99.0)"
    );

    // P1-B4: cross-directory cache isolation on shared DagEngine
    let obj_a = "v 0 0 0\nv 1 0 0\nv 0 0 1\nf 1 2 3\n";
    let obj_b = "v 0 0 0\nv 5 0 0\nv 0 0 5\nf 1 2 3\n";
    fs::write(sub_a.join("part.obj"), obj_a).unwrap();
    fs::write(sub_b.join("part.obj"), obj_b).unwrap();
    let imp_fe = r#"
[subgraphs.load_part]
input_ports = ["p"]
[subgraphs.load_part.nodes.m]
op = "import_obj"
path = "part.obj"
[subgraphs.load_part.output]
target = "m"

[nodes.g]
op = "grid"
size = [1.0, 1.0]
rows = 2
cols = 2

[nodes.fe]
op = "for_each"
inputs = ["g"]
piece_attrib = "__prim"
subgraph = "load_part"

[output]
target = "fe"
"#;
    let ir_a = GraphIr::from_toml_str(imp_fe)
        .unwrap()
        .with_base_dir(&sub_a);
    let ir_b = GraphIr::from_toml_str(imp_fe)
        .unwrap()
        .with_base_dir(&sub_b);
    let out_a = engine.eval_graph(&ir_a).unwrap();
    let out_b = engine.eval_graph(&ir_b).unwrap();
    assert!((out_a.report.bounds.unwrap().size[0] - 1.0).abs() < 1e-4);
    assert!(
        (out_b.report.bounds.unwrap().size[0] - 5.0).abs() < 1e-4,
        "dir_b must not be poisoned by dir_a cache entry"
    );

    // P1-B4: editing a transitive inline subgraph invalidates for_each cache
    let trans_v1 = r#"
[subgraphs.leaf]
input_ports = ["x"]
[subgraphs.leaf.nodes.t]
op = "transform"
inputs = ["$x"]
translate = [0.0, 1.0, 0.0]
[subgraphs.leaf.output]
target = "t"

[subgraphs.mid]
input_ports = ["x"]
[subgraphs.mid.nodes.c]
op = "subgraph"
inputs = ["$x"]
subgraph = "leaf"
[subgraphs.mid.output]
target = "c"

[nodes.g]
op = "grid"
size = [1.0, 1.0]
rows = 2
cols = 2

[nodes.fe]
op = "for_each"
inputs = ["g"]
piece_attrib = "__prim"
subgraph = "mid"

[output]
target = "fe"
"#;
    let trans_v2 = trans_v1.replace("translate = [0.0, 1.0, 0.0]", "translate = [0.0, 7.0, 0.0]");
    let out_v1 = engine
        .eval_graph(&GraphIr::from_toml_str(trans_v1).unwrap())
        .unwrap();
    let out_v2 = engine
        .eval_graph(&GraphIr::from_toml_str(&trans_v2).unwrap())
        .unwrap();
    assert!((out_v1.report.bounds.unwrap().min[1] - 1.0).abs() < 1e-4);
    assert!((out_v2.report.bounds.unwrap().min[1] - 7.0).abs() < 1e-4);

    let _ = fs::remove_dir_all(&base);
}
