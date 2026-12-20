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
