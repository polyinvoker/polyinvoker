use std::collections::BTreeMap;
use std::sync::Arc;

use polyinvoker_dag::{DagEngine, DagError, GraphIr};

const SAMPLE_TOML: &str = r#"
[nodes.base_box]
op = "box"
size = [2.0, 0.4, 2.0]
center = [0.0, 0.2, 0.0]

[nodes.pillar]
op = "cylinder"
radius = 0.25
height = 1.0
center = [0.0, 0.9, 0.0]
segments = 16

[nodes.top_group]
op = "group_by_bounds"
inputs = ["pillar"]
group_name = "upper_tip"
domain = "point"
min = [-1.0, 1.3, -1.0]
max = [1.0, 1.5, 1.0]

[nodes.assembly]
op = "merge"
inputs = ["base_box", "top_group"]

[output]
target = "assembly"
assertions = [
    "bbox.min.y >= -0.001",
    "prim_count > 0",
    "has_nan == false",
    "is_manifold == true",
    "is_watertight == true",
    "connected_components == 2",
    "groups.upper_tip.selected_count == 16"
]
"#;

#[test]
fn parses_toml_and_json_and_evaluates_with_cache_hits() {
    let ir = GraphIr::from_toml_str(SAMPLE_TOML).unwrap();
    let engine = DagEngine::new();

    let res1 = engine.eval_graph(&ir).unwrap();
    assert!(!res1.report.cache_hit);
    assert!(res1.report.assertions_passed);
    assert_eq!(res1.report.counts.points, 8 + 32);

    // Second evaluation hits Tier-1 recipe cache immediately!
    let res2 = engine.eval_graph(&ir).unwrap();
    assert!(res2.report.cache_hit);
    assert!(Arc::ptr_eq(&res1.geometry, &res2.geometry));

    // Round-trip via JSON IR produces identical geometry content hash
    let json_str = serde_json::to_string_pretty(&ir).unwrap();
    let ir_json = GraphIr::from_json_str(&json_str).unwrap();
    let res_json = engine.eval_graph(&ir_json).unwrap();
    assert!(res_json.report.cache_hit);
    assert_eq!(res1.report.content_hash, res_json.report.content_hash);
}

#[test]
fn incremental_patch_reuses_unchanged_upstream_cache() {
    let ir1 = GraphIr::from_toml_str(SAMPLE_TOML).unwrap();
    let engine = DagEngine::new();
    let _ = engine.eval_all_nodes(&ir1).unwrap();

    // Patch only pillar's height; base_box must be a cache hit while pillar/top_group/assembly recompute!
    let patched_toml = SAMPLE_TOML.replace("height = 1.0", "height = 1.2").replace(
        "min = [-1.0, 1.3, -1.0]\nmax = [1.0, 1.5, 1.0]",
        "min = [-1.0, 1.4, -1.0]\nmax = [1.0, 1.6, 1.0]",
    );
    let ir2 = GraphIr::from_toml_str(&patched_toml).unwrap();
    let res2 = engine.eval_all_nodes(&ir2).unwrap();

    assert!(res2.node_reports["base_box"].cache_hit);
    assert!(!res2.node_reports["pillar"].cache_hit);
    assert!(!res2.node_reports["assembly"].cache_hit);
    assert!(res2.report.assertions_passed);
}

#[test]
fn detects_cycles_missing_inputs_and_unknown_fields() {
    let cyclic = r#"
[nodes.a]
op = "transform"
inputs = ["b"]

[nodes.b]
op = "transform"
inputs = ["a"]

[output]
target = "a"
"#;
    let ir = GraphIr::from_toml_str(cyclic).unwrap();
    let err = ir.topological_order().unwrap_err();
    assert!(matches!(err, DagError::CycleDetected(_)));

    let bad_field = r#"
[nodes.a]
op = "box"
nonexistent_param = 123
"#;
    assert!(GraphIr::from_toml_str(bad_field).is_err());
}

#[test]
fn parameterized_inline_and_external_subgraphs_expand_and_cache_per_inner_node() {
    let tmp_dir =
        std::env::temp_dir().join(format!("polyinvoker_subgraph_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Write an external parameterized 2-node weathering/taper subgraph module to disk
    let ext_hda = r#"
input_ports = ["in"]

[params]
height_scale = 2.0
mat_name = "concrete"
wear_mult = 1.25

[nodes.scaled]
op = "transform"
inputs = ["$in"]
scale = [1.0, "$height_scale", 1.0]

[nodes.mat]
op = "attrib_create"
inputs = ["scaled"]
domain = "primitive"
name = "material"
value = "$mat_name"

[nodes.colored]
op = "attrib_expr"
inputs = ["mat"]
domain = "point"
expr = "@Cd = vec4(clamp(@P.y * 0.2, 0.0, 1.0), 0.0, clamp(0.4 * ${wear_mult}, 0.0, 1.0), 0.0);"

[output]
target = "colored"
"#;
    let hda_path = tmp_dir.join("pillar_stylizer.toml");
    std::fs::write(&hda_path, ext_hda).unwrap();

    // 2. Parent graph defines an inline generator subgraph AND invokes the external subgraph twice
    let parent_toml = r#"
[subgraphs.pedestal_gen]
input_ports = []

[subgraphs.pedestal_gen.params]
width = 2.0

[subgraphs.pedestal_gen.nodes.b]
op = "box"
size = ["$width", 1.0, "$width"]
center = [0.0, 0.5, 0.0]

[subgraphs.pedestal_gen.output]
target = "b"

[nodes.raw_pedestal]
op = "subgraph"
subgraph = "pedestal_gen"
args = { width = 1.6 }

[nodes.styled_pedestal]
op = "subgraph"
inputs = ["raw_pedestal"]
path = "pillar_stylizer.toml"
args = { height_scale = 2.5, mat_name = "brick", wear_mult = 1.5 }

[output]
target = "styled_pedestal"
assertions = [
    "is_watertight == true",
    "bbox.max.y > 2.4"
]
"#;
    let parent_path = tmp_dir.join("scene.toml");
    std::fs::write(&parent_path, parent_toml).unwrap();

    let ir1 = GraphIr::from_file(&parent_path).unwrap();
    let engine = DagEngine::new();
    let out1 = engine.eval_all_nodes(&ir1).unwrap();
    assert!(out1.report.assertions_passed);
    assert!(out1.node_reports.contains_key("styled_pedestal__scaled"));
    assert!(out1.node_reports.contains_key("styled_pedestal__mat"));
    assert!(out1.node_reports.contains_key("styled_pedestal"));

    // 3. Patch ONLY `wear_mult` in `styled_pedestal` -> expensive upstream inner nodes
    // (`raw_pedestal`, `styled_pedestal__scaled`, `styled_pedestal__mat`) MUST hit content-addressed cache!
    let patched_toml = parent_toml.replace("wear_mult = 1.5", "wear_mult = 2.0");
    let ir2 = GraphIr::from_toml_str(&patched_toml)
        .unwrap()
        .with_base_dir(&tmp_dir);
    let out2 = engine.eval_all_nodes(&ir2).unwrap();
    assert!(out2.node_reports["raw_pedestal"].cache_hit);
    assert!(out2.node_reports["styled_pedestal__scaled"].cache_hit);
    assert!(out2.node_reports["styled_pedestal__mat"].cache_hit);
    assert!(!out2.node_reports["styled_pedestal"].cache_hit);

    // 4. Reject unknown subgraph arguments cleanly
    let bad_arg_toml = parent_toml.replace("wear_mult = 1.5", "typo_arg = 1.0");
    let ir_bad = GraphIr::from_toml_str(&bad_arg_toml)
        .unwrap()
        .with_base_dir(&tmp_dir);
    assert!(matches!(
        engine.eval_graph(&ir_bad).unwrap_err(),
        DagError::Subgraph { .. }
    ));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn top_level_params_and_overrides_preserve_upstream_cache_and_validate_keys() {
    let parameterized = r#"
[params]
width = 2.0
height = 1.5
mat_name = "stone"

[nodes.base]
op = "box"
size = ["$width", "$height", "$width"]
center = [0.0, 0.75, 0.0]

[nodes.tagged]
op = "attrib_create"
inputs = ["base"]
domain = "primitive"
name = "material"
value = "$mat_name"

[output]
target = "tagged"
assertions = [
    "is_watertight == true",
    "bbox.max.x >= 0.99"
]
"#;
    let ir = GraphIr::from_toml_str(parameterized).unwrap();
    let engine = DagEngine::new();
    let out_default = engine.eval_all_nodes(&ir).unwrap();
    assert!(out_default.report.assertions_passed);

    // Override only `mat_name`: `base` box geometry MUST hit Tier-1 cache!
    let mut overrides = BTreeMap::new();
    overrides.insert("mat_name".to_string(), serde_json::json!("oak"));
    let out_mat = engine.eval_all_nodes_with_params(&ir, &overrides).unwrap();
    assert!(out_mat.node_reports["base"].cache_hit);
    assert!(!out_mat.node_reports["tagged"].cache_hit);

    // Override `width`: both `base` and `tagged` recompute to match the wider dimensions.
    overrides.insert("width".to_string(), serde_json::json!(4.0));
    let out_wide = engine.eval_graph_with_params(&ir, &overrides).unwrap();
    assert!(out_wide.report.bounds.unwrap().max[0] > 1.99);

    // Undeclared override produces helpful closest-match diagnostic.
    let mut bad = BTreeMap::new();
    bad.insert("widht".to_string(), serde_json::json!(3.0));
    let err = engine.eval_graph_with_params(&ir, &bad).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("did you mean 'width'"), "got: {msg}");
}

#[test]
fn cache_tracks_bytes_and_evicts_lru_rather_than_fifo() {
    let engine = DagEngine::new();
    let mut base = BTreeMap::new();
    base.insert("w".to_string(), serde_json::json!(1.0));
    let ir = GraphIr::from_toml_str(
        r#"
[params]
w = 1.0

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]

[output]
target = "b"
"#,
    )
    .unwrap();

    // Populate entries 0..1024 (fills MAX_CACHE_ENTRIES = 1024; 2 keys per unique geo, i.e., 512 unique widths fill 1024 entries!)
    for i in 0..512 {
        let mut p = BTreeMap::new();
        p.insert("w".to_string(), serde_json::json!(1.0 + (i as f64) * 0.001));
        let out = engine.eval_graph_with_params(&ir, &p).unwrap();
        assert!(!out.report.cache_hit);
    }
    assert_eq!(engine.cache_len(), 1024);
    assert!(engine.cache_bytes() > 0);

    // Refresh entry i=0 (w=1.0) so it becomes MRU; entry i=1 remains oldest LRU.
    let mut p0 = BTreeMap::new();
    p0.insert("w".to_string(), serde_json::json!(1.0));
    let hit0 = engine.eval_graph_with_params(&ir, &p0).unwrap();
    assert!(hit0.report.cache_hit);

    // Insert 2 new entries i=512, 513 (4 keys) -> evicts oldest stale keys (incl. both recipe+exec keys for i=1), while MRU i=0 stays!
    for w_new in [9.99, 10.99] {
        let mut p_new = BTreeMap::new();
        p_new.insert("w".to_string(), serde_json::json!(w_new));
        let out_new = engine.eval_graph_with_params(&ir, &p_new).unwrap();
        assert!(!out_new.report.cache_hit);
    }

    // MRU entry i=0 stays cached, whereas stale entry i=1 was evicted!
    let hit0_after = engine.eval_graph_with_params(&ir, &p0).unwrap();
    assert!(
        hit0_after.report.cache_hit,
        "MRU entry should be retained over stale entries under LRU"
    );
    let mut p1 = BTreeMap::new();
    p1.insert("w".to_string(), serde_json::json!(1.001));
    let miss1 = engine.eval_graph_with_params(&ir, &p1).unwrap();
    assert!(!miss1.report.cache_hit, "LRU entry should be evicted");

    engine.clear_cache();
    assert_eq!(engine.cache_len(), 0);
    assert_eq!(engine.cache_bytes(), 0);
}

#[test]
fn rejects_string_billion_laughs_and_subgraph_collisions_and_preserves_serialized_templates() {
    // 1. String interpolation overflow (`MAX_INTERPOLATED_STRING_BYTES`) rejected cleanly
    let chunk = "x".repeat(10_000);
    let bomb_toml = format!(
        r#"
[params]
s0 = "{chunk}"

[nodes.b]
op = "box"

[nodes.e]
op = "attrib_create"
inputs = ["b"]
domain = "detail"
name = "note"
value = "${{s0}}${{s0}}${{s0}}${{s0}}${{s0}}${{s0}}${{s0}}${{s0}}"

[output]
target = "e"
"#
    );
    let err = GraphIr::from_toml_str(&bomb_toml).unwrap_err();
    assert!(
        err.to_string().contains("exceeds maximum size limit"),
        "unexpected error: {err}"
    );

    // 2. Nested subgraph where Outer's output.target IS itself a subgraph call with same inner helper name `step`
    let nested_target_sub_toml = r#"
[subgraphs.inner_mod]
input_ports = ["in"]
[subgraphs.inner_mod.nodes.step]
op = "transform"
inputs = ["$in"]
translate = [1.0, 0.0, 0.0]
[subgraphs.inner_mod.nodes.out]
op = "transform"
inputs = ["step"]
translate = [0.0, 2.0, 0.0]
[subgraphs.inner_mod.output]
target = "out"

[subgraphs.outer_mod]
input_ports = ["in"]
[subgraphs.outer_mod.nodes.step]
op = "transform"
inputs = ["$in"]
translate = [0.0, 0.0, 3.0]
[subgraphs.outer_mod.nodes.final]
op = "subgraph"
inputs = ["step"]
subgraph = "inner_mod"
[subgraphs.outer_mod.output]
target = "final"

[nodes.seed]
op = "box"

[nodes.call]
op = "subgraph"
inputs = ["seed"]
subgraph = "outer_mod"

[output]
target = "call"
"#;
    let nested_ir = GraphIr::from_toml_str(nested_target_sub_toml).unwrap();
    let engine = DagEngine::new();
    let nested_out = engine.eval_all_nodes(&nested_ir).unwrap();
    let b = nested_out.report.bounds.unwrap();
    // Box centered at origin translated by [1, 2, 3] -> center [1, 2, 3]
    assert!((b.centroid[0] - 1.0).abs() < 1e-4);
    assert!((b.centroid[1] - 2.0).abs() < 1e-4);
    assert!((b.centroid[2] - 3.0).abs() < 1e-4);
    assert!(nested_out.node_reports.contains_key("call__step"));
    assert!(nested_out.node_reports.contains_key("call__final__step"));

    // 3. Explicit top-level node colliding with expanded subgraph helper name `call__step` is rejected
    let colliding_toml = format!("{nested_target_sub_toml}\n[nodes.call__step]\nop = \"box\"\n");
    let colliding_ir = GraphIr::from_toml_str(&colliding_toml).unwrap();
    let col_err = colliding_ir.expand_subgraphs().unwrap_err();
    assert!(
        col_err.to_string().contains("collision"),
        "expected collision error, got: {col_err}"
    );

    // 4. Custom Serialize preserves `$param` templates across JSON and TOML round-trips
    let templated = r#"
[params]
w = 2.0

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]

[output]
target = "b"
"#;
    let ir_orig = GraphIr::from_toml_str(templated).unwrap();
    let json_round = serde_json::to_string(&ir_orig).unwrap();
    assert!(
        json_round.contains("\"$w\""),
        "expected raw template '$w' in serialized JSON: {json_round}"
    );
    let ir_from_json = GraphIr::from_json_str(&json_round).unwrap();
    let mut ov = BTreeMap::new();
    ov.insert("w".to_string(), serde_json::json!(6.0));
    let out_ov = engine.eval_graph_with_params(&ir_from_json, &ov).unwrap();
    assert!((out_ov.report.bounds.unwrap().size[0] - 6.0).abs() < 1e-4);
}

#[test]
fn output_extras_match_cold_and_warm_hash_and_import_gltf_invalidates_on_disk_edit() {
    let engine = DagEngine::new();

    // 1. `[output.extras]` cold vs warm Tier-1 cache `content_hash` and `detail` parity
    let extras_toml = r#"
[nodes.b]
op = "box"

[output]
target = "b"
[output.extras]
asset_role = "hero_pillar"
lod = 0
"#;
    let ir_ext = GraphIr::from_toml_str(extras_toml).unwrap();
    let cold = engine.eval_graph(&ir_ext).unwrap();
    assert!(!cold.report.cache_hit);
    let warm = engine.eval_graph(&ir_ext).unwrap();
    assert!(warm.report.cache_hit);
    assert_eq!(cold.report.content_hash, warm.report.content_hash);
    assert_eq!(cold.report.attributes.detail, warm.report.attributes.detail);

    // 2. Modifying `.gltf` external `.bin` buffer on disk invalidates `ImportGlb` cache
    let tmp_dir =
        std::env::temp_dir().join(format!("polyinvoker_dag_gltf_stamp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let write_tri_bin = |path: &std::path::Path, top_y: f32| {
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, top_y, 0.0]];
        let idxs: [u16; 3] = [0, 1, 2];
        let mut buf = Vec::with_capacity(36 + 6);
        for v in verts {
            for c in v {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in idxs {
            buf.extend_from_slice(&i.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    };

    let bin_path = tmp_dir.join("tri.bin");
    let gltf_path = tmp_dir.join("tri.gltf");
    write_tri_bin(&bin_path, 1.0);
    let gltf_json = serde_json::json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "tri.bin", "byteLength": 42 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1
            }]
        }],
        "nodes": [{ "mesh": 0 }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    });
    std::fs::write(&gltf_path, serde_json::to_vec_pretty(&gltf_json).unwrap()).unwrap();

    let graph_toml = r#"
[nodes.imp]
op = "import_glb"
path = "tri.gltf"

[output]
target = "imp"
"#;
    let mut ir_imp = GraphIr::from_toml_str(graph_toml)
        .unwrap()
        .with_base_dir(&tmp_dir);
    ir_imp.set_sandbox_root(&tmp_dir);

    let run1 = engine.eval_graph(&ir_imp).unwrap();
    assert!((run1.report.bounds.unwrap().max[1] - 1.0).abs() < 1e-4);

    // Wait briefly or change length/mtime of tri.bin (append 2 padding bytes so size+mtime definitely change even on coarse FS clocks)
    let mut updated_bin = std::fs::read(&bin_path).unwrap();
    updated_bin[28..32].copy_from_slice(&3.5f32.to_le_bytes());
    updated_bin.extend_from_slice(&[0u8, 0u8]);
    std::fs::write(&bin_path, updated_bin).unwrap();

    let run2 = engine.eval_graph(&ir_imp).unwrap();
    assert!(!run2.report.cache_hit);
    assert!((run2.report.bounds.unwrap().max[1] - 3.5).abs() < 1e-4);

    // 3. Sandbox lexical traversal escape rejected without leaking host sandbox root path
    let escape_toml = r#"
[nodes.imp]
op = "import_glb"
path = "../../outside_secret.glb"

[output]
target = "imp"
"#;
    let mut ir_esc = GraphIr::from_toml_str(escape_toml)
        .unwrap()
        .with_base_dir(&tmp_dir);
    ir_esc.set_sandbox_root(&tmp_dir);
    let esc_msg = engine.eval_graph(&ir_esc).unwrap_err().to_string();
    assert!(esc_msg.contains("escapes sandbox root"), "got: {esc_msg}");
    assert!(
        !esc_msg.contains(&tmp_dir.to_string_lossy().to_string()),
        "sandbox error should not leak host root path: {esc_msg}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn param_eval_expressions_work_across_scalars_ints_vectors_overrides_and_subgraphs() {
    let toml_src = r#"
[params]
run = 3.6
steps = 6
width = 1.2

[subgraphs.step_block]
input_ports = []
params = { h = 0.2, w = 1.0 }
[subgraphs.step_block.nodes.b]
op = "box"
size = ["$w", "$h", "$eval(w * 0.5)"]
center = "$eval(vec3(0.0, h * 0.5, 0.0))"
[subgraphs.step_block.output]
target = "b"

[nodes.base_step]
op = "subgraph"
subgraph = "step_block"
args = { h = "$eval(run / steps + 0.02)", w = "$width" }

[nodes.row]
op = "duplicate"
inputs = ["base_step"]
count = "$eval(steps + 2)"
translate = [0.0, 0.0, "$eval(run / steps)"]

[output]
target = "row"
"#;
    let mut ir = GraphIr::from_toml_str(toml_src).unwrap();
    let engine = DagEngine::new();
    let out1 = engine.eval_graph(&ir).unwrap();
    let b1 = out1.report.bounds.unwrap();
    // h = 3.6 / 6 + 0.02 = 0.62 -> min.y = 0, max.y = 0.62
    assert!(b1.min[1].abs() < 1e-4, "min.y={}", b1.min[1]);
    assert!((b1.max[1] - 0.62).abs() < 1e-3, "max.y={}", b1.max[1]);
    // count = steps + 2 = 8 boxes -> 8 * 6 = 48 quads
    assert_eq!(out1.report.counts.primitives, 48);

    // Override params via set_params -> $eval(...) dynamically re-evaluates!
    let mut overrides = std::collections::BTreeMap::new();
    overrides.insert("steps".to_string(), serde_json::json!(4));
    overrides.insert("run".to_string(), serde_json::json!(4.0));
    ir.set_params(&overrides).unwrap();
    let out2 = engine.eval_graph(&ir).unwrap();
    let b2 = out2.report.bounds.unwrap();
    // h = 4.0 / 4 + 0.02 = 1.02; count = 4 + 2 = 6 boxes -> 36 quads
    assert!((b2.max[1] - 1.02).abs() < 1e-3, "max.y={}", b2.max[1]);
    assert_eq!(out2.report.counts.primitives, 36);

    // Reject unknown variable and division-by-zero (non-finite)
    let bad_var = r#"
[params]
a = 1.0
[nodes.b]
op = "box"
size = ["$eval(missing_var + 1)", 1.0, 1.0]
[output]
target = "b"
"#;
    assert!(GraphIr::from_toml_str(bad_var).is_err());

    // Reject non-finite overflow and geometry attribute writes inside $eval(...)
    let bad_overflow = r#"
[params]
a = 1e20
[nodes.b]
op = "box"
size = ["$eval(pow(a, 4.0))", 1.0, 1.0]
[output]
target = "b"
"#;
    assert!(GraphIr::from_toml_str(bad_overflow).is_err());

    let bad_attr = r#"
[params]
a = 1.0
[nodes.b]
op = "box"
size = ["$eval(@P.y = a)", 1.0, 1.0]
[output]
target = "b"
"#;
    assert!(GraphIr::from_toml_str(bad_attr).is_err());
}

#[test]
fn param_eval_int_truncates_toward_zero_for_integer_and_scalar_fields() {
    let toml_src = r#"
[params]
span = 2.9
neg_offset = -2.7

[nodes.unit]
op = "box"
size = [1.0, 1.0, 1.0]
center = ["$eval(int(neg_offset))", 0.5, 0.0]

[nodes.copies]
op = "duplicate"
inputs = ["unit"]
count = "$eval(int(span * 2.0))"
translate = [2.0, 0.0, 0.0]

[output]
target = "copies"
"#;
    let mut ir = GraphIr::from_toml_str(toml_src).unwrap();
    let engine = DagEngine::new();
    let out1 = engine.eval_graph(&ir).unwrap();
    // int(2.9 * 2.0) = int(5.8) = 5 boxes -> 5 * 6 = 30 quads
    assert_eq!(out1.report.counts.primitives, 30);
    // int(-2.7) = -2.0 (truncated toward zero, NOT -3.0); first box spans [-2.5, -1.5]
    let b1 = out1.report.bounds.unwrap();
    assert!((b1.min[0] - (-2.5)).abs() < 1e-4, "min.x={}", b1.min[0]);

    let mut overrides = BTreeMap::new();
    overrides.insert("span".to_string(), serde_json::json!(1.6));
    overrides.insert("neg_offset".to_string(), serde_json::json!(-0.9));
    ir.set_params(&overrides).unwrap();
    let out2 = engine.eval_graph(&ir).unwrap();
    // int(1.6 * 2.0) = int(3.2) = 3 boxes -> 18 quads; int(-0.9) = 0.0 -> min.x = -0.5
    assert_eq!(out2.report.counts.primitives, 18);
    let b2 = out2.report.bounds.unwrap();
    assert!((b2.min[0] - (-0.5)).abs() < 1e-4, "min.x={}", b2.min[0]);

    // GeoReport always serializes `craft_hints` (even when empty) to avoid JSON ambiguity
    let mut empty_hints_rep = out2.report.clone();
    empty_hints_rep.craft_hints.clear();
    let rep_json = serde_json::to_value(&empty_hints_rep).unwrap();
    assert_eq!(rep_json.get("craft_hints"), Some(&serde_json::json!([])));
}

#[test]
fn dag_inspection_block_and_report_lru_cache_decouple_cache_hits_from_heavy_inspect() {
    use polyinvoker_inspect::{InspectionLevel, InspectionOptions, InspectionProfile};

    // Two 100 mm cubes separated by 2 mm vertically:
    // `[inspection] profile = "mechanical"` (0.5 mm contact tolerance) must detect the 2 mm gap!
    let toml_src = r#"
[inspection]
profile = "mechanical"

[nodes.a]
op = "box"
size = [0.10, 0.10, 0.10]
center = [0.0, 0.05, 0.0]

[nodes.b]
op = "box"
size = [0.10, 0.10, 0.10]
center = [0.0, 0.152, 0.0]

[nodes.asm]
op = "merge"
inputs = ["a", "b"]

[output]
target = "asm"
assertions = ["floating_components == 1"]
"#;
    let ir = GraphIr::from_toml_str(toml_src).unwrap();
    let engine = DagEngine::new();

    // First eval populates both geometry cache and GeoReport cache
    let out1 = engine.eval_graph(&ir).unwrap();
    assert!(!out1.report.cache_hit);
    assert!(!out1.report.report_cache_hit);
    assert_eq!(out1.report.topology_health.floating_components, 1);
    assert!(out1.report.assertions_passed);
    assert_eq!(engine.report_cache_len(), 1);

    // Second eval hits BOTH geometry cache AND GeoReport cache (zero re-inspection!)
    let out2 = engine.eval_graph(&ir).unwrap();
    assert!(out2.report.cache_hit);
    assert!(out2.report.report_cache_hit);
    assert_eq!(out2.report.inspect_time_ms, Some(0.0));
    assert!(out2.report.assertions_passed);
    assert_eq!(engine.report_cache_len(), 1);

    // Dynamic assertion evaluation still runs on top of cached GeoReport
    let out_fail = engine
        .eval_node(&ir, "asm", &["floating_components == 0".to_string()])
        .unwrap();
    assert!(out_fail.report.report_cache_hit);
    assert!(!out_fail.report.assertions_passed);

    // Different inspection options miss the mechanical entry and cache independently
    let out_std = engine
        .eval_graph_with_inspection(
            &ir,
            &InspectionOptions {
                profile: InspectionProfile::Standard,
                level: InspectionLevel::Full,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(out_std.report.cache_hit);
    assert!(!out_std.report.report_cache_hit);
    assert_eq!(out_std.report.topology_health.floating_components, 0);
    assert_eq!(engine.report_cache_len(), 2);

    // GraphIr serialization round-trips `[inspection]` cleanly
    let serialized = toml::to_string(&ir).unwrap();
    let reparsed = GraphIr::from_toml_str(&serialized).unwrap();
    assert_eq!(reparsed.inspection, ir.inspection);
}

#[test]
fn subgraph_accepts_inspection_block_and_output_extras_memoizes_cache_hits() {
    // Regression M1: SubgraphDef with `[inspection]` parses & expands cleanly
    let toml_sub = r#"
[subgraphs.unit_box]
[subgraphs.unit_box.inspection]
profile = "mechanical"
level = "standard"

[subgraphs.unit_box.nodes.b]
op = "box"
size = [0.2, 0.2, 0.2]

[subgraphs.unit_box.output]
target = "b"

[nodes.inst]
op = "subgraph"
subgraph = "unit_box"

[output]
target = "inst"

[output.extras]
asset_class = "prop"
"#;
    let ir = GraphIr::from_toml_str(toml_sub).unwrap();
    let engine = DagEngine::new();
    let out1 = engine.eval_graph(&ir).unwrap();
    assert!(!out1.report.report_cache_hit);
    let out2 = engine.eval_graph(&ir).unwrap();
    assert!(out2.report.cache_hit);
    assert!(out2.report.report_cache_hit);
    assert_eq!(out1.report.content_hash, out2.report.content_hash);
    assert!(out2.geometry.gltf_extras_json().is_some());

    // Regression R-L1: invalid SubgraphDef.inspection must fail on parse (inline & external)!
    let bad_inline_sg = r#"
[subgraphs.bad]
[subgraphs.bad.inspection]
contact_tolerance = -1.0
[subgraphs.bad.nodes.b]
op = "box"
[subgraphs.bad.output]
target = "b"
[nodes.inst]
op = "subgraph"
subgraph = "bad"
[output]
target = "inst"
"#;
    assert!(GraphIr::from_toml_str(bad_inline_sg).is_err());

    let bad_ext_sg = r#"
[inspection]
ground_tolerance = -0.5
[nodes.b]
op = "box"
[output]
target = "b"
"#;
    assert!(polyinvoker_dag::SubgraphDef::parse_auto(bad_ext_sg).is_err());
}
