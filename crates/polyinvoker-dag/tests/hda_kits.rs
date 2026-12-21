use std::collections::BTreeMap;

use polyinvoker_dag::{DagEngine, GraphIr};
use serde_json::json;

#[test]
fn hda_meta_rich_params_presets_and_toml_roundtrip() {
    let toml_src = r#"
[meta]
name = "Test Vent Kit"
version = "0.5.0"
description = "Declarative HDA test kit"
tags = ["industrial", "vent"]
author = "PolyInvoker"

[params]
seed = 42
label = "std"

[params.width]
default = 0.8
min = 0.4
max = 1.6
step = 0.05
description = "Panel outer width in meters"

[params.style]
default = "louver"
choices = ["louver", "slotted", "solid"]
description = "Grill style"

[presets.compact]
width = 0.45
style = "solid"

[presets.wide]
width = 1.5
style = "slotted"

[nodes.box1]
op = "box"
size = ["$width", 0.4, 0.1]

[output]
target = "box1"
assertions = ["is_watertight == true", "is_manifold == true"]
"#;

    let ir = GraphIr::from_toml_str(toml_src).expect("should parse HDA kit");
    assert_eq!(
        ir.meta.as_ref().and_then(|m| m.name.as_deref()),
        Some("Test Vent Kit")
    );
    assert_eq!(ir.params["width"], json!(0.8));
    assert_eq!(ir.params["seed"], json!(42));
    assert_eq!(ir.param_specs["width"].min, Some(0.4));
    assert_eq!(ir.param_specs["width"].max, Some(1.6));
    assert_eq!(ir.param_specs["style"].choices.len(), 3);
    assert_eq!(ir.presets.len(), 2);

    // Bounds enforcement
    let mut bad = ir.clone();
    let err = bad
        .set_params(&BTreeMap::from([("width".into(), json!(2.5))]))
        .expect_err("above max must fail");
    assert!(err.to_string().contains("exceeds declared max"));

    let err_choice = bad
        .set_params(&BTreeMap::from([("style".into(), json!("hex"))]))
        .expect_err("invalid choice must fail");
    assert!(err_choice.to_string().contains("not in declared choices"));

    // Bypass bounds explicitly
    bad.set_params_with_bounds(&BTreeMap::from([("width".into(), json!(2.5))]), false)
        .expect("unchecked override allowed");

    // Apply preset and evaluate
    let mut wide = ir.clone();
    wide.apply_preset("wide").expect("apply wide preset");
    let engine = DagEngine::new();
    let out = engine
        .eval_node(&wide, "box1", &[])
        .expect("eval wide preset should succeed");
    assert!((out.report.bounds.as_ref().unwrap().size[0] - 1.5).abs() < 1e-4);

    // TOML round-trip with mixed scalar and rich table params
    let serialized = toml::to_string(&ir).expect("TOML serialization must preserve mixed params");
    let reparsed = GraphIr::from_toml_str(&serialized).expect("reparse serialized TOML");
    assert_eq!(reparsed.meta, ir.meta);
    assert_eq!(reparsed.params, ir.params);
    assert_eq!(reparsed.param_specs, ir.param_specs);
    assert_eq!(reparsed.presets, ir.presets);
}

#[test]
fn hda_rejects_invalid_param_specs_and_presets() {
    // Default out of range
    let bad_default = r#"
[params.w]
default = 5.0
min = 0.5
max = 2.0

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]
"#;
    assert!(GraphIr::from_toml_str(bad_default).is_err());

    // min > max
    let bad_bounds = r#"
[params.w]
default = 1.0
min = 2.0
max = 1.0

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]
"#;
    assert!(GraphIr::from_toml_str(bad_bounds).is_err());

    // Preset out of bounds
    let bad_preset = r#"
[params.w]
default = 1.0
min = 0.5
max = 2.0

[presets.huge]
w = 9.0

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]
"#;
    assert!(GraphIr::from_toml_str(bad_preset).is_err());

    // Preset unknown key
    let bad_preset_key = r#"
[params.w]
default = 1.0
min = 0.5
max = 2.0

[presets.oops]
nonexistent = 1.0

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]
"#;
    assert!(GraphIr::from_toml_str(bad_preset_key).is_err());

    // P2-12: rich param missing default must be rejected
    let missing_default = r#"
[params.w]
min = 0.5
max = 2.0

[nodes.b]
op = "box"
size = [1.0, 1.0, 1.0]
"#;
    assert!(GraphIr::from_toml_str(missing_default).is_err());

    // P2-12: choice outside min/max or mismatched type must be rejected
    let bad_choice_bounds = r#"
[params.w]
default = 1.0
min = 0.5
max = 2.0
choices = [1.0, 9.0]

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]
"#;
    assert!(GraphIr::from_toml_str(bad_choice_bounds).is_err());

    // P1-B7: out-of-range runtime override must NOT corrupt serialized ParamSpec.default,
    // and SubgraphDef with mixed rich+scalar params must serialize cleanly without ValueAfterTable
    let mixed_sub = r#"
[params.w]
default = 1.0
min = 0.5
max = 2.0

[subgraphs.s]
input_ports = ["in"]
[subgraphs.s.params]
zeta = 2.0
[subgraphs.s.params.alpha]
default = 1.0
min = 0.5
max = 2.0
[subgraphs.s.nodes.t]
op = "transform"
inputs = ["$in"]
translate = ["$alpha", 0.0, "$zeta"]
[subgraphs.s.output]
target = "t"

[nodes.b]
op = "box"
size = ["$w", 1.0, 1.0]

[nodes.out]
op = "subgraph"
inputs = ["b"]
subgraph = "s"

[output]
target = "out"
"#;
    let mut ir = GraphIr::from_toml_str(mixed_sub).expect("mixed subgraph params parse");
    ir.set_params_with_bounds(&BTreeMap::from([("w".into(), json!(99.0))]), false)
        .expect("allow_out_of_range succeeds");
    let serialized = toml::to_string(&ir).expect("mixed SubgraphDef.params must serialize");
    let reparsed =
        GraphIr::from_toml_str(&serialized).expect("reparse after out-of-range override must work");
    assert_eq!(reparsed.param_specs["w"].default, json!(1.0));
}
