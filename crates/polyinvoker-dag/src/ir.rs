use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use polyinvoker_inspect::InspectionOptions;
use polyinvoker_ops::{ForEachParams, OperatorParams, SubgraphParams};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::DagError;

/// Single node definition inside a declarative [`GraphIr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeDef {
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(flatten)]
    pub params: OperatorParams,
}

/// Optional declarative metadata block (`[meta]`) for reusable kits / HDA generators.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GraphMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
}

/// Optional rich parameter specification declared via `[params.<name>]` tables in Graph IR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParamSpec {
    pub default: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl ParamSpec {
    fn json_kind_label(v: &Value) -> &'static str {
        match v {
            Value::Null => "null",
            Value::Bool(_) => "bool",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    }

    fn validate_bounds_only(&self, key: &str, val: &Value) -> Result<(), DagError> {
        if let Some(num) = val.as_f64() {
            if let Some(lo) = self.min
                && num < lo - 1e-9
            {
                return Err(DagError::Param(format!(
                    "parameter '{key}' value {num} is below declared min ({lo})"
                )));
            }
            if let Some(hi) = self.max
                && num > hi + 1e-9
            {
                return Err(DagError::Param(format!(
                    "parameter '{key}' value {num} exceeds declared max ({hi})"
                )));
            }
        } else if self.min.is_some() || self.max.is_some() {
            return Err(DagError::Param(format!(
                "parameter '{key}' expects a numeric value because min/max bounds are declared, got {val}"
            )));
        }
        Ok(())
    }

    pub fn validate_spec(&self, key: &str) -> Result<(), DagError> {
        if let Some(lo) = self.min
            && !lo.is_finite()
        {
            return Err(DagError::Param(format!(
                "[params.{key}].min must be finite"
            )));
        }
        if let Some(hi) = self.max
            && !hi.is_finite()
        {
            return Err(DagError::Param(format!(
                "[params.{key}].max must be finite"
            )));
        }
        if let (Some(lo), Some(hi)) = (self.min, self.max)
            && lo > hi
        {
            return Err(DagError::Param(format!(
                "[params.{key}] min ({lo}) must be <= max ({hi})"
            )));
        }
        if let Some(st) = self.step {
            if !st.is_finite() || st <= 0.0 {
                return Err(DagError::Param(format!(
                    "[params.{key}].step must be finite and > 0"
                )));
            }
            if !self.default.is_number() {
                return Err(DagError::Param(format!(
                    "[params.{key}].step requires a numeric default value, got {}",
                    self.default
                )));
            }
        }
        let expected_kind = Self::json_kind_label(&self.default);
        for choice in &self.choices {
            let choice_kind = Self::json_kind_label(choice);
            if choice_kind != expected_kind {
                return Err(DagError::Param(format!(
                    "[params.{key}].choices entry {choice} ({choice_kind}) does not match default type ({expected_kind})"
                )));
            }
            self.validate_bounds_only(key, choice)?;
        }
        self.validate_value(key, &self.default)
    }

    pub fn validate_value(&self, key: &str, val: &Value) -> Result<(), DagError> {
        self.validate_bounds_only(key, val)?;
        if !self.choices.is_empty() {
            let matched = self.choices.iter().any(|c| {
                c == val
                    || match (c.as_f64(), val.as_f64()) {
                        (Some(a), Some(b)) => (a - b).abs() <= 1e-9,
                        _ => false,
                    }
            });
            if !matched {
                return Err(DagError::Param(format!(
                    "parameter '{key}' value {val} is not in declared choices {:?}",
                    self.choices
                )));
            }
        }
        Ok(())
    }
}

type SplitParams = (BTreeMap<String, Value>, BTreeMap<String, ParamSpec>);

fn is_param_spec_meta_key(k: &str) -> bool {
    matches!(k, "min" | "max" | "step" | "choices" | "description")
}

fn split_rich_params(raw_params: BTreeMap<String, Value>) -> Result<SplitParams, DagError> {
    let mut flat = BTreeMap::new();
    let mut specs = BTreeMap::new();
    for (k, v) in raw_params {
        if let Some(obj) = v.as_object() {
            if obj.contains_key("default") {
                let spec: ParamSpec = serde_json::from_value(v).map_err(|e| {
                    DagError::Param(format!("failed to parse [params.{k}] specification: {e}"))
                })?;
                spec.validate_spec(&k)?;
                flat.insert(k.clone(), spec.default.clone());
                specs.insert(k, spec);
                continue;
            }
            if !obj.is_empty() && obj.keys().all(|mk| is_param_spec_meta_key(mk)) {
                return Err(DagError::Param(format!(
                    "[params.{k}] declares parameter metadata ({:?}) but is missing required 'default' field",
                    obj.keys().collect::<Vec<_>>()
                )));
            }
        }
        flat.insert(k, v);
    }
    Ok((flat, specs))
}

fn validate_presets_map(
    presets: &BTreeMap<String, BTreeMap<String, Value>>,
    flat_params: &BTreeMap<String, Value>,
    param_specs: &BTreeMap<String, ParamSpec>,
) -> Result<(), DagError> {
    let declared_keys: Vec<&str> = flat_params.keys().map(String::as_str).collect();
    for (preset_name, preset_vals) in presets {
        for (pk, pv) in preset_vals {
            if !flat_params.contains_key(pk) {
                return Err(DagError::Param(format!(
                    "preset '{preset_name}' references unknown {}",
                    format_missing_key("parameter", pk, &declared_keys)
                )));
            }
            if let Some(spec) = param_specs.get(pk) {
                spec.validate_value(pk, pv)?;
            }
        }
    }
    Ok(())
}

fn serialize_ordered_params_map<S>(
    params: &BTreeMap<String, Value>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(params.len()))?;
    for (k, v) in params {
        if !v.is_object() {
            map.serialize_entry(k, v)?;
        }
    }
    for (k, v) in params {
        if v.is_object() {
            map.serialize_entry(k, v)?;
        }
    }
    map.end()
}

/// Target node, verification assertions, and optional glTF root `node.extras` for graph evaluation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputSpec {
    pub target: String,
    #[serde(default)]
    pub assertions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extras: Option<BTreeMap<String, Value>>,
}

/// Parameterized reusable subgraph module definition.
///
/// Inside `nodes`:
/// - Input ports are referenced in `inputs = ["$in"]` (or named `input_ports` `"$<port>"` / positional `"$0"`, `"$1"`).
/// - Parameters declared in `[params]` may be bound as typed values (`samples = "$ao_samples"` / `"${ao_samples}"`)
///   or interpolated inside string expressions (`expr = "... * ${wear_boost} ..."`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubgraphDef {
    /// Optional metadata block when a standalone kit file is imported as an external subgraph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<GraphMeta>,
    /// Optional explicit input port names (defaults to `["in"]` when 1 input is supplied, plus positional `$0..$N`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_ports: Option<Vec<String>>,
    /// Declared parameter table with default values (supports plain values or `{ default, min, max, step, choices, description }`).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "serialize_ordered_params_map"
    )]
    pub params: BTreeMap<String, Value>,
    /// Optional named parameter presets (preserved when loading a standalone kit as a subgraph).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub presets: BTreeMap<String, BTreeMap<String, Value>>,
    /// Nested inline subgraphs usable within this module.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub subgraphs: BTreeMap<String, SubgraphDef>,
    /// Raw node definitions prior to `$param` / `${param}` substitution.
    pub nodes: BTreeMap<String, Value>,
    /// Target output node of this subgraph.
    pub output: OutputSpec,
    /// Optional inspection policy declared inside a reusable `.toml` subgraph file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspection: Option<InspectionOptions>,
}

impl SubgraphDef {
    pub fn validate_inspection(&self, label: &str) -> Result<(), DagError> {
        if let Some(insp) = &self.inspection {
            insp.validate().map_err(|source| DagError::Inspect {
                node: format!("subgraph:{label}"),
                source,
            })?;
        }
        let (flat_params, param_specs) = split_rich_params(self.params.clone())?;
        validate_presets_map(&self.presets, &flat_params, &param_specs)?;
        for (child_name, child_def) in &self.subgraphs {
            child_def.validate_inspection(&format!("{label}.{child_name}"))?;
        }
        Ok(())
    }

    pub fn parse_auto(src: &str) -> Result<Self, DagError> {
        let def: Self = if src.trim_start().starts_with('{') {
            serde_json::from_str(src)?
        } else {
            toml::from_str(src)?
        };
        def.validate_inspection("<external>")?;
        Ok(def)
    }
}

/// Captured lexical subgraph scope for an expanded `for_each` node so module-local
/// `[subgraphs.*]` and `base_dir` survive `expand_subgraphs()` without parent shadowing.
#[derive(Debug, Clone)]
pub(crate) struct ForEachScope {
    pub(crate) inline_subgraphs: BTreeMap<String, SubgraphDef>,
    pub(crate) base_dir: Option<PathBuf>,
}

/// Pre-resolved `for_each` subgraph definition loaded once before the piece loop.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedForEachTarget {
    pub(crate) sub_def: SubgraphDef,
    pub(crate) sub_id: String,
    pub(crate) next_dir: Option<PathBuf>,
    pub(crate) scope_subgraphs: BTreeMap<String, SubgraphDef>,
    pub(crate) scope_base_dir: Option<PathBuf>,
    pub(crate) declared_params: BTreeMap<String, Value>,
}

/// Flat SSA-style declarative Graph IR serializable to/from TOML and JSON.
#[derive(Debug, Clone, JsonSchema)]
pub struct GraphIr {
    /// Optional declarative kit metadata (`[meta]`: name, version, description, tags, author).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<GraphMeta>,
    /// Optional top-level parameters with default values. Referenced inside `[nodes.*]` and `[output]`
    /// as `"$name"` (typed replacement) or `"${name}"` (string/expression interpolation).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    /// Rich parameter specifications (`min`, `max`, `step`, `choices`, `description`) parsed from `[params.<name>]` tables.
    #[serde(skip)]
    pub param_specs: BTreeMap<String, ParamSpec>,
    /// Named parameter presets (`[presets.<name>]`) for one-click studio switching and `polyi kit verify`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub presets: BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub subgraphs: BTreeMap<String, SubgraphDef>,
    pub nodes: BTreeMap<String, NodeDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<OutputSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspection: Option<InspectionOptions>,
    #[serde(skip)]
    pub base_dir: Option<PathBuf>,
    #[serde(skip)]
    pub sandbox_root: Option<PathBuf>,
    #[serde(skip)]
    default_params: BTreeMap<String, Value>,
    #[serde(skip)]
    pub(crate) is_expanded: bool,
    #[serde(skip)]
    pub(crate) for_each_scopes: BTreeMap<String, ForEachScope>,
    #[serde(skip)]
    raw_nodes: Option<BTreeMap<String, Value>>,
    #[serde(skip)]
    raw_output: Option<Value>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum NodesSerRef<'a> {
    Raw(&'a BTreeMap<String, Value>),
    Concrete(&'a BTreeMap<String, NodeDef>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum OutputSerRef<'a> {
    Raw(&'a Value),
    Concrete(&'a OutputSpec),
}

struct OrderedParams(Vec<(String, Value)>);

impl OrderedParams {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for OrderedParams {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            if !v.is_object() {
                map.serialize_entry(k, v)?;
            }
        }
        for (k, v) in &self.0 {
            if v.is_object() {
                map.serialize_entry(k, v)?;
            }
        }
        map.end()
    }
}

#[derive(Serialize)]
struct GraphIrSer<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<&'a GraphMeta>,
    #[serde(skip_serializing_if = "OrderedParams::is_empty")]
    params: OrderedParams,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    presets: &'a BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    subgraphs: &'a BTreeMap<String, SubgraphDef>,
    nodes: NodesSerRef<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<OutputSerRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    inspection: Option<&'a InspectionOptions>,
}

impl Serialize for GraphIr {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let nodes = match &self.raw_nodes {
            Some(raw) => NodesSerRef::Raw(raw),
            None => NodesSerRef::Concrete(&self.nodes),
        };
        let output = match (&self.raw_output, &self.output) {
            (Some(raw), _) => Some(OutputSerRef::Raw(raw)),
            (None, Some(out)) => Some(OutputSerRef::Concrete(out)),
            (None, None) => None,
        };
        let mut ser_params = Vec::with_capacity(self.params.len());
        for (k, v) in &self.params {
            if let Some(spec) = self.param_specs.get(k) {
                // Keep declared `spec.default` authoritative so runtime overrides (including
                // `--allow-out-of-range`) never corrupt the kit schema or produce unparseable TOML.
                if let Ok(sv) = serde_json::to_value(spec) {
                    ser_params.push((k.clone(), sv));
                    continue;
                }
            }
            ser_params.push((k.clone(), v.clone()));
        }
        GraphIrSer {
            meta: self.meta.as_ref(),
            params: OrderedParams(ser_params),
            presets: &self.presets,
            subgraphs: &self.subgraphs,
            nodes,
            output,
            inspection: self.inspection.as_ref(),
        }
        .serialize(serializer)
    }
}

impl PartialEq for GraphIr {
    fn eq(&self, other: &Self) -> bool {
        self.meta == other.meta
            && self.params == other.params
            && self.param_specs == other.param_specs
            && self.presets == other.presets
            && self.subgraphs == other.subgraphs
            && self.nodes == other.nodes
            && self.output == other.output
            && self.inspection == other.inspection
            && self.base_dir == other.base_dir
            && self.sandbox_root == other.sandbox_root
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphIrWire {
    #[serde(default)]
    meta: Option<GraphMeta>,
    #[serde(default)]
    params: BTreeMap<String, Value>,
    #[serde(default)]
    presets: BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(default)]
    subgraphs: BTreeMap<String, SubgraphDef>,
    nodes: BTreeMap<String, Value>,
    #[serde(default)]
    output: Option<Value>,
    #[serde(default)]
    inspection: Option<InspectionOptions>,
}

impl<'de> serde::Deserialize<'de> for GraphIr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = GraphIrWire::deserialize(deserializer)?;
        GraphIr::from_wire(wire).map_err(serde::de::Error::custom)
    }
}

const MAX_SUBGRAPH_DEPTH: usize = 16;
const MAX_GRAPH_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_INTERPOLATED_STRING_BYTES: usize = 64 * 1024;

fn read_bounded_graph_file(p: &Path) -> Result<String, DagError> {
    let pre_meta = fs::metadata(p).map_err(|source| DagError::Io {
        path: p.to_path_buf(),
        source,
    })?;
    if !pre_meta.is_file() {
        return Err(DagError::Io {
            path: p.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("'{}' is not a regular file", p.display()),
            ),
        });
    }
    if pre_meta.len() > MAX_GRAPH_FILE_BYTES {
        return Err(DagError::Io {
            path: p.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "graph file size ({} bytes) exceeds maximum limit ({MAX_GRAPH_FILE_BYTES} bytes)",
                    pre_meta.len()
                ),
            ),
        });
    }
    let file = fs::File::open(p).map_err(|source| DagError::Io {
        path: p.to_path_buf(),
        source,
    })?;
    if let Ok(meta) = file.metadata()
        && (!meta.is_file() || meta.len() > MAX_GRAPH_FILE_BYTES)
    {
        return Err(DagError::Io {
            path: p.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "graph file '{}' is not a regular file within size limit ({MAX_GRAPH_FILE_BYTES} bytes)",
                    p.display()
                ),
            ),
        });
    }
    let mut src = String::new();
    file.take(MAX_GRAPH_FILE_BYTES + 1)
        .read_to_string(&mut src)
        .map_err(|source| DagError::Io {
            path: p.to_path_buf(),
            source,
        })?;
    if src.len() as u64 > MAX_GRAPH_FILE_BYTES {
        return Err(DagError::Io {
            path: p.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("graph file exceeds maximum limit ({MAX_GRAPH_FILE_BYTES} bytes)"),
            ),
        });
    }
    Ok(src)
}

fn format_missing_key(kind: &str, missing: &str, available: &[&str]) -> String {
    let list = if available.is_empty() {
        "<none>".to_string()
    } else {
        available
            .iter()
            .take(16)
            .copied()
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut msg = format!("{kind} '{missing}' not found (available: [{list}])");
    if let Some(hint) = polyinvoker_ops::suggest_closest(missing, available.iter().copied()) {
        msg.push_str(&format!("; did you mean '{hint}'?"));
    }
    msg
}

fn value_uses_param_syntax(val: &Value) -> bool {
    match val {
        Value::String(s) => {
            parse_dollar_token(s).is_some() || parse_eval_token(s).is_some() || s.contains("${")
        }
        Value::Array(arr) => arr.iter().any(value_uses_param_syntax),
        Value::Object(map) => map.values().any(value_uses_param_syntax),
        _ => false,
    }
}

fn parse_node_def_with_hints(node_name: &str, val: Value) -> Result<NodeDef, DagError> {
    match serde_json::from_value::<NodeDef>(val.clone()) {
        Ok(def) => Ok(def),
        Err(raw_err) => {
            if let Some(obj) = val.as_object() {
                if let Some(op_name) = obj.get("op").and_then(Value::as_str) {
                    match polyinvoker_ops::operator_schema_for(op_name) {
                        Ok(focused) => {
                            if let Some(props) = focused
                                .get("schema")
                                .and_then(|s| s.get("properties"))
                                .and_then(Value::as_object)
                            {
                                let mut valid_fields: Vec<&str> = vec!["op", "inputs"];
                                valid_fields.extend(props.keys().map(String::as_str));
                                valid_fields.sort_unstable();
                                valid_fields.dedup();
                                for k in obj.keys() {
                                    if !valid_fields.contains(&k.as_str()) {
                                        let mut msg = format!(
                                            "failed to parse node '{node_name}' (op = '{op_name}'): unknown parameter '{k}' (valid fields: [{}])",
                                            valid_fields.join(", ")
                                        );
                                        if let Some(hint) = polyinvoker_ops::suggest_closest(
                                            k,
                                            valid_fields.iter().copied(),
                                        ) {
                                            msg.push_str(&format!("; did you mean '{hint}'?"));
                                        }
                                        return Err(DagError::Param(msg));
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            let mut all_ops: Vec<String> = Vec::new();
                            if let Ok(entries) = polyinvoker_ops::list_operators_filtered(None) {
                                for e in entries {
                                    all_ops.push(e.op.to_string());
                                    for &al in e.aliases {
                                        all_ops.push(al.to_string());
                                    }
                                }
                            }
                            let mut msg = format!(
                                "failed to parse node '{node_name}': unknown operator '{op_name}'"
                            );
                            if let Some(hint) = polyinvoker_ops::suggest_closest(
                                op_name,
                                all_ops.iter().map(String::as_str),
                            ) {
                                msg.push_str(&format!("; did you mean '{hint}'?"));
                            }
                            return Err(DagError::Param(msg));
                        }
                    }
                } else {
                    return Err(DagError::Param(format!(
                        "failed to parse node '{node_name}': missing required string field 'op'"
                    )));
                }
            }
            Err(DagError::Param(format!(
                "failed to parse node '{node_name}': {raw_err}"
            )))
        }
    }
}

fn resolve_nodes_and_output_with_params(
    raw_nodes: &BTreeMap<String, Value>,
    raw_output: Option<&Value>,
    params: &BTreeMap<String, Value>,
) -> Result<(BTreeMap<String, NodeDef>, Option<OutputSpec>), DagError> {
    let mut concrete_nodes = BTreeMap::new();
    for (node_name, raw_val) in raw_nodes {
        let mut val = raw_val.clone();
        if !params.is_empty() || value_uses_param_syntax(&val) {
            substitute_top_level_params_in_value(&mut val, params, node_name)?;
        }
        let def = parse_node_def_with_hints(node_name, val)?;
        concrete_nodes.insert(node_name.clone(), def);
    }

    let concrete_output = match raw_output {
        Some(raw_out) => {
            let mut val = raw_out.clone();
            if !params.is_empty() || value_uses_param_syntax(&val) {
                substitute_top_level_params_in_value(&mut val, params, "output")?;
            }
            let out: OutputSpec = serde_json::from_value(val)
                .map_err(|e| DagError::Param(format!("failed to parse [output]: {e}")))?;
            Some(out)
        }
        None => None,
    };

    Ok((concrete_nodes, concrete_output))
}

impl GraphIr {
    fn from_wire(wire: GraphIrWire) -> Result<Self, DagError> {
        if let Some(insp) = &wire.inspection {
            insp.validate().map_err(|source| DagError::Inspect {
                node: "<graph>".to_string(),
                source,
            })?;
        }
        for (sg_name, sg_def) in &wire.subgraphs {
            sg_def.validate_inspection(sg_name)?;
        }
        let (flat_params, param_specs) = split_rich_params(wire.params)?;
        // Validate every declared preset's keys & bounds upfront!
        validate_presets_map(&wire.presets, &flat_params, &param_specs)?;
        let has_templates = !flat_params.is_empty()
            || wire.nodes.values().any(value_uses_param_syntax)
            || wire.output.as_ref().is_some_and(value_uses_param_syntax);
        let (nodes, output) =
            resolve_nodes_and_output_with_params(&wire.nodes, wire.output.as_ref(), &flat_params)?;
        Ok(Self {
            meta: wire.meta,
            default_params: flat_params.clone(),
            params: flat_params,
            param_specs,
            presets: wire.presets,
            subgraphs: wire.subgraphs,
            nodes,
            output,
            inspection: wire.inspection,
            base_dir: None,
            sandbox_root: None,
            is_expanded: false,
            for_each_scopes: BTreeMap::new(),
            raw_nodes: has_templates.then_some(wire.nodes),
            raw_output: if has_templates { wire.output } else { None },
        })
    }

    pub fn from_toml_str(src: &str) -> Result<Self, DagError> {
        let wire: GraphIrWire = toml::from_str(src)?;
        Self::from_wire(wire)
    }

    pub fn from_json_str(src: &str) -> Result<Self, DagError> {
        let wire: GraphIrWire = serde_json::from_str(src)?;
        Self::from_wire(wire)
    }

    /// Auto-detects JSON (starts with `{`) vs TOML and parses the Graph IR.
    pub fn parse_auto(src: &str) -> Result<Self, DagError> {
        if src.trim_start().starts_with('{') {
            Self::from_json_str(src)
        } else {
            Self::from_toml_str(src)
        }
    }

    /// Reads a `.toml` or `.json` Graph IR from disk and records its parent directory for relative `subgraph` paths.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, DagError> {
        let p = path.as_ref();
        let src = read_bounded_graph_file(p)?;
        let mut ir = Self::parse_auto(&src)?;
        ir.base_dir = p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(Path::to_path_buf);
        Ok(ir)
    }

    pub fn with_base_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.base_dir = Some(dir.into());
        self
    }

    pub fn set_sandbox_root(&mut self, root: impl Into<PathBuf>) {
        self.sandbox_root = Some(root.into());
    }

    /// Returns a resolved [`GraphIr`] with top-level `[params]` overridden by `overrides`.
    /// Rejects undeclared parameter keys with a list of declared `[params]` and nearest-match hint.
    pub fn with_params<'a>(
        &'a self,
        overrides: &BTreeMap<String, Value>,
    ) -> Result<Cow<'a, GraphIr>, DagError> {
        if overrides.is_empty() {
            return Ok(Cow::Borrowed(self));
        }
        let mut cloned = self.clone();
        cloned.set_params(overrides)?;
        Ok(Cow::Owned(cloned))
    }

    /// Mutates declared top-level `[params]` in place and re-resolves concrete node definitions.
    /// Validates overrides against any declared `[params.<name>]` `min`/`max`/`choices` constraints.
    pub fn set_params(&mut self, overrides: &BTreeMap<String, Value>) -> Result<(), DagError> {
        self.set_params_with_bounds(overrides, true)
    }

    /// Returns the original declared default values of all top-level `[params]`.
    pub fn default_params(&self) -> &BTreeMap<String, Value> {
        &self.default_params
    }

    /// Resets top-level `[params]` back to their originally declared default values and re-resolves nodes.
    pub fn reset_params_to_defaults(&mut self) -> Result<(), DagError> {
        if self.default_params.is_empty() || self.params == self.default_params {
            return Ok(());
        }
        let defaults = self.default_params.clone();
        self.set_params_with_bounds(&defaults, false)
    }

    /// Mutates declared top-level `[params]` in place, optionally bypassing `min`/`max`/`choices` checks.
    /// Atomic: if template resolution fails, `self.params` and `self.nodes` remain unchanged.
    pub fn set_params_with_bounds(
        &mut self,
        overrides: &BTreeMap<String, Value>,
        enforce_bounds: bool,
    ) -> Result<(), DagError> {
        if overrides.is_empty() {
            return Ok(());
        }
        let declared: Vec<&str> = self.params.keys().map(String::as_str).collect();
        for (k, v) in overrides {
            if !self.params.contains_key(k) {
                return Err(DagError::Param(format_missing_key(
                    "declared top-level [params] key",
                    k,
                    &declared,
                )));
            }
            if enforce_bounds && let Some(spec) = self.param_specs.get(k) {
                spec.validate_value(k, v)?;
            }
        }
        let mut next_params = self.params.clone();
        for (k, v) in overrides {
            next_params.insert(k.clone(), v.clone());
        }

        if let Some(raw_nodes) = &self.raw_nodes {
            let (nodes, resolved_output) = resolve_nodes_and_output_with_params(
                raw_nodes,
                self.raw_output.as_ref(),
                &next_params,
            )?;
            self.nodes = nodes;
            if let Some(out) = resolved_output {
                self.output = Some(out);
            }
        }
        self.params = next_params;
        self.is_expanded = false;
        self.for_each_scopes.clear();
        Ok(())
    }

    /// Applies a named `[presets.<name>]` override set onto this graph.
    pub fn apply_preset(&mut self, preset_name: &str) -> Result<(), DagError> {
        self.apply_preset_with_overrides(preset_name, &BTreeMap::new(), true)
    }

    /// Atomically applies a named `[presets.<name>]` merged with additional `overrides` in a single pass.
    pub fn apply_preset_with_overrides(
        &mut self,
        preset_name: &str,
        overrides: &BTreeMap<String, Value>,
        enforce_bounds: bool,
    ) -> Result<(), DagError> {
        let Some(mut combined) = self.presets.get(preset_name).cloned() else {
            let available: Vec<&str> = self.presets.keys().map(String::as_str).collect();
            return Err(DagError::Param(format_missing_key(
                "preset",
                preset_name,
                &available,
            )));
        };
        for (k, v) in overrides {
            combined.insert(k.clone(), v.clone());
        }
        self.set_params_with_bounds(&combined, enforce_bounds)
    }

    /// Inserts or replaces a node in both concrete `nodes` and the underlying parameterized template (if active).
    pub fn upsert_node_value(
        &mut self,
        name: impl Into<String>,
        raw_node: Value,
    ) -> Result<(), DagError> {
        let name = name.into();
        let mut val = raw_node.clone();
        if !self.params.is_empty() || value_uses_param_syntax(&val) {
            substitute_top_level_params_in_value(&mut val, &self.params, &name)?;
            let raw_map = self.raw_nodes.get_or_insert_with(|| {
                self.nodes
                    .iter()
                    .map(|(k, v)| (k.clone(), serde_json::to_value(v).unwrap_or(Value::Null)))
                    .collect()
            });
            raw_map.insert(name.clone(), raw_node);
        } else if let Some(raw_map) = &mut self.raw_nodes {
            raw_map.insert(name.clone(), raw_node);
        }

        let node_def = parse_node_def_with_hints(&name, val)?;
        self.nodes.insert(name, node_def);
        self.is_expanded = false;
        self.for_each_scopes.clear();
        Ok(())
    }

    /// Renames an existing node and automatically rewires all downstream `inputs` and `[output].target`.
    pub fn rename_node(
        &mut self,
        old_name: &str,
        new_name: impl Into<String>,
    ) -> Result<(), DagError> {
        let new_name = new_name.into();
        if new_name.trim().is_empty() {
            return Err(DagError::Param(
                "new node name must not be empty".to_string(),
            ));
        }
        if !self.nodes.contains_key(old_name) {
            let available: Vec<&str> = self.nodes.keys().map(String::as_str).collect();
            return Err(DagError::UnknownTargetNode(format_missing_key(
                "node", old_name, &available,
            )));
        }
        if old_name == new_name {
            return Ok(());
        }
        if self.nodes.contains_key(&new_name) {
            return Err(DagError::Param(format!(
                "cannot rename '{old_name}' to '{new_name}': destination node already exists"
            )));
        }

        if let Some(def) = self.nodes.remove(old_name) {
            self.nodes.insert(new_name.clone(), def);
        }
        for def in self.nodes.values_mut() {
            for inp in &mut def.inputs {
                if inp == old_name {
                    *inp = new_name.clone();
                }
            }
        }
        if let Some(out) = &mut self.output
            && out.target == old_name
        {
            out.target = new_name.clone();
        }

        if let Some(raw_map) = &mut self.raw_nodes {
            if let Some(raw_def) = raw_map.remove(old_name) {
                raw_map.insert(new_name.clone(), raw_def);
            }
            for raw_def in raw_map.values_mut() {
                if let Some(inputs_arr) = raw_def
                    .as_object_mut()
                    .and_then(|o| o.get_mut("inputs"))
                    .and_then(Value::as_array_mut)
                {
                    for el in inputs_arr {
                        if el.as_str() == Some(old_name) {
                            *el = Value::String(new_name.clone());
                        }
                    }
                }
            }
        }
        if let Some(raw_out) = &mut self.raw_output
            && let Some(t) = raw_out.as_object_mut().and_then(|o| o.get_mut("target"))
            && t.as_str() == Some(old_name)
        {
            *t = Value::String(new_name);
        }
        Ok(())
    }

    /// Removes a node from both concrete `nodes` and the underlying parameterized template.
    pub fn remove_node(&mut self, name: &str) -> bool {
        if let Some(raw_map) = &mut self.raw_nodes {
            raw_map.remove(name);
        }
        self.nodes.remove(name).is_some()
    }

    /// Updates `[output]` in both concrete `output` and template `raw_output`.
    pub fn set_output_spec(&mut self, out: OutputSpec) {
        if let Ok(raw_val) = serde_json::to_value(&out) {
            let uses_params = value_uses_param_syntax(&raw_val);
            if self.raw_output.is_some() || self.raw_nodes.is_some() || uses_params {
                if uses_params && self.raw_nodes.is_none() {
                    self.raw_nodes = Some(
                        self.nodes
                            .iter()
                            .map(|(k, v)| {
                                (k.clone(), serde_json::to_value(v).unwrap_or(Value::Null))
                            })
                            .collect(),
                    );
                }
                self.raw_output = Some(raw_val.clone());
            }
            if uses_params && !self.params.is_empty() {
                let mut resolved_val = raw_val;
                if substitute_top_level_params_in_value(&mut resolved_val, &self.params, "output")
                    .is_ok()
                    && let Ok(resolved_out) = serde_json::from_value::<OutputSpec>(resolved_val)
                {
                    self.output = Some(resolved_out);
                    return;
                }
            }
        }
        self.output = Some(out);
    }

    pub fn has_subgraph_calls(&self) -> bool {
        self.nodes
            .values()
            .any(|n| matches!(n.params, OperatorParams::Subgraph(_)))
    }

    /// Recursively expands all `op = "subgraph"` macro calls into flat namespaced SSA nodes
    /// (`<call_node>__<inner_node>`, with the subgraph's output node bound directly to `<call_node>`),
    /// enabling granular per-inner-node content-addressed caching across incremental parameter tweaks.
    pub fn expand_subgraphs(&self) -> Result<Cow<'_, GraphIr>, DagError> {
        if self.is_expanded {
            return Ok(Cow::Borrowed(self));
        }
        let needs_import_resolve = (self.base_dir.is_some() || self.sandbox_root.is_some())
            && self.nodes.values().any(|n| {
                matches!(
                    n.params,
                    OperatorParams::ImportGlb(_)
                        | OperatorParams::ImportObj(_)
                        | OperatorParams::ForEach(_)
                )
            });
        if !self.has_subgraph_calls() && !needs_import_resolve {
            return Ok(Cow::Borrowed(self));
        }

        let mut expanded_nodes = BTreeMap::new();
        let mut expanded_fe_scopes = BTreeMap::new();
        let mut expansion_steps = 0usize;
        let ctx = ExpandCtx {
            inline_subgraphs: &self.subgraphs,
            base_dir: self.base_dir.as_deref(),
            sandbox_root: self.sandbox_root.as_deref(),
        };
        for (node_name, node_def) in &self.nodes {
            expand_node_into(
                node_name,
                node_name,
                node_def,
                &ctx,
                0,
                &mut expansion_steps,
                &mut Vec::new(),
                &mut expanded_nodes,
                &mut expanded_fe_scopes,
            )?;
        }

        Ok(Cow::Owned(GraphIr {
            meta: self.meta.clone(),
            params: self.params.clone(),
            default_params: self.default_params.clone(),
            param_specs: self.param_specs.clone(),
            presets: self.presets.clone(),
            subgraphs: self.subgraphs.clone(),
            nodes: expanded_nodes,
            output: self.output.clone(),
            inspection: self.inspection.clone(),
            base_dir: self.base_dir.clone(),
            sandbox_root: self.sandbox_root.clone(),
            is_expanded: true,
            for_each_scopes: expanded_fe_scopes,
            raw_nodes: None,
            raw_output: None,
        }))
    }

    /// Resolves and validates the target subgraph for a `for_each` node ONCE prior to iterating over
    /// pieces (eliminating per-piece disk I/O + TOCTOU races and validating even 0-piece inputs).
    pub(crate) fn resolve_for_each_target(
        &self,
        call_node: &str,
        params: &ForEachParams,
    ) -> Result<ResolvedForEachTarget, DagError> {
        let scope = self.for_each_scopes.get(call_node);
        let scope_subgraphs = scope
            .map(|s| &s.inline_subgraphs)
            .unwrap_or(&self.subgraphs);
        let scope_base_dir = scope
            .map(|s| s.base_dir.as_deref())
            .unwrap_or(self.base_dir.as_deref());

        // When `self.is_expanded` is true, `expand_node_into` has already resolved `params.path`
        // relative to `scope_base_dir` (and sandbox-canonicalized if sandboxed). Passing `None`
        // prevents double-joining relative `base_dir` (e.g. `subdir/subdir/panel.toml`).
        let path_resolve_base = if self.is_expanded && params.path.is_some() {
            None
        } else {
            scope_base_dir
        };

        let base_call = SubgraphParams {
            path: params.path.clone(),
            subgraph: params.subgraph.clone(),
            args: params.args.clone(),
        };
        let (sub_def, sub_id, next_dir) = resolve_subgraph_def(
            call_node,
            &base_call,
            scope_subgraphs,
            path_resolve_base,
            self.sandbox_root.as_deref(),
        )?;

        let (declared_params, param_specs) = split_rich_params(sub_def.params.clone())?;
        for (arg_k, arg_v) in &params.args {
            if !declared_params.contains_key(arg_k) {
                let valid: Vec<&str> = declared_params.keys().map(String::as_str).collect();
                return Err(DagError::Subgraph {
                    node: call_node.to_string(),
                    message: format!(
                        "unknown argument '{arg_k}' passed to subgraph '{sub_id}' (declared params: {valid:?})"
                    ),
                });
            }
            if let Some(spec) = param_specs.get(arg_k) {
                spec.validate_value(arg_k, arg_v)?;
            }
        }

        Ok(ResolvedForEachTarget {
            sub_def,
            sub_id,
            next_dir,
            scope_subgraphs: scope_subgraphs.clone(),
            scope_base_dir: scope_base_dir.map(Path::to_path_buf),
            declared_params,
        })
    }

    /// Instantiates a single concrete expanded `GraphIr` for one iteration of a `for_each` node
    /// from an already-resolved [`ResolvedForEachTarget`], binding `placeholder_inputs` (`__fe_in_0`, ...)
    /// and preserving module-local `[subgraphs.*]` and `next_dir`.
    pub(crate) fn instantiate_for_each_iteration_from_resolved(
        &self,
        resolved: &ResolvedForEachTarget,
        explicit_args: &BTreeMap<String, Value>,
        placeholder_inputs: &[String],
        auto_piece_params: &BTreeMap<String, Value>,
    ) -> Result<GraphIr, DagError> {
        let mut merged_args = explicit_args.clone();
        for (k, v) in auto_piece_params {
            if resolved.declared_params.contains_key(k) && !merged_args.contains_key(k) {
                merged_args.insert(k.clone(), v.clone());
            }
        }

        let target_name = "__fe_out";
        let mut expanded_nodes = BTreeMap::new();
        let mut expanded_fe_scopes = BTreeMap::new();
        let mut expansion_steps = 0usize;
        let effective_base_dir = resolved
            .next_dir
            .as_deref()
            .or(resolved.scope_base_dir.as_deref());

        let mut child_subgraphs = resolved.scope_subgraphs.clone();
        for (k, v) in &resolved.sub_def.subgraphs {
            child_subgraphs.insert(k.clone(), v.clone());
        }

        expand_resolved_subgraph_into(
            target_name,
            target_name,
            placeholder_inputs,
            &merged_args,
            &resolved.sub_def,
            &resolved.sub_id,
            &child_subgraphs,
            effective_base_dir,
            self.sandbox_root.as_deref(),
            0,
            &mut expansion_steps,
            &mut Vec::new(),
            &mut expanded_nodes,
            &mut expanded_fe_scopes,
        )?;

        Ok(GraphIr {
            meta: None,
            params: BTreeMap::new(),
            default_params: BTreeMap::new(),
            param_specs: BTreeMap::new(),
            presets: BTreeMap::new(),
            subgraphs: child_subgraphs,
            nodes: expanded_nodes,
            output: Some(OutputSpec {
                target: target_name.to_string(),
                assertions: Vec::new(),
                extras: None,
            }),
            inspection: None,
            base_dir: effective_base_dir.map(Path::to_path_buf),
            sandbox_root: self.sandbox_root.clone(),
            is_expanded: true,
            for_each_scopes: expanded_fe_scopes,
            raw_nodes: None,
            raw_output: None,
        })
    }

    /// Validates all node references and returns a deterministic topological ordering of all nodes.
    pub fn topological_order(&self) -> Result<Vec<String>, DagError> {
        if self.nodes.is_empty() {
            return Err(DagError::EmptyGraph);
        }

        let available: Vec<&str> = self.nodes.keys().map(String::as_str).collect();
        for (name, def) in &self.nodes {
            for inp in &def.inputs {
                if !self.nodes.contains_key(inp) {
                    return Err(DagError::UnknownInputNode {
                        node: name.clone(),
                        missing_input: format_missing_key("input node", inp, &available),
                    });
                }
            }
        }

        if let Some(out) = &self.output
            && !self.nodes.contains_key(&out.target)
        {
            return Err(DagError::UnknownTargetNode(format_missing_key(
                "target node",
                &out.target,
                &available,
            )));
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum VisitState {
            Visiting,
            Visited,
        }
        enum TopoStep<'a> {
            Enter(&'a str),
            Exit(&'a str),
        }

        let mut state: BTreeMap<&str, VisitState> = BTreeMap::new();
        let mut active_path: Vec<&str> = Vec::new();
        let mut order: Vec<String> = Vec::with_capacity(self.nodes.len());
        let mut dfs_stack: Vec<TopoStep<'_>> = Vec::new();

        for name in self.nodes.keys().rev() {
            dfs_stack.push(TopoStep::Enter(name.as_str()));
        }

        while let Some(step) = dfs_stack.pop() {
            match step {
                TopoStep::Exit(node) => {
                    active_path.pop();
                    state.insert(node, VisitState::Visited);
                    order.push(node.to_string());
                }
                TopoStep::Enter(node) => match state.get(node).copied() {
                    Some(VisitState::Visited) => {}
                    Some(VisitState::Visiting) => {
                        let pos = active_path.iter().position(|&n| n == node).unwrap_or(0);
                        let mut cycle: Vec<&str> = active_path[pos..].to_vec();
                        cycle.push(node);
                        return Err(DagError::CycleDetected(cycle.join(" -> ")));
                    }
                    None => {
                        state.insert(node, VisitState::Visiting);
                        active_path.push(node);
                        dfs_stack.push(TopoStep::Exit(node));
                        let def = &self.nodes[node];
                        for inp in def.inputs.iter().rev() {
                            dfs_stack.push(TopoStep::Enter(inp.as_str()));
                        }
                    }
                },
            }
        }

        Ok(order)
    }

    /// Returns the minimal ancestor subgraph in topological order required to evaluate `target`.
    pub fn ancestor_topological_order(&self, target: &str) -> Result<Vec<String>, DagError> {
        let full = self.topological_order()?;
        if !self.nodes.contains_key(target) {
            let available: Vec<&str> = self.nodes.keys().map(String::as_str).collect();
            return Err(DagError::UnknownTargetNode(format_missing_key(
                "target node",
                target,
                &available,
            )));
        }

        let mut needed: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        let mut work = vec![target];
        while let Some(curr) = work.pop() {
            if needed.insert(curr) {
                for inp in &self.nodes[curr].inputs {
                    work.push(inp.as_str());
                }
            }
        }

        Ok(full
            .into_iter()
            .filter(|n| needed.contains(n.as_str()))
            .collect())
    }
}

fn normalize_lexical_path(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Prefix(pre) => out.push(pre.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !out.has_root() {
                    out.push("..");
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

fn join_within_sandbox_lexical(anchor: &Path, rel: &Path, canon_root: &Path) -> Option<PathBuf> {
    let mut curr = anchor.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => curr.push(seg),
            Component::ParentDir => {
                if curr == canon_root || !curr.starts_with(canon_root) {
                    return None;
                }
                if !curr.pop() || !curr.starts_with(canon_root) {
                    return None;
                }
            }
            Component::Prefix(_) | Component::RootDir => return None,
        }
    }
    curr.starts_with(canon_root).then_some(curr)
}

pub(crate) fn resolve_existing_file_with_sandbox(
    raw_path: &str,
    base_dir: Option<&Path>,
    sandbox_root: Option<&Path>,
    node_ctx: &str,
    allowed_exts: &[&str],
) -> Result<PathBuf, DagError> {
    if raw_path.trim().is_empty() || raw_path.contains('\0') {
        return Err(DagError::Subgraph {
            node: node_ctx.to_string(),
            message: "invalid empty or NUL-containing file path".to_string(),
        });
    }
    let candidate = Path::new(raw_path);
    let Some(root) = sandbox_root else {
        let resolved = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else if let Some(dir) = base_dir {
            dir.join(candidate)
        } else {
            candidate.to_path_buf()
        };
        return Ok(resolved);
    };

    let canon_root = fs::canonicalize(root).map_err(|source| DagError::Io {
        path: root.to_path_buf(),
        source,
    })?;
    let lex_root = normalize_lexical_path(root);

    let resolved = if candidate.is_absolute() {
        let lex_cand = normalize_lexical_path(candidate);
        if !lex_cand.starts_with(&canon_root) && !lex_cand.starts_with(&lex_root) {
            return Err(DagError::Subgraph {
                node: node_ctx.to_string(),
                message: format!("path '{}' escapes sandbox root", candidate.display()),
            });
        }
        lex_cand
    } else if let Some(dir) = base_dir {
        let canon_dir = fs::canonicalize(dir).map_err(|source| DagError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        if !canon_dir.starts_with(&canon_root) {
            return Err(DagError::Subgraph {
                node: node_ctx.to_string(),
                message: "base directory escapes sandbox root".to_string(),
            });
        }
        let Some(from_dir) = join_within_sandbox_lexical(&canon_dir, candidate, &canon_root) else {
            return Err(DagError::Subgraph {
                node: node_ctx.to_string(),
                message: format!("path '{}' escapes sandbox root", candidate.display()),
            });
        };
        if from_dir.exists() {
            from_dir
        } else if let Some(from_root) =
            join_within_sandbox_lexical(&canon_root, candidate, &canon_root)
        {
            from_root
        } else {
            from_dir
        }
    } else {
        let Some(from_root) = join_within_sandbox_lexical(&canon_root, candidate, &canon_root)
        else {
            return Err(DagError::Subgraph {
                node: node_ctx.to_string(),
                message: format!("path '{}' escapes sandbox root", candidate.display()),
            });
        };
        from_root
    };

    let canon_file = fs::canonicalize(&resolved).map_err(|source| DagError::Io {
        path: candidate.to_path_buf(),
        source,
    })?;
    if !canon_file.starts_with(&canon_root) {
        return Err(DagError::Subgraph {
            node: node_ctx.to_string(),
            message: format!("path '{}' escapes sandbox root", candidate.display()),
        });
    }
    let meta = fs::metadata(&canon_file).map_err(|source| DagError::Io {
        path: candidate.to_path_buf(),
        source,
    })?;
    if !meta.is_file() {
        return Err(DagError::Subgraph {
            node: node_ctx.to_string(),
            message: format!("path '{}' is not a regular file", candidate.display()),
        });
    }
    if !allowed_exts.is_empty() {
        let ok_ext = canon_file
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| allowed_exts.iter().any(|a| ext.eq_ignore_ascii_case(a)));
        if !ok_ext {
            return Err(DagError::Subgraph {
                node: node_ctx.to_string(),
                message: format!(
                    "file extension not allowed in sandbox (expected {:?})",
                    allowed_exts
                ),
            });
        }
    }
    Ok(canon_file)
}

#[derive(Clone, Copy)]
struct ExpandCtx<'a> {
    inline_subgraphs: &'a BTreeMap<String, SubgraphDef>,
    base_dir: Option<&'a Path>,
    sandbox_root: Option<&'a Path>,
}

#[allow(clippy::too_many_arguments)]
fn expand_node_into(
    output_name: &str,
    ns_prefix: &str,
    node_def: &NodeDef,
    ctx: &ExpandCtx<'_>,
    depth: usize,
    expansion_steps: &mut usize,
    active_stack: &mut Vec<String>,
    out_nodes: &mut BTreeMap<String, NodeDef>,
    out_fe_scopes: &mut BTreeMap<String, ForEachScope>,
) -> Result<(), DagError> {
    let ExpandCtx {
        inline_subgraphs,
        base_dir,
        sandbox_root,
    } = *ctx;
    const MAX_EXPANDED_NODES: usize = 20_000;
    const MAX_EXPANSION_STEPS: usize = 40_000;
    *expansion_steps = expansion_steps.saturating_add(1);
    if *expansion_steps > MAX_EXPANSION_STEPS || out_nodes.len() >= MAX_EXPANDED_NODES {
        return Err(DagError::Subgraph {
            node: output_name.to_string(),
            message: format!(
                "expanded graph exceeds maximum node count limit ({MAX_EXPANDED_NODES})"
            ),
        });
    }
    let OperatorParams::Subgraph(call) = &node_def.params else {
        let mut resolved_def = node_def.clone();
        if let OperatorParams::ImportGlb(ref mut glb) = resolved_def.params {
            if sandbox_root.is_some() {
                let safe_path = resolve_existing_file_with_sandbox(
                    &glb.path,
                    base_dir,
                    sandbox_root,
                    output_name,
                    &["glb", "gltf"],
                )?;
                glb.path = safe_path.to_string_lossy().into_owned();
            } else if let Some(dir) = base_dir
                && Path::new(&glb.path).is_relative()
            {
                glb.path = dir.join(&glb.path).to_string_lossy().into_owned();
            }
        } else if let OperatorParams::ImportObj(ref mut obj) = resolved_def.params {
            if sandbox_root.is_some() {
                let safe_path = resolve_existing_file_with_sandbox(
                    &obj.path,
                    base_dir,
                    sandbox_root,
                    output_name,
                    &["obj"],
                )?;
                obj.path = safe_path.to_string_lossy().into_owned();
            } else if let Some(dir) = base_dir
                && Path::new(&obj.path).is_relative()
            {
                obj.path = dir.join(&obj.path).to_string_lossy().into_owned();
            }
        } else if let OperatorParams::ForEach(ref mut fe) = resolved_def.params {
            if let Some(ref raw_path) = fe.path {
                if sandbox_root.is_some() {
                    let safe_path = resolve_existing_file_with_sandbox(
                        raw_path,
                        base_dir,
                        sandbox_root,
                        output_name,
                        &["toml", "json"],
                    )?;
                    fe.path = Some(safe_path.to_string_lossy().into_owned());
                } else if let Some(dir) = base_dir
                    && Path::new(raw_path).is_relative()
                {
                    fe.path = Some(dir.join(raw_path).to_string_lossy().into_owned());
                }
            }
            out_fe_scopes.insert(
                output_name.to_string(),
                ForEachScope {
                    inline_subgraphs: inline_subgraphs.clone(),
                    base_dir: base_dir.map(Path::to_path_buf),
                },
            );
        }
        if out_nodes.contains_key(output_name) {
            return Err(DagError::Subgraph {
                node: output_name.to_string(),
                message: format!(
                    "expanded node name collision on '{output_name}' (avoid conflicting '__' subgraph prefixes)"
                ),
            });
        }
        out_nodes.insert(output_name.to_string(), resolved_def);
        return Ok(());
    };

    if depth >= MAX_SUBGRAPH_DEPTH {
        return Err(DagError::Subgraph {
            node: output_name.to_string(),
            message: format!("exceeded maximum subgraph nesting depth ({MAX_SUBGRAPH_DEPTH})"),
        });
    }

    let (sub_def, sub_id, next_base_dir) =
        resolve_subgraph_def(output_name, call, inline_subgraphs, base_dir, sandbox_root)?;

    // Combine parent inline subgraphs with any module-local inline subgraphs
    let mut child_subgraphs = inline_subgraphs.clone();
    for (k, v) in &sub_def.subgraphs {
        child_subgraphs.insert(k.clone(), v.clone());
    }

    expand_resolved_subgraph_into(
        output_name,
        ns_prefix,
        &node_def.inputs,
        &call.args,
        &sub_def,
        &sub_id,
        &child_subgraphs,
        next_base_dir.as_deref().or(base_dir),
        sandbox_root,
        depth,
        expansion_steps,
        active_stack,
        out_nodes,
        out_fe_scopes,
    )
}

#[allow(clippy::too_many_arguments)]
fn expand_resolved_subgraph_into(
    output_name: &str,
    ns_prefix: &str,
    caller_inputs: &[String],
    call_args: &BTreeMap<String, Value>,
    sub_def: &SubgraphDef,
    sub_id: &str,
    child_subgraphs: &BTreeMap<String, SubgraphDef>,
    effective_base_dir: Option<&Path>,
    sandbox_root: Option<&Path>,
    depth: usize,
    expansion_steps: &mut usize,
    active_stack: &mut Vec<String>,
    out_nodes: &mut BTreeMap<String, NodeDef>,
    out_fe_scopes: &mut BTreeMap<String, ForEachScope>,
) -> Result<(), DagError> {
    if active_stack.iter().any(|s| s == sub_id) {
        let mut chain = active_stack.clone();
        chain.push(sub_id.to_string());
        return Err(DagError::Subgraph {
            node: output_name.to_string(),
            message: format!("recursive subgraph cycle detected: {}", chain.join(" -> ")),
        });
    }

    if sub_def.nodes.is_empty() {
        return Err(DagError::Subgraph {
            node: output_name.to_string(),
            message: format!("subgraph '{sub_id}' contains no nodes"),
        });
    }
    if !sub_def.nodes.contains_key(&sub_def.output.target) {
        return Err(DagError::Subgraph {
            node: output_name.to_string(),
            message: format!(
                "subgraph '{sub_id}' output target '{}' does not exist in its nodes",
                sub_def.output.target
            ),
        });
    }

    // Validate input ports count & build port lookup map
    let mut port_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(ports) = &sub_def.input_ports {
        if caller_inputs.len() != ports.len() {
            return Err(DagError::Subgraph {
                node: output_name.to_string(),
                message: format!(
                    "subgraph '{sub_id}' expects {} input(s) {:?}, got {}",
                    ports.len(),
                    ports,
                    caller_inputs.len()
                ),
            });
        }
        for (idx, pname) in ports.iter().enumerate() {
            let clean = pname.trim_start_matches('$');
            port_map.insert(clean.to_string(), caller_inputs[idx].clone());
            port_map.insert(idx.to_string(), caller_inputs[idx].clone());
        }
    } else {
        for (idx, caller_inp) in caller_inputs.iter().enumerate() {
            port_map.insert(idx.to_string(), caller_inp.clone());
        }
        if caller_inputs.len() == 1 {
            port_map.insert("in".to_string(), caller_inputs[0].clone());
        }
    }

    // Merge declared default params (flattening rich `{ default, min, max, ... }` specs if present)
    // with caller's overrides (strictly rejecting undeclared arg names!)
    let (mut effective_params, sub_specs) = split_rich_params(sub_def.params.clone())?;
    for (arg_k, arg_v) in call_args {
        if !effective_params.contains_key(arg_k) {
            let valid: Vec<&str> = effective_params.keys().map(String::as_str).collect();
            return Err(DagError::Subgraph {
                node: output_name.to_string(),
                message: format!(
                    "unknown argument '{arg_k}' passed to subgraph '{sub_id}' (declared params: {valid:?})"
                ),
            });
        }
        if let Some(spec) = sub_specs.get(arg_k) {
            spec.validate_value(arg_k, arg_v)?;
        }
        effective_params.insert(arg_k.clone(), arg_v.clone());
    }

    let target_inner = sub_def.output.target.as_str();
    let map_inner_output_name = |inner: &str| -> String {
        if inner == target_inner {
            output_name.to_string()
        } else {
            format!("{ns_prefix}__{inner}")
        }
    };

    active_stack.push(sub_id.to_string());

    for (inner_name, raw_node_val) in &sub_def.nodes {
        let expanded_name = map_inner_output_name(inner_name);
        let child_ns_prefix = format!("{ns_prefix}__{inner_name}");
        let mut obj = raw_node_val
            .as_object()
            .cloned()
            .ok_or_else(|| DagError::Subgraph {
                node: expanded_name.clone(),
                message: format!(
                    "inner node '{inner_name}' in subgraph '{sub_id}' must be a table/object"
                ),
            })?;

        // Extract and rewrite `"inputs"` separately so `$in` / `$0` ports never collide with params
        let raw_inputs = obj.remove("inputs");
        let mut rewritten_inputs: Vec<String> = Vec::new();
        if let Some(inp_val) = raw_inputs {
            let arr = inp_val.as_array().ok_or_else(|| DagError::Subgraph {
                node: expanded_name.clone(),
                message: "'inputs' must be an array of strings".to_string(),
            })?;
            for item in arr {
                let s = item.as_str().ok_or_else(|| DagError::Subgraph {
                    node: expanded_name.clone(),
                    message: "'inputs' entries must be strings".to_string(),
                })?;
                if let Some(port_key) = parse_dollar_token(s) {
                    let bound = port_map.get(port_key).ok_or_else(|| DagError::Subgraph {
                        node: expanded_name.clone(),
                        message: format!(
                            "unbound subgraph input port '{s}' in '{sub_id}' (available ports: {:?})",
                            port_map.keys().collect::<Vec<_>>()
                        ),
                    })?;
                    rewritten_inputs.push(bound.clone());
                } else if sub_def.nodes.contains_key(s) {
                    rewritten_inputs.push(map_inner_output_name(s));
                } else {
                    return Err(DagError::Subgraph {
                        node: expanded_name,
                        message: format!(
                            "inner node '{inner_name}' references unknown sibling or port '{s}' in subgraph '{sub_id}'"
                        ),
                    });
                }
            }
        }

        // Substitute `$param` and `${param}` across all parameter fields
        let mut substituted_val = Value::Object(obj);
        substitute_params_in_value(
            &mut substituted_val,
            &effective_params,
            &expanded_name,
            sub_id,
        )?;
        if let Some(map) = substituted_val.as_object_mut() {
            map.insert(
                "inputs".to_string(),
                Value::Array(rewritten_inputs.into_iter().map(Value::String).collect()),
            );
        }

        let concrete_def: NodeDef =
            serde_json::from_value(substituted_val).map_err(|e| DagError::Subgraph {
                node: expanded_name.clone(),
                message: format!(
                    "failed to deserialize expanded node '{inner_name}' in '{sub_id}': {e}"
                ),
            })?;

        let child_ctx = ExpandCtx {
            inline_subgraphs: child_subgraphs,
            base_dir: effective_base_dir,
            sandbox_root,
        };
        expand_node_into(
            &expanded_name,
            &child_ns_prefix,
            &concrete_def,
            &child_ctx,
            depth + 1,
            expansion_steps,
            active_stack,
            out_nodes,
            out_fe_scopes,
        )?;
    }

    active_stack.pop();
    Ok(())
}

fn resolve_subgraph_def(
    call_name: &str,
    call: &SubgraphParams,
    inline_subgraphs: &BTreeMap<String, SubgraphDef>,
    base_dir: Option<&Path>,
    sandbox_root: Option<&Path>,
) -> Result<(SubgraphDef, String, Option<PathBuf>), DagError> {
    match (&call.subgraph, &call.path) {
        (Some(inline_name), None) => {
            let def =
                inline_subgraphs
                    .get(inline_name)
                    .cloned()
                    .ok_or_else(|| DagError::Subgraph {
                        node: call_name.to_string(),
                        message: format!(
                            "inline subgraph '{inline_name}' is not defined in [subgraphs]"
                        ),
                    })?;
            Ok((def, format!("inline:{inline_name}"), None))
        }
        (None, Some(raw_path)) => {
            let resolved = resolve_existing_file_with_sandbox(
                raw_path,
                base_dir,
                sandbox_root,
                call_name,
                &["toml", "json"],
            )?;
            let canonical_id = fs::canonicalize(&resolved)
                .unwrap_or_else(|_| resolved.clone())
                .to_string_lossy()
                .into_owned();
            let src = read_bounded_graph_file(&resolved)?;
            let def = SubgraphDef::parse_auto(&src)?;
            let next_dir = resolved
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .map(Path::to_path_buf);
            Ok((def, format!("file:{canonical_id}"), next_dir))
        }
        (Some(_), Some(_)) => Err(DagError::Subgraph {
            node: call_name.to_string(),
            message: "specify either 'subgraph' (inline) or 'path' (external file), not both"
                .to_string(),
        }),
        (None, None) => Err(DagError::Subgraph {
            node: call_name.to_string(),
            message: "subgraph node requires either 'subgraph = \"<name>\"' or 'path = \"<file>\"'"
                .to_string(),
        }),
    }
}

fn parse_eval_token(s: &str) -> Option<&str> {
    let trimmed = s.trim();
    trimmed
        .strip_prefix("$eval(")
        .and_then(|rest| rest.strip_suffix(')'))
}

fn parse_dollar_token(s: &str) -> Option<&str> {
    if let Some(inner) = s.strip_prefix("${").and_then(|r| r.strip_suffix('}'))
        && !inner.is_empty()
        && inner.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Some(inner);
    }
    if let Some(rest) = s.strip_prefix('$')
        && !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Some(rest);
    }
    None
}

fn format_value_for_string_interp(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

fn substitute_value_params<F, G, E>(
    val: &mut Value,
    params: &BTreeMap<String, Value>,
    on_missing: &F,
    on_overflow: &G,
    on_eval_err: &E,
) -> Result<(), DagError>
where
    F: Fn(&str, bool) -> DagError,
    G: Fn(usize) -> DagError,
    E: Fn(&str, String) -> DagError,
{
    match val {
        Value::String(s) => {
            if let Some(expr_inner) = parse_eval_token(s) {
                let evaluated = polyinvoker_ops::eval_param_expr(expr_inner, params)
                    .map_err(|err| on_eval_err(expr_inner, err.to_string()))?;
                *val = evaluated;
                return Ok(());
            }

            if let Some(exact_key) = parse_dollar_token(s) {
                let replacement = params
                    .get(exact_key)
                    .ok_or_else(|| on_missing(exact_key, false))?;
                *val = replacement.clone();
                return Ok(());
            }

            if s.contains("${") {
                let mut out = String::with_capacity(s.len().min(MAX_INTERPOLATED_STRING_BYTES));
                let mut push_checked = |chunk: &str| -> Result<(), DagError> {
                    if out.len().saturating_add(chunk.len()) > MAX_INTERPOLATED_STRING_BYTES {
                        return Err(on_overflow(MAX_INTERPOLATED_STRING_BYTES));
                    }
                    out.push_str(chunk);
                    Ok(())
                };
                let mut rest = s.as_str();
                while let Some(start) = rest.find("${") {
                    push_checked(&rest[..start])?;
                    let after = &rest[start + 2..];
                    let Some(end) = after.find('}') else {
                        push_checked(&rest[start..])?;
                        rest = "";
                        break;
                    };
                    let var_name = &after[..end];
                    let pval = params
                        .get(var_name)
                        .ok_or_else(|| on_missing(var_name, true))?;
                    if let Value::String(ps) = pval {
                        push_checked(ps)?;
                    } else {
                        let formatted = format_value_for_string_interp(pval);
                        push_checked(&formatted)?;
                    }
                    rest = &after[end + 1..];
                }
                push_checked(rest)?;
                *s = out;
            }
            Ok(())
        }
        Value::Array(arr) => {
            for item in arr {
                substitute_value_params(item, params, on_missing, on_overflow, on_eval_err)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                substitute_value_params(v, params, on_missing, on_overflow, on_eval_err)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn substitute_params_in_value(
    val: &mut Value,
    params: &BTreeMap<String, Value>,
    node_ctx: &str,
    sub_id: &str,
) -> Result<(), DagError> {
    substitute_value_params(
        val,
        params,
        &|missing, is_interp| DagError::Subgraph {
            node: node_ctx.to_string(),
            message: if is_interp {
                format!("undeclared parameter '${{{missing}}}' interpolated in subgraph '{sub_id}'")
            } else {
                format!("undeclared parameter '${missing}' referenced in subgraph '{sub_id}'")
            },
        },
        &|limit| DagError::Subgraph {
            node: node_ctx.to_string(),
            message: format!(
                "interpolated parameter string exceeds maximum size limit ({limit} bytes) in subgraph '{sub_id}'"
            ),
        },
        &|expr, err| DagError::Subgraph {
            node: node_ctx.to_string(),
            message: format!("failed to evaluate $eval({expr}) in subgraph '{sub_id}': {err}"),
        },
    )
}

fn substitute_top_level_params_in_value(
    val: &mut Value,
    params: &BTreeMap<String, Value>,
    ctx_name: &str,
) -> Result<(), DagError> {
    let declared: Vec<&str> = params.keys().map(String::as_str).collect();
    substitute_value_params(
        val,
        params,
        &|missing, is_interp| {
            let kind = if is_interp {
                "interpolated top-level parameter"
            } else {
                "declared top-level parameter"
            };
            DagError::Param(format!(
                "in '{ctx_name}': {}",
                format_missing_key(kind, missing, &declared)
            ))
        },
        &|limit| {
            DagError::Param(format!(
                "in '{ctx_name}': interpolated parameter string exceeds maximum size limit ({limit} bytes)"
            ))
        },
        &|expr, err| {
            DagError::Param(format!(
                "in '{ctx_name}': failed to evaluate $eval({expr}): {err}"
            ))
        },
    )
}
