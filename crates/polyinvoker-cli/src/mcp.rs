use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use glam::Vec3;
use polyinvoker_dag::{DagEngine, GraphIr, OutputSpec};
use polyinvoker_geo::{Aabb, AttributeDomain, AttributeValue, Geometry};
use polyinvoker_inspect::{
    GeoReport, InspectionLevel, InspectionOptions, InspectionProfile, RenderColorMode,
    RenderOptions, RenderViewPreset, build_validation_report, inspect_geometry_with_options,
    render_quad_sheet_png, render_quad_sheet_to_file,
};
use polyinvoker_io::{EngineTarget, GlbExportOptions, export_geometry_with_options};
use polyinvoker_ops::{OperatorParams, list_operators_filtered, operator_schema_for};
use schemars::schema_for;
use serde::Deserialize;
use serde_json::{Value, json};

const MAX_MCP_HEADER_LINE_BYTES: usize = 16 * 1024;
const MAX_MCP_HEADER_LINES: usize = 32;
const MAX_MCP_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_MCP_GRAPH_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_MCP_MESH_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_MCP_SAMPLE_ROWS: usize = 1000;
const MAX_MCP_SESSIONS: usize = 64;
const MAX_MCP_CHECKPOINTS_PER_SESSION: usize = 16;
const MAX_MCP_GRAPH_NODES: usize = 20_000;
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum WireFraming {
    NewlineJson,
    ContentLength,
}

#[derive(Deserialize)]
struct RpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    params: Value,
}

struct SessionEntry {
    ir: GraphIr,
    checkpoints: HashMap<String, GraphIr>,
    last_used_seq: u64,
}

struct ToolCallOutput {
    content: Vec<Value>,
    is_error: bool,
}

impl ToolCallOutput {
    fn ok_text(payload: &Value) -> Result<Self> {
        Ok(Self {
            content: vec![json!({
                "type": "text",
                "text": serde_json::to_string_pretty(payload)?
            })],
            is_error: false,
        })
    }

    fn text_with_format(payload: &Value, is_error: bool, compact: bool) -> Result<Self> {
        let text = if compact {
            serde_json::to_string(payload)?
        } else {
            serde_json::to_string_pretty(payload)?
        };
        Ok(Self {
            content: vec![json!({
                "type": "text",
                "text": text
            })],
            is_error,
        })
    }
}

fn summarize_report_compact(rep: &GeoReport) -> Value {
    let failed_assertions: Vec<_> = rep.assertion_results.iter().filter(|a| !a.passed).collect();
    json!({
        "node": rep.node,
        "content_hash": rep.content_hash,
        "eval_time_ms": rep.eval_time_ms,
        "inspect_time_ms": rep.inspect_time_ms,
        "export_time_ms": rep.export_time_ms,
        "total_eval_time_ms": rep.total_eval_time_ms,
        "hot_nodes": rep.hot_nodes,
        "cache_hit": rep.cache_hit,
        "report_cache_hit": rep.report_cache_hit,
        "inspection": rep.inspection,
        "counts": rep.counts,
        "bounds": rep.bounds,
        "topology_health": rep.topology_health,
        "uv_stats": rep.uv_stats,
        "craft_hints": rep.craft_hints,
        "assertions_passed": rep.assertions_passed,
        "failed_assertions": failed_assertions,
    })
}

fn parse_inspection_options(
    args: &Value,
    base: Option<&InspectionOptions>,
) -> Result<InspectionOptions> {
    let mut opts = base.cloned().unwrap_or_default();
    if let Some(raw_obj) = args.get("inspection") {
        match raw_obj {
            Value::Null => {}
            Value::Object(map) => {
                for (k, v) in map {
                    match k.as_str() {
                        "profile" => {
                            if !v.is_null() {
                                let s = v.as_str().ok_or_else(|| {
                                    anyhow!("'inspection.profile' must be a string")
                                })?;
                                opts.profile = s.parse::<InspectionProfile>()?;
                            }
                        }
                        "level" => {
                            if !v.is_null() {
                                let s = v.as_str().ok_or_else(|| {
                                    anyhow!("'inspection.level' must be a string")
                                })?;
                                opts.level = s.parse::<InspectionLevel>()?;
                            }
                        }
                        "contact_tolerance" => {
                            opts.contact_tolerance = if v.is_null() {
                                None
                            } else {
                                Some(v.as_f64().ok_or_else(|| {
                                    anyhow!("'inspection.contact_tolerance' must be a number")
                                })? as f32)
                            };
                        }
                        "ground_tolerance" => {
                            opts.ground_tolerance = if v.is_null() {
                                None
                            } else {
                                Some(v.as_f64().ok_or_else(|| {
                                    anyhow!("'inspection.ground_tolerance' must be a number")
                                })? as f32)
                            };
                        }
                        "min_triangle_area" => {
                            opts.min_triangle_area = if v.is_null() {
                                None
                            } else {
                                Some(v.as_f64().ok_or_else(|| {
                                    anyhow!("'inspection.min_triangle_area' must be a number")
                                })? as f32)
                            };
                        }
                        "detect_intersections" => {
                            if !v.is_null() {
                                opts.detect_intersections = v.as_bool().ok_or_else(|| {
                                    anyhow!("'inspection.detect_intersections' must be a boolean")
                                })?;
                            }
                        }
                        other => bail!("unknown key '{other}' in 'inspection' options object"),
                    }
                }
            }
            _ => bail!("'inspection' must be a JSON object or null"),
        }
    }
    if let Some(v) = args.get("inspection_profile")
        && !v.is_null()
    {
        let p = v
            .as_str()
            .ok_or_else(|| anyhow!("'inspection_profile' must be a string"))?;
        opts.profile = p.parse::<InspectionProfile>()?;
    }
    if let Some(v) = args.get("inspection_level")
        && !v.is_null()
    {
        let l = v
            .as_str()
            .ok_or_else(|| anyhow!("'inspection_level' must be a string"))?;
        opts.level = l.parse::<InspectionLevel>()?;
    }
    if let Some(v) = args.get("contact_tolerance") {
        opts.contact_tolerance = if v.is_null() {
            None
        } else {
            Some(
                v.as_f64()
                    .ok_or_else(|| anyhow!("'contact_tolerance' must be a number"))?
                    as f32,
            )
        };
    }
    if let Some(v) = args.get("ground_tolerance") {
        opts.ground_tolerance = if v.is_null() {
            None
        } else {
            Some(
                v.as_f64()
                    .ok_or_else(|| anyhow!("'ground_tolerance' must be a number"))?
                    as f32,
            )
        };
    }
    if let Some(v) = args.get("min_triangle_area") {
        opts.min_triangle_area = if v.is_null() {
            None
        } else {
            Some(
                v.as_f64()
                    .ok_or_else(|| anyhow!("'min_triangle_area' must be a number"))?
                    as f32,
            )
        };
    }
    if let Some(v) = args.get("detect_intersections")
        && !v.is_null()
    {
        opts.detect_intersections = v
            .as_bool()
            .ok_or_else(|| anyhow!("'detect_intersections' must be a boolean"))?;
    }
    opts.validate()?;
    Ok(opts)
}

fn apply_single_patch_step(ir: &mut GraphIr, graph_id: &str, step: &Value) -> Result<()> {
    let action = step
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("upsert");

    match action {
        "upsert" => {
            let node_name = step
                .get("node")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("patch_node 'upsert' requires 'node' name"))?;
            let raw_def = step.get("node_def").ok_or_else(|| {
                anyhow!("patch_node 'upsert' requires 'node_def' (JSON object or TOML string)")
            })?;
            let raw_val: Value = if let Some(toml_s) = raw_def.as_str() {
                if toml_s.trim_start().starts_with('{') {
                    serde_json::from_str(toml_s)?
                } else {
                    toml::from_str(toml_s)?
                }
            } else {
                raw_def.clone()
            };
            ir.upsert_node_value(node_name.to_string(), raw_val)?;
        }
        "remove" => {
            let node_name = step
                .get("node")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("patch_node 'remove' requires 'node' name"))?;
            if !ir.remove_node(node_name) {
                bail!("node '{node_name}' does not exist in graph '{graph_id}'");
            }
        }
        "rename" => {
            let from = step
                .get("from")
                .or_else(|| step.get("node"))
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("patch_node 'rename' requires 'from' (or 'node')"))?;
            let to = step
                .get("to")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("patch_node 'rename' requires 'to'"))?;
            ir.rename_node(from, to)?;
        }
        "set_output" => {
            if step.get("output").is_none() {
                bail!("patch_node 'set_output' requires 'output' object");
            }
        }
        "set_params" => {
            if step.get("params").is_none() {
                bail!("patch_node 'set_params' requires 'params' object");
            }
        }
        "batch" => {
            let patches = step
                .get("patches")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("patch_node 'batch' requires 'patches' array"))?;
            if patches.len() > 512 {
                bail!("patch_node 'batch' exceeds maximum step count (512)");
            }
            for sub in patches {
                apply_single_patch_step(ir, graph_id, sub)?;
            }
            return Ok(());
        }
        other => bail!(
            "unknown patch_node action '{other}' (expected 'upsert', 'remove', 'rename', 'set_output', 'set_params', or 'batch')"
        ),
    }

    let param_overrides = McpServer::extract_param_overrides(step)?;
    if !param_overrides.is_empty() {
        ir.set_params(&param_overrides)?;
    }

    if let Some(out_val) = step.get("output") {
        let out_spec: OutputSpec = serde_json::from_value(out_val.clone())?;
        ir.set_output_spec(out_spec);
    }

    Ok(())
}

pub struct McpServer {
    engine: DagEngine,
    sessions: HashMap<String, SessionEntry>,
    session_seq: u64,
    workspace_root: PathBuf,
}

impl Default for McpServer {
    fn default() -> Self {
        Self::new()
    }
}

impl McpServer {
    pub fn new() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let root = fs::canonicalize(&cwd).unwrap_or(cwd);
        Self {
            engine: DagEngine::new(),
            sessions: HashMap::new(),
            session_seq: 0,
            workspace_root: root,
        }
    }

    pub fn with_root(root: impl AsRef<Path>) -> Result<Self> {
        let canon = fs::canonicalize(root.as_ref())
            .with_context(|| format!("invalid MCP workspace root '{}'", root.as_ref().display()))?;
        if !canon.is_dir() {
            bail!(
                "MCP workspace root '{}' is not a directory",
                canon.display()
            );
        }
        Ok(Self {
            engine: DagEngine::new(),
            sessions: HashMap::new(),
            session_seq: 0,
            workspace_root: canon,
        })
    }

    fn store_session(
        &mut self,
        graph_id: String,
        ir: GraphIr,
        clear_checkpoints: bool,
    ) -> Result<()> {
        if ir.nodes.len() > MAX_MCP_GRAPH_NODES {
            bail!(
                "graph '{}' has {} nodes, exceeding MCP session node budget ({MAX_MCP_GRAPH_NODES})",
                graph_id,
                ir.nodes.len()
            );
        }
        self.session_seq = self.session_seq.saturating_add(1);
        let seq = self.session_seq;
        if let Some(existing) = self.sessions.get_mut(&graph_id) {
            existing.ir = ir;
            if clear_checkpoints {
                existing.checkpoints.clear();
            }
            existing.last_used_seq = seq;
        } else {
            if self.sessions.len() >= MAX_MCP_SESSIONS
                && let Some(evict_id) = self
                    .sessions
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_seq)
                    .map(|(k, _)| k.clone())
            {
                self.sessions.remove(&evict_id);
            }
            self.sessions.insert(
                graph_id,
                SessionEntry {
                    ir,
                    checkpoints: HashMap::new(),
                    last_used_seq: seq,
                },
            );
        }
        Ok(())
    }

    fn save_checkpoint(&mut self, graph_id: &str, label: &str) -> Result<usize> {
        let entry = self.sessions.get_mut(graph_id).ok_or_else(|| {
            anyhow!("graph_id '{graph_id}' does not exist yet; call eval_graph first")
        })?;
        if !entry.checkpoints.contains_key(label)
            && entry.checkpoints.len() >= MAX_MCP_CHECKPOINTS_PER_SESSION
        {
            bail!(
                "session '{graph_id}' reached maximum checkpoint limit ({MAX_MCP_CHECKPOINTS_PER_SESSION}); reuse an existing checkpoint name"
            );
        }
        let snapshot = entry.ir.clone();
        entry.checkpoints.insert(label.to_string(), snapshot);
        Ok(entry.checkpoints.len())
    }

    fn load_checkpoint(&mut self, graph_id: &str, label: &str) -> Result<GraphIr> {
        let entry = self.sessions.get(graph_id).ok_or_else(|| {
            anyhow!("graph_id '{graph_id}' does not exist yet; call eval_graph first")
        })?;
        let Some(snap) = entry.checkpoints.get(label) else {
            let mut avail: Vec<&str> = entry.checkpoints.keys().map(String::as_str).collect();
            avail.sort_unstable();
            bail!(
                "checkpoint '{label}' not found in session '{graph_id}' (available: [{}])",
                avail.join(", ")
            );
        };
        Ok(snap.clone())
    }

    fn get_session_cloned(&mut self, graph_id: &str) -> Option<GraphIr> {
        self.session_seq = self.session_seq.saturating_add(1);
        let seq = self.session_seq;
        let entry = self.sessions.get_mut(graph_id)?;
        entry.last_used_seq = seq;
        Some(entry.ir.clone())
    }

    pub fn run_stdio(&mut self) -> Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = BufReader::new(stdin.lock());
        let mut writer = stdout.lock();

        while let Some((raw, framing)) = read_rpc_frame(&mut reader)? {
            let req: RpcRequest = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let err_resp = json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": {
                            "code": -32700,
                            "message": format!("Parse error: {e}")
                        }
                    });
                    write_rpc_frame(&mut writer, &err_resp, framing)?;
                    continue;
                }
            };

            // JSON-RPC notifications (no `id`) do not receive a response frame.
            let Some(id) = req.id else {
                continue;
            };
            let Some(method) = req.method.filter(|m| !m.trim().is_empty()) else {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: missing 'method'"
                    }
                });
                write_rpc_frame(&mut writer, &err_resp, framing)?;
                continue;
            };

            let resp = match self.dispatch_method(&method, req.params) {
                Ok(result) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": result
                }),
                Err((code, message)) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": code,
                        "message": message
                    }
                }),
            };
            write_rpc_frame(&mut writer, &resp, framing)?;
        }

        Ok(())
    }

    fn dispatch_method(
        &mut self,
        method: &str,
        params: Value,
    ) -> std::result::Result<Value, (i32, String)> {
        match method {
            "initialize" => {
                let client_ver = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
                    .unwrap_or("2024-11-05");
                Ok(json!({
                    "protocolVersion": client_ver,
                    "capabilities": {
                        "tools": {
                            "listChanged": false
                        }
                    },
                    "serverInfo": {
                        "name": "polyinvoker",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": "PolyInvoker headless procedural 3D asset compiler (right-handed Y-up, meters). File reads and writes are confined to the configured workspace --root directory. Use list_operators for a lightweight catalog, get_operator_schema(op=...) for focused single-operator parameters, eval_graph to load/evaluate a TOML or JSON GraphIr into an in-memory session cache, patch_node (including action='set_params') for sub-millisecond incremental tweaks, render_sheet for 768x768 4-view (F/R/T/ISO) visual inspection, and export_asset for .glb/.gltf/.usda/.obj export."
                }))
            }
            "ping" => Ok(json!({})),
            "resources/list" => Ok(json!({ "resources": [] })),
            "prompts/list" => Ok(json!({ "prompts": [] })),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => {
                let tool_name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| (-32602, "missing 'name' in tools/call".to_string()))?;
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));

                let tool_result =
                    crate::run_with_panic_boundary(tool_name, || self.call_tool(tool_name, args));
                match tool_result {
                    Ok(out) => Ok(json!({
                        "content": out.content,
                        "isError": out.is_error
                    })),
                    Err(err) => Ok(json!({
                        "content": [
                            {
                                "type": "text",
                                "text": format!("{err:#}")
                            }
                        ],
                        "isError": true
                    })),
                }
            }
            other => Err((-32601, format!("Method not found: '{other}'"))),
        }
    }

    fn extract_param_overrides(args: &Value) -> Result<BTreeMap<String, Value>> {
        let Some(raw_params) = args.get("params") else {
            return Ok(BTreeMap::new());
        };
        let obj = raw_params.as_object().ok_or_else(|| {
            anyhow!("'params' must be a JSON object mapping param names to values")
        })?;
        Ok(obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
    }

    fn resolve_sandbox_read_path(&self, raw: &str, allowed_exts: &[&str]) -> Result<PathBuf> {
        self.resolve_sandbox_read_path_with_limit(raw, allowed_exts, MAX_MCP_GRAPH_FILE_BYTES)
    }

    fn resolve_sandbox_read_path_with_limit(
        &self,
        raw: &str,
        allowed_exts: &[&str],
        max_bytes: u64,
    ) -> Result<PathBuf> {
        if raw.trim().is_empty() || raw.contains('\0') {
            bail!("invalid empty or NUL-containing path");
        }
        let p = Path::new(raw);
        let combined = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.workspace_root.join(p)
        };
        let mut normalized = PathBuf::new();
        for comp in combined.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    if !normalized.pop() {
                        bail!(
                            "refusing to read '{}': path escapes MCP workspace root",
                            raw
                        );
                    }
                }
                c => normalized.push(c),
            }
        }
        // Enforce lexical containment before touching the filesystem so probing paths
        // outside `--root` cannot act as a host file-existence oracle.
        let mut lex_root = PathBuf::new();
        for comp in self.workspace_root.components() {
            match comp {
                Component::CurDir => {}
                c => lex_root.push(c),
            }
        }
        let lex_in_root =
            normalized.starts_with(&self.workspace_root) || normalized.starts_with(&lex_root);
        let canon = match fs::canonicalize(&normalized) {
            Ok(c) => c,
            Err(_) if !lex_in_root => {
                bail!(
                    "refusing to read '{}': path escapes MCP workspace root",
                    raw
                );
            }
            Err(_) => {
                bail!("file '{}' does not exist inside MCP workspace", raw);
            }
        };
        if !canon.starts_with(&self.workspace_root) {
            bail!(
                "refusing to read '{}': path escapes MCP workspace root",
                raw
            );
        }
        let meta = fs::metadata(&canon)?;
        if !meta.is_file() {
            bail!("'{}' is not a regular file", raw);
        }
        if meta.len() > max_bytes {
            bail!(
                "file '{}' ({} bytes) exceeds safety limit ({max_bytes} bytes)",
                raw,
                meta.len()
            );
        }
        let ok_ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| allowed_exts.iter().any(|a| ext.eq_ignore_ascii_case(a)));
        if !ok_ext {
            bail!(
                "unsupported file extension for '{}' (expected {:?})",
                raw,
                allowed_exts
            );
        }
        Ok(canon)
    }

    fn resolve_sandbox_write_path(
        &self,
        raw: &str,
        allowed_exts: &[&str],
        overwrite: bool,
    ) -> Result<PathBuf> {
        if raw.trim().is_empty() || raw.contains('\0') {
            bail!("invalid empty or NUL-containing output path");
        }
        let p = Path::new(raw);
        let combined = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.workspace_root.join(p)
        };
        let mut normalized = PathBuf::new();
        for comp in combined.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    if !normalized.pop() {
                        bail!("refusing output path '{}': escapes filesystem root", raw);
                    }
                }
                c => normalized.push(c),
            }
        }
        // Resolve the deepest existing ancestor via `fs::canonicalize` and re-attach any
        // not-yet-created tail components. This handles Windows 8.3 short paths (`RUNNER~1`),
        // `\\?\` verbatim prefixes, and macOS `/var` -> `/private/var` symlinks while strictly
        // confining writes inside `self.workspace_root`.
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        let mut cursor = normalized.as_path();
        let canon_ancestor = loop {
            if cursor.exists() {
                break fs::canonicalize(cursor).with_context(|| {
                    format!("failed to verify output directory '{}'", cursor.display())
                })?;
            }
            let Some(file_name) = cursor.file_name() else {
                bail!(
                    "refusing to write '{}': path escapes MCP workspace root '{}'",
                    raw,
                    self.workspace_root.display()
                );
            };
            tail.push(file_name.to_os_string());
            let Some(parent) = cursor.parent() else {
                bail!(
                    "refusing to write '{}': path escapes MCP workspace root '{}'",
                    raw,
                    self.workspace_root.display()
                );
            };
            cursor = parent;
        };
        if !canon_ancestor.starts_with(&self.workspace_root) {
            bail!(
                "refusing to write '{}': path escapes MCP workspace root '{}'",
                raw,
                self.workspace_root.display()
            );
        }
        let mut resolved = canon_ancestor;
        for seg in tail.into_iter().rev() {
            resolved.push(seg);
        }
        if !resolved.starts_with(&self.workspace_root) {
            bail!(
                "refusing to write '{}': path escapes MCP workspace root '{}'",
                raw,
                self.workspace_root.display()
            );
        }
        let ok_ext = resolved
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| allowed_exts.iter().any(|a| ext.eq_ignore_ascii_case(a)));
        if !ok_ext {
            bail!(
                "unsupported output extension for '{}' (expected {:?})",
                raw,
                allowed_exts
            );
        }
        if let Ok(meta) = fs::symlink_metadata(&resolved) {
            if meta.file_type().is_symlink() {
                bail!("refusing to write through existing symlink '{}'", raw);
            }
            if !overwrite {
                bail!(
                    "refusing to overwrite existing file '{}' (pass overwrite: true to replace)",
                    raw
                );
            }
        }
        Ok(resolved)
    }

    fn write_graph_ir_file(&self, ir: &GraphIr, raw_path: &str, overwrite: bool) -> Result<u64> {
        let safe_path = self.resolve_sandbox_write_path(raw_path, &["toml", "json"], overwrite)?;
        let is_json = safe_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let serialized = if is_json {
            serde_json::to_string_pretty(ir)?
        } else {
            toml::to_string_pretty(ir)?
        };
        if let Some(parent) = safe_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let len = serialized.len() as u64;
        fs::write(&safe_path, serialized)?;
        Ok(len)
    }

    fn load_graph_candidate(&mut self, args: &Value) -> Result<(String, GraphIr, bool)> {
        let graph_id = args
            .get("graph_id")
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_string();

        let overrides = Self::extract_param_overrides(args)?;
        let preset_name = args.get("preset").and_then(Value::as_str);
        let allow_out_of_range = args
            .get("allow_out_of_range")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let apply_overrides = |ir: &mut GraphIr| -> Result<()> {
            if let Some(p) = preset_name {
                ir.apply_preset_with_overrides(p, &overrides, !allow_out_of_range)?;
            } else if !overrides.is_empty() {
                ir.set_params_with_bounds(&overrides, !allow_out_of_range)?;
            }
            Ok(())
        };

        if let Some(inline_src) = args.get("graph").and_then(Value::as_str) {
            if inline_src.len() as u64 > MAX_MCP_GRAPH_FILE_BYTES {
                bail!(
                    "inline graph source ({} bytes) exceeds safety limit ({MAX_MCP_GRAPH_FILE_BYTES} bytes)",
                    inline_src.len()
                );
            }
            let mut ir = GraphIr::parse_auto(inline_src)?;
            ir.set_sandbox_root(&self.workspace_root);
            apply_overrides(&mut ir)?;
            return Ok((graph_id, ir, true));
        }
        if let Some(graph_obj) = args.get("graph").filter(|v| v.is_object()) {
            let mut ir: GraphIr = serde_json::from_value(graph_obj.clone())?;
            ir.set_sandbox_root(&self.workspace_root);
            apply_overrides(&mut ir)?;
            return Ok((graph_id, ir, true));
        }
        if let Some(path_str) = args.get("path").and_then(Value::as_str) {
            let safe_path = self.resolve_sandbox_read_path(path_str, &["toml", "json"])?;
            let mut ir = GraphIr::from_file(&safe_path)
                .with_context(|| format!("failed to parse graph file '{}'", safe_path.display()))?;
            ir.set_sandbox_root(&self.workspace_root);
            apply_overrides(&mut ir)?;
            return Ok((graph_id, ir, true));
        }

        let mut existing = self.get_session_cloned(&graph_id).ok_or_else(|| {
            anyhow!(
                "no active graph stored under graph_id '{graph_id}'; call eval_graph with 'graph' or 'path' first"
            )
        })?;
        existing.set_sandbox_root(&self.workspace_root);
        apply_overrides(&mut existing)?;
        Ok((graph_id, existing, false))
    }

    fn call_tool(&mut self, name: &str, args: Value) -> Result<ToolCallOutput> {
        match name {
            "eval_graph" => {
                let (graph_id, ir, is_new_source) = self.load_graph_candidate(&args)?;
                let target_override = args.get("target").and_then(Value::as_str);
                let allow_failed = args
                    .get("allow_failed_assertions")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let extra_assertions: Vec<String> = args
                    .get("assertions")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();

                let mut assertions = match (target_override, &ir.output) {
                    (None, Some(out)) => out.assertions.clone(),
                    (Some(t), Some(out)) if out.target == t => out.assertions.clone(),
                    _ => Vec::new(),
                };
                assertions.extend(extra_assertions);

                let overwrite = args
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                // Pre-validate output paths and render options before mutating the session cache.
                let safe_export_path = args
                    .get("export_path")
                    .and_then(Value::as_str)
                    .map(|p| {
                        self.resolve_sandbox_write_path(
                            p,
                            &["glb", "gltf", "obj", "usda"],
                            overwrite,
                        )
                    })
                    .transpose()?;
                let safe_render_path = args
                    .get("render_path")
                    .and_then(Value::as_str)
                    .map(|p| self.resolve_sandbox_write_path(p, &["png"], overwrite))
                    .transpose()?;
                let render_opts = if safe_render_path.is_some() {
                    Some(parse_render_options(&args)?)
                } else {
                    None
                };
                let safe_save_path = args
                    .get("save_path")
                    .and_then(Value::as_str)
                    .map(|p| self.resolve_sandbox_write_path(p, &["toml", "json"], overwrite))
                    .transpose()?;

                let insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                let mut eval_out = if let Some(t) = target_override {
                    self.engine
                        .eval_node_with_inspection(&ir, t, &assertions, &insp_opts)?
                } else if let Some(out_spec) = &ir.output {
                    self.engine.eval_node_with_inspection(
                        &ir,
                        &out_spec.target,
                        &assertions,
                        &insp_opts,
                    )?
                } else {
                    self.engine.eval_graph_with_inspection(&ir, &insp_opts)?
                };
                self.store_session(graph_id.clone(), ir.clone(), is_new_source)?;

                let quantize = args
                    .get("quantize")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let mut exported_bytes: Option<u64> = None;
                let mut export_time_ms: Option<f64> = None;
                if let Some(safe_export) = &safe_export_path {
                    let glb_opts = if quantize {
                        GlbExportOptions::quantized()
                    } else {
                        GlbExportOptions::default()
                    };
                    let exp_t0 = Instant::now();
                    export_geometry_with_options(&eval_out.geometry, safe_export, glb_opts)?;
                    let ms = (exp_t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                    export_time_ms = Some(ms);
                    eval_out.report.export_time_ms = Some(ms);
                    exported_bytes = fs::metadata(safe_export).ok().map(|m| m.len());
                }

                if let (Some(safe_render), Some(ropts)) = (&safe_render_path, &render_opts) {
                    render_quad_sheet_to_file(&eval_out.geometry, safe_render, ropts)?;
                }

                let saved_graph_bytes = if safe_save_path.is_some() {
                    let save_path = args.get("save_path").and_then(Value::as_str).unwrap();
                    Some(self.write_graph_ir_file(&ir, save_path, overwrite)?)
                } else {
                    None
                };

                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let failed = !eval_out.report.assertions_passed && !allow_failed;
                let payload = if compact_report {
                    json!({
                        "graph_id": graph_id,
                        "cache_entries": self.engine.cache_len(),
                        "exported_bytes": exported_bytes,
                        "export_time_ms": export_time_ms,
                        "saved_graph_bytes": saved_graph_bytes,
                        "report": summarize_report_compact(&eval_out.report)
                    })
                } else {
                    let mut obj = json!({
                        "graph_id": graph_id,
                        "params": ir.params,
                        "cache_entries": self.engine.cache_len(),
                        "exported_bytes": exported_bytes,
                        "export_time_ms": export_time_ms,
                        "report": eval_out.report
                    });
                    if let Some(sb) = saved_graph_bytes {
                        obj["saved_graph_bytes"] = json!(sb);
                    }
                    obj
                };
                ToolCallOutput::text_with_format(&payload, failed, compact_report)
            }

            "patch_node" => {
                let graph_id = args
                    .get("graph_id")
                    .and_then(Value::as_str)
                    .unwrap_or("default")
                    .to_string();
                let mut ir = self.get_session_cloned(&graph_id).ok_or_else(|| {
                    anyhow!(
                        "graph_id '{graph_id}' does not exist yet; call eval_graph first or initialize a session"
                    )
                })?;

                let allow_failed = args
                    .get("allow_failed_assertions")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let rollback_on_failure = args
                    .get("rollback_on_failure")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let overwrite = args
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let action = args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("upsert");

                if action == "checkpoint" {
                    let label = args
                        .get("checkpoint")
                        .and_then(Value::as_str)
                        .unwrap_or("latest");
                    let count = self.save_checkpoint(&graph_id, label)?;
                    let resp = json!({
                        "graph_id": graph_id,
                        "action": "checkpoint",
                        "checkpoint": label,
                        "checkpoint_count": count
                    });
                    return ToolCallOutput::text_with_format(&resp, false, compact_report);
                }

                let prev_ir = ir.clone();
                if action == "restore" {
                    let label = args
                        .get("checkpoint")
                        .and_then(Value::as_str)
                        .unwrap_or("latest");
                    ir = self.load_checkpoint(&graph_id, label)?;
                } else {
                    apply_single_patch_step(&mut ir, &graph_id, &args)?;
                }

                let should_eval = args
                    .get("evaluate")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);

                if !should_eval {
                    ir.expand_subgraphs()?.topological_order()?;
                    let safe_save_path = args
                        .get("save_path")
                        .and_then(Value::as_str)
                        .map(|p| self.resolve_sandbox_write_path(p, &["toml", "json"], overwrite))
                        .transpose()?;
                    let save_ir = if safe_save_path.is_some() {
                        Some(ir.clone())
                    } else {
                        None
                    };
                    self.store_session(graph_id.clone(), ir, false)?;
                    let saved_graph_bytes = if let Some(ref saved) = save_ir {
                        let save_path = args.get("save_path").and_then(Value::as_str).unwrap();
                        Some(self.write_graph_ir_file(saved, save_path, overwrite)?)
                    } else {
                        None
                    };
                    let mut resp = json!({
                        "graph_id": graph_id,
                        "patched": true,
                        "evaluated": false
                    });
                    if let Some(sb) = saved_graph_bytes {
                        resp["saved_graph_bytes"] = json!(sb);
                    }
                    return ToolCallOutput::text_with_format(&resp, false, compact_report);
                }

                // Pre-validate all output sandbox paths before mutating the session cache.
                let safe_save_path = args
                    .get("save_path")
                    .and_then(Value::as_str)
                    .map(|p| self.resolve_sandbox_write_path(p, &["toml", "json"], overwrite))
                    .transpose()?;
                let safe_render_path = args
                    .get("render_path")
                    .and_then(Value::as_str)
                    .map(|p| self.resolve_sandbox_write_path(p, &["png"], overwrite))
                    .transpose()?;
                let safe_export_path = args
                    .get("export_path")
                    .and_then(Value::as_str)
                    .map(|p| {
                        self.resolve_sandbox_write_path(
                            p,
                            &["glb", "gltf", "obj", "usda"],
                            overwrite,
                        )
                    })
                    .transpose()?;
                let render_opts = if safe_render_path.is_some() {
                    Some(parse_render_options(&args)?)
                } else {
                    None
                };

                // Validate full graph topology once (reusing `expanded` so subgraphs are never expanded twice),
                // then evaluate only the target ancestor cone without inspecting intermediate nodes!
                let insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                let expanded = ir.expand_subgraphs()?;
                let full_order = expanded.topological_order()?;
                let (target_name, target_assertions): (String, &[String]) =
                    if let Some(out) = &ir.output {
                        (out.target.clone(), out.assertions.as_slice())
                    } else if ir.nodes.len() == 1 {
                        (ir.nodes.keys().next().unwrap().clone(), &[])
                    } else {
                        (
                            full_order
                                .last()
                                .cloned()
                                .ok_or_else(|| anyhow!("graph '{}' contains no nodes", graph_id))?,
                            &[],
                        )
                    };
                let mut eval_out = self.engine.eval_node_with_inspection(
                    expanded.as_ref(),
                    &target_name,
                    target_assertions,
                    &insp_opts,
                )?;

                let assertions_failed = !eval_out.report.assertions_passed;
                let rolled_back = assertions_failed && rollback_on_failure;
                let is_error = assertions_failed && !allow_failed;

                let failed_params_snapshot = rolled_back.then(|| ir.params.clone());
                let params_snapshot = if rolled_back {
                    prev_ir.params.clone()
                } else {
                    ir.params.clone()
                };
                let save_ir = if !rolled_back && safe_save_path.is_some() {
                    Some(ir.clone())
                } else {
                    None
                };
                if rolled_back {
                    self.store_session(graph_id.clone(), prev_ir, false)?;
                } else {
                    self.store_session(graph_id.clone(), ir, false)?;
                }
                let saved_graph_bytes = if let Some(ref saved) = save_ir {
                    let save_path = args.get("save_path").and_then(Value::as_str).unwrap();
                    Some(self.write_graph_ir_file(saved, save_path, overwrite)?)
                } else {
                    None
                };

                let cached_nodes = eval_out.cached_nodes;
                let recomputed_nodes = eval_out.recomputed_nodes;

                if !rolled_back
                    && let (Some(safe_render), Some(ropts)) = (&safe_render_path, &render_opts)
                {
                    render_quad_sheet_to_file(&eval_out.geometry, safe_render, ropts)?;
                }
                let mut export_time_ms: Option<f64> = None;
                if !rolled_back && let Some(safe_export) = &safe_export_path {
                    let quantize = args
                        .get("quantize")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let opts = if quantize {
                        GlbExportOptions::quantized()
                    } else {
                        GlbExportOptions::default()
                    };
                    let exp_t0 = Instant::now();
                    export_geometry_with_options(&eval_out.geometry, safe_export, opts)?;
                    let ms = (exp_t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                    export_time_ms = Some(ms);
                    eval_out.report.export_time_ms = Some(ms);
                }

                let payload = if compact_report {
                    let mut obj = json!({
                        "graph_id": graph_id,
                        "cached_node_count": cached_nodes.len(),
                        "recomputed_nodes": recomputed_nodes,
                        "rolled_back": rolled_back,
                        "export_time_ms": export_time_ms,
                        "saved_graph_bytes": saved_graph_bytes,
                        "report": summarize_report_compact(&eval_out.report)
                    });
                    if let Some(fp) = failed_params_snapshot {
                        obj["failed_params"] = json!(fp);
                    }
                    obj
                } else {
                    let mut obj = json!({
                        "graph_id": graph_id,
                        "params": params_snapshot,
                        "cached_nodes": cached_nodes,
                        "recomputed_nodes": recomputed_nodes,
                        "rolled_back": rolled_back,
                        "export_time_ms": export_time_ms,
                        "cache_entries": self.engine.cache_len(),
                        "report": eval_out.report
                    });
                    if let Some(fp) = failed_params_snapshot {
                        obj["failed_params"] = json!(fp);
                    }
                    if let Some(sb) = saved_graph_bytes {
                        obj["saved_graph_bytes"] = json!(sb);
                    }
                    obj
                };
                ToolCallOutput::text_with_format(&payload, is_error, compact_report)
            }

            "inspect_node" => {
                let (graph_id, ir, is_new_source) = self.load_graph_candidate(&args)?;
                let all_nodes = args
                    .get("all_nodes")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let allow_failed = args
                    .get("allow_failed_assertions")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let sample_rows = args
                    .get("sample_rows")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .min(MAX_MCP_SAMPLE_ROWS as u64) as usize;

                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;

                if all_nodes {
                    let eval_out = self
                        .engine
                        .eval_all_nodes_with_inspection(&ir, &insp_opts)?;
                    if is_new_source {
                        self.store_session(graph_id.clone(), ir, true)?;
                    }
                    let failed = !eval_out.node_reports.values().all(|r| r.assertions_passed)
                        && !allow_failed;
                    let payload = json!({
                        "graph_id": graph_id,
                        "node_reports": eval_out.node_reports
                    });
                    return ToolCallOutput::text_with_format(&payload, failed, compact_report);
                }

                let assertions: Vec<String> = args
                    .get("assertions")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();

                let eval_out = if let Some(node_name) = args.get("node").and_then(Value::as_str) {
                    self.engine.eval_node_with_inspection(
                        &ir,
                        node_name,
                        &assertions,
                        &insp_opts,
                    )?
                } else {
                    self.engine.eval_graph_with_inspection(&ir, &insp_opts)?
                };
                if is_new_source {
                    self.store_session(graph_id.clone(), ir, true)?;
                }

                let mut auto_focus_rendered: Option<String> = None;
                if let Some(af_path) = args.get("auto_focus_path").and_then(Value::as_str)
                    && let Some(fb) = eval_out.report.primary_focus_bounds()
                {
                    let overwrite = args
                        .get("overwrite")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let safe_af = self.resolve_sandbox_write_path(af_path, &["png"], overwrite)?;
                    let af_opts = RenderOptions {
                        size: 768,
                        color_mode: RenderColorMode::Clay,
                        view_preset: RenderViewPreset::Diagnostic,
                        outlines: true,
                        show_grid: true,
                        focus_bounds: Some(Aabb::new(
                            Vec3::from_array(fb.min),
                            Vec3::from_array(fb.max),
                        )),
                        focus_group: None,
                    };
                    render_quad_sheet_to_file(&eval_out.geometry, &safe_af, &af_opts)?;
                    auto_focus_rendered = Some(safe_af.display().to_string());
                }

                let sample = if sample_rows > 0 {
                    Some(sample_geometry_spreadsheet(&eval_out.geometry, sample_rows))
                } else {
                    None
                };
                let failed = !eval_out.report.assertions_passed && !allow_failed;
                let payload = if compact_report {
                    json!({
                        "graph_id": graph_id,
                        "report": summarize_report_compact(&eval_out.report),
                        "spreadsheet_sample": sample,
                        "auto_focus_path": auto_focus_rendered
                    })
                } else {
                    json!({
                        "graph_id": graph_id,
                        "report": eval_out.report,
                        "spreadsheet_sample": sample,
                        "auto_focus_path": auto_focus_rendered
                    })
                };
                ToolCallOutput::text_with_format(&payload, failed, compact_report)
            }

            "render_sheet" => {
                let (graph_id, ir, is_new_source) = self.load_graph_candidate(&args)?;
                let output_path = args
                    .get("output_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("render_sheet requires 'output_path'"))?;
                let overwrite = args
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let safe_output =
                    self.resolve_sandbox_write_path(output_path, &["png"], overwrite)?;
                let render_opts = parse_render_options(&args)?;
                let no_inspect = InspectionOptions {
                    level: InspectionLevel::None,
                    ..Default::default()
                };
                let target_node = match args.get("node").and_then(Value::as_str) {
                    Some(n) => n.to_string(),
                    None => crate::resolve_graph_target(&ir)?,
                };
                let eval_out =
                    self.engine
                        .eval_node_with_inspection(&ir, &target_node, &[], &no_inspect)?;
                if is_new_source {
                    self.store_session(graph_id.clone(), ir, true)?;
                }

                let actual_size_px = render_opts.size.clamp(128, 4096) & !1;
                let png_bytes = render_quad_sheet_png(&eval_out.geometry, &render_opts)?;
                if let Some(parent) = safe_output.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&safe_output, &png_bytes)?;

                let summary = json!({
                    "graph_id": graph_id,
                    "node": eval_out.target,
                    "output_path": safe_output.display().to_string(),
                    "size_px": actual_size_px,
                    "png_bytes": png_bytes.len(),
                    "focused": render_opts.focus_bounds.is_some() || render_opts.focus_group.is_some()
                });

                let mut content = vec![json!({
                    "type": "text",
                    "text": serde_json::to_string_pretty(&summary)?
                })];

                if args
                    .get("inline_base64")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    content.push(json!({
                        "type": "image",
                        "data": encode_base64(&png_bytes),
                        "mimeType": "image/png"
                    }));
                }

                Ok(ToolCallOutput {
                    content,
                    is_error: false,
                })
            }

            "compare_nodes" => {
                let (graph_id, ir, is_new_source) = self.load_graph_candidate(&args)?;
                let before = args
                    .get("before")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("compare_nodes requires 'before' node name"))?;
                let after = args
                    .get("after")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("compare_nodes requires 'after' node name"))?;
                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                let (diff, after_geo) =
                    self.engine.compare_nodes(&ir, before, after, &insp_opts)?;
                if is_new_source {
                    self.store_session(graph_id.clone(), ir, true)?;
                }
                let mut auto_focus_rendered: Option<String> = None;
                if let Some(af_path) = args.get("auto_focus_path").and_then(Value::as_str)
                    && let Some(fb) = diff.suggested_focus_bounds
                {
                    let overwrite = args
                        .get("overwrite")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let safe_af = self.resolve_sandbox_write_path(af_path, &["png"], overwrite)?;
                    let af_opts = RenderOptions {
                        size: 768,
                        color_mode: RenderColorMode::Clay,
                        view_preset: RenderViewPreset::Diagnostic,
                        outlines: true,
                        show_grid: true,
                        focus_bounds: Some(Aabb::new(
                            Vec3::from_array(fb.min),
                            Vec3::from_array(fb.max),
                        )),
                        focus_group: None,
                    };
                    render_quad_sheet_to_file(&after_geo, &safe_af, &af_opts)?;
                    auto_focus_rendered = Some(safe_af.display().to_string());
                }
                let mut payload = json!({
                    "graph_id": graph_id,
                    "diff": diff
                });
                if let Some(af) = auto_focus_rendered {
                    payload["auto_focus_path"] = json!(af);
                }
                ToolCallOutput::text_with_format(&payload, false, compact_report)
            }

            "find_first_regression" => {
                let (graph_id, ir, is_new_source) = self.load_graph_candidate(&args)?;
                let target_node = args
                    .get("node")
                    .or_else(|| args.get("target"))
                    .and_then(Value::as_str)
                    .map(String::from)
                    .or_else(|| ir.output.as_ref().map(|o| o.target.clone()))
                    .ok_or_else(|| {
                        anyhow!("find_first_regression requires 'node'/'target' or [output].target")
                    })?;
                let watch_groups: Vec<String> = args
                    .get("watch_groups")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();
                let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                let (regression, reg_geo) = self.engine.find_first_regression(
                    &ir,
                    &target_node,
                    &insp_opts,
                    &watch_groups,
                    strict,
                )?;
                if is_new_source {
                    self.store_session(graph_id.clone(), ir, true)?;
                }
                let mut auto_focus_rendered: Option<String> = None;
                if let Some(af_path) = args.get("auto_focus_path").and_then(Value::as_str)
                    && let Some(geo) = reg_geo.as_ref()
                    && let Some(fb) = regression.suggested_focus_bounds.or_else(|| {
                        regression
                            .diff
                            .as_ref()
                            .and_then(|d| d.suggested_focus_bounds)
                    })
                {
                    let overwrite = args
                        .get("overwrite")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let safe_af = self.resolve_sandbox_write_path(af_path, &["png"], overwrite)?;
                    let af_opts = RenderOptions {
                        size: 768,
                        color_mode: RenderColorMode::Clay,
                        view_preset: RenderViewPreset::Diagnostic,
                        outlines: true,
                        show_grid: true,
                        focus_bounds: Some(Aabb::new(
                            Vec3::from_array(fb.min),
                            Vec3::from_array(fb.max),
                        )),
                        focus_group: None,
                    };
                    render_quad_sheet_to_file(geo, &safe_af, &af_opts)?;
                    auto_focus_rendered = Some(safe_af.display().to_string());
                }
                let mut payload = json!({
                    "graph_id": graph_id,
                    "regression": regression
                });
                if let Some(af) = auto_focus_rendered {
                    payload["auto_focus_path"] = json!(af);
                }
                ToolCallOutput::text_with_format(&payload, false, compact_report)
            }

            "export_asset" => {
                let (graph_id, ir, is_new_source) = self.load_graph_candidate(&args)?;
                let output_path = args
                    .get("output_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("export_asset requires 'output_path'"))?;
                let target = match args.get("target").and_then(Value::as_str) {
                    Some(raw) => Some(EngineTarget::parse(raw).ok_or_else(|| {
                        anyhow!(
                            "export_asset invalid target '{raw}' (expected 'web', 'godot', or 'unity')"
                        )
                    })?),
                    None => None,
                };
                let quantize = args
                    .get("quantize")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let gpu_instancing = args
                    .get("gpu_instancing")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let overwrite = args
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let safe_output = self.resolve_sandbox_write_path(
                    output_path,
                    &["glb", "gltf", "obj", "usda"],
                    overwrite,
                )?;

                let verify_roundtrip = args
                    .get("verify_roundtrip")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let insp_opts = if verify_roundtrip {
                    let mut opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                    opts.level = opts.level.at_least(InspectionLevel::Fast);
                    opts
                } else {
                    InspectionOptions {
                        level: InspectionLevel::None,
                        ..Default::default()
                    }
                };
                let target_node = match args.get("node").and_then(Value::as_str) {
                    Some(n) => n.to_string(),
                    None => crate::resolve_graph_target(&ir)?,
                };
                let eval_out =
                    self.engine
                        .eval_node_with_inspection(&ir, &target_node, &[], &insp_opts)?;
                if is_new_source {
                    self.store_session(graph_id.clone(), ir, true)?;
                }

                let mut opts = match target {
                    Some(t) => GlbExportOptions::for_target(t),
                    None => GlbExportOptions::default(),
                };
                if quantize {
                    opts.quantize_mesh = true;
                }
                if gpu_instancing {
                    opts.gpu_instancing = true;
                }
                let exp_t0 = Instant::now();
                let fmt = export_geometry_with_options(&eval_out.geometry, &safe_output, opts)?;
                let export_time_ms =
                    (exp_t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                let file_bytes = fs::metadata(&safe_output).map(|m| m.len()).unwrap_or(0);

                let mut roundtrip_ver: Option<crate::RoundtripVerification> = None;
                let mut roundtrip_regressed = false;
                if verify_roundtrip
                    && safe_output
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| {
                            e.eq_ignore_ascii_case("glb")
                                || e.eq_ignore_ascii_case("gltf")
                                || e.eq_ignore_ascii_case("obj")
                        })
                {
                    let rt = crate::verify_exported_mesh_roundtrip(
                        &safe_output,
                        &eval_out.geometry,
                        &eval_out.report,
                        &insp_opts,
                        opts.quantize_mesh,
                    )?;
                    roundtrip_regressed = rt.regressed;
                    roundtrip_ver = Some(rt);
                }

                let mut summary = json!({
                    "graph_id": graph_id,
                    "node": eval_out.target,
                    "output_path": safe_output.display().to_string(),
                    "format": format!("{fmt:?}"),
                    "target": target.map(EngineTarget::as_str),
                    "quantized": opts.quantize_mesh,
                    "gpu_instancing": opts.gpu_instancing,
                    "bytes": file_bytes,
                    "eval_time_ms": eval_out.report.eval_time_ms,
                    "inspect_time_ms": eval_out.report.inspect_time_ms,
                    "export_time_ms": export_time_ms,
                    "content_hash": eval_out.report.content_hash
                });
                if let Some(rt) = roundtrip_ver {
                    summary["roundtrip_health"] = json!(rt.health);
                    summary["roundtrip_regressed"] = json!(rt.regressed);
                    summary["expected_primitives"] = json!(rt.expected_primitives);
                    summary["actual_primitives"] = json!(rt.actual_primitives);
                    if !rt.reasons.is_empty() {
                        summary["roundtrip_reasons"] = json!(rt.reasons);
                    }
                }
                ToolCallOutput::text_with_format(&summary, roundtrip_regressed, false)
            }

            "validate_asset" => {
                let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let overwrite = args
                    .get("overwrite")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let (geo, report) = if let Some(raw_path) = args.get("path").and_then(Value::as_str)
                    && (raw_path.to_ascii_lowercase().ends_with(".glb")
                        || raw_path.to_ascii_lowercase().ends_with(".gltf")
                        || raw_path.to_ascii_lowercase().ends_with(".obj"))
                {
                    let safe_in = self.resolve_sandbox_read_path_with_limit(
                        raw_path,
                        &["glb", "gltf", "obj"],
                        MAX_MCP_MESH_FILE_BYTES,
                    )?;
                    let mut insp_opts = parse_inspection_options(&args, None)?;
                    insp_opts.level = insp_opts.level.at_least(InspectionLevel::Standard);
                    let imported = crate::import_mesh_for_inspection(&safe_in, &insp_opts)?;
                    let label = safe_in
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("imported_mesh");
                    let rep = inspect_geometry_with_options(
                        label,
                        &imported,
                        None,
                        0.0,
                        false,
                        &[],
                        &insp_opts,
                    )?;
                    (imported, rep)
                } else {
                    let (_graph_id, ir, _is_new_source) = self.load_graph_candidate(&args)?;
                    let mut insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                    insp_opts.level = insp_opts.level.at_least(InspectionLevel::Standard);
                    // Read-only validation: never overwrite or replace active MCP sessions.
                    let eval_out = if let Some(node_name) = args.get("node").and_then(Value::as_str)
                    {
                        let assertions = match &ir.output {
                            Some(out) if out.target == node_name => out.assertions.as_slice(),
                            _ => &[],
                        };
                        self.engine
                            .eval_node_with_inspection(&ir, node_name, assertions, &insp_opts)?
                    } else {
                        self.engine.eval_graph_with_inspection(&ir, &insp_opts)?
                    };
                    ((*eval_out.geometry).clone(), eval_out.report)
                };

                let validation = build_validation_report(&report);
                let mut auto_focus_rendered: Option<String> = None;
                let auto_focus_requested = args
                    .get("auto_focus_path")
                    .and_then(Value::as_str)
                    .is_some();
                if let Some(af_path) = args.get("auto_focus_path").and_then(Value::as_str)
                    && let Some(fb) = validation.primary_focus_bounds
                {
                    let safe_af = self.resolve_sandbox_write_path(af_path, &["png"], overwrite)?;
                    let af_opts = RenderOptions {
                        size: 768,
                        color_mode: RenderColorMode::Clay,
                        view_preset: RenderViewPreset::Diagnostic,
                        outlines: true,
                        show_grid: true,
                        focus_bounds: Some(Aabb::new(
                            Vec3::from_array(fb.min),
                            Vec3::from_array(fb.max),
                        )),
                        focus_group: None,
                    };
                    render_quad_sheet_to_file(&geo, &safe_af, &af_opts)?;
                    auto_focus_rendered = Some(safe_af.display().to_string());
                }

                let failed = if strict {
                    !validation.strict_passed
                } else {
                    !validation.passed
                };
                let mut payload = serde_json::to_value(&validation)?;
                if auto_focus_requested {
                    payload["auto_focus_path"] = json!(auto_focus_rendered);
                }
                ToolCallOutput::text_with_format(&payload, failed, compact_report)
            }

            "verify_kit" => {
                let (graph_id, ir, _is_new_source) = self.load_graph_candidate(&args)?;
                let extremes = args
                    .get("extremes")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let random = args.get("random").and_then(Value::as_u64).unwrap_or(0) as usize;
                let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(1337);
                let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
                let allow_out_of_range = args
                    .get("allow_out_of_range")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let compact_report = args
                    .get("compact_report")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let node = args.get("node").and_then(Value::as_str).map(String::from);
                let insp_opts = parse_inspection_options(&args, ir.inspection.as_ref())?;
                let source_label = args
                    .get("path")
                    .and_then(Value::as_str)
                    .unwrap_or(&graph_id);
                let report = crate::kit_cmd::verify_kit_with_engine(
                    &self.engine,
                    &ir,
                    source_label,
                    &crate::kit_cmd::KitVerifyOptions {
                        extremes,
                        random,
                        seed,
                        strict,
                        allow_out_of_range,
                        node,
                        inspection: insp_opts,
                    },
                )?;
                let payload = serde_json::to_value(&report)?;
                ToolCallOutput::text_with_format(&payload, !report.passed, compact_report)
            }

            "close_session" => {
                let clear_all = args.get("all").and_then(Value::as_bool).unwrap_or(false);
                let closed = if clear_all {
                    let count = self.sessions.len();
                    self.sessions.clear();
                    json!({ "cleared_all": true, "closed_count": count })
                } else {
                    let graph_id = args
                        .get("graph_id")
                        .and_then(Value::as_str)
                        .unwrap_or("default")
                        .to_string();
                    let removed = self.sessions.remove(&graph_id).is_some();
                    json!({ "graph_id": graph_id, "closed": removed })
                };
                ToolCallOutput::ok_text(&json!({
                    "result": closed,
                    "active_sessions": self.sessions.len()
                }))
            }

            "list_operators" => {
                let category = args.get("category").and_then(Value::as_str);
                let entries = list_operators_filtered(category)?;
                let payload = json!({
                    "count": entries.len(),
                    "operators": entries
                });
                ToolCallOutput::ok_text(&payload)
            }

            "get_operator_schema" => {
                if let Some(op_name) = args
                    .get("op")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let focused = operator_schema_for(op_name)?;
                    return ToolCallOutput::ok_text(&focused);
                }
                let target = args
                    .get("target")
                    .and_then(Value::as_str)
                    .unwrap_or("operators");
                let schema_val = match target {
                    "graph" => serde_json::to_value(schema_for!(GraphIr))?,
                    "report" => serde_json::to_value(schema_for!(GeoReport))?,
                    _ => serde_json::to_value(schema_for!(OperatorParams))?,
                };
                ToolCallOutput::ok_text(&schema_val)
            }

            other => bail!("unknown PolyInvoker MCP tool '{other}'"),
        }
    }
}

fn parse_render_options(args: &Value) -> Result<RenderOptions> {
    let size = args
        .get("size")
        .or_else(|| args.get("render_size"))
        .and_then(Value::as_u64)
        .unwrap_or(768) as u32;

    let color_mode = match args
        .get("color_mode")
        .and_then(Value::as_str)
        .unwrap_or("material")
    {
        "material" => RenderColorMode::Material,
        "clay" => RenderColorMode::Clay,
        "cd_rgb" | "cd-rgb" => RenderColorMode::CdRgb,
        "cd_a" | "cd-a" => RenderColorMode::CdA,
        "normal" => RenderColorMode::Normal,
        "uv_checker" | "uv-checker" => RenderColorMode::UvChecker,
        other => bail!(
            "invalid color_mode '{other}' (expected 'material', 'clay', 'cd_rgb', 'cd_a', 'normal', or 'uv_checker')"
        ),
    };

    let focus_group = args
        .get("focus_group")
        .and_then(Value::as_str)
        .map(String::from);

    let focus_bounds = if let Some(arr) = args.get("focus_bounds").and_then(Value::as_array) {
        if arr.len() != 6 {
            bail!(
                "focus_bounds must be an array of 6 numbers [min_x, min_y, min_z, max_x, max_y, max_z]"
            );
        }
        let mut vals = [0.0f32; 6];
        for (i, v) in arr.iter().enumerate() {
            let f = v
                .as_f64()
                .ok_or_else(|| anyhow!("focus_bounds[{i}] must be a number"))?
                as f32;
            if !f.is_finite() {
                bail!("focus_bounds[{i}] must be a finite number");
            }
            vals[i] = f;
        }
        if vals[0] > vals[3] || vals[1] > vals[4] || vals[2] > vals[5] {
            bail!("focus_bounds requires min <= max on every axis");
        }
        Some(Aabb::new(
            Vec3::new(vals[0], vals[1], vals[2]),
            Vec3::new(vals[3], vals[4], vals[5]),
        ))
    } else {
        None
    };

    let view_preset = match args
        .get("views")
        .or_else(|| args.get("view_preset"))
        .and_then(Value::as_str)
        .unwrap_or("quad")
    {
        "quad" => RenderViewPreset::Quad,
        "turntable" => RenderViewPreset::Turntable,
        "orbit6" | "all_around" | "all-around" => RenderViewPreset::Orbit6,
        "diagnostic" | "clay_ab" | "clay-ab" => RenderViewPreset::Diagnostic,
        other => bail!(
            "invalid views '{other}' (expected 'quad', 'turntable', 'orbit6', or 'diagnostic')"
        ),
    };

    Ok(RenderOptions {
        size,
        color_mode,
        view_preset,
        outlines: true,
        show_grid: true,
        focus_bounds,
        focus_group,
    })
}

pub fn sample_geometry_spreadsheet(
    geo: &Geometry,
    limit: usize,
) -> BTreeMap<&'static str, BTreeMap<String, Vec<AttributeValue>>> {
    let sample_domain = |domain: AttributeDomain| -> BTreeMap<String, Vec<AttributeValue>> {
        let count = geo.domain_len(domain).min(limit);
        let mut map = BTreeMap::new();
        for (name, col) in geo.attribs(domain) {
            let mut vals = Vec::with_capacity(count);
            for i in 0..count {
                if let Some(v) = col.get_value(i) {
                    vals.push(v);
                }
            }
            map.insert(name.clone(), vals);
        }
        map
    };

    let mut out = BTreeMap::new();
    out.insert("point", sample_domain(AttributeDomain::Point));
    out.insert("vertex", sample_domain(AttributeDomain::Vertex));
    out.insert("primitive", sample_domain(AttributeDomain::Primitive));
    out.insert("detail", sample_domain(AttributeDomain::Detail));
    out
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn read_line_bounded<R: BufRead + Read>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut line = String::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_line(&mut line)?;
    if n == 0 {
        return Ok(None);
    }
    if n > max_bytes {
        bail!("MCP RPC frame line exceeds safety limit ({max_bytes} bytes)");
    }
    Ok(Some(line))
}

fn read_rpc_frame<R: BufRead + Read>(reader: &mut R) -> Result<Option<(String, WireFraming)>> {
    loop {
        let Some(line) = read_line_bounded(reader, MAX_MCP_MESSAGE_BYTES)? else {
            return Ok(None);
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{') {
            return Ok(Some((trimmed.to_string(), WireFraming::NewlineJson)));
        }
        if let Some((first_name, first_val)) = trimmed.split_once(':') {
            let mut content_len: Option<usize> = None;
            if first_name.trim().eq_ignore_ascii_case("content-length") {
                let parsed: usize = first_val
                    .trim()
                    .parse()
                    .context("invalid Content-Length header")?;
                content_len = Some(parsed);
            }
            let mut header_count: usize = 1;
            loop {
                if header_count > MAX_MCP_HEADER_LINES {
                    bail!(
                        "MCP RPC header count exceeds safety limit ({MAX_MCP_HEADER_LINES} lines)"
                    );
                }
                let Some(hdr) = read_line_bounded(reader, MAX_MCP_HEADER_LINE_BYTES)? else {
                    bail!("unexpected EOF in MCP RPC headers");
                };
                if hdr.trim().is_empty() {
                    break;
                }
                header_count += 1;
                if let Some((k, v)) = hdr.trim().split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    let parsed: usize =
                        v.trim().parse().context("invalid Content-Length header")?;
                    if let Some(prev) = content_len
                        && prev != parsed
                    {
                        bail!("conflicting Content-Length headers in MCP RPC frame");
                    }
                    content_len = Some(parsed);
                }
            }
            let content_len = content_len
                .ok_or_else(|| anyhow!("missing Content-Length header in MCP RPC frame"))?;
            if content_len > MAX_MCP_MESSAGE_BYTES {
                bail!(
                    "MCP Content-Length ({content_len} bytes) exceeds safety limit ({MAX_MCP_MESSAGE_BYTES} bytes)"
                );
            }
            let mut body = Vec::with_capacity(content_len.min(64 * 1024));
            reader
                .by_ref()
                .take(content_len as u64)
                .read_to_end(&mut body)?;
            if body.len() != content_len {
                bail!("unexpected EOF while reading MCP RPC body");
            }
            let text = String::from_utf8(body).context("invalid UTF-8 in JSON-RPC payload")?;
            return Ok(Some((text, WireFraming::ContentLength)));
        }
        bail!("unsupported MCP RPC frame prefix");
    }
}

fn write_rpc_frame<W: Write>(writer: &mut W, payload: &Value, framing: WireFraming) -> Result<()> {
    let serialized = serde_json::to_string(payload)?;
    match framing {
        WireFraming::NewlineJson => {
            writeln!(writer, "{serialized}")?;
        }
        WireFraming::ContentLength => {
            write!(
                writer,
                "Content-Length: {}\r\n\r\n{}",
                serialized.len(),
                serialized
            )?;
        }
    }
    writer.flush()?;
    Ok(())
}

fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "eval_graph",
            "description": "Load and evaluate a declarative TOML or JSON PolyInvoker GraphIr into an in-memory content-addressed session cache, run topology/bounds assertions, and optionally export .glb/.gltf/.usda/.obj or render a 4-view .png snapshot.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "description": "Session identifier for in-memory DAG caching (default: 'default')." },
                    "graph": { "type": ["string", "object"], "description": "Inline TOML or JSON GraphIr source (string or JSON object)." },
                    "path": { "type": "string", "description": "Path to a .toml or .json GraphIr file inside --root." },
                    "params": { "type": "object", "description": "Optional top-level [params] overrides (e.g. {\"width\": 2.4, \"steps\": 12})." },
                    "target": { "type": "string", "description": "Optional target node override." },
                    "assertions": { "type": "array", "items": { "type": "string" } },
                    "export_path": { "type": "string", "description": "Optional asset export path inside --root (.glb, .gltf, .usda, .obj)." },
                    "quantize": { "type": "boolean", "description": "Enable KHR_mesh_quantization 4-byte normals on .glb export." },
                    "render_path": { "type": "string", "description": "Optional multi-view PNG snapshot path inside --root." },
                    "save_path": { "type": "string", "description": "Optional .toml or .json path inside --root to persist the evaluated GraphIr." },
                    "overwrite": { "type": "boolean", "default": false, "description": "Allow replacing an existing file at export_path/render_path/save_path." },
                    "compact_report": { "type": "boolean", "default": false, "description": "Return compact low-token GeoReport summary JSON." },
                    "allow_failed_assertions": { "type": "boolean", "default": false, "description": "Keep isError=false even when assertions fail." },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"], "description": "Scale-aware inspection tolerance profile." },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"], "description": "Depth of geometry inspection (decoupled from DAG caching)." },
                    "contact_tolerance": { "type": "number", "description": "Explicit assembly contact tolerance in meters." },
                    "ground_tolerance": { "type": "number", "description": "Explicit Y=0 ground-seating tolerance in meters." },
                    "min_triangle_area": { "type": "number", "description": "Explicit minimum non-degenerate triangle area in m^2." },
                    "detect_intersections": { "type": "boolean", "description": "Detect inter-component mesh penetrations via BVH (inherits [inspection].detect_intersections when omitted)." },
                    "color_mode": { "type": "string", "enum": ["material", "clay", "cd_rgb", "cd_a", "normal", "uv_checker"] },
                    "views": { "type": "string", "enum": ["quad", "turntable", "orbit6", "diagnostic"], "default": "quad" },
                    "focus_group": { "type": "string", "description": "Optional group name for 3D section-box close-up rendering." },
                    "focus_bounds": {
                        "type": "array",
                        "items": { "type": "number" },
                        "minItems": 6,
                        "maxItems": 6,
                        "description": "[min_x, min_y, min_z, max_x, max_y, max_z] 3D section-box for close-up rendering."
                    }
                }
            }
        }),
        json!({
            "name": "patch_node",
            "description": "Incrementally add, update, or remove a single node (or output spec) in an active session graph and re-evaluate using the persistent content-addressed cache so unchanged upstream branches skip execution in <0.1ms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "action": { "type": "string", "enum": ["upsert", "remove", "rename", "set_output", "set_params", "batch", "checkpoint", "restore"], "default": "upsert" },
                    "checkpoint": { "type": "string", "default": "latest", "description": "Named checkpoint label when action is 'checkpoint' or 'restore'." },
                    "rollback_on_failure": { "type": "boolean", "default": false, "description": "Restore previous session GraphIr automatically if assertions fail." },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"] },
                    "contact_tolerance": { "type": "number" },
                    "ground_tolerance": { "type": "number" },
                    "min_triangle_area": { "type": "number" },
                    "detect_intersections": { "type": "boolean" },
                    "patches": { "type": "array", "description": "Atomic array of patch steps when action='batch' ({action, node, node_def, from, to, params, output}).", "items": { "type": "object" } },
                    "params": { "type": "object", "description": "Optional top-level [params] overrides applied to the active session." },
                    "node": { "type": "string", "description": "Node name to upsert, remove, or rename." },
                    "from": { "type": "string", "description": "Source node name when action='rename'." },
                    "to": { "type": "string", "description": "Destination node name when action='rename' (rewires downstream inputs automatically)." },
                    "node_def": { "description": "Node definition object (containing 'op', optional 'inputs', and operator parameters) or TOML snippet." },
                    "output": { "type": "object", "description": "Optional updated OutputSpec ({ target, assertions, extras })." },
                    "evaluate": { "type": "boolean", "default": true },
                    "export_path": { "type": "string" },
                    "quantize": { "type": "boolean" },
                    "render_path": { "type": "string" },
                    "save_path": { "type": "string", "description": "Optional .toml or .json path inside --root to persist the patched GraphIr session to disk." },
                    "overwrite": { "type": "boolean", "default": false },
                    "compact_report": { "type": "boolean", "default": false, "description": "Return compact low-token GeoReport summary JSON." },
                    "allow_failed_assertions": { "type": "boolean", "default": false },
                    "color_mode": { "type": "string", "enum": ["material", "clay", "cd_rgb", "cd_a", "normal", "uv_checker"] },
                    "views": { "type": "string", "enum": ["quad", "turntable", "orbit6", "diagnostic"], "default": "quad" },
                    "focus_group": { "type": "string" },
                    "focus_bounds": { "type": "array", "items": { "type": "number" }, "minItems": 6, "maxItems": 6 }
                }
            }
        }),
        json!({
            "name": "inspect_node",
            "description": "Return structured GeoReport telemetry (element counts, AABB bounds, manifold/watertight/floating-component health, groups, assertions) and optional 4-domain Geometry Spreadsheet row samples.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "path": { "type": "string" },
                    "params": { "type": "object", "description": "Optional top-level [params] overrides." },
                    "node": { "type": "string" },
                    "all_nodes": { "type": "boolean", "default": false },
                    "sample_rows": { "type": "integer", "default": 0 },
                    "assertions": { "type": "array", "items": { "type": "string" } },
                    "compact_report": { "type": "boolean", "default": false },
                    "allow_failed_assertions": { "type": "boolean", "default": false },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"] },
                    "contact_tolerance": { "type": "number" },
                    "ground_tolerance": { "type": "number" },
                    "min_triangle_area": { "type": "number" },
                    "detect_intersections": { "type": "boolean" },
                    "auto_focus_path": { "type": "string", "description": "Optional PNG path inside --root to auto-render a close-up diagnostic view around the primary detected anomaly." },
                    "overwrite": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "compare_nodes",
            "description": "Compare two nodes (`before` -> `after`) in a session graph, reporting topology defect deltas, lost/added groups and attributes, and localized affected 3D bounds.",
            "inputSchema": {
                "type": "object",
                "required": ["before", "after"],
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "graph": { "type": ["string", "object"] },
                    "path": { "type": "string" },
                    "params": { "type": "object" },
                    "before": { "type": "string", "description": "Upstream / baseline node name." },
                    "after": { "type": "string", "description": "Downstream / target node name." },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"] },
                    "contact_tolerance": { "type": "number" },
                    "ground_tolerance": { "type": "number" },
                    "min_triangle_area": { "type": "number" },
                    "detect_intersections": { "type": "boolean" },
                    "auto_focus_path": { "type": "string", "description": "Optional PNG path inside --root to auto-render a close-up around the affected region." },
                    "compact_report": { "type": "boolean", "default": false },
                    "overwrite": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "find_first_regression",
            "description": "Walk DAG ancestors of `node`/`target` in topological order and identify the earliest node that introduced a topological defect, strict assembly warning, or dropped a watched semantic group.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "graph": { "type": ["string", "object"] },
                    "path": { "type": "string" },
                    "params": { "type": "object" },
                    "node": { "type": "string", "description": "Target node name (defaults to [output].target)." },
                    "watch_groups": { "type": "array", "items": { "type": "string" }, "description": "Semantic group names whose loss should be flagged as a regression." },
                    "strict": { "type": "boolean", "default": false, "description": "Also treat newly introduced floating components and intersecting pairs as regressions." },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"] },
                    "contact_tolerance": { "type": "number" },
                    "ground_tolerance": { "type": "number" },
                    "min_triangle_area": { "type": "number" },
                    "detect_intersections": { "type": "boolean" },
                    "auto_focus_path": { "type": "string" },
                    "compact_report": { "type": "boolean", "default": false },
                    "overwrite": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "validate_asset",
            "description": "Standalone Spatial Inspector: validate any external mesh (.glb/.gltf/.obj) or active GraphIr session inside --root with scale-aware tolerances and tiered errors/warnings/hints plus spatial focus bounds.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "graph": { "type": ["string", "object"], "description": "Inline TOML or JSON GraphIr source to validate without mutating active sessions." },
                    "path": { "type": "string", "description": "Path inside --root to a .glb/.gltf/.obj mesh or .toml/.json GraphIr." },
                    "params": { "type": "object", "description": "Optional top-level [params] overrides when validating a GraphIr." },
                    "node": { "type": "string" },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"] },
                    "contact_tolerance": { "type": "number" },
                    "ground_tolerance": { "type": "number" },
                    "min_triangle_area": { "type": "number" },
                    "detect_intersections": { "type": "boolean" },
                    "strict": { "type": "boolean", "default": false, "description": "Set isError=true on warnings as well as errors." },
                    "auto_focus_path": { "type": "string", "description": "Optional PNG path inside --root to auto-render a zoomed-in diagnostic sheet of the worst anomaly." },
                    "compact_report": { "type": "boolean", "default": false },
                    "overwrite": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "verify_kit",
            "description": "Exhaustively verify a declarative HDA kit (.toml/.json with [meta], [params.*], [presets.*]) across default, all presets, optional one-at-a-time min/max/choices extremes, and deterministic random samples, pinning the first regressed node on any failure.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "graph": { "type": ["string", "object"], "description": "Inline TOML or JSON kit GraphIr source." },
                    "path": { "type": "string", "description": "Path inside --root to a .toml/.json kit file." },
                    "node": { "type": "string" },
                    "extremes": { "type": "boolean", "default": false, "description": "Sweep declared min/max and all choices for bounded parameters." },
                    "random": { "type": "integer", "default": 0, "description": "Evaluate N deterministic random samples within declared bounds/choices (max 1024)." },
                    "seed": { "type": "integer", "default": 1337, "description": "Deterministic PRNG seed for random samples." },
                    "strict": { "type": "boolean", "default": false, "description": "Treat warnings (floating components, intersections, open boundaries) as failures." },
                    "allow_out_of_range": { "type": "boolean", "default": false },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "inspection_level": { "type": "string", "enum": ["none", "fast", "standard", "full"] },
                    "contact_tolerance": { "type": "number" },
                    "ground_tolerance": { "type": "number" },
                    "min_triangle_area": { "type": "number" },
                    "detect_intersections": { "type": "boolean" },
                    "compact_report": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "render_sheet",
            "description": "Render a zero-GPU 768x768 2x2 four-view (F/R/T/ISO) Z-buffer PNG snapshot with silhouette outlines and optional 3D section-box close-up focus.",
            "inputSchema": {
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "path": { "type": "string" },
                    "params": { "type": "object", "description": "Optional top-level [params] overrides." },
                    "node": { "type": "string" },
                    "output_path": { "type": "string" },
                    "color_mode": { "type": "string", "enum": ["material", "clay", "cd_rgb", "cd_a", "normal", "uv_checker"], "default": "material" },
                    "views": { "type": "string", "enum": ["quad", "turntable", "orbit6", "diagnostic"], "default": "quad" },
                    "size": { "type": "integer", "default": 768 },
                    "focus_group": { "type": "string" },
                    "focus_bounds": { "type": "array", "items": { "type": "number" }, "minItems": 6, "maxItems": 6 },
                    "overwrite": { "type": "boolean", "default": false, "description": "Allow replacing an existing file at output_path." },
                    "inline_base64": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "export_asset",
            "description": "Export an evaluated session node inside --root to .glb (multi-material, packed shared-mesh instancing, node.extras), .gltf, .usda, or .obj.",
            "inputSchema": {
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "path": { "type": "string" },
                    "params": { "type": "object", "description": "Optional top-level [params] overrides." },
                    "node": { "type": "string" },
                    "output_path": { "type": "string" },
                    "target": { "type": "string", "enum": ["web", "godot", "unity"], "description": "Engine export preset configuring quantization, GPU instancing, and physics collider naming (-convcolonly for Godot, UCX_ for Unity)." },
                    "quantize": { "type": "boolean", "default": false },
                    "gpu_instancing": { "type": "boolean", "default": false },
                    "verify_roundtrip": { "type": "boolean", "default": false, "description": "Re-import exported .glb/.gltf/.obj and verify topology health did not regress." },
                    "inspection_profile": { "type": "string", "enum": ["standard", "auto", "architectural", "mechanical", "miniature"] },
                    "overwrite": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "close_session",
            "description": "Discard a cached GraphIr session by `graph_id` (or pass `all: true` to clear all stored sessions).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_id": { "type": "string", "default": "default" },
                    "all": { "type": "boolean", "default": false }
                }
            }
        }),
        json!({
            "name": "list_operators",
            "description": "Progressive discovery catalog: list all registered PolyInvoker operators (or filter by category) with plain-language summaries, aliases, input counts, and minimal examples — much lighter than fetching the full schema.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["all", "primitives", "modeling", "selection", "attributes", "curves", "spatial", "hard_surface", "organic", "composition"],
                        "default": "all"
                    }
                }
            }
        }),
        json!({
            "name": "get_operator_schema",
            "description": "Retrieve focused JSON Schema for a single operator/alias via `op` (recommended to save tokens), or the full GraphIr / OperatorParams / GeoReport schema.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "op": { "type": "string", "description": "Optional canonical operator name or alias (e.g. 'bevel', 'delete', 'array') to extract only its focused schema." },
                    "target": { "type": "string", "enum": ["operators", "graph", "report"], "default": "operators" }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_server_isolates_panic_and_keeps_session_alive() {
        let mut srv = McpServer::new();
        let ok = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph": "[nodes.b]\nop = \"box\"\n",
                        "target": "b"
                    }
                }),
            )
            .unwrap();
        assert_eq!(ok["isError"], false);

        // Unknown operator / bad call returns `isError: true` cleanly without crashing
        let err_res = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "get_operator_schema",
                    "arguments": { "op": "nonexistent_op_xyz" }
                }),
            )
            .unwrap();
        assert_eq!(err_res["isError"], true);

        // Direct panic inside boundary converts to Err rather than aborting caller
        let recovered = crate::run_with_panic_boundary("eval_graph", || -> Result<()> {
            panic!("boom inside mcp op");
        });
        assert!(recovered.is_err());

        // Session still intact and responsive afterward
        let follow = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": { "node": "b" }
                }),
            )
            .unwrap();
        assert_eq!(follow["isError"], false);
    }

    #[test]
    fn mcp_returns_is_error_true_with_report_on_failed_assertions() {
        let mut srv = McpServer::new();
        let bad_eval = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph": "[nodes.b]\nop = \"box\"\n[output]\ntarget = \"b\"\nassertions = [\"prim_count > 99999\"]\n"
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad_eval["isError"], true);
        let payload: Value =
            serde_json::from_str(bad_eval["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(payload["report"]["assertions_passed"], false);

        // Passing allow_failed_assertions=true opts out while still reporting assertions_passed=false
        let opted_out = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": {
                        "allow_failed_assertions": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(opted_out["isError"], false);

        // patch_node on failing output assertions also flags isError: true with report
        let patched_fail = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "patch_node",
                    "arguments": {
                        "action": "upsert",
                        "node": "b",
                        "node_def": { "op": "box", "size": [2.0, 2.0, 2.0] }
                    }
                }),
            )
            .unwrap();
        assert_eq!(patched_fail["isError"], true);
        let patched_payload: Value =
            serde_json::from_str(patched_fail["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(patched_payload["report"]["assertions_passed"], false);
    }

    #[test]
    fn mcp_bounds_sessions_with_lru_and_supports_close_session() {
        let mut srv = McpServer::new();
        for i in 0..(MAX_MCP_SESSIONS + 6) {
            // Re-touch s_0 periodically so it remains MRU while older untouched sessions evict
            if i == MAX_MCP_SESSIONS {
                let touch = srv
                    .dispatch_method(
                        "tools/call",
                        json!({
                            "name": "inspect_node",
                            "arguments": { "graph_id": "s_0" }
                        }),
                    )
                    .unwrap();
                assert_eq!(touch["isError"], false);
            }
            let res = srv
                .dispatch_method(
                    "tools/call",
                    json!({
                        "name": "eval_graph",
                        "arguments": {
                            "graph_id": format!("s_{i}"),
                            "graph": "[nodes.b]\nop = \"box\"\n[output]\ntarget = \"b\"\n"
                        }
                    }),
                )
                .unwrap();
            assert_eq!(res["isError"], false);
        }
        assert!(srv.sessions.len() <= MAX_MCP_SESSIONS);
        assert!(srv.sessions.contains_key("s_0"), "MRU session retained");
        assert!(
            !srv.sessions.contains_key("s_1"),
            "oldest LRU session evicted"
        );

        let close_res = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "close_session",
                    "arguments": { "graph_id": "s_0" }
                }),
            )
            .unwrap();
        assert_eq!(close_res["isError"], false);
        let close_payload: Value =
            serde_json::from_str(close_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(close_payload["result"]["closed"], true);
        assert!(!srv.sessions.contains_key("s_0"));
    }

    #[test]
    fn mcp_rejects_deep_chained_binary_expression_without_overflow() {
        let mut srv = McpServer::new();
        let long_chain = format!("1{}", " + 1".repeat(2500));
        let graph = format!(
            "[nodes.b]\nop = \"box\"\n[nodes.e]\nop = \"attrib_expr\"\ninputs = [\"b\"]\nname = \"x\"\nexpr = \"{long_chain}\"\n[output]\ntarget = \"e\"\n"
        );
        let res = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph": graph
                    }
                }),
            )
            .unwrap();
        assert_eq!(res["isError"], true);
        let text = res["content"][0]["text"].as_str().unwrap();
        assert!(
            text.contains("maximum depth"),
            "expected maximum depth error, got: {text}"
        );
    }

    #[test]
    fn mcp_preserves_session_on_failed_eval_and_readonly_overrides_and_parses_multi_header_frames()
    {
        let mut srv = McpServer::new();
        let init = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph_id": "atomic_s",
                        "graph": "[params]\nw = 2.0\n[nodes.b]\nop = \"box\"\nsize = [\"$w\", 1.0, 1.0]\n[output]\ntarget = \"b\"\n"
                    }
                }),
            )
            .unwrap();
        assert_eq!(init["isError"], false);

        // 1. Failing `eval_graph` (cyclic graph) on existing `graph_id` must NOT overwrite `atomic_s`
        let bad_reload = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph_id": "atomic_s",
                        "graph": "[nodes.a]\nop = \"transform\"\ninputs = [\"b\"]\n[nodes.b]\nop = \"transform\"\ninputs = [\"a\"]\n[output]\ntarget = \"a\"\n"
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad_reload["isError"], true);

        // 2. One-off `inspect_node` override (`w = 7.0`) evaluates at 7.0 without mutating stored session `w = 2.0`
        let temp_insp = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": {
                        "graph_id": "atomic_s",
                        "params": { "w": 7.0 }
                    }
                }),
            )
            .unwrap();
        assert_eq!(temp_insp["isError"], false);
        let temp_json: Value =
            serde_json::from_str(temp_insp["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!((temp_json["report"]["bounds"]["size"][0].as_f64().unwrap() - 7.0).abs() < 1e-4);

        let base_insp = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": { "graph_id": "atomic_s" }
                }),
            )
            .unwrap();
        let base_json: Value =
            serde_json::from_str(base_insp["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!((base_json["report"]["bounds"]["size"][0].as_f64().unwrap() - 2.0).abs() < 1e-4);

        // 3. Inverted focus_bounds rejected & uv_checker color_mode parses cleanly
        assert!(
            parse_render_options(&json!({ "focus_bounds": [2.0, 0.0, 0.0, 1.0, 1.0, 1.0] }))
                .is_err()
        );
        assert_eq!(
            parse_render_options(&json!({ "color_mode": "uv_checker" }))
                .unwrap()
                .color_mode,
            RenderColorMode::UvChecker
        );
        assert_eq!(
            parse_render_options(&json!({ "color_mode": "uv-checker" }))
                .unwrap()
                .color_mode,
            RenderColorMode::UvChecker
        );

        // 4. Multi-header RPC frame with Content-Type before Content-Length parses cleanly; mid-header EOF errors
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let wire = format!(
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut cursor = std::io::Cursor::new(wire.into_bytes());
        let (parsed_body, framing) = read_rpc_frame(&mut cursor).unwrap().unwrap();
        assert_eq!(parsed_body, body);
        assert!(framing == WireFraming::ContentLength);

        let truncated_hdr = b"Content-Length: 10\r\n".to_vec();
        let mut trunc_cursor = std::io::Cursor::new(truncated_hdr);
        assert!(read_rpc_frame(&mut trunc_cursor).is_err());
    }

    #[test]
    fn mcp_batch_patch_rename_save_compact_views_and_fuzzy_diagnostics_work() {
        let tmp = std::env::temp_dir().join(format!("polyi_mcp_batch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let mut srv = McpServer::with_root(&tmp).unwrap();

        // 1. Fuzzy diagnostic hints on unknown operator & unknown field
        let bad_op = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph": "[nodes.n1]\nop = \"bevl\"\n[output]\ntarget = \"n1\"\n"
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad_op["isError"], true);
        let bad_op_msg = bad_op["content"][0]["text"].as_str().unwrap();
        assert!(
            bad_op_msg.contains("did you mean 'bevel'"),
            "expected fuzzy op hint, got: {bad_op_msg}"
        );

        let bad_field = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph": "[nodes.b]\nop = \"box\"\n[nodes.f]\nop = \"fuse\"\ninputs = [\"b\"]\ntolerance = 0.01\n[output]\ntarget = \"f\"\n"
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad_field["isError"], true);
        let bad_field_msg = bad_field["content"][0]["text"].as_str().unwrap();
        assert!(
            bad_field_msg.contains("unknown parameter 'tolerance'")
                && bad_field_msg.contains("distance"),
            "expected valid fields & hint on unknown parameter, got: {bad_field_msg}"
        );

        // 2. Initialize clean parameterized white-model session
        let init = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph_id": "clay_s",
                        "graph": "[params]\nw = 1.6\n[nodes.raw_box]\nop = \"box\"\nsize = [\"$w\", 1.0, 1.0]\ncenter = [0.0, 0.5, 0.0]\n[output]\ntarget = \"raw_box\"\n",
                        "compact_report": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(init["isError"], false);
        let init_txt = init["content"][0]["text"].as_str().unwrap();
        assert!(
            !init_txt.contains('\n'),
            "compact_report should emit single-line JSON"
        );

        // 3. Atomic batch patch: rename node -> add bevel + clay tag -> update params -> update output -> save_path + render turntable!
        let batch_res = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "patch_node",
                    "arguments": {
                        "graph_id": "clay_s",
                        "action": "batch",
                        "patches": [
                            { "action": "rename", "from": "raw_box", "to": "base_block" },
                            {
                                "action": "upsert",
                                "node": "beveled",
                                "node_def": { "op": "bevel", "inputs": ["base_block"], "width": 0.06, "segments": 2 }
                            },
                            {
                                "action": "upsert",
                                "node": "clay_out",
                                "node_def": {
                                    "op": "attrib_create",
                                    "inputs": ["beveled"],
                                    "domain": "primitive",
                                    "name": "material",
                                    "value": "white_model"
                                }
                            },
                            { "action": "set_params", "params": { "w": 2.2 } },
                            {
                                "action": "set_output",
                                "output": {
                                    "target": "clay_out",
                                    "assertions": ["is_watertight == true", "is_manifold == true"]
                                }
                            }
                        ],
                        "save_path": "saved_clay.toml",
                        "render_path": "turntable.png",
                        "color_mode": "clay",
                        "views": "turntable",
                        "compact_report": true,
                        "overwrite": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(batch_res["isError"], false, "batch failed: {batch_res}");
        let batch_json: Value =
            serde_json::from_str(batch_res["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(batch_json["report"]["assertions_passed"], true);
        assert_eq!(
            batch_json["report"]["craft_hints"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        assert!((batch_json["report"]["bounds"]["size"][0].as_f64().unwrap() - 2.2).abs() < 1e-3);

        // Verify saved TOML reloads identically with `$w` template preserved!
        let saved_toml = fs::read_to_string(tmp.join("saved_clay.toml")).unwrap();
        assert!(
            saved_toml.contains("$w"),
            "saved TOML must preserve parameter template: {saved_toml}"
        );
        let reloaded = GraphIr::from_toml_str(&saved_toml).unwrap();
        assert!(reloaded.nodes.contains_key("base_block"));
        assert!(!reloaded.nodes.contains_key("raw_box"));
        assert!(tmp.join("turntable.png").exists());

        // 4. Orbit6 (3x2) and Diagnostic view presets via render_sheet
        let orbit6 = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "render_sheet",
                    "arguments": {
                        "graph_id": "clay_s",
                        "output_path": "orbit6.png",
                        "color_mode": "clay",
                        "views": "orbit6",
                        "size": 512,
                        "overwrite": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(orbit6["isError"], false);

        let diag = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "render_sheet",
                    "arguments": {
                        "graph_id": "clay_s",
                        "output_path": "diag.png",
                        "views": "diagnostic",
                        "size": 512,
                        "overwrite": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(diag["isError"], false);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mcp_supports_checkpoints_rollback_inspection_profiles_report_cache_and_roundtrip_verify() {
        let tmp = std::env::temp_dir().join(format!(
            "polyinvoker_mcp_v021_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let mut srv = McpServer::with_root(&tmp).unwrap();

        let toml_src = r#"
[params]
gap = 0.0

[nodes.a]
op = "box"
size = [0.10, 0.10, 0.10]
center = [0.0, 0.05, 0.0]

[nodes.b]
op = "box"
size = [0.10, 0.10, 0.10]
center = [0.0, "$eval(0.15 + gap)", 0.0]

[nodes.asm]
op = "merge"
inputs = ["a", "b"]

[output]
target = "asm"
assertions = ["floating_components == 0"]
"#;

        // 1. Initial eval with mechanical profile passes and populates report cache
        let r1 = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "eval_graph",
                    "arguments": {
                        "graph_id": "mech",
                        "graph": toml_src,
                        "inspection_profile": "mechanical",
                        "compact_report": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(r1["isError"], false);
        let j1: Value = serde_json::from_str(r1["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(j1["report"]["report_cache_hit"], false);

        // 2. Re-inspecting identical geometry hits GeoReport cache (0.0 ms inspect time)
        let r_hit = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": {
                        "graph_id": "mech",
                        "inspection_profile": "mechanical",
                        "compact_report": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(r_hit["isError"], false);
        let j_hit: Value =
            serde_json::from_str(r_hit["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(j_hit["report"]["report_cache_hit"], true);
        assert_eq!(j_hit["report"]["inspect_time_ms"], 0.0);

        // 3. Save a checkpoint
        let cp = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "patch_node",
                    "arguments": {
                        "graph_id": "mech",
                        "action": "checkpoint",
                        "checkpoint": "baseline"
                    }
                }),
            )
            .unwrap();
        assert_eq!(cp["isError"], false);

        // 4. Introduce a 2 mm gap with rollback_on_failure=true -> assertion fails AND session rolls back!
        let bad = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "patch_node",
                    "arguments": {
                        "graph_id": "mech",
                        "action": "set_params",
                        "params": { "gap": 0.002 },
                        "inspection_profile": "mechanical",
                        "rollback_on_failure": true,
                        "compact_report": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad["isError"], true);
        let j_bad: Value =
            serde_json::from_str(bad["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(j_bad["rolled_back"], true);
        assert_eq!(j_bad["report"]["topology_health"]["floating_components"], 1);

        // Confirm session stayed at gap=0.0 (rolled back!)
        let check_after_rb = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": {
                        "graph_id": "mech",
                        "inspection_profile": "mechanical",
                        "compact_report": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(check_after_rb["isError"], false);
        let j_after: Value =
            serde_json::from_str(check_after_rb["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(
            j_after["report"]["topology_health"]["floating_components"],
            0
        );

        // 5. Mutate with allow_failed_assertions=true, render auto_focus_path, then restore checkpoint!
        let bad_keep = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "patch_node",
                    "arguments": {
                        "graph_id": "mech",
                        "action": "set_params",
                        "params": { "gap": 0.002 },
                        "inspection_profile": "mechanical",
                        "allow_failed_assertions": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(bad_keep["isError"], false);

        let af = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "inspect_node",
                    "arguments": {
                        "graph_id": "mech",
                        "inspection_profile": "mechanical",
                        "allow_failed_assertions": true,
                        "auto_focus_path": "anomaly.png",
                        "overwrite": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(af["isError"], false);
        assert!(tmp.join("anomaly.png").exists());

        let restored = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "patch_node",
                    "arguments": {
                        "graph_id": "mech",
                        "action": "restore",
                        "checkpoint": "baseline",
                        "inspection_profile": "mechanical",
                        "compact_report": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(restored["isError"], false);
        let j_rest: Value =
            serde_json::from_str(restored["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(
            j_rest["report"]["topology_health"]["floating_components"],
            0
        );

        // 6. Export with verify_roundtrip=true verifies exported GLB round-trips cleanly
        let exp = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "export_asset",
                    "arguments": {
                        "graph_id": "mech",
                        "output_path": "mech.glb",
                        "quantize": true,
                        "verify_roundtrip": true,
                        "inspection_profile": "mechanical",
                        "overwrite": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(exp["isError"], false, "verify_roundtrip failed: {exp}");
        let j_exp: Value =
            serde_json::from_str(exp["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(j_exp["roundtrip_regressed"], false);
        assert_eq!(j_exp["roundtrip_health"]["is_manifold"], true);
        assert!(j_exp["export_time_ms"].is_number());

        // 7. Standalone `validate_asset` works directly on exported external `.glb` meshes
        let val_glb = srv
            .dispatch_method(
                "tools/call",
                json!({
                    "name": "validate_asset",
                    "arguments": {
                        "path": "mech.glb",
                        "inspection_profile": "mechanical",
                        "detect_intersections": true,
                        "strict": true
                    }
                }),
            )
            .unwrap();
        assert_eq!(
            val_glb["isError"], false,
            "validate_asset failed: {val_glb}"
        );
        let j_val: Value =
            serde_json::from_str(val_glb["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(j_val["passed"], true);
        assert_eq!(j_val["strict_passed"], true);
        assert_eq!(j_val["summary"]["error_count"], 0);
        assert_eq!(j_val["summary"]["warning_count"], 0);

        let _ = fs::remove_dir_all(&tmp);
    }
}
