use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, anyhow, bail};
use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_geo::Geometry;
use polyinvoker_inspect::{GeoReport, inspect_geometry};
use polyinvoker_io::{
    EngineTarget, GlbExportOptions, GlbImportOptions, import_glb_file_with_options, to_glb_bytes,
    to_glb_bytes_with_options, to_usda_string,
};
use serde::Deserialize;
use serde_json::{Value, json};

const PREVIEW_HTML: &str = include_str!("preview.html");

pub const BUILTIN_DEMOS: &[(&str, &str)] = &[
    (
        "fractured_pillar",
        include_str!("../demos/fractured_pillar.toml"),
    ),
    (
        "smart_mask_shrine",
        include_str!("../demos/smart_mask_shrine.toml"),
    ),
    ("rope_bridge", include_str!("../demos/rope_bridge.toml")),
    ("stone_archway", include_str!("../demos/stone_archway.toml")),
    ("stylized_tree", include_str!("../demos/stylized_tree.toml")),
    (
        "clay_chronometer",
        include_str!("../demos/clay_chronometer.toml"),
    ),
];

pub fn resolve_builtin_demo(name: &str) -> Result<(&'static str, &'static str)> {
    let key = name.trim().to_ascii_lowercase().replace('-', "_");
    for &(demo_name, src) in BUILTIN_DEMOS {
        if key == demo_name {
            return Ok((demo_name, src));
        }
    }
    let names: Vec<&str> = BUILTIN_DEMOS.iter().map(|(n, _)| *n).collect();
    bail!(
        "unknown built-in demo '{}' (available demos: {})",
        name,
        names.join(", ")
    );
}
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_LINES: usize = 64;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONCURRENT_HTTP_CONNS: usize = 64;
const MAX_SERVE_GRAPH_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SERVE_GLB_FILE_BYTES: u64 = 256 * 1024 * 1024;
const DISK_POLL_MIN_INTERVAL: Duration = Duration::from_millis(200);

struct HttpConnPermit(Arc<AtomicUsize>);

impl Drop for HttpConnPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewRenderer {
    Offline,
    ThreeJs,
}

impl PreviewRenderer {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Offline => "offline",
            Self::ThreeJs => "threejs",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub input: PathBuf,
    pub demo: Option<String>,
    pub node: Option<String>,
    pub params: Vec<String>,
    pub host: String,
    pub port: u16,
    pub renderer: PreviewRenderer,
    pub open: bool,
    pub root: Option<PathBuf>,
}

#[derive(Clone)]
enum SourceKind {
    GraphFile {
        path: PathBuf,
        last_mtime: Option<SystemTime>,
        last_bytes: Vec<u8>,
        last_checked: Instant,
    },
    GraphStdin,
    BuiltinDemo,
    StaticGlb {
        path: PathBuf,
        raw_bytes: Vec<u8>,
        last_mtime: Option<SystemTime>,
        last_checked: Instant,
    },
}

struct ServeState {
    title: String,
    source_kind: SourceKind,
    default_renderer: PreviewRenderer,
    engine: DagEngine,
    sandbox_root: Option<PathBuf>,
    template_ir: Option<GraphIr>,
    default_params: BTreeMap<String, Value>,
    active_params: BTreeMap<String, Value>,
    active_target: Option<String>,
    available_nodes: Vec<String>,
    current_geometry: Arc<Geometry>,
    current_report: GeoReport,
    current_glb_bytes: Arc<Vec<u8>>,
    revision: u64,
    last_error: Option<String>,
    allowed_bind_host: String,
}

pub struct RunningPreviewServer {
    pub port: u16,
    pub url: String,
    addr: SocketAddr,
    state: Arc<Mutex<ServeState>>,
    #[allow(dead_code)]
    update_lock: Arc<Mutex<()>>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<thread::JoinHandle<()>>,
}

impl RunningPreviewServer {
    pub fn start(opts: ServeOptions) -> Result<Self> {
        let mut initial_state = ServeState::initialize(&opts)?;
        initial_state.allowed_bind_host = opts.host.clone();
        let bind_addr = if opts.host.contains(':') && !opts.host.starts_with('[') {
            format!("[{}]:{}", opts.host, opts.port)
        } else {
            format!("{}:{}", opts.host, opts.port)
        };
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("failed to bind preview HTTP server on '{bind_addr}'"))?;
        let local_addr = listener.local_addr()?;
        let port = local_addr.port();
        let display_host = match opts.host.as_str() {
            "0.0.0.0" => "127.0.0.1",
            "::" | "[::]" => "[::1]",
            h if h.contains(':') && !h.starts_with('[') => {
                // Format IPv6 bracketed in URL below
                h
            }
            h => h,
        };
        let url = if display_host.contains(':') && !display_host.starts_with('[') {
            format!("http://[{display_host}]:{port}/")
        } else {
            format!("http://{display_host}:{port}/")
        };

        let state = Arc::new(Mutex::new(initial_state));
        let update_lock = Arc::new(Mutex::new(()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let active_conns = Arc::new(AtomicUsize::new(0));

        let state_bg = Arc::clone(&state);
        let update_bg = Arc::clone(&update_lock);
        let shutdown_bg = Arc::clone(&shutdown);
        let conns_bg = Arc::clone(&active_conns);
        let accept_thread = thread::spawn(move || {
            for stream in listener.incoming() {
                if shutdown_bg.load(Ordering::Acquire) {
                    break;
                }
                match stream {
                    Ok(mut sock) => {
                        let prev = conns_bg.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_HTTP_CONNS {
                            conns_bg.fetch_sub(1, Ordering::AcqRel);
                            let _ = sock.set_write_timeout(Some(Duration::from_secs(1)));
                            let _ = write_http_response(
                                &mut sock,
                                503,
                                "Service Unavailable",
                                "text/plain; charset=utf-8",
                                b"Too many concurrent connections",
                                None,
                            );
                            continue;
                        }
                        let permit = HttpConnPermit(Arc::clone(&conns_bg));
                        let st = Arc::clone(&state_bg);
                        let ul = Arc::clone(&update_bg);
                        let _ = thread::Builder::new().name("polyi-http".to_string()).spawn(
                            move || {
                                let _permit = permit;
                                let _ = handle_connection(sock, st, ul);
                            },
                        );
                    }
                    Err(_) => {
                        if shutdown_bg.load(Ordering::Acquire) {
                            break;
                        }
                    }
                }
            }
        });

        Ok(Self {
            port,
            url,
            addr: local_addr,
            state,
            update_lock,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let wake_ip = if self.addr.ip().is_unspecified() {
            match self.addr.ip() {
                IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
                IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
            }
        } else {
            self.addr.ip()
        };
        let wake_addr = SocketAddr::new(wake_ip, self.port);
        let _ = TcpStream::connect_timeout(&wake_addr, Duration::from_millis(200));
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }

    pub fn current_revision(&self) -> u64 {
        lock_state(&self.state).revision
    }
}

impl Drop for RunningPreviewServer {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn run_serve(opts: ServeOptions) -> Result<()> {
    let input_label = if let Some(ref d) = opts.demo {
        format!("built-in demo '{d}'")
    } else {
        opts.input.display().to_string()
    };
    let renderer_label = opts.renderer.as_str();
    let should_open = opts.open;
    let is_loopback = is_loopback_host(&opts.host);

    let mut server = RunningPreviewServer::start(opts)?;
    println!("PolyInvoker Web Preview Studio");
    println!("  Source:   {input_label}");
    println!("  Renderer: {renderer_label} (switchable in toolbar)");
    println!("  URL:      {}", server.url);
    if !is_loopback {
        eprintln!(
            "WARNING: listening on non-loopback address exposes unauthenticated local geometry evaluation over the network!"
        );
    }
    println!("Press Ctrl+C to stop.");

    if should_open && let Err(e) = open_in_browser(&server.url) {
        eprintln!("warning: could not open browser automatically: {e:#}");
    }

    let handle = server.accept_thread.take();
    if let Some(h) = handle {
        let _ = h.join();
    }
    Ok(())
}

fn open_in_browser(url: &str) -> Result<()> {
    #[cfg(target_os = "linux")]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };

    cmd.spawn()
        .with_context(|| format!("failed to launch system browser for {url}"))?;
    Ok(())
}

fn is_glb_or_gltf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "glb" | "gltf"))
}

fn lock_state(state: &Mutex<ServeState>) -> std::sync::MutexGuard<'_, ServeState> {
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn evaluate_graph_target(
    engine: &DagEngine,
    ir: &GraphIr,
    overrides: &BTreeMap<String, Value>,
    target_override: Option<&str>,
) -> Result<(String, Arc<Geometry>, GeoReport, Vec<u8>)> {
    crate::run_with_panic_boundary("graph evaluation", || {
        let resolved = ir.with_params(overrides)?;
        let expanded = resolved.expand_subgraphs()?;
        let target = target_override
            .map(String::from)
            .or_else(|| resolved.output.as_ref().map(|o| o.target.clone()))
            .or_else(|| {
                if expanded.nodes.len() == 1 {
                    expanded.nodes.keys().next().cloned()
                } else {
                    None
                }
            })
            .ok_or_else(|| anyhow!("no target node specified and graph has no [output].target"))?;

        let assertions: Vec<String> = match (&target_override, &resolved.output) {
            (None, Some(o)) => o.assertions.clone(),
            (Some(t), Some(o)) if o.target == *t => o.assertions.clone(),
            _ => Vec::new(),
        };

        let out = engine.eval_node(resolved.as_ref(), &target, &assertions)?;
        let glb = to_glb_bytes_with_options(&out.geometry, GlbExportOptions::compact_instanced())?;
        Ok((target, out.geometry, out.report, glb))
    })
}

fn load_static_glb_preview(path: &Path, title: &str) -> Result<(Geometry, GeoReport, Vec<u8>)> {
    crate::run_with_panic_boundary("glb preview import", || {
        let t0 = Instant::now();
        let geo = import_glb_file_with_options(path, &GlbImportOptions::default())
            .with_context(|| format!("failed to import '{}'", path.display()))?;
        let report =
            inspect_geometry(title, &geo, t0.elapsed().as_secs_f64() * 1000.0, false, &[])?;
        let glb_bytes = if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
        {
            fs::read(path).with_context(|| format!("failed to read '{}'", path.display()))?
        } else {
            to_glb_bytes(&geo)?
        };
        Ok((geo, report, glb_bytes))
    })
}

impl ServeState {
    fn initialize(opts: &ServeOptions) -> Result<Self> {
        let sandbox_root = if let Some(root_dir) = &opts.root {
            let canon = fs::canonicalize(root_dir)
                .with_context(|| format!("invalid serve sandbox root '{}'", root_dir.display()))?;
            if !canon.is_dir() {
                bail!(
                    "serve sandbox root '{}' is not a directory",
                    canon.display()
                );
            }
            Some(canon)
        } else if opts.demo.is_some() || opts.input == Path::new("-") {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            Some(fs::canonicalize(&cwd).unwrap_or(cwd))
        } else {
            let canon_in = fs::canonicalize(&opts.input).with_context(|| {
                format!(
                    "input '{}' does not exist or cannot be canonicalized",
                    opts.input.display()
                )
            })?;
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            if let Ok(canon_cwd) = fs::canonicalize(&cwd)
                && canon_in.starts_with(&canon_cwd)
            {
                Some(canon_cwd)
            } else {
                canon_in.parent().map(Path::to_path_buf)
            }
        };

        if let Some(ref root) = sandbox_root
            && opts.demo.is_none()
            && opts.input != Path::new("-")
        {
            let canon_in = fs::canonicalize(&opts.input).with_context(|| {
                format!(
                    "input '{}' does not exist or cannot be canonicalized",
                    opts.input.display()
                )
            })?;
            if !canon_in.starts_with(root) {
                bail!(
                    "refusing input '{}': outside configured serve --root '{}'",
                    opts.input.display(),
                    root.display()
                );
            }
        }

        let (title, demo_src) = if let Some(ref demo_name) = opts.demo {
            let (canon_name, src) = resolve_builtin_demo(demo_name)?;
            (format!("{canon_name}.toml"), Some(src))
        } else if opts.input == Path::new("-") {
            ("stdin".to_string(), None)
        } else {
            let t = opts
                .input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| opts.input.display().to_string());
            (t, None)
        };

        if demo_src.is_none() && opts.input != Path::new("-") && is_glb_or_gltf_path(&opts.input) {
            if !opts.params.is_empty() {
                bail!("--param overrides are only supported for Graph IR (.toml/.json) inputs");
            }
            let meta = fs::metadata(&opts.input)
                .with_context(|| format!("failed to stat '{}'", opts.input.display()))?;
            if meta.len() > MAX_SERVE_GLB_FILE_BYTES {
                bail!(
                    "input '{}' ({} bytes) exceeds safety limit ({MAX_SERVE_GLB_FILE_BYTES} bytes)",
                    opts.input.display(),
                    meta.len()
                );
            }
            let mtime = meta.modified().ok();
            let raw_bytes = fs::read(&opts.input)
                .with_context(|| format!("failed to read '{}'", opts.input.display()))?;
            let (geo, report, glb_bytes) = load_static_glb_preview(&opts.input, &title)?;
            return Ok(Self {
                title,
                source_kind: SourceKind::StaticGlb {
                    path: opts.input.clone(),
                    raw_bytes,
                    last_mtime: mtime,
                    last_checked: Instant::now(),
                },
                default_renderer: opts.renderer,
                engine: DagEngine::new(),
                sandbox_root,
                template_ir: None,
                default_params: BTreeMap::new(),
                active_params: BTreeMap::new(),
                active_target: None,
                available_nodes: Vec::new(),
                current_geometry: Arc::new(geo),
                current_report: report,
                current_glb_bytes: Arc::new(glb_bytes),
                revision: 1,
                last_error: None,
                allowed_bind_host: opts.host.clone(),
            });
        }

        let (mut ir, source_kind) = if let Some(src) = demo_src {
            let ir = GraphIr::parse_auto(src)?;
            (ir, SourceKind::BuiltinDemo)
        } else if opts.input == Path::new("-") {
            let mut buf = String::new();
            std::io::stdin()
                .take(MAX_SERVE_GRAPH_FILE_BYTES + 1)
                .read_to_string(&mut buf)
                .context("failed to read Graph IR from stdin")?;
            if buf.len() as u64 > MAX_SERVE_GRAPH_FILE_BYTES {
                bail!("stdin Graph IR exceeds safety limit ({MAX_SERVE_GRAPH_FILE_BYTES} bytes)");
            }
            let ir = GraphIr::parse_auto(&buf)?;
            (ir, SourceKind::GraphStdin)
        } else {
            let meta = fs::metadata(&opts.input)
                .with_context(|| format!("failed to stat '{}'", opts.input.display()))?;
            if meta.len() > MAX_SERVE_GRAPH_FILE_BYTES {
                bail!(
                    "graph file '{}' ({} bytes) exceeds safety limit ({MAX_SERVE_GRAPH_FILE_BYTES} bytes)",
                    opts.input.display(),
                    meta.len()
                );
            }
            let mtime = meta.modified().ok();
            let bytes = fs::read(&opts.input)
                .with_context(|| format!("failed to read '{}'", opts.input.display()))?;
            let ir = GraphIr::from_file(&opts.input)?;
            (
                ir,
                SourceKind::GraphFile {
                    path: opts.input.clone(),
                    last_mtime: mtime,
                    last_bytes: bytes,
                    last_checked: Instant::now(),
                },
            )
        };
        if let Some(ref root) = sandbox_root {
            ir.set_sandbox_root(root);
        }

        let cli_overrides = crate::parse_param_overrides(&opts.params, &ir)?;
        let default_params = ir.params.clone();
        let mut active_params = default_params.clone();
        for (k, v) in cli_overrides {
            active_params.insert(k, v);
        }

        let engine = DagEngine::new();
        let available_nodes = ir
            .topological_order()
            .unwrap_or_else(|_| ir.nodes.keys().cloned().collect());
        let (target, geometry, report, glb_bytes) =
            evaluate_graph_target(&engine, &ir, &active_params, opts.node.as_deref())?;

        Ok(Self {
            title,
            source_kind,
            default_renderer: opts.renderer,
            engine,
            sandbox_root,
            template_ir: Some(ir),
            default_params,
            active_params,
            active_target: Some(target),
            available_nodes,
            current_geometry: geometry,
            current_report: report,
            current_glb_bytes: Arc::new(glb_bytes),
            revision: 1,
            last_error: None,
            allowed_bind_host: opts.host.clone(),
        })
    }

    fn state_json(&self) -> Value {
        let source_type = match &self.source_kind {
            SourceKind::GraphFile { .. } => "graph_file",
            SourceKind::GraphStdin => "graph_stdin",
            SourceKind::BuiltinDemo => "builtin_demo",
            SourceKind::StaticGlb { .. } => "static_glb",
        };
        let meta = self.template_ir.as_ref().and_then(|ir| ir.meta.as_ref());
        let param_specs = self.template_ir.as_ref().map(|ir| &ir.param_specs);
        let presets = self.template_ir.as_ref().map(|ir| &ir.presets);
        let param_types: BTreeMap<&str, &'static str> = self
            .default_params
            .iter()
            .map(|(k, v)| {
                let ty = match v {
                    Value::Null => "null",
                    Value::Bool(_) => "bool",
                    Value::Number(n) => {
                        if n.is_i64() || n.is_u64() {
                            "int"
                        } else {
                            "float"
                        }
                    }
                    Value::String(_) => "string",
                    Value::Array(_) => "array",
                    Value::Object(_) => "object",
                };
                (k.as_str(), ty)
            })
            .collect();
        json!({
            "revision": self.revision,
            "title": self.title,
            "source_kind": source_type,
            "default_renderer": self.default_renderer.as_str(),
            "target": self.active_target,
            "available_nodes": self.available_nodes,
            "meta": meta,
            "default_params": self.default_params,
            "param_types": param_types,
            "param_specs": param_specs,
            "presets": presets,
            "params": self.active_params,
            "report": self.current_report,
            "glb_bytes": self.current_glb_bytes.len(),
            "error": self.last_error,
        })
    }
}

#[derive(Deserialize)]
struct EvalRequest {
    #[serde(default)]
    params: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    reset_params: bool,
}

fn try_reload_from_disk_lockfree(state: &Arc<Mutex<ServeState>>, update_lock: &Arc<Mutex<()>>) {
    let Ok(_update_guard) = update_lock.try_lock() else {
        return;
    };
    let (source_snapshot, title, engine, sandbox_root, prev_defaults, prev_active, prev_target) = {
        let mut st = lock_state(state);
        let should_poll = match &mut st.source_kind {
            SourceKind::GraphStdin | SourceKind::BuiltinDemo => false,
            SourceKind::StaticGlb { last_checked, .. }
            | SourceKind::GraphFile { last_checked, .. } => {
                if last_checked.elapsed() < DISK_POLL_MIN_INTERVAL {
                    false
                } else {
                    *last_checked = Instant::now();
                    true
                }
            }
        };
        if !should_poll {
            return;
        }
        (
            st.source_kind.clone(),
            st.title.clone(),
            st.engine.clone(),
            st.sandbox_root.clone(),
            st.default_params.clone(),
            st.active_params.clone(),
            st.active_target.clone(),
        )
    };

    match source_snapshot {
        SourceKind::GraphStdin | SourceKind::BuiltinDemo => {}
        SourceKind::StaticGlb {
            path,
            raw_bytes,
            last_mtime,
            ..
        } => {
            if let Some(ref root) = sandbox_root {
                let Ok(canon_root) = fs::canonicalize(root) else {
                    return;
                };
                let Ok(canon_file) = fs::canonicalize(&path) else {
                    return;
                };
                if !canon_file.starts_with(&canon_root) {
                    let mut st = lock_state(state);
                    st.last_error = Some(format!(
                        "refusing to reload '{}': path escapes sandbox root",
                        path.display()
                    ));
                    st.revision += 1;
                    return;
                }
            }
            let Ok(meta) = fs::metadata(&path) else {
                return;
            };
            if !meta.is_file() {
                return;
            }
            if meta.len() > MAX_SERVE_GLB_FILE_BYTES {
                let mut st = lock_state(state);
                st.last_error = Some(format!(
                    "glTF/GLB file size ({} bytes) exceeds safety limit ({MAX_SERVE_GLB_FILE_BYTES} bytes)",
                    meta.len()
                ));
                st.revision += 1;
                return;
            }
            let cur_mtime = meta.modified().ok();
            let Ok(bytes) = fs::read(&path) else {
                return;
            };
            if cur_mtime == last_mtime && bytes == raw_bytes {
                return;
            }
            if bytes == raw_bytes {
                let mut st = lock_state(state);
                if let SourceKind::StaticGlb { last_mtime: lm, .. } = &mut st.source_kind {
                    *lm = cur_mtime;
                }
                return;
            }
            let preview_res = load_static_glb_preview(&path, &title);
            let mut st = lock_state(state);
            if let SourceKind::StaticGlb {
                last_mtime: lm,
                raw_bytes: rb,
                ..
            } = &mut st.source_kind
            {
                *lm = cur_mtime;
                *rb = bytes;
            }
            match preview_res {
                Ok((geo, report, glb)) => {
                    st.current_geometry = Arc::new(geo);
                    st.current_report = report;
                    st.current_glb_bytes = Arc::new(glb);
                    st.last_error = None;
                    st.revision += 1;
                }
                Err(e) => {
                    st.last_error = Some(format!("{e:#}"));
                    st.revision += 1;
                }
            }
        }
        SourceKind::GraphFile {
            path,
            last_mtime,
            last_bytes,
            ..
        } => {
            if let Some(ref root) = sandbox_root {
                let Ok(canon_root) = fs::canonicalize(root) else {
                    return;
                };
                let Ok(canon_file) = fs::canonicalize(&path) else {
                    return;
                };
                if !canon_file.starts_with(&canon_root) {
                    let mut st = lock_state(state);
                    st.last_error = Some(format!(
                        "refusing to reload '{}': path escapes sandbox root",
                        path.display()
                    ));
                    st.revision += 1;
                    return;
                }
            }
            let Ok(meta) = fs::metadata(&path) else {
                return;
            };
            if !meta.is_file() {
                return;
            }
            if meta.len() > MAX_SERVE_GRAPH_FILE_BYTES {
                let mut st = lock_state(state);
                st.last_error = Some(format!(
                    "graph file size ({} bytes) exceeds safety limit ({MAX_SERVE_GRAPH_FILE_BYTES} bytes)",
                    meta.len()
                ));
                st.revision += 1;
                return;
            }
            let cur_mtime = meta.modified().ok();
            let Ok(bytes) = fs::read(&path) else {
                return;
            };
            if cur_mtime == last_mtime && bytes == last_bytes {
                return;
            }
            if bytes == last_bytes {
                let mut st = lock_state(state);
                if let SourceKind::GraphFile { last_mtime: lm, .. } = &mut st.source_kind {
                    *lm = cur_mtime;
                }
                return;
            }

            let bytes_copy = bytes.clone();
            let src = match String::from_utf8(bytes) {
                Ok(s) => s,
                Err(e) => {
                    let mut st = lock_state(state);
                    if let SourceKind::GraphFile {
                        last_mtime: lm,
                        last_bytes: lb,
                        ..
                    } = &mut st.source_kind
                    {
                        *lm = cur_mtime;
                        *lb = bytes_copy;
                    }
                    st.last_error = Some(format!("invalid UTF-8 in graph file: {e}"));
                    st.revision += 1;
                    return;
                }
            };
            let base_dir = path
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .map(Path::to_path_buf);
            let parsed = match GraphIr::parse_auto(&src) {
                Ok(mut ir) => {
                    if let Some(dir) = base_dir {
                        ir = ir.with_base_dir(dir);
                    }
                    if let Some(ref root) = sandbox_root {
                        ir.set_sandbox_root(root);
                    }
                    ir
                }
                Err(e) => {
                    let mut st = lock_state(state);
                    if let SourceKind::GraphFile {
                        last_mtime: lm,
                        last_bytes: lb,
                        ..
                    } = &mut st.source_kind
                    {
                        *lm = cur_mtime;
                        *lb = bytes_copy;
                    }
                    st.last_error = Some(format!("{e:#}"));
                    st.revision += 1;
                    return;
                }
            };

            let new_defaults = parsed.params.clone();
            let mut next_active = new_defaults.clone();
            for (k, new_def) in &new_defaults {
                if prev_defaults.get(k) == Some(new_def)
                    && let Some(cur_val) = prev_active.get(k)
                    && parsed
                        .param_specs
                        .get(k)
                        .is_none_or(|sp| sp.validate_value(k, cur_val).is_ok())
                {
                    next_active.insert(k.clone(), cur_val.clone());
                }
            }

            let avail = parsed
                .topological_order()
                .unwrap_or_else(|_| parsed.nodes.keys().cloned().collect());
            let next_target = prev_target
                .as_deref()
                .filter(|t| parsed.nodes.contains_key(*t))
                .map(String::from);

            let eval_res =
                evaluate_graph_target(&engine, &parsed, &next_active, next_target.as_deref());

            let mut st = lock_state(state);
            if let SourceKind::GraphFile {
                last_mtime: lm,
                last_bytes: lb,
                ..
            } = &mut st.source_kind
            {
                *lm = cur_mtime;
                *lb = bytes_copy;
            }
            match eval_res {
                Ok((target, geo, report, glb)) => {
                    st.template_ir = Some(parsed);
                    st.default_params = new_defaults;
                    st.active_params = next_active;
                    st.available_nodes = avail;
                    st.active_target = Some(target);
                    st.current_geometry = geo;
                    st.current_report = report;
                    st.current_glb_bytes = Arc::new(glb);
                    st.last_error = None;
                    st.revision += 1;
                }
                Err(e) => {
                    let fallback_target = next_target.or_else(|| {
                        parsed
                            .output
                            .as_ref()
                            .map(|o| o.target.clone())
                            .filter(|t| parsed.nodes.contains_key(t))
                    });
                    st.template_ir = Some(parsed);
                    st.default_params = new_defaults.clone();
                    st.active_params = new_defaults;
                    st.available_nodes = avail;
                    st.active_target = fallback_target;
                    st.last_error = Some(format!("{e:#}"));
                    st.revision += 1;
                }
            }
        }
    }
}

fn apply_eval_request_lockfree(
    state: &Arc<Mutex<ServeState>>,
    update_lock: &Arc<Mutex<()>>,
    req: EvalRequest,
) -> Result<Value> {
    let _update_guard = update_lock.lock().unwrap_or_else(|p| p.into_inner());
    let (ir, engine, default_params, active_params, active_target) = {
        let st = lock_state(state);
        let Some(ir) = st.template_ir.clone() else {
            bail!(
                "interactive parameter evaluation is only available for Graph IR (.toml/.json) inputs"
            );
        };
        (
            ir,
            st.engine.clone(),
            st.default_params.clone(),
            st.active_params.clone(),
            st.active_target.clone(),
        )
    };

    let mut next_params = if req.reset_params || req.preset.is_some() {
        default_params
    } else {
        active_params
    };
    if let Some(ref preset_name) = req.preset {
        let preset_vals = ir.presets.get(preset_name).ok_or_else(|| {
            anyhow!(
                "unknown preset '{preset_name}' (available: {:?})",
                ir.presets.keys().collect::<Vec<_>>()
            )
        })?;
        for (k, v) in preset_vals {
            next_params.insert(k.clone(), v.clone());
        }
    }
    if let Some(patch) = req.params {
        for (k, v) in patch {
            next_params.insert(k, v);
        }
    }

    let target_override = req.target.as_deref().or(active_target.as_deref());
    let (target, geo, report, glb) =
        evaluate_graph_target(&engine, &ir, &next_params, target_override)?;

    let mut st = lock_state(state);
    st.active_params = next_params;
    st.active_target = Some(target);
    st.current_geometry = geo;
    st.current_report = report;
    st.current_glb_bytes = Arc::new(glb);
    st.last_error = None;
    st.revision += 1;
    let mut state_val = st.state_json();
    if let Some(obj) = state_val.as_object_mut() {
        obj.insert("ok".to_string(), Value::Bool(true));
    }
    Ok(state_val)
}

fn is_loopback_host(host: &str) -> bool {
    let clean = host.trim().trim_start_matches('[').trim_end_matches(']');
    clean.eq_ignore_ascii_case("localhost") || clean == "127.0.0.1" || clean == "::1"
}

fn read_http_line_bounded<R: BufRead + Read>(reader: &mut R, max_len: usize) -> Result<String> {
    let mut buf = String::new();
    let n = reader
        .by_ref()
        .take((max_len + 1) as u64)
        .read_line(&mut buf)?;
    if n > max_len {
        bail!("HTTP header line exceeds safety limit ({max_len} bytes)");
    }
    Ok(buf)
}

fn is_allowed_host_authority(
    authority: &str,
    allowed_bind_host: &str,
    peer_is_loopback: bool,
    local_ip: Option<IpAddr>,
) -> bool {
    let clean = authority.trim().to_ascii_lowercase();
    let host_only = if clean.starts_with('[') {
        clean
            .split(']')
            .next()
            .map(|s| s.trim_start_matches('['))
            .unwrap_or("")
    } else {
        clean.split(':').next().unwrap_or("")
    };
    let bind_is_loopback = is_loopback_host(allowed_bind_host);
    if host_only == "localhost" || host_only == "127.0.0.1" || host_only == "::1" {
        return bind_is_loopback || peer_is_loopback;
    }
    let bind_clean = allowed_bind_host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if bind_clean == "0.0.0.0" || bind_clean == "::" {
        if let (Ok(host_ip), Some(sock_ip)) = (host_only.parse::<IpAddr>(), local_ip) {
            return host_ip.to_canonical() == sock_ip.to_canonical();
        }
        return false;
    }
    if let (Ok(host_ip), Ok(bind_ip)) = (host_only.parse::<IpAddr>(), bind_clean.parse::<IpAddr>())
    {
        return host_ip.to_canonical() == bind_ip.to_canonical();
    }
    host_only == bind_clean
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<Mutex<ServeState>>,
    update_lock: Arc<Mutex<()>>,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let peer_is_loopback = stream
        .peer_addr()
        .ok()
        .is_some_and(|a| a.ip().to_canonical().is_loopback());
    let local_ip = stream.local_addr().ok().map(|a| a.ip().to_canonical());

    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = match read_http_line_bounded(&mut reader, MAX_HEADER_BYTES) {
        Ok(l) => l,
        Err(_) => {
            return write_http_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                "text/plain; charset=utf-8",
                b"Header limit exceeded",
                None,
            );
        }
    };
    if request_line.is_empty() {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_http_response(
            &mut stream,
            400,
            "Bad Request",
            "text/plain; charset=utf-8",
            b"Malformed HTTP request line",
            None,
        );
    }
    let method = parts[0];
    let raw_target = parts[1];
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_target, ""),
    };

    let mut total_hdr = request_line.len();
    let mut header_lines: usize = 0;
    let mut content_len: usize = 0;
    let mut seen_content_len: Option<usize> = None;
    let mut host_hdr: Option<String> = None;
    let mut origin_hdr: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut content_type: Option<String> = None;

    loop {
        let Ok(hdr) = read_http_line_bounded(
            &mut reader,
            MAX_HEADER_BYTES - total_hdr.min(MAX_HEADER_BYTES),
        ) else {
            return write_http_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                "text/plain; charset=utf-8",
                b"Header limit exceeded",
                None,
            );
        };
        let n = hdr.len();
        total_hdr += n;
        header_lines += 1;
        if total_hdr > MAX_HEADER_BYTES || header_lines > MAX_HEADER_LINES {
            return write_http_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                "text/plain; charset=utf-8",
                b"Header limit exceeded",
                None,
            );
        }
        if n == 0 || hdr.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("transfer-encoding") {
                return write_http_response(
                    &mut stream,
                    501,
                    "Not Implemented",
                    "text/plain; charset=utf-8",
                    b"Transfer-Encoding is not supported",
                    None,
                );
            } else if key.eq_ignore_ascii_case("content-length") {
                let Ok(parsed_len) = val.parse::<usize>() else {
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "text/plain; charset=utf-8",
                        b"Invalid Content-Length header",
                        None,
                    );
                };
                if let Some(prev) = seen_content_len
                    && prev != parsed_len
                {
                    return write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "text/plain; charset=utf-8",
                        b"Conflicting Content-Length headers",
                        None,
                    );
                }
                seen_content_len = Some(parsed_len);
                content_len = parsed_len;
            } else if key.eq_ignore_ascii_case("host") {
                host_hdr = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                origin_hdr = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("sec-fetch-site") {
                sec_fetch_site = Some(val.to_ascii_lowercase());
            } else if key.eq_ignore_ascii_case("content-type") {
                content_type = Some(val.to_ascii_lowercase());
            }
        }
    }

    let allowed_bind = lock_state(&state).allowed_bind_host.clone();
    if let Some(ref h) = host_hdr {
        if !is_allowed_host_authority(h, &allowed_bind, peer_is_loopback, local_ip) {
            return write_http_response(
                &mut stream,
                403,
                "Forbidden",
                "text/plain; charset=utf-8",
                b"Disallowed Host header",
                None,
            );
        }
    } else {
        return write_http_response(
            &mut stream,
            400,
            "Bad Request",
            "text/plain; charset=utf-8",
            b"Missing Host header",
            None,
        );
    }

    if let Some(ref sfs) = sec_fetch_site
        && sfs == "cross-site"
    {
        return write_http_response(
            &mut stream,
            403,
            "Forbidden",
            "text/plain; charset=utf-8",
            b"Cross-site request rejected",
            None,
        );
    }
    if let Some(ref orig) = origin_hdr {
        let valid_orig = orig
            .strip_prefix("http://")
            .or_else(|| orig.strip_prefix("https://"))
            .is_some_and(|rest| {
                let auth = rest.split('/').next().unwrap_or("");
                is_allowed_host_authority(auth, &allowed_bind, peer_is_loopback, local_ip)
            });
        if !valid_orig {
            return write_http_response(
                &mut stream,
                403,
                "Forbidden",
                "text/plain; charset=utf-8",
                b"Cross-origin request rejected",
                None,
            );
        }
    }
    if method == "POST"
        && !content_type
            .as_deref()
            .is_some_and(|ct| ct.starts_with("application/json"))
    {
        return write_http_response(
            &mut stream,
            415,
            "Unsupported Media Type",
            "application/json",
            br#"{"ok":false,"error":"Content-Type must be application/json"}"#,
            None,
        );
    }

    if content_len > MAX_BODY_BYTES {
        return write_http_response(
            &mut stream,
            413,
            "Payload Too Large",
            "text/plain; charset=utf-8",
            b"Request body too large",
            None,
        );
    }

    let mut body = Vec::with_capacity(content_len.min(64 * 1024));
    if content_len > 0 {
        reader
            .by_ref()
            .take(content_len as u64)
            .read_to_end(&mut body)?;
        if body.len() != content_len {
            return write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "text/plain; charset=utf-8",
                b"Truncated HTTP request body",
                None,
            );
        }
    }

    let outcome = crate::run_with_panic_boundary("HTTP preview handler", || {
        dispatch_http_request(
            &mut stream,
            method,
            path,
            query,
            &body,
            &state,
            &update_lock,
        )
    });
    if let Err(err) = outcome {
        let payload = serde_json::to_vec(&json!({
            "ok": false,
            "error": format!("{err:#}"),
        }))
        .unwrap_or_else(|_| br#"{"ok":false,"error":"Internal server error"}"#.to_vec());
        write_http_response(
            &mut stream,
            500,
            "Internal Server Error",
            "application/json",
            &payload,
            None,
        )?;
    }
    Ok(())
}

fn dispatch_http_request(
    stream: &mut TcpStream,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    state: &Arc<Mutex<ServeState>>,
    update_lock: &Arc<Mutex<()>>,
) -> Result<()> {
    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => write_http_response(
            stream,
            200,
            "OK",
            "text/html; charset=utf-8",
            PREVIEW_HTML.as_bytes(),
            None,
        ),
        ("GET", "/api/state") => {
            try_reload_from_disk_lockfree(state, update_lock);
            let payload = {
                let st = lock_state(state);
                serde_json::to_vec(&st.state_json())?
            };
            write_http_response(stream, 200, "OK", "application/json", &payload, None)
        }
        ("GET", "/api/poll") => {
            let client_rev = parse_query_u64(query, "rev").unwrap_or(0);
            try_reload_from_disk_lockfree(state, update_lock);
            let payload = {
                let st = lock_state(state);
                let changed = st.revision != client_rev;
                serde_json::to_vec(&json!({
                    "revision": st.revision,
                    "changed": changed,
                    "error": st.last_error,
                }))?
            };
            write_http_response(stream, 200, "OK", "application/json", &payload, None)
        }
        ("POST", "/api/eval") => {
            let req: EvalRequest = match serde_json::from_slice(body) {
                Ok(r) => r,
                Err(e) => {
                    let payload = serde_json::to_vec(&json!({
                        "ok": false,
                        "error": format!("Invalid JSON body: {e}")
                    }))?;
                    return write_http_response(
                        stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &payload,
                        None,
                    );
                }
            };
            match apply_eval_request_lockfree(state, update_lock, req) {
                Ok(state_val) => {
                    let payload = serde_json::to_vec(&state_val)?;
                    write_http_response(stream, 200, "OK", "application/json", &payload, None)
                }
                Err(e) => {
                    let err_msg = format!("{e:#}");
                    let rev = lock_state(state).revision;
                    let payload = serde_json::to_vec(&json!({
                        "ok": false,
                        "revision": rev,
                        "error": err_msg,
                    }))?;
                    write_http_response(stream, 200, "OK", "application/json", &payload, None)
                }
            }
        }
        ("GET", "/api/model.glb") => {
            let want_download = parse_query_flag(query, "download");
            let want_quantize = parse_query_flag(query, "quantize");
            let want_raw = parse_query_flag(query, "raw");
            let target_str = parse_query_str(query, "target");
            let parsed_target = match target_str.as_deref() {
                Some(raw_t) => match EngineTarget::parse(raw_t) {
                    Some(t) => Some(t),
                    None => {
                        let payload = serde_json::to_vec(&json!({
                            "ok": false,
                            "error": format!("unknown target '{raw_t}' (expected web, godot, or unity)")
                        }))?;
                        return write_http_response(
                            stream,
                            400,
                            "Bad Request",
                            "application/json",
                            &payload,
                            None,
                        );
                    }
                },
                None => None,
            };
            let (stem, raw_opt, geo_clone, cached_glb) = {
                let st = lock_state(state);
                let stem = asset_download_stem(&st.title);
                let raw_opt =
                    if want_raw && let SourceKind::StaticGlb { raw_bytes, .. } = &st.source_kind {
                        Some(raw_bytes.clone())
                    } else {
                        None
                    };
                let need_reexport = parsed_target.is_some() || want_quantize;
                let geo_clone = need_reexport.then(|| Arc::clone(&st.current_geometry));
                let cached_glb = Arc::clone(&st.current_glb_bytes);
                (stem, raw_opt, geo_clone, cached_glb)
            };
            let bytes: Vec<u8> = if let Some(raw) = raw_opt {
                raw
            } else if let (Some(target), Some(geo)) = (parsed_target, geo_clone.as_ref()) {
                to_glb_bytes_with_options(geo, GlbExportOptions::for_target(target))?
            } else if let Some(geo) = geo_clone {
                to_glb_bytes_with_options(&geo, GlbExportOptions::quantized())?
            } else {
                (*cached_glb).clone()
            };
            let dl_name = match parsed_target {
                Some(EngineTarget::Godot) => format!("{stem}_godot.glb"),
                Some(EngineTarget::Unity) => format!("{stem}_unity.glb"),
                _ => format!("{stem}.glb"),
            };
            let disp = want_download.then(|| format!("attachment; filename=\"{dl_name}\""));
            write_http_response(
                stream,
                200,
                "OK",
                "model/gltf-binary",
                &bytes,
                disp.as_deref(),
            )
        }
        ("GET", "/api/model.usda") => {
            let (stem, geo) = {
                let st = lock_state(state);
                (
                    asset_download_stem(&st.title),
                    Arc::clone(&st.current_geometry),
                )
            };
            let usda = to_usda_string(&geo);
            let disp = format!("attachment; filename=\"{stem}.usda\"");
            write_http_response(
                stream,
                200,
                "OK",
                "text/plain; charset=utf-8",
                usda.as_bytes(),
                Some(&disp),
            )
        }
        _ => write_http_response(
            stream,
            404,
            "Not Found",
            "application/json",
            br#"{"error":"Not Found"}"#,
            None,
        ),
    }
}

fn asset_download_stem(title: &str) -> String {
    let raw = Path::new(title)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "polyinvoker_model".to_string());
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "polyinvoker_model".to_string()
    } else {
        clean
    }
}

fn parse_query_flag(query: &str, key: &str) -> bool {
    query.split('&').any(|pair| {
        if let Some((k, v)) = pair.split_once('=') {
            k == key && matches!(v, "1" | "true" | "yes")
        } else {
            pair == key
        }
    })
}

fn parse_query_u64(query: &str, key: &str) -> Option<u64> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return v.parse::<u64>().ok();
        }
    }
    None
}

fn parse_query_str(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
            && !v.is_empty()
        {
            return Some(v.to_string());
        }
    }
    None
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    content_disposition: Option<&str>,
) -> Result<()> {
    let mut header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n\
         Connection: close\r\n",
        body.len()
    );
    if content_type.starts_with("text/html") {
        header.push_str(
            "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline' https://esm.sh; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; font-src 'self' data:\r\n",
        );
    }
    if let Some(disp) = content_disposition {
        header.push_str(&format!("Content-Disposition: {disp}\r\n"));
    }
    header.push_str("\r\n");
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;
