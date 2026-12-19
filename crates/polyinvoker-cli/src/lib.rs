pub mod mcp;
pub mod pack_cmd;
pub mod serve;

use std::any::Any;
use std::collections::BTreeMap;
use std::io::{self, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use glam::Vec3;
use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_geo::{Aabb, AttributeValue, Geometry};
use polyinvoker_inspect::{
    GeoReport, InspectionLevel, InspectionOptions, InspectionProfile, RenderColorMode,
    RenderOptions, RenderViewPreset, build_validation_report, inspect_geometry_with_options,
    normalize_for_double_blind_clay, render_quad_sheet_to_file,
};
use polyinvoker_io::{
    EngineTarget, GlbExportOptions, export_geometry_with_options, import_mesh_file,
    import_mesh_file_auto_weld, import_mesh_file_with_weld,
};
use polyinvoker_ops::{OperatorParams, list_operators_filtered};
use schemars::schema_for;
use serde::Serialize;

pub(crate) fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected non-string panic".to_string()
    }
}

/// Executes an evaluation closure while isolating panics inside long-lived server boundaries.
pub(crate) fn run_with_panic_boundary<T, F>(label: &str, f: F) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => Err(anyhow!(
            "{label} recovered from internal panic without aborting server: {}",
            panic_payload_message(payload)
        )),
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "polyinvoker",
    version,
    about = "Procedural, parameter-driven 3D asset compiler for AI Agents and creators"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EngineTargetArg {
    Web,
    Godot,
    Unity,
}

impl From<EngineTargetArg> for EngineTarget {
    fn from(value: EngineTargetArg) -> Self {
        match value {
            EngineTargetArg::Web => Self::Web,
            EngineTargetArg::Godot => Self::Godot,
            EngineTargetArg::Unity => Self::Unity,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PreviewRendererArg {
    Offline,
    Threejs,
}

impl From<PreviewRendererArg> for serve::PreviewRenderer {
    fn from(value: PreviewRendererArg) -> Self {
        match value {
            PreviewRendererArg::Offline => Self::Offline,
            PreviewRendererArg::Threejs => Self::ThreeJs,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ColorModeArg {
    Material,
    Clay,
    #[value(alias = "cd_rgb")]
    CdRgb,
    #[value(alias = "cd_a")]
    CdA,
    Normal,
    #[value(alias = "uv_checker")]
    UvChecker,
}

impl From<ColorModeArg> for RenderColorMode {
    fn from(value: ColorModeArg) -> Self {
        match value {
            ColorModeArg::Material => RenderColorMode::Material,
            ColorModeArg::Clay => RenderColorMode::Clay,
            ColorModeArg::CdRgb => RenderColorMode::CdRgb,
            ColorModeArg::CdA => RenderColorMode::CdA,
            ColorModeArg::Normal => RenderColorMode::Normal,
            ColorModeArg::UvChecker => RenderColorMode::UvChecker,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ViewPresetArg {
    Quad,
    Turntable,
    #[value(alias = "all-around", alias = "all_around")]
    Orbit6,
    #[value(alias = "clay-ab", alias = "clay_ab")]
    Diagnostic,
}

impl From<ViewPresetArg> for RenderViewPreset {
    fn from(value: ViewPresetArg) -> Self {
        match value {
            ViewPresetArg::Quad => RenderViewPreset::Quad,
            ViewPresetArg::Turntable => RenderViewPreset::Turntable,
            ViewPresetArg::Orbit6 => RenderViewPreset::Orbit6,
            ViewPresetArg::Diagnostic => RenderViewPreset::Diagnostic,
        }
    }
}

#[derive(Debug, Clone, Args)]
struct InspectionArgs {
    /// Scale-aware inspection profile (`standard`, `auto`, `architectural`, `mechanical`, `miniature`)
    #[arg(long = "profile", value_name = "PROFILE")]
    inspection_profile: Option<String>,

    /// Inspection depth (`none`, `fast`, `standard`, `full`)
    #[arg(long = "inspection-level", alias = "level", value_name = "LEVEL")]
    inspection_level: Option<String>,

    /// Override assembly contact tolerance in meters (e.g. `0.0005` for 0.5 mm)
    #[arg(long, value_name = "METERS")]
    contact_tolerance: Option<f32>,

    /// Override ground-seating tolerance in meters around Y = 0
    #[arg(long, value_name = "METERS")]
    ground_tolerance: Option<f32>,

    /// Override minimum non-degenerate polygon area in square meters
    #[arg(long, value_name = "M2")]
    min_triangle_area: Option<f32>,

    /// Detect inter-component mesh penetrations using BVH edge-triangle queries
    #[arg(long)]
    detect_intersections: bool,
}

impl InspectionArgs {
    fn resolve_over(&self, base: Option<&InspectionOptions>) -> Result<InspectionOptions> {
        let mut opts = base.cloned().unwrap_or_default();
        if let Some(p) = &self.inspection_profile {
            opts.profile = p.parse::<InspectionProfile>()?;
        }
        if let Some(l) = &self.inspection_level {
            opts.level = l.parse::<InspectionLevel>()?;
        }
        if let Some(v) = self.contact_tolerance {
            opts.contact_tolerance = Some(v);
        }
        if let Some(v) = self.ground_tolerance {
            opts.ground_tolerance = Some(v);
        }
        if let Some(v) = self.min_triangle_area {
            opts.min_triangle_area = Some(v);
        }
        if self.detect_intersections {
            opts.detect_intersections = true;
        }
        opts.validate()?;
        Ok(opts)
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Evaluate a declarative Graph IR (.toml / .json or '-' for stdin), verify assertions, and optionally export assets or 4-view snapshots
    Eval {
        /// Path to Graph IR file (.toml or .json), or '-' to read from stdin
        graph: PathBuf,

        /// Override top-level `[params]` entries (repeatable: `-p width=2.4 -p steps=12`)
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,

        /// Override target node name from '[output].target'
        #[arg(short, long)]
        node: Option<String>,

        /// Additional assertion expressions to verify on the evaluated target node
        #[arg(short = 'a', long = "assert")]
        assertions: Vec<String>,

        /// Export evaluated geometry to one or more output paths (.glb, .gltf, .obj, .usda)
        #[arg(short, long = "out")]
        outputs: Vec<PathBuf>,

        /// Engine export preset (`web`, `godot`, `unity`) setting quantization, instancing, and collider conventions
        #[arg(long, value_enum)]
        target: Option<EngineTargetArg>,

        /// Enable KHR_mesh_quantization (SHORT positions, BYTE normals, USHORT UVs) on .glb/.gltf exports
        #[arg(long)]
        quantize: bool,

        /// Pack repeated shared-mesh instances using EXT_mesh_gpu_instancing binary buffers on .glb/.gltf exports
        #[arg(long)]
        gpu_instancing: bool,

        /// Render a headless 2x2 four-view (F/R/T/ISO) PNG snapshot to this path
        #[arg(long)]
        render: Option<PathBuf>,

        /// Color shading mode for '--render' snapshot
        #[arg(long, value_enum, default_value_t = ColorModeArg::Material)]
        color_mode: ColorModeArg,

        /// Contact-sheet camera layout (`quad`, `turntable`, `orbit6`, `diagnostic`)
        #[arg(long, value_enum, default_value_t = ViewPresetArg::Quad)]
        views: ViewPresetArg,

        /// Square pixel resolution for '--render' snapshot (alias: '--size')
        #[arg(long, alias = "size", default_value_t = 768)]
        render_size: u32,

        /// Focus 3D section-box on a specific named group for close-up rendering
        #[arg(long)]
        focus_group: Option<String>,

        /// Focus 3D section-box bounds `min_x,min_y,min_z,max_x,max_y,max_z` for close-up rendering
        #[arg(long, allow_hyphen_values = true)]
        focus_bounds: Option<String>,

        /// Emit compact single-line JSON output
        #[arg(long)]
        compact: bool,

        /// Return exit code 0 even when geometry assertions fail
        #[arg(long)]
        allow_failed_assertions: bool,

        /// Re-import exported `.glb`/`.gltf`/`.obj` files and verify topology does not regress on round-trip
        #[arg(long)]
        verify_export: bool,

        #[command(flatten)]
        inspection: InspectionArgs,
    },

    /// Render a headless multi-view Z-buffer PNG snapshot of a Graph IR (.toml/.json) or mesh (.glb/.gltf/.obj)
    Render {
        /// Path to Graph IR file (.toml/.json), mesh file (.glb/.gltf/.obj), or '-' to read Graph IR from stdin
        graph: PathBuf,

        /// Output PNG file path
        #[arg(short, long = "out")]
        output: PathBuf,

        /// Override top-level `[params]` entries (repeatable: `-p width=2.4 -p steps=12`)
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,

        /// Override target node name from '[output].target'
        #[arg(short, long)]
        node: Option<String>,

        /// Shading color mode (`material`, `clay`, `cd-rgb` / `cd_rgb`, `cd-a` / `cd_a`, `normal`, `uv-checker` / `uv_checker`)
        #[arg(long, value_enum, default_value_t = ColorModeArg::Material)]
        color_mode: ColorModeArg,

        /// Contact-sheet camera layout (`quad`, `turntable`, `orbit6`, `diagnostic`)
        #[arg(long, value_enum, default_value_t = ViewPresetArg::Quad)]
        views: ViewPresetArg,

        /// Output square image size in pixels (alias: '--render-size')
        #[arg(long, alias = "render-size", default_value_t = 768)]
        size: u32,

        /// Focus 3D section-box on a specific named group for close-up rendering
        #[arg(long)]
        focus_group: Option<String>,

        /// Focus 3D section-box bounds `min_x,min_y,min_z,max_x,max_y,max_z` for close-up rendering
        #[arg(long, allow_hyphen_values = true)]
        focus_bounds: Option<String>,

        /// Disable screen-space silhouette and crease outlines
        #[arg(long)]
        no_outlines: bool,

        /// Normalize geometry into stripped uniform white-model Clay (removes colors/materials/colliders and expands instances)
        #[arg(long)]
        blind_clay: bool,
    },

    /// Inspect geometry telemetry (GeoReport) and optional spreadsheet attribute samples for Graph IR (.toml/.json) or mesh (.glb/.gltf/.obj)
    Inspect {
        /// Path to Graph IR file (.toml/.json), mesh file (.glb/.gltf/.obj), or '-' to read Graph IR from stdin
        graph: PathBuf,

        /// Override top-level `[params]` entries (repeatable: `-p width=2.4 -p steps=12`)
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,

        /// Specific node to inspect (defaults to '[output].target')
        #[arg(short, long)]
        node: Option<String>,

        /// Evaluate and output GeoReports for all nodes in topological order
        #[arg(long)]
        all_nodes: bool,

        /// Sample up to N rows from each attribute domain (Geometry Spreadsheet preview)
        #[arg(long, default_value_t = 0)]
        sample: usize,

        /// Inspect the double-blind normalized visual mesh (colliders stripped, instances expanded)
        #[arg(long)]
        blind_clay: bool,

        /// Render a zoomed-in diagnostic PNG around the highest-priority detected anomaly (floating gap or Z-fighting)
        #[arg(long, value_name = "PNG_PATH")]
        auto_focus: Option<PathBuf>,

        /// Emit compact single-line JSON output
        #[arg(long)]
        compact: bool,

        #[command(flatten)]
        inspection: InspectionArgs,
    },

    /// Validate any mesh (.glb/.gltf/.obj) or Graph IR (.toml/.json) with tiered errors/warnings/hints and spatial focus bounds
    Validate {
        /// Path to mesh file (.glb/.gltf/.obj), Graph IR (.toml/.json), or '-' to read Graph IR from stdin
        input: PathBuf,

        /// Override top-level `[params]` entries when validating a Graph IR
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,

        /// Specific node to validate when input is a Graph IR (defaults to '[output].target')
        #[arg(short, long)]
        node: Option<String>,

        /// Validate the double-blind normalized visual mesh (colliders stripped, instances expanded)
        #[arg(long)]
        blind_clay: bool,

        /// Render a zoomed-in diagnostic PNG around the highest-priority detected anomaly (floating gap, intersection, or Z-fighting)
        #[arg(long, value_name = "PNG_PATH")]
        auto_focus: Option<PathBuf>,

        /// Treat warnings (floating parts, intersections, open boundaries, Z-fighting, flipped UVs) as validation failure (exit code 2)
        #[arg(long)]
        strict: bool,

        /// Emit compact single-line JSON output
        #[arg(long)]
        compact: bool,

        #[command(flatten)]
        inspection: InspectionArgs,
    },

    /// Output strict JSON Schema for Graph IR, operators, GeoReport, or concise operator catalog (`list`)
    Schema {
        /// Which schema definition to emit
        #[arg(value_enum, default_value_t = SchemaTarget::Graph)]
        target: SchemaTarget,

        /// Filter `operators` schema to a single operator or alias (e.g. `--op bevel`, `--op delete`)
        #[arg(long)]
        op: Option<String>,

        /// Filter `list` catalog to a category (`primitives`, `modeling`, `selection`, `attributes`, `curves`, `spatial`, `hard_surface`, `organic`, `composition`)
        #[arg(long)]
        category: Option<String>,

        /// Emit compact single-line JSON output
        #[arg(long)]
        compact: bool,
    },

    /// Launch persistent Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio
    Mcp {
        /// Restrict MCP file reads/writes to this workspace directory (defaults to current working directory)
        #[arg(long, value_name = "DIR")]
        root: Option<PathBuf>,
    },

    /// Compile a multi-variant declarative scene pack (.toml/.json) into a single deduplicated GPU-instanced .glb + manifest.json
    Pack {
        /// Path to pack specification file (.toml or .json)
        spec: PathBuf,

        /// Output directory for compiled shared .glb and manifest.json
        #[arg(short, long = "out-dir")]
        out_dir: PathBuf,

        /// Override engine export preset (`web`, `godot`, `unity`) for the compiled shared .glb
        #[arg(long, value_enum)]
        target: Option<EngineTargetArg>,

        /// Force-enable EXT_mesh_gpu_instancing even on `--target godot` (pair with Godot MultiMesh addon)
        #[arg(long)]
        gpu_instancing: bool,

        /// Emit compact single-line JSON summary to stdout
        #[arg(long)]
        compact: bool,

        /// Return exit code 0 even when geometry assertions fail
        #[arg(long)]
        allow_failed_assertions: bool,
    },

    /// Start a local interactive 3D web preview server (.toml/.json parameterized studio, .glb/.gltf viewer, or built-in --demo)
    Serve {
        /// Path to Graph IR (.toml/.json), binary .glb/.gltf file, or '-' for stdin (omit when using --demo)
        #[arg(required_unless_present = "demo", conflicts_with = "demo")]
        input: Option<PathBuf>,

        /// Launch a built-in interactive demo without cloning the repository (fractured_pillar, smart_mask_shrine, rope_bridge, stone_archway, stylized_tree, clay_chronometer)
        #[arg(
            long,
            num_args = 0..=1,
            default_missing_value = "fractured_pillar",
            value_name = "NAME"
        )]
        demo: Option<String>,

        /// Override initial target node name (for Graph IR inputs)
        #[arg(short, long)]
        node: Option<String>,

        /// Initial top-level `[params]` overrides (`-p width=2.4 -p steps=12`)
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,

        /// Host address to bind (default: 127.0.0.1)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// TCP port to listen on (`0` picks a free port automatically)
        #[arg(long, default_value_t = 3000)]
        port: u16,

        /// Default frontend 3D viewport backend (`offline` WebGL2 or `threejs` CDN)
        #[arg(long, value_enum, default_value_t = PreviewRendererArg::Offline)]
        renderer: PreviewRendererArg,

        /// Open the local preview URL in the default system browser
        #[arg(long)]
        open: bool,

        /// Restrict Graph IR subgraph/import_glb reads to this workspace directory
        #[arg(long, value_name = "DIR")]
        root: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SchemaTarget {
    Graph,
    Operators,
    Report,
    List,
}

#[derive(Serialize)]
struct SpreadsheetSample {
    point: BTreeMap<String, Vec<AttributeValue>>,
    vertex: BTreeMap<String, Vec<AttributeValue>>,
    primitive: BTreeMap<String, Vec<AttributeValue>>,
    detail: BTreeMap<String, Vec<AttributeValue>>,
}

#[derive(Serialize)]
struct InspectSinglePayload {
    report: GeoReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    spreadsheet_sample: Option<SpreadsheetSample>,
}

fn is_mesh_asset_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "glb" | "gltf" | "obj"))
}

fn parse_focus_bounds_csv(raw: &str) -> Result<Aabb> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 6 {
        bail!(
            "--focus-bounds requires 6 comma-separated floats 'min_x,min_y,min_z,max_x,max_y,max_z', got '{}'",
            raw
        );
    }
    let mut nums = [0.0f32; 6];
    for (i, p) in parts.iter().enumerate() {
        nums[i] = p
            .parse::<f32>()
            .map_err(|_| anyhow!("invalid float '{}' in --focus-bounds", p))?;
        if !nums[i].is_finite() {
            bail!("--focus-bounds values must be finite numbers, got '{}'", p);
        }
    }
    if nums[0] > nums[3] || nums[1] > nums[4] || nums[2] > nums[5] {
        bail!(
            "--focus-bounds requires min <= max on every axis, got min=[{}, {}, {}], max=[{}, {}, {}]",
            nums[0],
            nums[1],
            nums[2],
            nums[3],
            nums[4],
            nums[5]
        );
    }
    Ok(Aabb::new(
        Vec3::new(nums[0], nums[1], nums[2]),
        Vec3::new(nums[3], nums[4], nums[5]),
    ))
}

fn parse_cli_param_value(
    raw: &str,
    declared_hint: Option<&serde_json::Value>,
) -> Result<serde_json::Value> {
    let trimmed = raw.trim();
    if matches!(declared_hint, Some(serde_json::Value::String(_))) && !trimmed.starts_with('"') {
        return Ok(serde_json::Value::String(trimmed.to_string()));
    }
    if trimmed == "true" {
        return Ok(serde_json::Value::Bool(true));
    }
    if trimmed == "false" {
        return Ok(serde_json::Value::Bool(false));
    }
    if (trimmed.starts_with('[') || trimmed.starts_with('{') || trimmed.starts_with('"'))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
    {
        return Ok(v);
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        return Ok(serde_json::Value::Number(i.into()));
    }
    if let Ok(f) = trimmed.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(f)
    {
        return Ok(serde_json::Value::Number(n));
    }
    Ok(serde_json::Value::String(trimmed.to_string()))
}

pub(crate) fn parse_param_overrides(
    raw_params: &[String],
    ir: &GraphIr,
) -> Result<BTreeMap<String, serde_json::Value>> {
    let mut map = BTreeMap::new();
    for entry in raw_params {
        let Some((k, v)) = entry.split_once('=') else {
            bail!("invalid --param '{entry}' (expected KEY=VALUE)");
        };
        let key = k.trim();
        if key.is_empty() {
            bail!("empty parameter key in --param '{entry}'");
        }
        let parsed = parse_cli_param_value(v, ir.params.get(key))?;
        map.insert(key.to_string(), parsed);
    }
    Ok(map)
}

fn load_graph_ir(path: &Path) -> Result<GraphIr> {
    if path == Path::new("-") {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .context("failed to read Graph IR from stdin")?;
        Ok(GraphIr::parse_auto(&buf)?)
    } else {
        Ok(GraphIr::from_file(path)?)
    }
}

fn sample_spreadsheet(geo: &Geometry, limit: usize) -> SpreadsheetSample {
    let mut map = mcp::sample_geometry_spreadsheet(geo, limit);
    SpreadsheetSample {
        point: map.remove("point").unwrap_or_default(),
        vertex: map.remove("vertex").unwrap_or_default(),
        primitive: map.remove("primitive").unwrap_or_default(),
        detail: map.remove("detail").unwrap_or_default(),
    }
}

fn print_json<T: Serialize>(value: &T, compact: bool) -> Result<()> {
    let text = if compact {
        serde_json::to_string(value)?
    } else {
        serde_json::to_string_pretty(value)?
    };
    println!("{text}");
    Ok(())
}

fn resolve_graph_target(ir: &GraphIr) -> Result<String> {
    if let Some(out) = &ir.output {
        Ok(out.target.clone())
    } else if ir.nodes.len() == 1 {
        Ok(ir.nodes.keys().next().unwrap().clone())
    } else {
        anyhow::bail!(
            "Graph IR is missing [output].target and has {} nodes",
            ir.nodes.len()
        )
    }
}

pub(crate) fn import_weld_tolerance(
    insp_opts: &InspectionOptions,
    bounds: Option<&polyinvoker_inspect::BoundsReport>,
) -> f32 {
    let resolved = insp_opts.resolve(bounds);
    (resolved.min_triangle_area.sqrt() * 0.025).clamp(1e-8, 5e-7)
}

pub(crate) fn import_mesh_for_inspection(
    path: &Path,
    insp_opts: &InspectionOptions,
) -> Result<Geometry> {
    if insp_opts.min_triangle_area.is_none() {
        Ok(import_mesh_file_auto_weld(path)?)
    } else {
        let weld_tol = import_weld_tolerance(insp_opts, None);
        Ok(import_mesh_file_with_weld(path, weld_tol)?)
    }
}

fn count_expected_exported_prims(
    geo: &Geometry,
    is_obj: bool,
    depth: usize,
    fast_opts: &InspectionOptions,
) -> (usize, bool, bool) {
    if depth > 16 {
        return (0, true, true);
    }
    let mut expected = 0usize;
    let mut all_manifold = true;
    let mut all_watertight = true;
    let mut proto_cache: Vec<Option<(usize, bool, bool)>> = vec![None; geo.prototypes.len()];

    for prim_idx in 0..geo.prim_count() {
        match geo.topology.prim_kind(prim_idx) {
            polyinvoker_geo::PrimKind::Polygon => {
                let n = geo.topology.prim_points(prim_idx).len();
                if n >= 3 {
                    expected += if is_obj { 1 } else { n - 2 };
                }
            }
            polyinvoker_geo::PrimKind::Polyline { .. } => {
                if is_obj {
                    expected += 1;
                }
            }
            polyinvoker_geo::PrimKind::Instance { asset_id } => {
                let idx = asset_id as usize;
                if let Some(proto) = geo.prototypes.get(idx) {
                    let entry = if let Some(cached) = proto_cache[idx] {
                        cached
                    } else {
                        let (pe, mut pm, mut pw) =
                            count_expected_exported_prims(proto, is_obj, depth + 1, fast_opts);
                        if proto.prim_count() > 0
                            && let Ok(prep) = inspect_geometry_with_options(
                                "proto",
                                proto,
                                None,
                                0.0,
                                false,
                                &[],
                                fast_opts,
                            )
                            && prep.counts.primitives > prep.counts.instances
                        {
                            pm = pm && prep.topology_health.is_manifold;
                            pw = pw && prep.topology_health.is_watertight;
                        }
                        let val = (pe, pm, pw);
                        proto_cache[idx] = Some(val);
                        val
                    };
                    expected += entry.0;
                    all_manifold = all_manifold && entry.1;
                    all_watertight = all_watertight && entry.2;
                }
            }
        }
    }
    (expected, all_manifold, all_watertight)
}

pub(crate) struct RoundtripVerification {
    pub(crate) health: polyinvoker_inspect::TopologyHealth,
    pub(crate) regressed: bool,
    pub(crate) reasons: Vec<String>,
    pub(crate) expected_primitives: usize,
    pub(crate) actual_primitives: usize,
}

pub(crate) fn verify_exported_mesh_roundtrip(
    out_path: &Path,
    src_geo: &Geometry,
    src_report: &GeoReport,
    base_insp_opts: &InspectionOptions,
) -> Result<RoundtripVerification> {
    let mut rt_opts = base_insp_opts.clone();
    rt_opts.level = rt_opts.level.at_least(InspectionLevel::Fast);
    let reimp = if base_insp_opts.min_triangle_area.is_none() {
        import_mesh_file_auto_weld(out_path)
    } else {
        let weld_tol = match src_report
            .inspection
            .filter(|i| i.level.rank() >= InspectionLevel::Fast.rank())
        {
            Some(resolved) => (resolved.min_triangle_area.sqrt() * 0.025).clamp(1e-8, 5e-7),
            None => import_weld_tolerance(&rt_opts, src_report.bounds.as_ref()),
        };
        import_mesh_file_with_weld(out_path, weld_tol)
    }
    .with_context(|| format!("failed to re-import '{}'", out_path.display()))?;
    let rt = inspect_geometry_with_options(
        "exported_roundtrip",
        &reimp,
        None,
        0.0,
        false,
        &[],
        &rt_opts,
    )?;

    let src_h = if src_report
        .inspection
        .is_some_and(|i| i.level == InspectionLevel::None)
    {
        inspect_geometry_with_options(&src_report.node, src_geo, None, 0.0, false, &[], &rt_opts)?
            .topology_health
    } else {
        src_report.topology_health
    };

    let is_obj = out_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("obj"));
    let (expected_prims, protos_manifold, protos_watertight) =
        count_expected_exported_prims(src_geo, is_obj, 0, &rt_opts);

    let rt_h = rt.topology_health;
    let src_has_instances = src_report.counts.instances > 0;
    let src_has_surface = src_report.counts.primitives > src_report.counts.instances;
    let prims_lost = expected_prims > 0 && rt.counts.primitives < expected_prims;

    let expect_manifold = if src_has_instances && !src_has_surface {
        protos_manifold
    } else {
        src_h.is_manifold && protos_manifold
    };
    let expect_watertight = if src_has_instances && !src_has_surface {
        protos_watertight
    } else {
        src_h.is_watertight && protos_watertight
    };

    let mut reasons = Vec::new();
    if prims_lost {
        reasons.push(format!(
            "primitive_count_dropped (expected {expected_prims}, got {})",
            rt.counts.primitives
        ));
    }
    if rt_h.has_nan {
        reasons.push("reimported_mesh_has_nan".to_string());
    }
    if expect_manifold && !rt_h.is_manifold {
        reasons.push("lost_manifoldness".to_string());
    }
    if expect_watertight && !rt_h.is_watertight {
        reasons.push("lost_watertightness".to_string());
    }
    if src_has_instances && !src_has_surface {
        if rt_h.degenerate_faces > 0 {
            reasons.push(format!("degenerate_faces ({})", rt_h.degenerate_faces));
        }
        if rt_h.non_manifold_edges > 0 {
            reasons.push(format!("non_manifold_edges ({})", rt_h.non_manifold_edges));
        }
        if rt_h.non_manifold_vertices > 0 {
            reasons.push(format!(
                "non_manifold_vertices ({})",
                rt_h.non_manifold_vertices
            ));
        }
    } else if expect_manifold {
        if rt_h.non_manifold_edges > src_h.non_manifold_edges {
            reasons.push(format!(
                "non_manifold_edges_increased ({} -> {})",
                src_h.non_manifold_edges, rt_h.non_manifold_edges
            ));
        }
        if rt_h.non_manifold_vertices > src_h.non_manifold_vertices {
            reasons.push(format!(
                "non_manifold_vertices_increased ({} -> {})",
                src_h.non_manifold_vertices, rt_h.non_manifold_vertices
            ));
        }
        if rt_h.degenerate_faces > src_h.degenerate_faces {
            reasons.push(format!(
                "degenerate_faces_increased ({} -> {})",
                src_h.degenerate_faces, rt_h.degenerate_faces
            ));
        }
    }

    Ok(RoundtripVerification {
        health: rt_h,
        regressed: !reasons.is_empty(),
        reasons,
        expected_primitives: expected_prims,
        actual_primitives: rt.counts.primitives,
    })
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Eval {
            graph,
            params,
            node,
            assertions,
            outputs,
            target,
            quantize,
            gpu_instancing,
            render,
            color_mode,
            views,
            render_size,
            focus_group,
            focus_bounds,
            compact,
            allow_failed_assertions,
            verify_export,
            inspection,
        } => {
            let mut ir = load_graph_ir(&graph)?;
            let overrides = parse_param_overrides(&params, &ir)?;
            ir.set_params(&overrides)?;
            let insp_opts = inspection.resolve_over(ir.inspection.as_ref())?;
            let engine = DagEngine::new();

            let mut combined_assertions: Vec<String> = match (&node, &ir.output) {
                (None, Some(out)) => out.assertions.clone(),
                (Some(n), Some(out)) if &out.target == n => out.assertions.clone(),
                _ => Vec::new(),
            };
            combined_assertions.extend(assertions);

            let mut eval_out = if let Some(target_node) = node {
                engine.eval_node_with_inspection(
                    &ir,
                    &target_node,
                    &combined_assertions,
                    &insp_opts,
                )?
            } else {
                let target_name = resolve_graph_target(&ir)?;
                engine.eval_node_with_inspection(
                    &ir,
                    &target_name,
                    &combined_assertions,
                    &insp_opts,
                )?
            };

            let mut glb_opts = match target {
                Some(t) => GlbExportOptions::for_target(t.into()),
                None => GlbExportOptions::default(),
            };
            if quantize {
                glb_opts.quantize_mesh = true;
            }
            if gpu_instancing {
                glb_opts.gpu_instancing = true;
            }
            if !outputs.is_empty() {
                let mut total_exp_ms = 0.0f64;
                for out_path in &outputs {
                    let export_t0 = Instant::now();
                    export_geometry_with_options(&eval_out.geometry, out_path, glb_opts)
                        .with_context(|| format!("failed to export '{}'", out_path.display()))?;
                    total_exp_ms += export_t0.elapsed().as_secs_f64() * 1000.0;

                    if verify_export && is_mesh_asset_path(out_path) {
                        let rt = verify_exported_mesh_roundtrip(
                            out_path,
                            &eval_out.geometry,
                            &eval_out.report,
                            &insp_opts,
                        )
                        .with_context(|| {
                            format!("--verify-export failed for '{}'", out_path.display())
                        })?;
                        if rt.regressed {
                            bail!(
                                "--verify-export detected regression after re-importing '{}': reasons=[{}], expected_primitives={}, actual_primitives={}, source={:?}, roundtrip={:?}",
                                out_path.display(),
                                rt.reasons.join("; "),
                                rt.expected_primitives,
                                rt.actual_primitives,
                                eval_out.report.topology_health,
                                rt.health
                            );
                        }
                    }
                }
                let exp_ms = (total_exp_ms * 1000.0).round() / 1000.0;
                eval_out.report.export_time_ms = Some(exp_ms);
            }

            if let Some(png_path) = &render {
                let fb = focus_bounds
                    .as_deref()
                    .map(parse_focus_bounds_csv)
                    .transpose()?;
                let opts = RenderOptions {
                    size: render_size,
                    color_mode: color_mode.into(),
                    view_preset: views.into(),
                    outlines: true,
                    show_grid: true,
                    focus_bounds: fb,
                    focus_group,
                };
                render_quad_sheet_to_file(&eval_out.geometry, png_path, &opts)
                    .with_context(|| format!("failed to render PNG '{}'", png_path.display()))?;
            }

            print_json(&eval_out.report, compact)?;

            if !eval_out.report.assertions_passed && !allow_failed_assertions {
                return Ok(ExitCode::from(2));
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Render {
            graph,
            output,
            params,
            node,
            color_mode,
            views,
            size,
            focus_group,
            focus_bounds,
            no_outlines,
            blind_clay,
        } => {
            let raw_geo = if is_mesh_asset_path(&graph) {
                import_mesh_file(&graph)
                    .with_context(|| format!("failed to import mesh '{}'", graph.display()))?
            } else {
                let mut ir = load_graph_ir(&graph)?;
                let overrides = parse_param_overrides(&params, &ir)?;
                ir.set_params(&overrides)?;
                let engine = DagEngine::new();
                let no_inspect = InspectionOptions {
                    level: InspectionLevel::None,
                    ..Default::default()
                };
                let target_node = match node {
                    Some(n) => n,
                    None => resolve_graph_target(&ir)?,
                };
                let eval_out =
                    engine.eval_node_with_inspection(&ir, &target_node, &[], &no_inspect)?;
                (*eval_out.geometry).clone()
            };

            let render_geo = if blind_clay {
                normalize_for_double_blind_clay(&raw_geo)?
            } else {
                raw_geo
            };

            let fb = focus_bounds
                .as_deref()
                .map(parse_focus_bounds_csv)
                .transpose()?;
            let effective_mode = if blind_clay {
                RenderColorMode::Clay
            } else {
                color_mode.into()
            };
            let opts = RenderOptions {
                size,
                color_mode: effective_mode,
                view_preset: views.into(),
                outlines: !no_outlines,
                show_grid: true,
                focus_bounds: fb,
                focus_group,
            };
            render_quad_sheet_to_file(&render_geo, &output, &opts)
                .with_context(|| format!("failed to render PNG '{}'", output.display()))?;
            Ok(ExitCode::SUCCESS)
        }

        Commands::Inspect {
            graph,
            params,
            node,
            all_nodes,
            sample,
            blind_clay,
            auto_focus,
            compact,
            inspection,
        } => {
            if is_mesh_asset_path(&graph) {
                let insp_opts = inspection.resolve_over(None)?;
                let raw_geo = import_mesh_for_inspection(&graph, &insp_opts)
                    .with_context(|| format!("failed to import mesh '{}'", graph.display()))?;
                let geo = if blind_clay {
                    normalize_for_double_blind_clay(&raw_geo)?
                } else {
                    raw_geo
                };
                let report = inspect_geometry_with_options(
                    "imported_mesh",
                    &geo,
                    None,
                    0.0,
                    false,
                    &[],
                    &insp_opts,
                )?;
                if let Some(af_path) = &auto_focus
                    && let Some(fb) = report.primary_focus_bounds()
                {
                    let opts = RenderOptions {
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
                    render_quad_sheet_to_file(&geo, af_path, &opts).with_context(|| {
                        format!("failed to render --auto-focus PNG '{}'", af_path.display())
                    })?;
                }
                if sample > 0 {
                    let payload = InspectSinglePayload {
                        report,
                        spreadsheet_sample: Some(sample_spreadsheet(&geo, sample)),
                    };
                    print_json(&payload, compact)?;
                } else {
                    print_json(&report, compact)?;
                }
            } else {
                let mut ir = load_graph_ir(&graph)?;
                let overrides = parse_param_overrides(&params, &ir)?;
                ir.set_params(&overrides)?;
                let insp_opts = inspection.resolve_over(ir.inspection.as_ref())?;
                let engine = DagEngine::new();

                if all_nodes {
                    let eval_out = engine.eval_all_nodes_with_inspection(&ir, &insp_opts)?;
                    print_json(&eval_out.node_reports, compact)?;
                } else {
                    let eval_out = if let Some(target_node) = node {
                        engine.eval_node_with_inspection(&ir, &target_node, &[], &insp_opts)?
                    } else {
                        engine.eval_graph_with_inspection(&ir, &insp_opts)?
                    };
                    let (geo, report) = if blind_clay {
                        let b_geo = normalize_for_double_blind_clay(&eval_out.geometry)?;
                        let b_rep = inspect_geometry_with_options(
                            &eval_out.report.node,
                            &b_geo,
                            None,
                            eval_out.report.eval_time_ms,
                            eval_out.report.cache_hit,
                            &[],
                            &insp_opts,
                        )?;
                        (b_geo, b_rep)
                    } else {
                        ((*eval_out.geometry).clone(), eval_out.report)
                    };

                    if let Some(af_path) = &auto_focus
                        && let Some(fb) = report.primary_focus_bounds()
                    {
                        let opts = RenderOptions {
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
                        render_quad_sheet_to_file(&geo, af_path, &opts).with_context(|| {
                            format!("failed to render --auto-focus PNG '{}'", af_path.display())
                        })?;
                    }

                    if sample > 0 {
                        let payload = InspectSinglePayload {
                            report,
                            spreadsheet_sample: Some(sample_spreadsheet(&geo, sample)),
                        };
                        print_json(&payload, compact)?;
                    } else {
                        print_json(&report, compact)?;
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Validate {
            input,
            params,
            node,
            blind_clay,
            auto_focus,
            strict,
            compact,
            inspection,
        } => {
            let (geo, report) = if is_mesh_asset_path(&input) {
                let mut insp_opts = inspection.resolve_over(None)?;
                insp_opts.level = insp_opts.level.at_least(InspectionLevel::Standard);
                let raw_geo = import_mesh_for_inspection(&input, &insp_opts)
                    .with_context(|| format!("failed to import mesh '{}'", input.display()))?;
                let geo = if blind_clay {
                    normalize_for_double_blind_clay(&raw_geo)?
                } else {
                    raw_geo
                };
                let target_label = input
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported_mesh");
                let report = inspect_geometry_with_options(
                    target_label,
                    &geo,
                    None,
                    0.0,
                    false,
                    &[],
                    &insp_opts,
                )?;
                (geo, report)
            } else {
                let mut ir = load_graph_ir(&input)?;
                let overrides = parse_param_overrides(&params, &ir)?;
                ir.set_params(&overrides)?;
                let mut insp_opts = inspection.resolve_over(ir.inspection.as_ref())?;
                insp_opts.level = insp_opts.level.at_least(InspectionLevel::Standard);
                let engine = DagEngine::new();
                let eval_out = if let Some(target_node) = node {
                    let assertions = match &ir.output {
                        Some(out) if out.target == target_node => out.assertions.as_slice(),
                        _ => &[],
                    };
                    engine.eval_node_with_inspection(&ir, &target_node, assertions, &insp_opts)?
                } else {
                    engine.eval_graph_with_inspection(&ir, &insp_opts)?
                };
                if blind_clay {
                    let b_geo = normalize_for_double_blind_clay(&eval_out.geometry)?;
                    let b_rep = inspect_geometry_with_options(
                        &eval_out.report.node,
                        &b_geo,
                        None,
                        eval_out.report.eval_time_ms,
                        eval_out.report.cache_hit,
                        &[],
                        &insp_opts,
                    )?;
                    (b_geo, b_rep)
                } else {
                    ((*eval_out.geometry).clone(), eval_out.report)
                }
            };

            let validation = build_validation_report(&report);
            if let Some(af_path) = &auto_focus
                && let Some(fb) = validation.primary_focus_bounds
            {
                let opts = RenderOptions {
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
                render_quad_sheet_to_file(&geo, af_path, &opts).with_context(|| {
                    format!("failed to render --auto-focus PNG '{}'", af_path.display())
                })?;
            }

            print_json(&validation, compact)?;
            let ok = if strict {
                validation.strict_passed
            } else {
                validation.passed
            };
            if !ok {
                return Ok(ExitCode::from(2));
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Schema {
            target,
            op,
            category,
            compact,
        } => {
            match target {
                SchemaTarget::List => {
                    let entries = list_operators_filtered(category.as_deref())?;
                    print_json(&entries, compact)?;
                }
                SchemaTarget::Graph => print_json(&schema_for!(GraphIr), compact)?,
                SchemaTarget::Operators => {
                    if let Some(op_name) = op {
                        let focused = polyinvoker_ops::operator_schema_for(&op_name)?;
                        print_json(&focused, compact)?;
                    } else {
                        print_json(&schema_for!(OperatorParams), compact)?;
                    }
                }
                SchemaTarget::Report => print_json(&schema_for!(GeoReport), compact)?,
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Mcp { root } => {
            let root_dir = match root {
                Some(r) => r,
                None => std::env::current_dir()
                    .context("failed to determine current working directory for MCP sandbox")?,
            };
            let mut server = mcp::McpServer::with_root(root_dir)?;
            server.run_stdio()?;
            Ok(ExitCode::SUCCESS)
        }

        Commands::Pack {
            spec,
            out_dir,
            target,
            gpu_instancing,
            compact,
            allow_failed_assertions,
        } => {
            let passed = pack_cmd::run_pack_command(
                &spec,
                &out_dir,
                target.map(Into::into),
                gpu_instancing,
                allow_failed_assertions,
                compact,
            )?;
            if !passed && !allow_failed_assertions {
                return Ok(ExitCode::from(2));
            }
            Ok(ExitCode::SUCCESS)
        }

        Commands::Serve {
            input,
            demo,
            node,
            params,
            host,
            port,
            renderer,
            open,
            root,
        } => {
            serve::run_serve(serve::ServeOptions {
                input: input.unwrap_or_default(),
                demo,
                node,
                params,
                host,
                port,
                renderer: renderer.into(),
                open,
                root,
            })?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

pub fn main_entry() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn serve_cli_parses_demo_flag_with_and_without_value() {
        let default_demo = Cli::try_parse_from(["polyinvoker", "serve", "--demo", "--open"])
            .expect("serve --demo --open should parse");
        match default_demo.command {
            Commands::Serve {
                input, demo, open, ..
            } => {
                assert!(input.is_none());
                assert_eq!(demo.as_deref(), Some("fractured_pillar"));
                assert!(open);
            }
            _ => panic!("expected Serve"),
        }

        let named_demo = Cli::try_parse_from([
            "polyinvoker",
            "serve",
            "--demo",
            "rope_bridge",
            "--port",
            "4000",
        ])
        .expect("serve --demo rope_bridge should parse");
        match named_demo.command {
            Commands::Serve {
                input, demo, port, ..
            } => {
                assert!(input.is_none());
                assert_eq!(demo.as_deref(), Some("rope_bridge"));
                assert_eq!(port, 4000);
            }
            _ => panic!("expected Serve"),
        }

        assert!(Cli::try_parse_from(["polyinvoker", "serve"]).is_err());
        assert!(Cli::try_parse_from(["polyinvoker", "serve", "foo.toml", "--demo"]).is_err());
    }

    #[test]
    fn eval_and_render_accept_both_size_and_render_size_flags() {
        let eval_alias = Cli::try_parse_from([
            "polyinvoker",
            "eval",
            "a.toml",
            "--render",
            "a.png",
            "--size",
            "512",
        ])
        .expect("eval --size alias should parse");
        match eval_alias.command {
            Commands::Eval { render_size, .. } => assert_eq!(render_size, 512),
            _ => panic!("expected Eval"),
        }

        let eval_canon = Cli::try_parse_from([
            "polyinvoker",
            "eval",
            "a.toml",
            "--render",
            "a.png",
            "--render-size",
            "1024",
        ])
        .expect("eval --render-size should parse");
        match eval_canon.command {
            Commands::Eval { render_size, .. } => assert_eq!(render_size, 1024),
            _ => panic!("expected Eval"),
        }

        let render_alias = Cli::try_parse_from([
            "polyinvoker",
            "render",
            "a.toml",
            "--out",
            "a.png",
            "--render-size",
            "512",
        ])
        .expect("render --render-size alias should parse");
        match render_alias.command {
            Commands::Render { size, .. } => assert_eq!(size, 512),
            _ => panic!("expected Render"),
        }

        let render_canon = Cli::try_parse_from([
            "polyinvoker",
            "render",
            "a.toml",
            "--out",
            "a.png",
            "--size",
            "1024",
        ])
        .expect("render --size should parse");
        match render_canon.command {
            Commands::Render { size, .. } => assert_eq!(size, 1024),
            _ => panic!("expected Render"),
        }

        let uv_kebab = Cli::try_parse_from([
            "polyinvoker",
            "render",
            "a.toml",
            "--out",
            "a.png",
            "--color-mode",
            "uv-checker",
        ])
        .expect("render --color-mode uv-checker should parse");
        match uv_kebab.command {
            Commands::Render { color_mode, .. } => {
                assert_eq!(
                    RenderColorMode::from(color_mode),
                    RenderColorMode::UvChecker
                );
            }
            _ => panic!("expected Render"),
        }

        let uv_snake = Cli::try_parse_from([
            "polyinvoker",
            "eval",
            "a.toml",
            "--render",
            "a.png",
            "--color-mode",
            "uv_checker",
        ])
        .expect("eval --color-mode uv_checker should parse");
        match uv_snake.command {
            Commands::Eval { color_mode, .. } => {
                assert_eq!(
                    RenderColorMode::from(color_mode),
                    RenderColorMode::UvChecker
                );
            }
            _ => panic!("expected Eval"),
        }

        // Removed `polyi score` subcommand must no longer parse, while `--blind-clay` works on `render` and `inspect`
        assert!(Cli::try_parse_from(["polyinvoker", "score", "a.toml"]).is_err());
        let blind_render = Cli::try_parse_from([
            "polyinvoker",
            "render",
            "mesh.obj",
            "--out",
            "blind.png",
            "--views",
            "orbit6",
            "--blind-clay",
            "--no-outlines",
        ])
        .expect("render mesh.obj --blind-clay should parse");
        match blind_render.command {
            Commands::Render {
                blind_clay,
                no_outlines,
                ..
            } => {
                assert!(blind_clay);
                assert!(no_outlines);
            }
            _ => panic!("expected Render"),
        }
    }
}
