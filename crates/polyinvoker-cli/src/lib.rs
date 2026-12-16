pub mod mcp;
pub mod pack_cmd;
pub mod serve;

use std::any::Any;
use std::collections::BTreeMap;
use std::io::{self, Read};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use glam::Vec3;
use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_geo::{Aabb, AttributeValue, Geometry};
use polyinvoker_inspect::{
    ExpressivenessArchetype, ExpressivenessOptions, GeoReport, RenderColorMode, RenderOptions,
    RenderViewPreset, VisualExpressivenessReport, evaluate_visual_expressiveness, inspect_geometry,
    normalize_for_double_blind_clay, render_quad_sheet_to_file,
};
use polyinvoker_io::{
    EngineTarget, GlbExportOptions, export_geometry_with_options, import_mesh_file,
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
enum ArchetypeArg {
    Hero,
    LowPoly,
    Modular,
    Scene,
    Parametric,
}

impl From<ArchetypeArg> for ExpressivenessArchetype {
    fn from(value: ArchetypeArg) -> Self {
        match value {
            ArchetypeArg::Hero => Self::Hero,
            ArchetypeArg::LowPoly => Self::LowPoly,
            ArchetypeArg::Modular => Self::Modular,
            ArchetypeArg::Scene => Self::Scene,
            ArchetypeArg::Parametric => Self::Parametric,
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
    },

    /// Render a headless 2x2 four-view (F / R / T / ISO) Z-buffer PNG snapshot of a Graph IR node
    Render {
        /// Path to Graph IR file (.toml or .json), or '-' to read from stdin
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
    },

    /// Inspect geometry telemetry (GeoReport) and optional spreadsheet attribute samples
    Inspect {
        /// Path to Graph IR file (.toml or .json), or '-' to read from stdin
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

        /// Emit compact single-line JSON output
        #[arg(long)]
        compact: bool,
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

    /// Compute archetype-adaptive Quantitative Visual Expressiveness (`VEI-2.0`) and optional double-blind normalized Clay sheets for .toml/.json/.glb/.gltf/.obj
    Score {
        /// Path to Graph IR (.toml/.json) or mesh file (.glb/.gltf/.obj)
        input: PathBuf,

        /// Target asset archetype governing VEI-2.0 weights and automated engineering probes
        #[arg(long, value_enum, default_value_t = ArchetypeArg::Hero)]
        archetype: ArchetypeArg,

        /// Override top-level `[params]` entries when scoring a Graph IR (`-p width=2.4`)
        #[arg(short = 'p', long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,

        /// Specific node to score when input is a Graph IR
        #[arg(short, long)]
        node: Option<String>,

        /// Maximum triangle budget for `--archetype low-poly` (default: 1200)
        #[arg(long)]
        poly_budget: Option<usize>,

        /// Expected X snap-grid span in meters for `--archetype modular` (default: 2.0)
        #[arg(long)]
        module_span: Option<f32>,

        /// Parameter-sweep override sets (`"k1=v1,k2=v2"`) for `--archetype parametric` on Graph IR inputs
        #[arg(long = "sweep-set", value_name = "K=V,...")]
        sweep_sets: Vec<String>,

        /// Pre-generated variant mesh files (`.obj`/`.glb`) for `--archetype parametric` on external scripts
        #[arg(long = "sweep-mesh", value_name = "PATH")]
        sweep_meshes: Vec<PathBuf>,

        /// Render double-blind stripped white-model `orbit6` (`3x2`) Clay PNG to this path
        #[arg(long, value_name = "PNG_PATH")]
        render_orbit6: Option<PathBuf>,

        /// Render double-blind stripped white-model `diagnostic` (`2x2` Clay + Rear + Normals) PNG to this path
        #[arg(long, value_name = "PNG_PATH")]
        render_diagnostic: Option<PathBuf>,

        /// Resolution for rendered double-blind sheets (default: 1200)
        #[arg(long, default_value_t = 1200)]
        render_size: u32,

        /// Overlay wireframe outlines on rendered double-blind sheets
        #[arg(long)]
        outlines: bool,

        /// Emit compact single-line JSON output
        #[arg(long)]
        compact: bool,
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

#[derive(Serialize)]
struct ScorePayload {
    expressiveness: VisualExpressivenessReport,
    report: GeoReport,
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
        } => {
            let mut ir = load_graph_ir(&graph)?;
            let overrides = parse_param_overrides(&params, &ir)?;
            ir.set_params(&overrides)?;
            let engine = DagEngine::new();

            let mut combined_assertions: Vec<String> = match (&node, &ir.output) {
                (None, Some(out)) => out.assertions.clone(),
                (Some(n), Some(out)) if &out.target == n => out.assertions.clone(),
                _ => Vec::new(),
            };
            combined_assertions.extend(assertions);

            let eval_out = if let Some(target_node) = node {
                engine.eval_node(&ir, &target_node, &combined_assertions)?
            } else if let Some(out_spec) = &ir.output {
                engine.eval_node(&ir, &out_spec.target, &combined_assertions)?
            } else {
                engine.eval_graph(&ir)?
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
            for out_path in &outputs {
                export_geometry_with_options(&eval_out.geometry, out_path, glb_opts)
                    .with_context(|| format!("failed to export '{}'", out_path.display()))?;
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
        } => {
            let mut ir = load_graph_ir(&graph)?;
            let overrides = parse_param_overrides(&params, &ir)?;
            ir.set_params(&overrides)?;
            let engine = DagEngine::new();

            let eval_out = if let Some(target_node) = node {
                engine.eval_node(&ir, &target_node, &[])?
            } else {
                engine.eval_graph(&ir)?
            };

            let fb = focus_bounds
                .as_deref()
                .map(parse_focus_bounds_csv)
                .transpose()?;
            let opts = RenderOptions {
                size,
                color_mode: color_mode.into(),
                view_preset: views.into(),
                outlines: !no_outlines,
                show_grid: true,
                focus_bounds: fb,
                focus_group,
            };
            render_quad_sheet_to_file(&eval_out.geometry, &output, &opts)
                .with_context(|| format!("failed to render PNG '{}'", output.display()))?;
            Ok(ExitCode::SUCCESS)
        }

        Commands::Inspect {
            graph,
            params,
            node,
            all_nodes,
            sample,
            compact,
        } => {
            let mut ir = load_graph_ir(&graph)?;
            let overrides = parse_param_overrides(&params, &ir)?;
            ir.set_params(&overrides)?;
            let engine = DagEngine::new();

            if all_nodes {
                let eval_out = engine.eval_all_nodes(&ir)?;
                print_json(&eval_out.node_reports, compact)?;
            } else {
                let eval_out = if let Some(target_node) = node {
                    engine.eval_node(&ir, &target_node, &[])?
                } else {
                    engine.eval_graph(&ir)?
                };

                if sample > 0 {
                    let payload = InspectSinglePayload {
                        report: eval_out.report,
                        spreadsheet_sample: Some(sample_spreadsheet(&eval_out.geometry, sample)),
                    };
                    print_json(&payload, compact)?;
                } else {
                    print_json(&eval_out.report, compact)?;
                }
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

        Commands::Score {
            input,
            archetype,
            params,
            node,
            poly_budget,
            module_span,
            sweep_sets,
            sweep_meshes,
            render_orbit6,
            render_diagnostic,
            render_size,
            outlines,
            compact,
        } => {
            let ext = input
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let is_mesh_file = matches!(ext.as_str(), "glb" | "gltf" | "obj");

            let (raw_geo, base_report, graph_opt) = if is_mesh_file {
                let g = import_mesh_file(&input)
                    .with_context(|| format!("failed to import mesh '{}'", input.display()))?;
                let rep = inspect_geometry("imported_mesh", &g, 0.0, false, &[])?;
                (g, rep, None)
            } else {
                let mut ir = load_graph_ir(&input)?;
                let overrides = parse_param_overrides(&params, &ir)?;
                ir.set_params(&overrides)?;
                let engine = DagEngine::new();
                let out = if let Some(ref target_node) = node {
                    engine.eval_node(&ir, target_node, &[])?
                } else {
                    engine.eval_graph(&ir)?
                };
                ((*out.geometry).clone(), out.report, Some(ir))
            };

            let base_core = evaluate_visual_expressiveness(
                &raw_geo,
                &ExpressivenessOptions {
                    archetype: ExpressivenessArchetype::Hero,
                    ..Default::default()
                },
            )?
            .vei_core;

            let (sweep_pass_ratio, sweep_vei_ret) = if !sweep_sets.is_empty()
                || !sweep_meshes.is_empty()
            {
                let mut total_variants = 0usize;
                let mut passed_variants = 0usize;
                let mut retained_sum = 0.0f64;

                if let Some(base_ir) = &graph_opt {
                    let engine = DagEngine::new();
                    for set_str in &sweep_sets {
                        total_variants += 1;
                        let kv_list: Vec<String> = set_str
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        let mut var_ir = base_ir.clone();
                        if let Ok(ovr) = parse_param_overrides(&kv_list, &var_ir)
                            && var_ir.set_params(&ovr).is_ok()
                        {
                            let v_res = if let Some(ref target_node) = node {
                                let asserts = var_ir
                                    .output
                                    .as_ref()
                                    .map_or(&[][..], |o| o.assertions.as_slice());
                                engine.eval_node(&var_ir, target_node, asserts)
                            } else {
                                engine.eval_graph(&var_ir)
                            };
                            if let Ok(v_out) = v_res {
                                let th = &v_out.report.topology_health;
                                if !th.has_nan
                                    && th.degenerate_faces == 0
                                    && th.floating_components == 0
                                    && v_out.report.assertions_passed
                                {
                                    passed_variants += 1;
                                }
                                if let Ok(v_exp) = evaluate_visual_expressiveness(
                                    &v_out.geometry,
                                    &ExpressivenessOptions::default(),
                                ) {
                                    let ratio = if base_core > 1e-3 {
                                        (v_exp.vei_core / base_core).clamp(0.0, 1.0)
                                    } else {
                                        1.0
                                    };
                                    retained_sum += ratio;
                                }
                            }
                        }
                    }
                }

                for mp in &sweep_meshes {
                    total_variants += 1;
                    if let Ok(mg) = import_mesh_file(mp)
                        && let Ok(mrep) = inspect_geometry("sweep_variant", &mg, 0.0, false, &[])
                    {
                        let th = &mrep.topology_health;
                        if !th.has_nan
                            && mrep.counts.primitives > 0
                            && th.degenerate_faces == 0
                            && th.floating_components == 0
                        {
                            passed_variants += 1;
                        }
                        if let Ok(v_exp) =
                            evaluate_visual_expressiveness(&mg, &ExpressivenessOptions::default())
                        {
                            let ratio = if base_core > 1e-3 {
                                (v_exp.vei_core / base_core).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            retained_sum += ratio;
                        }
                    }
                }

                if total_variants > 0 {
                    (
                        Some(passed_variants as f64 / total_variants as f64),
                        Some(retained_sum / total_variants as f64),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            let expressiveness = evaluate_visual_expressiveness(
                &raw_geo,
                &ExpressivenessOptions {
                    archetype: archetype.into(),
                    poly_budget,
                    module_span,
                    parametric_sweep_pass_ratio: sweep_pass_ratio,
                    parametric_sweep_vei_retention: sweep_vei_ret,
                },
            )?;

            if render_orbit6.is_some() || render_diagnostic.is_some() {
                let blind_geo = normalize_for_double_blind_clay(&raw_geo)?;
                if let Some(p_orb) = render_orbit6 {
                    render_quad_sheet_to_file(
                        &blind_geo,
                        &p_orb,
                        &RenderOptions {
                            size: render_size,
                            color_mode: RenderColorMode::Clay,
                            view_preset: RenderViewPreset::Orbit6,
                            outlines,
                            show_grid: true,
                            focus_bounds: None,
                            focus_group: None,
                        },
                    )?;
                }
                if let Some(p_diag) = render_diagnostic {
                    render_quad_sheet_to_file(
                        &blind_geo,
                        &p_diag,
                        &RenderOptions {
                            size: render_size,
                            color_mode: RenderColorMode::Clay,
                            view_preset: RenderViewPreset::Diagnostic,
                            outlines,
                            show_grid: true,
                            focus_bounds: None,
                            focus_group: None,
                        },
                    )?;
                }
            }

            print_json(
                &ScorePayload {
                    expressiveness,
                    report: base_report,
                },
                compact,
            )?;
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
    }
}
