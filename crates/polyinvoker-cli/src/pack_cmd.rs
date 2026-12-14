use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use glam::{EulerRot, Quat, Vec3};
use polyinvoker_dag::{DagEngine, GraphIr};
use polyinvoker_geo::Geometry;
use polyinvoker_inspect::GeoReport;
use polyinvoker_io::{
    EngineTarget, GlbExportOptions, PackedAssetEntry, ScenePlacement, SharedPackStats,
    compile_shared_scene_glb, to_glb_bytes, to_glb_bytes_with_options,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackSpec {
    pub pack: PackMeta,
    #[serde(default)]
    pub assets: Vec<PackAssetSpec>,
    #[serde(default)]
    pub placements: Vec<PackPlacementSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackMeta {
    pub name: String,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default = "default_true")]
    pub quantize: bool,
    #[serde(default = "default_true")]
    pub gpu_instancing: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackAssetSpec {
    pub id: String,
    pub graph: String,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackPlacementSpec {
    pub asset: String,
    #[serde(default)]
    pub translate: [f32; 3],
    #[serde(default)]
    pub rotate_deg: Option<[f32; 3]>,
    #[serde(default)]
    pub rotate_y_deg: Option<f32>,
    #[serde(default = "default_scale_one")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub tint: Option<[f32; 4]>,
}

fn default_scale_one() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Debug, Serialize)]
pub struct PackManifestAsset {
    pub id: String,
    pub graph: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    pub params: BTreeMap<String, Value>,
    pub content_hash: String,
    pub eval_time_ms: f64,
    pub single_uncompressed_glb_bytes: usize,
    pub single_compact_glb_bytes: usize,
    pub placement_count: usize,
    pub report: GeoReport,
}

#[derive(Debug, Serialize)]
pub struct PackManifestPlacement {
    pub asset: String,
    pub translate: [f32; 3],
    pub rotate_deg: [f32; 3],
    pub scale: [f32; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tint: Option<[f32; 4]>,
}

#[derive(Debug, Serialize)]
pub struct PackManifest {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    pub glb_file: String,
    pub quantize: bool,
    pub gpu_instancing: bool,
    pub total_eval_time_ms: f64,
    pub total_recipe_toml_bytes: usize,
    pub naive_per_placement_glb_bytes: usize,
    pub naive_per_asset_glb_bytes: usize,
    pub stats: SharedPackStats,
    pub assets: Vec<PackManifestAsset>,
    pub placements: Vec<PackManifestPlacement>,
}

pub fn run_pack_command(
    pack_path: &Path,
    out_dir: &Path,
    target_override: Option<EngineTarget>,
    force_gpu_instancing: bool,
    allow_failed_assertions: bool,
    compact: bool,
) -> Result<bool> {
    let raw = fs::read_to_string(pack_path)
        .with_context(|| format!("failed to read pack spec '{}'", pack_path.display()))?;
    let spec: PackSpec = if pack_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse JSON pack spec '{}'", pack_path.display()))?
    } else {
        toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML pack spec '{}'", pack_path.display()))?
    };

    if spec.assets.is_empty() {
        bail!(
            "pack spec '{}' must define at least one [[assets]] entry",
            pack_path.display()
        );
    }

    let base_dir = pack_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Count how many placements reference each asset
    let mut placement_counts: BTreeMap<String, usize> = BTreeMap::new();
    for p in &spec.placements {
        *placement_counts.entry(p.asset.clone()).or_insert(0) += 1;
    }

    let engine = DagEngine::new();
    let effective_target = if let Some(t) = target_override {
        Some(t)
    } else if let Some(ref raw_t) = spec.pack.target {
        Some(EngineTarget::parse(raw_t).ok_or_else(|| {
            anyhow::anyhow!("invalid pack.target '{raw_t}' (expected 'web', 'godot', or 'unity')")
        })?)
    } else {
        None
    };
    let mut glb_opts = match effective_target {
        Some(t) => GlbExportOptions::for_target(t),
        None => GlbExportOptions {
            quantize_mesh: spec.pack.quantize,
            gpu_instancing: spec.pack.gpu_instancing,
            ..GlbExportOptions::default()
        },
    };
    if force_gpu_instancing {
        glb_opts.gpu_instancing = true;
    }

    let mut evaluated_geos: Vec<(String, Arc<Geometry>)> = Vec::with_capacity(spec.assets.len());
    let mut manifest_assets: Vec<PackManifestAsset> = Vec::with_capacity(spec.assets.len());
    let mut seen_recipes: BTreeSet<PathBuf> = BTreeSet::new();
    let mut total_recipe_toml_bytes = 0usize;
    let mut naive_per_placement_glb_bytes = 0usize;
    let mut naive_per_asset_glb_bytes = 0usize;
    let mut all_assertions_passed = true;

    let total_t0 = Instant::now();
    for asset in &spec.assets {
        let graph_path = base_dir.join(&asset.graph);
        let canonical_recipe = graph_path
            .canonicalize()
            .unwrap_or_else(|_| graph_path.clone());
        if seen_recipes.insert(canonical_recipe) {
            let meta = fs::metadata(&graph_path).with_context(|| {
                format!(
                    "failed to stat recipe '{}' for asset '{}'",
                    graph_path.display(),
                    asset.id
                )
            })?;
            total_recipe_toml_bytes += meta.len() as usize;
        }

        let mut ir = GraphIr::from_file(&graph_path).with_context(|| {
            format!(
                "failed to load recipe '{}' for asset '{}'",
                graph_path.display(),
                asset.id
            )
        })?;
        if !asset.params.is_empty() {
            ir.set_params(&asset.params).with_context(|| {
                format!(
                    "failed to apply params for asset '{}' ('{}')",
                    asset.id, asset.graph
                )
            })?;
        }

        let t0 = Instant::now();
        let eval_out = if let Some(target_node) = &asset.node {
            let assertions = ir
                .output
                .as_ref()
                .filter(|o| &o.target == target_node)
                .map_or(&[][..], |o| o.assertions.as_slice());
            engine.eval_node(&ir, target_node, assertions)?
        } else {
            engine.eval_graph(&ir)?
        };
        let eval_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if !eval_out.report.assertions_passed {
            all_assertions_passed = false;
            if !allow_failed_assertions {
                bail!(
                    "assertions failed for packed asset '{}': {:?}",
                    asset.id,
                    eval_out
                        .report
                        .assertion_results
                        .iter()
                        .filter(|r| !r.passed)
                        .collect::<Vec<_>>()
                );
            }
        }

        let uncomp_bytes = to_glb_bytes(&eval_out.geometry)?.len();
        let compact_bytes = to_glb_bytes_with_options(&eval_out.geometry, glb_opts)?.len();
        let p_count = placement_counts.get(&asset.id).copied().unwrap_or(0);
        naive_per_asset_glb_bytes += uncomp_bytes;
        naive_per_placement_glb_bytes += uncomp_bytes * p_count.max(1);

        evaluated_geos.push((asset.id.clone(), Arc::clone(&eval_out.geometry)));
        manifest_assets.push(PackManifestAsset {
            id: asset.id.clone(),
            graph: asset.graph.clone(),
            node: asset.node.clone(),
            params: asset.params.clone(),
            content_hash: eval_out.geometry.content_hash().to_hex(),
            eval_time_ms: (eval_ms * 1000.0).round() / 1000.0,
            single_uncompressed_glb_bytes: uncomp_bytes,
            single_compact_glb_bytes: compact_bytes,
            placement_count: p_count,
            report: eval_out.report,
        });
    }
    let total_eval_time_ms = (total_t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;

    let packed_entries: Vec<PackedAssetEntry<'_>> = evaluated_geos
        .iter()
        .map(|(id, geo)| PackedAssetEntry {
            id: id.clone(),
            geometry: geo.as_ref(),
        })
        .collect();

    let mut scene_placements: Vec<ScenePlacement> = Vec::with_capacity(spec.placements.len());
    let mut manifest_placements: Vec<PackManifestPlacement> =
        Vec::with_capacity(spec.placements.len());
    for p in &spec.placements {
        if !evaluated_geos.iter().any(|(id, _)| id == &p.asset) {
            bail!("placement references unknown asset id '{}'", p.asset);
        }
        let rot_deg = match (p.rotate_deg, p.rotate_y_deg) {
            (Some(r), _) => r,
            (None, Some(ry)) => [0.0, ry, 0.0],
            (None, None) => [0.0, 0.0, 0.0],
        };
        let rot = Quat::from_euler(
            EulerRot::XYZ,
            rot_deg[0].to_radians(),
            rot_deg[1].to_radians(),
            rot_deg[2].to_radians(),
        );
        scene_placements.push(ScenePlacement {
            asset_id: p.asset.clone(),
            translation: Vec3::from_array(p.translate),
            rotation: rot,
            scale: Vec3::from_array(p.scale),
            tint: p.tint,
        });
        manifest_placements.push(PackManifestPlacement {
            asset: p.asset.clone(),
            translate: p.translate,
            rotate_deg: rot_deg,
            scale: p.scale,
            tint: p.tint,
        });
    }

    let (glb_bytes, stats) = compile_shared_scene_glb(&packed_entries, &scene_placements, glb_opts)
        .context("failed to compile shared scene .glb pack")?;

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir '{}'", out_dir.display()))?;
    let glb_file = format!("{}.glb", spec.pack.name);
    let glb_out = out_dir.join(&glb_file);
    fs::write(&glb_out, &glb_bytes)
        .with_context(|| format!("failed to write '{}'", glb_out.display()))?;

    let manifest = PackManifest {
        name: spec.pack.name,
        target: effective_target.map(|t| t.as_str().to_string()),
        glb_file,
        quantize: glb_opts.quantize_mesh,
        gpu_instancing: glb_opts.gpu_instancing,
        total_eval_time_ms,
        total_recipe_toml_bytes,
        naive_per_placement_glb_bytes,
        naive_per_asset_glb_bytes,
        stats,
        assets: manifest_assets,
        placements: manifest_placements,
    };

    let manifest_out = out_dir.join("manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(&manifest_out, &manifest_json)
        .with_context(|| format!("failed to write '{}'", manifest_out.display()))?;

    if compact {
        println!("{}", serde_json::to_string(&manifest)?);
    } else {
        println!("{manifest_json}");
    }

    Ok(all_assertions_passed)
}
