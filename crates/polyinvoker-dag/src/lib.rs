//! Declarative Graph IR parser, topological evaluator, and deterministic SHA-256 content-addressed cache.

pub mod error;
pub mod ir;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms_since(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

use polyinvoker_geo::{ContentHash, ContentHasher, Geometry};
use polyinvoker_inspect::{GeoReport, inspect_geometry};
use polyinvoker_ops::{OperatorParams, execute_op};

pub use crate::error::DagError;
pub use crate::ir::{GraphIr, NodeDef, OutputSpec, SubgraphDef};

/// Outcome of evaluating a target node or entire [`GraphIr`].
#[derive(Debug, Clone)]
pub struct DagEvalOutput {
    pub target: String,
    pub geometry: Arc<Geometry>,
    pub report: GeoReport,
    pub node_reports: BTreeMap<String, GeoReport>,
}

const MAX_CACHE_ENTRIES: usize = 1024;
const MAX_CACHE_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Clone)]
struct DagCacheEntry {
    geo: Arc<Geometry>,
    last_used_seq: u64,
}

#[derive(Debug, Default)]
struct DagCacheState {
    entries: HashMap<ContentHash, DagCacheEntry>,
    /// Tracks distinct `Arc<Geometry>` pointer addresses so shared Tier-1 / Tier-2 keys count memory once.
    arc_bytes_refs: HashMap<usize, (usize, usize)>,
    total_bytes: usize,
    next_seq: u64,
}

impl DagCacheState {
    fn add_arc_accounting(&mut self, geo: &Arc<Geometry>, bytes: usize) {
        let ptr = Arc::as_ptr(geo) as usize;
        if let Some((cnt, _)) = self.arc_bytes_refs.get_mut(&ptr) {
            *cnt += 1;
        } else {
            self.arc_bytes_refs.insert(ptr, (1, bytes));
            self.total_bytes = self.total_bytes.saturating_add(bytes);
        }
    }

    fn remove_arc_accounting(&mut self, geo: &Arc<Geometry>) {
        let ptr = Arc::as_ptr(geo) as usize;
        if let Some((cnt, bytes)) = self.arc_bytes_refs.get_mut(&ptr) {
            if *cnt > 1 {
                *cnt -= 1;
            } else {
                let b = *bytes;
                self.arc_bytes_refs.remove(&ptr);
                self.total_bytes = self.total_bytes.saturating_sub(b);
            }
        }
    }

    fn evict_lru_one(&mut self) -> bool {
        let Some((&oldest_key, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used_seq)
        else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&oldest_key) {
            self.remove_arc_accounting(&removed.geo);
            true
        } else {
            false
        }
    }
}

/// Thread-safe DAG evaluation engine backed by a bounded LRU SHA-256 content-addressed cache.
///
/// - **Tier 1 (Recipe Key)**: hashes `(op_params, [input_recipe_keys...])`, enabling O(1) subgraph
///   skipping when evaluating a target whose upstream recipe is unchanged.
/// - **Tier 2 (Execution Key)**: hashes `(op_params, [input_geometry_content_hashes...])`, enabling
///   semantic deduplication when an upstream edit leaves intermediate geometry identical.
#[derive(Debug, Clone, Default)]
pub struct DagEngine {
    cache: Arc<Mutex<DagCacheState>>,
}

impl DagEngine {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_cache(&self) -> std::sync::MutexGuard<'_, DagCacheState> {
        self.cache.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn cache_len(&self) -> usize {
        self.lock_cache().entries.len()
    }

    pub fn cache_bytes(&self) -> usize {
        self.lock_cache().total_bytes
    }

    pub fn clear_cache(&self) {
        let mut guard = self.lock_cache();
        guard.entries.clear();
        guard.arc_bytes_refs.clear();
        guard.total_bytes = 0;
    }

    fn cache_get(&self, key: &ContentHash) -> Option<Arc<Geometry>> {
        let mut guard = self.lock_cache();
        guard.next_seq = guard.next_seq.saturating_add(1);
        let seq = guard.next_seq;
        let entry = guard.entries.get_mut(key)?;
        entry.last_used_seq = seq;
        Some(Arc::clone(&entry.geo))
    }

    fn cache_insert(&self, keys: &[ContentHash], geo: &Arc<Geometry>) {
        let bytes = geo.estimated_bytes();
        if bytes > MAX_CACHE_BYTES {
            return;
        }
        let mut guard = self.lock_cache();
        let ptr = Arc::as_ptr(geo) as usize;
        for &k in keys {
            guard.next_seq = guard.next_seq.saturating_add(1);
            let seq = guard.next_seq;
            if let Some(existing) = guard.entries.remove(&k) {
                guard.remove_arc_accounting(&existing.geo);
            }
            let added_bytes = if guard.arc_bytes_refs.contains_key(&ptr) {
                0
            } else {
                bytes
            };
            while !guard.entries.is_empty()
                && (guard.entries.len() >= MAX_CACHE_ENTRIES
                    || guard.total_bytes.saturating_add(added_bytes) > MAX_CACHE_BYTES)
            {
                if !guard.evict_lru_one() {
                    break;
                }
            }
            guard.add_arc_accounting(geo, bytes);
            guard.entries.insert(
                k,
                DagCacheEntry {
                    geo: Arc::clone(geo),
                    last_used_seq: seq,
                },
            );
        }
    }

    /// Evaluates the graph's `[output]` target (or the sole node if `[output]` is omitted and `nodes.len() == 1`).
    pub fn eval_graph(&self, graph: &GraphIr) -> Result<DagEvalOutput, DagError> {
        let (target, assertions): (String, &[String]) = match &graph.output {
            Some(out) => (out.target.clone(), out.assertions.as_slice()),
            None => {
                if graph.nodes.len() == 1 {
                    let only = graph
                        .nodes
                        .keys()
                        .next()
                        .cloned()
                        .ok_or(DagError::MissingOutputTarget)?;
                    (only, &[])
                } else {
                    return Err(DagError::MissingOutputTarget);
                }
            }
        };
        self.eval_node(graph, &target, assertions)
    }

    /// Evaluates the graph with top-level `[params]` overridden by `params`.
    pub fn eval_graph_with_params(
        &self,
        graph: &GraphIr,
        params: &BTreeMap<String, serde_json::Value>,
    ) -> Result<DagEvalOutput, DagError> {
        let resolved = graph.with_params(params)?;
        self.eval_graph(resolved.as_ref())
    }

    /// Evaluates a specific `target` node with top-level `[params]` overridden by `params`.
    pub fn eval_node_with_params(
        &self,
        graph: &GraphIr,
        target: &str,
        assertions: &[String],
        params: &BTreeMap<String, serde_json::Value>,
    ) -> Result<DagEvalOutput, DagError> {
        let resolved = graph.with_params(params)?;
        self.eval_node(resolved.as_ref(), target, assertions)
    }

    /// Evaluates every node with top-level `[params]` overridden by `params`.
    pub fn eval_all_nodes_with_params(
        &self,
        graph: &GraphIr,
        params: &BTreeMap<String, serde_json::Value>,
    ) -> Result<DagEvalOutput, DagError> {
        let resolved = graph.with_params(params)?;
        self.eval_all_nodes(resolved.as_ref())
    }

    /// Evaluates a specific `target` node (and only its needed ancestors unless already cached).
    pub fn eval_node(
        &self,
        graph: &GraphIr,
        target: &str,
        assertions: &[String],
    ) -> Result<DagEvalOutput, DagError> {
        let expanded = graph.expand_subgraphs()?;
        let graph = expanded.as_ref();
        let topo_ancestors = graph.ancestor_topological_order(target)?;
        let recipe_keys = compute_recipe_keys(graph, &topo_ancestors);

        // Fast-path: check Tier-1 recipe cache for target directly before evaluating ancestors!
        let target_recipe_key = recipe_keys[target];
        if let Some(mut cached_geo) = self.cache_get(&target_recipe_key) {
            if let Some(out_spec) = &graph.output
                && out_spec.target == target
                && let Some(extras) = &out_spec.extras
                && !extras.is_empty()
            {
                let extras_json = serde_json::to_string(extras)?;
                Arc::make_mut(&mut cached_geo).set_gltf_extras_json(extras_json);
            }
            #[cfg(not(target_arch = "wasm32"))]
            let start = std::time::Instant::now();
            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = elapsed_ms_since(start);
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms = 0.0;
            let report = inspect_geometry(target, &cached_geo, elapsed_ms, true, assertions)
                .map_err(|source| DagError::Inspect {
                    node: target.to_string(),
                    source,
                })?;
            let mut node_reports = BTreeMap::new();
            node_reports.insert(target.to_string(), report.clone());
            return Ok(DagEvalOutput {
                target: target.to_string(),
                geometry: cached_geo,
                report,
                node_reports,
            });
        }

        self.eval_ordered_nodes(graph, &topo_ancestors, &recipe_keys, target, assertions)
    }

    /// Evaluates every node in the graph in topological order and collects [`GeoReport`] for each node.
    pub fn eval_all_nodes(&self, graph: &GraphIr) -> Result<DagEvalOutput, DagError> {
        let expanded = graph.expand_subgraphs()?;
        let graph = expanded.as_ref();
        let full_order = graph.topological_order()?;
        let (target, assertions): (String, &[String]) = match &graph.output {
            Some(out) => (out.target.clone(), out.assertions.as_slice()),
            None => (full_order.last().cloned().ok_or(DagError::EmptyGraph)?, &[]),
        };
        let recipe_keys = compute_recipe_keys(graph, &full_order);
        self.eval_ordered_nodes(graph, &full_order, &recipe_keys, &target, assertions)
    }

    fn eval_ordered_nodes(
        &self,
        graph: &GraphIr,
        ordered_nodes: &[String],
        recipe_keys: &HashMap<String, ContentHash>,
        target: &str,
        target_assertions: &[String],
    ) -> Result<DagEvalOutput, DagError> {
        let mut evaluated: HashMap<String, Arc<Geometry>> =
            HashMap::with_capacity(ordered_nodes.len());
        let mut node_reports: BTreeMap<String, GeoReport> = BTreeMap::new();
        let mut final_target_geo: Option<Arc<Geometry>> = None;

        for node_name in ordered_nodes {
            let def = &graph.nodes[node_name];
            let recipe_key = recipe_keys[node_name];
            #[cfg(not(target_arch = "wasm32"))]
            let start = std::time::Instant::now();
            let (geo, cache_hit) = if let Some(hit) = self.cache_get(&recipe_key) {
                (hit, true)
            } else {
                let mut input_geos: Vec<&Geometry> = Vec::with_capacity(def.inputs.len());
                let mut input_hashes: Vec<ContentHash> = Vec::with_capacity(def.inputs.len());
                for inp in &def.inputs {
                    let g = evaluated
                        .get(inp)
                        .ok_or_else(|| DagError::UnknownTargetNode(inp.clone()))?;
                    input_geos.push(g.as_ref());
                    input_hashes.push(g.content_hash());
                }

                let exec_key = compute_exec_key(&def.params, &input_hashes);
                if let Some(semantic_hit) = self.cache_get(&exec_key) {
                    self.cache_insert(&[recipe_key], &semantic_hit);
                    (semantic_hit, true)
                } else {
                    let computed = execute_op(&def.params, &input_geos).map_err(|source| {
                        DagError::NodeEval {
                            node: node_name.clone(),
                            source,
                        }
                    })?;
                    let arc_geo = Arc::new(computed);
                    self.cache_insert(&[recipe_key, exec_key], &arc_geo);
                    (arc_geo, false)
                }
            };

            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = elapsed_ms_since(start);
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms = 0.0;

            let mut inspect_geo = Arc::clone(&geo);
            if node_name == target
                && let Some(out_spec) = &graph.output
                && out_spec.target == target
                && let Some(extras) = &out_spec.extras
                && !extras.is_empty()
            {
                let extras_json = serde_json::to_string(extras)?;
                Arc::make_mut(&mut inspect_geo).set_gltf_extras_json(extras_json);
            }

            let assertions: &[String] = if node_name == target {
                target_assertions
            } else {
                &[]
            };
            let report = inspect_geometry(
                node_name.clone(),
                &inspect_geo,
                elapsed_ms,
                cache_hit,
                assertions,
            )
            .map_err(|source| DagError::Inspect {
                node: node_name.clone(),
                source,
            })?;

            if node_name == target {
                final_target_geo = Some(inspect_geo);
            }
            evaluated.insert(node_name.clone(), geo);
            node_reports.insert(node_name.clone(), report);
        }

        let geometry =
            final_target_geo.ok_or_else(|| DagError::UnknownTargetNode(target.to_string()))?;
        let report = node_reports[target].clone();

        Ok(DagEvalOutput {
            target: target.to_string(),
            geometry,
            report,
            node_reports,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn hash_single_file_stamp(hasher: &mut ContentHasher, path: &std::path::Path) -> Option<u64> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            hasher.update(&[1u8]);
            hasher.update(&meta.len().to_le_bytes());
            if let Ok(mtime) = meta.modified() {
                match mtime.duration_since(std::time::UNIX_EPOCH) {
                    Ok(dur) => {
                        hasher.update(&[1u8]);
                        hasher.update(&dur.as_secs().to_le_bytes());
                        hasher.update(&dur.subsec_nanos().to_le_bytes());
                    }
                    Err(err) => {
                        let dur = err.duration();
                        hasher.update(&[2u8]);
                        hasher.update(&dur.as_secs().to_le_bytes());
                        hasher.update(&dur.subsec_nanos().to_le_bytes());
                    }
                }
            } else {
                hasher.update(&[0u8]);
            }
            Some(meta.len())
        }
        Err(_) => {
            hasher.update(&[0u8]);
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn hash_external_asset_stamp(hasher: &mut ContentHasher, path: &std::path::Path) {
    let Some(file_len) = hash_single_file_stamp(hasher, path) else {
        return;
    };
    let is_gltf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gltf"));
    if is_gltf
        && file_len <= 1024 * 1024
        && let Ok(bytes) = std::fs::read(path)
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(buffers) = val.get("buffers").and_then(serde_json::Value::as_array)
    {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        for buf in buffers {
            if let Some(uri) = buf.get("uri").and_then(serde_json::Value::as_str)
                && !uri.starts_with("data:")
                && !uri.contains('/')
                && !uri.contains('\\')
            {
                hasher.update(uri.as_bytes());
                let _ = hash_single_file_stamp(hasher, &parent.join(uri));
            }
        }
    }
}

fn hash_operator_params(hasher: &mut ContentHasher, params: &OperatorParams) {
    let param_bytes = params.canonical_json_bytes();
    hasher.update(&(param_bytes.len() as u64).to_le_bytes());
    hasher.update(&param_bytes);
    #[cfg(not(target_arch = "wasm32"))]
    if let OperatorParams::ImportGlb(glb) = params {
        hash_external_asset_stamp(hasher, std::path::Path::new(&glb.path));
    }
}

fn compute_recipe_keys(graph: &GraphIr, topo_order: &[String]) -> HashMap<String, ContentHash> {
    let mut keys = HashMap::with_capacity(topo_order.len());
    for node_name in topo_order {
        let def = &graph.nodes[node_name];
        let mut hasher = ContentHasher::new();
        hasher.update(b"POLYINVOKER_DAG_RECIPE_V1");
        hash_operator_params(&mut hasher, &def.params);
        hasher.update(&(def.inputs.len() as u64).to_le_bytes());
        for inp in &def.inputs {
            let inp_key: &ContentHash = &keys[inp];
            hasher.update(inp_key.as_bytes());
        }
        keys.insert(node_name.clone(), hasher.finalize());
    }
    keys
}

fn compute_exec_key(params: &OperatorParams, input_hashes: &[ContentHash]) -> ContentHash {
    let mut hasher = ContentHasher::new();
    hasher.update(b"POLYINVOKER_DAG_EXEC_V1");
    hash_operator_params(&mut hasher, params);
    hasher.update(&(input_hashes.len() as u64).to_le_bytes());
    for h in input_hashes {
        hasher.update(h.as_bytes());
    }
    hasher.finalize()
}
