//! Declarative Graph IR parser, topological evaluator, and deterministic SHA-256 content-addressed cache.

pub mod error;
pub mod for_each;
pub mod ir;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

#[cfg(not(target_arch = "wasm32"))]
fn elapsed_ms_since(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

use polyinvoker_geo::{ContentHash, ContentHasher, Geometry};
use polyinvoker_inspect::{
    GeoReport, HotNodeReport, InspectionCacheKey, InspectionOptions, NodeDiffReport,
    compare_geometries, effective_options_for_assertions, evaluate_assertions_with_geo,
    inspect_geometry_with_options,
};
use polyinvoker_ops::{OperatorParams, execute_op};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::error::DagError;
pub use crate::ir::{GraphIr, GraphMeta, NodeDef, OutputSpec, ParamSpec, SubgraphDef};

/// Regression attribution report identifying the earliest DAG node that introduced a defect
/// or dropped a watched semantic group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegressionReport {
    pub target: String,
    pub regressed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_regression_node: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_node: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<NodeDiffReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_focus_bounds: Option<polyinvoker_inspect::BoundsReport>,
    pub inspected_nodes: usize,
}

/// Outcome of evaluating a target node or entire [`GraphIr`].
#[derive(Debug, Clone)]
pub struct DagEvalOutput {
    pub target: String,
    pub geometry: Arc<Geometry>,
    pub report: GeoReport,
    pub node_reports: BTreeMap<String, GeoReport>,
    pub cached_nodes: Vec<String>,
    pub recomputed_nodes: Vec<String>,
}

const MAX_CACHE_ENTRIES: usize = 1024;
const MAX_CACHE_BYTES: usize = 512 * 1024 * 1024;
const MAX_REPORT_CACHE_ENTRIES: usize = 1024;
const MAX_REPORT_CACHE_BYTES: usize = 32 * 1024 * 1024;
const MAX_EXTRAS_MEMO_ENTRIES: usize = 64;

#[derive(Debug, Clone)]
struct DagCacheEntry {
    geo: Arc<Geometry>,
    last_used_seq: u64,
}

#[derive(Debug, Clone)]
struct ReportCacheEntry {
    report: Arc<GeoReport>,
    estimated_bytes: usize,
    last_used_seq: u64,
}

#[derive(Debug, Clone, Copy)]
struct ExtrasMemoEntry {
    content_hash: ContentHash,
    last_used_seq: u64,
}

fn estimate_report_bytes(report: &GeoReport) -> usize {
    let mut bytes = std::mem::size_of::<GeoReport>();
    bytes = bytes.saturating_add(report.node.len());
    bytes = bytes.saturating_add(report.content_hash.len());
    for (k, _) in report
        .attributes
        .point
        .iter()
        .chain(report.attributes.vertex.iter())
        .chain(report.attributes.primitive.iter())
        .chain(report.attributes.detail.iter())
    {
        bytes = bytes.saturating_add(k.len() + 32);
    }
    for k in report.attribute_stats.keys() {
        bytes = bytes.saturating_add(
            k.len() + std::mem::size_of::<polyinvoker_inspect::AttributeFieldStats>(),
        );
    }
    bytes = bytes.saturating_add(
        report.floating_details.len()
            * std::mem::size_of::<polyinvoker_inspect::FloatingComponentReport>(),
    );
    bytes = bytes.saturating_add(
        report.intersecting_pairs.len()
            * std::mem::size_of::<polyinvoker_inspect::IntersectingPairReport>(),
    );
    for hint in &report.craft_hints {
        bytes =
            bytes.saturating_add(hint.code.len() + hint.message.len() + hint.suggestion.len() + 64);
    }
    for m in &report.markers {
        bytes = bytes.saturating_add(m.len() + 24);
    }
    for k in report.groups.keys() {
        bytes = bytes
            .saturating_add(k.len() + std::mem::size_of::<polyinvoker_inspect::GroupSummary>());
    }
    bytes
}

#[derive(Debug, Default)]
struct DagCacheState {
    entries: HashMap<ContentHash, DagCacheEntry>,
    /// Tracks distinct `Arc<Geometry>` pointer addresses (`(ref_count, estimated_bytes, memoized_hash)`)
    /// so shared Tier-1 / Tier-2 keys count memory once and hash immutable geometries at most once.
    arc_bytes_refs: HashMap<usize, (usize, usize, Option<ContentHash>)>,
    /// Content-addressed LRU cache of assertion-free [`GeoReport`] values keyed by
    /// `(geometry_content_hash, InspectionCacheKey)`, decoupling geometry cache hits from heavy inspection.
    report_entries: HashMap<(ContentHash, InspectionCacheKey), ReportCacheEntry>,
    /// Memoized `[output.extras]` clones `(base_hash, extras_json) -> (Arc<Geometry>, full_content_hash)`
    /// so cache-hit evaluations never deep-clone or re-hash large meshes just to attach root extras.
    extras_memo: HashMap<ContentHash, ExtrasMemoEntry>,
    total_bytes: usize,
    report_bytes: usize,
    next_seq: u64,
}

impl DagCacheState {
    fn add_arc_accounting(&mut self, geo: &Arc<Geometry>, bytes: usize) {
        let ptr = Arc::as_ptr(geo) as usize;
        if let Some((cnt, _, _)) = self.arc_bytes_refs.get_mut(&ptr) {
            *cnt += 1;
        } else {
            self.arc_bytes_refs.insert(ptr, (1, bytes, None));
            self.total_bytes = self.total_bytes.saturating_add(bytes);
        }
    }

    fn remove_arc_accounting(&mut self, geo: &Arc<Geometry>) {
        let ptr = Arc::as_ptr(geo) as usize;
        if let Some((cnt, bytes, _)) = self.arc_bytes_refs.get_mut(&ptr) {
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

    pub fn report_cache_len(&self) -> usize {
        self.lock_cache().report_entries.len()
    }

    pub fn cache_bytes(&self) -> usize {
        self.lock_cache().total_bytes
    }

    pub fn clear_cache(&self) {
        let mut guard = self.lock_cache();
        guard.entries.clear();
        guard.arc_bytes_refs.clear();
        guard.report_entries.clear();
        guard.extras_memo.clear();
        guard.total_bytes = 0;
        guard.report_bytes = 0;
    }

    fn report_cache_get(&self, key: &(ContentHash, InspectionCacheKey)) -> Option<Arc<GeoReport>> {
        let mut guard = self.lock_cache();
        guard.next_seq = guard.next_seq.saturating_add(1);
        let seq = guard.next_seq;
        let entry = guard.report_entries.get_mut(key)?;
        entry.last_used_seq = seq;
        Some(Arc::clone(&entry.report))
    }

    fn report_cache_insert(&self, key: (ContentHash, InspectionCacheKey), report: GeoReport) {
        let estimated_bytes = estimate_report_bytes(&report);
        if estimated_bytes > MAX_REPORT_CACHE_BYTES {
            return;
        }
        let arc_report = Arc::new(report);
        let mut guard = self.lock_cache();
        guard.next_seq = guard.next_seq.saturating_add(1);
        let seq = guard.next_seq;
        if let Some(prev) = guard.report_entries.remove(&key) {
            guard.report_bytes = guard.report_bytes.saturating_sub(prev.estimated_bytes);
        }
        while !guard.report_entries.is_empty()
            && (guard.report_entries.len() >= MAX_REPORT_CACHE_ENTRIES
                || guard.report_bytes.saturating_add(estimated_bytes) > MAX_REPORT_CACHE_BYTES)
        {
            let Some(oldest_key) = guard
                .report_entries
                .iter()
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = guard.report_entries.remove(&oldest_key) {
                guard.report_bytes = guard.report_bytes.saturating_sub(removed.estimated_bytes);
            }
        }
        guard.report_bytes = guard.report_bytes.saturating_add(estimated_bytes);
        guard.report_entries.insert(
            key,
            ReportCacheEntry {
                report: arc_report,
                estimated_bytes,
                last_used_seq: seq,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn inspect_or_cached(
        &self,
        node_name: &str,
        geo: &Geometry,
        geo_hash: ContentHash,
        eval_time_ms: f64,
        cache_hit: bool,
        assertions: &[String],
        inspection: &InspectionOptions,
    ) -> Result<GeoReport, DagError> {
        // Promote effective inspection depth/flags based on metrics referenced in `assertions`
        // so cached base reports stay assertion-independent and never crash or false-fail.
        let effective = effective_options_for_assertions(inspection, assertions);
        let cache_key = (geo_hash, effective.cache_key());
        let mut report = if let Some(cached_arc) = self.report_cache_get(&cache_key) {
            let mut cached = (*cached_arc).clone();
            cached.node = node_name.to_string();
            cached.eval_time_ms = (eval_time_ms * 1000.0).round() / 1000.0;
            cached.inspect_time_ms = Some(0.0);
            cached.total_eval_time_ms = None;
            cached.hot_nodes.clear();
            cached.cache_hit = cache_hit;
            cached.report_cache_hit = true;
            cached
        } else {
            let base = inspect_geometry_with_options(
                node_name,
                geo,
                Some(geo_hash),
                eval_time_ms,
                cache_hit,
                &[],
                &effective,
            )
            .map_err(|source| DagError::Inspect {
                node: node_name.to_string(),
                source,
            })?;
            let mut storable = base.clone();
            storable.assertions_passed = true;
            storable.assertion_results.clear();
            storable.hot_nodes.clear();
            storable.total_eval_time_ms = None;
            self.report_cache_insert(cache_key, storable);
            base
        };

        evaluate_assertions_with_geo(&mut report, Some(geo), assertions).map_err(|source| {
            DagError::Inspect {
                node: node_name.to_string(),
                source,
            }
        })?;
        Ok(report)
    }

    fn content_hash_of(&self, geo: &Arc<Geometry>) -> ContentHash {
        let ptr = Arc::as_ptr(geo) as usize;
        {
            let guard = self.lock_cache();
            if let Some((_, _, Some(h))) = guard.arc_bytes_refs.get(&ptr) {
                return *h;
            }
        }
        let h = geo.content_hash();
        {
            let mut guard = self.lock_cache();
            if let Some(slot) = guard.arc_bytes_refs.get_mut(&ptr) {
                slot.2 = Some(h);
            }
        }
        h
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
        let opts = graph.inspection.clone().unwrap_or_default();
        self.eval_graph_with_inspection(graph, &opts)
    }

    /// Evaluates the graph's `[output]` target using an explicit [`InspectionOptions`] policy.
    pub fn eval_graph_with_inspection(
        &self,
        graph: &GraphIr,
        inspection: &InspectionOptions,
    ) -> Result<DagEvalOutput, DagError> {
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
        self.eval_node_with_inspection(graph, &target, assertions, inspection)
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

    /// Evaluates the graph with top-level `[params]` overrides and an optional [`InspectionOptions`] override.
    pub fn eval_graph_with_params_and_inspection(
        &self,
        graph: &GraphIr,
        params: &BTreeMap<String, serde_json::Value>,
        inspection: Option<&InspectionOptions>,
    ) -> Result<DagEvalOutput, DagError> {
        let resolved = graph.with_params(params)?;
        match inspection {
            Some(opts) => self.eval_graph_with_inspection(resolved.as_ref(), opts),
            None => self.eval_graph(resolved.as_ref()),
        }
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

    /// Evaluates a specific `target` node (and only its needed uncached ancestor frontier).
    pub fn eval_node(
        &self,
        graph: &GraphIr,
        target: &str,
        assertions: &[String],
    ) -> Result<DagEvalOutput, DagError> {
        let opts = graph.inspection.clone().unwrap_or_default();
        self.eval_node_with_inspection(graph, target, assertions, &opts)
    }

    /// Evaluates a specific `target` node with an explicit [`InspectionOptions`] policy.
    pub fn eval_node_with_inspection(
        &self,
        graph: &GraphIr,
        target: &str,
        assertions: &[String],
        inspection: &InspectionOptions,
    ) -> Result<DagEvalOutput, DagError> {
        inspection.validate().map_err(|source| DagError::Inspect {
            node: target.to_string(),
            source,
        })?;
        #[cfg(not(target_arch = "wasm32"))]
        let pipeline_start = std::time::Instant::now();

        let expanded = graph.expand_subgraphs()?;
        let graph = expanded.as_ref();
        let topo_ancestors = graph.ancestor_topological_order(target)?;
        let recipe_keys = compute_recipe_keys(graph, &topo_ancestors);

        // Top-down Tier-1 recipe-cache pruning: any ancestor (including `target` itself) that hits
        // `recipe_key` short-circuits traversal beneath it so upstream branches are neither re-evaluated
        // nor re-inspected!
        let mut preloaded_hits: HashMap<String, Arc<Geometry>> = HashMap::new();
        let mut needed_set: HashSet<String> = HashSet::new();
        let mut visited_walk: HashSet<String> = HashSet::new();
        let mut hit_roots: Vec<String> = Vec::new();
        let mut stack = vec![target.to_string()];

        while let Some(u) = stack.pop() {
            if !visited_walk.insert(u.clone()) {
                continue;
            }
            let rkey = recipe_keys[&u];
            if let Some(hit_geo) = self.cache_get(&rkey) {
                preloaded_hits.insert(u.clone(), hit_geo);
                hit_roots.push(u);
            } else {
                needed_set.insert(u.clone());
                for inp in &graph.nodes[&u].inputs {
                    stack.push(inp.clone());
                }
            }
        }

        // Mark all nodes covered by Tier-1 recipe hits (and their transitive ancestors) as cached.
        let mut cached_set: BTreeSet<String> = BTreeSet::new();
        let mut mark_stack = hit_roots;
        while let Some(c) = mark_stack.pop() {
            if cached_set.insert(c.clone())
                && let Some(def) = graph.nodes.get(&c)
            {
                for inp in &def.inputs {
                    mark_stack.push(inp.clone());
                }
            }
        }

        let active_order: Vec<String> = topo_ancestors
            .iter()
            .filter(|n| needed_set.contains(*n))
            .cloned()
            .collect();

        #[allow(unused_mut)]
        let mut out = self.eval_ordered_nodes(
            graph,
            &active_order,
            &recipe_keys,
            &preloaded_hits,
            cached_set,
            target,
            assertions,
            false,
            inspection,
        )?;

        #[cfg(not(target_arch = "wasm32"))]
        if topo_ancestors.len() > 1 {
            let total_ms = (elapsed_ms_since(pipeline_start) * 1000.0).round() / 1000.0;
            out.report.total_eval_time_ms = Some(total_ms);
            if let Some(rep) = out.node_reports.get_mut(target) {
                rep.total_eval_time_ms = Some(total_ms);
            }
        }

        Ok(out)
    }

    /// Evaluates every node in the graph in topological order and collects [`GeoReport`] for each node.
    pub fn eval_all_nodes(&self, graph: &GraphIr) -> Result<DagEvalOutput, DagError> {
        let opts = graph.inspection.clone().unwrap_or_default();
        self.eval_all_nodes_with_inspection(graph, &opts)
    }

    /// Evaluates every node in the graph with an explicit [`InspectionOptions`] policy.
    pub fn eval_all_nodes_with_inspection(
        &self,
        graph: &GraphIr,
        inspection: &InspectionOptions,
    ) -> Result<DagEvalOutput, DagError> {
        inspection.validate().map_err(|source| DagError::Inspect {
            node: "<graph>".to_string(),
            source,
        })?;
        #[cfg(not(target_arch = "wasm32"))]
        let pipeline_start = std::time::Instant::now();

        let expanded = graph.expand_subgraphs()?;
        let graph = expanded.as_ref();
        let full_order = graph.topological_order()?;
        let (target, assertions): (String, &[String]) = match &graph.output {
            Some(out) => (out.target.clone(), out.assertions.as_slice()),
            None => (full_order.last().cloned().ok_or(DagError::EmptyGraph)?, &[]),
        };
        let recipe_keys = compute_recipe_keys(graph, &full_order);
        #[allow(unused_mut)]
        let mut out = self.eval_ordered_nodes(
            graph,
            &full_order,
            &recipe_keys,
            &HashMap::new(),
            BTreeSet::new(),
            &target,
            assertions,
            true,
            inspection,
        )?;

        #[cfg(not(target_arch = "wasm32"))]
        if full_order.len() > 1 {
            let total_ms = (elapsed_ms_since(pipeline_start) * 1000.0).round() / 1000.0;
            out.report.total_eval_time_ms = Some(total_ms);
            if let Some(rep) = out.node_reports.get_mut(&target) {
                rep.total_eval_time_ms = Some(total_ms);
            }
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ordered_nodes(
        &self,
        graph: &GraphIr,
        ordered_nodes: &[String],
        recipe_keys: &HashMap<String, ContentHash>,
        preloaded_hits: &HashMap<String, Arc<Geometry>>,
        mut cached_set: BTreeSet<String>,
        target: &str,
        target_assertions: &[String],
        inspect_all_nodes: bool,
        inspection: &InspectionOptions,
    ) -> Result<DagEvalOutput, DagError> {
        let mut evaluated: HashMap<String, Arc<Geometry>> =
            HashMap::with_capacity(ordered_nodes.len() + preloaded_hits.len());
        for (k, v) in preloaded_hits {
            evaluated.insert(k.clone(), Arc::clone(v));
        }

        let mut recomputed_set: BTreeSet<String> = BTreeSet::new();
        let mut hot_candidates: Vec<HotNodeReport> = Vec::new();
        let mut node_reports: BTreeMap<String, GeoReport> = BTreeMap::new();
        let mut target_elapsed_ms: f64 = 0.0;
        let mut target_cache_hit: bool = preloaded_hits.contains_key(target);

        for node_name in ordered_nodes {
            let def = &graph.nodes[node_name];
            let recipe_key = recipe_keys[node_name];
            #[cfg(not(target_arch = "wasm32"))]
            let start = std::time::Instant::now();
            let (geo, cache_hit) = if let Some(hit) = self.cache_get(&recipe_key) {
                (hit, true)
            } else {
                let mut input_geos: Vec<&Geometry> = Vec::with_capacity(def.inputs.len());
                let mut input_arcs: Vec<Arc<Geometry>> = Vec::with_capacity(def.inputs.len());
                let mut input_hashes: Vec<ContentHash> = Vec::with_capacity(def.inputs.len());
                for inp in &def.inputs {
                    let g = evaluated
                        .get(inp)
                        .ok_or_else(|| DagError::UnknownTargetNode(inp.clone()))?;
                    input_geos.push(g.as_ref());
                    input_arcs.push(Arc::clone(g));
                    input_hashes.push(self.content_hash_of(g));
                }

                let exec_key = compute_exec_key(graph, node_name, &def.params, &input_hashes);
                if let Some(semantic_hit) = self.cache_get(&exec_key) {
                    self.cache_insert(&[recipe_key], &semantic_hit);
                    (semantic_hit, true)
                } else {
                    let computed = match &def.params {
                        OperatorParams::ForEach(fe) => {
                            let budget = crate::for_each::ForEachBudget::new();
                            self.eval_for_each_node(graph, node_name, fe, &input_arcs, 0, &budget)?
                        }
                        _ => execute_op(&def.params, &input_geos).map_err(|source| {
                            DagError::NodeEval {
                                node: node_name.clone(),
                                source,
                            }
                        })?,
                    };
                    let arc_geo = Arc::new(computed);
                    self.cache_insert(&[recipe_key, exec_key], &arc_geo);
                    (arc_geo, false)
                }
            };

            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = elapsed_ms_since(start);
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms: f64 = 0.0;

            if cache_hit {
                cached_set.insert(node_name.clone());
            } else {
                cached_set.remove(node_name);
                recomputed_set.insert(node_name.clone());
                if elapsed_ms >= 0.35 {
                    hot_candidates.push(HotNodeReport {
                        node: node_name.clone(),
                        op: def.params.op_name().to_string(),
                        eval_time_ms: (elapsed_ms * 1000.0).round() / 1000.0,
                        primitives: geo.prim_count(),
                    });
                }
            }

            if node_name == target {
                target_elapsed_ms = elapsed_ms;
                target_cache_hit = cache_hit;
            }

            if inspect_all_nodes && node_name != target {
                let known_hash = self.content_hash_of(&geo);
                let report = self.inspect_or_cached(
                    node_name,
                    &geo,
                    known_hash,
                    elapsed_ms,
                    cache_hit,
                    &[],
                    inspection,
                )?;
                node_reports.insert(node_name.clone(), report);
            }

            evaluated.insert(node_name.clone(), geo);
        }

        // Inspect target node ONCE (applying root glTF extras if declared), reusing both
        // memoized extras geometry and the content-addressed GeoReport LRU cache!
        let base_target_geo = evaluated
            .get(target)
            .ok_or_else(|| DagError::UnknownTargetNode(target.to_string()))?;
        let base_hash = self.content_hash_of(base_target_geo);
        let (inspect_geo, target_hash) = if let Some(out_spec) = &graph.output
            && out_spec.target == target
            && let Some(extras) = &out_spec.extras
            && !extras.is_empty()
        {
            let extras_json = serde_json::to_string(extras)?;
            let mut hasher = ContentHasher::new();
            hasher.update(base_hash.as_bytes());
            hasher.update(extras_json.as_bytes());
            let memo_key = hasher.finalize();

            let cached_hash = {
                let mut guard = self.lock_cache();
                guard.next_seq = guard.next_seq.saturating_add(1);
                let seq = guard.next_seq;
                guard.extras_memo.get_mut(&memo_key).map(|entry| {
                    entry.last_used_seq = seq;
                    entry.content_hash
                })
            };
            // `Geometry` is CoW `Arc`-backed, so cloning the handle + attaching detail extras
            // is O(1) without pinning full evicted mesh buffers inside `extras_memo`.
            let mut g = (**base_target_geo).clone();
            g.set_gltf_extras_json(extras_json);
            let full_hash = if let Some(h) = cached_hash {
                h
            } else {
                let h = g.content_hash();
                let mut guard = self.lock_cache();
                guard.next_seq = guard.next_seq.saturating_add(1);
                let seq = guard.next_seq;
                if !guard.extras_memo.contains_key(&memo_key)
                    && guard.extras_memo.len() >= MAX_EXTRAS_MEMO_ENTRIES
                    && let Some(&oldest_key) = guard
                        .extras_memo
                        .iter()
                        .min_by_key(|(_, e)| e.last_used_seq)
                        .map(|(k, _)| k)
                {
                    guard.extras_memo.remove(&oldest_key);
                }
                guard.extras_memo.insert(
                    memo_key,
                    ExtrasMemoEntry {
                        content_hash: h,
                        last_used_seq: seq,
                    },
                );
                h
            };
            (Arc::new(g), full_hash)
        } else {
            (Arc::clone(base_target_geo), base_hash)
        };
        let mut report = self.inspect_or_cached(
            target,
            &inspect_geo,
            target_hash,
            target_elapsed_ms,
            target_cache_hit,
            target_assertions,
            inspection,
        )?;

        hot_candidates.sort_by(|a, b| b.eval_time_ms.total_cmp(&a.eval_time_ms));
        hot_candidates.truncate(5);
        report.hot_nodes = hot_candidates;

        node_reports.insert(target.to_string(), report.clone());

        Ok(DagEvalOutput {
            target: target.to_string(),
            geometry: inspect_geo,
            report,
            node_reports,
            cached_nodes: cached_set.into_iter().collect(),
            recomputed_nodes: recomputed_set.into_iter().collect(),
        })
    }

    /// Evaluates `before` and `after` nodes under `inspection` (reusing the warm DAG & report LRU caches)
    /// and returns a structured [`NodeDiffReport`] alongside the `after` geometry for optional close-up rendering.
    pub fn compare_nodes(
        &self,
        graph: &GraphIr,
        before: &str,
        after: &str,
        inspection: &InspectionOptions,
    ) -> Result<(NodeDiffReport, Arc<Geometry>), DagError> {
        inspection.validate().map_err(|source| DagError::Inspect {
            node: after.to_string(),
            source,
        })?;
        let no_inspect = InspectionOptions {
            level: polyinvoker_inspect::InspectionLevel::None,
            ..Default::default()
        };
        let a_eval = self.eval_node_with_inspection(graph, after, &[], &no_inspect)?;
        let b_eval = self.eval_node_with_inspection(graph, before, &[], &no_inspect)?;

        // Freeze `InspectionProfile::Auto` thresholds to `after`'s scale so comparing a small
        // upstream part against a larger merged assembly never triggers spurious scale-shift diffs.
        let frozen = freeze_inspection_scale(inspection, &a_eval.geometry);
        let b_hash = self.content_hash_of(&b_eval.geometry);
        let a_hash = self.content_hash_of(&a_eval.geometry);
        let b_rep = self.inspect_or_cached(
            before,
            &b_eval.geometry,
            b_hash,
            b_eval.report.eval_time_ms,
            b_eval.report.cache_hit,
            &[],
            &frozen,
        )?;
        let a_rep = self.inspect_or_cached(
            after,
            &a_eval.geometry,
            a_hash,
            a_eval.report.eval_time_ms,
            a_eval.report.cache_hit,
            &[],
            &frozen,
        )?;
        let diff = compare_geometries(
            before,
            &b_eval.geometry,
            &b_rep,
            after,
            &a_eval.geometry,
            &a_rep,
        );
        Ok((diff, a_eval.geometry))
    }

    /// Evaluates ancestors of `target` in a single O(N) topological pass, inspects `target` first to
    /// identify which defect classes actually persist in the final output, and pinpoints the earliest
    /// ancestor node that introduced one of those real defects or dropped a watched semantic group.
    pub fn find_first_regression(
        &self,
        graph: &GraphIr,
        target: &str,
        inspection: &InspectionOptions,
        watch_groups: &[String],
        strict: bool,
    ) -> Result<(RegressionReport, Option<Arc<Geometry>>), DagError> {
        inspection.validate().map_err(|source| DagError::Inspect {
            node: target.to_string(),
            source,
        })?;
        let expanded = graph.expand_subgraphs()?;
        let g = expanded.as_ref();
        let ancestors = g.ancestor_topological_order(target)?;
        let recipe_keys = compute_recipe_keys(g, &ancestors);

        // Single O(N) topological geometry evaluation pass (zero O(N^2) re-expansion / re-hashing).
        let mut evaluated_geos: HashMap<String, Arc<Geometry>> =
            HashMap::with_capacity(ancestors.len());
        let mut node_timings: HashMap<String, (f64, bool)> =
            HashMap::with_capacity(ancestors.len());
        for node_name in &ancestors {
            let def = &g.nodes[node_name];
            let recipe_key = recipe_keys[node_name];
            #[cfg(not(target_arch = "wasm32"))]
            let start = std::time::Instant::now();
            let (geo, cache_hit) = if let Some(hit) = self.cache_get(&recipe_key) {
                (hit, true)
            } else {
                let mut input_geos: Vec<&Geometry> = Vec::with_capacity(def.inputs.len());
                let mut input_arcs: Vec<Arc<Geometry>> = Vec::with_capacity(def.inputs.len());
                let mut input_hashes: Vec<ContentHash> = Vec::with_capacity(def.inputs.len());
                for inp in &def.inputs {
                    let ig = evaluated_geos
                        .get(inp)
                        .ok_or_else(|| DagError::UnknownTargetNode(inp.clone()))?;
                    input_geos.push(ig.as_ref());
                    input_arcs.push(Arc::clone(ig));
                    input_hashes.push(self.content_hash_of(ig));
                }
                let exec_key = compute_exec_key(g, node_name, &def.params, &input_hashes);
                if let Some(semantic_hit) = self.cache_get(&exec_key) {
                    self.cache_insert(&[recipe_key], &semantic_hit);
                    (semantic_hit, true)
                } else {
                    let computed = match &def.params {
                        OperatorParams::ForEach(fe) => {
                            let budget = crate::for_each::ForEachBudget::new();
                            self.eval_for_each_node(g, node_name, fe, &input_arcs, 0, &budget)?
                        }
                        _ => execute_op(&def.params, &input_geos).map_err(|source| {
                            DagError::NodeEval {
                                node: node_name.clone(),
                                source,
                            }
                        })?,
                    };
                    let arc_geo = Arc::new(computed);
                    self.cache_insert(&[recipe_key, exec_key], &arc_geo);
                    (arc_geo, false)
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = elapsed_ms_since(start);
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms = 0.0f64;

            evaluated_geos.insert(node_name.clone(), geo);
            node_timings.insert(node_name.clone(), (elapsed_ms, cache_hit));
        }

        // Promote InspectionLevel so defects checked by `find_first_regression` are always computed,
        // and freeze `InspectionProfile::Auto` thresholds to `target`'s scale!
        let target_geo = evaluated_geos
            .get(target)
            .ok_or_else(|| DagError::UnknownTargetNode(target.to_string()))?;
        let mut eff_opts = inspection.clone();
        eff_opts.level = eff_opts.level.at_least(if strict {
            polyinvoker_inspect::InspectionLevel::Standard
        } else {
            polyinvoker_inspect::InspectionLevel::Fast
        });
        let eff_opts = freeze_inspection_scale(&eff_opts, target_geo);

        // Inspect `target` FIRST to determine which defect categories actually persist in `target`.
        // Transient upstream defects (e.g. point-cloud `scatter`, pre-merge `array`, boolean cutters)
        // that vanish by `target` will never be misattributed.
        let target_hash = self.content_hash_of(target_geo);
        let (t_ms, t_hit) = node_timings[target];
        let target_rep =
            self.inspect_or_cached(target, target_geo, target_hash, t_ms, t_hit, &[], &eff_opts)?;
        let th = target_rep.topology_health;
        let track_nan = th.has_nan;
        let track_deg = th.degenerate_faces > 0;
        let track_nme = th.non_manifold_edges > 0;
        let track_nmv = th.non_manifold_vertices > 0;
        let track_flt = strict && th.floating_components > 0 && target_geo.prim_count() > 0;
        let track_int = strict && th.intersecting_pairs > 0 && target_geo.prim_count() > 0;
        let track_bnd = strict && th.boundary_edges > 0 && target_geo.prim_count() > 0;
        let missing_watch_groups: HashSet<&str> = watch_groups
            .iter()
            .filter(|wg| {
                !target_rep
                    .groups
                    .get(wg.as_str())
                    .is_some_and(|gs| gs.selected_count > 0)
            })
            .map(String::as_str)
            .collect();

        if !track_nan
            && !track_deg
            && !track_nme
            && !track_nmv
            && !track_flt
            && !track_int
            && !track_bnd
            && missing_watch_groups.is_empty()
        {
            return Ok((
                RegressionReport {
                    target: target.to_string(),
                    regressed: false,
                    first_regression_node: None,
                    upstream_node: None,
                    op: None,
                    reasons: Vec::new(),
                    diff: None,
                    suggested_focus_bounds: None,
                    inspected_nodes: 1,
                },
                None,
            ));
        }

        // Lazy memoized node inspector + backward defective-lineage tracing from `target`:
        // walking backwards ONLY through parents that carry the same defect category guarantees
        // transient upstream defects healed before `target` (e.g. `scatter`, pre-merge `copy_to_points`
        // / `array`) are never misattributed as causing a downstream regression!
        let topo_rank: HashMap<&str, usize> = ancestors
            .iter()
            .enumerate()
            .map(|(idx, n)| (n.as_str(), idx))
            .collect();
        let mut reports: HashMap<String, GeoReport> = HashMap::new();
        reports.insert(target.to_string(), target_rep);

        let ensure_report =
            |node: &str, reports: &mut HashMap<String, GeoReport>| -> Result<(), DagError> {
                if reports.contains_key(node) {
                    return Ok(());
                }
                let geo = &evaluated_geos[node];
                let h = self.content_hash_of(geo);
                let (ms, hit) = node_timings[node];
                let rep = self.inspect_or_cached(node, geo, h, ms, hit, &[], &eff_opts)?;
                reports.insert(node.to_string(), rep);
                Ok(())
            };

        // Candidate root-cause reasons indexed by topological rank.
        let mut origins: BTreeMap<usize, (String, Vec<String>, Option<String>)> = BTreeMap::new();
        let record_origin =
            |origins: &mut BTreeMap<usize, (String, Vec<String>, Option<String>)>,
             node: &str,
             reason: String,
             preferred_parent: Option<String>| {
                let rank = topo_rank[node];
                let entry = origins
                    .entry(rank)
                    .or_insert_with(|| (node.to_string(), Vec::new(), None));
                if !entry.1.contains(&reason) {
                    entry.1.push(reason);
                }
                if entry.2.is_none() && preferred_parent.is_some() {
                    entry.2 = preferred_parent;
                }
            };

        let trace_defect =
            |pred: fn(&GeoReport, &Geometry) -> bool,
             reason_fn: fn(&GeoReport, usize) -> Option<String>,
             reports: &mut HashMap<String, GeoReport>,
             origins: &mut BTreeMap<usize, (String, Vec<String>, Option<String>)>|
             -> Result<(), DagError> {
                let mut work = vec![target.to_string()];
                let mut visited: HashSet<String> = HashSet::from([target.to_string()]);
                while let Some(u) = work.pop() {
                    ensure_report(&u, reports)?;
                    let def = &g.nodes[&u];
                    let mut defective_parents = Vec::new();
                    let mut closed_poly_parents = 0usize;
                    for p in &def.inputs {
                        ensure_report(p, reports)?;
                        let pr = &reports[p];
                        let pg = &evaluated_geos[p];
                        if pg.prim_count() > 0 && pr.topology_health.boundary_edges == 0 {
                            closed_poly_parents += 1;
                        }
                        if pred(pr, pg) {
                            defective_parents.push(p.clone());
                        }
                    }
                    if defective_parents.is_empty() {
                        let ur = &reports[&u];
                        if let Some(reason) = reason_fn(ur, closed_poly_parents) {
                            record_origin(origins, &u, reason, None);
                        }
                    } else {
                        for p in defective_parents {
                            if visited.insert(p.clone()) {
                                work.push(p);
                            }
                        }
                    }
                }
                Ok(())
            };

        if track_nan {
            trace_defect(
                |r, _| r.topology_health.has_nan,
                |_, _| Some("introduced NaN/Inf coordinates".to_string()),
                &mut reports,
                &mut origins,
            )?;
        }
        if track_deg {
            trace_defect(
                |r, _| r.topology_health.degenerate_faces > 0,
                |r, _| {
                    let n = r.topology_health.degenerate_faces;
                    Some(format!("introduced {n} degenerate face(s) (total {n})"))
                },
                &mut reports,
                &mut origins,
            )?;
        }
        if track_nme {
            trace_defect(
                |r, _| r.topology_health.non_manifold_edges > 0,
                |r, _| {
                    let n = r.topology_health.non_manifold_edges;
                    Some(format!("introduced {n} non-manifold edge(s) (total {n})"))
                },
                &mut reports,
                &mut origins,
            )?;
        }
        if track_nmv {
            trace_defect(
                |r, _| r.topology_health.non_manifold_vertices > 0,
                |r, _| {
                    let n = r.topology_health.non_manifold_vertices;
                    Some(format!(
                        "introduced {n} non-manifold vertex/vertices (total {n})"
                    ))
                },
                &mut reports,
                &mut origins,
            )?;
        }
        if track_flt {
            trace_defect(
                |r, geo| geo.prim_count() > 0 && r.topology_health.floating_components > 0,
                |r, _| {
                    let n = r.topology_health.floating_components;
                    Some(format!("introduced {n} floating component(s) (total {n})"))
                },
                &mut reports,
                &mut origins,
            )?;
        }
        if track_int {
            trace_defect(
                |r, geo| geo.prim_count() > 0 && r.topology_health.intersecting_pairs > 0,
                |r, _| {
                    let n = r.topology_health.intersecting_pairs;
                    Some(format!("introduced {n} intersecting pair(s) (total {n})"))
                },
                &mut reports,
                &mut origins,
            )?;
        }
        if track_bnd {
            // Only flag watertightness regression when a node takes closed polygon parent(s)
            // and opens boundary edges (leaf open sheets like `grid`/cards are intentionally open).
            trace_defect(
                |r, geo| geo.prim_count() > 0 && r.topology_health.boundary_edges > 0,
                |r, closed_poly_parents| {
                    if closed_poly_parents > 0 {
                        let n = r.topology_health.boundary_edges;
                        Some(format!("introduced {n} boundary edge(s) (total {n})"))
                    } else {
                        None
                    }
                },
                &mut reports,
                &mut origins,
            )?;
        }

        // Trace each watched group that is missing at `target` backwards to the exact node(s)
        // where a parent had the group (`selected_count > 0`) and the child lost it.
        for wg in watch_groups {
            if !missing_watch_groups.contains(wg.as_str()) {
                continue;
            }
            let mut work = vec![target.to_string()];
            let mut visited: HashSet<String> = HashSet::from([target.to_string()]);
            while let Some(u) = work.pop() {
                let def = &g.nodes[&u];
                for p in &def.inputs {
                    ensure_report(p, &mut reports)?;
                    let parent_has_wg = reports[p]
                        .groups
                        .get(wg)
                        .is_some_and(|gs| gs.selected_count > 0);
                    if parent_has_wg {
                        record_origin(
                            &mut origins,
                            &u,
                            format!("lost watched group '{wg}'"),
                            Some(p.clone()),
                        );
                    } else if visited.insert(p.clone()) {
                        work.push(p.clone());
                    }
                }
            }
        }

        if let Some((_rank, (node_name, new_reasons, lost_group_parent))) =
            origins.into_iter().next()
        {
            let def = &g.nodes[&node_name];
            let cur_geo = &evaluated_geos[&node_name];
            let upstream_name = lost_group_parent.or_else(|| def.inputs.first().cloned());
            if let Some(up) = upstream_name.as_deref() {
                ensure_report(up, &mut reports)?;
            }
            let report = &reports[&node_name];
            let diff = upstream_name.as_ref().and_then(|up| {
                let ug = evaluated_geos.get(up)?;
                let ur = reports.get(up)?;
                Some(compare_geometries(up, ug, ur, &node_name, cur_geo, report))
            });
            let focus_bounds = diff
                .as_ref()
                .and_then(|d| d.suggested_focus_bounds)
                .or_else(|| report.primary_focus_bounds());
            let inspected_nodes = reports.len();
            return Ok((
                RegressionReport {
                    target: target.to_string(),
                    regressed: true,
                    first_regression_node: Some(node_name),
                    upstream_node: upstream_name,
                    op: Some(def.params.op_name().to_string()),
                    reasons: new_reasons,
                    diff,
                    suggested_focus_bounds: focus_bounds,
                    inspected_nodes,
                },
                Some(Arc::clone(cur_geo)),
            ));
        }

        Ok((
            RegressionReport {
                target: target.to_string(),
                regressed: false,
                first_regression_node: None,
                upstream_node: None,
                op: None,
                reasons: Vec::new(),
                diff: None,
                suggested_focus_bounds: None,
                inspected_nodes: reports.len(),
            },
            None,
        ))
    }

    /// Evaluates an already-expanded subgraph using preloaded input geometries (for `for_each` iterations),
    /// reusing the shared Tier-2 content-addressed geometry cache across identical pieces.
    pub(crate) fn eval_expanded_with_preloaded(
        &self,
        graph: &GraphIr,
        target: &str,
        preloaded: &HashMap<String, Arc<Geometry>>,
        for_each_depth: usize,
        budget: &crate::for_each::ForEachBudget,
    ) -> Result<Arc<Geometry>, DagError> {
        // Iterative explicit-stack postorder topological sort (safe on Rayon worker stacks
        // even for deep linear chains up to MAX_EXPANDED_NODES).
        let mut visited: HashSet<&str> = HashSet::new();
        let mut active: HashSet<&str> = HashSet::new();
        let mut order: Vec<String> = Vec::new();
        let mut stack: Vec<(&str, bool)> = vec![(target, false)];
        while let Some((node, expanded)) = stack.pop() {
            if preloaded.contains_key(node) {
                continue;
            }
            if expanded {
                active.remove(node);
                if visited.insert(node) {
                    order.push(node.to_string());
                }
                continue;
            }
            if visited.contains(node) {
                continue;
            }
            if !active.insert(node) {
                return Err(DagError::CycleDetected(node.to_string()));
            }
            let def = graph
                .nodes
                .get(node)
                .ok_or_else(|| DagError::UnknownTargetNode(node.to_string()))?;
            stack.push((node, true));
            for inp in def.inputs.iter().rev() {
                let inp_s = inp.as_str();
                if preloaded.contains_key(inp_s) || visited.contains(inp_s) {
                    continue;
                }
                if active.contains(inp_s) {
                    return Err(DagError::CycleDetected(inp.clone()));
                }
                stack.push((inp_s, false));
            }
        }

        let mut evaluated: HashMap<String, Arc<Geometry>> = preloaded.clone();
        for node_name in &order {
            let def = &graph.nodes[node_name];
            let mut input_geos: Vec<&Geometry> = Vec::with_capacity(def.inputs.len());
            let mut input_arcs: Vec<Arc<Geometry>> = Vec::with_capacity(def.inputs.len());
            let mut input_hashes: Vec<ContentHash> = Vec::with_capacity(def.inputs.len());
            for inp in &def.inputs {
                let g = evaluated
                    .get(inp)
                    .ok_or_else(|| DagError::UnknownTargetNode(inp.clone()))?;
                input_geos.push(g.as_ref());
                input_arcs.push(Arc::clone(g));
                input_hashes.push(self.content_hash_of(g));
            }
            let exec_key = compute_exec_key(graph, node_name, &def.params, &input_hashes);
            let arc_geo = if let Some(hit) = self.cache_get(&exec_key) {
                hit
            } else {
                let computed = match &def.params {
                    OperatorParams::ForEach(fe) => self.eval_for_each_node(
                        graph,
                        node_name,
                        fe,
                        &input_arcs,
                        for_each_depth,
                        budget,
                    )?,
                    _ => execute_op(&def.params, &input_geos).map_err(|source| {
                        DagError::NodeEval {
                            node: node_name.clone(),
                            source,
                        }
                    })?,
                };
                let arc = Arc::new(computed);
                self.cache_insert(&[exec_key], &arc);
                arc
            };
            evaluated.insert(node_name.clone(), arc_geo);
        }

        evaluated
            .get(target)
            .cloned()
            .ok_or_else(|| DagError::UnknownTargetNode(target.to_string()))
    }
}

fn freeze_inspection_scale(opts: &InspectionOptions, ref_geo: &Geometry) -> InspectionOptions {
    let mut frozen = opts.clone();
    if frozen.profile == polyinvoker_inspect::InspectionProfile::Auto {
        let resolved = frozen.resolve_for_geometry(ref_geo);
        frozen.contact_tolerance = Some(resolved.contact_tolerance);
        frozen.ground_tolerance = Some(resolved.ground_tolerance);
        frozen.min_triangle_area = Some(resolved.min_triangle_area);
    }
    frozen
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_HASHED_CONTENT_BYTES: u64 = 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
fn hash_single_file_stamp(hasher: &mut ContentHasher, path: &std::path::Path) -> Option<u64> {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path_str = canon.to_string_lossy();
    hasher.update(&(path_str.len() as u64).to_le_bytes());
    hasher.update(path_str.as_bytes());
    match std::fs::metadata(&canon) {
        Ok(meta) if meta.is_file() => {
            hasher.update(&[1u8]);
            hasher.update(&meta.len().to_le_bytes());
            if meta.len() <= MAX_HASHED_CONTENT_BYTES
                && let Ok(bytes) = std::fs::read(&canon)
            {
                hasher.update(&[0xC1u8]);
                hasher.update(&(bytes.len() as u64).to_le_bytes());
                hasher.update(&bytes);
                return Some(meta.len());
            }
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
        _ => {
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

#[allow(clippy::too_many_arguments)]
fn hash_subgraph_closure(
    hasher: &mut ContentHasher,
    sub_def: &crate::ir::SubgraphDef,
    available_inlines: &BTreeMap<String, crate::ir::SubgraphDef>,
    cur_base_dir: Option<&std::path::Path>,
    sandbox_root: Option<&std::path::Path>,
    visited_inlines: &mut HashSet<String>,
    visited_files: &mut HashSet<std::path::PathBuf>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    if let Ok(sub_bytes) = serde_json::to_vec(sub_def) {
        hasher.update(&[0x53u8]);
        hasher.update(&(sub_bytes.len() as u64).to_le_bytes());
        hasher.update(&sub_bytes);
    }
    let mut merged_inlines = available_inlines.clone();
    for (k, v) in &sub_def.subgraphs {
        merged_inlines.insert(k.clone(), v.clone());
    }
    for raw_node in sub_def.nodes.values() {
        let Some(obj) = raw_node.as_object() else {
            continue;
        };
        let Some(op) = obj.get("op").and_then(serde_json::Value::as_str) else {
            continue;
        };
        match op {
            "subgraph" | "for_each" => {
                if let Some(sub_name) = obj.get("subgraph").and_then(serde_json::Value::as_str)
                    && visited_inlines.len() < 64
                    && visited_inlines.insert(sub_name.to_string())
                    && let Some(child_def) = merged_inlines.get(sub_name)
                {
                    hasher.update(sub_name.as_bytes());
                    hash_subgraph_closure(
                        hasher,
                        child_def,
                        &merged_inlines,
                        cur_base_dir,
                        sandbox_root,
                        visited_inlines,
                        visited_files,
                        depth + 1,
                    );
                }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(raw_p) = obj.get("path").and_then(serde_json::Value::as_str)
                    && visited_files.len() < 64
                    && let Ok(resolved) = crate::ir::resolve_existing_file_with_sandbox(
                        raw_p,
                        cur_base_dir,
                        sandbox_root,
                        "<cache-hash>",
                        &["toml", "json"],
                    )
                {
                    let key_p = std::fs::canonicalize(&resolved).unwrap_or(resolved);
                    if visited_files.insert(key_p.clone()) {
                        let _ = hash_single_file_stamp(hasher, &key_p);
                        if let Ok(meta) = std::fs::metadata(&key_p)
                            && meta.is_file()
                            && meta.len() <= MAX_HASHED_CONTENT_BYTES
                            && let Ok(src) = std::fs::read_to_string(&key_p)
                            && let Ok(child_def) = crate::ir::SubgraphDef::parse_auto(&src)
                        {
                            let next_dir = key_p.parent().filter(|d| !d.as_os_str().is_empty());
                            hash_subgraph_closure(
                                hasher,
                                &child_def,
                                &merged_inlines,
                                next_dir.or(cur_base_dir),
                                sandbox_root,
                                visited_inlines,
                                visited_files,
                                depth + 1,
                            );
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            "import_glb" | "import_obj" => {
                if let Some(raw_p) = obj.get("path").and_then(serde_json::Value::as_str) {
                    let allowed: &[&str] = if op == "import_glb" {
                        &["glb", "gltf"]
                    } else {
                        &["obj"]
                    };
                    if let Ok(resolved) = crate::ir::resolve_existing_file_with_sandbox(
                        raw_p,
                        cur_base_dir,
                        sandbox_root,
                        "<cache-hash>",
                        allowed,
                    ) {
                        hash_external_asset_stamp(hasher, &resolved);
                    }
                }
            }
            _ => {}
        }
    }
}

fn hash_operator_params(
    hasher: &mut ContentHasher,
    graph: &GraphIr,
    node_name: &str,
    params: &OperatorParams,
) {
    let param_bytes = params.canonical_json_bytes();
    hasher.update(&(param_bytes.len() as u64).to_le_bytes());
    hasher.update(&param_bytes);
    match params {
        #[cfg(not(target_arch = "wasm32"))]
        OperatorParams::ImportGlb(glb) => {
            hash_external_asset_stamp(hasher, std::path::Path::new(&glb.path));
        }
        #[cfg(not(target_arch = "wasm32"))]
        OperatorParams::ImportObj(obj) => {
            hash_external_asset_stamp(hasher, std::path::Path::new(&obj.path));
        }
        OperatorParams::ForEach(fe) => {
            let scope = graph.for_each_scopes.get(node_name);
            let scope_subgraphs = scope
                .map(|s| &s.inline_subgraphs)
                .unwrap_or(&graph.subgraphs);
            let scope_base_dir = scope
                .map(|s| s.base_dir.as_deref())
                .unwrap_or(graph.base_dir.as_deref());

            // Always include lexical base_dir to prevent cross-directory cache poisoning.
            if let Some(bd) = scope_base_dir {
                #[cfg(not(target_arch = "wasm32"))]
                let bd_canon = std::fs::canonicalize(bd).unwrap_or_else(|_| bd.to_path_buf());
                #[cfg(target_arch = "wasm32")]
                let bd_canon = bd.to_path_buf();
                let s = bd_canon.to_string_lossy();
                hasher.update(&[0x42u8]);
                hasher.update(&(s.len() as u64).to_le_bytes());
                hasher.update(s.as_bytes());
            } else {
                hasher.update(&[0x40u8]);
            }

            let mut visited_inlines = HashSet::new();
            let mut visited_files = HashSet::new();
            if let Some(sub_name) = &fe.subgraph
                && let Some(sub_def) = scope_subgraphs.get(sub_name)
            {
                visited_inlines.insert(sub_name.clone());
                hash_subgraph_closure(
                    hasher,
                    sub_def,
                    scope_subgraphs,
                    scope_base_dir,
                    graph.sandbox_root.as_deref(),
                    &mut visited_inlines,
                    &mut visited_files,
                    0,
                );
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(p) = &fe.path {
                let resolve_base = if graph.is_expanded {
                    None
                } else {
                    scope_base_dir
                };
                if let Ok(resolved) = crate::ir::resolve_existing_file_with_sandbox(
                    p,
                    resolve_base,
                    graph.sandbox_root.as_deref(),
                    node_name,
                    &["toml", "json"],
                ) {
                    let key_p = std::fs::canonicalize(&resolved).unwrap_or(resolved);
                    visited_files.insert(key_p.clone());
                    let _ = hash_single_file_stamp(hasher, &key_p);
                    if let Ok(meta) = std::fs::metadata(&key_p)
                        && meta.is_file()
                        && meta.len() <= MAX_HASHED_CONTENT_BYTES
                        && let Ok(src) = std::fs::read_to_string(&key_p)
                        && let Ok(sub_def) = crate::ir::SubgraphDef::parse_auto(&src)
                    {
                        let next_dir = key_p.parent().filter(|d| !d.as_os_str().is_empty());
                        hash_subgraph_closure(
                            hasher,
                            &sub_def,
                            scope_subgraphs,
                            next_dir.or(scope_base_dir),
                            graph.sandbox_root.as_deref(),
                            &mut visited_inlines,
                            &mut visited_files,
                            0,
                        );
                    }
                } else {
                    let _ = hash_single_file_stamp(hasher, std::path::Path::new(p));
                }
            }
        }
        _ => {}
    }
}

fn compute_recipe_keys(graph: &GraphIr, topo_order: &[String]) -> HashMap<String, ContentHash> {
    let mut keys = HashMap::with_capacity(topo_order.len());
    for node_name in topo_order {
        let def = &graph.nodes[node_name];
        let mut hasher = ContentHasher::new();
        hasher.update(b"POLYINVOKER_DAG_RECIPE_V1");
        hash_operator_params(&mut hasher, graph, node_name, &def.params);
        hasher.update(&(def.inputs.len() as u64).to_le_bytes());
        for inp in &def.inputs {
            let inp_key: &ContentHash = &keys[inp];
            hasher.update(inp_key.as_bytes());
        }
        keys.insert(node_name.clone(), hasher.finalize());
    }
    keys
}

fn compute_exec_key(
    graph: &GraphIr,
    node_name: &str,
    params: &OperatorParams,
    input_hashes: &[ContentHash],
) -> ContentHash {
    let mut hasher = ContentHasher::new();
    hasher.update(b"POLYINVOKER_DAG_EXEC_V1");
    hash_operator_params(&mut hasher, graph, node_name, params);
    hasher.update(&(input_hashes.len() as u64).to_le_bytes());
    for h in input_hashes {
        hasher.update(h.as_bytes());
    }
    hasher.finalize()
}
