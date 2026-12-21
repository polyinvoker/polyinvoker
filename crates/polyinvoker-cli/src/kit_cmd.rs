use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{Result, anyhow};
use polyinvoker_dag::{DagEngine, GraphIr, GraphMeta, RegressionReport};
use polyinvoker_inspect::{
    AssertionResult, InspectionLevel, InspectionOptions, ValidationIssue, build_validation_report,
};
use serde::Serialize;
use serde_json::Value;

const MAX_KIT_RANDOM_SAMPLES: usize = 1024;

#[derive(Debug, Clone, Serialize)]
pub struct KitParamInfo {
    pub default: Value,
    pub param_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KitInfoPayload {
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<GraphMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    pub node_count: usize,
    pub params: BTreeMap<String, KitParamInfo>,
    pub presets: BTreeMap<String, BTreeMap<String, Value>>,
    pub assertions: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inspection: Option<InspectionOptions>,
    pub subgraphs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct KitVerifyOptions {
    pub extremes: bool,
    pub random: usize,
    pub seed: u64,
    pub strict: bool,
    pub allow_out_of_range: bool,
    pub node: Option<String>,
    pub inspection: InspectionOptions,
}

impl Default for KitVerifyOptions {
    fn default() -> Self {
        Self {
            extremes: false,
            random: 0,
            seed: 1337,
            strict: false,
            allow_out_of_range: false,
            node: None,
            inspection: InspectionOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct KitCaseResult {
    pub name: String,
    pub params: BTreeMap<String, Value>,
    pub passed: bool,
    pub eval_time_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failed_assertions: Vec<AssertionResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<ValidationIssue>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<ValidationIssue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_regression: Option<RegressionReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KitVerifyReport {
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<GraphMeta>,
    pub target: String,
    pub strict: bool,
    pub passed: bool,
    pub total_cases: usize,
    pub passed_cases: usize,
    pub failed_cases: usize,
    pub pass_rate: f64,
    pub total_time_ms: f64,
    pub cases: Vec<KitCaseResult>,
}

fn sanitize_md_inline(raw: &str) -> String {
    raw.replace(['\r', '\n'], " ")
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('|', "\\|")
        .replace('`', "'")
}

impl KitVerifyReport {
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        let title = sanitize_md_inline(
            self.meta
                .as_ref()
                .and_then(|m| m.name.as_deref())
                .unwrap_or(&self.source),
        );
        let source_safe = sanitize_md_inline(&self.source);
        let target_safe = sanitize_md_inline(&self.target);
        let badge = if self.passed { "PASS" } else { "FAIL" };
        md.push_str(&format!(
            "## Kit Verification: {title} ({badge})\n\n- **Source**: `{source_safe}`\n- **Target**: `{target_safe}`\n- **Strict**: `{}`\n- **Passed**: {}/{} ({:.1}%)\n- **Total Time**: {:.1} ms\n\n",
            self.strict,
            self.passed_cases,
            self.total_cases,
            self.pass_rate * 100.0,
            self.total_time_ms
        ));
        md.push_str(
            "| Case | Status | Time (ms) | Errors | Warnings | Failed Assertions | Notes |\n",
        );
        md.push_str("| --- | --- | ---: | ---: | ---: | ---: | --- |\n");
        for c in &self.cases {
            let st = if c.passed { "PASS" } else { "FAIL" };
            let note = if let Some(err) = &c.error {
                err.clone()
            } else if let Some(reg) = &c.first_regression
                && let Some(culprit) = &reg.first_regression_node
            {
                format!(
                    "first regression @ '{}': {}",
                    culprit,
                    reg.reasons.join("; ")
                )
            } else if !c.failed_assertions.is_empty() {
                c.failed_assertions
                    .iter()
                    .map(|a| a.expr.as_str())
                    .collect::<Vec<_>>()
                    .join("; ")
            } else if !c.warnings.is_empty() {
                c.warnings
                    .iter()
                    .map(|w| w.code.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            } else {
                "-".to_string()
            };
            md.push_str(&format!(
                "| `{}` | {} | {:.1} | {} | {} | {} | {} |\n",
                sanitize_md_inline(&c.name),
                st,
                c.eval_time_ms,
                c.errors.len(),
                c.warnings.len(),
                c.failed_assertions.len(),
                sanitize_md_inline(&note)
            ));
        }
        md
    }
}

fn value_type_name(v: &Value) -> &'static str {
    match v {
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
    }
}

pub fn build_kit_info(ir: &GraphIr, source: &str) -> KitInfoPayload {
    let mut params = BTreeMap::new();
    let declared_defaults = ir.default_params();
    for (k, v) in &ir.params {
        let def_val = declared_defaults.get(k).unwrap_or(v);
        if let Some(spec) = ir.param_specs.get(k) {
            params.insert(
                k.clone(),
                KitParamInfo {
                    default: spec.default.clone(),
                    param_type: value_type_name(&spec.default).to_string(),
                    min: spec.min,
                    max: spec.max,
                    step: spec.step,
                    choices: spec.choices.clone(),
                    description: spec.description.clone(),
                },
            );
        } else {
            params.insert(
                k.clone(),
                KitParamInfo {
                    default: def_val.clone(),
                    param_type: value_type_name(def_val).to_string(),
                    min: None,
                    max: None,
                    step: None,
                    choices: Vec::new(),
                    description: None,
                },
            );
        }
    }
    let target = ir.output.as_ref().map(|o| o.target.clone());
    let assertions = ir
        .output
        .as_ref()
        .map(|o| o.assertions.clone())
        .unwrap_or_default();
    let subgraphs = ir.subgraphs.keys().cloned().collect();
    KitInfoPayload {
        source: source.to_string(),
        meta: ir.meta.clone(),
        target,
        node_count: ir.nodes.len(),
        params,
        presets: ir.presets.clone(),
        assertions,
        inspection: ir.inspection.clone(),
        subgraphs,
    }
}

fn number_value_matching_default(
    num: f64,
    default_val: &Value,
    lo: Option<f64>,
    hi: Option<f64>,
    round_up_int: bool,
) -> Value {
    if default_val.is_i64() || default_val.is_u64() {
        let mut iv = if round_up_int {
            num.ceil()
        } else {
            num.floor()
        };
        if let Some(min_v) = lo {
            iv = iv.max(min_v.ceil());
        }
        if let Some(max_v) = hi {
            iv = iv.min(max_v.floor());
        }
        if !iv.is_finite() {
            return default_val.clone();
        }
        let clamped = iv.clamp(i64::MIN as f64, i64::MAX as f64) as i64;
        Value::from(clamped)
    } else {
        let mut clean = if num.abs() >= 1e-3 && num.abs() < 1e9 {
            let rounded = (num * 1_000_000.0).round() / 1_000_000.0;
            let in_lo = lo.is_none_or(|l| rounded >= l - 1e-12);
            let in_hi = hi.is_none_or(|h| rounded <= h + 1e-12);
            if in_lo && in_hi { rounded } else { num }
        } else {
            num
        };
        if let Some(l) = lo {
            clean = clean.max(l);
        }
        if let Some(h) = hi {
            clean = clean.min(h);
        }
        serde_json::Number::from_f64(clean)
            .map(Value::Number)
            .unwrap_or_else(|| default_val.clone())
    }
}

fn uniform_float_in_range(lo: f64, hi: f64, t: f64) -> f64 {
    let diff = hi - lo;
    if diff.is_finite() {
        (lo + t * diff).clamp(lo, hi)
    } else {
        (lo * (1.0 - t) + hi * t).clamp(lo, hi)
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

pub fn verify_kit_with_engine(
    engine: &DagEngine,
    ir: &GraphIr,
    source_label: &str,
    opts: &KitVerifyOptions,
) -> Result<KitVerifyReport> {
    let t_total = Instant::now();
    let target = opts
        .node
        .clone()
        .or_else(|| ir.output.as_ref().map(|o| o.target.clone()))
        .or_else(|| {
            if ir.nodes.len() == 1 {
                ir.nodes.keys().next().cloned()
            } else {
                None
            }
        })
        .ok_or_else(|| {
            anyhow!("kit '{source_label}' has no [output].target and no --node specified")
        })?;

    let assertions: Vec<String> = match &ir.output {
        Some(out) if out.target == target => out.assertions.clone(),
        _ => Vec::new(),
    };

    let mut insp_opts = opts.inspection.clone();
    insp_opts.level = insp_opts.level.at_least(InspectionLevel::Standard);
    insp_opts.validate()?;

    if opts.random > MAX_KIT_RANDOM_SAMPLES {
        anyhow::bail!(
            "--random ({}) exceeds maximum allowed sample count ({MAX_KIT_RANDOM_SAMPLES})",
            opts.random
        );
    }

    // Reset to declared kit defaults so verify_kit never leaks mutated MCP session params.
    let mut base_ir = ir.clone();
    base_ir.reset_params_to_defaults()?;
    let ir = &base_ir;

    let mut test_cases: Vec<(String, BTreeMap<String, Value>)> = Vec::new();
    test_cases.push(("default".to_string(), BTreeMap::new()));

    for (preset_name, preset_map) in &ir.presets {
        test_cases.push((format!("preset:{preset_name}"), preset_map.clone()));
    }

    if opts.extremes {
        for (key, spec) in &ir.param_specs {
            if !spec.choices.is_empty() {
                for choice in &spec.choices {
                    let mut m = BTreeMap::new();
                    m.insert(key.clone(), choice.clone());
                    let label = match choice {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    test_cases.push((format!("choice:{key}={label}"), m));
                }
                continue;
            }
            if let Some(lo) = spec.min {
                let mut m = BTreeMap::new();
                m.insert(
                    key.clone(),
                    number_value_matching_default(lo, &spec.default, spec.min, spec.max, true),
                );
                test_cases.push((format!("extreme:{key}=min"), m));
            }
            if let Some(hi) = spec.max {
                let mut m = BTreeMap::new();
                m.insert(
                    key.clone(),
                    number_value_matching_default(hi, &spec.default, spec.min, spec.max, false),
                );
                test_cases.push((format!("extreme:{key}=max"), m));
            }
        }
    }

    let random_count = opts.random;
    if random_count > 0 {
        let mut rng = SplitMix64::new(opts.seed);
        for idx in 0..random_count {
            let mut m = BTreeMap::new();
            for (key, spec) in &ir.param_specs {
                if !spec.choices.is_empty() {
                    let pick = (rng.next_u64() as usize) % spec.choices.len();
                    m.insert(key.clone(), spec.choices[pick].clone());
                } else if let (Some(lo), Some(hi)) = (spec.min, spec.max) {
                    let is_int = spec.default.is_i64() || spec.default.is_u64();
                    let sampled_val = if let Some(step) = spec.step
                        && step > 0.0
                    {
                        let raw_steps = (hi - lo) / step;
                        let sampled = if raw_steps.is_finite()
                            && raw_steps >= 0.0
                            && raw_steps <= (u64::MAX / 2) as f64
                        {
                            let n_steps = (raw_steps + 1e-9).floor().max(0.0) as u64;
                            let k = if n_steps == 0 {
                                0
                            } else {
                                rng.next_u64() % n_steps.saturating_add(1)
                            };
                            (lo + (k as f64) * step).min(hi)
                        } else {
                            uniform_float_in_range(lo, hi, rng.next_f64())
                        };
                        number_value_matching_default(
                            sampled,
                            &spec.default,
                            Some(lo),
                            Some(hi),
                            false,
                        )
                    } else if is_int {
                        let lo_ceil = lo.ceil();
                        let hi_floor = hi.floor();
                        if !lo_ceil.is_finite()
                            || !hi_floor.is_finite()
                            || hi_floor < lo_ceil
                            || lo_ceil > i64::MAX as f64
                            || hi_floor < i64::MIN as f64
                        {
                            spec.default.clone()
                        } else {
                            let i_lo = lo_ceil.clamp(i64::MIN as f64, i64::MAX as f64) as i64;
                            let i_hi = hi_floor.clamp(i64::MIN as f64, i64::MAX as f64) as i64;
                            let span: i128 = i128::from(i_hi) - i128::from(i_lo) + 1;
                            let picked = if span <= 1 {
                                i_lo
                            } else {
                                let r128 =
                                    (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
                                (i128::from(i_lo) + (r128 % (span as u128)) as i128) as i64
                            };
                            Value::from(picked)
                        }
                    } else {
                        let sampled = uniform_float_in_range(lo, hi, rng.next_f64());
                        number_value_matching_default(
                            sampled,
                            &spec.default,
                            Some(lo),
                            Some(hi),
                            false,
                        )
                    };
                    m.insert(key.clone(), sampled_val);
                }
            }
            test_cases.push((format!("random:{:03}", idx + 1), m));
        }
    }

    let mut cases = Vec::with_capacity(test_cases.len());
    let mut passed_cases = 0usize;

    for (name, overrides) in test_cases {
        let t_case = Instant::now();
        let mut case_ir = ir.clone();
        if let Err(err) = case_ir.set_params_with_bounds(&overrides, !opts.allow_out_of_range) {
            cases.push(KitCaseResult {
                name,
                params: case_ir.params,
                passed: false,
                eval_time_ms: t_case.elapsed().as_secs_f64() * 1000.0,
                content_hash: None,
                error: Some(err.to_string()),
                failed_assertions: Vec::new(),
                errors: Vec::new(),
                warnings: Vec::new(),
                first_regression: None,
            });
            continue;
        }

        let resolved_params = case_ir.params.clone();
        match engine.eval_node_with_inspection(&case_ir, &target, &assertions, &insp_opts) {
            Ok(out) => {
                let validation = build_validation_report(&out.report);
                let failed_assertions: Vec<AssertionResult> = out
                    .report
                    .assertion_results
                    .iter()
                    .filter(|a| !a.passed)
                    .cloned()
                    .collect();
                let health_ok = if opts.strict {
                    validation.strict_passed
                } else {
                    validation.passed
                };
                let case_passed = health_ok && failed_assertions.is_empty();
                let first_regression = if !case_passed {
                    let reg_opts = polyinvoker_inspect::effective_options_for_assertions(
                        &insp_opts,
                        &assertions,
                    );
                    engine
                        .find_first_regression(&case_ir, &target, &reg_opts, &[], opts.strict)
                        .ok()
                        .map(|(rep, _)| rep)
                } else {
                    None
                };
                if case_passed {
                    passed_cases += 1;
                }
                cases.push(KitCaseResult {
                    name,
                    params: resolved_params,
                    passed: case_passed,
                    eval_time_ms: t_case.elapsed().as_secs_f64() * 1000.0,
                    content_hash: Some(out.report.content_hash),
                    error: None,
                    failed_assertions,
                    errors: validation.errors,
                    warnings: validation.warnings,
                    first_regression,
                });
            }
            Err(err) => {
                cases.push(KitCaseResult {
                    name,
                    params: resolved_params,
                    passed: false,
                    eval_time_ms: t_case.elapsed().as_secs_f64() * 1000.0,
                    content_hash: None,
                    error: Some(err.to_string()),
                    failed_assertions: Vec::new(),
                    errors: Vec::new(),
                    warnings: Vec::new(),
                    first_regression: None,
                });
            }
        }
    }

    let total_cases = cases.len();
    let failed_cases = total_cases.saturating_sub(passed_cases);
    let pass_rate = if total_cases == 0 {
        1.0
    } else {
        passed_cases as f64 / total_cases as f64
    };

    Ok(KitVerifyReport {
        source: source_label.to_string(),
        meta: ir.meta.clone(),
        target,
        strict: opts.strict,
        passed: failed_cases == 0,
        total_cases,
        passed_cases,
        failed_cases,
        pass_rate,
        total_time_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        cases,
    })
}
