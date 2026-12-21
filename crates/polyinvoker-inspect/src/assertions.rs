use crate::GeoReport;
use crate::error::InspectError;

const MAX_ASSERTION_BYTES: usize = 8_192;
const MAX_ASSERTION_TOKENS: usize = 1_024;
const MAX_ASSERTION_DEPTH: usize = 64;

fn preview_expr(expr: &str) -> String {
    if expr.len() <= 128 {
        expr.to_string()
    } else {
        let mut end = 128;
        while !expr.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &expr[..end])
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Val {
    Num(f64),
    Bool(bool),
    Str(String),
    Skip,
}

impl Val {
    fn describe(&self) -> String {
        match self {
            Self::Num(n) => format!("{n}"),
            Self::Bool(b) => format!("{b}"),
            Self::Str(s) => format!("\"{s}\""),
            Self::Skip => "<skipped>".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Number(f64),
    Bool(bool),
    Str(String),
    And,
    Or,
    Not,
    Eq,
    Ne,
    Ge,
    Le,
    Gt,
    Lt,
    Plus,
    Minus,
    Star,
    Slash,
    Comma,
    LParen,
    RParen,
}

fn tokenize(expr: &str) -> Result<Vec<Token>, InspectError> {
    if expr.len() > MAX_ASSERTION_BYTES {
        return Err(InspectError::AssertionSyntax {
            expr: preview_expr(expr),
            reason: format!(
                "assertion length ({} bytes) exceeds maximum ({MAX_ASSERTION_BYTES} bytes)",
                expr.len()
            ),
        });
    }
    let mut tokens = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if tokens.len() >= MAX_ASSERTION_TOKENS {
            return Err(InspectError::AssertionSyntax {
                expr: preview_expr(expr),
                reason: format!("assertion exceeds maximum token count ({MAX_ASSERTION_TOKENS})"),
            });
        }
        if c == '(' {
            tokens.push(Token::LParen);
            i += 1;
        } else if c == ')' {
            tokens.push(Token::RParen);
            i += 1;
        } else if c == ',' {
            tokens.push(Token::Comma);
            i += 1;
        } else if c == '+' {
            tokens.push(Token::Plus);
            i += 1;
        } else if c == '-' {
            tokens.push(Token::Minus);
            i += 1;
        } else if c == '*' {
            tokens.push(Token::Star);
            i += 1;
        } else if c == '/' {
            tokens.push(Token::Slash);
            i += 1;
        } else if c == '&' && chars.get(i + 1) == Some(&'&') {
            tokens.push(Token::And);
            i += 2;
        } else if c == '|' && chars.get(i + 1) == Some(&'|') {
            tokens.push(Token::Or);
            i += 2;
        } else if c == '=' && chars.get(i + 1) == Some(&'=') {
            tokens.push(Token::Eq);
            i += 2;
        } else if c == '!' && chars.get(i + 1) == Some(&'=') {
            tokens.push(Token::Ne);
            i += 2;
        } else if c == '!' {
            tokens.push(Token::Not);
            i += 1;
        } else if c == '>' && chars.get(i + 1) == Some(&'=') {
            tokens.push(Token::Ge);
            i += 2;
        } else if c == '<' && chars.get(i + 1) == Some(&'=') {
            tokens.push(Token::Le);
            i += 2;
        } else if c == '>' {
            tokens.push(Token::Gt);
            i += 1;
        } else if c == '<' {
            tokens.push(Token::Lt);
            i += 1;
        } else if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let start = i;
            while i < chars.len() && chars[i] != quote {
                i += 1;
            }
            if i >= chars.len() {
                return Err(InspectError::AssertionSyntax {
                    expr: expr.to_string(),
                    reason: "unterminated string literal".to_string(),
                });
            }
            let s: String = chars[start..i].iter().collect();
            tokens.push(Token::Str(s));
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '.' && chars.get(i + 1).is_some_and(|n| n.is_ascii_digit()))
        {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_digit()
                    || chars[i] == '.'
                    || chars[i] == 'e'
                    || chars[i] == 'E'
                    || ((chars[i] == '+' || chars[i] == '-')
                        && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
            {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            let num: f64 = raw.parse().map_err(|_| InspectError::AssertionSyntax {
                expr: preview_expr(expr),
                reason: format!("invalid number '{raw}'"),
            })?;
            if !num.is_finite() {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(expr),
                    reason: format!("non-finite number '{raw}'"),
                });
            }
            tokens.push(Token::Number(num));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            match ident.as_str() {
                "true" => tokens.push(Token::Bool(true)),
                "false" => tokens.push(Token::Bool(false)),
                _ => tokens.push(Token::Ident(ident)),
            }
        } else {
            return Err(InspectError::AssertionSyntax {
                expr: expr.to_string(),
                reason: format!("unexpected character '{c}'"),
            });
        }
    }
    Ok(tokens)
}

/// Extracts unique metric identifier tokens referenced by an assertion expression
/// (ignoring string literals and builtin function calls like `abs(...)` so e.g.
/// `groups.foo.domain == "attrib.x"` or `abs(bounds.min.y)` never triggers false promotion).
pub(crate) fn referenced_metrics(expr: &str) -> Vec<String> {
    let Ok(tokens) = tokenize(expr) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if let Token::Ident(name) = tok
            && !matches!(tokens.get(idx + 1), Some(Token::LParen))
        {
            out.push(name.clone());
        }
    }
    out
}

fn resolve_metric(report: &GeoReport, path: &str, expr: &str) -> Result<Val, InspectError> {
    let axis_idx = |a: &str| -> Option<usize> {
        match a {
            "x" | "0" => Some(0),
            "y" | "1" => Some(1),
            "z" | "2" => Some(2),
            _ => None,
        }
    };

    match path {
        "point_count" | "counts.points" | "points" => Ok(Val::Num(report.counts.points as f64)),
        "vertex_count" | "counts.vertices" | "vertices" => {
            Ok(Val::Num(report.counts.vertices as f64))
        }
        "prim_count" | "primitive_count" | "counts.primitives" | "primitives" => {
            Ok(Val::Num(report.counts.primitives as f64))
        }
        "instance_count" | "counts.instances" | "instances" => {
            Ok(Val::Num(report.counts.instances as f64))
        }
        "prototype_count" | "counts.prototypes" | "prototypes" => {
            Ok(Val::Num(report.counts.prototypes as f64))
        }
        "marker_count" | "counts.markers" | "markers" => Ok(Val::Num(report.counts.markers as f64)),
        "has_nan" | "topology_health.has_nan" => Ok(Val::Bool(report.topology_health.has_nan)),
        "is_manifold" | "topology_health.is_manifold" => {
            Ok(Val::Bool(report.topology_health.is_manifold))
        }
        "is_watertight" | "topology_health.is_watertight" => {
            Ok(Val::Bool(report.topology_health.is_watertight))
        }
        "connected_components" | "topology_health.connected_components" => {
            Ok(Val::Num(report.topology_health.connected_components as f64))
        }
        "floating_components" | "topology_health.floating_components" => {
            if report.topology_health.assembly_checks_skipped {
                return Err(InspectError::AssertionSyntax {
                    expr: expr.to_string(),
                    reason: format!(
                        "floating_components cannot be verified because assembly checks were skipped (connected_components={} exceeds limit)",
                        report.topology_health.connected_components
                    ),
                });
            }
            Ok(Val::Num(report.topology_health.floating_components as f64))
        }
        "intersecting_pairs" | "topology_health.intersecting_pairs" => {
            if report.topology_health.assembly_checks_skipped {
                return Err(InspectError::AssertionSyntax {
                    expr: expr.to_string(),
                    reason: format!(
                        "intersecting_pairs cannot be verified because assembly checks were skipped (connected_components={} exceeds limit)",
                        report.topology_health.connected_components
                    ),
                });
            }
            Ok(Val::Num(report.topology_health.intersecting_pairs as f64))
        }
        "intersections_truncated" | "topology_health.intersections_truncated" => {
            Ok(Val::Bool(report.topology_health.intersections_truncated))
        }
        "waived_intersections_truncated" | "topology_health.waived_intersections_truncated" => Ok(
            Val::Bool(report.topology_health.waived_intersections_truncated),
        ),
        "assembly_checks_skipped" | "topology_health.assembly_checks_skipped" => {
            Ok(Val::Bool(report.topology_health.assembly_checks_skipped))
        }
        "waived_floating_components" | "topology_health.waived_floating_components" => Ok(
            Val::Num(report.topology_health.waived_floating_components as f64),
        ),
        "waived_intersecting_pairs" | "topology_health.waived_intersecting_pairs" => Ok(Val::Num(
            report.topology_health.waived_intersecting_pairs as f64,
        )),
        "degenerate_faces" | "topology_health.degenerate_faces" => {
            Ok(Val::Num(report.topology_health.degenerate_faces as f64))
        }
        "non_manifold_edges" | "topology_health.non_manifold_edges" => {
            Ok(Val::Num(report.topology_health.non_manifold_edges as f64))
        }
        "non_manifold_vertices" | "topology_health.non_manifold_vertices" => Ok(Val::Num(
            report.topology_health.non_manifold_vertices as f64,
        )),
        "boundary_edges" | "topology_health.boundary_edges" => {
            Ok(Val::Num(report.topology_health.boundary_edges as f64))
        }
        _ => {
            let parts: Vec<&str> = path.split('.').collect();
            if parts.len() == 3 && (parts[0] == "bbox" || parts[0] == "bounds") {
                let bounds = report
                    .bounds
                    .as_ref()
                    .ok_or_else(|| InspectError::UnknownMetric {
                        expr: expr.to_string(),
                        metric: format!("{path} (geometry has 0 points / empty bounds)"),
                    })?;
                let idx = axis_idx(parts[2]).ok_or_else(|| InspectError::UnknownMetric {
                    expr: expr.to_string(),
                    metric: path.to_string(),
                })?;
                let arr = match parts[1] {
                    "min" => bounds.min,
                    "max" => bounds.max,
                    "size" => bounds.size,
                    "centroid" | "center" => bounds.centroid,
                    _ => {
                        return Err(InspectError::UnknownMetric {
                            expr: expr.to_string(),
                            metric: path.to_string(),
                        });
                    }
                };
                return Ok(Val::Num(arr[idx] as f64));
            }

            if parts.len() == 2 && (parts[0] == "uv" || parts[0] == "uv_stats") {
                let uv = report.uv_stats.unwrap_or_default();
                return match parts[1] {
                    "has_uv" => Ok(Val::Bool(uv.has_uv)),
                    "has_uv2" => Ok(Val::Bool(uv.has_uv2)),
                    "island_count" => Ok(Val::Num(uv.island_count as f64)),
                    "coverage" => Ok(Val::Num(uv.coverage)),
                    "out_of_bounds_ratio" => Ok(Val::Num(uv.out_of_bounds_ratio)),
                    "flipped_faces" => Ok(Val::Num(uv.flipped_faces as f64)),
                    "texel_density_cv" => Ok(Val::Num(uv.texel_density_cv)),
                    _ => Err(InspectError::UnknownMetric {
                        expr: expr.to_string(),
                        metric: path.to_string(),
                    }),
                };
            }

            if parts.len() == 3 && parts[0] == "groups" {
                let grp =
                    report
                        .groups
                        .get(parts[1])
                        .ok_or_else(|| InspectError::UnknownMetric {
                            expr: expr.to_string(),
                            metric: format!("group '{}' not present in geometry", parts[1]),
                        })?;
                return match parts[2] {
                    "selected_count" | "count" => Ok(Val::Num(grp.selected_count as f64)),
                    "total_count" | "total" => Ok(Val::Num(grp.total_count as f64)),
                    "ratio" => Ok(Val::Num(grp.ratio)),
                    "domain" => Ok(Val::Str(grp.domain.as_str().to_string())),
                    _ => Err(InspectError::UnknownMetric {
                        expr: expr.to_string(),
                        metric: path.to_string(),
                    }),
                };
            }

            if parts.len() == 2 && parts[0] == "detail" {
                let full_key = format!("detail.{}", parts[1]);
                if let Some(st) = report.attribute_stats.get(&full_key) {
                    return Ok(Val::Num(st.min));
                }
                return Err(InspectError::UnknownMetric {
                    expr: expr.to_string(),
                    metric: format!("detail attribute '{}' not present in geometry", parts[1]),
                });
            }

            if (parts.len() == 3 || parts.len() == 4)
                && matches!(parts[0], "attrib" | "attribute" | "attribute_stats")
            {
                let (stat_opt, metric_key) = if parts.len() == 4 {
                    let full_key = format!("{}.{}", parts[1], parts[2]);
                    (report.attribute_stats.get(&full_key), parts[3])
                } else {
                    let name = parts[1];
                    let candidates: Vec<_> = ["point", "primitive", "vertex", "detail"]
                        .iter()
                        .filter_map(|dom| report.attribute_stats.get(&format!("{dom}.{name}")))
                        .collect();
                    // Prefer the first domain with non-zero signal so shorthand `attrib.moss_mask.mean`
                    // still resolves `primitive.moss_mask` when a stale all-zero `point.moss_mask` exists
                    // alongside it (explicit 4-part `attrib.<domain>.<name>.<stat>` always overrides).
                    let found = candidates
                        .iter()
                        .copied()
                        .find(|st| st.min.abs() > 1e-12 || st.max.abs() > 1e-12)
                        .or_else(|| candidates.first().copied());
                    (found, parts[2])
                };
                let st = stat_opt.ok_or_else(|| InspectError::UnknownMetric {
                    expr: expr.to_string(),
                    metric: format!("numeric attribute stats for '{path}' not present in geometry"),
                })?;
                return match metric_key {
                    "min" => Ok(Val::Num(st.min)),
                    "max" => Ok(Val::Num(st.max)),
                    "mean" => Ok(Val::Num(st.mean)),
                    "std_dev" | "stddev" => Ok(Val::Num(st.std_dev)),
                    "zero_ratio" => Ok(Val::Num(st.zero_ratio)),
                    "count" => Ok(Val::Num(st.count as f64)),
                    _ => Err(InspectError::UnknownMetric {
                        expr: expr.to_string(),
                        metric: path.to_string(),
                    }),
                };
            }

            Err(InspectError::UnknownMetric {
                expr: expr.to_string(),
                metric: path.to_string(),
            })
        }
    }
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
    report: &'a GeoReport,
    geo: Option<&'a polyinvoker_geo::Geometry>,
    raw_expr: &'a str,
    observations: Vec<String>,
}

impl<'a> Parser<'a> {
    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, InspectError>,
    ) -> Result<T, InspectError> {
        if self.depth >= MAX_ASSERTION_DEPTH {
            return Err(InspectError::AssertionSyntax {
                expr: preview_expr(self.raw_expr),
                reason: format!("assertion nesting exceeds maximum depth ({MAX_ASSERTION_DEPTH})"),
            });
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn expect_bool(&self, val: &Val, ctx: &str) -> Result<bool, InspectError> {
        match val {
            Val::Bool(b) => Ok(*b),
            other => Err(InspectError::AssertionSyntax {
                expr: preview_expr(self.raw_expr),
                reason: format!("{ctx} requires bool operand, got {}", other.describe()),
            }),
        }
    }

    fn expect_num(&self, val: &Val, ctx: &str) -> Result<f64, InspectError> {
        match val {
            Val::Num(n) => Ok(*n),
            other => Err(InspectError::AssertionSyntax {
                expr: preview_expr(self.raw_expr),
                reason: format!("{ctx} requires numeric operand, got {}", other.describe()),
            }),
        }
    }

    fn parse_or(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        let mut left = self.parse_and(eval_enabled)?;
        while matches!(self.peek(), Some(Token::Or)) {
            self.next();
            let lhs_bool = if eval_enabled && !matches!(left, Val::Skip) {
                self.expect_bool(&left, "'||'")?
            } else {
                false
            };
            let rhs_enabled = eval_enabled && !lhs_bool;
            let right = self.parse_and(rhs_enabled)?;
            if !eval_enabled || matches!(left, Val::Skip) {
                left = Val::Skip;
            } else if lhs_bool {
                left = Val::Bool(true);
            } else {
                left = Val::Bool(self.expect_bool(&right, "'||'")?);
            }
        }
        Ok(left)
    }

    fn parse_and(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        let mut left = self.parse_not(eval_enabled)?;
        while matches!(self.peek(), Some(Token::And)) {
            self.next();
            let lhs_bool = if eval_enabled && !matches!(left, Val::Skip) {
                self.expect_bool(&left, "'&&'")?
            } else {
                false
            };
            let rhs_enabled = eval_enabled && lhs_bool;
            let right = self.parse_not(rhs_enabled)?;
            if !eval_enabled || matches!(left, Val::Skip) {
                left = Val::Skip;
            } else if !lhs_bool {
                left = Val::Bool(false);
            } else {
                left = Val::Bool(self.expect_bool(&right, "'&&'")?);
            }
        }
        Ok(left)
    }

    fn parse_not(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        if matches!(self.peek(), Some(Token::Not)) {
            return self.with_depth(|p| {
                p.next();
                let inner = p.parse_not(eval_enabled)?;
                if !eval_enabled || matches!(inner, Val::Skip) {
                    return Ok(Val::Skip);
                }
                Ok(Val::Bool(!p.expect_bool(&inner, "'!'")?))
            });
        }
        self.parse_comparison(eval_enabled)
    }

    fn parse_comparison(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        let left = self.parse_add(eval_enabled)?;
        let op = match self.peek() {
            Some(tok @ (Token::Eq | Token::Ne | Token::Ge | Token::Le | Token::Gt | Token::Lt)) => {
                let cloned = tok.clone();
                self.next();
                Some(cloned)
            }
            _ => None,
        };

        let Some(op) = op else {
            return Ok(left);
        };

        let right = self.parse_add(eval_enabled)?;
        if !eval_enabled || matches!(left, Val::Skip) || matches!(right, Val::Skip) {
            return Ok(Val::Skip);
        }
        match (&left, &right) {
            (Val::Num(a), Val::Num(b)) => {
                let eq = (a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-7) || (a == b);
                Ok(Val::Bool(match op {
                    Token::Eq => eq,
                    Token::Ne => !eq,
                    Token::Ge => *a >= *b,
                    Token::Le => *a <= *b,
                    Token::Gt => *a > *b,
                    Token::Lt => *a < *b,
                    _ => unreachable!(),
                }))
            }
            (Val::Bool(a), Val::Bool(b)) => match op {
                Token::Eq => Ok(Val::Bool(a == b)),
                Token::Ne => Ok(Val::Bool(a != b)),
                _ => Err(InspectError::AssertionTypeMismatch {
                    expr: preview_expr(self.raw_expr),
                    left: left.describe(),
                    right: right.describe(),
                }),
            },
            (Val::Str(a), Val::Str(b)) => match op {
                Token::Eq => Ok(Val::Bool(a == b)),
                Token::Ne => Ok(Val::Bool(a != b)),
                _ => Err(InspectError::AssertionTypeMismatch {
                    expr: preview_expr(self.raw_expr),
                    left: left.describe(),
                    right: right.describe(),
                }),
            },
            _ => Err(InspectError::AssertionTypeMismatch {
                expr: preview_expr(self.raw_expr),
                left: left.describe(),
                right: right.describe(),
            }),
        }
    }

    fn parse_add(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        let mut left = self.parse_mul(eval_enabled)?;
        while matches!(self.peek(), Some(Token::Plus | Token::Minus)) {
            let is_add = matches!(self.next(), Some(Token::Plus));
            let right = self.parse_mul(eval_enabled)?;
            if !eval_enabled || matches!(left, Val::Skip) || matches!(right, Val::Skip) {
                left = Val::Skip;
                continue;
            }
            let a = self.expect_num(&left, if is_add { "'+'" } else { "'-'" })?;
            let b = self.expect_num(&right, if is_add { "'+'" } else { "'-'" })?;
            let res = if is_add { a + b } else { a - b };
            if !res.is_finite() {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(self.raw_expr),
                    reason: "arithmetic result is non-finite".to_string(),
                });
            }
            left = Val::Num(res);
        }
        Ok(left)
    }

    fn parse_mul(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        let mut left = self.parse_neg(eval_enabled)?;
        while matches!(self.peek(), Some(Token::Star | Token::Slash)) {
            let is_mul = matches!(self.next(), Some(Token::Star));
            let right = self.parse_neg(eval_enabled)?;
            if !eval_enabled || matches!(left, Val::Skip) || matches!(right, Val::Skip) {
                left = Val::Skip;
                continue;
            }
            let a = self.expect_num(&left, if is_mul { "'*'" } else { "'/'" })?;
            let b = self.expect_num(&right, if is_mul { "'*'" } else { "'/'" })?;
            let res = if is_mul {
                a * b
            } else {
                if b == 0.0 {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(self.raw_expr),
                        reason: "division by zero in assertion".to_string(),
                    });
                }
                a / b
            };
            if !res.is_finite() {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(self.raw_expr),
                    reason: "arithmetic result is non-finite".to_string(),
                });
            }
            left = Val::Num(res);
        }
        Ok(left)
    }

    fn parse_neg(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        if matches!(self.peek(), Some(Token::Minus | Token::Plus)) {
            return self.with_depth(|p| {
                let is_neg = matches!(p.next(), Some(Token::Minus));
                let inner = p.parse_neg(eval_enabled)?;
                if !eval_enabled || matches!(inner, Val::Skip) {
                    return Ok(Val::Skip);
                }
                let n = p.expect_num(&inner, if is_neg { "unary '-'" } else { "unary '+'" })?;
                Ok(Val::Num(if is_neg { -n } else { n }))
            });
        }
        self.parse_primary(eval_enabled)
    }

    fn parse_fn_call(&mut self, name: &str, eval_enabled: bool) -> Result<Val, InspectError> {
        self.with_depth(|p| {
            // Caller already verified next token is `LParen`.
            p.next();
            let mut args = Vec::new();
            if !matches!(p.peek(), Some(Token::RParen)) {
                loop {
                    args.push(p.parse_add(eval_enabled)?);
                    if matches!(p.peek(), Some(Token::Comma)) {
                        p.next();
                    } else {
                        break;
                    }
                }
            }
            if !matches!(p.next(), Some(Token::RParen)) {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(p.raw_expr),
                    reason: format!("missing closing ')' in call to '{name}()'"),
                });
            }

            let expected_arity = match name {
                "abs" | "floor" | "ceil" | "round" | "sqrt" | "group_count" => Some((1usize, 1usize)),
                "min" | "max" => Some((2usize, usize::MAX)),
                "group_distance" | "group_contacts" | "contacts" => Some((2usize, 2usize)),
                _ => None,
            };
            let Some((min_a, max_a)) = expected_arity else {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(p.raw_expr),
                    reason: format!("unknown assertion function '{name}()'"),
                });
            };
            if args.len() < min_a || args.len() > max_a {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(p.raw_expr),
                    reason: format!(
                        "function '{name}()' expects {} argument(s), got {}",
                        if min_a == max_a {
                            min_a.to_string()
                        } else {
                            format!("at least {min_a}")
                        },
                        args.len()
                    ),
                });
            }
            if !eval_enabled || args.iter().any(|v| matches!(v, Val::Skip)) {
                return Ok(Val::Skip);
            }
            if name == "group_count" {
                let Val::Str(gname) = &args[0] else {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(p.raw_expr),
                        reason: "'group_count()' expects a string group name".to_string(),
                    });
                };
                let cnt = p
                    .report
                    .groups
                    .get(gname)
                    .map_or(0usize, |g| g.selected_count);
                p.observations
                    .push(format!("group_count(\"{gname}\")={cnt}"));
                return Ok(Val::Num(cnt as f64));
            }
            if matches!(name, "group_distance" | "group_contacts" | "contacts") {
                let (Val::Str(ga), Val::Str(gb)) = (&args[0], &args[1]) else {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(p.raw_expr),
                        reason: format!("'{name}()' expects two string group names"),
                    });
                };
                let Some(geo) = p.geo else {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(p.raw_expr),
                        reason: format!(
                            "'{name}()' requires live geometry context (not standalone report-only evaluation)"
                        ),
                    });
                };
                let dist = match crate::compute_group_distance(geo, ga, gb) {
                    Ok(d) => d as f64,
                    Err(InspectError::UnknownMetric { metric, .. }) => {
                        if let Some(empty_node) = geo
                            .get_attrib(
                                polyinvoker_geo::AttributeDomain::Detail,
                                "for_each_empty_node",
                            )
                            .and_then(polyinvoker_geo::AttributeColumn::as_strings)
                            .and_then(|v| v.first())
                            .filter(|s| !s.trim().is_empty())
                        {
                            let empty_grp = geo
                                .get_attrib(
                                    polyinvoker_geo::AttributeDomain::Detail,
                                    "for_each_empty_group",
                                )
                                .and_then(polyinvoker_geo::AttributeColumn::as_strings)
                                .and_then(|v| v.first())
                                .filter(|s| !s.trim().is_empty())
                                .map(|g| format!(" (group '{g}' matched 0 elements)"))
                                .unwrap_or_default();
                            return Err(InspectError::AssertionSyntax {
                                expr: preview_expr(p.raw_expr),
                                reason: format!(
                                    "no_eligible_regions: {metric} was never produced because upstream for_each node '{empty_node}' matched 0 eligible pieces{empty_grp}; relax region filters or use a smaller kit"
                                ),
                            });
                        }
                        return Err(InspectError::UnknownMetric {
                            metric,
                            expr: preview_expr(p.raw_expr),
                        });
                    }
                    Err(e) => return Err(e),
                };
                if dist.is_nan() {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(p.raw_expr),
                        reason: format!(
                            "'{name}(\"{ga}\", \"{gb}\")' encountered non-finite (NaN/Inf) vertex coordinates"
                        ),
                    });
                }
                if !dist.is_finite() {
                    p.observations
                        .push(format!("group_distance(\"{ga}\",\"{gb}\")=inf (empty group)"));
                    if name == "group_distance" {
                        return Err(InspectError::AssertionSyntax {
                            expr: preview_expr(p.raw_expr),
                            reason: format!(
                                "'{name}(\"{ga}\", \"{gb}\")': one or both groups have no selected geometry"
                            ),
                        });
                    }
                    return Ok(Val::Bool(false));
                }
                let rounded = (dist * 1_000_000.0).round() / 1_000_000.0;
                p.observations
                    .push(format!("group_distance(\"{ga}\",\"{gb}\")={rounded}"));
                if name == "group_distance" {
                    return Ok(Val::Num(dist));
                }
                let tol = p
                    .report
                    .inspection
                    .map_or(0.01f64, |o| o.contact_tolerance as f64);
                return Ok(Val::Bool(dist <= tol));
            }
            let nums: Vec<f64> = args
                .iter()
                .map(|v| p.expect_num(v, &format!("'{name}()'")))
                .collect::<Result<_, _>>()?;
            let res = match name {
                "abs" => nums[0].abs(),
                "floor" => nums[0].floor(),
                "ceil" => nums[0].ceil(),
                "round" => nums[0].round(),
                "sqrt" => {
                    if nums[0] < 0.0 {
                        return Err(InspectError::AssertionSyntax {
                            expr: preview_expr(p.raw_expr),
                            reason: format!(
                                "'sqrt()' requires non-negative argument, got {}",
                                nums[0]
                            ),
                        });
                    }
                    nums[0].sqrt()
                }
                "min" => nums.into_iter().fold(f64::INFINITY, f64::min),
                "max" => nums.into_iter().fold(f64::NEG_INFINITY, f64::max),
                _ => unreachable!(),
            };
            if !res.is_finite() {
                return Err(InspectError::AssertionSyntax {
                    expr: preview_expr(p.raw_expr),
                    reason: format!("'{name}()' produced non-finite value"),
                });
            }
            Ok(Val::Num(res))
        })
    }

    fn parse_primary(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        if matches!(self.peek(), Some(Token::LParen)) {
            return self.with_depth(|p| {
                p.next();
                let inner = p.parse_or(eval_enabled)?;
                if !matches!(p.next(), Some(Token::RParen)) {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(p.raw_expr),
                        reason: "missing closing ')'".to_string(),
                    });
                }
                Ok(inner)
            });
        }
        match self.next() {
            Some(Token::Number(n)) => Ok(Val::Num(*n)),
            Some(Token::Bool(b)) => Ok(Val::Bool(*b)),
            Some(Token::Str(s)) => Ok(Val::Str(s.clone())),
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    return self.parse_fn_call(name, eval_enabled);
                }
                if !eval_enabled {
                    return Ok(Val::Skip);
                }
                let val = resolve_metric(self.report, name, self.raw_expr)?;
                self.observations.push(format!("{name}={}", val.describe()));
                Ok(val)
            }
            other => Err(InspectError::AssertionSyntax {
                expr: preview_expr(self.raw_expr),
                reason: format!("expected value or metric name, found {other:?}"),
            }),
        }
    }
}

/// Evaluates a single assertion expression against a [`GeoReport`].
pub fn eval_single_assertion(
    report: &GeoReport,
    expr: &str,
) -> Result<(bool, String), InspectError> {
    eval_single_assertion_with_geo(report, None, expr)
}

/// Evaluates a single assertion expression against a [`GeoReport`] with optional live [`polyinvoker_geo::Geometry`].
pub fn eval_single_assertion_with_geo(
    report: &GeoReport,
    geo: Option<&polyinvoker_geo::Geometry>,
    expr: &str,
) -> Result<(bool, String), InspectError> {
    let tokens = tokenize(expr)?;
    if tokens.is_empty() {
        return Err(InspectError::AssertionSyntax {
            expr: preview_expr(expr),
            reason: "assertion expression is empty".to_string(),
        });
    }
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        depth: 0,
        report,
        geo,
        raw_expr: expr,
        observations: Vec::new(),
    };
    let val = parser.parse_or(true)?;
    if parser.pos != tokens.len() {
        return Err(InspectError::AssertionSyntax {
            expr: preview_expr(expr),
            reason: format!("unexpected trailing token {:?}", tokens[parser.pos]),
        });
    }
    let passed = match val {
        Val::Bool(b) => b,
        other => {
            return Err(InspectError::AssertionSyntax {
                expr: preview_expr(expr),
                reason: format!(
                    "standalone expression must evaluate to bool, got {}",
                    other.describe()
                ),
            });
        }
    };
    let detail = if parser.observations.is_empty() {
        format!("evaluated to {passed}")
    } else {
        parser.observations.join(", ")
    };
    Ok((passed, detail))
}
