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
            || ((c == '-' || c == '+')
                && chars
                    .get(i + 1)
                    .is_some_and(|n| n.is_ascii_digit() || *n == '.'))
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
/// (ignoring string literals so e.g. `groups.foo.domain == "attrib.x"` never triggers promotion).
pub(crate) fn referenced_metrics(expr: &str) -> Vec<String> {
    let Ok(tokens) = tokenize(expr) else {
        return Vec::new();
    };
    tokens
        .into_iter()
        .filter_map(|t| match t {
            Token::Ident(name) => Some(name),
            _ => None,
        })
        .collect()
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
            Ok(Val::Num(report.topology_health.floating_components as f64))
        }
        "intersecting_pairs" | "topology_health.intersecting_pairs" => {
            Ok(Val::Num(report.topology_health.intersecting_pairs as f64))
        }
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

    fn parse_or(&mut self, eval_enabled: bool) -> Result<bool, InspectError> {
        let mut left = self.parse_and(eval_enabled)?;
        while matches!(self.peek(), Some(Token::Or)) {
            self.next();
            let rhs_enabled = eval_enabled && !left;
            let right = self.parse_and(rhs_enabled)?;
            if rhs_enabled {
                left = left || right;
            }
        }
        Ok(left)
    }

    fn parse_and(&mut self, eval_enabled: bool) -> Result<bool, InspectError> {
        let mut left = self.parse_unary(eval_enabled)?;
        while matches!(self.peek(), Some(Token::And)) {
            self.next();
            let rhs_enabled = eval_enabled && left;
            let right = self.parse_unary(rhs_enabled)?;
            if rhs_enabled {
                left = left && right;
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self, eval_enabled: bool) -> Result<bool, InspectError> {
        self.with_depth(|p| {
            if matches!(p.peek(), Some(Token::Not)) {
                p.next();
                return Ok(!p.parse_unary(eval_enabled)?);
            }
            if matches!(p.peek(), Some(Token::LParen)) {
                p.next();
                let inner = p.parse_or(eval_enabled)?;
                if !matches!(p.next(), Some(Token::RParen)) {
                    return Err(InspectError::AssertionSyntax {
                        expr: preview_expr(p.raw_expr),
                        reason: "missing closing ')'".to_string(),
                    });
                }
                return Ok(inner);
            }
            p.parse_comparison(eval_enabled)
        })
    }

    fn parse_atom(&mut self, eval_enabled: bool) -> Result<Val, InspectError> {
        match self.next() {
            Some(Token::Number(n)) => Ok(Val::Num(*n)),
            Some(Token::Bool(b)) => Ok(Val::Bool(*b)),
            Some(Token::Str(s)) => Ok(Val::Str(s.clone())),
            Some(Token::Ident(name)) => {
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

    fn parse_comparison(&mut self, eval_enabled: bool) -> Result<bool, InspectError> {
        let left = self.parse_atom(eval_enabled)?;
        let op = match self.peek() {
            Some(tok @ (Token::Eq | Token::Ne | Token::Ge | Token::Le | Token::Gt | Token::Lt)) => {
                let cloned = tok.clone();
                self.next();
                Some(cloned)
            }
            _ => None,
        };

        let Some(op) = op else {
            return match left {
                Val::Bool(b) => Ok(b),
                Val::Skip => Ok(false),
                other => Err(InspectError::AssertionSyntax {
                    expr: preview_expr(self.raw_expr),
                    reason: format!(
                        "standalone expression must evaluate to bool, got {}",
                        other.describe()
                    ),
                }),
            };
        };

        let right = self.parse_atom(eval_enabled)?;
        if matches!(left, Val::Skip) || matches!(right, Val::Skip) {
            return Ok(false);
        }
        match (&left, &right) {
            (Val::Num(a), Val::Num(b)) => {
                let eq = (a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-7) || (a == b);
                Ok(match op {
                    Token::Eq => eq,
                    Token::Ne => !eq,
                    Token::Ge => *a >= *b,
                    Token::Le => *a <= *b,
                    Token::Gt => *a > *b,
                    Token::Lt => *a < *b,
                    _ => unreachable!(),
                })
            }
            (Val::Bool(a), Val::Bool(b)) => match op {
                Token::Eq => Ok(a == b),
                Token::Ne => Ok(a != b),
                _ => Err(InspectError::AssertionTypeMismatch {
                    expr: preview_expr(self.raw_expr),
                    left: left.describe(),
                    right: right.describe(),
                }),
            },
            (Val::Str(a), Val::Str(b)) => match op {
                Token::Eq => Ok(a == b),
                Token::Ne => Ok(a != b),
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
}

/// Evaluates a single assertion expression against a [`GeoReport`].
pub fn eval_single_assertion(
    report: &GeoReport,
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
        raw_expr: expr,
        observations: Vec::new(),
    };
    let passed = parser.parse_or(true)?;
    if parser.pos != tokens.len() {
        return Err(InspectError::AssertionSyntax {
            expr: preview_expr(expr),
            reason: format!("unexpected trailing token {:?}", tokens[parser.pos]),
        });
    }
    let detail = if parser.observations.is_empty() {
        format!("evaluated to {passed}")
    } else {
        parser.observations.join(", ")
    };
    Ok((passed, detail))
}
