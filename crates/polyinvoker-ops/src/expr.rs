use std::collections::HashMap;

use glam::{Vec2, Vec3, Vec4};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, AttributeType, Geometry};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;
use crate::noise_measure::{sample_curl_3d, sample_fbm_3d, sample_simplex_3d, sample_worley_3d};

fn default_point_domain() -> AttributeDomain {
    AttributeDomain::Point
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribExprParams {
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    /// Optional target attribute name when `expr` is a single value expression (e.g. `name = "mask"`, `expr = "@P.y > 0.5 ? 1.0 : 0.0"`).
    /// When omitted, `expr` must contain one or more `@attr = ...` assignment statements.
    #[serde(default)]
    pub name: Option<String>,
    pub expr: String,
    #[serde(default)]
    pub group: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupByExprParams {
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    pub group_name: String,
    pub expr: String,
}

#[derive(Debug, Clone, PartialEq)]
enum Val {
    F1(f32),
    F2(Vec2),
    F3(Vec3),
    F4(Vec4),
    Str(String),
}

impl Val {
    fn as_bool(&self) -> bool {
        match self {
            Self::F1(v) => *v != 0.0 && !v.is_nan(),
            Self::F2(v) => v.length_squared() > 0.0,
            Self::F3(v) => v.length_squared() > 0.0,
            Self::F4(v) => v.length_squared() > 0.0,
            Self::Str(s) => !s.is_empty(),
        }
    }

    fn to_f32(&self) -> Result<f32, OpError> {
        match self {
            Self::F1(v) => Ok(*v),
            other => Err(OpError::Expr(format!(
                "expected scalar float, got {other:?}"
            ))),
        }
    }

    fn component(&self, idx: usize) -> Result<f32, OpError> {
        match (self, idx) {
            (Self::F1(v), 0) => Ok(*v),
            (Self::F2(v), 0) => Ok(v.x),
            (Self::F2(v), 1) => Ok(v.y),
            (Self::F3(v), 0) => Ok(v.x),
            (Self::F3(v), 1) => Ok(v.y),
            (Self::F3(v), 2) => Ok(v.z),
            (Self::F4(v), 0) => Ok(v.x),
            (Self::F4(v), 1) => Ok(v.y),
            (Self::F4(v), 2) => Ok(v.z),
            (Self::F4(v), 3) => Ok(v.w),
            _ => Err(OpError::Expr(format!(
                "invalid component index {idx} on value {self:?}"
            ))),
        }
    }

    fn set_component(&mut self, idx: usize, val: f32) -> Result<(), OpError> {
        match (self, idx) {
            (Self::F1(v), 0) => *v = val,
            (Self::F2(v), 0) => v.x = val,
            (Self::F2(v), 1) => v.y = val,
            (Self::F3(v), 0) => v.x = val,
            (Self::F3(v), 1) => v.y = val,
            (Self::F3(v), 2) => v.z = val,
            (Self::F4(v), 0) => v.x = val,
            (Self::F4(v), 1) => v.y = val,
            (Self::F4(v), 2) => v.z = val,
            (Self::F4(v), 3) => v.w = val,
            (cur, i) => {
                return Err(OpError::Expr(format!(
                    "cannot write component {i} on {cur:?}"
                )));
            }
        }
        Ok(())
    }
}

fn comp_name_to_idx(c: &str) -> Option<usize> {
    match c {
        "x" | "r" | "u" => Some(0),
        "y" | "g" | "v" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    AtIdent(String),
    Ident(String),
    Num(f32),
    Str(String),
    Dot,
    Comma,
    Semi,
    Question,
    Colon,
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    Eq,
    Ne,
    Ge,
    Le,
    Gt,
    Lt,
    And,
    Or,
    Not,
}

fn lex(src: &str) -> Result<Vec<Tok>, OpError> {
    if src.len() > crate::limits::EvalLimits::MAX_EXPR_BYTES {
        return Err(OpError::Expr(format!(
            "expression exceeds maximum length ({} bytes)",
            crate::limits::EvalLimits::MAX_EXPR_BYTES
        )));
    }
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        // Line comments // or #
        if (c == '/' && chars.get(i + 1) == Some(&'/')) || c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        match c {
            '@' => {
                i += 1;
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                if i == start {
                    return Err(OpError::Expr(
                        "expected attribute name after '@'".to_string(),
                    ));
                }
                let name: String = chars[start..i].iter().collect();
                out.push(Tok::AtIdent(name));
            }
            '.' if !chars.get(i + 1).is_some_and(char::is_ascii_digit) => {
                out.push(Tok::Dot);
                i += 1;
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            ';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            '?' => {
                out.push(Tok::Question);
                i += 1;
            }
            ':' => {
                out.push(Tok::Colon);
                i += 1;
            }
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            '+' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::PlusAssign);
                i += 2;
            }
            '+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            '-' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::MinusAssign);
                i += 2;
            }
            '-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            '*' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::StarAssign);
                i += 2;
            }
            '*' => {
                out.push(Tok::Star);
                i += 1;
            }
            '/' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::SlashAssign);
                i += 2;
            }
            '/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            '%' => {
                out.push(Tok::Percent);
                i += 1;
            }
            '=' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::Eq);
                i += 2;
            }
            '=' => {
                out.push(Tok::Assign);
                i += 1;
            }
            '!' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::Ne);
                i += 2;
            }
            '!' => {
                out.push(Tok::Not);
                i += 1;
            }
            '>' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::Ge);
                i += 2;
            }
            '>' => {
                out.push(Tok::Gt);
                i += 1;
            }
            '<' if chars.get(i + 1) == Some(&'=') => {
                out.push(Tok::Le);
                i += 2;
            }
            '<' => {
                out.push(Tok::Lt);
                i += 1;
            }
            '&' if chars.get(i + 1) == Some(&'&') => {
                out.push(Tok::And);
                i += 2;
            }
            '|' if chars.get(i + 1) == Some(&'|') => {
                out.push(Tok::Or);
                i += 2;
            }
            '"' | '\'' => {
                let q = c;
                i += 1;
                let start = i;
                while i < chars.len() && chars[i] != q {
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(OpError::Expr("unterminated string literal".to_string()));
                }
                let s: String = chars[start..i].iter().collect();
                out.push(Tok::Str(s));
                i += 1;
            }
            _ if c.is_ascii_digit() || c == '.' => {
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
                let v: f32 = raw
                    .parse()
                    .map_err(|_| OpError::Expr(format!("invalid float literal '{raw}'")))?;
                out.push(Tok::Num(v));
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                match s.as_str() {
                    "true" => out.push(Tok::Num(1.0)),
                    "false" => out.push(Tok::Num(0.0)),
                    "PI" => out.push(Tok::Num(std::f32::consts::PI)),
                    "TAU" => out.push(Tok::Num(std::f32::consts::TAU)),
                    _ => out.push(Tok::Ident(s)),
                }
            }
            _ => {
                return Err(OpError::Expr(format!(
                    "unexpected character '{c}' in expression"
                )));
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Ge,
    Le,
    Gt,
    Lt,
    And,
    Or,
}

#[derive(Debug, Clone)]
enum Expr {
    Num(f32),
    Str(String),
    Attr(String),
    Local(String),
    Component(Box<Expr>, usize),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone)]
enum Stmt {
    Let {
        var: String,
        expr: Expr,
    },
    AssignAttr {
        attr: String,
        comp: Option<usize>,
        op: AssignOp,
        expr: Expr,
    },
    AssignLocal {
        var: String,
        comp: Option<usize>,
        op: AssignOp,
        expr: Expr,
    },
    Value(Expr),
}

struct DepthExpr {
    expr: Expr,
    depth: usize,
}

fn expr_depth_error() -> OpError {
    OpError::Expr(format!(
        "expression nesting exceeds maximum depth ({})",
        crate::limits::EvalLimits::MAX_EXPR_DEPTH
    ))
}

fn check_ast_depth(depth: usize) -> Result<usize, OpError> {
    if depth > crate::limits::EvalLimits::MAX_EXPR_DEPTH {
        return Err(expr_depth_error());
    }
    Ok(depth)
}

impl DepthExpr {
    fn leaf(expr: Expr) -> Self {
        Self { expr, depth: 1 }
    }

    fn unary(wrap: impl FnOnce(Box<Expr>) -> Expr, inner: Self) -> Result<Self, OpError> {
        let depth = check_ast_depth(inner.depth.saturating_add(1))?;
        Ok(Self {
            expr: wrap(Box::new(inner.expr)),
            depth,
        })
    }

    fn component(inner: Self, idx: usize) -> Result<Self, OpError> {
        Self::unary(|e| Expr::Component(e, idx), inner)
    }

    fn bin(op: BinOp, left: Self, right: Self) -> Result<Self, OpError> {
        let depth = check_ast_depth(left.depth.max(right.depth).saturating_add(1))?;
        Ok(Self {
            expr: Expr::Bin(op, Box::new(left.expr), Box::new(right.expr)),
            depth,
        })
    }

    fn ternary(cond: Self, t_branch: Self, f_branch: Self) -> Result<Self, OpError> {
        let depth = check_ast_depth(
            cond.depth
                .max(t_branch.depth)
                .max(f_branch.depth)
                .saturating_add(1),
        )?;
        Ok(Self {
            expr: Expr::Ternary(
                Box::new(cond.expr),
                Box::new(t_branch.expr),
                Box::new(f_branch.expr),
            ),
            depth,
        })
    }

    fn call(name: String, args: Vec<Self>) -> Result<Self, OpError> {
        let max_arg = args.iter().map(|a| a.depth).max().unwrap_or(0);
        let depth = check_ast_depth(max_arg.saturating_add(1))?;
        let arg_exprs = args.into_iter().map(|a| a.expr).collect();
        Ok(Self {
            expr: Expr::Call(name, arg_exprs),
            depth,
        })
    }
}

struct AstParser<'a> {
    toks: &'a [Tok],
    pos: usize,
    depth: usize,
}

impl<'a> AstParser<'a> {
    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        if self.depth >= crate::limits::EvalLimits::MAX_EXPR_DEPTH {
            return Err(expr_depth_error());
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&'a Tok> {
        self.toks.get(self.pos + n)
    }

    fn next(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, OpError> {
        let mut stmts = Vec::new();
        while self.pos < self.toks.len() {
            if matches!(self.peek(), Some(Tok::Semi)) {
                self.next();
                continue;
            }
            stmts.push(self.parse_stmt()?);
            if matches!(self.peek(), Some(Tok::Semi)) {
                self.next();
            } else if let Some(unexpected) = self.peek() {
                return Err(OpError::Expr(format!(
                    "expected ';' between statements, found {unexpected:?}"
                )));
            }
        }
        if stmts.is_empty() {
            return Err(OpError::Expr("expression is empty".to_string()));
        }
        Ok(stmts)
    }

    fn parse_assign_op(&mut self) -> Option<AssignOp> {
        let op = match self.peek()? {
            Tok::Assign => AssignOp::Set,
            Tok::PlusAssign => AssignOp::Add,
            Tok::MinusAssign => AssignOp::Sub,
            Tok::StarAssign => AssignOp::Mul,
            Tok::SlashAssign => AssignOp::Div,
            _ => return None,
        };
        self.next();
        Some(op)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, OpError> {
        // `let x = expr`
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "let" || s == "float" || s == "vec3" || s == "vec4")
            && matches!(self.peek_n(1), Some(Tok::Ident(_)))
            && matches!(self.peek_n(2), Some(Tok::Assign))
        {
            self.next(); // let / type keyword
            let Some(Tok::Ident(var)) = self.next() else {
                unreachable!()
            };
            self.next(); // =
            let expr = self.parse_ternary()?;
            return Ok(Stmt::Let {
                var: var.clone(),
                expr,
            });
        }

        // `@attr = expr` or `@attr.x += expr`
        if let Some(Tok::AtIdent(attr_name)) = self.peek() {
            let save = self.pos;
            let attr = attr_name.clone();
            self.next();
            let comp = if matches!(self.peek(), Some(Tok::Dot)) {
                self.next();
                let Some(Tok::Ident(c)) = self.next() else {
                    return Err(OpError::Expr(
                        "expected component (x/y/z/w or r/g/b/a) after '.'".to_string(),
                    ));
                };
                Some(
                    comp_name_to_idx(c)
                        .ok_or_else(|| OpError::Expr(format!("unknown vector component '.{c}'")))?,
                )
            } else {
                None
            };
            if let Some(op) = self.parse_assign_op() {
                let expr = self.parse_ternary()?;
                return Ok(Stmt::AssignAttr {
                    attr,
                    comp,
                    op,
                    expr,
                });
            }
            self.pos = save;
        }

        // `local = expr` or `local.x += expr`
        if let Some(Tok::Ident(var_name)) = self.peek() {
            let save = self.pos;
            let var = var_name.clone();
            self.next();
            let mut bad_comp: Option<String> = None;
            let mut missing_comp = false;
            let comp = if matches!(self.peek(), Some(Tok::Dot)) {
                self.next();
                if let Some(Tok::Ident(c)) = self.next() {
                    if let Some(idx) = comp_name_to_idx(c) {
                        Some(idx)
                    } else {
                        bad_comp = Some(c.clone());
                        None
                    }
                } else {
                    missing_comp = true;
                    None
                }
            } else {
                None
            };
            if let Some(op) = self.parse_assign_op() {
                if missing_comp {
                    return Err(OpError::Expr(
                        "expected component (x/y/z/w or r/g/b/a) after '.'".to_string(),
                    ));
                }
                if let Some(bad) = bad_comp {
                    return Err(OpError::Expr(format!("unknown vector component '.{bad}'")));
                }
                let expr = self.parse_ternary()?;
                return Ok(Stmt::AssignLocal {
                    var,
                    comp,
                    op,
                    expr,
                });
            }
            self.pos = save;
        }

        Ok(Stmt::Value(self.parse_ternary()?))
    }

    fn parse_ternary(&mut self) -> Result<Expr, OpError> {
        self.parse_ternary_node().map(|n| n.expr)
    }

    fn parse_ternary_node(&mut self) -> Result<DepthExpr, OpError> {
        self.with_depth(|p| {
            let cond = p.parse_or()?;
            if matches!(p.peek(), Some(Tok::Question)) {
                p.next();
                let t_branch = p.parse_ternary_node()?;
                if !matches!(p.next(), Some(Tok::Colon)) {
                    return Err(OpError::Expr(
                        "expected ':' in ternary '? :' expression".to_string(),
                    ));
                }
                let f_branch = p.parse_ternary_node()?;
                DepthExpr::ternary(cond, t_branch, f_branch)
            } else {
                Ok(cond)
            }
        })
    }

    fn fold_bin(
        &mut self,
        mut parse_operand: impl FnMut(&mut Self) -> Result<DepthExpr, OpError>,
        mut match_op: impl FnMut(&Tok) -> Option<BinOp>,
    ) -> Result<DepthExpr, OpError> {
        let mut left = parse_operand(self)?;
        while let Some(op) = self.peek().and_then(&mut match_op) {
            self.next();
            let right = parse_operand(self)?;
            left = DepthExpr::bin(op, left, right)?;
        }
        Ok(left)
    }

    fn parse_or(&mut self) -> Result<DepthExpr, OpError> {
        self.fold_bin(Self::parse_and, |t| {
            matches!(t, Tok::Or).then_some(BinOp::Or)
        })
    }

    fn parse_and(&mut self) -> Result<DepthExpr, OpError> {
        self.fold_bin(Self::parse_cmp, |t| {
            matches!(t, Tok::And).then_some(BinOp::And)
        })
    }

    fn parse_cmp(&mut self) -> Result<DepthExpr, OpError> {
        self.fold_bin(Self::parse_add, |t| match t {
            Tok::Eq => Some(BinOp::Eq),
            Tok::Ne => Some(BinOp::Ne),
            Tok::Ge => Some(BinOp::Ge),
            Tok::Le => Some(BinOp::Le),
            Tok::Gt => Some(BinOp::Gt),
            Tok::Lt => Some(BinOp::Lt),
            _ => None,
        })
    }

    fn parse_add(&mut self) -> Result<DepthExpr, OpError> {
        self.fold_bin(Self::parse_mul, |t| match t {
            Tok::Plus => Some(BinOp::Add),
            Tok::Minus => Some(BinOp::Sub),
            _ => None,
        })
    }

    fn parse_mul(&mut self) -> Result<DepthExpr, OpError> {
        self.fold_bin(Self::parse_unary, |t| match t {
            Tok::Star => Some(BinOp::Mul),
            Tok::Slash => Some(BinOp::Div),
            Tok::Percent => Some(BinOp::Rem),
            _ => None,
        })
    }

    fn parse_unary(&mut self) -> Result<DepthExpr, OpError> {
        self.with_depth(|p| match p.peek() {
            Some(Tok::Minus) => {
                p.next();
                DepthExpr::unary(Expr::Neg, p.parse_unary()?)
            }
            Some(Tok::Plus) => {
                p.next();
                p.parse_unary()
            }
            Some(Tok::Not) => {
                p.next();
                DepthExpr::unary(Expr::Not, p.parse_unary()?)
            }
            _ => p.parse_postfix(),
        })
    }

    fn parse_postfix(&mut self) -> Result<DepthExpr, OpError> {
        let mut expr = self.parse_primary()?;
        while matches!(self.peek(), Some(Tok::Dot)) {
            self.next();
            let Some(Tok::Ident(c)) = self.next() else {
                return Err(OpError::Expr("expected component after '.'".to_string()));
            };
            let idx = comp_name_to_idx(c)
                .ok_or_else(|| OpError::Expr(format!("unknown component '.{c}'")))?;
            expr = DepthExpr::component(expr, idx)?;
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<DepthExpr, OpError> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(DepthExpr::leaf(Expr::Num(*n))),
            Some(Tok::Str(s)) => Ok(DepthExpr::leaf(Expr::Str(s.clone()))),
            Some(Tok::AtIdent(name)) => Ok(DepthExpr::leaf(Expr::Attr(name.clone()))),
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_ternary_node()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err(OpError::Expr(format!(
                            "missing ')' in call to '{name}(...)'"
                        )));
                    }
                    DepthExpr::call(name.clone(), args)
                } else {
                    Ok(DepthExpr::leaf(Expr::Local(name.clone())))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.parse_ternary_node()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err(OpError::Expr("missing closing ')'".to_string()));
                }
                Ok(inner)
            }
            other => Err(OpError::Expr(format!(
                "unexpected token {other:?} in expression"
            ))),
        }
    }
}

/// Precomputed domain view so `@P` and `@N` work seamlessly across `Point`, `Vertex`, and `Primitive` domains.
struct EvalContext<'a> {
    geo: &'a Geometry,
    domain: AttributeDomain,
    fallback_normals: Vec<Vec3>,
    prim_centroids: Option<Vec<Vec3>>,
}

impl<'a> EvalContext<'a> {
    fn new(geo: &'a Geometry, domain: AttributeDomain) -> Self {
        let fallback_normals = match domain {
            AttributeDomain::Point => {
                if geo.get_attrib(AttributeDomain::Point, "N").is_some() {
                    Vec::new()
                } else if let Some(vn) = geo
                    .get_attrib(AttributeDomain::Vertex, "N")
                    .and_then(AttributeColumn::as_vec3)
                {
                    let mut acc = vec![Vec3::ZERO; geo.point_count()];
                    for (v_idx, &pt) in geo.topology.vertex_to_point.iter().enumerate() {
                        acc[pt as usize] += vn[v_idx];
                    }
                    for n in &mut acc {
                        *n = n.normalize_or_zero();
                    }
                    acc
                } else {
                    geo.compute_point_normals()
                }
            }
            AttributeDomain::Vertex => {
                if geo.get_attrib(AttributeDomain::Vertex, "N").is_some() {
                    Vec::new()
                } else if let Some(pn) = geo
                    .get_attrib(AttributeDomain::Point, "N")
                    .and_then(AttributeColumn::as_vec3)
                {
                    geo.topology
                        .vertex_to_point
                        .iter()
                        .map(|&pt| pn[pt as usize])
                        .collect()
                } else {
                    let pn = geo.compute_point_normals();
                    geo.topology
                        .vertex_to_point
                        .iter()
                        .map(|&pt| pn[pt as usize])
                        .collect()
                }
            }
            AttributeDomain::Primitive => {
                if geo.get_attrib(AttributeDomain::Primitive, "N").is_some() {
                    Vec::new()
                } else {
                    geo.compute_prim_normals()
                }
            }
            AttributeDomain::Detail => vec![Vec3::Y],
        };

        let prim_centroids = if domain == AttributeDomain::Primitive {
            let pos = geo.positions();
            Some(
                (0..geo.prim_count())
                    .map(|p| {
                        let pts = geo.topology.prim_points(p);
                        if pts.is_empty() {
                            Vec3::ZERO
                        } else {
                            pts.iter().map(|&i| pos[i as usize]).sum::<Vec3>() / pts.len() as f32
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };

        Self {
            geo,
            domain,
            fallback_normals,
            prim_centroids,
        }
    }

    fn read_column_elem(col: &AttributeColumn, idx: usize) -> Val {
        match col {
            AttributeColumn::F32(v) => Val::F1(v[idx]),
            AttributeColumn::I32(v) => Val::F1(v[idx] as f32),
            AttributeColumn::Bool(v) => Val::F1(if v[idx] { 1.0 } else { 0.0 }),
            AttributeColumn::Vec2(v) => Val::F2(v[idx]),
            AttributeColumn::Vec3(v) => Val::F3(v[idx]),
            AttributeColumn::Vec4(v) => Val::F4(v[idx]),
            AttributeColumn::Quat(v) => Val::F4(Vec4::from_array(v[idx].to_array())),
            AttributeColumn::String(v) => Val::Str(v[idx].clone()),
        }
    }

    fn get_attr(&self, name: &str, elem_idx: usize, staged: &HashMap<String, Val>) -> Val {
        if let Some(v) = staged.get(name) {
            return v.clone();
        }
        match name {
            "ptnum" => {
                let pt = match self.domain {
                    AttributeDomain::Point => elem_idx,
                    AttributeDomain::Vertex => self.geo.topology.vertex_to_point[elem_idx] as usize,
                    AttributeDomain::Primitive => self
                        .geo
                        .topology
                        .prim_points(elem_idx)
                        .first()
                        .copied()
                        .unwrap_or(0) as usize,
                    AttributeDomain::Detail => 0,
                };
                return Val::F1(pt as f32);
            }
            "vtxnum" => return Val::F1(elem_idx as f32),
            "primnum" => return Val::F1(elem_idx as f32),
            "numpt" => return Val::F1(self.geo.point_count() as f32),
            "numvtx" => return Val::F1(self.geo.vertex_count() as f32),
            "numprim" => return Val::F1(self.geo.prim_count() as f32),
            _ => {}
        }

        // 1. Direct lookup on current domain
        if let Some(col) = self.geo.get_attrib(self.domain, name) {
            return Self::read_column_elem(col, elem_idx);
        }

        // 2. Built-in cross-domain fallbacks for @P, @N, @Cd, @uv, and Point attributes on Vertex
        if name == "P" {
            return match self.domain {
                AttributeDomain::Point => Val::F3(self.geo.positions()[elem_idx]),
                AttributeDomain::Vertex => {
                    let pt = self.geo.topology.vertex_to_point[elem_idx] as usize;
                    Val::F3(self.geo.positions()[pt])
                }
                AttributeDomain::Primitive => {
                    Val::F3(self.prim_centroids.as_ref().unwrap()[elem_idx])
                }
                AttributeDomain::Detail => Val::F3(
                    self.geo
                        .compute_bounds()
                        .map_or(Vec3::ZERO, |b| b.centroid_vec()),
                ),
            };
        }

        if name == "N" {
            return Val::F3(
                self.fallback_normals
                    .get(elem_idx)
                    .copied()
                    .unwrap_or(Vec3::Y),
            );
        }

        // Vertex domain transparently sees Point attributes (e.g. @ao, @curvature on Point)
        if self.domain == AttributeDomain::Vertex {
            let pt = self.geo.topology.vertex_to_point[elem_idx] as usize;
            if let Some(col) = self.geo.get_attrib(AttributeDomain::Point, name) {
                return Self::read_column_elem(col, pt);
            }
        }

        // Detail domain fallback (global constants accessible everywhere!)
        if let Some(col) = self.geo.get_attrib(AttributeDomain::Detail, name) {
            return Self::read_column_elem(col, 0);
        }

        // Semantic defaults for well-known attributes
        match name {
            "Cd" => Val::F4(Vec4::ZERO),
            "uv" => Val::F2(Vec2::ZERO),
            "pscale" => Val::F1(1.0),
            "scale" => Val::F3(Vec3::ONE),
            "material" | "name" => Val::Str(String::new()),
            _ => Val::F1(0.0),
        }
    }
}

fn apply_bin(op: BinOp, a: Val, b: Val) -> Result<Val, OpError> {
    let f_op = |x: f32, y: f32| -> f32 {
        match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => {
                if y.abs() < 1e-20 {
                    0.0
                } else {
                    x / y
                }
            }
            BinOp::Rem => {
                if y.abs() < 1e-20 {
                    0.0
                } else {
                    x % y
                }
            }
            _ => unreachable!(),
        }
    };

    match op {
        BinOp::And => return Ok(Val::F1(if a.as_bool() && b.as_bool() { 1.0 } else { 0.0 })),
        BinOp::Or => return Ok(Val::F1(if a.as_bool() || b.as_bool() { 1.0 } else { 0.0 })),
        BinOp::Eq => {
            let eq = match (&a, &b) {
                (Val::F1(x), Val::F1(y)) => (x - y).abs() <= 1e-6,
                (Val::Str(x), Val::Str(y)) => x == y,
                _ => a == b,
            };
            return Ok(Val::F1(if eq { 1.0 } else { 0.0 }));
        }
        BinOp::Ne => {
            let eq = match (&a, &b) {
                (Val::F1(x), Val::F1(y)) => (x - y).abs() <= 1e-6,
                (Val::Str(x), Val::Str(y)) => x == y,
                _ => a == b,
            };
            return Ok(Val::F1(if !eq { 1.0 } else { 0.0 }));
        }
        BinOp::Ge | BinOp::Le | BinOp::Gt | BinOp::Lt => {
            let x = a.to_f32()?;
            let y = b.to_f32()?;
            let res = match op {
                BinOp::Ge => x >= y,
                BinOp::Le => x <= y,
                BinOp::Gt => x > y,
                BinOp::Lt => x < y,
                _ => unreachable!(),
            };
            return Ok(Val::F1(if res { 1.0 } else { 0.0 }));
        }
        _ => {}
    }

    match (a, b) {
        (Val::F1(x), Val::F1(y)) => Ok(Val::F1(f_op(x, y))),
        (Val::F2(v), Val::F1(s)) => Ok(Val::F2(Vec2::new(f_op(v.x, s), f_op(v.y, s)))),
        (Val::F1(s), Val::F2(v)) => Ok(Val::F2(Vec2::new(f_op(s, v.x), f_op(s, v.y)))),
        (Val::F2(a), Val::F2(b)) => Ok(Val::F2(Vec2::new(f_op(a.x, b.x), f_op(a.y, b.y)))),
        (Val::F3(v), Val::F1(s)) => {
            Ok(Val::F3(Vec3::new(f_op(v.x, s), f_op(v.y, s), f_op(v.z, s))))
        }
        (Val::F1(s), Val::F3(v)) => {
            Ok(Val::F3(Vec3::new(f_op(s, v.x), f_op(s, v.y), f_op(s, v.z))))
        }
        (Val::F3(a), Val::F3(b)) => Ok(Val::F3(Vec3::new(
            f_op(a.x, b.x),
            f_op(a.y, b.y),
            f_op(a.z, b.z),
        ))),
        (Val::F4(v), Val::F1(s)) => Ok(Val::F4(Vec4::new(
            f_op(v.x, s),
            f_op(v.y, s),
            f_op(v.z, s),
            f_op(v.w, s),
        ))),
        (Val::F1(s), Val::F4(v)) => Ok(Val::F4(Vec4::new(
            f_op(s, v.x),
            f_op(s, v.y),
            f_op(s, v.z),
            f_op(s, v.w),
        ))),
        (Val::F4(a), Val::F4(b)) => Ok(Val::F4(Vec4::new(
            f_op(a.x, b.x),
            f_op(a.y, b.y),
            f_op(a.z, b.z),
            f_op(a.w, b.w),
        ))),
        (l, r) => Err(OpError::Expr(format!(
            "incompatible operand types {l:?} and {r:?}"
        ))),
    }
}

fn map_unary_float(val: Val, f: impl Fn(f32) -> f32) -> Result<Val, OpError> {
    match val {
        Val::F1(x) => Ok(Val::F1(f(x))),
        Val::F2(v) => Ok(Val::F2(Vec2::new(f(v.x), f(v.y)))),
        Val::F3(v) => Ok(Val::F3(Vec3::new(f(v.x), f(v.y), f(v.z)))),
        Val::F4(v) => Ok(Val::F4(Vec4::new(f(v.x), f(v.y), f(v.z), f(v.w)))),
        Val::Str(_) => Err(OpError::Expr(
            "numeric math function cannot be applied to string".to_string(),
        )),
    }
}

fn deterministic_hash_01(nums: &[f32]) -> f32 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    for &x in nums {
        let bits = if x == 0.0 { 0u32 } else { x.to_bits() };
        h ^= bits as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
    }
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as u32 as f32) / ((1u32 << 24) as f32)
}

fn eval_call(name: &str, args: Vec<Val>) -> Result<Val, OpError> {
    let req = |expected: usize| -> Result<(), OpError> {
        if args.len() != expected {
            Err(OpError::Expr(format!(
                "function '{name}' expects {expected} arg(s), got {}",
                args.len()
            )))
        } else {
            Ok(())
        }
    };

    match name {
        "vec2" => {
            if args.len() == 1 {
                let s = args[0].to_f32()?;
                Ok(Val::F2(Vec2::splat(s)))
            } else {
                req(2)?;
                Ok(Val::F2(Vec2::new(args[0].to_f32()?, args[1].to_f32()?)))
            }
        }
        "vec3" => {
            if args.len() == 1 {
                let s = args[0].to_f32()?;
                Ok(Val::F3(Vec3::splat(s)))
            } else {
                req(3)?;
                Ok(Val::F3(Vec3::new(
                    args[0].to_f32()?,
                    args[1].to_f32()?,
                    args[2].to_f32()?,
                )))
            }
        }
        "vec4" => {
            if args.len() == 1 {
                let s = args[0].to_f32()?;
                Ok(Val::F4(Vec4::splat(s)))
            } else if args.len() == 2
                && let Val::F3(v3) = args[0]
            {
                Ok(Val::F4(v3.extend(args[1].to_f32()?)))
            } else {
                req(4)?;
                Ok(Val::F4(Vec4::new(
                    args[0].to_f32()?,
                    args[1].to_f32()?,
                    args[2].to_f32()?,
                    args[3].to_f32()?,
                )))
            }
        }
        "sin" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), libm::sinf)
        }
        "cos" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), libm::cosf)
        }
        "tan" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), libm::tanf)
        }
        "asin" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), |x| {
                libm::asinf(x.clamp(-1.0, 1.0))
            })
        }
        "acos" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), |x| {
                libm::acosf(x.clamp(-1.0, 1.0))
            })
        }
        "atan2" => {
            req(2)?;
            Ok(Val::F1(libm::atan2f(args[0].to_f32()?, args[1].to_f32()?)))
        }
        "abs" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::abs)
        }
        "sign" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), |x| {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })
        }
        "sqrt" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), |x| x.max(0.0).sqrt())
        }
        "exp" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), libm::expf)
        }
        "fract" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), |x| x - x.floor())
        }
        "floor" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::floor)
        }
        "ceil" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::ceil)
        }
        "round" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::round)
        }
        "int" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::trunc)
        }
        "saturate" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), |x| x.clamp(0.0, 1.0))
        }
        "pow" => {
            req(2)?;
            let e = args[1].to_f32()?;
            map_unary_float(args.into_iter().next().unwrap(), |x| {
                libm::powf(x.max(0.0), e)
            })
        }
        "min" => {
            req(2)?;
            match (&args[0], &args[1]) {
                (Val::F1(a), Val::F1(b)) => Ok(Val::F1(a.min(*b))),
                (Val::F2(a), Val::F2(b)) => Ok(Val::F2(a.min(*b))),
                (Val::F3(a), Val::F3(b)) => Ok(Val::F3(a.min(*b))),
                (Val::F4(a), Val::F4(b)) => Ok(Val::F4(a.min(*b))),
                _ => Err(OpError::Expr(
                    "min() requires matching numeric types".to_string(),
                )),
            }
        }
        "max" => {
            req(2)?;
            match (&args[0], &args[1]) {
                (Val::F1(a), Val::F1(b)) => Ok(Val::F1(a.max(*b))),
                (Val::F2(a), Val::F2(b)) => Ok(Val::F2(a.max(*b))),
                (Val::F3(a), Val::F3(b)) => Ok(Val::F3(a.max(*b))),
                (Val::F4(a), Val::F4(b)) => Ok(Val::F4(a.max(*b))),
                _ => Err(OpError::Expr(
                    "max() requires matching numeric types".to_string(),
                )),
            }
        }
        "clamp" => {
            req(3)?;
            let lo = args[1].to_f32()?;
            let hi = args[2].to_f32()?;
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
            map_unary_float(args.into_iter().next().unwrap(), |x| x.clamp(lo, hi))
        }
        "step" => {
            req(2)?;
            let edge = args[0].to_f32()?;
            let x = args[1].to_f32()?;
            Ok(Val::F1(if x < edge { 0.0 } else { 1.0 }))
        }
        "smoothstep" => {
            req(3)?;
            let e0 = args[0].to_f32()?;
            let e1 = args[1].to_f32()?;
            let x = args[2].to_f32()?;
            let denom = e1 - e0;
            let t = if denom.abs() < 1e-12 {
                if x >= e1 { 1.0 } else { 0.0 }
            } else {
                ((x - e0) / denom).clamp(0.0, 1.0)
            };
            Ok(Val::F1(t * t * (3.0 - 2.0 * t)))
        }
        "mix" | "lerp" => {
            req(3)?;
            let t = args[2].to_f32()?;
            match (&args[0], &args[1]) {
                (Val::F1(a), Val::F1(b)) => Ok(Val::F1(a + (b - a) * t)),
                (Val::F2(a), Val::F2(b)) => Ok(Val::F2(a.lerp(*b, t))),
                (Val::F3(a), Val::F3(b)) => Ok(Val::F3(a.lerp(*b, t))),
                (Val::F4(a), Val::F4(b)) => Ok(Val::F4(a.lerp(*b, t))),
                _ => Err(OpError::Expr(
                    "mix() requires matching vector/float args".to_string(),
                )),
            }
        }
        "length" => {
            req(1)?;
            let l = match &args[0] {
                Val::F1(x) => x.abs(),
                Val::F2(v) => v.length(),
                Val::F3(v) => v.length(),
                Val::F4(v) => v.length(),
                Val::Str(s) => s.len() as f32,
            };
            Ok(Val::F1(l))
        }
        "distance" => {
            req(2)?;
            match (&args[0], &args[1]) {
                (Val::F1(a), Val::F1(b)) => Ok(Val::F1((a - b).abs())),
                (Val::F2(a), Val::F2(b)) => Ok(Val::F1(a.distance(*b))),
                (Val::F3(a), Val::F3(b)) => Ok(Val::F1(a.distance(*b))),
                (Val::F4(a), Val::F4(b)) => Ok(Val::F1(a.distance(*b))),
                _ => Err(OpError::Expr(
                    "distance() requires matching vector/float args".to_string(),
                )),
            }
        }
        "dot" => {
            req(2)?;
            match (&args[0], &args[1]) {
                (Val::F1(a), Val::F1(b)) => Ok(Val::F1(a * b)),
                (Val::F2(a), Val::F2(b)) => Ok(Val::F1(a.dot(*b))),
                (Val::F3(a), Val::F3(b)) => Ok(Val::F1(a.dot(*b))),
                (Val::F4(a), Val::F4(b)) => Ok(Val::F1(a.dot(*b))),
                _ => Err(OpError::Expr(
                    "dot() requires matching vector args".to_string(),
                )),
            }
        }
        "cross" => {
            req(2)?;
            match (&args[0], &args[1]) {
                (Val::F3(a), Val::F3(b)) => Ok(Val::F3(a.cross(*b))),
                _ => Err(OpError::Expr(
                    "cross() requires two Vec3 arguments".to_string(),
                )),
            }
        }
        "normalize" => {
            req(1)?;
            match &args[0] {
                Val::F2(v) => Ok(Val::F2(v.normalize_or_zero())),
                Val::F3(v) => Ok(Val::F3(v.normalize_or_zero())),
                Val::F4(v) => Ok(Val::F4(v.normalize_or_zero())),
                Val::F1(x) => Ok(Val::F1(if *x >= 0.0 { 1.0 } else { -1.0 })),
                Val::Str(_) => Err(OpError::Expr("cannot normalize string".to_string())),
            }
        }
        "hash" => {
            if args.is_empty() {
                return Err(OpError::Expr(
                    "hash() requires at least 1 argument".to_string(),
                ));
            }
            let mut nums = Vec::with_capacity(args.len() * 3);
            for a in &args {
                match a {
                    Val::F1(x) => nums.push(*x),
                    Val::F2(v) => nums.extend_from_slice(&v.to_array()),
                    Val::F3(v) => nums.extend_from_slice(&v.to_array()),
                    Val::F4(v) => nums.extend_from_slice(&v.to_array()),
                    Val::Str(s) => {
                        for b in s.bytes() {
                            nums.push(b as f32);
                        }
                    }
                }
            }
            Ok(Val::F1(deterministic_hash_01(&nums)))
        }
        "contains" => {
            req(2)?;
            match (&args[0], &args[1]) {
                (Val::Str(hay), Val::Str(needle)) => {
                    Ok(Val::F1(if hay.contains(needle.as_str()) {
                        1.0
                    } else {
                        0.0
                    }))
                }
                _ => Err(OpError::Expr(
                    "contains(str, substr) requires two string arguments".to_string(),
                )),
            }
        }
        "noise" => {
            if args.is_empty() || args.len() > 2 {
                return Err(OpError::Expr(
                    "noise(pos[, seed]) expects 1 or 2 arguments".to_string(),
                ));
            }
            let p = val_to_pos3(&args[0], "noise")?;
            let seed = if args.len() == 2 {
                args[1].to_f32()?.round() as i64 as u32
            } else {
                0
            };
            Ok(Val::F1(sample_simplex_3d(p, seed)))
        }
        "fbm" => {
            if args.is_empty() || args.len() > 3 {
                return Err(OpError::Expr(
                    "fbm(pos[, octaves[, seed]]) expects 1 to 3 arguments".to_string(),
                ));
            }
            let p = val_to_pos3(&args[0], "fbm")?;
            let octaves = if args.len() >= 2 {
                let raw = args[1].to_f32()?;
                if !raw.is_finite() {
                    return Err(OpError::Expr("fbm() octaves must be finite".to_string()));
                }
                let rounded = raw.round() as i64;
                let max_oct = i64::from(crate::limits::EvalLimits::MAX_NOISE_OCTAVES);
                if !(1..=max_oct).contains(&rounded) {
                    return Err(OpError::Expr(format!(
                        "fbm() octaves must be in 1..={max_oct}, got {raw}"
                    )));
                }
                rounded as u32
            } else {
                4
            };
            let seed = if args.len() == 3 {
                args[2].to_f32()?.round() as i64 as u32
            } else {
                0
            };
            Ok(Val::F1(sample_fbm_3d(p, octaves, seed)))
        }
        "worley" => {
            if args.is_empty() || args.len() > 2 {
                return Err(OpError::Expr(
                    "worley(pos[, seed]) expects 1 or 2 arguments".to_string(),
                ));
            }
            let p = val_to_pos3(&args[0], "worley")?;
            let seed = if args.len() == 2 {
                args[1].to_f32()?.round() as i64 as u32
            } else {
                0
            };
            Ok(Val::F1(sample_worley_3d(p, seed)))
        }
        "curl" => {
            if args.is_empty() || args.len() > 2 {
                return Err(OpError::Expr(
                    "curl(pos[, seed]) expects 1 or 2 arguments".to_string(),
                ));
            }
            let p = val_to_pos3(&args[0], "curl")?;
            let seed = if args.len() == 2 {
                args[1].to_f32()?.round() as i64 as u32
            } else {
                0
            };
            Ok(Val::F3(sample_curl_3d(p, seed)))
        }
        "rotate" => {
            req(3)?;
            let (Val::F3(v), Val::F3(axis)) = (&args[0], &args[1]) else {
                return Err(OpError::Expr(
                    "rotate(vec3, axis_vec3, angle_rad) requires two Vec3s and a scalar angle"
                        .to_string(),
                ));
            };
            let angle = args[2].to_f32()?;
            let k = axis.normalize_or_zero();
            if k == Vec3::ZERO || !angle.is_finite() {
                return Ok(Val::F3(*v));
            }
            let (s, c) = libm::sincosf(angle);
            let rotated = *v * c + k.cross(*v) * s + k * k.dot(*v) * (1.0 - c);
            Ok(Val::F3(rotated))
        }
        "radians" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::to_radians)
        }
        "degrees" => {
            req(1)?;
            map_unary_float(args.into_iter().next().unwrap(), f32::to_degrees)
        }
        _ => Err(OpError::Expr(format!("unknown function '{name}'"))),
    }
}

fn val_to_pos3(v: &Val, fn_name: &str) -> Result<Vec3, OpError> {
    match *v {
        Val::F1(x) => Ok(Vec3::new(x, 0.0, 0.0)),
        Val::F2(v2) => Ok(Vec3::new(v2.x, v2.y, 0.0)),
        Val::F3(v3) => Ok(v3),
        Val::F4(v4) => Ok(v4.truncate()),
        Val::Str(_) => Err(OpError::Expr(format!(
            "{fn_name}() expects a numeric/vector coordinate"
        ))),
    }
}

fn eval_expr(
    expr: &Expr,
    ctx: &EvalContext<'_>,
    elem_idx: usize,
    locals: &HashMap<String, Val>,
    staged: &HashMap<String, Val>,
) -> Result<Val, OpError> {
    match expr {
        Expr::Num(n) => Ok(Val::F1(*n)),
        Expr::Str(s) => Ok(Val::Str(s.clone())),
        Expr::Attr(name) => Ok(ctx.get_attr(name, elem_idx, staged)),
        Expr::Local(name) => locals.get(name).cloned().ok_or_else(|| {
            OpError::Expr(format!(
                "unknown variable '{name}' (did you mean '@{name}'?)"
            ))
        }),
        Expr::Component(inner, idx) => {
            let v = eval_expr(inner, ctx, elem_idx, locals, staged)?;
            Ok(Val::F1(v.component(*idx)?))
        }
        Expr::Neg(inner) => {
            let v = eval_expr(inner, ctx, elem_idx, locals, staged)?;
            map_unary_float(v, |x| -x)
        }
        Expr::Not(inner) => {
            let v = eval_expr(inner, ctx, elem_idx, locals, staged)?;
            Ok(Val::F1(if v.as_bool() { 0.0 } else { 1.0 }))
        }
        Expr::Bin(BinOp::And, a, b) => {
            let va = eval_expr(a, ctx, elem_idx, locals, staged)?;
            if !va.as_bool() {
                return Ok(Val::F1(0.0));
            }
            let vb = eval_expr(b, ctx, elem_idx, locals, staged)?;
            Ok(Val::F1(if vb.as_bool() { 1.0 } else { 0.0 }))
        }
        Expr::Bin(BinOp::Or, a, b) => {
            let va = eval_expr(a, ctx, elem_idx, locals, staged)?;
            if va.as_bool() {
                return Ok(Val::F1(1.0));
            }
            let vb = eval_expr(b, ctx, elem_idx, locals, staged)?;
            Ok(Val::F1(if vb.as_bool() { 1.0 } else { 0.0 }))
        }
        Expr::Bin(op, a, b) => {
            let va = eval_expr(a, ctx, elem_idx, locals, staged)?;
            let vb = eval_expr(b, ctx, elem_idx, locals, staged)?;
            apply_bin(*op, va, vb)
        }
        Expr::Ternary(c, t, f) => {
            let vc = eval_expr(c, ctx, elem_idx, locals, staged)?;
            if vc.as_bool() {
                eval_expr(t, ctx, elem_idx, locals, staged)
            } else {
                eval_expr(f, ctx, elem_idx, locals, staged)
            }
        }
        Expr::Call(name, args) => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_expr(a, ctx, elem_idx, locals, staged)?);
            }
            eval_call(name, vals)
        }
    }
}

fn apply_assign(cur: Val, comp: Option<usize>, op: AssignOp, rhs: Val) -> Result<Val, OpError> {
    let bin = match op {
        AssignOp::Set => None,
        AssignOp::Add => Some(BinOp::Add),
        AssignOp::Sub => Some(BinOp::Sub),
        AssignOp::Mul => Some(BinOp::Mul),
        AssignOp::Div => Some(BinOp::Div),
    };
    match comp {
        None => match bin {
            None => Ok(rhs),
            Some(bop) => apply_bin(bop, cur, rhs),
        },
        Some(idx) => {
            let rhs_f = rhs.to_f32()?;
            let mut out = cur;
            let new_c = match bin {
                None => rhs_f,
                Some(bop) => {
                    apply_bin(bop, Val::F1(out.component(idx)?), Val::F1(rhs_f))?.to_f32()?
                }
            };
            out.set_component(idx, new_c)?;
            Ok(out)
        }
    }
}

fn vals_to_column(
    attr_name: &str,
    existing: Option<&AttributeColumn>,
    len: usize,
    written: &[(usize, Val)],
) -> Result<AttributeColumn, OpError> {
    let Some((_, sample)) = written.first() else {
        return Ok(existing.cloned().unwrap_or_else(|| {
            AttributeColumn::filled_default(AttributeType::F32, attr_name, len)
        }));
    };

    match sample {
        Val::F1(_) => {
            if let Some(ints) = existing.and_then(AttributeColumn::as_i32) {
                let mut all_int = true;
                for (_, v) in written {
                    let f = v.to_f32()?;
                    if !f.is_finite()
                        || (f - f.round()).abs() > 1e-5
                        || f < i32::MIN as f32
                        || f > i32::MAX as f32
                    {
                        all_int = false;
                        break;
                    }
                }
                if all_int {
                    let mut iv = ints.to_vec();
                    for &(idx, ref v) in written {
                        iv[idx] = v.to_f32()?.round() as i32;
                    }
                    return Ok(AttributeColumn::from_i32(iv));
                }
                let mut fv: Vec<f32> = ints.iter().map(|&x| x as f32).collect();
                for &(idx, ref v) in written {
                    fv[idx] = v.to_f32()?;
                }
                return Ok(AttributeColumn::from_f32(fv));
            }
            if let Some(bools) = existing.and_then(AttributeColumn::as_bool) {
                let mut fv: Vec<f32> = bools.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
                for &(idx, ref v) in written {
                    fv[idx] = v.to_f32()?;
                }
                return Ok(AttributeColumn::from_f32(fv));
            }
            let mut vec = match existing.and_then(AttributeColumn::as_f32) {
                Some(s) => s.to_vec(),
                None => vec![0.0; len],
            };
            for &(idx, ref v) in written {
                vec[idx] = v.to_f32()?;
            }
            Ok(AttributeColumn::from_f32(vec))
        }
        Val::F2(_) => {
            let mut vec = match existing.and_then(AttributeColumn::as_vec2) {
                Some(s) => s.to_vec(),
                None => vec![Vec2::ZERO; len],
            };
            for &(idx, ref v) in written {
                let Val::F2(f2) = v else {
                    return Err(OpError::Expr(format!(
                        "inconsistent types assigned to '@{attr_name}'"
                    )));
                };
                vec[idx] = *f2;
            }
            Ok(AttributeColumn::from_vec2(vec))
        }
        Val::F3(_) => {
            let mut vec = match existing.and_then(AttributeColumn::as_vec3) {
                Some(s) => s.to_vec(),
                None => vec![Vec3::ZERO; len],
            };
            for &(idx, ref v) in written {
                let Val::F3(f3) = v else {
                    return Err(OpError::Expr(format!(
                        "inconsistent types assigned to '@{attr_name}'"
                    )));
                };
                if attr_name == "P" && !f3.is_finite() {
                    return Err(OpError::Expr(
                        "'@P' evaluated to non-finite value (NaN or Inf)".to_string(),
                    ));
                }
                vec[idx] = *f3;
            }
            Ok(AttributeColumn::from_vec3(vec))
        }
        Val::F4(_) => {
            if attr_name == "orient" || existing.and_then(AttributeColumn::as_quat).is_some() {
                let mut qvec = match existing.and_then(AttributeColumn::as_quat) {
                    Some(s) => s.to_vec(),
                    None => vec![glam::Quat::IDENTITY; len],
                };
                for &(idx, ref v) in written {
                    let Val::F4(f4) = v else {
                        return Err(OpError::Expr(format!(
                            "inconsistent types assigned to '@{attr_name}'"
                        )));
                    };
                    qvec[idx] = polyinvoker_geo::normalize_quat_safe(glam::Quat::from_vec4(*f4));
                }
                return Ok(AttributeColumn::from_quat(qvec));
            }
            let mut vec = match existing.and_then(AttributeColumn::as_vec4) {
                Some(s) => s.to_vec(),
                None => vec![Vec4::ZERO; len],
            };
            for &(idx, ref v) in written {
                let Val::F4(f4) = v else {
                    return Err(OpError::Expr(format!(
                        "inconsistent types assigned to '@{attr_name}'"
                    )));
                };
                vec[idx] = *f4;
            }
            Ok(AttributeColumn::from_vec4(vec))
        }
        Val::Str(_) => {
            let mut vec = match existing.and_then(AttributeColumn::as_strings) {
                Some(s) => s.to_vec(),
                None => vec![String::new(); len],
            };
            for &(idx, ref v) in written {
                let Val::Str(s) = v else {
                    return Err(OpError::Expr(format!(
                        "inconsistent types assigned to '@{attr_name}'"
                    )));
                };
                vec[idx] = s.clone();
            }
            Ok(AttributeColumn::from_strings(vec))
        }
    }
}

fn build_mask(
    geo: &Geometry,
    domain: AttributeDomain,
    group: Option<&str>,
) -> Result<Option<Vec<bool>>, OpError> {
    let Some(gname) = group else {
        return Ok(None);
    };
    let grp = geo
        .get_group(gname)
        .ok_or_else(|| OpError::group_not_found(geo, gname))?;
    if grp.domain == domain {
        return Ok(Some(grp.mask.as_ref().clone()));
    }
    let pt_mask = geo
        .resolve_point_mask(gname)
        .ok_or_else(|| OpError::group_not_found(geo, gname))?;
    let mask = match domain {
        AttributeDomain::Point => pt_mask,
        AttributeDomain::Vertex => geo
            .topology
            .vertex_to_point
            .iter()
            .map(|&pt| pt_mask[pt as usize])
            .collect(),
        AttributeDomain::Primitive => (0..geo.prim_count())
            .map(|p| {
                let pts = geo.topology.prim_points(p);
                !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
            })
            .collect(),
        AttributeDomain::Detail => vec![pt_mask.iter().any(|&b| b)],
    };
    Ok(Some(mask))
}

pub fn eval_attrib_expr(input: &Geometry, params: &AttribExprParams) -> Result<Geometry, OpError> {
    if let Some(target_name) = &params.name
        && target_name.trim().is_empty()
    {
        return Err(OpError::InvalidParam {
            op: "attrib_expr",
            param: "name",
            reason: "attribute name must not be empty".to_string(),
        });
    }
    let toks = lex(&params.expr)?;
    if toks.len() > crate::limits::EvalLimits::MAX_EXPR_TOKENS {
        return Err(OpError::Expr(format!(
            "expression exceeds maximum token count ({})",
            crate::limits::EvalLimits::MAX_EXPR_TOKENS
        )));
    }
    let mut parser = AstParser {
        toks: &toks,
        pos: 0,
        depth: 0,
    };
    let stmts = parser.parse_program()?;
    if params.name.is_none() && !stmts.iter().any(|s| matches!(s, Stmt::AssignAttr { .. })) {
        return Err(OpError::InvalidParam {
            op: "attrib_expr",
            param: "expr",
            reason:
                "attrib_expr requires either `name = \"...\"` or at least one `@attr = ...` assignment"
                    .to_string(),
        });
    }
    let mask = build_mask(input, params.domain, params.group.as_deref())?;

    let len = input.domain_len(params.domain);
    let ctx = EvalContext::new(input, params.domain);
    let mut attr_writes: HashMap<String, Vec<(usize, Val)>> = HashMap::new();

    for idx in 0..len {
        if let Some(m) = &mask
            && !m[idx]
        {
            continue;
        }
        let mut locals: HashMap<String, Val> = HashMap::new();
        let mut staged: HashMap<String, Val> = HashMap::new();
        let mut last_val: Option<Val> = None;

        for stmt in &stmts {
            match stmt {
                Stmt::Let { var, expr } => {
                    let v = eval_expr(expr, &ctx, idx, &locals, &staged)?;
                    locals.insert(var.clone(), v);
                }
                Stmt::AssignLocal {
                    var,
                    comp,
                    op,
                    expr,
                } => {
                    let rhs = eval_expr(expr, &ctx, idx, &locals, &staged)?;
                    let cur = locals.get(var).cloned().unwrap_or(Val::F1(0.0));
                    let updated = apply_assign(cur, *comp, *op, rhs)?;
                    locals.insert(var.clone(), updated);
                }
                Stmt::AssignAttr {
                    attr,
                    comp,
                    op,
                    expr,
                } => {
                    let rhs = eval_expr(expr, &ctx, idx, &locals, &staged)?;
                    let cur = ctx.get_attr(attr, idx, &staged);
                    let updated = apply_assign(cur, *comp, *op, rhs)?;
                    staged.insert(attr.clone(), updated);
                }
                Stmt::Value(expr) => {
                    last_val = Some(eval_expr(expr, &ctx, idx, &locals, &staged)?);
                }
            }
        }

        if let Some(target_name) = &params.name
            && let Some(v) = last_val
        {
            staged.insert(target_name.clone(), v);
        }

        if staged.is_empty() && params.name.is_none() {
            return Err(OpError::InvalidParam {
                op: "attrib_expr",
                param: "expr",
                reason: "attrib_expr requires either `name = \"...\"` or at least one `@attr = ...` assignment".to_string(),
            });
        }

        for (k, v) in staged {
            attr_writes.entry(k).or_default().push((idx, v));
        }
    }

    let mut out = input.clone();
    let wrote_p = attr_writes.contains_key("P");
    let wrote_n = attr_writes.contains_key("N");
    for (attr_name, written) in attr_writes {
        if params.domain != AttributeDomain::Point && attr_name == "P" {
            return Err(OpError::InvalidParam {
                op: "attrib_expr",
                param: "expr",
                reason: "'@P' can only be written on the 'point' domain".to_string(),
            });
        }
        let col = vals_to_column(
            &attr_name,
            out.get_attrib(params.domain, &attr_name),
            len,
            &written,
        )?;
        out.insert_attrib(params.domain, attr_name, col)?;
    }

    if wrote_p && !wrote_n {
        crate::normals::refresh_deformed_normals(&mut out, 42.0, 1.5)?;
    }

    Ok(out)
}

pub fn eval_group_by_expr(
    input: &Geometry,
    params: &GroupByExprParams,
) -> Result<Geometry, OpError> {
    if params.group_name.trim().is_empty() {
        return Err(OpError::InvalidParam {
            op: "group_by_expr",
            param: "group_name",
            reason: "group_name must not be empty".to_string(),
        });
    }
    let toks = lex(&params.expr)?;
    if toks.len() > crate::limits::EvalLimits::MAX_EXPR_TOKENS {
        return Err(OpError::Expr(format!(
            "expression exceeds maximum token count ({})",
            crate::limits::EvalLimits::MAX_EXPR_TOKENS
        )));
    }
    let mut parser = AstParser {
        toks: &toks,
        pos: 0,
        depth: 0,
    };
    let stmts = parser.parse_program()?;
    let len = input.domain_len(params.domain);
    let ctx = EvalContext::new(input, params.domain);
    let mut mask = Vec::with_capacity(len);

    for idx in 0..len {
        let mut locals: HashMap<String, Val> = HashMap::new();
        let staged: HashMap<String, Val> = HashMap::new();
        let mut last = Val::F1(0.0);
        for stmt in &stmts {
            match stmt {
                Stmt::Let { var, expr } => {
                    let v = eval_expr(expr, &ctx, idx, &locals, &staged)?;
                    locals.insert(var.clone(), v);
                }
                Stmt::AssignLocal {
                    var,
                    comp,
                    op,
                    expr,
                } => {
                    let rhs = eval_expr(expr, &ctx, idx, &locals, &staged)?;
                    let cur = locals.get(var).cloned().unwrap_or(Val::F1(0.0));
                    let updated = apply_assign(cur, *comp, *op, rhs)?;
                    locals.insert(var.clone(), updated);
                }
                Stmt::Value(expr) => {
                    last = eval_expr(expr, &ctx, idx, &locals, &staged)?;
                }
                Stmt::AssignAttr { .. } => {
                    return Err(OpError::InvalidParam {
                        op: "group_by_expr",
                        param: "expr",
                        reason: "group_by_expr cannot mutate '@attributes'".to_string(),
                    });
                }
            }
        }
        mask.push(last.as_bool());
    }

    let mut out = input.clone();
    out.insert_group(params.group_name.clone(), params.domain, mask)?;
    Ok(out)
}

fn finite_f32_to_json_number(v: f32) -> Result<serde_json::Value, OpError> {
    if !v.is_finite() {
        return Err(OpError::Expr(format!(
            "parameter expression evaluated to non-finite value ({v})"
        )));
    }
    // Emit exact JSON integer when value is integral within f32 precision so both
    // integer fields (`u32`/`i32`/`usize`) and float fields (`f32`) deserialize cleanly.
    let rounded = v.round();
    if (v - rounded).abs() <= 1e-6 && rounded.abs() <= 16_777_215.0 {
        return Ok(serde_json::Value::Number((rounded as i64).into()));
    }
    serde_json::Number::from_f64(f64::from(v))
        .map(serde_json::Value::Number)
        .ok_or_else(|| OpError::Expr(format!("cannot represent {v} as JSON number")))
}

/// Evaluates a standalone Graph IR parameter expression (for `"$eval(...)"`) against a map
/// of `[params]` JSON values using the same safe lexer/parser/depth limits as `attrib_expr`.
pub fn eval_param_expr(
    expr_str: &str,
    params: &std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<serde_json::Value, OpError> {
    if expr_str.trim().is_empty() {
        return Err(OpError::Expr("empty $eval(...) expression".to_string()));
    }
    let toks = lex(expr_str)?;
    if toks.len() > crate::limits::EvalLimits::MAX_EXPR_TOKENS {
        return Err(OpError::Expr(format!(
            "expression exceeds maximum token count ({})",
            crate::limits::EvalLimits::MAX_EXPR_TOKENS
        )));
    }
    let mut parser = AstParser {
        toks: &toks,
        pos: 0,
        depth: 0,
    };
    let stmts = parser.parse_program()?;

    let mut locals: HashMap<String, Val> = HashMap::with_capacity(params.len() + 4);
    locals.insert("pi".to_string(), Val::F1(std::f32::consts::PI));
    locals.insert("PI".to_string(), Val::F1(std::f32::consts::PI));
    locals.insert("tau".to_string(), Val::F1(std::f32::consts::TAU));
    locals.insert("TAU".to_string(), Val::F1(std::f32::consts::TAU));

    for (k, v) in params {
        match v {
            serde_json::Value::Number(n) => {
                if let Some(f) = n.as_f64() {
                    locals.insert(k.clone(), Val::F1(f as f32));
                }
            }
            serde_json::Value::Bool(b) => {
                locals.insert(k.clone(), Val::F1(if *b { 1.0 } else { 0.0 }));
            }
            serde_json::Value::String(s) => {
                locals.insert(k.clone(), Val::Str(s.clone()));
            }
            serde_json::Value::Array(arr) => {
                let nums: Option<Vec<f32>> =
                    arr.iter().map(|el| el.as_f64().map(|f| f as f32)).collect();
                if let Some(ns) = nums {
                    match ns.as_slice() {
                        [a, b] => {
                            locals.insert(k.clone(), Val::F2(Vec2::new(*a, *b)));
                        }
                        [a, b, c] => {
                            locals.insert(k.clone(), Val::F3(Vec3::new(*a, *b, *c)));
                        }
                        [a, b, c, d] => {
                            locals.insert(k.clone(), Val::F4(Vec4::new(*a, *b, *c, *d)));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let empty_geo = Geometry::new();
    let ctx = EvalContext::new(&empty_geo, AttributeDomain::Detail);
    let staged: HashMap<String, Val> = HashMap::new();
    let mut last: Option<Val> = None;

    for stmt in &stmts {
        match stmt {
            Stmt::Let { var, expr } => {
                let v = eval_expr(expr, &ctx, 0, &locals, &staged)?;
                locals.insert(var.clone(), v.clone());
                last = Some(v);
            }
            Stmt::AssignLocal {
                var,
                comp,
                op,
                expr,
            } => {
                let rhs = eval_expr(expr, &ctx, 0, &locals, &staged)?;
                let cur = locals.get(var).cloned().unwrap_or(Val::F1(0.0));
                let updated = apply_assign(cur, *comp, *op, rhs)?;
                locals.insert(var.clone(), updated.clone());
                last = Some(updated);
            }
            Stmt::Value(expr) => {
                last = Some(eval_expr(expr, &ctx, 0, &locals, &staged)?);
            }
            Stmt::AssignAttr { .. } => {
                return Err(OpError::Expr(
                    "$eval(...) parameter expressions cannot assign '@attributes'".to_string(),
                ));
            }
        }
    }

    let result = last.ok_or_else(|| OpError::Expr("$eval(...) produced no value".to_string()))?;
    match result {
        Val::F1(v) => finite_f32_to_json_number(v),
        Val::F2(v) => Ok(serde_json::Value::Array(vec![
            finite_f32_to_json_number(v.x)?,
            finite_f32_to_json_number(v.y)?,
        ])),
        Val::F3(v) => Ok(serde_json::Value::Array(vec![
            finite_f32_to_json_number(v.x)?,
            finite_f32_to_json_number(v.y)?,
            finite_f32_to_json_number(v.z)?,
        ])),
        Val::F4(v) => Ok(serde_json::Value::Array(vec![
            finite_f32_to_json_number(v.x)?,
            finite_f32_to_json_number(v.y)?,
            finite_f32_to_json_number(v.z)?,
            finite_f32_to_json_number(v.w)?,
        ])),
        Val::Str(s) => Ok(serde_json::Value::String(s)),
    }
}
