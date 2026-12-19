"""Typed parameter references, input ports, and `$eval(...)` expression builders."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _fmt_scalar(value: Any) -> str:
    if isinstance(value, _ExprBase):
        return value.expr_text()
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float in expression: {value!r}")
        return repr(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) and len(value) in (2, 3, 4):
        inner = ", ".join(_fmt_scalar(v) for v in value)
        return f"vec{len(value)}({inner})"
    raise TypeError(f"Unsupported operand in ParamRef expression: {type(value).__name__}")


def _wrap_atom(expr: _ExprBase) -> str:
    text = expr.expr_text()
    if isinstance(expr, ParamRef):
        return text
    return f"({text})"


class _ExprBase:
    """Base mixin enabling arithmetic composition that compiles to `$eval(...)`."""

    def expr_text(self) -> str:
        raise NotImplementedError

    def to_ir_value(self) -> str:
        raise NotImplementedError

    @property
    def x(self) -> "EvalExpr":
        return EvalExpr(f"{_wrap_atom(self)}.x")

    @property
    def y(self) -> "EvalExpr":
        return EvalExpr(f"{_wrap_atom(self)}.y")

    @property
    def z(self) -> "EvalExpr":
        return EvalExpr(f"{_wrap_atom(self)}.z")

    @property
    def w(self) -> "EvalExpr":
        return EvalExpr(f"{_wrap_atom(self)}.w")

    def _bin(self, op: str, other: Any, *, reverse: bool = False) -> "EvalExpr":
        lhs = _wrap_atom(self) if isinstance(self, EvalExpr) else self.expr_text()
        if isinstance(other, _ExprBase):
            rhs = _wrap_atom(other) if isinstance(other, EvalExpr) else other.expr_text()
        else:
            rhs = _fmt_scalar(other)
        if reverse:
            return EvalExpr(f"{rhs} {op} {lhs}")
        return EvalExpr(f"{lhs} {op} {rhs}")

    def __add__(self, other: Any) -> "EvalExpr":
        return self._bin("+", other)

    def __radd__(self, other: Any) -> "EvalExpr":
        return self._bin("+", other, reverse=True)

    def __sub__(self, other: Any) -> "EvalExpr":
        return self._bin("-", other)

    def __rsub__(self, other: Any) -> "EvalExpr":
        return self._bin("-", other, reverse=True)

    def __mul__(self, other: Any) -> "EvalExpr":
        return self._bin("*", other)

    def __rmul__(self, other: Any) -> "EvalExpr":
        return self._bin("*", other, reverse=True)

    def __truediv__(self, other: Any) -> "EvalExpr":
        return self._bin("/", other)

    def __rtruediv__(self, other: Any) -> "EvalExpr":
        return self._bin("/", other, reverse=True)

    def __mod__(self, other: Any) -> "EvalExpr":
        return self._bin("%", other)

    def __rmod__(self, other: Any) -> "EvalExpr":
        return self._bin("%", other, reverse=True)

    def __pow__(self, other: Any) -> "EvalExpr":
        # PolyInvoker's `pow(x, e)` clamps negative bases to 0.0; expand small non-negative integer
        # exponents into exact repeated multiplication so e.g. `(-3.0) ** 2 == 9.0`.
        if isinstance(other, int) and not isinstance(other, bool) and 0 <= other <= 8:
            if other == 0:
                return EvalExpr("1.0")
            if other == 1:
                return EvalExpr(self.expr_text())
            atom = _wrap_atom(self)
            return EvalExpr(" * ".join([atom] * other))
        return fn("pow", self, other)

    def __rpow__(self, other: Any) -> "EvalExpr":
        return fn("pow", other, self)

    def __neg__(self) -> "EvalExpr":
        return EvalExpr(f"-{_wrap_atom(self)}")

    def __pos__(self) -> "EvalExpr":
        return EvalExpr(self.expr_text())

    def __abs__(self) -> "EvalExpr":
        return fn("abs", self)

    def interp(self) -> str:
        """Returns `${name}` syntax for interpolation inside string expressions."""
        if isinstance(self, ParamRef):
            return f"${{{self.name}}}"
        raise TypeError("Only a direct ParamRef can be interpolated with '${name}'")

    def __str__(self) -> str:
        return self.to_ir_value()


@dataclass(frozen=True)
class ParamRef(_ExprBase):
    """Reference to a `[params]` entry; serializes as `"$name"` and composes into `"$eval(...)"`."""

    name: str

    def expr_text(self) -> str:
        return self.name

    def to_ir_value(self) -> str:
        return f"${self.name}"


@dataclass(frozen=True)
class EvalExpr(_ExprBase):
    """Safe expression evaluated by PolyInvoker's Graph IR compiler as `"$eval(...)"`."""

    expression: str

    def expr_text(self) -> str:
        return self.expression

    def to_ir_value(self) -> str:
        return f"$eval({self.expression})"


@dataclass(frozen=True)
class InputPortRef:
    """Reference to a subgraph input port (`"$port"` or positional `"$0"`)."""

    port: str | int

    def to_ir_input(self) -> str:
        return f"${self.port}"


def eval_expr(expression: str) -> EvalExpr:
    """Wraps a raw PolyInvoker parameter expression string in `EvalExpr`."""
    cleaned = expression.strip()
    if cleaned.startswith("$eval(") and cleaned.endswith(")"):
        cleaned = cleaned[6:-1].strip()
    if not cleaned:
        raise ValueError("eval_expr requires a non-empty expression")
    return EvalExpr(cleaned)


def fn(name: str, *args: Any) -> EvalExpr:
    """Builds a function call inside `$eval(...)` (e.g., `fn("clamp", w, 0.1, 1.0)`)."""
    rendered = ", ".join(_fmt_scalar(a) for a in args)
    return EvalExpr(f"{name}({rendered})")


def expr_int(x: Any) -> EvalExpr:
    return fn("int", x)


def expr_min(first: Any, second: Any, *rest: Any) -> EvalExpr:
    """Left-folds 2+ operands into nested binary `min(a, b)` calls (matching Rust VM arity)."""
    acc = fn("min", first, second)
    for item in rest:
        acc = fn("min", acc, item)
    return acc


def expr_max(first: Any, second: Any, *rest: Any) -> EvalExpr:
    """Left-folds 2+ operands into nested binary `max(a, b)` calls (matching Rust VM arity)."""
    acc = fn("max", first, second)
    for item in rest:
        acc = fn("max", acc, item)
    return acc


def expr_clamp(x: Any, lo: Any, hi: Any) -> EvalExpr:
    return fn("clamp", x, lo, hi)


def expr_sin(x: Any) -> EvalExpr:
    return fn("sin", x)


def expr_cos(x: Any) -> EvalExpr:
    return fn("cos", x)


def expr_tan(x: Any) -> EvalExpr:
    return fn("tan", x)


def expr_asin(x: Any) -> EvalExpr:
    return fn("asin", x)


def expr_acos(x: Any) -> EvalExpr:
    return fn("acos", x)


def expr_atan2(y: Any, x: Any) -> EvalExpr:
    return fn("atan2", y, x)


def expr_radians(deg: Any) -> EvalExpr:
    return fn("radians", deg)


def expr_degrees(rad: Any) -> EvalExpr:
    return fn("degrees", rad)


def expr_sign(x: Any) -> EvalExpr:
    return fn("sign", x)


def expr_step(edge: Any, x: Any) -> EvalExpr:
    return fn("step", edge, x)


def expr_smoothstep(edge0: Any, edge1: Any, x: Any) -> EvalExpr:
    return fn("smoothstep", edge0, edge1, x)


def expr_length(v: Any) -> EvalExpr:
    return fn("length", v)


def expr_distance(a: Any, b: Any) -> EvalExpr:
    return fn("distance", a, b)


def expr_dot(a: Any, b: Any) -> EvalExpr:
    return fn("dot", a, b)


def expr_cross(a: Any, b: Any) -> EvalExpr:
    return fn("cross", a, b)


def expr_sqrt(x: Any) -> EvalExpr:
    return fn("sqrt", x)


def expr_abs(x: Any) -> EvalExpr:
    return fn("abs", x)


def expr_floor(x: Any) -> EvalExpr:
    return fn("floor", x)


def expr_ceil(x: Any) -> EvalExpr:
    return fn("ceil", x)


def expr_round(x: Any) -> EvalExpr:
    return fn("round", x)


def expr_pow(base: Any, exponent: Any) -> EvalExpr:
    return fn("pow", base, exponent)


def expr_mix(a: Any, b: Any, t: Any) -> EvalExpr:
    return fn("mix", a, b, t)


def expr_vec2(x: Any, y: Any) -> EvalExpr:
    return fn("vec2", x, y)


def expr_vec3(x: Any, y: Any, z: Any) -> EvalExpr:
    return fn("vec3", x, y, z)


def expr_vec4(x: Any, y: Any, z: Any, w: Any) -> EvalExpr:
    return fn("vec4", x, y, z, w)


def resolve_ir_value(value: Any) -> Any:
    """Recursively converts `ParamRef` / `EvalExpr` / `InputPortRef` into raw JSON/TOML values."""
    if isinstance(value, _ExprBase):
        return value.to_ir_value()
    if isinstance(value, InputPortRef):
        return value.to_ir_input()
    if isinstance(value, Mapping):
        return {str(k): resolve_ir_value(v) for k, v in value.items() if v is not None}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [resolve_ir_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite float value is not allowed in Graph IR: {value!r}")
    return value
