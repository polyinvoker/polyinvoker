"""Zero-dependency pure-stdlib TOML serializer tailored for PolyInvoker Graph IR."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

_BARE_KEY_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_CTRL_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


def format_key(key: str) -> str:
    """Formats a TOML table/property key, quoting when non-bare."""
    if key and _BARE_KEY_RE.fullmatch(key):
        return key
    return format_string(key)


def format_string(value: str) -> str:
    """Escapes a Python string as a TOML basic string (rejecting lone UTF-16 surrogates)."""
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError(f"TOML strings cannot contain lone UTF-16 surrogate U+{code:04X}")
        esc = _CTRL_ESCAPES.get(ch)
        if esc is not None:
            out.append(esc)
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def format_value(value: Any) -> str:
    """Serializes a JSON-compatible Python value as a TOML inline value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if not (_I64_MIN <= value <= _I64_MAX):
            raise ValueError(f"TOML integer out of signed 64-bit range: {value!r}")
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"TOML cannot represent non-finite float: {value!r}")
        if value == 0.0:
            return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
        text = repr(value)
        if "." not in text and "e" not in text and "E" not in text:
            text += ".0"
        return text
    if isinstance(value, str):
        return format_string(value)
    if isinstance(value, Mapping):
        items = [
            f"{format_key(str(k))} = {format_value(v)}"
            for k, v in value.items()
            if v is not None
        ]
        return "{ " + ", ".join(items) + " }" if items else "{}"
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return "[" + ", ".join(format_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported value type for TOML serialization: {type(value).__name__}")


def _emit_table(
    lines: list[str],
    header: tuple[str, ...],
    mapping: Mapping[str, Any],
    *,
    expand_nested: bool = True,
) -> None:
    scalars: list[tuple[str, Any]] = []
    subtables: list[tuple[str, Mapping[str, Any]]] = []
    for k, v in mapping.items():
        if v is None:
            continue
        if expand_nested and isinstance(v, Mapping):
            subtables.append((str(k), v))
        else:
            scalars.append((str(k), v))

    if header and (scalars or not subtables):
        if lines and lines[-1] != "":
            lines.append("")
        lines.append("[" + ".".join(format_key(part) for part in header) + "]")

    for k, v in scalars:
        lines.append(f"{format_key(k)} = {format_value(v)}")

    for k, sub in subtables:
        _emit_table(lines, header + (k,), sub, expand_nested=True)


def dumps_graph_toml(doc: Mapping[str, Any]) -> str:
    """Serializes a PolyInvoker Graph IR or standalone SubgraphDef dict into readable TOML.

    Root keys (e.g. ``input_ports`` on standalone subgraphs) are strictly emitted before any
    ``[table]`` header, followed by ``[params]``, ``[inspection]``, ``[subgraphs.*]``,
    ``[nodes.*]``, and ``[output]``.
    """
    lines: list[str] = []

    # Root-level keys must appear before the first `[table]` header in TOML.
    input_ports = doc.get("input_ports")
    if (
        isinstance(input_ports, Sequence)
        and not isinstance(input_ports, (str, bytes, bytearray))
        and input_ports
    ):
        lines.append(f"input_ports = {format_value(input_ports)}")

    meta = doc.get("meta")
    if isinstance(meta, Mapping) and meta:
        _emit_table(lines, ("meta",), meta, expand_nested=False)

    params = doc.get("params")
    if isinstance(params, Mapping) and params:
        _emit_table(lines, ("params",), params, expand_nested=True)

    presets = doc.get("presets")
    if isinstance(presets, Mapping) and presets:
        _emit_table(lines, ("presets",), presets, expand_nested=True)

    inspection = doc.get("inspection")
    if isinstance(inspection, Mapping) and inspection:
        _emit_table(lines, ("inspection",), inspection, expand_nested=False)

    subgraphs = doc.get("subgraphs")
    if isinstance(subgraphs, Mapping):
        for sg_name, sg_def in subgraphs.items():
            if not isinstance(sg_def, Mapping):
                continue
            sg_header = ("subgraphs", str(sg_name))
            if lines and lines[-1] != "":
                lines.append("")
            lines.append("[" + ".".join(format_key(p) for p in sg_header) + "]")
            for k in ("input_ports", "params", "inspection"):
                val = sg_def.get(k)
                if val is not None and (not isinstance(val, Mapping) or val):
                    lines.append(f"{format_key(k)} = {format_value(val)}")
            nested_sgs = sg_def.get("subgraphs")
            if isinstance(nested_sgs, Mapping) and nested_sgs:
                _emit_table(lines, sg_header + ("subgraphs",), nested_sgs, expand_nested=True)
            sg_nodes = sg_def.get("nodes")
            if isinstance(sg_nodes, Mapping):
                for node_name, node_def in sg_nodes.items():
                    if isinstance(node_def, Mapping):
                        _emit_table(
                            lines,
                            sg_header + ("nodes", str(node_name)),
                            node_def,
                            expand_nested=False,
                        )
            sg_out = sg_def.get("output")
            if isinstance(sg_out, Mapping):
                _emit_table(lines, sg_header + ("output",), sg_out, expand_nested=False)

    nodes = doc.get("nodes")
    if isinstance(nodes, Mapping):
        if not nodes:
            if lines and lines[-1] != "":
                lines.append("")
            lines.append("[nodes]")
        else:
            for node_name, node_def in nodes.items():
                if isinstance(node_def, Mapping):
                    _emit_table(lines, ("nodes", str(node_name)), node_def, expand_nested=False)

    output = doc.get("output")
    if isinstance(output, Mapping) and output:
        out_header = ("output",)
        if lines and lines[-1] != "":
            lines.append("")
        lines.append("[output]")
        for k, v in output.items():
            if v is None or k == "extras":
                continue
            lines.append(f"{format_key(str(k))} = {format_value(v)}")
        extras = output.get("extras")
        if isinstance(extras, Mapping) and extras:
            _emit_table(lines, out_header + ("extras",), extras, expand_nested=False)

    return ("\n".join(lines) + "\n") if lines else ""
