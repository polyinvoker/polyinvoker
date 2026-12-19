# PolyInvoker Python Graph Builder SDK

Zero-dependency pure-Python SDK (`requires-python >= 3.10`, stdlib only) that treats PolyInvoker TOML/JSON as the underlying compiler IR.

## Quickstart (No Install Required)

```python
import sys
sys.path.insert(0, "sdk/python")

from polyinvoker import (
    Graph,
    Inspection,
    McpClient,
    PolyInvoker,
    assert_no_floating,
    assert_no_intersections,
    default_solid_assertions,
)

g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
w = g.param("width", 0.20)
h = g.param("height", 0.10)

body = (
    g.box([w, h, w], grounded=True, name="body")
    .bevel(width=0.008, segments=2)
    .tag_material("steel")
)
bore = g.cylinder(radius=0.03, height=h + 0.04, segments=32, center=[0.0, h * 0.5, 0.0], name="bore")
part = body - bore  # CSG boolean subtract (`|` union, `&` intersect, `+` merge)

g.set_output(
    part,
    assertions=[*default_solid_assertions(), assert_no_floating(), assert_no_intersections()],
)

# Stateless CLI runner (auto-detects `polyi` on PATH, POLYINVOKER_BIN, or repo target/)
polyi = PolyInvoker()
report = polyi.eval(g, out="part.glb", verify_export=True)
validation = polyi.validate("part.glb", profile="mechanical", detect_intersections=True, strict=True)

# Persistent stdio MCP client with sub-millisecond in-memory DAG caching
with McpClient(root=".") as mcp:
    mcp.eval_graph(g, compact_report=True)
    mcp.checkpoint("v1")
    mcp.set_params({"width": 0.24}, rollback_on_failure=True)
    mcp.export_asset("part_wide.glb", verify_roundtrip=True)
```

Or install in editable mode:

```bash
pip install -e sdk/python
```

## Components

- `polyinvoker.graph`: `Graph`, `Subgraph`, `NodeRef` (all 48 operators, fluent chaining, `+`/`|`/`-`/`&` composition), `Inspection`, `OutputSpec`, assertion helpers.
- `polyinvoker.expr`: `ParamRef`, `EvalExpr`, `InputPortRef`, arithmetic overloads compiling to `"$param"` / `"$eval(...)"`, and expression helpers (`expr_int`, `expr_sin`, `expr_cos`, `expr_clamp`, `expr_pow`, ...).
- `polyinvoker.toml_writer`: Pure-stdlib canonical TOML serializer emitting `[params]`, `[inspection]`, `[subgraphs.*]`, `[nodes.*]`, `[output]`.
- `polyinvoker.client`: `PolyInvoker` CLI wrapper (`eval`, `inspect`, `validate`, `render`, `schema_list`, `schema_operator`) and `McpClient` persistent stdio JSON-RPC client covering all 9 MCP tools.

## Tests & Examples

```bash
python3 -m unittest discover -s sdk/python/tests -v
python3 sdk/python/examples/mechanical_flange.py
python3 sdk/python/examples/modular_lantern.py
```
