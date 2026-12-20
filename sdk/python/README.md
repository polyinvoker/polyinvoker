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
    assert_grounded,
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
    assertions=[*default_solid_assertions(), assert_grounded(0.0005), assert_no_floating(), assert_no_intersections()],
)

# Recommended for iterative editing, multi-node inspection, and parameter sweeps:
# persistent stdio MCP client with sub-millisecond in-memory DAG & GeoReport caching
with McpClient(root=".") as mcp:
    mcp.eval_graph(g, compact_report=True, render_path="part.png", views="orbit6", overwrite=True)
    sweeps = mcp.verify_sweeps([{"width": 0.16}, {"width": 0.24}], inspection_profile="mechanical")
    mcp.checkpoint("v1")
    mcp.set_params({"width": 0.24}, rollback_on_failure=True)
    mcp.export_asset("part_wide.glb", verify_roundtrip=True, overwrite=True)

# One-shot stateless CLI runner (auto-detects `polyi` on PATH, POLYINVOKER_BIN, or repo target/)
polyi = PolyInvoker()
report = polyi.eval(g, out="part.glb", verify_export=True)
validation = polyi.validate("part.glb", profile="mechanical", detect_intersections=True, strict=True)
```

Or install in editable mode:

```bash
pip install -e sdk/python
```

## Components

- `polyinvoker.graph`: `Graph` (with `.output` & `.assertions` properties), `Subgraph`, `NodeRef` (all 55 operators including `surface_sample`, `segment_regions`, `extract_curves`, `orient_frame`, `offset_curve`, `for_each`, `import_obj`, multi-input hole-punched `extrude`, CAD builders `perforated_plate`, `stadium`, `cylinder(axis=...)`, `link_between`, `beam_between`, fluent `.align_ground()` / `.center_origin()` / `.fix_winding()`, and `+`/`|`/`-`/`&` composition), `Inspection`, `OutputSpec`, assertion helpers.
- `polyinvoker.expr`: `ParamRef`, `EvalExpr`, `InputPortRef`, arithmetic overloads compiling to `"$param"` / `"$eval(...)"`, and math/trig/vector helpers (`expr_int`, `expr_sin`, `expr_cos`, `expr_tan`, `expr_asin`, `expr_acos`, `expr_atan2`, `expr_degrees`, `expr_radians`, `expr_distance`, `expr_length`, `expr_dot`, `expr_cross`, `expr_clamp`, `expr_pow`, ...).
- `polyinvoker.toml_writer`: Pure-stdlib canonical TOML serializer emitting `[params]`, `[inspection]`, `[subgraphs.*]`, `[nodes.*]`, `[output]`.
- `polyinvoker.client`: `PolyInvoker` CLI wrapper (`eval`, `inspect`, `diff`, `kit_info`, `kit_verify`, single-file & batch `validate`, `render`, `schema_list`, `schema_operator`, and `session(root=...)`) and `McpClient` persistent stdio JSON-RPC client covering all 12 MCP tools (including `compare_nodes`, `find_first_regression`, `verify_kit`, positional `inspect_node(node_ref)`, `eval_graph(..., allow_failed_assertions=True)`, and structured assertion/roundtrip diagnostics in `McpToolError`).

## Tests & Examples

```bash
python3 -m unittest discover -s sdk/python/tests -v
python3 sdk/python/examples/mechanical_flange.py
python3 sdk/python/examples/modular_lantern.py
```
