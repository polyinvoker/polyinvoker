# PolyInvoker v0.5.0 — 5-Stage Geometry-Driven Adaptability Benchmark Report

> **Core Generator**: `benchmarks/geometry_driven_v05/vent_panel_core.toml` (**0.0% core generator rewrite across all 5 stages**; Stage 4 uses a thin 30-line `extract_curves` + `for_each` facet adapter)
> **Inspection Policy**: `profile = "mechanical"` (`0.5 mm` contact tolerance), `detect_intersections = true`, `--strict`
> **Anti-Cheat Checks**: Full vertex + dense edge-midpoint 2D containment on **100%** of cases (including all 100/100 Stage 5 variants), plus Stage 4 per-panel bezel bottom-face coplanarity across all bottom vertices (`<= 0.50 mm`, zero unmatched components).
> **Overall Result**: **PASS — 119/119 (100.0%)**

## Summary Scorecard

| Stage | Description | Pass Rate | Key Anti-Cheat & Performance Metrics |
| --- | --- | :---: | --- |
| **Stage 1** | Standard rectangular panel (`0.60m × 0.40m`) | 100% (1/1) | Overhang `0.0 mm`, `2.38 ms` |
| **Stage 2** | Extreme parameter sweeps (`+80% W / -30% H`, `4:1`, `1:2.5`) | 100.0% (6/6) | Adaptive louver/rib/bolt scaling verified: `True` |
| **Stage 3** | Topology mutations + off-origin + 3.2m large + narrow blanking | 100.0% (8/8) | **0.0% core rewrite**, max dense overhang `0.0005 mm` |
| **Stage 4** | 4 unseen external `.glb` hulls (incl. off-origin rotated concave L-bunker) | 100.0% (4/4) | Max bezel base gap `0.0012 mm` (`<= 0.5 mm`), max overhang `0.0 mm` |
| **Stage 5** | 100-variant batch (persistent MCP, cold per-variant DAG) | 100.0% (100/100) | Mean `4.89 ms`, P95 `8.16 ms`, 100/100 checked overhang `0.0005 mm` |
| **Stage 5b** | Genuine Warm-DAG cache reuse (fixed L-notch + downstream edits) | 100.0% (10/10 exact hits) | Cold `3.74 ms` → partial upstream hit `2.33 ms` → exact cache hit `0.93 ms` |

## Stage 4 External `.glb` Hull Audit

| Hull Fixture | Mounted Panels | Unmatched | Floating | Intersections | Max Bezel Base Gap (mm) | Max Planar Overhang (mm) | Eval Time (ms) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `hull_01_beveled_pod` | 4 | 0 | 0 | 0 | 0.0005 | 0.0 | 30.79 | PASS |
| `hull_02_hex_turret` | 6 | 0 | 0 | 0 | 0.0007 | 0.0 | 38.77 | PASS |
| `hull_03_nacelle_chassis` | 4 | 0 | 0 | 0 | 0.0003 | 0.0 | 30.01 | PASS |
| `hull_04_offorigin_l_bunker` | 6 | 0 | 0 | 0 | 0.0012 | 0.0 | 44.88 | PASS |

## Stage 5 Batch Breakdown by Input Topology

| Topology | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| `hexagon` | 20 | 20 | 100.0% |
| `l_notch` | 20 | 20 | 100.0% |
| `octagon` | 15 | 15 | 100.0% |
| `rect` | 25 | 25 | 100.0% |
| `trapezoid` | 20 | 20 | 100.0% |
