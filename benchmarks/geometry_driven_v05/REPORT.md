# PolyInvoker v0.5.0 — 5-Stage Geometry-Driven Adaptability Benchmark Report

> **Core Generator**: `benchmarks/geometry_driven_v05/vent_panel_core.toml` (**0.0% code rewrite across all 5 stages**)
> **Inspection Policy**: `profile = "mechanical"` (`0.5 mm` contact tolerance), `detect_intersections = true`, `--strict`
> **Overall Result**: **PASS — 115/115 (100.0%)**

## Summary Scorecard

| Stage | Description | Pass Rate | Key Anti-Cheat & Performance Metrics |
| --- | --- | :---: | --- |
| **Stage 1** | Standard rectangular panel (`0.60m × 0.40m`) | 100% (1/1) | Overhang `0.0 mm`, `2.63 ms` |
| **Stage 2** | Extreme parameter sweeps (`+80% W / -30% H`, `4:1`, `1:2.5`) | 100.0% (6/6) | Adaptive louver/rib/bolt scaling verified: `True` |
| **Stage 3** | Topology mutations (Trapezoid, Reg/Irreg Hex, Concave L-Notch, Octagon) | 100.0% (5/5) | **0.0% core rewrite**, max planar overhang `0.0005 mm` |
| **Stage 4** | 3 unseen external `.glb` hulls (`segment_regions` + `for_each`) | 100.0% (3/3) | Max normal seating gap `0.0005 mm` (`<= 0.5 mm`), max overhang `0.0 mm` |
| **Stage 5** | 100-variant deterministic multi-topology batch (MCP warm DAG) | 100.0% (100/100) | Mean `3.74 ms/variant`, P95 `4.94 ms`, max spot overhang `0.0006 mm` |

## Stage 4 External `.glb` Hull Audit

| Hull Fixture | Mounted Panels | Floating | Intersections | Max Seating Gap (mm) | Max Planar Overhang (mm) | Eval Time (ms) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `hull_01_beveled_pod` | 4 | 0 | 0 | 0.0005 | 0.0 | 25.27 | PASS |
| `hull_02_hex_turret` | 6 | 0 | 0 | 0.0003 | 0.0 | 37.57 | PASS |
| `hull_03_nacelle_chassis` | 4 | 0 | 0 | 0.0003 | 0.0 | 25.73 | PASS |

## Stage 5 Batch Breakdown by Input Topology

| Topology | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| `hexagon` | 20 | 20 | 100.0% |
| `l_notch` | 20 | 20 | 100.0% |
| `octagon` | 15 | 15 | 100.0% |
| `rect` | 25 | 25 | 100.0% |
| `trapezoid` | 20 | 20 | 100.0% |
