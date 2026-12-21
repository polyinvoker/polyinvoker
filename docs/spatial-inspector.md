# PolyInvoker Spatial Inspector

Headless, deterministic, scale-aware 3D geometry QA for **any** `.glb`, `.gltf`, `.obj`, or PolyInvoker Graph IR (`.toml` / `.json`) — whether authored in Blender, Python (`trimesh` / `manifold3d`), CAD, AI mesh generators, or PolyInvoker itself.

## 30-Second Quickstart (Zero Install via `npx`)

```bash
# Validate a single external mesh with scale-aware tolerances + intersection detection + anomaly close-up
npx -y polyinvoker@latest validate part.glb \
  --profile auto \
  --detect-intersections \
  --strict \
  --auto-focus anomaly.png

# Batch-validate an entire asset folder and emit a GitHub-Flavored Markdown summary table (v0.4+)
npx -y polyinvoker@latest validate assets/ \
  --glob "*.glb" \
  --profile auto \
  --detect-intersections \
  --strict \
  --summary-md validation-summary.md \
  --auto-focus-dir anomalies/
```

Exit codes:
- `0`: All checked assets passed (`passed == true`, or `strict_passed == true` when `--strict` is set).
- `2`: One or more assets failed QA checks (structured JSON report is still written to stdout).
- `1`: CLI usage or I/O error.

## Scale-Aware Inspection Profiles

| Profile | Typical Asset Scale | Contact Tolerance | Ground Tolerance | Min Triangle Area |
| :--- | :--- | ---: | ---: | ---: |
| `auto` (recommended) | Derived from asset AABB diagonal `d` | `clamp(0.002·d, 1e-6, 10 mm)` | `clamp(0.002·d, 1e-6, 5 mm)` | `clamp((1e-5·d)², 1e-15, 5e-10 m²)` |
| `standard` | Furniture, game props (`0.3m–3m`) | `10 mm` (`0.01 m`) | `5 mm` (`0.005 m`) | `5e-10 m²` |
| `architectural` | Buildings, terrain, rooms (`> 3m`) | `10 mm` (`0.01 m`) | `5 mm` (`0.005 m`) | `5e-10 m²` |
| `mechanical` | Precision hardware (`30–300 mm`) | `0.5 mm` (`0.0005 m`) | `0.5 mm` (`0.0005 m`) | `1e-12 m²` |
| `miniature` | Watchmaking, micro parts (`< 30 mm`) | `0.15 mm` (`0.00015 m`) | `0.2 mm` (`0.0002 m`) | `1e-13 m²` |

Any tolerance can also be overridden explicitly via `--contact-tolerance`, `--ground-tolerance`, or `--min-triangle-area`.

## What Spatial Inspector Checks

- **Errors (`passed = false`)**: `empty_geometry`, `nan_coordinates`, `degenerate_faces`, `non_manifold_edges`, `non_manifold_vertices`, `failed_assertion`.
- **Warnings (`strict_passed = false`)**:
  - `floating_component`: disconnected shells hovering beyond `contact_tolerance` / `ground_tolerance` (with localized `suggested_focus_bounds`; BVH-accelerated up to `65,536` components, emitting `assembly_checks_skipped` if ever exceeded rather than passing silently).
  - `component_intersection`: BVH-accelerated interior edge-triangle penetrations between separate components while ignoring flush surface contact (`intersections_truncated` emitted if > 64 unwaived pairs exist; `waived_intersections_truncated` if > 4,096 waived pairs exist).
  - `no_eligible_regions` / `for_each_skipped_pieces`: emitted when an upstream `for_each` matched 0 regions or skipped faulty pieces (`on_error = "skip"`).
  - `open_boundary_edges`: non-watertight boundary edges on closed-solid targets.
  - `uv_flipped_faces`: inverted UV winding when UV attributes are present.
  - `coplanar_overlapping_faces`, `stale_or_inverted_normals`, `collapsed_instance_prototype`: critical craft anomalies promoted to warnings so `--strict` catches them.
- **Hints**: advisory craft diagnostics (`micro_floating_gap` when not already reported as `floating_component`, `unbeveled_sharp_box`, `heavy_instance_prototype`, etc.).
- **Semantic Waivers (`v0.5+`)**: Tag intentionally hovering parts with `@allow_float = 1`, intentionally overlapping stylized clumps with `@allow_intersect = 1`, or **surgically waive specific pairs** via `@allow_intersect_with = "stringers,rails"` (Primitive/Point string attribute) or `[inspection].allow_intersect_pairs = [["posts", "stringers"], ...]` so strict validation still catches unexpected collisions against every other group (waived counts are tracked in `waived_floating_components` / `waived_intersecting_pairs`).
- **Node Diffing & First-Regression Localization (`v0.5+`)**:
  - Compare any two DAG nodes via `polyi diff graph.toml --before panel_extrude --after panel_bevel` (or MCP `compare_nodes`) to get exact element/topology deltas, `lost_groups`, `lost_attributes`, and localized `affected_region` + `suggested_focus_bounds`.
  - Automatically walk DAG ancestors via `polyi inspect graph.toml --find-regression --watch-group top_zone --strict` (or MCP `find_first_regression`) to pinpoint the exact earliest node introducing a defect or dropping a watched semantic group.
  - Assert inter-group contact and non-empty selections directly in `[output].assertions` via `group_count("vent_bezel") > 0`, `group_distance("vent_bezel", "hull_body") <= 0.0005`, `group_contacts("vent_louvers", "vent_bezel") == true`, or `detail.for_each_skipped_count == 0`.

## Reusable GitHub Action (`action.yml`)

Gate every pull request containing 3D assets directly in GitHub Actions (available in v0.4+):

```yaml
name: 3D Asset QA
on: [pull_request]

jobs:
  validate-3d:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 20
      - uses: polyinvoker/polyinvoker@v0.5.0
        with:
          paths: assets/
          glob: "*.glb"
          profile: auto
          strict: "true"
          detect-intersections: "true"
          auto-focus-dir: qa-anomalies
      - if: failure()
        uses: actions/upload-artifact@v4
        with:
          name: 3d-qa-anomalies
          path: |
            qa-anomalies/
            polyinvoker-validation-report.json
```

The action automatically appends the Markdown summary table to `$GITHUB_STEP_SUMMARY` and exposes `passed`, `strict_passed`, `failed_count`, `report_path`, and `summary_path` outputs.
