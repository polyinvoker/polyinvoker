# PolyInvoker Spatial Inspector

Headless, deterministic, scale-aware 3D geometry QA for **any** `.glb`, `.gltf`, `.obj`, or PolyInvoker Graph IR (`.toml` / `.json`) — whether authored in Blender, Python (`trimesh` / `manifold3d`), CAD, AI mesh generators, or PolyInvoker itself.

## 30-Second Quickstart (Zero Install via `npx`)

```bash
# Validate a single external mesh with scale-aware tolerances + intersection detection + anomaly close-up
npx -y polyinvoker@0.3.0 validate part.glb \
  --profile auto \
  --detect-intersections \
  --strict \
  --auto-focus anomaly.png

# Batch-validate an entire asset folder and emit a GitHub-Flavored Markdown summary table
npx -y polyinvoker@0.3.0 validate assets/ \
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
| `auto` (recommended) | Derived from asset AABB diagonal | adaptive | adaptive | adaptive |
| `standard` | Furniture, game props (`0.3m–3m`) | `10 mm` | `20 mm` | `1e-9 m²` |
| `architectural` | Buildings, terrain, rooms (`> 3m`) | `20 mm` | `30 mm` | `1e-8 m²` |
| `mechanical` | Precision hardware (`30–300 mm`) | `0.5 mm` | `0.5 mm` | `1e-12 m²` |
| `miniature` | Watchmaking, micro parts (`< 30 mm`) | `0.1 mm` | `0.1 mm` | `1e-14 m²` |

## What Spatial Inspector Checks

- **Errors (`passed = false`)**: `has_nan`, `non_manifold_edges`, `non_manifold_vertices`, `degenerate_faces`, failed custom assertions.
- **Warnings (`strict_passed = false`)**:
  - `floating_component`: disconnected shells hovering beyond `contact_tolerance` / `ground_tolerance` (with localized `suggested_focus_bounds`).
  - `component_intersection`: BVH-accelerated interior edge-triangle penetrations between separate components while ignoring flush surface contact (`intersections_truncated: true` if > 64 pairs exist).
  - `open_boundary`: non-watertight boundary edges on closed-solid targets.
  - `coplanar_overlapping_faces`: Z-fighting between overlapping coplanar shells.
  - `uv_flipped_faces` / `uv_out_of_bounds`: UV map defects when UVs are present.
- **Hints**: actionable craft diagnostics (`micro_floating_gap`, `unbeveled_sharp_box`, `collapsed_instance_prototype`, etc.).

## Reusable GitHub Action (`action.yml`)

Gate every pull request containing 3D assets directly in GitHub Actions:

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
      - uses: polyinvoker/polyinvoker@v0.3.0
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
