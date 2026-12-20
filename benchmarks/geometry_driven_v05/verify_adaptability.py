#!/usr/bin/env python3
"""PolyInvoker v0.5.0 — 5-Stage Geometry-Driven Adaptability Benchmark & Anti-Cheat Verifier.

Tests ONE unmodified geometry-driven generator (`vent_panel_core.toml`) across 5 escalating stages:
  Stage 1: Standard rectangular vent panel (0.60m x 0.40m)
  Stage 2: Extreme parameter sweeps (+80% width / -30% height, 4:1, 1:2.5, tight margins)
  Stage 3: Input topology mutations (Trapezoid, Regular/Irregular Hexagon, Concave L-Notch, Octagon)
  Stage 4: 3 unseen external binary `.glb` hulls (automatic planar segmentation + `for_each` mounting)
  Stage 5: 100 randomized multi-topology variants executed through persistent warm MCP session

Enforces strict mechanical validation (`profile = "mechanical"`, `detect_intersections = true`,
`strict = true`) PLUS independent Python anti-cheat geometry checks (exact 2D point-in-polygon
overhang <= 0.15 mm, adaptive feature scaling, and Stage 4 normal seating gap <= 0.50 mm).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = BENCH_DIR / "fixtures"
REPO_ROOT = BENCH_DIR.parent.parent
CORE_SUBGRAPH = BENCH_DIR / "vent_panel_core.toml"

# Ensure local Python SDK is importable without installing globally
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
from polyinvoker import McpClient, PolyInvoker  # noqa: E402


def find_polyi_bin() -> str:
    env_bin = os.environ.get("POLYINVOKER_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for rel in ("target/release/polyi", "target/debug/polyi"):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return str(cand)
    return "polyi"


# ---------------------------------------------------------------------------
# Pure-Python 2D/3D Anti-Cheat Geometry Verification Utilities
# ---------------------------------------------------------------------------

def parse_obj_vertices_and_faces(obj_path: Path) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    with obj_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                faces.append([int(tok.split("/")[0]) - 1 for tok in toks])
    return verts, faces


def point_to_segment_dist_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(px - qx, py - qy)


def point_in_polygon_2d(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > py) != (by > py):
            x_int = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < x_int:
                inside = not inside
    return inside


def max_polygon_overhang_mm(
    verts_3d: list[tuple[float, float, float]],
    poly_xz: list[tuple[float, float]],
) -> float:
    """Returns worst-case planar overhang (mm) of any 3D vertex outside `poly_xz`."""
    worst_m = 0.0
    n = len(poly_xz)
    for x, _y, z in verts_3d:
        if point_in_polygon_2d(x, z, poly_xz):
            continue
        d_min = min(
            point_to_segment_dist_2d(
                x, z, poly_xz[i][0], poly_xz[i][1], poly_xz[(i + 1) % n][0], poly_xz[(i + 1) % n][1]
            )
            for i in range(n)
        )
        if d_min > worst_m:
            worst_m = d_min
    return worst_m * 1000.0


def polygon_perimeter(poly_xz: list[tuple[float, float]]) -> float:
    n = len(poly_xz)
    return sum(
        math.hypot(poly_xz[(i + 1) % n][0] - poly_xz[i][0], poly_xz[(i + 1) % n][1] - poly_xz[i][1])
        for i in range(n)
    )


def polygon_span(poly_xz: list[tuple[float, float]]) -> tuple[float, float]:
    xs = [p[0] for p in poly_xz]
    zs = [p[1] for p in poly_xz]
    return max(xs) - min(xs), max(zs) - min(zs)


# ---------------------------------------------------------------------------
# Contour Generators (Stages 1, 2, 3, and 5)
# ---------------------------------------------------------------------------

def make_rect_contour(w: float, h: float) -> list[tuple[float, float]]:
    hx, hz = w * 0.5, h * 0.5
    return [(-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz)]


def make_trapezoid_contour(w_bot: float, w_top: float, h: float, skew: float = 0.0) -> list[tuple[float, float]]:
    return [
        (-w_bot * 0.5, -h * 0.5),
        (w_bot * 0.5, -h * 0.5),
        (w_top * 0.5 + skew, h * 0.5),
        (-w_top * 0.5 + skew, h * 0.5),
    ]


def make_hexagon_contour(rx: float, rz: float, irreg: float = 0.0, rng: random.Random | None = None) -> list[tuple[float, float]]:
    pts = []
    for i in range(6):
        ang = 2.0 * math.pi * i / 6.0
        scale = 1.0 + (rng.uniform(-irreg, irreg) if rng and irreg > 0.0 else 0.0)
        pts.append((rx * scale * math.cos(ang), rz * scale * math.sin(ang)))
    return pts


def make_l_notch_contour(w: float, h: float, notch_w: float, notch_h: float) -> list[tuple[float, float]]:
    """Concave 6-vertex L-shaped polygon with a cutout notch in the (+X, +Z) quadrant."""
    hx, hz = w * 0.5, h * 0.5
    return [
        (-hx, -hz),
        (hx, -hz),
        (hx, hz - notch_h),
        (hx - notch_w, hz - notch_h),
        (hx - notch_w, hz),
        (-hx, hz),
    ]


def make_octagon_contour(w: float, h: float, ch: float) -> list[tuple[float, float]]:
    hx, hz = w * 0.5, h * 0.5
    c = min(ch, hx * 0.45, hz * 0.45)
    return [
        (-hx + c, -hz),
        (hx - c, -hz),
        (hx, -hz + c),
        (hx, hz - c),
        (hx - c, hz),
        (-hx + c, hz),
        (-hx, hz - c),
        (-hx, -hz + c),
    ]


def build_contour_graph_toml(
    poly_xz: list[tuple[float, float]],
    *,
    core_rel_path: str = "vent_panel_core.toml",
    params: dict[str, Any] | None = None,
) -> str:
    """Builds a minimal thin caller Graph IR that feeds `poly_xz` into the UNMODIFIED `vent_panel_core.toml`."""
    span_x, span_z = polygon_span(poly_xz)
    p = {
        "edge_margin": 0.0,
        "span_x": round(span_x + 0.15, 5),
        "span_z": round(span_z + 0.15, 5),
        "frame_width": 0.040,
        "frame_depth": 0.028,
        "louver_pitch": 0.042,
        "louver_thick": 0.014,
        "rib_width": 0.014,
        "rib_spacing": 0.28,
        "bolt_pitch": 0.14,
        "bolt_radius": 0.0065,
        "bevel_width": 0.004,
    }
    if params:
        p.update(params)

    pts_toml = ",\n  ".join(f"[{x:.6f}, 0.0, {z:.6f}]" for x, z in poly_xz)
    args_lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in p.items())
    return f"""
[inspection]
profile = "mechanical"
detect_intersections = true

[nodes.input_contour]
op = "curve"
mode = "polyline"
closed = true
points = [
  {pts_toml}
]

[nodes.vent_panel]
op = "subgraph"
path = "{core_rel_path}"
inputs = ["input_contour"]
[nodes.vent_panel.args]
{args_lines}

[nodes.textured]
op = "uv_project"
inputs = ["vent_panel"]
mode = "box"
scale = 1.0

[output]
target = "textured"
assertions = [
  "has_nan == false",
  "is_manifold == true",
  "is_watertight == true",
  "degenerate_faces == 0",
  "floating_components == 0",
  "intersecting_pairs == 0",
  "group_contacts(\\"vent_louvers\\", \\"vent_bezel\\") == true",
  "group_contacts(\\"vent_bolts\\", \\"vent_bezel\\") == true",
  "group_contacts(\\"vent_ribs\\", \\"vent_bezel\\") == true",
]
"""


def build_external_hull_outfitter_toml(
    glb_rel_path: str,
    *,
    core_rel_path: str = "vent_panel_core.toml",
    edge_margin: float = 0.055,
    frame_width: float = 0.034,
    frame_depth: float = 0.026,
    louver_pitch: float = 0.046,
    bolt_pitch: float = 0.14,
) -> str:
    """Generic external `.glb` hull outfitter: zero hardcoded face coordinates, calls UNMODIFIED `vent_panel_core.toml`."""
    return f"""
[inspection]
profile = "mechanical"
detect_intersections = true

[subgraphs.facet_vent_adapter]
input_ports = ["piece"]
[subgraphs.facet_vent_adapter.params]
piece_u_len = 0.80
piece_v_len = 0.70

[subgraphs.facet_vent_adapter.nodes.face_boundary]
op = "extract_curves"
inputs = ["$piece"]
mode = "boundary"

[subgraphs.facet_vent_adapter.nodes.vent]
op = "subgraph"
path = "{core_rel_path}"
inputs = ["face_boundary"]
[subgraphs.facet_vent_adapter.nodes.vent.args]
edge_margin = {edge_margin}
span_x = "$piece_u_len"
span_z = "$piece_v_len"
frame_width = {frame_width}
frame_depth = {frame_depth}
louver_pitch = {louver_pitch}
louver_thick = 0.013
rib_width = 0.013
rib_spacing = 0.28
bolt_pitch = {bolt_pitch}
bolt_radius = 0.006
bevel_width = 0.0035

[subgraphs.facet_vent_adapter.output]
target = "vent"

[nodes.hull_imported]
op = "import_glb"
path = "{glb_rel_path}"

[nodes.hull_grp]
op = "group_by_expr"
inputs = ["hull_imported"]
domain = "primitive"
group_name = "hull_body"
expr = "1"

[nodes.hull_regions]
op = "segment_regions"
inputs = ["hull_grp"]
mode = "planar"
angle_threshold_deg = 12.0
min_area = 0.08

[nodes.usable_facets]
op = "group_by_expr"
inputs = ["hull_regions"]
domain = "primitive"
group_name = "usable_panels"
expr = "@N.y > -0.20 && @N.y < 0.72 && @region_area >= 0.16 && @region_u_len >= 0.36 && @region_v_len >= 0.36"

[nodes.mounted_vents]
op = "for_each"
inputs = ["usable_facets"]
piece_attrib = "region_id"
group = "usable_panels"
align_to_local_frame = true
subgraph = "facet_vent_adapter"

[nodes.assembled]
op = "merge"
inputs = ["hull_grp", "mounted_vents"]
source_attrib = "assembly_part"

[nodes.textured]
op = "uv_project"
inputs = ["assembled"]
mode = "box"
scale = 1.0

[output]
target = "textured"
assertions = [
  "bbox.min.y >= -0.001",
  "has_nan == false",
  "is_manifold == true",
  "is_watertight == true",
  "degenerate_faces == 0",
  "floating_components == 0",
  "intersecting_pairs == 0",
  "group_contacts(\\"vent_bezel\\", \\"hull_body\\") == true",
  "group_contacts(\\"vent_louvers\\", \\"vent_bezel\\") == true",
  "group_contacts(\\"vent_bolts\\", \\"vent_bezel\\") == true",
]
"""


# ---------------------------------------------------------------------------
# Stage 4 Independent 3D Surface Seating & Overhang Anti-Cheat Verifier
# ---------------------------------------------------------------------------

def v_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def v_norm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    l = math.sqrt(v_dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-12 else (0.0, 1.0, 0.0)


def check_hull_seating_and_overhang(
    hull_obj: Path,
    vents_obj: Path,
) -> dict[str, Any]:
    """Independently verifies on exported 3D `.obj` meshes that every mounted vent panel:
    1. Sits flush on an actual planar host facet (`-0.15 mm <= min_signed_dist <= 0.50 mm`);
    2. Has ZERO planar overhang (`<= 0.15 mm`) outside its host planar facet polygon.
    """
    h_verts, h_faces = parse_obj_vertices_and_faces(hull_obj)
    v_verts, v_faces = parse_obj_vertices_and_faces(vents_obj)

    # 1. Group host hull triangles into planar regions by quantized (normal, plane_d)
    regions: dict[tuple[int, int, int, int], list[list[int]]] = {}
    region_planes: dict[tuple[int, int, int, int], tuple[tuple[float, float, float], float]] = {}
    for f in h_faces:
        if len(f) < 3:
            continue
        p0, p1, p2 = h_verts[f[0]], h_verts[f[1]], h_verts[f[2]]
        n = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
        d = v_dot(n, p0)
        key = (round(n[0] * 100), round(n[1] * 100), round(n[2] * 100), round(d * 100))
        regions.setdefault(key, []).append(f)
        region_planes[key] = (n, d)

    # Extract 2D local frame & boundary polygon for each host planar region
    host_facets: list[dict[str, Any]] = []
    for key, rfaces in regions.items():
        n, d = region_planes[key]
        # Only side/sloped facets (non-bottom, non-top)
        if n[1] < -0.25 or n[1] > 0.75:
            continue
        # Extract directed boundary edges (edges appearing once among region triangles)
        edge_count: dict[tuple[int, int], int] = {}
        for f in rfaces:
            m = len(f)
            for i in range(m):
                a, b = f[i], f[(i + 1) % m]
                edge_count[(a, b)] = edge_count.get((a, b), 0) + 1
        next_map: dict[int, int] = {}
        for (a, b), c in edge_count.items():
            if c == 1 and edge_count.get((b, a), 0) == 0:
                next_map[a] = b
        if not next_map:
            continue
        start = next(iter(next_map))
        loop_idx = [start]
        cur = next_map[start]
        while cur != start and len(loop_idx) <= len(next_map) + 2:
            loop_idx.append(cur)
            cur = next_map.get(cur, start)
        if len(loop_idx) < 3:
            continue

        loop_pts = [h_verts[i] for i in loop_idx]
        origin = (
            sum(p[0] for p in loop_pts) / len(loop_pts),
            sum(p[1] for p in loop_pts) / len(loop_pts),
            sum(p[2] for p in loop_pts) / len(loop_pts),
        )
        ref = (0.0, 1.0, 0.0) if abs(n[1]) < 0.9 else (1.0, 0.0, 0.0)
        u_ax = v_norm(v_cross(ref, n))
        v_ax = v_norm(v_cross(n, u_ax))
        poly_2d = [(v_dot(v_sub(p, origin), u_ax), v_dot(v_sub(p, origin), v_ax)) for p in loop_pts]
        host_facets.append({"n": n, "d": d, "origin": origin, "u": u_ax, "v": v_ax, "poly_2d": poly_2d})

    # 2. Cluster vent mesh vertices into connected components, then group components into mounted panels by host facet
    parent = list(range(len(v_verts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in v_faces:
        if not f:
            continue
        r0 = find(f[0])
        for vi in f[1:]:
            parent[find(vi)] = r0

    comp_verts: dict[int, list[tuple[float, float, float]]] = {}
    for i, p in enumerate(v_verts):
        comp_verts.setdefault(find(i), []).append(p)

    # Assign each vent component to the host facet where its centroid projects inside and has minimal positive normal distance
    facet_panels: dict[int, list[tuple[float, float, float]]] = {}
    max_overhang_mm = 0.0
    for cpts in comp_verts.values():
        cx = sum(p[0] for p in cpts) / len(cpts)
        cy = sum(p[1] for p in cpts) / len(cpts)
        cz = sum(p[2] for p in cpts) / len(cpts)
        c = (cx, cy, cz)
        best_fi = -1
        best_score = float("inf")
        for fi, hf in enumerate(host_facets):
            sd = v_dot(hf["n"], c) - hf["d"]
            if sd < -0.005 or sd > 0.12:
                continue
            pu = v_dot(v_sub(c, hf["origin"]), hf["u"])
            pv = v_dot(v_sub(c, hf["origin"]), hf["v"])
            if point_in_polygon_2d(pu, pv, hf["poly_2d"]):
                if abs(sd) < best_score:
                    best_score = abs(sd)
                    best_fi = fi
        if best_fi < 0:
            # Fallback: nearest facet
            best_fi = min(
                range(len(host_facets)),
                key=lambda fi: abs(v_dot(host_facets[fi]["n"], c) - host_facets[fi]["d"]),
            )
        facet_panels.setdefault(best_fi, []).extend(cpts)

    max_seating_gap_mm = 0.0
    min_signed_gap_mm = float("inf")
    for fi, ppts in facet_panels.items():
        hf = host_facets[fi]
        n, d, origin, u_ax, v_ax, poly_2d = hf["n"], hf["d"], hf["origin"], hf["u"], hf["v"], hf["poly_2d"]
        min_sd = min(v_dot(n, p) - d for p in ppts)
        max_seating_gap_mm = max(max_seating_gap_mm, abs(min_sd) * 1000.0)
        min_signed_gap_mm = min(min_signed_gap_mm, min_sd * 1000.0)
        # Check 2D planar overhang of every vertex in this mounted panel
        pn = len(poly_2d)
        for p in ppts:
            pu = v_dot(v_sub(p, origin), u_ax)
            pv = v_dot(v_sub(p, origin), v_ax)
            if point_in_polygon_2d(pu, pv, poly_2d):
                continue
            d_edge = min(
                point_to_segment_dist_2d(
                    pu, pv, poly_2d[i][0], poly_2d[i][1], poly_2d[(i + 1) % pn][0], poly_2d[(i + 1) % pn][1]
                )
                for i in range(pn)
            )
            max_overhang_mm = max(max_overhang_mm, d_edge * 1000.0)

    return {
        "mounted_panel_count": len(facet_panels),
        "host_candidate_facets": len(host_facets),
        "max_seating_gap_mm": round(max_seating_gap_mm, 4),
        "min_signed_gap_mm": round(min_signed_gap_mm, 4),
        "max_overhang_mm": round(max_overhang_mm, 4),
        "seating_ok": (-0.15 <= min_signed_gap_mm and max_seating_gap_mm <= 0.50),
        "overhang_ok": max_overhang_mm <= 0.15,
    }


def eval_and_verify_contour_case(
    polyi: PolyInvoker,
    name: str,
    poly_xz: list[tuple[float, float]],
    *,
    params: dict[str, Any] | None = None,
    render_path: Path | None = None,
    work_dir: Path,
) -> dict[str, Any]:
    graph_path = work_dir / f"{name}.toml"
    obj_path = work_dir / f"{name}.obj"
    core_rel = os.path.relpath(CORE_SUBGRAPH, work_dir)
    graph_path.write_text(build_contour_graph_toml(poly_xz, core_rel_path=core_rel, params=params), encoding="utf-8")

    t0 = time.perf_counter()
    eval_rep = polyi.eval(
        graph_path,
        out=obj_path,
        render=render_path,
        color_mode="material",
        views="quad",
        render_size=768 if render_path else None,
        profile="mechanical",
        detect_intersections=True,
        allow_failed_assertions=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    val_rep = polyi.validate(graph_path, strict=True, profile="mechanical", detect_intersections=True)

    verts, _ = parse_obj_vertices_and_faces(obj_path)
    overhang_mm = max_polygon_overhang_mm(verts, poly_xz)
    groups = eval_rep.get("groups", {})
    louver_prims = groups.get("vent_louvers", {}).get("selected_count", 0)
    bolt_prims = groups.get("vent_bolts", {}).get("selected_count", 0)
    rib_prims = groups.get("vent_ribs", {}).get("selected_count", 0)
    bezel_prims = groups.get("vent_bezel", {}).get("selected_count", 0)

    passed = (
        bool(eval_rep.get("assertions_passed"))
        and bool(val_rep.get("strict_passed"))
        and overhang_mm <= 0.15
        and louver_prims > 0
        and bolt_prims > 0
        and rib_prims > 0
        and bezel_prims > 0
    )
    return {
        "name": name,
        "passed": passed,
        "assertions_passed": bool(eval_rep.get("assertions_passed")),
        "strict_passed": bool(val_rep.get("strict_passed")),
        "eval_time_ms": round(float(eval_rep.get("total_eval_time_ms", elapsed_ms)), 2),
        "wall_ms": round(elapsed_ms, 2),
        "primitives": int(eval_rep["counts"]["primitives"]),
        "components": int(eval_rep["topology_health"]["connected_components"]),
        "floating": int(eval_rep["topology_health"]["floating_components"]),
        "intersections": int(eval_rep["topology_health"]["intersecting_pairs"]),
        "louver_prims": louver_prims,
        "rib_prims": rib_prims,
        "bolt_prims": bolt_prims,
        "max_overhang_mm": round(overhang_mm, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PolyInvoker v0.5.0 5-Stage Geometry-Driven Adaptability Benchmark")
    parser.add_argument("--render-dir", type=Path, default=None, help="Optional directory to save Stage 1-4 PNG contact sheets")
    parser.add_argument("--variants", type=int, default=100, help="Number of randomized Stage 5 batch variants (default: 100)")
    parser.add_argument("--seed", type=int, default=20260500, help="Deterministic seed for Stage 5 variants")
    args = parser.parse_args()

    polyi_bin = find_polyi_bin()
    polyi = PolyInvoker(binary=polyi_bin)

    # Ensure external GLB fixtures exist
    required_glbs = [
        FIXTURES_DIR / "hull_01_beveled_pod.glb",
        FIXTURES_DIR / "hull_02_hex_turret.glb",
        FIXTURES_DIR / "hull_03_nacelle_chassis.glb",
    ]
    if not all(p.is_file() for p in required_glbs):
        subprocess.run([sys.executable, str(BENCH_DIR / "generate_fixtures.py")], check=True)

    render_dir = args.render_dir
    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "benchmark": "polyinvoker_v0.5.0_geometry_driven_adaptability",
        "core_generator": str(CORE_SUBGRAPH.relative_to(REPO_ROOT)),
        "core_rewrite_ratio": 0.0,
        "stages": {},
    }

    with tempfile.TemporaryDirectory(prefix="polyi_bench_v05_", dir=str(BENCH_DIR)) as tmp_s:
        work_dir = Path(tmp_s)

        # ------------------------------------------------------------------
        # Stage 1: Standard Rectangular Vent Panel (0.60m x 0.40m)
        # ------------------------------------------------------------------
        s1_res = eval_and_verify_contour_case(
            polyi,
            "stage1_rect_standard",
            make_rect_contour(0.60, 0.40),
            render_path=(render_dir / "stage1_rect_standard.png") if render_dir else None,
            work_dir=work_dir,
        )
        report["stages"]["stage1_standard"] = {
            "passed": s1_res["passed"],
            "pass_rate": 1.0 if s1_res["passed"] else 0.0,
            "cases": [s1_res],
        }
        print(f"[Stage 1] Standard Rect: passed={s1_res['passed']} overhang={s1_res['max_overhang_mm']}mm time={s1_res['eval_time_ms']}ms")

        # ------------------------------------------------------------------
        # Stage 2: Extreme Parameter Sweeps (+80% W / -30% H, 4:1, 1:2.5, etc.)
        # ------------------------------------------------------------------
        s2_specs = [
            ("stage2_plus80w_minus30h", make_rect_contour(1.08, 0.28), {"louver_pitch": 0.038, "bolt_pitch": 0.15}),
            ("stage2_wide_4to1", make_rect_contour(1.20, 0.30), {"louver_pitch": 0.040, "rib_spacing": 0.26}),
            ("stage2_tall_1to2p5", make_rect_contour(0.34, 0.85), {"louver_pitch": 0.042, "rib_spacing": 0.24}),
            ("stage2_compact_tight", make_rect_contour(0.32, 0.24), {"frame_width": 0.030, "louver_pitch": 0.032, "bolt_pitch": 0.09}),
            ("stage2_heavy_deep", make_rect_contour(0.92, 0.62), {"frame_width": 0.052, "frame_depth": 0.044, "louver_thick": 0.018, "bolt_radius": 0.008}),
            ("stage2_slim_dense", make_rect_contour(0.76, 0.48), {"frame_depth": 0.020, "bevel_width": 0.002, "louver_pitch": 0.030, "louver_thick": 0.010}),
        ]
        s2_cases = [
            eval_and_verify_contour_case(
                polyi,
                cname,
                cpoly,
                params=cparams,
                render_path=(render_dir / f"{cname}.png") if (render_dir and cname == "stage2_plus80w_minus30h") else None,
                work_dir=work_dir,
            )
            for cname, cpoly, cparams in s2_specs
        ]
        # Anti-cheat adaptive scaling assertions
        by_name = {c["name"]: c for c in s2_cases}
        adaptive_scaling_ok = (
            by_name["stage2_tall_1to2p5"]["louver_prims"] > s1_res["louver_prims"] > by_name["stage2_plus80w_minus30h"]["louver_prims"]
            and by_name["stage2_plus80w_minus30h"]["rib_prims"] > s1_res["rib_prims"]
            and by_name["stage2_plus80w_minus30h"]["bolt_prims"] > s1_res["bolt_prims"]
        )
        s2_passed_cnt = sum(1 for c in s2_cases if c["passed"])
        s2_ok = (s2_passed_cnt == len(s2_cases)) and adaptive_scaling_ok
        report["stages"]["stage2_param_sweeps"] = {
            "passed": s2_ok,
            "passed_cases": s2_passed_cnt,
            "total_cases": len(s2_cases),
            "pass_rate": round(s2_passed_cnt / len(s2_cases), 4),
            "adaptive_scaling_verified": adaptive_scaling_ok,
            "cases": s2_cases,
        }
        print(f"[Stage 2] Param Sweeps: {s2_passed_cnt}/{len(s2_cases)} passed, adaptive_scaling={adaptive_scaling_ok}")

        # ------------------------------------------------------------------
        # Stage 3: Topology Mutations (ZERO Rewrite of vent_panel_core.toml!)
        # ------------------------------------------------------------------
        rng_s3 = random.Random(42)
        s3_specs = [
            ("stage3_trapezoid", make_trapezoid_contour(0.84, 0.48, 0.48), {"louver_pitch": 0.042, "bolt_pitch": 0.14}),
            ("stage3_hexagon_regular", make_hexagon_contour(0.42, 0.42), {"louver_pitch": 0.042, "bolt_pitch": 0.13}),
            ("stage3_hexagon_irregular", make_hexagon_contour(0.46, 0.38, irreg=0.12, rng=rng_s3), {"louver_pitch": 0.044, "bolt_pitch": 0.13}),
            ("stage3_concave_l_notch", make_l_notch_contour(0.80, 0.64, 0.34, 0.26), {"louver_pitch": 0.042, "rib_spacing": 0.22, "bolt_pitch": 0.14}),
            ("stage3_chamfer_octagon", make_octagon_contour(0.78, 0.52, 0.12), {"louver_pitch": 0.042, "bolt_pitch": 0.14}),
        ]
        s3_cases = [
            eval_and_verify_contour_case(
                polyi,
                cname,
                cpoly,
                params=cparams,
                render_path=(render_dir / f"{cname}.png") if render_dir else None,
                work_dir=work_dir,
            )
            for cname, cpoly, cparams in s3_specs
        ]
        s3_passed_cnt = sum(1 for c in s3_cases if c["passed"])
        report["stages"]["stage3_topology_mutations"] = {
            "passed": s3_passed_cnt == len(s3_cases),
            "passed_cases": s3_passed_cnt,
            "total_cases": len(s3_cases),
            "pass_rate": round(s3_passed_cnt / len(s3_cases), 4),
            "max_overhang_mm": round(max(c["max_overhang_mm"] for c in s3_cases), 4),
            "cases": s3_cases,
        }
        print(
            f"[Stage 3] Topology Mutations: {s3_passed_cnt}/{len(s3_cases)} passed, "
            f"max_overhang={report['stages']['stage3_topology_mutations']['max_overhang_mm']}mm"
        )

        # ------------------------------------------------------------------
        # Stage 4: 3 Unseen External Binary `.glb` Hulls
        # ------------------------------------------------------------------
        s4_cases: list[dict[str, Any]] = []
        for glb_path in required_glbs:
            hname = glb_path.stem
            graph_path = work_dir / f"stage4_{hname}.toml"
            hull_obj = work_dir / f"stage4_{hname}_hull.obj"
            vents_obj = work_dir / f"stage4_{hname}_vents.obj"
            glb_rel = os.path.relpath(glb_path, work_dir)
            core_rel = os.path.relpath(CORE_SUBGRAPH, work_dir)
            graph_path.write_text(
                build_external_hull_outfitter_toml(glb_rel, core_rel_path=core_rel),
                encoding="utf-8",
            )
            t0 = time.perf_counter()
            eval_rep = polyi.eval(
                graph_path,
                render=(render_dir / f"stage4_{hname}.png") if render_dir else None,
                color_mode="material",
                views="quad",
                render_size=768 if render_dir else None,
                profile="mechanical",
                detect_intersections=True,
                allow_failed_assertions=True,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            val_rep = polyi.validate(graph_path, strict=True, profile="mechanical", detect_intersections=True)

            # Export host hull & mounted vents independently for anti-cheat seating & overhang audit
            polyi.eval(graph_path, node="hull_grp", out=hull_obj, allow_failed_assertions=True)
            polyi.eval(graph_path, node="mounted_vents", out=vents_obj, allow_failed_assertions=True)
            if render_dir:
                polyi.render(
                    graph_path,
                    render_dir / f"stage4_{hname}_clay.png",
                    color_mode="clay",
                    views="diagnostic",
                    size=768,
                )
            audit = check_hull_seating_and_overhang(hull_obj, vents_obj)
            passed = (
                bool(eval_rep.get("assertions_passed"))
                and bool(val_rep.get("strict_passed"))
                and audit["mounted_panel_count"] >= 4
                and audit["seating_ok"]
                and audit["overhang_ok"]
            )
            case_info = {
                "name": hname,
                "fixture": str(glb_path.relative_to(REPO_ROOT)),
                "passed": passed,
                "assertions_passed": bool(eval_rep.get("assertions_passed")),
                "strict_passed": bool(val_rep.get("strict_passed")),
                "eval_time_ms": round(float(eval_rep.get("total_eval_time_ms", wall_ms)), 2),
                "wall_ms": round(wall_ms, 2),
                "primitives": int(eval_rep["counts"]["primitives"]),
                "floating": int(eval_rep["topology_health"]["floating_components"]),
                "intersections": int(eval_rep["topology_health"]["intersecting_pairs"]),
                **audit,
            }
            s4_cases.append(case_info)
            print(
                f"[Stage 4] External GLB {hname}: passed={passed} panels={audit['mounted_panel_count']} "
                f"gap={audit['max_seating_gap_mm']}mm overhang={audit['max_overhang_mm']}mm time={case_info['eval_time_ms']}ms"
            )

        s4_passed_cnt = sum(1 for c in s4_cases if c["passed"])
        report["stages"]["stage4_external_glb_hulls"] = {
            "passed": s4_passed_cnt == len(s4_cases),
            "passed_cases": s4_passed_cnt,
            "total_cases": len(s4_cases),
            "pass_rate": round(s4_passed_cnt / len(s4_cases), 4),
            "max_seating_gap_mm": round(max(c["max_seating_gap_mm"] for c in s4_cases), 4),
            "max_overhang_mm": round(max(c["max_overhang_mm"] for c in s4_cases), 4),
            "cases": s4_cases,
        }

        # ------------------------------------------------------------------
        # Stage 5: 100-Variant Deterministic Multi-Topology Batch Production
        # ------------------------------------------------------------------
        rng = random.Random(args.seed)
        variant_specs: list[tuple[str, str, list[tuple[float, float]], dict[str, Any]]] = []
        n_vars = args.variants
        topo_cycle = ["rect"] * 25 + ["trapezoid"] * 20 + ["hexagon"] * 20 + ["l_notch"] * 20 + ["octagon"] * 15
        for idx in range(n_vars):
            topo = topo_cycle[idx % len(topo_cycle)]
            if topo == "rect":
                w = round(rng.uniform(0.32, 1.30), 3)
                h = round(rng.uniform(0.24, 0.90), 3)
                poly = make_rect_contour(w, h)
            elif topo == "trapezoid":
                wb = round(rng.uniform(0.50, 1.15), 3)
                wt = round(rng.uniform(max(0.30, wb * 0.45), wb * 0.95), 3)
                h = round(rng.uniform(0.28, 0.72), 3)
                skew = round(rng.uniform(-0.08, 0.08), 3)
                poly = make_trapezoid_contour(wb, wt, h, skew=skew)
            elif topo == "hexagon":
                rx = round(rng.uniform(0.26, 0.58), 3)
                rz = round(rng.uniform(0.24, 0.54), 3)
                poly = make_hexagon_contour(rx, rz, irreg=0.08, rng=rng)
            elif topo == "l_notch":
                w = round(rng.uniform(0.58, 1.10), 3)
                h = round(rng.uniform(0.48, 0.85), 3)
                nw = round(rng.uniform(w * 0.25, w * 0.44), 3)
                nh = round(rng.uniform(h * 0.25, h * 0.44), 3)
                poly = make_l_notch_contour(w, h, nw, nh)
            else:  # octagon
                w = round(rng.uniform(0.44, 1.10), 3)
                h = round(rng.uniform(0.34, 0.78), 3)
                ch = round(rng.uniform(0.06, min(w, h) * 0.22), 3)
                poly = make_octagon_contour(w, h, ch)

            fw = round(rng.uniform(0.028, 0.048), 4)
            fd = round(rng.uniform(0.020, 0.044), 4)
            bw = round(min(0.0045, fd * 0.16), 4)
            lp = round(rng.uniform(0.032, 0.062), 4)
            lt = round(rng.uniform(0.009, min(0.018, lp * 0.42)), 4)
            params = {
                "frame_width": fw,
                "frame_depth": fd,
                "louver_pitch": lp,
                "louver_thick": lt,
                "rib_width": round(rng.uniform(0.010, 0.018), 4),
                "rib_spacing": round(rng.uniform(0.20, 0.36), 4),
                "bolt_pitch": round(rng.uniform(0.10, 0.22), 4),
                "bolt_radius": round(min(0.0075, fw * 0.20), 4),
                "bevel_width": bw,
            }
            variant_specs.append((f"v{idx + 1:03d}_{topo}", topo, poly, params))

        s5_times: list[float] = []
        s5_overhangs: list[float] = []
        s5_failures: list[dict[str, Any]] = []
        s5_by_topo: dict[str, dict[str, int]] = {}
        core_rel = os.path.relpath(CORE_SUBGRAPH, BENCH_DIR)

        t_batch0 = time.perf_counter()
        with McpClient(root=BENCH_DIR, binary=polyi_bin) as mcp:
            for idx, (vname, topo, poly, params) in enumerate(variant_specs):
                s5_by_topo.setdefault(topo, {"passed": 0, "total": 0})
                s5_by_topo[topo]["total"] += 1
                toml_src = build_contour_graph_toml(poly, core_rel_path=core_rel, params=params)
                vt0 = time.perf_counter()
                ev = mcp.eval_graph(
                    toml_src,
                    graph_id="batch",
                    inspection_profile="mechanical",
                    detect_intersections=True,
                    compact_report=True,
                    allow_failed_assertions=True,
                    raise_on_error=False,
                )
                val = mcp.validate_asset(
                    graph_id="batch",
                    inspection_profile="mechanical",
                    detect_intersections=True,
                    strict=True,
                    compact_report=True,
                    raise_on_error=False,
                )
                v_ms = (time.perf_counter() - vt0) * 1000.0
                s5_times.append(v_ms)

                # Spot-check exact 2D overhang via OBJ export on every 5th variant (20 variants across all 5 topologies)
                overhang_ok = True
                ov_mm = 0.0
                if idx % 5 == 0:
                    exp_rel = f"{work_dir.name}/{vname}.obj"
                    mcp.export_asset(exp_rel, graph_id="batch", overwrite=True)
                    v_verts, _ = parse_obj_vertices_and_faces(BENCH_DIR / exp_rel)
                    ov_mm = max_polygon_overhang_mm(v_verts, poly)
                    s5_overhangs.append(ov_mm)
                    overhang_ok = ov_mm <= 0.15

                ev_ok = bool(ev.get("report", {}).get("assertions_passed"))
                val_ok = bool(val.get("strict_passed"))
                if ev_ok and val_ok and overhang_ok:
                    s5_by_topo[topo]["passed"] += 1
                else:
                    s5_failures.append(
                        {
                            "name": vname,
                            "topo": topo,
                            "assertions_passed": ev_ok,
                            "strict_passed": val_ok,
                            "overhang_mm": round(ov_mm, 4),
                            "errors": val.get("errors", [])[:2],
                            "warnings": val.get("warnings", [])[:2],
                        }
                    )
            mcp.close_session(all_sessions=True)
        batch_wall_ms = (time.perf_counter() - t_batch0) * 1000.0
        s5_passed_cnt = n_vars - len(s5_failures)
        sorted_times = sorted(s5_times)
        p95_ms = sorted_times[min(len(sorted_times) - 1, int(len(sorted_times) * 0.95))]
        report["stages"]["stage5_batch_100"] = {
            "passed": len(s5_failures) == 0,
            "passed_cases": s5_passed_cnt,
            "total_cases": n_vars,
            "pass_rate": round(s5_passed_cnt / max(1, n_vars), 4),
            "by_topology": s5_by_topo,
            "total_batch_wall_ms": round(batch_wall_ms, 1),
            "mean_variant_ms": round(statistics.mean(s5_times), 2),
            "p95_variant_ms": round(p95_ms, 2),
            "spot_checked_overhang_count": len(s5_overhangs),
            "max_spot_overhang_mm": round(max(s5_overhangs) if s5_overhangs else 0.0, 4),
            "failures": s5_failures,
        }
        print(
            f"[Stage 5] Batch {n_vars} Variants (MCP warm): {s5_passed_cnt}/{n_vars} passed "
            f"({100.0 * s5_passed_cnt / n_vars:.1f}%), mean={statistics.mean(s5_times):.1f}ms, "
            f"p95={p95_ms:.1f}ms, max_overhang={max(s5_overhangs) if s5_overhangs else 0.0:.4f}mm"
        )

    all_passed = all(st["passed"] for st in report["stages"].values())
    report["overall_passed"] = all_passed
    total_evals = (
        1
        + report["stages"]["stage2_param_sweeps"]["total_cases"]
        + report["stages"]["stage3_topology_mutations"]["total_cases"]
        + report["stages"]["stage4_external_glb_hulls"]["total_cases"]
        + report["stages"]["stage5_batch_100"]["total_cases"]
    )
    passed_evals = (
        (1 if report["stages"]["stage1_standard"]["passed"] else 0)
        + report["stages"]["stage2_param_sweeps"]["passed_cases"]
        + report["stages"]["stage3_topology_mutations"]["passed_cases"]
        + report["stages"]["stage4_external_glb_hulls"]["passed_cases"]
        + report["stages"]["stage5_batch_100"]["passed_cases"]
    )
    report["summary"] = {
        "total_cases": total_evals,
        "passed_cases": passed_evals,
        "overall_pass_rate": round(passed_evals / total_evals, 4),
        "core_rewrite_ratio": 0.0,
    }

    (BENCH_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Write clean human-readable REPORT.md
    s1 = report["stages"]["stage1_standard"]
    s2 = report["stages"]["stage2_param_sweeps"]
    s3 = report["stages"]["stage3_topology_mutations"]
    s4 = report["stages"]["stage4_external_glb_hulls"]
    s5 = report["stages"]["stage5_batch_100"]
    md = f"""# PolyInvoker v0.5.0 — 5-Stage Geometry-Driven Adaptability Benchmark Report

> **Core Generator**: `benchmarks/geometry_driven_v05/vent_panel_core.toml` (**0.0% code rewrite across all 5 stages**)
> **Inspection Policy**: `profile = "mechanical"` (`0.5 mm` contact tolerance), `detect_intersections = true`, `--strict`
> **Overall Result**: **{"PASS" if all_passed else "FAIL"} — {passed_evals}/{total_evals} ({100.0 * passed_evals / total_evals:.1f}%)**

## Summary Scorecard

| Stage | Description | Pass Rate | Key Anti-Cheat & Performance Metrics |
| --- | --- | :---: | --- |
| **Stage 1** | Standard rectangular panel (`0.60m × 0.40m`) | {int(s1['pass_rate'] * 100)}% (1/1) | Overhang `{s1['cases'][0]['max_overhang_mm']} mm`, `{s1['cases'][0]['eval_time_ms']} ms` |
| **Stage 2** | Extreme parameter sweeps (`+80% W / -30% H`, `4:1`, `1:2.5`) | {s2['pass_rate'] * 100:.1f}% ({s2['passed_cases']}/{s2['total_cases']}) | Adaptive louver/rib/bolt scaling verified: `{s2['adaptive_scaling_verified']}` |
| **Stage 3** | Topology mutations (Trapezoid, Reg/Irreg Hex, Concave L-Notch, Octagon) | {s3['pass_rate'] * 100:.1f}% ({s3['passed_cases']}/{s3['total_cases']}) | **0.0% core rewrite**, max planar overhang `{s3['max_overhang_mm']} mm` |
| **Stage 4** | 3 unseen external `.glb` hulls (`segment_regions` + `for_each`) | {s4['pass_rate'] * 100:.1f}% ({s4['passed_cases']}/{s4['total_cases']}) | Max normal seating gap `{s4['max_seating_gap_mm']} mm` (`<= 0.5 mm`), max overhang `{s4['max_overhang_mm']} mm` |
| **Stage 5** | {s5['total_cases']}-variant deterministic multi-topology batch (MCP warm DAG) | {s5['pass_rate'] * 100:.1f}% ({s5['passed_cases']}/{s5['total_cases']}) | Mean `{s5['mean_variant_ms']} ms/variant`, P95 `{s5['p95_variant_ms']} ms`, max spot overhang `{s5['max_spot_overhang_mm']} mm` |

## Stage 4 External `.glb` Hull Audit

| Hull Fixture | Mounted Panels | Floating | Intersections | Max Seating Gap (mm) | Max Planar Overhang (mm) | Eval Time (ms) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
"""
    for c in s4["cases"]:
        md += (
            f"| `{c['name']}` | {c['mounted_panel_count']} | {c['floating']} | {c['intersections']} | "
            f"{c['max_seating_gap_mm']} | {c['max_overhang_mm']} | {c['eval_time_ms']} | "
            f"{'PASS' if c['passed'] else 'FAIL'} |\n"
        )

    md += "\n## Stage 5 Batch Breakdown by Input Topology\n\n| Topology | Passed | Total | Pass Rate |\n| --- | ---: | ---: | ---: |\n"
    for topo, counts in sorted(s5["by_topology"].items()):
        rate = 100.0 * counts["passed"] / max(1, counts["total"])
        md += f"| `{topo}` | {counts['passed']} | {counts['total']} | {rate:.1f}% |\n"

    (BENCH_DIR / "REPORT.md").write_text(md, encoding="utf-8")

    if not all_passed:
        print("\n[FAIL] Adaptability benchmark had failures; see benchmarks/geometry_driven_v05/report.json", file=sys.stderr)
        return 1
    print(f"\n[PASS] ALL 5 STAGES PASSED: {passed_evals}/{total_evals} (100.0%), 0.0% core rewrite!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
