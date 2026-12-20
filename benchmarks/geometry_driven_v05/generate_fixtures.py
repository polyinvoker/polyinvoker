#!/usr/bin/env python3
"""Deterministic fixture generator for the PolyInvoker v0.5.0 Geometry-Driven Adaptability Benchmark.

Generates:
  1. `fixtures/hull_01_beveled_pod.glb`       — Asymmetric sloped industrial equipment pod (tilted trapezoidal walls + crowned roof)
  2. `fixtures/hull_02_hex_turret.glb`        — Tapered hexagonal armored turret housing with dual-tier glacis facets
  3. `fixtures/hull_03_nacelle_chassis.glb`   — Elongated industrial nacelle chassis (long side bays + sloped fore/aft cowlings)
  4. `fixtures/hull_04_offorigin_l_bunker.glb`— Off-origin, Y-rotated concave L-footprint bunker with shallow 10° shoulder break and glTF node transform

All three external binary `.glb` hulls are built purely via standard glTF 2.0 binary serialization
from clean watertight manifold polyhedra (zero dependency on the outfitter generator) and validated
via `polyi validate --strict --detect-intersections`.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = BENCH_DIR / "fixtures"
REPO_ROOT = BENCH_DIR.parent.parent


def find_polyi_bin() -> str:
    env_bin = os.environ.get("POLYINVOKER_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for rel in ("target/release/polyi", "target/debug/polyi"):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return str(cand)
    return "polyi"


def write_glb_from_indexed_mesh(
    path: Path,
    positions: list[tuple[float, float, float]],
    triangles: list[tuple[int, int, int]],
    name: str,
    base_color: tuple[float, float, float, float] = (0.36, 0.40, 0.44, 1.0),
    node_translation: tuple[float, float, float] | None = None,
    node_rotation_xyzw: tuple[float, float, float, float] | None = None,
) -> None:
    """Writes a strictly valid binary glTF 2.0 (.glb) mesh with flat per-face normals."""
    # Expand per-triangle vertices so sharp faceted hulls preserve crisp outward normals on import
    # while keeping exact vertex coordinates for automatic welding (`import_gltf`).
    flat_pos: list[float] = []
    flat_nrm: list[float] = []
    indices: list[int] = []

    pmin = [float("inf"), float("inf"), float("inf")]
    pmax = [float("-inf"), float("-inf"), float("-inf")]

    for tri in triangles:
        a, b, c = positions[tri[0]], positions[tri[1]], positions[tri[2]]
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen < 1e-12:
            continue
        nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
        base_idx = len(flat_pos) // 3
        for p in (a, b, c):
            flat_pos.extend(p)
            flat_nrm.extend((nx, ny, nz))
            for k in range(3):
                pmin[k] = min(pmin[k], p[k])
                pmax[k] = max(pmax[k], p[k])
        indices.extend((base_idx, base_idx + 1, base_idx + 2))

    pos_bytes = struct.pack(f"<{len(flat_pos)}f", *flat_pos)
    nrm_bytes = struct.pack(f"<{len(flat_nrm)}f", *flat_nrm)
    idx_bytes = struct.pack(f"<{len(indices)}I", *indices)

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    pos_off = 0
    nrm_off = len(pos_bytes)
    idx_off = nrm_off + len(nrm_bytes)
    bin_chunk = pad4(pos_bytes + nrm_bytes + idx_bytes)

    node_entry: dict[str, object] = {"mesh": 0, "name": name}
    if node_translation is not None:
        node_entry["translation"] = list(node_translation)
    if node_rotation_xyzw is not None:
        node_entry["rotation"] = list(node_rotation_xyzw)

    gltf = {
        "asset": {"version": "2.0", "generator": "polyinvoker-v05-benchmark-fixtures"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node_entry],
        "materials": [
            {
                "name": "hull_armor",
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(base_color),
                    "metallicFactor": 0.35,
                    "roughnessFactor": 0.65,
                },
            }
        ],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "material": 0,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(flat_pos) // 3,
                "type": "VEC3",
                "min": pmin,
                "max": pmax,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": len(flat_nrm) // 3,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": len(indices),
                "type": "SCALAR",
            },
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_chunk), 0x004E4942)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bin_chunk)


def loft_closed_rings(rings: list[list[tuple[float, float, float]]]) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Lofts a watertight manifold solid across stacked planar N-vertex CCW rings (viewed from +Y)."""
    n = len(rings[0])
    assert all(len(r) == n for r in rings)
    pts: list[tuple[float, float, float]] = []
    for ring in rings:
        pts.extend(ring)

    tris: list[tuple[int, int, int]] = []
    # Bottom cap (outward normal -Y)
    bot_center_idx = len(pts)
    bx = sum(p[0] for p in rings[0]) / n
    by = sum(p[1] for p in rings[0]) / n
    bz = sum(p[2] for p in rings[0]) / n
    pts.append((bx, by, bz))
    for i in range(n):
        j = (i + 1) % n
        tris.append((bot_center_idx, j, i))

    # Side quads between consecutive rings (outward normals)
    for r in range(len(rings) - 1):
        off0 = r * n
        off1 = (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            a, b = off0 + i, off0 + j
            c, d = off1 + j, off1 + i
            tris.append((a, b, c))
            tris.append((a, c, d))

    # Top cap (outward normal +Y)
    top_off = (len(rings) - 1) * n
    top_center_idx = len(pts)
    tx = sum(p[0] for p in rings[-1]) / n
    ty = sum(p[1] for p in rings[-1]) / n
    tz = sum(p[2] for p in rings[-1]) / n
    pts.append((tx, ty, tz))
    for i in range(n):
        j = (i + 1) % n
        tris.append((top_center_idx, top_off + i, top_off + j))

    return pts, tris


def ccw_rect_ring(hx: float, hz: float, y: float, z_shift: float = 0.0) -> list[tuple[float, float, float]]:
    # CCW when viewed from +Y (using right-handed X-right, Y-up, Z-toward-viewer -> (+x, -z) -> (-x, -z) -> (-x, +z) -> (+x, +z))
    return [
        (hx, y, -hz + z_shift),
        (-hx, y, -hz + z_shift),
        (-hx, y, hz + z_shift),
        (hx, y, hz + z_shift),
    ]


def ccw_chamfer_rect_ring(hx: float, hz: float, ch: float, y: float) -> list[tuple[float, float, float]]:
    return [
        (hx, y, -(hz - ch)),
        (hx - ch, y, -hz),
        (-(hx - ch), y, -hz),
        (-hx, y, -(hz - ch)),
        (-hx, y, hz - ch),
        (-(hx - ch), y, hz),
        (hx - ch, y, hz),
        (hx, y, hz - ch),
    ]


def ccw_ngon_ring(n: int, rx: float, rz: float, y: float, phase: float = 0.0) -> list[tuple[float, float, float]]:
    ring = []
    for i in range(n):
        # Negative angle step gives CCW when viewed from +Y in right-handed (X, Y, Z)
        ang = phase - 2.0 * math.pi * i / n
        ring.append((rx * math.cos(ang), y, rz * math.sin(ang)))
    return ring


def build_hull_01_beveled_pod() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Hull 1: Asymmetric sloped industrial equipment pod (tilted 4-sided main bulkheads + stepped shoulder crown)."""
    rings = [
        ccw_rect_ring(0.86, 0.62, 0.00, z_shift=0.00),
        ccw_rect_ring(0.70, 0.48, 0.78, z_shift=-0.06),
        ccw_rect_ring(0.56, 0.36, 0.94, z_shift=-0.08),
    ]
    return loft_closed_rings(rings)


def build_hull_02_hex_turret() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Hull 2: Tapered hexagonal armored turret housing with steep lower facets & sloped upper glacis."""
    rings = [
        ccw_ngon_ring(6, 1.04, 0.96, 0.00, phase=math.pi / 6.0),
        ccw_ngon_ring(6, 1.04 * 0.76, 0.96 * 0.76, 0.80, phase=math.pi / 6.0),
        ccw_ngon_ring(6, 1.04 * 0.54, 0.96 * 0.54, 0.98, phase=math.pi / 6.0),
    ]
    return loft_closed_rings(rings)


def build_hull_03_nacelle_chassis() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Hull 3: Elongated chamfered-octagon industrial nacelle chassis (long bays + angled corner facets)."""
    rings = [
        ccw_chamfer_rect_ring(1.25, 0.72, 0.24, 0.00),
        ccw_chamfer_rect_ring(1.08, 0.58, 0.20, 0.76),
        ccw_chamfer_rect_ring(0.92, 0.46, 0.16, 0.90),
    ]
    return loft_closed_rings(rings)


def build_hull_04_offorigin_l_bunker() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Hull 4: Concave L-footprint armored bunker with shallow 10° shoulder transition (exported with glTF translation+rotation)."""
    # CCW concave L-polygon in XZ viewed from +Y:
    #   0: ( 1.05, -0.78), 1: (-1.05, -0.78), 2: (-1.05,  0.86),
    #   3: ( 0.05,  0.86), 4: ( 0.05,  0.06), 5: ( 1.05,  0.06)
    # Inset cleanly by `d` along perpendicular normals so every side quad stays strictly planar!
    def l_ring(d: float, y: float) -> list[tuple[float, float, float]]:
        return [
            (1.05 - d, y, -0.78 + d),
            (-1.05 + d, y, -0.78 + d),
            (-1.05 + d, y, 0.86 - d),
            (0.05 - d, y, 0.86 - d),
            (0.05 - d, y, 0.06 - d),
            (1.05 - d, y, 0.06 - d),
        ]

    # Ring 0 -> Ring 1: side tilt = atan2(0.14, 0.78) = 10.18°
    # Ring 1 -> Ring 2: shoulder tilt = atan2(0.09, 0.24) = 20.56° (dihedral = 10.38° — stresses angle_threshold_deg!)
    rings = [
        l_ring(0.00, 0.00),
        l_ring(0.14, 0.78),
        l_ring(0.23, 1.02),
    ]
    n = 6
    pts: list[tuple[float, float, float]] = []
    for ring in rings:
        pts.extend(ring)
    tris: list[tuple[int, int, int]] = []

    # Exact non-overlapping triangulation of the concave L-shape (4 triangles: [0,1,4],[1,2,3],[1,3,4],[0,4,5])
    l_tris_ccw = [(0, 1, 4), (1, 2, 3), (1, 3, 4), (0, 4, 5)]
    # Bottom cap (outward normal -Y -> reversed winding)
    for a, b, c in l_tris_ccw:
        tris.append((a, c, b))
    # Side quads between consecutive rings (outward normals)
    for r in range(len(rings) - 1):
        off0 = r * n
        off1 = (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            a, b = off0 + i, off0 + j
            c, d = off1 + j, off1 + i
            tris.append((a, b, c))
            tris.append((a, c, d))
    # Top cap (outward normal +Y -> CCW winding)
    top_off = (len(rings) - 1) * n
    for a, b, c in l_tris_ccw:
        tris.append((top_off + a, top_off + b, top_off + c))
    return pts, tris


def main() -> int:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    polyi = find_polyi_bin()

    yaw_rad = math.radians(22.0)
    hulls = [
        ("hull_01_beveled_pod", build_hull_01_beveled_pod(), (0.30, 0.35, 0.38, 1.0), None, None),
        ("hull_02_hex_turret", build_hull_02_hex_turret(), (0.34, 0.36, 0.33, 1.0), None, None),
        ("hull_03_nacelle_chassis", build_hull_03_nacelle_chassis(), (0.28, 0.32, 0.37, 1.0), None, None),
        (
            "hull_04_offorigin_l_bunker",
            build_hull_04_offorigin_l_bunker(),
            (0.32, 0.34, 0.30, 1.0),
            (1.65, 0.0, -1.15),
            (0.0, math.sin(yaw_rad * 0.5), 0.0, math.cos(yaw_rad * 0.5)),
        ),
    ]

    for name, (pts, tris), color, n_trans, n_rot in hulls:
        out_path = FIXTURES_DIR / f"{name}.glb"
        write_glb_from_indexed_mesh(
            out_path,
            pts,
            tris,
            name=name,
            base_color=color,
            node_translation=n_trans,
            node_rotation_xyzw=n_rot,
        )
        proc = subprocess.run(
            [polyi, "validate", str(out_path), "--strict", "--detect-intersections", "--compact"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(f"[FAIL] fixture {out_path.name} failed strict validation: {proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        rep = json.loads(proc.stdout)
        print(
            f"[OK] {out_path.name}: {out_path.stat().st_size} bytes, "
            f"prims={rep['counts']['primitives']}, manifold={rep['topology_health']['is_manifold']}, "
            f"watertight={rep['topology_health']['is_watertight']}, strict={rep['strict_passed']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
