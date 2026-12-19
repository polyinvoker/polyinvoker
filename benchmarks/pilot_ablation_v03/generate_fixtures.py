#!/usr/bin/env python3
"""Deterministically generates the flawed external `.glb` fixture for task `A6_external_repair`.

Intentional QA defects embedded into an L-shaped industrial sensor mounting bracket (~100 x 75 x 64 mm):
  1. Grounding error: lowest Y is +0.0045m (4.5mm off Y = 0.0).
  2. Micro-floating alignment collar: cylindrical flange ring sits 1.8mm above the top face
     (invisible at coarse 10mm tolerance, caught immediately by `mechanical` profile).
  3. Subtle interpenetrating stiffener gusset: separate un-unioned triangular rib penetrates
     4.0mm into the vertical wall & base flange (caught by `detect_intersections=true`).
  4. Flipped face / non-manifold edge defect: 1 triangle on the vertical outer face is inverted,
     breaking manifold winding (`is_manifold == false`, `non_manifold_edges > 0`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import shapely.geometry as sg
import trimesh


def build_broken_bracket_glb(out_path: Path) -> None:
    # Dimensions (meters): 100mm wide (X: -0.05..+0.05), 64mm deep (Z: -0.032..+0.032),
    # base flange 12mm thick (Y: 0..0.012), vertical rear wall 12mm thick at Z: -0.032..-0.020, Y: 0..0.075.
    base = trimesh.creation.box((0.100, 0.012, 0.064))
    base.apply_translation((0.0, 0.006, 0.0))

    wall = trimesh.creation.box((0.100, 0.075, 0.012))
    wall.apply_translation((0.0, 0.0375, -0.026))

    # Fuse L-body cleanly with Manifold CSG
    l_body = trimesh.boolean.union([base, wall], engine="manifold")

    # Drill 2 mounting bolt holes in base flange (X = +-0.032, Z = +0.010)
    cutters = []
    for sx in (-0.032, 0.032):
        bolt_hole = trimesh.creation.cylinder(radius=0.006, height=0.030, sections=24)
        bolt_hole.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
        bolt_hole.apply_translation((sx, 0.006, 0.010))
        cutters.append(bolt_hole)

    # Drill central sensor bore through vertical wall (X = 0, Y = 0.044, along Z)
    sensor_bore = trimesh.creation.cylinder(radius=0.014, height=0.040, sections=32)
    sensor_bore.apply_translation((0.0, 0.044, -0.026))
    cutters.append(sensor_bore)

    l_body = trimesh.boolean.difference([l_body, *cutters], engine="manifold")
    assert l_body.is_watertight and l_body.volume > 0

    # DEFECT 4: Flip a single outward triangle on the front-facing vertical wall so the main body
    # has a subtle inverted-winding non-manifold edge while still looking nearly normal in shaded preview.
    verts = l_body.vertices.copy()
    faces = l_body.faces.copy()
    normals = l_body.face_normals
    centroids = verts[faces].mean(axis=1)
    # Pick a clean triangle on the +X side of the vertical wall
    cand = np.where((normals[:, 0] > 0.9) & (centroids[:, 1] > 0.03))[0]
    assert len(cand) > 0, "Expected +X side face triangle"
    flip_idx = int(cand[0])
    faces[flip_idx] = faces[flip_idx][::-1]
    l_body_flipped = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # DEFECT 2: Micro-floating alignment collar on top of the vertical wall (Y = 0.075 + 0.0018 gap!)
    ring_2d = sg.Point(0.0, 0.0).buffer(0.016, resolution=16).difference(
        sg.Point(0.0, 0.0).buffer(0.010, resolution=16)
    )
    collar = trimesh.creation.extrude_polygon(ring_2d, 0.007)
    # extrude_polygon extrudes along +Z; rotate -90 deg around X so thickness runs along +Y
    collar.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0]))
    # Shift collar so its bottom sits at Y = 0.075 + 0.0018 = 0.0768 (1.8mm floating gap!), centered on top wall Z=-0.026
    collar.apply_translation((0.0, 0.0768, -0.026))

    # DEFECT 3: Un-unioned triangular stiffener gusset penetrating 4mm into both wall and base flange!
    # 2D triangle in YZ plane, extruded along X (width 0.008m centered at X = -0.040)
    gusset_2d = sg.Polygon([
        (-0.024, 0.008),   # penetrates 4mm into wall (Z=-0.020) and 4mm into base (Y=0.012)
        (0.024, 0.008),    # extends forward along base flange
        (-0.024, 0.058),   # extends upward along vertical wall
    ])
    gusset = trimesh.creation.extrude_polygon(gusset_2d, 0.008)
    # Currently (x_poly=Z, y_poly=Y, z_extrude=X): map (x, y, z) -> (z - 0.004 - 0.040, y, x)
    g_verts = gusset.vertices.copy()
    mapped = np.column_stack([g_verts[:, 2] - 0.044, g_verts[:, 1], g_verts[:, 0]])
    # Swapping X and Z flips handedness, so reverse face winding to keep outward normals positive
    gusset_mesh = trimesh.Trimesh(vertices=mapped, faces=gusset.faces[:, ::-1], process=False)
    assert gusset_mesh.is_watertight and gusset_mesh.volume > 0

    # DEFECT 1: Lift the entire assembly by +4.5mm (+0.0045m) so it fails grounding!
    scene = trimesh.Scene()
    for name, mesh in [
        ("bracket_body", l_body_flipped),
        ("alignment_collar", collar),
        ("stiffener_gusset", gusset_mesh),
    ]:
        m = mesh.copy()
        m.apply_translation((0.0, 0.0045, 0.0))
        scene.add_geometry(m, node_name=name, geom_name=name)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(scene.export(file_type="glb"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-polyi", default=None, help="Optional path to `polyi` binary to verify embedded defects")
    args = ap.parse_args()
    out_path = Path(args.out).resolve()
    build_broken_bracket_glb(out_path)
    print(f"Generated flawed external fixture: {out_path} ({out_path.stat().st_size} bytes)")

    if args.verify_polyi:
        proc = subprocess.run(
            [
                args.verify_polyi,
                "validate",
                str(out_path),
                "--profile",
                "mechanical",
                "--detect-intersections",
                "--strict",
                "--compact",
            ],
            capture_output=True,
            text=True,
        )
        rep = json.loads(proc.stdout)
        th = rep["topology_health"]
        bmin_y = rep["bounds"]["min"][1]
        print(
            json.dumps(
                {
                    "passed": rep["passed"],
                    "strict_passed": rep["strict_passed"],
                    "min_y": round(bmin_y, 5),
                    "is_manifold": th["is_manifold"],
                    "non_manifold_edges": th["non_manifold_edges"],
                    "floating_components": th["floating_components"],
                    "intersecting_pairs": th["intersecting_pairs"],
                    "error_codes": [e["code"] for e in rep.get("errors", [])],
                    "warning_codes": [w["code"] for w in rep.get("warnings", [])],
                },
                indent=2,
            )
        )
        assert not rep["passed"], "Fixture must fail baseline validation"
        assert bmin_y > 0.004, f"Expected ungrounded min_y > 0.004, got {bmin_y}"
        assert not th["is_manifold"] and th["non_manifold_edges"] > 0, "Expected non-manifold defect"
        assert th["floating_components"] >= 1, "Expected micro-floating collar defect"
        assert th["intersecting_pairs"] >= 1, "Expected interpenetrating gusset defect"
        print("ALL 4 EMBEDDED DEFECTS VERIFIED!")


if __name__ == "__main__":
    main()
