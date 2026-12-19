"""Parametric precision mechanical flange built with the PolyInvoker Python SDK."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyinvoker import (
    Graph,
    Inspection,
    PolyInvoker,
    assert_no_floating,
    assert_no_intersections,
    default_solid_assertions,
)


def build_flange(bolt_count: int = 6) -> Graph:
    g = Graph(
        inspection=Inspection(
            profile="mechanical",
            level="full",
            detect_intersections=True,
        )
    )
    outer_r = g.param("outer_radius", 0.08)
    thickness = g.param("thickness", 0.018)
    bore_r = g.param("bore_radius", 0.025)
    bolt_r = g.param("bolt_radius", 0.006)
    pcd_r = 0.058

    plate = g.cylinder(radius=outer_r, height=thickness, segments=48, grounded=True, name="plate")
    # Overlap hub slightly into plate (0.010..0.044) so CSG union fuses into 1 watertight solid.
    hub = g.cylinder(
        radius=0.040,
        height=0.034,
        segments=40,
        center=[0.0, 0.027, 0.0],
        name="hub",
    )
    body = g.boolean(plate, hub, mode="union", crease_angle_deg=35.0, name="body")

    # Central bore + bolt circle generated cleanly with Python loops!
    center_bore = g.cylinder(
        radius=bore_r,
        height=0.10,
        segments=40,
        center=[0.0, 0.04, 0.0],
        name="center_bore",
    )
    cutters = [center_bore]
    for i in range(bolt_count):
        ang = 2.0 * math.pi * i / bolt_count
        x = round(math.cos(ang) * pcd_r, 6)
        z = round(math.sin(ang) * pcd_r, 6)
        cutters.append(
            g.cylinder(
                radius=bolt_r,
                height=0.08,
                segments=20,
                center=[x, 0.02, z],
                name=f"bolt_hole_{i}",
            )
        )

    machined = (
        g.boolean(body, *cutters, mode="subtract", cut_material="machined_steel", crease_angle_deg=35.0, name="machined")
        .bevel(width=0.0012, segments=2, angle_threshold_deg=45.0, name="chamfered")
        .tag_material("steel", name="mat_steel")
        .normals(mode="face_weighted", crease_angle_deg=40.0, name="smooth_normals")
    )

    g.set_output(
        machined,
        assertions=[
            *default_solid_assertions(),
            assert_no_floating(),
            assert_no_intersections(),
        ],
        extras={"part_class": "flange", "bolt_count": bolt_count},
    )
    return g


if __name__ == "__main__":
    flange = build_flange(bolt_count=6)
    print(flange.to_toml())
    polyi = PolyInvoker()
    out_dir = Path("out/sdk_demo")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = polyi.eval(
        flange,
        out=out_dir / "flange.glb",
        render=out_dir / "flange.png",
        verify_export=True,
    )
    print(f"Eval ok: tris/prims={report['counts']['primitives']}, manifold={report['topology_health']['is_manifold']}")
