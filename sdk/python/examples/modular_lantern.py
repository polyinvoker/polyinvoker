"""Modular lantern demonstrating reusable Python Subgraph kits + UV & material tagging."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyinvoker import (
    Graph,
    Inspection,
    Subgraph,
    assert_clean_uv,
    default_solid_assertions,
)


def make_beveled_column_kit() -> Subgraph:
    kit = Subgraph(
        "beveled_column",
        params={"radius": 0.06, "height": 0.60, "material": "dark_iron"},
        inspection=Inspection(profile="architectural", level="standard"),
    )
    r = kit.get_param("radius")
    h = kit.get_param("height")
    mat = kit.get_param("material")
    shaft = (
        kit.cylinder(radius=r, height=h, segments=16, grounded=True, name="shaft")
        .bevel(width=0.008, segments=1, name="chamfer")
        .tag_material(mat, name="styled")
    )
    kit.set_output(shaft)
    return kit


def build_lantern() -> Graph:
    g = Graph(inspection=Inspection(profile="auto", level="full", detect_intersections=True))
    col_kit = make_beveled_column_kit()
    g.add_subgraph(col_kit)

    base = (
        g.box([0.55, 0.14, 0.55], grounded=True, name="base")
        .bevel(width=0.015, segments=2)
        .tag_material("granite")
    )
    parts = [base]
    for idx, (x, z) in enumerate([(-0.18, -0.18), (0.18, -0.18), (0.18, 0.18), (-0.18, 0.18)]):
        col = g.call(
            col_kit,
            args={"radius": 0.032, "height": 0.52, "material": "bronze"},
            name=f"post_{idx}",
        ).move(x, 0.14, z, name=f"post_placed_{idx}")
        parts.append(col)

    cap = (
        g.box([0.62, 0.10, 0.62], center=[0.0, 0.71, 0.0], name="cap")
        .bevel(width=0.02, segments=2)
        .tag_material("bronze")
    )
    parts.append(cap)

    assembled = g.merge(parts, name="assembled").uv_unwrap(name="uv_ready")
    g.set_output(
        assembled,
        assertions=[*default_solid_assertions(), *assert_clean_uv()],
    )
    return g


if __name__ == "__main__":
    print(build_lantern().to_toml())
