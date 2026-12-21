"""Pure-Python declarative Graph Builder SDK for PolyInvoker.

Every operator method emits an exact Graph IR node matching `polyi schema list` /
`polyi schema operators` and compiles cleanly to `.toml` or `.json`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .expr import EvalExpr, InputPortRef, ParamRef, _ExprBase, resolve_ir_value
from .toml_writer import dumps_graph_toml

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_]+")
_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_RESERVED_PARAM_NAMES = frozenset({"true", "false", "PI", "TAU", "pi", "tau"})


def _clean_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    return {k: resolve_ir_value(v) for k, v in kwargs.items() if v is not None}


def _sanitize_name(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", raw).strip("_")
    return cleaned or "node"


def _vec_or_expr(value: Any) -> Any:
    if value is None or isinstance(value, (_ExprBase, str)):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return list(value)
    return value


def _as_scalar_expr(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        if value.startswith("$eval(") and value.endswith(")"):
            return EvalExpr(value[6:-1].strip())
        return ParamRef(value[1:])
    return value


def _half_scalar(value: Any) -> Any:
    return _as_scalar_expr(value) * 0.5


def _flatten_inputs(items: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for item in items:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten_inputs(item))
        elif item is not None:
            out.append(item)
    return out


def _flatten_assertions(items: str | Sequence[Any] | None) -> list[str]:
    if items is None:
        return []
    if isinstance(items, str):
        return [items]
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
            out.extend(_flatten_assertions(item))
        else:
            raise TypeError(f"Expected assertion string or sequence, got {type(item).__name__}")
    return out


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


def assert_manifold() -> str:
    return "is_manifold == true"


def assert_watertight() -> str:
    return "is_watertight == true"


def assert_no_nan() -> str:
    return "has_nan == false"


def assert_no_degenerate() -> str:
    return "degenerate_faces == 0"


def assert_no_floating() -> str:
    return "floating_components == 0"


def assert_no_intersections() -> str:
    return "intersecting_pairs == 0"


def assert_grounded(tol: float = 0.0005) -> str:
    return f"abs(bounds.min.y) <= {tol}"


def assert_clean_uv(min_coverage: float | None = None) -> list[str]:
    rules = [
        "uv.has_uv == true",
        "uv.out_of_bounds_ratio == 0",
        "uv.flipped_faces == 0",
    ]
    if min_coverage is not None:
        rules.append(f"uv.coverage >= {min_coverage}")
    return rules


def assert_group_contacts(group_a: str, group_b: str, *, expected: bool = True) -> str:
    """Assertion verifying whether two named geometry groups contact within `contact_tolerance`."""
    ga = json.dumps(str(group_a))
    gb = json.dumps(str(group_b))
    val = "true" if expected else "false"
    return f"group_contacts({ga}, {gb}) == {val}"


def assert_group_distance(
    group_a: str,
    group_b: str,
    op: str = "<=",
    value: float = 0.001,
) -> str:
    """Assertion comparing the exact 3D distance (m) between two named geometry groups."""
    ga = json.dumps(str(group_a))
    gb = json.dumps(str(group_b))
    return f"group_distance({ga}, {gb}) {op} {value}"


def assert_group_count(
    group_name: str,
    op: str = ">",
    value: int = 0,
) -> str:
    """Assertion checking the number of selected elements in a named geometry group (0 if absent)."""
    g = json.dumps(str(group_name))
    return f"group_count({g}) {op} {int(value)}"


def assert_no_skipped_assembly_checks() -> str:
    """Assertion verifying floating & intersection assembly checks actually ran (never skipped)."""
    return "assembly_checks_skipped == false"


def default_solid_assertions() -> list[str]:
    return [
        assert_no_nan(),
        assert_manifold(),
        assert_watertight(),
        assert_no_degenerate(),
    ]


# ---------------------------------------------------------------------------
# Config & HDA metadata dataclasses
# ---------------------------------------------------------------------------


@dataclass
class KitMeta:
    """Declarative HDA `[meta]` header describing an asset generator kit."""

    name: str | None = None
    version: str | None = None
    description: str | None = None
    tags: list[str] = field(default_factory=list)
    author: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.name is not None:
            out["name"] = self.name
        if self.version is not None:
            out["version"] = self.version
        if self.description is not None:
            out["description"] = self.description
        if self.tags:
            out["tags"] = list(self.tags)
        if self.author is not None:
            out["author"] = self.author
        return out


@dataclass
class ParamSpec:
    """Rich declarative `[params.<name>]` specification with bounds, step, choices, and description."""

    default: Any
    min: float | int | None = None
    max: float | int | None = None
    step: float | int | None = None
    choices: list[Any] | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"default": resolve_ir_value(self.default)}
        if self.min is not None:
            out["min"] = resolve_ir_value(self.min)
        if self.max is not None:
            out["max"] = resolve_ir_value(self.max)
        if self.step is not None:
            out["step"] = resolve_ir_value(self.step)
        if self.choices is not None:
            out["choices"] = [resolve_ir_value(c) for c in self.choices]
        if self.description is not None:
            out["description"] = str(self.description)
        return out


@dataclass
class Inspection:
    """Scale-aware `[inspection]` policy matching PolyInvoker's `InspectionOptions`."""

    profile: str = "standard"  # standard | auto | architectural | mechanical | miniature
    level: str = "full"  # none | fast | standard | full
    contact_tolerance: float | None = None
    ground_tolerance: float | None = None
    min_triangle_area: float | None = None
    detect_intersections: bool = False
    allow_intersect_pairs: list[tuple[str, str]] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "profile": self.profile,
            "level": self.level,
        }
        if self.contact_tolerance is not None:
            out["contact_tolerance"] = self.contact_tolerance
        if self.ground_tolerance is not None:
            out["ground_tolerance"] = self.ground_tolerance
        if self.min_triangle_area is not None:
            out["min_triangle_area"] = self.min_triangle_area
        if self.detect_intersections:
            out["detect_intersections"] = True
        if self.allow_intersect_pairs:
            out["allow_intersect_pairs"] = [
                [str(a), str(b)] for a, b in self.allow_intersect_pairs
            ]
        return out


@dataclass
class OutputSpec:
    """Graph `[output]` section."""

    target: str
    assertions: list[str] = field(default_factory=list)
    extras: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"target": self.target}
        if self.assertions:
            out["assertions"] = list(self.assertions)
        if self.extras:
            out["extras"] = resolve_ir_value(self.extras)
        return out


# ---------------------------------------------------------------------------
# Node handle with fluent chaining & CSG/merge operator overloads
# ---------------------------------------------------------------------------


class NodeRef:
    """Immutable handle to a node inside a `Graph` or `Subgraph`."""

    def __init__(self, owner: "_GraphBuilder", name: str) -> None:
        self._owner = owner
        self.name = name

    def __repr__(self) -> str:
        return f"NodeRef({self.name!r})"

    def __str__(self) -> str:
        return self.name

    # Composition operators: `+` = merge, `|` = boolean union, `-` = boolean subtract, `&` = intersect
    def __add__(self, other: Any) -> "NodeRef":
        return self._owner.merge(self, other)

    def __radd__(self, other: Any) -> "NodeRef":
        return self._owner.merge(other, self)

    def __or__(self, other: Any) -> "NodeRef":
        return self._owner.boolean(self, other, mode="union")

    def __ror__(self, other: Any) -> "NodeRef":
        return self._owner.boolean(other, self, mode="union")

    def __sub__(self, other: Any) -> "NodeRef":
        return self._owner.boolean(self, other, mode="subtract")

    def __rsub__(self, other: Any) -> "NodeRef":
        return self._owner.boolean(other, self, mode="subtract")

    def __and__(self, other: Any) -> "NodeRef":
        return self._owner.boolean(self, other, mode="intersect")

    def __rand__(self, other: Any) -> "NodeRef":
        return self._owner.boolean(other, self, mode="intersect")

    # Universal escape hatch
    def pipe(
        self,
        op: str,
        *extra_inputs: Any,
        name: str | None = None,
        attr_name: Any = None,
        **params: Any,
    ) -> "NodeRef":
        return self._owner.node(op, self, *extra_inputs, name=name, attr_name=attr_name, **params)

    def merge(self, *others: Any, source_attrib: str | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.merge(self, *others, source_attrib=source_attrib, name=name)

    # Shorthands
    def move(self, x: Any = 0.0, y: Any = 0.0, z: Any = 0.0, *, name: str | None = None, group: str | None = None) -> "NodeRef":
        return self.transform(translate=[x, y, z], group=group, name=name)

    def rotate(self, rx: Any = 0.0, ry: Any = 0.0, rz: Any = 0.0, *, pivot: Sequence[Any] | None = None, group: str | None = None, name: str | None = None) -> "NodeRef":
        return self.transform(rotate_deg=[rx, ry, rz], pivot=pivot, group=group, name=name)

    def scale(self, sx: Any = 1.0, sy: Any | None = None, sz: Any | None = None, *, pivot: Sequence[Any] | None = None, group: str | None = None, name: str | None = None) -> "NodeRef":
        if sy is None and sz is None:
            return self.transform(uniform_scale=sx, pivot=pivot, group=group, name=name)
        return self.transform(
            scale=[sx, sx if sy is None else sy, sx if sz is None else sz],
            pivot=pivot,
            group=group,
            name=name,
        )

    def align_ground(self, *, center_xz: bool = False, group: str | None = None, name: str | None = None) -> "NodeRef":
        """Seat geometry on `Y = 0` (`align="ground"` or `"ground_center"`)."""
        return self.transform(
            align="ground_center" if center_xz else "ground",
            group=group,
            name=name,
        )

    def center_origin(self, *, xz_only: bool = False, group: str | None = None, name: str | None = None) -> "NodeRef":
        """Center geometry around the origin (`align="center"` or `"center_xz"`)."""
        return self.transform(
            align="center_xz" if xz_only else "center",
            group=group,
            name=name,
        )

    def fix_winding(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        """Unify manifold winding outward and recompute normals (`normals(fix_winding=True)`)."""
        params = dict(params)
        params["fix_winding"] = True
        return self.normals(name=name, **params)

    def tag_material(self, material: Any, *, group: str | None = None, name: str | None = None) -> "NodeRef":
        return self.attrib_create(
            domain="primitive",
            attr_name="material",
            value=material,
            group=group,
            name=name,
        )

    def tag_color(self, color: Any, *, domain: str = "point", group: str | None = None, name: str | None = None) -> "NodeRef":
        return self.attrib_create(
            domain=domain,
            attr_name="Cd",
            value=_vec_or_expr(color),
            group=group,
            name=name,
        )

    def tag_extra(self, key: str, value: Any, *, group: str | None = None, name: str | None = None) -> "NodeRef":
        return self.attrib_create(
            domain="primitive",
            attr_name=f"extra_{key}",
            value=value,
            group=group,
            name=name,
        )

    def allow_float(
        self,
        value: bool = True,
        *,
        domain: str = "primitive",
        group: str | None = None,
        name: str | None = None,
    ) -> "NodeRef":
        """Marks geometry with semantic `@allow_float` waiver for intentional floating parts."""
        return self.attrib_create(
            domain=domain,
            attr_name="allow_float",
            value=bool(value),
            group=group,
            name=name,
        )

    def allow_intersect(
        self,
        value: bool = True,
        *,
        domain: str = "primitive",
        group: str | None = None,
        name: str | None = None,
    ) -> "NodeRef":
        """Marks geometry with semantic `@allow_intersect` waiver for intentional weld/overlap joints."""
        return self.attrib_create(
            domain=domain,
            attr_name="allow_intersect",
            value=bool(value),
            group=group,
            name=name,
        )

    def allow_intersect_with(
        self,
        targets: str | Sequence[str],
        *,
        domain: str = "primitive",
        group: str | None = None,
        name: str | None = None,
    ) -> "NodeRef":
        """Marks geometry with a scoped `@allow_intersect_with` waiver targeting specific partner groups/materials."""
        target_str = (
            targets
            if isinstance(targets, str)
            else ",".join(str(t).strip() for t in targets if str(t).strip())
        )
        return self.attrib_create(
            domain=domain,
            attr_name="allow_intersect_with",
            value=target_str,
            group=group,
            name=name,
        )

    # Modeling
    def transform(
        self,
        *,
        translate: Sequence[Any] | None = None,
        rotate_deg: Sequence[Any] | None = None,
        scale: Sequence[Any] | None = None,
        uniform_scale: Any = None,
        pivot: Sequence[Any] | None = None,
        align: str | None = None,
        group: str | None = None,
        name: str | None = None,
    ) -> "NodeRef":
        return self._owner.transform(
            self,
            translate=translate,
            rotate_deg=rotate_deg,
            scale=scale,
            uniform_scale=uniform_scale,
            pivot=pivot,
            align=align,
            group=group,
            name=name,
        )

    def duplicate(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.duplicate(self, name=name, **params)

    def triangulate(self, *, name: str | None = None) -> "NodeRef":
        return self._owner.triangulate(self, name=name)

    def fuse(self, *, distance: Any = None, name: str | None = None) -> "NodeRef":
        return self._owner.fuse(self, distance=distance, name=name)

    def blast(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.blast(self, name=name, **params)

    def extrude(self, *holes: Any, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.extrude(self, *holes, name=name, **params)

    def subdivide(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.subdivide(self, name=name, **params)

    def normals(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.normals(self, name=name, **params)

    def deform(self, backbone_curve: Any = None, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.deform(self, backbone_curve, name=name, **params)

    def mirror(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.mirror(self, name=name, **params)

    # Selection
    def group_by_bounds(self, *, group_name: str, min: Sequence[Any] | None = None, max: Sequence[Any] | None = None, domain: str | None = None, invert: bool | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.group_by_bounds(self, group_name=group_name, min=min, max=max, domain=domain, invert=invert, name=name)

    def group_by_expr(self, *, group_name: str, expr: str, domain: str | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.group_by_expr(self, group_name=group_name, expr=expr, domain=domain, name=name)

    def group_combine(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.group_combine(self, name=name, **params)

    # Attributes
    def attrib_create(self, *, attr_name: Any, value: Any, domain: str | None = None, attr_type: str | None = None, group: str | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.attrib_create(self, domain=domain, attr_name=attr_name, value=value, attr_type=attr_type, group=group, name=name)

    def attrib_promote(self, *, attr_name: Any, from_domain: str | None = None, to_domain: str | None = None, method: str | None = None, new_name: str | None = None, delete_original: bool | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.attrib_promote(self, attr_name=attr_name, from_domain=from_domain, to_domain=to_domain, method=method, new_name=new_name, delete_original=delete_original, name=name)

    def attrib_expr(self, *, expr: str, domain: str | None = None, group: str | None = None, attr_name: Any = None, name: str | None = None) -> "NodeRef":
        return self._owner.attrib_expr(self, expr=expr, domain=domain, group=group, attr_name=attr_name, name=name)

    def attrib_noise(self, *, attr_name: Any = None, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.attrib_noise(self, attr_name=attr_name, name=name, **params)

    def measure(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.measure(self, name=name, **params)

    def attrib_blur(self, *, attr_name: Any, domain: str | None = None, group: str | None = None, iterations: Any = None, weight: Any = None, pin_boundary: bool | None = None, respect_material_seams: bool | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.attrib_blur(self, attr_name=attr_name, domain=domain, group=group, iterations=iterations, weight=weight, pin_boundary=pin_boundary, respect_material_seams=respect_material_seams, name=name)

    def attrib_occlusion(self, occluder: Any = None, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.attrib_occlusion(self, occluder, name=name, **params)

    def attrib_falloff(self, source: Any = None, *, attr_name: Any = None, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.attrib_falloff(self, source, attr_name=attr_name, name=name, **params)

    # Curves & spatial
    def curve(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.curve(self, name=name, **params)

    def resample(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.resample(self, name=name, **params)

    def sweep(self, profile: Any = None, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.sweep(self, profile, name=name, **params)

    def revolve(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.revolve(self, name=name, **params)

    def loft(self, *extra_profiles: Any, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.loft(self, *extra_profiles, name=name, **params)

    def shortest_path(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.shortest_path(self, name=name, **params)

    def extract_curves(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.extract_curves(self, name=name, **params)

    def orient_frame(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.orient_frame(self, name=name, **params)

    def offset_curve(self, clip_curve: Any = None, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.offset_curve(self, clip_curve, name=name, **params)

    def scatter(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.scatter(self, name=name, **params)

    def ray_project(self, target_surface: Any, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.ray_project(self, target_surface, name=name, **params)

    def surface_sample(self, target_surface: Any, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.surface_sample(self, target_surface, name=name, **params)

    def segment_regions(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.segment_regions(self, name=name, **params)

    def copy_to_points(
        self,
        *args: Any,
        points: Any = None,
        name: str | None = None,
        **params: Any,
    ) -> "NodeRef":
        if points is not None:
            return self._owner.copy_to_points(self, *args, points=points, name=name, **params)
        if len(args) == 1:
            return self._owner.copy_to_points(self, points=args[0], name=name, **params)
        if len(args) >= 2:
            raise ValueError(
                "When passing multiple prototypes to NodeRef.copy_to_points, pass target points via keyword `points=...`"
            )
        raise ValueError("copy_to_points requires target points (`proto.copy_to_points(pts)` or `points=pts`)")

    # Hard surface, organic & composition
    def bevel(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.bevel(self, name=name, **params)

    def thicken(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.thicken(self, name=name, **params)

    def uv_project(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.uv_project(self, name=name, **params)

    def uv_unwrap(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.uv_unwrap(self, name=name, **params)

    def boolean(self, *cutters: Any, mode: str = "union", cut_material: str | None = None, crease_angle_deg: float | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.boolean(self, *cutters, mode=mode, cut_material=cut_material, crease_angle_deg=crease_angle_deg, name=name)

    def clip(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.clip(self, name=name, **params)

    def voronoi_fracture(self, seed_points: Any, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.voronoi_fracture(self, seed_points, name=name, **params)

    def sdf_remesh(self, *other_solids: Any, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.sdf_remesh(self, *other_solids, name=name, **params)

    def convex_decomposition(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.convex_decomposition(self, name=name, **params)

    def space_colonization(self, attractor_points: Any, obstacle_mesh: Any = None, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.space_colonization(self, attractor_points, obstacle_mesh, name=name, **params)

    def points_to_markers(self, *, name: str | None = None, **params: Any) -> "NodeRef":
        return self._owner.points_to_markers(self, name=name, **params)

    def call(self, subgraph: "Subgraph | str", *extra_inputs: Any, args: Mapping[str, Any] | None = None, name: str | None = None, register: bool = True) -> "NodeRef":
        return self._owner.call(subgraph, self, *extra_inputs, args=args, name=name, register=register)

    def subgraph_file(self, path: str | Path, *extra_inputs: Any, args: Mapping[str, Any] | None = None, name: str | None = None) -> "NodeRef":
        return self._owner.subgraph_file(path, self, *extra_inputs, args=args, name=name)

    def subgraph(self, subgraph_or_path: "Subgraph | str | Path", *extra_inputs: Any, args: Mapping[str, Any] | None = None, name: str | None = None, external: bool = False) -> "NodeRef":
        return self._owner.subgraph(subgraph_or_path, self, *extra_inputs, args=args, name=name, external=external)

    def for_each(
        self,
        subgraph_or_path: "Subgraph | str | Path",
        *extra_inputs: Any,
        piece_attrib: str | None = None,
        group: str | None = None,
        align_to_local_frame: bool | None = None,
        frame_alignment: str | None = None,
        keep_unselected: bool | None = None,
        max_pieces: int | None = None,
        tag_piece_index: bool | None = None,
        on_error: str | None = None,
        on_empty: str | None = None,
        args: Mapping[str, Any] | None = None,
        name: str | None = None,
        external: bool = False,
        register: bool = True,
    ) -> "NodeRef":
        return self._owner.for_each(
            subgraph_or_path,
            self,
            *extra_inputs,
            piece_attrib=piece_attrib,
            group=group,
            align_to_local_frame=align_to_local_frame,
            frame_alignment=frame_alignment,
            keep_unselected=keep_unselected,
            max_pieces=max_pieces,
            tag_piece_index=tag_piece_index,
            on_error=on_error,
            on_empty=on_empty,
            args=args,
            name=name,
            external=external,
            register=register,
        )


# ---------------------------------------------------------------------------
# Shared DAG builder base
# ---------------------------------------------------------------------------


class _GraphBuilder:
    """Shared node-creation and operator API for both `Graph` and `Subgraph`."""

    def __init__(
        self,
        *,
        params: Mapping[str, Any] | None = None,
        inspection: Inspection | Mapping[str, Any] | None = None,
    ) -> None:
        self._params: dict[str, Any] = {}
        self._subgraphs: dict[str, "Subgraph"] = {}
        self._nodes: dict[str, dict[str, Any]] = {}
        self._node_counters: dict[str, int] = {}
        self._output: OutputSpec | None = None
        self._inspection: Inspection | None = None
        if params:
            for k, v in params.items():
                self.param(k, v)
        if inspection is not None:
            self.set_inspection(inspection)

    def set_inspection(self, inspection: Inspection | Mapping[str, Any]) -> "_GraphBuilder":
        if isinstance(inspection, Inspection):
            self._inspection = inspection
        elif isinstance(inspection, Mapping):
            self._inspection = Inspection(**dict(inspection))
        else:
            raise TypeError(f"Expected Inspection or dict, got {type(inspection).__name__}")
        return self

    def param(
        self,
        name: str,
        default: Any,
        *,
        min: float | int | None = None,
        max: float | int | None = None,
        step: float | int | None = None,
        choices: Sequence[Any] | None = None,
        description: str | None = None,
    ) -> ParamRef:
        """Declares a top-level (or subgraph) parameter and returns its typed `ParamRef`.

        Accepts either a plain default value, a `ParamSpec`, or rich keyword bounds/choices/description
        emitted as `[params.<name>]` in HDA TOML.
        """
        if not name or not _IDENT_RE.fullmatch(name):
            raise ValueError(
                f"Invalid parameter name {name!r}; must match [A-Za-z_][A-Za-z0-9_]*"
            )
        if name in _RESERVED_PARAM_NAMES:
            raise ValueError(f"Parameter name {name!r} collides with a reserved expression literal")
        if name in self._params:
            raise ValueError(f"Duplicate parameter name: {name!r}")
        if isinstance(default, ParamSpec):
            spec = ParamSpec(
                default=default.default,
                min=default.min if min is None else min,
                max=default.max if max is None else max,
                step=default.step if step is None else step,
                choices=default.choices if choices is None else list(choices),
                description=default.description if description is None else description,
            )
            self._params[name] = spec.to_dict()
        elif isinstance(default, Mapping) and "default" in default:
            self._params[name] = resolve_ir_value(dict(default))
        elif any(v is not None for v in (min, max, step, choices, description)):
            spec = ParamSpec(
                default=default,
                min=min,
                max=max,
                step=step,
                choices=list(choices) if choices is not None else None,
                description=description,
            )
            self._params[name] = spec.to_dict()
        else:
            self._params[name] = resolve_ir_value(default)
        return ParamRef(name)

    def get_param(self, name: str) -> ParamRef:
        if name not in self._params:
            raise KeyError(f"Parameter {name!r} is not declared")
        return ParamRef(name)

    def add_subgraph(self, subgraph: "Subgraph", *, name: str | None = None) -> "Subgraph":
        key = name or subgraph.name
        if not key:
            raise ValueError("Subgraph name must be non-empty")
        if key in self._subgraphs:
            raise ValueError(f"Duplicate subgraph name: {key!r}")
        self._subgraphs[key] = subgraph
        return subgraph

    def _alloc_name(self, prefix: str, explicit: str | None) -> str:
        if explicit is not None:
            if not explicit.strip():
                raise ValueError("Explicit node name must be non-empty")
            if explicit in self._nodes:
                raise ValueError(f"Duplicate node name: {explicit!r}")
            return explicit
        base = _sanitize_name(prefix)
        idx = self._node_counters.get(base, 0) + 1
        while f"{base}_{idx}" in self._nodes:
            idx += 1
        self._node_counters[base] = idx
        return f"{base}_{idx}"

    def _resolve_input(self, inp: Any) -> str:
        if isinstance(inp, NodeRef):
            if inp._owner is not self:
                raise ValueError(
                    f"Cannot connect node {inp.name!r} from a different Graph/Subgraph"
                )
            return inp.name
        if isinstance(inp, InputPortRef):
            return inp.to_ir_input()
        if isinstance(inp, str):
            return inp
        raise TypeError(f"Invalid node input type: {type(inp).__name__}")

    def _add_node(
        self,
        op: str,
        inputs: Sequence[Any],
        *,
        node_name: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> NodeRef:
        if not op or not op.strip():
            raise ValueError("Operator name must be non-empty")
        resolved_inputs = [self._resolve_input(i) for i in _flatten_inputs(inputs)]
        alloc_name = self._alloc_name(op, node_name)
        definition: dict[str, Any] = {"op": op}
        if resolved_inputs:
            definition["inputs"] = resolved_inputs
        if params:
            definition.update(_clean_kwargs(params))
        self._nodes[alloc_name] = definition
        return NodeRef(self, alloc_name)

    def node(
        self,
        op: str,
        *inputs: Any,
        name: str | None = None,
        attr_name: Any = None,
        **params: Any,
    ) -> NodeRef:
        """Creates a raw Graph IR node for any operator or alias (`attr_name` maps to `params["name"]`)."""
        merged = dict(params)
        if attr_name is not None:
            merged["name"] = attr_name
        return self._add_node(op, inputs, node_name=name, params=merged)

    def ref(self, node_name: str) -> NodeRef:
        if node_name not in self._nodes:
            raise KeyError(f"Unknown node {node_name!r}")
        return NodeRef(self, node_name)

    def set_output(
        self,
        target: NodeRef | str,
        *,
        assertions: str | Sequence[Any] | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> OutputSpec:
        target_name = self._resolve_input(target) if isinstance(target, NodeRef) else target
        if target_name not in self._nodes:
            raise KeyError(f"Output target node {target_name!r} does not exist in graph")
        spec = OutputSpec(
            target=target_name,
            assertions=_flatten_assertions(assertions),
            extras=dict(extras) if extras else None,
        )
        self._output = spec
        return spec

    def add_assertions(self, *rules: str | Sequence[Any]) -> None:
        if self._output is None:
            raise ValueError("Call set_output(target) before add_assertions(...)")
        self._output.assertions.extend(_flatten_assertions(rules))

    # -----------------------------------------------------------------------
    # Primitives (0 inputs)
    # -----------------------------------------------------------------------

    def box(
        self,
        size: Any = None,
        *,
        center: Any = None,
        divisions: Any = None,
        grounded: bool = False,
        name: str | None = None,
    ) -> NodeRef:
        resolved_size: Any = [1.0, 1.0, 1.0] if size is None else _vec_or_expr(size)
        if grounded and center is None:
            if isinstance(resolved_size, _ExprBase):
                center = [0.0, resolved_size.y * 0.5, 0.0]
            elif isinstance(resolved_size, str) and resolved_size.startswith("$"):
                inner = (
                    resolved_size[6:-1].strip()
                    if resolved_size.startswith("$eval(") and resolved_size.endswith(")")
                    else resolved_size[1:]
                )
                center = [0.0, EvalExpr(f"({inner}).y * 0.5"), 0.0]
            else:
                center = [0.0, _half_scalar(resolved_size[1]), 0.0]
        return self.node(
            "box",
            name=name,
            size=resolved_size,
            center=_vec_or_expr(center),
            divisions=_vec_or_expr(divisions),
        )

    def grid(
        self,
        *,
        size: Any = None,
        rows: Any = None,
        cols: Any = None,
        center: Any = None,
        orientation: str | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self.node(
            "grid",
            name=name,
            size=_vec_or_expr(size),
            rows=rows,
            cols=cols,
            center=_vec_or_expr(center),
            orientation=orientation,
        )

    def sphere(
        self,
        *,
        radius: Any = None,
        center: Any = None,
        kind: str | None = None,
        subdivisions: Any = None,
        rows: Any = None,
        cols: Any = None,
        name: str | None = None,
    ) -> NodeRef:
        return self.node(
            "sphere",
            name=name,
            radius=radius,
            center=_vec_or_expr(center),
            kind=kind,
            subdivisions=subdivisions,
            rows=rows,
            cols=cols,
        )

    def cylinder(
        self,
        *,
        radius: Any = None,
        radius_top: Any = None,
        height: Any = None,
        segments: Any = None,
        height_segments: Any = None,
        caps: bool | None = None,
        center: Any = None,
        axis: str = "y",
        grounded: bool = False,
        name: str | None = None,
    ) -> NodeRef:
        ax = axis.strip().lower()
        if ax not in ("x", "y", "z"):
            raise ValueError(f"cylinder axis must be 'x', 'y', or 'z', got {axis!r}")
        if ax == "y":
            if grounded and center is None:
                h = 1.0 if height is None else height
                center = [0.0, _half_scalar(h), 0.0]
            return self.node(
                "cylinder",
                name=name,
                radius=radius,
                radius_top=radius_top,
                height=height,
                segments=segments,
                height_segments=height_segments,
                caps=caps,
                center=_vec_or_expr(center),
            )
        # Axis-oriented cylinder along X or Z: emit origin-centered Y cylinder then rotate + translate.
        raw_name = f"{name}__raw" if name else None
        cyl = self.node(
            "cylinder",
            name=raw_name,
            radius=radius,
            radius_top=radius_top,
            height=height,
            segments=segments,
            height_segments=height_segments,
            caps=caps,
            center=[0.0, 0.0, 0.0],
        )
        rot = [0.0, 0.0, -90.0] if ax == "x" else [90.0, 0.0, 0.0]
        if grounded and center is None:
            return cyl.transform(rotate_deg=rot, align="ground", name=name)
        return cyl.transform(
            rotate_deg=rot,
            translate=_vec_or_expr(center) if center is not None else None,
            name=name,
        )

    def stadium(
        self,
        length: Any,
        width: Any,
        thickness: Any,
        *,
        axis: str = "y",
        center: Any = None,
        grounded: bool = False,
        chamfer: Any = 0.0,
        samples: Any = 32,
        name: str | None = None,
    ) -> NodeRef:
        """Create a watertight rounded-slot / obround solid (zero 3D booleans)."""
        return self.perforated_plate(
            length,
            width,
            thickness,
            corner_radius=_half_scalar(width),
            holes=(),
            axis=axis,
            center=center,
            grounded=grounded,
            chamfer=chamfer,
            samples=samples,
            name=name,
        )

    def perforated_plate(
        self,
        width: Any,
        depth: Any,
        thickness: Any,
        *,
        corner_radius: Any = 0.0,
        holes: Sequence[Any] = (),
        axis: str = "y",
        center: Any = None,
        grounded: bool = False,
        chamfer: Any = 0.0,
        samples: Any = 32,
        hole_sides: Any = 16,
        name: str | None = None,
    ) -> NodeRef:
        """Create a watertight plate with optional rounded corners, chamfers, and 0+ through-holes
        using a single multi-input hole-punched `extrude` (zero 3D CSG booleans!).

        Each item in `holes` may be:
        - `(u, v, radius)` or `(u, v, radius, sides)` in the plate's local 2D plane (`XZ` before axis rotation),
        - a dict `{"u": ..., "v": ..., "radius": ..., "sides": ...}`, or
        - an existing closed `NodeRef` curve lying in the `Y = 0` plane.
        """
        ax = axis.strip().lower()
        if ax not in ("x", "y", "z"):
            raise ValueError(f"perforated_plate axis must be 'x', 'y', or 'z', got {axis!r}")
        prefix = _sanitize_name(name) if name else None
        outer_curve = self.curve(
            mode="rounded_rect",
            width=width,
            depth=depth,
            corner_radius=corner_radius,
            center=[0.0, 0.0, 0.0],
            samples=samples,
            name=f"{prefix}__outer" if prefix else None,
        )
        hole_nodes: list[NodeRef] = []
        for idx, h in enumerate(holes):
            if isinstance(h, NodeRef):
                hole_nodes.append(h)
            elif isinstance(h, Mapping):
                u = h.get("u", h.get("x", 0.0))
                v = h.get("v", h.get("z", 0.0))
                r = h["radius"]
                s = h.get("sides", hole_sides)
                hole_nodes.append(
                    self.curve(
                        mode="ngon",
                        center=[u, 0.0, v],
                        radius=r,
                        sides=s,
                        name=f"{prefix}__hole_{idx}" if prefix else None,
                    )
                )
            elif isinstance(h, Sequence) and not isinstance(h, (str, bytes, bytearray)) and len(h) in (3, 4):
                u, v, r = h[0], h[1], h[2]
                s = h[3] if len(h) == 4 else hole_sides
                hole_nodes.append(
                    self.curve(
                        mode="ngon",
                        center=[u, 0.0, v],
                        radius=r,
                        sides=s,
                        name=f"{prefix}__hole_{idx}" if prefix else None,
                    )
                )
            else:
                raise TypeError(
                    "perforated_plate holes items must be (u, v, radius[, sides]), dict, or NodeRef"
                )

        t_expr = _as_scalar_expr(thickness)
        ch_expr = 0.0 if chamfer is None else _as_scalar_expr(chamfer)
        if isinstance(ch_expr, (int, float)):
            if ch_expr < 0.0:
                raise ValueError(f"perforated_plate chamfer must be >= 0, got {ch_expr!r}")
            if ch_expr > 0.0:
                if isinstance(t_expr, (int, float)) and ch_expr >= t_expr:
                    raise ValueError(
                        f"perforated_plate chamfer ({ch_expr}) must be < thickness ({t_expr})"
                    )
                extr_kwargs: dict[str, Any] = {
                    "steps": [[0.0, t_expr - ch_expr], [ch_expr, ch_expr]]
                }
            else:
                extr_kwargs = {"distance": t_expr}
        else:
            # Guard parametric chamfer so runtime 0 or >= thickness never produces degenerate steps.
            from .expr import expr_clamp, expr_max

            safe_ch = expr_clamp(ch_expr, 1e-5, t_expr * 0.49)
            extr_kwargs = {
                "steps": [[0.0, expr_max(t_expr - safe_ch, 1e-5)], [safe_ch, safe_ch]]
            }

        need_xform = ax != "y" or center is not None or not grounded
        solid = self.extrude(
            outer_curve,
            *hole_nodes,
            name=f"{prefix}__extr" if (prefix and need_xform) else name,
            **extr_kwargs,
        )
        if not need_xform:
            return solid

        # Center thickness around local Y=0 consistently across all axes (`x`, `y`, `z`).
        half_t = _half_scalar(t_expr)
        if ax == "y":
            if grounded and center is None:
                return solid.transform(align="ground", name=name)
            if center is None:
                return solid.transform(translate=[0.0, -half_t, 0.0], name=name)
            if isinstance(center, Sequence) and not isinstance(center, (str, _ExprBase)):
                cy = _as_scalar_expr(center[1]) - half_t
                return solid.transform(
                    translate=[_as_scalar_expr(center[0]), cy, _as_scalar_expr(center[2])],
                    name=name,
                )
            centered = solid.transform(
                translate=[0.0, -half_t, 0.0],
                name=f"{prefix}__ctr" if prefix else None,
            )
            return centered.transform(translate=_vec_or_expr(center), name=name)

        rot = [0.0, 0.0, -90.0] if ax == "x" else [90.0, 0.0, 0.0]
        centered = solid.transform(
            translate=[0.0, -half_t, 0.0],
            name=f"{prefix}__ctr" if prefix else None,
        )
        if grounded and center is None:
            return centered.transform(rotate_deg=rot, align="ground", name=name)
        return centered.transform(
            rotate_deg=rot,
            translate=_vec_or_expr(center) if center is not None else None,
            name=name,
        )

    def link_between(
        self,
        p0: Sequence[Any],
        p1: Sequence[Any],
        *,
        radius: Any = 0.01,
        sides: Any = 16,
        caps: bool = True,
        name: str | None = None,
    ) -> NodeRef:
        """Connect any two 3D points `p0 -> p1` (static or `$eval` parametric!) with a watertight
        cylindrical rod/strut using native `curve` + `sweep` + crisp FWN end-cap normals."""
        prefix = _sanitize_name(name) if name else None
        backbone = self.curve(
            mode="polyline",
            points=[_vec_or_expr(p0), _vec_or_expr(p1)],
            samples=2,
            name=f"{prefix}__path" if prefix else None,
        )
        swept = self.sweep(
            backbone,
            radius=radius,
            sides=sides,
            caps=caps,
            name=f"{prefix}__sweep" if prefix else None,
        )
        return swept.normals(mode="face_weighted", crease_angle_deg=42.0, name=name)

    def beam_between(
        self,
        p0: Sequence[Any],
        p1: Sequence[Any],
        *,
        width: Any = 0.03,
        height: Any = 0.02,
        corner_radius: Any = 0.004,
        samples: Any = 16,
        caps: bool = True,
        name: str | None = None,
    ) -> NodeRef:
        """Connect any two 3D points `p0 -> p1` (static or `$eval` parametric!) with a watertight
        outward-oriented rounded rectangular boom using native 2-input `sweep` + crisp FWN normals."""
        prefix = _sanitize_name(name) if name else None
        backbone = self.curve(
            mode="polyline",
            points=[_vec_or_expr(p0), _vec_or_expr(p1)],
            samples=2,
            name=f"{prefix}__path" if prefix else None,
        )
        # `rounded_rect` emits a CCW loop in XZ, which `eval_sweep` reads directly as CCW 2D `(x, z)`
        # preserving outward winding (rotating +90 around X would flip it CW/inside-out!).
        profile_xz = self.curve(
            mode="rounded_rect",
            width=width,
            depth=height,
            corner_radius=corner_radius,
            samples=samples,
            name=f"{prefix}__prof" if prefix else None,
        )
        swept = self.sweep(
            backbone,
            profile_xz,
            caps=caps,
            name=f"{prefix}__sweep" if prefix else None,
        )
        return swept.normals(mode="face_weighted", crease_angle_deg=42.0, name=name)

    def import_glb(self, path: str | Path, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("import_glb", name=name, path=str(path), **params)

    def import_obj(self, path: str | Path, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("import_obj", name=name, path=str(path), **params)

    # -----------------------------------------------------------------------
    # Modeling
    # -----------------------------------------------------------------------

    def transform(
        self,
        inp: Any,
        *,
        translate: Any = None,
        rotate_deg: Any = None,
        scale: Any = None,
        uniform_scale: Any = None,
        pivot: Any = None,
        align: str | None = None,
        group: str | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self.node(
            "transform",
            inp,
            name=name,
            translate=_vec_or_expr(translate),
            rotate_deg=_vec_or_expr(rotate_deg),
            scale=_vec_or_expr(scale),
            uniform_scale=uniform_scale,
            pivot=_vec_or_expr(pivot),
            align=align,
            group=group,
        )

    def merge(self, *inputs: Any, source_attrib: str | None = None, name: str | None = None) -> NodeRef:
        flat = _flatten_inputs(inputs)
        if not flat:
            raise ValueError("merge requires at least 1 input node")
        if len(flat) == 1 and isinstance(flat[0], NodeRef) and name is None and source_attrib is None:
            self._resolve_input(flat[0])
            return flat[0]
        return self.node("merge", flat, name=name, source_attrib=source_attrib)

    def duplicate(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("duplicate", inp, name=name, **params)

    def triangulate(self, inp: Any, *, name: str | None = None) -> NodeRef:
        return self.node("triangulate", inp, name=name)

    def fuse(self, inp: Any, *, distance: Any = None, name: str | None = None) -> NodeRef:
        return self.node("fuse", inp, name=name, distance=distance)

    def blast(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("blast", inp, name=name, **params)

    def extrude(self, inp: Any, *holes: Any, name: str | None = None, **params: Any) -> NodeRef:
        flat_holes = _flatten_inputs(holes)
        ins: Any = [inp, *flat_holes] if flat_holes else inp
        return self.node("extrude", ins, name=name, **params)

    def subdivide(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("subdivide", inp, name=name, **params)

    def normals(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("normals", inp, name=name, **params)

    def deform(self, inp: Any, backbone_curve: Any = None, *, name: str | None = None, **params: Any) -> NodeRef:
        ins = [inp, backbone_curve] if backbone_curve is not None else [inp]
        return self.node("deform", ins, name=name, **params)

    def mirror(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("mirror", inp, name=name, **params)

    # -----------------------------------------------------------------------
    # Selection
    # -----------------------------------------------------------------------

    def group_by_bounds(
        self,
        inp: Any,
        *,
        group_name: str,
        min: Any = None,
        max: Any = None,
        domain: str | None = None,
        invert: bool | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self.node(
            "group_by_bounds",
            inp,
            name=name,
            group_name=group_name,
            min=_vec_or_expr(min),
            max=_vec_or_expr(max),
            domain=domain,
            invert=invert,
        )

    def group_by_expr(
        self,
        inp: Any,
        *,
        group_name: str,
        expr: str,
        domain: str | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self.node("group_by_expr", inp, name=name, group_name=group_name, expr=expr, domain=domain)

    def group_combine(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("group_combine", inp, name=name, **params)

    # -----------------------------------------------------------------------
    # Attributes
    # -----------------------------------------------------------------------

    def attrib_create(
        self,
        inp: Any,
        *,
        attr_name: Any,
        value: Any,
        domain: str | None = None,
        attr_type: str | None = None,
        group: str | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self._add_node(
            "attrib_create",
            [inp],
            node_name=name,
            params={
                "domain": domain,
                "name": attr_name,
                "attr_type": attr_type,
                "group": group,
                "value": value,
            },
        )

    def attrib_promote(
        self,
        inp: Any,
        *,
        attr_name: Any,
        from_domain: str | None = None,
        to_domain: str | None = None,
        method: str | None = None,
        new_name: str | None = None,
        delete_original: bool | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self._add_node(
            "attrib_promote",
            [inp],
            node_name=name,
            params={
                "name": attr_name,
                "from_domain": from_domain,
                "to_domain": to_domain,
                "method": method,
                "new_name": new_name,
                "delete_original": delete_original,
            },
        )

    def attrib_expr(
        self,
        inp: Any,
        *,
        expr: str,
        domain: str | None = None,
        group: str | None = None,
        attr_name: Any = None,
        name: str | None = None,
    ) -> NodeRef:
        extra: dict[str, Any] = {"expr": expr, "domain": domain, "group": group}
        if attr_name is not None:
            extra["name"] = attr_name
        return self._add_node("attrib_expr", [inp], node_name=name, params=extra)

    def attrib_noise(
        self,
        inp: Any,
        *,
        attr_name: Any = None,
        name: str | None = None,
        **params: Any,
    ) -> NodeRef:
        extra = dict(params)
        if attr_name is not None:
            extra["name"] = attr_name
        return self._add_node("attrib_noise", [inp], node_name=name, params=extra)

    def measure(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("measure", inp, name=name, **params)

    def attrib_blur(
        self,
        inp: Any,
        *,
        attr_name: Any,
        domain: str | None = None,
        group: str | None = None,
        iterations: Any = None,
        weight: Any = None,
        pin_boundary: bool | None = None,
        respect_material_seams: bool | None = None,
        name: str | None = None,
    ) -> NodeRef:
        return self._add_node(
            "attrib_blur",
            [inp],
            node_name=name,
            params={
                "name": attr_name,
                "domain": domain,
                "group": group,
                "iterations": iterations,
                "weight": weight,
                "pin_boundary": pin_boundary,
                "respect_material_seams": respect_material_seams,
            },
        )

    def attrib_occlusion(self, target_mesh: Any, occluder_mesh: Any = None, *, name: str | None = None, **params: Any) -> NodeRef:
        ins = [target_mesh, occluder_mesh] if occluder_mesh is not None else [target_mesh]
        return self.node("attrib_occlusion", ins, name=name, **params)

    def attrib_falloff(
        self,
        target_mesh: Any,
        source_geo: Any = None,
        *,
        attr_name: Any = None,
        name: str | None = None,
        **params: Any,
    ) -> NodeRef:
        ins = [target_mesh, source_geo] if source_geo is not None else [target_mesh]
        extra = dict(params)
        if attr_name is not None:
            extra["name"] = attr_name
        return self._add_node("attrib_falloff", ins, node_name=name, params=extra)

    # -----------------------------------------------------------------------
    # Curves & spatial
    # -----------------------------------------------------------------------

    def curve(self, point_source: Any = None, *, name: str | None = None, **params: Any) -> NodeRef:
        ins = [point_source] if point_source is not None else []
        return self.node("curve", ins, name=name, **params)

    def resample(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("resample", inp, name=name, **params)

    def sweep(self, backbone: Any, profile: Any = None, *, name: str | None = None, **params: Any) -> NodeRef:
        ins = [backbone, profile] if profile is not None else [backbone]
        return self.node("sweep", ins, name=name, **params)

    def revolve(self, profile: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("revolve", profile, name=name, **params)

    def loft(self, *profiles: Any, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("loft", _flatten_inputs(profiles), name=name, **params)

    def shortest_path(self, surface_mesh: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("shortest_path", surface_mesh, name=name, **params)

    def extract_curves(self, surface_mesh: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("extract_curves", surface_mesh, name=name, **params)

    def orient_frame(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("orient_frame", inp, name=name, **params)

    def offset_curve(
        self,
        curves: Any,
        clip_curve: Any = None,
        *,
        name: str | None = None,
        **params: Any,
    ) -> NodeRef:
        ins = [curves, clip_curve] if clip_curve is not None else [curves]
        return self.node("offset_curve", ins, name=name, **params)

    def scatter(self, surface_mesh: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("scatter", surface_mesh, name=name, **params)

    def ray_project(self, source_points: Any, target_surface: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("ray_project", source_points, target_surface, name=name, **params)

    def surface_sample(self, source: Any, target_surface: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("surface_sample", source, target_surface, name=name, **params)

    def segment_regions(self, surface_mesh: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("segment_regions", surface_mesh, name=name, **params)

    def copy_to_points(self, *prototypes: Any, points: Any, name: str | None = None, **params: Any) -> NodeRef:
        proto_list = _flatten_inputs(prototypes)
        if not proto_list:
            raise ValueError("copy_to_points requires at least 1 prototype input")
        return self.node("copy_to_points", *proto_list, points, name=name, **params)

    # -----------------------------------------------------------------------
    # Hard surface & organic & composition
    # -----------------------------------------------------------------------

    def bevel(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("bevel", inp, name=name, **params)

    def thicken(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("thicken", inp, name=name, **params)

    def uv_project(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("uv_project", inp, name=name, **params)

    def uv_unwrap(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("uv_unwrap", inp, name=name, **params)

    def boolean(
        self,
        *inputs: Any,
        mode: str = "union",
        cut_material: str | None = None,
        crease_angle_deg: float | None = None,
        name: str | None = None,
    ) -> NodeRef:
        flat = _flatten_inputs(inputs)
        if len(flat) < 2:
            raise ValueError("boolean requires at least 2 inputs")
        return self.node(
            "boolean",
            flat,
            name=name,
            mode=mode,
            cut_material=cut_material,
            crease_angle_deg=crease_angle_deg,
        )

    def clip(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("clip", inp, name=name, **params)

    def voronoi_fracture(self, target_solid: Any, seed_points: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("voronoi_fracture", target_solid, seed_points, name=name, **params)

    def sdf_remesh(self, *solids: Any, name: str | None = None, **params: Any) -> NodeRef:
        flat = _flatten_inputs(solids)
        if not flat:
            raise ValueError("sdf_remesh requires at least 1 solid input")
        return self.node("sdf_remesh", flat, name=name, **params)

    def convex_decomposition(self, inp: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("convex_decomposition", inp, name=name, **params)

    def space_colonization(
        self,
        seed_points: Any,
        attractor_points: Any,
        obstacle_mesh: Any = None,
        *,
        name: str | None = None,
        **params: Any,
    ) -> NodeRef:
        ins = [seed_points, attractor_points]
        if obstacle_mesh is not None:
            ins.append(obstacle_mesh)
        return self.node("space_colonization", ins, name=name, **params)

    def points_to_markers(self, marker_points: Any, *, name: str | None = None, **params: Any) -> NodeRef:
        return self.node("points_to_markers", marker_points, name=name, **params)

    def call(
        self,
        subgraph: "Subgraph | str",
        *inputs: Any,
        args: Mapping[str, Any] | None = None,
        name: str | None = None,
        register: bool = True,
    ) -> NodeRef:
        """Invokes an inline `Subgraph` (auto-registering it if not yet registered)."""
        if isinstance(subgraph, Subgraph):
            if subgraph is self:
                raise ValueError(f"Recursive subgraph call to {subgraph.name!r} is not allowed")
            sg_name = subgraph.name
            if sg_name in self._subgraphs and self._subgraphs[sg_name] is not subgraph:
                raise ValueError(
                    f"Conflicting Subgraph objects share name {sg_name!r}; rename or register explicitly"
                )
            if register and sg_name not in self._subgraphs:
                self.add_subgraph(subgraph)
        else:
            sg_name = subgraph
        return self.node(
            "subgraph",
            _flatten_inputs(inputs),
            name=name,
            subgraph=sg_name,
            args=dict(args) if args else None,
        )

    def subgraph_file(
        self,
        path: str | Path,
        *inputs: Any,
        args: Mapping[str, Any] | None = None,
        name: str | None = None,
    ) -> NodeRef:
        """Invokes an external `.toml`/`.json` subgraph module."""
        return self.node(
            "subgraph",
            _flatten_inputs(inputs),
            name=name,
            path=str(path),
            args=dict(args) if args else None,
        )

    def for_each(
        self,
        subgraph_or_path: "Subgraph | str | Path",
        *inputs: Any,
        piece_attrib: str | None = None,
        group: str | None = None,
        align_to_local_frame: bool | None = None,
        frame_alignment: str | None = None,
        keep_unselected: bool | None = None,
        max_pieces: int | None = None,
        tag_piece_index: bool | None = None,
        on_error: str | None = None,
        on_empty: str | None = None,
        args: Mapping[str, Any] | None = None,
        name: str | None = None,
        external: bool = False,
        register: bool = True,
    ) -> NodeRef:
        """Partitions input 0 by `piece_attrib` and runs `subgraph_or_path` independently per piece."""
        flat = _flatten_inputs(inputs)
        if not flat:
            raise ValueError("for_each requires at least 1 input node")
        extra_kw: dict[str, Any] = {}
        if isinstance(subgraph_or_path, Subgraph):
            if subgraph_or_path is self:
                raise ValueError(f"Recursive for_each call to {subgraph_or_path.name!r} is not allowed")
            sg_name = subgraph_or_path.name
            if sg_name in self._subgraphs and self._subgraphs[sg_name] is not subgraph_or_path:
                raise ValueError(
                    f"Conflicting Subgraph objects share name {sg_name!r}; rename or register explicitly"
                )
            if register and sg_name not in self._subgraphs:
                self.add_subgraph(subgraph_or_path)
            extra_kw["subgraph"] = sg_name
        elif isinstance(subgraph_or_path, Path) or external:
            extra_kw["path"] = str(subgraph_or_path)
        else:
            s = str(subgraph_or_path)
            if s.endswith(".toml") or s.endswith(".json") or "/" in s or "\\" in s:
                extra_kw["path"] = s
            else:
                extra_kw["subgraph"] = s
        return self.node(
            "for_each",
            flat,
            name=name,
            piece_attrib=piece_attrib,
            group=group,
            align_to_local_frame=align_to_local_frame,
            frame_alignment=frame_alignment,
            keep_unselected=keep_unselected,
            max_pieces=max_pieces,
            tag_piece_index=tag_piece_index,
            on_error=on_error,
            on_empty=on_empty,
            args=dict(args) if args else None,
            **extra_kw,
        )

    # Compatibility alias
    def subgraph(
        self,
        subgraph_or_path: "Subgraph | str | Path",
        *inputs: Any,
        args: Mapping[str, Any] | None = None,
        name: str | None = None,
        external: bool = False,
    ) -> NodeRef:
        if external or isinstance(subgraph_or_path, Path):
            return self.subgraph_file(subgraph_or_path, *inputs, args=args, name=name)
        if isinstance(subgraph_or_path, str) and (
            subgraph_or_path.endswith(".toml")
            or subgraph_or_path.endswith(".json")
            or "/" in subgraph_or_path
            or "\\" in subgraph_or_path
        ):
            return self.subgraph_file(subgraph_or_path, *inputs, args=args, name=name)
        return self.call(subgraph_or_path, *inputs, args=args, name=name)


# ---------------------------------------------------------------------------
# Subgraph & Graph
# ---------------------------------------------------------------------------


class Subgraph(_GraphBuilder):
    """Reusable parameterized inline or external PolyInvoker subgraph module."""

    def __init__(
        self,
        name: str,
        *,
        input_ports: Iterable[str] | None = None,
        params: Mapping[str, Any] | None = None,
        inspection: Inspection | Mapping[str, Any] | None = None,
    ) -> None:
        if not name or not name.strip():
            raise ValueError("Subgraph name must be non-empty")
        super().__init__(params=params, inspection=inspection)
        self.name = name
        self._input_ports: list[str] = list(input_ports) if input_ports else []

    def input(self, port: str | int = 0) -> InputPortRef:
        """Returns an `InputPortRef` for wiring subgraph inputs (`$port` or `$0`)."""
        if isinstance(port, bool):
            raise TypeError("Subgraph input port must be a string name or non-negative integer")
        if isinstance(port, int):
            if port < 0:
                raise ValueError(f"Subgraph positional port must be >= 0 (got {port})")
            return InputPortRef(port)
        cleaned = port[1:] if port.startswith("$") else port
        if not cleaned or not _IDENT_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid subgraph input port name {port!r}; must match [A-Za-z_][A-Za-z0-9_]*"
            )
        if cleaned not in self._input_ports:
            self._input_ports.append(cleaned)
        return InputPortRef(cleaned)

    def to_dict(self) -> dict[str, Any]:
        if not self._nodes:
            raise ValueError(f"Subgraph {self.name!r} has no nodes")
        out_spec = self._output
        if out_spec is None:
            last_name = next(reversed(self._nodes))
            out_spec = OutputSpec(target=last_name)
        doc: dict[str, Any] = {}
        if self._input_ports:
            doc["input_ports"] = list(self._input_ports)
        if self._params:
            doc["params"] = dict(self._params)
        if self._inspection is not None:
            doc["inspection"] = self._inspection.to_dict()
        if self._subgraphs:
            doc["subgraphs"] = {k: sg.to_dict() for k, sg in self._subgraphs.items()}
        doc["nodes"] = dict(self._nodes)
        doc["output"] = out_spec.to_dict()
        return doc

    def to_toml(self) -> str:
        return dumps_graph_toml(self.to_dict())

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".json":
            p.write_text(self.to_json() + "\n", encoding="utf-8")
        else:
            p.write_text(self.to_toml(), encoding="utf-8")
        return p


class Graph(_GraphBuilder):
    """Top-level PolyInvoker Graph IR / HDA Kit builder compiling to TOML/JSON."""

    def __init__(
        self,
        *,
        meta: KitMeta | Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        presets: Mapping[str, Mapping[str, Any]] | None = None,
        inspection: Inspection | Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(params=params, inspection=inspection)
        self._meta: KitMeta | None = None
        self._presets: dict[str, dict[str, Any]] = {}
        if meta is not None:
            self.set_meta(meta)
        if presets:
            for pname, pvals in presets.items():
                self.preset(pname, pvals)

    def set_meta(
        self,
        meta: KitMeta | Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        version: str | None = None,
        description: str | None = None,
        tags: Sequence[str] | None = None,
        author: str | None = None,
    ) -> "Graph":
        """Sets declarative HDA `[meta]` metadata on this graph."""
        if isinstance(meta, KitMeta):
            base = KitMeta(
                name=meta.name if name is None else name,
                version=meta.version if version is None else version,
                description=meta.description if description is None else description,
                tags=list(meta.tags) if tags is None else list(tags),
                author=meta.author if author is None else author,
            )
        elif isinstance(meta, Mapping):
            base = KitMeta(
                name=meta.get("name") if name is None else name,
                version=meta.get("version") if version is None else version,
                description=meta.get("description") if description is None else description,
                tags=list(meta.get("tags", [])) if tags is None else list(tags),
                author=meta.get("author") if author is None else author,
            )
        elif meta is None:
            base = KitMeta(
                name=name,
                version=version,
                description=description,
                tags=list(tags) if tags is not None else [],
                author=author,
            )
        else:
            raise TypeError(f"Expected KitMeta or dict, got {type(meta).__name__}")
        self._meta = base
        return self

    def preset(
        self,
        preset_name: str,
        overrides: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> "Graph":
        """Declares a named `[presets.<preset_name>]` parameter preset."""
        if not preset_name or not _IDENT_RE.fullmatch(preset_name):
            raise ValueError(
                f"Invalid preset name {preset_name!r}; must match [A-Za-z_][A-Za-z0-9_]*"
            )
        merged: dict[str, Any] = {}
        if overrides:
            merged.update(overrides)
        merged.update(kwargs)
        self._presets[preset_name] = {k: resolve_ir_value(v) for k, v in merged.items() if v is not None}
        return self

    @property
    def node_names(self) -> list[str]:
        return list(self._nodes.keys())

    @property
    def output(self) -> OutputSpec | None:
        return self._output

    @property
    def assertions(self) -> list[str]:
        return list(self._output.assertions) if self._output is not None else []

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {}
        if self._meta is not None:
            meta_d = self._meta.to_dict()
            if meta_d:
                doc["meta"] = meta_d
        if self._params:
            doc["params"] = dict(self._params)
        if self._presets:
            doc["presets"] = {k: dict(v) for k, v in self._presets.items()}
        if self._subgraphs:
            doc["subgraphs"] = {k: sg.to_dict() for k, sg in self._subgraphs.items()}
        doc["nodes"] = dict(self._nodes)
        if self._output is not None:
            doc["output"] = self._output.to_dict()
        if self._inspection is not None:
            doc["inspection"] = self._inspection.to_dict()
        return doc

    def to_toml(self) -> str:
        return dumps_graph_toml(self.to_dict())

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".json":
            p.write_text(self.to_json() + "\n", encoding="utf-8")
        else:
            p.write_text(self.to_toml(), encoding="utf-8")
        return p
