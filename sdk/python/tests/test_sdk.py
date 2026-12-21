"""Unit and end-to-end tests for the zero-dependency PolyInvoker Python SDK."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType

SDK_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "examples"))

from polyinvoker import (  # noqa: E402
    Graph,
    Inspection,
    McpClient,
    McpToolError,
    ParamRef,
    PolyInvoker,
    PolyInvokerError,
    Subgraph,
    assert_grounded,
    assert_manifold,
    assert_no_floating,
    assert_no_intersections,
    default_solid_assertions,
    dumps_graph_toml,
    expr_clamp,
    expr_int,
    expr_max,
    expr_min,
    expr_pow,
    expr_sin,
    expr_vec3,
)
from polyinvoker.toml_writer import format_key  # noqa: E402

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None


class TestTomlAndExpr(unittest.TestCase):
    def test_param_ref_arithmetic_and_helpers(self) -> None:
        w = ParamRef("width")
        h = ParamRef("height")
        self.assertEqual(str(w), "$width")
        self.assertEqual(w.interp(), "${width}")
        self.assertEqual(str(h * 0.5), "$eval(height * 0.5)")
        self.assertEqual(str((w + h) * 0.5), "$eval((width + height) * 0.5)")
        self.assertEqual(str(2 ** w), "$eval(pow(2, width))")
        self.assertEqual(str(expr_int(expr_clamp(w * 4, 1, 16))), "$eval(int(clamp(width * 4, 1, 16)))")
        self.assertEqual(str(expr_max(expr_sin(w), expr_pow(h, 2))), "$eval(max(sin(width), pow(height, 2)))")
        self.assertEqual(str(expr_min(w, h, 1.0)), "$eval(min(min(width, height), 1.0))")
        self.assertEqual(str(expr_max(w, h, 0.0)), "$eval(max(max(width, height), 0.0))")
        self.assertEqual(str(w ** 2), "$eval(width * width)")
        self.assertEqual(str((w + 1) ** 3), "$eval((width + 1) * (width + 1) * (width + 1))")
        self.assertEqual(str(expr_vec3(w, h, 0.0)), "$eval(vec3(width, height, 0.0))")
        self.assertEqual(str(-(w + 1)), "$eval(-(width + 1))")
        self.assertEqual(format_key("foo\n"), '"foo\\n"')
        if tomllib is not None:
            parsed_key = tomllib.loads(dumps_graph_toml({"params": {"foo\n": 1}}))
            self.assertEqual(parsed_key["params"]["foo\n"], 1)
        # Empty graph round-trips cleanly with `[nodes]`
        empty_toml = Graph().to_toml()
        if tomllib is not None:
            self.assertEqual(tomllib.loads(empty_toml), {"nodes": {}})
        # i64 range & lone UTF-16 surrogate checks
        with self.assertRaises(ValueError):
            dumps_graph_toml({"params": {"big": 1 << 63}})
        with self.assertRaises(ValueError):
            dumps_graph_toml({"params": {"bad_utf16": "\ud800"}})
        # MappingProxyType / immutable mapping resolution
        from polyinvoker import resolve_ir_value

        proxy_val = resolve_ir_value(MappingProxyType({"k": (w, 1.0)}))
        self.assertEqual(proxy_val, {"k": ["$width", 1.0]})

    def test_toml_serializer_roundtrips_and_rejects_nan(self) -> None:
        g = Graph(
            inspection=Inspection(
                profile="mechanical",
                level="full",
                contact_tolerance=0.0005,
                detect_intersections=True,
            )
        )
        w = g.param("width", 0.4)
        sg = Subgraph(
            "molded_cap",
            input_ports=["geo"],
            params={"label": 'a "quoted"\nline', "steps": [[0.0, 0.1], [0.02, 0.05]]},
            inspection=Inspection(profile="mechanical", level="standard"),
        )
        cap = sg.extrude(sg.input("geo"), steps=sg.get_param("steps"), name="extr")
        cap = cap.tag_extra("note", sg.get_param("label"), name="tagged")
        sg.set_output(cap)
        g.add_subgraph(sg)

        base = g.box([w, 0.2, w], grounded=True, name="base")
        out = g.call(sg, base, args={"label": "ok"}, name="capped")
        g.set_output(
            out,
            assertions=default_solid_assertions(),
            extras={"asset.kind": "fixture", "rev": 3},
        )

        toml_text = g.to_toml()
        if tomllib is not None:
            parsed = tomllib.loads(toml_text)
            self.assertEqual(parsed, g.to_dict())

        with self.assertRaises(ValueError):
            dumps_graph_toml({"params": {"bad": math.nan}})
        with self.assertRaises(ValueError):
            dumps_graph_toml({"params": {"bad": math.inf}})

    def test_graph_safety_guards_and_operator_wiring(self) -> None:
        g1 = Graph()
        g2 = Graph()
        a = g1.box([1.0, 1.0, 1.0], name="a")
        b = g2.box([1.0, 1.0, 1.0], name="b")

        with self.assertRaises(ValueError):
            g1.box([1.0, 1.0, 1.0], name="a")
        with self.assertRaises(ValueError):
            g1.merge(a, b)

        # Operator overloads & collision-free attrib_create / attrib_expr `name` vs `attr_name`
        pts = a.scatter(count=8, name="pts")
        inst = g1.copy_to_points(a, points=pts, name="inst")
        self.assertEqual(g1.to_dict()["nodes"]["inst"]["inputs"], ["a", "pts"])

        styled = (
            (a - g1.cylinder(radius=0.2, height=2.0, name="cut"))
            .attrib_create(domain="point", attr_name="wear", value=0.5, name="mk_wear")
            .attrib_expr(expr="@wear = clamp(@wear + 0.1, 0.0, 1.0);", domain="point", attr_name="wear", name="wr_wear")
        )
        self.assertEqual(g1.to_dict()["nodes"]["mk_wear"]["name"], "wear")
        self.assertEqual(g1.to_dict()["nodes"]["wr_wear"]["name"], "wear")
        self.assertEqual(g1.to_dict()["nodes"]["boolean_1"]["mode"], "subtract")
        self.assertIsNotNone(inst)
        self.assertIsNotNone(styled)

    def test_sdk_review_regressions_unit(self) -> None:
        # P-C1: `attr_name` maps to `params["name"]` on all 6 attribute operators and `node()`.
        g = Graph()
        box = g.box([1.0, 1.0, 1.0], name="base")
        p_attr = box.attrib_create(domain="point", attr_name="mask", value=1.0, name="mk")
        p_prom = p_attr.attrib_promote(attr_name="mask", from_domain="point", to_domain="primitive", name="pr")
        p_blur = p_prom.attrib_blur(attr_name="mask", domain="primitive", iterations=1, name="bl")
        p_noise = p_blur.attrib_noise(attr_name="mask", name="ns")
        p_fall = p_noise.attrib_falloff(attr_name="mask", name="fl")
        p_gen = g.node("attrib_create", p_fall, domain="point", attr_name="custom", value=2.0, name="gn")
        nodes = g.to_dict()["nodes"]
        for nid, expected_attr in [
            ("mk", "mask"),
            ("pr", "mask"),
            ("bl", "mask"),
            ("ns", "mask"),
            ("fl", "mask"),
            ("gn", "custom"),
        ]:
            self.assertEqual(nodes[nid]["name"], expected_attr, f"{nid} missing attr name")
        self.assertIsNotNone(p_gen)

        # P-H7: single-input merge still rejects foreign nodes.
        g_other = Graph()
        foreign = g_other.box([1.0, 1.0, 1.0], name="foreign")
        with self.assertRaises(ValueError):
            g.merge([foreign])

        # P-M1: `NodeRef.copy_to_points` disambiguation.
        g_inst = Graph()
        p1 = g_inst.box([0.1, 0.1, 0.1], name="p1")
        p2 = g_inst.sphere(radius=0.05, name="p2")
        pts = g_inst.box([1.0, 1.0, 1.0], name="pts").scatter(count=4, name="sc")
        c1 = p1.copy_to_points(pts, name="c1")
        c2 = p1.copy_to_points(p2, points=pts, name="c2")
        self.assertEqual(g_inst.to_dict()["nodes"]["c1"]["inputs"], ["p1", "sc"])
        self.assertEqual(g_inst.to_dict()["nodes"]["c2"]["inputs"], ["p1", "p2", "sc"])
        with self.assertRaises(ValueError):
            p1.copy_to_points(p2, pts)
        self.assertIsNotNone(c1)
        self.assertIsNotNone(c2)

        # P-M2: invalid param/port names, self-recursion, conflicting Subgraph names.
        with self.assertRaises(ValueError):
            g.param("1bad", 1.0)
        with self.assertRaises(ValueError):
            g.param("true", 1.0)
        sg = Subgraph("dup_sg", input_ports=["base"])
        cutter = sg.box([0.2, 0.2, 0.2], name="cut")
        # P-M5: reflected operator `InputPortRef - NodeRef`.
        sg.set_output(sg.input("base") - cutter)
        with self.assertRaises(ValueError):
            sg.input("bad-name")
        with self.assertRaises(ValueError):
            sg.call(sg, cutter)
        sg_other = Subgraph("dup_sg", input_ports=["base"])
        sg_other.set_output(sg_other.box([1.0, 1.0, 1.0], name="b"))
        g.add_subgraph(sg)
        with self.assertRaises(ValueError):
            g.call(sg_other, box)

        # P-M4: single `str` assertion is kept intact (not split into characters).
        g.set_output(p_gen, assertions="is_manifold == true")
        self.assertEqual(g.to_dict()["output"]["assertions"], ["is_manifold == true"])

        # P-H2: CLI parameter encoding rejects NaN/Inf.
        from polyinvoker.client import _format_param_value

        self.assertEqual(_format_param_value("  spaced  "), '"  spaced  "')
        self.assertEqual(_format_param_value('"quoted"'), '"\\"quoted\\""')
        with self.assertRaises(ValueError):
            _format_param_value(math.nan)


class TestCliAndMcpEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.polyi = PolyInvoker()

    def test_all_live_catalog_operators_have_builder_methods(self) -> None:
        catalog = self.polyi.schema_list()
        self.assertGreaterEqual(len(catalog), 55)
        g = Graph()
        missing = [item["op"] for item in catalog if not hasattr(g, item["op"])]
        self.assertEqual(missing, [], f"Missing Python SDK methods for operators: {missing}")

    def test_mechanical_flange_and_modular_lantern_examples(self) -> None:
        from mechanical_flange import build_flange  # type: ignore[import-not-found]
        from modular_lantern import build_lantern  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory(prefix="polyi_sdk_ex_") as tmp:
            tmp_dir = Path(tmp)

            flange = build_flange(bolt_count=6)
            glb_path = tmp_dir / "flange.glb"
            png_path = tmp_dir / "flange.png"
            rep = self.polyi.eval(
                flange,
                out=glb_path,
                render=png_path,
                verify_export=True,
                params={"bolt_radius": 0.007},
            )
            self.assertTrue(rep["assertions_passed"])
            self.assertTrue(rep["topology_health"]["is_manifold"])
            self.assertTrue(rep["topology_health"]["is_watertight"])
            self.assertEqual(rep["topology_health"]["floating_components"], 0)
            self.assertEqual(rep["topology_health"]["intersecting_pairs"], 0)
            self.assertTrue(glb_path.exists() and glb_path.stat().st_size > 200)
            self.assertTrue(png_path.exists() and png_path.stat().st_size > 1000)

            val = self.polyi.validate(
                glb_path,
                profile="mechanical",
                detect_intersections=True,
                strict=True,
            )
            self.assertTrue(val["passed"])
            self.assertTrue(val["strict_passed"], json.dumps(val, indent=2))

            lantern = build_lantern()
            lrep = self.polyi.eval(lantern)
            self.assertTrue(lrep["assertions_passed"])
            self.assertTrue(lrep["topology_health"]["is_manifold"])
            self.assertTrue(lrep["uv_stats"]["has_uv"])
            self.assertEqual(lrep["uv_stats"]["flipped_faces"], 0)

    def test_persistent_mcp_client_workflow(self) -> None:
        g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
        sz = g.param("sz", 0.12)
        body = g.box([sz, sz, sz], grounded=True, name="body").bevel(width=0.004, segments=1)
        g.set_output(
            body,
            assertions=[
                *default_solid_assertions(),
                assert_no_floating(),
                assert_no_intersections(),
                "bbox.size.x <= 0.20",
            ],
        )

        with tempfile.TemporaryDirectory(prefix="polyi_sdk_mcp_") as tmp:
            root = Path(tmp)
            with McpClient(root=root, binary=self.polyi.binary) as mcp:
                res1 = mcp.eval_graph(g, compact_report=True)
                self.assertTrue(res1["report"]["assertions_passed"])
                mcp.checkpoint("v1")

                # Cache hit inspection
                res_hit = mcp.inspect_node(compact_report=True)
                self.assertTrue(res_hit["report"]["cache_hit"])
                self.assertTrue(res_hit["report"]["report_cache_hit"])

                # Failed param edit with rollback_on_failure keeps session healthy
                with self.assertRaises(McpToolError) as ctx:
                    mcp.set_params(
                        {"sz": 0.45},
                        rollback_on_failure=True,
                        render_path="aborted.png",
                        overwrite=True,
                    )
                self.assertTrue(ctx.exception.payload["rolled_back"])
                self.assertFalse((root / "aborted.png").exists())

                # Verify valid param tweak + roundtrip export + read-only validate_asset + render
                res2 = mcp.set_params({"sz": 0.16}, compact_report=True)
                self.assertTrue(res2["report"]["assertions_passed"])
                exp = mcp.export_asset("box.glb", verify_roundtrip=True, overwrite=True)
                self.assertFalse(exp["roundtrip_regressed"])
                val = mcp.validate_asset(path="box.glb", inspection_profile="mechanical", strict=True)
                self.assertTrue(val["strict_passed"])
                rs = mcp.render_sheet("box.png", views="orbit6", overwrite=True)
                self.assertTrue((root / "box.png").exists())
                self.assertGreater(rs["png_bytes"], 1000)
                mcp.close_session()

    def test_validate_detects_floating_assembly_from_graph(self) -> None:
        g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
        a = g.box([0.1, 0.1, 0.1], center=[0.0, 0.05, 0.0], name="a")
        b = g.box([0.1, 0.1, 0.1], center=[0.0, 0.152, 0.0], name="b")
        g.set_output(g.merge(a, b, name="asm"))
        val = self.polyi.validate(g, strict=True)
        self.assertTrue(val["passed"])
        self.assertFalse(val["strict_passed"])
        self.assertEqual(val["topology_health"]["floating_components"], 1)

    def test_sdk_review_regressions_e2e(self) -> None:
        # P-C1 + P-H1 + P-H2 + P-H3: attrib ops, vector ParamRef grounded, CLI quoting/assertions,
        # binary-folded min/max, and negative-base integer power all evaluate accurately in Rust.
        g = Graph()
        sz = g.param("sz", [0.1, 0.2, 0.3])
        a = g.param("a", 0.5)
        b = g.param("b", 0.15)
        c = g.param("c", 0.35)
        neg = g.param("neg", -3.0)
        label = g.param("label", "  keep spaces  ")
        body = g.box(sz, grounded=True, name="body")
        body = body.attrib_create(domain="point", attr_name="wear", value=expr_min(a, b, c), name="mk_w")
        body = body.attrib_create(domain="point", attr_name="peak", value=expr_max(a, b, c), name="mk_p")
        body = body.attrib_create(domain="point", attr_name="sq", value=neg ** 2, name="mk_sq")
        body = body.attrib_create(domain="primitive", attr_name="note", value=label, name="mk_lbl")
        body = body.attrib_promote(attr_name="wear", from_domain="point", to_domain="primitive", name="pr_w")
        body = body.attrib_blur(attr_name="wear", domain="primitive", iterations=1, name="bl_w")
        body = body.attrib_noise(attr_name="wear", domain="point", amplitude=0.05, name="ns_w")
        fall_src = g.box([0.05, 0.05, 0.05], center=[0.0, 0.05, 0.0], name="fall_src")
        body = body.attrib_falloff(fall_src, attr_name="fall", name="fl_w")
        g.set_output(body, assertions=default_solid_assertions())
        rep = self.polyi.eval(
            g,
            params={"label": ' "outer" '},
            assertions=[
                "-1 < 0",
                "attrib.peak.min >= 0.49",
                "attrib.peak.max <= 0.51",
                "attrib.sq.min >= 8.99",
                "attrib.sq.max <= 9.01",
            ],
        )
        self.assertTrue(rep["assertions_passed"])
        self.assertAlmostEqual(rep["bounds"]["min"][1], 0.0, places=4)
        self.assertAlmostEqual(rep["bounds"]["max"][1], 0.2, places=4)
        # Verify expr_min evaluated accurately before noise/blur touched `wear`.
        rep_min = self.polyi.eval(
            g,
            node="mk_w",
            assertions=["attrib.wear.min >= 0.149", "attrib.wear.max <= 0.151"],
        )
        self.assertTrue(rep_min["assertions_passed"])
        # Verify CLI `-p` preserved outer whitespace and quotes verbatim inside `note`.
        insp = self.polyi.inspect(
            g,
            params={"label": ' "outer" '},
            sample=1,
            compact=False,
        )
        note_sample = insp["spreadsheet_sample"]["primitive"]["note"][0]
        self.assertEqual(note_sample, {"type": "string", "value": ' "outer" '})

        # P-C2 + P-H4: standalone Subgraph TOML preserves `input_ports`, and validate/render stream stdin
        # so relative `subgraph_file(...)` resolves from CWD.
        with tempfile.TemporaryDirectory(prefix="polyi_sdk_sg_") as tmp:
            tmp_dir = Path(tmp)
            sg = Subgraph("cut_box", input_ports=["base"], params={"cut_r": 0.04})
            cutter = sg.cylinder(radius=sg.get_param("cut_r"), height=0.5, name="cutter")
            sg.set_output(sg.input("base") - cutter)
            sg_path = sg.save(tmp_dir / "cut_box.toml")
            if tomllib is not None:
                parsed_sg = tomllib.loads(sg_path.read_text(encoding="utf-8"))
                self.assertEqual(parsed_sg["input_ports"], ["base"])

            caller = Graph(inspection=Inspection(profile="mechanical"))
            base = caller.box([0.2, 0.1, 0.2], grounded=True, name="base")
            caller.set_output(caller.subgraph_file("cut_box.toml", base, name="called"))

            old_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                val = self.polyi.validate(caller, strict=True)
                self.assertTrue(val["strict_passed"], json.dumps(val, indent=2))
                out_png = self.polyi.render(caller, tmp_dir / "sg.png", views="quad", size=256)
                self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)
            finally:
                os.chdir(old_cwd)

            # P-H6 + P3: McpClient accepts dict graph, validates inline graph, runs warm verify_sweeps,
            # rejects invalid types, and returns inline_base64 images.
            with McpClient(root=tmp_dir, binary=self.polyi.binary) as mcp:
                res_dict = mcp.eval_graph(caller.to_dict(), compact_report=True)
                self.assertTrue(res_dict["report"]["topology_health"]["is_manifold"])
                val_inline = mcp.validate_asset(graph=caller, inspection_profile="mechanical", strict=True)
                self.assertTrue(val_inline["strict_passed"])

                # Test assert_grounded + warm verify_sweeps restoring base parameter state
                sg_g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
                w_p = sg_g.param("w", 0.10)
                sg_g.set_output(
                    sg_g.box([w_p, 0.05, 0.05], grounded=True, name="b"),
                    assertions=[*default_solid_assertions(), assert_grounded(0.00025)],
                )
                mcp.eval_graph(sg_g, graph_id="sweep_test", compact_report=True)
                sweeps = mcp.verify_sweeps(
                    [{"w": 0.06}, {"w": 0.14}],
                    graph_id="sweep_test",
                    inspection_profile="mechanical",
                    strict=True,
                )
                self.assertEqual(len(sweeps), 2)
                self.assertTrue(all(item["validation"]["strict_passed"] for item in sweeps))
                # Unknown parameter in verify_sweeps must report failure rather than validating stale state
                bad_sweeps = mcp.verify_sweeps(
                    [{"nonexistent_param": 1.0}],
                    graph_id="sweep_test",
                    inspection_profile="mechanical",
                    strict=True,
                )
                self.assertEqual(len(bad_sweeps), 1)
                self.assertFalse(bad_sweeps[0]["validation"]["strict_passed"])
                self.assertIn("set_params_error", bad_sweeps[0])
                restored = mcp.inspect_node(graph_id="sweep_test", compact_report=True)
                self.assertAlmostEqual(restored["report"]["bounds"]["size"][0], 0.10, places=4)

                with self.assertRaises(TypeError):
                    mcp.eval_graph(123)  # type: ignore[arg-type]
                rs_inline = mcp.render_sheet("inline.png", views="quad", inline_base64=True, overwrite=True)
                self.assertTrue(rs_inline.get("image_base64"))
                self.assertEqual(rs_inline.get("mime_type"), "image/png")
                mcp.close_session()

    def test_v04_align_fix_winding_and_session_helpers(self) -> None:
        g = Graph(inspection=Inspection(profile="mechanical"))
        raw = g.box([0.10, 0.08, 0.06], center=[0.30, 0.25, -0.40], name="raw")
        seated = raw.align_ground(center_xz=True, name="seated")
        # Intentionally invert winding, then repair via fluent `.fix_winding()`
        inverted = seated.normals(reverse=True, name="inverted")
        repaired = inverted.fix_winding(name="repaired")
        g.set_output(repaired, assertions=[*default_solid_assertions(), assert_grounded(0.0002)])

        # Unit check on emitted IR fields
        nodes = g.to_dict()["nodes"]
        self.assertEqual(nodes["seated"]["align"], "ground_center")
        self.assertTrue(nodes["repaired"]["fix_winding"])
        g_only = raw.align_ground(name="g_only")
        centered = raw.center_origin(name="centered")
        centered_xz = raw.center_origin(xz_only=True, name="centered_xz")
        repaired_override = inverted.fix_winding(fix_winding=False, name="rep_override")
        nodes2 = g.to_dict()["nodes"]
        self.assertEqual(nodes2["g_only"]["align"], "ground")
        self.assertEqual(nodes2["centered"]["align"], "center")
        self.assertEqual(nodes2["centered_xz"]["align"], "center_xz")
        self.assertTrue(nodes2["rep_override"]["fix_winding"])
        self.assertIsNotNone(g_only)
        self.assertIsNotNone(centered)
        self.assertIsNotNone(centered_xz)
        self.assertIsNotNone(repaired_override)

        # End-to-end via `PolyInvoker.session(root=...)` + batch `PolyInvoker.validate(...)`
        with tempfile.TemporaryDirectory(prefix="polyi_sdk_v04_") as tmp:
            tmp_dir = Path(tmp)
            with self.polyi.session(root=tmp_dir) as mcp:
                res = mcp.eval_graph(g, compact_report=True)
                rep = res["report"]
                self.assertTrue(rep["assertions_passed"], json.dumps(rep, indent=2))
                self.assertTrue(rep["topology_health"]["is_manifold"])
                self.assertTrue(rep["topology_health"]["is_watertight"])
                self.assertAlmostEqual(rep["bounds"]["min"][1], 0.0, places=4)
                cx = 0.5 * (rep["bounds"]["min"][0] + rep["bounds"]["max"][0])
                cz = 0.5 * (rep["bounds"]["min"][2] + rep["bounds"]["max"][2])
                self.assertAlmostEqual(cx, 0.0, places=4)
                self.assertAlmostEqual(cz, 0.0, places=4)
                val = mcp.validate_asset(inspection_profile="mechanical", strict=True)
                self.assertTrue(val["strict_passed"], json.dumps(val, indent=2))
                mcp.export_asset("ok.glb", verify_roundtrip=True, overwrite=True)
                mcp.close_session()

            # Batch validate directory via Python SDK with `glob`, `summary_md`, `max_files`
            md_out = tmp_dir / "qa.md"
            batch = self.polyi.validate(
                tmp_dir,
                glob="*.glb",
                profile="mechanical",
                detect_intersections=True,
                strict=True,
                max_files=10,
                summary_md=md_out,
            )
            self.assertEqual(batch["total_files"], 1)
            self.assertTrue(batch["strict_passed"])
            self.assertFalse(batch["truncated"])
            self.assertTrue(md_out.is_file())

    def test_v05_cad_builders_and_parametric_linkages(self) -> None:
        from polyinvoker import expr_acos, expr_atan2, expr_degrees

        g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
        reach = g.param("arm_reach", 0.40)
        lift = g.param("lift_y", 0.34)
        tilt = g.param("tilt_deg", 0.0)

        # Base + axis-oriented cylinders + stadium flange
        base = g.stadium(0.14, 0.08, 0.02, grounded=True, chamfer=0.002, name="base")
        pin_x = g.cylinder(radius=0.008, height=0.05, axis="x", center=[0.0, 0.06, 0.0], name="pin_x")
        pin_z = g.cylinder(radius=0.006, height=0.04, axis="z", grounded=True, name="pin_z")
        riser = g.cylinder(radius=0.018, height=0.22, grounded=True, name="riser")

        # Parametric 2-link arm connecting riser top -> elbow -> VESA hub with zero Euler math!
        p_sh = [0.0, 0.20, 0.0]
        p_el = [0.0, lift + 0.06, reach * 0.5]
        p_wr = [0.0, lift, reach]
        lower_boom = g.beam_between(p_sh, p_el, width=0.028, height=0.020, corner_radius=0.004, name="lower")
        upper_rod = g.link_between(p_el, p_wr, radius=0.012, sides=16, name="upper")

        # VESA 100x100 perforated plate with 4 M4 corner holes + center hole in ONE hole-punched extrude!
        vesa = g.perforated_plate(
            0.10,
            0.10,
            0.006,
            corner_radius=0.01,
            holes=[
                (-0.0375, -0.0375, 0.0025),
                (0.0375, -0.0375, 0.0025),
                (0.0375, 0.0375, 0.0025),
                (-0.0375, 0.0375, 0.0025),
                (0.0, 0.0, 0.012),
            ],
            axis="z",
            center=[0.0, lift, reach + 0.015],
            chamfer=0.001,
            name="vesa",
        ).rotate(tilt, 0.0, 0.0, pivot=[0.0, lift, reach + 0.015], name="vesa_tilted")

        # Verify standalone `beam_between` and `link_between` pass STRICT validation (outward winding + crisp cap normals!)
        g_beam = Graph(inspection=Inspection(profile="mechanical"))
        g_beam.set_output(
            g_beam.beam_between([0.0, 0.02, 0.0], [0.0, 0.14, 0.20], width=0.028, height=0.020, name="bm")
        )
        val_beam = self.polyi.validate(g_beam, profile="mechanical", strict=True)
        self.assertTrue(val_beam["strict_passed"], json.dumps(val_beam, indent=2))

        g_link = Graph(inspection=Inspection(profile="mechanical"))
        g_link.set_output(
            g_link.link_between([0.0, 0.02, 0.0], [0.0, 0.14, 0.20], radius=0.012, name="lk")
        )
        val_link = self.polyi.validate(g_link, profile="mechanical", strict=True)
        self.assertTrue(val_link["strict_passed"], json.dumps(val_link, indent=2))

        # Verify string "$param" / None chamfer / sequence vector literal in expr_distance
        from polyinvoker import expr_distance

        g_str = Graph()
        g_str.param("t", 0.01)
        g_str.param("ch", 0.0)
        p_str = g_str.perforated_plate(0.10, 0.10, "$t", chamfer="$ch", center=[0.0, "$t", 0.0], name="p_str")
        p_none = g_str.perforated_plate(0.10, 0.10, 0.01, chamfer=None, name="p_none")
        dist_e = expr_distance([0.0, 0.2, 0.0], [0.0, lift, reach])
        self.assertEqual(str(dist_e), "$eval(distance(vec3(0.0, 0.2, 0.0), vec3(0.0, lift_y, arm_reach)))")
        g_str.set_output(p_str)
        val_str = self.polyi.validate(g_str, profile="mechanical", strict=True)
        self.assertTrue(val_str["strict_passed"], json.dumps(val_str, indent=2))
        self.assertIsNotNone(p_none)

        # Verify new trig expression helpers serialize & evaluate in Rust VM
        ang = expr_degrees(expr_atan2(lift, reach)) + expr_degrees(expr_acos(0.5))
        asm = g.merge(base, riser, pin_x, pin_z, lower_boom, upper_rod, vesa, name="asm")
        asm = asm.attrib_create(domain="detail", attr_name="test_ang", value=ang, name="tagged")
        g.set_output(asm, assertions=[*default_solid_assertions(), assert_grounded(0.0005)])

        with tempfile.TemporaryDirectory(prefix="polyi_sdk_v05_") as tmp:
            with self.polyi.session(root=tmp) as mcp:
                res = mcp.eval_graph(g, compact_report=True)
                rep = res["report"]
                self.assertTrue(rep["assertions_passed"], json.dumps(rep, indent=2))
                self.assertTrue(rep["topology_health"]["is_manifold"])
                self.assertTrue(rep["topology_health"]["is_watertight"])
                self.assertAlmostEqual(rep["bounds"]["min"][1], 0.0, places=4)
                # Sweep across retracted/extended poses to confirm `link_between`/`beam_between` & `perforated_plate` stay watertight!
                sweeps = mcp.verify_sweeps(
                    [
                        {"arm_reach": 0.34, "lift_y": 0.28, "tilt_deg": -8.0},
                        {"arm_reach": 0.52, "lift_y": 0.44, "tilt_deg": 12.0},
                    ],
                    inspection_profile="mechanical",
                    strict=False,
                )
                self.assertEqual(len(sweeps), 2)
                self.assertTrue(all(item["validation"]["passed"] for item in sweeps), json.dumps(sweeps, indent=2))

                # Iteration 3 ergonomics regressions:
                # 1. `g.output` and `g.assertions` properties expose OutputSpec cleanly.
                self.assertIsNotNone(g.output)
                self.assertEqual(g.output.target, "tagged")
                self.assertEqual(g.assertions, g.output.assertions)

                # 2. `mcp.inspect_node(...)` accepts positional `NodeRef` or `str`.
                ir_ref = mcp.inspect_node(base, compact_report=True)
                self.assertEqual(ir_ref["report"]["node"], "base")
                ir_str = mcp.inspect_node("riser", compact_report=True)
                self.assertEqual(ir_str["report"]["node"], "riser")

                # 3. `eval_graph(..., allow_failed_assertions=True)` returns failed-assertion payload
                #    cleanly, while `raise_on_error=True` formats failed assertions in McpToolError!
                g_fail = Graph(inspection=Inspection(profile="mechanical"))
                b_fail = g_fail.box([0.1, 0.1, 0.1], center=[0.0, 0.5, 0.0], name="floating_box")
                g_fail.set_output(b_fail, assertions=[assert_grounded(0.001)])
                rep_fail = mcp.eval_graph(
                    g_fail, graph_id="fail_check", allow_failed_assertions=True
                )
                self.assertFalse(rep_fail["report"]["assertions_passed"])
                with self.assertRaises(McpToolError) as err_ctx:
                    mcp.eval_graph(g_fail, graph_id="fail_check_raise")
                self.assertIn("assertions failed:", str(err_ctx.exception))
                self.assertIn("bounds.min.y", str(err_ctx.exception))

                mcp.close_session()

    def test_v05_inspector_diff_and_regression_e2e(self) -> None:
        g = Graph(inspection=Inspection(profile="standard", detect_intersections=True))
        base = g.box([1.0, 0.2, 1.0], grounded=True, name="base")
        tagged = base.group_by_expr(group_name="top_zone", domain="primitive", expr="@N.y > 0.9", name="tagged")
        beveled = tagged.bevel(width=0.02, segments=1, name="beveled")
        floater = g.box([0.2, 0.2, 0.2], center=[0.0, 1.2, 0.0], name="floater")
        merged = beveled.merge(floater, source_attrib="source_id", name="bad_merge")
        final = merged.move(0.05, 0.0, 0.0, name="final")
        g.set_output(final)

        diff_cli = self.polyi.diff(g, beveled, merged)
        self.assertTrue(diff_cli["regressed"])
        self.assertEqual(diff_cli["new_floating_components"], 1)
        self.assertEqual(diff_cli.get("lost_groups", []), [])
        self.assertIsNotNone(diff_cli.get("affected_region"))

        reg_cli = self.polyi.inspect(g, find_regression=True, watch_groups=["top_zone"], strict=True)
        self.assertTrue(reg_cli["regressed"])
        self.assertEqual(reg_cli["first_regression_node"], "bad_merge")

        with tempfile.TemporaryDirectory(prefix="polyi_diff_mcp_") as tmp:
            with McpClient(root=tmp, binary=self.polyi.binary) as mcp:
                mcp.eval_graph(g, graph_id="diff_sess", compact_report=True)
                diff_mcp = mcp.compare_nodes(
                    beveled,
                    merged,
                    graph_id="diff_sess",
                    auto_focus_path="diff_focus.png",
                    overwrite=True,
                )
                self.assertTrue(diff_mcp["diff"]["regressed"])
                self.assertTrue((Path(tmp) / "diff_focus.png").is_file())

                reg_mcp = mcp.find_first_regression(
                    final,
                    graph_id="diff_sess",
                    watch_groups=["top_zone"],
                    strict=True,
                )
                self.assertTrue(reg_mcp["regression"]["regressed"])
                self.assertEqual(reg_mcp["regression"]["first_regression_node"], "bad_merge")
                mcp.close_session(all_sessions=True)

    def test_v05_hda_kit_info_and_verify_e2e(self) -> None:
        from polyinvoker import (
            KitMeta,
            ParamSpec,
            assert_group_contacts,
            assert_group_distance,
        )

        g = Graph(
            meta=KitMeta(
                name="SDK Test Kit",
                version="0.5.0",
                description="Built purely via Python SDK HDA API",
                tags=["test", "hda"],
                author="SDK",
            )
        )
        w = g.param("w", 1.0, min=0.5, max=2.0, step=0.25, description="Width")
        mat = g.param("mat", ParamSpec(default="steel", choices=["steel", "brass"], description="Finish"))
        g.preset("narrow", w=0.5, mat="brass")

        b = g.box(size=[w, 0.5, 0.5], center=[0.0, 0.25, 0.0], name="b").tag_material(mat)
        g.set_output(b, assertions=["is_manifold == true", "is_watertight == true"])

        with tempfile.TemporaryDirectory(prefix="polyi_kit_sdk_") as tmp:
            kit_path = Path(tmp) / "test_kit.toml"
            g.save(kit_path)

            info = self.polyi.kit_info(kit_path)
            self.assertEqual(info["meta"]["name"], "SDK Test Kit")
            self.assertEqual(info["params"]["w"]["min"], 0.5)
            self.assertEqual(info["params"]["mat"]["choices"], ["steel", "brass"])
            self.assertIn("narrow", info["presets"])

            # Verify --preset and --allow-out-of-range CLI wrappers
            ev_preset = self.polyi.eval(kit_path, preset="narrow")
            self.assertAlmostEqual(ev_preset["bounds"]["size"][0], 0.5, places=4)
            ev_oor = self.polyi.eval(kit_path, params={"w": 2.5}, allow_out_of_range=True)
            self.assertAlmostEqual(ev_oor["bounds"]["size"][0], 2.5, places=4)
            val_preset = self.polyi.validate(kit_path, preset="narrow", strict=True)
            self.assertTrue(val_preset["strict_passed"])

            ver = self.polyi.kit_verify(kit_path, extremes=True, random=2, strict=True, detect_intersections=True)
            self.assertTrue(ver["passed"])

            # Verify McpClient.compare_nodes and find_first_regression accept Graph & Path directly
            g_reg = Graph()
            base = g_reg.box(size=[1.0, 0.2, 1.0], center=[0.0, 0.1, 0.0], name="base")
            floater = g_reg.box(size=[0.2, 0.2, 0.2], center=[0.0, 1.5, 0.0], name="floater")
            bad = g_reg.merge(base, floater, name="bad_merge")
            g_reg.set_output(bad)
            with McpClient(root=tmp, binary=self.polyi.binary) as mcp:
                mver = mcp.verify_kit(path=Path("test_kit.toml"), extremes=True, strict=True, detect_intersections=True)
                self.assertTrue(mver["passed"])
                cmp_res = mcp.compare_nodes(
                    "base",
                    "bad_merge",
                    graph=g_reg,
                    auto_focus_path=Path("cmp_focus.png"),
                )
                self.assertTrue(cmp_res["diff"]["regressed"])
                self.assertTrue((Path(tmp) / "cmp_focus.png").is_file())
                reg_res = mcp.find_first_regression(
                    "bad_merge",
                    graph=g_reg,
                    strict=True,
                    auto_focus_path=Path("reg_focus.png"),
                )
                self.assertTrue(reg_res["regression"]["regressed"])
                self.assertEqual(reg_res["regression"]["first_regression_node"], "bad_merge")
                self.assertTrue((Path(tmp) / "reg_focus.png").is_file())
                mcp.close_session(all_sessions=True)

        # Verify v0.5.0 assertion helpers formatting
        self.assertEqual(assert_group_contacts("a", "b"), 'group_contacts("a", "b") == true')
        self.assertEqual(assert_group_distance("a", "b", "<=", 0.005), 'group_distance("a", "b") <= 0.005')

    def test_v05_all_seven_geometry_driven_operators_and_waivers_e2e(self) -> None:
        from polyinvoker import assert_group_contacts, assert_group_distance

        with tempfile.TemporaryDirectory(prefix="polyi_v05_ops_") as tmp:
            tmp_dir = Path(tmp)
            # 1. Export a clean box to .obj so we exercise `import_obj` live!
            g_host = Graph()
            host_box = g_host.box(size=[1.2, 0.8, 1.0], center=[0.0, 0.4, 0.0], name="host")
            g_host.set_output(host_box)
            obj_path = tmp_dir / "host.obj"
            self.polyi.eval(g_host, out=obj_path)
            self.assertTrue(obj_path.is_file())

            # 2. Build a reusable external subgraph invoked via `for_each` + `subgraph("*.toml")`
            sg = Subgraph("facet_plate", input_ports=["piece"])
            bnd = sg.extract_curves(sg.input("piece"), mode="boundary", name="bnd")
            inset = sg.offset_curve(bnd, mode="offset", distance=-0.06, plane_normal=[0.0, 1.0, 0.0], name="inset")
            framed = sg.orient_frame(inset, up_axis=[0.0, 1.0, 0.0], name="framed")
            plate = sg.extrude(framed, mode="direction", direction=[0.0, 1.0, 0.0], distance=0.025, name="plate")
            plate_g = sg.group_by_expr(plate, domain="primitive", group_name="mounted_plates", expr="1", name="plate_g")
            sg.set_output(plate_g)
            sg_path = tmp_dir / "facet_plate.toml"
            sg.save(sg_path)

            # 3. Main geometry-driven graph exercising import_obj, segment_regions, for_each,
            #    extract_curves, offset_curve, orient_frame, surface_sample, and allow_float/allow_intersect!
            g = Graph(inspection=Inspection(profile="mechanical", detect_intersections=True))
            imported = g.import_obj(path=str(obj_path), name="imported")
            host_g = g.group_by_expr(imported, domain="primitive", group_name="host_hull", expr="1", name="host_g")
            regs = g.segment_regions(host_g, mode="planar", angle_threshold_deg=15.0, min_area=0.1, name="regs")
            side_g = g.group_by_expr(
                regs,
                domain="primitive",
                group_name="side_walls",
                expr="abs(@N.y) < 0.2 && @region_area > 0.2",
                name="side_g",
            )
            mounted = g.for_each(
                sg_path.name,
                side_g,
                piece_attrib="region_id",
                group="side_walls",
                align_to_local_frame=True,
                name="mounted",
            )
            # Surface sample points from top of host + verify semantic waivers
            probe = g.grid(size=[0.2, 0.2], rows=2, cols=2, name="probe").move(0.0, 1.2, 0.0)
            sampled = g.surface_sample(probe, host_g, snap_position=True, align_normal=True, name="sampled")
            marker = g.box(size=[0.08, 0.08, 0.08], center=[0.0, 0.04, 0.0], name="marker")
            studs = g.copy_to_points(marker, points=sampled, name="studs")
            drone = g.box(size=[0.1, 0.1, 0.1], center=[0.0, 1.6, 0.0], name="drone").allow_float()
            pin = g.box(size=[0.06, 0.3, 0.06], center=[0.0, 0.8, 0.0], name="pin").allow_intersect()
            asm = g.merge(host_g, mounted, studs, drone, pin, name="asm")
            g.set_output(
                asm,
                assertions=[
                    "has_nan == false",
                    "is_manifold == true",
                    "is_watertight == true",
                    "floating_components == 0",
                    "waived_floating_components == 1",
                    "intersecting_pairs == 0",
                    "waived_intersecting_pairs >= 1",
                    assert_group_contacts("mounted_plates", "host_hull"),
                    assert_group_distance("mounted_plates", "host_hull", "<=", 0.001),
                ],
            )
            main_path = tmp_dir / "main.toml"
            g.save(main_path)
            rep = self.polyi.eval(main_path)
            self.assertTrue(rep["assertions_passed"], rep.get("assertion_results"))
            self.assertEqual(rep["topology_health"]["floating_components"], 0)
            self.assertEqual(rep["topology_health"]["waived_floating_components"], 1)
            self.assertEqual(rep["topology_health"]["intersecting_pairs"], 0)
            self.assertGreaterEqual(rep["topology_health"]["waived_intersecting_pairs"], 1)

            # Also verify Graph.subgraph("facet_plate.toml", ...) auto-detects external .toml path!
            g_sub = Graph()
            rect = g_sub.grid(size=[0.6, 0.4], rows=2, cols=2, name="rect")
            out_sub = g_sub.subgraph("facet_plate.toml", rect, name="called")
            self.assertIn("path", g_sub.to_dict()["nodes"][out_sub.name])
            g_sub.set_output(out_sub)
            sub_caller = tmp_dir / "sub_caller.toml"
            g_sub.save(sub_caller)
            rep_sub = self.polyi.eval(sub_caller)
            self.assertTrue(rep_sub["topology_health"]["is_watertight"])

    def test_v05_external_review_scoped_waivers_planarity_and_for_each_policies(self) -> None:
        from polyinvoker import assert_group_count, assert_no_skipped_assembly_checks

        with tempfile.TemporaryDirectory(prefix="polyi_v05_ext_") as tmp:
            tmp_dir = Path(tmp)
            g = Graph(
                inspection=Inspection(
                    profile="mechanical",
                    detect_intersections=True,
                    allow_intersect_pairs=[("posts", "stringers")],
                )
            )
            stringer = g.box(size=[0.2, 0.3, 1.0], center=[0.1, 0.15, 0.5], name="stringer").group_by_expr(
                group_name="stringers", domain="primitive", expr="1", name="stringer_g"
            )
            post = g.box(size=[0.1, 0.85, 0.1], center=[0.1, 0.575, 0.45], name="post").group_by_expr(
                group_name="posts", domain="primitive", expr="1", name="post_g"
            )
            rail = g.box(size=[0.08, 0.08, 1.0], center=[0.1, 0.96, 0.5], name="rail").group_by_expr(
                group_name="rails", domain="primitive", expr="1", name="rail_g"
            )
            post_scoped = post.allow_intersect_with(["rails"], name="post_scoped")
            asm = g.merge(stringer, post_scoped, rail, name="asm")
            g.set_output(
                asm,
                assertions=[
                    "is_watertight == true",
                    "floating_components == 0",
                    "intersecting_pairs == 0",
                    "waived_intersecting_pairs == 2",
                    assert_group_count("posts", "==", 6),
                    assert_no_skipped_assembly_checks(),
                ],
            )
            p = tmp_dir / "scoped.toml"
            g.save(p)
            rep = self.polyi.eval(p)
            self.assertTrue(rep["assertions_passed"], rep.get("assertion_results"))
            self.assertEqual(rep["topology_health"]["waived_intersecting_pairs"], 2)
            self.assertEqual(rep["topology_health"]["intersecting_pairs"], 0)

            # Verify new `for_each` parameters (`frame_alignment`, `on_error`, `on_empty`) compile & run cleanly
            sg = Subgraph("pass_thru", input_ports=["piece"])
            sg.set_output(sg.transform(sg.input("piece"), translate=[0.0, 0.0, 0.0], name="noop"))
            g2 = Graph()
            b = g2.box(size=[0.6, 1.4, 0.6], center=[0.0, 0.7, 0.0], name="tall_box")
            regs = g2.segment_regions(
                b,
                mode="planar",
                angle_threshold_deg=8.0,
                max_plane_distance=0.0005,
                frame_alignment="world_up",
                name="regs",
            )
            fe = regs.for_each(
                sg,
                piece_attrib="region_id",
                align_to_local_frame=True,
                frame_alignment="world_up",
                on_error="skip",
                on_empty="error",
                name="fe",
            )
            g2.set_output(fe, assertions=["detail.for_each_piece_count == 6", "detail.for_each_skipped_count == 0"])
            p2 = tmp_dir / "fe_policies.toml"
            g2.save(p2)
            rep2 = self.polyi.eval(p2)
            self.assertTrue(rep2["assertions_passed"], rep2.get("assertion_results"))


if __name__ == "__main__":
    unittest.main()
