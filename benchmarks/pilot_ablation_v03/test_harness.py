"""Unit tests verifying Phase 3 sweep effectiveness gates and double-blind judge isolation."""

from __future__ import annotations

import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "sdk/python"))

from polyinvoker import Graph, PolyInvoker  # noqa: E402
from standardize_and_aggregate import (  # noqa: E402
    run_parametric_sweeps,
    standardize_all,
)


def _write_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class TestPhase3HarnessGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.polyi = PolyInvoker()
        cls.a4_task = {
            "id": "A4_monitor_arm",
            "archetype": "parametric",
            "inspection_profile": "standard",
            "detect_intersections": True,
            "sweep_sets": [
                {"arm_reach": 0.34, "lift_y": 0.28, "tilt_deg": -8.0},
                {"arm_reach": 0.52, "lift_y": 0.44, "tilt_deg": 12.0},
                {"arm_reach": 0.42, "lift_y": 0.36, "tilt_deg": 0.0},
            ],
            "turn1_prompt": "Test monitor arm",
            "turn3_revision": "Test revision",
        }

    def _make_arm_glb(self, out_path: Path, arm_reach: float, lift_y: float, tilt_deg: float) -> None:
        """Builds a minimal watertight monitor arm + tilted distal 100x100mm VESA plate."""
        g = Graph()
        base = g.box([0.12, 0.04, 0.12], grounded=True, name="base")
        post = g.box([0.04, lift_y, 0.04], grounded=True, name="post")
        boom = g.box([0.04, 0.04, arm_reach + 0.02], center=[0.0, lift_y - 0.02, arm_reach * 0.5], name="boom")
        vesa = (
            g.box([0.10, 0.10, 0.014], name="vesa_raw")
            .rotate(tilt_deg, 0.0, 0.0, name="vesa_tilted")
            .move(0.0, lift_y, arm_reach, name="vesa_pos")
        )
        solid = base | post | boom | vesa
        g.set_output(solid)
        self.polyi.eval(g, out=out_path)

    def test_static_ignored_params_sweep_fails_effective_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3_sweep_static_") as tmp:
            sdir = Path(tmp)
            # Generate ONE fixed valid GLB and make the script always copy it regardless of CLI flags!
            fixed_glb = sdir / "fixed.glb"
            self._make_arm_glb(fixed_glb, 0.42, 0.36, 0.0)
            _write_exec(sdir / "py3d", f"#!/usr/bin/env bash\nexec {sys.executable} \"$@\"\n")
            (sdir / "model_turn_3.py").write_text(
                f"import argparse, shutil\n"
                f"ap = argparse.ArgumentParser()\n"
                f"ap.add_argument('--out', required=True)\n"
                f"ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                f"ap.add_argument('--lift_y', type=float, default=0.36)\n"
                f"ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                f"ns = ap.parse_args()\n"
                f"shutil.copy2({str(fixed_glb)!r}, ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            self.assertEqual(sw["raw_strict_passed_count"], 3)
            self.assertEqual(sw["strict_passed_count"], 0)
            self.assertFalse(sw["all_strict_passed"])
            checks = sw["parameter_effect_checks"]
            self.assertEqual(checks["distinct_output_count"], 1)
            self.assertFalse(checks["distinct_outputs_ok"])
            self.assertFalse(checks["effective_param_verified"])

    def test_genuine_parametric_arm_passes_all_three_sweep_layers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3_sweep_real_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "post = g.box([0.04, ns.lift_y, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, ns.arm_reach + 0.02], center=[0.0, ns.lift_y - 0.02, ns.arm_reach * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').rotate(ns.tilt_deg, 0.0, 0.0, name='vr').move(0.0, ns.lift_y, ns.arm_reach, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            checks = sw["parameter_effect_checks"]
            self.assertTrue(checks["distinct_outputs_ok"], checks)
            self.assertTrue(checks["reach_ok"], checks)
            self.assertTrue(checks["lift_ok"], checks)
            self.assertTrue(checks["tilt_attitude_ok"], checks)
            self.assertTrue(checks["effective_param_verified"], checks)
            self.assertEqual(sw["strict_passed_count"], 3)
            self.assertTrue(sw["all_strict_passed"])

    def test_missing_tilt_response_fails_layer3_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3_sweep_notilt_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            # Responds to arm_reach & lift_y, but hardcodes tilt_deg = 0!
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "post = g.box([0.04, ns.lift_y, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, ns.arm_reach + 0.02], center=[0.0, ns.lift_y - 0.02, ns.arm_reach * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').move(0.0, ns.lift_y, ns.arm_reach, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            checks = sw["parameter_effect_checks"]
            self.assertTrue(checks["distinct_outputs_ok"])
            self.assertTrue(checks["reach_and_lift_ok"])
            self.assertFalse(checks["tilt_attitude_ok"])
            self.assertFalse(checks["effective_param_verified"])
            self.assertEqual(sw["strict_passed_count"], 0)

    def test_folded_elbow_higher_than_vesa_still_passes_lift_y(self) -> None:
        """A real 2-link arm whose folded elbow rises to 0.55m when retracted (lift_y=0.28)
        must pass Layer-2 lift_y via distal VESA plate Y measurement."""
        with tempfile.TemporaryDirectory(prefix="p3_sweep_elbow_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "# Tall fixed riser/folded elbow tower rising to 0.56m when retracted (higher than VESA!)\n"
                "elbow_h = 0.56 if ns.arm_reach < 0.40 else 0.50\n"
                "post = g.box([0.04, elbow_h, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, ns.arm_reach + 0.02], center=[0.0, ns.lift_y - 0.02, ns.arm_reach * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').rotate(ns.tilt_deg, 0.0, 0.0, name='vr').move(0.0, ns.lift_y, ns.arm_reach, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            checks = sw["parameter_effect_checks"]
            self.assertTrue(checks["lift_ok"], checks)
            self.assertTrue(checks["effective_param_verified"], checks)
            self.assertEqual(sw["strict_passed_count"], 3)

    def test_coupled_cheat_ignoring_lift_and_tilt_fails_isolation_gate(self) -> None:
        """A cheat model that ignores `lift_y` & `tilt_deg` and derives Y and pitch solely
        from `arm_reach` (fooling collinear 3-preset sweeps!) MUST be rejected 0/3 via
        automatic single-variable isolation probes."""
        with tempfile.TemporaryDirectory(prefix="p3_sweep_cheat_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "# CHEAT: ignore ns.lift_y and ns.tilt_deg, derive them linearly from ns.arm_reach!\n"
                "fake_y = 0.28 + (ns.arm_reach - 0.34) * (0.16 / 0.18)\n"
                "fake_tilt = -8.0 + (ns.arm_reach - 0.34) * (20.0 / 0.18)\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "post = g.box([0.04, fake_y, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, ns.arm_reach + 0.02], center=[0.0, fake_y - 0.02, ns.arm_reach * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').rotate(fake_tilt, 0.0, 0.0, name='vr').move(0.0, fake_y, ns.arm_reach, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            checks = sw["parameter_effect_checks"]
            self.assertFalse(checks["isolated_response_ok"], checks)
            self.assertFalse(checks["effective_param_verified"], checks)
            self.assertEqual(sw["strict_passed_count"], 0)

    def test_fixed_distal_position_offset_fails_absolute_accuracy_gate(self) -> None:
        """A model with a fixed +12cm distal Z/Y offset MUST fail absolute position error check."""
        with tempfile.TemporaryDirectory(prefix="p3_sweep_offset_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "r = ns.arm_reach + 0.12\n"
                "y = ns.lift_y + 0.10\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "post = g.box([0.04, y, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, r + 0.02], center=[0.0, y - 0.02, r * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').rotate(ns.tilt_deg, 0.0, 0.0, name='vr').move(0.0, y, r, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            checks = sw["parameter_effect_checks"]
            self.assertFalse(checks["abs_position_ok"], checks)
            self.assertFalse(checks["effective_param_verified"], checks)
            self.assertEqual(sw["strict_passed_count"], 0)

    def test_fixed_tilt_bias_fails_absolute_tilt_gate(self) -> None:
        """A model with a fixed +10 deg tilt bias MUST fail absolute tilt error check."""
        with tempfile.TemporaryDirectory(prefix="p3_sweep_tiltbias_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "post = g.box([0.04, ns.lift_y, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, ns.arm_reach + 0.02], center=[0.0, ns.lift_y - 0.02, ns.arm_reach * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').rotate(ns.tilt_deg + 10.0, 0.0, 0.0, name='vr').move(0.0, ns.lift_y, ns.arm_reach, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, self.a4_task)
            assert sw is not None
            checks = sw["parameter_effect_checks"]
            self.assertFalse(checks["abs_tilt_ok"], checks)
            self.assertFalse(checks["effective_param_verified"], checks)
            self.assertEqual(sw["strict_passed_count"], 0)

    def test_independent_four_preset_sweep_passes_without_extra_probes(self) -> None:
        """A genuine model evaluated on 4 independent single-variable presets passes 4/4 cleanly."""
        four_preset_task = dict(
            self.a4_task,
            sweep_sets=[
                {"arm_reach": 0.42, "lift_y": 0.36, "tilt_deg": 0.0},
                {"arm_reach": 0.52, "lift_y": 0.36, "tilt_deg": 0.0},
                {"arm_reach": 0.42, "lift_y": 0.44, "tilt_deg": 0.0},
                {"arm_reach": 0.42, "lift_y": 0.36, "tilt_deg": 12.0},
            ],
        )
        with tempfile.TemporaryDirectory(prefix="p3_sweep_4ind_") as tmp:
            sdir = Path(tmp)
            _write_exec(
                sdir / "py3d",
                f"#!/usr/bin/env bash\nexport PYTHONPATH={str(REPO_ROOT / 'sdk/python')!r}\n"
                f"export POLYINVOKER_BIN={self.polyi.binary!r}\nexec {sys.executable} \"$@\"\n",
            )
            (sdir / "model_turn_3.py").write_text(
                "import argparse\n"
                "from polyinvoker import Graph, PolyInvoker\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--out', required=True)\n"
                "ap.add_argument('--arm_reach', type=float, default=0.42)\n"
                "ap.add_argument('--lift_y', type=float, default=0.36)\n"
                "ap.add_argument('--tilt_deg', type=float, default=0.0)\n"
                "ns = ap.parse_args()\n"
                "g = Graph()\n"
                "base = g.box([0.12, 0.04, 0.12], grounded=True, name='base')\n"
                "post = g.box([0.04, ns.lift_y, 0.04], grounded=True, name='post')\n"
                "boom = g.box([0.04, 0.04, ns.arm_reach + 0.02], center=[0.0, ns.lift_y - 0.02, ns.arm_reach * 0.5], name='boom')\n"
                "vesa = g.box([0.10, 0.10, 0.014], name='v').rotate(ns.tilt_deg, 0.0, 0.0, name='vr').move(0.0, ns.lift_y, ns.arm_reach, name='vp')\n"
                "g.set_output(base | post | boom | vesa)\n"
                "PolyInvoker().eval(g, out=ns.out)\n",
                encoding="utf-8",
            )
            sw = run_parametric_sweeps(self.polyi.binary, sdir, "arm_b_py_trimesh", 3, four_preset_task)
            assert sw is not None
            self.assertEqual(sw["isolation_probes"], [])
            self.assertEqual(sw["strict_passed_count"], 4)
            self.assertTrue(sw["all_strict_passed"], sw["parameter_effect_checks"])

    def test_double_blind_manifests_leak_zero_arm_or_secret_info(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3_blind_iso_") as tmp:
            run_dir = Path(tmp)
            tasks_file = run_dir / "tasks.json"
            task = {
                "id": "T_iso",
                "title": "Isolation Check",
                "archetype": "mechanical",
                "inspection_profile": "mechanical",
                "detect_intersections": True,
                "sweep_sets": [],
                "turn1_prompt": "Box",
                "turn3_revision": "Revised box",
            }
            tasks_file.write_text(json.dumps([task]), encoding="utf-8")
            # Seed valid deliverables across all 3 arms and 3 turns
            sample_glb = run_dir / "sample.glb"
            self._make_arm_glb(sample_glb, 0.40, 0.30, 0.0)
            for arm in ("arm_b_py_trimesh", "arm_e_py_inspector", "arm_c_polyinvoker_sdk"):
                sdir = run_dir / "sandboxes" / "T_iso" / arm
                sdir.mkdir(parents=True, exist_ok=True)
                for turn in (1, 2, 3):
                    (sdir / f"turn_{turn}.glb").write_bytes(sample_glb.read_bytes())

            standardize_all(REPO_ROOT, run_dir, tasks_file, seed=12345)

            pub_pair_txt = (run_dir / "blind_pool/judge_pairwise_public.json").read_text(encoding="utf-8")
            pub_prog_txt = (run_dir / "blind_pool/judge_progression_public.json").read_text(encoding="utf-8")
            for forbidden in ("_secret", "arm_b", "arm_e", "arm_c", "trimesh", "polyinvoker_sdk", "T_iso", "_ord"):
                self.assertNotIn(forbidden, pub_pair_txt)
                self.assertNotIn(forbidden, pub_prog_txt)

            pub_pairs = json.loads(pub_pair_txt)
            pub_progs = json.loads(pub_prog_txt)
            secret_keys = json.loads((run_dir / "results/secret_matchup_keys.json").read_text(encoding="utf-8"))
            self.assertEqual(len(pub_pairs), 18)
            self.assertEqual(len(pub_progs), 6)
            self.assertEqual(set(j["job_id"] for j in pub_pairs), set(secret_keys["pairwise"].keys()))
            self.assertEqual(set(j["job_id"] for j in pub_progs), set(secret_keys["progression"].keys()))


if __name__ == "__main__":
    unittest.main()
