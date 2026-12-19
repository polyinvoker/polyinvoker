#!/usr/bin/env python3
"""Creates isolated per-(task, arm) sandboxes for the Phase 3 3-Arm Pilot Ablation Benchmark.

Arms:
  - arm_b_py_trimesh:      Python 3.12 (`numpy`, `trimesh`, `manifold3d`, `shapely`, `scipy`) + Universal 3D Skill + neutral `./preview_mesh` (NO Spatial Inspector).
  - arm_e_py_inspector:    Identical modeling stack & skill to Arm B + PolyInvoker Spatial Inspector (`./validate_asset` with `--profile`, `--detect-intersections`, `--strict`, `--auto-focus`).
  - arm_c_polyinvoker_sdk: Zero-dependency PolyInvoker Python Graph Builder SDK (`polyinvoker`) + persistent `McpClient` + `PolyInvoker` CLI + `SKILL.md` & `SDK_README.md`.
"""

from __future__ import annotations

import argparse
import shutil
import stat
import subprocess
import sys
import json
from pathlib import Path

PY3D_WRAPPER = r'''#!/usr/bin/env bash
set -euo pipefail
exec "__VENV_PYTHON__" "$@"
'''

PY_SDK_WRAPPER = r'''#!/usr/bin/env bash
set -euo pipefail
SANDBOX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SANDBOX_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export POLYINVOKER_BIN="${SANDBOX_DIR}/polyi_logged"
exec python3 "$@"
'''

POLYI_LOGGED_SCRIPT = r'''#!/usr/bin/env python3
"""Transparent passthrough wrapper around `polyi` that logs call timing & exit status."""
import json
import subprocess
import sys
import time
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
TELEMETRY_PATH = SANDBOX_DIR / ".arm_telemetry.jsonl"
POLYI_BIN = "__POLYI_BIN__"


def main() -> None:
    subcmd = sys.argv[1] if len(sys.argv) >= 2 else "unknown"
    t0 = time.perf_counter()
    proc = subprocess.run([POLYI_BIN, *sys.argv[1:]], check=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    try:
        with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
            tf.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "tool": f"polyi:{subcmd}",
                        "ms": round(dt_ms, 2),
                        "returncode": proc.returncode,
                        "is_error": proc.returncode != 0,
                    }
                )
                + "\n"
            )
    except OSError:
        pass
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
'''

PREVIEW_MESH_NEUTRAL = r'''#!/usr/bin/env python3
"""Neutral 6-view warm-plaster Clay renderer + basic bounds/triangle count (NO topology diagnostics).

Usage:
  ./preview_mesh <mesh.glb|mesh.obj> [preview_orbit6.png]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
TELEMETRY_PATH = SANDBOX_DIR / ".arm_telemetry.jsonl"
POLYI_BIN = "__POLYI_BIN__"


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: ./preview_mesh <mesh.glb|mesh.obj> [preview_orbit6.png]", file=sys.stderr)
        sys.exit(2)
    mesh_path = Path(sys.argv[1]).resolve()
    out_png = Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else (SANDBOX_DIR / "preview_orbit6.png")

    t0 = time.perf_counter()
    pr = subprocess.run(
        [
            POLYI_BIN,
            "render",
            str(mesh_path),
            "--out",
            str(out_png),
            "--views",
            "orbit6",
            "--blind-clay",
            "--no-outlines",
            "--size",
            "1024",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    pi = subprocess.run(
        [POLYI_BIN, "inspect", str(mesh_path), "--level", "none", "--blind-clay", "--compact"],
        capture_output=True,
        text=True,
        check=False,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    is_err = pr.returncode != 0 or pi.returncode != 0
    with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
        tf.write(
            json.dumps(
                {
                    "ts": time.time(),
                    "tool": "preview_mesh",
                    "mesh": mesh_path.name,
                    "ms": round(dt_ms, 2),
                    "is_error": is_err,
                }
            )
            + "\n"
        )
    if is_err:
        print((pr.stderr or pi.stderr).strip(), file=sys.stderr)
        sys.exit(1)

    rep = json.loads(pi.stdout)
    visual_tris = max(0, rep["counts"]["vertices"] - 2 * rep["counts"]["primitives"])
    # Intentionally omit `topology_health`, `craft_hints`, and intersections so Arm B vs Arm E
    # cleanly isolates the independent value of Spatial Inspector (`./validate_asset`).
    print(
        json.dumps(
            {
                "ok": True,
                "mesh": mesh_path.name,
                "preview_orbit6_png": str(out_png),
                "visual_triangles": visual_tris,
                "points": rep["counts"]["points"],
                "primitives": rep["counts"]["primitives"],
                "bounds": rep["bounds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
'''

VALIDATE_ASSET_SCRIPT = r'''#!/usr/bin/env python3
"""PolyInvoker Spatial Inspector CLI bridge for Arm E (`polyi validate`).

Usage:
  ./validate_asset <mesh.glb|mesh.obj> [--profile mechanical|standard|auto] [--detect-intersections] [--strict] [--auto-focus anomaly.png]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
TELEMETRY_PATH = SANDBOX_DIR / ".arm_telemetry.jsonl"
POLYI_BIN = "__POLYI_BIN__"


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "Usage: ./validate_asset <mesh.glb|mesh.obj> [--profile mechanical|standard|auto] "
            "[--detect-intersections] [--strict] [--auto-focus anomaly.png]",
            file=sys.stderr,
        )
        sys.exit(2)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [POLYI_BIN, "validate", *sys.argv[1:], "--compact"],
        capture_output=True,
        text=True,
        check=False,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    # Exit code 2 means validation ran cleanly and reported QA issues (not a tool crash).
    is_tool_err = proc.returncode not in (0, 2)
    with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
        tf.write(
            json.dumps(
                {
                    "ts": time.time(),
                    "tool": "validate_asset",
                    "ms": round(dt_ms, 2),
                    "returncode": proc.returncode,
                    "is_error": is_tool_err,
                }
            )
            + "\n"
        )
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
'''

SPATIAL_INSPECTOR_DOC = """# PolyInvoker Spatial Inspector (`./validate_asset`)

In addition to `./preview_mesh`, you have access to a deterministic scale-aware 3D Spatial Inspector (`./validate_asset`) that checks any `.glb` or `.obj` mesh for production QA defects in milliseconds:

```bash
# Mechanical / sub-mm parts (e.g., 80mm micro-vise or mounting bracket):
./validate_asset turn_1.glb --profile mechanical --detect-intersections --strict --auto-focus anomaly.png

# Standard human-scale assemblies (e.g., monitor arm):
./validate_asset turn_1.glb --profile standard --detect-intersections --strict --auto-focus anomaly.png
```

What `./validate_asset` reports (JSON stdout; exit code `0` = passed, `2` = QA issues found):
- `passed` / `strict_passed`: whether `errors` (or both `errors` + `warnings`) are empty.
- `topology_health`: `is_manifold`, `is_watertight`, `non_manifold_edges`, `non_manifold_vertices`, `degenerate_faces`, `floating_components`, `intersecting_pairs`, `connected_components`.
- `errors` / `warnings` / `hints`: tiered diagnostic findings with exact issue codes, descriptions, and `focus_bounds` coordinates.
- `--auto-focus anomaly.png`: automatically renders a zoomed multi-view Clay crop centered directly on the highest-severity defect so you can inspect it with `read_file`!

Always run `./validate_asset ... --strict` on your input/output `.glb` files and resolve ALL `errors` and `warnings` before calling `finish`.
"""

ARMS = ["arm_b_py_trimesh", "arm_e_py_inspector", "arm_c_polyinvoker_sdk"]


def make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def setup_all(repo_root: Path, run_dir: Path, tasks_file: Path, venv_python: Path) -> None:
    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
    polyi_bin = (repo_root / "target/release/polyi").resolve()
    if not polyi_bin.is_file():
        raise FileNotFoundError(f"Release binary missing: {polyi_bin}. Run `cargo build -p polyinvoker-cli --release`.")
    if not venv_python.is_file():
        raise FileNotFoundError(f"Baseline venv Python missing: {venv_python}")

    bench_dir = repo_root / "benchmarks/pilot_ablation_v03"
    universal_skill = bench_dir / "UNIVERSAL_3D_SKILL.md"
    polyi_skill = repo_root / "skills/polyinvoker/SKILL.md"
    polyi_refs = repo_root / "skills/polyinvoker/references"
    sdk_pkg_dir = repo_root / "sdk/python/polyinvoker"
    sdk_readme = repo_root / "sdk/python/README.md"

    if run_dir.exists():
        shutil.rmtree(run_dir)

    (run_dir / "sandboxes").mkdir(parents=True, exist_ok=True)
    (run_dir / "fixtures").mkdir(parents=True, exist_ok=True)
    (run_dir / "blind_pool").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)

    # Generate A6 flawed external fixture deterministically and verify all 4 defects
    broken_fixture = run_dir / "fixtures" / "input_broken.glb"
    if any(t.get("has_fixture") for t in tasks):
        subprocess.run(
            [
                str(venv_python),
                str(bench_dir / "generate_fixtures.py"),
                "--out",
                str(broken_fixture),
                "--verify-polyi",
                str(polyi_bin),
            ],
            check=True,
        )

    for task in tasks:
        tid = task["id"]
        for arm in ARMS:
            sdir = run_dir / "sandboxes" / tid / arm
            sdir.mkdir(parents=True, exist_ok=True)

            if task.get("has_fixture"):
                shutil.copy2(broken_fixture, sdir / "input_broken.glb")

            if arm in ("arm_b_py_trimesh", "arm_e_py_inspector"):
                make_executable(
                    sdir / "py3d",
                    PY3D_WRAPPER.replace("__VENV_PYTHON__", str(venv_python)),
                )
                make_executable(
                    sdir / "preview_mesh",
                    PREVIEW_MESH_NEUTRAL.replace("__POLYI_BIN__", str(polyi_bin)),
                )
                shutil.copy2(universal_skill, sdir / "SKILL_3D.md")
                if arm == "arm_e_py_inspector":
                    make_executable(
                        sdir / "validate_asset",
                        VALIDATE_ASSET_SCRIPT.replace("__POLYI_BIN__", str(polyi_bin)),
                    )
                    (sdir / "SPATIAL_INSPECTOR.md").write_text(SPATIAL_INSPECTOR_DOC, encoding="utf-8")
            else:
                shutil.copytree(sdk_pkg_dir, sdir / "polyinvoker")
                shutil.copy2(polyi_skill, sdir / "SKILL.md")
                if polyi_refs.exists():
                    shutil.copytree(polyi_refs, sdir / "references")
                shutil.copy2(sdk_readme, sdir / "SDK_README.md")
                make_executable(
                    sdir / "polyi_logged",
                    POLYI_LOGGED_SCRIPT.replace("__POLYI_BIN__", str(polyi_bin)),
                )
                make_executable(sdir / "py_sdk", PY_SDK_WRAPPER)

    print(f"Initialized {len(tasks) * len(ARMS)} isolated sandboxes under {run_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tasks-file", default=None)
    ap.add_argument("--venv-python", default=None)
    ns = ap.parse_args()
    rr = Path(ns.repo_root).resolve()
    tf = Path(ns.tasks_file).resolve() if ns.tasks_file else (rr / "benchmarks/pilot_ablation_v03/tasks_pilot.json")
    vp = Path(ns.venv_python).resolve() if ns.venv_python else (rr / "out/p3_venv/bin/python")
    setup_all(rr, Path(ns.run_dir).resolve(), tf, vp)
