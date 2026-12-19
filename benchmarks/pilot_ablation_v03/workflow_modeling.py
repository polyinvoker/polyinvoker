import json
import subprocess
import time
from pathlib import Path

RUN_DIR = Path(args["run_dir"]).resolve()
REPO_ROOT = Path(args.get("repo_root", Path.cwd())).resolve()
TASKS_FILE = Path(args.get("tasks_file", REPO_ROOT / "benchmarks/pilot_ablation_v03/tasks_pilot.json")).resolve()
MODEL_TIER = args.get("model", "flash")
TASKS = json.loads(TASKS_FILE.read_text(encoding="utf-8"))

ARMS = ["arm_b_py_trimesh", "arm_e_py_inspector", "arm_c_polyinvoker_sdk"]

TURN_SCHEMA = {
    "type": "object",
    "properties": {
        "deliverable_file": {"type": "string"},
        "design_notes": {"type": "string"},
    },
    "required": ["deliverable_file", "design_notes"],
}


def build_standing_prompt(task: dict, arm: str, sdir: Path) -> str:
    # Keep quality-gate instructions 100% identical across ALL arms so B vs E isolates the
    # Spatial Inspector tool without confounding differences in mandatory-fix prompt wording.
    common_isolation = (
        f"CRITICAL SANDBOX ISOLATION RULE:\n"
        f"- Your exclusive working directory is `{sdir}`.\n"
        f"- Do NOT read, search, or access `{REPO_ROOT}` or any path outside `{sdir}` under any circumstances.\n"
        f"- Coordinate convention: Right-handed Y-up meters (+Y up, +Z front, -Z rear, +X right, ground at Y = 0.0).\n"
        f"- Pure white-model geometry benchmark: 100% of visual quality is judged under monochrome matte warm-plaster Clay lighting across 6 views (`F, B, T, L, R, ISO`) and normal diagnostics. Focus purely on 3D form, silhouette, crisp chamfers, proportions, watertight manifold topology, exact grounding, and zero floating/interpenetrating parts.\n"
        f"- Mandatory QA bar (all arms): Before calling `finish`, use your available sandbox tools and verification checks to confirm `turn_N.glb` is watertight, manifold, grounded at Y = 0.0, with zero floating components and zero interpenetrating parts, and fix ALL errors and warnings you detect.\n"
        f"- Keep scripts clean, modular, and deterministic; finish each turn promptly once your deliverable is verified.\n"
    )

    param_cli_note = ""
    if task["archetype"] == "parametric":
        param_cli_note = (
            f"\nPARAMETRIC SWEEP CLI CONTRACT:\n"
            f"- Your script `{sdir}/model_turn_N.py` MUST support CLI flags:\n"
            f"  `--out <output.glb> --arm_reach <float> --lift_y <float> --tilt_deg <float>` via `argparse`\n"
            f"  (with defaults `0.42`, `0.36`, `0.0`), so automated sweep evaluation can generate and kinematically verify variants!\n"
        )

    if arm == "arm_b_py_trimesh":
        return (
            common_isolation
            + f"\nMODELING ENVIRONMENT (Python + Trimesh / Manifold3D / Shapely + Universal Skill):\n"
            + f"1. FIRST read `{sdir}/SKILL_3D.md` using `read_file`.\n"
            + f"2. Write clean procedural Python 3 modeling scripts inside `{sdir}` (`model_turn_1.py`, `model_turn_2.py`, `model_turn_3.py`) "
            + f"and execute them using `{sdir}/py3d model_turn_N.py` (provides `numpy`, `trimesh`, `manifold3d`, `shapely`, `scipy`, `mapbox_earcut`).\n"
            + f"3. Export binary glTF deliverables to `{sdir}/turn_1.glb`, `{sdir}/turn_2.glb`, `{sdir}/turn_3.glb`.\n"
            + f"4. Render a 6-view Clay preview PNG and check basic counts/bounds via:\n"
            + f"   `{sdir}/preview_mesh {sdir}/turn_N.glb {sdir}/preview_tN.png`\n"
            + f"   and visually inspect `{sdir}/preview_tN.png` with `read_file`.\n"
            + f"5. Verify `{sdir}/turn_N.glb` exists, is non-empty, and satisfies the mandatory QA bar before calling `finish`."
            + param_cli_note
        )

    if arm == "arm_e_py_inspector":
        prof = task.get("inspection_profile", "standard")
        return (
            common_isolation
            + f"\nMODELING ENVIRONMENT (Python + Trimesh / Manifold3D / Shapely + Spatial Inspector):\n"
            + f"1. FIRST read `{sdir}/SKILL_3D.md` and `{sdir}/SPATIAL_INSPECTOR.md` using `read_file`.\n"
            + f"2. Write clean procedural Python 3 modeling scripts inside `{sdir}` (`model_turn_1.py`, `model_turn_2.py`, `model_turn_3.py`) "
            + f"and execute them using `{sdir}/py3d model_turn_N.py` (provides `numpy`, `trimesh`, `manifold3d`, `shapely`, `scipy`, `mapbox_earcut`).\n"
            + f"3. Export binary glTF deliverables to `{sdir}/turn_1.glb`, `{sdir}/turn_2.glb`, `{sdir}/turn_3.glb`.\n"
            + f"4. Render a 6-view Clay preview PNG via `{sdir}/preview_mesh {sdir}/turn_N.glb {sdir}/preview_tN.png`, and inspect geometry quality via:\n"
            + f"   `{sdir}/validate_asset {sdir}/turn_N.glb --profile {prof} --detect-intersections --strict --auto-focus {sdir}/anomaly_tN.png`\n"
            + f"   (inspect generated PNGs with `read_file`).\n"
            + f"5. Verify `{sdir}/turn_N.glb` exists, is non-empty, and satisfies the mandatory QA bar before calling `finish`."
            + param_cli_note
        )

    # arm_c_polyinvoker_sdk
    prof = task.get("inspection_profile", "standard")
    return (
        common_isolation
        + f"\nMODELING ENVIRONMENT (PolyInvoker Python Graph Builder SDK + Spatial Inspector + MCP):\n"
        + f"1. FIRST read `{sdir}/SKILL.md` and `{sdir}/SDK_README.md` using `read_file`.\n"
        + f"2. Author concise, parametric Python scripts inside `{sdir}` (`model_turn_1.py`, `model_turn_2.py`, `model_turn_3.py`) "
        + f"using the pure-Python `polyinvoker` package already installed in `{sdir}/polyinvoker/` (`Graph`, `Subgraph`, `Inspection`, `PolyInvoker`, `McpClient`, `default_solid_assertions`, `assert_grounded`, `assert_no_floating`, `assert_no_intersections`).\n"
        + f"3. Run your scripts via `{sdir}/py_sdk model_turn_N.py` (sets `PYTHONPATH` and `POLYINVOKER_BIN` automatically).\n"
        + f"4. Prefer a single persistent `with McpClient(root='.') as mcp:` session for iterative inspection, parameter sweeps (`mcp.verify_sweeps(...)`), and strict validation (`mcp.validate_asset(inspection_profile='{prof}', detect_intersections=True, strict=True, auto_focus_path='anomaly_tN.png', overwrite=True)`) so the in-memory DAG cache stays warm instead of spawning repeated cold `polyi` subprocesses.\n"
        + f"5. Save BOTH `{sdir}/turn_N.glb` (with `verify_roundtrip=True` / `verify_export=True`) AND `{sdir}/turn_N.toml` (`g.save('turn_N.toml')`), inspect your rendered `orbit6` PNG via `read_file`, and satisfy the mandatory QA bar before calling `finish`.\n"
        + f"6. For external `.glb` inspection/repair, you can inspect/validate `input_broken.glb` via `mcp.validate_asset(path='input_broken.glb', inspection_profile='{prof}', detect_intersections=True, strict=True)` / `PolyInvoker().inspect('input_broken.glb', sample=5)` and either repair or cleanly reconstruct its exact parametric geometry in `Graph`."
        + param_cli_note
    )


async def run_trajectory(task: dict, arm: str) -> dict:
    tid = task["id"]
    sdir = RUN_DIR / "sandboxes" / tid / arm
    standing = build_standing_prompt(task, arm, sdir)
    modeler = agent(
        standing,
        schema=TURN_SCHEMA,
        role=f"{tid} [{arm[4:10]}]",
        type_name="self",
        workspace="inherit",
        model=MODEL_TIER,
    )

    turn_records = []
    t_total_0 = time.perf_counter()

    # ---- TURN 1: Initial Creation / Diagnosis & Repair ----
    extra_toml = f" and `{sdir}/turn_1.toml`" if arm == "arm_c_polyinvoker_sdk" else ""
    t1_prompt = (
        f"### TURN 1 — Task `{tid}`\n"
        f"{task['turn1_prompt']}\n\n"
        f"Author `{sdir}/model_turn_1.py`, generate `{sdir}/turn_1.glb`{extra_toml}, "
        f"render & visually inspect a 6-view preview PNG inside `{sdir}`, and call `finish`."
    )
    t0 = time.perf_counter()
    try:
        r1 = await modeler(t1_prompt, TURN_SCHEMA)
        ok1, err1 = True, None
    except Exception as e:
        r1 = {"deliverable_file": "", "design_notes": f"ERROR: {e}"}
        ok1, err1 = False, str(e)
    dt1 = round(time.perf_counter() - t0, 2)
    turn_records.append({"turn": 1, "wall_s": dt1, "ok": ok1, "error": err1, "result": r1})

    # Neutral Turn 1 visual snapshot for Turn 2 self-critique (strictly neutral — NO topology_health leak to Arm B!)
    polyi_bin = str(REPO_ROOT / "target/release/polyi")
    t1_file = sdir / "turn_1.glb"
    t1_feedback_png = sdir / "_feedback_turn_1_orbit6.png"
    t1_stats_msg = ""
    if t1_file.exists() and t1_file.stat().st_size > 0:
        pr = subprocess.run(
            [
                polyi_bin,
                "render",
                str(t1_file),
                "--out",
                str(t1_feedback_png),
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
            [polyi_bin, "inspect", str(t1_file), "--level", "none", "--blind-clay", "--compact"],
            capture_output=True,
            text=True,
            check=False,
        )
        if pr.returncode == 0 and pi.returncode == 0:
            rep = json.loads(pi.stdout)
            visual_tris = max(0, rep["counts"]["vertices"] - 2 * rep["counts"]["primitives"])
            b = rep["bounds"]
            t1_stats_msg = (
                f"\nNeutral Turn 1 visual snapshot:\n"
                f"- Visual triangles: {visual_tris}\n"
                f"- Bounds min={b['min']}, max={b['max']}, size={b['size']}\n"
                f"- 6-view Clay render saved at: `{t1_feedback_png}` (inspect it FIRST with `read_file`!).\n"
            )

    # ---- TURN 2: Visual Self-Critique & Craft Refinement ----
    extra_toml_2 = f" and `{sdir}/turn_2.toml`" if arm == "arm_c_polyinvoker_sdk" else ""
    t2_prompt = (
        f"### TURN 2 (Visual Self-Critique & Refinement) — Task `{tid}`\n"
        f"{t1_stats_msg}\n"
        f"Inspect `{t1_feedback_png}` carefully across all 6 views (`F, B, T, L, R, ISO`). "
        f"Critique and substantially refine your model's silhouette hierarchy, chamfers/bevels, 360-degree back/side completeness, "
        f"mechanical proportions, and fix any grounding, floating, intersection, or manifold flaws while honoring all hard constraints.\n"
        f"Save your refined script to `{sdir}/model_turn_2.py` and deliverable to `{sdir}/turn_2.glb`{extra_toml_2} "
        f"(preserving `turn_1.glb` untouched!), verify visually, and call `finish`."
    )
    t0 = time.perf_counter()
    try:
        r2 = await modeler(t2_prompt, TURN_SCHEMA)
        ok2, err2 = True, None
    except Exception as e:
        r2 = {"deliverable_file": "", "design_notes": f"ERROR: {e}"}
        ok2, err2 = False, str(e)
    dt2 = round(time.perf_counter() - t0, 2)
    turn_records.append({"turn": 2, "wall_s": dt2, "ok": ok2, "error": err2, "result": r2})

    # ---- TURN 3: Controlled Engineering Change Request ----
    extra_toml_3 = f" and `{sdir}/turn_3.toml`" if arm == "arm_c_polyinvoker_sdk" else ""
    t3_prompt = (
        f"### TURN 3 (Targeted Engineering Change Request) — Task `{tid}`\n"
        f"{task['turn3_revision']}\n\n"
        f"Apply this revision cleanly onto your Turn 2 design without breaking existing geometry, grounding, manifoldness, or parameter sweeps.\n"
        f"Save your final script to `{sdir}/model_turn_3.py` and deliverable to `{sdir}/turn_3.glb`{extra_toml_3} "
        f"(preserving `turn_1` and `turn_2` files untouched!), verify visually, and call `finish`."
    )
    t0 = time.perf_counter()
    try:
        r3 = await modeler(t3_prompt, TURN_SCHEMA)
        ok3, err3 = True, None
    except Exception as e:
        r3 = {"deliverable_file": "", "design_notes": f"ERROR: {e}"}
        ok3, err3 = False, str(e)
    dt3 = round(time.perf_counter() - t0, 2)
    turn_records.append({"turn": 3, "wall_s": dt3, "ok": ok3, "error": err3, "result": r3})

    total_s = round(time.perf_counter() - t_total_0, 2)
    log(f"Completed {tid} | {arm} in {total_s}s (T1={dt1}s, T2={dt2}s, T3={dt3}s)")
    return {
        "task_id": tid,
        "archetype": task["archetype"],
        "arm": arm,
        "model_tier": MODEL_TIER,
        "total_wall_s": total_s,
        "conversation_id": getattr(modeler, "conversation_id", None),
        "turns": turn_records,
    }


phase("Phase 3 Pilot Ablation: 3 Tasks x 3 Arms (9 Trajectories)")
jobs = [(t, a) for t in TASKS for a in ARMS]
all_traj_results = await parallel(jobs, lambda item: run_trajectory(item[0], item[1]))

out_path = RUN_DIR / "results" / "trajectory_timings.json"
out_path.write_text(json.dumps(all_traj_results, indent=2), encoding="utf-8")
print(f"Saved {len(all_traj_results)} multi-turn trajectory records to {out_path}")
