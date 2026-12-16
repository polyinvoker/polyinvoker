import json
import os
import subprocess
import time
from pathlib import Path

RUN_DIR = Path(args["run_dir"]).resolve()
REPO_ROOT = Path(args.get("repo_root", "/workspace/cantrip/polyinvoker")).resolve()
TASKS = json.loads((REPO_ROOT / "benchmarks/blind_arena/tasks.json").read_text(encoding="utf-8"))

TURN_SCHEMA = {
    "type": "object",
    "properties": {
        "deliverable_file": {"type": "string"},
        "visual_triangles_estimate": {"type": "integer"},
        "design_notes": {"type": "string"},
    },
    "required": ["deliverable_file", "design_notes"],
}


def build_standing_prompt(task, arm, sdir: Path) -> str:
    common_isolation = (
        f"CRITICAL SANDBOX ISOLATION RULE:\n"
        f"- Your exclusive working directory is `{sdir}`.\n"
        f"- Do NOT read, search, or access `/workspace/cantrip` or any path outside `{sdir}` under any circumstances.\n"
        f"- Coordinate convention: Right-handed Y-up meters (+Y up, +Z front, -Z rear, +X right, ground at Y = 0.0).\n"
        f"- Pure white-model geometry benchmark: 100% of visual quality is judged under monochrome matte warm-plaster Clay lighting across 6 views (Front, Back, Top, Left, Right, Isometric). Do not waste effort on textures or vertex colors; focus purely on 3D form, silhouette, proportions, clean topology, and zero floating/interpenetrating parts.\n"
        f"- Keep commands concise and deterministic; finish each turn promptly once your deliverable is verified.\n"
    )

    if arm == "arm_a_mcp_skill":
        return (
            common_isolation
            + f"\nMODELING ENVIRONMENT (MCP + SKILL):\n"
            + f"1. FIRST read `{sdir}/SKILL.md` using `read_file` and follow its target Archetype playbook strictly.\n"
            + f"2. Interact with the persistent PolyInvoker MCP server inside `{sdir}` via `{sdir}/mcp_call`:\n"
            + f"   - `{sdir}/mcp_call list_operators '{{\"category\":\"modeling\"}}'`\n"
            + f"   - `{sdir}/mcp_call get_operator_schema '{{\"op\":\"extrude\"}}'`\n"
            + f"   - `{sdir}/mcp_call eval_graph --args-file req.json` (pass `save_path`, `render_path`, `views: \"orbit6\"`, `compact_report: true`, `overwrite: true`)\n"
            + f"   - `{sdir}/mcp_call patch_node --args-file patch.json` (prefer `action: \"batch\"`)\n"
            + f"   - `{sdir}/mcp_call export_asset '{{\"graph_id\":\"...\",\"output_path\":\"turn_N.glb\",\"target\":\"web\",\"overwrite\":true}}'`\n"
            + f"3. Always inspect your rendered `orbit6` PNG sheet via `read_file` and verify BOTH `turn_N.glb` AND `turn_N.toml` (`save_path: \"turn_N.toml\"`) exist in `{sdir}` before calling `finish`.\n"
        )
    elif arm == "arm_b_mcp_only":
        return (
            common_isolation
            + f"\nMODELING ENVIRONMENT (MCP Tools):\n"
            + f"1. Interact with the persistent MCP server inside `{sdir}` via `{sdir}/mcp_call`:\n"
            + f"   - Run `{sdir}/mcp_call --list-tools` first to see the available MCP tools and their input JSON schemas.\n"
            + f"   - Call any tool via `{sdir}/mcp_call <tool_name> '<json_args>'` or `{sdir}/mcp_call <tool_name> --args-file req.json`.\n"
            + f"2. You can render preview PNGs via `render_sheet` (or `render_path` on `eval_graph`/`patch_node`) and inspect them with `read_file`.\n"
            + f"3. At the end of each Turn N (1, 2, 3), ensure BOTH `{sdir}/turn_N.glb` (via `export_asset`) AND `{sdir}/turn_N.toml` (via `save_path: \"turn_N.toml\"` or writing the TOML) exist in `{sdir}` before calling `finish`.\n"
        )
    else:
        param_cli_note = ""
        if task["archetype"] == "parametric":
            param_cli_note = (
                f"4. PARAMETRIC CLI REQUIREMENT: Your script `{sdir}/model_turn_N.py` MUST accept CLI flags "
                f"`--out <output.obj> --lift_height <float> --platform_w <float> --deck_ext <float>` via `argparse` "
                f"so automated parameter sweeps can invoke `python3 model_turn_N.py --out variant.obj --lift_height ...`!\n"
            )
        return (
            common_isolation
            + f"\nMODELING ENVIRONMENT (Free Procedural Python Modeling):\n"
            + f"1. Write clean Python 3 procedural geometry code (`math`, `numpy`, standard library) inside `{sdir}` (`model_turn_1.py`, `model_turn_2.py`, `model_turn_3.py`) to generate Wavefront `.obj` meshes (`{sdir}/turn_1.obj`, `{sdir}/turn_2.obj`, `{sdir}/turn_3.obj`).\n"
            + f"   - Emit clean outward-wound polygons (`v x y z`, `f i1 i2 i3 ...`, optional `o <part_name>` for distinct sub-parts).\n"
            + f"   - For simulation collision hulls if requested, emit convex hull faces under `o collider_0`, `o collider_1`, etc.\n"
            + f"2. Validate your mesh and render a 6-view (`F, B, T, L, R, ISO`) Clay preview PNG at any time by running:\n"
            + f"   `{sdir}/preview_mesh {sdir}/turn_N.obj {sdir}/preview_tN.png`\n"
            + f"   and visually inspect `{sdir}/preview_tN.png` using `read_file`!\n"
            + f"3. Verify `{sdir}/turn_N.obj` exists and is non-empty before calling `finish`.\n"
            + param_cli_note
        )


async def run_trajectory(task, arm):
    tid = task["id"]
    sdir = RUN_DIR / "sandboxes" / tid / arm
    ext = "obj" if arm == "arm_c_free_python" else "glb"
    standing = build_standing_prompt(task, arm, sdir)
    modeler = agent(
        standing,
        schema=TURN_SCHEMA,
        role=f"{tid} [{arm[4:9]}]",
        type_name="self",
        workspace="inherit",
        model="inherit",
    )

    turn_records = []
    t_total_0 = time.perf_counter()

    # ---- TURN 1: Initial Creation ----
    t1_prompt = (
        f"### TURN 1 (Initial Creation) — Task `{tid}`\n"
        f"{task['turn1_prompt']}\n\n"
        f"Save your final Turn 1 mesh deliverable to `{sdir}/turn_1.{ext}`"
        + (f" (and `{sdir}/turn_1.toml`)" if ext == "glb" else f" (generated by `{sdir}/model_turn_1.py`)")
        + ", render & visually inspect a 6-view preview PNG inside your sandbox, and call `finish`."
    )
    t0 = time.perf_counter()
    try:
        r1 = await modeler(t1_prompt, TURN_SCHEMA)
        ok1 = True
        err1 = None
    except Exception as e:
        r1 = {"deliverable_file": "", "design_notes": f"ERROR: {e}"}
        ok1 = False
        err1 = str(e)
    dt1 = round(time.perf_counter() - t0, 2)
    turn_records.append({"turn": 1, "wall_s": dt1, "ok": ok1, "error": err1, "result": r1})

    # Generate unified standardized Turn-1 orbit6 feedback PNG for Turn 2 self-critique
    polyi_bin = str(REPO_ROOT / "target/release/polyi")
    t1_file = sdir / f"turn_1.{ext}"
    t1_feedback_png = sdir / "_feedback_turn_1_orbit6.png"
    t1_stats_msg = ""
    if t1_file.exists():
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
        )
        pi = subprocess.run(
            [polyi_bin, "inspect", str(t1_file), "--blind-clay", "--compact"],
            capture_output=True,
            text=True,
        )
        if pr.returncode == 0 and pi.returncode == 0:
            rep = json.loads(pi.stdout)
            visual_tris = max(0, rep["counts"]["vertices"] - 2 * rep["counts"]["primitives"])
            th = rep["topology_health"]
            b = rep["bounds"]
            t1_stats_msg = (
                f"\nMeasured Turn 1 geometry telemetry:\n"
                f"- Visual triangles: {visual_tris}\n"
                f"- Bounds min={b['min']}, max={b['max']}, size={b['size']}\n"
                f"- Topology: is_manifold={th['is_manifold']}, is_watertight={th['is_watertight']}, "
                f"degenerate_faces={th['degenerate_faces']}, floating_components={th['floating_components']}\n"
                f"- 6-view Clay render saved at: `{t1_feedback_png}` (inspect it FIRST with `read_file`!).\n"
            )

    # ---- TURN 2: Visual Self-Critique & Craft Refinement ----
    t2_prompt = (
        f"### TURN 2 (Visual Self-Critique & Refinement) — Task `{tid}`\n"
        f"{t1_stats_msg}\n"
        f"Inspect `{t1_feedback_png}` carefully across all 6 views (`F, B, T, L, R, ISO`). "
        f"Critique and substantially refine your model's primary/secondary/tertiary silhouette hierarchy, "
        f"chamfers/moldings, 360-degree back/side completeness, proportions, and fix any floating/clipping/budget/snap flaws while honoring all hard constraints.\n"
        f"Save your refined Turn 2 deliverable to `{sdir}/turn_2.{ext}`"
        + (f" (and `{sdir}/turn_2.toml`, preserving `turn_1.{ext}` untouched!)" if ext == "glb" else f" (from `{sdir}/model_turn_2.py`, preserving `turn_1.obj` untouched!)")
        + " and call `finish`."
    )
    t0 = time.perf_counter()
    try:
        r2 = await modeler(t2_prompt, TURN_SCHEMA)
        ok2 = True
        err2 = None
    except Exception as e:
        r2 = {"deliverable_file": "", "design_notes": f"ERROR: {e}"}
        ok2 = False
        err2 = str(e)
    dt2 = round(time.perf_counter() - t0, 2)
    turn_records.append({"turn": 2, "wall_s": dt2, "ok": ok2, "error": err2, "result": r2})

    # ---- TURN 3: Controlled Client Change Request ----
    t3_prompt = (
        f"### TURN 3 (Targeted Client Change Request) — Task `{tid}`\n"
        f"{task['turn3_revision']}\n\n"
        f"Apply this modification cleanly onto your Turn 2 design without breaking existing geometry, grounding, or constraints.\n"
        f"Save your final Turn 3 deliverable to `{sdir}/turn_3.{ext}`"
        + (f" (and `{sdir}/turn_3.toml`, preserving `turn_1` and `turn_2` files untouched!)" if ext == "glb" else f" (from `{sdir}/model_turn_3.py`, preserving `turn_1` and `turn_2` files untouched!)")
        + ", visually verify the updated 6-view render, and call `finish`."
    )
    t0 = time.perf_counter()
    try:
        r3 = await modeler(t3_prompt, TURN_SCHEMA)
        ok3 = True
        err3 = None
    except Exception as e:
        r3 = {"deliverable_file": "", "design_notes": f"ERROR: {e}"}
        ok3 = False
        err3 = str(e)
    dt3 = round(time.perf_counter() - t0, 2)
    turn_records.append({"turn": 3, "wall_s": dt3, "ok": ok3, "error": err3, "result": r3})

    total_s = round(time.perf_counter() - t_total_0, 2)
    # Shut down sandbox MCP daemon cleanly
    mcp_script = sdir / "mcp_call"
    if mcp_script.exists():
        subprocess.run([str(mcp_script), "--shutdown"], capture_output=True)

    log(f"Completed {tid} | {arm} in {total_s}s (T1={dt1}s, T2={dt2}s, T3={dt3}s)")
    return {
        "task_id": tid,
        "archetype": task["archetype"],
        "arm": arm,
        "total_wall_s": total_s,
        "turns": turn_records,
    }


ARMS = ["arm_a_mcp_skill", "arm_b_mcp_only", "arm_c_free_python"]
all_traj_results = []

# Run in 3 balanced waves so all 3 arms of each task always run concurrently under identical load!
waves = [
    ("Wave 1: Low-Poly & Modular (P1, P2)", TASKS[0:2]),
    ("Wave 2: Multi-Prop Scene & Parametric Sim (P3, P4)", TASKS[2:4]),
    ("Wave 3: Close-Up Hero Showcase (P5)", TASKS[4:5]),
]

for wave_title, wave_tasks in waves:
    phase(wave_title)
    jobs = [(t, a) for t in wave_tasks for a in ARMS]
    wave_res = await parallel(jobs, lambda item: run_trajectory(item[0], item[1]))
    all_traj_results.extend(wave_res)

out_path = RUN_DIR / "results" / "trajectory_timings.json"
out_path.write_text(json.dumps(all_traj_results, indent=2), encoding="utf-8")
print(f"Saved {len(all_traj_results)} multi-turn trajectory records to {out_path}")
