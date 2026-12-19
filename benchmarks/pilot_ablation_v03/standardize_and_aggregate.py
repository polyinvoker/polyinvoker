#!/usr/bin/env python3
"""Standardizes all Phase 3 Pilot Ablation snapshots into anonymized double-blind Clay PNGs,
runs independent scale-aware strict QA validation (`polyi validate --strict`), executes automated
parameter sweeps on parametric tasks (`A4_monitor_arm`), collects source-code & telemetry metrics,
and aggregates Bradley-Terry Elo + bootstrap CIs + causal ablation deltas (`E - B`, `C - E`, `C - B`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any

ARMS = ["arm_b_py_trimesh", "arm_e_py_inspector", "arm_c_polyinvoker_sdk"]


def find_turn_deliverable(sdir: Path, turn: int) -> Path | None:
    for ext in ("glb", "obj", "toml", "json"):
        p = sdir / f"turn_{turn}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def parse_sandbox_telemetry(sdir: Path) -> dict[str, Any]:
    calls = 0
    errors = 0
    tool_ms = 0.0
    by_tool: dict[str, int] = {}
    fpath = sdir / ".arm_telemetry.jsonl"
    if fpath.exists():
        for line in fpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            calls += 1
            tname = str(row.get("tool", "unknown"))
            by_tool[tname] = by_tool.get(tname, 0) + 1
            if row.get("is_error"):
                errors += 1
            tool_ms += float(row.get("ms", 0.0))
    return {
        "tool_calls": calls,
        "tool_errors": errors,
        "cumulative_tool_ms": round(tool_ms, 2),
        "by_tool": by_tool,
    }


def measure_source_footprint(sdir: Path, turn: int) -> dict[str, Any]:
    py_file = sdir / f"model_turn_{turn}.py"
    toml_file = sdir / f"turn_{turn}.toml"
    out: dict[str, Any] = {
        "py_bytes": None,
        "py_lines": None,
        "toml_bytes": None,
        "toml_lines": None,
    }
    if py_file.exists():
        txt = py_file.read_text(encoding="utf-8", errors="replace")
        out["py_bytes"] = py_file.stat().st_size
        out["py_lines"] = len(txt.splitlines())
    if toml_file.exists():
        txt = toml_file.read_text(encoding="utf-8", errors="replace")
        out["toml_bytes"] = toml_file.stat().st_size
        out["toml_lines"] = len(txt.splitlines())
    return out


def validate_mesh_strict(
    polyi_bin: str,
    mesh_path: Path,
    profile: str,
    detect_intersections: bool,
) -> dict[str, Any]:
    cmd = [polyi_bin, "validate", str(mesh_path), "--profile", profile, "--strict", "--compact"]
    if detect_intersections:
        cmd.append("--detect-intersections")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    parsed = None
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError:
            parsed = None
    if parsed is None:
        return {
            "ok": False,
            "passed": False,
            "strict_passed": False,
            "error": (proc.stderr or proc.stdout).strip()[:400],
        }
    th = parsed.get("topology_health") or {}
    bounds = parsed.get("bounds")
    min_y = float(bounds["min"][1]) if bounds and bounds.get("min") else None
    ground_tol = 0.0005 if profile == "mechanical" else 0.003
    grounded_ok = (min_y is not None) and (abs(min_y) <= ground_tol)
    return {
        "ok": True,
        "passed": bool(parsed.get("passed", False)),
        "strict_passed": bool(parsed.get("strict_passed", False)),
        "grounded_ok": grounded_ok,
        "min_y": round(min_y, 5) if min_y is not None else None,
        "error_codes": [e.get("code") for e in parsed.get("errors", [])],
        "warning_codes": [w.get("code") for w in parsed.get("warnings", [])],
        "hint_codes": [h.get("code") for h in parsed.get("hints", [])],
        "topology_health": th,
        "bounds": bounds,
        "counts": parsed.get("counts"),
    }


def run_parametric_sweeps(
    polyi_bin: str,
    sdir: Path,
    arm: str,
    turn: int,
    task: dict[str, Any],
) -> dict[str, Any] | None:
    sweep_sets = task.get("sweep_sets") or []
    if not sweep_sets:
        return None
    sweep_dir = sdir / f"_sweeps_t{turn}"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    profile = task.get("inspection_profile", "standard")
    detect_intersections = bool(task.get("detect_intersections", True))

    py_script = sdir / f"model_turn_{turn}.py"
    toml_graph = sdir / f"turn_{turn}.toml"
    py_runner = sdir / ("py_sdk" if arm == "arm_c_polyinvoker_sdk" else "py3d")

    details = []
    passed_strict = 0
    passed_basic = 0
    for idx, pset in enumerate(sweep_sets):
        out_glb = sweep_dir / f"sweep_{idx}.glb"
        if out_glb.exists():
            out_glb.unlink()
        gen_ok = False
        gen_method = None
        gen_err = None

        # Prefer native Graph IR parameter sweep for PolyInvoker TOML if present; fallback to Python CLI flags.
        if arm == "arm_c_polyinvoker_sdk" and toml_graph.exists():
            cmd = [polyi_bin, "eval", str(toml_graph), "--out", str(out_glb), "--compact"]
            for k, v in pset.items():
                cmd.append(f"--param={k}={json.dumps(v)}")
            pr = subprocess.run(cmd, cwd=str(sdir), capture_output=True, text=True, timeout=60, check=False)
            if pr.returncode in (0, 2) and out_glb.exists() and out_glb.stat().st_size > 0:
                gen_ok = True
                gen_method = "toml_param_eval"
            else:
                gen_err = (pr.stderr or pr.stdout).strip()[:300]

        if not gen_ok and py_script.exists() and py_runner.exists():
            cmd = [str(py_runner), str(py_script), "--out", str(out_glb)]
            for k, v in pset.items():
                cmd.extend([f"--{k}", str(v)])
            try:
                pr = subprocess.run(cmd, cwd=str(sdir), capture_output=True, text=True, timeout=60, check=False)
                if pr.returncode == 0 and out_glb.exists() and out_glb.stat().st_size > 0:
                    gen_ok = True
                    gen_method = "python_cli"
                else:
                    gen_err = (pr.stderr or pr.stdout).strip()[:300]
            except subprocess.TimeoutExpired:
                gen_err = "sweep script timed out (60s)"

        if gen_ok:
            val = validate_mesh_strict(polyi_bin, out_glb, profile, detect_intersections)
            s_pass = bool(val.get("strict_passed") and val.get("grounded_ok"))
            b_pass = bool(val.get("passed"))
            if s_pass:
                passed_strict += 1
            if b_pass:
                passed_basic += 1
            details.append(
                {
                    "params": pset,
                    "generated": True,
                    "method": gen_method,
                    "strict_passed": s_pass,
                    "passed": b_pass,
                    "grounded_ok": val.get("grounded_ok"),
                    "error_codes": val.get("error_codes", []),
                    "warning_codes": val.get("warning_codes", []),
                }
            )
        else:
            details.append(
                {
                    "params": pset,
                    "generated": False,
                    "error": gen_err or "sweep deliverable not produced",
                    "strict_passed": False,
                    "passed": False,
                }
            )

    return {
        "total": len(sweep_sets),
        "strict_passed_count": passed_strict,
        "basic_passed_count": passed_basic,
        "all_strict_passed": passed_strict == len(sweep_sets),
        "details": details,
    }


def standardize_all(repo_root: Path, run_dir: Path, tasks_file: Path, seed: int = 20261219) -> None:
    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
    polyi_bin = str((repo_root / "target/release/polyi").resolve())
    blind_dir = run_dir / "blind_pool"
    blind_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)

    secret_map: dict[str, Any] = {}
    quant_records: list[dict[str, Any]] = []

    for task in tasks:
        tid = task["id"]
        profile = task.get("inspection_profile", "standard")
        detect_intersections = bool(task.get("detect_intersections", True))
        for arm in ARMS:
            sdir = run_dir / "sandboxes" / tid / arm
            telem = parse_sandbox_telemetry(sdir)
            for turn in (1, 2, 3):
                deliv = find_turn_deliverable(sdir, turn)
                raw_tag = f"{seed}:{tid}:{arm}:turn_{turn}"
                anon_id = "cand_" + hashlib.sha256(raw_tag.encode("utf-8")).hexdigest()[:10]
                orbit6_png = blind_dir / f"{anon_id}_orbit6.png"
                diag_png = blind_dir / f"{anon_id}_diag.png"

                rec: dict[str, Any] = {
                    "task_id": tid,
                    "archetype": task["archetype"],
                    "inspection_profile": profile,
                    "arm": arm,
                    "turn": turn,
                    "anon_id": anon_id,
                    "deliverable": str(deliv) if deliv else None,
                    "orbit6_png": str(orbit6_png),
                    "diag_png": str(diag_png),
                    "source_footprint": measure_source_footprint(sdir, turn),
                    "telemetry": telem,
                }

                if deliv is None:
                    rec["valid"] = False
                    rec["qa"] = {"ok": False, "passed": False, "strict_passed": False, "grounded_ok": False}
                    rec["sweeps"] = None
                    quant_records.append(rec)
                    secret_map[anon_id] = rec
                    continue

                qa = validate_mesh_strict(polyi_bin, deliv, profile, detect_intersections)
                pr_orb = subprocess.run(
                    [
                        polyi_bin,
                        "render",
                        str(deliv),
                        "--out",
                        str(orbit6_png),
                        "--views",
                        "orbit6",
                        "--blind-clay",
                        "--no-outlines",
                        "--size",
                        "1200",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                pr_diag = subprocess.run(
                    [
                        polyi_bin,
                        "render",
                        str(deliv),
                        "--out",
                        str(diag_png),
                        "--views",
                        "diagnostic",
                        "--blind-clay",
                        "--no-outlines",
                        "--size",
                        "1200",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if not qa.get("ok") or pr_orb.returncode != 0 or pr_diag.returncode != 0:
                    rec["valid"] = False
                    rec["error"] = (qa.get("error") or pr_orb.stderr or pr_diag.stderr).strip()[:400]
                    rec["qa"] = qa
                else:
                    counts = qa.get("counts") or {}
                    visual_tris = max(0, int(counts.get("vertices", 0)) - 2 * int(counts.get("primitives", 0)))
                    rec["valid"] = True
                    rec["visual_triangles"] = visual_tris
                    rec["qa"] = qa
                    rec["bounds"] = qa.get("bounds")
                    rec["topology_health"] = qa.get("topology_health")

                rec["sweeps"] = run_parametric_sweeps(polyi_bin, sdir, arm, turn, task)
                quant_records.append(rec)
                secret_map[anon_id] = rec

    # Build strictly anonymized Blind Judge Matchup Manifests
    rng = random.Random(seed)
    by_key = {(r["task_id"], r["arm"], r["turn"]): r for r in quant_records}
    arm_pairs = [
        ("arm_b_py_trimesh", "arm_e_py_inspector"),
        ("arm_b_py_trimesh", "arm_c_polyinvoker_sdk"),
        ("arm_e_py_inspector", "arm_c_polyinvoker_sdk"),
    ]

    pairwise_jobs = []
    for task in tasks:
        tid = task["id"]
        for turn in (1, 2, 3):
            for arm_x, arm_y in arm_pairs:
                rx = by_key[(tid, arm_x, turn)]
                ry = by_key[(tid, arm_y, turn)]
                if not (rx.get("valid") and ry.get("valid")):
                    continue
                for order_idx, (c1, c2) in enumerate([(rx, ry), (ry, rx)]):
                    jid = f"pair_{tid}_t{turn}_{arm_x[4]}_{arm_y[4]}_ord{order_idx}"
                    extra_meta = ""
                    if task.get("sweep_sets") and c1.get("sweeps") and c2.get("sweeps"):
                        extra_meta = (
                            f"\nAutomated 3-preset parameter sweep QA results:\n"
                            f"- Candidate_1: {c1['sweeps']['strict_passed_count']}/{c1['sweeps']['total']} sweeps strict-passed\n"
                            f"- Candidate_2: {c2['sweeps']['strict_passed_count']}/{c2['sweeps']['total']} sweeps strict-passed"
                        )
                    pairwise_jobs.append(
                        {
                            "job_id": jid,
                            "task_id": tid,
                            "archetype": task["archetype"],
                            "turn": turn,
                            "task_prompt": task["turn1_prompt"]
                            + (f"\n\nTurn 3 Engineering Revision Applied: {task['turn3_revision']}" if turn == 3 else ""),
                            "extra_factual_telemetry": extra_meta,
                            "cand_1_anon": c1["anon_id"],
                            "cand_1_orbit6": c1["orbit6_png"],
                            "cand_1_diag": c1["diag_png"],
                            "cand_2_anon": c2["anon_id"],
                            "cand_2_orbit6": c2["orbit6_png"],
                            "cand_2_diag": c2["diag_png"],
                            "_secret_arm_1": c1["arm"],
                            "_secret_arm_2": c2["arm"],
                        }
                    )

    progression_jobs = []
    for task in tasks:
        tid = task["id"]
        for arm in ARMS:
            for t_prev, t_next in [(1, 2), (2, 3)]:
                rp = by_key[(tid, arm, t_prev)]
                rn = by_key[(tid, arm, t_next)]
                if not (rp.get("valid") and rn.get("valid")):
                    continue
                swapped = rng.random() < 0.5
                c_alpha, c_beta = (rn, rp) if swapped else (rp, rn)
                progression_jobs.append(
                    {
                        "job_id": f"prog_{tid}_{arm[4:6]}_t{t_prev}v{t_next}",
                        "task_id": tid,
                        "archetype": task["archetype"],
                        "transition": f"T{t_prev}->T{t_next}",
                        "base_prompt": task["turn1_prompt"],
                        "revision_goal": (
                            "Visual self-critique refinement: improve silhouette hierarchy, chamfers/bevels, 360-degree completeness, and fix grounding/floating/intersection defects."
                            if t_next == 2
                            else task["turn3_revision"]
                        ),
                        "alpha_anon": c_alpha["anon_id"],
                        "alpha_orbit6": c_alpha["orbit6_png"],
                        "beta_anon": c_beta["anon_id"],
                        "beta_orbit6": c_beta["orbit6_png"],
                        "_secret_arm": arm,
                        "_secret_alpha_turn": c_alpha["turn"],
                        "_secret_beta_turn": c_beta["turn"],
                    }
                )

    (run_dir / "results/secret_key.json").write_text(json.dumps(secret_map, indent=2), encoding="utf-8")
    (run_dir / "results/geometry_telemetry.json").write_text(json.dumps(quant_records, indent=2), encoding="utf-8")
    (run_dir / "results/pairwise_jobs.json").write_text(json.dumps(pairwise_jobs, indent=2), encoding="utf-8")
    (run_dir / "results/progression_jobs.json").write_text(json.dumps(progression_jobs, indent=2), encoding="utf-8")
    print(
        f"Standardized {len(quant_records)} snapshots ({sum(1 for r in quant_records if r.get('valid'))} valid) "
        f"-> {len(pairwise_jobs)} blind pairwise jobs + {len(progression_jobs)} blind progression jobs."
    )


def fit_bradley_terry_elo(arms: list[str], matches: list[tuple[str, str, float]], iters: int = 200, base_elo: float = 1000.0) -> dict[str, float]:
    strengths = {a: 1.0 for a in arms}
    virtual = []
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            virtual.append((a, b, 0.5))
    all_m = list(matches) + [(a, b, 0.05) for a, b, _ in virtual] + [(b, a, 0.05) for a, b, _ in virtual]

    for _ in range(iters):
        new_s = {}
        for i_arm in arms:
            wins = 0.0
            denom = 0.0
            for a, b, score_a in all_m:
                if a == i_arm:
                    wins += score_a
                    denom += 1.0 / (strengths[i_arm] + strengths[b])
                elif b == i_arm:
                    wins += 1.0 - score_a
                    denom += 1.0 / (strengths[a] + strengths[i_arm])
            new_s[i_arm] = (wins / max(denom, 1e-12)) if denom > 0 else strengths[i_arm]
        geo_mean = math.exp(sum(math.log(max(v, 1e-12)) for v in new_s.values()) / len(arms))
        strengths = {k: v / geo_mean for k, v in new_s.items()}

    return {k: round(base_elo + 400.0 * math.log10(max(v, 1e-12)), 1) for k, v in strengths.items()}


def weighted_rubric_score(rubric_dict: dict[str, Any]) -> float:
    weights = {
        "spec_compliance": 0.25,
        "silhouette_hierarchy": 0.20,
        "surface_craft": 0.20,
        "structural_coherence": 0.20,
        "completeness_360": 0.15,
    }
    return sum(float(rubric_dict.get(k, 5.0)) * w for k, w in weights.items()) * 10.0


def extract_conversation_tokens(conv_id: str | None) -> dict[str, int] | None:
    if not conv_id:
        return None
    tpath = Path.home() / ".gemini/antigravity/brain" / conv_id / ".system_generated/logs/transcript.jsonl"
    if not tpath.exists():
        return None
    inp = 0
    cache_read = 0
    out = 0
    steps = 0
    for line in tpath.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("source") == "MODEL" and ("input_tokens" in row or "output_tokens" in row):
            inp += int(row.get("input_tokens") or 0)
            cache_read += int(row.get("cache_read_tokens") or 0)
            out += int(row.get("output_tokens") or 0)
            steps += 1
    return {
        "model_calls": steps,
        "input_tokens": inp,
        "cache_read_tokens": cache_read,
        "output_tokens": out,
        "total_tokens": inp + cache_read + out,
    }


def aggregate_results(run_dir: Path) -> None:
    res_dir = run_dir / "results"
    quant = json.loads((res_dir / "geometry_telemetry.json").read_text(encoding="utf-8"))
    pair_jobs = json.loads((res_dir / "pairwise_jobs.json").read_text(encoding="utf-8"))
    prog_jobs = json.loads((res_dir / "progression_jobs.json").read_text(encoding="utf-8"))
    pair_out = json.loads((res_dir / "pairwise_judgments.json").read_text(encoding="utf-8"))
    prog_out = json.loads((res_dir / "progression_judgments.json").read_text(encoding="utf-8"))
    traj_meta = json.loads((res_dir / "trajectory_timings.json").read_text(encoding="utf-8"))

    pair_by_id = {r["job_id"]: r for r in pair_out if isinstance(r, dict) and "job_id" in r}
    grouped_pairs: dict[tuple[str, int, str, str], list[float]] = {}
    rubric_accum: dict[tuple[str, str, int], list[float]] = {}

    for job in pair_jobs:
        jid = job["job_id"]
        if jid not in pair_by_id:
            continue
        jres = pair_by_id[jid]
        a1, a2 = job["_secret_arm_1"], job["_secret_arm_2"]
        tid, turn = job["task_id"], job["turn"]

        rubric_accum.setdefault((tid, a1, turn), []).append(weighted_rubric_score(jres["candidate_1_scores"]))
        rubric_accum.setdefault((tid, a2, turn), []).append(weighted_rubric_score(jres["candidate_2_scores"]))

        w = jres["winner"]
        score_1 = 1.0 if w == "candidate_1" else (0.0 if w == "candidate_2" else 0.5)
        canon = (tid, turn, min(a1, a2), max(a1, a2))
        score_min = score_1 if a1 == canon[2] else (1.0 - score_1)
        grouped_pairs.setdefault(canon, []).append(score_min)

    consistent_swaps = 0
    total_swaps = 0
    bt_all: list[tuple[str, str, float]] = []
    bt_by_turn: dict[int, list[tuple[str, str, float]]] = {1: [], 2: [], 3: []}
    bt_by_task: dict[str, list[tuple[str, str, float]]] = {}
    head_to_head: dict[str, dict[str, Any]] = {}

    for (tid, turn, ax, ay), scores in grouped_pairs.items():
        if len(scores) == 2:
            total_swaps += 1
            if not ((scores[0] == 1.0 and scores[1] == 0.0) or (scores[0] == 0.0 and scores[1] == 1.0)):
                consistent_swaps += 1
        avg_s = sum(scores) / len(scores)
        bt_all.append((ax, ay, avg_s))
        bt_by_turn[turn].append((ax, ay, avg_s))
        bt_by_task.setdefault(tid, []).append((ax, ay, avg_s))
        hkey = f"{ax}_vs_{ay}"
        rec = head_to_head.setdefault(hkey, {"wins_x": 0, "wins_y": 0, "ties": 0, "matches": 0})
        rec["matches"] += 1
        if avg_s > 0.55:
            rec["wins_x"] += 1
        elif avg_s < 0.45:
            rec["wins_y"] += 1
        else:
            rec["ties"] += 1

    elo_overall = fit_bradley_terry_elo(ARMS, bt_all)
    elo_by_turn = {t: fit_bradley_terry_elo(ARMS, bt_by_turn[t]) for t in (1, 2, 3)}
    elo_by_task = {tid: fit_bradley_terry_elo(ARMS, ms) for tid, ms in bt_by_task.items()}

    rng = random.Random(42)
    boot_elos: dict[str, list[float]] = {a: [] for a in ARMS}
    if bt_all:
        for _ in range(300):
            sample = [rng.choice(bt_all) for _ in range(len(bt_all))]
            be = fit_bradley_terry_elo(ARMS, sample)
            for a in ARMS:
                boot_elos[a].append(be[a])
    elo_ci95 = {
        a: ([sorted(boot_elos[a])[7], sorted(boot_elos[a])[292]] if boot_elos[a] else [1000.0, 1000.0])
        for a in ARMS
    }

    # Chronology-blinded progression audit
    prog_by_id = {r["job_id"]: r for r in prog_out if isinstance(r, dict) and "job_id" in r}
    prog_stats = {
        a: {"T1->T2": {"improved": 0, "tie": 0, "regressed": 0}, "T2->T3": {"improved": 0, "tie": 0, "regressed": 0}}
        for a in ARMS
    }
    for pjob in prog_jobs:
        jid = pjob["job_id"]
        if jid not in prog_by_id:
            continue
        pres = prog_by_id[jid]
        arm = pjob["_secret_arm"]
        tr = pjob["transition"]
        pref = pres["better_version"]
        alpha_is_newer = pjob["_secret_alpha_turn"] > pjob["_secret_beta_turn"]
        if pref == "tie":
            prog_stats[arm][tr]["tie"] += 1
        elif (pref == "alpha" and alpha_is_newer) or (pref == "beta" and not alpha_is_newer):
            prog_stats[arm][tr]["improved"] += 1
        else:
            prog_stats[arm][tr]["regressed"] += 1

    # Enrich trajectories with token telemetry if available
    traj_tokens: dict[tuple[str, str], dict[str, int] | None] = {}
    for tm in traj_meta:
        tok = extract_conversation_tokens(tm.get("conversation_id"))
        tm["tokens"] = tok
        traj_tokens[(tm["task_id"], tm["arm"])] = tok

    per_snapshot = []
    for r in quant:
        key = (r["task_id"], r["arm"], r["turn"])
        j_list = rubric_accum.get(key, [])
        j_mean = round(sum(j_list) / len(j_list), 2) if j_list else None
        qa = r.get("qa") or {}
        th = r.get("topology_health") or {}
        per_snapshot.append(
            {
                "task_id": r["task_id"],
                "archetype": r["archetype"],
                "arm": r["arm"],
                "turn": r["turn"],
                "valid": bool(r.get("valid")),
                "blind_judge_score": j_mean,
                "strict_qa_passed": bool(qa.get("strict_passed") and qa.get("grounded_ok")),
                "strict_validator_only": bool(qa.get("strict_passed")),
                "basic_qa_passed": bool(qa.get("passed")),
                "grounded_ok": bool(qa.get("grounded_ok")),
                "min_y": qa.get("min_y"),
                "is_manifold": th.get("is_manifold"),
                "is_watertight": th.get("is_watertight"),
                "floating_components": th.get("floating_components"),
                "intersecting_pairs": th.get("intersecting_pairs"),
                "non_manifold_edges": th.get("non_manifold_edges"),
                "degenerate_faces": th.get("degenerate_faces"),
                "visual_triangles": r.get("visual_triangles", 0),
                "sweeps": r.get("sweeps"),
                "source_footprint": r.get("source_footprint"),
                "orbit6_png": r["orbit6_png"],
                "diag_png": r["diag_png"],
            }
        )

    arm_summaries: dict[str, Any] = {}
    for a in ARMS:
        a_snaps = [s for s in per_snapshot if s["arm"] == a]
        t3_snaps = [s for s in a_snaps if s["turn"] == 3]
        a_trajs = [tm for tm in traj_meta if tm["arm"] == a]
        t_scores = {}
        for t in (1, 2, 3):
            ts = [s for s in a_snaps if s["turn"] == t]
            scored = [s["blind_judge_score"] for s in ts if s["blind_judge_score"] is not None]
            t_scores[f"turn_{t}"] = {
                "mean_blind_judge": round(sum(scored) / max(len(scored), 1), 2) if scored else None,
                "elo": elo_by_turn[t][a],
                "strict_qa_pass_count": sum(1 for s in ts if s["strict_qa_passed"]),
                "total": len(ts),
            }

        py_bytes_list = [
            s["source_footprint"]["py_bytes"]
            for s in t3_snaps
            if s.get("source_footprint") and s["source_footprint"].get("py_bytes") is not None
        ]
        py_lines_list = [
            s["source_footprint"]["py_lines"]
            for s in t3_snaps
            if s.get("source_footprint") and s["source_footprint"].get("py_lines") is not None
        ]
        toml_bytes_list = [
            s["source_footprint"]["toml_bytes"]
            for s in t3_snaps
            if s.get("source_footprint") and s["source_footprint"].get("toml_bytes") is not None
        ]
        sweep_snaps = [s["sweeps"] for s in t3_snaps if s.get("sweeps")]
        sweep_passed = sum(sw["strict_passed_count"] for sw in sweep_snaps)
        sweep_total = sum(sw["total"] for sw in sweep_snaps)

        avg_wall_s = round(sum(tm["total_wall_s"] for tm in a_trajs) / max(len(a_trajs), 1), 2)
        toks = [tm["tokens"] for tm in a_trajs if tm.get("tokens")]
        avg_out_tokens = round(sum(tk["output_tokens"] for tk in toks) / len(toks), 1) if toks else None
        avg_total_tokens = round(sum(tk["total_tokens"] for tk in toks) / len(toks), 1) if toks else None
        avg_model_calls = round(sum(tk["model_calls"] for tk in toks) / len(toks), 1) if toks else None

        # Aggregate sandbox tool telemetry (deduped per trajectory from Turn 3 records)
        t3_raw = [r for r in quant if r["arm"] == a and r["turn"] == 3]
        total_tool_calls = sum(r["telemetry"]["tool_calls"] for r in t3_raw)
        total_tool_errors = sum(r["telemetry"]["tool_errors"] for r in t3_raw)

        arm_summaries[a] = {
            "overall_elo": elo_overall[a],
            "elo_95ci": elo_ci95[a],
            "by_turn": t_scores,
            "strict_qa_pass_rate_all_turns": round(
                sum(1 for s in a_snaps if s["strict_qa_passed"]) / max(len(a_snaps), 1), 4
            ),
            "strict_qa_pass_rate_turn3": round(
                sum(1 for s in t3_snaps if s["strict_qa_passed"]) / max(len(t3_snaps), 1), 4
            ),
            "turn3_sweep_strict_passed": f"{sweep_passed}/{sweep_total}" if sweep_total else "n/a",
            "progression_blind_audit": prog_stats[a],
            "avg_3turn_wall_seconds": avg_wall_s,
            "avg_turn3_py_bytes": round(sum(py_bytes_list) / len(py_bytes_list), 1) if py_bytes_list else None,
            "avg_turn3_py_lines": round(sum(py_lines_list) / len(py_lines_list), 1) if py_lines_list else None,
            "avg_turn3_toml_bytes": round(sum(toml_bytes_list) / len(toml_bytes_list), 1) if toml_bytes_list else None,
            "avg_model_calls": avg_model_calls,
            "avg_output_tokens": avg_out_tokens,
            "avg_total_tokens": avg_total_tokens,
            "total_sandbox_tool_calls": total_tool_calls,
            "total_sandbox_tool_errors": total_tool_errors,
        }

    # Causal attribution deltas: E - B (Spatial Inspector alone), C - E (PolyInvoker Engine + SDK), C - B (Full Stack)
    def delta(arm_hi: str, arm_lo: str) -> dict[str, Any]:
        hi, lo = arm_summaries[arm_hi], arm_summaries[arm_lo]
        t3_hi = hi["by_turn"]["turn_3"]["mean_blind_judge"]
        t3_lo = lo["by_turn"]["turn_3"]["mean_blind_judge"]
        return {
            "elo_delta": round(hi["overall_elo"] - lo["overall_elo"], 1),
            "turn3_judge_delta": round(t3_hi - t3_lo, 2) if (t3_hi is not None and t3_lo is not None) else None,
            "strict_qa_all_turns_delta": round(
                hi["strict_qa_pass_rate_all_turns"] - lo["strict_qa_pass_rate_all_turns"], 4
            ),
            "strict_qa_turn3_delta": round(
                hi["strict_qa_pass_rate_turn3"] - lo["strict_qa_pass_rate_turn3"], 4
            ),
            "wall_s_delta": round(hi["avg_3turn_wall_seconds"] - lo["avg_3turn_wall_seconds"], 2),
        }

    causal_deltas = {
        "E_minus_B_spatial_inspector_value": delta("arm_e_py_inspector", "arm_b_py_trimesh"),
        "C_minus_E_engine_and_sdk_value": delta("arm_c_polyinvoker_sdk", "arm_e_py_inspector"),
        "C_minus_B_full_stack_value": delta("arm_c_polyinvoker_sdk", "arm_b_py_trimesh"),
    }

    summary = {
        "total_snapshots": len(per_snapshot),
        "pairwise_judgments": len(pair_out),
        "progression_judgments": len(prog_out),
        "position_swap_consistency_rate": round(consistent_swaps / max(total_swaps, 1), 4),
        "head_to_head": head_to_head,
        "elo_by_task": elo_by_task,
        "causal_deltas": causal_deltas,
        "arm_summaries": arm_summaries,
        "per_snapshot": per_snapshot,
    }
    (res_dir / "final_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "position_swap_consistency_rate": summary["position_swap_consistency_rate"],
                "head_to_head": head_to_head,
                "elo_by_task": elo_by_task,
                "causal_deltas": causal_deltas,
                "arm_summaries": arm_summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["standardize", "aggregate"])
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tasks-file", default=None)
    ns = ap.parse_args()
    rr = Path(ns.repo_root).resolve()
    tf = Path(ns.tasks_file).resolve() if ns.tasks_file else (rr / "benchmarks/pilot_ablation_v03/tasks_pilot.json")
    if ns.mode == "standardize":
        standardize_all(rr, Path(ns.run_dir).resolve(), tf)
    else:
        aggregate_results(Path(ns.run_dir).resolve())
