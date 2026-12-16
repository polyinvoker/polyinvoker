#!/usr/bin/env python3
"""Standardizes all (task, arm, turn) meshes into anonymized double-blind Clay PNGs,
computes deterministic VEI-2.0 scorecards (including P4 parameter sweeps), and
aggregates position-swapped pairwise + chronology-blinded progression judge results
into Bradley-Terry Elo ratings, bootstrap CIs, and Spearman correlation metrics.
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path


def find_turn_deliverable(sdir: Path, turn: int):
    for ext in ("glb", "obj", "toml", "json"):
        p = sdir / f"turn_{turn}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def generate_free_modeling_sweep_meshes(sdir: Path, turn: int, sweep_sets):
    """If Arm C created `build_turn_{turn}.py` or `model.py` supporting `--lift_height ...`, run sweeps."""
    script_candidates = [
        sdir / f"model_turn_{turn}.py",
        sdir / "model.py",
        sdir / "generate.py",
    ]
    script = next((p for p in script_candidates if p.exists()), None)
    if script is None:
        return []
    out_meshes = []
    for idx, sset in enumerate(sweep_sets):
        out_obj = sdir / f"_sweep_t{turn}_{idx}.obj"
        cli_args = [sys.executable, str(script), "--out", str(out_obj)]
        for kv in sset.split(","):
            k, v = kv.split("=")
            cli_args.extend([f"--{k.strip()}", v.strip()])
        p = subprocess.run(cli_args, cwd=str(sdir), capture_output=True, text=True, timeout=20)
        if p.returncode == 0 and out_obj.exists() and out_obj.stat().st_size > 0:
            out_meshes.append(out_obj)
    return out_meshes


def parse_sandbox_telemetry(sdir: Path):
    calls = 0
    errors = 0
    tool_ms = 0.0
    for fname in (".mcp_telemetry.jsonl", ".free_telemetry.jsonl"):
        fpath = sdir / fname
        if fpath.exists():
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                calls += 1
                if row.get("is_error"):
                    errors += 1
                tool_ms += float(row.get("ms", 0.0))
    return {"tool_calls": calls, "tool_errors": errors, "cumulative_tool_ms": round(tool_ms, 2)}


def standardize_all(repo_root: Path, run_dir: Path, seed: int = 20261216):
    tasks = json.loads((repo_root / "benchmarks/blind_arena/tasks.json").read_text(encoding="utf-8"))
    polyi_bin = str((repo_root / "target/release/polyi").resolve())
    blind_dir = run_dir / "blind_pool"
    blind_dir.mkdir(parents=True, exist_ok=True)

    arms = ["arm_a_mcp_skill", "arm_b_mcp_only", "arm_c_free_python"]
    secret_map = {}
    quant_records = []

    for task in tasks:
        tid = task["id"]
        arch = task["archetype"].replace("_", "-")
        for arm in arms:
            sdir = run_dir / "sandboxes" / tid / arm
            # Shut down persistent MCP daemon if active
            mcp_script = sdir / "mcp_call"
            if mcp_script.exists():
                subprocess.run([str(mcp_script), "--shutdown"], capture_output=True)

            telem = parse_sandbox_telemetry(sdir)
            for turn in (1, 2, 3):
                deliv = find_turn_deliverable(sdir, turn)
                raw_tag = f"{seed}:{tid}:{arm}:turn_{turn}"
                anon_id = "cand_" + hashlib.sha256(raw_tag.encode("utf-8")).hexdigest()[:10]
                orbit6_png = blind_dir / f"{anon_id}_orbit6.png"
                diag_png = blind_dir / f"{anon_id}_diag.png"

                rec = {
                    "task_id": tid,
                    "archetype": task["archetype"],
                    "arm": arm,
                    "turn": turn,
                    "anon_id": anon_id,
                    "deliverable": str(deliv) if deliv else None,
                    "orbit6_png": str(orbit6_png),
                    "diag_png": str(diag_png),
                    "telemetry": telem,
                }

                if deliv is None:
                    rec["valid"] = False
                    rec["vei_final"] = 0.0
                    rec["vei_core"] = 0.0
                    rec["poly_efficiency"] = 0.0
                    rec["archetype_fitness"] = 0.0
                    quant_records.append(rec)
                    secret_map[anon_id] = rec
                    continue

                cmd = [
                    polyi_bin,
                    "score",
                    str(deliv),
                    "--archetype",
                    arch,
                    "--render-orbit6",
                    str(orbit6_png),
                    "--render-diagnostic",
                    str(diag_png),
                    "--render-size",
                    "1200",
                    "--compact",
                ]
                if task.get("poly_budget"):
                    cmd.extend(["--poly-budget", str(task["poly_budget"])])
                if task.get("module_span"):
                    cmd.extend(["--module-span", str(task["module_span"])])
                if task.get("sweep_sets"):
                    # If a corresponding turn_{turn}.toml exists in arm_a/arm_b, run Graph IR parameter sweeps on it!
                    toml_path = sdir / f"turn_{turn}.toml"
                    if toml_path.exists():
                        cmd[2] = str(toml_path)
                        for sset in task["sweep_sets"]:
                            cmd.extend(["--sweep-set", sset])
                    elif arm == "arm_c_free_python":
                        smeshes = generate_free_modeling_sweep_meshes(sdir, turn, task["sweep_sets"])
                        for sm in smeshes:
                            cmd.extend(["--sweep-mesh", str(sm)])
                        if not smeshes:
                            # Script did not support CLI parametric sweeps -> create 1 empty marker so sweep ratio = 0
                            bad_obj = sdir / f"_missing_sweep_t{turn}.obj"
                            bad_obj.write_text("# no parametric CLI support\n", encoding="utf-8")
                            cmd.extend(["--sweep-mesh", str(bad_obj)])

                # For low-poly archetype, overlay crisp wireframe outlines on diagnostic sheet? Keep orbit6 100% identical across all arms!
                p = subprocess.run(cmd, capture_output=True, text=True)
                if p.returncode != 0:
                    rec["valid"] = False
                    rec["error"] = p.stderr.strip()
                    rec["vei_final"] = 0.0
                    rec["vei_core"] = 0.0
                    rec["poly_efficiency"] = 0.0
                    rec["archetype_fitness"] = 0.0
                else:
                    payload = json.loads(p.stdout)
                    exp = payload["expressiveness"]
                    rep = payload["report"]
                    rec["valid"] = True
                    rec["vei_final"] = exp["final_score"]
                    rec["vei_core"] = exp["vei_core"]
                    rec["poly_efficiency"] = exp["poly_efficiency"]
                    rec["archetype_fitness"] = exp["archetype_fitness"]
                    rec["health_multiplier"] = exp["health_multiplier"]
                    rec["dimensions"] = exp["dimensions"]
                    rec["diagnostics"] = exp["diagnostics"]
                    rec["topology_health"] = rep["topology_health"]
                    rec["craft_hints"] = [h["code"] for h in rep.get("craft_hints", [])]

                quant_records.append(rec)
                secret_map[anon_id] = rec

    # Build Blind Judge Matchup Manifests (strictly anonymized!)
    rng = random.Random(seed)
    by_key = {(r["task_id"], r["arm"], r["turn"]): r for r in quant_records}
    task_map = {t["id"]: t for t in tasks}

    pairwise_jobs = []
    arm_pairs = [
        ("arm_a_mcp_skill", "arm_b_mcp_only"),
        ("arm_a_mcp_skill", "arm_c_free_python"),
        ("arm_b_mcp_only", "arm_c_free_python"),
    ]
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
                    if task["archetype"] == "low_poly":
                        extra_meta = (
                            f"\nMeasured triangle counts (budget <= {task['poly_budget']} tris): "
                            f"Candidate_1 = {c1['diagnostics']['visual_triangles']} tris, "
                            f"Candidate_2 = {c2['diagnostics']['visual_triangles']} tris."
                        )
                    elif task["archetype"] == "modular":
                        extra_meta = (
                            f"\nMeasured X bounding spans (target = {task['module_span']:.3f}m): "
                            f"Candidate_1 span error = {c1['diagnostics']['modular_span_error_m']:.4f}m, "
                            f"Candidate_2 span error = {c2['diagnostics']['modular_span_error_m']:.4f}m."
                        )
                    pairwise_jobs.append({
                        "job_id": jid,
                        "task_id": tid,
                        "archetype": task["archetype"],
                        "turn": turn,
                        "task_prompt": task["turn1_prompt"] + (f"\n\nTurn 3 Revision Applied: {task['turn3_revision']}" if turn == 3 else ""),
                        "extra_factual_telemetry": extra_meta,
                        "cand_1_anon": c1["anon_id"],
                        "cand_1_orbit6": c1["orbit6_png"],
                        "cand_1_diag": c1["diag_png"],
                        "cand_2_anon": c2["anon_id"],
                        "cand_2_orbit6": c2["orbit6_png"],
                        "cand_2_diag": c2["diag_png"],
                        "_secret_arm_1": c1["arm"],
                        "_secret_arm_2": c2["arm"],
                    })

    progression_jobs = []
    for task in tasks:
        tid = task["id"]
        for arm in arms:
            for t_prev, t_next in [(1, 2), (2, 3)]:
                rp = by_key[(tid, arm, t_prev)]
                rn = by_key[(tid, arm, t_next)]
                if not (rp.get("valid") and rn.get("valid")):
                    continue
                swapped = rng.random() < 0.5
                c_alpha, c_beta = (rn, rp) if swapped else (rp, rn)
                progression_jobs.append({
                    "job_id": f"prog_{tid}_{arm[0:5]}_t{t_prev}v{t_next}",
                    "task_id": tid,
                    "archetype": task["archetype"],
                    "transition": f"T{t_prev}->T{t_next}",
                    "base_prompt": task["turn1_prompt"],
                    "revision_goal": (
                        "Self-critique visual refinement: improve silhouette hierarchy, edge chamfers/moldings, 360-degree completeness, and fix any floating/clipping flaws."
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
                })

    (run_dir / "results" / "secret_key.json").write_text(json.dumps(secret_map, indent=2), encoding="utf-8")
    (run_dir / "results" / "quantitative_vei.json").write_text(json.dumps(quant_records, indent=2), encoding="utf-8")
    (run_dir / "results" / "pairwise_jobs.json").write_text(json.dumps(pairwise_jobs, indent=2), encoding="utf-8")
    (run_dir / "results" / "progression_jobs.json").write_text(json.dumps(progression_jobs, indent=2), encoding="utf-8")
    print(f"Standardized {len(quant_records)} snapshots -> {len(pairwise_jobs)} blind pairwise jobs + {len(progression_jobs)} blind progression jobs.")


def fit_bradley_terry_elo(arms, matches, iters=200, base_elo=1000.0):
    """Maximum-likelihood MM algorithm for Bradley-Terry ratings converted to Elo scale."""
    strengths = {a: 1.0 for a in arms}
    # Add tiny Dirichlet prior (0.05 virtual tie between every pair) so unbeaten arms stay finite
    virtual = []
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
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
                    wins += (1.0 - score_a)
                    denom += 1.0 / (strengths[a] + strengths[i_arm])
            new_s[i_arm] = (wins / max(denom, 1e-12)) if denom > 0 else strengths[i_arm]
        geo_mean = math.exp(sum(math.log(max(v, 1e-12)) for v in new_s.values()) / len(arms))
        strengths = {k: v / geo_mean for k, v in new_s.items()}

    return {k: round(base_elo + 400.0 * math.log10(max(v, 1e-12)), 1) for k, v in strengths.items()}


def spearman_rho(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0

    def rankdata(arr):
        indexed = sorted(enumerate(arr), key=lambda t: t[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx = rankdata(xs)
    ry = rankdata(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(max(1e-12, sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)))
    return round(num / den, 4)


def weighted_rubric_score(rubric_dict):
    weights = {
        "spec_compliance": 0.20,
        "silhouette_hierarchy": 0.25,
        "surface_craft": 0.25,
        "structural_coherence": 0.15,
        "completeness_360": 0.15,
    }
    return sum(float(rubric_dict.get(k, 5.0)) * w for k, w in weights.items()) * 10.0


def aggregate_results(run_dir: Path):
    res_dir = run_dir / "results"
    quant = json.loads((res_dir / "quantitative_vei.json").read_text(encoding="utf-8"))
    pair_jobs = json.loads((res_dir / "pairwise_jobs.json").read_text(encoding="utf-8"))
    prog_jobs = json.loads((res_dir / "progression_jobs.json").read_text(encoding="utf-8"))
    pair_out = json.loads((res_dir / "pairwise_judgments.json").read_text(encoding="utf-8"))
    prog_out = json.loads((res_dir / "progression_judgments.json").read_text(encoding="utf-8"))
    traj_meta = json.loads((res_dir / "trajectory_timings.json").read_text(encoding="utf-8"))

    arms = ["arm_a_mcp_skill", "arm_b_mcp_only", "arm_c_free_python"]
    pair_by_id = {r["job_id"]: r for r in pair_out}

    # Group swapped pairs: (task_id, turn, arm_x, arm_y)
    grouped_pairs = {}
    rubric_accum = {}  # (task_id, arm, turn) -> list of [0..100] scores

    for job in pair_jobs:
        jid = job["job_id"]
        if jid not in pair_by_id:
            continue
        jres = pair_by_id[jid]
        a1 = job["_secret_arm_1"]
        a2 = job["_secret_arm_2"]
        tid = job["task_id"]
        turn = job["turn"]

        s1 = weighted_rubric_score(jres["candidate_1_scores"])
        s2 = weighted_rubric_score(jres["candidate_2_scores"])
        rubric_accum.setdefault((tid, a1, turn), []).append(s1)
        rubric_accum.setdefault((tid, a2, turn), []).append(s2)

        w = jres["winner"]
        if w == "candidate_1":
            score_1 = 1.0
        elif w == "candidate_2":
            score_1 = 0.0
        else:
            score_1 = 0.5

        canon_key = (tid, turn, min(a1, a2), max(a1, a2))
        score_min = score_1 if a1 == canon_key[2] else (1.0 - score_1)
        grouped_pairs.setdefault(canon_key, []).append(score_min)

    consistent_swaps = 0
    total_swaps = 0
    bt_matches_all = []
    bt_matches_by_turn = {1: [], 2: [], 3: []}
    head_to_head = {}

    for (tid, turn, ax, ay), scores in grouped_pairs.items():
        if len(scores) == 2:
            total_swaps += 1
            # Consistent if both agree on winner or at least don't contradict (1.0 vs 0.0)
            if not ((scores[0] == 1.0 and scores[1] == 0.0) or (scores[0] == 0.0 and scores[1] == 1.0)):
                consistent_swaps += 1
        avg_s = sum(scores) / len(scores)
        bt_matches_all.append((ax, ay, avg_s))
        bt_matches_by_turn[turn].append((ax, ay, avg_s))
        hkey = f"{ax}_vs_{ay}"
        rec = head_to_head.setdefault(hkey, {"wins_x": 0.0, "wins_y": 0.0, "ties": 0, "matches": 0})
        rec["matches"] += 1
        if avg_s > 0.55:
            rec["wins_x"] += 1
        elif avg_s < 0.45:
            rec["wins_y"] += 1
        else:
            rec["ties"] += 1

    elo_overall = fit_bradley_terry_elo(arms, bt_matches_all)
    elo_by_turn = {t: fit_bradley_terry_elo(arms, bt_matches_by_turn[t]) for t in (1, 2, 3)}

    # Bootstrap 95% CI on overall Elo
    rng = random.Random(42)
    boot_elos = {a: [] for a in arms}
    if bt_matches_all:
        for _ in range(300):
            sample = [rng.choice(bt_matches_all) for _ in range(len(bt_matches_all))]
            be = fit_bradley_terry_elo(arms, sample)
            for a in arms:
                boot_elos[a].append(be[a])
    elo_ci95 = {}
    for a in arms:
        arr = sorted(boot_elos[a]) if boot_elos[a] else [1000.0]
        elo_ci95[a] = [arr[int(0.025 * len(arr))], arr[int(0.975 * len(arr))]]

    # Progression blind audit
    prog_by_id = {r["job_id"]: r for r in prog_out}
    prog_stats = {a: {"T1->T2": {"improved": 0, "tie": 0, "regressed": 0}, "T2->T3": {"improved": 0, "tie": 0, "regressed": 0}} for a in arms}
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

    # Spearman rank correlation between objective VEI-2.0 (`vei_final`) and blind judge rubric (`S_judge`)
    paired_vei = []
    paired_judge = []
    per_snapshot = []
    for r in quant:
        key = (r["task_id"], r["arm"], r["turn"])
        j_list = rubric_accum.get(key, [])
        j_mean = round(sum(j_list) / len(j_list), 2) if j_list else None
        if r.get("valid") and j_mean is not None:
            paired_vei.append(r["vei_final"])
            paired_judge.append(j_mean)
        per_snapshot.append({
            "task_id": r["task_id"],
            "archetype": r["archetype"],
            "arm": r["arm"],
            "turn": r["turn"],
            "anon_id": r["anon_id"],
            "vei_final": r.get("vei_final", 0.0),
            "vei_core": r.get("vei_core", 0.0),
            "poly_efficiency": r.get("poly_efficiency", 0.0),
            "archetype_fitness": r.get("archetype_fitness", 0.0),
            "blind_judge_score": j_mean,
            "visual_triangles": r.get("diagnostics", {}).get("visual_triangles", 0),
            "orbit6_png": r["orbit6_png"],
            "diag_png": r["diag_png"],
        })

    rho = spearman_rho(paired_vei, paired_judge)

    # Per-arm summary by turn and archetype
    arm_summaries = {}
    for a in arms:
        a_snaps = [s for s in per_snapshot if s["arm"] == a]
        t_scores = {}
        for t in (1, 2, 3):
            ts = [s for s in a_snaps if s["turn"] == t]
            t_scores[f"turn_{t}"] = {
                "mean_vei_final": round(sum(s["vei_final"] for s in ts) / max(len(ts), 1), 2),
                "mean_blind_judge": round(sum(s["blind_judge_score"] or 0.0 for s in ts) / max(len(ts), 1), 2),
                "elo": elo_by_turn[t][a],
            }
        a_trajs = [tm for tm in traj_meta if tm["arm"] == a]
        avg_wall_s = round(sum(tm["total_wall_s"] for tm in a_trajs) / max(len(a_trajs), 1), 2)
        arm_summaries[a] = {
            "overall_elo": elo_overall[a],
            "elo_95ci": elo_ci95[a],
            "by_turn": t_scores,
            "progression_blind_audit": prog_stats[a],
            "avg_3turn_wall_seconds": avg_wall_s,
            "quality_per_minute_turn3": round(
                t_scores["turn_3"]["mean_blind_judge"] / max(avg_wall_s / 60.0, 0.05), 2
            ),
        }

    summary = {
        "total_snapshots": len(per_snapshot),
        "pairwise_judgments": len(pair_out),
        "progression_judgments": len(prog_out),
        "position_swap_consistency_rate": round(consistent_swaps / max(total_swaps, 1), 4),
        "vei_vs_blind_judge_spearman_rho": rho,
        "head_to_head": head_to_head,
        "arm_summaries": arm_summaries,
        "per_snapshot": per_snapshot,
    }
    (res_dir / "final_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "position_swap_consistency_rate": summary["position_swap_consistency_rate"],
        "vei_vs_blind_judge_spearman_rho": summary["vei_vs_blind_judge_spearman_rho"],
        "head_to_head": summary["head_to_head"],
        "arm_summaries": summary["arm_summaries"],
    }, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["standardize", "aggregate"])
    ap.add_argument("--repo-root", default="/workspace/cantrip/polyinvoker")
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    if args.mode == "standardize":
        standardize_all(Path(args.repo_root).resolve(), Path(args.run_dir).resolve())
    else:
        aggregate_results(Path(args.run_dir).resolve())
