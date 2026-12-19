import json
from pathlib import Path

RUN_DIR = Path(args["run_dir"]).resolve()
BLIND_DIR = RUN_DIR / "blind_pool"
MODEL_TIER = args.get("model", "flash")

# Read strictly public, fully anonymized manifests from `blind_pool/` (secret arm/turn mappings
# live separately under `results/secret_matchup_keys.json` and are never exposed to judges).
PAIR_JOBS = json.loads((BLIND_DIR / "judge_pairwise_public.json").read_text(encoding="utf-8"))
PROG_JOBS = json.loads((BLIND_DIR / "judge_progression_public.json").read_text(encoding="utf-8"))

SCORE_OBJ_SCHEMA = {
    "type": "object",
    "properties": {
        "spec_compliance": {"type": "number"},
        "silhouette_hierarchy": {"type": "number"},
        "surface_craft": {"type": "number"},
        "structural_coherence": {"type": "number"},
        "completeness_360": {"type": "number"},
    },
    "required": [
        "spec_compliance",
        "silhouette_hierarchy",
        "surface_craft",
        "structural_coherence",
        "completeness_360",
    ],
}

PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {
        "candidate_1_scores": SCORE_OBJ_SCHEMA,
        "candidate_2_scores": SCORE_OBJ_SCHEMA,
        "winner": {"type": "string", "enum": ["candidate_1", "candidate_2", "tie"]},
        "margin": {"type": "string", "enum": ["slight", "clear", "decisive"]},
        "visual_evidence": {"type": "string"},
    },
    "required": ["candidate_1_scores", "candidate_2_scores", "winner", "margin", "visual_evidence"],
}

PROGRESSION_SCHEMA = {
    "type": "object",
    "properties": {
        "alpha_score_100": {"type": "number"},
        "beta_score_100": {"type": "number"},
        "better_version": {"type": "string", "enum": ["alpha", "beta", "tie"]},
        "visual_evidence": {"type": "string"},
    },
    "required": ["alpha_score_100", "beta_score_100", "better_version", "visual_evidence"],
}


def make_pairwise_agent(idx: int, job: dict):
    prompt = (
        f"You are an impartial Double-Blind 3D Engineering & Spatial Asset Judge.\n"
        f"Both candidates were rendered through the EXACT SAME neutral headless warm-plaster Clay renderer.\n"
        f"STRICT ISOLATION: Read ONLY the 4 anonymized PNG paths listed below using `read_file`. "
        f"Do NOT list directories, search files, or inspect any other path.\n\n"
        f"### Target Specification (`{job['archetype']}` archetype)\n"
        f"{job['task_prompt']}\n"
        f"{job['extra_factual_telemetry']}\n\n"
        f"### Anonymized Visual Evidence (Read ALL FOUR images with `read_file` before scoring!)\n"
        f"- **Candidate 1** (`{job['cand_1_anon']}`):\n"
        f"  1. 6-View All-Around Clay (`F, B, T, L, R, ISO`): `{job['cand_1_orbit6']}`\n"
        f"  2. Diagnostic Clay + Rear + World Normals: `{job['cand_1_diag']}`\n"
        f"- **Candidate 2** (`{job['cand_2_anon']}`):\n"
        f"  3. 6-View All-Around Clay (`F, B, T, L, R, ISO`): `{job['cand_2_orbit6']}`\n"
        f"  4. Diagnostic Clay + Rear + World Normals: `{job['cand_2_diag']}`\n\n"
        f"### Anchored 1-10 Scoring Criteria (decimals allowed, e.g. 7.5)\n"
        f"1. `spec_compliance` (25%): Fulfillment of every required mechanical/parametric/repair feature and hard constraints.\n"
        f"2. `silhouette_hierarchy` (20%): Primary -> Secondary -> Tertiary form readability and clean mechanical proportions.\n"
        f"3. `surface_craft` (20%): Crisp chamfers, bevels, bores, smooth-to-sharp normal separation (`ISO NORM`), zero inverted shading.\n"
        f"4. `structural_coherence` (20%): Physical connectivity, ground seating, and absence of floating gaps, bad interpenetrations, or Z-fighting.\n"
        f"5. `completeness_360` (15%): Full 360-degree engineering completeness across Front, Back (`B CLAY`), Left, Right, and Top (`T CLAY`).\n\n"
        f"Inspect all 4 PNGs via `read_file`, cite concrete visual observations from specific viewport tiles (`F`, `B`, `T`, `ISO NORM`), and return your verdict via `finish`."
    )
    return agent(
        prompt,
        schema=PAIRWISE_SCHEMA,
        role=f"BlindPair #{idx + 1}",
        type_name="research",
        workspace="inherit",
        model=MODEL_TIER,
    )


def make_progression_agent(idx: int, job: dict):
    prompt = (
        f"You are an impartial Chronology-Blinded 3D Revision Auditor.\n"
        f"You are given two anonymized snapshots (`Version Alpha` and `Version Beta`) from the SAME modeling trajectory in RANDOMIZED order (you are NOT told which came later).\n"
        f"STRICT ISOLATION: Read ONLY the 2 anonymized PNG paths listed below using `read_file`. "
        f"Do NOT list directories, search files, or inspect any other path.\n\n"
        f"### Base Asset Brief\n{job['base_prompt']}\n\n"
        f"### Target Refinement / Change Requirement Being Audited\n{job['revision_goal']}\n\n"
        f"### Anonymized 6-View Clay Renders (Read BOTH with `read_file`!)\n"
        f"- **Version Alpha** (`{job['alpha_anon']}`): `{job['alpha_orbit6']}`\n"
        f"- **Version Beta** (`{job['beta_anon']}`): `{job['beta_orbit6']}`\n\n"
        f"Compare Alpha and Beta carefully across all 6 views (`F, B, T, L, R, ISO`). Determine which version better satisfies BOTH the Base Asset Brief and the Target Refinement/Change Requirement without structural regression, score each on `[0, 100]`, and call `finish`."
    )
    return agent(
        prompt,
        schema=PROGRESSION_SCHEMA,
        role=f"BlindProg #{idx + 1}",
        type_name="research",
        workspace="inherit",
        model=MODEL_TIER,
    )


async def run_pairwise_item(item: tuple[int, dict]):
    idx, job = item
    last_err = None
    for _ in range(2):
        try:
            res = await make_pairwise_agent(idx, job)
            return {**res, "job_id": job["job_id"]}
        except Exception as e:
            last_err = e
    log(f"WARN pairwise job {job['job_id']} failed after retries: {last_err}")
    return {"job_id": job["job_id"], "error": str(last_err)}


async def run_progression_item(item: tuple[int, dict]):
    idx, job = item
    last_err = None
    for _ in range(2):
        try:
            res = await make_progression_agent(idx, job)
            return {**res, "job_id": job["job_id"]}
        except Exception as e:
            last_err = e
    log(f"WARN progression job {job['job_id']} failed after retries: {last_err}")
    return {"job_id": job["job_id"], "error": str(last_err)}


BATCH_SIZE = 24
pair_results = []
indexed_pairs = list(enumerate(PAIR_JOBS))
for start in range(0, len(indexed_pairs), BATCH_SIZE):
    batch = indexed_pairs[start : start + BATCH_SIZE]
    phase(f"Blind Pairwise Arena ({start + 1}..{start + len(batch)} of {len(PAIR_JOBS)})")
    bres = await parallel(batch, run_pairwise_item)
    pair_results.extend([r for r in bres if "winner" in r])

(RUN_DIR / "results/pairwise_judgments.json").write_text(
    json.dumps(pair_results, indent=2), encoding="utf-8"
)

prog_results = []
indexed_progs = list(enumerate(PROG_JOBS))
for start in range(0, len(indexed_progs), BATCH_SIZE):
    batch = indexed_progs[start : start + BATCH_SIZE]
    phase(f"Chronology-Blinded Progression Audit ({start + 1}..{start + len(batch)} of {len(PROG_JOBS)})")
    pres = await parallel(batch, run_progression_item)
    prog_results.extend([r for r in pres if "better_version" in r])

(RUN_DIR / "results/progression_judgments.json").write_text(
    json.dumps(prog_results, indent=2), encoding="utf-8"
)

print(
    f"Completed {len(pair_results)}/{len(PAIR_JOBS)} blind pairwise judgments and "
    f"{len(prog_results)}/{len(PROG_JOBS)} blind progression audits."
)
