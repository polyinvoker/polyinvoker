#!/usr/bin/env python3
"""Standardizes all Phase 3 Pilot Ablation snapshots into anonymized double-blind Clay PNGs,
runs independent scale-aware strict QA validation (`polyi validate --strict`), executes automated
3-layer parametric sweep verification (distinct output + reach/lift kinematics + distal VESA tilt),
builds strictly isolated public vs. secret double-blind judge manifests with opaque random IDs,
and aggregates Bradley-Terry Elo + bootstrap CIs + workflow/ablation deltas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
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


# ---------------------------------------------------------------------------
# Pure-stdlib GLB world-space triangle & distal VESA attitude measurement
# ---------------------------------------------------------------------------


def _mat4_mul(a: list[float], b: list[float]) -> list[float]:
    # Column-major 4x4 matrices (glTF convention)
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
    return out


def _mat4_from_trs(
    t: list[float] | None,
    q: list[float] | None,
    s: list[float] | None,
) -> list[float]:
    tx, ty, tz = t if t else (0.0, 0.0, 0.0)
    qx, qy, qz, qw = q if q else (0.0, 0.0, 0.0, 1.0)
    sx, sy, sz = s if s else (1.0, 1.0, 1.0)
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        (1.0 - 2.0 * (yy + zz)) * sx,
        (2.0 * (xy + wz)) * sx,
        (2.0 * (xz - wy)) * sx,
        0.0,
        (2.0 * (xy - wz)) * sy,
        (1.0 - 2.0 * (xx + zz)) * sy,
        (2.0 * (yz + wx)) * sy,
        0.0,
        (2.0 * (xz + wy)) * sz,
        (2.0 * (yz - wx)) * sz,
        (1.0 - 2.0 * (xx + yy)) * sz,
        0.0,
        tx,
        ty,
        tz,
        1.0,
    ]


def _transform_pt(m: list[float], p: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def extract_glb_world_triangles(glb_path: Path) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    """Extracts world-space triangles from a binary `.glb` using pure Python stdlib."""
    data = glb_path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        return []
    pos = 12
    gltf_json = None
    bin_chunk = b""
    while pos + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, pos)
        pos += 8
        chunk = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(chunk.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_chunk = chunk
    if not gltf_json or not bin_chunk:
        return []

    accessors = gltf_json.get("accessors", [])
    bvs = gltf_json.get("bufferViews", [])
    meshes = gltf_json.get("meshes", [])
    nodes = gltf_json.get("nodes", [])

    def read_positions(acc_idx: int) -> list[tuple[float, float, float]]:
        acc = accessors[acc_idx]
        bv = bvs[acc["bufferView"]]
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        norm = bool(acc.get("normalized", False))
        fmt_map = {5126: ("<3f", 12, 1.0), 5122: ("<3h", 6, 32767.0), 5123: ("<3H", 6, 65535.0)}
        if ctype not in fmt_map:
            return []
        fmt, default_stride, scale_div = fmt_map[ctype]
        stride = bv.get("byteStride") or default_stride
        pts: list[tuple[float, float, float]] = []
        for i in range(count):
            x, y, z = struct.unpack_from(fmt, bin_chunk, base + i * stride)
            if norm and ctype != 5126:
                pts.append((max(-1.0, x / scale_div), max(-1.0, y / scale_div), max(-1.0, z / scale_div)))
            else:
                pts.append((float(x), float(y), float(z)))
        return pts

    def read_indices(acc_idx: int) -> list[int]:
        acc = accessors[acc_idx]
        bv = bvs[acc["bufferView"]]
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        fmt_map = {5121: ("<B", 1), 5123: ("<H", 2), 5125: ("<I", 4)}
        if ctype not in fmt_map:
            return []
        fmt, default_stride = fmt_map[ctype]
        stride = bv.get("byteStride") or default_stride
        return [struct.unpack_from(fmt, bin_chunk, base + i * stride)[0] for i in range(count)]

    ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []

    def visit(node_idx: int, parent_m: list[float]) -> None:
        node = nodes[node_idx]
        local_m = node.get("matrix") or _mat4_from_trs(node.get("translation"), node.get("rotation"), node.get("scale"))
        world_m = _mat4_mul(parent_m, local_m)
        if "mesh" in node and node["mesh"] is not None:
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                if prim.get("mode", 4) != 4:
                    continue
                pos_acc = prim.get("attributes", {}).get("POSITION")
                if pos_acc is None:
                    continue
                raw_pts = read_positions(pos_acc)
                if not raw_pts:
                    continue
                wpts = [_transform_pt(world_m, p) for p in raw_pts]
                idxs = read_indices(prim["indices"]) if "indices" in prim else list(range(len(wpts)))
                for k in range(0, len(idxs) - 2, 3):
                    i0, i1, i2 = idxs[k], idxs[k + 1], idxs[k + 2]
                    if i0 < len(wpts) and i1 < len(wpts) and i2 < len(wpts):
                        tris.append((wpts[i0], wpts[i1], wpts[i2]))
        for child in node.get("children", []):
            visit(child, world_m)

    scenes = gltf_json.get("scenes") or []
    scene_idx = gltf_json.get("scene", 0)
    roots = scenes[scene_idx].get("nodes", []) if scene_idx < len(scenes) else list(range(len(nodes)))
    for r in roots:
        visit(r, ident)
    return tris


def measure_distal_vesa_pose(
    glb_path: Path, bounds: dict[str, Any] | None
) -> tuple[float | None, float | None, float | None]:
    """Measures the dominant area-weighted `(pitch_deg, center_y, center_z)` of the distal `+Z` VESA plate.

    Measuring distal plate `(center_y, center_z)` rather than whole-mesh `bounds.max` accurately tracks
    `lift_y` and `arm_reach` even on real 2-link articulated arms whose folded elbow arches above the
    lowered plate or whose VESA plate tilts forward/backward.
    """
    if not bounds or not bounds.get("max"):
        return None, None, None
    tris = extract_glb_world_triangles(glb_path)
    if not tris:
        return None, None, None
    max_z = float(bounds["max"][2])
    z_cut = max_z - 0.11

    samples: list[tuple[float, float, float, float]] = []  # (pitch_deg, area, cy, cz)
    hist: dict[int, float] = {}
    for p0, p1, p2 in tris:
        cz = (p0[2] + p1[2] + p2[2]) / 3.0
        if cz < z_cut:
            continue
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        mag = math.sqrt(nx * nx + ny * ny + nz * nz)
        if mag < 1e-10:
            continue
        area = 0.5 * mag
        nx, ny, nz = nx / mag, ny / mag, nz / mag
        if abs(nx) > 0.30 or abs(nz) < 0.70:
            continue
        if nz < 0.0:
            ny, nz = -ny, -nz
        pitch = math.degrees(math.atan2(ny, nz))
        cy = (p0[1] + p1[1] + p2[1]) / 3.0
        samples.append((pitch, area, cy, cz))
        bucket = int(round(pitch))
        hist[bucket] = hist.get(bucket, 0.0) + area

    if not hist:
        return None, None, None
    peak_bucket = max(hist.items(), key=lambda kv: kv[1])[0]
    w_sum = 0.0
    p_sum = 0.0
    y_sum = 0.0
    z_sum = 0.0
    for pitch, area, cy, cz in samples:
        if abs(pitch - peak_bucket) <= 3.0:
            w_sum += area
            p_sum += pitch * area
            y_sum += cy * area
            z_sum += cz * area
    if w_sum <= 0.0:
        return None, None, None
    return round(p_sum / w_sum, 2), round(y_sum / w_sum, 4), round(z_sum / w_sum, 4)


def measure_distal_vesa_kinematics(glb_path: Path, bounds: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Backward-compatible wrapper returning `(pitch_deg, center_y)` of the distal `+Z` VESA plate."""
    pitch, cy, _ = measure_distal_vesa_pose(glb_path, bounds)
    return pitch, cy


def measure_distal_vesa_pitch_deg(glb_path: Path, bounds: dict[str, Any] | None) -> float | None:
    """Backward-compatible wrapper returning only the distal VESA plate pitch angle."""
    pitch, _, _ = measure_distal_vesa_pose(glb_path, bounds)
    return pitch


def _find_single_var_pairs(items: list[dict[str, Any]], key: str, min_delta: float) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Returns ordered pairs `(a, b)` where `key` increases by > `min_delta` while all other
    shared numeric parameters remain constant (`<= 1e-6`)."""
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i in range(len(items)):
        pi = items[i].get("params") or {}
        if key not in pi:
            continue
        for j in range(i + 1, len(items)):
            pj = items[j].get("params") or {}
            if key not in pj:
                continue
            shared_keys = set(pi.keys()) & set(pj.keys())
            others_equal = all(
                abs(float(pi[k]) - float(pj[k])) <= 1e-6
                for k in shared_keys
                if k != key
            )
            if not others_equal:
                continue
            vi, vj = float(pi[key]), float(pj[key])
            if vj - vi > min_delta:
                pairs.append((items[i], items[j]))
            elif vi - vj > min_delta:
                pairs.append((items[j], items[i]))
    return pairs


def _build_missing_isolation_probes(sweep_sets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesizes minimal single-variable perturbation presets when a multi-parameter sweep
    varies multiple kinematics parameters collinearly without isolated single-axis pairs."""
    kin_specs = (("arm_reach", 1e-4), ("lift_y", 1e-4), ("tilt_deg", 1.0))
    present_varying = []
    for key, min_d in kin_specs:
        if len(sweep_sets) >= 2 and all(key in p for p in sweep_sets):
            vals = sorted({float(p[key]) for p in sweep_sets})
            if len(vals) >= 2 and (vals[-1] - vals[0]) > min_d:
                present_varying.append((key, min_d, vals))
    if len(present_varying) < 2:
        return []

    # Choose the median-ranked preset as the anchor (e.g., default `(0.42, 0.36, 0.0)`).
    anchor = sorted(
        sweep_sets,
        key=lambda p: tuple(float(p[k]) for k, _, _ in present_varying),
    )[len(sweep_sets) // 2]

    existing_items = [{"params": p} for p in sweep_sets]
    probes: list[dict[str, Any]] = []
    for key, min_d, vals in present_varying:
        if _find_single_var_pairs(existing_items + [{"params": p} for p in probes], key, min_d):
            continue
        anchor_v = float(anchor[key])
        # Pick the value in `vals` farthest from `anchor_v` so perturbation amplitude is maximal.
        target_v = max(vals, key=lambda v: abs(v - anchor_v))
        if abs(target_v - anchor_v) > min_d:
            probe = dict(anchor)
            probe[key] = target_v
            probes.append(probe)
    return probes


def verify_sweep_parameter_effects(
    details: list[dict[str, Any]],
    *,
    isolation_details: list[dict[str, Any]] | None = None,
    abs_pos_tol: float = 0.035,
    abs_tilt_tol_deg: float = 3.0,
    decouple_pos_tol: float = 0.025,
    decouple_tilt_tol_deg: float = 3.0,
) -> dict[str, Any]:
    """Multi-layer verification proving parametric sweeps genuinely drive distal geometry & kinematics:
    Layer 1: Distinct output geometry across distinct parameter presets (blocks static/hardcoded models).
    Layer 2: Distal reach (`distal_vesa_z` / `bounds.max.z`) & height (`distal_vesa_y`) satisfy both
             monotonic scaling AND absolute end-effector position accuracy (`<= abs_pos_tol`).
    Layer 3: Distal VESA plate pitch attitude satisfies both swing proportionality AND consistent-sign
             absolute tilt accuracy (`<= abs_tilt_tol_deg`).
    Layer 4: Single-variable isolated response & cross-axis decoupling (blocks models that ignore
             `lift_y` / `tilt_deg` or secretly couple them to `arm_reach`).
    """
    valid_items = [d for d in details if d.get("generated") and d.get("bounds")]
    all_raw = list(details) + list(isolation_details or [])
    all_valid = [d for d in all_raw if d.get("generated") and d.get("bounds")]

    # Map distinct parameter tuples -> distinct geometry fingerprints (Layer 1).
    param_keys_main = {
        json.dumps(d.get("params", {}), sort_keys=True) for d in details
    }
    fingerprints = {d.get("geometry_fingerprint") for d in valid_items if d.get("geometry_fingerprint")}
    distinct_outputs_ok = len(valid_items) == len(details) and len(fingerprints) == len(param_keys_main)

    reach_ok = True
    lift_ok = True
    tilt_ok = True
    abs_pos_ok = True
    abs_tilt_ok = True
    isolated_ok = True
    diagnostics: list[str] = []

    if not distinct_outputs_ok:
        diagnostics.append(
            f"layer1_distinct_outputs_failed ({len(fingerprints)} distinct outputs across {len(param_keys_main)} presets)"
        )

    # Also verify every synthesized isolation probe passed strict QA and produced a distinct mesh.
    if isolation_details:
        all_param_keys = {json.dumps(d.get("params", {}), sort_keys=True) for d in all_raw}
        all_fps = {d.get("geometry_fingerprint") for d in all_valid if d.get("geometry_fingerprint")}
        if len(all_valid) != len(all_raw) or len(all_fps) < len(all_param_keys):
            isolated_ok = False
            diagnostics.append(
                f"layer4_isolation_probe_static_or_failed ({len(all_fps)} distinct outputs across {len(all_param_keys)} total presets)"
            )
        if not all(d.get("strict_passed") for d in isolation_details):
            isolated_ok = False
            diagnostics.append("layer4_isolation_probe_strict_qa_failed")

    def _meas_z(d: dict[str, Any]) -> float:
        return float(d["distal_vesa_z"]) if d.get("distal_vesa_z") is not None else float(d["bounds"]["max"][2])

    def _meas_y(d: dict[str, Any]) -> float:
        return float(d["distal_vesa_y"]) if d.get("distal_vesa_y") is not None else float(d["bounds"]["max"][1])

    # Layer 2a: arm_reach -> monotonic scaling + absolute distal Z accuracy
    if len(all_valid) >= 2 and all("arm_reach" in d["params"] for d in all_valid):
        # Group by distinct arm_reach values to remain order-invariant when other params vary.
        reach_groups: dict[float, list[float]] = {}
        for d in all_valid:
            rv = round(float(d["params"]["arm_reach"]), 6)
            mz = _meas_z(d)
            reach_groups.setdefault(rv, []).append(mz)
            if abs(mz - rv) > abs_pos_tol:
                abs_pos_ok = False
                reach_ok = False
                diagnostics.append(
                    f"layer2_arm_reach_abs_error (arm_reach={rv:.4f}m, measured_z={mz:.4f}m, err={mz - rv:+.4f}m > {abs_pos_tol:.3f}m)"
                )
        pvals = sorted(reach_groups.keys())
        req_span = pvals[-1] - pvals[0]
        zs = [sum(reach_groups[k]) / len(reach_groups[k]) for k in pvals]
        measured_span = zs[-1] - zs[0]
        mono = all(
            (zs[i + 1] > zs[i] + 0.005)
            for i in range(len(zs) - 1)
            if pvals[i + 1] > pvals[i] + 1e-4
        )
        if req_span > 1e-4 and (not mono or measured_span < 0.60 * req_span):
            reach_ok = False
            diagnostics.append(
                f"layer2_arm_reach_failed (distal_z={[round(z, 4) for z in zs]}, delta={measured_span:.4f}m vs req {req_span:.4f}m)"
            )

    # Layer 2b: lift_y -> monotonic scaling + absolute distal VESA center Y accuracy
    if len(all_valid) >= 2 and all("lift_y" in d["params"] for d in all_valid):
        lift_groups: dict[float, list[float]] = {}
        for d in all_valid:
            lv = round(float(d["params"]["lift_y"]), 6)
            my = _meas_y(d)
            lift_groups.setdefault(lv, []).append(my)
            if abs(my - lv) > abs_pos_tol:
                abs_pos_ok = False
                lift_ok = False
                diagnostics.append(
                    f"layer2_lift_y_abs_error (lift_y={lv:.4f}m, measured_y={my:.4f}m, err={my - lv:+.4f}m > {abs_pos_tol:.3f}m)"
                )
        pvals = sorted(lift_groups.keys())
        req_span = pvals[-1] - pvals[0]
        ys = [sum(lift_groups[k]) / len(lift_groups[k]) for k in pvals]
        measured_span = ys[-1] - ys[0]
        mono = all(
            (ys[i + 1] > ys[i] + 0.005)
            for i in range(len(ys) - 1)
            if pvals[i + 1] > pvals[i] + 1e-4
        )
        if req_span > 1e-4 and (not mono or measured_span < 0.60 * req_span):
            lift_ok = False
            diagnostics.append(
                f"layer2_lift_y_failed (distal_y={[round(y, 4) for y in ys]}, delta={measured_span:.4f}m vs req {req_span:.4f}m)"
            )

    # Layer 3: tilt_deg -> proportional swing + consistent-sign absolute tilt accuracy
    if len(all_valid) >= 2 and all("tilt_deg" in d["params"] for d in all_valid):
        pitches_raw = [d.get("distal_pitch_deg") for d in all_valid]
        tvals_all = [float(d["params"]["tilt_deg"]) for d in all_valid]
        req_swing = max(tvals_all) - min(tvals_all)
        if req_swing > 1.0:
            if any(p is None for p in pitches_raw):
                tilt_ok = False
                abs_tilt_ok = False
                diagnostics.append(f"layer3_tilt_unmeasurable (pitches={pitches_raw})")
            else:
                pf_all = [float(p) for p in pitches_raw]  # type: ignore[arg-type]
                # Allow either +tilt or -tilt right-handed pitch sign convention consistently across all presets.
                err_pos = max(abs(p - t) for p, t in zip(pf_all, tvals_all))
                err_neg = max(abs(p + t) for p, t in zip(pf_all, tvals_all))
                best_err = min(err_pos, err_neg)
                if best_err > abs_tilt_tol_deg:
                    abs_tilt_ok = False
                    tilt_ok = False
                    diagnostics.append(
                        f"layer3_tilt_abs_error (max_err={best_err:.2f}deg > {abs_tilt_tol_deg:.1f}deg, pitches={pf_all}, targets={tvals_all})"
                    )

                tilt_groups: dict[float, list[float]] = {}
                for t, p in zip(tvals_all, pf_all):
                    tilt_groups.setdefault(round(t, 4), []).append(p)
                pvals = sorted(tilt_groups.keys())
                pf = [sum(tilt_groups[k]) / len(tilt_groups[k]) for k in pvals]
                swing = pf[-1] - pf[0]
                sign = 1.0 if swing >= 0.0 else -1.0
                mono = all(
                    ((pf[i + 1] - pf[i]) * sign > 1.0)
                    for i in range(len(pf) - 1)
                    if pvals[i + 1] > pvals[i] + 0.5
                )
                if not mono or abs(swing) < 0.60 * req_swing:
                    tilt_ok = False
                    diagnostics.append(
                        f"layer3_tilt_deg_failed (measured_pitches={[round(x, 2) for x in pf]}, swing={swing:.2f}deg vs req {req_swing:.2f}deg)"
                    )

    # Layer 4: Single-variable isolated response & cross-axis decoupling
    for a, b in _find_single_var_pairs(all_valid, "arm_reach", 1e-4):
        dr = float(b["params"]["arm_reach"]) - float(a["params"]["arm_reach"])
        dz = _meas_z(b) - _meas_z(a)
        dy = abs(_meas_y(b) - _meas_y(a))
        dp = (
            abs(float(b["distal_pitch_deg"]) - float(a["distal_pitch_deg"]))
            if a.get("distal_pitch_deg") is not None and b.get("distal_pitch_deg") is not None
            else 0.0
        )
        if dz < 0.70 * dr or dz > 1.35 * dr or dy > decouple_pos_tol or dp > decouple_tilt_tol_deg:
            isolated_ok = False
            reach_ok = False
            diagnostics.append(
                f"layer4_isolated_arm_reach_failed (req_dr={dr:.4f}m, dz={dz:.4f}m, cross_dy={dy:.4f}m, cross_dp={dp:.2f}deg)"
            )

    for a, b in _find_single_var_pairs(all_valid, "lift_y", 1e-4):
        dl = float(b["params"]["lift_y"]) - float(a["params"]["lift_y"])
        dy = _meas_y(b) - _meas_y(a)
        dz = abs(_meas_z(b) - _meas_z(a))
        dp = (
            abs(float(b["distal_pitch_deg"]) - float(a["distal_pitch_deg"]))
            if a.get("distal_pitch_deg") is not None and b.get("distal_pitch_deg") is not None
            else 0.0
        )
        if dy < 0.70 * dl or dy > 1.35 * dl or dz > decouple_pos_tol or dp > decouple_tilt_tol_deg:
            isolated_ok = False
            lift_ok = False
            diagnostics.append(
                f"layer4_isolated_lift_y_failed (req_dl={dl:.4f}m, dy={dy:.4f}m, cross_dz={dz:.4f}m, cross_dp={dp:.2f}deg)"
            )

    for a, b in _find_single_var_pairs(all_valid, "tilt_deg", 1.0):
        dt = float(b["params"]["tilt_deg"]) - float(a["params"]["tilt_deg"])
        if a.get("distal_pitch_deg") is None or b.get("distal_pitch_deg") is None:
            isolated_ok = False
            tilt_ok = False
            diagnostics.append("layer4_isolated_tilt_unmeasurable")
            continue
        dp = abs(float(b["distal_pitch_deg"]) - float(a["distal_pitch_deg"]))
        dz = abs(_meas_z(b) - _meas_z(a))
        dy = abs(_meas_y(b) - _meas_y(a))
        if dp < 0.70 * dt or dp > 1.35 * dt or dz > decouple_pos_tol or dy > decouple_pos_tol:
            isolated_ok = False
            tilt_ok = False
            diagnostics.append(
                f"layer4_isolated_tilt_deg_failed (req_dt={dt:.2f}deg, dp={dp:.2f}deg, cross_dz={dz:.4f}m, cross_dy={dy:.4f}m)"
            )

    reach_and_lift_ok = reach_ok and lift_ok and abs_pos_ok
    effective = distinct_outputs_ok and reach_and_lift_ok and tilt_ok and abs_tilt_ok and isolated_ok
    return {
        "distinct_output_count": len(fingerprints),
        "distinct_outputs_ok": distinct_outputs_ok,
        "reach_ok": reach_ok,
        "lift_ok": lift_ok,
        "reach_and_lift_ok": reach_and_lift_ok,
        "abs_position_ok": abs_pos_ok,
        "tilt_attitude_ok": tilt_ok,
        "abs_tilt_ok": abs_tilt_ok,
        "isolated_response_ok": isolated_ok,
        "effective_param_verified": effective,
        "diagnostics": diagnostics,
    }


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

    def _eval_one_preset(pset: dict[str, Any], out_glb: Path) -> dict[str, Any]:
        if out_glb.exists():
            out_glb.unlink()
        gen_ok = False
        gen_method = None
        gen_err = None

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
            file_sha = hashlib.sha256(out_glb.read_bytes()).hexdigest()[:16]
            bounds = val.get("bounds")
            counts = val.get("counts") or {}
            distal_pitch, distal_vesa_y, distal_vesa_z = measure_distal_vesa_pose(out_glb, bounds)
            fp_payload = json.dumps(
                {
                    "sha": file_sha,
                    "pts": counts.get("points"),
                    "prims": counts.get("primitives"),
                    "min": [round(float(x), 4) for x in bounds["min"]] if bounds else None,
                    "max": [round(float(x), 4) for x in bounds["max"]] if bounds else None,
                },
                sort_keys=True,
            )
            return {
                "params": pset,
                "generated": True,
                "method": gen_method,
                "strict_passed": s_pass,
                "passed": b_pass,
                "grounded_ok": val.get("grounded_ok"),
                "bounds": bounds,
                "distal_pitch_deg": distal_pitch,
                "distal_vesa_y": distal_vesa_y,
                "distal_vesa_z": distal_vesa_z,
                "geometry_fingerprint": hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:16],
                "error_codes": val.get("error_codes", []),
                "warning_codes": val.get("warning_codes", []),
            }
        return {
            "params": pset,
            "generated": False,
            "error": gen_err or "sweep deliverable not produced",
            "strict_passed": False,
            "passed": False,
        }

    details = []
    passed_strict = 0
    passed_basic = 0
    for idx, pset in enumerate(sweep_sets):
        rec = _eval_one_preset(pset, sweep_dir / f"sweep_{idx}.glb")
        if rec.get("strict_passed"):
            passed_strict += 1
        if rec.get("passed"):
            passed_basic += 1
        details.append(rec)

    # Synthesize single-variable isolation probes if `sweep_sets` only varies parameters collinearly.
    iso_probes = _build_missing_isolation_probes(sweep_sets)
    isolation_details: list[dict[str, Any]] = []
    for p_idx, pset in enumerate(iso_probes):
        isolation_details.append(_eval_one_preset(pset, sweep_dir / f"iso_probe_{p_idx}.glb"))

    param_checks = verify_sweep_parameter_effects(details, isolation_details=isolation_details)
    effective_verified = bool(param_checks["effective_param_verified"])
    effective_strict_count = passed_strict if effective_verified else 0

    return {
        "total": len(sweep_sets),
        "raw_strict_passed_count": passed_strict,
        "strict_passed_count": effective_strict_count,
        "basic_passed_count": passed_basic,
        "all_strict_passed": (passed_strict == len(sweep_sets)) and effective_verified,
        "parameter_effect_checks": param_checks,
        "details": details,
        "isolation_probes": isolation_details,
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

    # Build strictly separated Public Blind Judge Manifests (opaque random IDs, zero secret metadata)
    # and Private Secret Matchup Keys stored outside `blind_pool/` under `results/secret_matchup_keys.json`.
    rng = random.Random(seed)
    by_key = {(r["task_id"], r["arm"], r["turn"]): r for r in quant_records}
    arm_pairs = [
        ("arm_b_py_trimesh", "arm_e_py_inspector"),
        ("arm_b_py_trimesh", "arm_c_polyinvoker_sdk"),
        ("arm_e_py_inspector", "arm_c_polyinvoker_sdk"),
    ]

    public_pairwise_jobs: list[dict[str, Any]] = []
    secret_pairwise_keys: dict[str, dict[str, Any]] = {}
    for task in tasks:
        tid = task["id"]
        for turn in (1, 2, 3):
            for arm_x, arm_y in arm_pairs:
                rx = by_key[(tid, arm_x, turn)]
                ry = by_key[(tid, arm_y, turn)]
                if not (rx.get("valid") and ry.get("valid")):
                    continue
                for order_idx, (c1, c2) in enumerate([(rx, ry), (ry, rx)]):
                    jid = "pair_" + rng.randbytes(6).hex()
                    extra_meta = ""
                    if task.get("sweep_sets") and c1.get("sweeps") and c2.get("sweeps"):
                        extra_meta = (
                            f"\nAutomated 3-preset parameter sweep verification (strict QA + kinematic response):\n"
                            f"- Candidate_1: {c1['sweeps']['strict_passed_count']}/{c1['sweeps']['total']} effective sweeps passed\n"
                            f"- Candidate_2: {c2['sweeps']['strict_passed_count']}/{c2['sweeps']['total']} effective sweeps passed"
                        )
                    public_pairwise_jobs.append(
                        {
                            "job_id": jid,
                            "archetype": task["archetype"],
                            "task_prompt": task["turn1_prompt"]
                            + (f"\n\nTurn 3 Engineering Revision Applied: {task['turn3_revision']}" if turn == 3 else ""),
                            "extra_factual_telemetry": extra_meta,
                            "cand_1_anon": c1["anon_id"],
                            "cand_1_orbit6": c1["orbit6_png"],
                            "cand_1_diag": c1["diag_png"],
                            "cand_2_anon": c2["anon_id"],
                            "cand_2_orbit6": c2["orbit6_png"],
                            "cand_2_diag": c2["diag_png"],
                        }
                    )
                    secret_pairwise_keys[jid] = {
                        "task_id": tid,
                        "archetype": task["archetype"],
                        "turn": turn,
                        "order_idx": order_idx,
                        "arm_1": c1["arm"],
                        "arm_2": c2["arm"],
                    }

    public_progression_jobs: list[dict[str, Any]] = []
    secret_progression_keys: dict[str, dict[str, Any]] = {}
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
                jid = "prog_" + rng.randbytes(6).hex()
                public_progression_jobs.append(
                    {
                        "job_id": jid,
                        "archetype": task["archetype"],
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
                    }
                )
                secret_progression_keys[jid] = {
                    "task_id": tid,
                    "archetype": task["archetype"],
                    "arm": arm,
                    "transition": f"T{t_prev}->T{t_next}",
                    "alpha_turn": c_alpha["turn"],
                    "beta_turn": c_beta["turn"],
                }

    # Shuffle public manifests so list order reveals nothing about task/arm/turn grouping
    rng.shuffle(public_pairwise_jobs)
    rng.shuffle(public_progression_jobs)

    (blind_dir / "judge_pairwise_public.json").write_text(json.dumps(public_pairwise_jobs, indent=2), encoding="utf-8")
    (blind_dir / "judge_progression_public.json").write_text(
        json.dumps(public_progression_jobs, indent=2), encoding="utf-8"
    )
    (run_dir / "results/secret_key.json").write_text(json.dumps(secret_map, indent=2), encoding="utf-8")
    (run_dir / "results/secret_matchup_keys.json").write_text(
        json.dumps({"pairwise": secret_pairwise_keys, "progression": secret_progression_keys}, indent=2),
        encoding="utf-8",
    )
    (run_dir / "results/geometry_telemetry.json").write_text(json.dumps(quant_records, indent=2), encoding="utf-8")
    print(
        f"Standardized {len(quant_records)} snapshots ({sum(1 for r in quant_records if r.get('valid'))} valid) "
        f"-> {len(public_pairwise_jobs)} blind pairwise jobs + {len(public_progression_jobs)} blind progression jobs."
    )


def fit_bradley_terry_elo(
    arms: list[str], matches: list[tuple[str, str, float]], iters: int = 200, base_elo: float = 1000.0
) -> dict[str, float]:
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
    secret_keys = json.loads((res_dir / "secret_matchup_keys.json").read_text(encoding="utf-8"))
    pair_key_map: dict[str, dict[str, Any]] = secret_keys["pairwise"]
    prog_key_map: dict[str, dict[str, Any]] = secret_keys["progression"]
    pair_out = json.loads((res_dir / "pairwise_judgments.json").read_text(encoding="utf-8"))
    prog_out = json.loads((res_dir / "progression_judgments.json").read_text(encoding="utf-8"))
    traj_meta = json.loads((res_dir / "trajectory_timings.json").read_text(encoding="utf-8"))

    pair_by_id = {r["job_id"]: r for r in pair_out if isinstance(r, dict) and "job_id" in r}
    grouped_pairs: dict[tuple[str, int, str, str], list[float]] = {}
    rubric_accum: dict[tuple[str, str, int], list[float]] = {}

    for jid, meta in pair_key_map.items():
        if jid not in pair_by_id:
            continue
        jres = pair_by_id[jid]
        a1, a2 = meta["arm_1"], meta["arm_2"]
        tid, turn = meta["task_id"], meta["turn"]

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

    prog_by_id = {r["job_id"]: r for r in prog_out if isinstance(r, dict) and "job_id" in r}
    prog_stats = {
        a: {"T1->T2": {"improved": 0, "tie": 0, "regressed": 0}, "T2->T3": {"improved": 0, "tie": 0, "regressed": 0}}
        for a in ARMS
    }
    for jid, meta in prog_key_map.items():
        if jid not in prog_by_id:
            continue
        pres = prog_by_id[jid]
        arm = meta["arm"]
        tr = meta["transition"]
        pref = pres["better_version"]
        alpha_is_newer = meta["alpha_turn"] > meta["beta_turn"]
        if pref == "tie":
            prog_stats[arm][tr]["tie"] += 1
        elif (pref == "alpha" and alpha_is_newer) or (pref == "beta" and not alpha_is_newer):
            prog_stats[arm][tr]["improved"] += 1
        else:
            prog_stats[arm][tr]["regressed"] += 1

    for tm in traj_meta:
        tm["tokens"] = extract_conversation_tokens(tm.get("conversation_id"))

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
                "intersections_truncated": bool(th.get("intersections_truncated", False)),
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
            "turn3_sweep_effective_passed": f"{sweep_passed}/{sweep_total}" if sweep_total else "n/a",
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

    # Distinguish single-variable tool ablation (E - B, identical stack & QA mandate) from
    # end-to-end multi-factor product workflow comparisons (C - E and C - B).
    def delta(arm_hi: str, arm_lo: str, scope: str) -> dict[str, Any]:
        hi, lo = arm_summaries[arm_hi], arm_summaries[arm_lo]
        t3_hi = hi["by_turn"]["turn_3"]["mean_blind_judge"]
        t3_lo = lo["by_turn"]["turn_3"]["mean_blind_judge"]
        return {
            "comparison_scope": scope,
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

    workflow_comparisons = {
        "E_minus_B_inspector_ablation": delta(
            "arm_e_py_inspector",
            "arm_b_py_trimesh",
            "single_factor_tool_ablation (Spatial Inspector added to identical stack & QA mandate)",
        ),
        "C_minus_E_workflow_comparison": delta(
            "arm_c_polyinvoker_sdk",
            "arm_e_py_inspector",
            "end_to_end_workflow_comparison (PolyInvoker SDK + MCP + Graph IR vs. Python+Trimesh + Inspector)",
        ),
        "C_minus_B_full_stack_comparison": delta(
            "arm_c_polyinvoker_sdk",
            "arm_b_py_trimesh",
            "end_to_end_workflow_comparison (full PolyInvoker stack vs. Python+Trimesh baseline)",
        ),
    }

    summary = {
        "total_snapshots": len(per_snapshot),
        "pairwise_judgments": len(pair_out),
        "progression_judgments": len(prog_out),
        "position_swap_consistency_rate": round(consistent_swaps / max(total_swaps, 1), 4),
        "head_to_head": head_to_head,
        "elo_by_task": elo_by_task,
        "workflow_comparisons": workflow_comparisons,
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
                "workflow_comparisons": workflow_comparisons,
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
