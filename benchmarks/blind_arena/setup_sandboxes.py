#!/usr/bin/env python3
"""Creates isolated per-(task, arm) sandboxes for the 3-arm multi-turn blind benchmark.

Arms:
  - arm_a (`mcp_skill`): Persistent live `polyinvoker mcp` JSON-RPC bridge (`./mcp_call`) + expanded 5-archetype `SKILL.md` & `references/`.
  - arm_b (`mcp_only`):  Identical persistent live `polyinvoker mcp` JSON-RPC bridge (`./mcp_call`), ZERO `SKILL.md`, ZERO `docs/`, ZERO `examples/`.
  - arm_c (`free_modeling`): Pure Python 3 + `numpy` free-form procedural modeling sandbox with `./preview_mesh` (neutral headless `orbit6` Clay preview + mesh stats), ZERO PolyInvoker exposure.
"""

import argparse
import json
import os
import shutil
import stat
from pathlib import Path

MCP_CALL_SCRIPT = r'''#!/usr/bin/env python3
"""CLI bridge to a persistent per-sandbox `polyinvoker mcp --root <sandbox>` JSON-RPC 2.0 daemon.

Usage:
  ./mcp_call --list-tools
  ./mcp_call <tool_name> '{"arg": "val"}'
  ./mcp_call <tool_name> --args-file patch.json
  cat patch.json | ./mcp_call <tool_name> -
"""

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
_SOCK_HASH = hashlib.sha256(str(SANDBOX_DIR).encode("utf-8")).hexdigest()[:14]
SOCK_PATH = Path(f"/tmp/polyi_mcp_{_SOCK_HASH}.sock")
TELEMETRY_PATH = SANDBOX_DIR / ".mcp_telemetry.jsonl"
MCP_BIN = "__POLYINVOKER_BIN__"


def run_daemon():
    if SOCK_PATH.exists():
        SOCK_PATH.unlink()
    proc = subprocess.Popen(
        [MCP_BIN, "mcp", "--root", str(SANDBOX_DIR)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    req_seq = 1

    def rpc(method, params):
        nonlocal req_seq
        rid = req_seq
        req_seq += 1
        msg = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        proc.stdin.write(msg + "\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read()
                raise RuntimeError(f"MCP server exited unexpectedly: {err}")
            line = line.strip()
            if not line:
                continue
            resp = json.loads(line)
            if resp.get("id") == rid:
                return resp

    rpc("initialize", {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "blind-arena-sandbox", "version": "1.0.0"},
    })
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n")
    proc.stdin.flush()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCK_PATH))
    srv.listen(8)
    srv.settimeout(900.0)
    try:
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                break
            with conn:
                data = b""
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    continue
                req = json.loads(data.decode("utf-8"))
                if req.get("cmd") == "shutdown":
                    conn.sendall(b'{"ok":true}')
                    break
                t0 = time.perf_counter()
                if req.get("cmd") == "list_tools":
                    out = rpc("tools/list", {})
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
                        tf.write(json.dumps({"ts": time.time(), "tool": "__tools_list", "ms": round(dt_ms, 2), "is_error": False}) + "\n")
                    conn.sendall(json.dumps(out).encode("utf-8"))
                else:
                    tname = req["tool"]
                    targs = req.get("arguments", {})
                    out = rpc("tools/call", {"name": tname, "arguments": targs})
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    res_obj = out.get("result", {})
                    is_err = bool("error" in out or res_obj.get("isError", False))
                    with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
                        tf.write(json.dumps({
                            "ts": time.time(),
                            "tool": tname,
                            "ms": round(dt_ms, 2),
                            "is_error": is_err,
                        }) + "\n")
                    conn.sendall(json.dumps(out).encode("utf-8"))
    finally:
        srv.close()
        if SOCK_PATH.exists():
            SOCK_PATH.unlink()
        proc.terminate()


def ensure_daemon():
    if SOCK_PATH.exists():
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(SOCK_PATH))
            s.close()
            return
        except OSError:
            if SOCK_PATH.exists():
                SOCK_PATH.unlink()
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--daemon"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(80):
        if SOCK_PATH.exists():
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(str(SOCK_PATH))
                s.close()
                return
            except OSError:
                pass
        time.sleep(0.05)
    raise RuntimeError("Timed out starting sandbox MCP bridge daemon")


def send_req(payload):
    ensure_daemon()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(SOCK_PATH))
    s.sendall(json.dumps(payload).encode("utf-8"))
    s.shutdown(socket.SHUT_WR)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        buf += c
    s.close()
    return json.loads(buf.decode("utf-8"))


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--daemon":
        run_daemon()
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--shutdown":
        if SOCK_PATH.exists():
            try:
                send_req({"cmd": "shutdown"})
            except Exception:
                pass
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--list-tools":
        resp = send_req({"cmd": "list_tools"})
        print(json.dumps(resp.get("result", resp), indent=2))
        return
    if len(sys.argv) < 2:
        print("Usage: ./mcp_call [--list-tools | <tool_name> '<json_args>' | <tool_name> --args-file <file> | <tool_name> -]", file=sys.stderr)
        sys.exit(2)

    tool_name = sys.argv[1]
    if len(sys.argv) == 2:
        args_obj = {}
    elif sys.argv[2] == "-":
        args_obj = json.loads(sys.stdin.read())
    elif sys.argv[2] == "--args-file":
        args_obj = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    else:
        args_obj = json.loads(sys.argv[2])

    resp = send_req({"cmd": "call", "tool": tool_name, "arguments": args_obj})
    if "error" in resp:
        print(json.dumps(resp["error"], indent=2), file=sys.stderr)
        sys.exit(1)
    res = resp.get("result", {})
    for item in res.get("content", []):
        if item.get("type") == "text":
            print(item["text"])
        else:
            print(json.dumps(item))
    if res.get("isError"):
        sys.exit(2)


if __name__ == "__main__":
    main()
'''

PREVIEW_MESH_SCRIPT = r'''#!/usr/bin/env python3
"""Neutral 6-view Clay previewer & mesh health checker for Free Modeling (`arm_c`).

Usage:
  ./preview_mesh <mesh.obj|mesh.glb> [preview_orbit6.png]

Renders an `orbit6` (`F, B, T, L, R, ISO`) warm-plaster Clay contact sheet and prints basic
mesh counts, bounding box, and topology health JSON so the modeling agent can inspect its 3D work.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

SANDBOX_DIR = Path(__file__).resolve().parent
TELEMETRY_PATH = SANDBOX_DIR / ".free_telemetry.jsonl"
POLYI_BIN = "__POLYI_BIN__"


def main():
    if len(sys.argv) < 2:
        print("Usage: ./preview_mesh <mesh.obj|mesh.glb> [preview_orbit6.png]", file=sys.stderr)
        sys.exit(2)
    mesh_path = Path(sys.argv[1]).resolve()
    out_png = Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else (SANDBOX_DIR / "preview_orbit6.png")

    t0 = time.perf_counter()
    cmd_render = [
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
    ]
    cmd_inspect = [
        POLYI_BIN,
        "inspect",
        str(mesh_path),
        "--blind-clay",
        "--compact",
    ]
    pr = subprocess.run(cmd_render, capture_output=True, text=True)
    pi = subprocess.run(cmd_inspect, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    is_err = pr.returncode != 0 or pi.returncode != 0

    with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
        tf.write(json.dumps({
            "ts": time.time(),
            "mesh": mesh_path.name,
            "ms": round(dt_ms, 2),
            "is_error": is_err,
        }) + "\n")

    if is_err:
        err_msg = (pr.stderr or pi.stderr).strip()
        print(f"Mesh preview failed: {err_msg}", file=sys.stderr)
        sys.exit(1)

    rep = json.loads(pi.stdout)
    visual_tris = max(0, rep["counts"]["vertices"] - 2 * rep["counts"]["primitives"])
    neutral_summary = {
        "ok": True,
        "mesh": str(mesh_path.name),
        "preview_orbit6_png": str(out_png),
        "visual_triangles": visual_tris,
        "points": rep["counts"]["points"],
        "primitives": rep["counts"]["primitives"],
        "bounds": rep["bounds"],
        "topology_health": rep["topology_health"],
    }
    print(json.dumps(neutral_summary, indent=2))


if __name__ == "__main__":
    main()
'''


def make_executable(path: Path, content: str):
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def setup_all(repo_root: Path, run_dir: Path):
    tasks = json.loads((repo_root / "benchmarks/blind_arena/tasks.json").read_text(encoding="utf-8"))
    polyi_bin = str((repo_root / "target/release/polyi").resolve())
    polyinvoker_bin = str((repo_root / "target/release/polyinvoker").resolve())
    skill_md = repo_root / "skills/polyinvoker/SKILL.md"
    refs_dir = repo_root / "skills/polyinvoker/references"

    if run_dir.exists():
        # Shut down any leftover MCP daemons cleanly first
        for mcp_script in run_dir.glob("sandboxes/*/*/mcp_call"):
            if mcp_script.exists():
                subprocess.run([str(mcp_script), "--shutdown"], capture_output=True)
        shutil.rmtree(run_dir)

    (run_dir / "sandboxes").mkdir(parents=True, exist_ok=True)
    (run_dir / "blind_pool").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)

    for task in tasks:
        tid = task["id"]
        for arm in ["arm_a_mcp_skill", "arm_b_mcp_only", "arm_c_free_python"]:
            sdir = run_dir / "sandboxes" / tid / arm
            sdir.mkdir(parents=True, exist_ok=True)
            if arm in ("arm_a_mcp_skill", "arm_b_mcp_only"):
                make_executable(
                    sdir / "mcp_call",
                    MCP_CALL_SCRIPT.replace("__POLYINVOKER_BIN__", polyinvoker_bin),
                )
                if arm == "arm_a_mcp_skill":
                    shutil.copy2(skill_md, sdir / "SKILL.md")
                    if refs_dir.exists():
                        shutil.copytree(refs_dir, sdir / "references")
            else:
                make_executable(
                    sdir / "preview_mesh",
                    PREVIEW_MESH_SCRIPT.replace("__POLYI_BIN__", polyi_bin),
                )

    print(f"Initialized {len(tasks) * 3} isolated sandboxes under {run_dir}")


if __name__ == "__main__":
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default="/workspace/cantrip/polyinvoker")
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    setup_all(Path(args.repo_root).resolve(), Path(args.run_dir).resolve())
