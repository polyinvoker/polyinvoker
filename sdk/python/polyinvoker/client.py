"""Zero-dependency CLI runner (`PolyInvoker`) and persistent stdio MCP client (`McpClient`)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from .expr import resolve_ir_value
from .graph import Graph, NodeRef, Subgraph, _flatten_assertions


class PolyInvokerError(RuntimeError):
    """Raised when a `polyi` CLI command exits with a non-zero status."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stdout: str = "",
        stderr: str = "",
        report: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.report = report


class McpToolError(RuntimeError):
    """Raised when an MCP tool call returns `isError: true` or a JSON-RPC error."""

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        payload: Any = None,
        code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.payload = payload
        self.code = code


def resolve_binary(explicit: str | Path | None = None) -> str:
    """Finds the `polyi` binary via explicit arg, `POLYINVOKER_BIN`, `PATH`, or repo `target/`."""
    if explicit is not None:
        return str(explicit)
    env_bin = os.environ.get("POLYINVOKER_BIN")
    if env_bin:
        return env_bin
    for name in ("polyi", "polyinvoker"):
        found = shutil.which(name)
        if found:
            return found

    exe_suffix = ".exe" if os.name == "nt" else ""
    roots = [Path.cwd(), Path(__file__).resolve()]
    for base in roots:
        for parent in (base, *base.parents):
            for profile in ("release", "debug"):
                for bin_name in ("polyi", "polyinvoker"):
                    cand = parent / "target" / profile / f"{bin_name}{exe_suffix}"
                    if cand.is_file():
                        return str(cand)

    raise FileNotFoundError(
        "Could not locate `polyi` binary. Set POLYINVOKER_BIN, install `polyinvoker` "
        "on PATH (`npm install -g polyinvoker`), or build `cargo build -p polyinvoker-cli --release`."
    )


def _format_param_value(val: Any) -> str:
    # Always JSON-encode CLI `-p key=value` so Rust's `parse_cli_param_value` preserves leading/trailing
    # whitespace and outer quotes inside strings, and strictly rejects NaN/Inf.
    return json.dumps(resolve_ir_value(val), allow_nan=False)


def _append_inspection_flags(
    cmd: list[str],
    *,
    profile: str | None = None,
    level: str | None = None,
    contact_tolerance: float | None = None,
    ground_tolerance: float | None = None,
    min_triangle_area: float | None = None,
    detect_intersections: bool = False,
) -> None:
    if profile is not None:
        cmd.extend(["--profile", profile])
    if level is not None:
        cmd.extend(["--level", level])
    if contact_tolerance is not None:
        cmd.extend(["--contact-tolerance", str(contact_tolerance)])
    if ground_tolerance is not None:
        cmd.extend(["--ground-tolerance", str(ground_tolerance)])
    if min_triangle_area is not None:
        cmd.extend(["--min-triangle-area", str(min_triangle_area)])
    if detect_intersections:
        cmd.append("--detect-intersections")


class PolyInvoker:
    """Stateless subprocess wrapper around the `polyi` CLI binary."""

    def __init__(self, binary: str | Path | None = None) -> None:
        self.binary = resolve_binary(binary)

    def _run_json(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        allow_exit_2: bool = False,
    ) -> dict[str, Any] | list[Any]:
        proc = subprocess.run(
            [self.binary, *args],
            input=stdin_text,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        parsed: Any = None
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = None
        if proc.returncode != 0 and not (allow_exit_2 and proc.returncode == 2 and parsed is not None):
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise PolyInvokerError(
                f"polyi {' '.join(args[:2])} failed: {detail}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                report=parsed if isinstance(parsed, dict) else None,
            )
        if parsed is None:
            raise PolyInvokerError(
                f"polyi {' '.join(args[:2])} produced non-JSON output",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        return parsed

    def eval(
        self,
        graph_or_path: Graph | str | Path,
        *,
        params: Mapping[str, Any] | None = None,
        preset: str | None = None,
        allow_out_of_range: bool = False,
        node: str | None = None,
        assertions: str | Sequence[Any] | None = None,
        out: str | Path | Sequence[str | Path] | None = None,
        target: str | None = None,
        quantize: bool = False,
        gpu_instancing: bool = False,
        verify_export: bool = False,
        render: str | Path | None = None,
        color_mode: str | None = None,
        views: str | None = None,
        render_size: int | None = None,
        focus_group: str | None = None,
        focus_bounds: Sequence[float] | None = None,
        profile: str | None = None,
        level: str | None = None,
        contact_tolerance: float | None = None,
        ground_tolerance: float | None = None,
        min_triangle_area: float | None = None,
        detect_intersections: bool = False,
        compact: bool = True,
        allow_failed_assertions: bool = False,
    ) -> dict[str, Any]:
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            src_arg = "-"
            stdin_text = graph_or_path.to_toml()
        else:
            src_arg = str(graph_or_path)

        cmd = ["eval", src_arg]
        if preset is not None:
            cmd.append(f"--preset={preset}")
        if allow_out_of_range:
            cmd.append("--allow-out-of-range")
        if params:
            for k, v in params.items():
                cmd.append(f"--param={k}={_format_param_value(v)}")
        if node is not None:
            cmd.append(f"--node={node}")
        for rule in _flatten_assertions(assertions):
            cmd.append(f"--assert={rule}")
        if out is not None:
            out_list = [out] if isinstance(out, (str, Path)) else list(out)
            for p in out_list:
                cmd.append(f"--out={p}")
        if target is not None:
            cmd.append(f"--target={target}")
        if quantize:
            cmd.append("--quantize")
        if gpu_instancing:
            cmd.append("--gpu-instancing")
        if verify_export:
            cmd.append("--verify-export")
        if render is not None:
            cmd.append(f"--render={render}")
        if color_mode is not None:
            cmd.append(f"--color-mode={color_mode}")
        if views is not None:
            cmd.append(f"--views={views}")
        if render_size is not None:
            cmd.append(f"--render-size={render_size}")
        if focus_group is not None:
            cmd.append(f"--focus-group={focus_group}")
        if focus_bounds is not None:
            cmd.append(f"--focus-bounds={','.join(str(x) for x in focus_bounds)}")
        _append_inspection_flags(
            cmd,
            profile=profile,
            level=level,
            contact_tolerance=contact_tolerance,
            ground_tolerance=ground_tolerance,
            min_triangle_area=min_triangle_area,
            detect_intersections=detect_intersections,
        )
        if compact:
            cmd.append("--compact")
        if allow_failed_assertions:
            cmd.append("--allow-failed-assertions")

        result = self._run_json(cmd, stdin_text=stdin_text, allow_exit_2=allow_failed_assertions)
        return result  # type: ignore[return-value]

    def inspect(
        self,
        graph_or_path: Graph | str | Path,
        *,
        params: Mapping[str, Any] | None = None,
        preset: str | None = None,
        allow_out_of_range: bool = False,
        node: str | None = None,
        all_nodes: bool = False,
        find_regression: bool = False,
        watch_groups: Sequence[str] = (),
        strict: bool = False,
        sample: int = 0,
        blind_clay: bool = False,
        auto_focus: str | Path | None = None,
        profile: str | None = None,
        level: str | None = None,
        contact_tolerance: float | None = None,
        ground_tolerance: float | None = None,
        min_triangle_area: float | None = None,
        detect_intersections: bool = False,
        compact: bool = True,
    ) -> dict[str, Any]:
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            src_arg = "-"
            stdin_text = graph_or_path.to_toml()
        else:
            src_arg = str(graph_or_path)

        cmd = ["inspect", src_arg]
        if preset is not None:
            cmd.append(f"--preset={preset}")
        if allow_out_of_range:
            cmd.append("--allow-out-of-range")
        if params:
            for k, v in params.items():
                cmd.append(f"--param={k}={_format_param_value(v)}")
        if node is not None:
            cmd.append(f"--node={node}")
        if all_nodes:
            cmd.append("--all-nodes")
        if find_regression:
            cmd.append("--find-regression")
        for wg in watch_groups:
            cmd.extend(["--watch-group", str(wg)])
        if strict:
            cmd.append("--strict")
        if sample > 0:
            cmd.extend(["--sample", str(sample)])
        if blind_clay:
            cmd.append("--blind-clay")
        if auto_focus is not None:
            cmd.extend(["--auto-focus", str(auto_focus)])
        _append_inspection_flags(
            cmd,
            profile=profile,
            level=level,
            contact_tolerance=contact_tolerance,
            ground_tolerance=ground_tolerance,
            min_triangle_area=min_triangle_area,
            detect_intersections=detect_intersections,
        )
        if compact:
            cmd.append("--compact")
        return self._run_json(cmd, stdin_text=stdin_text)  # type: ignore[return-value]

    def diff(
        self,
        graph_or_path: Graph | str | Path,
        before: NodeRef | str,
        after: NodeRef | str,
        *,
        params: Mapping[str, Any] | None = None,
        preset: str | None = None,
        allow_out_of_range: bool = False,
        auto_focus: str | Path | None = None,
        profile: str | None = None,
        level: str | None = None,
        contact_tolerance: float | None = None,
        ground_tolerance: float | None = None,
        min_triangle_area: float | None = None,
        detect_intersections: bool = False,
        compact: bool = True,
    ) -> dict[str, Any]:
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            src_arg = "-"
            stdin_text = graph_or_path.to_toml()
        else:
            src_arg = str(graph_or_path)
        before_name = before.name if isinstance(before, NodeRef) else str(before)
        after_name = after.name if isinstance(after, NodeRef) else str(after)
        cmd = ["diff", src_arg, "--before", before_name, "--after", after_name]
        if preset is not None:
            cmd.append(f"--preset={preset}")
        if allow_out_of_range:
            cmd.append("--allow-out-of-range")
        if params:
            for k, v in params.items():
                cmd.append(f"--param={k}={_format_param_value(v)}")
        if auto_focus is not None:
            cmd.extend(["--auto-focus", str(auto_focus)])
        _append_inspection_flags(
            cmd,
            profile=profile,
            level=level,
            contact_tolerance=contact_tolerance,
            ground_tolerance=ground_tolerance,
            min_triangle_area=min_triangle_area,
            detect_intersections=detect_intersections,
        )
        if compact:
            cmd.append("--compact")
        return self._run_json(cmd, stdin_text=stdin_text)  # type: ignore[return-value]

    def kit_info(
        self,
        graph_or_path: Graph | str | Path,
        *,
        compact: bool = True,
    ) -> dict[str, Any]:
        """Inspect metadata, rich `[params.*]` bounds/choices, `[presets.*]`, and subgraphs of a declarative kit."""
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            src_arg = "-"
            stdin_text = graph_or_path.to_toml()
        else:
            src_arg = str(graph_or_path)
        cmd = ["kit", "info", src_arg]
        if compact:
            cmd.append("--compact")
        return self._run_json(cmd, stdin_text=stdin_text)  # type: ignore[return-value]

    def kit_verify(
        self,
        graph_or_path: Graph | str | Path,
        *,
        extremes: bool = False,
        random: int = 0,
        seed: int = 1337,
        strict: bool = False,
        allow_out_of_range: bool = False,
        node: str | None = None,
        profile: str | None = None,
        level: str | None = None,
        contact_tolerance: float | None = None,
        ground_tolerance: float | None = None,
        min_triangle_area: float | None = None,
        detect_intersections: bool = False,
        compact: bool = True,
        raise_on_failure: bool = False,
    ) -> dict[str, Any]:
        """Verify default, all presets, optional min/max/choice extremes, and random samples of a kit."""
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            src_arg = "-"
            stdin_text = graph_or_path.to_toml()
        else:
            src_arg = str(graph_or_path)
        cmd = ["kit", "verify", src_arg]
        if extremes:
            cmd.append("--extremes")
        if random > 0:
            cmd.extend(["--random", str(random), "--seed", str(seed)])
        if strict:
            cmd.append("--strict")
        if allow_out_of_range:
            cmd.append("--allow-out-of-range")
        if node is not None:
            cmd.append(f"--node={node}")
        _append_inspection_flags(
            cmd,
            profile=profile,
            level=level,
            contact_tolerance=contact_tolerance,
            ground_tolerance=ground_tolerance,
            min_triangle_area=min_triangle_area,
            detect_intersections=detect_intersections,
        )
        if compact:
            cmd.append("--compact")
        return self._run_json(cmd, stdin_text=stdin_text, allow_exit_2=not raise_on_failure)  # type: ignore[return-value]

    def validate(
        self,
        graph_or_path: Graph | str | Path | Sequence[str | Path],
        *,
        params: Mapping[str, Any] | None = None,
        preset: str | None = None,
        allow_out_of_range: bool = False,
        node: str | None = None,
        strict: bool = False,
        blind_clay: bool = False,
        auto_focus: str | Path | None = None,
        auto_focus_dir: str | Path | None = None,
        summary_md: str | Path | None = None,
        glob: str | None = None,
        max_files: int | None = None,
        fail_fast: bool = False,
        profile: str | None = None,
        level: str | None = None,
        contact_tolerance: float | None = None,
        ground_tolerance: float | None = None,
        min_triangle_area: float | None = None,
        detect_intersections: bool = False,
        compact: bool = True,
        raise_on_failure: bool = False,
    ) -> dict[str, Any]:
        """Validate a single Graph/asset (`ValidationReport`) or directory/batch (`BatchValidationReport`)."""
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            input_args = ["-"]
            stdin_text = graph_or_path.to_toml()
        elif isinstance(graph_or_path, (str, Path)):
            input_args = [str(graph_or_path)]
        else:
            input_args = [str(p) for p in graph_or_path]
            if not input_args:
                raise ValueError("validate requires at least one graph, file, or directory path")

        cmd = ["validate"]
        if preset is not None:
            cmd.append(f"--preset={preset}")
        if allow_out_of_range:
            cmd.append("--allow-out-of-range")
        if params:
            for k, v in params.items():
                cmd.append(f"--param={k}={_format_param_value(v)}")
        if node is not None:
            cmd.append(f"--node={node}")
        if strict:
            cmd.append("--strict")
        if blind_clay:
            cmd.append("--blind-clay")
        if auto_focus is not None:
            cmd.append(f"--auto-focus={auto_focus}")
        if auto_focus_dir is not None:
            cmd.append(f"--auto-focus-dir={auto_focus_dir}")
        if summary_md is not None:
            cmd.append(f"--summary-md={summary_md}")
        if glob is not None:
            cmd.append(f"--glob={glob}")
        if max_files is not None:
            cmd.append(f"--max-files={max_files}")
        if fail_fast:
            cmd.append("--fail-fast")
        _append_inspection_flags(
            cmd,
            profile=profile,
            level=level,
            contact_tolerance=contact_tolerance,
            ground_tolerance=ground_tolerance,
            min_triangle_area=min_triangle_area,
            detect_intersections=detect_intersections,
        )
        if compact:
            cmd.append("--compact")
        cmd.append("--")
        cmd.extend(input_args)
        return self._run_json(cmd, stdin_text=stdin_text, allow_exit_2=not raise_on_failure)  # type: ignore[return-value]

    def render(
        self,
        graph_or_path: Graph | str | Path,
        output_path: str | Path,
        *,
        params: Mapping[str, Any] | None = None,
        preset: str | None = None,
        allow_out_of_range: bool = False,
        node: str | None = None,
        color_mode: str | None = None,
        views: str | None = None,
        size: int | None = None,
        focus_group: str | None = None,
        focus_bounds: Sequence[float] | None = None,
        no_outlines: bool = False,
        blind_clay: bool = False,
    ) -> Path:
        out_path = Path(output_path)
        stdin_text = None
        if isinstance(graph_or_path, Graph):
            input_arg = "-"
            stdin_text = graph_or_path.to_toml()
        else:
            input_arg = str(graph_or_path)

        cmd = ["render", input_arg, f"--out={out_path}"]
        if preset is not None:
            cmd.append(f"--preset={preset}")
        if allow_out_of_range:
            cmd.append("--allow-out-of-range")
        if params:
            for k, v in params.items():
                cmd.append(f"--param={k}={_format_param_value(v)}")
        if node is not None:
            cmd.append(f"--node={node}")
        if color_mode is not None:
            cmd.append(f"--color-mode={color_mode}")
        if views is not None:
            cmd.append(f"--views={views}")
        if size is not None:
            cmd.append(f"--size={size}")
        if focus_group is not None:
            cmd.append(f"--focus-group={focus_group}")
        if focus_bounds is not None:
            cmd.append(f"--focus-bounds={','.join(str(x) for x in focus_bounds)}")
        if no_outlines:
            cmd.append("--no-outlines")
        if blind_clay:
            cmd.append("--blind-clay")
        proc = subprocess.run(
            [self.binary, *cmd],
            input=stdin_text,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise PolyInvokerError(
                f"polyi render failed: {proc.stderr.strip() or proc.stdout.strip()}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        return out_path

    def schema_list(self, *, category: str | None = None) -> list[dict[str, Any]]:
        cmd = ["schema", "list", "--compact"]
        if category is not None:
            cmd.extend(["--category", category])
        return self._run_json(cmd)  # type: ignore[return-value]

    def schema_operator(self, op: str) -> dict[str, Any]:
        return self._run_json(["schema", "operators", "--op", op, "--compact"])  # type: ignore[return-value]

    def session(self, root: str | Path = ".") -> "McpClient":
        """Create a persistent `McpClient` bound to this runner's resolved `polyi` binary."""
        return McpClient(root=root, binary=self.binary)


class McpClient:
    """Persistent stdio JSON-RPC client for `polyi mcp --root <DIR>` with in-memory DAG cache."""

    def __init__(self, root: str | Path, *, binary: str | Path | None = None) -> None:
        self.root = Path(root).resolve()
        self.binary = resolve_binary(binary)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_thread: threading.Thread | None = None
        self._next_id = 0

    def __enter__(self) -> "McpClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for line in stream:
                self._stderr_lines.append(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    def _recent_stderr(self) -> str:
        return "\n".join(self._stderr_lines).strip()

    def start(self) -> dict[str, Any]:
        if self._proc is not None and self._proc.poll() is None:
            return {}
        if self._proc is not None:
            self.close()
        self.root.mkdir(parents=True, exist_ok=True)
        self._stderr_lines.clear()
        self._proc = subprocess.Popen(
            [self.binary, "mcp", "--root", str(self.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc.stderr,),
                name="polyinvoker-mcp-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
        try:
            from . import __version__

            init_res = self._rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "polyinvoker-python-sdk", "version": __version__},
                },
            )
            self._notify("notifications/initialized", {})
            return init_res
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        proc = self._proc
        thread = self._stderr_thread
        self._proc = None
        self._stderr_thread = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
        finally:
            if thread is not None:
                thread.join(timeout=1.0)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            stderr = self._recent_stderr()
            raise RuntimeError(f"MCP server closed stdin unexpectedly: {stderr or exc}") from exc

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("McpClient is not started; use `with McpClient(root=...) as client:`")
        self._next_id += 1
        req_id = self._next_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            stderr = self._recent_stderr()
            raise RuntimeError(f"MCP server crashed or closed stdin: {stderr or exc}") from exc

        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr = self._recent_stderr()
                raise RuntimeError(f"MCP server closed stdout unexpectedly: {stderr}")
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                err = msg["error"]
                raise McpToolError(
                    str(err.get("message", "JSON-RPC error")),
                    tool_name=method,
                    payload=err,
                    code=err.get("code"),
                )
            return msg.get("result", {})

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        raise_on_error: bool = True,
    ) -> dict[str, Any]:
        result = self._rpc(
            "tools/call",
            {"name": name, "arguments": dict(arguments) if arguments else {}},
        )
        is_error = bool(result.get("isError"))
        parsed: Any = None
        text_out = ""
        image_block: dict[str, Any] | None = None
        for item in result.get("content", []):
            ctype = item.get("type")
            if ctype == "text" and not text_out:
                text_out = item.get("text", "")
                try:
                    parsed = json.loads(text_out)
                except json.JSONDecodeError:
                    parsed = text_out
            elif ctype == "image" and image_block is None:
                image_block = item
        if is_error and raise_on_error:
            detail = text_out[:400]
            if isinstance(parsed, dict):
                rep = parsed.get("report") if isinstance(parsed.get("report"), dict) else None
                if rep and rep.get("assertions_passed") is False:
                    raw_items = rep.get("failed_assertions")
                    if not isinstance(raw_items, list):
                        raw_items = rep.get("assertion_results")
                    if isinstance(raw_items, list):
                        failed = [
                            f"{a.get('expr')} ({a.get('detail', 'failed')})"
                            for a in raw_items
                            if isinstance(a, dict) and not a.get("passed", False)
                        ]
                        if failed:
                            detail = f"assertions failed: {'; '.join(failed)}"
                elif isinstance(parsed.get("roundtrip_reasons"), list) and parsed["roundtrip_reasons"]:
                    detail = f"roundtrip regressed: {'; '.join(str(r) for r in parsed['roundtrip_reasons'])}"
            raise McpToolError(
                f"MCP tool '{name}' failed: {detail}",
                tool_name=name,
                payload=parsed,
            )
        if isinstance(parsed, dict):
            if image_block is not None:
                parsed["image_base64"] = image_block.get("data")
                parsed["mime_type"] = image_block.get("mimeType")
            return parsed
        out: dict[str, Any] = {"raw": parsed, "isError": is_error}
        if image_block is not None:
            out["image_base64"] = image_block.get("data")
            out["mime_type"] = image_block.get("mimeType")
        return out

    def eval_graph(
        self,
        graph: Graph | Subgraph | Mapping[str, Any] | str | Path | None = None,
        *,
        graph_id: str = "default",
        path: str | Path | None = None,
        params: Mapping[str, Any] | None = None,
        compact_report: bool = True,
        raise_on_error: bool = True,
        allow_failed_assertions: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"graph_id": graph_id, "compact_report": compact_report}
        if graph is not None:
            if isinstance(graph, (Graph, Subgraph)):
                args["graph"] = graph.to_toml()
            elif isinstance(graph, Mapping):
                args["graph"] = dict(graph)
            elif isinstance(graph, Path):
                args["path"] = str(graph)
            elif isinstance(graph, str):
                args["graph"] = graph
            else:
                raise TypeError(
                    f"Unsupported `graph` type {type(graph).__name__}; expected Graph, Subgraph, Mapping, str, or Path"
                )
        if path is not None:
            args["path"] = str(path)
        if params is not None:
            args["params"] = dict(params)
        if allow_failed_assertions:
            args["allow_failed_assertions"] = True
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("eval_graph", args, raise_on_error=raise_on_error)

    def patch_node(
        self,
        *,
        graph_id: str = "default",
        action: str = "upsert",
        compact_report: bool = True,
        raise_on_error: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "action": action,
            "compact_report": compact_report,
        }
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("patch_node", args, raise_on_error=raise_on_error)

    def set_params(
        self,
        params: Mapping[str, Any],
        *,
        graph_id: str = "default",
        rollback_on_failure: bool = False,
        compact_report: bool = True,
        raise_on_error: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.patch_node(
            graph_id=graph_id,
            action="set_params",
            params=dict(params),
            rollback_on_failure=rollback_on_failure,
            compact_report=compact_report,
            raise_on_error=raise_on_error,
            **kwargs,
        )

    def checkpoint(self, label: str = "latest", *, graph_id: str = "default") -> dict[str, Any]:
        return self.patch_node(graph_id=graph_id, action="checkpoint", checkpoint=label)

    def restore(self, label: str = "latest", *, graph_id: str = "default", **kwargs: Any) -> dict[str, Any]:
        return self.patch_node(graph_id=graph_id, action="restore", checkpoint=label, **kwargs)

    def inspect_node(
        self,
        node: NodeRef | str | None = None,
        *,
        graph_id: str = "default",
        compact_report: bool = True,
        raise_on_error: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"graph_id": graph_id, "compact_report": compact_report}
        if node is not None:
            args["node"] = node.name if isinstance(node, NodeRef) else str(node)
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("inspect_node", args, raise_on_error=raise_on_error)

    def compare_nodes(
        self,
        before: NodeRef | str,
        after: NodeRef | str,
        *,
        graph_id: str = "default",
        graph: Graph | Subgraph | Mapping[str, Any] | str | None = None,
        path: str | Path | None = None,
        auto_focus_path: str | Path | None = None,
        compact_report: bool = True,
        raise_on_error: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "before": before.name if isinstance(before, NodeRef) else str(before),
            "after": after.name if isinstance(after, NodeRef) else str(after),
            "compact_report": compact_report,
        }
        if graph is not None:
            if isinstance(graph, (Graph, Subgraph)):
                args["graph"] = graph.to_toml()
            elif isinstance(graph, Mapping):
                args["graph"] = dumps_graph_toml(graph)
            else:
                args["graph"] = str(graph)
        if path is not None:
            args["path"] = str(path)
        if auto_focus_path is not None:
            args["auto_focus_path"] = str(auto_focus_path)
        for k, v in kwargs.items():
            if v is not None:
                args[k] = str(v) if isinstance(v, Path) else v
        return self.call_tool("compare_nodes", args, raise_on_error=raise_on_error)

    def find_first_regression(
        self,
        node: NodeRef | str | None = None,
        *,
        graph_id: str = "default",
        graph: Graph | Subgraph | Mapping[str, Any] | str | None = None,
        path: str | Path | None = None,
        watch_groups: Sequence[str] | None = None,
        strict: bool = False,
        auto_focus_path: str | Path | None = None,
        compact_report: bool = True,
        raise_on_error: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "strict": strict,
            "compact_report": compact_report,
        }
        if node is not None:
            args["node"] = node.name if isinstance(node, NodeRef) else str(node)
        if graph is not None:
            if isinstance(graph, (Graph, Subgraph)):
                args["graph"] = graph.to_toml()
            elif isinstance(graph, Mapping):
                args["graph"] = dumps_graph_toml(graph)
            else:
                args["graph"] = str(graph)
        if path is not None:
            args["path"] = str(path)
        if watch_groups is not None:
            args["watch_groups"] = [str(g) for g in watch_groups]
        if auto_focus_path is not None:
            args["auto_focus_path"] = str(auto_focus_path)
        for k, v in kwargs.items():
            if v is not None:
                args[k] = str(v) if isinstance(v, Path) else v
        return self.call_tool("find_first_regression", args, raise_on_error=raise_on_error)

    def validate_asset(
        self,
        *,
        graph_id: str = "default",
        graph: Graph | Subgraph | Mapping[str, Any] | str | None = None,
        path: str | Path | None = None,
        strict: bool = False,
        compact_report: bool = True,
        raise_on_error: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "strict": strict,
            "compact_report": compact_report,
        }
        if graph is not None:
            if isinstance(graph, (Graph, Subgraph)):
                args["graph"] = graph.to_toml()
            elif isinstance(graph, Mapping):
                args["graph"] = dict(graph)
            elif isinstance(graph, str):
                args["graph"] = graph
            else:
                raise TypeError(
                    f"Unsupported `graph` type {type(graph).__name__}; expected Graph, Subgraph, Mapping, or str"
                )
        if path is not None:
            args["path"] = str(path)
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("validate_asset", args, raise_on_error=raise_on_error)

    def verify_kit(
        self,
        *,
        graph_id: str = "default",
        graph: Graph | Subgraph | Mapping[str, Any] | str | None = None,
        path: str | Path | None = None,
        extremes: bool = False,
        random: int = 0,
        seed: int = 1337,
        strict: bool = False,
        compact_report: bool = True,
        raise_on_error: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run `verify_kit` over a kit path, inline graph, or active session on the warm MCP DAG cache."""
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "extremes": extremes,
            "random": random,
            "seed": seed,
            "strict": strict,
            "compact_report": compact_report,
        }
        if graph is not None:
            if isinstance(graph, (Graph, Subgraph)):
                args["graph"] = graph.to_toml()
            elif isinstance(graph, Mapping):
                args["graph"] = dict(graph)
            elif isinstance(graph, str):
                args["graph"] = graph
            else:
                raise TypeError(
                    f"Unsupported `graph` type {type(graph).__name__}; expected Graph, Subgraph, Mapping, or str"
                )
        if path is not None:
            args["path"] = str(path)
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("verify_kit", args, raise_on_error=raise_on_error)

    def verify_sweeps(
        self,
        param_sets: Sequence[Mapping[str, Any]],
        *,
        graph_id: str = "default",
        inspection_profile: str | None = None,
        detect_intersections: bool = True,
        strict: bool = True,
        restore_after: bool = True,
    ) -> list[dict[str, Any]]:
        """Runs multiple parameter presets over the warm in-memory DAG and validates each one."""
        ckpt = "__sdk_sweep_base"
        if restore_after:
            self.checkpoint(ckpt, graph_id=graph_id)
        results: list[dict[str, Any]] = []
        try:
            for preset in param_sets:
                sp = self.set_params(
                    preset,
                    graph_id=graph_id,
                    rollback_on_failure=False,
                    inspection_level="fast",
                    compact_report=True,
                    raise_on_error=False,
                )
                if sp.get("isError") or "error" in sp or "report" not in sp:
                    err_msg = str(sp.get("error") or sp.get("raw") or "set_params failed")
                    results.append(
                        {
                            "params": dict(preset),
                            "set_params_error": err_msg,
                            "validation": {
                                "passed": False,
                                "strict_passed": False,
                                "error": err_msg,
                            },
                        }
                    )
                    continue
                val = self.validate_asset(
                    graph_id=graph_id,
                    inspection_profile=inspection_profile,
                    detect_intersections=detect_intersections,
                    strict=strict,
                    compact_report=True,
                    raise_on_error=False,
                )
                results.append({"params": dict(preset), "validation": val})
        finally:
            if restore_after:
                self.restore(ckpt, graph_id=graph_id, inspection_level="none", compact_report=True)
        return results

    def render_sheet(
        self,
        output_path: str | Path,
        *,
        graph_id: str = "default",
        overwrite: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "output_path": str(output_path),
            "overwrite": overwrite,
        }
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("render_sheet", args)

    def export_asset(
        self,
        output_path: str | Path,
        *,
        graph_id: str = "default",
        verify_roundtrip: bool = False,
        overwrite: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "graph_id": graph_id,
            "output_path": str(output_path),
            "verify_roundtrip": verify_roundtrip,
            "overwrite": overwrite,
        }
        args.update({k: v for k, v in kwargs.items() if v is not None})
        return self.call_tool("export_asset", args)

    def close_session(self, graph_id: str = "default", *, all_sessions: bool = False) -> dict[str, Any]:
        return self.call_tool("close_session", {"graph_id": graph_id, "all": all_sessions})

    def list_operators(self, *, category: str = "all") -> dict[str, Any]:
        return self.call_tool("list_operators", {"category": category})

    def get_operator_schema(self, op: str) -> dict[str, Any]:
        return self.call_tool("get_operator_schema", {"op": op})
