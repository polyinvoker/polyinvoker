# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Security Model & Hardening Controls

PolyInvoker frequently processes untrusted graphs, expressions, external `.glb`/`.gltf` meshes, local HTTP preview traffic, and MCP tool calls driven by autonomous agents. Key safeguards include:

1. **MCP Workspace Sandbox (`polyinvoker mcp --root <DIR>`)**:
   - Defaults `--root` to the current working directory when omitted.
   - All file reads (`path`, `subgraph.path`, `import_glb.path`) and file writes (`export_path`, `render_path`, `output_path`) are canonicalized, checked against symlinks, validated against extension allowlists, and rejected if they escape `<DIR>`.
   - Existing output files are never overwritten unless `overwrite: true` is passed explicitly.
   - Frame reads cap `Content-Length` at `16 MiB`, enforce JSON-RPC request validation, and cap inline graphs (`16 MiB` / `20,000` nodes) and active LRU session count (`64` sessions, with explicit `close_session` cleanup).

2. **Preview Server Controls (`polyinvoker serve`)**:
   - Binds to `127.0.0.1` by default (emits a stderr warning if explicitly bound to a non-loopback address).
   - Supports optional `--root <DIR>` workspace sandboxing (and enforces current-directory sandboxing automatically when reading Graph IR from stdin `-`).
   - Enforces `Host` allowlisting against DNS rebinding (loopback `Host`/`Origin` values on non-loopback binds are trusted only when the actual TCP `peer_addr` is loopback), `Origin` & `Sec-Fetch-Site: cross-site` CSRF rejection, strict `Content-Type: application/json` on `POST /api/eval`, bounded HTTP header reading, and strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer` headers.
   - Runs graph evaluation and hot-reload outside the HTTP read state lock (`ServeState`), preventing evaluation stalls from blocking state/GLB/USDA downloads.
   - Embedded frontend renders glTF names and extras using safe DOM APIs (`textContent` / `createElement`) rather than HTML string interpolation.

3. **Resource & Parser Limits**:
   - Geometry operators enforce strict [`EvalLimits`](crates/polyinvoker-ops/src/limits.rs) bounds (`MAX_OUTPUT_POINTS = 2_000_000`, `MAX_OUTPUT_PRIMS = 2_000_000` across generators, `duplicate`, `copy_to_points`, `subdivide`, `extrude`, `sweep`, `bevel`, and `curve`; explicit out-of-range counts/samples/divisions reject cleanly with `OpError::InvalidParam` rather than silently clamping) and expression AST limits (`65536` bytes, `8192` tokens, depth `64`).
   - glTF/GLB importer enforces file size (`256 MiB`), cumulative Meshopt decoded buffer budget (`512 MiB`), accessor count (`2M`), hierarchy depth (`128`), node visit (`200k`), cycle detection, checked bufferView spans, zero-stride checks, and finite `POSITION` validation.
   - DAG expansion caps subgraph expansion (`20,000` nodes) and session geometry cache uses bounded LRU eviction (`1024` entries / `512 MiB`).

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a public issue:

- Use **GitHub Security Advisories** at `https://github.com/polyinvoker/polyinvoker/security/advisories/new`.

Include reproduction steps, a minimal `.toml` / `.glb` or request payload if applicable, and affected component versions.
