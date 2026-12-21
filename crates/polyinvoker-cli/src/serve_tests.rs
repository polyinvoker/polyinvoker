use super::*;

fn http_request(port: u16, method: &str, path: &str, body: Option<&[u8]>) -> (u16, Vec<u8>) {
    let mut sock = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut req =
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n");
    if let Some(b) = body {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        ));
    }
    req.push_str("\r\n");
    sock.write_all(req.as_bytes()).unwrap();
    if let Some(b) = body {
        sock.write_all(b).unwrap();
    }
    sock.flush().unwrap();

    let mut raw = Vec::new();
    sock.read_to_end(&mut raw).unwrap();
    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header boundary");
    let hdr_str = std::str::from_utf8(&raw[..hdr_end]).unwrap();
    let status: u16 = hdr_str
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, raw[(hdr_end + 4)..].to_vec())
}

#[test]
fn serve_handles_html_state_live_param_eval_glb_usda_hot_reload_and_static_glb() {
    let tmp_dir =
        std::env::temp_dir().join(format!("polyinvoker_serve_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let graph_path = tmp_dir.join("test_box.toml");
    let initial_toml = r#"
[params]
width = 2.0
mat = "oak"

[nodes.b]
op = "box"
size = ["$width", 1.0, 1.0]
center = [0.0, 0.5, 0.0]

[nodes.tagged]
op = "tag"
inputs = ["b"]
domain = "primitive"
name = "material"
value = "$mat"

[output]
target = "tagged"
assertions = ["is_watertight == true", "is_manifold == true"]
"#;
    fs::write(&graph_path, initial_toml).unwrap();

    let mut srv = RunningPreviewServer::start(ServeOptions {
        input: graph_path.clone(),
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: None,
    })
    .unwrap();

    // 1. HTML studio page
    let (st, html_bytes) = http_request(srv.port, "GET", "/", None);
    assert_eq!(st, 200);
    let html = std::str::from_utf8(&html_bytes).unwrap();
    assert!(html.contains("PolyInvoker Studio"));
    assert!(html.contains("Offline WebGL2"));
    assert!(html.contains("data-shade=\"uv_checker\""));
    assert!(html.contains("getUvCheckerCanvas"));

    // 2. Initial /api/state + /api/model.glb + /api/model.usda
    let (st, state_bytes) = http_request(srv.port, "GET", "/api/state", None);
    assert_eq!(st, 200);
    let state_json: Value = serde_json::from_slice(&state_bytes).unwrap();
    assert_eq!(state_json["revision"], 1);
    assert_eq!(state_json["params"]["width"], 2.0);
    assert_eq!(state_json["report"]["assertions_passed"], true);
    assert_eq!(state_json["report"]["uv_stats"]["has_uv"], true);

    let (st, glb_bytes) = http_request(srv.port, "GET", "/api/model.glb", None);
    assert_eq!(st, 200);
    assert_eq!(&glb_bytes[0..4], b"glTF");

    let (st, usda_bytes) = http_request(srv.port, "GET", "/api/model.usda", None);
    assert_eq!(st, 200);
    let usda = std::str::from_utf8(&usda_bytes).unwrap();
    assert!(usda.starts_with("#usda 1.0"));
    assert!(usda.contains("def Material \"oak\""));

    // 3. POST /api/eval updates params and geometry bounds live!
    let (st, eval_bytes) = http_request(
        srv.port,
        "POST",
        "/api/eval",
        Some(br#"{"params":{"width":4.0,"mat":"stone"}}"#),
    );
    assert_eq!(st, 200);
    let eval_json: Value = serde_json::from_slice(&eval_bytes).unwrap();
    assert_eq!(eval_json["ok"], true);
    assert_eq!(eval_json["revision"], 2);
    assert!(eval_json["report"]["bounds"]["size"][0].as_f64().unwrap() > 3.9);

    // 4. Write updated file to disk -> wait past 200ms throttle -> /api/poll detects hot reload!
    thread::sleep(Duration::from_millis(240));
    let edited_toml = initial_toml.replace("1.0, 1.0]", "3.0, 1.0]");
    fs::write(&graph_path, edited_toml).unwrap();
    let (st, poll_bytes) = http_request(srv.port, "GET", "/api/poll?rev=2", None);
    assert_eq!(st, 200);
    let poll_json: Value = serde_json::from_slice(&poll_bytes).unwrap();
    assert_eq!(poll_json["changed"], true);
    assert_eq!(poll_json["revision"], 3);

    // Updated geometry height is now 3.0m while preserving live slider override width=4.0!
    let (_, reloaded_bytes) = http_request(srv.port, "GET", "/api/state", None);
    let reloaded: Value = serde_json::from_slice(&reloaded_bytes).unwrap();
    assert_eq!(reloaded["params"]["width"], 4.0);
    assert!(reloaded["report"]["bounds"]["size"][1].as_f64().unwrap() > 2.9);

    // 5. Reset params restores file defaults
    let (_, reset_bytes) = http_request(
        srv.port,
        "POST",
        "/api/eval",
        Some(br#"{"reset_params":true}"#),
    );
    let reset_json: Value = serde_json::from_slice(&reset_bytes).unwrap();
    assert_eq!(reset_json["params"]["width"], 2.0);
    srv.stop();

    // 6. Static .glb input preview + USDA conversion
    let glb_file = tmp_dir.join("static_preview.glb");
    fs::write(&glb_file, &glb_bytes).unwrap();
    let mut glb_srv = RunningPreviewServer::start(ServeOptions {
        input: glb_file,
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: None,
    })
    .unwrap();
    let (st, st_bytes) = http_request(glb_srv.port, "GET", "/api/state", None);
    assert_eq!(st, 200);
    let st_val: Value = serde_json::from_slice(&st_bytes).unwrap();
    assert_eq!(st_val["source_kind"], "static_glb");
    assert_eq!(st_val["report"]["topology_health"]["is_watertight"], true);
    glb_srv.stop();

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn serve_recovers_from_half_saved_toml_and_panic_boundary() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "polyinvoker_serve_resilience_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let graph_path = tmp_dir.join("live.toml");
    fs::write(
        &graph_path,
        "[params]\nw = 2.0\n[nodes.b]\nop = \"box\"\nsize = [\"$w\", 1.0, 1.0]\n",
    )
    .unwrap();

    let mut srv = RunningPreviewServer::start(ServeOptions {
        input: graph_path.clone(),
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: None,
    })
    .unwrap();

    // 1. Half-saved invalid TOML on disk -> error reported cleanly, last valid GLB still downloadable
    thread::sleep(Duration::from_millis(240));
    fs::write(&graph_path, "[params]\nw = \n[nodes.b").unwrap();
    let (st_poll, poll_bytes) = http_request(srv.port, "GET", "/api/poll?rev=1", None);
    assert_eq!(st_poll, 200);
    let poll_json: Value = serde_json::from_slice(&poll_bytes).unwrap();
    assert_eq!(poll_json["changed"], true);
    assert!(poll_json["error"].as_str().is_some());

    let (st_glb, glb_bytes) = http_request(srv.port, "GET", "/api/model.glb", None);
    assert_eq!(st_glb, 200);
    assert_eq!(&glb_bytes[0..4], b"glTF");

    // 2. Saving valid TOML again clears error cleanly
    thread::sleep(Duration::from_millis(240));
    fs::write(
        &graph_path,
        "[params]\nw = 3.0\n[nodes.b]\nop = \"box\"\nsize = [\"$w\", 1.0, 1.0]\n",
    )
    .unwrap();
    let (st_poll2, poll_bytes2) = http_request(srv.port, "GET", "/api/poll?rev=2", None);
    assert_eq!(st_poll2, 200);
    let poll_json2: Value = serde_json::from_slice(&poll_bytes2).unwrap();
    assert_eq!(poll_json2["changed"], true);
    assert!(poll_json2["error"].is_null());

    // 3. Simulated mutex poison + panic boundary recovery
    let panic_res: Result<()> = crate::run_with_panic_boundary("test boundary", || {
        panic!("simulated kernel panic");
    });
    assert!(panic_res.is_err());

    let state_arc = Arc::clone(&srv.state);
    let _ = std::thread::spawn(move || {
        let _guard = lock_state(&state_arc);
        panic!("intentional lock poison test");
    })
    .join();
    // Subsequent HTTP request must recover poisoned lock seamlessly
    let (st_after, _) = http_request(srv.port, "GET", "/api/state", None);
    assert_eq!(st_after, 200);

    srv.stop();
    let _ = fs::remove_dir_all(&tmp_dir);
}

fn raw_http_request(port: u16, raw_request: &str) -> (u16, String, Vec<u8>) {
    let mut sock = TcpStream::connect(("127.0.0.1", port)).unwrap();
    sock.write_all(raw_request.as_bytes()).unwrap();
    sock.flush().unwrap();

    let mut raw = Vec::new();
    sock.read_to_end(&mut raw).unwrap();
    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header boundary");
    let hdr_str = std::str::from_utf8(&raw[..hdr_end]).unwrap().to_string();
    let status: u16 = hdr_str
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, hdr_str, raw[(hdr_end + 4)..].to_vec())
}

#[test]
fn serve_enforces_host_origin_fetch_site_content_type_and_security_headers() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "polyinvoker_serve_security_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let graph_path = tmp_dir.join("test_box.toml");
    fs::write(
        &graph_path,
        "[nodes.b]\nop = \"box\"\n[output]\ntarget = \"b\"\n",
    )
    .unwrap();

    let mut srv = RunningPreviewServer::start(ServeOptions {
        input: graph_path.clone(),
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: None,
    })
    .unwrap();
    let port = srv.port;

    // 1. Disallowed Host header (DNS rebinding guard)
    let (st_host, _, _) = raw_http_request(
        port,
        "GET /api/state HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(st_host, 403);

    // 2. Disallowed Origin header (CSRF guard)
    let (st_origin, _, _) = raw_http_request(
        port,
        &format!(
            "GET /api/state HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(st_origin, 403);

    // 3. Cross-site Sec-Fetch-Site guard
    let (st_fetch, _, _) = raw_http_request(
        port,
        &format!(
            "GET /api/state HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nSec-Fetch-Site: cross-site\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(st_fetch, 403);

    // 4. POST /api/eval requires application/json Content-Type
    let body = b"{}";
    let (st_ct, _, _) = raw_http_request(
        port,
        &format!(
            "POST /api/eval HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{{}}",
            body.len()
        ),
    );
    assert_eq!(st_ct, 415);

    // 5. Security response headers are set on valid HTML response
    let (st_html, hdrs, _) = raw_http_request(
        port,
        &format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(st_html, 200);
    let hdr_lower = hdrs.to_ascii_lowercase();
    assert!(
        hdr_lower.contains("x-content-type-options: nosniff"),
        "{hdrs}"
    );
    assert!(hdr_lower.contains("referrer-policy: no-referrer"), "{hdrs}");
    assert!(hdr_lower.contains("content-security-policy:"), "{hdrs}");

    srv.stop();
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn serve_validates_loopback_peer_root_sandbox_and_reads_without_eval_lock() {
    let lan_ip: IpAddr = "192.168.1.50".parse().unwrap();
    let v6_ip: IpAddr = "fd00::2".parse().unwrap();
    // 1. On non-loopback bind (0.0.0.0 / ::), Host: 127.0.0.1 / localhost is only accepted from an actual loopback peer,
    //    while matching the local socket interface IP is allowed for LAN/container clients and DNS domain names remain blocked.
    assert!(is_allowed_host_authority(
        "127.0.0.1:3000",
        "0.0.0.0",
        true,
        Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
    ));
    assert!(!is_allowed_host_authority(
        "127.0.0.1:3000",
        "0.0.0.0",
        false,
        Some(lan_ip)
    ));
    assert!(is_allowed_host_authority(
        "192.168.1.50:3000",
        "0.0.0.0",
        false,
        Some(lan_ip)
    ));
    assert!(!is_allowed_host_authority(
        "evil.example:3000",
        "0.0.0.0",
        false,
        Some(lan_ip)
    ));
    assert!(!is_allowed_host_authority(
        "localhost:3000",
        "::",
        false,
        Some(v6_ip)
    ));
    assert!(is_allowed_host_authority(
        "[fd00::2]:3000",
        "::",
        false,
        Some(v6_ip)
    ));
    assert!(is_allowed_host_authority(
        "[::1]:3000",
        "::",
        true,
        Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
    ));

    // 2. Sandbox --root rejects graph reading outside workspace while permitting reads inside --root.
    let tmp_dir = std::env::temp_dir().join(format!(
        "polyinvoker_serve_lockfree_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    let sandbox_dir = tmp_dir.join("sandbox");
    let outside_dir = tmp_dir.join("outside");
    fs::create_dir_all(&sandbox_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    fs::write(outside_dir.join("secret.toml"), "[nodes.b]\nop = \"box\"\n").unwrap();
    let escape_sub = sandbox_dir.join("escape.toml");
    fs::write(
        &escape_sub,
        "[nodes.sub]\nop = \"subgraph\"\npath = \"../outside/secret.toml\"\n",
    )
    .unwrap();
    assert!(
        RunningPreviewServer::start(ServeOptions {
            input: escape_sub,
            demo: None,
            node: None,
            params: vec![],
            host: "127.0.0.1".to_string(),
            port: 0,
            renderer: PreviewRenderer::Offline,
            open: false,
            root: Some(sandbox_dir.clone()),
        })
        .is_err()
    );

    // Even when `root: None`, ServeState defaults to sandboxing `sandbox_dir` so POST /api/eval param overrides cannot escape!
    let inside_sub = sandbox_dir.join("inside_mod.toml");
    fs::write(
        &inside_sub,
        "input_ports = []\n[nodes.b]\nop = \"box\"\n[output]\ntarget = \"b\"\n",
    )
    .unwrap();
    let param_path_graph = sandbox_dir.join("param_sub.toml");
    fs::write(
        &param_path_graph,
        "[params]\nmod_path = \"inside_mod.toml\"\n[nodes.s]\nop = \"subgraph\"\npath = \"$mod_path\"\n[output]\ntarget = \"s\"\n",
    )
    .unwrap();
    let mut default_sandbox_srv = RunningPreviewServer::start(ServeOptions {
        input: param_path_graph,
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: None,
    })
    .unwrap();
    let (st_esc, esc_body) = http_request(
        default_sandbox_srv.port,
        "POST",
        "/api/eval",
        Some(br#"{"params":{"mod_path":"../outside/secret.toml"}}"#),
    );
    assert_eq!(st_esc, 200);
    let esc_json: Value = serde_json::from_slice(&esc_body).unwrap();
    assert_eq!(esc_json["ok"], false);
    assert!(
        esc_json["error"]
            .as_str()
            .unwrap_or("")
            .contains("escapes sandbox root"),
        "expected default sandbox rejection, got: {esc_json}"
    );
    // Malformed Content-Length rejected with 400 Bad Request
    let (st_bad_cl, _, _) = raw_http_request(
        default_sandbox_srv.port,
        &format!(
            "POST /api/eval HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: notanumber\r\nConnection: close\r\n\r\n{{}}",
            default_sandbox_srv.port
        ),
    );
    assert_eq!(st_bad_cl, 400);
    default_sandbox_srv.stop();

    let safe_graph = sandbox_dir.join("safe.toml");
    fs::write(
        &safe_graph,
        "[params]\nw = 1.5\n[nodes.b]\nop = \"box\"\nsize = [\"$w\", 1.0, 1.0]\n[output]\ntarget = \"b\"\n",
    )
    .unwrap();
    let mut srv = RunningPreviewServer::start(ServeOptions {
        input: safe_graph,
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: Some(sandbox_dir),
    })
    .unwrap();

    // 3. Simulate an in-flight graph evaluation holding `update_lock`: GET read endpoints stay completely unblocked.
    let held_update = srv.update_lock.lock().unwrap();
    let (st_state, state_bytes) = http_request(srv.port, "GET", "/api/state", None);
    assert_eq!(st_state, 200);
    let state_json: Value = serde_json::from_slice(&state_bytes).unwrap();
    assert_eq!(state_json["params"]["w"], 1.5);
    let (st_glb, glb_bytes) = http_request(srv.port, "GET", "/api/model.glb", None);
    assert_eq!(st_glb, 200);
    assert_eq!(&glb_bytes[0..4], b"glTF");
    let (st_poll, _) = http_request(srv.port, "GET", "/api/poll?rev=1", None);
    assert_eq!(st_poll, 200);
    drop(held_update);

    srv.stop();
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn serve_builtin_demos_evaluate_and_accept_live_param_overrides() {
    assert!(resolve_builtin_demo("nonexistent_demo").is_err());
    assert_eq!(
        resolve_builtin_demo("rope-bridge").unwrap().0,
        "rope_bridge"
    );

    for &(demo_name, _) in BUILTIN_DEMOS {
        let mut srv = RunningPreviewServer::start(ServeOptions {
            input: PathBuf::new(),
            demo: Some(demo_name.to_string()),
            node: None,
            params: vec![],
            host: "127.0.0.1".to_string(),
            port: 0,
            renderer: PreviewRenderer::Offline,
            open: false,
            root: None,
        })
        .unwrap_or_else(|e| panic!("built-in demo '{demo_name}' failed to start: {e:#}"));

        let (st, state_bytes) = http_request(srv.port, "GET", "/api/state", None);
        assert_eq!(st, 200);
        let state_json: Value = serde_json::from_slice(&state_bytes).unwrap();
        assert_eq!(state_json["source_kind"], "builtin_demo");
        assert_eq!(state_json["report"]["assertions_passed"], true);
        assert!(
            !state_json["params"].as_object().unwrap().is_empty(),
            "demo '{demo_name}' should expose interactive [params]"
        );

        let (st_glb, glb_bytes) = http_request(srv.port, "GET", "/api/model.glb", None);
        assert_eq!(st_glb, 200);
        assert_eq!(&glb_bytes[0..4], b"glTF");

        if demo_name == "fractured_pillar" {
            let (st_eval, eval_bytes) = http_request(
                srv.port,
                "POST",
                "/api/eval",
                Some(br#"{"params":{"fracture_pieces":6,"seed":42},"target":"sim_colliders"}"#),
            );
            assert_eq!(st_eval, 200);
            let eval_json: Value = serde_json::from_slice(&eval_bytes).unwrap();
            assert_eq!(eval_json["ok"], true);
            assert_eq!(eval_json["target"], "sim_colliders");

            // Verify engine-specific `.glb` download presets directly from serve HTTP API
            let (st_godot, godot_glb) =
                http_request(srv.port, "GET", "/api/model.glb?target=godot", None);
            assert_eq!(st_godot, 200);
            assert!(
                String::from_utf8_lossy(&godot_glb).contains("-convcolonly"),
                "expected Godot -convcolonly collider naming in /api/model.glb?target=godot"
            );

            let (st_unity, unity_glb) =
                http_request(srv.port, "GET", "/api/model.glb?target=unity", None);
            assert_eq!(st_unity, 200);
            assert!(
                String::from_utf8_lossy(&unity_glb).contains("UCX_"),
                "expected Unity UCX_ collider naming in /api/model.glb?target=unity"
            );

            let (st_bad, _) = http_request(srv.port, "GET", "/api/model.glb?target=unreal99", None);
            assert_eq!(st_bad, 400);
        }

        if demo_name == "smart_mask_shrine" {
            assert!(
                state_json["report"]["craft_hints"]
                    .as_array()
                    .is_none_or(|a| a.is_empty()),
                "smart_mask_shrine demo must have 0 craft_hints, got: {}",
                state_json["report"]["craft_hints"]
            );
            assert!(
                state_json["report"]["attribute_stats"]
                    .as_object()
                    .is_some_and(|m| m.contains_key("point.moss_mask")),
                "smart_mask_shrine demo must expose attribute_stats in /api/state"
            );
            assert!(
                String::from_utf8_lossy(&glb_bytes).contains("EXT_mesh_gpu_instancing"),
                "smart_mask_shrine live /api/model.glb must preserve EXT_mesh_gpu_instancing"
            );
        }

        srv.stop();
    }
}

#[test]
fn serve_exposes_hda_meta_param_specs_and_applies_presets() {
    let tmp_dir =
        std::env::temp_dir().join(format!("polyinvoker_serve_hda_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let kit_path = tmp_dir.join("hda_box.toml");
    fs::write(
        &kit_path,
        r#"
[meta]
name = "Studio Box Kit"
version = "0.5.0"

[params.width]
default = 1.0
min = 0.5
max = 2.5
step = 0.25
description = "Box width"

[presets.wide]
width = 2.25

[nodes.b]
op = "box"
size = ["$width", 0.5, 0.5]

[output]
target = "b"
"#,
    )
    .unwrap();

    let mut srv = RunningPreviewServer::start(ServeOptions {
        input: kit_path.clone(),
        demo: None,
        node: None,
        params: vec![],
        host: "127.0.0.1".to_string(),
        port: 0,
        renderer: PreviewRenderer::Offline,
        open: false,
        root: Some(tmp_dir.clone()),
    })
    .unwrap();

    let (st, state_bytes) = http_request(srv.port, "GET", "/api/state", None);
    assert_eq!(st, 200);
    let state_json: Value = serde_json::from_slice(&state_bytes).unwrap();
    assert_eq!(state_json["meta"]["name"], "Studio Box Kit");
    assert_eq!(state_json["param_specs"]["width"]["min"], 0.5);
    assert_eq!(state_json["param_specs"]["width"]["max"], 2.5);
    assert_eq!(state_json["param_types"]["width"], "float");
    assert_eq!(state_json["presets"]["wide"]["width"], 2.25);

    let (st_eval, eval_bytes) =
        http_request(srv.port, "POST", "/api/eval", Some(br#"{"preset":"wide"}"#));
    assert_eq!(st_eval, 200);
    let eval_json: Value = serde_json::from_slice(&eval_bytes).unwrap();
    assert_eq!(eval_json["ok"], true);
    assert_eq!(eval_json["params"]["width"], 2.25);
    assert!((eval_json["report"]["bounds"]["size"][0].as_f64().unwrap() - 2.25).abs() < 1e-4);

    // P1-B1: verify_kit --random must never panic with % 0 or overflow on extreme numeric ranges
    let extreme_kit_src = r#"
[params.huge_float]
default = 1.0
min = 0.0
max = 1e30
step = 1e-10

[params.huge_int]
default = 0
min = -1e20
max = 1e20

[nodes.b]
op = "box"
size = [1.0, 1.0, 1.0]

[output]
target = "b"
"#;
    let extreme_ir = polyinvoker_dag::GraphIr::from_toml_str(extreme_kit_src).unwrap();
    let kit_rep = crate::kit_cmd::verify_kit_with_engine(
        &polyinvoker_dag::DagEngine::new(),
        &extreme_ir,
        "extreme_test",
        &crate::kit_cmd::KitVerifyOptions {
            extremes: true,
            random: 5,
            seed: 42,
            strict: false,
            allow_out_of_range: false,
            node: None,
            inspection: Default::default(),
        },
    )
    .expect("extreme bounds random sampling must not panic");
    assert!(kit_rep.passed);

    srv.stop();
    let _ = fs::remove_dir_all(&tmp_dir);
}
