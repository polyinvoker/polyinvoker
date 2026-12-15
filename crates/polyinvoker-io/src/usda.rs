use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use glam::{Quat, Vec2, Vec3, Vec4};
use polyinvoker_geo::{
    AttributeColumn, AttributeDomain, Geometry, PrimKind, orient_from_normal_and_up,
};

fn escape_usd_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn strip_extra_prefix(name: &str) -> Option<&str> {
    name.strip_prefix("extras:")
        .or_else(|| name.strip_prefix("extra:"))
        .or_else(|| name.strip_prefix("extras_"))
        .or_else(|| name.strip_prefix("extra_"))
        .filter(|s| !s.is_empty())
}

use crate::materials::{ExplicitPbr, extract_explicit_pbr, semantic_material_pbr};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum UsdCustomExtra {
    Int(i32),
    FloatBits(u32),
    Bool(bool),
    String(String),
}

fn collect_prim_custom_extras(geo: &Geometry, prim_idx: usize) -> BTreeMap<String, UsdCustomExtra> {
    let mut extras = BTreeMap::new();
    for (attr_name, col) in geo.attribs(AttributeDomain::Primitive) {
        let Some(key) = strip_extra_prefix(attr_name) else {
            continue;
        };
        let clean_key = sanitize_usd_ident(key, "extra");
        match col {
            AttributeColumn::I32(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val != 0
                {
                    extras.insert(clean_key, UsdCustomExtra::Int(val));
                }
            }
            AttributeColumn::F32(v) => {
                if let Some(&val) = v.get(prim_idx)
                    && val.is_finite()
                    && val != 0.0
                {
                    extras.insert(clean_key, UsdCustomExtra::FloatBits(val.to_bits()));
                }
            }
            AttributeColumn::Bool(v) => {
                if v.get(prim_idx).copied().unwrap_or(false) {
                    extras.insert(clean_key, UsdCustomExtra::Bool(true));
                }
            }
            AttributeColumn::String(v) => {
                if let Some(val) = v.get(prim_idx)
                    && !val.trim().is_empty()
                {
                    extras.insert(clean_key, UsdCustomExtra::String(val.trim().to_string()));
                }
            }
            _ => {}
        }
    }
    extras
}

fn sanitize_usd_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    for (i, c) in raw.trim().chars().enumerate() {
        if c.is_ascii_alphanumeric() || c == '_' {
            if i == 0 && c.is_ascii_digit() {
                out.push('_');
            }
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        fallback.to_string()
    } else {
        out
    }
}

struct ResolvedUsdMaterial {
    diffuse: [f32; 3],
    opacity: Option<f32>,
    opacity_threshold: Option<f32>,
    roughness: f32,
    metallic: f32,
    emissive: Option<[f32; 3]>,
}

fn collect_materials_from_geo(geo: &Geometry, out: &mut BTreeMap<String, ResolvedUsdMaterial>) {
    let mut visited: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut stack: Vec<(&Geometry, usize)> = vec![(geo, 0)];
    while let Some((cur, depth)) = stack.pop() {
        let mut by_mat: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mats = cur
            .get_attrib(AttributeDomain::Primitive, "material")
            .and_then(AttributeColumn::as_strings);
        for pi in 0..cur.prim_count() {
            if cur.topology.prim_kind(pi) != PrimKind::Polygon {
                continue;
            }
            if let Some(m) = mats.and_then(|col| col.get(pi)) {
                let t = m.trim();
                if !t.is_empty() {
                    by_mat.entry(t.to_string()).or_default().push(pi);
                }
            }
        }
        for (mat_name, prims) in by_mat {
            let explicit: ExplicitPbr = extract_explicit_pbr(cur, &prims);
            let preview = semantic_material_pbr(&mat_name);
            let resolved = ResolvedUsdMaterial {
                diffuse: explicit
                    .base_color
                    .map(|c| [c[0], c[1], c[2]])
                    .unwrap_or(preview.base_color),
                opacity: explicit
                    .base_color
                    .and_then(|c| (c[3] < 0.999).then_some(c[3])),
                opacity_threshold: explicit.alpha_cutoff,
                roughness: explicit.roughness.unwrap_or(preview.roughness),
                metallic: explicit.metallic.unwrap_or(preview.metallic),
                emissive: explicit.emissive,
            };
            out.entry(mat_name)
                .and_modify(|existing| {
                    if explicit.is_any_set() {
                        *existing = resolved;
                    }
                })
                .or_insert(ResolvedUsdMaterial {
                    diffuse: explicit
                        .base_color
                        .map(|c| [c[0], c[1], c[2]])
                        .unwrap_or(preview.base_color),
                    opacity: explicit
                        .base_color
                        .and_then(|c| (c[3] < 0.999).then_some(c[3])),
                    opacity_threshold: explicit.alpha_cutoff,
                    roughness: explicit.roughness.unwrap_or(preview.roughness),
                    metallic: explicit.metallic.unwrap_or(preview.metallic),
                    emissive: explicit.emissive,
                });
        }
        if depth < polyinvoker_geo::MAX_PROTOTYPE_DEPTH {
            for proto in &cur.prototypes {
                let key = std::sync::Arc::as_ptr(proto) as usize;
                if visited.insert(key) {
                    stack.push((proto.as_ref(), depth + 1));
                }
            }
        }
    }
}

fn alloc_unique_usd_ident(used: &mut BTreeSet<String>, base: String) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 1usize;
    loop {
        let cand = format!("{base}_{suffix}");
        if used.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

struct UsdMeshMeta<'a> {
    mat_binding_path: Option<&'a str>,
    is_collider: bool,
    collider_part: Option<i32>,
    custom_extras: &'a BTreeMap<String, UsdCustomExtra>,
}

fn write_usd_mesh_subset(
    out: &mut String,
    indent: &str,
    mesh_ident: &str,
    geo: &Geometry,
    prim_indices: &[usize],
    meta: &UsdMeshMeta<'_>,
) {
    let UsdMeshMeta {
        mat_binding_path,
        is_collider,
        collider_part,
        custom_extras,
    } = *meta;
    let src_pos = geo.positions();
    let vtx_n = geo
        .get_attrib(AttributeDomain::Vertex, "N")
        .and_then(AttributeColumn::as_vec3);
    let pt_n = geo
        .get_attrib(AttributeDomain::Point, "N")
        .and_then(AttributeColumn::as_vec3);
    let vtx_uv = geo
        .get_attrib(AttributeDomain::Vertex, "uv")
        .and_then(AttributeColumn::as_vec2);
    let pt_uv = geo
        .get_attrib(AttributeDomain::Point, "uv")
        .and_then(AttributeColumn::as_vec2);
    let vtx_uv2 = geo
        .get_attrib(AttributeDomain::Vertex, "uv2")
        .and_then(AttributeColumn::as_vec2);
    let pt_uv2 = geo
        .get_attrib(AttributeDomain::Point, "uv2")
        .and_then(AttributeColumn::as_vec2);
    let pt_cd4 = geo
        .get_attrib(AttributeDomain::Point, "Cd")
        .and_then(AttributeColumn::as_vec4);
    let pt_cd3 = geo
        .get_attrib(AttributeDomain::Point, "Cd")
        .and_then(AttributeColumn::as_vec3);

    // Remap only points referenced by this primitive subset
    let mut pt_remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut local_pts: Vec<Vec3> = Vec::new();
    let mut local_pt_indices: Vec<usize> = Vec::new();
    let mut face_counts: Vec<usize> = Vec::with_capacity(prim_indices.len());
    let mut face_indices: Vec<u32> = Vec::new();
    let mut face_varying_normals: Vec<Vec3> = Vec::new();
    let mut face_varying_uv: Vec<Vec2> = Vec::new();
    let mut face_varying_uv2: Vec<Vec2> = Vec::new();

    for &pi in prim_indices {
        let range = geo.topology.prim_vertex_range(pi);
        if range.len() < 3 {
            continue;
        }
        face_counts.push(range.len());
        for v in range {
            let gpt = geo.topology.vertex_to_point[v];
            let lpt = *pt_remap.entry(gpt).or_insert_with(|| {
                let idx = local_pts.len() as u32;
                local_pts.push(src_pos[gpt as usize]);
                local_pt_indices.push(gpt as usize);
                idx
            });
            face_indices.push(lpt);
            if let Some(vn) = vtx_n {
                face_varying_normals.push(vn[v]);
            }
            if let Some(vuv) = vtx_uv {
                face_varying_uv.push(vuv[v]);
            } else if let Some(puv) = pt_uv {
                face_varying_uv.push(puv[gpt as usize]);
            }
            if let Some(vuv2) = vtx_uv2 {
                face_varying_uv2.push(vuv2[v]);
            } else if let Some(puv2) = pt_uv2 {
                face_varying_uv2.push(puv2[gpt as usize]);
            }
        }
    }

    if face_counts.is_empty() {
        return;
    }

    let inner = format!("{indent}    ");
    if is_collider || collider_part.is_some() {
        let _ = writeln!(out, "{indent}def Mesh \"{mesh_ident}\" (");
        let _ = writeln!(
            out,
            "{inner}prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]"
        );
        let _ = writeln!(out, "{indent})");
    } else {
        let _ = writeln!(out, "{indent}def Mesh \"{mesh_ident}\"");
    }
    let _ = writeln!(out, "{indent}{{");
    let _ = writeln!(out, "{inner}uniform token orientation = \"rightHanded\"");
    if extract_explicit_pbr(geo, prim_indices)
        .double_sided
        .unwrap_or(false)
    {
        let _ = writeln!(out, "{inner}uniform bool doubleSided = true");
    }
    if is_collider || collider_part.is_some() {
        let _ = writeln!(
            out,
            "{inner}uniform token physics:approximation = \"convexHull\""
        );
        if let Some(cp) = collider_part {
            let _ = writeln!(out, "{inner}custom int polyinvoker:collider_part = {cp}");
        }
    }
    if let Some(mat_path) = mat_binding_path {
        let _ = writeln!(out, "{inner}rel material:binding = <{mat_path}>");
    }
    for (k, val) in custom_extras {
        match val {
            UsdCustomExtra::Int(i) => {
                let _ = writeln!(out, "{inner}custom int polyinvoker:{k} = {i}");
            }
            UsdCustomExtra::FloatBits(bits) => {
                let f = f32::from_bits(*bits);
                let _ = writeln!(out, "{inner}custom float polyinvoker:{k} = {f}");
            }
            UsdCustomExtra::Bool(b) => {
                let _ = writeln!(out, "{inner}custom bool polyinvoker:{k} = {b}");
            }
            UsdCustomExtra::String(s) => {
                let escaped = escape_usd_string(s);
                let _ = writeln!(out, "{inner}custom string polyinvoker:{k} = \"{escaped}\"");
            }
        }
    }

    // faceVertexCounts
    let counts_csv: Vec<String> = face_counts.iter().map(|c| c.to_string()).collect();
    let _ = writeln!(
        out,
        "{inner}int[] faceVertexCounts = [{}]",
        counts_csv.join(", ")
    );

    // faceVertexIndices
    let indices_csv: Vec<String> = face_indices.iter().map(|i| i.to_string()).collect();
    let _ = writeln!(
        out,
        "{inner}int[] faceVertexIndices = [{}]",
        indices_csv.join(", ")
    );

    // points
    let pts_csv: Vec<String> = local_pts
        .iter()
        .map(|p| format!("({:.5}, {:.5}, {:.5})", p.x, p.y, p.z))
        .collect();
    let _ = writeln!(out, "{inner}point3f[] points = [{}]", pts_csv.join(", "));

    // normals
    if !face_varying_normals.is_empty() {
        let n_csv: Vec<String> = face_varying_normals
            .iter()
            .map(|n| format!("({:.4}, {:.4}, {:.4})", n.x, n.y, n.z))
            .collect();
        let _ = writeln!(out, "{inner}normal3f[] normals = [{}] (", n_csv.join(", "));
        let _ = writeln!(out, "{inner}    interpolation = \"faceVarying\"");
        let _ = writeln!(out, "{inner})");
    } else if let Some(pn) = pt_n {
        let n_csv: Vec<String> = local_pt_indices
            .iter()
            .map(|&gi| {
                let n = pn[gi];
                format!("({:.4}, {:.4}, {:.4})", n.x, n.y, n.z)
            })
            .collect();
        let _ = writeln!(out, "{inner}normal3f[] normals = [{}] (", n_csv.join(", "));
        let _ = writeln!(out, "{inner}    interpolation = \"vertex\"");
        let _ = writeln!(out, "{inner})");
    }

    // UV channels (`primvars:st` for @uv, `primvars:st1` for @uv2)
    if !face_varying_uv.is_empty() {
        let st_csv: Vec<String> = face_varying_uv
            .iter()
            .map(|uv| format!("({:.5}, {:.5})", uv.x, uv.y))
            .collect();
        let _ = writeln!(
            out,
            "{inner}texCoord2f[] primvars:st = [{}] (",
            st_csv.join(", ")
        );
        let _ = writeln!(out, "{inner}    interpolation = \"faceVarying\"");
        let _ = writeln!(out, "{inner})");
    }
    if !face_varying_uv2.is_empty() {
        let st1_csv: Vec<String> = face_varying_uv2
            .iter()
            .map(|uv| format!("({:.5}, {:.5})", uv.x, uv.y))
            .collect();
        let _ = writeln!(
            out,
            "{inner}texCoord2f[] primvars:st1 = [{}] (",
            st1_csv.join(", ")
        );
        let _ = writeln!(out, "{inner}    interpolation = \"faceVarying\"");
        let _ = writeln!(out, "{inner})");
    }

    // 4-channel physical weathering Cd & displayColor
    if pt_cd4.is_some() || pt_cd3.is_some() {
        let mut cd4_list: Vec<Vec4> = Vec::with_capacity(local_pt_indices.len());
        for &gi in &local_pt_indices {
            let c = if let Some(c4) = pt_cd4 {
                c4[gi]
            } else if let Some(c3) = pt_cd3 {
                c3[gi].extend(0.0)
            } else {
                Vec4::ZERO
            };
            cd4_list.push(c);
        }
        let disp_csv: Vec<String> = cd4_list
            .iter()
            .map(|c| format!("({:.4}, {:.4}, {:.4})", c.x, c.y, c.z))
            .collect();
        let _ = writeln!(
            out,
            "{inner}color3f[] primvars:displayColor = [{}] (",
            disp_csv.join(", ")
        );
        let _ = writeln!(out, "{inner}    interpolation = \"vertex\"");
        let _ = writeln!(out, "{inner})");

        let cd_csv: Vec<String> = cd4_list
            .iter()
            .map(|c| format!("({:.4}, {:.4}, {:.4}, {:.4})", c.x, c.y, c.z, c.w))
            .collect();
        let _ = writeln!(
            out,
            "{inner}float4[] primvars:Cd = [{}] (",
            cd_csv.join(", ")
        );
        let _ = writeln!(out, "{inner}    interpolation = \"vertex\"");
        let _ = writeln!(out, "{inner})");
    }

    let _ = writeln!(out, "{indent}}}");
}

/// Serializes a PolyInvoker [`Geometry`] into a lightweight ASCII OpenUSD (`.usda`) scene description,
/// supporting multi-material `UsdGeomMesh`, native `UsdGeomPointInstancer` for packed instances,
/// and `UsdGeomXform` anchors for gameplay `@marker` empty nodes.
pub fn to_usda_string(geo: &Geometry) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("#usda 1.0\n(\n");
    out.push_str("    defaultPrim = \"PolyInvokerRoot\"\n");
    out.push_str("    doc = \"Generated by PolyInvoker procedural 3D kernel\"\n");
    out.push_str("    metersPerUnit = 1.0\n");
    out.push_str("    upAxis = \"Y\"\n");
    out.push_str(")\n\n");
    out.push_str("def Xform \"PolyInvokerRoot\" (\n    kind = \"assembly\"\n)\n{\n");

    // 1. Materials Scope
    let mut materials: BTreeMap<String, ResolvedUsdMaterial> = BTreeMap::new();
    collect_materials_from_geo(geo, &mut materials);
    let mut mat_path_map: BTreeMap<String, String> = BTreeMap::new();

    if !materials.is_empty() {
        out.push_str("    def Scope \"Materials\"\n    {\n");
        let mut used_mat_idents = BTreeSet::new();
        for (mat_name, pbr) in &materials {
            let ident =
                alloc_unique_usd_ident(&mut used_mat_idents, sanitize_usd_ident(mat_name, "Mat"));
            let path = format!("/PolyInvokerRoot/Materials/{ident}");
            mat_path_map.insert(mat_name.clone(), path.clone());
            let [r, g, b] = pbr.diffuse;
            let _ = writeln!(out, "        def Material \"{ident}\"");
            let _ = writeln!(out, "        {{");
            let _ = writeln!(
                out,
                "            token outputs:surface.connect = <{path}/PreviewSurface.outputs:surface>"
            );
            let _ = writeln!(out, "            def Shader \"PreviewSurface\"");
            let _ = writeln!(out, "            {{");
            let _ = writeln!(
                out,
                "                uniform token info:id = \"UsdPreviewSurface\""
            );
            let _ = writeln!(
                out,
                "                color3f inputs:diffuseColor = ({r:.3}, {g:.3}, {b:.3})"
            );
            let _ = writeln!(
                out,
                "                float inputs:roughness = {:.3}",
                pbr.roughness
            );
            if pbr.metallic > 1e-4 {
                let _ = writeln!(
                    out,
                    "                float inputs:metallic = {:.3}",
                    pbr.metallic
                );
            }
            if let Some(op) = pbr.opacity {
                let _ = writeln!(out, "                float inputs:opacity = {op:.3}");
            }
            if let Some(ot) = pbr.opacity_threshold {
                let _ = writeln!(
                    out,
                    "                float inputs:opacityThreshold = {ot:.3}"
                );
            }
            if let Some([er, eg, eb]) = pbr.emissive {
                let _ = writeln!(
                    out,
                    "                color3f inputs:emissiveColor = ({er:.3}, {eg:.3}, {eb:.3})"
                );
            }
            let _ = writeln!(out, "                token outputs:surface");
            let _ = writeln!(out, "            }}");
            let _ = writeln!(out, "        }}");
        }
        out.push_str("    }\n");
    }

    // 2. Partition polygon primitives generically by (material, node_name, is_collider, collider_part, custom_extras) and collect instances
    let mat_col = geo
        .get_attrib(AttributeDomain::Primitive, "material")
        .and_then(AttributeColumn::as_strings);
    let node_name_col = geo
        .get_attrib(AttributeDomain::Primitive, "node_name")
        .and_then(AttributeColumn::as_strings);
    let collider_flag_col = geo.get_attrib(AttributeDomain::Primitive, "collider");
    let collider_part_col = geo
        .get_attrib(AttributeDomain::Primitive, "collider_part")
        .and_then(AttributeColumn::as_i32);

    type PolyGroupKey = (
        String,
        String,
        bool,
        Option<i32>,
        BTreeMap<String, UsdCustomExtra>,
    );
    let mut poly_groups: BTreeMap<PolyGroupKey, Vec<usize>> = BTreeMap::new();
    let mut instance_prims: Vec<usize> = Vec::new();

    for pi in 0..geo.prim_count() {
        match geo.topology.prim_kind(pi) {
            PrimKind::Polygon => {
                let mat = mat_col
                    .and_then(|m| m.get(pi))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let nn = node_name_col
                    .and_then(|c| c.get(pi))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let is_col = collider_flag_col.is_some_and(|c| {
                    c.as_i32()
                        .is_some_and(|v| v.get(pi).copied().unwrap_or(0) > 0)
                        || c.as_bool()
                            .is_some_and(|v| v.get(pi).copied().unwrap_or(false))
                }) || nn.starts_with("collider");
                let cp = is_col.then(|| {
                    collider_part_col
                        .and_then(|c| c.get(pi).copied())
                        .unwrap_or(0)
                });
                let extras = collect_prim_custom_extras(geo, pi);
                poly_groups
                    .entry((mat, nn, is_col, cp, extras))
                    .or_default()
                    .push(pi);
            }
            PrimKind::Instance { .. } => instance_prims.push(pi),
            PrimKind::Polyline { .. } => {}
        }
    }

    let mut used_root_idents: BTreeSet<String> =
        BTreeSet::from(["Materials".to_string(), "Instances".to_string()]);
    for (idx, ((mat, nn, is_col, cp, extras), prims)) in poly_groups.into_iter().enumerate() {
        let raw_ident = if !nn.is_empty() {
            sanitize_usd_ident(&nn, "Mesh")
        } else if mat.is_empty() {
            format!("Mesh_{idx}")
        } else {
            format!("Mesh_{}_{idx}", sanitize_usd_ident(&mat, "Surface"))
        };
        let base_ident = alloc_unique_usd_ident(&mut used_root_idents, raw_ident);
        let mat_path = mat_path_map.get(&mat).map(String::as_str);
        write_usd_mesh_subset(
            &mut out,
            "    ",
            &base_ident,
            geo,
            &prims,
            &UsdMeshMeta {
                mat_binding_path: mat_path,
                is_collider: is_col,
                collider_part: cp,
                custom_extras: &extras,
            },
        );
    }

    // 3. UsdGeomPointInstancer for packed instances (`PrimKind::Instance`)
    if !instance_prims.is_empty() && !geo.prototypes.is_empty() {
        out.push_str("    def PointInstancer \"Instances\"\n    {\n");
        let mut proto_rels = Vec::new();
        for (pid, proto_geo) in geo.prototypes.iter().enumerate() {
            proto_rels.push(format!(
                "</PolyInvokerRoot/Instances/Prototypes/Proto_{pid}>"
            ));
            let _ = proto_geo;
        }
        let _ = writeln!(out, "        rel prototypes = [{}]", proto_rels.join(", "));

        let mut proto_indices = Vec::with_capacity(instance_prims.len());
        let mut inst_positions = Vec::with_capacity(instance_prims.len());
        let mut inst_orients = Vec::with_capacity(instance_prims.len());
        let mut inst_scales = Vec::with_capacity(instance_prims.len());

        for &pi in &instance_prims {
            if let Some((asset_id, t, r, s)) = geo.instance_trs(pi)
                && (asset_id as usize) < geo.prototypes.len()
            {
                proto_indices.push(asset_id.to_string());
                inst_positions.push(format!("({:.5}, {:.5}, {:.5})", t.x, t.y, t.z));
                // USD quath is (real_w, imag_x, imag_y, imag_z)
                let q = polyinvoker_geo::normalize_quat_safe(r);
                inst_orients.push(format!("({:.5}, {:.5}, {:.5}, {:.5})", q.w, q.x, q.y, q.z));
                inst_scales.push(format!("({:.5}, {:.5}, {:.5})", s.x, s.y, s.z));
            }
        }

        let _ = writeln!(
            out,
            "        int[] protoIndices = [{}]",
            proto_indices.join(", ")
        );
        let _ = writeln!(
            out,
            "        point3f[] positions = [{}]",
            inst_positions.join(", ")
        );
        let _ = writeln!(
            out,
            "        quath[] orientations = [{}]",
            inst_orients.join(", ")
        );
        let _ = writeln!(
            out,
            "        float3[] scales = [{}]",
            inst_scales.join(", ")
        );

        out.push_str("        def \"Prototypes\"\n        {\n");
        for (pid, proto_geo) in geo.prototypes.iter().enumerate() {
            let _ = writeln!(out, "            def Xform \"Proto_{pid}\"\n            {{");
            let p_mats = proto_geo
                .get_attrib(AttributeDomain::Primitive, "material")
                .and_then(AttributeColumn::as_strings);
            let mut p_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for p_pi in 0..proto_geo.prim_count() {
                if proto_geo.topology.prim_kind(p_pi) == PrimKind::Polygon {
                    let m = p_mats
                        .and_then(|ms| ms.get(p_pi))
                        .map(|s| s.trim().to_string())
                        .unwrap_or_default();
                    p_groups.entry(m).or_default().push(p_pi);
                }
            }
            for (g_idx, (m_name, p_prims)) in p_groups.into_iter().enumerate() {
                let m_path = mat_path_map.get(&m_name).map(String::as_str);
                let empty_extras = BTreeMap::new();
                write_usd_mesh_subset(
                    &mut out,
                    "                ",
                    &format!("Geo_{g_idx}"),
                    proto_geo,
                    &p_prims,
                    &UsdMeshMeta {
                        mat_binding_path: m_path,
                        is_collider: false,
                        collider_part: None,
                        custom_extras: &empty_extras,
                    },
                );
            }
            let _ = writeln!(out, "            }}");
        }
        out.push_str("        }\n    }\n");
    }

    // 4. Gameplay Empty Marker Xform Anchors (`@marker`)
    if let Some(marker_names) = geo
        .get_attrib(AttributeDomain::Point, "marker")
        .and_then(AttributeColumn::as_strings)
    {
        let positions = geo.positions();
        let orients = geo
            .get_attrib(AttributeDomain::Point, "orient")
            .and_then(AttributeColumn::as_quat);
        let normals = geo
            .get_attrib(AttributeDomain::Point, "N")
            .and_then(AttributeColumn::as_vec3);
        let ups = geo
            .get_attrib(AttributeDomain::Point, "up")
            .and_then(AttributeColumn::as_vec3);
        let scales = geo
            .get_attrib(AttributeDomain::Point, "scale")
            .and_then(AttributeColumn::as_vec3);
        let pscales = geo
            .get_attrib(AttributeDomain::Point, "pscale")
            .and_then(AttributeColumn::as_f32);

        for (pt_idx, raw_name) in marker_names.iter().enumerate() {
            let trimmed = raw_name.trim();
            if trimmed.is_empty() || pt_idx >= positions.len() {
                continue;
            }
            let ident = alloc_unique_usd_ident(
                &mut used_root_idents,
                sanitize_usd_ident(trimmed, "Marker"),
            );

            let pos = positions[pt_idx];
            let rot = if let Some(qs) = orients {
                polyinvoker_geo::normalize_quat_safe(qs[pt_idx])
            } else if let Some(ns) = normals {
                let n = ns[pt_idx].normalize_or_zero();
                if n != Vec3::ZERO {
                    let up = ups.map_or(Vec3::Y, |u| u[pt_idx]);
                    orient_from_normal_and_up(n, up)
                } else {
                    Quat::IDENTITY
                }
            } else {
                Quat::IDENTITY
            };
            let s3 = scales.map_or(Vec3::ONE, |s| s[pt_idx]);
            let ps = pscales
                .map(|p| p[pt_idx])
                .filter(|&v| v > 1e-5)
                .unwrap_or(1.0);
            let sc = s3 * ps;

            let _ = writeln!(out, "    def Xform \"{ident}\"");
            let _ = writeln!(out, "    {{");
            let escaped_marker = escape_usd_string(trimmed);
            let _ = writeln!(
                out,
                "        custom string polyinvoker:marker = \"{escaped_marker}\""
            );
            let _ = writeln!(
                out,
                "        double3 xformOp:translate = ({:.5}, {:.5}, {:.5})",
                pos.x, pos.y, pos.z
            );
            let _ = writeln!(
                out,
                "        quatf xformOp:orient = ({:.5}, {:.5}, {:.5}, {:.5})",
                rot.w, rot.x, rot.y, rot.z
            );
            let _ = writeln!(
                out,
                "        float3 xformOp:scale = ({:.5}, {:.5}, {:.5})",
                sc.x, sc.y, sc.z
            );
            let _ = writeln!(
                out,
                "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\", \"xformOp:scale\"]"
            );
            let _ = writeln!(out, "    }}");
        }
    }

    out.push_str("}\n");
    out
}
