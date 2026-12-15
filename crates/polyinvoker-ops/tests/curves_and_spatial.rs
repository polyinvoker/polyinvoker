use polyinvoker_geo::{AttributeColumn, AttributeDomain};
use polyinvoker_ops::*;

#[test]
fn extrude_curve_shortest_path_and_sweep_are_watertight() {
    // 1. Extrude top 4 faces of a 2x2x2 box -> must remain watertight with extrude_front & extrude_side!
    let b = eval_box(&BoxParams {
        size: [2.0, 1.0, 2.0],
        center: [0.0, 0.5, 0.0],
        divisions: [2, 1, 2],
    })
    .unwrap();
    let top = eval_group_by_expr(
        &b,
        &GroupByExprParams {
            domain: AttributeDomain::Primitive,
            group_name: "top".to_string(),
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let extruded = eval_extrude(
        &top,
        &ExtrudeParams {
            group: Some("top".to_string()),
            distance: 0.6,
            inset: 0.2,
            divisions: 2,
            ..Default::default()
        },
    )
    .unwrap();
    extruded.validate().unwrap();
    assert_eq!(
        extruded
            .get_group("extrude_front")
            .unwrap()
            .selected_count(),
        4
    );
    assert_eq!(
        extruded.get_group("extrude_side").unwrap().selected_count(),
        8 * 2
    );

    // 2. Shortest path across a 2-part assembly (plinth + slightly elevated column) + tapered sweep to pointed root tip
    let col = eval_cylinder(&CylinderParams {
        radius: 0.4,
        height: 2.0,
        center: [0.0, 2.62, 0.0], // 2 cm seam above extruded top (y = 1.6)
        segments: 20,
        height_segments: 8,
        caps: true,
        radius_top: None,
    })
    .unwrap();
    let assembly = eval_merge(&[&extruded, &col]).unwrap();
    let assembly_cost = eval_attrib_noise(
        &assembly,
        &AttribNoiseParams {
            name: "cost".to_string(),
            remap_zero_to_one: true,
            amplitude: 1.0,
            frequency: FloatOrVec3::Scalar(2.5),
            ..Default::default()
        },
    )
    .unwrap();

    let vine_curve = eval_shortest_path(
        &assembly_cost,
        &ShortestPathParams {
            start_pos: Some([1.0, 0.0, 1.0]),
            end_pos: Some([-0.35, 3.6, 0.0]),
            start_group: None,
            end_group: None,
            waypoints: Vec::new(),
            cost_attrib: Some("cost".to_string()),
            cost_weight: 1.5,
            normal_offset: 0.02,
            bridge_distance: 0.45,
            bridge_penalty: 2.0,
            smooth_iterations: 2,
            max_segment_length: 0.08,
            prerefine_max_edge: None,
        },
    )
    .unwrap();
    assert!(vine_curve.point_count() >= 6);
    let curveu = vine_curve
        .get_attrib(AttributeDomain::Point, "curveu")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!((curveu[0] - 0.0).abs() < 1e-6);
    assert!((*curveu.last().unwrap() - 1.0).abs() < 1e-6);

    let vine_mesh = eval_sweep(
        &vine_curve,
        None,
        &SweepParams {
            radius: 0.05,
            sides: 8,
            scale_start: 1.0,
            scale_end: 0.0, // Pointed root apex!
            twist_deg: 90.0,
            caps: true,
            material: Some("bark".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    vine_mesh.validate().unwrap();
    assert_eq!(
        vine_mesh
            .get_attrib(AttributeDomain::Primitive, "material")
            .unwrap()
            .as_strings()
            .unwrap()[0],
        "bark"
    );
}

#[test]
fn bvh_occlusion_scatter_ray_project_and_packed_copy() {
    // 1. Isolated box has 0 self-occlusion on sharp corners; ground under low overhang gets positive AO & sky_occlusion!
    let lone_box = eval_box(&BoxParams::default()).unwrap();
    let lone_occ = eval_attrib_occlusion(&[&lone_box], &AttribOcclusionParams::default()).unwrap();
    let lone_ao = lone_occ
        .get_attrib(AttributeDomain::Point, "ao")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(
        lone_ao.iter().all(|&v| v == 0.0),
        "isolated convex box should have 0 self-AO, got {lone_ao:?}"
    );

    let ground = eval_grid(&GridParams {
        size: [4.0, 4.0],
        rows: 9,
        cols: 9,
        ..Default::default()
    })
    .unwrap();
    let roof = eval_box(&BoxParams {
        size: [1.5, 0.2, 1.5],
        center: [0.0, 0.35, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let scene = eval_merge(&[&ground, &roof]).unwrap();
    let occ = eval_attrib_occlusion(
        &[&scene],
        &AttribOcclusionParams {
            samples: 24,
            max_distance: 1.5,
            ..Default::default()
        },
    )
    .unwrap();
    let ao = occ
        .get_attrib(AttributeDomain::Point, "ao")
        .unwrap()
        .as_f32()
        .unwrap();
    let sky = occ
        .get_attrib(AttributeDomain::Point, "sky_occlusion")
        .unwrap()
        .as_f32()
        .unwrap();
    // Center point of 9x9 ground grid is index 40 at (0, 0, 0) directly under roof!
    assert!(
        ao[40] > 0.25,
        "expected positive AO under roof, got {}",
        ao[40]
    );
    assert!(
        sky[40] > 0.5,
        "expected strong sky occlusion under roof, got {}",
        sky[40]
    );

    // 2. Scatter + lift + ray_project + packed copy_to_points
    let pts = eval_scatter(
        &ground,
        &ScatterParams {
            count: 25,
            relax_iterations: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pts.point_count(), 25);

    let lifted = eval_transform(
        &pts,
        &TransformParams {
            translate: [0.0, 2.0, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    let projected = eval_ray_project(&lifted, &ground, &RayProjectParams::default()).unwrap();
    assert!(projected.positions().iter().all(|p| p.y.abs() < 1e-4));

    let pebble = eval_sphere(&SphereParams {
        radius: 0.12,
        subdivisions: 1,
        ..Default::default()
    })
    .unwrap();
    let packed = eval_copy_to_points(
        &[&pebble, &projected],
        &CopyToPointsParams {
            align_to_normal: true,
            pack_instances: true,
            group: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(packed.instance_count(), 25);
    assert_eq!(packed.prototypes.len(), 1);
}

#[test]
fn dual_input_occlusion_and_multi_prototype_copy_work() {
    // 1. Dual-input attrib_occlusion: target strip near an unmerged context wall outputs ONLY target geometry,
    //    yet bakes AO + contact_dist accurately relative to the wall!
    let ground = eval_grid(&GridParams {
        size: [6.0, 2.0],
        rows: 13,
        cols: 5,
        ..Default::default()
    })
    .unwrap();
    let wall = eval_box(&BoxParams {
        size: [0.4, 3.0, 4.0],
        center: [0.0, 1.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let occ = eval_attrib_occlusion(
        &[&ground, &wall],
        &AttribOcclusionParams {
            samples: 24,
            max_distance: 2.0,
            compute_contact_dist: true,
            ..Default::default()
        },
    )
    .unwrap();
    // Topology strictly matches `ground` (0 wall polygons leaked!)
    assert_eq!(occ.point_count(), ground.point_count());
    assert_eq!(occ.prim_count(), ground.prim_count());

    let ao = occ
        .get_attrib(AttributeDomain::Point, "ao")
        .unwrap()
        .as_f32()
        .unwrap();
    let cdist = occ
        .get_attrib(AttributeDomain::Point, "contact_dist")
        .unwrap()
        .as_f32()
        .unwrap();
    let mut near_ao = Vec::new();
    let mut far_ao = Vec::new();
    let mut near_cd = Vec::new();
    let mut far_cd = Vec::new();
    for (i, &p) in occ.positions().iter().enumerate() {
        if p.x.abs() <= 0.3 {
            near_ao.push(ao[i]);
            near_cd.push(cdist[i]);
        } else if p.x.abs() >= 2.5 {
            far_ao.push(ao[i]);
            far_cd.push(cdist[i]);
        }
    }
    let avg = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
    assert!(avg(&near_ao) > avg(&far_ao) + 0.1);
    assert!(avg(&near_cd) < 0.2 && avg(&far_cd) > 2.0);

    // 2. Multi-prototype copy_to_points: hash variant mix (packed + merged) + explicit @variant/@node_name
    let proto_box = eval_box(&BoxParams {
        size: [0.2, 0.2, 0.2],
        ..Default::default()
    })
    .unwrap();
    let proto_sph = eval_sphere(&SphereParams {
        radius: 0.15,
        subdivisions: 1,
        ..Default::default()
    })
    .unwrap();
    let proto_cyl = eval_cylinder(&CylinderParams {
        radius: 0.1,
        radius_top: Some(0.1),
        height: 0.3,
        segments: 6,
        ..Default::default()
    })
    .unwrap();

    let mut pts = eval_scatter(
        &ground,
        &ScatterParams {
            count: 18,
            seed: 5,
            relax_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();

    let packed_mix = eval_copy_to_points(
        &[&proto_box, &proto_sph, &proto_cyl, &pts],
        &CopyToPointsParams {
            pack_instances: true,
            seed: 99,
            ..Default::default()
        },
    )
    .unwrap();
    packed_mix.validate().unwrap();
    assert_eq!(packed_mix.prototypes.len(), 3);
    let mut used_ids = std::collections::HashSet::new();
    for pi in 0..packed_mix.prim_count() {
        if let polyinvoker_geo::PrimKind::Instance { asset_id } = packed_mix.topology.prim_kind(pi)
        {
            used_ids.insert(asset_id);
        }
    }
    assert_eq!(
        used_ids.len(),
        3,
        "all 3 prototype variants should appear via hash mix"
    );

    // Explicit @variant + @node_name propagation onto merged copies
    let var_col: Vec<i32> = (0..pts.point_count()).map(|i| (i % 3) as i32).collect();
    let nn_col: Vec<String> = var_col.iter().map(|v| format!("variant_{v}")).collect();
    pts.insert_attrib(
        AttributeDomain::Point,
        "variant",
        AttributeColumn::from_i32(var_col),
    )
    .unwrap();
    pts.insert_attrib(
        AttributeDomain::Point,
        "node_name",
        AttributeColumn::from_strings(nn_col),
    )
    .unwrap();

    let merged_mix = eval_copy_to_points(
        &[&proto_box, &proto_sph, &proto_cyl, &pts],
        &CopyToPointsParams {
            pack_instances: false,
            variant_attrib: Some("variant".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    merged_mix.validate().unwrap();
    let prim_nn = merged_mix
        .get_attrib(AttributeDomain::Primitive, "node_name")
        .unwrap()
        .as_strings()
        .unwrap();
    assert!(prim_nn.iter().any(|s| s == "variant_0"));
    assert!(prim_nn.iter().any(|s| s == "variant_1"));
    assert!(prim_nn.iter().any(|s| s == "variant_2"));
}

#[test]
fn expr_spatial_noise_functions_and_scatter_density_relaxation_work() {
    // 1. Built-in spatial noise functions (noise, fbm, worley, curl) + rotate/radians in attrib_expr
    let grid = eval_grid(&GridParams {
        size: [8.0, 8.0],
        rows: 17,
        cols: 17,
        ..Default::default()
    })
    .unwrap();
    let fielded = eval_attrib_expr(
        &grid,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            expr: "@n = noise(@P * 0.7, 13); @f = fbm(@P * 0.6, 4, 13); @w = worley(@P * 0.8, 13); @c = curl(@P * 0.5, 13); @rot = rotate(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), radians(90.0)); @mask = @P.x > 0.5 ? clamp(0.4 + 0.6 * (@f * 0.5 + 0.5), 0.1, 1.0) : 0.0;".to_string(),
            group: None,
        },
    )
    .unwrap();
    let n_vals = fielded
        .get_attrib(AttributeDomain::Point, "n")
        .unwrap()
        .as_f32()
        .unwrap();
    let f_vals = fielded
        .get_attrib(AttributeDomain::Point, "f")
        .unwrap()
        .as_f32()
        .unwrap();
    let w_vals = fielded
        .get_attrib(AttributeDomain::Point, "w")
        .unwrap()
        .as_f32()
        .unwrap();
    let c_vals = fielded
        .get_attrib(AttributeDomain::Point, "c")
        .unwrap()
        .as_vec3()
        .unwrap();
    let rot_vals = fielded
        .get_attrib(AttributeDomain::Point, "rot")
        .unwrap()
        .as_vec3()
        .unwrap();
    assert!(n_vals.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    assert!(n_vals.iter().any(|&v| v > 0.1) && n_vals.iter().any(|&v| v < -0.1));
    assert!(f_vals.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    assert!(w_vals.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!(c_vals.iter().any(|v| v.length() > 0.1));
    // rotate((1,0,0), Y, 90deg) == (0, 0, -1) in right-handed Y-up
    assert!((rot_vals[0] - glam::Vec3::new(0.0, 0.0, -1.0)).length() < 1e-4);

    // Add a Primitive attribute to verify scatter transfers both Point and Primitive custom attributes
    let tagged = eval_attrib_create(
        &fielded,
        &AttribCreateParams {
            domain: AttributeDomain::Primitive,
            name: "zone".to_string(),
            value: LiteralAttrValue::String("canopy".to_string()),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    // 2. Density-aware relaxation MUST keep scattered points strictly inside the positive-density mask (`x > 0`)
    let scattered = eval_scatter(
        &tagged,
        &ScatterParams {
            count: 64,
            seed: 42,
            density_attrib: Some("mask".to_string()),
            relax_iterations: 8,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(scattered.point_count(), 64);
    assert!(
        scattered.positions().iter().all(|p| p.x > 0.0),
        "density-aware scatter relaxation must not drift points into zero-density bald zones"
    );
    let zones = scattered
        .get_attrib(AttributeDomain::Point, "zone")
        .expect("scatter must transfer Primitive attributes onto scattered points")
        .as_strings()
        .unwrap();
    assert!(zones.iter().all(|z| z == "canopy"));
    assert!(scattered.get_attrib(AttributeDomain::Point, "f").is_some());

    // 3. Strict fbm(pos, octaves) validation: 1..=12 accepted, 0 and >12 rejected without silent clamping
    assert!(
        eval_attrib_expr(
            &tagged,
            &AttribExprParams {
                domain: AttributeDomain::Point,
                name: None,
                group: None,
                expr: "@f12 = fbm(@P, 12);".to_string(),
            },
        )
        .is_ok()
    );
    for bad_expr in ["@bad = fbm(@P, 0);", "@bad = fbm(@P, 13);"] {
        assert!(
            eval_attrib_expr(
                &tagged,
                &AttribExprParams {
                    domain: AttributeDomain::Point,
                    name: None,
                    group: None,
                    expr: bad_expr.to_string(),
                },
            )
            .is_err(),
            "expected out-of-range fbm octaves to fail: {bad_expr}"
        );
    }
}

fn assert_watertight_2manifold(geo: &polyinvoker_geo::Geometry, label: &str) {
    geo.validate().unwrap();
    let mut directed = std::collections::HashSet::new();
    let mut undirected = std::collections::HashMap::new();
    let pos = geo.positions();
    let mut signed_vol6 = 0.0f64;
    for pi in 0..geo.prim_count() {
        let pts = geo.topology.prim_points(pi);
        assert!(pts.len() >= 3, "{label}: degenerate polygon");
        let p0 = pos[pts[0] as usize].as_dvec3();
        for k in 1..(pts.len() - 1) {
            let p1 = pos[pts[k] as usize].as_dvec3();
            let p2 = pos[pts[k + 1] as usize].as_dvec3();
            signed_vol6 += p0.dot(p1.cross(p2));
        }
        for k in 0..pts.len() {
            let u = pts[k];
            let v = pts[(k + 1) % pts.len()];
            assert!(
                directed.insert((u, v)),
                "{label}: duplicate directed halfedge ({u}, {v})"
            );
            let key = if u < v { (u, v) } else { (v, u) };
            *undirected.entry(key).or_insert(0u32) += 1;
        }
    }
    assert!(
        undirected.values().all(|&d| d == 2),
        "{label}: expected closed watertight 2-manifold (every edge degree == 2)"
    );
    assert!(
        signed_vol6 > 0.0,
        "{label}: expected positive outward signed volume, got {signed_vol6}"
    );
}

#[test]
fn revolve_solid_hollow_partial_reversed_and_fracture_pipeline_work() {
    // 1. Solid 360° molded classical column (open profile without axis endpoints, caps=true)
    let col_profile = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [0.52, 0.0, 0.0],
            [0.52, 0.14, 0.0],
            [0.42, 0.22, 0.0],
            [0.36, 0.34, 0.0],
            [0.34, 1.40, 0.0],
            [0.30, 2.50, 0.0],
            [0.40, 2.66, 0.0],
            [0.50, 2.78, 0.0],
            [0.50, 2.92, 0.0],
        ],
        ..Default::default()
    })
    .unwrap();
    let col = eval_revolve(
        &col_profile,
        &RevolveParams {
            segments: 24,
            angle_deg: 360.0,
            caps: true,
            thickness: 0.0,
            crease_angle_deg: 35.0,
            material: Some("marble".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&col, "revolve_solid_column");
    assert!(col.get_attrib(AttributeDomain::Vertex, "uv").is_some());
    assert!(col.get_attrib(AttributeDomain::Vertex, "N").is_some());

    // 2. Hollow 360° amphora vessel (thickness > 0) -> strictly watertight + fractures cleanly with Voronoi!
    let vase_profile = eval_curve(&CurveParams {
        mode: CurveMode::CatmullRom,
        samples: 14,
        points: vec![
            [0.0, 0.0, 0.0],
            [0.24, 0.0, 0.0],
            [0.42, 0.36, 0.0],
            [0.30, 0.78, 0.0],
            [0.16, 0.96, 0.0],
            [0.22, 1.12, 0.0],
        ],
        ..Default::default()
    })
    .unwrap();
    let vase = eval_revolve(
        &vase_profile,
        &RevolveParams {
            segments: 20,
            angle_deg: 360.0,
            caps: true,
            thickness: 0.04,
            material: Some("terracotta".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&vase, "revolve_hollow_amphora");

    // Feed hollow revolved vessel straight into voronoi_fracture(ridge) -> watertight pottery shards!
    let seeds = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![[0.2, 0.25, 0.0], [-0.2, 0.65, 0.1], [0.05, 0.95, -0.15]],
        ..Default::default()
    })
    .unwrap();
    let shards = eval_voronoi_fracture(
        &[&vase, &seeds],
        &VoronoiFractureParams {
            roughness_amplitude: 0.015,
            roughness_style: FractureRoughnessStyle::Ridge,
            roughness_detail: 1,
            cut_material: Some("clay_interior".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&shards, "revolve_hollow_amphora_fractured");

    // 3. Partial 180° sweep with caps=true -> strictly watertight wedge!
    let partial = eval_revolve(
        &col_profile,
        &RevolveParams {
            segments: 16,
            angle_deg: 180.0,
            caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&partial, "revolve_partial_180");

    // 4. Top-to-bottom reversed profile still produces outward normals and watertight solid!
    let rev_profile = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![[0.3, 1.0, 0.0], [0.5, 0.5, 0.0], [0.3, 0.0, 0.0]],
        ..Default::default()
    })
    .unwrap();
    let rev_geo = eval_revolve(&rev_profile, &RevolveParams::default()).unwrap();
    assert_watertight_2manifold(&rev_geo, "revolve_reversed_profile");

    // 5. Invalid params rejected strictly
    assert!(
        eval_revolve(
            &col_profile,
            &RevolveParams {
                segments: 2,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_revolve(
            &col_profile,
            &RevolveParams {
                angle_deg: 400.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_revolve(
            &col_profile,
            &RevolveParams {
                thickness: -0.05,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        eval_revolve(
            &col_profile,
            &RevolveParams {
                axis: [0.0, 0.0, 0.0],
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn field_driven_extrude_bevel_sweep_and_copy_to_points_work_cleanly() {
    // 1. Field-driven `extrude` (both individual_faces=true and connected-patch=false)
    let box_grid = eval_box(&BoxParams {
        size: [2.0, 1.0, 2.0],
        center: [0.0, 0.5, 0.0],
        divisions: [2, 1, 2],
    })
    .unwrap();
    let top_grp = eval_group_by_expr(
        &box_grid,
        &GroupByExprParams {
            domain: AttributeDomain::Primitive,
            group_name: "top".to_string(),
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let with_relief = eval_attrib_expr(
        &top_grp,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            group: None,
            expr: "@relief = clamp((@P.x + 1.0) * 0.5, 0.1, 1.0);".to_string(),
        },
    )
    .unwrap();
    let ext_ind = eval_extrude(
        &with_relief,
        &ExtrudeParams {
            group: Some("top".to_string()),
            distance: 0.6,
            distance_attrib: Some("relief".to_string()),
            inset: 0.15,
            inset_attrib: Some("relief".to_string()),
            divisions: 1,
            individual_faces: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&ext_ind, "field_extrude_individual");
    // Right faces (@P.x > 0) extruded significantly taller than left faces (@P.x < 0)
    let left_max_y = ext_ind
        .positions()
        .iter()
        .filter(|p| p.x < -0.1)
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let right_max_y = ext_ind
        .positions()
        .iter()
        .filter(|p| p.x > 0.1)
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        right_max_y - left_max_y > 0.2,
        "expected field-driven height gradient: left={left_max_y}, right={right_max_y}"
    );

    let ext_patch = eval_extrude(
        &with_relief,
        &ExtrudeParams {
            group: Some("top".to_string()),
            distance: 0.5,
            distance_attrib: Some("relief".to_string()),
            divisions: 2,
            individual_faces: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&ext_patch, "field_extrude_connected_patch");

    // 2. Field-driven `bevel` (`width_attrib` modulating edge chamfer + skipping zero-wear edges)
    let wear_box = eval_attrib_expr(
        &eval_box(&BoxParams {
            size: [1.0, 1.0, 1.0],
            center: [0.0, 0.5, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap(),
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            group: None,
            expr: "@wear = step(0.5, @P.y);".to_string(),
        },
    )
    .unwrap();
    let beveled = eval_bevel(
        &wear_box,
        &BevelParams {
            width: 0.14,
            width_attrib: Some("wear".to_string()),
            segments: 2,
            angle_threshold_deg: 35.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&beveled, "field_bevel_wear");
    // Bottom face stays crisp at Y=0 with sharp 0.5 corners, top edges are visibly chamfered inward
    let bottom_pts: Vec<_> = beveled.positions().iter().filter(|p| p.y < 1e-4).collect();
    assert!(
        bottom_pts
            .iter()
            .any(|p| p.x.abs() > 0.495 && p.z.abs() > 0.495),
        "zero-wear bottom corners should stay sharp"
    );
    let top_pts: Vec<_> = beveled.positions().iter().filter(|p| p.y > 0.999).collect();
    assert!(
        top_pts.iter().all(|p| p.x.abs() < 0.40 && p.z.abs() < 0.40),
        "full-wear top cap should be beveled inward"
    );

    // 3. Field-driven `sweep` (`radius_attrib` + `twist_attrib`)
    let line = eval_resample(
        &eval_curve(&CurveParams {
            mode: CurveMode::Polyline,
            points: vec![[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            ..Default::default()
        })
        .unwrap(),
        &ResampleParams {
            segments: Some(12),
            ..Default::default()
        },
    )
    .unwrap();
    let line_fields = eval_attrib_expr(
        &line,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            group: None,
            expr: "@thick = 0.4 + 1.2 * @curveu; @tw = sin(@curveu * 3.14159);".to_string(),
        },
    )
    .unwrap();
    let swept = eval_sweep(
        &line_fields,
        None,
        &SweepParams {
            radius: 0.12,
            radius_attrib: Some("thick".to_string()),
            sides: 8,
            twist_deg: 120.0,
            twist_attrib: Some("tw".to_string()),
            caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&swept, "field_sweep_radius_twist");
    let r_bot = swept
        .positions()
        .iter()
        .filter(|p| p.y < 0.05)
        .map(|p| (p.x * p.x + p.z * p.z).sqrt())
        .fold(0.0f32, f32::max);
    let r_top = swept
        .positions()
        .iter()
        .filter(|p| p.y > 1.95)
        .map(|p| (p.x * p.x + p.z * p.z).sqrt())
        .fold(0.0f32, f32::max);
    assert!(
        r_top > r_bot * 2.5,
        "expected radius_attrib taper: r_bot={r_bot}, r_top={r_top}"
    );

    // 4. Field-driven `copy_to_points` (`scale_attrib` + `color_attrib` on packed & expanded)
    let proto = eval_box(&BoxParams {
        size: [0.2, 0.2, 0.2],
        center: [0.0, 0.1, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let mut targets = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ..Default::default()
    })
    .unwrap();
    targets
        .insert_attrib(
            AttributeDomain::Point,
            "moss_s",
            AttributeColumn::from_f32(vec![0.5, 2.0]),
        )
        .unwrap();
    targets
        .insert_attrib(
            AttributeDomain::Point,
            "moss_cd",
            AttributeColumn::from_vec3(vec![
                glam::Vec3::new(0.2, 0.8, 0.2),
                glam::Vec3::new(0.8, 0.3, 0.1),
            ]),
        )
        .unwrap();

    let packed = eval_copy_to_points(
        &[&proto, &targets],
        &CopyToPointsParams {
            pack_instances: true,
            scale_attrib: Some("moss_s".to_string()),
            color_attrib: Some("moss_cd".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let tints = packed
        .get_attrib(AttributeDomain::Point, "instance_tint")
        .and_then(AttributeColumn::as_vec4)
        .expect("packed instances must carry instance_tint");
    assert_eq!(tints.len(), 2);
    assert!((tints[0].y - 0.8).abs() < 1e-5);
    assert!((tints[1].x - 0.8).abs() < 1e-5);
    let pscales = packed
        .get_attrib(AttributeDomain::Point, "pscale")
        .and_then(AttributeColumn::as_f32)
        .unwrap();
    assert!((pscales[0] - 0.5).abs() < 1e-5);
    assert!((pscales[1] - 2.0).abs() < 1e-5);

    let expanded = eval_copy_to_points(
        &[&proto, &targets],
        &CopyToPointsParams {
            pack_instances: false,
            scale_attrib: Some("moss_s".to_string()),
            color_attrib: Some("moss_cd".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let cd = expanded
        .get_attrib(AttributeDomain::Point, "Cd")
        .and_then(AttributeColumn::as_vec3)
        .expect("expanded copies must receive tinted Cd");
    assert!(cd.iter().any(|c| (c.y - 0.8).abs() < 1e-4));
    assert!(cd.iter().any(|c| (c.x - 0.8).abs() < 1e-4));
}

#[test]
fn attrib_falloff_semantic_mesh_curve_point_and_group_modes_work() {
    use polyinvoker_ops::{AttribFalloffParams, FalloffBlendMode, eval_attrib_falloff};

    // Subdivided door/step slab so localized semantic falloff is resolved cleanly across vertices
    let door = eval_box(&BoxParams {
        size: [2.0, 2.4, 0.2],
        center: [0.0, 1.2, 0.0],
        divisions: [10, 12, 1],
    })
    .unwrap();
    // Base 80% uniform wear = 0.25 everywhere
    let door_base = eval_attrib_create(
        &door,
        &AttribCreateParams {
            domain: AttributeDomain::Point,
            name: "wear_mask".to_string(),
            value: LiteralAttrValue::F32(0.25),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();

    // 1. Mesh source (`door_handle` at x = 0.72, y = 1.05) -> `mode = "add"` boosts wear near handle only!
    let handle = eval_sphere(&SphereParams {
        radius: 0.08,
        center: [0.72, 1.05, 0.12],
        ..Default::default()
    })
    .unwrap();
    let door_worn = eval_attrib_falloff(
        &[&door_base, &handle],
        &AttribFalloffParams {
            name: "wear_mask".to_string(),
            mode: FalloffBlendMode::Add,
            inner_radius: 0.04,
            radius: 0.45,
            strength: 0.75,
            noise_amplitude: 0.20,
            noise_frequency: 4.0,
            distance_attrib: Some("handle_dist".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    let wear = door_worn
        .get_attrib(AttributeDomain::Point, "wear_mask")
        .unwrap()
        .as_f32()
        .unwrap();
    let dists = door_worn
        .get_attrib(AttributeDomain::Point, "handle_dist")
        .unwrap()
        .as_f32()
        .unwrap();
    for (i, p) in door_worn.positions().iter().enumerate() {
        if (p.x - 0.72).abs() < 0.08 && (p.y - 1.05).abs() < 0.08 && p.z > 0.05 {
            assert!(
                wear[i] > 0.85 && dists[i] < 0.15,
                "near handle should receive strong additive wear: wear={}, dist={}",
                wear[i],
                dists[i]
            );
        } else if p.y > 2.2 && p.x < -0.5 {
            assert!(
                (wear[i] - 0.25).abs() < 1e-5,
                "far upper corner should remain at base 0.25 wear, got {}",
                wear[i]
            );
        }
    }

    // 2. Curve source (`walk_path` centerline) -> `mode = "subtract"` scrubs moss off the central tread!
    let floor = eval_attrib_create(
        &eval_grid(&GridParams {
            size: [3.0, 3.0],
            rows: 13,
            cols: 13,
            ..Default::default()
        })
        .unwrap(),
        &AttribCreateParams {
            domain: AttributeDomain::Point,
            name: "moss_mask".to_string(),
            value: LiteralAttrValue::F32(0.85),
            attr_type: None,
            group: None,
        },
    )
    .unwrap();
    let walk_path = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![[0.0, 0.0, -1.5], [0.0, 0.0, 1.5]],
        ..Default::default()
    })
    .unwrap();
    let floor_scrubbed = eval_attrib_falloff(
        &[&floor, &walk_path],
        &AttribFalloffParams {
            name: "moss_mask".to_string(),
            mode: FalloffBlendMode::Subtract,
            inner_radius: 0.20,
            radius: 0.70,
            strength: 0.90,
            ..Default::default()
        },
    )
    .unwrap();
    let moss = floor_scrubbed
        .get_attrib(AttributeDomain::Point, "moss_mask")
        .unwrap()
        .as_f32()
        .unwrap();
    for (i, p) in floor_scrubbed.positions().iter().enumerate() {
        if p.x.abs() < 0.05 {
            assert!(
                moss[i] < 0.05,
                "center footpath moss must be scrubbed away, got {}",
                moss[i]
            );
        } else if p.x.abs() > 1.2 {
            assert!(
                (moss[i] - 0.85).abs() < 1e-5,
                "outer corner moss must remain intact, got {}",
                moss[i]
            );
        }
    }

    // 3. Single-input `source_group` falloff (e.g. distance from `clip_cut` faces)
    let clipped = eval_clip(
        &door,
        &polyinvoker_ops::ClipParams {
            origin: [0.0, 1.8, 0.0],
            normal: [0.0, 1.0, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    let cut_falloff = eval_attrib_falloff(
        &[&clipped],
        &AttribFalloffParams {
            name: "cut_prox".to_string(),
            source_group: Some("clip_cut".to_string()),
            radius: 0.4,
            ..Default::default()
        },
    )
    .unwrap();
    let cp = cut_falloff
        .get_attrib(AttributeDomain::Point, "cut_prox")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(cp.iter().any(|&v| v > 0.95) && cp.contains(&0.0));

    // 4. Strict parameter validation
    assert!(
        eval_attrib_falloff(
            &[&door],
            &AttribFalloffParams::default() // missing source_group on 1-input call
        )
        .is_err()
    );
    assert!(
        eval_attrib_falloff(
            &[&door, &handle],
            &AttribFalloffParams {
                inner_radius: 0.6,
                radius: 0.4,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn copy_to_points_zero_points_early_returns_even_with_attrib_params() {
    use polyinvoker_geo::Geometry;

    let proto_a = eval_box(&BoxParams::default()).unwrap();
    let proto_b = eval_sphere(&SphereParams {
        subdivisions: 1,
        ..Default::default()
    })
    .unwrap();
    let empty_target = Geometry::new();
    let zero_scatter = eval_scatter(
        &proto_a,
        &ScatterParams {
            count: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(zero_scatter.point_count(), 0);

    for pack_instances in [false, true] {
        let params = CopyToPointsParams {
            scale_attrib: Some("moss_scale".to_string()),
            color_attrib: Some("moss_tint".to_string()),
            variant_attrib: Some("leaf_variant".to_string()),
            group: Some("nonexistent_group".to_string()),
            pack_instances,
            ..Default::default()
        };
        let res_single = eval_copy_to_points(&[&proto_a, &empty_target], &params).unwrap();
        assert_eq!(res_single.point_count(), 0);
        assert_eq!(res_single.prim_count(), 0);

        let res_multi = eval_copy_to_points(&[&proto_a, &proto_b, &zero_scatter], &params).unwrap();
        assert_eq!(res_multi.point_count(), 0);
        assert_eq!(res_multi.prim_count(), 0);
    }
}
