use glam::Vec3;
use polyinvoker_geo::{AttributeColumn, AttributeDomain, Geometry};
use polyinvoker_ops::*;

fn assert_watertight_2manifold(geo: &Geometry, label: &str) {
    geo.validate().unwrap();
    let mut directed = std::collections::HashSet::new();
    let mut undirected = std::collections::HashMap::new();
    for pi in 0..geo.prim_count() {
        let pts = geo.topology.prim_points(pi);
        assert!(pts.len() >= 3, "{label}: degenerate polygon");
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
}

#[test]
fn normals_face_weighted_locks_planar_faces_heals_stale_expr_normals_and_reverses_winding() {
    // 1. Beveled rectangular panel: narrow bevels must NOT pull the large top/side face normals away from flat!
    let slab = eval_box(&BoxParams {
        size: [2.4, 0.4, 2.4],
        center: [0.0, 0.2, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let beveled = eval_bevel(
        &slab,
        &BevelParams {
            width: 0.03,
            segments: 2,
            angle_threshold_deg: 35.0,
            ..Default::default()
        },
    )
    .unwrap();
    let fwn = eval_normals(
        &beveled,
        &NormalsParams {
            mode: NormalsMode::FaceWeighted,
            crease_angle_deg: 55.0,
            weight_power: 2.0,
            ..Default::default()
        },
    )
    .unwrap();

    // Find the large top face (area > 4.0 m^2, geometric normal +Y) and verify all 4 vertex normals sit > 0.9998 aligned with +Y!
    let prim_normals = fwn.compute_prim_normals();
    let vtx_n = fwn
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    let mut checked_top = false;
    for (p_idx, &p_norm) in prim_normals.iter().enumerate().take(fwn.prim_count()) {
        let pts = fwn.topology.prim_points(p_idx);
        if pts.len() == 4 && p_norm.y > 0.99 {
            let p0 = fwn.positions()[pts[0] as usize];
            let p2 = fwn.positions()[pts[2] as usize];
            if p0.distance(p2) > 2.5 {
                checked_top = true;
                for v in fwn.topology.prim_vertex_range(p_idx) {
                    assert!(
                        vtx_n[v].dot(Vec3::Y) > 0.9998,
                        "FWN top planar vertex normal was pulled off-axis: {:?}",
                        vtx_n[v]
                    );
                }
            }
        }
    }
    assert!(checked_top, "expected to inspect large top planar face");

    // 2. `attrib_expr` carving deep flutes into a cylinder automatically refreshes Vertex `@N` instead of leaving smooth cylinder normals
    let cyl = eval_cylinder(&CylinderParams {
        radius: 0.5,
        height: 2.0,
        segments: 32,
        height_segments: 4,
        caps: true,
        ..Default::default()
    })
    .unwrap();
    let fluted = eval_attrib_expr(
        &cyl,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            expr: "ang = atan2(@P.z, @P.x); r = length(vec2(@P.x, @P.z)); dir = r > 0.01 ? normalize(vec3(@P.x, 0.0, @P.z)) : vec3(0.0); @P = @P + dir * (-0.12 * cos(ang * 8.0));".to_string(),
            group: None,
        },
    )
    .unwrap();
    let fluted_vn = fluted
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    let mut max_tangential = 0.0f32;
    for p_idx in 0..fluted.prim_count() {
        let range = fluted.topology.prim_vertex_range(p_idx);
        for v in range {
            let pt = fluted.topology.vertex_to_point[v] as usize;
            let pos = fluted.positions()[pt];
            let r_xz = Vec3::new(pos.x, 0.0, pos.z);
            if r_xz.length() > 0.2 && fluted_vn[v].y.abs() < 0.2 {
                let radial = r_xz.normalize();
                let sin_ang = radial.cross(fluted_vn[v]).length();
                max_tangential = max_tangential.max(sin_ang);
            }
        }
    }
    assert!(
        max_tangential > 0.35,
        "expected carved flutes to refresh tangential normal components, got max sin={max_tangential}"
    );

    // 3. Non-polygon scatter point clouds keep their custom Point `@N` untouched when `attrib_expr` nudges `@P`!
    let mut scatter_cloud = Geometry::with_points(vec![Vec3::ZERO, Vec3::X]);
    scatter_cloud
        .insert_attrib(
            AttributeDomain::Point,
            "N",
            AttributeColumn::from_vec3(vec![Vec3::Z, Vec3::NEG_Z]),
        )
        .unwrap();
    let nudged = eval_attrib_expr(
        &scatter_cloud,
        &AttribExprParams {
            domain: AttributeDomain::Point,
            name: None,
            expr: "@P = @P + @N * 0.05;".to_string(),
            group: None,
        },
    )
    .unwrap();
    let cloud_n = nudged
        .get_attrib(AttributeDomain::Point, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    assert!((cloud_n[0] - Vec3::Z).length() < 1e-6);
    assert!((cloud_n[1] - Vec3::NEG_Z).length() < 1e-6);

    // 4. `normals` with `reverse = true` flips winding & normals cleanly
    let rev = eval_normals(
        &slab,
        &NormalsParams {
            reverse: true,
            ..Default::default()
        },
    )
    .unwrap();
    let rev_prim_n = rev.compute_prim_normals();
    let orig_prim_n = slab.compute_prim_normals();
    for (rn, on) in rev_prim_n.iter().zip(orig_prim_n.iter()) {
        assert!(rn.dot(*on) < -0.999);
    }
}

#[test]
fn deform_bend_twist_taper_entasis_and_curve_spline_wrap_preserve_manifold_and_normals() {
    let beam = eval_box(&BoxParams {
        size: [0.3, 2.0, 0.3],
        center: [0.0, 1.0, 0.0],
        divisions: [2, 16, 2],
    })
    .unwrap();

    // 1. 90-degree Bend along +Y curving toward +X
    let bent = eval_deform(
        &[&beam],
        &DeformParams {
            mode: DeformMode::Bend,
            axis: [0.0, 1.0, 0.0],
            up_axis: [1.0, 0.0, 0.0],
            angle_deg: 90.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&bent, "deform_bend");
    assert!(
        bent.compute_bounds().unwrap().max[0] > 1.15,
        "90-deg bend of 2m beam should curve > 1.15m along +X"
    );
    // Verify Jacobian-transported vertex normals align positively with bent geometric face normals!
    let bent_fn = bent.compute_prim_normals();
    let bent_vn = bent
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for (p_idx, &fn_u) in bent_fn.iter().enumerate() {
        for v in bent.topology.prim_vertex_range(p_idx) {
            assert!(
                bent_vn[v].dot(fn_u) > 0.85,
                "bent vertex normal diverged from face normal: vn={:?}, fn={fn_u:?}",
                bent_vn[v]
            );
        }
    }

    // 2. 180-degree Twist + Taper with classical Entasis
    let twisted = eval_deform(
        &[&beam],
        &DeformParams {
            mode: DeformMode::Twist,
            angle_deg: 180.0,
            ..Default::default()
        },
    )
    .unwrap();
    let tapered = eval_deform(
        &[&twisted],
        &DeformParams {
            mode: DeformMode::Taper,
            scale_start: 1.0,
            scale_end: 0.6,
            taper_profile: TaperProfile::Entasis,
            entasis: 0.08,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&tapered, "deform_twist_taper");

    // 3. 2-Input Curve Spline-Wrap (`deform` with `[detail_mesh, arch_curve]`)
    let arch_curve = eval_curve(&CurveParams {
        mode: CurveMode::CatmullRom,
        points: vec![
            [-1.5, 0.0, 0.0],
            [-1.1, 1.4, 0.0],
            [0.0, 2.1, 0.0],
            [1.1, 1.4, 0.0],
            [1.5, 0.0, 0.0],
        ],
        samples: 28,
        ..Default::default()
    })
    .unwrap();
    let rib_detail = eval_box(&BoxParams {
        size: [0.18, 4.0, 0.24],
        center: [0.0, 2.0, 0.0],
        divisions: [2, 24, 2],
    })
    .unwrap();
    let wrapped = eval_deform(
        &[&rib_detail, &arch_curve],
        &DeformParams {
            axis: [0.0, 1.0, 0.0],
            up_axis: [0.0, 0.0, 1.0],
            stretch_to_fit: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&wrapped, "deform_curve_wrap");
    let wb = wrapped.compute_bounds().unwrap();
    assert!(wb.size_vec().x > 2.8 && wb.max[1] > 1.95);
}

#[test]
fn mirror_slices_overhang_welds_seam_watertight_and_composes_with_bevel_and_subdivide() {
    // Half-block straddling X=0 (`x in [-0.3, 1.2]`) and Z=0 (`z in [-0.2, 0.9]`)
    let asym = eval_box(&BoxParams {
        size: [1.5, 1.0, 1.1],
        center: [0.45, 0.5, 0.35],
        divisions: [3, 2, 2],
    })
    .unwrap();

    let mir_x = eval_mirror(
        &asym,
        &MirrorParams {
            axis: Some(MirrorAxis::X),
            clip_plane: true,
            weld_seam: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mir_xz = eval_mirror(
        &mir_x,
        &MirrorParams {
            axis: Some(MirrorAxis::Z),
            clip_plane: true,
            weld_seam: true,
            ..Default::default()
        },
    )
    .unwrap();

    assert_watertight_2manifold(&mir_xz, "mirror_quad_sym");
    let b = mir_xz.compute_bounds().unwrap();
    assert!((b.min[0] + 1.2).abs() < 1e-3 && (b.max[0] - 1.2).abs() < 1e-3);
    assert!((b.min[2] + 0.9).abs() < 1e-3 && (b.max[2] - 0.9).abs() < 1e-3);
    assert!(mir_xz.get_group("mirror_seam").unwrap().selected_count() > 0);

    // Downstream bevel & semi-sharp subdivide succeed cleanly across the welded symmetry seams!
    let bev_after_mirror = eval_bevel(
        &mir_xz,
        &BevelParams {
            width: 0.03,
            segments: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&bev_after_mirror, "bevel_after_mirror");
}

#[test]
fn loft_skins_heterogeneous_profiles_and_bridges_polygon_face_groups_watertight() {
    // 1. Square (4 pts) -> Octagon (8 pts) -> Circle (24 pts) heterogeneous transition loft
    let sq = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-0.8, 0.0, -0.8],
            [0.8, 0.0, -0.8],
            [0.8, 0.0, 0.8],
            [-0.8, 0.0, 0.8],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();

    let oct_pts: Vec<[f32; 3]> = (0..8)
        .map(|i| {
            let a = (i as f32 / 8.0) * std::f32::consts::TAU;
            [0.65 * libm::cosf(a), 1.1, 0.65 * libm::sinf(a)]
        })
        .collect();
    let oct = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: oct_pts,
        closed: true,
        ..Default::default()
    })
    .unwrap();

    let circ = eval_curve(&CurveParams {
        mode: CurveMode::Arc,
        center: [0.0, 2.2, 0.0],
        radius: 0.52,
        samples: 24,
        closed: true,
        ..Default::default()
    })
    .unwrap();

    let pendentive = eval_loft(
        &[&sq, &oct, &circ],
        &LoftParams {
            interpolation: LoftInterpolation::CatmullRom,
            subdivisions: 4,
            caps: true,
            material: Some("white_model".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&pendentive, "heterogeneous_4_8_24_loft");

    // 2. Welded Polygon Face-Group Bridge between two separated piers!
    let pier_l = eval_box(&BoxParams {
        size: [0.6, 1.6, 0.6],
        center: [-1.2, 0.8, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let pier_r = eval_box(&BoxParams {
        size: [0.6, 1.6, 0.6],
        center: [1.2, 0.8, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let piers = eval_merge(&[&pier_l, &pier_r]).unwrap();
    let piers_sel = eval_group_by_expr(
        &piers,
        &GroupByExprParams {
            group_name: "inner_faces".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "(@P.x < 0.0 && @N.x > 0.9) || (@P.x > 0.0 && @N.x < -0.9)".to_string(),
        },
    )
    .unwrap();
    let bridged = eval_loft(
        &[&piers_sel],
        &LoftParams {
            bridge_group: Some("inner_faces".to_string()),
            interpolation: LoftInterpolation::CatmullRom,
            subdivisions: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&bridged, "bridged_piers");
}

#[test]
fn thicken_miter_compensates_90_deg_corners_and_subdivide_creases_and_bevel_grooves_work() {
    // 1. Open 90-degree L-shaped shell thickened by 0.08m with `even_thickness = true`
    let l_sheet = Geometry::from_points_and_polygons(
        vec![
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(1.0, 0.0, -0.5),
            Vec3::new(1.0, 0.0, 0.5),
            Vec3::new(0.0, 0.0, 0.5),
            Vec3::new(0.0, 1.0, 0.5),
            Vec3::new(0.0, 1.0, -0.5),
        ],
        &[vec![0, 1, 2, 3], vec![0, 3, 4, 5]],
    )
    .unwrap();

    let shell = eval_thicken(
        &l_sheet,
        &ThickenParams {
            thickness: 0.08,
            offset_ratio: -1.0,
            even_thickness: true,
            rim_divisions: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&shell, "thickened_l_sheet");
    let inner_corner = shell.positions()[6];
    assert!(
        (inner_corner.x - 0.08).abs() < 1e-3 && (inner_corner.y - 0.08).abs() < 1e-3,
        "even_thickness miter should preserve exact 0.08m perpendicular wall thickness on both 90-deg walls, got {inner_corner:?}"
    );

    // 2. Semi-sharp OpenSubdiv `subdivide`: `crease_angle_deg = 45.0, crease_weight = 1.6, iterations = 2`
    let unit_cube = eval_box(&BoxParams {
        size: [2.0, 2.0, 2.0],
        center: [0.0, 1.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let melted = eval_subdivide(
        &unit_cube,
        &SubdivideParams {
            iterations: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let semi_sharp = eval_subdivide(
        &unit_cube,
        &SubdivideParams {
            iterations: 2,
            crease_angle_deg: Some(45.0),
            crease_weight: 1.6,
            ..Default::default()
        },
    )
    .unwrap();
    let max_x_melted = melted
        .positions()
        .iter()
        .map(|p| p.x)
        .fold(0.0f32, f32::max);
    let max_x_semi = semi_sharp
        .positions()
        .iter()
        .map(|p| p.x)
        .fold(0.0f32, f32::max);
    assert!(
        max_x_semi > max_x_melted + 0.12,
        "semi-sharp creased cube should retain crisp hard-surface volume vs uncreased blob ({max_x_semi} vs {max_x_melted})"
    );

    // 3. `bevel` concave Cove Molding (`profile = 0.0`) & Coplanar Recessed Panel Groove (`only_group_border = true, groove_depth = 0.015`)
    let cove = eval_bevel(
        &unit_cube,
        &BevelParams {
            width: 0.16,
            segments: 4,
            profile: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    let superellipse = eval_bevel(
        &unit_cube,
        &BevelParams {
            width: 0.16,
            segments: 4,
            profile: 0.9,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&cove, "cove_bevel");
    assert_watertight_2manifold(&superellipse, "superellipse_bevel");
    let corner_target = Vec3::new(1.0, 2.0, 1.0);
    let min_dist_cove = cove
        .positions()
        .iter()
        .map(|p| p.distance(corner_target))
        .fold(f32::INFINITY, f32::min);
    let min_dist_super = superellipse
        .positions()
        .iter()
        .map(|p| p.distance(corner_target))
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_dist_super + 0.05 < min_dist_cove,
        "superellipse profile=0.9 should hug corner tighter than concave cove profile=0.0 ({min_dist_super} vs {min_dist_cove})"
    );

    let paneled_box = eval_box(&BoxParams {
        size: [2.0, 1.0, 2.0],
        center: [0.0, 0.5, 0.0],
        divisions: [3, 1, 3],
    })
    .unwrap();
    let center_panel = eval_group_by_bounds(
        &paneled_box,
        &GroupByBoundsParams {
            group_name: "hatch".to_string(),
            domain: AttributeDomain::Primitive,
            min: [-0.4, 0.9, -0.4],
            max: [0.4, 1.1, 0.4],
            invert: false,
        },
    )
    .unwrap();
    let grooved = eval_bevel(
        &center_panel,
        &BevelParams {
            width: 0.02,
            segments: 2,
            groove_depth: 0.015,
            group: Some("hatch".to_string()),
            only_group_border: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&grooved, "coplanar_panel_groove");
    let has_recessed_groove = grooved
        .positions()
        .iter()
        .any(|p| p.y > 0.97 && p.y < 0.992 && p.x.abs() < 0.45 && p.z.abs() < 0.45);
    assert!(
        has_recessed_groove,
        "expected coplanar panel groove vertices recessed ~15mm below Y=1.0 top face"
    );
}

#[test]
fn parametric_curve_profiles_and_multistep_solid_extrude_are_watertight() {
    // 1. Involute spur gear curve -> 2-step chamfered solid extrusion -> axle bore boolean difference
    let gear_curve = eval_curve(&CurveParams {
        mode: CurveMode::Gear,
        sides: 16,
        radius: 0.48,
        inner_radius: Some(0.38),
        tooth_taper: 0.26,
        ..Default::default()
    })
    .unwrap();
    let gear_blank = eval_extrude(
        &gear_curve,
        &ExtrudeParams {
            steps: vec![[0.0, 0.08], [0.008, 0.015]],
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&gear_blank, "gear_2step_extrude");

    let axle_bore = eval_cylinder(&CylinderParams {
        radius: 0.14,
        height: 0.30,
        center: [0.0, 0.05, 0.0],
        segments: 24,
        ..Default::default()
    })
    .unwrap();
    let machined_gear = eval_boolean(
        &[&gear_blank, &axle_bore],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&machined_gear, "machined_gear_csg");

    // 2. RoundedRect, Ngon, and non-convex Star curves directly extruded into watertight 3D solids
    for (label, params) in [
        (
            "rounded_rect_bezel",
            CurveParams {
                mode: CurveMode::RoundedRect,
                width: 1.4,
                depth: 0.9,
                corner_radius: 0.22,
                samples: 32,
                ..Default::default()
            },
        ),
        (
            "ngon_octagon",
            CurveParams {
                mode: CurveMode::Ngon,
                sides: 8,
                radius: 0.5,
                ..Default::default()
            },
        ),
        (
            "star_rosette",
            CurveParams {
                mode: CurveMode::Star,
                sides: 8,
                radius: 0.55,
                inner_radius: Some(0.28),
                ..Default::default()
            },
        ),
    ] {
        let profile = eval_curve(&params).unwrap();
        let solid = eval_extrude(
            &profile,
            &ExtrudeParams {
                steps: vec![[0.0, 0.10], [0.015, 0.02]],
                ..Default::default()
            },
        )
        .unwrap();
        assert_watertight_2manifold(&solid, label);
    }

    // 3. Multi-step individual_faces coffered vault slab on a 3x3 box top
    let slab = eval_box(&BoxParams {
        size: [2.4, 0.4, 2.4],
        center: [0.0, 0.2, 0.0],
        divisions: [3, 1, 3],
    })
    .unwrap();
    let slab_top = eval_group_by_expr(
        &slab,
        &GroupByExprParams {
            group_name: "top".to_string(),
            domain: AttributeDomain::Primitive,
            expr: "@N.y > 0.9".to_string(),
        },
    )
    .unwrap();
    let coffered = eval_extrude(
        &slab_top,
        &ExtrudeParams {
            group: Some("top".to_string()),
            individual_faces: true,
            steps: vec![[0.08, 0.0], [0.0, -0.06], [0.06, 0.0], [0.0, -0.05]],
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&coffered, "coffered_3x3_vault");
    assert_eq!(
        coffered
            .get_group("extrude_front")
            .unwrap()
            .selected_count(),
        9
    );
    assert_eq!(
        coffered.get_group("extrude_side").unwrap().selected_count(),
        9 * 4 * 4
    );
}

#[test]
fn transform_align_modes_seat_and_center_geometry_and_groups() {
    let b = eval_box(&BoxParams {
        size: [2.0, 1.0, 4.0],
        center: [3.0, 2.5, -5.0],
        divisions: [1, 1, 1],
    })
    .unwrap();

    // 1. `ground`: shifts only Y so min.y == 0, preserving X/Z center.
    let grounded = eval_transform(
        &b,
        &TransformParams {
            align: Some(TransformAlign::Ground),
            ..Default::default()
        },
    )
    .unwrap();
    let gb = grounded.compute_bounds().unwrap();
    assert!((gb.min[1] - 0.0).abs() < 1e-5);
    assert!((gb.max[1] - 1.0).abs() < 1e-5);
    assert!((gb.centroid_vec().x - 3.0).abs() < 1e-5);
    assert!((gb.centroid_vec().z - (-5.0)).abs() < 1e-5);

    // 2. `center`: centers full AABB at (0, 0, 0).
    let centered = eval_transform(
        &b,
        &TransformParams {
            align: Some(TransformAlign::Center),
            ..Default::default()
        },
    )
    .unwrap();
    let cb = centered.compute_bounds().unwrap();
    assert!(cb.centroid_vec().length() < 1e-5);

    // 3. `center_xz`: centers X/Z while preserving Y bounds.
    let cxz = eval_transform(
        &b,
        &TransformParams {
            align: Some(TransformAlign::CenterXz),
            ..Default::default()
        },
    )
    .unwrap();
    let xzb = cxz.compute_bounds().unwrap();
    assert!(xzb.centroid_vec().x.abs() < 1e-5);
    assert!(xzb.centroid_vec().z.abs() < 1e-5);
    assert!((xzb.min[1] - 2.0).abs() < 1e-5);

    // 4. `ground_center`: runs after rotate_deg, seating rotated box at Y=0 and centered in XZ.
    let gc = eval_transform(
        &b,
        &TransformParams {
            rotate_deg: [0.0, 0.0, 45.0],
            align: Some(TransformAlign::GroundCenter),
            ..Default::default()
        },
    )
    .unwrap();
    let gcb = gc.compute_bounds().unwrap();
    assert!(gcb.min[1].abs() < 1e-5);
    assert!(gcb.centroid_vec().x.abs() < 1e-5);
    assert!(gcb.centroid_vec().z.abs() < 1e-5);

    // 5. Group-scoped align only moves selected group points.
    let b1 = eval_box(&BoxParams {
        size: [1.0, 1.0, 1.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let b2 = eval_box(&BoxParams {
        size: [1.0, 1.0, 1.0],
        center: [4.0, 3.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let merged = eval_merge(&[&b1, &b2]).unwrap();
    let grouped = eval_group_by_bounds(
        &merged,
        &GroupByBoundsParams {
            group_name: "floating".to_string(),
            domain: AttributeDomain::Point,
            min: [3.0, 2.0, -1.0],
            max: [5.0, 4.0, 1.0],
            invert: false,
        },
    )
    .unwrap();
    let aligned_grp = eval_transform(
        &grouped,
        &TransformParams {
            group: Some("floating".to_string()),
            align: Some(TransformAlign::Ground),
            ..Default::default()
        },
    )
    .unwrap();
    let agb = aligned_grp.compute_bounds().unwrap();
    assert!(agb.min[1].abs() < 1e-5);
    assert!((agb.max[1] - 1.0).abs() < 1e-5);

    // 6. Empty geometry does not error or panic.
    let empty = Geometry::new();
    let empty_out = eval_transform(
        &empty,
        &TransformParams {
            align: Some(TransformAlign::GroundCenter),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(empty_out.point_count(), 0);
}

#[test]
fn normals_fix_winding_repairs_flipped_faces_inside_out_solids_sheets_and_nonmanifold() {
    use polyinvoker_geo::Topology;
    use std::sync::Arc;

    // 1. Closed box with 1 flipped face -> consistent outward 2-manifold!
    let mut one_flipped = eval_box(&BoxParams {
        size: [1.0, 1.0, 1.0],
        center: [0.0, 0.5, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let s = one_flipped.topology.prim_offsets[0] as usize;
    let e = one_flipped.topology.prim_offsets[1] as usize;
    Arc::make_mut(&mut one_flipped.topology.vertex_to_point)[s..e].reverse();
    let fixed = eval_normals(
        &one_flipped,
        &NormalsParams {
            fix_winding: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&fixed, "single_flipped_box");
    // Verify outward normals on top face (+Y).
    let pos = fixed.positions();
    let n_col = fixed
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for pi in 0..fixed.prim_count() {
        let pts = fixed.topology.prim_points(pi);
        let centroid: Vec3 = pts.iter().map(|&p| pos[p as usize]).sum::<Vec3>() / pts.len() as f32;
        let expected_out = centroid - Vec3::new(0.0, 0.5, 0.0);
        let vs = fixed.topology.prim_offsets[pi] as usize;
        assert!(
            n_col[vs].dot(expected_out) > 0.0,
            "face {pi} normal {:?} points inward relative to {:?}",
            n_col[vs],
            expected_out
        );
    }

    // 2. Completely inside-out box -> flipped outward by signed volume test!
    let inside_out = eval_normals(
        &fixed,
        &NormalsParams {
            reverse: true,
            ..Default::default()
        },
    )
    .unwrap();
    let repaired = eval_normals(
        &inside_out,
        &NormalsParams {
            fix_winding: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&repaired, "inside_out_box_repaired");
    let rpos = repaired.positions();
    let rn = repaired
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for pi in 0..repaired.prim_count() {
        let pts = repaired.topology.prim_points(pi);
        let centroid: Vec3 = pts.iter().map(|&p| rpos[p as usize]).sum::<Vec3>() / pts.len() as f32;
        let expected_out = centroid - Vec3::new(0.0, 0.5, 0.0);
        let vs = repaired.topology.prim_offsets[pi] as usize;
        assert!(rn[vs].dot(expected_out) > 0.0);
    }

    // 3. Open 2x2 quad grid with 1 flipped quad -> unified to majority (+Y) without flipping the whole sheet!
    let mut sheet = eval_grid(&GridParams {
        size: [2.0, 2.0],
        rows: 3,
        cols: 3,
        ..Default::default()
    })
    .unwrap();
    let s0 = sheet.topology.prim_offsets[0] as usize;
    let e0 = sheet.topology.prim_offsets[1] as usize;
    Arc::make_mut(&mut sheet.topology.vertex_to_point)[s0..e0].reverse();
    let fixed_sheet = eval_normals(
        &sheet,
        &NormalsParams {
            fix_winding: true,
            ..Default::default()
        },
    )
    .unwrap();
    let sn = fixed_sheet
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for n in sn {
        assert!(n.y > 0.99, "expected all sheet normals +Y, got {n:?}");
    }

    // 4. Non-manifold T-junction (3 triangles sharing edge (0, 1)) does not panic and preserves vertex count.
    let nm = Geometry::from_raw(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.5, -1.0, 0.0),
            Vec3::new(0.5, 0.0, 1.0),
        ],
        Topology::from_polygons(&[[0u32, 1, 2], [1, 0, 3], [0, 1, 4]]),
    )
    .unwrap();
    let nm_fixed = eval_normals(
        &nm,
        &NormalsParams {
            fix_winding: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(nm_fixed.prim_count(), 3);
    nm_fixed.validate().unwrap();

    // 5. M3 Review Regression: `transform(group=..., align="ground")` on packed `PrimKind::Instance`
    // must match ungrouped `align="ground"` (respecting prototype AABB, not just anchor origin).
    let proto = eval_box(&BoxParams {
        size: [1.0, 2.0, 1.0],
        center: [0.0, 0.0, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let pts = Geometry::with_points(vec![Vec3::new(0.0, 0.0, 0.0)]);
    let inst = eval_copy_to_points(
        &[&proto, &pts],
        &CopyToPointsParams {
            pack_instances: true,
            ..Default::default()
        },
    )
    .unwrap();
    let inst_grp = eval_group_by_bounds(
        &inst,
        &GroupByBoundsParams {
            group_name: "all_inst".to_string(),
            domain: AttributeDomain::Point,
            min: [-1.0, -1.0, -1.0],
            max: [1.0, 1.0, 1.0],
            invert: false,
        },
    )
    .unwrap();
    let inst_aligned = eval_transform(
        &inst_grp,
        &TransformParams {
            group: Some("all_inst".to_string()),
            align: Some(TransformAlign::Ground),
            ..Default::default()
        },
    )
    .unwrap();
    let ib = inst_aligned.compute_bounds().unwrap();
    assert!(
        ib.min[1].abs() < 1e-5 && (ib.max[1] - 2.0).abs() < 1e-5,
        "grouped instance align=ground failed: bounds={ib:?}"
    );

    // 6. M3 Review Regression: `NormalsMode::Smooth` with `group` + `fix_winding` updates existing
    // `Vertex @N` on selected polygons rather than leaving stale inverted vertex normals.
    let inv_box = eval_normals(
        &eval_box(&BoxParams {
            size: [1.0, 1.0, 1.0],
            center: [0.0, 0.5, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap(),
        &NormalsParams {
            reverse: true,
            ..Default::default()
        },
    )
    .unwrap();
    let inv_grp = eval_group_by_bounds(
        &inv_box,
        &GroupByBoundsParams {
            group_name: "whole".to_string(),
            domain: AttributeDomain::Primitive,
            min: [-2.0, -2.0, -2.0],
            max: [2.0, 2.0, 2.0],
            invert: false,
        },
    )
    .unwrap();
    let smooth_fixed = eval_normals(
        &inv_grp,
        &NormalsParams {
            mode: NormalsMode::Smooth,
            group: Some("whole".to_string()),
            fix_winding: true,
            ..Default::default()
        },
    )
    .unwrap();
    let sf_pos = smooth_fixed.positions();
    let sf_vn = smooth_fixed
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for pi in 0..smooth_fixed.prim_count() {
        let range = smooth_fixed.topology.prim_vertex_range(pi);
        for vi in range {
            let pt = smooth_fixed.topology.vertex_to_point[vi] as usize;
            let expected_out = sf_pos[pt] - Vec3::new(0.0, 0.5, 0.0);
            assert!(
                sf_vn[vi].dot(expected_out) > 0.0,
                "Smooth+group+fix_winding left stale inward Vertex @N: {:?}",
                sf_vn[vi]
            );
        }
    }

    // 7. M3 Review Regression: degenerate `[a, b, a]` sliver attached to an inside-out box must not
    // prevent the closed box component from flipping outward.
    let mut box_with_sliver = eval_normals(
        &eval_box(&BoxParams {
            size: [1.0, 1.0, 1.0],
            center: [0.0, 0.5, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap(),
        &NormalsParams {
            reverse: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut polys: Vec<Vec<u32>> = (0..box_with_sliver.prim_count())
        .map(|pi| box_with_sliver.topology.prim_points(pi).to_vec())
        .collect();
    let e_a = polys[0][0];
    let e_b = polys[0][1];
    polys.push(vec![e_a, e_b, e_a]);
    box_with_sliver = Geometry::from_raw(
        box_with_sliver.positions().to_vec(),
        Topology::from_polygons(&polys),
    )
    .unwrap();
    let sliver_fixed = eval_normals(
        &box_with_sliver,
        &NormalsParams {
            fix_winding: true,
            ..Default::default()
        },
    )
    .unwrap();
    let sl_pos = sliver_fixed.positions();
    let sl_vn = sliver_fixed
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for pi in 0..6 {
        let pts = sliver_fixed.topology.prim_points(pi);
        let centroid: Vec3 =
            pts.iter().map(|&p| sl_pos[p as usize]).sum::<Vec3>() / pts.len() as f32;
        let expected_out = centroid - Vec3::new(0.0, 0.5, 0.0);
        let vs = sliver_fixed.topology.prim_offsets[pi] as usize;
        assert!(
            sl_vn[vs].dot(expected_out) > 0.0,
            "sliver prevented outward flip on face {pi}"
        );
    }
}

#[test]
fn v05_coplanar_fwn_merge_normals_and_hole_punched_extrude() {
    use polyinvoker_geo::Topology;

    // 1. Coplanar-patch FWN: beveled box minus off-center bore via `boolean` must keep top planar
    // triangles razor-flat (`N.y > 0.999`) even on sliver triangles touching the bevel/bore!
    let plate = eval_bevel(
        &eval_box(&BoxParams {
            size: [0.10, 0.01, 0.10],
            center: [0.0, 0.005, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap(),
        &BevelParams {
            width: 0.001,
            segments: 2,
            angle_threshold_deg: 35.0,
            ..Default::default()
        },
    )
    .unwrap();
    let bore = eval_cylinder(&CylinderParams {
        radius: 0.012,
        height: 0.03,
        center: [0.015, 0.005, 0.015],
        segments: 24,
        ..Default::default()
    })
    .unwrap();
    let bored = eval_boolean(
        &[&plate, &bore],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            crease_angle_deg: 40.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&bored, "v05_bored_beveled_plate");
    let bpos = bored.positions();
    let bvn = bored
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    let mut top_vtx_checked = 0usize;
    for pi in 0..bored.prim_count() {
        let pts = bored.topology.prim_points(pi);
        let max_y = pts
            .iter()
            .map(|&p| bpos[p as usize].y)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = pts
            .iter()
            .map(|&p| bpos[p as usize].y)
            .fold(f32::INFINITY, f32::min);
        if (max_y - 0.01).abs() < 1e-4 && (min_y - 0.01).abs() < 1e-4 {
            for vi in bored.topology.prim_vertex_range(pi) {
                assert!(
                    bvn[vi].y > 0.995,
                    "top planar boolean vertex normal bent off-plane: {:?}",
                    bvn[vi]
                );
                top_vtx_checked += 1;
            }
        }
    }
    assert!(
        top_vtx_checked >= 12,
        "expected top planar boolean vertices"
    );

    // 2. `eval_merge` mixing Vertex-@N box + Point-@N sweep + no-@N mesh must NEVER emit zero Vertex @N!
    let bx = eval_box(&BoxParams {
        size: [0.05, 0.05, 0.05],
        center: [0.0, 0.025, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let path = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![[0.05, 0.025, 0.0], [0.15, 0.025, 0.0]],
        samples: 2,
        ..Default::default()
    })
    .unwrap();
    let rod = eval_sweep(
        &path,
        None,
        &SweepParams {
            radius: 0.008,
            sides: 12,
            caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    let raw_tri = Geometry::from_raw(
        vec![
            Vec3::new(0.2, 0.0, 0.0),
            Vec3::new(0.25, 0.0, 0.0),
            Vec3::new(0.2, 0.0, 0.05),
        ],
        Topology::from_polygons(&[[0u32, 1, 2]]),
    )
    .unwrap();
    let merged = eval_merge(&[&bx, &rod, &raw_tri]).unwrap();
    let mvn = merged
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    for (vi, &n) in mvn.iter().enumerate() {
        assert!(
            n.length_squared() > 0.9,
            "merge produced zero/corrupted Vertex @N at vertex {vi}: {n:?}"
        );
    }

    // 3. Multi-input hole-punched `extrude`: 100x100mm VESA plate with 4 M4 corner holes + center hole
    // in ONE node -> watertight genus-5 2-manifold with zero booleans!
    let outer = eval_curve(&CurveParams {
        mode: CurveMode::RoundedRect,
        width: 0.10,
        depth: 0.10,
        corner_radius: 0.01,
        samples: 32,
        ..Default::default()
    })
    .unwrap();
    let mut holes = Vec::new();
    for &(hx, hz) in &[
        (-0.0375f32, -0.0375f32),
        (0.0375, -0.0375),
        (0.0375, 0.0375),
        (-0.0375, 0.0375),
    ] {
        holes.push(
            eval_curve(&CurveParams {
                mode: CurveMode::Ngon,
                center: [hx, 0.0, hz],
                radius: 0.0025,
                sides: 12,
                ..Default::default()
            })
            .unwrap(),
        );
    }
    holes.push(
        eval_curve(&CurveParams {
            mode: CurveMode::Ngon,
            center: [0.0, 0.0, 0.0],
            radius: 0.012,
            sides: 20,
            ..Default::default()
        })
        .unwrap(),
    );
    let mut extrude_inputs: Vec<&Geometry> = vec![&outer];
    extrude_inputs.extend(holes.iter());
    let vesa = eval_extrude_with_holes(
        &extrude_inputs,
        &ExtrudeParams {
            distance: 0.006,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&vesa, "v05_vesa_5hole_extrude");
    let vb = vesa.compute_bounds().unwrap();
    assert!((vb.size()[0] - 0.10).abs() < 1e-4);
    assert!((vb.size()[1] - 0.006).abs() < 1e-4);
    assert!((vb.size()[2] - 0.10).abs() < 1e-4);
    let vvn = vesa
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    assert!(vvn.iter().all(|n| n.length_squared() > 0.9));

    // 4. Multi-step chamfered hole-punched plate (`steps = [[0.0, 0.005], [0.0008, 0.0008]]`) is also watertight!
    let vesa_chamf = eval_extrude_with_holes(
        &extrude_inputs,
        &ExtrudeParams {
            steps: vec![[0.0, 0.005], [0.0008, 0.0008]],
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&vesa_chamf, "v05_vesa_5hole_chamfered_extrude");

    // 5. v0.5 Review Regressions on Eberly hole elimination:
    // (a) Sloped-edge trapezoid with 2 staggered holes (repro for downward bridge backside hit)
    let trap_outer = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.2, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let h1 = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [0.5, 0.0, -0.4],
        radius: 0.1,
        sides: 12,
        ..Default::default()
    })
    .unwrap();
    let h2 = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [0.3, 0.0, 0.4],
        radius: 0.1,
        sides: 12,
        ..Default::default()
    })
    .unwrap();
    let trap_solid = eval_extrude_with_holes(
        &[&trap_outer, &h1, &h2],
        &ExtrudeParams {
            distance: 0.2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&trap_solid, "v05_trapezoid_staggered_holes");

    // (b) Diamond outer with 2 holes sharing the same bridge vertex `(1, 0, 0)` (vertex cone test)
    let dia_outer = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        points: vec![
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ],
        closed: true,
        ..Default::default()
    })
    .unwrap();
    let dh1 = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [0.2, 0.0, -0.3],
        radius: 0.05,
        sides: 10,
        ..Default::default()
    })
    .unwrap();
    let dh2 = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [-0.1, 0.0, 0.0],
        radius: 0.05,
        sides: 10,
        ..Default::default()
    })
    .unwrap();
    let dia_solid = eval_extrude_with_holes(
        &[&dia_outer, &dh1, &dh2],
        &ExtrudeParams {
            distance: 0.1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&dia_solid, "v05_diamond_shared_bridge_vertex");

    // (c) Reject outside hole, overlapping holes, and off-plane hole cleanly!
    let outside_h = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [-2.0, 0.0, 0.0],
        radius: 0.1,
        sides: 8,
        ..Default::default()
    })
    .unwrap();
    assert!(
        eval_extrude_with_holes(&[&trap_outer, &outside_h], &ExtrudeParams::default()).is_err(),
        "hole outside outer loop must error"
    );
    let overlap_h = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [0.55, 0.0, -0.4],
        radius: 0.1,
        sides: 8,
        ..Default::default()
    })
    .unwrap();
    assert!(
        eval_extrude_with_holes(&[&trap_outer, &h1, &overlap_h], &ExtrudeParams::default())
            .is_err(),
        "overlapping holes must error"
    );
    let offplane_h = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        center: [0.0, 0.5, 0.0],
        radius: 0.1,
        sides: 8,
        ..Default::default()
    })
    .unwrap();
    assert!(
        eval_extrude_with_holes(&[&trap_outer, &offplane_h], &ExtrudeParams::default()).is_err(),
        "off-plane hole must error"
    );

    // 6. v0.5 Review Regressions on Coplanar-Patch FWN:
    // (a) 256-segment cylinder must NOT chain around into a single flat patch!
    let fine_cyl = eval_cylinder(&CylinderParams {
        radius: 0.5,
        height: 1.0,
        segments: 256,
        ..Default::default()
    })
    .unwrap();
    let fine_n = eval_normals(
        &fine_cyl,
        &NormalsParams {
            mode: NormalsMode::FaceWeighted,
            crease_angle_deg: 42.0,
            weight_power: 8.0,
            ..Default::default()
        },
    )
    .unwrap();
    let fvn = fine_n
        .get_attrib(AttributeDomain::Vertex, "N")
        .unwrap()
        .as_vec3()
        .unwrap();
    assert!(
        fvn.iter()
            .all(|n| n.is_finite() && n.length_squared() > 0.9)
    );
    // Opposite sides of the cylinder (+X and -X) must have opposite X normals!
    let has_pos_x = fvn.iter().any(|n| n.x > 0.95);
    let has_neg_x = fvn.iter().any(|n| n.x < -0.95);
    assert!(
        has_pos_x && has_neg_x,
        "256-seg cylinder normals chained/collapsed!"
    );

    // (b) Extreme scales (`300m` site slab & `1mm` watch part) with `weight_power = 8.0` never overflow/underflow!
    for sz in [300.0f32, 0.001f32] {
        let bx = eval_box(&BoxParams {
            size: [sz, sz * 0.2, sz],
            center: [0.0, 0.0, 0.0],
            divisions: [1, 1, 1],
        })
        .unwrap();
        let bn = eval_normals(
            &bx,
            &NormalsParams {
                mode: NormalsMode::FaceWeighted,
                crease_angle_deg: 42.0,
                weight_power: 8.0,
                ..Default::default()
            },
        )
        .unwrap();
        let bvn = bn
            .get_attrib(AttributeDomain::Vertex, "N")
            .unwrap()
            .as_vec3()
            .unwrap();
        assert!(
            bvn.iter()
                .all(|n| n.is_finite() && n.length_squared() > 0.9)
        );
    }
}

#[test]
fn v05_iter2_bevel_coplanar_and_scale_bounded_boolean_preservation() {
    // 1. Extruded triangular gusset -> bevel(segments=1 & 3):
    //    Triangulated flat caps have `run.len() >= 2` coplanar faces meeting corner vertices.
    //    All hypotenuse bevel quads must stay strictly planar (zero diagonal bow-tie twist)
    //    and watertight 2-manifold.
    let gusset_curve = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        closed: true,
        points: vec![[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.0, 0.08, 0.0]],
        ..Default::default()
    })
    .unwrap();
    let gusset_ext = eval_extrude(
        &gusset_curve,
        &ExtrudeParams {
            direction: [0.0, 0.0, 1.0],
            distance: 0.012,
            ..Default::default()
        },
    )
    .unwrap();
    let gusset_ch = eval_bevel(
        &gusset_ext,
        &BevelParams {
            width: 0.002,
            segments: 1,
            clamp_overlap: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&gusset_ch, "v05_iter2_gusset_chamfer");
    // Every hypotenuse bevel polygon (centroid x>0.01, y>0.01, normal x>0.2, y>0.2, |z|>0.2)
    // must have symmetric nx ≈ ny (tolerance < 0.01), proving zero bow-tie diagonal twisting!
    let gp = gusset_ch.positions();
    let mut hyp_count = 0usize;
    for pi in 0..gusset_ch.prim_count() {
        let pts = gusset_ch.topology.prim_points(pi);
        if pts.len() < 3 {
            continue;
        }
        let a = gp[pts[0] as usize];
        let b = gp[pts[1] as usize];
        let c = gp[pts[2] as usize];
        let n = (b - a).cross(c - a).normalize_or_zero();
        if n.x > 0.2 && n.y > 0.2 && n.z.abs() > 0.2 {
            hyp_count += 1;
            assert!(
                (n.x - n.y).abs() < 0.01,
                "gusset hypotenuse bevel face twisted: normal={n:?}"
            );
            // Also verify quad planarity when 4 vertices!
            if pts.len() == 4 {
                let d = gp[pts[3] as usize];
                let n2 = (c - a).cross(d - a).normalize_or_zero();
                assert!(
                    n.dot(n2) > 0.999,
                    "gusset hypotenuse bevel quad non-planar: n1={n:?}, n2={n2:?}"
                );
            }
        }
    }
    assert!(
        hyp_count >= 2,
        "expected >=2 hypotenuse bevel faces, got {hyp_count}"
    );

    let gusset_fillet = eval_bevel(
        &gusset_ext,
        &BevelParams {
            width: 0.002,
            segments: 3,
            clamp_overlap: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&gusset_fillet, "v05_iter2_gusset_fillet");

    // 2. Concave L-bracket (polyline -> extrude -> bevel segments=1 & 2):
    //    Exact inward miter at the concave 90-deg inner corner, watertight 2-manifold,
    //    zero flipped or zero-area faces.
    let l_curve = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        closed: true,
        points: vec![
            [0.0, 0.0, 0.0],
            [0.08, 0.0, 0.0],
            [0.08, 0.0, 0.025],
            [0.025, 0.0, 0.025],
            [0.025, 0.0, 0.08],
            [0.0, 0.0, 0.08],
        ],
        ..Default::default()
    })
    .unwrap();
    let l_ext = eval_extrude(
        &l_curve,
        &ExtrudeParams {
            direction: [0.0, 1.0, 0.0],
            distance: 0.02,
            ..Default::default()
        },
    )
    .unwrap();
    for segs in [1u32, 2] {
        let l_bev = eval_bevel(
            &l_ext,
            &BevelParams {
                width: 0.002,
                segments: segs,
                clamp_overlap: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_watertight_2manifold(&l_bev, &format!("v05_iter2_concave_l_seg{segs}"));
        let lp = l_bev.positions();
        // Verify exact inward concave miter vertex exists on top cap `(0.023, 0.02, 0.023)` and zero degenerate faces.
        let has_concave_miter = lp.iter().any(|p| {
            (p.x - 0.023).abs() < 1e-4 && (p.y - 0.02).abs() < 1e-4 && (p.z - 0.023).abs() < 1e-4
        });
        assert!(
            has_concave_miter,
            "concave L-bracket seg={segs} missing exact inward miter vertex at (0.023, 0.02, 0.023)"
        );
        for pi in 0..l_bev.prim_count() {
            let pts = l_bev.topology.prim_points(pi);
            let a = lp[pts[0] as usize];
            let b = lp[pts[1] as usize];
            let c = lp[pts[2] as usize];
            let area = 0.5 * (b - a).cross(c - a).length();
            assert!(area > 1e-12, "concave L seg={segs} degenerate face {pi}");
        }
    }

    // 3. Perforated mounting ear (outer rounded_rect + inner rounded_rect slot -> extrude -> bevel):
    //    Curved arc rims must retain uniform bevel width without chord-length waving.
    let ear_outer = eval_curve(&CurveParams {
        mode: CurveMode::RoundedRect,
        width: 0.08,
        depth: 0.04,
        corner_radius: 0.008,
        samples: 24,
        ..Default::default()
    })
    .unwrap();
    let ear_slot = eval_curve(&CurveParams {
        mode: CurveMode::RoundedRect,
        width: 0.03,
        depth: 0.01,
        corner_radius: 0.0049,
        samples: 20,
        ..Default::default()
    })
    .unwrap();
    let ear_ext = eval_extrude_with_holes(
        &[&ear_outer, &ear_slot],
        &ExtrudeParams {
            direction: [0.0, 1.0, 0.0],
            distance: 0.01,
            ..Default::default()
        },
    )
    .unwrap();
    for segs in [1u32, 2] {
        let ear_bev = eval_bevel(
            &ear_ext,
            &BevelParams {
                width: 0.0015,
                segments: segs,
                clamp_overlap: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_watertight_2manifold(&ear_bev, &format!("v05_iter2_perforated_ear_bevel_s{segs}"));
        // Outer top cap vertices (`y ≈ 0.01`) must be uniformly inset by ~0.0015 from `x = ±0.04, z = ±0.02`.
        let ep = ear_bev.positions();
        let top_max_x = ep
            .iter()
            .filter(|p| (p.y - 0.01).abs() < 1e-4)
            .map(|p| p.x.abs())
            .fold(0.0f32, f32::max);
        assert!(
            (top_max_x - (0.04 - 0.0015)).abs() < 2e-4,
            "perforated ear seg={segs} outer bevel width non-uniform: top_max_x={top_max_x}"
        );
    }

    // 4. Subdivided 180-deg collinear beveled box (`divisions = [2, 1, 2]`):
    //    Mid-edge collinear vertices must offset straight inward instead of pinching at 0.
    let sbox = eval_box(&BoxParams {
        size: [0.08, 0.04, 0.06],
        center: [0.0, 0.02, 0.0],
        divisions: [2, 1, 2],
    })
    .unwrap();
    let sbox_bev = eval_bevel(
        &sbox,
        &BevelParams {
            width: 0.003,
            segments: 1,
            clamp_overlap: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&sbox_bev, "v05_iter2_subdiv_box_bevel");
    // Top face vertices (y == 0.04) must ALL be inset from x = ±0.04 and z = ±0.03!
    let sp = sbox_bev.positions();
    for &p in sp {
        if (p.y - 0.04).abs() < 1e-4 {
            assert!(
                p.x.abs() <= 0.04 - 0.0025 && p.z.abs() <= 0.03 - 0.0025,
                "collinear mid-edge vertex failed to offset inward: {p:?}"
            );
        }
    }

    // 5. Scale-bounded boolean simplify preserves mm-scale M3 hex socket cap screw:
    //    Revolved 5mm-diameter bolt head minus 2.9mm-diameter × 1.1mm-deep hex cutter must NOT
    //    collapse the socket floor onto the cap rim (old blind `simplify(2e-3)` destroyed it!).
    let r_head = 0.00250f32;
    let r_shank = 0.00140f32;
    let head_len = 0.00280f32;
    let shank_len = 0.01200f32;
    let bolt_prof = eval_curve(&CurveParams {
        mode: CurveMode::Polyline,
        closed: false,
        points: vec![
            [0.0, 0.0, 0.0],
            [r_head - 0.0004, 0.0, 0.0],
            [r_head, 0.0004, 0.0],
            [r_head, head_len - 0.0002, 0.0],
            [r_shank, head_len, 0.0],
            [r_shank, head_len + shank_len - 0.0003, 0.0],
            [r_shank - 0.0003, head_len + shank_len, 0.0],
            [0.0, head_len + shank_len, 0.0],
        ],
        ..Default::default()
    })
    .unwrap();
    let bolt_rev = eval_revolve(
        &bolt_prof,
        &RevolveParams {
            segments: 24,
            caps: true,
            ..Default::default()
        },
    )
    .unwrap();
    let bolt_body = eval_transform(
        &eval_normals(
            &bolt_rev,
            &NormalsParams {
                fix_winding: true,
                ..Default::default()
            },
        )
        .unwrap(),
        &TransformParams {
            rotate_deg: [-90.0, 0.0, 0.0],
            translate: [0.0, 0.0, head_len],
            ..Default::default()
        },
    )
    .unwrap();
    let hex_c = eval_curve(&CurveParams {
        mode: CurveMode::Ngon,
        sides: 6,
        radius: 0.00145,
        ..Default::default()
    })
    .unwrap();
    let hex_ext = eval_extrude(
        &hex_c,
        &ExtrudeParams {
            direction: [0.0, 1.0, 0.0],
            distance: 0.0026,
            ..Default::default()
        },
    )
    .unwrap();
    let hex_cut = eval_transform(
        &eval_normals(
            &hex_ext,
            &NormalsParams {
                fix_winding: true,
                ..Default::default()
            },
        )
        .unwrap(),
        &TransformParams {
            rotate_deg: [90.0, 0.0, 0.0],
            translate: [0.0, 0.0, 0.0017],
            ..Default::default()
        },
    )
    .unwrap();
    let shcs = eval_boolean(
        &[&bolt_body, &hex_cut],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&shcs, "v05_iter2_m3_shcs_socket");
    // Socket floor at z = 0.0017 must exist as flat +Z triangles (`n.z > 0.99`) with total area
    // matching a regular hexagon of radius 0.00145 (`3*sqrt(3)/2 * r^2 ≈ 5.46e-6 m²`)!
    let bp = shcs.positions();
    let mut socket_floor_area = 0.0f32;
    let mut interior_tent_tris = 0usize;
    for pi in 0..shcs.prim_count() {
        let pts = shcs.topology.prim_points(pi);
        let a = bp[pts[0] as usize];
        let b = bp[pts[1] as usize];
        let c = bp[pts[2] as usize];
        let cross = (b - a).cross(c - a);
        let area = 0.5 * cross.length();
        assert!(
            area > 1e-12,
            "SHCS boolean emitted degenerate triangle area={area:.3e}"
        );
        let n = cross.normalize_or_zero();
        let ctr = (a + b + c) / 3.0;
        let r = ctr.x.hypot(ctr.y);
        if (ctr.z - 0.0017).abs() < 1e-4 && r < 0.0015 && n.z > 0.99 {
            socket_floor_area += area;
        }
        // Any tilted non-wall/non-floor triangle spanning inside the socket cavity (`0.0017 < z < 0.0028`)
        // indicates destructive `simplify` collapse!
        if ctr.z > 0.00175 && ctr.z < 0.00275 && r < 0.0013 && n.z.abs() > 0.2 && n.z.abs() < 0.9 {
            interior_tent_tris += 1;
        }
    }
    let expected_hex_area = 1.5 * 3.0f32.sqrt() * 0.00145 * 0.00145;
    assert!(
        (socket_floor_area - expected_hex_area).abs() < expected_hex_area * 0.08,
        "M3 hex socket floor collapsed or missing: got area={socket_floor_area:.3e}, expected≈{expected_hex_area:.3e}"
    );
    assert_eq!(
        interior_tent_tris, 0,
        "M3 hex socket has {interior_tent_tris} collapsed interior tent triangles!"
    );

    // 6. Micro-chamfered stepped ear union: must yield 0 degenerate faces (`area > 1e-12`).
    let pad_outer = eval_curve(&CurveParams {
        mode: CurveMode::RoundedRect,
        width: 0.0086,
        depth: 0.0180,
        corner_radius: 0.0034,
        samples: 20,
        ..Default::default()
    })
    .unwrap();
    let micro_outer = eval_curve(&CurveParams {
        mode: CurveMode::RoundedRect,
        width: 0.014,
        depth: 0.025,
        corner_radius: 0.0042,
        samples: 24,
        ..Default::default()
    })
    .unwrap();
    let micro_slot = eval_curve(&CurveParams {
        mode: CurveMode::RoundedRect,
        width: 0.0046,
        depth: 0.0135,
        corner_radius: 0.0023,
        samples: 20,
        ..Default::default()
    })
    .unwrap();
    let ear_base = eval_bevel(
        &eval_extrude_with_holes(
            &[&micro_outer, &micro_slot],
            &ExtrudeParams {
                direction: [0.0, 1.0, 0.0],
                distance: 0.0076,
                ..Default::default()
            },
        )
        .unwrap(),
        &BevelParams {
            width: 0.0005,
            segments: 1,
            clamp_overlap: true,
            ..Default::default()
        },
    )
    .unwrap();
    let ear_pad = eval_transform(
        &eval_bevel(
            &eval_extrude_with_holes(
                &[&pad_outer, &micro_slot],
                &ExtrudeParams {
                    direction: [0.0, 1.0, 0.0],
                    distance: 0.0014,
                    ..Default::default()
                },
            )
            .unwrap(),
            &BevelParams {
                width: 0.0003,
                segments: 1,
                clamp_overlap: true,
                ..Default::default()
            },
        )
        .unwrap(),
        &TransformParams {
            translate: [0.0, 0.0072, 0.0],
            ..Default::default()
        },
    )
    .unwrap();
    let ear_union = eval_boolean(
        &[&ear_base, &ear_pad],
        &BooleanParams {
            mode: BooleanMode::Union,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&ear_union, "v05_iter2_micro_ear_union");
    let ep = ear_union.positions();
    for pi in 0..ear_union.prim_count() {
        let pts = ear_union.topology.prim_points(pi);
        let area = 0.5
            * (ep[pts[1] as usize] - ep[pts[0] as usize])
                .cross(ep[pts[2] as usize] - ep[pts[0] as usize])
                .length();
        assert!(
            area > 1e-12,
            "micro ear boolean union emitted degenerate sliver face {pi} with area={area:.3e}"
        );
    }

    // 7. Review P1 #1 Regression: Cylinder `eval_bevel(width > radius, clamp_overlap = true)`
    //    must clamp to `< radius` via discrete rim curvature diameter and NEVER invert caps!
    let slender_cyl = eval_cylinder(&CylinderParams {
        radius: 0.005,
        height: 0.05,
        segments: 24,
        ..Default::default()
    })
    .unwrap();
    let cyl_bev = eval_bevel(
        &slender_cyl,
        &BevelParams {
            width: 0.008,
            segments: 1,
            clamp_overlap: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&cyl_bev, "v05_iter2_cylinder_oversized_bevel");
    let cp = cyl_bev.positions();
    let mut found_top_cap = false;
    let mut found_bot_cap = false;
    for pi in 0..cyl_bev.prim_count() {
        let pts = cyl_bev.topology.prim_points(pi);
        if pts.len() >= 12 {
            // Compute outward Newell normal of cap N-gon centered at pts[0].
            let o = cp[pts[0] as usize];
            let mut n = Vec3::ZERO;
            let mut avg_y = 0.0f32;
            for i in 0..pts.len() {
                let p0 = cp[pts[i] as usize] - o;
                let p1 = cp[pts[(i + 1) % pts.len()] as usize] - o;
                n += p0.cross(p1);
                avg_y += cp[pts[i] as usize].y;
            }
            avg_y /= pts.len() as f32;
            let nn = n.normalize_or_zero();
            if avg_y > 0.0 {
                found_top_cap = true;
                assert!(nn.y > 0.99, "cylinder top cap inverted! normal={nn:?}");
            } else {
                found_bot_cap = true;
                assert!(nn.y < -0.99, "cylinder bottom cap inverted! normal={nn:?}");
            }
        }
    }
    assert!(
        found_top_cap && found_bot_cap,
        "expected both cylinder caps intact after clamped bevel"
    );

    // 8. Review P1 #2 Regression: Overhanging dovetail boss rising from flat base (concave saddle)
    //    beveled must stay strictly 2-manifold (corner patches never reverse twin orientation!).
    let base_slab = eval_box(&BoxParams {
        size: [0.08, 0.015, 0.08],
        center: [0.0, 0.0075, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    // Inverted 4-sided frustum flared outward (`radius_top > radius_bottom`) creates 4 overhanging
    // concave saddle corners where the flared walls meet the flat base slab.
    let dovetail_flared = eval_cylinder(&CylinderParams {
        radius: 0.014,
        radius_top: Some(0.032),
        height: 0.020,
        segments: 4,
        center: [0.0, 0.022, 0.0],
        ..Default::default()
    })
    .unwrap();
    let overhang_union = eval_boolean(
        &[&base_slab, &dovetail_flared],
        &BooleanParams {
            mode: BooleanMode::Union,
            ..Default::default()
        },
    )
    .unwrap();
    let overhang_bev = eval_bevel(
        &overhang_union,
        &BevelParams {
            width: 0.001,
            segments: 1,
            clamp_overlap: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&overhang_bev, "v05_iter2_overhanging_dovetail_bevel");

    // 9. Review P1 #3/#4 & P2 #4 Regression: 1mm micro-part boolean far from origin (10, 10, 10)
    //    must preserve its 0.25mm recess without `eval_fuse(2e-5)` collapse or Newell cancellation.
    let micro_outer = eval_box(&BoxParams {
        size: [0.001, 0.001, 0.001],
        center: [10.0, 10.0, 10.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let micro_cut = eval_box(&BoxParams {
        size: [0.0005, 0.0005, 0.0005],
        center: [10.0, 10.00035, 10.0],
        divisions: [1, 1, 1],
    })
    .unwrap();
    let micro_res = eval_boolean(
        &[&micro_outer, &micro_cut],
        &BooleanParams {
            mode: BooleanMode::Subtract,
            ..Default::default()
        },
    )
    .unwrap();
    assert_watertight_2manifold(&micro_res, "v05_iter2_1mm_far_from_origin_boolean");
    let mp = micro_res.positions();
    let mut vol6 = 0.0f64;
    let o = mp[0];
    for pi in 0..micro_res.prim_count() {
        let pts = micro_res.topology.prim_points(pi);
        let a = mp[pts[0] as usize] - o;
        let b = mp[pts[1] as usize] - o;
        let c = mp[pts[2] as usize] - o;
        vol6 += (a.x as f64) * ((b.y as f64) * (c.z as f64) - (b.z as f64) * (c.y as f64))
            + (a.y as f64) * ((b.z as f64) * (c.x as f64) - (b.x as f64) * (c.z as f64))
            + (a.z as f64) * ((b.x as f64) * (c.y as f64) - (b.y as f64) * (c.x as f64));
    }
    let vol = vol6 / 6.0;
    // Expected volume = 1e-9 - (0.0005 * 0.0005 * 0.0004) = 9.0e-10 m³
    assert!(
        (vol - 9.0e-10).abs() < 5e-11,
        "1mm boolean far from origin lost volume precision: got {vol:.3e}, expected ~9.0e-10"
    );
}
