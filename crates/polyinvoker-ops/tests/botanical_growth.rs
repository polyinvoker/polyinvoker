use glam::Vec3;
use polyinvoker_geo::{AttributeDomain, Geometry};
use polyinvoker_ops::*;

#[test]
fn space_colonization_wraps_obstacle_obeys_murray_law_and_sweeps_watertight() {
    // Obstacle: a solid horizontal bus-like box blocking direct vertical path from y=0 to y=3.5
    let obstacle = eval_box(&BoxParams {
        size: [1.6, 1.2, 3.0],
        center: [0.0, 1.6, 0.0],
        divisions: [1, 1, 1],
    })
    .unwrap();

    // Seed at ground crack directly beneath the obstacle!
    let seed = Geometry::with_points(vec![Vec3::new(0.0, 0.0, 0.0)]);

    // Crown attractors scattered inside a sphere above the obstacle (y around 3.2..4.6)
    let crown_shell = eval_sphere(&SphereParams {
        radius: 1.4,
        center: [0.0, 3.6, 0.0],
        subdivisions: 2,
        ..Default::default()
    })
    .unwrap();
    let attractors = eval_scatter(
        &crown_shell,
        &ScatterParams {
            count: 48,
            seed: 19,
            ..Default::default()
        },
    )
    .unwrap();

    let skeleton = eval_space_colonization(
        &[&seed, &attractors, &obstacle],
        &SpaceColonizationParams {
            iterations: 60,
            step_size: 0.22,
            influence_radius: 4.0,
            kill_distance: 0.35,
            murray_exponent: 2.4,
            tip_radius: 0.03,
            max_radius: 0.85,
            basal_flare: 0.25,
            obstacle_mode: ObstacleMode::Avoid,
            obstacle_clearance: 0.08,
            smooth_iterations: 2,
            taper_tips: true,
            ..Default::default()
        },
    )
    .unwrap();
    skeleton.validate().unwrap();
    assert!(
        skeleton.prim_count() >= 4,
        "expected multiple branching chains"
    );

    // Verify no skeleton point penetrated deep inside the obstacle box [-0.8..0.8, 1.0..2.2, -1.5..1.5]!
    for &p in skeleton.positions() {
        let inside_box = p.x.abs() < 0.78 && p.y > 1.02 && p.y < 2.18 && p.z.abs() < 1.48;
        assert!(
            !inside_box,
            "branch point {p:?} penetrated obstacle interior instead of wrapping around!"
        );
    }

    // Verify Murray's Law: root pscale > tip_radius!
    let pscales = skeleton
        .get_attrib(AttributeDomain::Point, "pscale")
        .unwrap()
        .as_f32()
        .unwrap();
    let roots_mask = &skeleton.get_group("branch_roots").unwrap().mask;
    let root_r = pscales[roots_mask.iter().position(|&b| b).unwrap()];
    assert!(
        root_r > 0.08,
        "expected accumulated Murray trunk radius > 0.08 at root, got {root_r}"
    );

    // Sweep skeleton with radius = 1.0 -> every branch must be a closed watertight 2-manifold!
    let bark_mesh = eval_sweep(
        &skeleton,
        None,
        &SweepParams {
            radius: 1.0,
            sides: 8,
            caps: true,
            material: Some("bark".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    bark_mesh.validate().unwrap();
    let mut edge_deg = std::collections::HashMap::new();
    for pi in 0..bark_mesh.prim_count() {
        let pts = bark_mesh.topology.prim_points(pi);
        for k in 0..pts.len() {
            let u = pts[k];
            let v = pts[(k + 1) % pts.len()];
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_deg.entry(key).or_insert(0u32) += 1;
        }
    }
    assert!(
        edge_deg.values().all(|&d| d == 2),
        "swept space_colonization tree must be 100% closed watertight 2-manifold"
    );

    // Extract single highest crown marker `tree_canopy_bus` from `branch_tips`
    let canopy_marker = eval_points_to_markers(
        &skeleton,
        &PointsToMarkersParams {
            prefix: "tree_canopy_bus".to_string(),
            numbered: false,
            start_index: 0,
            group: Some("branch_tips".to_string()),
            max_points: Some(1),
            pick_highest_y: true,
            orient_mode: MarkerOrientMode::Upright,
            normal_offset: 0.0,
            scale: None,
            extras_json: None,
        },
    )
    .unwrap();
    assert_eq!(canopy_marker.point_count(), 1);
    let mnames = canopy_marker
        .get_attrib(AttributeDomain::Point, "marker")
        .unwrap()
        .as_strings()
        .unwrap();
    assert_eq!(mnames[0], "tree_canopy_bus");
    assert!(canopy_marker.positions()[0].y > 3.2);
}

#[test]
fn colonize_attribs_sweep_inheritance_catenary_resample_and_prerefine_work() {
    // 1. Space colonization emits @root_dist (0..1) and `branch_twigs`, sweep propagates them cleanly!
    let seed = Geometry::with_points(vec![Vec3::new(0.0, 0.0, 0.0)]);
    let mut attr_pts = Vec::new();
    for iy in 0..4 {
        for ix in -2..=2 {
            for iz in -2..=2 {
                if ix == 0 && iz == 0 && iy == 0 {
                    continue;
                }
                attr_pts.push(Vec3::new(
                    ix as f32 * 0.45,
                    1.2 + iy as f32 * 0.55,
                    iz as f32 * 0.45,
                ));
            }
        }
    }
    let attractors = Geometry::with_points(attr_pts);
    let skel = eval_space_colonization(
        &[&seed, &attractors],
        &SpaceColonizationParams {
            iterations: 28,
            step_size: 0.22,
            influence_radius: 2.0,
            kill_distance: 0.30,
            tip_radius: 0.02,
            ..Default::default()
        },
    )
    .unwrap();
    let root_dist = skel
        .get_attrib(AttributeDomain::Point, "root_dist")
        .unwrap()
        .as_f32()
        .unwrap();
    assert!(root_dist.iter().any(|&v| (v - 0.0).abs() < 1e-5));
    assert!(root_dist.iter().any(|&v| v > 0.9));
    let twigs = skel.get_group("branch_twigs").unwrap();
    assert!(twigs.selected_count() > 0 && twigs.selected_count() < skel.point_count());

    let swept_tree = eval_sweep(
        &skel,
        None,
        &SweepParams {
            radius: 1.0,
            sides: 6,
            caps: true,
            material: Some("bark".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    swept_tree.validate().unwrap();
    // Generic sweep must propagate @root_dist, @branch_depth, @branch_tangent AND `branch_twigs` group,
    // while NOT leaking consumed curve-radius @pscale onto the swept surface mesh!
    assert!(
        swept_tree
            .get_attrib(AttributeDomain::Point, "root_dist")
            .is_some()
    );
    assert!(
        swept_tree
            .get_attrib(AttributeDomain::Point, "branch_depth")
            .is_some()
    );
    assert!(
        swept_tree
            .get_attrib(AttributeDomain::Point, "branch_tangent")
            .is_some()
    );
    assert!(
        swept_tree
            .get_attrib(AttributeDomain::Point, "pscale")
            .is_none()
    );
    let swept_twigs = swept_tree.get_group("branch_twigs").unwrap();
    assert!(swept_twigs.selected_count() > 0);
    // Scattering strictly onto `branch_twigs` succeeds on swept tree and inherits @root_dist & @branch_tangent!
    let leaf_pts = eval_scatter(
        &swept_tree,
        &ScatterParams {
            count: 24,
            seed: 11,
            group: Some("branch_twigs".to_string()),
            density: None,
            density_attrib: None,
            relax_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(leaf_pts.point_count(), 24);
    assert!(
        leaf_pts
            .get_attrib(AttributeDomain::Point, "root_dist")
            .is_some()
    );
    let leaf_tangents = leaf_pts
        .get_attrib(AttributeDomain::Point, "branch_tangent")
        .expect("scatter on swept tree must inherit @branch_tangent for foliage-card alignment")
        .as_vec3()
        .unwrap();
    assert!(leaf_tangents.iter().all(|t| t.length() > 0.5));

    // 2. CurveMode::Catenary + Resample
    let anchors = Geometry::with_points(vec![
        Vec3::new(-2.0, 3.0, 0.0),
        Vec3::new(2.0, 3.0, 0.0),
        Vec3::new(-1.0, 2.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
    ]);
    let ropes = eval_curve_with_input(
        Some(&anchors),
        &CurveParams {
            mode: CurveMode::Catenary,
            sag: 0.8,
            samples: 11,
            ..Default::default()
        },
    )
    .unwrap();
    ropes.validate().unwrap();
    assert_eq!(ropes.prim_count(), 2);
    // Midpoint of first rope should sag near y = 3.0 - 0.8 = 2.2
    assert!((ropes.positions()[5].y - 2.2).abs() < 1e-4);

    let resampled = eval_resample(
        &ropes,
        &ResampleParams {
            segment_length: None,
            segments: Some(20),
            group: None,
        },
    )
    .unwrap();
    resampled.validate().unwrap();
    assert_eq!(resampled.topology.prim_points(0).len(), 21);

    // 3. ShortestPath prerefine_max_edge allows smooth geodesic routing across coarse 6m wall quad!
    let coarse_wall = eval_grid(&GridParams {
        size: [6.0, 4.0],
        rows: 2,
        cols: 2,
        orientation: GridOrientation::Xy,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(coarse_wall.point_count(), 4);
    let climbing = eval_shortest_path(
        &coarse_wall,
        &ShortestPathParams {
            start_pos: Some([-3.0, -2.0, 0.0]),
            end_pos: Some([3.0, 2.0, 0.0]),
            prerefine_max_edge: Some(0.5),
            max_segment_length: 0.0,
            smooth_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        climbing.point_count() >= 10,
        "prerefine_max_edge should produce >= 10 vertices on a 6x4 quad, got {}",
        climbing.point_count()
    );
}

#[test]
fn space_colonization_supports_attractor_weights_curl_flow_and_trunk_height() {
    let seed = Geometry::with_points(vec![Vec3::new(0.0, 0.0, 0.0)]);
    // Symmetric crown attractors on both -X and +X around Y = 2.0..3.6
    let mut attr_pts = Vec::new();
    let mut weights = Vec::new();
    for ix in -3..=3 {
        for iz in -2..=2 {
            for iy in 0..=2 {
                let x = ix as f32 * 0.55;
                let y = 2.1 + iy as f32 * 0.65;
                let z = iz as f32 * 0.55;
                attr_pts.push(Vec3::new(x, y, z));
                // Strongly weight +X attractors (`10.0`) vs -X attractors (`0.15`)
                weights.push(if x > 0.0 { 10.0 } else { 0.15 });
            }
        }
    }
    let attr_unweighted = Geometry::with_points(attr_pts.clone());
    let mut attr_weighted = Geometry::with_points(attr_pts);
    attr_weighted
        .insert_attrib(
            AttributeDomain::Point,
            "weight",
            polyinvoker_geo::AttributeColumn::from_f32(weights),
        )
        .unwrap();

    // 1. trunk_height + curl_amplitude grows a curved guided trunk and branches into the crown
    let straight_trunk = eval_space_colonization(
        &[&seed, &attr_unweighted],
        &SpaceColonizationParams {
            iterations: 35,
            step_size: 0.2,
            influence_radius: 2.5,
            kill_distance: 0.35,
            trunk_height: 1.4,
            curl_amplitude: 0.0,
            seed: 19,
            ..Default::default()
        },
    )
    .unwrap();
    let curled_trunk = eval_space_colonization(
        &[&seed, &attr_unweighted],
        &SpaceColonizationParams {
            iterations: 35,
            step_size: 0.2,
            influence_radius: 2.5,
            kill_distance: 0.35,
            trunk_height: 1.4,
            curl_amplitude: 0.45,
            curl_frequency: 0.6,
            seed: 19,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(straight_trunk.point_count() > 15);
    assert!(curled_trunk.point_count() > 15);
    // Curl flow must noticeably deflect lower-trunk lateral position compared to straight trunk
    let avg_lat = |g: &Geometry| -> f32 {
        let lower: Vec<f32> = g
            .positions()
            .iter()
            .filter(|p| p.y > 0.3 && p.y < 1.5)
            .map(|p| (p.x * p.x + p.z * p.z).sqrt())
            .collect();
        lower.iter().sum::<f32>() / (lower.len().max(1) as f32)
    };
    assert!(
        avg_lat(&curled_trunk) > avg_lat(&straight_trunk) + 0.03,
        "curl_amplitude should bend lower trunk laterally (straight={}, curled={})",
        avg_lat(&straight_trunk),
        avg_lat(&curled_trunk)
    );
    // Guided lower trunk (`y < trunk_height * 0.75`) must remain a single clean trunk without stray basal shoots,
    // and must reliably climb to the crown even under strong curl_amplitude across diverse seeds!
    let low_branch_pts = curled_trunk
        .positions()
        .iter()
        .filter(|p| p.y > 0.05 && p.y < 1.0)
        .count();
    assert!(
        low_branch_pts <= 8,
        "guided trunk should not sprout stray basal side twigs below trunk_height (found {low_branch_pts} pts below y=1.0)"
    );
    let curled_bounds = curled_trunk.compute_bounds().unwrap();
    assert!(
        curled_bounds.max[1] > 2.5,
        "guided trunk under curl_amplitude must still climb into crown (max.y={})",
        curled_bounds.max[1]
    );

    // 2. Noise/sunlight attractor @weight biases branch growth strongly toward +X vs unweighted
    let base_crown = eval_space_colonization(
        &[&seed, &attr_unweighted],
        &SpaceColonizationParams {
            iterations: 24,
            step_size: 0.22,
            influence_radius: 4.0,
            kill_distance: 0.35,
            trunk_height: 1.2,
            seed: 7,
            ..Default::default()
        },
    )
    .unwrap();
    let weighted_skel = eval_space_colonization(
        &[&seed, &attr_weighted],
        &SpaceColonizationParams {
            iterations: 24,
            step_size: 0.22,
            influence_radius: 4.0,
            kill_distance: 0.35,
            trunk_height: 1.2,
            seed: 7,
            ..Default::default()
        },
    )
    .unwrap();
    let crown_mean_x = |g: &Geometry| -> f32 {
        let xs: Vec<f32> = g
            .positions()
            .iter()
            .filter(|p| p.y > 1.3)
            .map(|p| p.x)
            .collect();
        xs.iter().sum::<f32>() / (xs.len().max(1) as f32)
    };
    let mean_x_base = crown_mean_x(&base_crown);
    let mean_x_weighted = crown_mean_x(&weighted_skel);
    assert!(
        mean_x_weighted > mean_x_base + 0.20 && mean_x_weighted > 0.20,
        "high +X attractor @weight should steer crown growth toward +X (base={mean_x_base}, weighted={mean_x_weighted})"
    );

    // 3. Explicit missing attractor_weight_attrib fails cleanly
    let err = eval_space_colonization(
        &[&seed, &attr_unweighted],
        &SpaceColonizationParams {
            attractor_weight_attrib: Some("nonexistent_w".to_string()),
            ..Default::default()
        },
    );
    assert!(err.is_err());
}
