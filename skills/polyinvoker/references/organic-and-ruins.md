# Organic Growth, Botanical Canopies & Weathered Ruin Recipes

Load this reference **only** when the user explicitly requests organic trees, climbing vines/lianas, boulders, fractured masonry, or weathered ruins. Never apply chips, moss, cracks, rubble, or Voronoi fractures to clean architectural kits, industrial hardware, modern products, furniture, or low-poly stylized game props.

## 1. Space Colonization Trees, Roots & Climbing Vines

1. **Guided Trunk & Branch Skeleton (`space_colonization`)**:
   - Port order (`input_roles`): `["seed_root_points", "attractor_points", "optional_obstacle_mesh"]`.
   - Use `trunk_height` to guide clean vertical bole rise before crown divergence, `curl_amplitude` + `curl_frequency` for organic wind-swept flow, `murray_exponent = 2.2..2.6` for natural branch radius tapering (`@pscale`), and `attractor_weight_attrib = "weight"` to bias crown asymmetry.
   - For climbing lianas/roots over masonry or rock obstacles, pass the host mesh as input #3 with `obstacle_mode = "cling"` (or `"avoid"` for free-standing trees near walls).
2. **Sweeping & Ground Seating**:
   - Pipe `space_colonization` into `sweep(sides = 8..12, caps = true)` (automatically reads `@pscale` for branch thickness) and `clip(origin = [0, 0, 0], normal = [0, 1, 0], keep = "front")` so basal roots seat flush on `Y = 0.0`.
3. **Production Foliage Canopies**:
   - Isolated branch tips via `group = "branch_tips"` / `"branch_twigs"`.
   - Prefer open bent crossed foliage cards (`grid(rows = 3, cols = 3)` arched via `attrib_expr`, `[0, 1]` UV0, spherical dome `@N`, `@double_sided = true`, `@alpha_cutoff = 0.45` emitting glTF `alphaMode: "MASK"` & USD `opacityThreshold`), stamped via `copy_to_points(pack_instances = true, align_to_normal = true, yaw_jitter_deg = 180.0, tilt_jitter_deg = 25.0, scale_range = [0.75, 1.30])`.

## 2. Voronoi Masonry Fracture & Weathered Stone Craft

1. **Ordering Rule (`blast` BEFORE Ground `clip`)**:
   - `voronoi_fracture` (`inputs = ["target_solid", "seed_points"]`) writes `@piece_id`, `@piece_centroid`, `@piece_extent`, and group `fracture_interior`.
   - Always `blast` removed/collapsed Voronoi chunks *before* running a ground `clip(Y = 0)`: newly capped `clip_cut` faces do not inherit `@piece_centroid`, and chained `clip` overwrites `clip_cut`.
2. **Believable Stone Chipping & Strata**:
   - Pre-erode outer stone surfaces lightly with masked `attrib_noise` (`fbm` + `worley`), keeping `Y = 0` grounding planes flat via `smoothstep(0.03, 0.20, @P.y)` mask.
   - For crisp small-scale masonry chips on `clip`, use `roughness_style = "ridge"`, `roughness_amplitude >= 0.04`, `roughness_frequency >= 12.0`, `roughness_detail = 3` (use `"stepped"` for layered sedimentary rock or brick courses).
   - When slightly displacing/rotating rubble chunks around `@piece_centroid`, transform Vertex `@N` identically and clamp vertical drop so chunks rest in physical contact (`floating_components == 0`).

## 3. Weathered 3-Frequency `@Cd` Patina (Non-Clay Mode Only)

When vertex-colored PBR output (rather than pure white-model `Clay`) is requested for outdoor ruins:
- Bake cross-part and ground-contact occlusion via 2-input `attrib_occlusion(inputs = ["ruin_merged", "ground_grid"], samples = 16..24)` (`@ao` and `@sky_occlusion`: `0.0` = open, `1.0` = occluded) plus `measure(compute_curvature = true)`.
- Combine macro `@ao` + vertical dampness gradient, meso thresholded `fbm` moss/lichen patches (`attrib.point.moss_mask.std_dev > 0.05`), and micro convex `@curvature` arris wear + crevice darkening in linear RGB `[0.02..0.85]`.
