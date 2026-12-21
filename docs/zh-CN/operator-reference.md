# PolyInvoker 算子参考手册

[English](../operator-reference.md) | **简体中文**

全部 55 个程序化算子均以单一数据源的带标签枚举（`OperatorParams`）定义于 [`crates/polyinvoker-ops/src/lib.rs`](../../crates/polyinvoker-ops/src/lib.rs)，并配套自然语言别名（`delete`、`array`、`tag`、`select`、`autosmooth`、`curve_deform`、`symmetry`、`skin`、`bridge`、`solidify`、`displace_noise`、`bake_ao`、`proximity_mask`、`instance_on_points`、`fracture`、`colliders`、`lathe`、`auto_uv`、`lightmap_uv`、`kit`、`attrib_transfer`、`closest_point`、`planar_regions`、`polyframe`、`inset_curve`、`for_each_piece`、`map_pieces`）以及位于 [`crates/polyinvoker-ops/src/catalog.rs`](../../crates/polyinvoker-ops/src/catalog.rs) 的精选发现目录。

可通过命令行渐进式查看实时 Schema，无需一次性转储整棵并集结构：

```bash
polyi schema list                       # 查看全部 55 个算子及示例的紧凑目录
polyi schema list --category modeling   # 按分类筛选算子目录
polyi schema operators --op bevel       # 查看单个算子的精简 JSON Schema（同样支持别名）
polyi schema operators                  # 导出完整 OperatorParams JSON Schema
```

## 基础图元与 I/O（Primitives & I/O）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `box` | — | 顶点已焊接、法线朝外的六面体盒 | `size`, `center`, `divisions` |
| `grid` | — | 平面细分四边形网格（`xz`、`xy`、`yz`）；`rows` 与 `cols` 为 **顶点数**（`>= 2`，例如 `rows=2, cols=2` 为 1 个四边形，不同于 `box.divisions` 的分段数） | `size`, `rows`, `cols`, `orientation`, `center` |
| `sphere` | — | 法线朝外的二十面体细分球或经纬球（UV sphere） | `kind`, `radius`, `subdivisions`, `rows`, `cols`, `center` |
| `cylinder` | `tube` | 垂直圆柱体或平截头体/圆锥 | `radius`, `radius_top`, `height`, `segments`, `height_segments`, `caps` |
| `import_glb` | — | 纯 Rust `.glb` / `.gltf` 导入器，支持解码 `EXT_meshopt_compression` 与 `KHR_mesh_quantization` | `path`, `node_prefix`, `node_prefixes`, `exclude_prefix`, `exclude_prefixes`, `material_filter`, `weld_distance`, `bounds_min`, `bounds_max` |
| `import_obj` | — | 纯 Rust Wavefront `.obj` 网格与控制曲线导入器，支持可选顶点焊接 | `path`, `weld_distance`, `auto_weld` |

## 建模、选择与阵列（Modeling, Selection & Arrays）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `transform` | — | 写时复制（CoW）TRS 变换、自动对齐（`ground`/`center`/`center_xz`/`ground_center`）与法线变换（支持点分组掩码 `group` 与 `@orient`） | `translate`, `rotate_deg`, `scale`, `uniform_scale`, `pivot`, `group`, `align` |
| `merge` | — | 合并多路输入，使用语义默认值补齐缺失属性列、合并实例化原型，并可选按 `source_attrib` 写入来源槽位编号 | `source_attrib` |
| `duplicate` | `array` | 线性阵列、**按总长自适应填充**（`total_translate`）、**环形阵列**（`radial_total_deg`）或螺旋阵列，写入 `@copynum` 与 `@copyratio` | `count`, `translate`, `total_translate`, `rotate_deg`, `radial_total_deg`, `radial_axis`, `scale`, `uniform_scale`, `pivot`, `cumulative` |
| `triangulate` | — | 对任意 n-gon 多边形执行扇形三角化，同时完整保留所有属性与分组 | *（无）* |
| `fuse` | — | 基于空间哈希的顶点焊接与退化面清理 | `distance` |
| `blast` | `delete`, `filter` | 删除或仅保留（`keep_selected`）所选元素，并紧凑重排所有属性、分组与拓扑 | `group`, `expr`, `domain`, `keep_selected`, `remove_unused_points` |
| `extrude` | — | 水密多边形壳体或闭合曲线直出 3D 实体棱柱挤出（支持第 2..N 路共面内孔曲线零布尔直出多孔板材），支持多阶古典线脚/边框 `steps = [[inset, distance], ...]`，输出 `extrude_front` 与 `extrude_side` 分组，支持逐面/逐点属性场调制 | `group`, `mode`, `distance`, `distance_attrib`, `inset`, `inset_attrib`, `divisions`, `direction`, `individual_faces`, `steps` |
| `subdivide` | — | 线性或 Catmull-Clark 四边形曲面细分，支持 OpenSubdiv 半锐边折痕退火（`crease_angle_deg`、`crease_weight`、`crease_group`、`crease_attrib`） | `mode`, `iterations`, `crease_boundaries`, `crease_angle_deg`, `crease_weight`, `crease_group`, `crease_attrib` |
| `normals` | `autosmooth`, `facet`, `cusp_normals` | 共面片面积加权（Coplanar-Patch FWN `patch_area^weight_power`）、顶角加权、全平滑或硬朗面法线重算，支持二面角折痕、`hard_group` 强制硬缝、`fix_winding` 拓扑绕序朝外修复与翻转 | `mode`, `crease_angle_deg`, `weight_power`, `hard_group`, `group`, `reverse`, `fix_winding` |
| `deform` | `spatial_deform`, `curve_deform`, `spline_deform` | 空间非线性变形（`bend` 圆弧弯曲、`twist` 扭转、`taper` 收分/柱肚 `entasis`、`bulge` 鼓胀、`shear` 斜切）及双输入 Bishop 标架 `curve` 样条包裹，精确传输 `@N` 与实例姿态 | `mode`, `axis`, `up_axis`, `origin`, `span`, `angle_deg`, `curve_twist_deg`, `scale_start`, `scale_end`, `taper_profile`, `entasis`, `factor`, `stretch_to_fit`, `curve_offset`, `group` |
| `mirror` | `symmetry` | 对称平面精确剖切、法线/绕序翻转与中缝流形焊接，输出水密对称网格及 `mirrored_prims` / `mirror_seam` 分组 | `axis`, `origin`, `normal`, `keep_positive`, `clip_plane`, `merge_original`, `weld_seam`, `tolerance` |
| `group_by_bounds` | `select_by_bounds`, `select_box` | 空间 AABB 包围盒选区分组（`point`、`vertex`、`primitive`） | `group_name`, `domain`, `min`, `max`, `invert` |
| `group_by_expr` | `select_by_expr`, `select` | 基于布尔表达式 AST 的条件选区 | `group_name`, `domain`, `expr` |
| `group_combine` | `select_combine` | 分组集合布尔运算（`union`、`intersect`、`subtract`、`invert`）与跨域提升 | `group`, `mode`, `source_a`, `source_b`, `domain`, `promote_domain`, `promote_require_all` |

## 属性、表达式与场（Attributes, Expressions & Fields）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `attrib_create` | `set_attribute`, `tag` | 在 `Point`/`Vertex`/`Primitive`/`Detail` 域创建或覆写强类型常量属性（可选 `group`） | `name`, `domain`, `value`, `attr_type`, `group` |
| `attrib_promote` | `transfer_attribute`, `promote_attribute` | 在不同拓扑域之间聚合提升属性（`average`、`sum`、`min`、`max`、`first`） | `name`, `from_domain`, `to_domain`, `new_name`, `method`, `delete_original` |
| `attrib_expr` | `compute_attribute`, `math`, `wrangle` | 向量/标量 `@attrib` AST 数学表达式求值器（支持 `fbm(pos, octaves)`，严格校验 `octaves` ∈ `1..=12`，以及 `perlin`、`worley`、`curl`） | `domain`, `name`, `expr`, `group` |
| `attrib_noise` | `displace_noise`, `noise` | 确定性 3D `fbm` / `simplex`（`perlin`）/ `ridge` / `worley`（`cellular`）置换或属性场 | `domain`, `name`, `noise_type`, `frequency`, `amplitude`, `octaves`, `lacunarity`, `gain`, `offset`, `bias`, `seed`, `displace_along_normal`, `vector`, `remap_zero_to_one`, `group`, `mask_attrib` |
| `measure` | — | 计算面元 `area`（面积）、`perimeter`（周长）与带符号 3D 二面角顶点 `curvature`（曲率） | `curvature_scale`, `compute_area`, `compute_perimeter`, `compute_curvature` |
| `attrib_blur` | `smooth_attribute` | 尊重 `@material` 接缝的拉普拉斯拓扑属性平滑 | `name`, `domain`, `iterations`, `weight`, `respect_material_seams` |
| `attrib_occlusion` | `bake_ao`, `compute_ao`, `occlusion` | 单输入或双输入 BVH 多射线半球遮蔽（`@ao` 与 `@sky_occlusion`：`0.0` = 完全开敞，`1.0` = 深度遮蔽；孤立凸块请将地面/环境网格接入第 2 输入）及 `@contact_dist` | `samples`, `max_distance`, `bias`, `compute_sky_occlusion`, `compute_contact_dist`, `seed` |
| `attrib_falloff` | `attrib_proximity`, `proximity_mask`, `semantic_mask` | 单输入或双输入 3D 距离衰减遮罩，按 `set`/`add`/`subtract`/`max`/`min`/`multiply` 融合点到网格、折线曲线、点集或 `source_group` 的距离场（可选噪声破边，常用于沿路径清散点或按距离缩放/形变） | `name`, `domain`, `mode`, `inner_radius`, `radius`, `strength`, `exponent`, `noise_amplitude`, `noise_frequency`, `seed`, `clamp_zero_to_one`, `group`, `source_group`, `distance_attrib` |

## 曲线、扫掠与表面寻路（Curves, Sweeps & Surface Routing）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `curve` | `line`, `path` | 程序化折线、Catmull-Rom、Bezier、圆弧（默认水平 `XZ` 平面）、螺旋线、**悬链线（Catenary）** 或闭合建筑/机械截面轮廓（`rounded_rect`、`ngon`、`star`、`gear` 渐开线齿轮） | `mode`, `points`, `start`, `end`, `sag`, `samples`, `closed`, `center`, `radius`, `radius_end`, `height`, `turns`, `start_angle_deg`, `end_angle_deg`, `width`, `depth`, `corner_radius`, `sides`, `inner_radius`, `tooth_taper` |
| `resample` | — | 按等弧长重采样曲线，插值自定义点属性并更新 `@curveu` / `@tangent` | `segment_length`, `segments`, `group` |
| `sweep` | — | 平行传输 Bishop 标架扫掠，支持 `@pscale`/`radius_attrib` 半径场与 `twist_attrib` 扭转场，继承自定义点属性与点分组；双输入截面扫掠时，截面 `+X` 在逆时针（CCW）闭合路径上朝内、在顺时针（CW）路径上朝外（尖锐闭角建议先倒角并 `resample` 以获得干净斜接） | `radius`, `radius_attrib`, `sides`, `scale_start`, `scale_end`, `twist_deg`, `twist_attrib`, `caps`, `material` |
| `revolve` | `lathe` | 将 2D/3D 轮廓曲线绕轴回转生成水密圆柱、花瓶、穹顶或空心器皿（`thickness > 0`）；非完整 `angle_deg` 扫角方向为从 `+X` 绕 `+Y` 向 `-Z` 旋转 | `axis`, `origin`, `segments`, `angle_deg`, `caps`, `thickness`, `crease_angle_deg`, `material` |
| `loft` | `skin`, `bridge` | 异构多截面放样蒙皮（支持不同顶点数如方转八角转圆自动弧长对齐防拧转）或开放面环/选区水密桥接，输出 `loft_skin` 与 `loft_caps` | `interpolation`, `subdivisions`, `profile_samples`, `closed`, `caps`, `align_profiles`, `bridge_group`, `crease_angle_deg`, `material` |
| `shortest_path` | — | 网格表面 Dijkstra 测地线最短路径，支持 `prerefine_max_edge` 粗网格预细分与跨缝桥接 | `start_pos`, `end_pos`, `start_group`, `end_group`, `waypoints`, `cost_attrib`, `normal_offset`, `bridge_distance`, `prerefine_max_edge` |
| `extract_curves` | `boundary_curves`, `feature_edges` | 从网格提取有序折线轮廓（开放边界、分组边界、材质接缝、区域边界、锐角折痕或平面剖切等高线；写出 `@loop_role` 区分 `outer`/`hole`/`open`，可选 `outer_only`） | `mode`, `group`, `attrib`, `angle_threshold_deg`, `plane_origin`, `plane_normal`, `min_length`, `simplify_collinear_deg`, `outer_only` |
| `orient_frame` | `polyframe`, `local_frame` | 计算稳定正交局部标架（`@tangent`、`@N`、`@bitangent`、`@orient`）及曲线直段/拐角分析（`@turn_angle`、`@run_id`、`@run_length`、`curve_straight`、`curve_corners`） | `up_axis`, `use_parallel_transport`, `straight_angle_tol_deg`, `group` |
| `offset_curve` | `inset_curve`, `poly_offset_2d` | 基于纯 Rust Clipper2 对共面闭合曲线执行向内/向外等距偏置或 2D 平面布尔裁剪（`union`、`difference`、`intersect`） | `distance`, `mode`, `join_type`, `miter_limit`, `arc_segments`, `simplify_epsilon`, `plane_normal`, `allow_empty`, `keep_original` |

## 空间分布与实例化（Spatial Placement & Instancing）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `scatter` | — | 分层三角形采样 + 蓝噪声松弛分布，内置偏航/倾斜/缩放随机抖动 | `count`, `density`, `density_attrib`, `seed`, `group`, `relax_iterations`, `yaw_jitter_deg`, `tilt_jitter_deg`, `scale_range` |
| `ray_project` | — | 基于 BVH 射线投射将点吸附或探测到目标几何表面，支持 `hit_group`、`dist_attrib` 与属性迁移 | `direction`, `use_point_normal`, `max_distance`, `bidirectional`, `offset`, `align_normal`, `snap_position`, `hit_group`, `dist_attrib`, `transfer_attribs`, `group` |
| `surface_sample` | `attrib_transfer`, `closest_point` | 双输入 BVH 最近点表面查询，写出 `@closest_P`、`@closest_N`、`@closest_dist`、`@closest_prim` 并迁移目标任意属性与分组 | `domain`, `group`, `target_group`, `max_distance`, `snap_position`, `offset`, `align_normal`, `write_closest_pos`, `write_closest_normal`, `write_closest_dist`, `write_closest_prim`, `hit_group`, `transfer_attribs`, `transfer_groups` |
| `segment_regions` | `connectivity`, `planar_regions` | 将网格按连通壳体（`@part_id`）或带空间平面残差约束的共面平面区域分割并拟合 2D OBB 标架（`@region_id`、`@region_area`、`@region_max_plane_error`、`@region_rms_plane_error`、`@region_planarity`、`@region_size`、`@region_u_len`、`@region_v_len`、`@region_normal`、`@region_centroid`、`@region_orient`，可选 `emit_centers`） | `mode`, `angle_threshold_deg`, `max_plane_deviation_deg`, `max_plane_distance`, `frame_alignment`, `respect_material_seams`, `group`, `min_area`, `attrib_name`, `emit_centers` |
| `copy_to_points` | `instance_on_points`, `scatter_copy` | 单原型或多原型实例化（支持 `pack_instances` 与合并模式），支持 `@orient`/`@N`/`@pscale`/`@scale`、`scale_attrib`、`color_attrib`（`_COLOR_0` 染色）与 `@variant` | `align_to_normal`, `pack_instances`, `group`, `variant_attrib`, `seed`, `yaw_jitter_deg`, `tilt_jitter_deg`, `scale_range`, `scale_attrib`, `color_attrib` |

## 硬表面、布尔运算与物理碰撞体（Hard-Surface, Booleans & Physics Colliders）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `bevel` | — | 流形二面角斜切、内凹古典线脚（`profile < 0.25`）、超椭圆硬棱圆角及共面内凹装甲分缝（`groove_depth > 0`、`only_group_border`、`only_material_seams`），传播上游分组/点属性并输出 `bevel_faces` | `width`, `width_attrib`, `segments`, `profile`, `groove_depth`, `angle_threshold_deg`, `group`, `only_group_border`, `only_material_seams`, `bevel_material`, `clamp_overlap`, `inherit_groups_on_bevel` |
| `thicken` | `solidify`, `shell` | 将开放多边形曲面加厚为带斜接角等厚补偿（`even_thickness`）的水密双侧流形薄壳，输出 `shell_outer`、`shell_inner`、`shell_rim` 分组 | `thickness`, `thickness_attrib`, `offset_ratio`, `even_thickness`, `rim_divisions`, `cap_rim`, `crease_angle_deg`, `inner_material`, `rim_material` |
| `uv_project` | — | 生成无缝连续的 `box`、`triplanar`、`planar`、`cylindrical` 或 `spherical` 顶点 `@uv` | `mode`, `scale`, `axis`, `offset`, `group` |
| `uv_unwrap` | `unwrap_uv`, `auto_uv`, `uv_atlas`, `lightmap_uv` | 纯 Rust 无重叠 `[0,1]` UV 分岛展平（`smart_project` / `conformal` 钳制余切松弛）与 MaxRects 图集排布，支持贴图烘焙（`@uv`）与光照贴图（`target_attrib="uv2"` → `TEXCOORD_1`），输出面元 `@uv_island` | `method`, `angle_limit_deg`, `max_chart_angle_deg`, `split_by_material`, `margin`, `allow_rotate`, `normalize_texel_density`, `target_attrib`, `island_attrib`, `group` |
| `boolean` | — | 精确闭流形 2-manifold CSG（`union`、`subtract`、`intersect`），输出 `boolean_cut` / `boolean_keep` | `mode`, `cut_material`, `crease_angle_deg` |
| `clip` | — | 水密半空间平面或粗糙（`fbm`/`ridge`/`stepped`）剖切拆分（`front`、`back`、`both`），输出 `clip_cut` 分组 | `origin`, `normal`, `keep`, `roughness_amplitude`, `roughness_frequency`, `roughness_style`, `roughness_detail`, `cut_material` |
| `voronoi_fracture` | `fracture`, `shatter` | 生成水密互锁的 Voronoi 破碎块（`target_solid`, `seed_points`），写入 `@piece_id`、`@piece_centroid`、`@piece_extent` 与 `fracture_interior` | `cell_gap`, `roughness_amplitude`, `roughness_frequency`, `roughness_style`, `roughness_detail`, `seed`, `cut_material`, `crease_angle_deg` |
| `sdf_remesh` | `voxel_remesh` | 有向 BVH SDF 平滑并集融合、体积 FBM 噪声、地面裁切与 BCC Surface Nets 提取 | `voxel_size`, `blend_radius`, `iso_offset`, `noise_amplitude`, `ground_clip_y`, `skirt_height`, `material` |
| `convex_decomposition` | `colliders`, `vhacd` | 凹度引导的递归凸包分解，写入 `@collider`、`@collider_part` 与 `@node_name = "collider_i"` | `max_hulls`, `concavity_threshold`, `max_vertices_per_hull`, `prefix`, `tag_node_names` |

## 植被生长、锚点与可复用套件（Botanical Growth, Anchors & Starter Kits）

| 算子 | 别名 | 说明 | 关键参数 |
| :--- | :--- | :--- | :--- |
| `space_colonization` | — | 带默里定律（Murray's Law）半径衰减、吸引子 `@weight`、3D 旋度流场、`trunk_height` 主干引导与 BVH `avoid`/`cling` 的 3D 分枝生长，输出 `@root_dist`、`@branch_depth`、`@branch_tangent`、`branch_roots`、`branch_tips`、`branch_twigs` | `iterations`, `step_size`, `influence_radius`, `kill_distance`, `curl_amplitude`, `curl_frequency`, `attractor_weight_attrib`, `trunk_height`, `murray_exponent`, `obstacle_mode`, `taper_tips` |
| `points_to_markers` | `markers`, `anchors` | 将点集转换为无网格的 glTF/USD 空节点锚点（`@marker`、`@orient`） | `prefix`, `numbered`, `group`, `max_points`, `pick_highest_y`, `orient_mode` |
| `subgraph` | `kit`, `macro` | 可复用的参数化子图模块（支持内联 `inline` 或外部 `.toml`/`.json`），按节点展开并单独缓存 | `path`, `subgraph`, `args` |
| `for_each` | `for_each_piece`, `map_pieces`, `apply_per_region` | 按 `piece_attrib`（`@region_id`、`@part_id` 或 `"__prim"`）将输入 0 拆片，对每片独立求值子图（可选 `align_to_local_frame` + `frame_alignment`、`on_error`/`on_empty` 容错、自动注入 Detail 诊断与缓存并行求值）并确定性合并 | `path`, `subgraph`, `args`, `piece_attrib`, `group`, `align_to_local_frame`, `frame_alignment`, `keep_unselected`, `max_pieces`, `tag_piece_index`, `on_error`, `on_empty` |
