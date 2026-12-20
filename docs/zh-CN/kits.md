# 日常参数化入门套件指南

[English](../kits.md) ([目录说明](../../examples/kits/README.md)) | **简体中文**

[`examples/kits/`](../../examples/kits/) 中的入门套件是自包含的参数化几何积木，旨在让创作者与 AI 智能体无需阅读或重写内部 DAG 节点图，即可直接定制尺寸、数量、材质与随机种子。

## 内置套件一览

| 套件 | 暴露的 `[params]` 参数 | 快速命令 |
| :--- | :--- | :--- |
| [`industrial_vent_panel.toml`](../../examples/kits/industrial_vent_panel.toml) | `width`, `height`, `frame_width`, `frame_depth`, `louver_pitch`, `louver_thick`, `rib_width`, `rib_spacing`, `bolt_pitch`, `bolt_radius`, `bevel_width` | `polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --strict --detect-intersections` |
| [`hull_panel_outfitter.toml`](../../examples/kits/hull_panel_outfitter.toml) | `hull_sides`（`4`/`6`/`8`）, `hull_radius`, `hull_height`, `top_taper`, `edge_margin`, `frame_width`, `frame_depth`, `louver_pitch`, `bolt_pitch` | `polyi eval examples/kits/hull_panel_outfitter.toml --preset octagonal_pod --out out/hull.glb` |
| [`staircase.toml`](../../examples/kits/staircase.toml) | `steps`, `width`, `total_rise`, `total_run`, `tread_thickness`, `tread_overhang`, `stringer_depth`, `stringer_thickness`, `railing_height`, `seed` | `polyi eval examples/kits/staircase.toml --preset grand_lobby --out out/stairs.glb` |
| [`stone_archway.toml`](../../examples/kits/stone_archway.toml) | `wall_width`, `wall_height`, `wall_thickness`, `opening_width`, `opening_height`, `bevel_width`, `material` | `polyi eval examples/kits/stone_archway.toml --preset grand_gate --out out/arch.glb` |
| [`wooden_crate.toml`](../../examples/kits/wooden_crate.toml) | `width`, `height`, `depth`, `planks`, `board`, `batten`, `gap`, `skid_height`, `seed` | `polyi eval examples/kits/wooden_crate.toml --preset long_cargo --out out/crate.glb` |
| [`stylized_boulder.toml`](../../examples/kits/stylized_boulder.toml) | `seed`, `radius`, `squash`, `lumpiness`, `facet_depth`, `moss` | `polyi eval examples/kits/stylized_boulder.toml --preset bare_monolith --out out/rock.glb` |
| [`stylized_tree.toml`](../../examples/kits/stylized_tree.toml) | `seed`, `trunk_height`, `crown_radius`, `crown_height`, `clumps`, `clump_size`, `autumn` | `polyi eval examples/kits/stylized_tree.toml --preset autumn_oak --out out/tree.glb` |

## HDA 套件元信息查询与极值压力测试（`polyi kit`）

全部 7 套套件均内置声明式 `[meta]`、带上下限/步进/枚举的 `[params.<name>]` 与命名 `[presets.*]`，支持单命令自检与全预设/极值自动验收：

```bash
polyi kit info examples/kits/industrial_vent_panel.toml
polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --random 10 --strict --detect-intersections --format markdown
```

## 交互式滑块预览（`polyi serve`）

直接针对任意套件启动锁定本地回环地址的 WebGL2 预览工作室，拖动由 `[params]` 自动生成的参数滑块，并一键下载 `.glb` 或 `.usda`：

```bash
# 无需克隆仓库，直接启动内置示例（fractured_pillar、smart_mask_shrine、rope_bridge、stone_archway、stylized_tree、clay_chronometer）
polyi serve --demo --open
# 或打开任意本地套件文件
polyi serve examples/kits/staircase.toml --open
```

`polyi serve` 默认使用内嵌的全离线 WebGL2 视口（`--renderer offline`）。如需启用可选的 CDN Three.js 渲染后端，可传入 `--renderer threejs`。

## 无头渲染与拓扑检视

```bash
# 检视拓扑健康度遥测信息，并采样前 8 行属性电子表格数据
polyi inspect examples/kits/stone_archway.toml -p opening_width=2.0 --sample 8

# 渲染自定义 1024x1024 四视图 PNG 检视板（支持 material、cd-rgb、cd-a 或 normal 着色模式）
polyi render examples/kits/wooden_crate.toml --out out/crate_norm.png --color-mode normal --size 1024
```

## 编写自定义套件

每个入门套件均遵循 [Graph IR 规范](../graph-ir.md)：

1. 在顶层 `[params]` 下声明直观可读的默认参数（数值、布尔值、字符串或三维向量）。
2. 在 `[nodes.*]` 中通过 `"$name"`（保留原类型替换）或 `"${name}"`（表达式/字符串内插值）引用参数。
3. 指定 `[output].target` 并声明几何不变量断言（如 `has_nan == false`、`degenerate_faces == 0`、`bbox.min.y >= -0.001`）。
