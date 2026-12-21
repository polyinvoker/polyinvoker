# PolyInvoker

**面向 Web（Three.js / Babylon.js）、Unity、Godot 与 AI 智能体的程序化、参数驱动 3D 资产编译器。**  
*一次编写声明式 `.toml` 节点图，毫秒级产出无限差异化 3D 变体、几何智能遮罩旧化细节与凸包物理碰撞体——导出紧凑共享 `.glb` 压缩包或直接运行零胶水纯 Rust WebAssembly 内核，告别重型桌面 DCC 依赖。*

[![CI](https://github.com/polyinvoker/polyinvoker/actions/workflows/ci.yml/badge.svg)](https://github.com/polyinvoker/polyinvoker/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/polyinvoker?color=cb3837)](https://www.npmjs.com/package/polyinvoker)
[![Rust](https://img.shields.io/badge/rust-1.90%2B-informational)](#30-秒快速上手)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](#开源许可)
[![Pure Rust](https://img.shields.io/badge/FFI-Zero%20C%2FC%2B%2B%20Deps-orange)](docs/zh-CN/architecture.md)
[![WASM](https://img.shields.io/badge/wasm32-953%20KiB%20gzip-blue)](examples/threejs/README.md)

[English](README.md) | **简体中文**

PolyInvoker 将 **受 Houdini 启发的 100% 纯 Rust 几何驱动建模内核**（55 个算子，含 `surface_sample`、`segment_regions`、`extract_curves`、`orient_frame`、纯 Rust Clipper2 `offset_curve`、DAG 原生 `for_each`、`import_obj`、面加权法线 `normals`、`deform`、`mirror`、`loft`、`thicken`、纯 Rust `uv_unwrap` 与 `TEXCOORD_1` 光照贴图 UV，零 `cc`/C++ 编译依赖）与 **定量 AI 智能体自检闭环**（`GeoReport` 拓扑与共面闪面体检、`compare_nodes` / `find_first_regression` 节点差分定位、`@allow_float` / `@allow_intersect` 语义豁免、`group_contacts()` 接触断言、`UvStats` / `uv.*` 断言、`attribute_stats` 属性场分布统计、`craft_hints`、声明式 HDA 套件与 `polyi kit verify`、渐进式 MCP Schema 发现、零 GPU 多视图 `Clay` 白模与 `uv-checker` 软光栅）相结合，并为 **Web**、**Godot 4** 与 **Unity** 提供一等直达的交付管线。

---

## 视觉画廊

> 下面每一张图都是 **未经修改的 `polyi` 输出在 Three.js（WebGL2）中的实时渲染**，没有任何后期修图。可以用 [`tools/promo/`](tools/promo/README.md) 自行复现。

![废墟庭院：8 份配方生成的 96 个物件](docs/images/hero_courtyard.webp)

<sub>**废墟庭院**：8 份 `.toml` 配方生成 96 个物件 / 1,741 个 GPU 实例，由 `polyi pack` 去重打包成一个实例化 `.glb`（[`examples/threejs/`](examples/threejs/README.md)）。</sub>

### 一份配方，无限变体

| 同一配方，五个 seed | 每行一份配方，每列一组不同的 seed / `[params]` |
| :---: | :---: |
| ![同一树木配方的 seed 变化](docs/images/seed_sweep.gif) | ![变体墙：树木、碎裂石柱、陶罐、岩石](docs/images/variant_wall.webp) |

### 几何派生的智能遮罩

![前后对比：同一轮廓由 AO、曲率与高度遮罩驱动](docs/images/smart_mask.webp)

<sub>**左**：原始白模。**右**：同一轮廓经遮挡、曲率与高度遮罩驱动 `extrude`、`bevel`、`sweep` 与实例化苔藓后的结果，不使用任何贴图（[`smart_mask_shrine.toml`](examples/showcases/smart_mask_shrine.toml)）。</sub>

### 零贴图纯几何精雕

![零贴图纯几何精雕双件：风化神龛石灯笼与藤蔓星盘纪念碑](docs/images/craft_heroes.webp)

<sub>按 PolyInvoker 六阶段纯几何精雕管线打造的零贴图英雄资产（水密流形、`0` 退化面、`0` 工艺提示、`--target web` 实测）：**左**：[`weathered_shrine_lantern.toml`](examples/showcases/weathered_shrine_lantern.toml)（`32,466` 顶点 / `45,032` 面元、`366` 个 GPU 实例 / `5` 原型、求值 `9.35 ms`、`1.03 MiB` `.glb`、`11/11` 断言全过）；**右**：[`overgrown_astrolabe.toml`](examples/showcases/overgrown_astrolabe.toml)（`34,543` 顶点 / `40,887` 面元、`367` 个 GPU 实例 / `4` 原型、求值 `10.55 ms`、`1.55 MiB` `.glb`、`10/10` 断言全过）。</sub>

### 可直接进仿真的碰撞体

![碎裂石柱与其凸包碰撞体](docs/images/colliders.webp)

<sub>Voronoi 碎裂石柱（左）与其 `convex_decomposition` 凸包（右），可导出为 Godot `-convcolonly`、Unity `UCX_` 或 USD `PhysicsCollisionAPI` 碰撞体（[`fractured_pillar_colliders.toml`](examples/core/fractured_pillar_colliders.toml)）。</sub>

### 入门套件（[`examples/kits/`](examples/kits/README.md)）

| 开放式踏板楼梯 | 框架木箱 |
| :---: | :---: |
| ![楼梯套件](docs/images/kit_staircase.webp) | ![木箱套件](docs/images/kit_crate.webp) |
| `-p steps=14 -p total_rise=3.0` | `-p width=1.6 -p planks=4` |
| **风格化树冠树木** | **切面岩石** |
| ![树木套件](docs/images/kit_tree.webp) | ![岩石套件](docs/images/kit_boulder.webp) |
| `-p seed=8 -p autumn=1.0` | `-p seed=77 -p moss=0.0` |

### Agent 看到的是什么

无头四视图（`polyi render`）加结构化的 `GeoReport`，这就是 AI Agent 用来自检的闭环，而不是靠看截图猜：

<table><tr><td width="46%"><img src="docs/images/agent_4view.png" alt="无头四视图渲染"></td><td>

```json
{
  "node": "pillar_final",
  "counts": { "points": 1674, "primitives": 2916 },
  "bounds": { "min": [-0.73, 0.0, -0.732], "max": [0.731, 2.604, 0.73] },
  "topology_health": {
    "has_nan": false, "is_manifold": true, "is_watertight": true,
    "degenerate_faces": 0, "non_manifold_edges": 0
  },
  "assertions_passed": true,
  "craft_hints": []
}
```

</td></tr></table>

---

## 三大一等引擎目标：Web · Godot 4 · Unity

通过统一预设 `--target web | godot | unity` 直接导出单资产或多变体场景包，单套纯 Rust 内核零引擎锁定：

| 目标平台 | CLI / Pack 预设 | 开箱即用能力 | 极薄官方集成层 |
| :--- | :--- | :--- | :--- |
| **Web** *（Three.js / Babylon / R3F / PlayCanvas）* | `--target web` | 全属性 `KHR_mesh_quantization` + `TEXCOORD_0`/`TEXCOORD_1`（`@uv2`）+ 二进制 `EXT_mesh_gpu_instancing`（`_COLOR_0`）；**静态场景默认走** `691 KiB` gz（`~14 ms`）离线共享包（较 20 份独立原型 `.glb` 缩减 `1.5×`），**实时参数定制器（`25–42 ms`/件）与同配方多地图变体**可选零 COOP/COEP 4-Worker WASM（`953 KiB` gz） | [`examples/threejs/`](examples/threejs/README.md)（`polyinvoker-three.js` + `.d.ts` + Worker 池） |
| **Godot 4** | `--target godot` | 原生 `.glb` + `KHR_mesh_quantization` + 无重叠 `TEXCOORD_1`（`@uv2`）光照贴图 + 自动 **`-convcolonly`** 凸包物理后缀（零脚本自动生成 `StaticBody3D + ConvexPolygonShape3D`）+ `COLOR_0` 与 `MASK` 叶卡 | [`integrations/godot/`](integrations/godot/README.md)（`EXT_mesh_gpu_instancing` → `MultiMeshInstance3D` + 编辑器 `.toml` 编译） |
| **Unity** *（URP / `glTFast`）* | `--target unity` | 原生适配 `glTFast` 量化网格、`TEXCOORD_1`（`@uv2`）光照贴图与 `EXT_mesh_gpu_instancing` + **`UCX_`** 凸包碰撞命名 + 线性 `COLOR_0` 顶点色 | [`integrations/unity/`](integrations/unity/README.md)（`com.polyinvoker.unity` UPM 包：URP 顶点色/叶卡 Shader + 自动 `MeshCollider` + `.polyi`/`.toml` 导入器） |

*（同时继续保留 OpenUSD `.usda` 与 `.obj` 作为通用交换格式。）*

---

## 为什么选择 PolyInvoker？

| 核心能力 | 架构设计 | 实际工程价值 |
| :--- | :--- | :--- |
| **一次建模，批量差异产出且不炸体积** | 顶层 `[params]` + `$eval(...)` 派生表达式 + `polyi pack` 跨变体 `ContentHash` 去重 + 全属性量化与 GPU 实例化 | 8 份纯文本 `.toml` 配方（`32.8 KiB`）产出 20 个原型（96 放置物件 / 1,741 GPU 实例），单包 `1.20 MiB`（`691 KiB` gz、`46` Draw Calls）——较 20 份独立原型 `.glb`（`1.79 MiB`）**小 `1.5×`**、较 96 份逐件导出（`7.26 MiB`）**小 `6.1×`**；同时支持 4-Worker WASM 浏览器端毫秒级热调参（`25–42 ms`）。 |
| **雕塑级纯白模（`Clay`）几何表现力** | 面加权法线 `normals`（FWN）、空间非线性与样条 `deform`、水密焊接对称 `mirror`、异构截面蒙皮 `loft`、等厚斜接 `thicken`、参数化闭合截面 `curve`（`rounded_rect` / `ngon` / `star` / `gear`）、多阶线脚 `extrude.steps`、内凹分缝 `bevel.groove_depth` 及双端三灯摄影棚 `Clay` 白模渲染 | 零贴图纯靠几何结构与光影即可清晰塑造古典哥特肋拱、流线硬表面吊舱与精密齿轮星象仪（`clay_horological_orrery_chronometer.toml`、`clay_gothic_sanctuary_vault.toml`、`clay_aerospace_recon_pod.toml`）。 |
| **几何智能遮罩与属性驱动建模** | 串联 `attrib_occlusion`（`@ao`）、`measure`（`@curvature`）、高度与 3D 噪声，直接驱动 **`extrude`（`distance_attrib`/`inset_attrib`）**、**`bevel`（`width_attrib`）**、**`sweep`（`radius_attrib`/`twist_attrib`）**、**`copy_to_points`（`scale_attrib`/`color_attrib` → `_COLOR_0`）** 与 `revolve` 旋转成形 | 无需外部 PBR 贴图，即可产出凹凸砖石、凹槽断柱、空心陶罐与遮罩青苔实例化。 |
| **几何驱动建模与原生 HDA 套件（`v0.5.0`）** | 跨拓扑语义与分组传播（`boolean`、`clip`、`voronoi_fracture`、`bevel`、`merge.source_attrib`）+ 五大几何驱动原语（`surface_sample`、支持 `max_plane_distance` 与 `world_up` 朝向的 `segment_regions`、`extract_curves`、`orient_frame`、纯 Rust Clipper2 `offset_curve`）+ DAG 原生 `for_each(align_to_local_frame=true)` + 声明式 `[meta]`/`[params.*]`/`[presets.*]` HDA 套件（`polyi kit verify`） | 直接读取未见过的外部 `.glb`/`.obj` 或任意凹多边形轮廓，自动识别平面区域、提取边界并逐面挂载自适应细节组件（5 阶段适应性基准 119/119 全过，含 4 款外部 `.glb` 外壳与 100 随机多拓扑变体，核心生成器重写率 `0.0%`，最大贴合间隙 `<= 0.0012 mm`）。 |
| **定量 AI 智能体闭环与节点差分诊断** | `GeoReport` 拓扑与共面闪面体检（BVH 加速 `floating_components` / `intersecting_pairs` 支持高达 `65,536` 连通分量且永不静默跳过）、**节点级 `polyi diff` / `compare_nodes` 与 `find_first_regression` 首个退化节点定位**、`@allow_float` / `@allow_intersect` / 局部配对 `@allow_intersect_with` 与 `allow_intersect_pairs` 语义豁免、`group_distance()` / `group_contacts()` / `group_count()` 接触断言、**`UvStats` / `uv.*`**、**`attribute_stats`**、**`craft_hints`**、多视图 `Clay` + `uv-checker` 快照与 **五范式 `SKILL.md`** | 智能体可在单次调用内定位破坏拓扑或丢失语义分组的首个 DAG 节点，并通过 `polyi kit verify --extremes --strict` 批量验证生成器极值稳定性。 |
| **100% 纯 Rust 与跨平台逐比特一致** | `manifold-rust`、`parry3d`、`meshopt-pure`（桌面端）、`glam`（`libm` + `scalar-math`）、`libm`、`sha2` | 零 C/C++ 工具链、零 Blender/Python 依赖；同时编译至原生二进制与 `wasm32-unknown-unknown`，实测 Native CLI 与 WebAssembly **20/20 原型 `ContentHash` 逐比特一致**。 |
| **4 域 SoA 写时复制 + 加速增量 DAG** | `Point`、`Vertex`、`Primitive`、`Detail` 列存储 + 自顶向下缓存剪枝、并行槽位表达式虚拟机与分块并行延迟软光栅（`512 MiB` / `1024` 条 LRU） | 复杂节点图求值与多视图出图提速 `2.5×–19×`；在 `mcp` / `serve` / WASM 中调节下游参数或材质，未变上游节点毫秒级命中跳过。 |

---

## 30 秒快速上手

### 通过 `npx` 零安装直接体验

```bash
# 内置交互式 WebGL2 示例：fractured_pillar（默认）、clay_chronometer、smart_mask_shrine、rope_bridge、stone_archway、stylized_tree
npx -y polyinvoker serve --demo --open
npx -y polyinvoker serve --demo clay_chronometer --open

# 独立 Spatial Inspector：一键批量体检任意外部 .glb/.gltf/.obj 或目录并输出 Markdown 质检表
npx -y polyinvoker validate assets/ --glob "*.glb" --profile auto --detect-intersections --strict --summary-md qa.md
```

也可直接在 PR 工作流中接入可复用 **GitHub Action**（完整输入输出参数详见 [docs/spatial-inspector.md](docs/spatial-inspector.md)）：

```yaml
- uses: polyinvoker/polyinvoker@v0.5.0
  with:
    paths: assets/
    glob: "*.glb"
    profile: auto
    strict: "true"
    detect-intersections: "true"
    auto-focus-dir: qa-anomalies
```

零依赖 Python Graph Builder SDK 详见 [sdk/python/README.md](sdk/python/README.md)。也可以直接用 `npx -y polyinvoker mcp --root .` 将带沙箱的有状态 MCP 服务器接入 **Cursor**、**Claude Code** 或 **Antigravity**。预编译二进制同步发布于 [GitHub Releases](https://github.com/polyinvoker/polyinvoker/releases)。

### 从源码编译（Rust >= 1.90）

```bash
cargo install --path crates/polyinvoker-cli

# 按目标引擎一键导出智能遮罩神龛或带凸包物理碰撞体的破损石柱
polyi eval examples/showcases/smart_mask_shrine.toml --target web --out out/shrine_web.glb
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target godot --out out/pillar_godot.glb
polyi eval examples/core/fractured_pillar_colliders.toml --node sim_colliders --target unity --out out/pillar_unity.glb

# 编译 96 物件多变体共享压缩包 + manifest.json
polyi pack examples/threejs/courtyard/ruined_courtyard.pack.toml --target web --out-dir out/courtyard/

# 渲染摄影棚白模 6 视图环拍（orbit6）或正背+法线诊断图（支持 .toml/.json/.glb/.obj）
polyi render examples/showcases/clay_horological_orrery_chronometer.toml --color-mode clay --views orbit6 -o out/orrery_orbit6.png

# 检视定量属性场统计、节点差分、首个退化节点定位与 HDA 套件极值验收
polyi inspect examples/showcases/smart_mask_shrine.toml --sample 4
polyi diff graph.toml --before panel_extrude --after panel_bevel
polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --strict --detect-intersections
polyi schema list                        # 查看全部 55 个算子的紧凑目录
polyi schema operators --op loft         # 查看单个算子或别名的精简 Schema
```

---

## AI 智能体集成（`polyinvoker mcp` + Skill）

PolyInvoker 内置基于 stdio 的有状态 **MCP** 服务器（`polyinvoker mcp --root <DIR>`）与官方技能文件 [`skills/polyinvoker/SKILL.md`](skills/polyinvoker/SKILL.md)：

- `list_operators` / `get_operator_schema(op=...)` — 55 个算子及自然语言别名的低 Token 渐进式发现。
- `eval_graph` / `patch_node`（`set_params` / `upsert` / `remove` / `rename` / `batch` / `checkpoint` / `restore` / `rollback_on_failure` / `set_output`）— 内存 LRU 会话增量求值（`512 MiB` / `1024` 条，`64` 会话），支持 `save_path` 与 `compact_report`。
- `inspect_node` / `compare_nodes` / `find_first_regression` / `validate_asset` / `verify_kit` / `render_sheet`（`views="quad"|"turntable"|"orbit6"|"diagnostic"`，`color_mode="clay"|...`）/ `export_asset(target="web"|"godot"|"unity", verify_roundtrip=true, ...)` / `close_session` — 12 个 MCP 工具全面覆盖 `GeoReport` / `NodeDiffReport` / `RegressionReport` / `ValidationReport` / `KitVerifyReport`、多视图快照与无损往返校验导出。

```json
{
  "mcpServers": {
    "polyinvoker": {
      "command": "npx",
      "args": ["-y", "polyinvoker", "mcp", "--root", "."]
    }
  }
}
```

---

## 仓库结构

- [`crates/polyinvoker-geo`](crates/polyinvoker-geo) — 4 域 SoA 写时复制 `Geometry` 内核与 CSR 拓扑。
- [`crates/polyinvoker-ops`](crates/polyinvoker-ops) — 全部 55 个程序化算子（含几何驱动 `surface_sample`、`segment_regions`、`extract_curves`、`orient_frame`、纯 Rust Clipper2 `offset_curve`、`for_each`、`import_obj`、面加权 `normals`、`deform`、`mirror`、`loft`、`thicken`、纯 Rust `uv_unwrap`、`revolve` 与场驱动 `extrude`/`bevel`/`sweep`/`copy_to_points`）、别名与目录（[中文参考](docs/zh-CN/operator-reference.md)）。
- [`crates/polyinvoker-dag`](crates/polyinvoker-dag) — Graph IR 解析（`[meta]`、富参数 `[params.*]`、`[presets.*]`、`$eval(...)`）、`subgraph` 宏、DAG 原生 `for_each` 分片迭代、`compare_nodes`/`find_first_regression` 与 LRU 缓存（[规范](docs/graph-ir.md)）。
- [`crates/polyinvoker-inspect`](crates/polyinvoker-inspect) — 拓扑与共面闪面体检、`UvStats`（`uv.*` 断言）、`attribute_stats`、`craft_hints`、`attrib.*` 断言与多视图（`quad`/`turntable`/`orbit6`/`diagnostic`）`Clay` 白模 + `uv-checker` 软件渲染器。
- [`crates/polyinvoker-io`](crates/polyinvoker-io) — Meshopt glTF 与纯 Rust `.obj` 导入、量化/实例化 `.glb`（`TEXCOORD_0` + `TEXCOORD_1` `@uv2`）与 `polyi pack` 打包器、`--target web|godot|unity` 预设、`.obj` 与 `.usda`（`primvars:st` / `primvars:st1`）。
- [`crates/polyinvoker-wasm`](crates/polyinvoker-wasm) — 零胶水纯 Rust `wasm32-unknown-unknown` 运行时（`953 KiB` gzip-9，与原生 CLI 逐比特 `ContentHash` 一致）。
- [`crates/polyinvoker-cli`](crates/polyinvoker-cli) — 原生 `polyinvoker` / `polyi` CLI、`pack` 打包、`serve` 工作室与 MCP 服务器。
- [`examples/threejs`](examples/threejs/README.md) — Three.js 可复用 ES Module + `.d.ts` 库、4-Worker 流式 WASM 池与 96 物件庭院示例。
- [`integrations/godot`](integrations/godot/README.md) — Godot 4 插件（`EXT_mesh_gpu_instancing` → `MultiMeshInstance3D` + `.toml` 编辑器编译）。
- [`integrations/unity`](integrations/unity/README.md) — Unity UPM 包（`com.polyinvoker.unity`：URP 顶点色/叶卡 Shader、`UCX_` 凸包碰撞后处理、`.polyi`/`.toml` 导入器）。
- [`examples/kits`](examples/kits) · [`examples/core`](examples/core) · [`examples/showcases`](examples/showcases) — 入门套件、纯几何白模与精雕旗舰案例（`clay_horological_orrery_chronometer.toml`、`clay_gothic_sanctuary_vault.toml`、`clay_aerospace_recon_pod.toml`、`overgrown_astrolabe.toml`、`weathered_shrine_lantern.toml`）、旋转废墟套件、智能遮罩神龛与覆藤废墟案例。
- [`sdk/python`](sdk/python/README.md) — 零依赖纯 Python Graph Builder SDK（`Graph`、`Subgraph`、`PolyInvoker`、持久会话 `McpClient`、高阶 CAD 构建器与 `$eval` 数学助手）。
- [`action.yml`](action.yml) · [`docs/spatial-inspector.md`](docs/spatial-inspector.md) — 可复用 GitHub Action 与独立批量 Spatial Inspector CLI 文档。
- [`skills/polyinvoker`](skills/polyinvoker/SKILL.md) · [`docs/zh-CN/architecture.md`](docs/zh-CN/architecture.md) · [`docs/zh-CN/contributing.md`](docs/zh-CN/contributing.md) · [`SECURITY.md`](SECURITY.md)

---

## 灵感来源与致敬

PolyInvoker 的设计与实现深受多个先驱生态系统的启发：

- **[SideFX Houdini](https://www.sidefx.com/)** — 开创了 4 域属性流（`Point`、`Vertex`、`Primitive`、`Detail`）、程序化算子 DAG 以及由属性驱动的建模工作流，使复杂拓扑编辑得以无损可追溯。
- **[Blender](https://www.blender.org/)** *（Geometry Nodes）* — 将修改器式的程序化积木体验带给专业视效工作室之外的广大独立创作者与游戏开发者。
- **[Sculta](https://sculta3d.com/)** — 启发了“纯 Rust 无头编译器 + 有状态 MCP + 零 GPU 四视图自检”这套极速智能体 3D 工作流闭环。

## 开源许可

本项目采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双重许可，您可任选其一使用。

*Houdini、Blender、Sculta、Unity、Godot、Three.js、Babylon.js、OpenUSD 以及文中提及的所有其他产品名称均属于其各自所有者的商标或产品名称；PolyInvoker 为独立开源项目，与上述任何实体均无从属或背书关系。*
