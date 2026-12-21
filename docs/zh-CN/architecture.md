# PolyInvoker 架构概览

[English](../architecture.md) | **简体中文**

PolyInvoker 将 **受 Houdini 启发的纯 Rust 程序化几何内核**与 **零 DCC 门槛的声明式表层**结合在一起，专为人类创作者与自主 AI 智能体打造。节点图能够解析顶层参数（`[params]`），在会话级内存内容寻址缓存之上确定性执行，并直接返回结构化的拓扑健康遥测与无头四视图快照，无需依赖笨重的桌面应用或脆弱的 UI 自动化脚本。

```
创作者 / AI 智能体（参数化套件或 JSON/TOML GraphIr + 断言）
        │
        ▼
CLI (`polyinvoker` / `polyi`)、`serve` WebGL2 预览工作室与 MCP 服务器 (`polyinvoker-cli`)
  ├── 渐进式算子发现 (`list_operators`, `get_operator_schema(op=...)`)
  ├── 四视图软件光栅化渲染与剖面框局部聚焦 (`polyinvoker-inspect`)
  └── `.glb` / `.gltf` / `.obj` / `.usda` 导入导出与预览服务 (`polyinvoker-io`, `serve`, `--root` 沙箱)
        │
        ▼
会话级内容寻址增量 DAG (`polyinvoker-dag`)
  ├── 顶层 `[params]` 覆盖绑定 + 递归 `subgraph` 宏展开
  └── 基于 `(op_json, input_hashes)` 的内容寻址 SHA-256 有界节点缓存（`512 MiB` / `1024` 条 LRU）
        │
        ▼
纯 Rust SoA 写时复制几何内核 (`polyinvoker-geo` + `polyinvoker-ops`)
```

## Crate 模块拓扑

| Crate | 核心职责 | 关键依赖 |
| :--- | :--- | :--- |
| `polyinvoker-geo` | 4 域 SoA 几何模型（`Point`、`Vertex`、`Primitive`、`Detail`）、基于 `Arc` 的写时复制属性列、CSR 邻接拓扑、`ElementGroup` 掩码、确定性 `ContentHash`（纯 Rust SHA-256） | `glam`、`sha2`、`schemars`、`serde` |
| `polyinvoker-ops` | 55 个程序化算子（含几何驱动 `surface_sample`、`segment_regions`、`extract_curves`、`orient_frame`、纯 Rust Clipper2 `offset_curve`、`for_each`、`import_obj` 以及自然语言别名与精选发现目录）、并行槽位绑定 `@attrib` AST 表达式虚拟机（支持 `in_group`、`detail`、`@rel_P`、`@bbox_*`）、精确 CSG（`manifold-rust`）、BVH 射线查询与凸包（`parry3d`）、面加权 `normals`、`deform`、`mirror`、`loft`、`thicken`、纯 Rust `uv_unwrap` 自动分岛展平与 MaxRects 排布、空间定殖生长算法、上下文分组与属性诊断 | `manifold-rust`、`parry3d`、`rayon`、`glam`、`libm` |
| `polyinvoker-dag` | 声明式 TOML/JSON `GraphIr`、HDA `[meta]` / 有界 `[params.*]` / `[presets.*]` 套件、递归 `subgraph` 展开与并行 `for_each` 分块子图、拓扑排序执行、增量内容寻址缓存、`compare_nodes` 与 `find_first_regression` | `toml`、`serde_json`、`rayon` |
| `polyinvoker-inspect` | 纯 Rust 拓扑健康与共面闪面分析器（流形性、水密性、环绕方向、退化面、悬浮连通分量检查）、`UvStats` 与 `uv.*` 断言、属性场分布统计与 `craft_hints`、断言验证器、分块并行多视图（`quad`/`turntable`/`orbit6`/`diagnostic`）`Clay` 白模与 `uv_checker` 软件光栅渲染器 | `png`、`glam` |
| `polyinvoker-io` | Meshopt `EXT_meshopt_compression` 与 `KHR_mesh_quantization` 导入器（`meshopt-pure`）、纯 Rust `.obj` 导入器、glTF 2.0 `.glb`/`.gltf` 导出器（`TEXCOORD_0` `@uv` 与 `TEXCOORD_1` `@uv2`、`@node_name`、`EXT_mesh_gpu_instancing`、共享原型 `pack`、`extras`）、OpenUSD `.usda`（`PolyInvokerRoot`、`primvars:st` / `primvars:st1`、`PointInstancer`、`UsdPhysics.CollisionAPI`）、`.obj` | `meshopt-pure`、`serde_json` |
| `polyinvoker-wasm` | 零胶水纯 Rust `wasm32-unknown-unknown` 运行时（排除 `meshopt-pure`），与原生 CLI 保持逐比特 `ContentHash` 一致，面向 Three.js / Web Worker 实时编译 | `polyinvoker-dag`、`polyinvoker-io` |
| `polyinvoker-cli` | 原生 CLI（`polyinvoker` 及短别名 `polyi`）、`pack`、锁定回环的本地 `serve` WebGL2 预览服务器，以及受 `--root` 沙箱约束的有状态 `polyinvoker mcp` JSON-RPC 2.0 服务器 | `clap`、`anyhow` |

## 4 域 SoA 内存模型

`Geometry` 将顶点位置及强类型属性列（`F32`、`I32`、`Bool`、`Vec2`、`Vec3`、`Vec4`、`Quat`、`String`）保存在带写时复制（CoW）语义的 `Arc<Vec<T>>` 包装器中，横跨以下 4 个拓扑域：

- **Point（点域）**：3D 空间中的几何顶点（如 `@P`、`@N`、`@pscale`、`@orient`、`@root_dist`、`@Cd`、`@marker`）。
- **Vertex（面顶点域）**：每个多边形角点上的独有属性（如接缝拆分的 `@uv` → `TEXCOORD_0`、第二套光照贴图 UV `@uv2` → `TEXCOORD_1`、硬边拆分的 `@N`）。
- **Primitive（面元域）**：多边形、折线或打包实例（如 `@material`、`@node_name`、`@piece_id`、`@collider`、`@collider_part` 以及通用 `extra_<key>` glTF/USD 透传属性）。
- **Detail（全局细节域）**：整张几何图共享的全局元数据（如 `gltf_extras_json` 或汇总后的总表面积等）。

克隆一份 `Geometry` 会以 $O(1)$ 时间复杂度共享所有未修改的缓冲区；像 `transform` 或 `attrib_expr` 这类算子仅会对真正发生变化的列触发 `Arc::make_mut`。

## 依赖边界与可提升点说明

- **彻底零 `cc` 依赖树与后续 SIMD 哈希性能优化空间**：全套几何、物理、glTF/USD 导入导出、光栅渲染与内容哈希 Crate 均为 100% 纯 Rust 实现，工作区已**彻底清除 `cc` 构建依赖**（`cargo tree -i cc` 输出为空）。当前内容寻址哈希由 `polyinvoker_geo::{ContentHash, ContentHasher}` 统一封装纯 Rust `sha2` 实现，并在 `attr.rs` 按标量 4 字节做规范化循环写入。作为后续的性能优化方向，可在不改动任何下游 Crate API 的前提下，在 `ContentHasher` 背后按需引入可选的 C/汇编 SIMD 加速特性（如重新引入可选 `blake3` 或 `sha2/asm` feature），并把 `attr.rs` / `topology.rs` 改为整段连续切片批量哈希，在“默认零 `cc` 纯净构建”与“大型场景极速哈希”之间按需切换。
