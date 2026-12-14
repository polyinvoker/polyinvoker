# 向 PolyInvoker 贡献代码

[English](../../CONTRIBUTING.md) | **简体中文**

感谢您考虑为 **PolyInvoker** 贡献力量！

## 架构不变量

1. **100% 纯 Rust 内核（零 C/C++ FFI）**：
   默认工作区 Crate 严禁依赖原生 C/C++ 库（`cmake`、`bindgen`、C++ 工具链，通过 `cargo tree -i cc` 验证为空）。所有几何内核（`manifold-rust`、`parry3d`、`meshopt-pure`、`glam`、`sha2`）均运行在安全 Rust 之上，保障 `cargo install` 开箱即用，且 `polyinvoker-geo` 保持零文件 I/O 以面向未来 `wasm32` 路线图目标。
2. **引擎无关内核**：
   核心 Rust 算子必须保持严格领域中立。切勿将特定游戏项目的着色器通道约定或材质语义硬编码进 `polyinvoker-ops` 或 `polyinvoker-io`；自定义的着色与玩法管线应通过通用属性以及可复用的 `examples/modules/*.toml` 子图来表达。
3. **Schema 单一数据源与目录一致**：
   `crates/polyinvoker-ops` 中的每个算子参数结构体都必须派生 `Serialize`、`Deserialize`、`JsonSchema`（并标注 `#[serde(deny_unknown_fields)]`），注册到 `OperatorParams`（附带通俗文档注释与别名），并在 `catalog.rs` 中注册一条经过验证的最小示例，从而自动暴露给 `polyinvoker schema list`、`polyinvoker schema operators` 与 `polyinvoker mcp`。
4. **写时复制（CoW）SoA 纪律**：
   在修改 `polyinvoker-geo` 前请务必仔细阅读 [docs/zh-CN/architecture.md](architecture.md)。仅修改点坐标或单个属性时，切勿无故克隆底层拓扑缓冲区。

## 提交前验证清单

所有 Pull Request 均须在 **Rust >= 1.90** 下通过格式、静态检查、文档与工作区全量测试：

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTFLAGS="-D warnings" cargo test --workspace
```

对于新增建模、布尔/破碎或 I/O 代码：
- 对不受信任输入做好防无限分配、递归深度与非有限数保护（`EvalLimits`），并保持 MCP `--root` 沙箱与 `serve` HTTP 安全边界（详见 [SECURITY.md](../../SECURITY.md)）。
- 校验输出不变量（`out.validate()?`）并补充拓扑健康检查（`has_nan == false`、`degenerate_faces == 0`，适用场景下保证严格的封闭 2-流形边配对）。
- 使用 `OpError::group_not_found` 与 `OpError::attrib_not_found` 输出可操作的最近似拼写诊断信息。
- 验证导出的 `.glb` / `.usda` 往返解析正确性，并同步更新 [docs/zh-CN/operator-reference.md](operator-reference.md)（测试会自动校验文档与 Schema 字段一致）及各语言版本。

请遵守项目的 [行为准则](../../CODE_OF_CONDUCT.md)。
