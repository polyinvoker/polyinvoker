# Everyday Parameterized Starter Kits

**English** ([Detailed Guide](../../docs/kits.md)) | [简体中文](../../docs/zh-CN/kits.md)

These templates are ready-to-tweak building blocks for creators and AI Agents. Each file declares plain-language `[params]` at the top so you can adjust dimensions, counts, materials, or random seeds without reading or rewriting node graphs.

| Kit | Exposed `[params]` | Try It |
| :--- | :--- | :--- |
| [staircase.toml](staircase.toml) | `steps`, `width`, `total_rise`, `total_run`, `tread_thickness`, `tread_overhang`, `stringer_depth`, `stringer_thickness`, `railing_height`, `seed` | `polyi eval examples/kits/staircase.toml -p steps=14 -p total_rise=3.0 -p total_run=4.2 --out out/stairs.glb` |
| [stone_archway.toml](stone_archway.toml) | `wall_width`, `wall_height`, `wall_thickness`, `opening_width`, `opening_height`, `bevel_width`, `material` | `polyi eval examples/kits/stone_archway.toml -p opening_width=2.0 --out out/arch.glb` |
| [wooden_crate.toml](wooden_crate.toml) | `width`, `height`, `depth`, `planks`, `board`, `batten`, `gap`, `skid_height`, `seed` | `polyi eval examples/kits/wooden_crate.toml -p width=1.6 -p height=0.7 -p planks=4 --out out/crate.glb` |
| [stylized_boulder.toml](stylized_boulder.toml) | `seed`, `radius`, `squash`, `lumpiness`, `facet_depth`, `moss` | `polyi eval examples/kits/stylized_boulder.toml -p seed=77 -p radius=1.2 -p moss=0.0 --out out/rock.glb` |
| [stylized_tree.toml](stylized_tree.toml) | `seed`, `trunk_height`, `crown_radius`, `crown_height`, `clumps`, `clump_size`, `autumn` | `polyi eval examples/kits/stylized_tree.toml -p seed=8 -p crown_radius=1.9 -p autumn=1.0 --out out/tree.glb` |
