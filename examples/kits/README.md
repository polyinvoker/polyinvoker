# Everyday Parameterized Starter Kits

**English** ([Detailed Guide](../../docs/kits.md)) | [简体中文](../../docs/zh-CN/kits.md)

These templates are ready-to-tweak building blocks for creators and AI Agents. Each file declares plain-language `[params]` at the top so you can adjust dimensions, counts, materials, or random seeds without reading or rewriting node graphs.

| Kit | Exposed `[params]` | Try It |
| :--- | :--- | :--- |
| [industrial_vent_panel.toml](industrial_vent_panel.toml) | `width`, `height`, `frame_width`, `frame_depth`, `louver_pitch`, `louver_thick`, `rib_width`, `rib_spacing`, `bolt_pitch`, `bolt_radius`, `bevel_width` | `polyi kit verify examples/kits/industrial_vent_panel.toml --extremes --strict --detect-intersections` |
| [hull_panel_outfitter.toml](hull_panel_outfitter.toml) | `hull_sides` (`4`/`6`/`8`), `hull_radius`, `hull_height`, `top_taper`, `edge_margin`, `frame_width`, `frame_depth`, `louver_pitch`, `bolt_pitch` | `polyi eval examples/kits/hull_panel_outfitter.toml --preset octagonal_pod --out out/hull.glb` |
| [staircase.toml](staircase.toml) | `steps`, `width`, `total_rise`, `total_run`, `tread_thickness`, `tread_overhang`, `stringer_depth`, `stringer_thickness`, `railing_height`, `seed` | `polyi eval examples/kits/staircase.toml --preset grand_lobby --out out/stairs.glb` |
| [stone_archway.toml](stone_archway.toml) | `wall_width`, `wall_height`, `wall_thickness`, `opening_width`, `opening_height`, `bevel_width`, `material` | `polyi eval examples/kits/stone_archway.toml -p opening_width=2.0 --out out/arch.glb` |
| [wooden_crate.toml](wooden_crate.toml) | `width`, `height`, `depth`, `planks`, `board`, `batten`, `gap`, `skid_height`, `seed` | `polyi eval examples/kits/wooden_crate.toml -p width=1.6 -p height=0.7 -p planks=4 --out out/crate.glb` |
| [stylized_boulder.toml](stylized_boulder.toml) | `seed`, `radius`, `squash`, `lumpiness`, `facet_depth`, `moss` | `polyi eval examples/kits/stylized_boulder.toml -p seed=77 -p radius=1.2 -p moss=0.0 --out out/rock.glb` |
| [stylized_tree.toml](stylized_tree.toml) | `seed`, `trunk_height`, `crown_radius`, `crown_height`, `clumps`, `clump_size`, `autumn` | `polyi eval examples/kits/stylized_tree.toml -p seed=8 -p crown_radius=1.9 -p autumn=1.0 --out out/tree.glb` |
