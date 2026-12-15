#!/usr/bin/env bash
# Bakes every .glb used by the promo render studio from UNMODIFIED repository recipes.
# Output: out/promo/glb/ (git-ignored). Requires a release build of the CLI.
#
#   cargo build --release -p polyinvoker-cli
#   tools/promo/bake.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
POLYI="${POLYI:-$ROOT/target/release/polyi}"
OUT="$ROOT/out/promo/glb"
REC="$ROOT/examples/threejs/courtyard/recipes"
mkdir -p "$OUT"
cd "$ROOT"

bake() { # bake <out_name> <graph> [polyi eval args...]
  local name="$1" graph="$2"; shift 2
  "$POLYI" eval "$graph" "$@" --gpu-instancing --out "$OUT/$name.glb" --compact > "$OUT/$name.report.json"
  printf '  %-28s %s\n' "$name" "$(python3 -c "import json,sys;d=json.load(open('$OUT/$name.report.json'));print(d['counts']['points'],'pts',d['counts']['primitives'],'prims','assert',d['assertions_passed'])")"
}

echo "== hero: ruined courtyard pack"
"$POLYI" pack examples/threejs/courtyard/ruined_courtyard.pack.toml --out-dir "$OUT/courtyard" --compact > "$OUT/courtyard.summary.json"

echo "== hero singles"
bake tree_hero        "$REC/courtyard_tree.toml"
bake amphora_hero     "$REC/courtyard_amphora.toml"
bake lantern_hero     "$REC/courtyard_lantern.toml"
bake pillar_hero      "$REC/courtyard_pillar.toml"
bake column_hero      "$REC/courtyard_column.toml"

echo "== starter kits"
bake kit_staircase    examples/kits/staircase.toml
bake kit_crate        examples/kits/wooden_crate.toml
bake kit_tree         examples/kits/stylized_tree.toml
bake kit_boulder      examples/kits/stylized_boulder.toml

echo "== sculpted zero-texture showcases"
bake hero_astrolabe   examples/showcases/overgrown_astrolabe.toml
bake hero_lantern     examples/showcases/weathered_shrine_lantern.toml

echo "== smart masks + colliders"
"$POLYI" eval examples/showcases/smart_mask_shrine.toml --node before_after_comparison --gpu-instancing --out "$OUT/smart_mask_compare.glb" --compact > /dev/null
bake pillar_visual    examples/core/fractured_pillar_colliders.toml
bake pillar_colliders examples/core/fractured_pillar_colliders.toml --node sim_colliders -p max_colliders=10

echo "== variant wall (row = one recipe, column = different seed / params)"
i=0
for args in "seed=77 curl_amp=0.36 wind_bias=0.55 trunk_height=1.65" \
            "seed=19 curl_amp=0.54 wind_bias=-0.80 trunk_height=1.50" \
            "seed=104 curl_amp=0.28 wind_bias=0.25 trunk_height=2.05" \
            "seed=31 curl_amp=0.62 wind_bias=0.10 trunk_height=1.35" \
            "seed=58 curl_amp=0.20 wind_bias=-0.30 trunk_height=1.85"; do
  set -- $args; pargs=(); for kv in "$@"; do pargs+=(-p "$kv"); done
  bake "var_tree_$i" "$REC/courtyard_tree.toml" "${pargs[@]}"; i=$((i+1))
done
i=0
for args in "seed=11 snap_y=3.10 impact_y=2.55 tilt_deg=4 r_style=ridge" \
            "seed=53 snap_y=2.55 impact_y=2.05 tilt_deg=9 r_style=ridge" \
            "seed=99 snap_y=2.25 impact_y=1.85 tilt_deg=11 r_style=stepped" \
            "seed=31 snap_y=1.55 impact_y=1.30 tilt_deg=8 r_style=ridge" \
            "seed=7 snap_y=2.85 impact_y=2.30 tilt_deg=14 r_style=stepped"; do
  set -- $args; pargs=(); for kv in "$@"; do pargs+=(-p "$kv"); done
  bake "var_pillar_$i" "$REC/courtyard_pillar.toml" "${pargs[@]}"; i=$((i+1))
done
i=0
for args in "seed=61 amphora_r=0.32 amphora_h=0.88" \
            "seed=12 amphora_r=0.40 amphora_h=0.74" \
            "seed=35 amphora_r=0.26 amphora_h=1.10" \
            "seed=88 amphora_r=0.36 amphora_h=0.96 chip_ratio=0.70" \
            "seed=5 amphora_r=0.44 amphora_h=0.82 chip_ratio=0.90"; do
  set -- $args; pargs=(); for kv in "$@"; do pargs+=(-p "$kv"); done
  bake "var_amphora_$i" "$REC/courtyard_amphora.toml" "${pargs[@]}"; i=$((i+1))
done
i=0
for args in "seed=101 radius=0.9 squash=0.72" \
            "seed=7 radius=0.80 squash=0.85 moss=0.3" \
            "seed=42 radius=1.0 squash=0.60 lumpiness=0.22" \
            "seed=77 radius=0.85 squash=0.78 moss=0.9" \
            "seed=5 radius=0.95 squash=0.66 facet_depth=0.7"; do
  set -- $args; pargs=(); for kv in "$@"; do pargs+=(-p "$kv"); done
  bake "var_boulder_$i" examples/kits/stylized_boulder.toml "${pargs[@]}"; i=$((i+1))
done

echo "done -> $OUT"
