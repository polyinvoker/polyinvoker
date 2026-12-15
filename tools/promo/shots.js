// Shot list for tools/promo/studio.html. Every .glb is baked by tools/promo/bake.sh from
// unmodified repository recipes; nothing is retouched after rendering.
//
// Shot kinds:
//   single : one asset on a studio floor, auto-framed
//   grid   : rows x cols of assets, one auto-framed cell each (common scale per row)
//   scene  : a full scene with an explicit camera (e.g. the courtyard pack)
//   pair   : two assets side by side in one frame (e.g. visual mesh vs colliders)
//   gif    : seed-sweep animation, camera orbits while the variant swaps

const G = "/out/promo/glb/";

export const SHOTS = {
  hero_courtyard: {
    kind: "scene",
    glb: G + "courtyard/ruined_courtyard.glb",
    size: [1600, 800],
    camera: { pos: [9.0, 14.5, 11.0], target: [0.0, 0.3, 0.2], fov: 44 },
    preset: "courtyard",
  },

  beauty_tree: { kind: "single", glb: G + "tree_hero.glb", size: [1200, 900], az: 35, el: 14, fov: 30 },
  beauty_amphora: { kind: "single", glb: G + "amphora_hero.glb", size: [1200, 900], az: 28, el: 18, fov: 30 },
  beauty_lantern: { kind: "single", glb: G + "lantern_hero.glb", size: [1200, 900], az: 30, el: 16, fov: 30 },
  beauty_pillar: { kind: "single", glb: G + "pillar_hero.glb", size: [1200, 900], az: 32, el: 16, fov: 30 },
  beauty_column: { kind: "single", glb: G + "column_hero.glb", size: [1200, 900], az: 30, el: 16, fov: 30 },

  kit_staircase: { kind: "single", glb: G + "kit_staircase.glb", size: [1200, 900], az: 128, el: 20, fov: 30 },
  kit_crate: { kind: "single", glb: G + "kit_crate.glb", size: [1200, 900], az: 34, el: 22, fov: 30 },
  kit_tree: { kind: "single", glb: G + "kit_tree.glb", size: [1200, 900], az: 30, el: 12, fov: 30 },
  kit_boulder: { kind: "single", glb: G + "kit_boulder.glb", size: [1200, 900], az: 30, el: 18, fov: 30 },

  smart_mask: { kind: "single", glb: G + "smart_mask_compare.glb", size: [1600, 800], az: 12, el: 13, fov: 28, margin: 0.9 },
  craft_heroes: { kind: "pair", left: G + "hero_lantern.glb", right: G + "hero_astrolabe.glb", size: [1600, 800], az: 18, el: 11, fov: 26, gap: 0.26, margin: 0.96 },
  colliders: { kind: "pair", left: G + "pillar_visual.glb", right: G + "pillar_colliders.glb", rightStyle: "colliders", size: [1600, 800], az: 24, el: 16, fov: 28 },

  variant_wall: {
    kind: "grid",
    cell: [320, 260],
    az: 32,
    el: 13,
    margin: 0.95,
    fov: 30,
    rows: [
      [0, 1, 2, 3, 4].map((i) => G + `var_tree_${i}.glb`),
      [0, 1, 2, 3, 4].map((i) => G + `var_pillar_${i}.glb`),
      [0, 1, 2, 3, 4].map((i) => G + `var_amphora_${i}.glb`),
      [0, 1, 2, 3, 4].map((i) => G + `var_boulder_${i}.glb`),
    ],
  },

  seed_sweep: {
    kind: "gif",
    size: [640, 400],
    az: 20,
    el: 14,
    fov: 30,
    orbitDeg: 70,
    framesPerVariant: 9,
    delayMs: 70,
    variants: [0, 1, 2, 3, 4].map((i) => G + `var_tree_${i}.glb`),
  },
};
