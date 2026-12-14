# Promo Render Studio

Every image in the README gallery is a **real-time Three.js (WebGL2) render of unmodified `polyi` output**, produced by the scripts in this folder. Nothing is retouched after rendering, so anyone can regenerate the gallery and check it against the recipes.

| File | Role |
| :--- | :--- |
| [`bake.sh`](bake.sh) | Bakes every `.glb` from repository recipes into `out/promo/glb/` (git-ignored) with the release CLI. |
| [`shots.js`](shots.js) | Shot list: asset(s), camera azimuth/elevation, output size, and shot kind (`single`, `grid`, `scene`, `pair`, `gif`). |
| [`studio.html`](studio.html) | Loads the baked `.glb` files through the shared [`examples/threejs/lib`](../../examples/threejs/lib) helpers, renders each shot with 2× supersampling, and uploads the result. |
| [`serve.py`](serve.py) | Loopback-only static server plus `POST /save` sink that writes the uploaded images to disk (Python standard library only). |

## Regenerate

```bash
cargo build --release -p polyinvoker-cli
tools/promo/bake.sh

# three@0.170.0 + gifenc@1.0.3 in any folder, e.g. /tmp/promo-vendor
(mkdir -p /tmp/promo-vendor && cd /tmp/promo-vendor && npm init -y >/dev/null && npm i three@0.170.0 gifenc@1.0.3)
python3 tools/promo/serve.py --vendor /tmp/promo-vendor --out out/promo/final

# then open in any WebGL2 browser (all shots, or a subset):
#   http://127.0.0.1:8765/tools/promo/studio.html
#   http://127.0.0.1:8765/tools/promo/studio.html?shots=hero_courtyard,variant_wall
# the page title becomes "PROMO DONE" when every image has been written.
```

Query options: `shots=<a,b>`, `fmt=png` (lossless masters, default `webp`), `ss=<n>` (supersampling, default 2), `exposure`, `env`, `hemi` (lighting overrides), `save=0` (preview only).

The four-view sheet in the "What the agent sees" section is not rendered here; it is the CLI's own headless output:

```bash
polyi render examples/threejs/courtyard/recipes/courtyard_pillar.toml --out docs/images/agent_4view.png --size 768
```
