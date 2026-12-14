/**
 * PolyInvoker × Three.js Reusable Integration Library (Zero Build Step, Pure ES Module)
 *
 * Supports both delivery modes seamlessly on the same Three.js scene graph:
 *   1. Offline Shared Compact Pack (`polyi pack` -> quantized + EXT_mesh_gpu_instancing `.glb`)
 *   2. In-Browser WASM Runtime (`PolyInvokerWasmPool` -> N-Worker parallel streaming from `.toml` recipes)
 */

/**
 * Registers the `EXT_mesh_gpu_instancing` glTF 2.0 plugin on a Three.js `GLTFLoader` instance,
 * converting binary `TRANSLATION`, `ROTATION`, `SCALE`, and optional `_COLOR_0` buffers directly
 * into native `THREE.InstancedMesh` objects (1 GPU draw call per material primitive).
 *
 * @param {import('three/addons/loaders/GLTFLoader.js').GLTFLoader} loader
 * @param {typeof import('three')} THREE
 */
export function registerPolyInvokerInstancing(loader, THREE) {
  loader.register((parser) => ({
    name: "EXT_mesh_gpu_instancing",
    loadNode(nodeIndex) {
      const nodeDef = parser.json.nodes[nodeIndex];
      const ext = nodeDef && nodeDef.extensions && nodeDef.extensions.EXT_mesh_gpu_instancing;
      if (!ext || nodeDef.mesh === undefined) return null;

      const attrs = ext.attributes || {};
      return Promise.all([
        parser.getDependency("mesh", nodeDef.mesh),
        attrs.TRANSLATION !== undefined ? parser.getDependency("accessor", attrs.TRANSLATION) : null,
        attrs.ROTATION !== undefined ? parser.getDependency("accessor", attrs.ROTATION) : null,
        attrs.SCALE !== undefined ? parser.getDependency("accessor", attrs.SCALE) : null,
        attrs._COLOR_0 !== undefined ? parser.getDependency("accessor", attrs._COLOR_0) : null,
      ]).then(([meshObj, tAcc, rAcc, sAcc, cAcc]) => {
        const count = (tAcc || rAcc || sAcc).count;
        const matrices = new Array(count);
        const colors = cAcc ? new Array(count) : null;
        const pos = new THREE.Vector3();
        const quat = new THREE.Quaternion();
        const scl = new THREE.Vector3(1, 1, 1);

        for (let i = 0; i < count; i++) {
          if (tAcc) pos.fromBufferAttribute(tAcc, i);
          else pos.set(0, 0, 0);
          if (rAcc) quat.fromBufferAttribute(rAcc, i).normalize();
          else quat.identity();
          if (sAcc) scl.fromBufferAttribute(sAcc, i);
          else scl.set(1, 1, 1);
          matrices[i] = new THREE.Matrix4().compose(pos, quat, scl);
          if (cAcc) {
            colors[i] = new THREE.Color(cAcc.getX(i), cAcc.getY(i), cAcc.getZ(i));
          }
        }

        const buildInstanced = (srcMesh) => {
          const im = new THREE.InstancedMesh(srcMesh.geometry, srcMesh.material, count);
          im.name = srcMesh.name || nodeDef.name || `instanced_${nodeIndex}`;
          for (let i = 0; i < count; i++) {
            im.setMatrixAt(i, matrices[i]);
            if (colors) im.setColorAt(i, colors[i]);
          }
          im.instanceMatrix.needsUpdate = true;
          if (im.instanceColor) im.instanceColor.needsUpdate = true;
          im.castShadow = true;
          im.receiveShadow = true;
          im.frustumCulled = false;
          return im;
        };

        if (meshObj.isMesh) {
          return buildInstanced(meshObj);
        }
        const group = new THREE.Group();
        group.name = nodeDef.name || `instanced_group_${nodeIndex}`;
        meshObj.traverse((child) => {
          if (child.isMesh) group.add(buildInstanced(child));
        });
        return group;
      });
    },
  }));
  return loader;
}

/**
 * Generates a lightweight procedural Canvas alpha mask texture for exported double-sided
 * `MASK` foliage cards (`TEXCOORD_0` in `[0, 1]`), avoiding external PNG texture downloads.
 *
 * @param {typeof import('three')} THREE
 * @param {number} [size=256]
 */
export function createLeafSprigAlphaTexture(THREE, size = 256) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, size, size);

  // Slender main twig + 2 lateral twiglets (tapering inside the leaf cluster, never protruding)
  ctx.strokeStyle = "rgba(242, 242, 242, 0.92)";
  ctx.lineCap = "round";
  ctx.lineWidth = Math.max(1.5, size * 0.014);
  ctx.beginPath();
  ctx.moveTo(size * 0.5, size * 0.95);
  ctx.quadraticCurveTo(size * 0.485, size * 0.6, size * 0.505, size * 0.22);
  ctx.stroke();

  ctx.lineWidth = Math.max(1.2, size * 0.01);
  ctx.beginPath();
  ctx.moveTo(size * 0.49, size * 0.7);
  ctx.quadraticCurveTo(size * 0.37, size * 0.58, size * 0.25, size * 0.44);
  ctx.moveTo(size * 0.495, size * 0.64);
  ctx.quadraticCurveTo(size * 0.62, size * 0.53, size * 0.75, size * 0.4);
  ctx.stroke();

  // Woodland acuminate leaf (fuller lower belly tapering to a pointed apex, zero border clipping)
  const drawLeaf = (cx, cy, rx, ry, ang, shade) => {
    ctx.save();
    ctx.translate(cx * size, (1.0 - cy) * size);
    ctx.rotate(-ang);
    ctx.fillStyle = `rgba(${shade}, ${shade}, ${shade}, 1.0)`;
    ctx.beginPath();
    ctx.moveTo(0, ry * size * 0.92);
    ctx.bezierCurveTo(
      rx * size * 1.18,
      ry * size * 0.52,
      rx * size * 0.86,
      -ry * size * 0.34,
      0,
      -ry * size * 1.12
    );
    ctx.bezierCurveTo(
      -rx * size * 0.82,
      -ry * size * 0.34,
      -rx * size * 1.14,
      ry * size * 0.52,
      0,
      ry * size * 0.92
    );
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  };

  const leaves = [
    // Basal & mid-stem alternating leaflets
    [0.42, 0.21, 0.076, 0.102, 0.72, 236],
    [0.58, 0.24, 0.074, 0.1, -0.68, 238],
    [0.44, 0.36, 0.084, 0.114, 0.42, 244],
    [0.57, 0.39, 0.082, 0.112, -0.4, 246],
    // Left branchlet sub-rosette
    [0.33, 0.45, 0.08, 0.11, 0.96, 235],
    [0.22, 0.44, 0.074, 0.102, 1.2, 230],
    [0.19, 0.56, 0.082, 0.112, 0.8, 242],
    [0.29, 0.61, 0.086, 0.118, 0.48, 248],
    [0.23, 0.68, 0.07, 0.096, 0.66, 238],
    // Right branchlet sub-rosette
    [0.67, 0.48, 0.08, 0.11, -0.94, 236],
    [0.78, 0.47, 0.074, 0.1, -1.18, 232],
    [0.81, 0.59, 0.082, 0.112, -0.78, 242],
    [0.71, 0.64, 0.086, 0.116, -0.46, 250],
    [0.77, 0.71, 0.07, 0.096, -0.64, 240],
    // Apical crown leaflets
    [0.43, 0.56, 0.09, 0.122, 0.28, 250],
    [0.57, 0.58, 0.088, 0.12, -0.26, 250],
    [0.36, 0.72, 0.082, 0.112, 0.5, 246],
    [0.64, 0.73, 0.082, 0.112, -0.48, 246],
    [0.45, 0.77, 0.086, 0.12, 0.22, 253],
    [0.56, 0.78, 0.084, 0.118, -0.2, 253],
    [0.39, 0.84, 0.068, 0.095, 0.36, 245],
    [0.61, 0.84, 0.068, 0.095, -0.34, 245],
    [0.5, 0.87, 0.076, 0.108, 0.02, 255],
  ];
  for (const l of leaves) drawLeaf(...l);

  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = false; // glTF TEXCOORD_0 convention
  tex.needsUpdate = true;
  return tex;
}

/**
 * Post-processes any PolyInvoker-loaded Three.js root:
 * - Enables shadow casting/receiving on all meshes and InstancedMeshes
 * - Wires an alpha mask + subtle GPU wind sway onto exported double-sided `MASK` foliage cards
 * - Boosts exported `@emissive` materials (e.g. lantern cores) cleanly under ACES tone mapping
 */
export function enhancePolyInvokerScene(root, THREE, { leafAlphaTex = null, windUniforms = null } = {}) {
  const seenMats = new Set();
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;
    // Fallback for non-EXT_mesh_gpu_instancing glTF nodes carrying per-instance `extras.instance_tint`
    const nodeTint =
      !obj.isInstancedMesh &&
      (Array.isArray(obj.userData?.instance_tint)
        ? obj.userData.instance_tint
        : Array.isArray(obj.parent?.userData?.instance_tint)
          ? obj.parent.userData.instance_tint
          : null);
    if (nodeTint && nodeTint.length >= 3 && !obj.userData.__polyiNodeTinted) {
      obj.userData.__polyiNodeTinted = true;
      const cloneTint = (mat) => {
        if (!mat) return mat;
        const c = mat.clone();
        if (c.color) c.color.setRGB(nodeTint[0], nodeTint[1], nodeTint[2]);
        return c;
      };
      obj.material = Array.isArray(obj.material) ? obj.material.map(cloneTint) : cloneTint(obj.material);
    }
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const m of mats) {
      if (!m) continue;
      const isFoliageCard =
        leafAlphaTex && (m.name === "foliage_cards" || (m.alphaTest > 0 && m.side === THREE.DoubleSide));
      if (isFoliageCard) {
        // Cast dappled leaf shadows onto trunks/ground, while letting smooth spherical normals + _COLOR_0 crown AO
        // govern canopy volume without jagged shadow-map self-acne slicing across intersecting cards.
        obj.receiveShadow = false;
      }
      if (seenMats.has(m)) continue;
      seenMats.add(m);
      if (m.name === "lantern_glow" || (m.emissive && (m.emissive.r + m.emissive.g + m.emissive.b) > 0.2)) {
        m.emissiveIntensity = Math.max(m.emissiveIntensity || 1.0, 2.2);
        obj.castShadow = false;
      }
      if (isFoliageCard) {
        m.alphaMap = leafAlphaTex;
        m.alphaTest = m.alphaTest > 0 ? m.alphaTest : 0.45;
        m.side = THREE.DoubleSide;
        m.transparent = false;
        if (!m.userData.__polyiFoliagePatched) {
          m.userData.__polyiFoliagePatched = true;
          const hasWind = !!windUniforms;
          m.customProgramCacheKey = () => (hasWind ? "polyi-foliage-wind" : "polyi-foliage-static");
          m.onBeforeCompile = (shader) => {
            if (hasWind) {
              shader.uniforms.uTime = windUniforms.uTime;
              shader.vertexShader = "uniform float uTime;\n" + shader.vertexShader;
              shader.vertexShader = shader.vertexShader.replace(
                "#include <begin_vertex>",
                `#include <begin_vertex>
                float swayPhase = position.y * 2.5;
                #ifdef USE_INSTANCING
                  swayPhase += instanceMatrix[3][0] * 0.7 + instanceMatrix[3][2] * 0.9;
                #endif
                float flutter = clamp(uv.y, 0.0, 1.0) * 0.045;
                transformed.x += sin(uTime * 1.9 + swayPhase) * flutter;
                transformed.z += cos(uTime * 1.5 + swayPhase * 1.3) * flutter * 0.7;`
              );
            }
            // Preserve outward spherical canopy puff normal on both faces of thin leaves so backfaces
            // never flip their +Y sky normal underground into dark shadow seams.
            shader.fragmentShader = shader.fragmentShader.replace(
              "#include <normal_fragment_begin>",
              `#include <normal_fragment_begin>
              #ifndef FLAT_SHADED
                normal = normalize( vNormal );
                nonPerturbedNormal = normal;
              #endif`
            );
          };
        }
        m.needsUpdate = true;
      }
    }
  });
}

/**
 * Parses an ArrayBuffer containing a `.glb` via a Three.js `GLTFLoader`.
 */
export function parseGlbBuffer(loader, arrayBuffer) {
  return new Promise((resolve, reject) => {
    loader.parse(arrayBuffer, "", resolve, reject);
  });
}

/**
 * Fetches and parses a `polyi pack` dual-scene `.glb` (`scenes[0]` = full instanced scene,
 * `scenes[1]` = deduplicated prototypes gallery).
 */
export async function loadPolyInvokerPack(glbUrl, loader) {
  const t0 = performance.now();
  const resp = await fetch(glbUrl);
  if (!resp.ok) throw new Error(`Failed to fetch pack GLB (${resp.status}): ${glbUrl}`);
  const buf = await resp.arrayBuffer();
  const gltf = await parseGlbBuffer(loader, buf);
  const loadMs = performance.now() - t0;
  return {
    gltf,
    mainScene: gltf.scenes[0] || gltf.scene,
    prototypesScene: gltf.scenes[1] || null,
    loadMs,
    bytes: buf.byteLength,
  };
}

/**
 * Disposes all geometries and materials inside a Three.js `Group` (while preserving shared textures
 * such as `leafAlphaTex`).
 */
export function disposeThreeGroup(group) {
  while (group.children.length > 0) {
    const child = group.children.pop();
    child.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) m.dispose();
      }
    });
  }
}

/**
 * Converts a placement record `{ translate, rotate_deg, scale }` into a `THREE.Matrix4`.
 */
function placementToMatrix4(p, THREE) {
  const pos = new THREE.Vector3(...(p.translate || [0, 0, 0]));
  const rDeg = p.rotate_deg || [0, p.rotate_y_deg || 0, 0];
  const euler = new THREE.Euler(
    THREE.MathUtils.degToRad(rDeg[0] || 0),
    THREE.MathUtils.degToRad(rDeg[1] || 0),
    THREE.MathUtils.degToRad(rDeg[2] || 0),
    "XYZ"
  );
  const quat = new THREE.Quaternion().setFromEuler(euler);
  const scl = new THREE.Vector3(...(p.scale || [1, 1, 1]));
  return new THREE.Matrix4().compose(pos, quat, scl);
}

/**
 * Expands a parsed single-asset glTF (which may contain both regular `Mesh`es and nested
 * `InstancedMesh`es such as foliage cards, plus KHR_mesh_quantization decode transforms on nodes)
 * across an array of world `placements` into minimal `THREE.InstancedMesh` draw calls!
 */
function mountAssetPlacements(gltf, placements, THREE, enhanceOpts) {
  const container = new THREE.Group();
  if (!placements || placements.length === 0) return container;

  gltf.scene.updateMatrixWorld(true);
  const placeMats = placements.map((p) => placementToMatrix4(p, THREE));
  const hasAnyTint = placements.some((p) => Array.isArray(p.tint) && p.tint.length >= 3);
  const placeColors = hasAnyTint
    ? placements.map((p) =>
        Array.isArray(p.tint) && p.tint.length >= 3
          ? new THREE.Color(p.tint[0], p.tint[1], p.tint[2])
          : new THREE.Color(1, 1, 1)
      )
    : null;

  const tmpLocal = new THREE.Matrix4();
  const tmpWorld = new THREE.Matrix4();

  gltf.scene.traverse((child) => {
    if (!child.isMesh) return;
    if (child.isInstancedMesh) {
      const localCount = child.count;
      const totalCount = placements.length * localCount;
      const im = new THREE.InstancedMesh(child.geometry, child.material, totalCount);
      im.name = `${child.name || "inst"}_batched`;
      const tmpColor = new THREE.Color();
      let outIdx = 0;
      for (let p = 0; p < placements.length; p++) {
        const pm = placeMats[p];
        const col = placeColors ? placeColors[p] : null;
        for (let k = 0; k < localCount; k++) {
          child.getMatrixAt(k, tmpLocal);
          tmpWorld.multiplyMatrices(pm, child.matrixWorld).multiply(tmpLocal);
          im.setMatrixAt(outIdx, tmpWorld);
          if (child.instanceColor || col) {
            if (child.instanceColor) child.getColorAt(k, tmpColor);
            else tmpColor.setRGB(1, 1, 1);
            if (col) tmpColor.multiply(col);
            im.setColorAt(outIdx, tmpColor);
          }
          outIdx++;
        }
      }
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
      im.frustumCulled = false;
      container.add(im);
    } else if (placements.length === 1 && !hasAnyTint) {
      const mesh = new THREE.Mesh(child.geometry, child.material);
      mesh.name = child.name || "mesh";
      tmpWorld.multiplyMatrices(placeMats[0], child.matrixWorld);
      mesh.applyMatrix4(tmpWorld);
      container.add(mesh);
    } else {
      const im = new THREE.InstancedMesh(child.geometry, child.material, placements.length);
      im.name = `${child.name || "mesh"}_inst`;
      for (let p = 0; p < placements.length; p++) {
        tmpWorld.multiplyMatrices(placeMats[p], child.matrixWorld);
        im.setMatrixAt(p, tmpWorld);
        if (placeColors) im.setColorAt(p, placeColors[p]);
      }
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
      im.frustumCulled = false;
      container.add(im);
    }
  });

  enhancePolyInvokerScene(container, THREE, enhanceOpts);
  return container;
}

/**
 * Zero-COOP/COEP Multi-Worker Streaming WebAssembly Pool for PolyInvoker.
 *
 * Compiles `polyinvoker_wasm.wasm` ONCE on the main thread via `WebAssembly.compileStreaming`
 * and shares the compiled `WebAssembly.Module` across `N` standard ES-module Web Workers.
 * Dispatches scene archetypes in parallel (LPT order) and streams completed assets live into
 * Three.js `InstancedMesh` batches the millisecond each archetype finishes.
 */
export class PolyInvokerWasmPool {
  constructor() {
    this.workers = [];
    this.pending = new Map();
    this.nextReqId = 1;
    this.wasmModule = null;
    this.compileMs = 0;
    this.initialized = false;
  }

  /**
   * Downloads and compiles the `.wasm` module once and boots `workerCount` parallel workers.
   */
  async init(
    wasmUrl,
    {
      workerCount = Math.min(4, Math.max(2, (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 4)),
      workerUrl = new URL("./polyinvoker-worker.js", import.meta.url),
    } = {}
  ) {
    if (this.initialized) {
      return { compileMs: this.compileMs, workerCount: this.workers.length };
    }
    const t0 = performance.now();
    const resp = await fetch(wasmUrl);
    if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status}): ${wasmUrl}`);
    if (typeof WebAssembly.compileStreaming === "function") {
      try {
        this.wasmModule = await WebAssembly.compileStreaming(resp.clone());
      } catch {
        this.wasmModule = await WebAssembly.compile(await resp.arrayBuffer());
      }
    } else {
      this.wasmModule = await WebAssembly.compile(await resp.arrayBuffer());
    }
    this.compileMs = performance.now() - t0;

    const count = Math.max(1, workerCount);
    const bootPromises = [];
    for (let i = 0; i < count; i++) {
      const w = new Worker(workerUrl, { type: "module" });
      w.onmessage = (ev) => {
        const data = ev.data;
        const p = this.pending.get(data.id);
        if (!p) return;
        this.pending.delete(data.id);
        if (data.ok) p.resolve(data);
        else p.reject(new Error(data.error));
      };
      this.workers.push(w);
      bootPromises.push(this._callWorker(i, { type: "init", wasmModule: this.wasmModule }));
    }
    await Promise.all(bootPromises);
    this.initialized = true;
    return { compileMs: this.compileMs, workerCount: this.workers.length };
  }

  _callWorker(workerIdx, payload) {
    const id = this.nextReqId++;
    const w = this.workers[workerIdx % this.workers.length];
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      w.postMessage({ ...payload, id });
    });
  }

  /**
   * Clears the persistent `DagEngine` node cache across all workers in the pool
   * (useful for fair cold-start benchmarks or reclaiming WASM heap memory).
   */
  async clearAllCaches() {
    await Promise.all(
      this.workers.map((_, i) => this._callWorker(i, { type: "clear_cache" }))
    );
  }

  /**
   * Evaluates a single Graph IR recipe + parameter override map on a dedicated worker
   * (defaults to Worker #0 so repeated live-slider updates reuse the persistent `DagEngine` cache).
   */
  async evalSingle({ recipe, params = {}, flags = 3, workerIndex = 0 }) {
    return this._callWorker(workerIndex, {
      type: "eval_single",
      recipe,
      params,
      flags,
    });
  }

  /**
   * Evaluates an entire scene pack sequentially inside Worker #0 via `polyi_pack_scene_glb`
   * (useful as a 1-Worker baseline or when strict cross-asset `.glb` packing is needed).
   */
  async evalPackSingleWorker({ recipes, assets, placements, flags = 3 }) {
    return this._callWorker(0, {
      type: "pack_scene",
      recipes,
      assets,
      placements,
      flags,
    });
  }

  /**
   * Evaluates all unique scene archetypes in parallel across the N-Worker pool (LPT work-stealing)
   * and streams each finished archetype straight into `targetGroup` as batched `THREE.InstancedMesh`es!
   *
   * Returns `{ firstFrameMs, totalMs, perAssetTimings, totalWasmCpuMs, workerCount }`.
   */
  async loadSceneStreaming({
    recipes,
    assets,
    placements,
    gltfLoader,
    THREE,
    targetGroup,
    enhanceOpts = {},
    flags = 3,
    onAssetReady = null,
    shouldAbort = null,
  }) {
    const tStart = performance.now();
    const byAsset = new Map();
    for (const p of placements) {
      if (!byAsset.has(p.asset)) byAsset.set(p.asset, []);
      byAsset.get(p.asset).push(p);
    }

    // LPT scheduling heuristic: schedule heaviest archetypes first (trees -> pillars -> arches/columns -> props)
    // so the parallel makespan is bounded by the single slowest archetype rather than a tail straggler.
    const weightOf = (a) => {
      const g = (a.graph || "").toLowerCase();
      if (g.includes("tree")) return 100;
      if (g.includes("pillar")) return 60;
      if (g.includes("column") || g.includes("arch") || g.includes("lantern")) return 35;
      if (g.includes("amphora")) return 25;
      return 10;
    };
    const queue = [...assets].sort((a, b) => weightOf(b) - weightOf(a));
    const totalCount = queue.length;
    let nextIdx = 0;
    let doneCount = 0;
    let firstFrameMs = null;
    let totalWasmCpuMs = 0;
    const perAssetTimings = [];

    const runWorkerSlot = async (workerIdx) => {
      while (true) {
        if (shouldAbort && shouldAbort()) return;
        const idx = nextIdx++;
        if (idx >= queue.length) return;
        const asset = queue[idx];
        const recipe = recipes[asset.graph];
        if (!recipe) throw new Error(`Missing recipe '${asset.graph}' for asset '${asset.id}'`);

        const res = await this._callWorker(workerIdx, {
          type: "eval_single",
          recipe,
          params: asset.params || {},
          flags,
        });
        if (shouldAbort && shouldAbort()) return;

        const tParse0 = performance.now();
        const gltf = await parseGlbBuffer(gltfLoader, res.glbBuffer);
        const parseMs = performance.now() - tParse0;
        if (shouldAbort && shouldAbort()) return;

        const assetGroup = mountAssetPlacements(
          gltf,
          byAsset.get(asset.id) || [],
          THREE,
          enhanceOpts
        );
        assetGroup.name = `streamed_${asset.id}`;
        targetGroup.add(assetGroup);

        doneCount++;
        const elapsedMs = performance.now() - tStart;
        if (firstFrameMs === null) firstFrameMs = elapsedMs;
        totalWasmCpuMs += res.evalMs;
        const rec = {
          id: asset.id,
          worker: workerIdx,
          evalMs: Number(res.evalMs.toFixed(1)),
          parseMs: Number(parseMs.toFixed(1)),
          elapsedMs: Number(elapsedMs.toFixed(1)),
          glbBytes: res.glbBuffer.byteLength,
        };
        perAssetTimings.push(rec);
        if (onAssetReady) {
          onAssetReady({ ...rec, doneCount, totalCount, firstFrameMs });
        }
      }
    };

    const workerSlots = Math.min(this.workers.length, queue.length);
    await Promise.all(Array.from({ length: workerSlots }, (_, wi) => runWorkerSlot(wi)));

    return {
      firstFrameMs: Number((firstFrameMs ?? 0).toFixed(1)),
      totalMs: Number((performance.now() - tStart).toFixed(1)),
      totalWasmCpuMs: Number(totalWasmCpuMs.toFixed(1)),
      workerCount: workerSlots,
      perAssetTimings,
    };
  }

  dispose() {
    for (const w of this.workers) w.terminate();
    this.workers = [];
    this.pending.clear();
    this.initialized = false;
  }
}
