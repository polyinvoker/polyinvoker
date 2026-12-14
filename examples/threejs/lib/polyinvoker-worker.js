// Zero-glue ES-Module Web Worker for polyinvoker_wasm.wasm (pure Rust, zero cc, zero COOP/COEP).
// Accepts either a pre-compiled WebAssembly.Module (shared across worker pool) or a wasmUrl string.

let wasmInstance = null;
let wasmMem = null;
let wasmInitMs = 0;

const enc = new TextEncoder();
const dec = new TextDecoder();

function writeUtf8(str) {
  const bytes = enc.encode(str);
  if (bytes.length === 0) return { ptr: 0, len: 0 };
  const ptr = wasmInstance.exports.polyi_alloc(bytes.length);
  new Uint8Array(wasmMem.buffer, ptr, bytes.length).set(bytes);
  return { ptr, len: bytes.length };
}

function readBytes(ptr, len) {
  if (!ptr || !len) return new Uint8Array(0);
  // Copy out of linear memory so transferring the ArrayBuffer never detaches WASM memory.
  return new Uint8Array(wasmMem.buffer, ptr, len).slice();
}

async function ensureWasm({ wasmModule, wasmUrl }) {
  if (wasmInstance) return wasmInitMs;
  const t0 = performance.now();
  if (wasmModule instanceof WebAssembly.Module) {
    wasmInstance = await WebAssembly.instantiate(wasmModule, {});
  } else {
    const resp = await fetch(wasmUrl || "./polyinvoker_wasm.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch WASM (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const res = await WebAssembly.instantiate(bytes, {});
    wasmInstance = res.instance;
  }
  wasmMem = wasmInstance.exports.memory;
  wasmInitMs = performance.now() - t0;
  return wasmInitMs;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      const initMs = await ensureWasm(msg);
      self.postMessage({ id: msg.id, ok: true, initMs });
      return;
    }

    const initMs = await ensureWasm(msg);
    const ex = wasmInstance.exports;

    if (msg.type === "pack_scene") {
      const t0 = performance.now();
      const reqStr = JSON.stringify({
        recipes: msg.recipes,
        assets: msg.assets,
        placements: msg.placements,
      });
      const reqBuf = writeUtf8(reqStr);
      const rc = ex.polyi_pack_scene_glb(reqBuf.ptr, reqBuf.len, msg.flags ?? 3);
      ex.polyi_dealloc(reqBuf.ptr, reqBuf.len);
      const evalMs = performance.now() - t0;

      if (rc !== 0) {
        const errText = dec.decode(readBytes(ex.polyi_error_ptr(), ex.polyi_error_len()));
        throw new Error(errText || `WASM pack failed (rc=${rc})`);
      }
      const glb = readBytes(ex.polyi_result_ptr(), ex.polyi_result_len());
      const statsJson = dec.decode(readBytes(ex.polyi_report_ptr(), ex.polyi_report_len()));
      self.postMessage(
        {
          id: msg.id,
          ok: true,
          initMs,
          evalMs,
          glbBuffer: glb.buffer,
          stats: JSON.parse(statsJson),
        },
        [glb.buffer]
      );
      return;
    }

    if (msg.type === "eval_single") {
      const t0 = performance.now();
      const rBuf = writeUtf8(msg.recipe);
      const pBuf = writeUtf8(JSON.stringify(msg.params || {}));
      const rc = ex.polyi_eval_glb(rBuf.ptr, rBuf.len, pBuf.ptr, pBuf.len, msg.flags ?? 3);
      ex.polyi_dealloc(rBuf.ptr, rBuf.len);
      ex.polyi_dealloc(pBuf.ptr, pBuf.len);
      const evalMs = performance.now() - t0;

      if (rc !== 0) {
        const errText = dec.decode(readBytes(ex.polyi_error_ptr(), ex.polyi_error_len()));
        throw new Error(errText || `WASM eval failed (rc=${rc})`);
      }
      const glb = readBytes(ex.polyi_result_ptr(), ex.polyi_result_len());
      const reportJson = dec.decode(readBytes(ex.polyi_report_ptr(), ex.polyi_report_len()));
      self.postMessage(
        {
          id: msg.id,
          ok: true,
          initMs,
          evalMs,
          glbBuffer: glb.buffer,
          report: JSON.parse(reportJson),
        },
        [glb.buffer]
      );
      return;
    }

    if (msg.type === "clear_cache") {
      ex.polyi_clear_cache();
      self.postMessage({ id: msg.id, ok: true });
      return;
    }

    throw new Error(`Unknown worker action: ${msg.type}`);
  } catch (err) {
    self.postMessage({
      id: msg.id,
      ok: false,
      error: String(err && err.message ? err.message : err),
    });
  }
};
