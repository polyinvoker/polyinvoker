import type * as THREE from "three";
import type { GLTF, GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

export interface EnhanceSceneOptions {
  leafAlphaTex?: THREE.Texture | null;
  windUniforms?: { uTime: { value: number } } | null;
}

export interface LoadedPolyInvokerPack {
  gltf: GLTF;
  mainScene: THREE.Group;
  prototypesScene: THREE.Group | null;
  loadMs: number;
  bytes: number;
}

export interface PackAssetDef {
  id: string;
  graph: string;
  params?: Record<string, unknown>;
}

export interface PackPlacementDef {
  asset: string;
  translate?: [number, number, number];
  rotate_deg?: [number, number, number];
  rotate_y_deg?: number;
  scale?: [number, number, number];
  tint?: [number, number, number, number];
}

export interface WasmPoolInitOptions {
  workerCount?: number;
  workerUrl?: string | URL;
}

export interface WasmPoolInitResult {
  compileMs: number;
  workerCount: number;
}

export interface WasmEvalSingleOptions {
  recipe: string;
  params?: Record<string, unknown>;
  /** Bitmask: bit 0 = KHR_mesh_quantization, bit 1 = EXT_mesh_gpu_instancing (default 3). */
  flags?: number;
  workerIndex?: number;
}

export interface WasmEvalSingleResult {
  id: number;
  ok: true;
  initMs: number;
  evalMs: number;
  glbBuffer: ArrayBuffer;
  report: Record<string, unknown>;
}

export interface WasmPackSingleWorkerOptions {
  recipes: Record<string, string>;
  assets: PackAssetDef[];
  placements: PackPlacementDef[];
  flags?: number;
}

export interface WasmPackSingleWorkerResult {
  id: number;
  ok: true;
  initMs: number;
  evalMs: number;
  glbBuffer: ArrayBuffer;
  stats: Record<string, unknown>;
}

export interface StreamedAssetProgress {
  id: string;
  worker: number;
  evalMs: number;
  parseMs: number;
  elapsedMs: number;
  glbBytes: number;
  doneCount: number;
  totalCount: number;
  firstFrameMs: number;
}

export interface LoadSceneStreamingOptions {
  recipes: Record<string, string>;
  assets: PackAssetDef[];
  placements: PackPlacementDef[];
  gltfLoader: GLTFLoader;
  THREE: typeof THREE;
  targetGroup: THREE.Group;
  enhanceOpts?: EnhanceSceneOptions;
  flags?: number;
  onAssetReady?: ((progress: StreamedAssetProgress) => void) | null;
  shouldAbort?: (() => boolean) | null;
}

export interface LoadSceneStreamingSummary {
  firstFrameMs: number;
  totalMs: number;
  totalWasmCpuMs: number;
  workerCount: number;
  perAssetTimings: Array<{
    id: string;
    worker: number;
    evalMs: number;
    parseMs: number;
    elapsedMs: number;
    glbBytes: number;
  }>;
}

export function registerPolyInvokerInstancing(
  loader: GLTFLoader,
  three: typeof THREE
): GLTFLoader;

export function createLeafSprigAlphaTexture(
  three: typeof THREE,
  size?: number
): THREE.CanvasTexture;

export function enhancePolyInvokerScene(
  root: THREE.Object3D,
  three: typeof THREE,
  options?: EnhanceSceneOptions
): void;

export function parseGlbBuffer(
  loader: GLTFLoader,
  arrayBuffer: ArrayBuffer
): Promise<GLTF>;

export function loadPolyInvokerPack(
  glbUrl: string,
  loader: GLTFLoader
): Promise<LoadedPolyInvokerPack>;

export function disposeThreeGroup(group: THREE.Group): void;

export class PolyInvokerWasmPool {
  workers: Worker[];
  wasmModule: WebAssembly.Module | null;
  compileMs: number;
  initialized: boolean;

  constructor();

  init(wasmUrl: string, options?: WasmPoolInitOptions): Promise<WasmPoolInitResult>;

  clearAllCaches(): Promise<void>;

  evalSingle(options: WasmEvalSingleOptions): Promise<WasmEvalSingleResult>;

  evalPackSingleWorker(
    options: WasmPackSingleWorkerOptions
  ): Promise<WasmPackSingleWorkerResult>;

  loadSceneStreaming(
    options: LoadSceneStreamingOptions
  ): Promise<LoadSceneStreamingSummary>;

  dispose(): void;
}
