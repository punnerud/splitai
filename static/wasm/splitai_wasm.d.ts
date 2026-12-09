/* tslint:disable */
/* eslint-disable */

/**
 * Holds the secret key. Lives only in the browser; nothing in here is ever
 * serialized or sent anywhere.
 */
export class FheClient {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Decrypt the server's answer: one integer per LWE ciphertext. Returned as
     * f64 (exact — the values are far below 2^53).
     */
    decrypt(data: Uint8Array | number[], delta_log: number): Float64Array;
    /**
     * Encrypt up to `POLY` small integers into one GLWE ciphertext.
     */
    encrypt(values: Int32Array | number[], delta_log: number): Uint8Array;
    /**
     * Generate a fresh secret key from the browser's CSPRNG.
     */
    constructor();
}

export class MlpHead {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add a training example (feature vector + class index).
     */
    add_sample(feat: Float32Array | number[], label: number): void;
    /**
     * Export the head weights as JSON (what gets stored on the server).
     */
    export_json(): string;
    /**
     * New head with random (seeded) init. `hidden` is the hidden layer size.
     */
    constructor(classes: number, hidden: number);
    num_samples(): number;
    /**
     * Probability distribution over classes for a single feature vector.
     */
    predict(feat: Float32Array | number[]): Float32Array;
    /**
     * Run one training epoch (full-batch SGD). Returns the mean cross-entropy.
     */
    train_epoch(lr: number): number;
}

/**
 * Export the backbone weights as JSON. The WebGL path loads these into textures
 * so the GPU and CPU paths use identical weights.
 */
export function backbone_weights_json(): string;

/**
 * Run the backbone on an image and return the L2-normalized feature vector
 * (length 32). `rgba` is an RGBA buffer of size `w` x `h`.
 */
export function extract_features(rgba: Uint8Array | number[], w: number, h: number): Float32Array;

/**
 * The feature dimension the backbone outputs.
 */
export function feat_dim(): number;

/**
 * wasm entry point for [`linear_eval`]. `b` holds integers passed as f64.
 */
export function fhe_linear_eval(glwe: Uint8Array | number[], w: Int32Array | number[], b: Float64Array | number[], delta_log: number): Uint8Array;

/**
 * Pack the answer (LWE ciphertexts) to `bits` bits per word.
 */
export function fhe_pack(data: Uint8Array | number[], bits: number): Uint8Array;

export function fhe_pack_request(glwe: Uint8Array | number[], hidden: number, bits: number): Uint8Array;

/**
 * Cut a head (JSON from `MlpHead.export_json()`) for FHE inference. Returns
 * `{"public": …, "private": …}` as JSON.
 */
export function fhe_quantize_head(weights_json: string): string;

/**
 * Inverse of [`fhe_pack`] for `n_words` 64-bit words.
 */
export function fhe_unpack(data: Uint8Array | number[], bits: number, n_words: number): Uint8Array;

export function fhe_unpack_request(data: Uint8Array | number[], hidden: number, bits: number): Uint8Array;

/**
 * The input size the backbone expects (square).
 */
export function input_size(): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_fheclient_free: (a: number, b: number) => void;
    readonly __wbg_mlphead_free: (a: number, b: number) => void;
    readonly backbone_weights_json: () => [number, number];
    readonly extract_features: (a: number, b: number, c: number, d: number) => [number, number];
    readonly feat_dim: () => number;
    readonly fhe_linear_eval: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly fhe_pack: (a: number, b: number, c: number) => [number, number, number, number];
    readonly fhe_pack_request: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly fhe_quantize_head: (a: number, b: number) => [number, number, number, number];
    readonly fhe_unpack: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly fhe_unpack_request: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly fheclient_decrypt: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly fheclient_encrypt: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly fheclient_new: () => number;
    readonly input_size: () => number;
    readonly mlphead_add_sample: (a: number, b: number, c: number, d: number) => void;
    readonly mlphead_export_json: (a: number) => [number, number];
    readonly mlphead_new: (a: number, b: number) => number;
    readonly mlphead_num_samples: (a: number) => number;
    readonly mlphead_predict: (a: number, b: number, c: number) => [number, number];
    readonly mlphead_train_epoch: (a: number, b: number) => number;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
