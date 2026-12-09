// Client half of split inference under homomorphic encryption.
//
// The head is cut once more: the first head layer + ReLU run here in the
// clear, the activations are quantized to small integers and encrypted with
// tfhe-rs (WASM). Only ciphertext leaves this function; `evalCiphertext` is
// whoever holds the last layer (the Django server, or a local stand-in on
// GitHub Pages). The secret key never leaves this module.

import { FheClient, fhe_pack_request, fhe_unpack } from "../wasm/splitai_wasm.js";

let client = null; // one secret key per page load, created on first use
let keygenMs = 0;

function getClient() {
  if (!client) {
    const t = performance.now();
    client = new FheClient();
    keygenMs = performance.now() - t;
  }
  return client;
}

// First head layer + ReLU in the clear, then quantization to integers.
export function clientActivations(pub, features) {
  const q = new Int32Array(pub.hidden);
  for (let h = 0; h < pub.hidden; h++) {
    let s = pub.b1[h];
    for (let f = 0; f < pub.feat; f++) s += pub.w1[h * pub.feat + f] * features[f];
    q[h] = Math.min(pub.act_max_q, Math.round(Math.max(s, 0) * pub.act_scale));
  }
  return q;
}

// `pub` is the public part of a cut head (see core/fhe_runtime.py).
// `evalCiphertext(Uint8Array) -> {bytes: Uint8Array, serverMs?: number}`.
// Both directions use the packed wire format: only the top `up_bits` /
// `down_bits` bits of each 64-bit word travel (the rest is below the noise).
// Returns class probabilities plus what was measured along the way.
export async function encryptedInfer(pub, features, evalCiphertext) {
  const fhe = getClient();

  const t0 = performance.now();
  const acts = clientActivations(pub, features);
  const raw = fhe.encrypt(acts, pub.delta_log);
  const request = fhe_pack_request(raw, pub.hidden, pub.up_bits);
  const t1 = performance.now();
  const reply = await evalCiphertext(request);
  const t2 = performance.now();
  const lweWords = pub.classes * (pub.poly_size + 1);
  const ints = fhe.decrypt(fhe_unpack(reply.bytes, pub.down_bits, lweWords), pub.delta_log);
  const t3 = performance.now();

  let mx = -Infinity;
  const z = Array.from(ints, (v) => v / pub.out_scale);
  for (const v of z) mx = Math.max(mx, v);
  let sum = 0;
  const probs = z.map((v) => { const e = Math.exp(v - mx); sum += e; return e; })
    .map((e) => e / sum);

  return {
    probs,
    stats: {
      keygenMs,
      encryptMs: t1 - t0,
      roundtripMs: t2 - t1,
      serverMs: reply.serverMs ?? null,
      decryptMs: t3 - t2,
      totalMs: t3 - t0,
      bytesUp: request.length,
      bytesDown: reply.bytes.length,
      rawBytesUp: raw.length,
      rawBytesDown: lweWords * 8,
      hidden: pub.hidden,
    },
  };
}
