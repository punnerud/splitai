"""Server side of split inference under homomorphic encryption (TFHE/LWE).

The head is cut once more. The client runs the first head layer + ReLU in the
clear, quantizes the activations to small integers and encrypts them (tfhe-rs
in WASM, see wasm/src/fhe.rs). This module evaluates the last, *linear* layer
directly on the ciphertext:

    out[c] = sum_h w2q[c][h] * Enc(a[h]) + b2q[c]

Only additions and multiplications by known integers are needed, and on LWE
ciphertexts those are plain wrapping uint64 arithmetic — so there are no table
lookups (bootstraps), no evaluation keys, and no FHE library on the server.
numpy is enough. The server never holds the secret key and sees neither the
activations nor the answer.

Wire format (all little-endian uint64), identical to wasm/src/fhe.rs:
    request : one GLWE ciphertext, POLY mask coefficients + POLY body
              coefficients; activation i is the message in coefficient i.
    response: `classes` LWE ciphertexts (POLY mask elements + 1 body each).
"""
from __future__ import annotations

import numpy as np

POLY = 2048  # GLWE polynomial size (k = 1), as tfhe-rs' default parameter set
NOISE_LOG2 = 17  # fresh noise is TUniform(2^17): every error term is <= 2^17
ACT_BITS = 12  # activations are unsigned 12-bit integers
W_MAX = 127  # last-layer weights are signed integers in [-127, 127]

CT_BYTES = 2 * POLY * 8


def split_head(weights: dict) -> tuple[dict, dict]:
    """Cut a stored head into (public, private).

    public  — what the client needs: the first head layer in the clear plus the
              numbers for quantizing, encrypting and decoding.
    private — the integer last layer, which stays here.
    """
    feat, hidden, classes = (int(weights[k]) for k in ("feat", "hidden", "classes"))
    if not 0 < hidden <= POLY:
        raise ValueError(f"hidden size {hidden} does not fit one ciphertext")
    w1 = np.asarray(weights["w1"], dtype=np.float64).reshape(hidden, feat)
    b1 = np.asarray(weights["b1"], dtype=np.float64).reshape(hidden)
    w2 = np.asarray(weights["w2"], dtype=np.float64).reshape(classes, hidden)
    b2 = np.asarray(weights["b2"], dtype=np.float64).reshape(classes)

    # Backbone features are non-negative with L2 norm 1, so activation j can
    # never exceed ||max(w1_j, 0)|| + max(b1_j, 0). That bound fixes the scale
    # without the server ever seeing data.
    cap = np.linalg.norm(np.maximum(w1, 0.0), axis=1) + np.maximum(b1, 0.0)
    act_max_q = (1 << ACT_BITS) - 1
    act_scale = act_max_q / max(float(cap.max()), 1e-6)

    w_scale = W_MAX / max(float(np.abs(w2).max()), 1e-12)
    out_scale = w_scale * act_scale
    w2q = np.rint(w2 * w_scale).astype(np.int64)
    b2q = np.rint(b2 * out_scale).astype(np.int64)

    # Worst-case output magnitude and worst-case noise, per class.
    l1 = [sum(abs(int(v)) for v in row) for row in w2q]
    z_max = max(max(l * act_max_q + abs(int(b)) for l, b in zip(l1, b2q)), 1)
    msg_bits = z_max.bit_length() + 2  # sign bit + one spare bit
    if msg_bits >= 64 - NOISE_LOG2:
        raise ValueError("head output does not fit the plaintext space")
    delta_log = 64 - msg_bits
    # Decryption is exact as long as |noise| < delta / 2. TUniform noise is
    # bounded, so this is a guarantee, not a probability.
    if (max(max(l1), 1) << NOISE_LOG2) >= (1 << (delta_log - 1)):
        raise ValueError("noise budget exceeded for this head")

    public = {
        "feat": feat,
        "hidden": hidden,
        "classes": classes,
        "w1": w1.ravel().tolist(),
        "b1": b1.tolist(),
        "act_scale": act_scale,
        "act_max_q": act_max_q,
        "out_scale": out_scale,
        "delta_log": delta_log,
        "poly_size": POLY,
        "noise_log2": NOISE_LOG2,
    }
    private = {"w2q": w2q, "b2q": b2q, "delta_log": delta_log}
    return public, private


def _extract_lwe(glwe: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn coefficients 0..count-1 of a GLWE ciphertext into LWE ciphertexts.

    Pure re-indexing: the mask of sample n is the mask polynomial read
    backwards from n, with the wrapped-around part negated (X^POLY = -1).
    Returns (masks [count][POLY], bodies [count]).
    """
    mask_poly, body_poly = glwe[:POLY], glwe[POLY:]
    n = np.arange(count)[:, None]
    j = np.arange(POLY)[None, :]
    masks = mask_poly[(n - j) % POLY]
    masks = np.where(j > n, np.negative(masks), masks)
    return masks, body_poly[:count].copy()


def linear_eval(private: dict, body: bytes) -> bytes:
    """Evaluate the last layer on one encrypted activation vector."""
    if len(body) != CT_BYTES:
        raise ValueError(f"ciphertext must be {CT_BYTES} bytes, got {len(body)}")
    glwe = np.frombuffer(body, dtype="<u8")
    w = private["w2q"].astype(np.uint64)  # two's complement: wraps mod 2^64
    masks, bodies = _extract_lwe(glwe, w.shape[1])

    out = np.empty((w.shape[0], POLY + 1), dtype=np.uint64)
    out[:, :POLY] = w @ masks
    bias = private["b2q"].astype(np.uint64) << np.uint64(private["delta_log"])
    out[:, POLY] = w @ bodies + bias
    return out.astype("<u8").tobytes()
