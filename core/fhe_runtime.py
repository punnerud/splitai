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

Packed wire format (what the app sends; wasm/src/fhe_compress.rs): the same
words cut down to their top `up_bits` / `down_bits` bits and packed back to
back. Most of each 64-bit word lies below the noise, so dropping it changes
nothing as long as the added rounding noise stays inside the budget. The
request also leaves out the body coefficients that carry no activation.
"""
from __future__ import annotations

import math

import numpy as np

POLY = 2048  # GLWE polynomial size (k = 1), as tfhe-rs' default parameter set
NOISE_LOG2 = 17  # fresh noise is TUniform(2^17): every error term is <= 2^17
ACT_BITS = 12  # activations are unsigned 12-bit integers
W_MAX = 127  # last-layer weights are signed integers in [-127, 127]

CT_BYTES = 2 * POLY * 8
SIGMAS = 8.0  # rounding noise is budgeted at this many standard deviations


def pack(words: np.ndarray, bits: int) -> bytes:
    """Keep the top `bits` bits of each uint64 (round to nearest, ties to
    even), packed back to back, least significant bit first."""
    words = np.asarray(words, dtype=np.uint64).ravel()
    if bits < 64:
        shift, half = np.uint64(64 - bits), np.uint64(1 << (63 - bits))
        top = words >> shift
        low = words & np.uint64((1 << (64 - bits)) - 1)
        up = (low > half) | ((low == half) & ((top & np.uint64(1)) == 1))
        words = (top + up.astype(np.uint64)) & np.uint64((1 << bits) - 1)
    bit = (words[:, None] >> np.arange(bits, dtype=np.uint64)) & np.uint64(1)
    return np.packbits(bit.astype(np.uint8).ravel(), bitorder="little").tobytes()


def unpack(data: bytes, bits: int, n_words: int) -> np.ndarray:
    """Inverse of `pack`: uint64 words with the low bits zero."""
    want = (n_words * bits + 7) // 8
    if len(data) != want:
        raise ValueError(f"packed ciphertext must be {want} bytes, got {len(data)}")
    bit = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    bit = bit[: n_words * bits].reshape(n_words, bits).astype(np.uint64)
    words = (bit << np.arange(bits, dtype=np.uint64)).sum(axis=1, dtype=np.uint64)
    return words << np.uint64(64 - bits)


def bits_needed(delta_log: int, w2q: np.ndarray) -> tuple[int, int]:
    """Bits per word (upload, download) that keep decryption exact at SIGMAS
    standard deviations of rounding noise. Mirrors fhe_compress.rs, including
    the term for weight rows that share a sign (all activations share one mask
    polynomial, so their rounding errors add up through the key)."""
    w = w2q.astype(np.float64)
    l2, total = (w * w).sum(axis=1), w.sum(axis=1)
    up_sigma = max(float(np.sqrt((l2 + POLY * (l2 + total * total) / 4.0) / 12.0).max()), 1e-9)
    down_sigma = math.sqrt((1.0 + POLY / 2.0) / 12.0)
    half = 2.0 ** (delta_log - 1)
    fresh = float(np.abs(w).sum(axis=1).max()) * 2.0**NOISE_LOG2
    each = 0.6 * (half - fresh) / SIGMAS

    def bits(step: float) -> int:
        return int(min(max(64.0 - math.floor(math.log2(step)), 1.0), 64.0))

    return bits(each / up_sigma), bits(each / down_sigma)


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

    up_bits, down_bits = bits_needed(delta_log, w2q)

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
        "up_bits": up_bits,
        "down_bits": down_bits,
    }
    private = {"w2q": w2q, "b2q": b2q, "delta_log": delta_log,
               "up_bits": up_bits, "down_bits": down_bits}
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


def linear_eval_packed(private: dict, body: bytes) -> bytes:
    """`linear_eval` on the packed wire format, in and out."""
    hidden = private["w2q"].shape[1]
    glwe = np.zeros(2 * POLY, dtype=np.uint64)
    glwe[: POLY + hidden] = unpack(body, private["up_bits"], POLY + hidden)
    out = linear_eval(private, glwe.astype("<u8").tobytes())
    return pack(np.frombuffer(out, dtype="<u8"), private["down_bits"])
