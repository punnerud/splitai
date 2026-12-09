//! Smaller ciphertexts by modulus switching: send only the top `bits` bits of
//! every 64-bit word.
//!
//! Dropping low bits adds rounding noise. A ciphertext tolerates noise up to
//! half of `delta` (the gap between two messages), and `delta` grows as the
//! messages get smaller — so the fewer bits the model needs, the more of each
//! word can be thrown away.

use crate::fhe::{bytes, words, NOISE_LOG2, POLY};
use wasm_bindgen::prelude::*;

/// Rounding noise is budgeted at this many standard deviations.
pub const SIGMAS: f64 = 8.0;

/// Keep the top `bits` bits of each word (rounded), packed back to back,
/// least significant bit first.
pub fn compress(ct: &[u8], bits: u32) -> Vec<u8> {
    assert!((1..=64).contains(&bits));
    let mut out = Vec::with_capacity(ct.len() * bits as usize / 64 + 8);
    let (mut acc, mut filled) = (0u128, 0u32);
    for w in words(ct) {
        let top = if bits == 64 {
            w
        } else {
            // Round to nearest, ties to even. Ties are common, not rare: after
            // one switch every word is a multiple of that step, so a second,
            // coarser switch hits exact halves all the time. Rounding those
            // always up adds a bias per word that the key then sums over
            // ~POLY/2 words (measured: wrong answers at 18 bits up, 16 down).
            let (shift, half) = (64 - bits, 1u64 << (63 - bits));
            let (top, low) = (w >> shift, w & ((half << 1) - 1));
            let up = low > half || (low == half && top & 1 == 1);
            (top + up as u64) & ((1u64 << bits) - 1)
        };
        acc |= (top as u128) << filled;
        filled += bits;
        while filled >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            filled -= 8;
        }
    }
    if filled > 0 {
        out.push(acc as u8);
    }
    out
}

/// Inverse of [`compress`]: back to 64-bit words, low bits zero.
pub fn expand(data: &[u8], bits: u32, n_words: usize) -> Result<Vec<u8>, String> {
    if !(1..=64).contains(&bits) || data.len() != (n_words * bits as usize).div_ceil(8) {
        return Err(format!("packed ciphertext must be {} bytes, got {}",
                           (n_words * bits.clamp(1, 64) as usize).div_ceil(8), data.len()));
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut out = Vec::with_capacity(n_words);
    let (mut acc, mut filled, mut src) = (0u128, 0u32, data.iter());
    for _ in 0..n_words {
        while filled < bits {
            acc |= (*src.next().unwrap() as u128) << filled;
            filled += 8;
        }
        out.push(((acc as u64) & mask) << (64 - bits));
        acc >>= bits;
        filled -= bits;
    }
    Ok(bytes(&out))
}

/// The request as it goes over the wire: the mask polynomial plus only the
/// `hidden` body coefficients that carry an activation, `bits` bits each.
pub fn pack_request(glwe: &[u8], hidden: usize, bits: u32) -> Result<Vec<u8>, String> {
    if glwe.len() != 2 * POLY * 8 || hidden == 0 || hidden > POLY {
        return Err("not a GLWE ciphertext".into());
    }
    Ok(compress(&glwe[..(POLY + hidden) * 8], bits))
}

/// Inverse of [`pack_request`]; the body coefficients that were not sent are
/// zero (the server never reads them).
pub fn unpack_request(data: &[u8], hidden: usize, bits: u32) -> Result<Vec<u8>, String> {
    if hidden == 0 || hidden > POLY {
        return Err("bad hidden size".into());
    }
    let mut glwe = expand(data, bits, POLY + hidden)?;
    glwe.resize(2 * POLY * 8, 0);
    Ok(glwe)
}

#[wasm_bindgen]
pub fn fhe_pack_request(glwe: &[u8], hidden: usize, bits: u32) -> Result<Vec<u8>, JsError> {
    pack_request(glwe, hidden, bits).map_err(|e| JsError::new(&e))
}

#[wasm_bindgen]
pub fn fhe_unpack_request(data: &[u8], hidden: usize, bits: u32) -> Result<Vec<u8>, JsError> {
    unpack_request(data, hidden, bits).map_err(|e| JsError::new(&e))
}

/// Pack the answer (LWE ciphertexts) to `bits` bits per word.
#[wasm_bindgen]
pub fn fhe_pack(data: &[u8], bits: u32) -> Result<Vec<u8>, JsError> {
    if data.len() % 8 != 0 || !(1..=64).contains(&bits) {
        return Err(JsError::new("bad ciphertext"));
    }
    Ok(compress(data, bits))
}

/// Inverse of [`fhe_pack`] for `n_words` 64-bit words.
#[wasm_bindgen]
pub fn fhe_unpack(data: &[u8], bits: u32, n_words: usize) -> Result<Vec<u8>, JsError> {
    expand(data, bits, n_words).map_err(|e| JsError::new(&e))
}

/// Standard deviation, in units of the dropped step, of the rounding noise in
/// one decrypted value of a switched LWE ciphertext: the body's own rounding
/// plus one term per key bit that is 1 (half of POLY on average).
fn down_sigma() -> f64 {
    ((1.0 + POLY as f64 / 2.0) / 12.0).sqrt()
}

/// The same for the upload, after the server has applied one weight row to it.
/// All activations share one mask polynomial, so their rounding errors are
/// correlated through the key: mask coefficient k contributes its error times
/// `sum_n w[n] * s[n-k]`. Key bits average 1/2, not 0, so that sum has mean
/// `sum(w) / 2` — a row whose weights share a sign is several times noisier
/// than its L2 norm suggests. (Measured: 5x for 24 weights of +1.)
pub fn up_sigma(row: &[i32]) -> f64 {
    let l2: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum();
    let sum: f64 = row.iter().map(|&v| v as f64).sum();
    ((l2 + POLY as f64 * (l2 + sum * sum) / 4.0) / 12.0).sqrt()
}

/// Bits per word needed (upload, download) so that the encrypted linear layer
/// `w` (`classes` rows of `hidden` integers) still decrypts exactly, with the
/// rounding noise below `delta / 2` at `sigmas` standard deviations.
pub fn bits_needed(delta_log: u32, w: &[i32], hidden: usize, sigmas: f64) -> (u32, u32) {
    let rows = || w.chunks(hidden);
    let l1 = rows().map(|r| r.iter().map(|&v| v.abs() as f64).sum::<f64>()).fold(0.0, f64::max);
    let up = rows().map(up_sigma).fold(1e-9, f64::max);
    let half = 2f64.powi(delta_log as i32 - 1);
    let fresh = l1 * 2f64.powi(NOISE_LOG2 as i32); // hard bound, not a sigma
    // Give each of the two rounding sources 60 % of what is left: together
    // sqrt(0.36 + 0.36) = 0.85 of the budget.
    let each = 0.6 * (half - fresh) / sigmas;
    let bits = |step: f64| (64.0 - step.log2().floor()).clamp(1.0, 64.0) as u32;
    (bits(each / up), bits(each / down_sigma()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_the_top_bits() {
        let ws: Vec<u64> = (0..1000u64).map(|i| i.wrapping_mul(0x9E3779B97F4A7C15)).collect();
        let ct = bytes(&ws);
        assert_eq!(expand(&compress(&ct, 64), 64, ws.len()).unwrap(), ct);
        assert!(expand(&ct[1..], 64, ws.len()).is_err());
        for bits in [20u32, 33, 47] {
            let packed = compress(&ct, bits);
            assert_eq!(packed.len(), (ws.len() * bits as usize).div_ceil(8));
            for (a, b) in ws.iter().zip(words(&expand(&packed, bits, ws.len()).unwrap())) {
                let err = a.wrapping_sub(b) as i64;
                assert!(err.unsigned_abs() <= 1 << (63 - bits));
            }
        }
    }

    /// Two switches in a row (upload, then download) and rows whose weights
    /// share a sign: the two cases a naive noise model gets wrong.
    #[test]
    fn packed_round_trip_is_exact_in_the_hard_cases() {
        use crate::fhe::{linear_eval, FheClient};
        let (hidden, classes) = (24usize, 2usize);
        let mut client = FheClient::generate();
        for (act_max, w_abs) in [(3i32, 1i32), (4095, 127)] {
            // row 0: all weights positive; row 1: alternating signs
            let w: Vec<i32> = (0..classes * hidden)
                .map(|i| if i < hidden || i % 2 == 0 { w_abs } else { -w_abs })
                .collect();
            let b = vec![-(act_max as i64), act_max as i64];
            let z_max = (hidden as u64 * w_abs as u64 + 1) * act_max as u64;
            let delta_log = 64 - ((64 - z_max.leading_zeros()) + 2);
            let (up, down) = bits_needed(delta_log, &w, hidden, SIGMAS);
            assert!(up < 64 && down < 64);
            for t in 0..100 {
                let acts: Vec<i32> = (0..hidden).map(|i| ((i * 7 + t * 13) as i32 * 37) % (act_max + 1)).collect();
                let ct = client.encrypt_ints(&acts, delta_log).unwrap();
                let sent = pack_request(&ct, hidden, up).unwrap();
                let out = linear_eval(&unpack_request(&sent, hidden, up).unwrap(), &w, &b, delta_log).unwrap();
                let back = expand(&compress(&out, down), down, classes * (POLY + 1)).unwrap();
                let want: Vec<i64> = (0..classes)
                    .map(|c| b[c] + (0..hidden).map(|h| w[c * hidden + h] as i64 * acts[h] as i64).sum::<i64>())
                    .collect();
                assert_eq!(client.decrypt_ints(&back, delta_log).unwrap(), want);
            }
        }
    }
}
