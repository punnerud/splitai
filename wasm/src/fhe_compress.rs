//! Smaller ciphertexts by modulus switching: send only the top `bits` bits of
//! every 64-bit word.
//!
//! Dropping low bits adds rounding noise. A ciphertext tolerates noise up to
//! half of `delta` (the gap between two messages), and `delta` grows as the
//! messages get smaller — so the fewer bits the model needs, the more of each
//! word can be thrown away. Benchmark-only (native builds); not used by the app.

use crate::fhe::{bytes, words, NOISE_LOG2, POLY};

/// Keep the top `bits` bits of each word (rounded), packed back to back.
pub fn compress(ct: &[u8], bits: u32) -> Vec<u8> {
    assert!((1..=64).contains(&bits));
    let mut out = Vec::with_capacity(ct.len() * bits as usize / 64 + 8);
    let (mut acc, mut filled) = (0u128, 0u32);
    for w in words(ct) {
        let top = if bits == 64 { w } else { w.wrapping_add(1 << (63 - bits)) >> (64 - bits) };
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
pub fn expand(data: &[u8], bits: u32, n_words: usize) -> Vec<u8> {
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut out = Vec::with_capacity(n_words);
    let (mut acc, mut filled, mut src) = (0u128, 0u32, data.iter());
    for _ in 0..n_words {
        while filled < bits {
            acc |= (*src.next().expect("truncated") as u128) << filled;
            filled += 8;
        }
        out.push(((acc as u64) & mask) << (64 - bits));
        acc >>= bits;
        filled -= bits;
    }
    bytes(&out)
}

/// Standard deviation, in units of the dropped step, of the rounding noise one
/// switched ciphertext adds to a decrypted value: the body's own rounding plus
/// one term per key bit that is 1 (half of POLY on average).
fn rounding_sigma() -> f64 {
    ((1.0 + POLY as f64 / 2.0) / 12.0).sqrt()
}

/// Bits per word needed (upload, download) so that the encrypted linear layer
/// still decrypts exactly, with all noise below `delta / 2` at `sigmas`
/// standard deviations. `w_l1` / `w_l2` are the largest row norms of the
/// integer weights.
pub fn bits_needed(delta_log: u32, w_l1: f64, w_l2: f64, sigmas: f64) -> (u32, u32) {
    let half = 2f64.powi(delta_log as i32 - 1);
    let fresh = w_l1 * 2f64.powi(NOISE_LOG2 as i32); // hard bound, not a sigma
    // Give each of the two rounding sources 60 % of what is left: together
    // sqrt(0.36 + 0.36) = 0.85 of the budget.
    let each = 0.6 * (half - fresh) / sigmas;
    let step_up = each / (rounding_sigma() * w_l2);
    let step_down = each / rounding_sigma();
    let bits = |step: f64| (64.0 - step.log2().floor()).clamp(1.0, 64.0) as u32;
    (bits(step_up), bits(step_down))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_the_top_bits() {
        let ws: Vec<u64> = (0..1000u64).map(|i| i.wrapping_mul(0x9E3779B97F4A7C15)).collect();
        let ct = bytes(&ws);
        assert_eq!(expand(&compress(&ct, 64), 64, ws.len()), ct);
        for bits in [20u32, 33, 47] {
            let packed = compress(&ct, bits);
            assert_eq!(packed.len(), (ws.len() * bits as usize).div_ceil(8));
            for (a, b) in ws.iter().zip(words(&expand(&packed, bits, ws.len()))) {
                let err = a.wrapping_sub(b) as i64;
                assert!(err.unsigned_abs() <= 1 << (63 - bits));
            }
        }
    }
}
