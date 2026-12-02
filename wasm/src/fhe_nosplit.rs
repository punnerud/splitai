//! Baseline for measurements: the *whole* head under FHE, no split.
//!
//! The client encrypts the quantized feature vector. The server computes
//! layer 1 on ciphertext (linear, cheap), then needs one table lookup
//! (programmable bootstrap) per hidden unit for the ReLU, then layer 2
//! (linear again). That is the minimum number of lookups for this head — one
//! per non-linearity — so this is a best case for "no split".
//!
//! The lookup also rescales: its input is the full-precision pre-activation,
//! its output a `ACT_BITS_NOSPLIT`-bit activation. Unlike the split, the result
//! is approximate (the bootstrap rounds its input and adds noise), so the
//! benchmark reports agreement with the float head instead of bit equality.
//!
//! Not wired into the app. Used by `examples/fhe_bench.rs`.

use crate::fhe::{bytes, words, FheClient, NOISE_LOG2, POLY, W_MAX};
use rayon::prelude::*;
use serde::Deserialize;
use tfhe::core_crypto::prelude::*;

/// Small LWE key the bootstrap runs over — dimension and noise of tfhe-rs'
/// default 128-bit set (`PARAM_MESSAGE_2_CARRY_2_KS_PBS_TUNIFORM_2M128`).
pub const SMALL_LWE: usize = 918;
pub const SMALL_NOISE_LOG2: u32 = 45;
const KS_BASE_LOG: usize = 4;
const KS_LEVEL: usize = 4;
/// Inputs are unsigned 8-bit, activations out of the lookup 6-bit.
pub const X_MAX: i32 = 255;
pub const ACT_BITS_NOSPLIT: u32 = 6;

/// Decomposition of the bootstrap key. More levels = less noise, slower lookup.
#[derive(Clone, Copy, Debug)]
pub struct PbsDecomp {
    pub base_log: usize,
    pub level: usize,
}

#[derive(Deserialize)]
struct Head {
    feat: usize,
    hidden: usize,
    classes: usize,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
}

/// The integer network the server evaluates. All of it stays on the server.
pub struct NoSplitModel {
    pub feat: usize,
    pub hidden: usize,
    pub classes: usize,
    w1q: Vec<i32>,
    b1q: Vec<i64>,
    /// scale of the encrypted inputs and of the pre-activations
    pub delta1: u64,
    /// ReLU + rescale, one entry per bootstrap input slot
    lut: Vec<u64>,
    w2q: Vec<i32>,
    b2q: Vec<i64>,
    pub delta2_log: u32,
    pub out_scale: f64,
}

pub fn quantize_nosplit(weights_json: &str) -> Result<NoSplitModel, String> {
    let h: Head = serde_json::from_str(weights_json).map_err(|e| e.to_string())?;
    let (feat, hidden, classes) = (h.feat, h.hidden, h.classes);

    // Layer 1 in integers: z = w1q . xq + b1q, real pre-activation = z / s1.
    let w1_abs = h.w1.iter().fold(1e-12f64, |m, &v| m.max(v.abs()));
    let s1 = X_MAX as f64 * (W_MAX / w1_abs);
    let w1q: Vec<i32> = h.w1.iter().map(|&v| (v * W_MAX / w1_abs).round() as i32).collect();
    let b1q: Vec<i64> = h.b1.iter().map(|&v| (v * s1).round() as i64).collect();

    // |z| bound for unit-norm inputs; it must stay inside a quarter of the
    // torus on each side of the offset (the lookup needs a padding bit).
    let mut z_bound = 1.0f64;
    let mut cap = 1e-6f64; // same activation bound as the split uses
    for j in 0..hidden {
        let row = &w1q[j * feat..(j + 1) * feat];
        let l2 = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        z_bound = z_bound.max(l2 * X_MAX as f64 * 1.02 + b1q[j].unsigned_abs() as f64);
        let frow = &h.w1[j * feat..(j + 1) * feat];
        let pos: f64 = frow.iter().map(|&v| if v > 0.0 { v * v } else { 0.0 }).sum();
        cap = cap.max(pos.sqrt() + h.b1[j].max(0.0));
    }
    let quarter = (1u64 << 62) as f64;
    let delta1 = (0.8 * quarter / z_bound) as u64;

    // Layer 2 in integers, as in the split but on 6-bit activations.
    let act_max = (1i64 << ACT_BITS_NOSPLIT) - 1;
    let act_scale = act_max as f64 / cap;
    let w2_abs = h.w2.iter().fold(1e-12f64, |m, &v| m.max(v.abs()));
    let out_scale = (W_MAX / w2_abs) * act_scale;
    let w2q: Vec<i32> = h.w2.iter().map(|&v| (v * W_MAX / w2_abs).round() as i32).collect();
    let b2q: Vec<i64> = h.b2.iter().map(|&v| (v * out_scale).round() as i64).collect();
    let mut out_max = 1u128;
    for c in 0..classes {
        let l1: u128 = w2q[c * hidden..(c + 1) * hidden]
            .iter()
            .map(|&v| v.unsigned_abs() as u128)
            .sum();
        out_max = out_max.max(l1 * act_max as u128 + b2q[c].unsigned_abs() as u128);
    }
    let delta2_log = 64 - ((128 - out_max.leading_zeros()) + 2);
    if delta2_log <= NOISE_LOG2 + 2 {
        return Err("head output does not fit the plaintext space".into());
    }

    // Slot i of the lookup is the phase i * q / 2N. Phase = z * delta1 + q/4.
    let slot = 64 - (POLY.trailing_zeros() + 1);
    let lut = (0..POLY as u64)
        .map(|i| {
            let z = ((i << slot) as f64 - quarter) / delta1 as f64;
            let a = ((z / s1).max(0.0) * act_scale).round().min(act_max as f64);
            (a as u64) << delta2_log
        })
        .collect();

    Ok(NoSplitModel {
        feat, hidden, classes, w1q, b1q, delta1, lut, w2q, b2q, delta2_log, out_scale,
    })
}

impl NoSplitModel {
    pub fn quantize_input(&self, feat: &[f32]) -> Vec<i32> {
        feat.iter()
            .map(|&v| ((v as f64 * X_MAX as f64).round() as i32).clamp(0, X_MAX))
            .collect()
    }

    /// The same integer network without encryption (and without noise).
    pub fn plain(&self, xq: &[i32]) -> Vec<i64> {
        let slot = 64 - (POLY.trailing_zeros() + 1);
        let acts: Vec<i64> = (0..self.hidden)
            .map(|j| {
                let z: i64 = self.b1q[j]
                    + (0..self.feat)
                        .map(|f| self.w1q[j * self.feat + f] as i64 * xq[f] as i64)
                        .sum::<i64>();
                let phase = (z as u64).wrapping_mul(self.delta1).wrapping_add(1 << 62);
                let idx = (phase.wrapping_add(1 << (slot - 1)) >> slot) as usize;
                (self.lut[idx.min(POLY - 1)] >> self.delta2_log) as i64
            })
            .collect();
        (0..self.classes)
            .map(|c| {
                self.b2q[c]
                    + (0..self.hidden)
                        .map(|h| self.w2q[c * self.hidden + h] as i64 * acts[h])
                        .sum::<i64>()
            })
            .collect()
    }
}

/// What the client must generate and upload before the server can do lookups.
pub struct ServerKeys {
    ksk: LweKeyswitchKeyOwned<u64>,
    bsk: FourierLweBootstrapKeyOwned,
    /// size of the keys in their compressed (seeded) form, as they would be sent
    pub upload_bytes: usize,
}

impl FheClient {
    pub fn server_keys(&mut self, decomp: PbsDecomp) -> ServerKeys {
        let mut boxed = new_seeder();
        let seeder = boxed.as_mut();
        let mut secret_gen = SecretRandomGenerator::<DefaultRandomGenerator>::new(seeder.seed());
        let small_sk =
            allocate_and_generate_new_binary_lwe_secret_key(LweDimension(SMALL_LWE), &mut secret_gen);
        let modulus = CiphertextModulus::new_native();

        let seeded_bsk = par_allocate_and_generate_new_seeded_lwe_bootstrap_key(
            &small_sk,
            &self.sk,
            DecompositionBaseLog(decomp.base_log),
            DecompositionLevelCount(decomp.level),
            DynamicDistribution::new_t_uniform(NOISE_LOG2),
            modulus,
            seeder,
        );
        let seeded_ksk = allocate_and_generate_new_seeded_lwe_keyswitch_key(
            &self.sk.as_lwe_secret_key(),
            &small_sk,
            DecompositionBaseLog(KS_BASE_LOG),
            DecompositionLevelCount(KS_LEVEL),
            DynamicDistribution::new_t_uniform(SMALL_NOISE_LOG2),
            modulus,
            seeder,
        );
        let upload_bytes = (seeded_bsk.as_ref().len() + seeded_ksk.as_ref().len()) * 8;

        let std_bsk = seeded_bsk.par_decompress_into_lwe_bootstrap_key();
        let mut bsk = FourierLweBootstrapKey::new(
            LweDimension(SMALL_LWE),
            GlweSize(2),
            PolynomialSize(POLY),
            DecompositionBaseLog(decomp.base_log),
            DecompositionLevelCount(decomp.level),
        );
        par_convert_standard_lwe_bootstrap_key_to_fourier(&std_bsk, &mut bsk);
        ServerKeys { ksk: seeded_ksk.decompress_into_lwe_keyswitch_key(), bsk, upload_bytes }
    }
}

/// The whole head on ciphertext. Returns one LWE ciphertext per class and the
/// number of table lookups performed.
pub fn eval_nosplit(
    m: &NoSplitModel,
    keys: &ServerKeys,
    glwe: &[u8],
    parallel: bool,
) -> (Vec<u8>, usize) {
    let modulus = CiphertextModulus::new_native();
    let ct = GlweCiphertext::from_container(words(glwe), PolynomialSize(POLY), modulus);
    let inputs: Vec<Vec<u64>> = (0..m.feat)
        .map(|f| {
            let mut lwe = LweCiphertext::new(0u64, LweSize(POLY + 1), modulus);
            extract_lwe_sample_from_glwe_ciphertext(&ct, &mut lwe, MonomialDegree(f));
            lwe.into_container()
        })
        .collect();
    let accumulator = allocate_and_trivially_encrypt_new_glwe_ciphertext(
        GlweSize(2),
        &PlaintextList::from_container(m.lut.clone()),
        modulus,
    );

    let unit = |j: usize| -> Vec<u64> {
        // layer 1: linear, free
        let mut acc = vec![0u64; POLY + 1];
        for (f, lwe) in inputs.iter().enumerate() {
            let w = m.w1q[j * m.feat + f] as i64 as u64;
            for (a, &x) in acc.iter_mut().zip(lwe) {
                *a = a.wrapping_add(x.wrapping_mul(w));
            }
        }
        acc[POLY] = acc[POLY]
            .wrapping_add((m.b1q[j] as u64).wrapping_mul(m.delta1))
            .wrapping_add(1 << 62);
        // ReLU: one table lookup (keyswitch + programmable bootstrap)
        let big = LweCiphertext::from_container(acc, modulus);
        let mut small = LweCiphertext::new(0u64, LweSize(SMALL_LWE + 1), modulus);
        keyswitch_lwe_ciphertext(&keys.ksk, &big, &mut small);
        let mut out = LweCiphertext::new(0u64, LweSize(POLY + 1), modulus);
        programmable_bootstrap_lwe_ciphertext(&small, &mut out, &accumulator, &keys.bsk);
        out.into_container()
    };
    let acts: Vec<Vec<u64>> = if parallel {
        (0..m.hidden).into_par_iter().map(unit).collect()
    } else {
        (0..m.hidden).map(unit).collect()
    };

    // layer 2: linear, free
    let mut out = Vec::with_capacity(m.classes * (POLY + 1));
    for c in 0..m.classes {
        let mut acc = vec![0u64; POLY + 1];
        for (h, lwe) in acts.iter().enumerate() {
            let w = m.w2q[c * m.hidden + h] as i64 as u64;
            for (a, &x) in acc.iter_mut().zip(lwe) {
                *a = a.wrapping_add(x.wrapping_mul(w));
            }
        }
        acc[POLY] = acc[POLY].wrapping_add((m.b2q[c] as u64) << m.delta2_log);
        out.extend_from_slice(&acc);
    }
    (bytes(&out), m.hidden)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MlpHead;

    #[test]
    fn whole_head_under_fhe_agrees_with_the_float_head() {
        let mut head = MlpHead::new(3, 8);
        let feats: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                let mut f = vec![0.05f32; 32];
                f[c] = 1.0;
                let n = f.iter().map(|v| v * v).sum::<f32>().sqrt();
                f.iter().map(|v| v / n).collect()
            })
            .collect();
        for i in 0..12 {
            head.add_sample(&feats[i % 3], i % 3);
        }
        for _ in 0..300 {
            head.train_epoch(0.3);
        }
        let model = quantize_nosplit(&head.export_json()).unwrap();
        let mut client = FheClient::generate();
        let keys = client.server_keys(PbsDecomp { base_log: 15, level: 2 });
        for (c, f) in feats.iter().enumerate() {
            let xq = model.quantize_input(f);
            let ct = client.encrypt_scaled(&xq, model.delta1).unwrap();
            let (out, lookups) = eval_nosplit(&model, &keys, &ct, true);
            assert_eq!(lookups, 8);
            let got = client.decrypt_ints(&out, model.delta2_log).unwrap();
            let top = (0..3).max_by_key(|&k| got[k]).unwrap();
            assert_eq!(top, c);
            // close to the noise-free integer network (lookups are approximate)
            for (g, w) in got.iter().zip(model.plain(&xq)) {
                assert!(((g - w) as f64 / model.out_scale).abs() < 0.5);
            }
        }
    }
}
