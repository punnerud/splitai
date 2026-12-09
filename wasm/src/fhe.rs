//! Split inference under homomorphic encryption (TFHE/LWE via `tfhe-rs`).
//!
//! The head is cut once more: the client runs the first head layer + ReLU in
//! the clear, quantizes the activations to small integers and encrypts them.
//! The server only evaluates the last, *linear* layer on ciphertext — additions
//! and multiplications by known integer weights — so it needs **no table
//! lookups (bootstraps) and no evaluation keys**. It never holds the secret
//! key and sees neither the activations nor the answer.
//!
//! Wire format (all little-endian `u64`):
//!   * request : one GLWE ciphertext, `POLY` mask coefficients + `POLY` body
//!     coefficients. Activation `i` is the message in coefficient `i`.
//!   * response: `classes` LWE ciphertexts of dimension `POLY`
//!     (`POLY` mask elements + 1 body each), one encrypted logit per class.
//!
//! Messages are signed integers stored in the top bits of the torus:
//! `plaintext = m * 2^delta_log (mod 2^64)`.
//!
//! `core/fhe_runtime.py` is the numpy twin of `linear_eval` / `quantize_head`.

use serde::{Deserialize, Serialize};
use tfhe::core_crypto::prelude::*;
use wasm_bindgen::prelude::*;

/// GLWE polynomial size (k = 1). Same ring and noise as the current tfhe-rs
/// default parameter set (`PARAM_MESSAGE_2_CARRY_2_KS_PBS_TUNIFORM_2M128`).
pub const POLY: usize = 2048;
/// Fresh noise is TUniform(2^17): every error term e satisfies |e| <= 2^17.
pub const NOISE_LOG2: u32 = 17;
/// Activations are quantized to unsigned `ACT_BITS`-bit integers.
pub const ACT_BITS: u32 = 12;
/// Last-layer weights are quantized to signed integers in [-W_MAX, W_MAX].
pub const W_MAX: f64 = 127.0;

const CT_BYTES: usize = 2 * POLY * 8;
const LWE_WORDS: usize = POLY + 1;
#[cfg(not(target_arch = "wasm32"))]
const GLWE_WORDS: usize = 2 * POLY;

pub(crate) fn words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub(crate) fn bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn check_delta(delta_log: u32) -> Result<(), String> {
    if (NOISE_LOG2 + 2..64).contains(&delta_log) {
        Ok(())
    } else {
        Err(format!("delta_log {delta_log} out of range"))
    }
}

// ---- Client: key generation, encryption, decryption -------------------------

/// Holds the secret key. Lives only in the browser; nothing in here is ever
/// serialized or sent anywhere.
#[wasm_bindgen]
pub struct FheClient {
    pub(crate) sk: GlweSecretKeyOwned<u64>,
    pub(crate) enc: EncryptionRandomGenerator<DefaultRandomGenerator>,
}

impl FheClient {
    pub fn generate() -> FheClient {
        let mut boxed = new_seeder();
        let seeder = boxed.as_mut();
        let mut secret_gen = SecretRandomGenerator::<DefaultRandomGenerator>::new(seeder.seed());
        let sk = allocate_and_generate_new_binary_glwe_secret_key(
            GlweDimension(1),
            PolynomialSize(POLY),
            &mut secret_gen,
        );
        let enc = EncryptionRandomGenerator::<DefaultRandomGenerator>::new(seeder.seed(), seeder);
        FheClient { sk, enc }
    }

    pub fn encrypt_ints(&mut self, values: &[i32], delta_log: u32) -> Result<Vec<u8>, String> {
        check_delta(delta_log)?;
        self.encrypt_scaled(values, 1u64 << delta_log)
    }

    /// Like `encrypt_ints`, with an arbitrary scale: plaintext = value * delta.
    pub fn encrypt_scaled(&mut self, values: &[i32], delta: u64) -> Result<Vec<u8>, String> {
        if values.len() > POLY {
            return Err(format!("at most {POLY} values per ciphertext"));
        }
        let mut pt = PlaintextList::new(0u64, PlaintextCount(POLY));
        for (dst, &v) in pt.as_mut().iter_mut().zip(values) {
            *dst = (v as i64 as u64).wrapping_mul(delta);
        }
        let mut ct = GlweCiphertext::new(
            0u64,
            GlweSize(2),
            PolynomialSize(POLY),
            CiphertextModulus::new_native(),
        );
        encrypt_glwe_ciphertext(
            &self.sk,
            &mut ct,
            &pt,
            DynamicDistribution::new_t_uniform(NOISE_LOG2),
            &mut self.enc,
        );
        Ok(bytes(ct.as_ref()))
    }

    pub fn decrypt_ints(&self, data: &[u8], delta_log: u32) -> Result<Vec<i64>, String> {
        check_delta(delta_log)?;
        if data.is_empty() || data.len() % (LWE_WORDS * 8) != 0 {
            return Err("response is not a list of LWE ciphertexts".into());
        }
        let lwe_sk = self.sk.as_lwe_secret_key();
        let half = 1u64 << (delta_log - 1);
        Ok(words(data)
            .chunks_exact(LWE_WORDS)
            .map(|c| {
                let ct = LweCiphertext::from_container(c, CiphertextModulus::new_native());
                let pt = decrypt_lwe_ciphertext(&lwe_sk, &ct).0;
                // round to the nearest multiple of delta, keep the sign
                (pt.wrapping_add(half) as i64) >> delta_log
            })
            .collect())
    }

    /// Decrypt packed GLWE ciphertexts (the answer of [`linear_eval_packed`]):
    /// `POLY` integers per ciphertext, one per coefficient. Native only for
    /// now (the browser app does not use packed answers).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decrypt_packed(&self, data: &[u8], delta_log: u32) -> Result<Vec<i64>, String> {
        check_delta(delta_log)?;
        if data.is_empty() || data.len() % CT_BYTES != 0 {
            return Err("response is not a list of GLWE ciphertexts".into());
        }
        let half = 1u64 << (delta_log - 1);
        let w = words(data);
        let mut out = Vec::with_capacity(w.len() / 2);
        let mut pt = PlaintextList::new(0u64, PlaintextCount(POLY));
        for c in w.chunks_exact(GLWE_WORDS) {
            let ct = GlweCiphertext::from_container(
                c,
                PolynomialSize(POLY),
                CiphertextModulus::new_native(),
            );
            decrypt_glwe_ciphertext(&self.sk, &ct, &mut pt);
            out.extend(pt.as_ref().iter().map(|&p| (p.wrapping_add(half) as i64) >> delta_log));
        }
        Ok(out)
    }
}

#[wasm_bindgen]
impl FheClient {
    /// Generate a fresh secret key from the browser's CSPRNG.
    #[wasm_bindgen(constructor)]
    pub fn new() -> FheClient {
        FheClient::generate()
    }

    /// Encrypt up to `POLY` small integers into one GLWE ciphertext.
    pub fn encrypt(&mut self, values: &[i32], delta_log: u32) -> Result<Vec<u8>, JsError> {
        self.encrypt_ints(values, delta_log).map_err(|e| JsError::new(&e))
    }

    /// Decrypt the server's answer: one integer per LWE ciphertext. Returned as
    /// f64 (exact — the values are far below 2^53).
    pub fn decrypt(&self, data: &[u8], delta_log: u32) -> Result<Vec<f64>, JsError> {
        self.decrypt_ints(data, delta_log)
            .map(|v| v.into_iter().map(|x| x as f64).collect())
            .map_err(|e| JsError::new(&e))
    }
}

impl Default for FheClient {
    fn default() -> Self {
        Self::new()
    }
}

// ---- Server: the linear layer on ciphertext ---------------------------------

/// `out[c] = sum_h w[c][h] * Enc(a[h]) + b[c]` — only additions and
/// multiplications by clear integers. No bootstrapping, no keys.
///
/// `w` is `[classes][hidden]` row-major. This is the reference implementation
/// (used when the app runs without a server); Django does the same in numpy.
pub fn linear_eval(
    glwe: &[u8],
    w: &[i32],
    b: &[i64],
    delta_log: u32,
) -> Result<Vec<u8>, String> {
    check_delta(delta_log)?;
    let classes = b.len();
    if glwe.len() != CT_BYTES {
        return Err(format!("ciphertext must be {CT_BYTES} bytes, got {}", glwe.len()));
    }
    if classes == 0 || w.is_empty() || w.len() % classes != 0 || w.len() / classes > POLY {
        return Err("weight shape does not match".into());
    }
    let hidden = w.len() / classes;
    let modulus = CiphertextModulus::new_native();
    let ct = GlweCiphertext::from_container(words(glwe), PolynomialSize(POLY), modulus);

    // One LWE ciphertext per activation (pure re-indexing of the GLWE mask).
    let mut acts = Vec::with_capacity(hidden);
    for h in 0..hidden {
        let mut lwe = LweCiphertext::new(0u64, LweSize(LWE_WORDS), modulus);
        extract_lwe_sample_from_glwe_ciphertext(&ct, &mut lwe, MonomialDegree(h));
        acts.push(lwe);
    }

    let mut out = Vec::with_capacity(classes * LWE_WORDS);
    for c in 0..classes {
        let mut acc = vec![0u64; LWE_WORDS];
        for (h, lwe) in acts.iter().enumerate() {
            let wq = w[c * hidden + h] as i64 as u64;
            for (a, &x) in acc.iter_mut().zip(lwe.as_ref()) {
                *a = a.wrapping_add(x.wrapping_mul(wq));
            }
        }
        acc[POLY] = acc[POLY].wrapping_add((b[c] as u64) << delta_log);
        out.extend_from_slice(&acc);
    }
    Ok(bytes(&out))
}

/// The same linear layer for many positions at once ("channel-major" packing),
/// e.g. a 1x1 convolution over a feature map.
///
/// `cts` holds one GLWE ciphertext per *input channel*; coefficient `p` of
/// ciphertext `c` is the activation of channel `c` at position `p`. The answer
/// holds one GLWE ciphertext per *output channel*, packed the same way:
///
///   `out[k] = sum_c w[k][c] * cts[c] + b[k]`     (`w` is `[out][in]` row-major)
///
/// Whole ciphertexts are multiplied by clear integers and added — no sample
/// extraction, no bootstrapping, no keys. The bias is added to every
/// coefficient, so unused positions decrypt to `b[k]`.
///
/// Refuses weights whose worst-case noise could reach `delta / 2`
/// (`sum_c |w[k][c]| * 2^NOISE_LOG2`), so a wrong `delta_log` cannot silently
/// give wrong answers. `parallel` spreads the output channels over all cores.
/// Native only for now, like [`FheClient::decrypt_packed`].
#[cfg(not(target_arch = "wasm32"))]
pub fn linear_eval_packed(
    cts: &[u8],
    w: &[i32],
    b: &[i64],
    delta_log: u32,
    parallel: bool,
) -> Result<Vec<u8>, String> {
    check_delta(delta_log)?;
    let outs = b.len();
    if cts.is_empty() || cts.len() % CT_BYTES != 0 {
        return Err("request is not a list of GLWE ciphertexts".into());
    }
    let ins = cts.len() / CT_BYTES;
    if outs == 0 || w.len() != outs * ins {
        return Err("weight shape does not match".into());
    }
    for row in w.chunks_exact(ins) {
        let l1: u128 = row.iter().map(|&v| v.unsigned_abs() as u128).sum();
        if (l1 << NOISE_LOG2) >= (1u128 << (delta_log - 1)) {
            return Err("noise budget exceeded for these weights".into());
        }
    }
    let cts = words(cts);
    let row = |k: usize, acc: &mut [u64]| {
        for (ct, &wq) in cts.chunks_exact(GLWE_WORDS).zip(&w[k * ins..(k + 1) * ins]) {
            if wq == 0 {
                continue;
            }
            let wq = wq as i64 as u64;
            for (a, &x) in acc.iter_mut().zip(ct) {
                *a = a.wrapping_add(x.wrapping_mul(wq));
            }
        }
        let bias = (b[k] as u64) << delta_log;
        for a in &mut acc[POLY..] {
            *a = a.wrapping_add(bias);
        }
    };
    let mut out = vec![0u64; outs * GLWE_WORDS];
    if parallel {
        use rayon::prelude::*;
        out.par_chunks_mut(GLWE_WORDS).enumerate().for_each(|(k, acc)| row(k, acc));
    } else {
        out.chunks_mut(GLWE_WORDS).enumerate().for_each(|(k, acc)| row(k, acc));
    }
    Ok(bytes(&out))
}

/// wasm entry point for [`linear_eval`]. `b` holds integers passed as f64.
#[wasm_bindgen]
pub fn fhe_linear_eval(
    glwe: &[u8],
    w: &[i32],
    b: &[f64],
    delta_log: u32,
) -> Result<Vec<u8>, JsError> {
    let b: Vec<i64> = b.iter().map(|&x| x as i64).collect();
    linear_eval(glwe, w, &b, delta_log).map_err(|e| JsError::new(&e))
}

// ---- Cutting + quantizing a trained head ------------------------------------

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

/// What the client gets: the first head layer (in the clear) and the numbers
/// it needs to quantize, encrypt and decode.
#[derive(Serialize, Deserialize, Clone)]
pub struct PublicPart {
    pub feat: usize,
    pub hidden: usize,
    pub classes: usize,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    /// integer activation = clamp(round(a * act_scale), 0, act_max_q)
    pub act_scale: f64,
    pub act_max_q: i32,
    /// decoded logit = integer / out_scale
    pub out_scale: f64,
    pub delta_log: u32,
    pub poly_size: usize,
    pub noise_log2: u32,
    /// bits per 64-bit word on the wire (see fhe_compress.rs)
    #[serde(default)]
    pub up_bits: u32,
    #[serde(default)]
    pub down_bits: u32,
}

/// What stays on the server: the integer last layer.
#[derive(Serialize, Deserialize, Clone)]
pub struct PrivatePart {
    pub w2q: Vec<i32>,
    pub b2q: Vec<i64>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct SplitHead {
    pub public: PublicPart,
    pub private: PrivatePart,
}

pub fn quantize_head(weights_json: &str) -> Result<SplitHead, String> {
    let h: Head = serde_json::from_str(weights_json).map_err(|e| e.to_string())?;
    if h.w1.len() != h.hidden * h.feat
        || h.b1.len() != h.hidden
        || h.w2.len() != h.classes * h.hidden
        || h.b2.len() != h.classes
        || h.hidden == 0
        || h.hidden > POLY
        || h.classes == 0
    {
        return Err("head weights have the wrong shape".into());
    }

    // Backbone features are non-negative with L2 norm 1, so activation j can
    // never exceed ||max(w1_j, 0)|| + max(b1_j, 0). That bound fixes the scale
    // without the server ever seeing data.
    let mut cap = 1e-6f64;
    for j in 0..h.hidden {
        let row = &h.w1[j * h.feat..(j + 1) * h.feat];
        let pos: f64 = row.iter().map(|&v| if v > 0.0 { v * v } else { 0.0 }).sum();
        cap = cap.max(pos.sqrt() + h.b1[j].max(0.0));
    }
    let act_max_q = (1i32 << ACT_BITS) - 1;
    let act_scale = act_max_q as f64 / cap;

    let w_abs = h.w2.iter().fold(1e-12f64, |m, &v| m.max(v.abs()));
    let w_scale = W_MAX / w_abs;
    let out_scale = w_scale * act_scale;
    let w2q: Vec<i32> = h.w2.iter().map(|&v| (v * w_scale).round() as i32).collect();
    let b2q: Vec<i64> = h.b2.iter().map(|&v| (v * out_scale).round() as i64).collect();

    // Worst-case output magnitude and worst-case noise, per class.
    let mut z_max = 1u128;
    let mut l1_max = 1u128;
    for c in 0..h.classes {
        let l1: u128 = w2q[c * h.hidden..(c + 1) * h.hidden]
            .iter()
            .map(|&v| v.unsigned_abs() as u128)
            .sum();
        l1_max = l1_max.max(l1);
        z_max = z_max.max(l1 * act_max_q as u128 + b2q[c].unsigned_abs() as u128);
    }
    // sign bit + one spare bit
    let msg_bits = (128 - z_max.leading_zeros()) + 2;
    if msg_bits >= 64 - NOISE_LOG2 {
        return Err("head output does not fit the plaintext space".into());
    }
    let delta_log = 64 - msg_bits;
    // Decryption is exact as long as |noise| < delta / 2. TUniform noise is
    // bounded, so this is a guarantee, not a probability.
    if (l1_max << NOISE_LOG2) >= (1u128 << (delta_log - 1)) {
        return Err("noise budget exceeded for this head".into());
    }

    let (up_bits, down_bits) =
        crate::fhe_compress::bits_needed(delta_log, &w2q, h.hidden, crate::fhe_compress::SIGMAS);

    Ok(SplitHead {
        public: PublicPart {
            feat: h.feat,
            hidden: h.hidden,
            classes: h.classes,
            w1: h.w1,
            b1: h.b1,
            act_scale,
            act_max_q,
            out_scale,
            delta_log,
            poly_size: POLY,
            noise_log2: NOISE_LOG2,
            up_bits,
            down_bits,
        },
        private: PrivatePart { w2q, b2q },
    })
}

/// Cut a head (JSON from `MlpHead.export_json()`) for FHE inference. Returns
/// `{"public": …, "private": …}` as JSON.
#[wasm_bindgen]
pub fn fhe_quantize_head(weights_json: &str) -> Result<String, JsError> {
    let s = quantize_head(weights_json).map_err(|e| JsError::new(&e))?;
    Ok(serde_json::to_string(&s).unwrap())
}

/// The client half in the clear: first head layer + ReLU, then quantization.
pub fn client_activations(p: &PublicPart, feat: &[f32]) -> Vec<i32> {
    (0..p.hidden)
        .map(|j| {
            let mut acc = p.b1[j];
            for f in 0..p.feat {
                acc += p.w1[j * p.feat + f] * feat[f] as f64;
            }
            let q = (acc.max(0.0) * p.act_scale).round();
            q.min(p.act_max_q as f64) as i32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MlpHead;

    fn trained_head() -> (MlpHead, Vec<Vec<f32>>) {
        // Three classes on non-negative, unit-norm features (like the backbone's).
        let mut feats = Vec::new();
        let mut head = MlpHead::new(3, 24);
        for i in 0..12usize {
            let mut f = vec![0.02f32; 32];
            f[i % 3] = 1.0;
            f[3 + i] = 0.3;
            let n = f.iter().map(|v| v * v).sum::<f32>().sqrt();
            f.iter_mut().for_each(|v| *v /= n);
            head.add_sample(&f, i % 3);
            feats.push(f);
        }
        for _ in 0..300 {
            head.train_epoch(0.3);
        }
        (head, feats)
    }

    #[test]
    fn encrypted_linear_layer_is_exact() {
        let (head, feats) = trained_head();
        let split = quantize_head(&head.export_json()).unwrap();
        let (p, s) = (&split.public, &split.private);
        let mut client = FheClient::generate();

        for f in &feats {
            let acts = client_activations(p, f);
            let ct = client.encrypt_ints(&acts, p.delta_log).unwrap();
            let out = linear_eval(&ct, &s.w2q, &s.b2q, p.delta_log).unwrap();
            let got = client.decrypt_ints(&out, p.delta_log).unwrap();

            // The same integers as the plaintext computation — bit for bit.
            let want: Vec<i64> = (0..p.classes)
                .map(|c| {
                    s.b2q[c]
                        + (0..p.hidden)
                            .map(|h| s.w2q[c * p.hidden + h] as i64 * acts[h] as i64)
                            .sum::<i64>()
                })
                .collect();
            assert_eq!(got, want);

            // And the same winner as the float head.
            let probs = head.predict(f);
            let float_top = (0..p.classes)
                .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))
                .unwrap();
            let fhe_top = (0..p.classes).max_by_key(|&c| got[c]).unwrap();
            assert_eq!(fhe_top, float_top);
        }
    }

    #[test]
    fn wrong_key_does_not_decrypt() {
        let mut alice = FheClient::generate();
        let eve = FheClient::generate();
        let ct = alice.encrypt_ints(&[1000, 2000, 3000], 40).unwrap();
        let out = linear_eval(&ct, &[1, 0, 0, 0, 1, 0], &[0, 0], 40).unwrap();
        assert_eq!(alice.decrypt_ints(&out, 40).unwrap(), vec![1000, 2000]);
        assert_ne!(eve.decrypt_ints(&out, 40).unwrap(), vec![1000, 2000]);
    }

    #[test]
    fn worst_case_noise_still_decrypts() {
        // The largest head the UI allows, every weight at full magnitude.
        let hidden = 128;
        let w = vec![-127i32; hidden];
        let acts = vec![4095i32; hidden];
        let delta_log = 64 - 28; // |z| < 2^26
        let mut client = FheClient::generate();
        for _ in 0..20 {
            let ct = client.encrypt_ints(&acts, delta_log).unwrap();
            let out = linear_eval(&ct, &w, &[5], delta_log).unwrap();
            let want = 5 - 127 * 4095 * hidden as i64;
            assert_eq!(client.decrypt_ints(&out, delta_log).unwrap(), vec![want]);
        }
    }

    /// Channel-major packing: a 1x1 convolution over 2048 positions at once.
    #[test]
    fn packed_linear_layer_is_exact() {
        let (ins, outs, delta_log) = (7usize, 3usize, 36u32);
        let mut seed = 11u64;
        let mut rnd = |range: i64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as i64 % (2 * range + 1)) - range
        };
        // Signed activations (SiLU outputs can be slightly negative).
        let acts: Vec<Vec<i32>> =
            (0..ins).map(|_| (0..POLY).map(|_| rnd(4095) as i32).collect()).collect();
        let w: Vec<i32> = (0..outs * ins).map(|_| rnd(127) as i32).collect();
        let b: Vec<i64> = (0..outs).map(|_| rnd(1 << 20)).collect();

        let mut client = FheClient::generate();
        let mut req = Vec::new();
        for a in &acts {
            req.extend(client.encrypt_ints(a, delta_log).unwrap());
        }
        let want: Vec<i64> = (0..outs)
            .flat_map(|k| {
                let (w, b, acts) = (&w, &b, &acts);
                (0..POLY).map(move |p| {
                    b[k] + (0..ins).map(|c| w[k * ins + c] as i64 * acts[c][p] as i64).sum::<i64>()
                })
            })
            .collect();
        for parallel in [false, true] {
            let out = linear_eval_packed(&req, &w, &b, delta_log, parallel).unwrap();
            assert_eq!(out.len(), outs * CT_BYTES);
            assert_eq!(client.decrypt_packed(&out, delta_log).unwrap(), want);
        }
    }

    /// YOLO11m's class layer at its limits: 256 inputs, all weights and
    /// activations at full magnitude.
    #[test]
    fn packed_worst_case_noise_still_decrypts() {
        let ins = 256usize;
        let delta_log = 64 - 29; // |z| <= 127 * 4095 * 256 + 5 < 2^27
        let mut client = FheClient::generate();
        let mut req = Vec::new();
        for _ in 0..ins {
            req.extend(client.encrypt_ints(&vec![4095i32; POLY], delta_log).unwrap());
        }
        let out = linear_eval_packed(&req, &vec![-127i32; ins], &[5], delta_log, false).unwrap();
        let want = 5 - 127 * 4095 * ins as i64;
        assert_eq!(client.decrypt_packed(&out, delta_log).unwrap(), vec![want; POLY]);
        // Too little room for the noise and the server refuses.
        assert!(linear_eval_packed(&req, &vec![-127i32; ins], &[5], 32, false).is_err());
    }

    /// Writes a request/response pair for `core/tests.py`, which checks that the
    /// numpy server produces byte-identical ciphertexts.
    #[test]
    fn export_cross_check_vectors() {
        let (head, feats) = trained_head();
        let json = head.export_json();
        let split = quantize_head(&json).unwrap();
        let (p, s) = (&split.public, &split.private);
        let mut client = FheClient::generate();
        let acts = client_activations(p, &feats[0]);
        let ct = client.encrypt_ints(&acts, p.delta_log).unwrap();
        let out = linear_eval(&ct, &s.w2q, &s.b2q, p.delta_log).unwrap();
        let decrypted = client.decrypt_ints(&out, p.delta_log).unwrap();

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/fhe_vectors");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("head.json"), &json).unwrap();
        std::fs::write(dir.join("split.json"), serde_json::to_string(&split).unwrap()).unwrap();
        std::fs::write(dir.join("request.bin"), &ct).unwrap();
        std::fs::write(dir.join("response.bin"), &out).unwrap();
        // The same exchange in the packed wire format.
        use crate::fhe_compress::{compress, expand, pack_request, unpack_request};
        let sent = pack_request(&ct, p.hidden, p.up_bits).unwrap();
        let reply = compress(
            &linear_eval(&unpack_request(&sent, p.hidden, p.up_bits).unwrap(), &s.w2q, &s.b2q, p.delta_log).unwrap(),
            p.down_bits,
        );
        let back = expand(&reply, p.down_bits, p.classes * LWE_WORDS).unwrap();
        assert_eq!(client.decrypt_ints(&back, p.delta_log).unwrap(), decrypted);
        std::fs::write(dir.join("request_packed.bin"), &sent).unwrap();
        std::fs::write(dir.join("response_packed.bin"), &reply).unwrap();
        std::fs::write(
            dir.join("meta.json"),
            serde_json::to_string(&serde_json::json!({
                "features": feats[0], "acts": acts, "decrypted": decrypted,
            }))
            .unwrap(),
        )
        .unwrap();
    }
}
