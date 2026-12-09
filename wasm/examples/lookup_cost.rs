//! What one table lookup costs at each precision.
//!
//!     cd wasm && cargo run --profile fhe-bench --example lookup_cost
//!
//! A lookup = keyswitch + programmable bootstrap. The parameter sets are
//! tfhe-rs' own standard ones (128-bit security, failure probability below
//! 2^-128) for a 2-, 4-, 6- and 8-bit table. One thread. Prints JSON.
//!
//! The 8-bit set needs a ~7 GB bootstrap key, so its time is measured with a
//! short LWE key and scaled: the cost of a lookup is linear in the LWE
//! dimension (one external product, and one keyswitch column, per element).

use std::time::Instant;
use tfhe::core_crypto::prelude::*;

struct Set {
    bits: u32,
    lwe: usize,
    k: usize,
    poly: usize,
    lwe_noise: u32,
    glwe_noise: u32,
    pbs: (usize, usize),
    ks: (usize, usize),
    /// LWE dimension actually generated for the timing run
    lwe_run: usize,
    reps: usize,
}

// V1_4_PARAM_MESSAGE_x_CARRY_x_KS_PBS_TUNIFORM_2M128 (x = 1, 2, 3, 4)
const SETS: [Set; 4] = [
    Set { bits: 2, lwe: 879, k: 4, poly: 512, lwe_noise: 46, glwe_noise: 17, pbs: (23, 1), ks: (5, 3), lwe_run: 879, reps: 40 },
    Set { bits: 4, lwe: 918, k: 1, poly: 2048, lwe_noise: 45, glwe_noise: 17, pbs: (23, 1), ks: (4, 4), lwe_run: 918, reps: 40 },
    Set { bits: 6, lwe: 1077, k: 1, poly: 8192, lwe_noise: 41, glwe_noise: 3, pbs: (15, 2), ks: (4, 5), lwe_run: 1077, reps: 10 },
    Set { bits: 8, lwe: 1117, k: 1, poly: 65536, lwe_noise: 40, glwe_noise: 3, pbs: (11, 3), ks: (3, 7), lwe_run: 32, reps: 3 },
];

fn main() {
    let modulus = CiphertextModulus::<u64>::new_native();
    let mut boxed = new_seeder();
    let seeder = boxed.as_mut();
    let mut secret_gen = SecretRandomGenerator::<DefaultRandomGenerator>::new(seeder.seed());
    let mut enc_gen = EncryptionRandomGenerator::<DefaultRandomGenerator>::new(seeder.seed(), seeder);

    println!("[");
    for (i, s) in SETS.iter().enumerate() {
        let small = allocate_and_generate_new_binary_lwe_secret_key(LweDimension(s.lwe_run), &mut secret_gen);
        let glwe = allocate_and_generate_new_binary_glwe_secret_key(
            GlweDimension(s.k), PolynomialSize(s.poly), &mut secret_gen);
        let big = glwe.as_lwe_secret_key();
        let glwe_noise = DynamicDistribution::new_t_uniform(s.glwe_noise);

        let std_bsk = par_allocate_and_generate_new_seeded_lwe_bootstrap_key(
            &small, &glwe, DecompositionBaseLog(s.pbs.0), DecompositionLevelCount(s.pbs.1),
            glwe_noise, modulus, seeder,
        ).par_decompress_into_lwe_bootstrap_key();
        let mut bsk = FourierLweBootstrapKey::new(
            LweDimension(s.lwe_run), GlweSize(s.k + 1), PolynomialSize(s.poly),
            DecompositionBaseLog(s.pbs.0), DecompositionLevelCount(s.pbs.1));
        par_convert_standard_lwe_bootstrap_key_to_fourier(&std_bsk, &mut bsk);
        drop(std_bsk);
        let ksk = allocate_and_generate_new_lwe_keyswitch_key(
            &big, &small, DecompositionBaseLog(s.ks.0), DecompositionLevelCount(s.ks.1),
            DynamicDistribution::new_t_uniform(s.lwe_noise), modulus, &mut enc_gen);

        // Identity table over `bits` bits (plus the padding bit).
        let delta = 1u64 << (63 - s.bits);
        let boxsz = s.poly >> s.bits;
        let mut table: Vec<u64> = (0..s.poly).map(|j| (j / boxsz) as u64 * delta).collect();
        for v in table[..boxsz / 2].iter_mut() {
            *v = v.wrapping_neg();
        }
        table.rotate_left(boxsz / 2);
        let acc = allocate_and_trivially_encrypt_new_glwe_ciphertext(
            GlweSize(s.k + 1), &PlaintextList::from_container(table), modulus);

        let big_size = LweSize(s.k * s.poly + 1);
        let mut times = Vec::new();
        let mut correct = true;
        for r in 0..s.reps {
            let m = (r as u64 * 5 + 3) % (1 << s.bits);
            let ct = allocate_and_encrypt_new_lwe_ciphertext(
                &big, Plaintext(m * delta), glwe_noise, modulus, &mut enc_gen);
            let mut mid = LweCiphertext::new(0u64, LweSize(s.lwe_run + 1), modulus);
            let mut out = LweCiphertext::new(0u64, big_size, modulus);
            let t = Instant::now();
            keyswitch_lwe_ciphertext(&ksk, &ct, &mut mid);
            programmable_bootstrap_lwe_ciphertext(&mid, &mut out, &acc, &bsk);
            times.push(t.elapsed().as_secs_f64() * 1e3);
            let got = (decrypt_lwe_ciphertext(&big, &out).0.wrapping_add(delta / 2) >> (63 - s.bits))
                % (1 << s.bits);
            correct &= got == m;
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let ms = times[times.len() / 2] * s.lwe as f64 / s.lwe_run as f64;
        let key_bytes = s.lwe * s.pbs.1 * (s.k + 1) * s.poly * 8 + s.k * s.poly * s.ks.1 * 8;
        println!(
            "  {{\"table_bits\": {}, \"ms_per_lookup\": {:.2}, \"key_upload_mb\": {:.0}, \
             \"lwe\": {}, \"glwe_k\": {}, \"poly\": {}, \"scaled_from_lwe\": {}, \"correct\": {}}}{}",
            s.bits, ms, key_bytes as f64 / 1e6, s.lwe, s.k, s.poly,
            if s.lwe_run == s.lwe { "null".to_string() } else { s.lwe_run.to_string() },
            correct, if i + 1 < SETS.len() { "," } else { "" }
        );
    }
    println!("]");
}
