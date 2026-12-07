//! How much smaller the split's ciphertexts get when the model needs fewer bits.
//!
//!     cd wasm && cargo run --profile fhe-bench --example compress_bench
//!
//! For each (activation bits, weight bits): a random 24 -> 4 integer layer, the
//! bits per word from the noise budget (8 sigma), and a check that the
//! encrypted result still equals the plaintext integers on every trial.
//! Also the fewest bits that survived the trials, to show the margin.

use splitai_wasm::fhe::{linear_eval, FheClient, POLY};
use splitai_wasm::fhe_compress::{bits_needed, compress, expand};

const HIDDEN: usize = 24;
const CLASSES: usize = 4;
const TRIALS: usize = 200;

struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: i64) -> i64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as i64).rem_euclid(n)
    }
}

/// Number of trials (out of TRIALS) where some decrypted value was wrong.
fn failures(client: &mut FheClient, r: &mut Lcg, act_max: i64, w: &[i32], b: &[i64],
            delta_log: u32, up: u32, down: u32) -> usize {
    let mut bad = 0;
    for _ in 0..TRIALS {
        let acts: Vec<i32> = (0..HIDDEN).map(|_| r.below(act_max + 1) as i32).collect();
        let ct = client.encrypt_ints(&acts, delta_log).unwrap();
        let sent = compress(&ct, up);
        let out = linear_eval(&expand(&sent, up, 2 * POLY), w, b, delta_log).unwrap();
        let back = compress(&out, down);
        let got = client.decrypt_ints(&expand(&back, down, CLASSES * (POLY + 1)), delta_log).unwrap();
        let want: Vec<i64> = (0..CLASSES)
            .map(|c| b[c] + (0..HIDDEN).map(|h| w[c * HIDDEN + h] as i64 * acts[h] as i64).sum::<i64>())
            .collect();
        bad += (got != want) as usize;
    }
    bad
}

fn main() {
    let mut client = FheClient::generate();
    let mut r = Lcg(1);
    println!("[");
    let configs = [(12u32, 8u32), (8, 8), (6, 6), (4, 4), (3, 3), (2, 2)];
    for (n, &(abits, wbits)) in configs.iter().enumerate() {
        let act_max = (1i64 << abits) - 1;
        let w_max = (1i64 << (wbits - 1)) - 1;
        let w: Vec<i32> = (0..HIDDEN * CLASSES).map(|_| (r.below(2 * w_max + 1) - w_max) as i32).collect();
        let b: Vec<i64> = (0..CLASSES).map(|_| r.below(2 * w_max * act_max + 1) - w_max * act_max).collect();
        let rows = w.chunks(HIDDEN);
        let l1 = rows.clone().map(|c| c.iter().map(|&v| v.abs() as f64).sum::<f64>()).fold(0.0, f64::max);
        let l2 = rows.map(|c| c.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max);
        let z_max = (l1 as u64) * act_max as u64 + (w_max * act_max) as u64;
        let delta_log = 64 - ((64 - z_max.leading_zeros()) + 2);

        let (up, down) = bits_needed(delta_log, l1, l2, 8.0);
        let bad = failures(&mut client, &mut r, act_max, &w, &b, delta_log, up, down);
        // Fewest bits with no failure in the trials, lowering both together.
        let mut cut = 0;
        while failures(&mut client, &mut r, act_max, &w, &b, delta_log, up - cut - 1, down - cut - 1) == 0 {
            cut += 1;
        }
        let up_bytes = (2 * POLY * up as usize).div_ceil(8);
        let down_bytes = ((POLY + 1) * down as usize).div_ceil(8);
        println!(
            "  {{\"act_bits\": {abits}, \"weight_bits\": {wbits}, \"delta_log\": {delta_log}, \
             \"bits_per_word_up\": {up}, \"bits_per_word_down\": {down}, \
             \"up_bytes\": {up_bytes}, \"down_bytes_per_class\": {down_bytes}, \
             \"up_vs_64bit\": {:.2}, \"down_vs_64bit\": {:.2}, \
             \"wrong_in_{TRIALS}_trials\": {bad}, \"extra_bits_before_first_error\": {cut}}}{}",
            up as f64 / 64.0, down as f64 / 64.0, if n + 1 < configs.len() { "," } else { "" }
        );
    }
    println!("]");
}
