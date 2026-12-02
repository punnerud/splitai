//! Split against no split, same head, same machine, same library.
//!
//!     cd wasm && cargo run --profile fhe-bench --example fhe_bench
//!
//! Prints JSON. "split" is what the app does (wasm/src/fhe.rs); "nosplit" runs
//! the whole head under FHE (wasm/src/fhe_nosplit.rs).

use splitai_wasm::fhe::{client_activations, linear_eval, quantize_head, FheClient};
use splitai_wasm::fhe_nosplit::{eval_nosplit, quantize_nosplit, PbsDecomp};
use splitai_wasm::MlpHead;
use std::time::Instant;

const CLASSES: usize = 4;
const HIDDEN: usize = 24;
const QUERIES: usize = 50;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = (self.0 * 1103515245 + 12345) % 2147483648;
        self.0 as f32 / 2147483648.0
    }
}

// Non-negative, unit-norm features — the shape the backbone produces.
fn feature(r: &mut Lcg, class: usize) -> Vec<f32> {
    let mut f: Vec<f32> = (0..32).map(|_| r.next() * 0.15).collect();
    for i in 0..4 {
        f[class * 4 + i] += 0.6 + r.next() * 0.4;
    }
    let n = f.iter().map(|v| v * v).sum::<f32>().sqrt();
    f.iter_mut().for_each(|v| *v /= n);
    f
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let mx = z.iter().cloned().fold(f64::MIN, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn argmax<T: PartialOrd>(v: &[T]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

#[derive(Default)]
struct Run {
    encrypt: Vec<f64>,
    server: Vec<f64>,
    server_par: Vec<f64>,
    decrypt: Vec<f64>,
    top1: usize,
    max_prob_diff: f64,
}

impl Run {
    fn score(&mut self, probs: &[f64], float: &[f32]) {
        if argmax(probs) == argmax(float) {
            self.top1 += 1;
        }
        for (p, f) in probs.iter().zip(float) {
            self.max_prob_diff = self.max_prob_diff.max((p - *f as f64).abs());
        }
    }
}

fn main() {
    let mut r = Lcg(7);
    let mut head = MlpHead::new(CLASSES, HIDDEN);
    for i in 0..40 {
        head.add_sample(&feature(&mut r, i % CLASSES), i % CLASSES);
    }
    for _ in 0..300 {
        head.train_epoch(0.3);
    }
    let json = head.export_json();
    let queries: Vec<Vec<f32>> = (0..QUERIES).map(|i| feature(&mut r, i % CLASSES)).collect();
    let mut client = FheClient::generate();

    // ---- split -------------------------------------------------------------
    let split = quantize_head(&json).unwrap();
    let (p, s) = (&split.public, &split.private);
    let mut a = Run::default();
    let (mut up, mut down) = (0, 0);
    for f in &queries {
        let t = Instant::now();
        let ct = client.encrypt_ints(&client_activations(p, f), p.delta_log).unwrap();
        a.encrypt.push(ms(t));
        let t = Instant::now();
        let out = linear_eval(&ct, &s.w2q, &s.b2q, p.delta_log).unwrap();
        a.server.push(ms(t));
        let t = Instant::now();
        let ints = client.decrypt_ints(&out, p.delta_log).unwrap();
        a.decrypt.push(ms(t));
        (up, down) = (ct.len(), out.len());
        let z: Vec<f64> = ints.iter().map(|&v| v as f64 / p.out_scale).collect();
        a.score(&softmax(&z), &head.predict(f));
    }
    let split_server = median(a.server.clone());
    println!("{{");
    println!(
        "  \"head\": \"32-{HIDDEN}-{CLASSES}\", \"queries\": {QUERIES}, \"threads\": {},",
        rayon::current_num_threads()
    );
    println!(
        "  \"split\": {{\"lookups\": 0, \"key_upload_bytes\": 0, \"up_bytes\": {up}, \"down_bytes\": {down}, \
         \"encrypt_ms\": {:.3}, \"server_ms\": {:.3}, \"decrypt_ms\": {:.3}, \
         \"top1\": \"{}/{QUERIES}\", \"max_prob_diff\": {:.5}}},",
        median(a.encrypt), split_server, median(a.decrypt), a.top1, a.max_prob_diff
    );

    // ---- no split ------------------------------------------------------------
    let model = quantize_nosplit(&json).unwrap();
    let decomps = [PbsDecomp { base_log: 23, level: 1 }, PbsDecomp { base_log: 15, level: 2 }];
    for (n, d) in decomps.iter().enumerate() {
        let t = Instant::now();
        let keys = client.server_keys(*d);
        let keygen = ms(t);
        let mut b = Run::default();
        let (mut lookups, mut max_int_diff) = (0, 0i64);
        for f in &queries {
            let xq = model.quantize_input(f);
            let t = Instant::now();
            let ct = client.encrypt_scaled(&xq, model.delta1).unwrap();
            b.encrypt.push(ms(t));
            let t = Instant::now();
            let (out, n) = eval_nosplit(&model, &keys, &ct, false);
            b.server.push(ms(t));
            let t = Instant::now();
            let _ = eval_nosplit(&model, &keys, &ct, true);
            b.server_par.push(ms(t));
            let t = Instant::now();
            let ints = client.decrypt_ints(&out, model.delta2_log).unwrap();
            b.decrypt.push(ms(t));
            lookups = n;
            for (g, w) in ints.iter().zip(model.plain(&xq)) {
                max_int_diff = max_int_diff.max((g - w).abs());
            }
            let z: Vec<f64> = ints.iter().map(|&v| v as f64 / model.out_scale).collect();
            b.score(&softmax(&z), &head.predict(f));
        }
        let (srv, par) = (median(b.server.clone()), median(b.server_par.clone()));
        println!(
            "  \"nosplit_base{}_level{}\": {{\"lookups\": {lookups}, \"key_upload_bytes\": {}, \
             \"keygen_ms\": {keygen:.0}, \"encrypt_ms\": {:.3}, \"server_ms_1_thread\": {srv:.1}, \
             \"server_ms_all_threads\": {par:.1}, \"decrypt_ms\": {:.3}, \
             \"top1\": \"{}/{QUERIES}\", \"max_prob_diff\": {:.5}, \"max_logit_error\": {:.4}, \
             \"server_ratio_1_thread\": {:.0}, \"server_ratio_all_threads\": {:.0}}}{}",
            d.base_log, d.level, keys.upload_bytes, median(b.encrypt), median(b.decrypt),
            b.top1, b.max_prob_diff, max_int_diff as f64 / model.out_scale,
            srv / split_server, par / split_server,
            if n + 1 < decomps.len() { "," } else { "" }
        );
    }
    println!("}}");
}
