//! The last 1x1 convolutions of a YOLO detection head under FHE.
//!
//!     cd wasm && cargo run --profile fhe-bench --example yolo_split_bench -- DIR [--classes N]
//!
//! DIR is written by `bench/yolo/split_quant.py`: integer activations for one
//! image (what the client computes in the clear), the integer weights of the
//! server's layers, and the integers the plaintext computation gives. This
//! encrypts, evaluates, decrypts, checks that every decrypted integer equals
//! the plaintext one, and prints JSON with timings and bytes on the wire.
//!
//! `--classes N` keeps only the first N classes of the class layers, to see
//! what a model with fewer labels costs.

use serde::Deserialize;
use splitai_wasm::fhe::{linear_eval_packed, FheClient, POLY};
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct Layer {
    name: String,
    /// input channels, output channels, positions (anchor points)
    c: usize,
    k: usize,
    n: usize,
    delta_log: u32,
}

#[derive(Deserialize)]
struct Manifest {
    model: String,
    layers: Vec<Layer>,
}

fn read<const W: usize, T>(path: &Path, conv: fn([u8; W]) -> T) -> Vec<T> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.chunks_exact(W).map(|c| conv(c.try_into().unwrap())).collect()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(args.first().expect("usage: yolo_split_bench DIR [--classes N]"));
    let classes: Option<usize> = args
        .iter()
        .position(|a| a == "--classes")
        .map(|i| args[i + 1].parse().expect("--classes N"));
    let reps = 5;

    let manifest: Manifest =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let mut client = FheClient::generate();

    let (mut enc, mut srv1, mut srv_all, mut dec) = (vec![], vec![], vec![], vec![]);
    let (mut up, mut down, mut cts_up, mut cts_down) = (0usize, 0usize, 0usize, 0usize);
    let (mut checked, mut wrong) = (0usize, 0usize);
    let mut per_layer = Vec::new();

    for rep in 0..reps {
        let (mut t_enc, mut t_s1, mut t_sa, mut t_dec) = (0.0, 0.0, 0.0, 0.0);
        for l in &manifest.layers {
            let act = read(&dir.join(format!("{}_act.bin", l.name)), i32::from_le_bytes);
            let mut w = read(&dir.join(format!("{}_w.bin", l.name)), i32::from_le_bytes);
            let mut b = read(&dir.join(format!("{}_b.bin", l.name)), i64::from_le_bytes);
            let mut want = read(&dir.join(format!("{}_want.bin", l.name)), i64::from_le_bytes);
            assert_eq!(act.len(), l.c * l.n);
            assert_eq!(w.len(), l.k * l.c);
            assert_eq!(want.len(), l.k * l.n);
            let mut k = l.k;
            if let (Some(n), true) = (classes, l.name.starts_with("cls")) {
                k = n.min(l.k);
                w.truncate(k * l.c);
                b.truncate(k);
                want.truncate(k * l.n);
            }
            let blocks = l.n.div_ceil(POLY);
            let (mut l_s1, mut l_sa) = (0.0, 0.0);

            for blk in 0..blocks {
                let (lo, hi) = (blk * POLY, ((blk + 1) * POLY).min(l.n));

                // Client: one ciphertext per input channel.
                let t = Instant::now();
                let mut req = Vec::with_capacity(l.c * 2 * POLY * 8);
                for c in 0..l.c {
                    let vals = &act[c * l.n + lo..c * l.n + hi];
                    req.extend(client.encrypt_ints(vals, l.delta_log).unwrap());
                }
                t_enc += ms(t);

                // Server: no keys, no lookups.
                let t = Instant::now();
                let out = linear_eval_packed(&req, &w, &b, l.delta_log, false).unwrap();
                l_s1 += ms(t);
                let t = Instant::now();
                let out_par = linear_eval_packed(&req, &w, &b, l.delta_log, true).unwrap();
                l_sa += ms(t);
                assert!(out == out_par);

                // Client: one ciphertext per output channel.
                let t = Instant::now();
                let got = client.decrypt_packed(&out, l.delta_log).unwrap();
                t_dec += ms(t);

                for ch in 0..k {
                    for p in lo..hi {
                        checked += 1;
                        if got[ch * POLY + (p - lo)] != want[ch * l.n + p] {
                            wrong += 1;
                        }
                    }
                }
                if rep == 0 {
                    up += req.len();
                    down += out.len();
                    cts_up += l.c;
                    cts_down += k;
                }
            }
            t_s1 += l_s1;
            t_sa += l_sa;
            if rep == 0 {
                per_layer.push(format!(
                    "{{\"name\": \"{}\", \"in\": {}, \"out\": {k}, \"positions\": {}, \"blocks\": {blocks}, \
                     \"delta_log\": {}, \"server_ms_1_thread\": {l_s1:.1}}}",
                    l.name, l.c, l.n, l.delta_log
                ));
            }
        }
        enc.push(t_enc);
        srv1.push(t_s1);
        srv_all.push(t_sa);
        dec.push(t_dec);
    }

    println!("{{");
    println!("  \"model\": \"{}\", \"classes_kept\": {}, \"reps\": {reps}, \"threads\": {},",
        manifest.model,
        classes.map_or("\"all\"".to_string(), |n| n.to_string()),
        rayon::current_num_threads());
    println!("  \"lookups\": 0, \"key_upload_bytes\": 0,");
    println!("  \"ciphertexts_up\": {cts_up}, \"ciphertexts_down\": {cts_down}, \"up_bytes\": {up}, \"down_bytes\": {down},");
    println!("  \"encrypt_ms_1_thread\": {:.1}, \"encrypt_ms_per_ciphertext\": {:.4},",
        median(enc.clone()), median(enc) / cts_up as f64);
    println!("  \"server_ms_1_thread\": {:.1}, \"server_ms_all_threads\": {:.1},",
        median(srv1), median(srv_all));
    println!("  \"decrypt_ms_1_thread\": {:.1}, \"decrypt_ms_per_ciphertext\": {:.4},",
        median(dec.clone()), median(dec) / cts_down as f64);
    println!("  \"integers_checked\": {checked}, \"integers_wrong\": {wrong},");
    println!("  \"layers\": [\n    {}\n  ]", per_layer.join(",\n    "));
    println!("}}");
    if wrong > 0 {
        std::process::exit(1);
    }
}
