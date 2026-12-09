// End-to-end check of the encrypted split against a running server:
//
//   ./run.sh &                       # or any reachable deployment
//   node tests/e2e_fhe.mjs [http://127.0.0.1:8000/]
//
// Trains a small head (WASM), stores it on the server, then runs the same
// feature vectors through the plaintext endpoint and the FHE path (the real
// browser code in static/js/fhe.js) and compares the answers.

import { readFile } from "node:fs/promises";
import init, { MlpHead } from "../static/wasm/splitai_wasm.js";
import { encryptedInfer } from "../static/js/fhe.js";

const base = process.argv[2] || "http://127.0.0.1:8000/";
const api = (p) => new URL(p, base).href;
await init({ module_or_path: await readFile(new URL("../static/wasm/splitai_wasm_bg.wasm", import.meta.url)) });

// Non-negative, unit-norm features — the shape the backbone produces.
let seed = 7;
const rand = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
function feature(cls) {
  const f = Float32Array.from({ length: 32 }, () => rand() * 0.15);
  for (let i = 0; i < 4; i++) f[cls * 4 + i] += 0.6 + rand() * 0.4;
  const n = Math.hypot(...f);
  return f.map((v) => v / n);
}
const classes = ["cup", "bottle", "person", "plant"];
const head = new MlpHead(classes.length, 24);
for (let i = 0; i < 40; i++) head.add_sample(feature(i % 4), i % 4);
for (let e = 0; e < 300; e++) head.train_epoch(0.3);

const saved = await (await fetch(api("api/models"), {
  method: "POST",
  headers: { "Content-Type": "application/json", "X-User": "e2e" },
  body: JSON.stringify({ name: "e2e-fhe", classes, weights: head.export_json(), n_samples: 40 }),
})).json();
const q = `?model_id=${saved.id}`;
const pub = await (await fetch(api("api/fhe/model" + q))).json();
if ("w2" in pub || "w2q" in pub) throw new Error("server leaked the last layer");

const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
const t = { encrypt: [], server: [], roundtrip: [], decrypt: [], total: [], plain: [] };
let maxDiff = 0, agree = 0, stats;
const N = 50;
for (let i = 0; i < N; i++) {
  const f = feature(i % 4);

  const tp = performance.now();
  const plain = await (await fetch(api("api/infer"), {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: saved.id, features: Array.from(f) }),
  })).json();
  t.plain.push(performance.now() - tp);

  const out = await encryptedInfer(pub, f, async (ct) => {
    const r = await fetch(api("api/fhe/infer" + q + "&packed=1"), {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: ct,
    });
    if (!r.ok) throw new Error(await r.text());
    return { bytes: new Uint8Array(await r.arrayBuffer()), serverMs: parseFloat(r.headers.get("X-Server-Ms")) };
  });
  stats = out.stats;
  t.encrypt.push(stats.encryptMs); t.server.push(stats.serverMs);
  t.roundtrip.push(stats.roundtripMs); t.decrypt.push(stats.decryptMs); t.total.push(stats.totalMs);

  const top = out.probs.indexOf(Math.max(...out.probs));
  if (classes[top] === plain.predictions[0].label) agree++;
  for (const p of plain.predictions) {
    maxDiff = Math.max(maxDiff, Math.abs(p.prob - out.probs[classes.indexOf(p.label)]));
  }
}

const result = {
  base, queries: N, top1_agreement: `${agree}/${N}`, max_prob_diff: +maxDiff.toFixed(5),
  hidden: stats.hidden, bytes_up: stats.bytesUp, bytes_down: stats.bytesDown,
  raw_bytes_up: stats.rawBytesUp, raw_bytes_down: stats.rawBytesDown,
  keygen_ms: +stats.keygenMs.toFixed(2),
  median_ms: Object.fromEntries(Object.entries(t).map(([k, v]) => [k, +med(v).toFixed(2)])),
};
console.log(JSON.stringify(result, null, 2));
if (agree !== N || maxDiff > 0.02) { console.error("FAIL"); process.exit(1); }
console.log("OK");
