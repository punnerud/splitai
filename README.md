# SplitAI

A local Django project that demonstrates a **shared "funnel" model** where the
early layers (the backbone) run in the browser via **Rust → WASM** (with
**WebGL2 GPU** when supported), and the final layers (the head) are trained
locally and run shared on the server — without revealing the trained weights to
other users.

```
  Browser (user A)                             Server (Django + numpy)
  ┌────────────────────────────┐               ┌──────────────────────────┐
  │ image → backbone (WASM/GPU) │  features     │   head (final layers)    │
  │   fixed, shared weights     │ ───────────▶  │   secret, trained        │
  │   → 32-d feature vector      │              │   weights → answer       │
  └────────────────────────────┘               └──────────────────────────┘
        ▲ trains the head locally                     ▲ stores the head
        └── exports head weights ──────────────────────┘
```

## Idea

* **Backbone (early layers):** conv layers with **fixed, deterministic weights**
  that are the same for all clients. Runs in the browser. Produces a 32-dim
  feature vector. The heavy part of the "funnel", but frozen.
* **Head (final layers):** a small MLP. This is **trained** via transfer learning
  in the browser (on frozen features) and is the "valuable/secret" part.
* **Sharing without revealing weights:** the head weights are stored only on the
  server. Other users run the backbone locally on *their* images and send **only
  the feature vector** to the server, which runs the head and returns the answer.
  The weights never leave the server.
* **Optionally encrypted:** with FHE switched on, the head is cut once more and
  the server computes its last layer on ciphertext, so it sees neither the
  features nor the answer. See [Encrypted inference](#encrypted-inference-split--homomorphic-encryption-fhe).
* **GPU via WebGL2:** the backbone runs on the GPU when the browser supports
  WebGL2 + `EXT_color_buffer_float`, otherwise it falls back to CPU/WASM. A
  built-in self-test checks that GPU and CPU features match (CPU is the ground
  truth everyone shares); a client only uses the GPU if its own test matches.

> **Caveat:** This is a compact YOLO-*inspired* CNN (conv backbone + MLP head),
> not a full YOLO. The point is to show the split/funnel pipeline end to end. The
> architecture in `wasm/src/lib.rs` can be swapped for a larger/real backbone
> later — the server and frontend flow are unchanged as long as the feature
> dimension comes along.

## Requirements

* Python 3.12 (the venv lives in `venv/`)
* Rust + `wasm-pack` (only to *rebuild* WASM — a prebuilt copy is in `static/wasm/`)

## Getting started

Plain HTTP (everything except the webcam):

```bash
./run.sh                      # migrates + starts http://127.0.0.1:8000/
```

**With the webcam (HTTPS, works on phones over the LAN):**

```bash
./run_https.sh                # → https://<your-LAN-IP>:8443/  (self-signed cert)
```

The webcam (`getUserMedia`) requires a "secure context", so the live stream only
works on `https://` or `localhost` — hence the HTTPS variant. Accept the
certificate warning once per device. (`run_https.sh [port]` for another port.)

or manually:

```bash
python3.12 -m venv venv
./venv/bin/pip install -r requirements.txt
./build_wasm.sh               # builds Rust → static/wasm/  (optional, already built)
./venv/bin/python manage.py migrate
./venv/bin/python manage.py runserver
```

## Running browser-only (GitHub Pages)

The app also runs **completely without a server**. `static/js/backend.js` chooses
automatically:

* **ServerBackend** when the Django API responds (the main engine — models in sqlite).
* **LocalBackend** otherwise (e.g. GitHub Pages) — models are stored in
  `localStorage` and the head runs locally in the browser (`runHead` mirrors
  `core/head_runtime.py`). The head weights are only a few kB, so they fit
  locally with ease.

All paths are relative, so the same `index.html` works both under Django (`/`)
and under Pages (`/splitai/`). GitHub Pages provides HTTPS, so **the webcam works
there without any certificate setup**.

Enable Pages: repo → Settings → Pages → "Deploy from a branch" → `main` / `/ (root)`.
Then: `https://punnerud.github.io/splitai/`. (The status line in the app shows
whether storage is "server" or "localStorage".) Note: in Pages mode models are
not shared between devices — `localStorage` is per browser. For cross-device
sharing, run Django.

## Default model: YOLO (live detection → annotate → retrain)

Section 0 of the app runs a **pretrained YOLOv10n** (COCO, 80 classes incl.
person, cup, bottle …) in the browser via **onnxruntime-web** (WebGPU when
supported, otherwise WASM — everything vendored locally in `static/vendor/ort/` +
`static/models/`).

Workflow:
1. *Start camera* (HTTPS) or *upload image* → YOLO draws boxes live.
2. *Capture* → the frame is frozen and YOLO proposes boxes.
3. **Annotate:** drag to draw new boxes, drag/click to move/select, fix labels or
   delete in the list.
4. *Add boxes to training set* → each crop is cut out, run through the backbone
   (WASM/GPU) into a feature vector, and lands in step 2.
5. *Train the head* (step 2) → *Save the head* → share/run as usual.

> **"Retrain" = the head, not YOLO.** YOLO stays frozen as a box detector. What
> actually gets retrained is the lightweight MLP head (transfer learning on the
> annotated crops). True end-to-end YOLO training in the browser is not done — it
> requires full detection backprop and is unrealistic on the client side.

## Encrypted inference: split + homomorphic encryption (FHE)

![The browser runs the backbone and the first head layer in the clear and encrypts the activations; the server computes the last layer on ciphertext](docs/fhe-split.svg)

**The idea.** The network is cut in two. The client runs the first part itself,
in the clear on its own device, and encrypts the intermediate result. The server
computes the rest on ciphertext and sends an encrypted answer back. The server
never has the decryption key and sees neither the question, the intermediate
result nor the answer. Security is the same as without the split: the only thing
that leaves the client is ciphertext.

**Why it is faster.** Under homomorphic encryption (TFHE), linear operations are
cheap: addition, and multiplication by known weights. Everything non-linear —
ReLU, rounding, comparison — has to be done as a table lookup on ciphertext, and
the lookups are what cost. The split moves the non-linear layers to the client,
where they are free. The later the cut, the fewer lookups are left on the server.

**The price.** The part of the model that runs on the client is no longer secret
from the client. The rest stays with the provider.

### What this repo does

Tick **Encrypted (FHE)** in step 3 of the app. The head (`32 → hidden → classes`)
is then cut after its ReLU:

| Where | What runs | Seen in the clear by |
|---|---|---|
| Browser | backbone, head layer 1 + ReLU, quantization to 12-bit integers, encryption | the client only |
| Server | head layer 2: `Σ w·Enc(a) + b` on ciphertext | nobody — the server has no key |
| Browser | decryption, softmax | the client only |

* **Client crypto is [tfhe-rs](https://github.com/zama-ai/tfhe-rs)** (`core_crypto`)
  compiled into the same WASM module as the backbone. A fresh secret key is
  generated per page load and never leaves the tab. All activations are packed
  into **one** GLWE ciphertext (N = 2048, k = 1, TUniform(2¹⁷) noise, q = 2⁶⁴ —
  the ring and noise of tfhe-rs' current default 128-bit parameter set).
* **The server needs no FHE library.** With the non-linear part gone, what is
  left is wrapping `uint64` arithmetic: re-index the ciphertext, then one integer
  matrix product. `core/fhe_runtime.py` is ~100 lines of numpy. **0 table
  lookups, 0 bytes of evaluation keys.**
* **Exact.** The encryption noise is bounded, so the server checks each head's
  worst case when cutting it and refuses a head that could decrypt wrong. The
  decrypted integers equal the plaintext integer computation bit for bit.
* **Packed on the wire.** Only the top bits of each 64-bit ciphertext word are
  sent (about 40 up, 32 down for a typical head; chosen per head), and only the
  body coefficients that carry an activation. That adds rounding noise, budgeted
  at 8 standard deviations — so with packing, exactness is overwhelmingly likely
  rather than a hard guarantee. `packed=1` selects it; without it the API speaks
  full 64-bit words and the guarantee is absolute.
* **Works on GitHub Pages too.** Without a server, the tab plays both roles (the
  "server" half is the Rust reference `fhe_linear_eval`), so the flow can be
  tried anywhere.

API: `GET api/fhe/model?model_id=…` returns the client half (layer 1 +
parameters, never layer 2); `POST api/fhe/infer?model_id=…[&packed=1]` takes the
ciphertext as the request body and returns ciphertext.

### Measured speed

![Server time falls from 1.32 s to 1.7 ms as the cut moves later; over a real network the encrypted split takes 152 ms against 140 ms unencrypted](docs/fhe-speed.svg)

**This repo** (head 32-24-4, median of 50 queries, `node tests/e2e_fhe.mjs`):

| Per query | Unencrypted features | Encrypted split |
|---|---|---|
| Localhost (Apple-silicon laptop), whole query | 0.8 ms | 2.3 ms |
| — encrypt + pack / server compute / unpack + decrypt | – | 0.9 ms / 0.6 ms / 0.06 ms |
| Real network (laptop in Norway → 2-vCPU server on Modal, us-east), whole query | 140 ms | 152 ms |
| — server compute | – | 1.7 ms |
| Upload | 32 floats as JSON | 10.1 kB packed (32 kB as full words) |
| Download | JSON | 8.0 kB per class packed (16 kB as full words) |
| Evaluation keys uploaded | – | 0 bytes |
| Table lookups on the server | – | 0 |

Over a real network the encrypted query is about 9 % slower than sending the
features unencrypted. All 50 answers had the same top class as the unencrypted
head; the largest difference in any probability was 0.0001 (from quantization).
The network row was measured before packing was added (full 64-bit words) and
has not been re-measured; the localhost and size rows are with packing.

**Split against no split, measured here.** `wasm/src/fhe_nosplit.rs` runs the
*whole* head under FHE as a baseline: layer 1 on ciphertext, one table lookup
(programmable bootstrap) per hidden unit for the ReLU, then layer 2. That is the
fewest lookups this head allows. Same head (32-24-4), same queries, same
library (tfhe-rs), same Apple-silicon laptop, median of 50:

| Per query | Split | No split | No split, more precise lookup |
|---|---|---|---|
| Table lookups on the server | 0 | 24 | 24 |
| Server compute, 1 thread | 0.12 ms | 376 ms | 554 ms |
| Server compute, 11 threads | – | 67 ms | 98 ms |
| Client encrypt + decrypt | 0.5 ms | 0.4 ms | 0.4 ms |
| Evaluation keys uploaded (once) | 0 bytes | 30 MB | 60 MB |
| Key generation on the client (once) | – | 0.6 s | 0.5 s |
| Same top class as the float head | 50/50 | 50/50 | 50/50 |
| Largest error in a probability | 0.00004 | 0.03 | 0.0009 |

* Server part only: about 3,000 times faster with the split on one thread, and
  still about 560 times faster when the no-split server uses all 11 threads.
* Whole query without network (encrypt, server, decrypt): 0.65 ms against
  376 ms, about 580 times faster.
* The split is exact; the no-split answer is approximate, because a lookup
  rounds its input and adds noise. The third column spends more per lookup
  (bootstrap key decomposed in 2 levels instead of 1) to bring the error down.

The baseline is hand-parametrized on the ring and noise of tfhe-rs' default
128-bit set, not tuned by a parameter optimizer, and it is not wired into the
app. Reproduce with `cd wasm && cargo run --profile fhe-bench --example fhe_bench`.
(The split's 0.12 ms is the Rust reference; the numpy server in the app takes
0.4 ms for the same step.)

**Reference measurements on other networks.** The tables below are from
separate experiments with small integer networks under TFHE on a 2-core
machine, so they show the ratio between the methods, not the cost of a large
model.

| Per query (net 3-8-2) | Split | No split |
|---|---|---|
| Table lookups on the server | 0 | 64 |
| FHE compute on the server | 1.8 ms | 543 ms |
| Whole query (encrypt, server, decrypt) | 6.0 ms | 548 ms |
| Evaluation keys uploaded | 64 bytes | 51 MB |

* Server part only: about 300 times faster.
* Whole query: about 90 times faster.
* With 50 ms of network (calculated, not measured): about 56 ms against 598 ms,
  so around 11 times faster and only about 12 % slower than an unencrypted cloud
  service. (The Modal measurement above is the measured counterpart: 9 %.)
* Against running locally in the clear (7 µs): the split is still around 900
  times slower.

The effect of where the cut is, measured on a net with layers 4-16-8-3:

| Runs on the client | Lookups on the server | Server time |
|---|---|---|
| Nothing | 192 | 1.32 s |
| First layer | 64 | 0.51 s |
| Both hidden layers | 0 | 1.7 ms |

All variants gave exactly the same integers as running in the clear.

### The same principle for training (not implemented here)

When the first layers are frozen, the data owner can run them once in the clear
and encrypt the activations. The server then trains the last layer on
ciphertext, with encrypted weights. From the same experiments:

* **Precomputing:** 1.6 times faster in the small test setup. The gain equals the
  frozen part's share of the work, so it grows the more of the model is frozen.
* **Fewer trained weights:** the cost per step follows the number of trained
  weights. Leaving out units that are never active halved the step (1.08 s to
  0.58 s) without changing the result.
* **Encrypted × encrypted:** packing two small numbers into one and looking up
  the product was about 14 times faster than the library's built-in
  multiplication (0.66 s against 9.0 s per step on 16 cores).
* **The limit:** one extra bit of precision on weights and activations made the
  step 6 times slower. The method therefore suits small integers.

### Caveats

* The gain is largest when the part on the server is linear. If non-linear
  layers are left there, the cost comes back.
* Head layer 1 is handed to any client that asks for it. And because what stays
  on the server is one linear layer, a client can reconstruct it from about
  `hidden + 1` chosen queries. The same holds for the unencrypted endpoint,
  since it returns every class probability. FHE protects the client's data from
  the server here, not the last layer from a determined client.
* GPU gave no gain for circuits this small in the experiments above (0.33 s
  against 0.30 s on CPU).
* The network number is one route on one day. For a large model, see the
  YOLO11 section below.
* This is a demo: no authentication, and the parameter choice has not been
  reviewed by a cryptographer.

## The same cut on YOLO11 (measured, no training)

Does the cut still pay off on a real detector? This takes the pretrained
**YOLO11n and YOLO11m** (COCO weights, Ultralytics 8.3.240) and trains nothing.

**The cut.** In the detection head only the very last layers are linear: per
scale one 1×1 convolution for the classes and one for the box (checked in the
loaded model by `bench/yolo/split_quant.py`). The client runs everything before
them in the clear, rounds the activations to integers with a public scale and
encrypts them. The server evaluates the six 1×1 convolutions on ciphertext —
0 lookups, 0 keys. The client decrypts and does the rest (DFL, sigmoid, NMS).

| | YOLO11n | YOLO11m |
|---|---|---|
| Inputs to the class layer / box layer | 80 / 64 channels | 256 / 64 channels |
| Weights on the server | 31,920 of 2.6 M (1.2 %) | 74,160 of 20.1 M (0.37 %) |

**Packing.** One ciphertext holds one input channel at 2048 anchor points. The
server multiplies whole ciphertexts by integer weights and adds them, so the
answer is packed the same way: one ciphertext per output channel. A 640×640
image has 6400 + 1600 + 400 anchor points, which is 4 + 1 + 1 = 6 blocks.

### Measured: integers instead of floats do not change the detections

The six layers were replaced by an integer twin (8-bit weights, activations
rounded to *b* bits — the exact numbers the encrypted path decrypts to) and
validated on 112 images of coco128; the scales were set on 16 other images.

| mAP50-95 | float | 4 bits | 6 bits | 8 bits | 10 bits | 12 bits |
|---|---|---|---|---|---|---|
| YOLO11n | 0.505 | 0.495 | 0.508 | 0.508 | 0.505 | 0.506 |
| YOLO11m | 0.623 | 0.620 | 0.619 | 0.623 | 0.624 | 0.624 |

From 8 bits up the difference is at most 0.004 either way, which on 112 images
is noise. The number of bits does not change the cost under encryption, so the
runs below use 12.

### Measured: real FHE on one image

`wasm/examples/yolo_split_bench.rs`, one 640×640 image, tfhe-rs on a Modal CPU
container (x86, 8 cores), median of 5. All 6,048,000 decrypted integers were
equal to the plaintext integers. With those integers both models find the same
5 objects as the float model (boxes within 0.5 px, confidence within 0.004).

| | YOLO11n, 80 classes | YOLO11n, 30 classes | YOLO11m, 80 classes | YOLO11m, 30 classes |
|---|---|---|---|---|
| Upload | 864 ciphertexts, 28.3 MB | same | 1920 ciphertexts, 62.9 MB | same |
| Download | 864, 28.3 MB | 564, 18.5 MB | 864, 28.3 MB | 564, 18.5 MB |
| Encrypt (1 thread) | 0.49 s | 0.49 s | 1.10 s | 1.09 s |
| Server (1 thread / 8 threads) | 147 ms / 37 ms | 81 ms / 28 ms | 297 ms / 64 ms | 163 ms / 42 ms |
| Decrypt (1 thread) | 0.41 s | 0.27 s | 0.41 s | 0.27 s |
| Lookups / keys uploaded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

"30 classes" keeps the first 30 COCO classes of the same head. Fewer classes
make the download and the server work smaller; the upload depends on the
channels going *into* the layers, not on the number of classes.

### Estimates (not measured)

* **Network.** 63 MB up and 18–28 MB down per image is the real cost: about
  10 s of upload at 50 Mbit/s. The encrypted arithmetic is small next to it.
* **iPhone / Mac as client.** Encryption was measured earlier at about 0.5 ms
  per ciphertext on one Apple-silicon core, so roughly 1 s for YOLO11m's 1920
  ciphertexts on one core and less on several. Decryption should be of the same
  order as on Modal (0.3–0.4 s). Running YOLO11m itself on the device is not
  measured here.
* **Without the split.** YOLO11m computes 66.8 million SiLU activations for one
  640×640 image (YOLO11n: 16.1 million; counted in the model). At the ~15.6 ms
  per lookup measured above for the small head, that is about 12 days of
  single-core time per image (YOLO11n: about 3 days) — and a lower bound, since
  lookups get slower with the precision a network this deep needs.
* **Half the upload.** Sending a seed instead of the random half of each
  ciphertext would halve the upload. Not implemented.
* **A custom 30-class model.** By Ultralytics' sizing rule YOLO11m keeps 256
  channels into the class layer, so the upload stays as measured.

### What this does and does not show

* It shows that the last layers of a real detector can run encrypted, exactly,
  at a server cost of a fraction of a second.
* "Everything custom-trained stays on the server" holds **only if the custom
  training is limited to these last 1×1 convolutions**, with the rest of the
  network frozen at public weights. That is under 1 % of the weights. What such
  restricted training costs in accuracy is **not tested** — nothing was trained.
  Ordinary fine-tuning changes the whole network, and everything before the cut
  is on the client in the clear.
* The earlier caveat applies: one linear layer can be reconstructed by a client
  from about (input channels + 1) chosen queries.
* One image, one machine. Network transfer was computed, not measured.

```bash
modal run bench/yolo/split_quant.py   # structure check, mAP float vs integer, exports integers
modal run bench/yolo/fhe_bench.py     # cargo test + real FHE on the exported image
```

Raw results: `bench/yolo/results/`.

## Fewer bits: cheaper lookups, smaller ciphertexts — and does RFS help? (measured)

Two questions, both about low-bit networks: how much does a bit cost under
FHE, and does training with the Rotated Fourier Surrogate (RFS,
[arXiv:2612.00568](https://arxiv.org/abs/2612.00568)) let a network get by
with fewer of them than the ordinary straight-through estimator (STE)? The
paper is about training and makes no FHE claim; this is our own test of that
idea. **Short answer: bits are very expensive, but RFS did not save any here.**

### Measured: what one lookup costs, by table precision

tfhe-rs' standard parameter sets, keyswitch + bootstrap, one thread, Apple
silicon (`wasm/examples/lookup_cost.rs`):

| Table bits | Time per lookup | Evaluation keys |
|---|---|---|
| 2 | 10 ms | 18 MB |
| 4 | 16 ms | 30 MB |
| 6 | 128 ms | 283 MB |
| 8 | about 1.9 s (**scaled**: timed at LWE dimension 32, multiplied up) | 3.5 GB |

The cliff is between 4 and 6 bits: 8× the time, 9× the keys. Standard sets
exist only for even bit counts, so a 5-bit table pays the 6-bit price.

### Measured: STE against RFS on CIFAR-10

A small convolutional network (4 conv layers, 59,392 lookups per image),
quantized *where the lookup happens*: the pre-activation is rounded to a
`bits`-bit signed integer, then ReLU. (Quantizing the activations instead is
misleading: a network with 3-bit activations needed 6–7 table bits.) 20 epochs,
three seeds, float reference 81.3 % (`bench/rfs/train_qat.py`).

| Trained bits | STE | RFS | RFS − STE |
|---|---|---|---|
| 2 | 52.9 ± 1.1 % | 20.1 ± 2.3 % | −32.8 |
| 3 | 79.1 ± 0.4 % | 75.2 ± 0.5 % | −3.9 |
| 4 | 81.3 ± 0.2 % | 77.1 ± 0.1 % | −4.2 |
| 5 | 81.7 ± 0.2 % | 77.5 ± 0.3 % | −4.2 |
| 6 | 81.8 ± 0.2 % | 77.5 ± 0.5 % | −4.3 |

RFS was worse at every width, on every seed. STE already reaches float accuracy
at 4 bits, so there was no gap for a better gradient to close.

Under FHE a value outside the table does not clip: it wraps around and comes
back with the wrong sign. So the table needs guard bits beyond the trained
range. Same networks, evaluated with that wrap-around (one seed):

| Trained bits | Method | Clipping | +0 guard bits | +1 | +2 |
|---|---|---|---|---|---|
| 2 | STE | 51.7 % | 50.0 % | 51.7 % | 51.7 % |
| 3 | STE | 79.0 % | 31.1 % | 73.8 % | 78.8 % |
| 3 | RFS | 75.2 % | 41.1 % | 72.8 % | 75.1 % |
| 4 | STE | 81.2 % | 31.5 % | 74.4 % | 81.0 % |
| 4 | RFS | 77.2 % | 40.9 % | 73.7 % | 77.3 % |

RFS networks put about half as many values outside the table (3.0 % against
4.6 % at 3 bits), which is why they lose less with no guard bit — but with the
guard bits a real deployment needs, STE is ahead again. What the table precision
buys with the better method:

| Table | Per lookup | Best network that fits | Accuracy under FHE semantics |
|---|---|---|---|
| 4 bits | 16 ms | STE, 3 trained + 1 guard | 73.8 % |
| 6 bits | 128 ms | STE, 4 trained + 2 guard | 81.0 % |

**Estimated, not run:** 59,392 lookups per image is about 16 core-minutes at
4 bits and about 2 core-hours at 6. The accuracies above are computed in the
clear with FHE's wrap-around semantics, not on ciphertext.

### Measured: smaller ciphertexts in the split

Independent of RFS. The split ciphertext carries 64 bits per number, most of
them below the noise. Keeping only the top bits (modulus switching) is exact as
long as the rounding stays inside the noise budget
(`wasm/src/fhe_compress.rs`, `wasm/examples/compress_bench.rs`; a 24 → 4 layer,
0 wrong answers in 200 trials per row):

| Activation / weight bits | Bits kept, up / down | Upload | Download per class |
|---|---|---|---|
| full words | 64 / 64 | 32,768 B | 16,392 B |
| 12 / 8 (the demo's precision) | 42 / 33 | 21,504 B | 8,453 B |
| 8 / 8 | 38 / 29 | 19,456 B | 7,428 B |
| 6 / 6 | 32 / 25 | 16,384 B | 6,404 B |
| 4 / 4 | 26 / 21 | 13,312 B | 5,379 B |
| 2 / 2 | 19 / 16 | 9,728 B | 4,098 B |

Most of the saving needs no retraining: the demo's own precision gets 34 %
smaller up and 48 % smaller down. Dropping from 12/8 to 4/4 bits adds roughly
another 37 %. Two or three bits fewer than the budget gave wrong answers in every row,
so there is little slack left.

**This is what the app now sends.** It also leaves out the body coefficients
that carry no activation, so the measured upload for the demo head (24 hidden
units, 40 bits kept) is 10,360 B instead of 32,768 B (−68 %), and the download
8,196 B per class instead of 16,392 B (−50 %). Packing costs the server about
0.2 ms per query in numpy.

Two things a first version of the noise model got wrong, both found by
measuring and now covered by tests:

* **Weights of one sign are noisier.** All activations share one mask
  polynomial, so their rounding errors add up through the key, whose bits
  average ½ rather than 0. A row of 24 weights of +1 measured 5× the noise its
  L2 norm predicts. The budget now includes the row sum.
* **Rounding must be to even.** After the upload is switched, every word is a
  multiple of that step, so the coarser switch on the way down hits exact
  halves constantly. Rounding those always up biased every word the same way
  and gave wrong answers at 18 bits up / 16 down.

### What this does and does not show

* Fewer bits do make FHE faster and ciphertexts smaller, by the amounts above.
* RFS did not deliver fewer bits. On this network and budget it cost about
  4 points, and collapsed at 2 bits.
* That is one small network, 20 epochs, one learning-rate schedule tuned for
  neither method. RFS is implemented from the paper's equations (amplitude
  A = 0.184, forward pass exact rounding), **not** the authors' code, and the
  paper's own setups (longer training, larger models) were not reproduced. A
  bug or a bad hyperparameter on our side cannot be ruled out, especially for
  the 2-bit collapse.
* Not tested: training with the wrap-around in the loop, or a penalty on values
  outside the table, which would likely reduce the guard bits needed.

```bash
python bench/rfs/train_qat.py --bits 4 --method rfs --seed 0   # one run
python bench/rfs/summarize.py                                  # tables from bench/rfs/results/
cd wasm && cargo run --profile fhe-bench --example lookup_cost
cd wasm && cargo run --profile fhe-bench --example compress_bench
```

## Testing multiple users

No login. Each browser picks a name (stored in `localStorage`). Open the app in
**two different browsers or profiles**:

1. **User A (e.g. "alice"):** pick a name → upload labeled images → *Train the head*
   → *Save the head*.
2. **User B (e.g. "bob"):** pick a name → *Refresh model list* → select alice's
   model → upload an image → *Run*. The backbone runs locally on B's side; only
   the feature vector is sent, and alice's head weights stay on the server.

## Files

| Path | What |
|---|---|
| `wasm/src/lib.rs` | Rust: backbone (`extract_features`) + MLP head (`MlpHead`) |
| `static/js/gpu_backbone.js` | WebGL2 GPU version of the backbone (identical weights) |
| `static/js/yolo.js` | YOLOv10n via onnxruntime-web (pre/post-processing) |
| `static/js/detect_ui.js` | Webcam, live detection, annotation, → training set |
| `static/js/app.js` | Frontend: training, saving, shared inference, self-test |
| `static/models/`, `static/vendor/ort/` | YOLO model + onnxruntime-web (vendored) |
| `core/head_runtime.py` | numpy execution of the head on the server (matches Rust) |
| `wasm/src/fhe.rs` | FHE: key generation, encrypt, decrypt (tfhe-rs) + reference linear layers on ciphertext (single and packed) |
| `wasm/src/fhe_nosplit.rs`, `wasm/examples/fhe_bench.rs` | Benchmark only: the whole head under FHE (no split), and split against no split |
| `static/js/fhe.js` | Browser half of encrypted inference (layer 1, quantize, encrypt, decrypt) |
| `core/fhe_runtime.py` | Server half: cut + quantize a head, last layer on ciphertext in numpy |
| `core/views.py` | API: `/api/users`, `/api/models`, `/api/infer`, `/api/fhe/model`, `/api/fhe/infer` |
| `tests/e2e_fhe.mjs` | End-to-end check + timing of the encrypted split against a running server |
| `bench/yolo/`, `wasm/examples/yolo_split_bench.rs` | Benchmark only: the cut on pretrained YOLO11 (Modal), packed linear layers under FHE |
| `wasm/src/fhe_compress.rs` | Packed wire format: keep only the top bits of each ciphertext word (also in `core/fhe_runtime.py`) |
| `bench/rfs/`, `wasm/examples/lookup_cost.rs`, `wasm/examples/compress_bench.rs` | Benchmark only: lookup cost by table precision, STE vs RFS low-bit training, ciphertext compression |
| `modal_app.py` | Optional: the API on Modal, for measuring over a real network |
| `docs/` | Figures (SVG + PNG) |
| `run_https.sh` | HTTPS server (self-signed cert) for the webcam over the LAN |

## Tests

```bash
cd wasm && cargo test --release       # backbone, head, FHE round trip, no-split baseline; writes test vectors
./venv/bin/python manage.py test core # numpy server == tfhe-rs, byte for byte; endpoints
./run.sh & node tests/e2e_fhe.mjs     # real WASM client against the running server
```

The numpy head (server) matches Rust's `predict` to ~1e-9 on the same
weights/features. The numpy FHE layer returns ciphertext that is byte-identical
to the Rust/tfhe-rs reference on the same request.
