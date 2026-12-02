"""Cut a pretrained YOLO11 at its last linear layers and measure what the
integer arithmetic of the encrypted version does to the detections.

    MODAL_PROFILE=... modal run bench/yolo/split_quant.py

Nothing is trained. For each model (COCO weights) this

  1. checks in the loaded model that the last layers of the Detect head are
     plain 1x1 convolutions (the part the server evaluates on ciphertext),
  2. calibrates one public scale per layer on 16 images,
  3. replaces those layers by an integer twin (quantize in, integer weights,
     dequantize out — exactly what the encrypted path computes) and compares
     mAP with the float model on 112 other images of coco128,
  4. exports the integers for one 640x640 image to the volume, for the Rust
     benchmark (bench/yolo/fhe_bench.py) to encrypt,
  5. counts the activations a no-split FHE run would need a lookup for.
"""
import json
from pathlib import Path

import modal

from modal_common import VOL, image, volume

app = modal.App("splitai-yolo-quant")

NOISE_LOG2 = 17  # as wasm/src/fhe.rs
W_BITS = 8
CALIB_IMAGES = 16
FHE_ACT_BITS = 12


@app.function(image=image, volumes={VOL: volume}, cpu=8, memory=8192, timeout=3600)
def run(name: str) -> dict:
    import os

    os.makedirs(f"{VOL}/weights", exist_ok=True)
    os.chdir(f"{VOL}/weights")

    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import yaml
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import ASSETS

    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression

    torch.set_num_threads(8)
    model = YOLO(f"{name}.pt")
    net = model.model
    head = net.model[-1]

    # ---- 1. the cut: verify the structure instead of assuming it -------------
    layers = {}  # name -> (container, index)
    for i in range(head.nl):
        layers[f"cls{i}"] = (head.cv3[i], len(head.cv3[i]) - 1)
        layers[f"box{i}"] = (head.cv2[i], len(head.cv2[i]) - 1)
    float_convs = {k: seq[idx] for k, (seq, idx) in layers.items()}
    structure = {}
    for k, conv in float_convs.items():
        assert type(conv) is nn.Conv2d, (k, type(conv))
        assert conv.kernel_size == (1, 1) and conv.stride == (1, 1) and conv.groups == 1
        assert conv.padding == (0, 0) and conv.bias is not None
        structure[k] = {"in": conv.in_channels, "out": conv.out_channels, "kernel": "1x1"}
    server_params = sum(p.numel() for c in float_convs.values() for p in c.parameters())
    # What comes after these layers in Detect has nothing trainable (the DFL
    # "convolution" is a fixed arange).
    after = sum(p.numel() for p in head.dfl.parameters() if p.requires_grad)
    info = {
        "model": name,
        "ultralytics_head": type(head).__name__,
        "nc": head.nc,
        "reg_max": head.reg_max,
        "layers": structure,
        "server_params": server_params,
        "total_params": sum(p.numel() for p in net.parameters()),
        "trainable_params_after_cut": after,
    }
    print(json.dumps(info))

    # ---- data: 16 images to calibrate, the other 112 to evaluate -------------
    data = check_det_dataset("coco128.yaml")
    img_dir = Path(data["val"])
    images = sorted(str(p) for p in img_dir.glob("*.jpg"))
    assert len(images) == 128, len(images)
    calib, heldout = images[:CALIB_IMAGES], images[CALIB_IMAGES:]
    Path("/tmp/heldout.txt").write_text("\n".join(heldout) + "\n")
    Path("/tmp/heldout.yaml").write_text(
        yaml.safe_dump({"path": "/tmp", "train": "heldout.txt", "val": "heldout.txt", "names": data["names"]})
    )

    def val():
        m = model.val(data="/tmp/heldout.yaml", imgsz=640, batch=16, device="cpu", plots=False, verbose=False)
        return {"map50_95": float(m.box.map), "map50": float(m.box.map50),
                "precision": float(m.box.mp), "recall": float(m.box.mr)}

    # ---- 2. calibration: range of the activations going into the cut ---------
    stats = {k: {"max": 0.0, "min": 0.0, "p9999": 0.0} for k in float_convs}

    def make_hook(k):
        def hook(_m, inp):
            x = inp[0].detach().float()
            s = stats[k]
            s["max"] = max(s["max"], float(x.max()))
            s["min"] = min(s["min"], float(x.min()))
            s["p9999"] = max(s["p9999"], float(torch.quantile(x.flatten(), 0.9999)))
        return hook

    hooks = [c.register_forward_pre_hook(make_hook(k)) for k, c in float_convs.items()]
    for p in calib:
        model.predict(p, imgsz=640, device="cpu", verbose=False)
    for h in hooks:
        h.remove()
    info["calibration"] = stats

    # ---- 3. the integer twin of a 1x1 convolution ----------------------------
    class QuantConv(nn.Module):
        """q = round(x * act_scale) clipped to +-(2^bits - 1); integer weights
        and bias; the float result is z / out_scale. All of it in float64, where
        these integers are exact — the numbers the encrypted path decrypts to."""

        def __init__(self, conv, act_max, act_bits):
            super().__init__()
            w = conv.weight.detach().double()
            b = conv.bias.detach().double()
            self.qmax = 2**act_bits - 1
            self.act_scale = self.qmax / act_max
            w_scale = (2 ** (W_BITS - 1) - 1) / float(w.abs().max())
            self.out_scale = w_scale * self.act_scale
            # plain attributes, not buffers: model.float() must not touch them
            self.wq = torch.round(w * w_scale)
            self.bq = torch.round(b * self.out_scale)
            self.calls = 0
            self.clipped = 0
            self.seen = 0
            self.last = None

        def forward(self, x):
            q = torch.round(x.double() * self.act_scale)
            self.clipped += int((q.abs() > self.qmax).sum())
            self.seen += q.numel()
            q = q.clamp(-self.qmax, self.qmax)
            z = F.conv2d(q, self.wq, self.bq)
            self.calls += 1
            self.last = (q, z)
            return (z / self.out_scale).to(x.dtype)

    def install(act_bits, clip):
        for k, (seq, idx) in layers.items():
            seq[idx] = QuantConv(float_convs[k], stats[k][clip], act_bits)

    def restore():
        for k, (seq, idx) in layers.items():
            seq[idx] = float_convs[k]

    results = {"float": val()}
    print("float", results["float"])
    for act_bits, clip in [(4, "max"), (6, "max"), (8, "max"), (8, "p9999"), (10, "max"), (12, "max")]:
        install(act_bits, clip)
        r = val()
        mods = [seq[idx] for seq, idx in layers.values()]
        assert all(m.calls > 0 for m in mods), "integer layers were not used"
        r["clipped_fraction"] = sum(m.clipped for m in mods) / sum(m.seen for m in mods)
        results[f"act{act_bits}_{clip}"] = r
        print(act_bits, clip, r)
        restore()
    info["val_images"] = len(heldout)
    info["calib_images"] = len(calib)
    info["weight_bits"] = W_BITS
    info["val"] = results

    # ---- 4. one 640x640 image: detections and the integers for Rust ----------
    im0 = cv2.imread(str(ASSETS / "bus.jpg"))
    im = LetterBox((640, 640), auto=False)(image=im0)
    x = torch.from_numpy(np.ascontiguousarray(im[..., ::-1])).permute(2, 0, 1)[None].float() / 255
    net.eval()

    def detect():
        with torch.no_grad():
            y = net(x)
        y = y[0] if isinstance(y, (list, tuple)) else y
        return non_max_suppression(y, conf_thres=0.25, iou_thres=0.7)[0]

    d_float = detect()
    install(FHE_ACT_BITS, "max")
    d_quant = detect()

    out = Path(VOL) / "fhe" / name
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"model": name, "image": "bus.jpg letterboxed to 640x640", "act_bits": FHE_ACT_BITS,
                "weight_bits": W_BITS, "layers": []}
    for k, (seq, idx) in layers.items():
        m = seq[idx]
        q, z = m.last
        c, kk, n = q.shape[1], z.shape[1], q.shape[2] * q.shape[3]
        wq = m.wq[:, :, 0, 0].to(torch.int64)
        bq = m.bq.to(torch.int64)
        # Same bound as quantize_head() in wasm/src/fhe.rs.
        l1 = wq.abs().sum(1)
        z_max = int((l1 * m.qmax + bq.abs()).max())
        msg_bits = z_max.bit_length() + 2
        delta_log = 64 - msg_bits
        assert (int(l1.max()) << NOISE_LOG2) < (1 << (delta_log - 1)), "noise budget exceeded"
        assert int(z.abs().max()) <= z_max
        q.reshape(c, n).numpy().astype("<i4").tofile(out / f"{k}_act.bin")
        wq.numpy().astype("<i4").tofile(out / f"{k}_w.bin")
        bq.numpy().astype("<i8").tofile(out / f"{k}_b.bin")
        z.reshape(kk, n).numpy().astype("<i8").tofile(out / f"{k}_want.bin")
        manifest["layers"].append({
            "name": k, "c": c, "k": kk, "n": n, "delta_log": delta_log,
            "act_scale": m.act_scale, "out_scale": m.out_scale,
            "weight_l1_max": int(l1.max()), "z_max": z_max,
            "act_min_q": int(q.min()), "act_max_q": int(q.max()),
        })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    volume.commit()
    restore()

    names = data["names"]
    def rows(d):
        return [{"class": names[int(r[5])], "conf": round(float(r[4]), 4),
                 "box": [round(float(v), 1) for v in r[:4]]} for r in d]
    max_box = max_conf = None
    if len(d_float) == len(d_quant) and bool((d_float[:, 5] == d_quant[:, 5]).all()):
        max_box = float((d_float[:, :4] - d_quant[:, :4]).abs().max())
        max_conf = float((d_float[:, 4] - d_quant[:, 4]).abs().max())
    info["one_image"] = {
        "float": rows(d_float), "integer": rows(d_quant),
        "same_boxes_and_classes": max_box is not None,
        "max_box_diff_px": max_box, "max_conf_diff": max_conf,
    }
    info["fhe_manifest"] = manifest

    # ---- 5. what a no-split run would have to look up ------------------------
    counts = {"silu": 0, "maxpool": 0}
    hs = []
    for m in {id(m): m for m in net.modules() if isinstance(m, nn.SiLU)}.values():
        hs.append(m.register_forward_hook(lambda _m, _i, o: counts.__setitem__("silu", counts["silu"] + o.numel())))
    for m in net.modules():
        if isinstance(m, nn.MaxPool2d):
            hs.append(m.register_forward_hook(lambda _m, _i, o: counts.__setitem__("maxpool", counts["maxpool"] + o.numel())))
    with torch.no_grad():
        net(x)
    for h in hs:
        h.remove()
    info["nosplit_activations_640"] = counts
    return info


@app.local_entrypoint()
def main(models: str = "yolo11n,yolo11m"):
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    for name, info in zip(models.split(","), run.map(models.split(","))):
        (out / f"quant_{name}.json").write_text(json.dumps(info, indent=1) + "\n")
        print(name, json.dumps(info["val"], indent=1))
        print(name, json.dumps(info["one_image"], indent=1))
