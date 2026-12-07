"""Low-bit quantization-aware training: STE against RFS.

RFS = Rotated Fourier Surrogate (arXiv:2612.00568). It changes only the
backward pass of round(): the gradient is multiplied by

    g(x, xq) = (1 - c*cos(pi*(x + xq))) / (1 + c*cos(pi*(x + xq))),  c = sqrt(2)*pi*A

(Eq. 7, first order), with A = 0.184 (the paper's default, kappa = 10).
A = 0 is the plain straight-through estimator (STE). For activations the
paper's normalized variant is used (Eq. 10: g divided by its mean). This is
our implementation from the paper's equations, not the authors' code.

The network is quantized where FHE does its table lookup: conv -> batch norm
-> round to a `--bits`-bit signed integer -> ReLU. Under FHE that is exactly
one lookup per unit in a `--bits`-bit table (the linear part before it is
exact and free), so `--bits` is the number that sets the FHE cost. A 4-bit
table leaves activations 0..7. Inner weights use `--bits` too; the first and
last layer keep 8-bit weights.

Two accuracies are reported. `acc` clips values outside the table range, as
in training. `acc_fhe` does what the encrypted lookup really does with them:
they wrap around (and come back negated), which no clipping can prevent.

    ./venv/bin/python bench/rfs/train_qat.py --bits 3 --method rfs --seed 0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RFS_A = 0.184


class _Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, amp, normalize):
        xq = torch.round(x)
        ctx.save_for_backward(x, xq)
        ctx.amp, ctx.normalize = amp, normalize
        return xq

    @staticmethod
    def backward(ctx, grad):
        if ctx.amp == 0.0:
            return grad, None, None  # STE
        x, xq = ctx.saved_tensors
        c = math.sqrt(2.0) * math.pi * ctx.amp
        cos = torch.cos(math.pi * (x + xq))
        g = (1.0 - c * cos) / (1.0 + c * cos)
        if ctx.normalize:
            g = g / g.mean()
        return grad * g, None, None


class WeightQ(nn.Module):
    def __init__(self, bits, amp):
        super().__init__()
        self.lo, self.hi, self.amp = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1, amp
        self.step = nn.Parameter(torch.tensor(1.0))
        self.ready = False

    def forward(self, w):
        if not self.ready:
            self.step.data = 2 * w.detach().abs().mean() / math.sqrt(self.hi)
            self.ready = True
        x = torch.clamp(w / self.step, self.lo, self.hi)
        return _Round.apply(x, self.amp, False) * self.step


class TableQ(nn.Module):
    """Round the pre-activation to a `bits`-bit signed integer, then ReLU:
    one FHE table lookup. `wrap` switches from clipping to FHE semantics."""

    def __init__(self, bits, amp):
        super().__init__()
        self.half, self.amp = 2 ** (bits - 1), amp
        self.step = nn.Parameter(torch.tensor(1.0))
        self.ready, self.wrap, self.guard, self.outside = False, False, 0, [0, 0]

    def forward(self, z):
        if not self.ready:
            self.step.data = 2 * z.detach().abs().mean() / math.sqrt(max(self.half - 1, 1))
            self.ready = True
        if self.wrap:
            # FHE semantics with `guard` extra table bits. The table covers
            # [-t, t) on half of the torus (the other half is the padding
            # bit) and clips to the trained range itself; a value outside
            # [-t, t) lands on the other half and reads the table negated.
            t = self.half << self.guard
            u = torch.round(z / self.step)
            self.outside[0] += ((u < -t) | (u >= t)).sum().item()
            self.outside[1] += u.numel()
            pos = torch.remainder(u + t, 4 * t)
            neg = pos >= 2 * t
            inside = torch.clamp(torch.where(neg, pos - 3 * t, pos - t), -self.half, self.half - 1)
            return torch.where(neg, -F.relu(inside), F.relu(inside)) * self.step
        x = torch.clamp(z / self.step, -self.half, self.half - 1)
        return F.relu(_Round.apply(x, self.amp, True)) * self.step


class QConv(nn.Module):
    def __init__(self, cin, cout, stride, wbits, bits, amp):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.wq = WeightQ(wbits, amp) if wbits else None
        self.tq = TableQ(bits, amp) if bits else None

    def forward(self, x):
        w = self.wq(self.conv.weight) if self.wq else self.conv.weight
        z = self.bn(F.conv2d(x, w, None, self.conv.stride, 1))
        return self.tq(z) if self.tq else F.relu(z)


class Net(nn.Module):
    """59,392 units per 32x32 image = that many lookups under FHE."""

    def __init__(self, bits, amp):
        super().__init__()
        edge = 8 if bits else 0
        self.features = nn.Sequential(
            QConv(3, 32, 1, edge, bits, amp),
            QConv(32, 64, 2, bits, bits, amp),
            QConv(64, 128, 2, bits, bits, amp),
            QConv(128, 128, 2, bits, bits, amp),
        )
        self.fc = nn.Linear(128, 10)
        self.fcq = WeightQ(8, amp) if bits else None

    def forward(self, x):
        x = self.features(x).mean((2, 3))
        w = self.fcq(self.fc.weight) if self.fcq else self.fc.weight
        return F.linear(x, w, self.fc.bias)


CIFAR_URL = "https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz"  # PNG folders


def cifar10():
    """CIFAR-10 as uint8 arrays, cached in bench/rfs/data/cifar10.npz."""
    cache = HERE / "data" / "cifar10.npz"
    if not cache.exists():
        import tarfile
        import urllib.request
        from PIL import Image

        cache.parent.mkdir(exist_ok=True)
        tgz = cache.parent / "cifar10.tgz"
        urllib.request.urlretrieve(CIFAR_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(cache.parent, filter="data")
        arrays = {}
        for split in ("train", "test"):
            xs, ys = [], []
            classes = sorted(d.name for d in (cache.parent / "cifar10" / split).iterdir() if d.is_dir())
            for label, name in enumerate(classes):
                for f in sorted((cache.parent / "cifar10" / split / name).glob("*.png")):
                    xs.append(np.asarray(Image.open(f).convert("RGB")))
                    ys.append(label)
            arrays[f"x_{split}"], arrays[f"y_{split}"] = np.stack(xs), np.array(ys)
        np.savez(cache, **arrays)
        tgz.unlink()
    return np.load(cache)


def load(device):
    d, out = cifar10(), []
    mean = std = None
    for split in ("train", "test"):
        x = torch.tensor(d[f"x_{split}"]).permute(0, 3, 1, 2).float().div(255)
        if mean is None:
            mean, std = x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True)
        out += [((x - mean) / std).to(device), torch.tensor(d[f"y_{split}"]).to(device)]
    return out


def augment(x):
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = torch.randint(0, 9, (2,))
    return x[:, :, i:i + 32, j:j + 32]


def evaluate(model, x, y):
    with torch.no_grad():
        return sum((model(x[k:k + 1000]).argmax(1) == y[k:k + 1000]).sum().item()
                   for k in range(0, len(x), 1000)) / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bits", type=int, default=4, help="table bits; 0 = float reference")
    p.add_argument("--method", choices=["ste", "rfs"], default="ste")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", default=str(HERE / "results" / "qat.jsonl"))
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    xtr, ytr, xte, yte = load(device)
    model = Net(a.bits, RFS_A if a.method == "rfs" else 0.0).to(device)
    with torch.no_grad():
        model(xtr[:256])  # data-dependent step-size init
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(xtr) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=0.15)

    t0, accs = time.time(), []
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        for k in range(len(xtr) // 256):
            idx = perm[k * 256:(k + 1) * 256]
            loss = F.cross_entropy(model(augment(xtr[idx])), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        accs.append(evaluate(model, xte, yte))
        print(f"bits={a.bits} {a.method} seed={a.seed} epoch {epoch + 1}/{a.epochs} "
              f"loss {loss.item():.3f} acc {accs[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # The same network with FHE semantics for values outside the table, with
    # 0, 1 and 2 guard bits (table bits = bits + guard).
    fhe = []
    if a.bits:
        for guard in (0, 1, 2):
            for m in model.features:
                m.tq.wrap, m.tq.guard, m.tq.outside = True, guard, [0, 0]
            acc_g = evaluate(model, xte, yte)
            out_g = sum(m.tq.outside[0] for m in model.features) / sum(m.tq.outside[1] for m in model.features)
            fhe.append({"guard": guard, "acc": acc_g, "outside": out_g})
            print(f"bits={a.bits} {a.method} seed={a.seed} acc {accs[-1]:.4f} guard {guard} "
                  f"acc_fhe {acc_g:.4f} outside table {out_g:.2e}", flush=True)
    acc_fhe = fhe[0]["acc"] if fhe else None
    outside = fhe[0]["outside"] if fhe else None

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({"bits": a.bits, "method": a.method, "seed": a.seed, "epochs": a.epochs,
                            "acc": accs[-1], "acc_fhe": acc_fhe, "outside_table": outside, "fhe": fhe, "best_acc": max(accs), "seconds": round(time.time() - t0)}) + "\n")


if __name__ == "__main__":
    main()
