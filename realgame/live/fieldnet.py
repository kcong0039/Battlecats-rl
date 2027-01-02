"""Screen reader for the battlefield: screenshot -> where each unit type stands.

    python -m live.fieldnet packs/eoc2_31            # train on a stage pack (rehearse.py makes one)

How it works (a small "density map" network, the trick crowd-counting models use):
  1. Take the battlefield band of the screenshot (above the deploy buttons), shrink it to 512 x 160.
  2. A few conv layers find visual parts (ears, outlines, colors); then we squash the image vertically (max and
     mean over height), which leaves one feature vector per screen column. Units stand on one ground line, so the
     only thing that matters for the agent is WHICH column they are in, not how high.
  3. 1-D convs over the 128 columns output, for every unit type K in this stage (your 10 cats + the stage's
     enemies), a "density": how many units of that type stand in that column. Two extra outputs mark where the
     enemy base and our base are, which pins down the camera (camera.solve).
  Training target: for every unit BCU says is on screen, a little Gaussian bump (total 1) at its column, in its
  type's row. Summing a row over columns counts the units, so 30 stacked Basic Cats are just a tall bump, no need
  to draw a box around each one.

It is trained per stage pack (your lineup + that stage's enemies): ~15 unit types is a far easier job than
recognising all 1000+ cats and enemies, and the rehearsal makes all the labeled data we need for free.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

IN_W, IN_H, COLS = 512, 160, 128
BAND = (0.04, 0.74)          # vertical slice of the screen with the battlefield (fractions of height)
SCALE = 10.0                 # the net predicts 10x the density: bumps are small numbers, this keeps gradients useful


def prep(img):
    """BGR screenshot (any size) -> float tensor (3, IN_H, IN_W) of the battlefield band."""
    h = img.shape[0]
    band = img[int(BAND[0] * h):int(BAND[1] * h)]
    x = cv2.resize(band, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0


class FieldNet(nn.Module):
    def __init__(self, k_out):
        super().__init__()
        c = lambda i, o, s=1: nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.body = nn.Sequential(c(3, 24, 2), c(24, 32), c(32, 48, 2), c(48, 64), c(64, 96))   # (96, 40, 128)
        self.col = nn.Sequential(nn.Conv1d(192, 128, 5, padding=2), nn.ReLU(),
                                 nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.ReLU(),
                                 nn.Conv1d(128, k_out, 3, padding=1))
        nn.init.constant_(self.col[-1].bias, -3.0)        # start out predicting "nobody here"

    def forward(self, x):
        f = self.body(x)
        f = torch.cat([f.amax(2), f.mean(2)], 1)          # squash height: (B, 192, COLS)
        return Fn.softplus(self.col(f)) / SCALE            # densities >= 0


def bumps(cols, w, sigma=0.8):
    """Gaussian bump (sum 1) over COLS columns centered at screen x (pixels) for a w-pixel-wide screen."""
    c = np.asarray(cols, np.float32)[:, None] / w * COLS - 0.5
    g = np.exp(-0.5 * ((np.arange(COLS)[None] - c) / sigma) ** 2)
    return g / np.maximum(g.sum(1, keepdims=True), 1e-6)


def load_pack(pack):
    meta = json.load(open(os.path.join(pack, "meta.json")))
    labels = [json.loads(l) for l in open(os.path.join(pack, "labels.jsonl"))]
    return meta, labels


def channels(meta):
    """Output rows: one per unit type (cats first, then enemies), then enemy base, cat base."""
    cats = sorted(n for n in meta["types"] if n.startswith("u"))
    enemies = sorted(n for n in meta["types"] if not n.startswith("u"))
    return cats + enemies + ["<ebase>", "<ubase>"]


def targets(meta, lab, chans):
    """Density map for one labeled frame: (K+2, COLS)."""
    W = meta["size"][0]
    ix = {n: i for i, n in enumerate(chans)}
    t = np.zeros((len(chans), COLS), np.float32)
    cam = lab["cam"]
    sx = lambda p: (p * 0.32 + 200) * cam["siz"] + cam["pos"]
    for d, name, pos, hp, mh in lab["ents"]:
        x = sx(pos)
        if 0 <= x < W and name in ix:
            t[ix[name]] += bumps([x], W)[0]
    for name, base in (("<ebase>", lab["ebase"]), ("<ubase>", lab["ubase"])):
        x = sx(base[2])
        if 0 <= x < W:
            t[ix[name]] += bumps([x], W)[0]
    return t


GROUND_Y = (0.65 - BAND[0]) / (BAND[1] - BAND[0])     # where units stand, as a fraction of the band height


def warp(x, y, rng, smin=0.8, smax=1.1, shift=0.06):
    """Zoom the battlefield in/out around the ground line and slide it sideways, and move the target bumps with it.
    The real game can zoom out further than BCU lets us render (units ~10% smaller), so this teaches the reader
    every scale in between."""
    B = x.shape[0]
    s = torch.as_tensor(rng.uniform(smin, smax, B), dtype=x.dtype)
    t = torch.as_tensor(rng.uniform(-shift, shift, B), dtype=x.dtype) * 2      # in [-1, 1] grid units
    gy = GROUND_Y * 2 - 1
    theta = torch.zeros(B, 2, 3, dtype=x.dtype)
    theta[:, 0, 0] = 1 / s
    theta[:, 0, 2] = -t / s
    theta[:, 1, 1] = 1 / s
    theta[:, 1, 2] = gy - gy / s
    xg = Fn.affine_grid(theta, x.shape, align_corners=False)
    x = Fn.grid_sample(x, xg, padding_mode="border", align_corners=False)
    # targets: same horizontal map on (B, K, 1, COLS); divide by s so each bump still sums to 1 unit
    yy = y.unsqueeze(2)
    th = theta.clone()
    th[:, 1] = torch.tensor([0.0, 1.0, 0.0])
    yg = Fn.affine_grid(th, yy.shape, align_corners=False)
    y = Fn.grid_sample(yy, yg, padding_mode="zeros", align_corners=False).squeeze(2) / s[:, None, None]
    return x, y


def augment(x, rng):
    """Make BCU frames look a bit less like BCU (the real phone has other scaling, compression, colors)."""
    B = x.shape[0]
    g = torch.as_tensor(rng.uniform(0.8, 1.2, (B, 1, 1, 1)), dtype=x.dtype)
    bias = torch.as_tensor(rng.uniform(-0.08, 0.08, (B, 3, 1, 1)), dtype=x.dtype)
    x = (x * g + bias).clamp(0, 1)
    if rng.random() < 0.5:
        x = Fn.avg_pool2d(x, 3, 1, 1)                       # a little blur
    return (x + torch.randn_like(x) * 0.02).clamp(0, 1)


def train(pack, epochs=30, device=None, batch=32, log=print):
    device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    meta, labels = load_pack(pack)
    chans = channels(meta)
    t0 = time.time()
    X = torch.stack([prep(cv2.imread(os.path.join(pack, l["frame"]))) for l in labels]).half()
    Y = torch.from_numpy(np.stack([targets(meta, l, chans) for l in labels]))
    battles = np.array([l["battle"] for l in labels])
    val = battles == battles.max()                          # last rehearsal battle held out for checking
    if val.all():
        val = np.arange(len(labels)) % 10 == 0
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    log(f"{len(labels)} frames ({len(va_idx)} held out), {len(chans) - 2} unit types, loaded in {time.time() - t0:.0f}s, "
        f"training on {device}")
    net = FieldNet(len(chans)).to(device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(tr_idx) // batch + 1))
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        net.train()
        rng.shuffle(tr_idx)
        tot = 0.0
        for i in range(0, len(tr_idx), batch):
            j = tr_idx[i:i + batch]
            x, y = warp(X[j].float(), Y[j], rng)
            x, y = augment(x, rng).to(device), y.to(device)
            p = net(x)
            # density error per column + count error per type (sum over columns)
            err = (p - y) * SCALE
            err[:, -2:] *= 3                                  # the two base rows matter more (they fix the camera)
            loss = (err ** 2).mean() + 0.02 * Fn.mse_loss(p.sum(2), y.sum(2))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        stats = evaluate(net, X[va_idx], Y[va_idx], chans, device)
        log(f"epoch {ep + 1}/{epochs}  train loss {tot / len(tr_idx):.4f}  held-out: count error {stats['count_mae']:.2f}"
            f" units/frame (true {stats['count_true']:.1f}), position-weighted F1 {stats['f1']:.2f}, "
            f"base found {stats['base_acc']:.0%}  [{time.time() - t0:.0f}s]")
    torch.save({"net": net.state_dict(), "chans": chans}, os.path.join(pack, "fieldnet.pt"))
    return net, chans, stats


@torch.no_grad()
def evaluate(net, X, Y, chans, device, batch=64):
    net.eval()
    P = torch.cat([net(X[i:i + batch].float().to(device)).cpu() for i in range(0, len(X), batch)])
    K = len(chans) - 2
    pc, yc = P[:, :K].sum(2), Y[:, :K].sum(2)
    # F1 at a tolerance of a few columns: blur both maps, compare overlap
    blur = lambda z: Fn.avg_pool1d(z, 5, 1, 2) * 5
    inter = torch.minimum(blur(P[:, :K]), blur(Y[:, :K])).sum()
    f1 = float(2 * inter / (blur(P[:, :K]).sum() + blur(Y[:, :K]).sum() + 1e-6))
    base_ok = []
    for b in (K, K + 1):
        has = Y[:, b].sum(1) > 0.5
        found = P[:, b].unfold(1, 5, 1).sum(2).amax(1) > 0.25
        hit = (P[:, b].argmax(1) - Y[:, b].argmax(1)).abs() <= 2
        base_ok.append(((has & found & hit) | (~has & ~found)).float())
    return {"count_mae": float((pc.sum(1) - yc.sum(1)).abs().mean()), "count_true": float(yc.sum(1).mean()),
            "type_mae": float((pc - yc).abs().sum(1).mean()), "f1": f1,
            "base_acc": float(torch.cat(base_ok).mean())}


class FieldReader:
    """Use a trained FieldNet on live screenshots."""
    def __init__(self, pack, device="cpu"):
        ck = torch.load(os.path.join(pack, "fieldnet.pt"), map_location=device, weights_only=False)
        self.chans = ck["chans"]
        self.net = FieldNet(len(self.chans)).to(device).eval()
        self.net.load_state_dict(ck["net"])
        self.device = device
        self.K = len(self.chans) - 2

    @torch.no_grad()
    def read(self, img):
        """-> (density (K, COLS) numpy, enemy-base screen x or None, cat-base screen x or None), x in image pixels."""
        d = self.net(prep(img)[None].to(self.device))[0].cpu().numpy()
        W = img.shape[1]
        bases = []
        for b in (self.K, self.K + 1):
            row = d[b]
            c = int(row.argmax())
            lo, hi = max(c - 2, 0), min(c + 3, COLS)
            mass = row[lo:hi].sum()
            if mass > 0.25:
                cc = (row[lo:hi] * np.arange(lo, hi)).sum() / mass
                bases.append((cc + 0.5) / COLS * W)
            else:
                bases.append(None)
        return d[:self.K], bases[0], bases[1]


if __name__ == "__main__":
    pack = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    train(pack, epochs)
