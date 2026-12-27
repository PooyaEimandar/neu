"""Train NEUI, one-frame-ahead frame generation, in MLX, and score it.

Reads `neu_metal_tests --ignored capture_frame_generation_data`
(local/arena/framegen-data-01): the Low tier's 1080p output on every tick, and
for even ticks the motion against the previous even tick. Each odd tick is the
true frame between its neighbours. The generator mirrors fgInterpolate in
shaders/metal/super_resolution.metal: both neighbours sampled halfway along
the motion, and a 5 -> 8 -> 1 network choosing between them per pixel.

Compares, on held-out ticks, against holding the previous frame, a plain
50/50 blend, and the motion-warped average. Writes framegen-02/generator.neug
and a parity check for tests/metal/upscale_test.m.

    python3 research/arena/frame_generation.py
"""
import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

ROOT = neu.ARENA
OUT_W, OUT_H = 1920, 1080
FACTOR = 3
LUMA = np.array([.24, .64, .12], np.float32)


def bilinear(image, x, y):
    """srBilinear/fgBilinear: positions clamped to the image, 4 taps."""
    h, w, _ = image.shape
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def inputs(prev, nxt, motion):
    """a, b and the five features of every output pixel, as fgInterpolate."""
    prev = prev.astype(np.float32) / 255
    nxt = nxt.astype(np.float32) / 255
    motion = motion.astype(np.float32)
    oy, ox = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    m = motion[(oy // FACTOR).astype(np.int32), (ox // FACTOR).astype(np.int32)]
    hx, hy = m[..., 0] * .5, m[..., 1] * .5
    a = bilinear(prev, ox + hx, oy + hy)
    b = bilinear(nxt, ox - hx, oy - hy)
    tx = np.clip(np.trunc(ox - hx).astype(np.int32) // FACTOR, 0, OUT_W // FACTOR - 1)
    ty = np.clip(np.trunc(oy - hy).astype(np.int32) // FACTOR, 0, OUT_H // FACTOR - 1)
    other = motion[ty, tx][..., :2]
    speed = np.sqrt(m[..., 0] ** 2 + m[..., 1] ** 2)
    x = np.stack([(np.abs(a - b) * LUMA).sum(-1) * 4, m[..., 2], m[..., 3], np.minimum(1, speed / 64),
                  np.minimum(1, np.sqrt(((other - m[..., :2]) ** 2).sum(-1)) / (speed + 1))], -1)
    return a, b, x, m


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(5, 8)
        self.out = nn.Linear(8, 1)

    def __call__(self, x):
        h = self.hidden(x)
        return self.out(mx.maximum(h, .1 * h))[..., 0]


def blend(model, a, b, x):
    t = mx.sigmoid(mx.clip(model(x), -12, 12))[..., None]
    return a + (b - a) * t


def triplets(data):
    """(session, odd tick) with both even neighbours, the later one with history."""
    out = []
    for session in sorted(p for p in data.iterdir() if p.is_dir()):
        rows = {int(r[0]): r for r in (line.split() for line in (session / "index.txt").read_text().split("\n") if line)}
        for t, row in rows.items():
            if t % 2 == 1 and t - 1 in rows and t + 1 in rows and rows[t + 1][2] == "1" and rows[t + 1][1] == "0":
                out.append((session, t))
    return out


def read(session, t):
    rgb = lambda k: np.fromfile(session / f"{k}.rgb", np.uint8).reshape(OUT_H, OUT_W, 3)
    motion = np.fromfile(session / f"{t + 1}.motion", np.float16).reshape(OUT_H // FACTOR, OUT_W // FACTOR, 4)
    return rgb(t - 1), rgb(t + 1), motion, rgb(t)


def psnr(se, n):
    return 10 * np.log10(255 ** 2 / (se / n)) if se > 0 else float("inf")


def score(model, held):
    """PSNR over the frame, the weapon's corner and disoccluded pixels."""
    names = ["hold previous", "50/50 blend", "warped average", "learned"]
    sums = {k: np.zeros(3) for k in names}
    counts = np.zeros(3)
    for session, t in held:
        prev, nxt, motion, target = read(session, t)
        a, b, x, m = inputs(prev, nxt, motion)
        learned = np.asarray(blend(model, mx.array(a), mx.array(b), mx.array(x)))
        outs = {"hold previous": prev.astype(np.float32) / 255,
                "50/50 blend": (prev.astype(np.float32) + nxt.astype(np.float32)) / 510,
                "warped average": (a + b) / 2, "learned": learned}
        corner = np.zeros((OUT_H, OUT_W), bool)
        corner[OUT_H // 2:, OUT_W // 2:] = True
        disoccluded = m[..., 2] > .5
        masks = [np.ones((OUT_H, OUT_W), bool), corner, disoccluded]
        for name, out in outs.items():
            d = (np.rint(np.clip(out, 0, 1) * 255) - target) ** 2
            for k, mask in enumerate(masks):
                sums[name][k] += d[mask].sum()
        for k, mask in enumerate(masks):
            counts[k] += mask.sum() * 3
    return {name: [psnr(s[k], counts[k]) for k in range(3)] for name, s in sums.items()}, counts[2] / counts[0]


def export(model, path):
    w1 = np.asarray(model.hidden.weight).T  # (5, 8): input j, hidden k
    data = np.concatenate([w1.ravel(), np.asarray(model.hidden.bias), np.asarray(model.out.weight)[0],
                           [float(np.asarray(model.out.bias)[0]), 0., 0., 0.]]).astype("<f4")
    if data.size != 60 or not np.isfinite(data).all() or np.abs(data).max() >= 65504:
        raise SystemExit(f"generator weights do not fit NEUI: {data.size} values, max |w| {np.abs(data).max()}")
    body = data.tobytes()
    path.write_bytes(b"NEUI" + struct.pack("<I", zlib.crc32(body)) + body)


def train_model(model, train, rng, steps):
    # Pixels where the two neighbours disagree decide the score; sample those
    # more often than the rest, and weight them back so the loss is the
    # frame's squared error, as PSNR measures it.
    xs, as_, bs, ts, ws = [], [], [], [], []
    for s, t in train:
        prev, nxt, motion, target = read(s, t)
        a, b, x, _ = inputs(prev, nxt, motion)
        differ = np.flatnonzero(x[..., 0].ravel() > 4 * 2 / 255)
        same = np.setdiff1d(np.arange(OUT_W * OUT_H), differ, assume_unique=True)
        a_count, b_count = min(len(differ), 40000), min(len(same), 40000)
        pick = np.concatenate([rng.choice(differ, a_count, replace=False), rng.choice(same, b_count, replace=False)])
        ws.append(np.concatenate([np.full(a_count, len(differ) / max(a_count, 1)),
                                  np.full(b_count, len(same) / max(b_count, 1))]).astype(np.float32))
        xs.append(x.reshape(-1, 5)[pick])
        as_.append(a.reshape(-1, 3)[pick])
        bs.append(b.reshape(-1, 3)[pick])
        ts.append(target.reshape(-1, 3)[pick].astype(np.float32) / 255)
    x, a, b, target, weight = (mx.array(np.concatenate(v)) for v in (xs, as_, bs, ts, ws))
    weight = weight / mx.mean(weight)
    print(f"{x.shape[0]} training pixels", flush=True)

    def loss(model, x, a, b, target, weight):
        return mx.mean(weight[:, None] * (blend(model, a, b, x) - target) ** 2)

    opt = optim.Adam(learning_rate=optim.cosine_decay(1e-2, steps, 1e-4))
    grad = nn.value_and_grad(model, loss)
    for i in range(1, steps + 1):
        idx = mx.array(rng.integers(0, x.shape[0], 65536))
        value, g = grad(model, x[idx], a[idx], b[idx], target[idx], weight[idx])
        if not np.isfinite(value.item()):
            raise SystemExit(f"non-finite loss at step {i}")
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        if i % 500 == 0:
            print(i, f"loss {value.item():.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="framegen-data-01")
    parser.add_argument("--out", default="framegen-02")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--evaluate-only", action="store_true",
                        help="score and write the parity check from the folder's generator.safetensors")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=args.evaluate_only)
    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)
    all_triplets = triplets(ROOT / args.data)
    # The last quarter of every session is held out.
    held, train = [], []
    by_session = {}
    for s, t in all_triplets:
        by_session.setdefault(s, []).append(t)
    for s, ts in by_session.items():
        ts.sort()
        cut = ts[int(len(ts) * .75)]
        held += [(s, t) for t in ts if t >= cut]
        train += [(s, t) for t in ts if t < cut]
    print(f"{len(train)} training and {len(held)} held-out middle frames", flush=True)
    model = Generator()
    if args.evaluate_only:
        model.load_weights(str(out / "generator.safetensors"))
    else:
        train_model(model, train, rng, args.steps)
        model.save_weights(str(out / "generator.safetensors"))
        export(model, out / "generator.neug")
    # Score with the weights rounded to half, as the GPU holds them.
    model.update(nn.utils.tree_map(lambda v: v.astype(mx.float16).astype(mx.float32), model.parameters()))
    scores, share = score(model, held)
    for name, (full, corner, disoccluded) in scores.items():
        print(f"{name}: PSNR {full:.2f} dB, weapon corner {corner:.2f} dB, disoccluded {disoccluded:.2f} dB")
    print(f"disoccluded pixels: {100 * share:.2f}%")
    # Parity frames for the Metal kernel.
    check = out / "check"
    check.mkdir(exist_ok=args.evaluate_only)
    s, t = held[0]
    prev, nxt, motion, _ = read(s, t)
    a, b, xx, _ = inputs(prev, nxt, motion)
    expected = np.rint(np.clip(np.asarray(blend(model, mx.array(a), mx.array(b), mx.array(xx))), 0, 1) * 255)
    for name, value in (("prev.rgb", prev), ("next.rgb", nxt), ("motion", motion.astype("<f2")),
                        ("expected.rgb", expected.astype(np.uint8))):
        (check / name).write_bytes(value.tobytes())
    (out / "run.json").write_text(json.dumps({"data": args.data, "steps": args.steps, "seed": args.seed,
                                              "train": len(train), "held_out": len(held),
                                              "disoccluded_share": share, "scores": scores}, indent=2) + "\n")


if __name__ == "__main__":
    main()
