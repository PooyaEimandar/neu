"""Train NEUU, the learned temporal upscaler and antialiaser, in MLX.

Reads the captures of `neu_metal_tests --ignored capture_super_resolution_data`
(local/arena/upscale-data-02): chunks of consecutive ticks with the native
1080p image and, for each tier, its small image (display RGB and mesh
coverage, half4) and frameMotion's output. One network per tier, named after
its ratio of output to input pixels:
  --ratio 3     Low, 640 x 360      the frame without the weapon
  --ratio 5     Minimum, 384 x 216  the same
  --ratio 3/2   High, 1280 x 720    the world alone, without any mesh
  --ratio 15/8  Medium, 1024 x 576  the same
Writes x3.neuu, x5.neuu, x3-2.neuu or x15-8.neuu plus a parity check for
tests/metal/upscale_test.m.

What the small image leaves out draws over the upscaled one at 1080p. The
whole ratios learn from native frames that show the weapon, so each tick has a
mask of its pixels, which count neither in the loss nor in the score. The
fractional ones learn from the native world alone.

The model mirrors shaders/metal/super_resolution.metal exactly:
  srFeatures  per frame pixel: 3x3 taps, the centre as is and the others
              relative to it, through two leaky layers, and the colour box of
              the taps. RGB and coverage -> 16 -> 16 for a full frame, RGB ->
              8 -> 8 (srFeaturesWorld) for the world alone;
  srResolve   per output pixel: bilinear base + the RGB residual of a linear
              head on the frame pixel under its centre; history reprojected by
              the motion, clamped to the box and blended with a learned trust.
              At num/den each place in a tile of num x num output pixels,
              which den x den frame pixels make, has its own head: its phase.

The loss is the absolute error, half as much of the error in the change from
frame to frame, and detail_loss: fine detail near edges and, below a factor of
2, the strength of texture. The last checkpoint is exported.

    python3 research/arena/temporal_upscale.py --ratio 3
"""
import argparse
import json
import struct
import sys
import time
import zlib
from fractions import Fraction
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

ROOT = neu.ARENA
OUT_W, OUT_H = 1920, 1080
LUMA = mx.array([.24, .64, .12])
# Where the target's high band is stronger than this many levels it is an
# edge, not texture.
EDGE = 8


def leaky(x):
    return mx.maximum(x, .1 * x)


def name_of(ratio):
    return f"x{ratio.numerator}" + (f"-{ratio.denominator}" if ratio.denominator > 1 else "")


def under(size, ratio):
    """The frame pixel under the centre of each of `size` output pixels."""
    n, d = ratio.numerator, ratio.denominator
    return mx.array((2 * np.arange(size) + 1) * d // (2 * n))


class Neuu(nn.Module):
    def __init__(self, ratio):
        super().__init__()
        # neu_upscale_shape() of upscale.h: a full frame, or the world alone.
        channels, hidden = (4, 16) if ratio.denominator == 1 else (3, 8)
        self._ratio, self._channels = ratio, channels
        self.conv = nn.Linear(9 * channels, hidden)
        self.mix = nn.Linear(hidden, hidden)
        phases = ratio.numerator ** 2
        self.head_w = mx.random.normal((phases, hidden, 4)) * .01
        self.head_b = mx.zeros((phases, 4))
        # Disocclusion, clipped distance, motion, bias.
        self.blend = mx.array([-4., -20., -1., 1.5])

    def features(self, frame):
        """frame (B,h,w,4) -> features (B,h,w,hidden), lo, hi (B,h,w,3)."""
        n, h, w, _ = frame.shape
        frame = frame[..., :self._channels]
        p = mx.pad(frame, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="edge")
        taps = [p[:, k // 3:k // 3 + h, k % 3:k % 3 + w, :] for k in range(9)]
        rgb = mx.stack([t[..., :3] for t in taps], axis=0)
        lo, hi = rgb.min(axis=0), rgb.max(axis=0)
        centre = frame[..., :3]
        rel = [t if k == 4 else mx.concatenate([t[..., :3] - centre, t[..., 3:]], -1) for k, t in enumerate(taps)]
        x = mx.concatenate(rel, -1)
        return leaky(self.mix(leaky(self.conv(x)))), lo, hi

    def head(self, feat):
        f = self._ratio.numerator
        up = up_nearest(feat, self._ratio)
        n, h, w, c = up.shape
        tiles = up.reshape(n, h // f, f, w // f, f, c)
        r = mx.einsum("btpuqc,pqcd->btpuqd", tiles, self.head_w.reshape(f, f, c, 4))
        return (r + self.head_b.reshape(f, 1, f, 4)).reshape(n, h, w, 4)


def up_nearest(x, ratio):
    rows, cols = int(x.shape[1] * ratio), int(x.shape[2] * ratio)
    return x[:, under(rows, ratio)][:, :, under(cols, ratio)]


def bilinear_up(image, ratio):
    """srBilinear at output pixel centres: (o + .5) / ratio - .5, edges
    clamped."""
    n, h, w, c = image.shape

    def axis(size):
        u = np.clip((np.arange(int(size * ratio)) + .5) / float(ratio) - .5, 0, size - 1)
        a = np.floor(u).astype(np.int32)
        return a, np.minimum(a + 1, size - 1), (u - a).astype(np.float32)

    ay, by, fy = axis(h)
    ax, bx, fx = axis(w)
    fx = mx.array(fx)[None, None, :, None]
    fy = mx.array(fy)[None, :, None, None]
    rows_a, rows_b = image[:, mx.array(ay)], image[:, mx.array(by)]
    top = rows_a[:, :, mx.array(ax)] * (1 - fx) + rows_a[:, :, mx.array(bx)] * fx
    bottom = rows_b[:, :, mx.array(ax)] * (1 - fx) + rows_b[:, :, mx.array(bx)] * fx
    return top * (1 - fy) + bottom * fy


def sample(prior, at):
    """srBilinear of prior (B,H,W,3) at pixel positions at (B,H,W,2)."""
    n, height, width, _ = prior.shape
    x = mx.clip(at[..., 0], 0, width - 1)
    y = mx.clip(at[..., 1], 0, height - 1)
    x0 = mx.floor(x)
    y0 = mx.floor(y)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0, y0 = x0.astype(mx.int32), y0.astype(mx.int32)
    x1, y1 = mx.minimum(x0 + 1, width - 1), mx.minimum(y0 + 1, height - 1)
    flat = prior.reshape(n, height * width, 3)

    def tap(yy, xx):
        idx = (yy * width + xx).reshape(n, -1, 1)
        return mx.take_along_axis(flat, mx.broadcast_to(idx, (n, idx.shape[1], 3)), axis=1).reshape(prior.shape)

    top = tap(y0, x0) * (1 - fx) + tap(y0, x1) * fx
    bottom = tap(y1, x0) * (1 - fx) + tap(y1, x1) * fx
    return top * (1 - fy) + bottom * fy


def step(model, frame, motion, prior, history):
    """One frame of srFeatures + srResolve. history: (B,) 0/1."""
    f = model._ratio
    feat, lo, hi = model.features(frame)
    r = model.head(feat)
    color = bilinear_up(frame[..., :3], f) + r[..., :3]
    n, height, width, _ = color.shape
    m = up_nearest(motion, f)
    oy, ox = mx.meshgrid(mx.arange(height), mx.arange(width), indexing="ij")
    at = mx.stack([ox + m[..., 0], oy + m[..., 1]], -1)
    valid = ((at[..., 0] >= -.5) & (at[..., 1] >= -.5) & (at[..., 0] <= width - .5) & (at[..., 1] <= height - .5))
    valid = valid & (history[:, None, None] > 0)
    old = sample(prior, at)
    clamped = mx.clip(old, up_nearest(lo, f), up_nearest(hi, f))
    clip = (mx.abs(old - clamped) * LUMA).sum(-1)
    moved = mx.minimum(1., mx.sqrt(m[..., 0] ** 2 + m[..., 1] ** 2) * .125)
    b = model.blend
    logit = r[..., 3] + b[0] * m[..., 2] + b[1] * clip + b[2] * moved + b[3]
    trust = mx.sigmoid(mx.clip(logit, -12, 12))[..., None]
    color = mx.where(valid[..., None], color + (clamped - color) * trust, color)
    return mx.clip(color, 0, 1), at, valid


def high_band(y):
    """What a 3x3 binomial blur takes out of y (B,H,W,1), without a border of
    one pixel."""
    k = mx.array([1., 2., 1.]) / 4
    blur = mx.conv2d(mx.conv2d(y, k.reshape(1, 3, 1, 1)), k.reshape(1, 1, 3, 1))
    return y[:, 1:-1, 1:-1] - blur


def box(x, size=7):
    """The mean of x (B,H,W,1) over size x size, inside the image."""
    k = mx.ones((size,)) / size
    return mx.conv2d(mx.conv2d(x, k.reshape(1, size, 1, 1)), k.reshape(1, 1, size, 1))


def detail_loss(out, target, keep, texture, edges):
    """What an absolute error on colours alone gets wrong: it blurs every
    texture the network cannot place, and lets the rows along an edge differ.
    Near an edge fine detail must match the target's. Elsewhere only its
    strength in each 7x7 must; near an edge that would pay for a false ladder
    of light and dark rows."""
    a = high_band((out * LUMA).sum(-1, keepdims=True))
    b = high_band((target * LUMA).sum(-1, keepdims=True))
    edge = (mx.abs(b) > EDGE / 255).astype(mx.float32)
    keep = keep[:, 1:-1, 1:-1]
    near = (box(mx.pad(edge, ((0, 0), (1, 1), (1, 1), (0, 0))), 3) > 1e-3) * keep
    away = (box(edge) < 1e-3) * (box(keep) > .999)
    return (edges * mean_over(mx.abs(a - b), near) +
            texture * mean_over(mx.abs(box(mx.abs(a)) - box(mx.abs(b))), away))


def mean_over(x, keep):
    """The mean of x (B,H,W,C) where keep (B,H,W,1) is 1."""
    return (x * keep).sum() / mx.maximum(x.shape[-1] * keep.sum(), 1.)


def sequence_loss(model, frames, motions, targets, history, keep, texture, edges):
    """frames (T,B,h,w,4), motions (T,B,h,w,4), targets (T,B,H,W,3) in 0..1,
    keep (T,B,H,W,1): 0 where the target shows the weapon."""
    total = 0.
    prior = mx.zeros(targets.shape[1:])
    prior_target = prior
    for t in range(frames.shape[0]):
        out, at, valid = step(model, frames[t], motions[t], prior, history[t])
        d = out - targets[t]
        total = total + mean_over(mx.abs(d), keep[t]) + detail_loss(out, targets[t], keep[t], texture, edges)
        if t > 0:
            # Flicker: the change from the reprojected previous frame should
            # match the target's own change along the same motion.
            change = out - sample(prior, at)
            truth = targets[t] - sample(prior_target, at)
            # Neither end of the motion may show the weapon.
            before = sample(mx.broadcast_to(keep[t - 1], targets[t].shape), at)[..., :1]
            both = keep[t] * (before > .999)
            total = total + .5 * mean_over(mx.where(valid[..., None], mx.abs(change - truth), 0.), both)
        prior, prior_target = out, targets[t]
    return total / frames.shape[0]


def load_keep(session, ticks, world):
    """(T,H,W) u8: 0 on the pixels of the weapon layer, 1 elsewhere."""
    if world:
        return np.broadcast_to(np.uint8(1), (len(ticks), OUT_H, OUT_W))
    return np.stack([1 - np.unpackbits(np.fromfile(session / f"{t}.weapon", np.uint8), bitorder="little")
                     .reshape(OUT_H, OUT_W) for t in ticks])


def load(data, ratio):
    """Every chunk: frames (T,h,w,4) f16, motions f16, targets (T,H,W,3) u8,
    keep (T,H,W) u8. A fractional ratio upscales the world alone."""
    h, w = int(OUT_H / ratio), int(OUT_W / ratio)
    name, world = name_of(ratio), ratio.denominator > 1
    target = "world" if world else "rgb"
    chunks = []
    for session in sorted(p for p in data.iterdir() if p.is_dir()):
        rows = [list(map(int, line.split())) for line in (session / "index.txt").read_text().split("\n") if line]
        by_chunk = {}
        for t, chunk, *_ in rows:
            by_chunk.setdefault(chunk, []).append(t)
        for chunk, ticks in sorted(by_chunk.items()):
            frames = np.stack([np.fromfile(session / f"{t}.{name}.frame", np.float16).reshape(h, w, 4)
                               for t in ticks])
            motions = np.stack([np.fromfile(session / f"{t}.{name}.motion", np.float16).reshape(h, w, 4)
                                for t in ticks])
            targets = np.stack([np.fromfile(session / f"{t}.{target}", np.uint8).reshape(OUT_H, OUT_W, 3)
                                for t in ticks])
            chunks.append({"session": session.name, "chunk": chunk, "ticks": ticks,
                           "frames": frames, "motions": motions, "targets": targets,
                           "keep": load_keep(session, ticks, world)})
    return chunks


def batch(chunks, rng, ratio, size, length, crop):
    """Random crops of `crop` output pixels, whole tiles of num, over `length`
    consecutive frames. The first frame starts without history."""
    n, d = ratio.numerator, ratio.denominator
    tiles, c = crop // n, crop // n * d
    frames, motions, targets, keep = [], [], [], []
    for _ in range(size):
        ch = chunks[rng.integers(len(chunks))]
        t0 = rng.integers(len(ch["ticks"]) - length + 1)
        row = rng.integers(OUT_H // n - tiles + 1)
        col = rng.integers(OUT_W // n - tiles + 1)
        y, x, top, left = row * d, col * d, row * n, col * n
        frames.append(ch["frames"][t0:t0 + length, y:y + c, x:x + c])
        motions.append(ch["motions"][t0:t0 + length, y:y + c, x:x + c])
        targets.append(ch["targets"][t0:t0 + length, top:top + crop, left:left + crop])
        keep.append(ch["keep"][t0:t0 + length, top:top + crop, left:left + crop, None])
    frames = mx.array(np.stack(frames, 1).astype(np.float32))
    motions = mx.array(np.stack(motions, 1).astype(np.float32))
    targets = mx.array(np.stack(targets, 1).astype(np.float32) / 255)
    history = mx.array(np.array([[0] * size] + [[1] * size] * (length - 1), np.float32))
    return frames, motions, targets, history, mx.array(np.stack(keep, 1).astype(np.float32))


def weights(model):
    parts = [np.asarray(model.conv.weight).T.ravel(), np.asarray(model.conv.bias),
             np.asarray(model.mix.weight).T.ravel(), np.asarray(model.mix.bias)]
    for p in range(model.head_b.shape[0]):
        parts += [np.asarray(model.head_w[p]).ravel(), np.asarray(model.head_b[p])]
    parts.append(np.asarray(model.blend))
    return np.concatenate(parts).astype("<f4")


def export(model, path):
    data = weights(model)
    if not np.isfinite(data).all() or np.abs(data).max() > 65504:
        raise ValueError("weights out of half range")
    body = struct.pack("<HH", model._ratio.numerator, model._ratio.denominator) + data.tobytes()
    path.write_bytes(b"NEUU" + struct.pack("<I", zlib.crc32(body)) + body)


def to_half(model):
    """The model with every weight rounded to half, as the GPU holds it."""
    params = model.parameters()

    def round16(tree):
        if isinstance(tree, dict):
            return {k: round16(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [round16(v) for v in tree]
        return tree.astype(mx.float16).astype(mx.float32)

    model.update(round16(params))
    return model


def parity(model, chunk, out, frames=4):
    """Full frames through the half-rounded model, for upscale_test."""
    out.mkdir()
    h, w = chunk["frames"].shape[1:3]
    (out / "shape").write_bytes(struct.pack("<HHH", w, h, frames))
    prior = mx.zeros((1, OUT_H, OUT_W, 3))
    for t in range(frames):
        fr, mo = chunk["frames"][t], chunk["motions"][t]
        (out / f"{t}.frame").write_bytes(fr.astype("<f2").tobytes())
        (out / f"{t}.motion").write_bytes(mo.astype("<f2").tobytes())
        color, _, _ = step(model, mx.array(fr[None].astype(np.float32)), mx.array(mo[None].astype(np.float32)),
                           prior, mx.array([1. if t > 0 else 0.]))
        mx.eval(color)
        (out / f"{t}.rgb").write_bytes(np.rint(np.asarray(color[0]) * 255).astype(np.uint8).tobytes())
        prior = color


def evaluate(model, chunks):
    """Over whole held-out chunks without the weapon's pixels, recurrent from
    their first frame: PSNR; the strength of fine texture as a fraction of
    the target's; and its correlation with it. Edges do not count as
    texture."""
    se, n = 0., 0
    aa, bb, ab = 0., 0., 0.
    for ch in chunks:
        prior = mx.zeros((1, OUT_H, OUT_W, 3))
        for t in range(len(ch["ticks"])):
            color, _, _ = step(model, mx.array(ch["frames"][t][None].astype(np.float32)),
                               mx.array(ch["motions"][t][None].astype(np.float32)), prior,
                               mx.array([1. if t > 0 else 0.]))
            q = mx.round(color * 255)
            keep = mx.array(ch["keep"][t][None, ..., None].astype(np.float32))
            se += float(mx.sum((q - mx.array(ch["targets"][t][None].astype(np.float32))) ** 2 * keep))
            n += 3 * int(ch["keep"][t].sum())
            a = high_band((mx.array(ch["targets"][t][None].astype(np.float32)) * LUMA).sum(-1, keepdims=True))
            b = high_band((q * LUMA).sum(-1, keepdims=True))
            texture = (mx.abs(a) <= EDGE) * keep[:, 1:-1, 1:-1]
            aa += float((a * a * texture).sum())
            bb += float((b * b * texture).sum())
            ab += float((a * b * texture).sum())
            prior = color
    return 10 * np.log10(255 ** 2 / (se / n)), (bb / aa) ** .5, ab / (aa * bb) ** .5


def main():
    # Capture four scripted 3v3 matches per neural mode with the lighting models
    # installed. Use a fresh local/arena/upscale-data-02 (384 frames, about 15 GB).
    # Keep MLX_MAX_OPS_PER_BUFFER unset. A value of 8 produced incorrect results.
    # Train each ratio once in upscale-02 and compare Metal with MLX.
    # python3 tools/neu.py release neu_metal_tests capture_super_resolution_data --ignored
    # python3 research/arena/temporal_upscale.py --ratio 3/2
    # python3 research/arena/temporal_upscale.py --ratio 15/8
    # python3 research/arena/temporal_upscale.py --ratio 3 --steps 4000
    # python3 research/arena/temporal_upscale.py --ratio 5 --steps 4000
    # python3 tools/neu.py release neu_metal_tests upscaler_matches_mlx compare_upscalers \
    #     upscaler_pan_stability --ignored
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratio", type=Fraction, choices=[Fraction(r) for r in ("3", "5", "3/2", "15/8")],
                        required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--data", default="upscale-data-02")
    parser.add_argument("--out", default="upscale-02")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--crop", type=int, default=240)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--texture", type=float, help="weight of the strength of texture in the loss")
    parser.add_argument("--edges", type=float, default=1., help="weight of the detail near edges in the loss")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    ratio, name = args.ratio, name_of(args.ratio)
    # A frame 3 or 5 times smaller says too little about the texture: asked
    # for its strength, the network makes one up, and every score drops.
    texture = args.texture if args.texture is not None else 5. if ratio < 2 else 0.
    if args.crop % ratio.numerator:
        parser.error(f"--crop must be a multiple of {ratio.numerator}")
    target = out / f"{name}.neuu"
    if target.exists():
        raise FileExistsError(f"{target} exists; train into a fresh folder")
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    chunks = load(ROOT / args.data, ratio)
    # The last chunk of every session is held out.
    last = {}
    for ch in chunks:
        last[ch["session"]] = max(last.get(ch["session"], 0), ch["chunk"])
    held = [ch for ch in chunks if ch["chunk"] == last[ch["session"]]]
    train = [ch for ch in chunks if ch["chunk"] != last[ch["session"]]]
    moving = np.concatenate([np.abs(ch["motions"][..., :2].astype(np.float32)).reshape(-1, 2) for ch in train])
    print(f"{len(train)} training chunks, {len(held)} held out; motion p50 {np.median(moving):.2f} "
          f"p99 {np.percentile(moving, 99):.1f} output px", flush=True)

    model = Neuu(ratio)
    schedule = optim.cosine_decay(2e-3, args.steps, 5e-5)
    opt = optim.Adam(learning_rate=schedule)
    grad = nn.value_and_grad(model, partial(sequence_loss, texture=texture, edges=args.edges))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(frames, motions, targets, history, keep):
        loss, g = grad(model, frames, motions, targets, history, keep)
        # One bad step late in a cosine schedule once turned every weight
        # into NaN; bound the step instead.
        g, _ = optim.clip_grad_norm(g, 0.5)
        opt.update(model, g)
        return loss

    bilinear = Neuu(ratio)
    bilinear.update({"conv": {"weight": mx.zeros_like(bilinear.conv.weight)}, "head_w": mx.zeros_like(bilinear.head_w),
                     "blend": mx.array([0., 0., 0., -12.])})
    print("held out, bilinear: PSNR {:.2f} dB, detail {:.3f}, match {:.3f}".format(*evaluate(bilinear, held)),
          flush=True)
    start = time.monotonic()
    final = None
    log = []
    for i in range(1, args.steps + 1):
        loss = update(*batch(train, rng, ratio, args.batch, args.length, args.crop))
        mx.eval(loss, state)
        if not np.isfinite(loss.item()):
            print(f"non-finite loss at step {i}: stopping with the last checkpoint", flush=True)
            break
        if i % 100 == 0:
            print(i, f"loss {loss.item():.5f}", f"{time.monotonic() - start:.0f} s", flush=True)
        if i % 1000 == 0 or i == args.steps:
            score, strength, match = evaluate(model, held)
            log.append({"step": i, "held_out_psnr": score, "detail": strength, "match": match})
            print(i, f"held out: PSNR {score:.2f} dB, detail {strength:.3f}, match {match:.3f}", flush=True)
            if np.isfinite(score):
                final = log[-1]
                model.save_weights(str(out / f"{name}.safetensors"))
    if final is None:
        # The folder may hold the weights of an earlier run.
        raise SystemExit("This run saved no checkpoint, so there is nothing to export")
    model.load_weights(str(out / f"{name}.safetensors"))
    export(model, target)
    to_half(model)
    parity(model, held[0], out / f"{name}-check")
    (out / f"{name}-run.json").write_text(json.dumps(
        {"ratio": str(ratio), "steps": args.steps, "batch": args.batch, "length": args.length, "crop": args.crop,
         "seed": args.seed, "data": args.data, "texture": texture, "edges": args.edges, "held_out": final, "log": log},
        indent=2) + "\n")
    print(f"wrote {target}, held-out PSNR {final['held_out_psnr']:.2f} dB")


if __name__ == "__main__":
    main()
