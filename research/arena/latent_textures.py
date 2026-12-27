"""Learned latent textures for the arena material arrays, against ASTC.

Fits one quantised latent grid per layer at a quarter of the texel
resolution and a small decoder shared by the eight scans, in the style of
neural texture compression: a texel's eight channels (albedo RGB and
roughness, normal XY, AO and metal) are decoded from the bilinear blend of
the four nearest latents plus the texel's offset inside its latent cell.
Prints texel PSNR per channel at level 0, the bits per texel and the
decoder's multiply-adds, for comparison with `pack_textures --eval`.

    python3 research/arena/latent_textures.py [--channels 8 16] [--bits 4] [--steps 4000]
"""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import neu  # noqa: E402
SIZE, LAYERS, CELL = 1024, 8, 4
NAMES = ["albedo R", "albedo G", "albedo B", "roughness", "normal X", "normal Y", "AO", "metal"]


def load():
    folder = ROOT / "build/materials"
    neu.run("release", "unpack", "assets/arena/materials/materials-rgba.neupk", folder, stdout=subprocess.DEVNULL)
    a = np.fromfile(folder / "albedo_roughness.rgba", np.uint8).reshape(LAYERS, SIZE, SIZE, 4)
    # The package holds normals at half the size of the colours.
    half = SIZE // 2
    b = np.fromfile(folder / "normal_ao_metal.rgba", np.uint8).reshape(LAYERS, half, half, 4)
    b = b.repeat(2, axis=1).repeat(2, axis=2)
    return np.concatenate([a, b], -1).astype(np.float32) / 255.0


class Decoder(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.a = nn.Linear(channels + 2, hidden)
        self.b = nn.Linear(hidden, hidden)
        self.c = nn.Linear(hidden, 8)

    def __call__(self, x):
        x = nn.leaky_relu(self.a(x), 0.1)
        x = nn.leaky_relu(self.b(x), 0.1)
        return self.c(x)


def quantise(z, bits):
    # Latents live in [-1, 1]; training sees the rounding through a
    # straight-through estimator.
    levels = 2**bits - 1
    z = mx.clip(z, -1.0, 1.0)
    q = mx.round((z + 1.0) * 0.5 * levels) / levels * 2.0 - 1.0
    return z + mx.stop_gradient(q - z)


def fetch(grid, layer, y, x, bits):
    """Bilinear latents at texel centres (y, x) of `layer`, plus the offset."""
    g = SIZE // CELL
    fy = (y.astype(mx.float32) + 0.5) / CELL - 0.5
    fx = (x.astype(mx.float32) + 0.5) / CELL - 0.5
    y0 = mx.clip(mx.floor(fy), 0, g - 1).astype(mx.int32)
    x0 = mx.clip(mx.floor(fx), 0, g - 1).astype(mx.int32)
    y1 = mx.minimum(y0 + 1, g - 1)
    x1 = mx.minimum(x0 + 1, g - 1)
    wy = mx.clip(fy - y0.astype(mx.float32), 0, 1)[:, None]
    wx = mx.clip(fx - x0.astype(mx.float32), 0, 1)[:, None]
    q = quantise(grid, bits)
    at = lambda yy, xx: q[layer, yy, xx]
    top = at(y0, x0) * (1 - wx) + at(y0, x1) * wx
    bottom = at(y1, x0) * (1 - wx) + at(y1, x1) * wx
    offset = mx.stack([wy[:, 0], wx[:, 0]], -1) * 2 - 1
    return mx.concatenate([top * (1 - wy) + bottom * wy, offset], -1)


def run(texels, channels, bits, hidden, steps, batch, seed):
    mx.random.seed(seed)
    g = SIZE // CELL
    grid = mx.random.normal((LAYERS, g, g, channels)) * 0.1
    decoder = Decoder(channels, hidden)
    target = mx.array(texels)
    params = {"grid": grid, "decoder": decoder.parameters()}

    def loss_fn(p, layer, y, x):
        decoder.update(p["decoder"])
        out = decoder(fetch(p["grid"], layer, y, x, bits))
        return mx.mean((out - target[layer, y, x]) ** 2)

    schedule = optim.cosine_decay(1e-2, steps)
    opt = optim.Adam(learning_rate=schedule)
    step = mx.compile(lambda p, l, y, x: mx.value_and_grad(loss_fn)(p, l, y, x))
    start = time.time()
    for i in range(steps):
        layer = mx.random.randint(0, LAYERS, (batch,))
        y = mx.random.randint(0, SIZE, (batch,))
        x = mx.random.randint(0, SIZE, (batch,))
        loss, grads = step(params, layer, y, x)
        opt.update(params, grads)
        mx.eval(params, opt.state)
    decoder.update(params["decoder"])
    # Every texel of every layer, in rows.
    sq = np.zeros(8)
    for layer in range(LAYERS):
        for row in range(0, SIZE, 64):
            yy, xx = np.meshgrid(np.arange(row, row + 64), np.arange(SIZE), indexing="ij")
            y = mx.array(yy.ravel().astype(np.int32))
            x = mx.array(xx.ravel().astype(np.int32))
            l = mx.full(y.shape, layer, mx.int32)
            out = np.array(mx.clip(decoder(fetch(params["grid"], l, y, x, bits)), 0, 1))
            ref = texels[layer, row : row + 64].reshape(-1, 8)
            sq += (((np.round(out * 255) - np.round(ref * 255)) ** 2).sum(0))
    mse = sq / (LAYERS * SIZE * SIZE)
    psnr = 10 * np.log10(255.0**2 / mse)
    bits_per_texel = channels * bits / (CELL * CELL)
    macs = (channels + 2) * hidden + hidden * hidden + hidden * 8
    weights = (channels + 2 + 1) * hidden + (hidden + 1) * hidden + (hidden + 1) * 8
    print(
        f"latent C={channels} {bits}-bit grid 1/{CELL}: {bits_per_texel:.2f} bits/texel for both maps "
        f"({LAYERS * g * g * channels * bits // 8} B + {weights * 2} B fp16 decoder), "
        f"{macs} MACs/sample, {time.time() - start:.0f} s"
    )
    print("  PSNR " + " ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, psnr)))
    return psnr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=1 << 16)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    texels = load()
    for c in args.channels:
        run(texels, c, args.bits, args.hidden, args.steps, args.batch, args.seed)


if __name__ == "__main__":
    main()
