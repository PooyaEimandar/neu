"""Fit the integer interpolation gate of Frontline's lighting field."""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

ROOT = neu.ARENA


def samples(rng, image, n):
    """Opposite pairs in a diamond or a square at one of three levels."""
    height, width = image.shape[:2]
    stride = 1 << rng.integers(0, 3, n)
    kind = rng.integers(0, 3, n)
    channel = rng.integers(4, size=n)
    x = (2 * rng.integers(width // (2 * stride)) + (kind != 2)) * stride
    # Draw interior cells without changing their parity at a boundary.
    y = (2 * rng.integers(1, height // (2 * stride) - 1) + (kind != 1)) * stride

    def get(dx, dy):
        p = image[y + dy * stride, (x + dx * stride) % width].astype(np.int32)
        return np.choose(channel, (p[:, 1], p[:, 0]-p[:, 1], p[:, 2]-p[:, 1],
                                   p[:, 3] + 256*p[:, 4]))

    diag = (kind == 0).astype(int)
    a, b = get(-1, -diag), get(1, diag)
    c, d = get(diag, -1), get(-diag, 1)
    mid, other = a+b, c+d
    grad = np.stack([a-b, c-d, mid-other], axis=1)
    bins = np.minimum(15, np.floor(np.log2(np.maximum(np.abs(grad), .5)))+1)
    key = ((channel*2 + (kind != 0))*4096 + bins @ [256, 16, 1]).astype(int)
    return np.stack([key, mid, other, get(0, 0)], axis=1).astype(np.int32)


def features():
    # Each possible combination is evaluated once at export. The Metal
    # decoder uses exactly the same integer gate as the offline encoder.
    key = np.arange(32768)
    return mx.array(np.column_stack([((key >> shift) & 15)/8 - .5 for shift in (8, 4, 0)]
                                    + [key >> 12 & 1] + [key >> 13 == c for c in range(4)]),
                    dtype=mx.float32)


def frontline():
    """Fit on horizontal slices, holding out every fourth elevation at both gates."""
    out = ROOT/"frontline-spatial-04"
    pixels = np.fromfile(out/"teacher.rgba", "u1").reshape(2, 2, 24, 168, 144, 4)
    rng = np.random.default_rng(1301)
    groups = [[], []]
    for y in range(24):
        for layer in pixels[:, :, y].reshape(4, 168, 144, 4):
            # Alpha takes the place of 16-bit depth in the common decoder.
            image = np.pad(layer, ((0, 0), (0, 0), (0, 1)))
            groups[int(y % 4 == 3)].append(samples(rng, image, 16384))
    return np.concatenate(groups[0]), np.concatenate(groups[1]), out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    train, check, out = frontline()
    mx.random.seed(1201)
    net = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
                        nn.Linear(16, 1), nn.Sigmoid())
    opt = optim.Adam(.005)
    x = features()
    rows = mx.array(train)

    def objective(model, batch):
        gate = model(x[batch[:, 0]])[:, 0]
        err = (batch[:, 2] + (batch[:, 1]-batch[:, 2])*gate)*.5 - batch[:, 3]
        return mx.mean(mx.log1p(mx.abs(err)))

    gradient = nn.value_and_grad(net, objective)
    state = [net.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        idx = mx.random.randint(0, len(train), (8192,))
        _, grads = gradient(net, rows[idx])
        opt.update(net, grads)

    for i in range(1800):
        if i == 1500:
            opt.learning_rate = .0005
        step()
        mx.eval(state)
    table = np.clip(np.rint(np.array(net(x))[:, 0]*256), 0, 255).astype("u1")
    key, a, b, target = check.T
    def mae(w):
        return float(np.abs(((a*w + b*(256-w)+256) >> 9)-target).mean())
    stats = dict(train=len(train), check=len(check), uniform_mae=mae(128),
                 learned_mae=mae(table[key].astype(np.int32)))
    print(stats)
    if not stats['learned_mae'] < stats['uniform_mae']:
        raise RuntimeError("Learned decoder did not improve on equal interpolation")
    (out/"training.json").write_text(json.dumps(stats, indent=2)+"\n")
    net.save_weights(str(out/"gate.safetensors"))
    (out/"gate.u8").write_bytes(table.tobytes())


if __name__ == "__main__":
    main()
