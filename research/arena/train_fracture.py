"""Fit a shared graph filter to peak deflection after successive hits.

Use python3 train.py --only fracture. Each synthetic structure keeps the
damage from previous hits. Springs lose stiffness where their endpoints
are damaged. No graphics capture or external training set is required.
"""

import argparse
import json
import struct
import zlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

INPUTS, HIDDEN = 11, 24
SHAPES = ("case", "lamp", "lcd", "rotor")


def examples(rng, shape, count):
    nodes = 9 if shape == "rotor" else 8
    i = np.arange(nodes)
    if shape == "case":
        edges = np.isin(i[:, None] ^ i, [1, 2, 4])
        anchor = i < 4
    elif shape == "lamp":
        edges = np.abs(i[:, None] - i) == 1
        anchor = (i == 0) | (i == 7)
    elif shape == "rotor":
        # Nine blade roots coupled through the hub, including the wrap.
        edges = np.isin((i[:, None] - i) % nodes, [1, nodes - 1])
        anchor = np.ones(nodes, dtype=bool)
    else:
        # Two rows of four cells. Only the outer corners meet the frame.
        edges = (np.abs(i[:, None] % 4 - i % 4) + np.abs(i[:, None] // 4 - i // 4)) == 1
        anchor = (i % 4 == 0) | (i % 4 == 3)
    degree = edges.sum(1)
    # One row per independent structure. Draw the number of earlier hits
    # first so no two snapshots from a sequence cross the test split.
    previous = rng.integers({"case": 4, "rotor": 2}.get(shape, 8), size=count)
    wear = np.zeros((count, nodes))
    for step in range(previous.max() + 1):
        rows = np.flatnonzero(previous >= step)
        n = len(rows)
        if shape == "case":
            at = rng.random((n, 3))
            face = rng.integers(5, size=n)
            at[np.arange(n), face // 2] = np.where(face == 4, 1, face % 2)
            impulse = np.where((i[:, None] & [1, 2, 4]) != 0, at[:, None, :], 1 - at[:, None, :]).prod(2)
        elif shape == "lamp":
            impulse = np.maximum(0, 1 - np.abs(rng.uniform(0, 7, (n, 1)) - i))
        elif shape == "rotor":
            phase = rng.uniform(0, nodes, (n, 1))
            delta = np.abs((phase - i + 4.5) % nodes - 4.5)
            radius = rng.random((n, 1))
            impulse = np.where(radius < .24, .38, np.maximum(0, 1 - delta) * (.6 + .4 * radius))
        else:
            x, y = rng.random((2, n, 1))
            impulse = np.maximum(0, 1 - np.abs(x * 3 - i % 4)) * np.where(i < 4, 1 - y, y)
        impulse *= rng.uniform(0.45, 1, (n, 1))
        prior = wear[rows]
        # Simulate a damped spring graph. Both clips and internal bonds
        # soften. The node nearest the hit and its neighbours can flex more.
        strength = 1 - 0.75 * prior
        links = edges * np.minimum(strength[:, :, None], strength[:, None, :])
        mount = links.sum(2) + 1.5 * anchor * strength
        speed = impulse.copy()
        travel = np.zeros_like(speed)
        peak = np.zeros_like(speed)
        for _ in range(48):
            pull = np.einsum("bij,bj->bi", links, travel) - travel * mount
            speed = 0.978 * speed + 0.075 * pull
            travel += 0.075 * speed
            peak = np.maximum(peak, np.abs(travel))
        response = np.minimum(1, peak * 1.7)
        if step == 0:
            target = np.empty_like(impulse)
            direct = np.empty_like(impulse)
        last = previous[rows] == step
        target[rows[last]] = response[last]
        direct[rows[last]] = impulse[last]
        # Match the four-bit per-node damage carried between hits in C.
        change = np.rint(15 * np.minimum(1, prior + (1 - prior) * response * 0.68)) / 15
        wear[rows[~last]] = change[~last]

    hops = [direct]
    for _ in range(4):
        hops.append((hops[-1] @ edges) / degree)
    features = np.stack([*hops, np.broadcast_to(anchor, direct.shape),
                         np.broadcast_to((anchor.astype(float) @ edges) / degree, direct.shape),
                         np.full_like(direct, shape in ("lamp", "rotor")),
                         np.full_like(direct, shape in ("lcd", "rotor")),
                         wear, (wear @ edges) / degree], axis=2)
    return features.astype('f'), target.astype('f')


def train(output):
    rng = np.random.default_rng(73)
    mx.random.seed(73)
    data = [examples(rng, shape, 8192) for shape in SHAPES]
    # Split by sequence before flattening variable-size graphs into nodes.
    x = mx.array(np.concatenate([a[:-1024].reshape(-1, INPUTS) for a, _ in data]))
    y = mx.array(np.concatenate([b[:-1024].ravel() for _, b in data]))
    net = nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
    opt = optim.Adam(learning_rate=0.005)

    def loss(model, batch):
        return mx.mean(mx.square(model(x[batch])[..., 0] - y[batch]))

    value_grad = nn.value_and_grad(net, loss)
    for _ in range(6000):
        indices = mx.array(rng.integers(len(x), size=2048, dtype=np.int32))
        _, grads = value_grad(net, indices)
        opt.update(net, grads)
        mx.eval(net.parameters(), opt.state)
    first, _, last = net.layers
    weights = [first.weight.T, first.bias, last.weight, last.bias]
    body = struct.pack("<4sIII", b"NEUF", 3, INPUTS, HIDDEN)
    for weight in weights:
        values = np.asarray(weight, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError("Invalid fracture weights")
        body += values.tobytes()
    stats = {}
    checks = []
    for name, (features, target) in zip(SHAPES, data):
        test = features[-1024:]
        pred = np.clip(np.asarray(net(mx.array(test)))[..., 0], 0, 1)
        error = np.abs(pred - target[-1024:])
        stats[name] = {"mae": float(error.mean()), "p95": float(np.quantile(error, 0.95))}
        checks.append(np.column_stack([np.pad(v, ((0, 0), (0, 9 - v.shape[1])))
                                       for v in (test[::32, :, 0], test[::32, :, 9], pred[::32])]))
    print(json.dumps(stats, indent=2))
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(stats, indent=2) + "\n")
    np.concatenate(checks).astype("<f4").tofile(output / "check.bin")
    (output / "fracture_v3.neuf").write_bytes(body + struct.pack("<I", zlib.crc32(body)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output)
