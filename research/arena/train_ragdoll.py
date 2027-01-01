"""Fit the sweep budget of a fallen robot with MLX.

The benchmark advances each fall with four sweeps and tries two in a copy
of each eligible tick. The graph sees only what is available after the first
two speed sweeps. The same C code aggregates messages in both directions
for training and benchmarking. Learn the weights for each piece and its neighbours
together, then pool over the 14 pieces.

    python3 train.py --only ragdoll
"""

import argparse
import json
import struct
import subprocess
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

PIECES, INPUTS, HIDDEN = 14, 10, 8


class Budget(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(INPUTS, HIDDEN)
        self.readout = nn.Linear(HIDDEN, 1)

    def __call__(self, nodes):
        graph = nn.relu(self.conv(nodes)).max(axis=1)
        return self.readout(graph)[:, 0]


def fit(nodes, error):
    mx.random.seed(42)
    rng = np.random.default_rng(42)
    net = Budget()
    optimizer = optim.Adam(learning_rate=0.005)
    x = mx.array(nodes)
    # Predict whether two sweeps change the motion estimate by over 2 mm.
    y = mx.array(error > 2.0, dtype=mx.float32)

    def loss(model, indices):
        logits = model(x[indices])
        return nn.losses.binary_cross_entropy(logits, y[indices], with_logits=True, reduction="mean")

    value_grad = nn.value_and_grad(net, loss)
    for _ in range(2000):
        indices = mx.array(rng.integers(len(nodes), size=512, dtype=np.int32))
        _, grads = value_grad(net, indices)
        optimizer.update(net, grads)
        mx.eval(net.parameters(), optimizer.state)
    return net


def export(net):
    weights = [net.conv.weight.T, net.conv.bias, net.readout.weight, net.readout.bias]
    body = struct.pack("<4sIII", b"NEUJ", 1, INPUTS, HIDDEN)
    for w in weights:
        a = np.asarray(w, dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError("Invalid graph weights")
        body += a.tobytes()
    return body + struct.pack("<I", zlib.crc32(body))


def train(records, output):
    data = np.fromfile(records, "<f4").reshape(-1, 2 + PIECES * INPUTS)
    if not np.isfinite(data).all() or not len(data):
        raise ValueError("Incomplete fall capture")
    seed, error = data[:, :2].T
    nodes = data[:, 2:].reshape(-1, PIECES, INPUTS)
    training = seed < 1480
    valid = (seed >= 1480) & (seed < 1960)
    test = seed >= 1960
    if not all(mask.any() for mask in (training, valid, test)):
        raise ValueError("Missing training, validation or test falls")
    net = fit(nodes[training], error[training])
    # Aim for at most 1% of short steps over 3 mm on unseen falls. Leave
    # a quarter of that budget in reserve when calibrating the cutoff.
    scores = np.asarray(net(mx.array(nodes)))
    order = np.flatnonzero(valid)[np.argsort(scores[valid])]
    errors = (error[order] > 3.0).cumsum()
    # The runtime uses a strict cutoff, so check each prefix just before
    # the next distinct score. Ties must stay on the same side.
    safe = (np.diff(scores[order]) > 0) & (errors[:-1] <= 0.0075 * np.arange(1, len(order)))
    if not safe.any():
        raise ValueError("No acceptable two-sweep threshold")
    last = np.flatnonzero(safe)[-1]
    cut = 0.5 * (scores[order[last]] + scores[order[last + 1]])
    net.readout.bias = net.readout.bias - float(cut)
    logits = np.asarray(net(mx.array(nodes[test])))
    short = logits < 0
    if not short.any():
        raise ValueError("The network never selects two sweeps")
    # Give each comparison the same number of short ticks. Retrain with
    # the same initial weights and batches but silence the five messages.
    # The comparison models never participate in choosing the cutoff.
    isolated = nodes.copy()
    isolated[:, :, INPUTS // 2:] = 0
    baseline = fit(isolated[training], error[training])
    local_scores = np.asarray(baseline(mx.array(isolated[test])))
    local_steps = np.argsort(local_scores)[:short.sum()]
    motion = nodes[test, :, :2].sum(axis=2).max(axis=1)
    slowest = np.argsort(motion)[:short.sum()]
    held_out = error[test]
    stats = {
        "held_out_falls": len(np.unique(seed[test])),
        "held_out_ticks": len(short),
        "two_sweeps": int(short.sum()),
        "over_3mm": int((held_out[short] > 3.0).sum()),
        "speed_only_mm_p95": float(np.quantile(held_out[slowest], 0.95)),
        "without_messages_mm_p95": float(np.quantile(held_out[local_steps], 0.95)),
        "without_messages_mm_p99": float(np.quantile(held_out[local_steps], 0.99)),
        "error_mm_p95": float(np.quantile(held_out[short], 0.95)),
        "error_mm_p99": float(np.quantile(held_out[short], 0.99)),
        "always_two_mm_p95": float(np.quantile(held_out, 0.95)),
    }
    print(json.dumps(stats, indent=2))
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(stats, indent=2) + "\n")
    check = np.column_stack((data[test, 2:][::32], logits[::32]))
    check.astype("<f4").tofile(output / "check.bin")
    (output / "ragdoll.neuj").write_bytes(export(net))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bench", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        records = Path(folder) / "falls.bin"
        subprocess.run([args.bench, "render.ragdoll-data", records], check=True)
        train(records, args.output)
