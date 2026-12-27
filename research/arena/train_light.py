"""Fit a small linear-light material response model for the full-map Metal experiment."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

# Synthetic surfaces: graphite, ceramic, polymer, slate, concrete, steel, ice, ember.
ALBEDO = np.array(
    [
        [0.085, 0.115, 0.16],
        [0.69, 0.72, 0.74],
        [0.021, 0.027, 0.041],
        [0.048, 0.067, 0.105],
        [0.245, 0.285, 0.34],
        [0.37, 0.43, 0.49],
        [0.015, 0.67, 0.94],
        [1, 0.153, 0.019],
    ],
    dtype=np.float32,
)


def samples(rng, n):
    ids = rng.integers(len(ALBEDO), size=n)
    base = ALBEDO[ids]
    x = rng.random((n, 8), dtype=np.float32)
    x[:, 2:5] **= 3
    x[:, 5] **= 2
    x[:, 6] *= rng.random(n) < 0.19
    x[:, 7] **= 2
    ambient, diffuse, cool, warm, spec, rim, emission, fog = x.T[:, :, None]
    diffuse_light = (
        ambient * [0.20, 0.245, 0.34]
        + diffuse * [0.94, 0.96, 1.0]
        + cool * [0.04, 0.85, 1.5]
        + warm * [1.7, 0.4, 0.075]
    )
    metallic = np.array([0.65, 0.19, 0.18, 0.45, 0.12, 0.86, 0.47, 0.44])[ids, None]
    reflection = (spec * 1.95 + rim * 0.16) * (0.24 + 0.76 * metallic)
    linear = (
        base * diffuse_light + reflection * (0.74 + base * 0.26) + base * emission * 6
    )
    mapped = (linear * (2.51 * linear + 0.03)) / (
        linear * (2.43 * linear + 0.59) + 0.14
    )
    rgb = np.clip(mapped, 0, 1) ** (1 / 2.2)
    rgb = rgb * (1 - 0.28 * fog) + np.array([0.23, 0.31, 0.42]) * 0.28 * fog
    features = np.concatenate([np.eye(8, dtype=np.float32)[ids], x], axis=1)
    return mx.array(features), mx.array(rgb.astype(np.float32))


def main():
    # For a standalone run, give the trainer a new output directory, e.g.
    # python3 research/arena/train_light.py local/arena/frontline-light-01
    # samples() creates both sets from the tone curve, eight materials and eight
    # lighting features. Frontline loads light.neul. Keep light.safetensors for
    # further training and light.json for the seed, test error and file digest.
    # The material, map and temporal weights share a four-byte tag, a little-endian
    # FNV-1a checksum and an FP16 payload. The player checks size and finiteness too.
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=5600)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(83)
    mx.random.seed(83)
    model = nn.Sequential(
        nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3)
    )
    data, target = samples(rng, 262144)
    test, ref = samples(rng, 32768)
    optimizer = optim.Adam(0.003)

    def objective(net, x, y):
        d = net(x) - y
        return mx.mean(d * d + 0.02 * mx.abs(d))

    gradient = nn.value_and_grad(model, objective)
    for step in range(args.steps):
        if step == args.steps * 4 // 5:
            optimizer.learning_rate = 0.00045
        idx = mx.random.randint(0, len(data), (4096,))
        loss, grads = gradient(model, data[idx], target[idx])
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        if step % 1000 == 0:
            print(step, round(loss.item(), 7), flush=True)
    mae = mx.mean(mx.abs(mx.clip(model(test), 0, 1) - ref)).item() * 255
    if not np.isfinite(mae) or mae > 5:
        raise ValueError(f"Material validation failed: {mae}")
    payload = bytearray()
    for layer in model.layers[::2]:
        a = np.vstack([np.asarray(layer.weight).T, np.asarray(layer.bias)])
        a = np.pad(a, [(0, 0), (0, (-a.shape[1]) % 4)])
        payload.extend(a.astype("<f2").tobytes())
    checksum = 2166136261
    for b in payload:
        checksum = ((checksum ^ b) * 16777619) & 0xFFFFFFFF
    packed = b"NEUL" + struct.pack("<I", checksum) + payload
    (args.run / "light.neul").write_bytes(packed)
    model.save_weights(str(args.run / "light.safetensors"))
    info = {
        "seed": 83,
        "steps": args.steps,
        "device": mx.device_info()["device_name"],
        "training_samples": len(data),
        "test_samples": len(test),
        "test_material_rgb_mae": mae,
        "sha256": hashlib.sha256(packed).hexdigest(),
    }
    print(info)
    (args.run / "light.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
