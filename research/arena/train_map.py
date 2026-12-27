"""Train the Frontline HDR convolutional renderer and export its Metal weights."""

import argparse
import csv
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

SPLITS = {"train": range(48), "validation": range(48, 56), "test": range(56, 64)}
BATCH = 96


def material_arrays():
    """The game's material arrays, decoded from materials-rgba.neupk into build/materials."""
    neu.run("release", "unpack", "assets/arena/materials/materials-rgba.neupk", "build/materials", stdout=subprocess.DEVNULL)
    return neu.ROOT / "build/materials"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset(root):
    # All crops, ticks and mirrored approaches from one route stay together.
    frames = {name: 0 for name in SPLITS}
    ticks = {i: 0 for ids in SPLITS.values() for i in ids}
    with (root / "ticks.csv").open() as f:
        for row in csv.DictReader(f):
            split, route = row["split"], int(row["route"])
            if route not in SPLITS[split] or ticks[route] + 1 != int(row["tick"]):
                raise ValueError("Invalid route assignment or tick ordering")
            ticks[route] += 1
            frames[split] += int(row["crop_seed"]) != 0
    expected = f"FL04 {sum(frames.values())} 32 12 36"
    if (
        min(ticks.values()) < 1
        or (root / "complete.txt").read_text().strip() != expected
    ):
        raise ValueError("Incomplete map capture")
    data = {}
    for split, n in frames.items():
        path = root / f"{split}.f16"
        a = np.memmap(path, mode="r", dtype="<f2").reshape(n * 32, 12, 12, 36)
        for i in range(0, len(a), 2048):
            chunk = a[i : i + 2048]
            if not np.isfinite(chunk).all() or np.min(chunk[..., 35]) <= 0:
                raise ValueError(f"Invalid sample in {split}")
        data[split] = a
    return data


class MapNet(nn.Module):
    """Per-pixel encoder, eight spatial features and a valid 3x3 RGB decoder."""

    def __init__(self):
        super().__init__()
        self.encode = [nn.Linear(32, 16), nn.Linear(16, 16), nn.Linear(16, 8)]
        self.decode = nn.Conv2d(8, 3, kernel_size=3)

    def __call__(self, x):
        # A linear operator on the last axis is a shared 1x1 convolution.
        for layer in self.encode:
            x = layer(x)
            x = mx.maximum(x, 0.1 * x)
        return self.decode(x)

    def point(self, x):
        """What the player draws on walls: every tap of the decoder sees one pixel."""
        for layer in self.encode:
            x = layer(x)
            x = mx.maximum(x, 0.1 * x)
        return x @ self.decode.weight.sum((1, 2)).T + self.decode.bias


def walls(batch):
    """The pixels that the player may draw with this network.

    Not the polished floor, which has a reflection's distance here, nor the
    gallery's deck: it faces up, and the field holds no light for it.
    """
    dark = mx.max(mx.abs(batch[..., 20:23]), axis=-1, keepdims=True) == 0
    deck = dark & (batch[..., 19:20] > 0.9)
    return (batch[..., 31:32] == 0) & ~deck


def loss(model, batch):
    # A wall's colour under the field's light. The network has to manage without it too.
    given = (mx.random.uniform(shape=(len(batch), 1, 1, 1)) > 0.2) | ~walls(batch)
    x = mx.concatenate([batch[..., :20], batch[..., 20:23] * given, batch[..., 23:32]], -1)
    # Targets are sqrt(linear light), with the one-pixel context border removed.
    batch = batch[:, 1:-1, 1:-1]
    target = mx.sqrt(mx.maximum(batch[..., 32:35], 0))
    delta = model(x) - target
    # The player draws only walls with this network.
    weight = mx.where(walls(batch), 1, 0.1)
    return mx.sum(weight * (delta * delta + 0.047 * mx.abs(delta)) / (target + 0.12)) / (3 * mx.sum(weight))


def display(v):
    v = mx.maximum(v, 0)
    return mx.clip((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0, 1) ** (
        1 / 2.2
    )


def evaluate(model, data):
    # Measure the world alone before upscaling and before compositing the HUD or rigs.
    sums = np.zeros(2)
    for i in range(0, len(data), 512):
        batch = mx.array(data[i : i + 512]).astype(mx.float32)
        estimate = mx.clip(model(batch[..., :32]), 0, 3) ** 2
        delta = display(estimate) - display(batch[:, 1:-1, 1:-1, 32:35])
        sums += np.asarray(mx.stack([mx.sum(mx.abs(delta)), mx.sum(delta * delta)]))
    mae, mse = sums / (len(data) * 100 * 3)
    return {"mae_255": float(mae * 255), "psnr_db": -10 * math.log10(mse), "walls_mae_255": evaluate_walls(model, data)}


def evaluate_walls(model, data):
    # As the player draws them, pixel by pixel.
    total = count = 0
    for i in range(0, len(data), 512):
        batch = mx.array(data[i : i + 512, 1:-1, 1:-1]).astype(mx.float32)
        delta = mx.abs(display(mx.clip(model.point(batch[..., :32]), 0, 3) ** 2) - display(batch[..., 32:35]))
        total += mx.sum(delta * walls(batch)).item()
        count += 3 * mx.sum(walls(batch)).item()
    return 255 * total / count


def export(model):
    payload = bytearray()
    for layer in [*model.encode, model.decode]:
        # MLX convolution weights are OHWI. Flatten in row/column/input order.
        w = np.asarray(layer.weight).reshape(len(layer.bias), -1)
        a = np.vstack((w.T, np.asarray(layer.bias)))
        a = np.pad(a, ((0, 0), (0, -a.shape[1] % 4))).astype("<f2")
        if not np.isfinite(a).all():
            raise ValueError("Non-finite map weights")
        payload.extend(a.tobytes())
    checksum = 2166136261
    for byte in payload:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    return b"NEUM" + struct.pack("<I", checksum) + payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, nargs="?")
    p.add_argument("run", type=Path)
    p.add_argument("--untrained", action="store_true",
                   help="only write a network of the right shape, which the captures load but do not use")
    p.add_argument("--steps", type=int, default=9600)
    p.add_argument("--seed", type=int, default=171)
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    if (args.run / "run.json").exists():
        p.error(f"{args.run} holds a trained network")
    args.run.mkdir(parents=True, exist_ok=True)
    if args.untrained:
        (args.run / "map.neum").write_bytes(export(MapNet()))
        return
    if args.data is None:
        p.error("name the capture to train on")
    data = dataset(args.data)
    mx.random.seed(args.seed)
    model = MapNet()
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    device = mx.device_info()["device_name"]
    train = mx.array(data["train"])
    mx.eval(train)
    print(
        device, params, "random parameters.", len(train), "training patches", flush=True
    )
    optimizer = optim.Adam(0.002)
    gradient = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        ids = mx.random.randint(0, len(train), (BATCH,))
        value, grads = gradient(model, train[ids].astype(mx.float32))
        optimizer.update(model, grads)
        return value

    start = time.monotonic()
    for i in range(1, args.steps + 1):
        if i == int(args.steps * 0.67):
            optimizer.learning_rate = 0.00055
        if i == int(args.steps * 0.90):
            optimizer.learning_rate = 0.00012
        v = step()
        mx.eval(state, v)
        if i == 1 or i % 800 == 0 or i == args.steps:
            print(
                f"{i:5d} loss {v.item():.7f}, {time.monotonic() - start:.1f}s",
                flush=True,
            )
    elapsed = time.monotonic() - start
    model.save_weights(str(args.run / "map.safetensors"))
    packed = export(model)
    validation = evaluate(model, data["validation"])
    if validation["mae_255"] > 10 or not math.isfinite(validation["psnr_db"]):
        raise ValueError(f"Validation failed: {validation}")
    info = {
        "reference": "FL04",
        "seed": args.seed,
        "steps": args.steps,
        "parameters": params,
        "device": device,
        "training_seconds": elapsed,
        "batch_patches": BATCH,
        "routes": {k: list(v) for k, v in SPLITS.items()},
        "patches": {k: len(v) for k, v in data.items()},
        "ticks_sha256": digest(args.data / "ticks.csv"),
        "split_sha256": {k: digest(args.data / f"{k}.f16") for k in SPLITS},
        "weights_sha256": hashlib.sha256(packed).hexdigest(),
        "validation": validation,
        "test": evaluate(model, data["test"]),
    }
    root = Path(__file__).resolve().parents[2]
    shaders = root / "shaders/metal"
    info["lighting"] = {
        "light_bounces": 8,
        "paths_per_pixel": {"train": 256, "validation": 512, "test": 512},
        "shader_sha256": {
            name: digest(shaders / name)
            for name in (
                "frontline_reference.metal", "frontline_map.metal",
                "frontline.metal", "yard_trace.metal", "lcd.metal", "lighting.metal",
                "frontline_materials.metal", "frontline_signs.metal", "frontline_field.metal", "volume.metal", "frontline_lamps.metal", "frontline_ceiling.metal", "frontline_boxes.metal",
                "practice.metal", "map.metal",
            )
        },
        "texture_sha256": {
            name: digest(material_arrays() / name)
            for name in ("albedo_roughness.rgba", "normal_ao_metal.rgba")
        },
    }
    (args.run / "map.neum").write_bytes(packed)
    # Last, as this file marks a trained network.
    (args.run / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Validation", validation, "Test", info["test"], "Metal bytes", len(packed))


if __name__ == "__main__":
    main()
