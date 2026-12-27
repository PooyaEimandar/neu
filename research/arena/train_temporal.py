"""Train or verify the Frontline temporal or scene-memory gate against four-ray references."""

import argparse
import json
import struct
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

from train_map import digest, display, neu

DATA = neu.ARENA / "temporal-01"
MODEL = neu.ROOT / "assets/arena/frontline.neut"
MAGIC = b"NEUT"
BASE, RESULT = "spatial", "temporal"
ROUTES = {"train": 8, "validation": 2, "test": 4}
TICKS, SAMPLES = 16, 14400


def read(split):
    data = np.fromfile(DATA / (split + ".f16"), dtype="<f2").reshape(-1, 24)
    if len(data) != ROUTES[split] * TICKS * SAMPLES or not np.isfinite(data).all():
        raise ValueError(f"Incomplete or invalid {split} capture")
    if not np.array_equal(data[:, 11], data[:, 23]) or np.any(data[:, 11] <= 0):
        raise ValueError("Temporal rendering changed world depth")
    return mx.array(data)


class HistoryGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(8, 8)
        self.out = nn.Linear(8, 1)

    def __call__(self, batch):
        x = self.hidden(batch[:, :8])
        trust = mx.sigmoid(self.out(mx.maximum(x, 0.1 * x)))
        return blend(batch, trust)


def blend(batch, trust):
    current = batch[:, 8:11]
    history = batch[:, 12:15]
    limit = batch[:, 15:16]
    return current + limit * trust * (history - current)


def loss(model, batch):
    # Match the game's tone curve. Extra weight on large errors helps narrow
    # bright fixtures and reflections without letting them dominate the fit.
    delta = display(model(batch)) - display(batch[:, 16:19])
    return mx.mean(mx.abs(delta) + 1.5 * delta * delta)


def export(model):
    values = []
    for layer in (model.hidden, model.out):
        values.extend([np.asarray(layer.weight).T.ravel(), np.asarray(layer.bias)])
    weights = np.concatenate(values).astype("<f2")
    if weights.size != 81 or not np.isfinite(weights).all():
        raise ValueError("Invalid temporal weights")
    payload = weights.tobytes()
    checksum = 2166136261
    for b in payload:
        checksum = ((checksum ^ b) * 16777619) & 0xFFFFFFFF
    return MAGIC + struct.pack("<I", checksum) + payload


def fit():
    # The 8 → 8 → 1 gates learn how much of the previous frame or a recalled view
    # to keep. Each target averages four offset rays, so train the map CNN first.
    # Capture and fit both gates from the project root. Copy the best validation
    # weights into the embedded assets and rebuild the player.
    # NEU_TEMPORAL_TRAIN=1 python3 tools/neu.py reference neu_metal_tests temporal_routes --ignored
    # python3 research/arena/train_temporal.py
    # cp local/arena/temporal-01/frontline.neut assets/arena/frontline.neut
    #
    # NEU_MEMORY_TRAIN=1 python3 tools/neu.py reference neu_metal_tests memory_routes --ignored
    # python3 research/arena/train_temporal.py --memory
    # cp local/arena/memory-01/frontline.neur assets/arena/frontline.neur
    #
    # Check the embedded gates on held-out routes with
    # python3 tools/neu.py reference neu_metal_tests temporal_routes --ignored
    # python3 research/arena/train_temporal.py --verify
    # python3 tools/neu.py reference neu_metal_tests memory_routes volume_turn_revisit_and_occlusion \
    #     memory_shared_cameras_and_damage --ignored
    # python3 research/arena/train_temporal.py --memory --verify
    mx.random.seed(617)
    model = HistoryGate()
    train = read("train")
    if RESULT == "memory":
        # Masked pixels cannot train the gate. Keep them in the validation
        # and test sets to measure the change across the whole scene.
        rows = np.asarray(train)
        train = mx.array(rows[rows[:, 15] > 0])
        if len(train) == 0:
            raise ValueError("No eligible memory samples")
    valid = read("validation").astype(mx.float32)
    mx.eval(train, valid)
    optimizer = optim.Adam(0.006)
    gradient = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        ids = mx.random.randint(0, len(train), (4096,))
        value, grads = gradient(model, train[ids].astype(mx.float32))
        optimizer.update(model, grads)
        return value

    best = float("inf")
    for i in range(1, 4001):
        if i == 3200:
            optimizer.learning_rate = 0.001
        value = step()
        mx.eval(state, value)
        if i % 400 == 0:
            score = loss(model, valid).item()
            print(f"Step {i:4d}  validation loss {score:.7f}", flush=True)
            if score < best:
                best = score
                model.save_weights(str(DATA / f"{RESULT}.safetensors"))
                (DATA / MODEL.name).write_bytes(export(model))
    print(f"Output {DATA / MODEL.name}")


def evaluate():
    model = HistoryGate()
    # A fresh checkout can evaluate the bundled FP16 network without the
    # local training checkpoint. Repack to validate layout and checksum.
    artifact = MODEL.read_bytes()
    weights = mx.array(np.frombuffer(artifact[8:], dtype="<f2").astype(np.float32))
    if weights.size != 81:
        raise ValueError("Unexpected temporal model dimensions")
    model.hidden.weight = weights[:64].reshape(8, 8).T
    model.hidden.bias = weights[64:72]
    model.out.weight = weights[72:80].reshape(1, 8)
    model.out.bias = weights[80:]
    if artifact != export(model):
        raise ValueError("Invalid temporal model")
    batch = read("test").astype(mx.float32)
    target = display(batch[:, 16:19])
    resolved = display(batch[:, 20:23])
    error = mx.mean(mx.abs(display(model(batch)) - resolved)).item() * 255
    if error >= 0.05:
        raise ValueError(f"MLX and live Metal differ by {error:.4f}/255")
    results = {"checkpoint": digest(MODEL), "metal_mlx_mae_255": error}
    for name, rgb in (
        (BASE, display(batch[:, 8:11])),
        ("fixed_same_history", display(blend(batch, 0.5))),
        (RESULT, resolved),
    ):
        diff = (255 * (rgb - target)).reshape(ROUTES["test"], TICKS, SAMPLES, 3)
        # Test frames use a fixed grid. Never take a delta between routes.
        results[name] = {
            "return_mae_255": mx.mean(mx.abs(diff[:, 0])).item(),
            "mae_255": mx.mean(mx.abs(diff)).item(),
            "rmse_255": mx.sqrt(mx.mean(diff * diff)).item(),
            "delta_mae_255": mx.mean(mx.abs(diff[:, 1:] - diff[:, :-1])).item(),
            "route_mae_255": mx.mean(mx.abs(diff), axis=(1, 2, 3)).tolist(),
        }
    print(json.dumps(results, indent=2))
    for key in ("mae_255", "rmse_255", "delta_mae_255"):
        if results[RESULT][key] >= results[BASE][key]:
            raise ValueError(f"No improvement in {key}")
    (DATA / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--memory", action="store_true", help="Use non-adjacent Frontline revisits")
    args = parser.parse_args()
    if args.memory:
        DATA = neu.ARENA / "memory-01"
        MODEL = neu.ROOT / "assets/arena/frontline.neur"
        MAGIC = b"NEUR"
        BASE, RESULT = "temporal", "memory"
    print(mx.device_info()["device_name"], flush=True)
    if args.verify:
        evaluate()
    else:
        fit()
