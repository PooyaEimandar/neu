"""Fit the network that draws the soft shadow of a standing robot on the floor.

A robot's shadow is the sum of what it hides of the four ceiling banks around
it and of the room's bounced light. One small network reads the pose and the
way to one bank, and gives the first layer of a second one, which runs per
texel of a tile of floor and says how much of that bank a point still sees.
The same pair answers for the bounced light.

    python3 research/arena/train_caster.py local/arena/caster-train-01 local/arena/caster-held-01 local/arena/caster-01

The training folder comes from `neu_metal_tests --ignored caster_records`
(reference preset), and so does the second, robots kept out of the training
and traced with more samples.
"""

import argparse
import glob
import json
import os
import struct
import sys
import zlib

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

TEXELS, REACH, VALUES = 80, 2.0, 9  # caster.metal, caster_test.m
LAMP_HEIGHT = 5.26
# What a unit of a bank's strength and of the probe's bounced light add to
# the traced floor, fitted over the records.
LAMP_SCALE, ROOM_SCALE = 13.75, 0.9
# The pose values kilnPose turns into the stance (fighters.metal), without the
# two that hold the way to the camera.
POSE = [*range(38, 56), 58, 59]
SENSES = len(POSE) + 4  # and the way to the bank, the lamp's height, and one for the room


def fall(d, height):
    """casterFall in caster.metal."""
    t = np.clip((np.abs(d) - np.array([3.95, 4.74])) / np.array([1.05, 1.26]), 0, 1)
    edge = np.prod(1 - t * t * (3 - 2 * t), -1)
    return edge * height ** 2 / (np.sum(d * d, -1) + height ** 2) ** 2


def senses(pose, bank):
    """The network's five inputs of one robot: a row per bank, then the room."""
    s, c = pose[6], pose[7]
    rows = np.zeros((5, SENSES), np.float32)
    rows[:, :len(POSE)] = pose[POSE]
    # Match neu_caster_rows even if a future capture animates the head scan.
    rows[:, POSE.index(54)] = 0
    rows[:4, len(POSE)] = c * bank[:, 0] - s * bank[:, 1]
    rows[:4, len(POSE) + 1] = s * bank[:, 0] + c * bank[:, 1]
    rows[:4, len(POSE) + 2] = LAMP_HEIGHT - pose[19]
    rows[4, len(POSE) + 3] = 1
    return rows


def load(paths):
    grid = ((np.arange(TEXELS) + 0.5) / TEXELS * 2 - 1) * REACH
    world = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    out = {k: [] for k in ("senses", "texel", "truth", "light", "valid", "game", "name")}
    for path in paths:
        with open(path, "rb") as f:
            data = f.read()
        head = np.frombuffer(data, "<f4", 73)
        pose, light = head[:60], head[60:]
        t = np.frombuffer(data, "<f2", offset=292).reshape(-1, VALUES).astype(np.float32)
        valid = t[:, 0] >= 0
        if valid.mean() < 0.3:  # on a ramp
            continue
        bank, height = light[:12].reshape(4, 3), LAMP_HEIGHT - pose[19]
        s, c = pose[6], pose[7]
        share = np.concatenate([t[:, :4], t[:, 4:5] / np.maximum(t[:, 5:6], 1e-6)], 1)
        each = np.stack([LAMP_SCALE * fall(b[:2] - world, height) for b in bank] + [np.full(len(t), ROOM_SCALE * light[12])], 1)
        out["senses"].append(senses(pose, bank))
        out["texel"].append(np.stack([c * world[:, 0] - s * world[:, 1], s * world[:, 0] + c * world[:, 1]], 1))
        out["truth"].append(np.concatenate([np.minimum(share, 1.5), ((t[:, 4] + t[:, 6]) / np.maximum(t[:, 5] + t[:, 7], 1e-6))[:, None]], 1))
        out["light"].append(np.concatenate([each, np.broadcast_to(np.append(bank[:, 2], 1), each.shape)], 1))
        out["valid"].append(valid)
        out["game"].append(t[:, 8])
        out["name"].append(os.path.basename(path)[:-7])
    names = out.pop("name")
    return {k: mx.array(np.stack(v).astype(np.float32)) for k, v in out.items()}, names


def bend(x):
    return mx.maximum(x, x / 16)


def coarse(w, senses):
    """The first layer (robots, 5, 3, FIRST) and the shift of the second."""
    x = (senses - w["mean"]) / w["std"]
    h = bend(x @ w["p1"] + w["b1"])
    h = bend(h @ w["p2"] + w["b2"])
    return h @ w["p3"] + w["b3"]


def shares(w, senses, texel, first):
    """What a robot leaves of each light at its texels (robots, 5, texels)."""
    made = coarse(w, senses)
    turn = made[..., :3 * first].reshape(*made.shape[:2], 3, first)
    at = mx.concatenate([texel, mx.ones((*texel.shape[:2], 1))], -1)
    h = bend(mx.einsum("rtk,rbkf->rbtf", at, turn))
    h = h @ w["q1"] + w["c1"] + made[:, :, None, 3 * first:]
    h = bend(h)
    return mx.sigmoid((h @ w["q2"] + w["c2"])[..., 0])


def total(v, light):
    """The share of all the light a floor point keeps."""
    e = light[..., :5] * light[..., 5:]
    v = mx.moveaxis(v, 1, 2)
    return mx.sum(v * e, -1) / mx.maximum(mx.sum(e, -1), 1e-6)


def score(w, d, first):
    """Mean error of the total share: ours, the game's before, none."""
    ours, game, none, contact = [], [], [], []
    for i in range(0, d["senses"].shape[0], 16):
        b = {k: v[i:i + 16] for k, v in d.items()}
        got = total(shares(w, b["senses"], b["texel"], first), b["light"])
        t, m = np.array(b["truth"][..., 5]), np.array(b["valid"]) > 0
        ours.append(np.abs(np.array(got) - t)[m])
        game.append(np.abs(np.array(b["game"]) - t)[m])
        none.append(np.abs(1 - t)[m])
        contact.append(t[m] < 0.6)
    ours, game, none, contact = map(np.concatenate, (ours, game, none, contact))
    return {"network": round(float(ours.mean()), 4), "today": round(float(game.mean()), 4), "none": round(float(none.mean()), 4),
            "dark": [round(float(e[contact].mean()), 4) for e in (ours, game)]}


def export(out, w, first):
    """Write caster.neuc (neu/render/caster.h). The game has no scales to
    apply to the inputs, and the second layer's constant joins its shift."""
    a = {k: np.array(v, np.float64) for k, v in w.items()}
    second = a["c1"].shape[0]
    a["b1"] -= (a["mean"] / a["std"]) @ a["p1"]
    a["p1"] /= a["std"][:, None]
    a["b3"][3 * first:] += a["c1"]
    body = b"NEUC" + struct.pack("<4I", SENSES, a["b1"].shape[0], first, second)
    for v in (a["p1"], a["b1"], a["p2"], a["b2"], a["p3"], a["b3"], a["q1"], a["q2"], np.append(a["c2"], [0, 0, 0])):
        body += v.astype("<f4").tobytes()
    with open(os.path.join(out, "caster.neuc"), "wb") as f:
        f.write(body + struct.pack("<I", zlib.crc32(body)))


def main():
    # Trace 8,000 training poses and 100 separate poses at higher sample counts.
    # NEU_CASTER_SCENES=8000 python3 tools/neu.py reference neu_metal_tests caster_records --ignored
    # NEU_CASTER_OUT=caster-held-01 NEU_CASTER_FIRST=10000 NEU_CASTER_SCENES=10100 NEU_CASTER_SAMPLES=2048 \
    #     python3 tools/neu.py reference neu_metal_tests caster_records --ignored
    # python3 research/arena/train_caster.py local/arena/caster-train-01 local/arena/caster-held-01 build/caster
    # cp build/caster/caster.neuc assets/arena/
    #
    # Rebuild after copying the weights. caster_shadows_stay_near_the_trace
    # compares fresh poses and caster_views renders close-ups. Mean held-out
    # light error was 0.018 for the network, 0.051 for a projected mesh and
    # 0.055 without a shadow. In dark areas the first two scored 0.10 and 0.29.
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("held", help="robots to score on, traced with more samples")
    ap.add_argument("out")
    ap.add_argument("--first", type=int, default=16)
    ap.add_argument("--second", type=int, default=16)
    ap.add_argument("--coarse", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--robots", type=int, default=128)
    ap.add_argument("--texels", type=int, default=768)
    ap.add_argument("--rate", type=float, default=4e-3)
    ap.add_argument("--scenes", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose a new run directory")
    mx.random.seed(171)
    rng = np.random.default_rng(171)
    held, _ = load(sorted(glob.glob(os.path.join(a.held, "*.caster"))))
    train, _ = load(sorted(glob.glob(os.path.join(a.train, "*.caster")))[:a.scenes or None])
    count = train["senses"].shape[0]
    print(f"train {count} robots, held out {held['senses'].shape[0]}", flush=True)

    f, s, h = a.first, a.second, a.coarse
    x = train["senses"].reshape(-1, SENSES)
    normal = lambda *shape, scale=1.0: mx.array(rng.normal(0, scale, shape).astype(np.float32))
    turns = rng.uniform(0, 2 * np.pi, f)
    start = np.stack([2 * np.cos(turns), 2 * np.sin(turns), rng.uniform(-1.5, 1.5, f)]).reshape(-1)
    fixed = {"mean": mx.mean(x, 0), "std": mx.maximum(mx.std(x, 0), 1e-3)}
    w = {
        "p1": normal(SENSES, h, scale=np.sqrt(2 / SENSES)), "b1": mx.zeros(h),
        "p2": normal(h, h, scale=np.sqrt(2 / h)), "b2": mx.zeros(h),
        "p3": normal(h, 3 * f + s, scale=0.3 / np.sqrt(h)), "b3": mx.array(np.concatenate([start, np.zeros(s)]).astype(np.float32)),
        "q1": normal(f, s, scale=np.sqrt(2 / f)), "c1": mx.zeros(s),
        "q2": normal(s, 1, scale=np.sqrt(1 / s)), "c2": mx.array([1.0]),
    }

    def loss(w, b):
        v = shares(dict(w, **fixed), b["senses"], b["texel"], f)
        e = b["light"][..., :5] * mx.array([1, 1, 1, 1, 1.0])
        e = e / mx.maximum(mx.sum(e, -1, keepdims=True), 1e-6)
        each = mx.sum(e * mx.square(mx.moveaxis(v, 1, 2) - b["truth"][..., :5]), -1)
        both = mx.square(total(v, b["light"]) - b["truth"][..., 5])
        return mx.sum((each + both) * b["valid"]) / mx.sum(b["valid"])

    rate = optim.linear_schedule(a.rate / 50, a.rate, 400)
    if a.steps > 400:
        rate = optim.join_schedules([rate, optim.cosine_decay(a.rate, a.steps - 400, a.rate / 100)], [400])
    opt = optim.Adam(rate)
    grad = mx.value_and_grad(loss)

    @mx.compile
    def pick(rows, texels):
        b = {k: v[rows] for k, v in train.items()}
        return {"senses": b["senses"], **{k: mx.take_along_axis(b[k], texels[..., None], 1) for k in ("texel", "truth", "light")},
                "valid": mx.take_along_axis(b["valid"], texels, 1)}

    log = []
    for i in range(1, a.steps + 1):
        b = pick(mx.random.randint(0, count, (a.robots,)), mx.random.randint(0, TEXELS ** 2, (a.robots, a.texels)))
        value, g = grad(w, b)
        g, _ = optim.clip_grad_norm(g, 0.1)
        w = opt.apply_gradients(g, w)
        mx.eval(w, opt.state, value)
        if i % max(1, a.steps // 6) == 0 or i == a.steps:
            log.append({"step": i, "loss": float(value), "held_out": score(dict(w, **fixed), held, f)})
            print(json.dumps(log[-1]), flush=True)
    os.makedirs(a.out)
    w = dict(w, **fixed)
    export(a.out, w, f)
    print("train", score(w, {k: v[:200] for k, v in train.items()}, f), flush=True)
    mx.save_safetensors(os.path.join(a.out, "caster.safetensors"), w)
    with open(os.path.join(a.out, "run.json"), "w") as out:
        json.dump({"args": vars(a), "log": log}, out, indent=1)


if __name__ == "__main__":
    main()
