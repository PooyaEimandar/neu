"""Train the network that moves the robots.

The rules in src/neu/render/fighter.c turn a body's displacement into a walk or
a run: feet on arcs, a hip height, a lean. They know nothing of weight: feet
slide when a robot stops or turns, and the body does not answer to a start.
This trains a small recurrent network that corrects those rules once per tick.
No motion capture is involved. The network drives the same rig through
differentiable kinematics, over random play, and is graded on mechanics:

    slip      a loaded foot must not move over the floor
    balance   the centre of pressure must lie under the feet
    ground    outside a run's flight, a foot carries the body
    effort    the joints must not jerk
    spin      the swinging legs' angular momentum is answered by the torso
    width     the feet do not cross

    knees     the legs do not crouch more than the rules' do

and on staying near the rules: closely in a steady stride, which they get
right, and loosely around starts, stops and turns. A body's place, its yaw and its hits are the
simulation's; only the drawn pose changes.

    python3 research/arena/train_gait.py local/arena/gait-01

Writes gait.neuw (copy it to assets/arena), check.bin for
`neu_render_tests --ignored gait_matches_mlx`, the float weights, and run.json
with the scores of the rules alone and of the network on held-out play.
"""

import argparse
import json
import os
import struct
import sys
import time
import zlib

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

# fighter.h and fighter.c
CYCLE, RUN_CYCLE, ANKLE, THIGH, SHIN = 1.40, 2.64, 0.124, 0.432, 0.424
STEP, HZ = 0.09, 60.0
HALF_HIPS = 0.116
INPUTS, HIDDEN, OUTPUTS = 31, 32, 13
# Left foot x, lift, z; right foot x, lift, z; hip height; lean; twist with
# the gait; turn; sway; roll; pace of the cycle.
LIMIT = np.array([0.10, 0.10, 0.24, 0.10, 0.10, 0.24, 0.06, 1.0, 1.0, 1.0, 1.2, 0.14, 0.35], np.float32)
RATE = 0.6  # of the way to the network's answer per tick
TAU = 2 * np.pi


def play(rng, count, ticks):
    """Displacement in the world (m) and yaw (radians) per tick, as players
    and bots move: eight directions, walk or run, stops, slides along cover."""
    move = np.zeros((count, ticks, 2), np.float32)
    yaw = np.zeros((count, ticks), np.float32)
    aim = np.zeros((count, ticks), np.float32)
    for i in range(count):
        t, facing, rate = 0, rng.uniform(-np.pi, np.pi), 0.0
        tracking = rng.random() < 0.4
        while t < ticks:
            n = int(rng.integers(8, 110))
            stop = rng.random() < 0.3
            way = rng.choice(8, p=[0.34, 0.1, 0.12, 0.05, 0.08, 0.05, 0.12, 0.14]) * np.pi / 4
            speed = 0.0 if stop else STEP * (0.5 if rng.random() < 0.35 else 1.0)
            slide = rng.random() < 0.12
            goal = 0.0 if rng.random() < 0.45 else rng.normal(0, 0.022) * (3 if rng.random() < 0.15 else 1)
            if rng.random() < 0.3:
                tracking = not tracking
            for _ in range(min(n, ticks - t)):
                rate += (goal - rate) * 0.3
                facing += rate
                d = np.array([np.sin(facing + way), np.cos(facing + way)]) * speed
                if slide:
                    d[0] = 0.0
                move[i, t], yaw[i, t], aim[i, t] = d, facing, tracking
                t += 1
    return mx.array(move), mx.array(yaw), mx.array(aim)


def clamp(x, lo, hi):
    return mx.minimum(mx.maximum(x, lo), hi)


def feet_of(s, side):
    """place_foot()."""
    phase = s["phase"] + (0.5 if side > 0 else 0.0)
    phase = phase - mx.floor(phase)
    run, moving = s["run"], s["moving"]
    cycle = CYCLE + (RUN_CYCLE - CYCLE) * run
    stance = 0.5 - 0.21 * run
    swing = clamp((phase - stance) / (1 - stance), 0.0, 1.0)
    reach = cycle * stance * 0.5
    t = swing
    z = mx.where(phase <= stance, reach - cycle * phase,
                 reach * (2 * t * t * (3 - 2 * t) - 1) - cycle * (1 - stance) * t * (1 - t) * (1 - 2 * t) * run)
    arch = mx.maximum(mx.sin(np.pi * swing), 0)
    walk = 0.111 * arch * arch
    flight = arch * (0.236 + 0.105 * mx.sin(TAU * swing))
    lift = moving * (walk + (flight - walk) * run) + 0.062 * arch * arch * mx.abs(s["turn"]) * (1 - moving)
    rest = side * (0.074 + s["turn"] * 0.055)
    forward = rest * (1 - moving) + z * moving * s["forward"]
    lean = (z * s["lateral"] + 0.10 * side * mx.abs(s["lateral"])) * moving
    return side * clamp(side * lean, -0.033, 0.36), lift, forward


def start(count):
    zero = mx.zeros((count,))
    keys = ("phase", "moving", "run", "lateral", "turn", "aim", "vx", "vz", "wx", "wz", "slow")
    s = {k: zero for k in keys}
    s["forward"] = mx.ones((count,))
    s["out"] = mx.zeros((count, OUTPUTS))
    return s


def tick(w, s, move, yaw, last_yaw, aim):
    """neu_fighters_advance() and neu_fighters_write(), with the network unless w is None."""
    s = dict(s)
    dx, dz = move[:, 0], move[:, 1]
    distance = mx.sqrt(dx * dx + dz * dz + 1e-12)
    going = (distance > 1e-4).astype(mx.float32)
    speed = distance * HZ * going
    sn, cs = mx.sin(yaw), mx.cos(yaw)
    side, ahead = dx * cs - dz * sn, dz * cs + dx * sn
    blend = mx.where(s["moving"] < 0.01, 1.0, 0.42)
    s["lateral"] = s["lateral"] + going * (side / distance - s["lateral"]) * blend
    s["forward"] = s["forward"] + going * (ahead / distance - s["forward"]) * blend
    target = going * clamp((speed - 2.85) / 2.25, 0.0, 1.0)
    s["run"] = s["run"] + clamp(target - s["run"], -0.125, 0.125)
    turn = yaw - last_yaw
    steering = clamp(turn / np.radians(4.2), -1.0, 1.0)
    s["turn"] = s["turn"] + (steering - s["turn"]) * 0.29
    cycle = CYCLE + (RUN_CYCLE - CYCLE) * s["run"]
    travel = going * distance + (1 - going) * mx.abs(steering) * 0.012
    s["phase"] = s["phase"] + travel / cycle * (1 + s["out"][:, 12])
    s["phase"] = s["phase"] - mx.floor(s["phase"])
    s["moving"] = s["moving"] + clamp(going - s["moving"], -0.125, 0.125)
    s["aim"] = s["aim"] + clamp(aim - s["aim"], -0.09, 0.09)
    vx, vz = side / STEP * going, ahead / STEP * going
    s["vx"], s["vz"] = s["vx"] + (vx - s["vx"]) * 0.25, s["vz"] + (vz - s["vz"]) * 0.25
    s["wx"], s["wz"] = s["wx"] + (vx - s["wx"]) * 0.08, s["wz"] + (vz - s["wz"]) * 0.08
    s["slow"] = s["slow"] + (steering - s["slow"]) * 0.08
    if w is not None:
        a = TAU * s["phase"]
        x = mx.stack([mx.sin(a), mx.cos(a), mx.sin(2 * a), mx.cos(2 * a), s["moving"], s["run"], s["lateral"],
                      s["forward"], s["turn"], s["aim"], vx, vz, s["vx"], s["vz"], s["wx"], s["wz"], steering,
                      s["slow"]], 1)
        x = mx.concatenate([x, s["out"] / mx.array(LIMIT)], 1)
        h = mx.maximum(x @ w["first"] + w["first_bias"], 0)
        h = mx.maximum(h @ w["mix"] + w["mix_bias"], 0)
        y = h @ w["last"] + w["last_bias"]
        goal = y / (1 + mx.abs(y)) * mx.array(LIMIT)
        s["out"] = s["out"] + RATE * (goal - s["out"])
    return s


def pose(s):
    """What write() gives the shader, corrections included."""
    o = s["out"]
    a = TAU * s["phase"]
    run, moving = s["run"], s["moving"]
    lx, ll, lz = feet_of(s, -1.0)
    rx, rl, rz = feet_of(s, 1.0)
    lx, rx = lx + o[:, 0], rx + o[:, 3]
    ll, rl = mx.maximum(ll + o[:, 1], 0), mx.maximum(rl + o[:, 4], 0)
    lz, rz = lz + o[:, 2], rz + o[:, 5]
    walk = 0.926 - 0.018 * moving * mx.cos(2 * a)
    fast = 0.888 - 0.044 * mx.cos((s["phase"] - 0.145) * 2 * TAU)
    hip = walk + (fast - walk) * run - 0.022 * s["aim"] + o[:, 6]
    for x, l, z in ((lx, ll, lz), (rx, rl, rz)):
        limit = mx.sqrt(mx.maximum((THIGH + SHIN - 0.001) ** 2 - x * x - z * z, 1e-4))
        hip = mx.minimum(hip, ANKLE + l + limit)
    return {"left": (lx, ll, lz), "right": (rx, rl, rz), "hip": hip,
            "lean": run * s["forward"] + o[:, 7], "gait": moving * mx.cos(a) + o[:, 8], "turn": s["turn"] + o[:, 9],
            "sway": moving * mx.sin(a) + o[:, 10], "roll": o[:, 11]}


def body(p, s):
    """Mass centres in the body's frame: (mass, x, y, z), the joint angles,
    and the torso's yaw."""
    drop = p["hip"] - 0.98
    parts = [(0.14, mx.zeros_like(drop), 1.0 + drop, mx.zeros_like(drop))]
    low = 1 - s["aim"]
    tilt = 0.038 + 0.056 * s["aim"] + 0.18 * p["lean"] * low
    for mass, y, z in ((0.33, 1.30, 0.0), (0.08, 1.72, 0.02), (0.17, 1.30, 0.22)):
        up = y - 1.03
        parts.append((mass, 0.024 * p["sway"] + up * mx.sin(p["roll"]), 1.03 + up * mx.cos(tilt) + drop,
                      z + up * mx.sin(tilt)))
    angles = [tilt, p["roll"]]
    for side, (x, l, z) in ((-1.0, p["left"]), (1.0, p["right"])):
        down = mx.sqrt(mx.square(p["hip"] - ANKLE - l) + x * x)
        d = mx.sqrt(down * down + z * z)
        along = (d * d + THIGH * THIGH - SHIN * SHIN) / (2 * d)
        bend = mx.sqrt(mx.maximum(THIGH * THIGH - along * along, 1e-6))
        reach = mx.arctan2(z, down)
        upper, lower = reach + mx.arctan2(bend, along), reach - mx.arctan2(bend, d - along)
        kx = x / down
        knee = (THIGH * mx.cos(upper), THIGH * mx.sin(upper))
        base = side * HALF_HIPS
        parts.append((0.10, base + 0.45 * knee[0] * kx, p["hip"] - 0.45 * knee[0], 0.45 * knee[1]))
        parts.append((0.045, base + (knee[0] + 0.45 * SHIN * mx.cos(lower)) * kx,
                      p["hip"] - knee[0] - 0.45 * SHIN * mx.cos(lower), knee[1] + 0.45 * SHIN * mx.sin(lower)))
        parts.append((0.02, side * HALF_HIPS + x, 0.06 + l, z + 0.05))
        angles += [upper, lower, x]
    twist = ((0.12 + 0.065 * s["run"]) * p["gait"] + 0.17 * p["turn"]) * low
    return parts, mx.stack(angles + [twist], 1), twist


def roll_out(w, move, yaw, aim):
    """Per-tick quantities of the whole play, ticks first."""
    count, ticks = yaw.shape
    s = start(count)
    root = mx.zeros((count, 2))
    keep = {k: [] for k in ("com", "spin", "foot", "lift", "angles", "out", "run", "hip", "root", "width", "yaw", "twist", "steady", "crouch", "moving")}
    for t in range(ticks):
        s = tick(w, s, move[:, t], yaw[:, t], yaw[:, t - 1] if t else yaw[:, t], aim[:, t])
        root = root + move[:, t]
        p = pose(s)
        parts, angles, twist = body(p, s)
        sn, cs = mx.sin(yaw[:, t]), mx.cos(yaw[:, t])

        def world(x, z):
            return mx.stack([root[:, 0] + x * cs + z * sn, root[:, 1] + z * cs - x * sn], 1)

        total = sum(m for m, *_ in parts)
        com = mx.concatenate([sum(m * world(x, z) for m, x, _, z in parts) / total,
                              (sum(m * y for m, _, y, _ in parts) / total)[:, None]], 1)
        keep["com"].append(com)
        keep["spin"].append(mx.stack([mx.stack([m * x, m * z], 1) for m, x, _, z in parts[4:]], 1))
        keep["foot"].append(mx.stack([world(-HALF_HIPS + p["left"][0], p["left"][2]),
                                      world(HALF_HIPS + p["right"][0], p["right"][2])], 1))
        keep["lift"].append(mx.stack([p["left"][1], p["right"][1]], 1))
        keep["angles"].append(angles)
        keep["out"].append(s["out"] / mx.array(LIMIT))
        keep["run"].append(s["run"])
        keep["moving"].append(s["moving"])
        keep["hip"].append(p["hip"])
        keep["root"].append(root)
        keep["width"].append(2 * HALF_HIPS + p["right"][0] - p["left"][0])
        keep["yaw"].append(yaw[:, t])
        keep["twist"].append(twist)
        # 1 in a steady stride or at rest, 0 around a change of pace or way.
        change = mx.abs(s["vx"] - s["wx"]) + mx.abs(s["vz"] - s["wz"]) + mx.abs(s["slow"])
        keep["steady"].append(1 - clamp(3 * change, 0.0, 1.0))
        plain = pose(dict(s, out=mx.zeros_like(s["out"])))
        keep["crouch"].append(mx.maximum(plain["hip"] - p["hip"], 0))
    return {k: mx.stack(v) for k, v in keep.items()}


def mechanics(r):
    """The graded quantities, each ticks x bodies."""
    lift = r["lift"]
    load = clamp(1 - lift / 0.06, 0.0, 1.0)  # 1 on the floor, 0 from 6 cm up
    slip = mx.sqrt(mx.sum(mx.square(r["foot"][1:] - r["foot"][:-1]), 3) + 1e-10) * HZ  # m/s
    slip = slip * mx.minimum(load[1:], load[:-1])
    # Acceleration of the centre of mass, over +-4 ticks.
    n = 4
    v = (r["com"][n:] - r["com"][:-n]) * (HZ / n)
    a = (v[n:] - v[:-n]) * (HZ / n)
    com = r["com"][n:-n]
    a = clamp(a, -15.0, 15.0)
    pressure = com[:, :, :2] - com[:, :, 2:] * a[:, :, :2] / mx.maximum(a[:, :, 2:] + 9.81, 3.0)
    foot, l = r["foot"][n:-n], load[n:-n]
    # The nearest point of the segment between the loaded feet.
    share = l / (mx.sum(l, 2, keepdims=True) + 1e-3)
    both = mx.minimum(l[:, :, 0], l[:, :, 1])
    middle = mx.sum(foot * share[:, :, :, None], 2)
    span = (foot[:, :, 1] - foot[:, :, 0]) * both[:, :, None]
    along = mx.sum((pressure - middle) * span, 2) / (mx.sum(span * span, 2) + 1e-4)
    near = middle + clamp(along, -0.5, 0.5)[:, :, None] * span
    off = mx.sqrt(mx.sum(mx.square(pressure - near), 2) + 1e-8)
    balance = mx.maximum(off - 0.10, 0) * mx.max(l, 2)
    # A foot carries the body outside a run's flight, both at rest.
    rest = 1 - r["moving"]
    ground = mx.min(lift, 2) * (1 - r["run"]) + mx.max(lift, 2) * rest * r["steady"]
    jerk = (r["angles"][2:] - 2 * r["angles"][1:-1] + r["angles"][:-2]) * (HZ * HZ)
    # Vertical angular momentum of the legs and of the torso about the root,
    # in the body's frame, kg m^2/s of an 80 kg robot.
    c = r["spin"]
    dc = (c[1:] - c[:-1]) * HZ
    mass = mx.array(np.array([0.10, 0.045, 0.02] * 2, np.float32))[None, None, :]
    legs = 80 * mx.sum((c[1:, :, :, 1] * dc[:, :, :, 0] - c[1:, :, :, 0] * dc[:, :, :, 1]) / mass, 2)
    spin = legs + 1.6 * (r["twist"][1:] - r["twist"][:-1]) * HZ
    return {"slip": slip, "balance": balance, "ground": ground, "jerk": jerk, "spin": spin,
            "width": mx.maximum(0.15 - r["width"], 0)}


def loss_of(w, move, yaw, aim, a):
    r = roll_out(w, move, yaw, aim)
    m = mechanics(r)
    out = r["out"]
    saturate = m["balance"] / (m["balance"] + 0.25)
    terms = {
        "slip": a.slip * mx.mean(m["slip"]),
        "balance": a.balance * mx.mean(saturate),
        "ground": 60 * mx.mean(m["ground"]),
        "effort": a.effort * mx.mean(mx.abs(m["jerk"])) / 100,
        "spin": a.spin * mx.mean(mx.abs(m["spin"])) / 10,
        "width": 20 * mx.mean(m["width"]),
        "knees": 10 * mx.mean(r["crouch"]),
        "near": mx.mean((a.near + a.steady * r["steady"][:, :, None]) * mx.square(out)),
        "calm": a.calm * mx.mean(mx.square(out[1:] - out[:-1])),
    }
    return sum(terms.values())


def score(w, move, yaw, aim):
    """What the picture shows, in plain units."""
    r = roll_out(w, move, yaw, aim)
    m = {k: np.array(v) for k, v in mechanics(r).items()}
    steady = np.array(r["steady"])[1:, :, None] > 0.7
    lift = np.array(r["lift"])
    loaded = np.maximum(lift[1:], lift[:-1]) < 0.005
    speed = np.array(mx.sqrt(mx.sum(mx.square(r["foot"][1:] - r["foot"][:-1]), 3))) * HZ
    return {"slip_cm_s": round(float(speed[loaded].mean()) * 100, 2),
            "steady_slip_cm_s": round(float(speed[loaded & steady].mean()) * 100, 2),
            "changing_slip_cm_s": round(float(speed[loaded & ~steady].mean()) * 100, 2),
            "crouch_cm": round(float(np.array(r["crouch"]).mean()) * 100, 2),
            "slip_p95_cm_s": round(float(np.percentile(speed[loaded], 95)) * 100, 2),
            "balance_cm": round(float(m["balance"].mean()) * 100, 2),
            "jerk_rad_s2": round(float(np.abs(m["jerk"]).mean()), 2),
            "spin": round(float(np.abs(m["spin"]).mean()), 3),
            "min_width_cm": round(float(np.array(r["width"]).min()) * 100, 1),
            "airborne_walk_cm": round(float(m["ground"].mean()) * 100, 3)}


def export(path, w):
    body = b"NEUW" + struct.pack("<3I", INPUTS, HIDDEN, OUTPUTS)
    for k in ("first", "first_bias", "mix", "mix_bias", "last", "last_bias"):
        body += np.array(w[k]).astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(body + struct.pack("<I", zlib.crc32(body)))
    return len(body) + 4


def check(path, w, ticks=600):
    """One body's play in the simulation's whole millimetres and
    millidegrees, and the network's corrections: what the game must match.
    Per tick: x, z, yaw, tracking (i32), then OUTPUTS floats."""
    move, yaw, aim = (np.array(v)[0] for v in play(np.random.default_rng(77), 1, ticks))
    place = np.round(np.cumsum(move.astype(np.float64), 0) * 1000).astype(np.int32)
    facing = np.round(np.degrees(yaw.astype(np.float64)) * 1000).astype(np.int32)
    s, out = start(1), b""
    last = np.zeros(2, np.int32)
    before = facing[0]
    for t in range(ticks):
        s = tick(w, s, mx.array(((place[t] - last) * 0.001).astype(np.float32))[None],
                 mx.array([float(np.radians(facing[t] * 0.001))]),
                 mx.array([float(np.radians(before * 0.001))]), mx.array([float(aim[t])]))
        last, before = place[t], facing[t]
        out += struct.pack("<4i", *place[t], facing[t], int(aim[t])) + np.array(s["out"][0]).astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(out)


def main():
    # The CPU fit takes about eight minutes on an M2 Max. With the shipped weights
    # mean planted-foot slip fell from 72 to 13 cm/s, or 32 to 3 in a steady stride.
    # To compare the poses after running gait_matches_mlx, use
    # NEU_GAIT_FILM=build/film neu_metal_tests --ignored gait_film
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--slip", type=float, default=4.0)
    ap.add_argument("--balance", type=float, default=0.2)
    ap.add_argument("--effort", type=float, default=0.1)
    ap.add_argument("--spin", type=float, default=0.1)
    ap.add_argument("--near", type=float, default=0.05)
    ap.add_argument("--steady", type=float, default=4.0)
    ap.add_argument("--calm", type=float, default=0.25)
    a = ap.parse_args()
    if sys.platform != "linux":
        mx.set_default_device(mx.cpu)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose a new run directory")
    rng = np.random.default_rng(171)
    held = play(np.random.default_rng(9), 128, 360)
    rules = score(None, *held)
    print("rules  ", json.dumps(rules), flush=True)
    results = {"args": vars(a), "rules": rules, "log": []}
    w = {"first": rng.normal(0, 1 / np.sqrt(INPUTS), (INPUTS, HIDDEN)), "first_bias": np.zeros(HIDDEN),
         "mix": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)), "mix_bias": np.zeros(HIDDEN),
         "last": rng.normal(0, 0.01, (HIDDEN, OUTPUTS)), "last_bias": np.zeros(OUTPUTS)}
    w = {k: mx.array(v.astype(np.float32)) for k, v in w.items()}
    opt = optim.Adam(learning_rate=optim.cosine_decay(3e-3, a.steps, 1e-4))
    grad = mx.value_and_grad(lambda w, m, y, i: loss_of(w, m, y, i, a))
    # Compiling the entire unrolled trajectory produces a huge CUDA graph.
    # On CUDA, let MLX run the individual kernels and cache their graphs.
    if a.steps > 1 and mx.default_device() == mx.cpu:
        grad = mx.compile(grad)
    pool = play(rng, 3000, a.ticks)
    begin = time.time()
    for i in range(1, a.steps + 1):
        pick = mx.array(rng.integers(0, pool[1].shape[0], a.batch))
        value, g = grad(w, *(x[pick] for x in pool))
        g, _ = optim.clip_grad_norm(g, 1.0)
        w = opt.apply_gradients(g, w)
        mx.eval(w, opt.state, value)
        if i in (10, 100) or i % max(1, a.steps // 10) == 0:
            s = score(w, *held)
            results["log"].append({"step": i, "loss": float(value), **s})
            print(i, f"loss {float(value):.4f}", json.dumps(s), f"{time.time() - begin:.0f} s", flush=True)
    results["network"] = score(w, *held)
    os.makedirs(a.out)
    results["bytes"] = export(os.path.join(a.out, "gait.neuw"), w)
    check(os.path.join(a.out, "check.bin"), w)
    mx.save_safetensors(os.path.join(a.out, "gait.safetensors"), w)
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
