"""Fit the robots' lighting response without the per-vertex overshoot.

train_looks.py fits three log weights per vertex (room diffuse, room
specular, lamps). On the robots, the vertices seen in many training views
moved furthest from the robot-wide weights: they absorbed light that depends
on the pose and on where the lamps are (the head shading the chest band, a
lamp right above a thigh plate), which a bind-space weight cannot follow.
This refits the robots alone, on the same records, with one of:

    vertex  per-vertex weights as in train_looks.py (the comparison)
    clamp   per-vertex weights at most --band octaves above the robot-wide ones
            and --down below, on the --terms named
    ridge   per-vertex weights with a ridge of --ridge pseudo-records toward them
    global  one set of three weights for every robot vertex
    part    one set of three weights per glTF node and material, shared by the
            close and the distant mesh

Every mode keeps the squared vertex occlusion, as the robot-wide weights of
train_looks.py do, and copies the weapon's codes from the base run unchanged.
The shipped looks-response-03 caps only the lamp weight, one octave up:

    python3 research/arena/robot_looks.py local/arena/looks-train-02 local/arena/looks-response-02 \\
        local/arena/looks-response-03 --mode clamp --band 1 --down inf --terms l

The last --validate views of the training directory are held out and scored
per record in display units, as train_looks.py does. Writes gear_response.neug,
the float weights and run.json; score the frames with response_ab.py.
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

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
import neu  # noqa: E402
from train_looks import GLB, LOG2_STEP, MESHES, ONE, display, load, predict, to_mx, vertex_occlusion  # noqa: E402

LO, HI = (1 - ONE) / LOG2_STEP * np.log(2), (255 - ONE) / LOG2_STEP * np.log(2)


def primitives(path):
    """(node, material, first vertex, end) per primitive, in neu_mesh_load() order."""
    data = open(path, "rb").read()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + length])
    out, first = [], 0
    for node in gltf["nodes"]:
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            count = gltf["accessors"][prim["attributes"]["POSITION"]]["count"]
            out.append((node["name"], gltf["materials"][prim["material"]]["name"], first, first + count))
            first += count
    return out


def read_neug(path):
    data = neu.model(path).read_bytes()
    if not neu.tagged(data, b"NEUG") or zlib.crc32(data[:-4]) != struct.unpack("<I", data[-4:])[0]:
        sys.exit(f"{path}: not a valid gear response")
    counts = struct.unpack_from("<3I", data, 4)
    return list(counts), np.frombuffer(data[16:-4], np.uint8).reshape(-1, 3).copy()


def write_neug(path, counts, codes):
    body = b"NEUG" + struct.pack("<3I", *counts) + codes.astype(np.uint8).tobytes()
    with open(path, "wb") as f:
        f.write(body + struct.pack("<I", zlib.crc32(body)))
    return len(body) + 4


def robots_only(d):
    keep = np.array(d["mesh"]) >= 1
    return {k: v[mx.array(np.where(keep)[0])] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("base", help="the run whose weapon codes and robot-wide weights are kept")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=["vertex", "clamp", "ridge", "global", "part"], required=True)
    ap.add_argument("--band", type=float, default=1.0, help="clamp: octaves above the robot-wide weight")
    ap.add_argument("--down", type=float, help="clamp: octaves below it (default --band; inf leaves it free)")
    ap.add_argument("--terms", default="dsl", help="clamp: the terms banded, of d(iffuse) s(pecular) l(amps)")
    ap.add_argument("--ridge", type=float, default=100.0, help="ridge: strength in records")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--validate", type=int, default=8)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--prior", type=float, default=0.02, help="vertex and clamp: train_looks.py's pull")
    a = ap.parse_args()
    if sys.platform != "linux":
        mx.set_default_device(mx.cpu)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose a new run directory")
    mx.random.seed(171)

    counts, base_codes = read_neug(os.path.join(a.base, "gear_response.neug"))
    g = np.log(np.array(json.load(open(os.path.join(a.base, "run.json")))["global"]["weights"][1], np.float32))
    ao = [vertex_occlusion(p) for p in GLB]
    if [len(x) for x in ao] != counts:
        sys.exit("the base response does not match the meshes")
    # Robot vertices only: the close mesh, then the distant one.
    robot_counts = counts[1:]
    offsets = mx.array(np.array([0, 0, robot_counts[0]], np.int32))
    ao_r = np.concatenate(ao[1:])
    prior = np.clip(np.log(np.maximum(ao_r * ao_r, 1e-4))[:, None] + g[None, :], LO, HI).astype(np.float32)
    prior_mx = mx.array(prior)

    views = sorted(glob.glob(os.path.join(a.train, "*.records")))
    train = robots_only(to_mx(load(views[:len(views) - a.validate], a.keep)))
    valid = robots_only(to_mx(load(views[len(views) - a.validate:])))
    total = train["target"].shape[0]
    print(f"{a.mode}: train {total} robot records, validate {valid['target'].shape[0]}", flush=True)

    def rows(d):
        return d["ids"] + offsets[d["mesh"]][:, None]

    def interpolate(u, d):
        return mx.sum(mx.exp(u[rows(d)]) * d["bary"][:, :, None], axis=1)

    def fit_error(w, d):
        return mx.mean(mx.abs(display(predict(w, d)) - display(d["target"])))

    # Part index per robot vertex: node and material, shared by both meshes.
    names = sorted({(n, m) for path in GLB[1:] for n, m, _, _ in primitives(path)})
    part = np.concatenate([np.concatenate([np.full(e - s, names.index((n, m)), np.int32)
                                           for n, m, s, e in primitives(path)]) for path in GLB[1:]])
    part_mx = mx.array(part)

    if a.mode == "global":
        u = prior_mx
    elif a.mode == "part":
        base_log = mx.log(mx.maximum(mx.array(ao_r * ao_r), 1e-4))[:, None]

        def weights_of(q):
            return mx.clip(base_log + q[part_mx], LO, HI)

        def loss(q, d):
            return fit_error(interpolate(weights_of(q), d), d)

        q = mx.array(np.tile(g, (len(names), 1)))
        opt = optim.Adam(learning_rate=0.03)
        step = mx.value_and_grad(loss)
        for i in range(a.steps):
            idx = mx.random.randint(0, total, (min(1 << 20, total),))
            value, grad = step(q, {k: v[idx] for k, v in train.items()})
            q = opt.apply_gradients({"q": grad}, {"q": q})["q"]
            mx.eval(q)
            if i % 250 == 0 or i == a.steps - 1:
                print(f"step {i} loss {float(value):.5f}", flush=True)
        u = weights_of(q)
    else:
        banded = np.array([t in a.terms for t in "dsl"]) & (a.mode == "clamp")
        up = np.where(banded, a.band * np.log(2), np.inf)
        down = np.where(banded, (a.band if a.down is None else a.down) * np.log(2), np.inf)
        lo = mx.maximum(prior_mx - mx.array(down.astype(np.float32)), LO)
        hi = mx.minimum(prior_mx + mx.array(up.astype(np.float32)), HI)

        def loss(u, d):
            out = fit_error(interpolate(u, d), d)
            if a.mode == "ridge":
                # Per vertex, a pull worth a.ridge records against each record's pull.
                return out + a.ridge * mx.sum(mx.square(u - prior_mx)) / d["target"].shape[0]
            return out + a.prior * mx.mean(mx.square(u - prior_mx))

        u = prior_mx
        opt = optim.Adam(learning_rate=0.03)
        step = mx.value_and_grad(loss)
        for i in range(a.steps):
            idx = mx.random.randint(0, total, (min(1 << 20, total),))
            value, grad = step(u, {k: v[idx] for k, v in train.items()})
            u = opt.apply_gradients({"u": grad}, {"u": u})["u"]
            u = mx.minimum(mx.maximum(u, lo), hi)
            mx.eval(u)
            if i % 250 == 0 or i == a.steps - 1:
                print(f"step {i} loss {float(value):.5f}", flush=True)

    codes = np.clip(np.round(ONE + LOG2_STEP * np.array(u) / np.log(2)), 1, 255).astype(np.uint8)
    quantized = mx.array((codes.astype(np.float32) - ONE) / LOG2_STEP * np.log(2))
    results = {"args": vars(a), "robot_wide": np.exp(g).tolist()}
    for name, d in (("train", train), ("validate", valid)):
        for label, w in (("global", interpolate(prior_mx, d)), (a.mode, interpolate(quantized, d))):
            err = np.abs(np.array(display(predict(w, d)) - display(d["target"])))
            results.setdefault(name, {})[label] = {"mae255": round(float(err.mean()) * 255, 3),
                                                   "psnr": round(10 * np.log10(1 / float((err * err).mean())), 2)}
        print(name, json.dumps(results[name]), flush=True)
    dev = (codes.astype(np.float32) - np.clip(np.round(ONE + LOG2_STEP * prior / np.log(2)), 1, 255)) / LOG2_STEP
    results["octaves_from_robot_wide"] = {"p50": np.percentile(np.abs(dev), 50, 0).tolist(),
                                          "p99": np.percentile(np.abs(dev), 99, 0).tolist(),
                                          "max": np.abs(dev).max(0).tolist()}
    if a.mode == "part":
        results["parts"] = {f"{n}/{m}": np.round(np.exp(np.array(q[i])), 3).tolist() for i, (n, m) in enumerate(names)}

    os.makedirs(a.out)
    all_codes = np.concatenate([base_codes[:counts[0]], codes])
    size = write_neug(os.path.join(a.out, "gear_response.neug"), counts, all_codes)
    np.save(os.path.join(a.out, "weights.npy"), np.exp(np.array(u)))
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {a.out}/gear_response.neug, {size} bytes ({dict(zip(MESHES, counts))})")


if __name__ == "__main__":
    main()
