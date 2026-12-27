"""Fit the gear's learned lighting response to the gear tracer.

The native weapon and fighter shader (gear.metal, gearTerms) sums three
terms: room light on the diffuse, room light on the specular lobe and the
four ceiling banks. It multiplied all three by the squared vertex occlusion.
This fits one weight per term and vertex instead, so the sum matches the
path-traced reference that `neu_metal_tests --ignored gear_records` and
`gear_reference` record (reference preset). The runtime cost is unchanged:
the three weights ride in the vertex's spare lane as bytes on a log scale.

    python3 research/arena/train_looks.py local/arena/looks-train-02 local/arena/looks-gap-01/seed-9 \\
        local/arena/looks-response-02 --cpu

The last `--validate` random views are held out of training, and so are the
evaluation scenes in the second directory; both are scored per record in
display units. A record whose pixel was written more than once per pass
(coplanar faces at one depth) is ambiguous and dropped. Writes
gear_response.neug (copy it to assets/arena/materials), the float weights and
run.json.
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
from looks_gap import RECORD  # noqa: E402

MESHES = ["kite", "kiln", "kiln-far"]
GLB = ["assets/arena/kite.glb", "assets/arena/kiln.glb", "assets/arena/kiln-far.glb"]
LOG2_STEP = 24.0  # codes per octave: 1 to 255 spans 2^-7.96 to 2^2.63
ONE = 192  # the code of weight 1


def vertex_occlusion(path):
    """Red of COLOR_0 per vertex, in neu_mesh_load() order: nodes, then primitives."""
    data = open(path, "rb").read()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + length])
    binary = data[20 + length + 8:]
    sizes = {5121: 1, 5123: 2, 5126: 4}
    out = []
    for node in gltf["nodes"]:
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            acc = gltf["accessors"][prim["attributes"]["COLOR_0"]]
            view = gltf["bufferViews"][acc["bufferView"]]
            comps = {"VEC3": 3, "VEC4": 4}[acc["type"]]
            size = sizes[acc["componentType"]]
            stride = view.get("byteStride", comps * size)
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            raw = np.frombuffer(binary, np.uint8, acc["count"] * stride, start).reshape(acc["count"], stride)
            red = raw[:, :size].copy().view({1: np.uint8, 2: np.uint16, 4: np.float32}[size]).ravel()
            if size == 1:
                red = red * np.float32(1 / 255)
            elif size == 2:
                red = red * np.float32(1 / 65535)
            out.append(red.astype(np.float32))
    return np.concatenate(out)


def load(paths, keep=1.0, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for p in paths:
        r = np.fromfile(p, dtype=RECORD)
        passes = np.median(r["lamps"][:, 3])
        r = r[r["lamps"][:, 3] == passes]
        if keep < 1:
            r = r[rng.random(len(r)) < keep]
        parts.append(r)
    r = np.concatenate(parts)
    n = r["lamps"][:, 3:4]
    target = (r["lamps"][:, :3] + r["diffuse"][:, :3] + r["specular"][:, :3]) / n
    terms = np.stack([r["native_diffuse"][:, :3], r["native_specular"][:, :3], r["native_lamps"][:, :3]], 1)
    return {
        "target": target.astype(np.float32),
        "parts": np.stack([r["diffuse"][:, :3] / n, r["specular"][:, :3] / n, r["lamps"][:, :3] / n], 1).astype(np.float32),
        "terms": terms.astype(np.float32),
        "factor": r["extra"][:, 1].astype(np.float32),
        "mesh": (r["vertices"][:, 3] - 1).astype(np.int32),
        "ids": r["vertices"][:, :3].astype(np.int32),
        "bary": r["weights"][:, :3].astype(np.float32),
    }


def display(x):
    """The game's tone curve and gamma, without the vignette."""
    x = mx.maximum(x, 0)
    return mx.power((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14) + 1e-6, 1 / 2.2)


def predict(weights, d):
    """weights: per term (3) and record, the interpolated response."""
    return d["factor"][:, None] * mx.sum(weights[:, :, None] * d["terms"], axis=1)


def interpolate(u, d, offsets):
    rows = d["ids"] + offsets[d["mesh"]][:, None]
    k = mx.exp(u[rows])  # records x 3 vertices x 3 terms
    return mx.sum(k * d["bary"][:, :, None], axis=1)


def to_mx(d):
    return {k: mx.array(v) for k, v in d.items()}


def score(name, weights, d):
    p = display(predict(weights, d))
    t = display(d["target"])
    err = np.abs(np.array(p - t))
    mae = float(err.mean()) * 255
    mse = float((err * err).mean())
    out = {"mae255": round(mae, 3), "psnr": round(10 * np.log10(1 / mse), 2)}
    for m, label in ((0, "weapon"), (1, "fighters")):
        e = err[np.isin(np.array(d["mesh"]), [m] if m == 0 else [1, 2])]
        if e.size:
            out[label] = {"mae255": round(float(e.mean()) * 255, 3),
                          "psnr": round(10 * np.log10(1 / float((e * e).mean())), 2)}
    print(f"{name:12s} {json.dumps(out)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("held")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--validate", type=int, default=8, help="random views held out of training")
    ap.add_argument("--prior", type=float, default=0.02)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--cpu", action="store_true", help="fit on the CPU, leaving a shared GPU alone")
    a = ap.parse_args()
    if a.cpu:
        mx.set_default_device(mx.cpu)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose a new run directory")
    mx.random.seed(171)

    ao = [vertex_occlusion(p) for p in GLB]
    counts = [len(x) for x in ao]
    offsets = mx.array(np.cumsum([0] + counts[:-1]).astype(np.int32))
    views = sorted(glob.glob(os.path.join(a.train, "*.records")))
    train_paths, valid_paths = views[:len(views) - a.validate], views[len(views) - a.validate:]
    held_paths = sorted(glob.glob(os.path.join(a.held, "*.records")))
    train = to_mx(load(train_paths, a.keep))
    valid = to_mx(load(valid_paths))
    held = to_mx(load(held_paths))
    print(f"train {train['target'].shape[0]} records from {len(train_paths)} views, "
          f"validate {valid['target'].shape[0]} from {len(valid_paths)} views, "
          f"held out {held['target'].shape[0]} from {len(held_paths)} scenes", flush=True)

    # Native: every term weighted by the interpolated occlusion squared.
    ao_all = mx.array(np.concatenate(ao))

    def native(d):
        a1 = mx.sum(ao_all[d["ids"] + offsets[d["mesh"]][:, None]] * d["bary"], axis=1)
        return mx.repeat((a1 * a1)[:, None], 3, axis=1)

    results = {"native": {"validate": score("native/valid", native(valid), valid),
                          "held": score("native", native(held), held)}}

    # Global: one log weight per term for the weapon and for the fighters,
    # times the occlusion squared. A calibration of gearTerms' constants.
    g = mx.zeros((2, 3))
    opt = optim.Adam(learning_rate=0.05)
    cls = lambda d: mx.minimum(d["mesh"], 1)

    def global_loss(g, d):
        w = native(d) * mx.exp(g[cls(d)])
        return mx.mean(mx.abs(display(predict(w, d)) - display(d["target"])))

    # A fixed million records is plenty for six numbers.
    sample = mx.array(np.random.default_rng(1).integers(0, train["target"].shape[0], 1 << 20))
    subset = {k: v[sample] for k, v in train.items()}
    step = mx.value_and_grad(global_loss)
    for i in range(600):
        loss, grad = step(g, subset)
        g = opt.apply_gradients({"g": grad}, {"g": g})["g"]
        mx.eval(g)
    print("global weights (weapon, fighters) x [room diffuse, room specular, lamps]:",
          np.round(np.exp(np.array(g)), 3).tolist(), flush=True)
    results["global"] = {"weights": np.exp(np.array(g)).tolist(),
                         "train": score("global/train", native(train) * mx.exp(g[cls(train)]), train),
                         "validate": score("global/valid", native(valid) * mx.exp(g[cls(valid)]), valid),
                         "held": score("global", native(held) * mx.exp(g[cls(held)]), held)}

    # Per vertex: log weights, starting from and pulled towards the global fit.
    meshes_cls = np.concatenate([np.full(c, min(m, 1)) for m, c in enumerate(counts)])
    prior = mx.log(mx.maximum(mx.repeat((ao_all * ao_all)[:, None], 3, axis=1), 1e-4)) + g[mx.array(meshes_cls)]
    lo, hi = (1 - ONE) / LOG2_STEP * np.log(2), (255 - ONE) / LOG2_STEP * np.log(2)
    prior = mx.clip(prior, lo, hi)
    u = prior
    opt = optim.Adam(learning_rate=0.03)
    batch = 1 << 20
    total = train["target"].shape[0]

    def vertex_loss(u, d):
        w = interpolate(u, d, offsets)
        fit = mx.mean(mx.abs(display(predict(w, d)) - display(d["target"])))
        return fit + a.prior * mx.mean(mx.square(u - prior))

    step = mx.value_and_grad(vertex_loss)
    for i in range(a.steps):
        idx = mx.random.randint(0, total, (min(batch, total),))
        d = {k: v[idx] for k, v in train.items()}
        loss, grad = step(u, d)
        u = opt.apply_gradients({"u": grad}, {"u": u})["u"]
        u = mx.clip(u, lo, hi)
        mx.eval(u)
        if i % 500 == 0 or i == a.steps - 1:
            print(f"step {i} loss {float(loss):.5f}", flush=True)
    codes = np.clip(np.round(ONE + LOG2_STEP * np.array(u) / np.log(2)), 1, 255).astype(np.uint8)
    quantized = mx.array((codes.astype(np.float32) - ONE) / LOG2_STEP * np.log(2))
    results["vertex"] = {"train": score("vertex/train", interpolate(quantized, train, offsets), train),
                         "validate": score("vertex/valid", interpolate(quantized, valid, offsets), valid),
                         "held": score("vertex", interpolate(quantized, held, offsets), held)}
    seen = np.zeros(sum(counts), bool)
    seen[np.array(train["ids"] + offsets[train["mesh"]][:, None]).ravel()] = True
    results["seen_vertices"] = {m: int(seen[o:o + c].sum()) for m, o, c in
                                zip(MESHES, np.cumsum([0] + counts[:-1]), counts)}
    results["counts"] = dict(zip(MESHES, counts))
    results["args"] = vars(a)

    os.makedirs(a.out)
    body = b"NEUG" + struct.pack("<3I", *counts) + codes.tobytes()
    with open(os.path.join(a.out, "gear_response.neug"), "wb") as f:
        f.write(body + struct.pack("<I", zlib.crc32(body)))
    np.save(os.path.join(a.out, "weights.npy"), np.exp(np.array(u)))
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {a.out}/gear_response.neug, {len(body) + 4} bytes")


if __name__ == "__main__":
    main()
