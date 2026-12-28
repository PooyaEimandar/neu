"""Fit the light network of the weapon and the fighters to the gear tracer.

The gear's shader weighs three terms at every vertex: room light on the
diffuse, room light on the specular lobe, and the lamps. The baked weights
(train_looks.py) are the same in every pose and place. This adds a small
network that runs once per rigid part and frame. It reads the part's pose and
the light around it (gearParts in gear_light.metal) and gives CODES
coefficients per term, and each vertex adds the product with its own CODES
learned numbers to its log weights. No pixel runs a network.

    python3 research/arena/train_gear_light.py local/arena/looks-train-04 local/arena/gear-light-01

Every tenth view is held out. Each view needs its .records and .parts from
`neu_metal_tests --ignored gear_records` (reference preset). `--held` scores
more folders of records and parts, one line per scene.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from looks_gap import RECORD  # noqa: E402
from robot_looks import primitives, read_neug, write_neug  # noqa: E402
from train_looks import GLB, LOG2_STEP, ONE, display, vertex_occlusion  # noqa: E402

PARTS, INPUTS = 16, 36  # gear_light.metal
ROBOT_LAMPS = 1.5015  # the robot-wide lamp weight (response_test.c)
KITE = ["Frame", "Magazine", "Bolt", "Support", "Thumb", "Finger0", "Finger1", "Finger2",
        "Finger3", "Grip", "Index", "Trigger", "Lens", "Middle", "Ring", "Little"]
KILN = ["Pelvis", "Torso", "Head", "ThighL", "ShinL", "FootL", "ThighR",
        "ShinR", "FootR", "ArmL", "ForeL", "ArmR", "ForeR", "Carbine"]  # then the two gloves


def positions(path):
    """Bind positions of every vertex, in neu_mesh_load() order."""
    data = open(path, "rb").read()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf, start = json.loads(data[20:20 + length]), 28 + length
    out = []
    for node in gltf["nodes"]:
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            accessor = gltf["accessors"][prim["attributes"]["POSITION"]]
            view = gltf["bufferViews"][accessor["bufferView"]]
            at = start + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            stride = view.get("byteStride", 12)
            raw = np.frombuffer(data, np.uint8, (accessor["count"] - 1) * stride + 12, at)
            rows = np.lib.stride_tricks.as_strided(raw, (accessor["count"], 12), (stride, 1))
            out.append(np.ascontiguousarray(rows).view("<f4"))
    return np.concatenate(out)


def joints():
    """The part of every vertex, over the three meshes in GLB order. The
    robots' gloves are modelled on the rifle: neu_mesh_load() makes them parts
    of their own, by the same rule."""
    out = []
    for path, names in zip(GLB, (KITE, KILN, KILN)):
        x, _, z = positions(path).T
        part = np.zeros(len(x), np.int32)
        for node, material, first, end in primitives(path):
            here = np.zeros(len(x), bool)
            here[first:end] = True
            part[here] = names.index(node)
            if node == "Carbine":
                glove = {"Leather": z == z, "Gasket": (z >= 0.23) & (z < 0.66),
                         "Nitride": ((x < 0.04) & (z > 0.48)) | ((x > 0.138) & (z >= 0.26) & (z < 0.41))}
                if material in glove:
                    part[here & glove[material]] = np.where(z > 0.48, 14, 15)[here & glove[material]]
        out.append(part)
    return np.concatenate(out)


def load(paths, joint, offsets, keep=1.0, seed=0, base=0):
    """Records of the views, each with the row of its part in `inputs`."""
    rng = np.random.default_rng(seed)
    columns = {k: [] for k in ("target", "terms", "factor", "rows", "bary", "part", "rig", "view")}
    inputs = []
    count = 0
    for i, path in enumerate(paths):
        r = np.fromfile(path, dtype=RECORD)
        r = r[r["lamps"][:, 3] == np.median(r["lamps"][:, 3])]
        if keep < 1:
            r = r[rng.random(len(r)) < keep]
        p = np.fromfile(path[:-len("records")] + "parts", "<f4").reshape(-1, 1 + PARTS * INPUTS)
        mesh = r["vertices"][:, 3].astype(np.int32) - 1
        who = np.round(r["extra"][:, 3]).astype(np.int32)
        slot = np.zeros(len(r), np.int32)
        for s in range(1, len(p)):
            slot[(mesh > 0) & (who == int(round(p[s, 0])))] = s
        r, mesh, slot = (x[(mesh == 0) | (slot > 0)] for x in (r, mesh, slot))
        rows = r["vertices"][:, :3].astype(np.int32) + offsets[mesh][:, None]
        n = r["lamps"][:, 3:4]
        columns["target"].append(((r["lamps"] + r["diffuse"] + r["specular"])[:, :3] / n).astype(np.float32))
        columns["terms"].append(np.stack([r[k][:, :3] for k in ("native_diffuse", "native_specular", "native_lamps")],
                                         1).astype(np.float32) * r["extra"][:, 1].astype(np.float32)[:, None, None])
        columns["factor"].append(r["extra"][:, 0].astype(np.float32))
        columns["rows"].append(rows)
        columns["bary"].append(r["weights"][:, :3].astype(np.float32))
        columns["part"].append(count + slot * PARTS + joint[rows[:, 0]])
        columns["rig"].append(np.minimum(mesh, 1).astype(np.int32))
        columns["view"].append(np.full(len(r), base + i, np.int32))
        rig = (np.arange(len(p)) > 0).astype(np.float32)
        inputs.append(np.concatenate([p[:, 1:].reshape(-1, PARTS, INPUTS),
                                      np.broadcast_to(rig[:, None, None], (len(p), PARTS, 1))], 2).reshape(-1, INPUTS + 1))
        count += len(p) * PARTS
    out = {k: mx.array(np.concatenate(v)) for k, v in columns.items()}
    out["inputs"] = mx.array(np.concatenate(inputs))
    return out


def network(w, inputs):
    """Coefficients (parts, 3 terms, CODES + 1) of every part row."""
    rig = inputs[:, INPUTS].astype(mx.int32)
    which = rig * PARTS + mx.arange(inputs.shape[0]) % PARTS
    x = inputs[:, :INPUTS]
    h = mx.maximum(mx.einsum("bi,bij->bj", x, w["first"][rig]) + w["part"][which], 0)
    h = mx.maximum(mx.einsum("bi,bij->bj", h, w["mix"][rig]) + w["mix_bias"][rig], 0)
    return (mx.einsum("bi,bij->bj", h, w["last"][rig]) + w["last_bias"][rig]).reshape(inputs.shape[0], 3, -1)


def predict(w, d, light=True):
    u = w["vertex"][d["rows"]]  # records x 3 vertices x 3 terms
    if light:
        c = network(w, d["inputs"])[d["part"]]
        codes = w["codes"][d["rows"]]
        u = u + mx.einsum("bvk,btk->bvt", codes, c[:, :, :-1]) + c[:, None, :, -1]
    k = mx.sum(mx.exp(mx.clip(u, -6.0, 3.0)) * d["bary"][:, :, None], axis=1)
    return mx.sum(k[:, :, None] * d["terms"], axis=1)


def ceiling(counts):
    """The highest log weights allowed: a robot's lamp weight stays within an
    octave of the robot-wide one, as robot_looks.py --band 1 leaves it. Light
    that depends on the pose would otherwise push single vertices up."""
    top = np.full((sum(counts), 3), np.inf, np.float32)
    ao = np.concatenate([vertex_occlusion(p) for p in GLB[1:]])
    top[counts[0]:, 2] = np.log(np.maximum(ao * ao, 1e-4) * ROBOT_LAMPS * 2)
    return mx.array(top)


def export(out, w, counts):
    """Write gear_response.neug and gear_light.neuh (neu/render/light.h), and
    return the weights as the game will read them."""
    baked = np.clip(np.round(ONE + LOG2_STEP * np.array(w["vertex"]) / np.log(2)), 1, 255).astype(np.uint8)
    write_neug(os.path.join(out, "gear_response.neug"), counts, baked)
    with open(os.path.join(out, "gear_response.neug"), "rb") as f:
        pair = f.read()[-4:]
    # Whole codes from -127 to 127 per rig and code; the network's last layer
    # takes the scale.
    codes, last = np.array(w["codes"]), np.array(w["last"])
    last, bias = last.reshape(2, last.shape[1], 3, -1).copy(), np.array(w["last_bias"]).reshape(2, 3, -1).copy()
    whole = np.zeros(codes.shape, np.int8)
    for rig, rows in enumerate((slice(0, counts[0]), slice(counts[0], None))):
        top = np.maximum(np.abs(codes[rows]).max(0), 1e-6)
        whole[rows] = np.round(codes[rows] / top * 127)
        last[rig, :, :, :-1] *= top
        bias[rig, :, :-1] *= top
    sizes = [PARTS, INPUTS, last.shape[1], codes.shape[1]]
    body = b"NEUH" + struct.pack("<7I", *counts, *sizes) + pair
    for array in (w["first"], w["part"], w["mix"], w["mix_bias"], last, bias):
        body += np.array(array).astype("<f4").tobytes()
    body += whole.tobytes()
    with open(os.path.join(out, "gear_light.neuh"), "wb") as f:
        f.write(body + struct.pack("<I", zlib.crc32(body)))
    return dict(w, vertex=mx.array((baked.astype(np.float32) - ONE) / LOG2_STEP * np.log(2)),
                codes=mx.array(whole.astype(np.float32) / 127), last=mx.array(last.reshape(2, last.shape[1], -1)),
                last_bias=mx.array(bias.reshape(2, -1)))


def levels(d, baked):
    """A weight per record that puts linear light on the scale of the display,
    from the baked look: free of the tracer's noise, unlike the target."""
    light = [mx.mean(predict({"vertex": baked}, batch_of(d, mx.arange(at, min(at + (1 << 20), d["rig"].shape[0]))), False), 1)
             for at in range(0, d["rig"].shape[0], 1 << 20)]
    return 1 / (mx.concatenate(light) + 0.02)


def brightness(got, d, views):
    """Mean error of the log brightness of every rig in every view. The error
    per record is least at the median, which lies below the mean of a noisy
    target, so alone it would darken the dark views."""
    group = 2 * d["view"] + d["rig"]
    ours = mx.zeros(2 * views).at[group].add(mx.mean(got, 1) * d["level"])
    true = mx.zeros(2 * views).at[group].add(mx.mean(d["target"], 1) * d["level"])
    count = mx.zeros(2 * views).at[group].add(mx.ones(group.shape))
    off = mx.abs(mx.log((ours + 0.01 * count + 1e-6) / (true + 0.01 * count + 1e-6)))
    return mx.sum(off * (count > 50)) / mx.maximum(mx.sum(count > 50), 1)


def batch_of(d, idx):
    return {k: (v if k == "inputs" else v[idx]) for k, v in d.items()}


def score(w, d, light=True, only=None):
    """Mean error in 255ths and PSNR per rig, over the records."""
    err, rig = [], np.array(d["rig"])
    for at in range(0, len(rig), 1 << 20):
        b = batch_of(d, mx.arange(at, min(at + (1 << 20), len(rig))))
        err.append(np.array(mx.abs(display(predict(w, b, light)) - display(b["target"]))))
    err = np.concatenate(err)
    out = {}
    for i, name in enumerate(("weapon", "robots")):
        e = err[(rig == i) & (True if only is None else only)]
        if len(e):
            out[name] = (round(float(e.mean()) * 255, 3), round(float(-10 * np.log10((e * e).mean())), 2))
    return out


def main():
    # Refit after changing kite.glb, kiln.glb or kiln-far.glb. The weights
    # follow mesh vertex order. gear_codes.py can transfer the old fit temporarily.
    # Trace nine evaluation scenes and 600 training views (about 6 GB). Fit the
    # static response, correct robot lighting, then train the per-part network.
    # NEU_LOOKS_PASSES=64 python3 tools/neu.py reference neu_metal_tests gear_reference --ignored
    # NEU_LOOKS_SEED=9 NEU_LOOKS_PASSES=4 python3 tools/neu.py reference neu_metal_tests gear_reference --ignored
    # NEU_LOOKS_SCENES=600 NEU_LOOKS_PASSES=2 python3 tools/neu.py reference neu_metal_tests gear_records --ignored
    # python3 research/arena/train_looks.py local/arena/looks-train-04 \
    #     local/arena/looks-gap-01/seed-9 local/arena/looks-response-02 --cpu
    # python3 research/arena/robot_looks.py local/arena/looks-train-04 local/arena/looks-response-02 \
    #     local/arena/looks-response-03 \
    #     --mode clamp --band 1 --down inf --terms l
    # python3 research/arena/train_gear_light.py local/arena/looks-train-04 local/arena/gear-light-01
    # cp local/arena/gear-light-01/gear_{response.neug,light.neuh} assets/arena/materials/
    #
    # Always install both files together. gear_light.neuh identifies its response.
    # Run gear_light_fits_the_meshes_and_the_response after rebuilding. On 60 held-out
    # views, mean error out of 255 fell from 10.9 to 10.2 for the weapon and from
    # 7.8 to 7.6 for robots. The hip-dark weapon scene regressed from 4.7 to 5.2.
    # Use gear_native with NEU_LOOKS_NAME and looks_gap.py for PSNR and FLIP, or
    # gear_poses and response_ab.py to compare responses across eight more poses.
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("out")
    ap.add_argument("--base", default="local/arena/looks-response-03/gear_response.neug",
                    help="the baked weights to start from (robot_looks.py)")
    ap.add_argument("--codes", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch", type=int, default=1 << 18)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--prior", type=float, default=1.0, help="pull of the vertex weights to the baked ones")
    ap.add_argument("--decay", type=float, default=1.0, help="pull of the codes to zero")
    ap.add_argument("--level", type=float, default=0.05, help="weight of each view's mean brightness")
    ap.add_argument("--noise", type=float, default=0.1, help="noise on the network's inputs")
    ap.add_argument("--views", type=int, default=0, help="train on the first this many views only")
    ap.add_argument("--held", nargs="*", default=[])
    ap.add_argument("--cpu", action="store_true", help="fit on the CPU, leaving a shared GPU alone")
    a = ap.parse_args()
    if a.cpu:
        mx.set_default_device(mx.cpu)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose a new run directory")
    mx.random.seed(171)
    rng = np.random.default_rng(171)

    counts, codes = read_neug(a.base)
    offsets = np.cumsum([0] + counts[:-1]).astype(np.int32)
    joint = joints()
    assert len(joint) == sum(counts)
    baked = mx.array(((codes.astype(np.float32) - ONE) / LOG2_STEP * np.log(2)))

    views = sorted(glob.glob(os.path.join(a.train, "*.records")))
    held_views = views[9::10]
    train_views = [v for v in views if v not in held_views]
    train = load(train_views[:a.views or None], joint, offsets, a.keep)
    valid = load(held_views, joint, offsets, 0.2)
    total = train["target"].shape[0]
    print(f"train {total} records of {len(train_views[:a.views or None])} views, held out "
          f"{valid['target'].shape[0]} of {len(held_views)}", flush=True)

    h, k = a.hidden, a.codes
    w = {
        "vertex": baked,
        "codes": mx.zeros((sum(counts), k)),  # a vertex no view shows keeps them
        "first": mx.array(rng.normal(0, 1 / np.sqrt(INPUTS), (2, INPUTS, h)).astype(np.float32)),
        "part": mx.array(rng.normal(0, 0.3, (2 * PARTS, h)).astype(np.float32)),
        "mix": mx.array(rng.normal(0, np.sqrt(2 / h), (2, h, h)).astype(np.float32)),
        "mix_bias": mx.zeros((2, h)),
        "last": mx.array(rng.normal(0, 0.1 / np.sqrt(h), (2, h, 3 * (k + 1))).astype(np.float32)),
        "last_bias": mx.zeros((2, 3 * (k + 1))),
    }

    def loss(w, d):
        jitter = mx.concatenate([a.noise * mx.random.normal((d["inputs"].shape[0], INPUTS)),
                                 mx.zeros((d["inputs"].shape[0], 1))], 1)
        d = dict(d, inputs=d["inputs"] + jitter)
        got = predict(w, d)
        fit = mx.mean(mx.abs(display(got) - display(d["target"]))) + a.level * brightness(got, d, len(train_views))
        return fit + a.prior * mx.mean(mx.square(w["vertex"] - baked)) + a.decay * mx.mean(mx.square(w["codes"]))

    train["level"] = levels(train, baked)
    valid["level"] = levels(valid, baked)
    print("baked", json.dumps(score(w, valid, False)), flush=True)
    rate = optim.cosine_decay(3e-3, a.steps, 1e-4)
    opt = optim.Adam(learning_rate=rate)
    grad = mx.value_and_grad(loss)
    top = ceiling(counts)
    log = []
    for i in range(1, a.steps + 1):
        value, g = grad(w, batch_of(train, mx.random.randint(0, total, (a.batch,))))
        w = opt.apply_gradients(g, w)
        w["vertex"] = mx.minimum(w["vertex"], top)
        mx.eval(w, opt.state, value)
        if i % max(1, a.steps // 6) == 0 or i == a.steps:
            s = score(w, valid)
            log.append({"step": i, "loss": float(value), "held_out": s})
            print(i, f"loss {float(value):.5f}", json.dumps(s), flush=True)
    os.makedirs(a.out)
    mx.save_safetensors(os.path.join(a.out, "light.safetensors"), w)
    w = export(a.out, w, counts)
    print("exported", json.dumps(score(w, valid)), flush=True)
    results = {"args": vars(a), "log": log, "exported": score(w, valid), "train": score(w, batch_of(train, mx.arange(0, min(total, 1 << 21))))}
    print("train", json.dumps(results["train"]), flush=True)
    for folder in a.held:
        for path in sorted(glob.glob(os.path.join(folder, "*.records"))):
            d = load([path], joint, offsets)
            name = os.path.basename(path)[:-len(".records")]
            results[name] = {"baked": score(dict(w, vertex=baked), d, False), "network": score(w, d)}
            print(f"{name:14s}", json.dumps(results[name]), flush=True)

    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
