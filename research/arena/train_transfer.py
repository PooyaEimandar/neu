"""Build the light-transfer field (NEUVOL05) from path-traced light, split by lamp group.

volume_transfer_capture stores ten square-root HDR responses per sample: four
views with every lamp on (straight on, distant and grazing, in a contact
shadow, by a muzzle flash), then the ordinary view with one lamp group out:
each of the four ceiling banks nearest to the sample (by grid parity), every
other bank, and every lamp on walls, gantries and canopy. The fourth half of the
first response is 0 where another solid hides the sample. Those of the next
three hold the square root of the light that falls on the sample, as a white
surface would send it back; floors and monitors have none. Hidden samples stay
out of training and scores and store what their nearest neighbour in sight does, so
that filtering across the edge of a solid finds no black.

The field has three parts. Learned 8-bit codes and the original decoder give
the colour with every lamp on. A baked transfer layer gives the share of that
light each group brings, at a quarter of each chart's resolution: eight bytes
for every 4 x 4 samples, one share per bank group and one per channel for
the strips, whose zones are tinted. Light adds linearly, so the runtime takes
out each group's share times the part of it that is dead. Lighting varies
far more slowly than the surface, so the shares need no codes of their own.
After the shares of each chart that is not a floor comes the light that falls
on it, at the same resolution: three mantissas and the exponent they share.
The shader multiplies it with the colour of the pixel (wallColor() in
frontline_map.metal), and the wall network takes the result.

Charts split three ways: every 11th valid chart is the test set that
volume_transfer_check reports as held out, the next 11th the validation set
that picks among seeds, the rest train.
"""
import argparse
import json
import struct
import sys
import time
import zlib
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

ARENA = neu.ARENA
MAGIC = b"NEUVOL05"
RESPONSES = 10
BLOCK = 4        # samples per transfer texel along each chart axis
NONE = 0xffffffff
LUMA = np.array([.2126, .7152, .0722], "f4")


def checksum(data):
    """The layout signature: neu_pyramid_checksum()."""
    value = 0xcbf29ce484222325
    for word, in struct.iter_unpack("<Q", data):
        value = ((word ^ value) * 0x100000001b3) & 0xffffffffffffffff
    return (value ^ (value >> 32)) & 0xffffffff


def capture(root):
    """The responses per sample, the layout and the charts of a capture."""
    count, offset, signature = map(int, (root / "layout.txt").read_text().split())
    grid = (root / "grid.bin").read_bytes()
    file = root / "response.f16"
    if checksum(grid) != signature or file.stat().st_size != count * RESPONSES * 8:
        raise ValueError(f"{root} does not hold a whole capture")
    # The file stays as it is: calm() changes a private copy.
    data = np.memmap(file, "<f2", "c").reshape(-1, RESPONSES, 4)
    sheets = np.frombuffer(grid, "<f4", offset=offset).reshape(-1, 12)
    starts = sheets[:, 6].view("<u4")
    sizes = (sheets[:, 4] * sheets[:, 5]).astype(int) * np.choose(sheets[:, 11].astype(int), [1, 1, 2, 9])
    valid = np.flatnonzero((starts < count - 1) & (sizes > 0))
    if sizes[valid].sum() != count - 1:
        raise ValueError("The charts do not tile the samples")
    calm(root, data)
    return data, signature, starts, sizes, valid


def images(root):
    """Every image of the capture's charts: first sample, width and height."""
    count, offset, _ = map(int, (root / "layout.txt").read_text().split())
    sheets = np.frombuffer((root / "grid.bin").read_bytes(), "<f4", offset=offset).reshape(-1, 12)
    for s in sheets:
        w, h, start = int(s[4]), int(s[5]), int(s[6:7].view("<u4")[0])
        if start != count - 1:
            for k in range({3: 9, 2: 2}.get(int(s[11]), 1)):
                yield start + k * w * h, w, h


def box(x, reach):
    """The sums over the samples up to `reach` away along both axes of an image."""
    for axis in (0, 1):
        pad = [(reach + 1, reach) if k == axis else (0, 0) for k in range(3)]
        sums = np.cumsum(np.pad(x, pad), axis=axis)
        at = np.arange(x.shape[axis])
        x = np.take(sums, at + 2 * reach + 1, axis) - np.take(sums, at, axis)
    return x


FOG = np.array([.128, .145, .171])  # arenaFog() in frontline_reference.metal
NEAR, FAR = .0038 * 3, .0038 * 18   # and its share in the straight and the grazing view


def calm(root, data, reach=2):
    """Average what the grazing view adds to the straight one over the samples
    around each. Few paths find a lamp in a narrow highlight. Those few leave
    bright specks, and the codes, which all views share, would show them in the
    straight view too."""
    for start, w, h in images(root):
        x = np.asarray(data[start:start + w * h, :2]).astype("f8").reshape(h, w, 2, 4)
        seen = x[..., 0, 3:] != 0
        # Without the fog, what a surface gives off by itself cancels out.
        lit = (x[..., 0, :3] ** 2 - NEAR * FOG) / (1 - NEAR)
        more = ((x[..., 1, :3] ** 2 - FAR * FOG) / (1 - FAR) - lit) * seen
        more = box(more, reach) / np.maximum(box(seen.astype("f8"), reach), 1)
        far = np.maximum(lit + more, 0) * (1 - FAR) + FAR * FOG
        data[start:start + w * h, 1, :3] = (np.sqrt(far) * seen).reshape(-1, 3)


def in_sight(data):
    """Whether anybody can see each sample."""
    return np.asarray(data[:, 0, 3]) != 0


def stand_ins(root, sight):
    """For every sample the one it takes its light from: itself where somebody
    sees it, else its nearest neighbour in the image that somebody does."""
    out = np.arange(len(sight))
    for start, w, h in images(root):
        seen = sight[start:start + w * h]
        if seen.all() or not seen.any():
            continue
        near = np.where(seen, np.arange(w * h), -1).reshape(h, w)
        # Jump flooding: twice from the largest step down is exact enough.
        y, x = np.mgrid[:h, :w]
        steps = [1 << k for k in range(max(w, h).bit_length() - 1, -1, -1)]

        def gap(at):
            return np.where(at < 0, 1 << 40, (at % w - x) ** 2 + (at // w - y) ** 2)

        best = gap(near)
        for step in steps + steps[-2:]:
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    moved = near[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]
                    far = gap(moved)
                    near = np.where(far < best, moved, near)
                    best = np.minimum(far, best)
        out[start:start + w * h] = start + near.ravel()
    return out


class Field(nn.Module):
    """The original field: codes from the four views, decoded with the
    controls for angle, range, shadow and flash."""

    def __init__(self, code=4, quantize=True):
        super().__init__()
        self.code = code
        self.quantize = quantize
        self.enc = [nn.Linear(12, 32), nn.Linear(32, 16), nn.Linear(16, code)]
        self.dec = [nn.Linear(code + 4, 24), nn.Linear(24, 24), nn.Linear(24, 3)]

    def encode(self, x):
        for layer in self.enc[:-1]:
            x = nn.leaky_relu(layer(x), negative_slope=.1)
        return mx.sigmoid(self.enc[-1](x))

    def __call__(self, x, pose):
        z = self.encode(x)
        if self.quantize:
            z = z + mx.stop_gradient(mx.round(z * 255) / 255 - z)
        h = mx.concatenate([z * 2 - 1, pose], axis=-1)
        for layer in self.dec[:-1]:
            h = nn.leaky_relu(layer(h), negative_slope=.1)
        return self.dec[-1](h)


def view(batch, pose):
    """The four views blended by the controls."""
    base, distant, contact, flash = (batch[..., 3 * k:3 * k + 3] for k in range(4))
    grazing, distance, shadow, fire = (pose[..., k:k + 1] for k in range(4))
    target = base + (.65 * grazing + .35 * distance) * (distant - base) + shadow * (contact - base)
    return mx.maximum(0, target + fire * (flash - base))


def objective(net, batch, pose):
    err = net(batch, pose) - view(batch, pose)
    return mx.mean(mx.sqrt(err * err + .000003) + 1.5 * err * err)


VIEWS = [("front", [0., 0., 0., 0.]), ("distant", [1., 1., 0., 0.]),
         ("shadow", [0., 0., 1., 0.]), ("flash", [0., 0., 0., 1.])]


def splits(valid):
    test = valid[::11]
    validation = valid[5::11]
    return np.setdiff1d(valid, np.concatenate([test, validation])), validation, test


def rows(data, indices):
    return mx.array(data[indices, :4, :3].reshape(-1, 12).astype("f"))


def scores(net, check):
    stats = {}
    for name, pose in VIEWS:
        p = mx.broadcast_to(mx.array(pose), (len(check), 4))
        stats[name] = mx.mean(mx.abs(net(check, p) - view(check, p))).item()
    return stats


def train(data, sight, starts, sizes, valid, seed, code, quantize, steps, earlier=None):
    def sample(random, charts, n):
        indices = random.choice(charts, 2 * n, p=sizes[charts] / sizes[charts].sum())
        rows = starts[indices] + random.integers(sizes[indices])
        rows = rows[sight[rows]][:n]
        if len(rows) != n:
            raise ValueError("Too few of the samples are in sight")
        return rows

    learn, validation, test = splits(valid)
    training = rows(data, sample(np.random.default_rng(seed), learn, 1200000))
    # The same rows for every seed, or the choice between them would partly
    # be one between samples.
    shared = np.random.default_rng(0)
    checks = {"validation": rows(data, np.sort(sample(shared, validation, 65536))),
              "test": rows(data, np.sort(sample(shared, test, 65536)))}
    mx.random.seed(seed)
    model = Field(code, quantize)
    if earlier:
        model.load_weights(str(earlier / "volume.safetensors"))
    # Networks that fit already only need small steps.
    opt = optim.Adam(.00075 if earlier else .003)
    grad = nn.value_and_grad(model, objective)
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        at = mx.random.randint(0, len(training), (8192,))
        # Favor ordinary views with no shadow or flash. Include up-close
        # muzzle and contact examples so those states stay responsive.
        pose = mx.random.uniform(shape=(8192, 4))
        pose = mx.clip(pose * mx.array([1., 1., 4., 6.]) - mx.array([0., 0., 3., 5.]), 0, 1)
        loss, grads = grad(model, training[at], pose)
        opt.update(model, grads)
        return loss

    start = time.time()
    for i in range(steps):
        if i in (steps * 16 // 25, steps * 9 // 10):
            opt.learning_rate = opt.learning_rate * .25
        loss = step()
        mx.eval(state)
        if i % (steps // 5) == 0:
            print(i, loss.item(), flush=True)
    stats = {"seed": seed, "code_bytes": code, "quantized": quantize, "steps": steps,
             "training_rows": len(training), "train_seconds": round(time.time() - start, 1)}
    for name, check in checks.items():
        stats[name] = scores(model, check)
    return model, stats


def sheet_table(root):
    """The transfer layer's start for each sheet, in four-byte words from
    the start of the codes, as volume.c lays it out, and the images it
    holds in order: first sample, width, height and the bytes of a texel,
    eight for the shares and four for the light."""
    count, offset, _ = map(int, (root / "layout.txt").read_text().split())
    sheets = np.frombuffer((root / "grid.bin").read_bytes(), "<f4", offset=offset).reshape(-1, 12)
    table, items, at = [], [], count + len(sheets)
    for s in sheets:
        w, h, start = int(s[4]), int(s[5]), int(s[6:7].view("<u4")[0])
        variants = {3: 9, 2: 2}.get(int(s[11]), 1)
        if start == count - 1 or variants == 9:
            table.append(NONE)
            continue
        table.append(at)
        # The floors, 1 and 22, hold no light.
        for channels in (8,) if s[7] in (1, 22) else (8, 4):
            items += [(start + k * w * h, w, h, channels) for k in range(variants)]
            at += channels // 4 * variants * -(-w // BLOCK) * -(-h // BLOCK)
    return np.array(table, "<u4"), items


def shares(x):
    """Per channel share of the ordinary view's light that each group brings."""
    lit = x[..., 0, :] ** 2 + 1e-3
    return 1 - (x[..., 4:, :] ** 2 + 1e-3) / lit[..., None, :]


def shrink(x, block):
    """The mean of each block x block samples of an image."""
    h, w, channels = x.shape
    lh, lw = -(-h // block), -(-w // block)
    padded = np.pad(x, ((0, lh * block - h), (0, lw * block - w), (0, 0)), mode="edge")
    return padded.reshape(lh, block, lw, block, channels).mean(axis=(1, 3))


def shared_exponent(light):
    """Light as three mantissas and the exponent they share, plus 128: lightTexel() in volume.metal."""
    _, exponent = np.frexp(light.max(-1))
    exponent = np.maximum(exponent, -127)
    mantissas = np.clip(np.rint(np.ldexp(light, 8 - exponent[..., None])), 0, 255)
    return np.concatenate([mantissas, exponent[..., None] + 128], -1).astype("u1")


def transfer_texels(data, items, source, block=BLOCK):
    """The bytes of each image in turn. Shares take eight for each block x
    block samples: the luminance share of each bank group, then the strips'
    share per channel. The light that falls on the samples takes four."""
    out = []
    for start, w, h, channels in items:
        x = data[source[start:start + w * h]].astype("f4").reshape(h, w, RESPONSES, 4)
        if channels == 4:
            out.append(shared_exponent(shrink(x[..., 1:4, 3] ** 2, block)).reshape(-1))
            continue
        s = shares(x[..., :3])
        packed = np.concatenate([s[..., :5, :] @ LUMA, s[..., 5, :]], axis=-1)
        out.append(np.rint(np.clip(shrink(packed, block), 0, 1) * 255).astype("u1").reshape(-1))
    return np.concatenate(out)


def transfer_error(data, items, source, block, count=300, seed=3):
    """Square-root HDR error of one group out, through the layer at this
    block size, over the samples it changes: a direct bank, the strips."""
    random = np.random.default_rng(seed)
    items = [item for item in items if item[3] == 8]
    errors = {"bank": [0., 0], "strips": [0., 0]}
    for index in random.choice(len(items), min(count, len(items)), replace=False):
        start, w, h, _ = items[index]
        x = data[start:start + w * h, :, :3].astype("f4").reshape(h, w, RESPONSES, 3)
        seen = np.asarray(data[start:start + w * h, 0, 3]).reshape(h, w) != 0
        s = shares(x)
        low = transfer_texels(data, [items[index]], source, block).reshape(-(-h // block), -(-w // block), 8) / 255
        # Bilinear between texel centres, as transferLeft reads the layer.
        ys = np.clip((np.arange(h) + .5) / block - .5, 0, low.shape[0] - 1)
        xs = np.clip((np.arange(w) + .5) / block - .5, 0, low.shape[1] - 1)
        y0, x0 = ys.astype(int), xs.astype(int)
        y1, x1 = np.minimum(y0 + 1, low.shape[0] - 1), np.minimum(x0 + 1, low.shape[1] - 1)
        fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
        up = (low[y0][:, x0] * (1 - fy) * (1 - fx) + low[y0][:, x1] * (1 - fy) * fx
              + low[y1][:, x0] * fy * (1 - fx) + low[y1][:, x1] * fy * fx)
        lit = x[..., 0, :] ** 2
        for name, k, got in (("bank", 0, up[..., 0:1]), ("strips", 5, up[..., 5:8])):
            want = np.sqrt(np.maximum(lit * (1 - s[..., k, :]), 0))
            moved = seen & (np.abs(want - x[..., 0, :]).max(-1) > .004)
            err = np.abs(np.sqrt(np.maximum(lit * (1 - got), 0)) - want).mean(-1)
            errors[name][0] += err[moved].sum()
            errors[name][1] += moved.sum()
    return {name: total / max(n, 1) for name, (total, n) in errors.items()}


def decoder_bytes(net):
    body = bytearray()
    for layer in net.dec:
        rows = np.vstack([np.array(layer.weight).T, np.array(layer.bias)])
        if rows.shape[1] == 3:
            rows = np.pad(rows, ((0, 0), (0, 1)))
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite decoder weight")
        body.extend(rows.astype("<f2").tobytes())
    return body


def encode(net, data, indices):
    codes = np.rint(np.array(net.encode(rows(data, indices))) * 255)
    if not np.isfinite(codes).all():
        raise ValueError("Invalid learned field codes")
    return codes.astype("u1")


def export(root, net, data, source, signature, codes=None):
    """Write world.neuv: the decoder, the codes (encoded here unless given),
    then the transfer layer from this capture."""
    if net.code != 4 or not net.quantize:
        raise ValueError("The runtime reads four 8-bit codes per sample")
    body = decoder_bytes(net)
    if codes is None:
        for start in range(0, len(data), 131072):
            body.extend(encode(net, data, source[start:start + 131072]).tobytes())
    else:
        body.extend(codes.tobytes())
    table, items = sheet_table(root)
    body.extend(table.tobytes())
    body.extend(transfer_texels(data, items, source).tobytes())
    body.extend(bytes((-len(body)) % 8))
    header = MAGIC + struct.pack("<II", signature, zlib.crc32(body))
    tmp = root / "world.neuv.partial"
    tmp.write_bytes(header + bytes(body))
    tmp.replace(root / "world.neuv")
    print("Exported", len(body) + len(header), "bytes", flush=True)


def refresh_floor(root, data, source, signature):
    """Re-encode the hall ribbons with the installed encoder, keep every other
    code and rebuild the transfer layer from the new capture."""
    count, offset, _ = map(int, (root / "layout.txt").read_text().split())
    net = Field()
    net.load_weights(str(root / "volume.safetensors"))
    weights = decoder_bytes(net)
    original = neu.model(root / "world.neuv").read_bytes()
    layout, digest = struct.unpack("<II", original[8:16])
    body = original[16:]
    if (not neu.tagged(original, MAGIC) or layout != signature or digest != zlib.crc32(body)
            or body[:len(weights)] != weights):
        raise ValueError("Checkpoint, field and capture must match for a floor refresh")
    codes = np.frombuffer(body, "u1", count=count * 4, offset=len(weights)).reshape(-1, 4).copy()
    sheets = np.frombuffer((root / "grid.bin").read_bytes(), "<f4", offset=offset).reshape(-1, 12)
    floor, = sheets[sheets[:, 7] == 1]
    w, h = map(int, floor[4:6])
    start = int(floor[6:7].view("<u4")[0])
    # Same chart coordinates as teacherPoint.
    x = floor[0] + (np.arange(w) + .5) / floor[2]
    z = floor[1] + (np.arange(h) + .5) / floor[3]
    indices = (start + np.flatnonzero(np.abs(np.abs(z) - 13.11) < .45)[:, None] * w
               + np.flatnonzero(np.abs(x) > 5.)).ravel()
    updated = encode(net, data, source[indices])
    print(f"Hall floor | {np.count_nonzero(np.any(codes[indices] != updated, axis=1))} changed of "
          f"{len(indices)} selected field samples")
    codes[indices] = updated
    export(root, net, data, source, signature, codes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ARENA / "frontline-volume-09",
                        help="capture folder from volume_transfer_capture")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1401, 7, 21, 99, 2027])
    parser.add_argument("--code", type=int, default=4, help="code bytes per sample")
    parser.add_argument("--float-code", action="store_true", help="train without 8-bit codes")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--earlier", type=Path,
                        help="go on from the networks of this field, for an arena that has changed little")
    parser.add_argument("--report", type=Path, help="write the scores here and export nothing")
    parser.add_argument("--blocks", action="store_true", help="score the transfer layer at each block size")
    parser.add_argument("--cpu", action="store_true", help="train on the CPU, for a busy GPU")
    parser.add_argument("--refresh-floor", action="store_true",
                        help="re-encode only the hall ribbons with the installed encoder")
    args = parser.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    root = args.root.resolve()
    data, signature, starts, sizes, valid = capture(root)
    sight = in_sight(data)
    source = stand_ins(root, sight)
    print(f"{np.count_nonzero(~sight)} of {len(data)} samples are out of sight", flush=True)
    if args.refresh_floor:
        refresh_floor(root, data, source, signature)
        raise SystemExit
    if args.blocks:
        _, items = sheet_table(root)
        for block in (1, 2, 4, 8):
            print(json.dumps({"block": block, "bytes_per_sample": 8 / block ** 2,
                              **transfer_error(data, items, source, block)}), flush=True)
        raise SystemExit
    runs = []
    best = None
    for seed in args.seeds:
        model, stats = train(data, sight, starts, sizes, valid, seed, args.code, not args.float_code, args.steps,
                             args.earlier)
        stats["validation_mean"] = float(np.mean(list(stats["validation"].values())))
        print(json.dumps(stats), flush=True)
        runs.append(stats)
        if best is None or stats["validation_mean"] < best[0]:
            best = (stats["validation_mean"], seed, model)
    _, seed, model = best
    summary = {"chosen_seed": seed, "runs": runs}
    if args.earlier:
        summary["earlier"] = args.earlier.name
    if args.report:
        args.report.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        model.save_weights(str(root / "volume.safetensors"))
        (root / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
        export(root, model, data, source, signature)
