"""Build the codebook field (NEUVOL06) from the light-transfer field (NEUVOL05).

NEUVOL05 stores four learned bytes for each of its 16.3 million samples:
65.1 MB of codes on the GPU. The codes crowd into dense clusters, so a table
of 65,536 whole codes and a two-byte index per sample hold them in half the
memory and bandwidth. This script:

1. clusters the distinct codes of NEUVOL05, weighted by how often each
   occurs, with k-means, and rounds the centres to bytes;
2. picks for every sample, among the CANDIDATES entries nearest its own code,
   the one whose decoded light is closest to the teacher's in the four
   captured views: the codebook's encoder;
3. fine-tunes the decoder and the table on the training charts with those
   indices fixed, then picks again (--rounds), and keeps the round that
   scores best on the validation charts;
4. orders the table along a 4-D Hilbert curve, so that similar codes get
   nearby indices and neighbouring samples read nearby entries;
5. writes NEUVOL06: the decoder, the table, the indices and the NEUVOL05
   transfer layer, unchanged.

The charts split as train_transfer.py splits them; only the training charts
train. Validation and test scores are over every sample in sight of those
charts; samples out of sight take the entry of their nearest neighbour there.

    python3 research/arena/train_codebook.py

File layout, little-endian. The GPU's code buffer starts at the table, and
the transfer table's word offsets count from there.

    0   "NEUVOL06", u32 layout signature, u32 CRC-32 of everything after
    16  the decoder: 1,832 bytes of FP16, as NEUVOL05
        u32 entries (1 to 65,536), u32 zero
        entries x 4 bytes: the table of codes
        samples x u16: each sample's entry, zero-padded to four bytes
        the transfer table and layer of NEUVOL05
        zero padding to eight bytes
"""
import argparse
import json
import shutil
import struct
import time
import zlib
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from train_transfer import (BLOCK, NONE, VIEWS, Field, capture, decoder_bytes, in_sight, neu, sheet_table, splits,
                            stand_ins, view)

ARENA = neu.ARENA
SOURCE = b"NEUVOL05"
MAGIC = b"NEUVOL06"
WEIGHTS = 1832
CANDIDATES = 16
# The assignment's weight on each of VIEWS: most of a frame is the ordinary
# and the distant view; shadow and flash are rarer.
VIEW_WEIGHTS = np.array([1., 1., .5, .5], "f4")
# The study's three views (field_codebooks.py): ordinary, oblique, shadowed.
CHANGE_POSES = [[0., 0., 0., 0.], [.8, .6, 0., 0.], [0., 0., 1., 0.]]


def read_source(root, count):
    """The decoder, the codes and the transfer table and layer of NEUVOL05."""
    path = neu.model(root / "world.neuv")
    file = path.read_bytes()
    signature, digest = struct.unpack("<II", file[8:16])
    if not neu.tagged(file, SOURCE) or digest != zlib.crc32(file[16:]):
        raise ValueError(f"{path} is not an intact NEUVOL05 field")
    table, items = sheet_table(root)
    words = len(table) + sum(size // 4 * -(-w // BLOCK) * -(-h // BLOCK) for _, w, h, size in items)
    at = 16 + WEIGHTS + count * 4
    layer = np.frombuffer(file, "<u4", words, at)
    if not np.array_equal(layer[:len(table)], table):
        raise ValueError("The field's transfer table does not match its layout")
    codes = np.frombuffer(file, "u1", count * 4, 16 + WEIGHTS).reshape(count, 4)
    return signature, file[16:16 + WEIGHTS], codes, layer.copy(), len(table)


def load_decoder(weights):
    """Field.dec from the FP16 rows decoder_bytes() writes."""
    net = Field()
    rows = np.frombuffer(weights, "<f2").astype("f4")
    at = 0
    for layer, (n_in, n_out, width) in zip(net.dec, [(8, 24, 24), (24, 24, 24), (24, 3, 4)]):
        block = rows[at:at + (n_in + 1) * width].reshape(n_in + 1, width)[:, :n_out]
        layer.weight = mx.array(block[:n_in].T.copy())
        layer.bias = mx.array(block[n_in].copy())
        at += (n_in + 1) * width
    return net.dec


def decode(dec, z, pose):
    """The runtime decoder: z in -1..1, square-root HDR clamped as volume.metal clamps it."""
    h = mx.concatenate([z, mx.broadcast_to(mx.array(pose, mx.float32), (z.shape[0], 4))], 1)
    for layer in dec[:-1]:
        h = nn.leaky_relu(layer(h), negative_slope=.1)
    return mx.clip(dec[-1](h), 0, 3)


def latent(codes):
    return mx.array(codes).astype(mx.float32) * (2 / 255) - 1


def nearest(points, centres, top=1, chunk=2048):
    """Nearest `top` centres of each point and the squared distance to the
    first. Both sides are centred on zero so float32 sums stay exact."""
    c = mx.array(centres.astype("f4") - 127.5)
    cc = mx.sum(c * c, 1)
    index, distance = [], []
    for i in range(0, len(points), chunk):
        p = mx.array(points[i:i + chunk].astype("f4") - 127.5)
        d = cc[None, :] - 2 * (p @ c.T)
        if top == 1:
            j = mx.argmin(d, 1)[:, None]
        else:
            j = mx.argpartition(d, top - 1, 1)[:, :top]
            j = mx.take_along_axis(j, mx.argsort(mx.take_along_axis(d, j, 1), 1), 1)
        dist = mx.take_along_axis(d, j[:, :1], 1)[:, 0] + mx.sum(p * p, 1)
        mx.eval(j, dist)
        index.append(np.array(j))
        distance.append(np.array(dist))
    index = np.concatenate(index)
    return (index[:, 0] if top == 1 else index), np.maximum(np.concatenate(distance), 0)


def kmeans(points, weights, k, iterations, seed):
    """Weighted Lloyd iterations over the distinct codes, rounded to bytes.
    Empty clusters and centres that round onto another move to the codes
    that cost the most."""
    random = np.random.default_rng(seed)
    centres = points[random.choice(len(points), k, replace=False, p=weights / weights.sum())].astype("f4")
    for it in range(iterations):
        start = time.time()
        index, distance = nearest(points, centres)
        mass = np.bincount(index, weights, minlength=k)
        sums = np.stack([np.bincount(index, weights * points[:, c], minlength=k) for c in range(4)], 1)
        moved = mass > 0
        centres[moved] = (sums[moved] / mass[moved, None]).astype("f4")
        empty = np.flatnonzero(~moved)
        if len(empty):
            centres[empty] = points[np.argsort(-weights * distance)[:len(empty)]]
        print(f"k-means {it} | mean code error {np.sqrt(distance) @ weights / weights.sum():.4f} of 255 | "
              f"{len(empty)} empty | {time.time() - start:.1f} s", flush=True)
    book = np.clip(np.rint(centres), 0, 255).astype("u1")
    for _ in range(4):
        _, first = np.unique(book.view("<u4")[:, 0], return_index=True)
        repeated = np.setdiff1d(np.arange(k), first)
        if not len(repeated):
            break
        _, distance = nearest(points, book)
        book[repeated] = points[np.argsort(-weights * distance)[:len(repeated)]]
    if len(np.unique(book.view("<u4"))) != k:
        raise ValueError("The codebook has repeated entries")
    return book


def hilbert(points, bits=8):
    """Each point's index along a Hilbert curve through the cube of side
    2**bits in as many dimensions as it has coordinates (Skilling, 2004)."""
    x = [points[:, i].astype(np.uint64) for i in range(points.shape[1])]
    q = 1 << (bits - 1)
    while q > 1:
        p = q - 1
        for i in range(len(x)):
            high = (x[i] & q) != 0
            swap = np.where(high, 0, (x[0] ^ x[i]) & p).astype(np.uint64)
            x[0] = np.where(high, x[0] ^ p, x[0] ^ swap)
            if i:
                x[i] = x[i] ^ swap
        q >>= 1
    for i in range(1, len(x)):
        x[i] = x[i] ^ x[i - 1]
    t = np.zeros_like(x[0])
    q = 1 << (bits - 1)
    while q > 1:
        t = np.where((x[-1] & q) != 0, t ^ (q - 1), t)
        q >>= 1
    x = [v ^ t for v in x]
    h = np.zeros_like(x[0])
    for b in range(bits - 1, -1, -1):
        for v in x:
            h = (h << np.uint64(1)) | ((v >> np.uint64(b)) & np.uint64(1))
    return h


def targets(data, rows):
    """The four VIEWS of each row as the trainers blend them: (n, 4, 3)."""
    batch = mx.array(data[rows, :4, :3].reshape(len(rows), 12).astype("f4"))
    return mx.stack([view(batch, mx.broadcast_to(mx.array(p), (len(rows), 4))) for _, p in VIEWS], 1)


def assign(data, dec, book, candidates, inverse, chunk=1 << 18):
    """For every sample, the candidate entry of its code whose decoded VIEWS
    are nearest the teacher's."""
    z = latent(book)
    table = mx.stack([decode(dec, z, p) for _, p in VIEWS], 1)
    weights = mx.array(VIEW_WEIGHTS)[None, None, :, None]
    out = np.empty(len(inverse), "<u2")
    for i in range(0, len(inverse), chunk):
        rows = np.arange(i, min(i + chunk, len(inverse)))
        cand = mx.array(candidates[inverse[rows]].astype("i4"))
        err = mx.sum(mx.abs(table[cand] - targets(data, rows)[:, None]) * weights, (2, 3))
        pick = mx.take_along_axis(cand, mx.argmin(err, 1)[:, None], 1)[:, 0]
        out[rows] = np.array(pick)
    return out


def errors(data, dec, codes, rows, chunk=1 << 18):
    """Mean absolute error against the teacher in each of VIEWS, over rows."""
    total = np.zeros(len(VIEWS))
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        z = latent(codes(r))
        want = targets(data, r)
        for k, (_, p) in enumerate(VIEWS):
            total[k] += mx.sum(mx.abs(decode(dec, z, p) - want[:, k])).item()
    return {name: total[k] / (3 * len(rows)) for k, (name, _) in enumerate(VIEWS)}


def change(dec_a, codes_a, dec_b, codes_b, count, chunk=1 << 20):
    """field_codebooks.py's measure: the mean change in decoded light from A to B."""
    total = np.zeros(len(CHANGE_POSES))
    for i in range(0, count, chunk):
        r = np.arange(i, min(i + chunk, count))
        za, zb = latent(codes_a(r)), latent(codes_b(r))
        for k, p in enumerate(CHANGE_POSES):
            total[k] += mx.sum(mx.abs(decode(dec_a, za, p) - decode(dec_b, zb, p))).item()
    return [t / (3 * count) for t in total]


class Book(nn.Module):
    """The table, trained as bytes with a straight-through estimator, and
    the decoder."""

    def __init__(self, book, dec):
        super().__init__()
        self.table = mx.array(book.astype("f4") / 255)
        self.dec = dec

    def __call__(self, index, pose):
        z = self.table[index]
        z = z + mx.stop_gradient(mx.round(z * 255) / 255 - z)
        h = mx.concatenate([z * 2 - 1, pose], -1)
        for layer in self.dec[:-1]:
            h = nn.leaky_relu(layer(h), negative_slope=.1)
        return self.dec[-1](h)

    def bytes(self):
        return np.clip(np.rint(np.array(self.table) * 255), 0, 255).astype("u1")


def finetune(book, dec, data, index, learn, steps, seed):
    """Fit the table and the decoder to the teacher on the training samples
    with every sample's entry fixed, as train_transfer.py fits the field."""
    model = Book(book, dec)
    rows = np.sort(learn)
    teacher = mx.array(data[rows, :4, :3].reshape(len(rows), 12))
    picks = mx.array(index[rows].astype("i4"))
    mx.random.seed(seed)
    opt = optim.Adam(5e-4)

    def loss(net, at, pose):
        err = net(picks[at], pose) - view(teacher[at].astype(mx.float32), pose)
        return mx.mean(mx.sqrt(err * err + .000003) + 1.5 * err * err)

    grad = nn.value_and_grad(model, loss)
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        at = mx.random.randint(0, len(rows), (8192,))
        pose = mx.random.uniform(shape=(8192, 4))
        pose = mx.clip(pose * mx.array([1., 1., 4., 6.]) - mx.array([0., 0., 3., 5.]), 0, 1)
        value, grads = grad(model, at, pose)
        opt.update(model, grads)
        return value

    for i in range(steps):
        if i in (steps * 16 // 25, steps * 9 // 10):
            opt.learning_rate = opt.learning_rate * .25
        value = step()
        mx.eval(state)
        if i % max(1, steps // 5) == 0:
            print(f"fine-tune {i} | loss {value.item():.6f}", flush=True)
    # Round the decoder to FP16 as the file stores it.
    for layer in model.dec:
        layer.weight = layer.weight.astype(mx.float16).astype(mx.float32)
        layer.bias = layer.bias.astype(mx.float16).astype(mx.float32)
    return model.bytes(), model.dec


def frozen(dec):
    """A copy of the decoder as the file stores it, which fine-tuning leaves alone."""
    net = Field()
    net.dec = dec
    return load_decoder(bytes(decoder_bytes(net)))


def export(out, signature, dec, book, index, layer, sheets, count):
    """Write NEUVOL06 as the module docstring lays it out."""
    entries = len(book)
    base = entries + (count + 1) // 2
    table = layer[:sheets].astype("<u8")
    table = np.where(table == NONE, NONE, table - count + base).astype("<u4")
    net = Field()
    net.dec = dec
    body = bytearray(decoder_bytes(net))
    body.extend(struct.pack("<II", entries, 0))
    body.extend(book.tobytes())
    body.extend(index.astype("<u2").tobytes())
    body.extend(bytes((-len(body)) % 4))
    body.extend(table.tobytes())
    body.extend(layer[sheets:].astype("<u4").tobytes())
    body.extend(bytes((-len(body)) % 8))
    header = MAGIC + struct.pack("<II", signature, zlib.crc32(body))
    tmp = out / "world.neuv.partial"
    tmp.write_bytes(header + bytes(body))
    tmp.replace(out / "world.neuv")
    return len(header) + len(body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ARENA / "frontline-volume-09",
                        help="NEUVOL05 field with its volume_transfer_capture")
    parser.add_argument("--out", type=Path, default=ARENA / "frontline-volume-10")
    parser.add_argument("--entries", type=int, default=65536)
    parser.add_argument("--iterations", type=int, default=24, help="k-means iterations")
    parser.add_argument("--rounds", type=int, default=2, help="fine-tune and assign again this often")
    parser.add_argument("--steps", type=int, default=6000, help="fine-tuning steps a round")
    parser.add_argument("--seed", type=int, default=1401)
    parser.add_argument("--cpu", action="store_true", help="run on the CPU, for a busy GPU")
    args = parser.parse_args()
    if not 1 <= args.entries <= 65536:
        raise SystemExit("A two-byte index holds at most 65,536 entries")
    if args.cpu:
        mx.set_default_device(mx.cpu)
    root, out = args.root.resolve(), args.out.resolve()
    if out == root:
        raise SystemExit("Write the codebook field to its own folder")
    data, signature, starts, sizes, valid = capture(root)
    count = len(data)
    signature, weights, codes, layer, sheets = read_source(root, count)
    source = load_decoder(weights)
    learn, validation, test = splits(valid)
    seen = in_sight(data)
    source_of = stand_ins(root, seen)
    groups = {}
    for name, charts in (("learn", learn), ("validation", validation), ("test", test)):
        rows = np.concatenate([np.arange(starts[c], starts[c] + sizes[c]) for c in charts])
        groups[name] = rows[seen[rows]]
    start = time.time()
    distinct, inverse, weight = np.unique(codes.view("<u4")[:, 0], return_inverse=True, return_counts=True)
    points = distinct.view("u1").reshape(-1, 4)
    print(f"{count} codes, {len(points)} distinct", flush=True)
    book = kmeans(points, weight.astype("f8"), args.entries, args.iterations, args.seed)
    closest, _ = nearest(points, book)
    index = closest[inverse].astype("<u2")
    stats = {"entries": args.entries, "kmeans_iterations": args.iterations, "seed": args.seed,
             "distinct_codes": int(len(points)), "candidates": CANDIDATES}
    exact = lambda r: codes[r]
    stats["nearest"] = {"change": change(source, exact, source, lambda r: book[index[r]], count)}
    candidates, _ = nearest(points, book, CANDIDATES)
    # Fine-tuning trains its own copy; the source decoder stays as it is.
    dec = load_decoder(weights)
    best = None
    for round_ in range(args.rounds + 1):
        index = assign(data, dec, book, candidates, inverse)[source_of]
        report = {"change": change(source, exact, dec, lambda r: book[index[r]], count)}
        for name in ("validation", "test"):
            report[name] = errors(data, dec, lambda r: book[index[r]], groups[name])
        report["validation_mean"] = float(np.mean(list(report["validation"].values())))
        stats[f"round_{round_}"] = report
        print(json.dumps({f"round {round_}": report}), flush=True)
        if best is None or report["validation_mean"] < best[0]:
            best = (report["validation_mean"], round_, book.copy(), frozen(dec), index.copy())
        if round_ == args.rounds:
            break
        book, dec = finetune(book, dec, data, index, groups["learn"], args.steps, args.seed + round_)
        if len(np.unique(book.view("<u4"))) != len(book):
            print("Fine-tuning made two entries equal; they stay as they are", flush=True)
    _, stats["chosen_round"], book, dec, index = best
    stats["source"] = {name: errors(data, source, exact, groups[name]) for name in ("validation", "test")}
    order = np.argsort(hilbert(book), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    book, index = book[order], rank[index].astype("<u2")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("layout.txt", "grid.bin"):
        shutil.copyfile(root / name, out / name)
    size = export(out, signature, dec, book, index, layer, sheets, count)
    stats["bytes"] = size
    stats["seconds"] = round(time.time() - start, 1)
    (out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({"source": stats["source"], "bytes": size}), flush=True)
    print(f"Exported {out / 'world.neuv'}: {size} bytes", flush=True)


if __name__ == "__main__":
    main()
