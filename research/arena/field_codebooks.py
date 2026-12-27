"""What vector or product quantisation of the field's codes would cost.

Reads the learned codes and the 8 -> 24 -> 24 -> 3 decoder from a field
file, clusters the four-byte codes with k-means (a full 4-D codebook, or a
product of two 2-D codebooks), and decodes every sample with both the exact
and the quantised code. Prints the mean absolute change of the decoded
square-root HDR colour, the unit of the field's accuracy table in the
research README, against the bytes a sample would then take on the GPU.

    python3 research/arena/field_codebooks.py local/arena/frontline-volume-09
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import neu  # noqa: E402

WEIGHTS = 1832


def decoder(file):
    w = np.frombuffer(file[16 : 16 + WEIGHTS], np.float16).astype(np.float32).reshape(-1, 4)
    w1 = w[:48].reshape(8, 6, 4).reshape(8, 24)
    b1 = w[48:54].reshape(24)
    w2 = w[54:198].reshape(24, 6, 4).reshape(24, 24)
    b2 = w[198:204].reshape(24)
    w3 = w[204:228, :3]
    b3 = w[228, :3]
    return [mx.array(x) for x in (w1, b1, w2, b2, w3, b3)]


def decode(codes, net, pose):
    w1, b1, w2, b2, w3, b3 = net
    x = mx.concatenate([codes.astype(mx.float32) * (2 / 255) - 1, mx.broadcast_to(pose, (codes.shape[0], 4))], 1)
    a = x @ w1 + b1
    a = mx.maximum(a, 0.1 * a)
    b = a @ w2 + b2
    b = mx.maximum(b, 0.1 * b)
    return mx.clip(b @ w3 + b3, 0, 3)


def kmeans(points, k, iterations, seed):
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(points.shape[0], min(points.shape[0], 1 << 20), replace=False)]
    centres = mx.array(sample[rng.choice(sample.shape[0], k, replace=False)].astype(np.float32))
    data = mx.array(sample.astype(np.float32))
    for _ in range(iterations):
        idx = assign(data, centres)
        sums = mx.zeros(centres.shape).at[idx].add(data)
        counts = mx.zeros((k,)).at[idx].add(1.0)[:, None]
        centres = mx.where(counts > 0, sums / mx.maximum(counts, 1), centres)
    return mx.round(centres)


def assign(data, centres):
    # Distance rows of about 256 MB at a time.
    chunk = max(256, (1 << 26) // centres.shape[0])
    out = []
    cc = mx.sum(centres * centres, 1)
    for i in range(0, data.shape[0], chunk):
        d = data[i : i + chunk]
        dist = cc[None, :] - 2 * (d @ centres.T)
        out.append(mx.argmin(dist, 1))
    idx = mx.concatenate(out)
    mx.eval(idx)
    return idx


def main():
    root = Path(sys.argv[1])
    count, _, _ = map(int, (root / "layout.txt").read_text().split())
    file = neu.model(root / "world.neuv").read_bytes()
    codes = np.frombuffer(file, np.uint8, count * 4, 16 + WEIGHTS).reshape(count, 4)
    net = decoder(file)
    exact = mx.array(codes)
    poses = [mx.array([0.0, 0.0, 0.0, 0.0]), mx.array([0.8, 0.6, 0.0, 0.0]), mx.array([0.0, 0.0, 1.0, 0.0])]
    print(f"{count} codes, {np.unique(codes.view('<u4')).size} distinct")
    configs = [("4-D codebook", 4096, None), ("4-D codebook", 65536, None), ("product 2 x 2-D", 256, 2)]
    for name, k, parts in configs:
        if parts is None:
            centres = kmeans(codes, k, 12, 1)
            quant = mx.concatenate([centres[assign(mx.array(codes[i : i + (1 << 21)].astype(np.float32)), centres)]
                                    for i in range(0, count, 1 << 21)])
            bits = np.log2(k)
        else:
            halves = []
            for p in range(parts):
                sub = codes[:, 2 * p : 2 * p + 2]
                centres = kmeans(sub, k, 12, 1 + p)
                halves.append(mx.concatenate([centres[assign(mx.array(sub[i : i + (1 << 21)].astype(np.float32)), centres)]
                                              for i in range(0, count, 1 << 21)]))
            quant = mx.concatenate(halves, 1)
            bits = parts * np.log2(k)
        quant = quant.astype(mx.uint8)
        errors = []
        for pose in poses:
            total = 0.0
            for i in range(0, count, 1 << 21):
                a = decode(exact[i : i + (1 << 21)], net, pose)
                b = decode(quant[i : i + (1 << 21)], net, pose)
                total += float(mx.sum(mx.abs(a - b)).item())
            errors.append(total / (count * 3))
        code_err = float(mx.mean(mx.abs(quant.astype(mx.float32) - exact.astype(mx.float32))).item())
        print(f"{name}, {k} entries: {bits / 8:.2f} bytes a sample, code error {code_err:.2f} of 255, "
              f"decoded change (sqrt HDR) ordinary {errors[0]:.5f}, oblique {errors[1]:.5f}, shadowed {errors[2]:.5f}")


if __name__ == "__main__":
    main()
