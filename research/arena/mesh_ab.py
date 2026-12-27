"""Score two builds' frames of the weapon and the fighters against each other.

Reads what `neu_metal_tests --ignored mesh_views` wrote for each build, for
example with NEU_MESH_VIEWS=a in the reference build and =b in the changed
one: final 1920 x 1080 RGB frames of looks_test's scenes, in Neural Shading and
Neural Radiance at High and Low. Scores the robots on the pixels the fighters
cover (the frame against the same frame without them) and the weapon in a
fixed box, with PSNR and LDR-FLIP, and writes side-by-side PNG crops: A, B
and their difference times 16.

    python3 research/arena/mesh_ab.py local/arena/comparison/mesh/a local/arena/comparison/mesh/b \
        [--out DIR] [--json FILE]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from looks_gap import flip, neu  # noqa: E402

W, H = 1920, 1080
# The weapon at the hip and in the sight: x0, y0, x1, y1.
WEAPON = {"hip": (980, 600, 1700, 1080), "sight": (380, 360, 1320, 1080)}


def frame(path):
    return np.fromfile(path, dtype=np.uint8).reshape(H, W, 3)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def subject(a_dir, name):
    """The scored pixels: the fighters, or the weapon's box."""
    bare = os.path.join(a_dir, name + ".bare.rgb")
    if os.path.exists(bare):
        return dilate((frame(os.path.join(a_dir, name + ".rgb")) != frame(bare)).any(-1), 2)
    scene = name.split("-", 2)[2]
    x0, y0, x1, y1 = WEAPON["sight" if scene == "sight" else "hip"]
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def png(img, path):
    neu.write_png(path, np.ascontiguousarray(img))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out")
    ap.add_argument("--json")
    args = ap.parse_args()
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    rows = []
    print(f"{'view':28} {'frame dB':>9} {'mesh dB':>8} {'FLIP':>7} {'changed':>8} {'of':>8} {'max':>4}")
    for path in sorted(glob.glob(os.path.join(args.a, "*.rgb"))):
        name = os.path.basename(path)[:-4]
        if name.endswith(".bare"):
            continue
        a, b = frame(path), frame(os.path.join(args.b, name + ".rgb"))
        mask = subject(args.a, name)
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = max(ys.min() - 8, 0), min(ys.max() + 9, H), max(xs.min() - 8, 0), min(xs.max() + 9, W)
        crop = mask[y0:y1, x0:x1]
        ca, cb = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        e = flip(ca.astype(np.float64) / 255, cb.astype(np.float64) / 255)
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1)
        row = {
            "view": name,
            "frame_psnr": round(psnr(a, b), 2),
            "mesh_psnr": round(psnr(a[mask], b[mask]), 2),
            "flip": round(float(e[crop].mean()), 5),
            "changed": int((diff[mask] > 0).sum()),
            "pixels": int(mask.sum()),
            "max": int(diff.max()),
        }
        rows.append(row)
        print(f"{name:28} {row['frame_psnr']:9.2f} {row['mesh_psnr']:8.2f} {row['flip']:7.4f} {row['changed']:8d} "
              f"{row['pixels']:8d} {row['max']:4d}")
        if args.out:
            amp = np.clip(np.abs(ca.astype(np.int16) - cb.astype(np.int16)) * 16, 0, 255).astype(np.uint8)
            png(np.concatenate([ca, cb, amp], 1), os.path.join(args.out, name + ".png"))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
