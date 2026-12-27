"""Turn Blender damage bakes into the game's damage library.

    python3 research/arena/damage_library.py local/arena/damage-library-01 [--variants 24] [--sheet out.png]

Reads the bakes DIR/bakes/<material>-*.npz (damage_blender.py), keeps the
first --variants events of each material, and writes the two arrays the
player samples, every mip level included, as raw RGBA8 (level by level,
layer by layer within a level, as neu/base/pack.h stores textures):

    DIR/albedo_coverage.rgba   RGB: albedo premultiplied by coverage (as baked), sRGB;
                               A: coverage
    DIR/normal_ao_metal.rgba   normal X and Y (0.5 is flat), occlusion, metal

Layer m * variants + v is variant v of material m (concrete, steel, glass,
armor), as marks.h numbers them. Mips average linear premultiplied colour,
so a mark fades into the wall at a distance instead of growing a fringe.
examples/pack_damage.c then packs the arrays as ASTC or lossless RGBA8.
The same bakes give the same bytes.
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import neu  # noqa: E402

MATERIALS = ["concrete", "steel", "glass", "armor"]


def srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_bytes(x):
    return np.clip(np.floor(x * 255.0 + 0.5), 0, 255).astype(np.uint8)


def load(bakes, material, count):
    files = sorted(glob.glob(str(bakes / f"{material}-*.npz")))
    tiles = []
    for f in files:
        tiles.extend(np.load(f)["tiles"].astype(np.float64))
        if len(tiles) >= count:
            break
    if len(tiles) < count:
        raise SystemExit(f"{material}: {len(tiles)} bakes, need {count}")
    return tiles[:count]


def layers(tile):
    """Linear premultiplied albedo and coverage; normal, occlusion, metal."""
    cover = np.clip(tile[..., 3], 0, 1)
    color = np.concatenate([np.clip(tile[..., :3], 0, cover[..., None]), cover[..., None]], -1)
    surface = np.concatenate([np.clip(tile[..., 4:6] * 0.5 + 0.5, 0, 1), np.clip(tile[..., 6:8], 0, 1)], -1)
    return color, surface


def halve(a):
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2, a.shape[-1]).mean((1, 3))


def encode_color(c):
    return np.concatenate([to_bytes(srgb(c[..., :3])), to_bytes(c[..., 3:4])], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--variants", type=int, default=24)
    ap.add_argument("--sheet")
    args = ap.parse_args()
    out = Path(args.dir)
    tiles = [t for m in MATERIALS for t in load(out / "bakes", m, args.variants)]
    size = tiles[0].shape[0]
    # The shaders clamp to zero outside the tile: any coverage on its border
    # would draw a straight edge.
    for k, tile in enumerate(tiles):
        rim = np.concatenate([tile[:2, :, 3].ravel(), tile[-2:, :, 3].ravel(), tile[:, :2, 3].ravel(), tile[:, -2:, 3].ravel()])
        if rim.max() > 0.5 / 255:
            raise SystemExit(f"{MATERIALS[k // args.variants]} {k % args.variants}: coverage {rim.max():.4f} at the tile's edge")
    levels = size.bit_length()
    chains = [[[], []] for _ in range(levels)]
    for tile in tiles:
        color, surface = layers(tile)
        for level in range(levels):
            chains[level][0].append(encode_color(color))
            chains[level][1].append(to_bytes(surface))
            if level + 1 < levels:
                color, surface = halve(color), halve(surface)
    for k, name in enumerate(["albedo_coverage", "normal_ao_metal"]):
        with open(out / f"{name}.rgba", "wb") as f:
            for level in range(levels):
                for layer in chains[level][k]:
                    f.write(np.ascontiguousarray(layer).tobytes())
    with open(out / "library.txt", "w") as f:
        f.write(f"tile {size}\nlevels {levels}\nvariants {args.variants}\nlayers {len(tiles)}\n")
        f.write("materials " + " ".join(MATERIALS) + "\n")
    print(f"{len(tiles)} tiles of {size} with {levels} levels -> {out}")
    if args.sheet:
        # Level 0 of every tile over a mid grey, one row per material.
        rows = []
        for m in range(len(MATERIALS)):
            cells = []
            for v in range(args.variants):
                c = chains[0][0][m * args.variants + v].astype(np.float64) / 255.0
                lin = np.where(c[..., :3] <= 0.04045, c[..., :3] / 12.92, ((c[..., :3] + 0.055) / 1.055) ** 2.4)
                grey = 0.18 if m != 1 else 0.05
                over = lin * 2.2 + (1 - c[..., 3:4]) * grey
                cells.append(to_bytes(srgb(over))[::4, ::4])
            rows.append(np.concatenate(cells, 1))
        img = np.concatenate(rows, 0)
        neu.write_png(args.sheet, np.ascontiguousarray(img))


main()
