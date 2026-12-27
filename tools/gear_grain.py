#!/usr/bin/env python3
"""Write the fine grain that the robots and the weapon share, gear_grain.rgba.

    python3 tools/gear_grain.py <folder>

Four tiles of 512 texels, in the order of gear.metal's Grain: coated and bare
metal, moulded plastic and rubber, cloth, leather. Near the eye the atlas of an
asset runs out of texels, and these go on where it ends. They hold only what is
finer than a millimetre or two, so nobody sees them repeat: what is larger, or
belongs to one place, is the business of the atlas.

A texel is the slope in X and Y, the change of the roughness (times 1/2) and
the change of the colour (times 1), all with 128 for none. The mean of every
channel is exactly that, so the mips fade to nothing with the distance.
"""
import math
import sys
from array import array
from pathlib import Path

SIZE = 512


def noise(x, y, seed):
    q = (x * 1597334677 + y * 3812015801 + seed * 2246822519) & 0xffffffff
    q = ((q ^ (q >> 16)) * 0x7feb352d) & 0xffffffff
    q = ((q ^ (q >> 15)) * 0x846ca68b) & 0xffffffff
    return (q ^ (q >> 16)) / 4294967296.0


def smooth(step, seed):
    """Value noise with a knot every `step` texels, which tiles."""
    n = SIZE // step
    knots = [[noise(i, j, seed) - 0.5 for i in range(n)] for j in range(n)]
    curve = [(t := (k + 0.5) / step) * t * (3 - 2 * t) for k in range(step)]
    out = []
    for y in range(SIZE):
        a, b, v = knots[y // step], knots[(y // step + 1) % n], curve[y % step]
        row = [p + (q - p) * v for p, q in zip(a, b)]
        out.append([row[x // step] + (row[(x // step + 1) % n] - row[x // step]) * curve[x % step] for x in range(SIZE)])
    return out


def total(*parts):
    """The sum of images, each with its weight."""
    return [[sum(w * image[y][x] for w, image in parts) for x in range(SIZE)] for y in range(SIZE)]


def hard():
    """Blasted and then coated: fine dimples, and a few hairlines."""
    height = total((1.0, smooth(2, 1)), (1.3, smooth(4, 2)), (0.7, smooth(16, 3)))
    for k in range(70):
        x, y, a = noise(k, 0, 4) * SIZE, noise(k, 1, 4) * SIZE, (noise(k, 2, 4) - 0.5) * 1.1
        for i in range(int(40 + 160 * noise(k, 3, 4))):
            fade = min(1, i / 20)
            height[int(y + i * math.sin(a)) % SIZE][int(x + i * math.cos(a)) % SIZE] -= 0.5 * fade
    return height, 0.055, total((0.10, smooth(4, 5)), (0.06, smooth(32, 6))), total((0.05, smooth(2, 7)), (0.05, smooth(16, 8)))


def moulded():
    """The spark-eroded skin of a mould: soft pits of three sizes."""
    pits = [[-abs(v) for v in row] for row in total((1.6, smooth(8, 11)), (0.9, smooth(4, 12)))]
    return total((1.5, pits), (0.3, smooth(2, 13))), 0.17, total((0.10, smooth(8, 14))), total((0.25, pits), (0.04, smooth(16, 15)))


def woven():
    """A plain weave, eight texels to a thread."""
    step = 8
    height, dark = [], []
    for y in range(SIZE):
        row, shade = [], []
        for x in range(SIZE):
            i, j = x // step, y // step
            u, v = (x % step + 0.5) / step * 2 - 1, (y % step + 0.5) / step * 2 - 1
            if (i + j) & 1:
                u, v, i, j = v, u, j, i
            # Along v runs the thread on top. It dives under at both ends.
            crown = math.sqrt(max(0.0, 1 - 0.92 * u * u)) * (0.55 + 0.45 * math.cos(1.5 * v))
            thread = 0.12 * (noise(i, i // 3, 21) - 0.5)
            fibre = 0.10 * (noise(x, y, 22) - 0.5)
            row.append(1.9 * crown + fibre)
            shade.append(0.55 * (crown - 0.72) + thread + fibre)
        height.append(row)
        dark.append(shade)
    return height, 0.30, [[-0.12 * v for v in row] for row in dark], dark


def hide():
    """Goatskin: pebbles of about a millimetre with creases between them."""
    cells = 58
    pitch = SIZE / cells
    seeds = [[(i + 0.15 + 0.7 * noise(i, j, 31), j + 0.15 + 0.7 * noise(i, j, 32)) for i in range(cells)] for j in range(cells)]
    height = []
    for y in range(SIZE):
        row = []
        for x in range(SIZE):
            px, py = (x + 0.5) / pitch, (y + 0.5) / pitch
            first = second = 9.0
            for j in range(int(py) - 1, int(py) + 2):
                for i in range(int(px) - 1, int(px) + 2):
                    sx, sy = seeds[j % cells][i % cells]
                    d = math.hypot(sx + i - i % cells - px, sy + j - j % cells - py)
                    if d < first:
                        first, second = d, first
                    elif d < second:
                        second = d
            row.append(min(1.0, (second - first) * 2.6) ** 0.6)
        height.append(row)
    creases = [[v - 0.8 for v in row] for row in height]
    return total((1.8, height), (0.5, smooth(4, 33))), 0.17, [[-0.22 * v for v in row] for row in creases], total((0.42, creases), (0.08, smooth(16, 34)))


def layer(height, strength, rough, shade):
    """The texels of a tile, whose slopes come from the height."""
    slope_x = [[strength * (row[x - 1] - row[(x + 1) % SIZE]) for x in range(SIZE)] for row in height]
    slope_y = [[strength * (height[y - 1][x] - height[(y + 1) % SIZE][x]) for x in range(SIZE)] for y in range(SIZE)]
    channels = []
    for image, limit in ((slope_x, 0.47), (slope_y, 0.47), (rough, 0.47), (shade, 0.47)):
        flat = [v for row in image for v in row]
        for _ in range(3):
            mean = sum(flat) / len(flat)
            flat = [max(-limit, min(limit, v - mean)) for v in flat]
        # Carry what rounding loses to the next texel: the mean stays.
        out, rest = [], 0.0
        for v in flat:
            want = 255 * v + rest
            q = round(want)
            rest = want - q
            out.append(128 + q)
        channels.append(out)
    return array("B", [c[i] for i in range(SIZE * SIZE) for c in channels]).tobytes()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    data = b"".join(layer(*make()) for make in (hard, moulded, woven, hide))
    (folder / "gear_grain.rgba").write_bytes(data)
    print(f"{folder / 'gear_grain.rgba'}: {len(data)} bytes")


if __name__ == "__main__":
    main()
