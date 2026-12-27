"""Carry the learned light of the gear over to meshes that have changed.

    python3 research/arena/gear_codes.py [--from <commit>] [--check]

gear_response.neug and gear_light.neuh hold numbers for every vertex of the
weapon and of both robots, in the order of the meshes, and the game refuses
them for a mesh with another number of vertices. A refit (docs/training.md)
takes hours. Until then this gives every vertex of the meshes in assets/arena
the numbers of the place it lies at: of the nearest vertices of the same part
that face the same way, in the meshes that the numbers were fitted to. Most of
such a number says how much of the room the vertex sees, which both meshes also
store as its openness, so the nearest give only what their openness does not
explain, and the rest comes from the vertex's own: a place that was deep in a
fold and is open now is lit as an open one. The robots, whose shapes are others
altogether (RESHAPED), get what follows from openness and normal in each part,
and less from their neighbours. The networks for the parts stay as they are.

The fitted meshes and files are those of <commit>, FITTED below, read with git,
so it does not matter how often this ran before or in which order two meshes
changed. --check changes nothing and says how far the vertices had to reach.
Needs numpy.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from gear_atlas import areas, read_glb  # noqa: E402

# The last commit whose files were fitted to its own meshes.
FITTED = "b6a2366"
MESHES = ["assets/arena/kite.glb", "assets/arena/kiln.glb", "assets/arena/kiln-far.glb"]
RESPONSE = "assets/arena/materials/gear_response.neug"
LIGHT = "assets/arena/materials/gear_light.neuh"
# How many vertices a new one takes its numbers from.
NEAREST = 4
# How far the logarithms of two opennesses may lie apart.
ALIKE = 0.25
# From how far one takes them, in metres, where the shapes are others.
SPREAD = 0.03
# What is less open than this lies between two shapes, and nobody sees it.
OPEN = 0.3
# How far a part of another shape goes back to the light that the old one had.
KEEP = 0.85
RESHAPED = ("kiln.glb", "kiln-far.glb")


def vertices(path):
    """Position, normal, part, openness and share of the surface of every vertex,
    as neu_mesh_load() has them."""
    out = []
    for p in read_glb(path):
        x, z = p["position"][:, 0], p["position"][:, 2]
        part = np.full(len(x), p["node"], dtype="U16")
        if p["node"] == "Carbine":
            glove = {"Leather": z == z, "Gasket": (z >= 0.23) & (z < 0.66),
                     "Nitride": ((x < 0.04) & (z > 0.48)) | ((x > 0.138) & (z >= 0.26) & (z < 0.41))}
            here = glove.get(p["material"], np.zeros(len(x), bool))
            part[here] = np.where(z[here] > 0.48, "GloveL", "GloveR")
        out.append((p["position"].astype(np.float64), p["normal"].astype(np.float64), part, p["visibility"].astype(np.float64),
                    np.bincount(p["triangles"].reshape(-1), np.repeat(areas(p["position"], p["triangles"]) / 3, 3), len(x))))
    return [np.concatenate(a) for a in zip(*out)]


def features(at, normal, light):
    """What a vertex's numbers follow from, wherever it lies."""
    light = light[:, None]
    return np.concatenate([np.ones_like(light), light, light ** 2, normal, light * normal], 1)


def follow(old, new, codes):
    """The same for a mesh whose shapes are no longer those that were fitted.
    The vertex next to it may have lain under a plate that is gone, and would
    leave a dark stain. But nine tenths of these numbers follow from how open a
    vertex is (COLOR_0) and where it faces, so this fits them to that for every
    part, and carries only the rest over, from all within a few centimetres. At
    last what is in the open on a part gets nearer to the light that it had in
    all: a finer mesh has fewer corners that lie in the dark, and would shine."""
    out = np.zeros((len(new[0]), codes.shape[1]))
    reach = np.zeros(len(new[0]))
    for part in np.unique(new[2]):
        a, b = np.flatnonzero(old[2] == part), np.flatnonzero(new[2] == part)
        if not len(a):
            sys.exit(f"The fitted mesh has no part {part}")
        x, y = (features(m[0][i], m[1][i], m[3][i]) for m, i in ((old, a), (new, b)))
        fit = np.linalg.solve(x.T @ x + 0.01 * len(a) * np.diag([0, 0, 0] + [1] * 6), x.T @ codes[a])
        rest = codes[a] - x @ fit
        out[b] = y @ fit
        for some in np.array_split(np.arange(len(b)), len(b) // 256 + 1):
            i = b[some]
            d2 = ((new[0][i] ** 2).sum(1)[:, None] + (old[0][a] ** 2).sum(1)[None] - 2 * new[0][i] @ old[0][a].T).clip(0)
            w = np.exp(-0.5 * d2 / SPREAD ** 2) * np.maximum(new[1][i] @ old[1][a].T, 0) ** 2
            # Where nothing is near, the rest is nothing.
            out[i] += w @ rest / (w.sum(1, keepdims=True) + 1.0)
            reach[i] = np.sqrt(d2.min(1))
        x, y = (np.where(m[3][i] > OPEN, m[4][i], 0) for m, i in ((old, a), (new, b)))
        shift = x @ codes[a, :3] / x.sum() - y @ out[b, :3] / y.sum()
        print(f"  {part:8s} light {', '.join(f'{2 ** (v / 24):.2f}' for v in shift)} times what follows from its openness")
        out[b, :3] += KEEP * shift
    return out, reach


def transfer(old, new, codes):
    """`codes` of the old vertices, blended at the new ones, and how far away
    the nearest that was taken lies."""
    # The numbers are logarithms, so they lie on a line over that of the openness.
    line = [np.stack([np.log(m[3]), np.ones(len(m[3]))], 1) for m in (old, new)]
    slope = np.linalg.lstsq(line[0], codes, rcond=None)[0]
    codes = codes - line[0] @ slope
    out = np.zeros((len(new[0]), codes.shape[1]))
    reach = np.zeros(len(new[0]))
    for part in np.unique(new[2]):
        a, b = np.flatnonzero(old[2] == part), np.flatnonzero(new[2] == part)
        if not len(a):
            sys.exit(f"The fitted mesh has no part {part}")
        # Both in the order of the part's longest axis: a slab of the old ones
        # holds all that can be near a few of the new ones.
        axis = np.ptp(old[0][a], axis=0).argmax()
        a, b = a[np.argsort(old[0][a, axis], kind="stable")], b[np.argsort(new[0][b, axis], kind="stable")]
        along = old[0][a, axis]
        for some in np.array_split(b, len(b) // 256 + 1):
            ends = new[0][some, axis]
            slab = 0.01
            while True:
                low, high = np.searchsorted(along, (ends.min() - slab, ends.max() + slab))
                c = a[low:high]
                if len(c) >= NEAREST:
                    d2 = ((new[0][some] ** 2).sum(1)[:, None] + (old[0][c] ** 2).sum(1)[None]
                          - 2 * new[0][some] @ old[0][c].T).clip(0)
                    # A vertex that faces away counts as 4 cm further off.
                    cost = np.sqrt(d2) + 0.02 * (1 - new[1][some] @ old[1][c].T)
                    near = np.argpartition(cost, NEAREST - 1, 1)[:, :NEAREST]
                    least = np.take_along_axis(cost, near, 1)
                    if least.max() <= slab or len(c) == len(a):
                        break
                elif len(c) == len(a):
                    sys.exit(f"The fitted {part} has too few vertices")
                slab *= 2
            w = 1 / np.maximum(least, 1e-5) ** 2
            w /= w.sum(1, keepdims=True)
            # What nobody ever saw of the old mesh was never fitted: its numbers
            # must not reach a place that can be seen.
            w *= np.exp(-((line[1][some, :1] - line[0][c[near], 0]) / ALIKE) ** 2)
            out[some] = (codes[c[near]] * w[..., None]).sum(1)
            reach[some] = np.sqrt(np.take_along_axis(d2, near, 1).min(1))
    return out + line[1] @ slope, reach


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="commit", default=FITTED)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()

    def fitted(path):
        return subprocess.run(["git", "-C", str(ROOT), "show", f"{a.commit}:{path}"], check=True, capture_output=True).stdout

    response, light = fitted(RESPONSE), fitted(LIGHT)
    counts = struct.unpack_from("<3I", response, 4)
    signed = np.frombuffer(light, np.int8, 3 * sum(counts), len(light) - 4 - 3 * sum(counts)).reshape(-1, 3)
    weights = np.frombuffer(response, np.uint8, 3 * sum(counts), 16).reshape(-1, 3)
    codes = np.concatenate([weights, signed], 1).astype(np.float64)
    out, numbers, start = [], [], 0
    for path, count in zip(MESHES, counts):
        with tempfile.NamedTemporaryFile(suffix=".glb") as f:
            f.write(fitted(path))
            f.flush()
            old = vertices(f.name)
        if len(old[0]) != count:
            sys.exit(f"{a.commit} has no lighting for its {path}")
        new = vertices(ROOT / path)
        blended, reach = (follow if Path(path).name in RESHAPED else transfer)(old, new, codes[start:start + count])
        start += count
        out.append(blended)
        numbers.append(len(new[0]))
        shift = [np.linalg.norm(old[0][old[2] == q].mean(0) - new[0][new[2] == q].mean(0)) for q in np.unique(new[2])]
        print(f"{Path(path).name}: {count} -> {numbers[-1]} vertices, reach {1e3 * np.median(reach):.1f} mm in the middle, "
              f"{1e3 * np.percentile(reach, 99):.1f} mm at 99 %, part centres move {1e3 * max(shift):.1f} mm at most")
    if a.check:
        return
    out = np.rint(np.concatenate(out))
    body = b"NEUG" + struct.pack("<3I", *numbers) + np.clip(out[:, :3], 1, 255).astype(np.uint8).tobytes()
    crc = zlib.crc32(body)
    (ROOT / RESPONSE).write_bytes(body + struct.pack("<I", crc))
    head = bytearray(light[:len(light) - 4 - 3 * sum(counts)])
    struct.pack_into("<3I", head, 4, *numbers)
    struct.pack_into("<I", head, 32, crc)
    body = bytes(head) + np.clip(out[:, 3:], -127, 127).astype(np.int8).tobytes()
    (ROOT / LIGHT).write_bytes(body + struct.pack("<I", zlib.crc32(body)))


if __name__ == "__main__":
    main()
