#!/usr/bin/env python3
"""Check the meshes of the robots and the weapon after they were built again.

    python3 tools/gear_check.py [--size 4096]

Prints for each the density of its texels, by material, and what is wrong with
its UVs. Then come the rows that tests/render/mesh_test.c expects of the loader,
made by the reader in gear_atlas.py, which shares no code with it: a test that
fails after new rows were put in found a fault in one of the two. Needs numpy.
"""

import argparse
import re
from pathlib import Path

import numpy as np

import gear_atlas

ROOT = Path(__file__).resolve().parents[1]
MESHES = (("kite", "kite"), ("kiln", "kiln"), ("kiln-far", "kiln"))


def tables():
    """The parts and the surfaces, from the table in mesh.c."""
    text = (ROOT / "src/neu/render/mesh.c").read_text()
    parts = {asset: re.findall(r'"(\w+)"', re.search(rf"neu_mesh_{asset}_parts\[\w+\] = \{{(.*?)\}};", text, re.S)[1])
             for asset in ("kite", "kiln")}
    grains = re.search(r"enum \{ (HARD[A-Z, ]+) \};", text)[1].split(", ")
    rows = re.findall(r'\{ "(\w*)", ([0-9.]+)F, (\w+) \}', re.search(r"\} surfaces\[\] = \{(.*?)\n\};", text, re.S)[1])
    return parts, {name: (float(surface), float(grains.index(grain))) for name, surface, grain in rows}


def lanes(prims, parts, surfaces):
    """The vertices and indices as neu_mesh_load() writes them."""
    vertices, solid, glass, count = [], [], [], 0
    for p in prims:
        v = np.zeros((len(p["position"]), 18), "<f4")
        v[:, 0:3], v[:, 4:7] = p["position"], p["normal"]
        v[:, 3] = parts.index(p["node"])
        if p["uv"] is not None:
            v[:, 7], v[:, 16] = p["uv"].T
        v[:, 8:11], v[:, 11], v[:, 12] = p["color"], p["metal"], p["rough"]
        v[:, 13], v[:, 17] = surfaces.get(p["material"], surfaces[""])
        x, y, z = p["position"].T
        if p["node"] == "Carbine" and p["material"] in ("Leather", "Gasket", "Nitride"):
            f = np.float32
            glove = {"Leather": z == z, "Gasket": (z >= f(0.23)) & (z < f(0.66)),
                     "Nitride": ((x < f(0.04)) & (z > f(0.48))) | ((x > f(0.138)) & (z >= f(0.26)) & (z < f(0.41)))}[p["material"]]
            v[glove, 3] = np.where(z[glove] > f(0.48), 14, 15)
        if p["node"] == "Magazine" and p["material"] == "Brass":
            v[:, 14] = 4 + np.round((np.float32(-0.119) - y) / np.float32(0.011))
        vertices.append(v)
        (glass if p["node"] == "Lens" else solid).append(p["triangles"].reshape(-1).astype("<u4") + np.uint32(count))
        count += len(v)
    return np.concatenate(vertices).tobytes(), np.concatenate(solid + glass).astype("<u4").tobytes(), sum(map(len, solid))


def fnv(data):
    value = 0xcbf29ce484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001b3 & 0xffffffffffffffff
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=4096)
    a = p.parse_args()
    parts, surfaces = tables()
    rows = []
    for name, asset in MESHES:
        prims = gear_atlas.read_glb(ROOT / f"assets/arena/{name}.glb")
        if all(q["uv"] is not None for q in prims):
            gear_atlas.check(prims, a.size, name)
        vertices, indices, opaque = lanes(prims, parts[asset], surfaces)
        rows.append(f"\t\t{{ {len(vertices)}, 0x{fnv(vertices):016x}ULL, {len(indices)}, 0x{fnv(indices):016x}ULL,\n\t\t  {opaque} }},")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
