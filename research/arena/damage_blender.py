"""Bake the damage library's tiles in a Blender background process.

    Blender -b --factory-startup --python-exit-code 1 --python research/arena/damage_blender.py -- \
        --out DIR --material concrete --first 0 --count 24 [--renders 3]

Each event builds a square patch of one game material, carves seeded bullet
damage into it and bakes the maps the mark and scar shaders read. The look is
art-directed for the game: readable from across a room, detailed up close.

  concrete  a near-black bullet channel in a spalled crater whose fragments
            break off along sharp, irregular edges and expose lighter
            aggregate; paint flaked around it, hairline cracks, and a soft
            dark soot and dust halo
  steel     a punched hole with a black core, torn bare-metal petals bent
            out of the sheet (metal, low roughness, so they catch the lamps),
            paint chipped back to bare steel and grey primer, a thin soot ring
  glass     a hole, a crushed white rim and thin radial and concentric cracks
  armor     a gouge with a charred core and a lead smear, a splash of bright
            bare metal where the paint flaked off, a ring of grey primer,
            blistered burnt paint, faint soot

Cycles bakes the occlusion and the normals of the carved geometry; albedo,
coverage and metal are the layers the damage is built from. The tile is the
mark's quad (fire.metal) or the scar's disc (fighters.metal): HALF is their
radius, and X is the shot's travel across the surface, so downrange spall
and soot lean towards +X. Every random choice comes from the event's seed:
the same command bakes the same bytes. --renders also renders the first
events before and after the damage under arena-like ceiling light.

Output: DIR/<material>-<first>.npz with
    tiles   float16 (n, TILE, TILE, 8): albedo RGB (linear, premultiplied by
            coverage: what the damage adds over the surface), coverage,
            normal X, normal Y (tile frame), occlusion, metal
    params  float32 (n, 3): material index, energy, seed
"""

import argparse
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MATERIALS = ["concrete", "steel", "glass", "armor"]
# Half the side of the tile in metres: the radius of the game's mark quad
# (fire.metal: concrete, steel, a lamp lens 0.025 and a screen 0.061, baked
# at 0.05), and for armor 1/.55 of that of the scar disc (fighters.metal).
HALF = {"concrete": 0.095, "steel": 0.05, "glass": 0.05, "armor": 0.085}
TILE = 256
SUPER = 2
BAKE = TILE * SUPER
GRID = BAKE + 1


def parse():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--material", choices=MATERIALS, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--renders", type=int, default=0)
    p.add_argument("--occlusion-samples", type=int, default=64)
    p.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    return p.parse_args(argv)


def event_seed(material, index):
    return (MATERIALS.index(material) * 1_000_003 + index * 7919 + 4242) % (2**31 - 1)


# ---------------------------------------------------------------- noise


def lattice_noise(x, y, rng, cell):
    """Smooth value noise in [-1, 1] with a feature size of `cell` metres."""
    n = 64
    table = rng.uniform(-1, 1, (n, n))
    ox, oy = rng.uniform(0, n, 2)
    gx = x / cell + ox
    gy = y / cell + oy
    ix = np.floor(gx).astype(int)
    iy = np.floor(gy).astype(int)
    fx = gx - ix
    fy = gy - iy
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)

    def at(i, j):
        return table[i % n, j % n]

    a = at(ix, iy) * (1 - fx) + at(ix + 1, iy) * fx
    b = at(ix, iy + 1) * (1 - fx) + at(ix + 1, iy + 1) * fx
    return a * (1 - fy) + b * fy


def fbm(x, y, seed, cell, octaves=4):
    rng = np.random.RandomState(seed)
    total = np.zeros_like(x)
    amp = 0.5
    for _ in range(octaves):
        total += amp * lattice_noise(x, y, rng, cell)
        cell *= 0.5
        amp *= 0.5
    return total


def angular(phi, seed, waves):
    """A ragged outline: random-phase harmonics of the polar angle, about [-1, 1]."""
    rng = np.random.RandomState(seed)
    total = np.zeros_like(phi)
    for k, a in waves:
        total += a * rng.uniform(0.6, 1.0) * np.cos(k * phi + rng.uniform(0, 2 * math.pi))
    return total


RAGGED = ((2, 0.30), (3, 0.30), (5, 0.20), (9, 0.12), (17, 0.08))
JAGGED = ((3, 0.25), (7, 0.25), (13, 0.2), (23, 0.15), (41, 0.15))


def voronoi(x, y, sites):
    """Index of the nearest site, its distance and the gap to the second nearest."""
    first = np.full(x.shape, np.inf)
    second = np.full(x.shape, np.inf)
    nearest = np.zeros(x.shape, int)
    for i, (sx, sy) in enumerate(sites):
        d = (x - sx) ** 2 + (y - sy) ** 2
        closer = d < first
        second = np.where(closer, first, np.minimum(second, d))
        first = np.where(closer, d, first)
        nearest = np.where(closer, i, nearest)
    lo = np.sqrt(first)
    return nearest, lo, np.sqrt(second) - lo


def walk(rng, start, heading, length, step, wander):
    """A crack: a random walk that keeps its heading on average."""
    points = [np.array(start, float)]
    travelled = 0.0
    while travelled < length:
        heading += rng.normal(0, wander)
        points.append(points[-1] + step * np.array([math.cos(heading), math.sin(heading)]))
        travelled += step
    return np.array(points)


def segment_distance(x, y, paths):
    """Distance to the nearest of several polylines, and how far along (0..1) it is."""
    best = np.full(x.shape, np.inf)
    along = np.zeros(x.shape)
    for path in paths:
        a = path[:-1]
        ab = path[1:] - a
        n = len(a)
        for i in range(n):
            px = x - a[i, 0]
            py = y - a[i, 1]
            t = np.clip((px * ab[i, 0] + py * ab[i, 1]) / max(1e-12, ab[i] @ ab[i]), 0, 1)
            d = np.hypot(px - t * ab[i, 0], py - t * ab[i, 1])
            closer = d < best
            best = np.where(closer, d, best)
            along = np.where(closer, (i + t) / n, along)
    return best, along


def smooth(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) else t
    return a * (1 - t) + b * t


def disc_sites(rng, n, radius):
    """n sites spread evenly over a disc."""
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * math.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


# ---------------------------------------------------------------- damage


class Event:
    """One impact: its energy and every random choice it makes."""

    def __init__(self, material, index):
        self.material = material
        self.seed = event_seed(material, index)
        self.rng = np.random.RandomState(self.seed)
        self.energy = self.rng.uniform(0.0, 1.0)
        self.half = HALF[material]

    def coords(self, n, corners):
        """Physical X (downrange) and Y of an n x n grid over the tile."""
        t = np.linspace(-1, 1, n) if corners else (np.arange(n) + 0.5) / n * 2 - 1
        u, v = np.meshgrid(t, -t)  # row 0 is the top of the tile (+v)
        return u * self.half, v * self.half


def plan(ev, textures):
    """Draw every random element of the event once, so the vertex grid and
    the texel grid see the same damage."""
    rng = ev.rng
    R = ev.half
    e = ev.energy
    seeds = rng.randint(1 << 30, size=12)
    p = {"j": rng.uniform(-1, 1, 8), "seeds": seeds}
    p["outline"] = lambda phi, k=0, waves=RAGGED: angular(phi, seeds[k], waves)
    p["fbm"] = lambda x, y, k, cell, octaves=4: fbm(x, y, seeds[4 + k], cell, octaves)
    # The undamaged material: the game's own texture, at its physical scale.
    tex, metres, tint = textures
    ox, oy = rng.uniform(0, 1, 2)

    def base(x, y):
        u = ((x / metres + ox) % 1.0) * (tex.shape[1] - 1)
        v = ((-y / metres + oy) % 1.0) * (tex.shape[0] - 1)
        return tex[v.astype(int), u.astype(int)] * tint

    p["base"] = base
    m = ev.material
    if m == "concrete":
        rh = 0.0105 + 0.004 * e + 0.001 * p["j"][0]
        rc = rh * (2.5 + 0.6 * e + 0.25 * p["j"][1])
        p.update(rh=rh, rc=rc)
        # Fragments: about 3 mm cells near the crater, larger further out.
        near = disc_sites(rng, 170, rc * 1.9)
        far = disc_sites(rng, 140, R * 1.05)
        p["sites"] = np.concatenate([near, far])
        n = len(p["sites"])
        p["site_u"] = rng.uniform(0, 1, n)
        p["site_tilt"] = rng.normal(0, 0.3, (n, 2))
        p["site_tone"] = rng.uniform(0.82, 1.12, n)
        p["site_depth"] = rng.uniform(0.3, 1.0, n)
        p["pebbles"] = disc_sites(rng, 520, rc * 1.5)
        p["pebble_u"] = rng.uniform(0.0008, 0.0022, 520)
        grey = rng.uniform(0.3, 0.65, 520)
        p["pebble_col"] = grey[:, None] * np.array([1.0, 0.94, 0.84]) * rng.uniform(0.92, 1.08, (520, 3))
        cracks = []
        for _ in range(3 + int(4 * e + 2 * rng.uniform())):
            a = rng.uniform(0, 2 * math.pi)
            start = (rc * 0.9 * math.cos(a), rc * 0.9 * math.sin(a))
            cracks.append(walk(rng, start, a, rng.uniform(0.6, 1.0) * (R * 0.78 - rc), R * 0.03, 0.35))
            if rng.uniform() < 0.5:
                # A branch from partway along.
                k = len(cracks[-1]) // 2
                cracks.append(walk(rng, cracks[-1][k], a + rng.choice([-0.7, 0.7]), R * rng.uniform(0.12, 0.25), R * 0.025, 0.4))
        p["cracks"] = cracks
        p["specks"] = disc_sites(rng, 900, R * 0.85)
        p["speck_u"] = rng.uniform(0, 1, 900)
        p["speck_r"] = rng.uniform(0.0007, 0.0014, 900)
    elif m == "steel":
        rh = 0.0042 + 0.0018 * e + 0.0005 * p["j"][0]
        rr = rh * (1.55 + 0.3 * e + 0.1 * p["j"][1])
        p.update(rh=rh, rr=rr)
        k = rng.randint(4, 8)
        # Radial tears split the bent rim into petals.
        p["tears"] = np.sort(rng.uniform(0, 2 * math.pi, k))
        p["tear_len"] = rng.uniform(0.25, 0.7, k)
        p["petal_tilt"] = rng.uniform(0.6, 1.4, k)
        p["flakes"] = np.concatenate([disc_sites(rng, 300, R * 0.6), disc_sites(rng, 60, R * 1.2)])
        p["flake_u"] = rng.uniform(0, 1, 360)
        p["skids"] = [walk(rng, (rh * 2 * math.cos(a), rh * 2 * math.sin(a)), a, R * rng.uniform(0.12, 0.3), R * 0.03, 0.06)
                      for a in rng.uniform(-0.6, 0.6, rng.randint(0, 3))]
    elif m == "glass":
        rh = R * (0.075 + 0.04 * e)
        rz = rh * rng.uniform(2.4, 3.2)
        p.update(rh=rh, rz=rz)
        sectors = 8 + int(6 * e + 4 * rng.uniform())
        angles = np.sort(rng.uniform(0, 2 * math.pi, sectors))
        p["sectors"] = sectors
        p["angles"] = angles
        p["cracks"] = [walk(rng, (rz * 0.9 * math.cos(a), rz * 0.9 * math.sin(a)), a, R * rng.uniform(0.45, 0.85), R * 0.025, 0.08)
                       for a in angles]
        rings = []
        for _ in range(1 + int(1.5 * rng.uniform() + e)):
            rings.append((rng.uniform(rz * 1.6, R * 0.6), (rng.uniform(0, 1, sectors) < 0.65).astype(float)))
        p["rings"] = rings
        p["sector_tilt"] = rng.normal(0, 0.03, (sectors, 2))
        p["crumbs"] = disc_sites(rng, 360, rz * 1.15)
        p["crumb_u"] = rng.uniform(0, 1, 360)
    else:
        a = 0.011 + 0.007 * e + 0.0012 * p["j"][0]
        b = a * rng.uniform(0.5, 0.7)
        p.update(ga=a, gb=b, gangle=rng.uniform(-0.5, 0.5))
        # The splash of bare metal where the paint flaked off: 3.0 to 4.6 cm,
        # big enough to read on a robot across the arena.
        p["splash"] = 0.03 + 0.013 * e + 0.0025 * p["j"][2]
        p["flakes"] = np.concatenate([disc_sites(rng, 420, R * 0.7), disc_sites(rng, 60, R * 1.3)])
        p["flake_u"] = rng.uniform(0, 1, 480)
        k = rng.randint(5, 10)
        p["rays"] = rng.uniform(-math.pi, math.pi, k)
        p["ray_len"] = rng.uniform(1.1, 1.35, k)
        p["ray_width"] = rng.uniform(0.1, 0.22, k)
        p["blisters"] = disc_sites(rng, 700, R * 0.75)
        p["blister_u"] = rng.uniform(0, 1, 700)
        p["blister_r"] = rng.uniform(0.0006, 0.0018, 700)
        p["scratches"] = [walk(rng, (0, 0), ang, R * rng.uniform(0.3, 0.55), R * 0.03, 0.05)
                          for ang in rng.uniform(-math.pi, math.pi, rng.randint(0, 2))]
    return p


def concrete(ev, x, y, p):
    """Cast wall concrete under grey paint."""
    e = ev.energy
    R = ev.half
    rh, rc = p["rh"], p["rc"]
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    # Channel: near black, ragged.
    hole_rho = r / (rh * (1 + 0.22 * p["outline"](phi, 0, JAGGED)))
    hole = smooth(1.08, 0.88, hole_rho)
    # Crater: fragments whose site lies inside a ragged outline break away,
    # each leaving a tilted facet, so its edge follows the fragments.
    sites = p["sites"]
    sphi = np.arctan2(sites[:, 1], sites[:, 0] - 0.15 * rc)
    srho = np.hypot(sites[:, 0] - 0.15 * rc, sites[:, 1]) / (rc * (1 + 0.25 * p["outline"](sphi, 1)))
    removed = (srho < 1.0) | ((srho < 1.35) & (p["site_u"] < 1.4 * (1.35 - srho)))
    nearest, f1, gap = voronoi(x, y, sites)
    cell = removed[nearest]
    rho = r / rc
    cone = -(0.006 + 0.006 * e) * np.clip(1 - rho * rho / 1.3, 0, None) ** 0.75
    facet = (-0.0009 - 0.0022 * p["site_depth"][nearest] * np.clip(1.4 - srho[nearest], 0.15, 1)
             + p["site_tilt"][nearest, 0] * (x - sites[nearest, 0]) + p["site_tilt"][nearest, 1] * (y - sites[nearest, 1]) * 0.6)
    facet = np.minimum(facet, -0.0004)
    edge = smooth(0.0, 0.00035, gap)
    h = np.where(cell, np.minimum(facet, cone * 0.6) * (0.55 + 0.45 * edge), 0.0)
    h = np.minimum(h, np.where(cell, cone, 0.0))
    h = np.where(hole > 0.5, -0.025, h - 0.006 * hole)
    # Hairline cracks from the crater.
    dist, along = segment_distance(x, y, p["cracks"])
    width = 0.00045 * (1.5 - along)
    crack = smooth(width * 1.4, width * 0.3, dist) * smooth(1.0, 0.7, along) * (1 - cell)
    h -= 0.0009 * crack
    # Fresh fracture: cement paste with aggregate, lighter than the paint.
    exposed = cell.astype(float)
    pid, pd, _ = voronoi(x, y, p["pebbles"])
    pebble = smooth(p["pebble_u"][pid], p["pebble_u"][pid] * 0.7, pd) * exposed
    mid = 0.5 + 0.5 * p["fbm"](x, y, 0, R * 0.12)
    fine = p["fbm"](x, y, 1, R * 0.012, 3)
    h += 0.0002 * fine * exposed + 0.00015 * pebble
    paste = np.array([0.6, 0.57, 0.52]) * ((0.82 + 0.3 * mid + 0.15 * fine) * p["site_tone"][nearest])[..., None]
    paste = mix(paste, p["pebble_col"][pid], pebble * 0.8)
    # Crushed powder and soot line the crater, darkening towards the channel.
    paste *= (0.12 + 0.88 * smooth(rh * 0.95, rc * 0.9, r) ** 1.4)[..., None]
    col = mix(p["base"](x, y), paste, exposed)
    # Soot and dust: a soft dark halo, thrown a little downrange, mottled,
    # with specks of grit.
    rs = rc * (1.8 + 0.5 * e)
    sr = np.hypot((x - 0.18 * rc) / 1.12, y) / (rs * (1 + 0.18 * p["outline"](phi, 2)))
    soot = np.exp(-0.8 * sr * sr) * (0.8 + 0.5 * (0.5 + 0.5 * p["fbm"](x, y, 2, R * 0.08)))
    sid, sd, _ = voronoi(x, y, p["specks"])
    speck = smooth(p["speck_r"][sid], p["speck_r"][sid] * 0.4, sd) * (p["speck_u"][sid] < 0.6) * np.exp(-0.7 * sr * sr)
    soot = np.clip(np.maximum(soot * (0.85 + 0.15 * e), speck * 0.9), 0, 0.96) * (1 - exposed)
    sootcol = np.array([0.02, 0.019, 0.018])
    col = mix(col, sootcol, soot * (1 - exposed))
    col = mix(col, np.array([0.025, 0.024, 0.022]), crack * 0.9)
    col = mix(col, np.array([0.006, 0.006, 0.006]), hole)
    cover = np.maximum.reduce([exposed, hole, soot, crack * 0.9])
    return {
        "albedo": col,
        "height": h,
        "metal": np.zeros_like(x),
        "coverage": cover,
    }


def steel(ev, x, y, p):
    """Cold-rolled cabinet steel under navy enamel over grey primer."""
    e = ev.energy
    R = ev.half
    rh, rr = p["rh"], p["rr"]
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    # The petal each point belongs to, and how far it is from a tear.
    tears = p["tears"]
    d = np.angle(np.exp(1j * (phi[..., None] - tears)))
    nearest = np.argmin(np.abs(d), -1)
    gap = np.take_along_axis(np.abs(d), nearest[..., None], -1)[..., 0]
    petal = np.argmin(np.where(d > 0, d, 9.0), -1)  # the tear before this angle
    tear_reach = rh + (rr - rh) * p["tear_len"][nearest]
    slit = smooth(0.04, 0.012, gap * r / rh) * smooth(tear_reach * 1.02, tear_reach * 0.9, r)
    hole = np.maximum(smooth(1.06, 0.93, r / (rh * (1 + 0.1 * p["outline"](phi, 0, JAGGED)))), slit)
    # The rim bends into the hole, each petal at its own angle, so the torn
    # metal catches the lamps unevenly.
    rim_out = rr * (1 + 0.12 * p["outline"](phi, 1, JAGGED))
    t = np.clip((rim_out - r) / np.maximum(rim_out - rh, 1e-5), 0, 1)
    tilt = p["petal_tilt"][petal]
    h = -(0.0008 + 0.0012 * e) * tilt * t ** 1.6
    h -= (0.0005 + 0.0008 * e) * np.exp(-((r / (rr * 2.2)) ** 2))
    h = np.where(hole > 0.5, -0.02, h)
    rim = smooth(rim_out * 1.03, rim_out * 0.97, r)
    # Paint chips back in flakes: bare steel near the rim, grey primer outside.
    fid, _, _ = voronoi(x, y, p["flakes"])
    rb = rr * (1.25 + 0.3 * e + 0.08 * p["j"][2])
    rp = rb * (1.45 + 0.4 * e + 0.08 * p["j"][3])
    # Each flake breaks at its own radius, so the edge steps along flakes.
    u = p["flake_u"][fid]
    gone_b = r < rb * (1 + 0.25 * (u - 0.5)) * (1 + 0.12 * p["outline"](phi, 3))
    gone_p = r < rp * (1 + 0.22 * (u - 0.5)) * (1 + 0.15 * p["outline"](phi, 4))
    bare = np.maximum(gone_b.astype(float), rim)
    # Skid scratches through the paint.
    if p["skids"]:
        dist, along = segment_distance(x, y, p["skids"])
        bare = np.maximum(bare, smooth(0.00035, 0.0001, dist) * (1 - along))
    primer = np.clip(gone_p - bare, 0, 1)
    h -= 0.00006 * primer + 0.00012 * bare * (1 - rim)
    # A thin soot ring at the edge of the chipped paint, and a faint spray.
    ring_r = rp * (1.1 + 0.12 * p["outline"](phi, 2))
    soot = 0.8 * np.exp(-(((r - ring_r) / (0.35 * rp)) ** 2)) + 0.3 * np.exp(-((r / (rp * 1.8)) ** 2))
    soot *= 0.65 + 0.35 * (0.5 + 0.5 * p["fbm"](x, y, 0, R * 0.1))
    soot = np.clip(soot, 0, 0.85) * (1 - bare) * (1 - 0.6 * primer)
    brushed = p["fbm"](x * 0.15, y * 3.0, 1, R * 0.05, 3)
    steel_col = np.array([0.74, 0.74, 0.72]) * (0.88 + 0.22 * brushed)[..., None]
    primer_col = np.array([0.24, 0.24, 0.23]) * (0.9 + 0.2 * p["fbm"](x, y, 2, R * 0.05, 3))[..., None]
    col = p["base"](x, y)
    col = mix(col, primer_col, primer)
    col = mix(col, steel_col, bare)
    col = mix(col, np.array([0.02, 0.019, 0.018]), soot)
    col = mix(col, np.array([0.003, 0.003, 0.003]), hole)
    metal = np.clip(bare * (1 - hole), 0, 1)
    cover = np.maximum.reduce([bare, primer, soot, hole])
    return {"albedo": col, "height": h, "metal": metal, "coverage": cover}


def glass(ev, x, y, p):
    """Lens and screen glass."""
    R = ev.half
    rh, rz = p["rh"], p["rz"]
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    wob = 1 + 0.22 * p["outline"](phi, 0, JAGGED)
    hole = smooth(1.08, 0.9, r * wob / rh)
    cid, _, cgap = voronoi(x, y, p["crumbs"])
    crush = smooth(1.08, 0.9, r * wob / rz) * (1 - hole)
    crumb_edge = smooth(0.00035, 0.0, cgap) * crush
    dist, along = segment_distance(x, y, p["cracks"])
    radial = smooth(0.00042, 0.00008, dist * (1 + 1.2 * along)) * smooth(1.0, 0.7, along)
    sector = np.floor(((np.angle(np.exp(1j * phi)) + math.pi) / (2 * math.pi)) * p["sectors"]).astype(int) % p["sectors"]
    ring = np.zeros_like(x)
    for radius, present in p["rings"]:
        on = present[sector]
        ring = np.maximum(ring, on * smooth(0.00042, 0.00008, np.abs(r * (1 + 0.04 * p["outline"](phi, 1)) - radius)))
    crack = np.clip(np.maximum(radial, ring) * (1 - crush), 0, 1)
    tilt = p["sector_tilt"][sector]
    h = (tilt[..., 0] * x + tilt[..., 1] * y) * smooth(rz, R * 0.8, r) * 0.15
    h += -0.0005 * crack - 0.0003 * crumb_edge + 0.0004 * crush * (p["crumb_u"][cid] - 0.5)
    h = np.where(hole > 0.5, -0.012, h)
    frost = np.clip(np.maximum(crush * (0.75 + 0.25 * crumb_edge), crack), 0, 1)
    white = np.array([0.85, 0.88, 0.9]) * (0.85 + 0.15 * p["fbm"](x, y, 0, R * 0.03, 3))[..., None]
    col = mix(np.ones(x.shape + (3,)) * 0.05, white, frost)
    col = mix(col, np.array([0.004, 0.004, 0.004]), hole)
    return {"albedo": col, "height": h, "metal": np.zeros_like(x), "under": np.full(x.shape + (3,), 0.05),
            "coverage": np.clip(np.maximum(frost * np.maximum(crush, 0.85), hole), 0, 1)}


def armor(ev, x, y, p):
    """Robot armor: a gouge through the paint into the alloy."""
    e = ev.energy
    R = ev.half
    ga, gb = p["ga"], p["gb"]
    c, s = math.cos(p["gangle"]), math.sin(p["gangle"])
    u = c * x + s * y
    v = -s * x + c * y
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    # Elliptical radius of the gouge, ragged.
    q = np.hypot(u / ga, v / gb) / (1 + 0.12 * p["outline"](phi, 0, JAGGED))
    depth = 0.0022 + 0.003 * e
    gouge = smooth(1.05, 0.9, q)
    h = -depth * np.clip(1 - q * q, 0, None) ** 0.6
    # The torn, molten lip rises around it.
    lip = smooth(0.85, 1.05, q) * smooth(1.6, 1.15, q)
    h += 0.0007 * lip
    # The splash: paint flaked off in chips, each at its own radius, with
    # rays of bare metal thrown further along a few directions.
    fid, _, fgap = voronoi(x, y, p["flakes"])
    fu = p["flake_u"][fid]
    rs = np.hypot(u / 1.12, v) / (p["splash"] * (1 + 0.16 * p["outline"](phi, 3)))
    d = np.abs(np.angle(np.exp(1j * (phi[..., None] - p["rays"]))))
    ray = np.max(smooth(p["ray_width"], p["ray_width"] * 0.3, d) * (r[..., None] < p["splash"] * p["ray_len"] * (0.85 + 0.3 * fu[..., None])), -1)
    torn = np.maximum((rs < 1 + 0.4 * (fu - 0.5)).astype(float), ray)
    bare = np.clip(np.maximum(torn, lip), 0, 1) * (1 - gouge)
    # Primer shows in a ring of chips just beyond the bare metal.
    primer = (rs < 1.16 + 0.4 * (fu - 0.5)).astype(float) * (1 - bare) * (1 - gouge)
    # Scratches the round dragged through the paint.
    if p["scratches"]:
        dist, along = segment_distance(x, y, p["scratches"])
        bare = np.maximum(bare, smooth(0.0006, 0.00015, dist) * smooth(1.0, 0.5, along) * (1 - gouge))
    # Each chip's broken edge steps down from the paint.
    h -= 0.00012 * bare * (1 - lip) + 0.00006 * primer
    h -= 0.00008 * smooth(0.0004, 0.0, fgap) * np.clip(torn + primer, 0, 1) * (1 - gouge)
    # Blistered, burnt paint further out; some blisters popped.
    burn = smooth(1.4, 1.05, rs * (1 + 0.1 * p["outline"](phi, 1))) * (1 - bare) * (1 - primer) * (1 - gouge)
    bid, bd, _ = voronoi(x, y, p["blisters"])
    bub = smooth(p["blister_r"][bid], p["blister_r"][bid] * 0.3, bd) * (p["blister_u"][bid] < 0.6) * burn
    popped = bub * (p["blister_u"][bid] < 0.2)
    h += 0.00035 * bub * (1 - popped) - 0.0001 * popped
    soot = np.exp(-1.6 * (rs / 1.5) ** 2) * (0.6 + 0.4 * (0.5 + 0.5 * p["fbm"](x, y, 0, R * 0.08)))
    soot = np.clip(soot, 0, 0.7) * (1 - bare) * (1 - primer) * (1 - gouge)
    paint = p["base"](x, y)
    burnt = mix(paint * 0.55, np.array([0.05, 0.032, 0.02]), 0.7)
    grain = p["fbm"](x * 0.2, y * 2.5, 1, R * 0.05, 3)
    alloy = np.array([0.8, 0.81, 0.82]) * (0.87 + 0.18 * grain)[..., None]
    # Lead and powder smeared over the metal near the gouge.
    smear = smooth(1.7, 1.0, q) * (0.6 + 0.4 * (0.5 + 0.5 * p["fbm"](x, y, 3, R * 0.03, 3)))
    alloy = mix(alloy, np.array([0.16, 0.16, 0.17]), smear * 0.7)
    char = np.array([0.012, 0.010, 0.009]) * (0.7 + 0.6 * (0.5 + 0.5 * p["fbm"](x, y, 2, R * 0.02, 3)))[..., None]
    col = mix(paint, np.array([0.022, 0.02, 0.018]), soot)
    col = mix(col, burnt, burn)
    col = mix(col, np.array([0.03, 0.028, 0.026]), popped)
    col = mix(col, np.array([0.3, 0.3, 0.29]), primer)
    col = mix(col, alloy, bare)
    col = mix(col, char, gouge)
    metal = np.clip(bare * (1 - 0.5 * smear), 0, 1)
    cover = np.maximum.reduce([bare, primer, burn * 0.9, soot, gouge, popped])
    return {"albedo": col, "height": h, "metal": metal, "coverage": cover}


SHAPES = {"concrete": concrete, "steel": steel, "glass": glass, "armor": armor}


# ---------------------------------------------------------------- Blender


def game_textures():
    """The game's material arrays: albedo in sRGB bytes, decoded to linear."""
    def linear(c):
        c = c / 255.0
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    # damage_dataset.py unpacks both before Blender starts.
    arena = np.fromfile(ROOT / "build/materials/albedo_roughness.rgba", np.uint8).reshape(-1, 1024, 1024, 4)
    gear = np.fromfile(ROOT / "build/materials-gear/gear_albedo_roughness.rgba", np.uint8).reshape(4, 512, 512, 4)

    # Normalise each scan by its mean, then dye it as the game paints it.
    def dyed(tex, color):
        lin = linear(tex[..., :3].astype(np.float64))
        return lin / lin.reshape(-1, 3).mean(0), np.array(color)

    textures = {}
    tex, tint = dyed(arena[0], (0.30, 0.31, 0.33))  # cast wall, painted grey
    textures["concrete"] = (tex, 2.2, tint)
    tex, tint = dyed(arena[2], (0.035, 0.05, 0.075))  # cabinet steel, navy enamel
    textures["steel"] = (tex, 2.0, tint)
    tex, tint = dyed(arena[2], (0.03, 0.035, 0.04))  # glass: only its edges matter
    textures["glass"] = (tex, 2.0, tint)
    tex, tint = dyed(gear[0], (0.089, 0.107, 0.125))  # Kiln "Iron" armor paint
    textures["armor"] = (tex, 0.38, tint)
    return textures


def setup_scene(device, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = device
    if device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    # One thread order: the same seed bakes the same bytes.
    scene.cycles.seed = 0
    scene.render.bake.margin = 4
    scene.render.bake.use_clear = True
    world = bpy.data.worlds.new("Arena")
    world.use_nodes = True
    scene.world = world
    # Occlusion reaches a crater's depth.
    world.light_settings.distance = 0.02
    return scene


def build_patch():
    """A flat grid with a UV per vertex equal to its tile position."""
    n = GRID
    t = np.linspace(-1, 1, n)
    u, v = np.meshgrid(t, -t)
    verts = np.stack([u.ravel(), v.ravel(), np.zeros(n * n)], 1)
    idx = np.arange(n * n).reshape(n, n)
    quads = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
    mesh = bpy.data.meshes.new("Patch")
    mesh.vertices.add(n * n)
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.astype(np.int32).ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", (np.arange(len(quads)) * 4).astype(np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(quads), 4, np.int32))
    mesh.update(calc_edges=True)
    uv = mesh.uv_layers.new(name="Tile")
    loop_uv = np.stack([(u.ravel() + 1) / 2, (v.ravel() + 1) / 2], 1)[quads.ravel()]
    uv.data.foreach_set("uv", loop_uv.astype(np.float32).ravel())
    mesh.shade_smooth()
    obj = bpy.data.objects.new("Patch", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def image(name, size, data=False):
    img = bpy.data.images.new(name, size, size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color" if data else "Linear Rec.709"
    return img


def build_material(obj, size):
    """Principled BSDF driven by the event's albedo and metal maps, with an
    image node as the bake target."""
    mat = bpy.data.materials.new("Damage")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    albedo = nodes.new("ShaderNodeTexImage")
    albedo.image = image("Albedo", size)
    albedo.interpolation = "Closest"
    data = nodes.new("ShaderNodeTexImage")
    data.image = image("RoughMetal", size, True)
    data.interpolation = "Closest"
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(albedo.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(data.outputs["Color"], split.inputs["Color"])
    links.new(split.outputs["Red"], bsdf.inputs["Roughness"])
    links.new(split.outputs["Green"], bsdf.inputs["Metallic"])
    target = nodes.new("ShaderNodeTexImage")
    target.image = image("Bake", BAKE, True)
    nodes.active = target
    obj.data.materials.append(mat)
    return mat, albedo.image, data.image, target.image


def set_pixels(img, rgba):
    """rgba: (n, n, 4) with row 0 at the top of the tile."""
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1]).astype(np.float32).ravel())


def get_pixels(img):
    n = img.size[0]
    buf = np.empty(n * n * 4, np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(n, n, 4)[::-1]


def bake(kind, target, samples):
    bpy.context.scene.cycles.samples = samples
    bpy.ops.object.bake(type=kind, normal_space="OBJECT", use_clear=True, margin=4)
    return get_pixels(target)


def downsample(a, k=SUPER):
    n = a.shape[0] // k
    return a.reshape(n, k, n, k, *a.shape[2:]).mean((1, 3))


def shape(ev, x, y, p):
    out = SHAPES[ev.material](ev, x, y, p)
    cover = np.clip(out["coverage"], 0, 1)
    # The game blends the tile over its own surface as premultiplied colour,
    # so keep only what the damage adds: the albedo above was mixed over the
    # undamaged material, and multiplying it by coverage again would let
    # half the wall show through translucent soot.
    under = out.get("under")
    under = p["base"](x, y) if under is None else under
    premult = np.clip(out["albedo"] - (1 - cover)[..., None] * under, 0, cover[..., None])
    # Fade to nothing before the tile's edge along a ragged line: the game
    # clamps to zero there, and no square border may show.
    phi = np.arctan2(y, x)
    edge = np.hypot(x, y) / ev.half / (1 + 0.06 * angular(phi, p["seeds"][3], RAGGED))
    # The outline wobbles by 6 %, so fading out by 0.94 of the radius ends
    # inside the inscribed circle on every side.
    fade = smooth(0.94, 0.78, edge)
    out["coverage"] = cover * fade
    out["premultiplied"] = premult * fade[..., None]
    return out


def apply_event(ev, textures, obj, albedo_img, data_img):
    p = plan(ev, textures[ev.material])
    # Geometry in metres, so normals and occlusion see true slopes; X is
    # downrange.
    vx, vy = ev.coords(GRID, True)
    geo = shape(ev, vx, vy, p)
    co = np.stack([vx.ravel(), vy.ravel(), geo["height"].ravel()], 1)
    obj.data.vertices.foreach_set("co", co.astype(np.float32).ravel())
    obj.data.update()
    # Maps: texel centres of the supersampled bake grid.
    tx, ty = ev.coords(BAKE, False)
    maps = shape(ev, tx, ty, p)
    a = np.concatenate([maps["albedo"], np.ones(tx.shape + (1,))], -1)
    set_pixels(albedo_img, np.clip(a, 0, 1))
    rough = np.where(maps["metal"] > 0.5, 0.25, 0.75)
    d = np.stack([rough, maps["metal"], np.zeros_like(tx), np.ones_like(tx)], -1)
    set_pixels(data_img, d)
    return maps, p


def flatten(obj):
    co = np.zeros(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] = 0
    obj.data.vertices.foreach_set("co", co.ravel())
    obj.data.update()


def render_views(path, ev, obj, maps, p, albedo_img, data_img):
    """Before and after under two ceiling tubes and a dim room, from 25 degrees."""
    scene = bpy.context.scene
    world = scene.world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.05, 0.055, 0.065, 1)
    bg.inputs["Strength"].default_value = 1.0
    if "Tube" not in bpy.data.objects:
        for k in range(2):
            light = bpy.data.lights.new(f"Tube{k}", "AREA")
            light.shape = "RECTANGLE"
            light.size = 1.2
            light.size_y = 0.08
            light.energy = 6
            light.color = (1.0, 0.97, 0.92)
            lo = bpy.data.objects.new("Tube" if k == 0 else f"Tube{k}", light)
            scene.collection.objects.link(lo)
        cam = bpy.data.cameras.new("Eye")
        cam.lens = 50
        co = bpy.data.objects.new("Eye", cam)
        scene.collection.objects.link(co)
        scene.camera = co
    co = bpy.data.objects["Eye"]
    # The patch is a wall; the lights hang in front of and above it.
    obj.rotation_euler = (math.radians(90), 0, 0)
    for k, lo in enumerate(o for o in bpy.data.objects if o.name.startswith("Tube")):
        lo.location = ((-0.5 + k) * 0.4, -0.9, 0.7)
        lo.rotation_euler = (math.radians(55), 0, 0)
    dist = 2.6 * ev.half
    co.location = (dist * 0.25, -dist, dist * 0.15)
    co.rotation_euler = (math.radians(83), 0, math.radians(14))
    scene.render.resolution_x = 360
    scene.render.resolution_y = 360
    scene.cycles.samples = 64
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.render.filepath = str(path) + "-after.png"
    bpy.ops.render.render(write_still=True)
    # Undamaged: flat, with the base material only.
    tx, ty = ev.coords(BAKE, False)
    flatten(obj)
    set_pixels(albedo_img, np.concatenate([p["base"](tx, ty), np.ones(tx.shape + (1,))], -1))
    d = get_pixels(data_img)
    d[..., 1] = 0
    d[..., 0] = 0.75 if ev.material == "concrete" else 0.4
    set_pixels(data_img, d)
    scene.render.filepath = str(path) + "-before.png"
    bpy.ops.render.render(write_still=True)
    obj.rotation_euler = (0, 0, 0)


def main():
    args = parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    textures = game_textures()
    setup_scene(args.device, args.occlusion_samples)
    obj = build_patch()
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mat, albedo_img, data_img, target = build_material(obj, BAKE)
    tiles = np.zeros((args.count, TILE, TILE, 8), np.float16)
    params = np.zeros((args.count, 3), np.float32)
    start = time.time()
    for k in range(args.count):
        index = args.first + k
        ev = Event(args.material, index)
        maps, p = apply_event(ev, textures, obj, albedo_img, data_img)
        normal = bake("NORMAL", target, 4)
        occlusion = bake("AO", target, args.occlusion_samples)
        # Object space: X downrange, Y up the tile, Z out of the surface.
        n = normal[..., :3] * 2 - 1
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
        tile = np.concatenate([maps["premultiplied"], maps["coverage"][..., None], n[..., :2], occlusion[..., :1],
                               maps["metal"][..., None]], -1)
        tiles[k] = downsample(tile).astype(np.float16)
        params[k] = (MATERIALS.index(args.material), ev.energy, ev.seed)
        if k < args.renders:
            render_views(out / f"view-{args.material}-{index}", ev, obj, maps, p, albedo_img, data_img)
            apply_event(Event(args.material, index), textures, obj, albedo_img, data_img)
        print(f"{args.material} {index} {time.time() - start:.1f}s", flush=True)
    np.savez(out / f"{args.material}-{args.first:05d}.npz", tiles=tiles, params=params)
    print(f"done {args.material} {args.first}+{args.count} in {time.time() - start:.1f}s", flush=True)


main()
