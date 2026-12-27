"""The faces of the box kit: every part of every case, cabinet and machine.

Numpy only. MODELS lists the faces with their place in the four layers of the
game's texture arrays; build(name) returns the parts and the print of one.
boxes_shapes.py explains the axes. docs/box-kit.md says how it is run.

The game draws faces of several sizes from one tile. It cuts a tile and never
stretches it, so some places of a tile must keep a rule: `C` is half the width
of the plate in the middle, which may stand directly beside any column farther
out; `seams` are the columns where the left half may meet the right one.
"""

import math

import numpy as np

from boxes_shapes import *  # noqa: F403  the shapes are this file's language

# Name: layer, texel rectangle (x, y, width, height), metres (x0, y0, x1, y1).
MODELS = {
    "case-long": (8, (44, 44, 1960, 896), (-1.225, 0.0, 1.225, 1.12)),
    "case-heavy": (8, (44, 1064, 1680, 896), (-1.05, 0.0, 1.05, 1.12)),
    "top-wide": (9, (44, 44, 1680, 1320), (-1.05, -0.825, 1.05, 0.825)),
    "top-long": (9, (44, 1452, 1960, 520), (-1.225, -0.325, 1.225, 0.325)),
    "container": (10, (48, 176, 736, 1696), (0.0, 0.0, 1.15, 2.65)),
    "cabinet": (10, (912, 176, 1024, 1696), (-0.8, 0.0, 0.8, 2.65)),
    "fan": (11, (48, 48, 1117, 1152), (-0.8725, 0.10, 0.8725, 1.90)),
    "coolant": (11, (48, 1264, 1117, 736), (-0.8725, 0.10, 0.8725, 1.90)),
    "locker": (11, (1264, 48, 694, 1741), (-0.5425, 0.13, 0.5425, 2.85)),
}
# Where the close view of each face looks.
NEAR = {"case-long": (0.93, 0.78), "case-heavy": (0.80, 0.82), "top-wide": (0.80, 0.58), "top-long": (0.95, 0.14), "container": (0.34, 0.36),
        "cabinet": (0.42, 1.55), "fan": (0.50, 0.48), "coolant": (0.33, 0.95), "locker": (-0.28, 1.22)}
LAYERS = {8: "CaseSides", 9: "CaseTops", 10: "TallSides", 11: "Machines"}

# Prints. The arena is a dark place: its white walls reflect about a third.
IVORY = (0.36, 0.345, 0.30)
YELLOW = (0.43, 0.195, 0.012)
INK = (0.016, 0.017, 0.019)
SIGNAL = (0.30, 0.024, 0.012)


class Face:
    """One face under construction."""

    def __init__(self, name):
        self.name = name
        self.layer, self.rect, self.box = MODELS[name]
        self.x0, self.y0, self.x1, self.y1 = self.box
        self.seed = 1009 * (list(MODELS).index(name) + 1)
        self.rng = np.random.RandomState(self.seed)
        self.parts = []
        self.prints = []  # (kind, class it lies on, arguments)
        self.dents = []  # (x, y, radius, depth)
        self.seams = []  # |x| where left meets right, from the middle
        self.wrap_x = None  # (start, period) of a face that repeats
        self.even_y = []
        self.wear = 1.0
        self.dirt = 1.0
        self.floor = True  # stands on the floor: splashes and dust from below
        self.near = NEAR[name]
        self.scan = 0.37 + 0.11 * (self.seed % 7)  # where the coat's photo begins; it repeats mirrored
        self.runs = None  # (from which height, scale, shift, how much) of the photographed rust
        self.facts = {}

    def add(self, *parts):
        for p in parts:
            if isinstance(p, (list, tuple)):
                self.add(*p)
            else:
                self.parts.append(p)
        return self

    def print(self, kind, cls, *args, **kw):
        self.prints.append((kind, cls, args, kw))

    def rivets(self, points, r=0.0045, z=-0.0005, high=0.0022, cls=ZINC, leaks=0.5):
        for x, y in points:
            self.add(dome(cls, x, y, r, z, high, leaks=leaks))

    def pocket(self, cx, cy, w, h, r=0.004):
        """Cut a hole into the sheets so far, for a part that is let into them."""
        for p in self.parts:
            if p.grid:
                v = p.verts
                d = box_distance(v[:, 0], v[:, 1], cx, cy, w / 2, h / 2, r)
                v[d < 0, 2] = np.minimum(v[d < 0, 2], -0.055)

    def dent(self, *dents):
        self.dents += list(dents)

    def bend(self, x, y):
        """How far the dents push the sheet in at a point."""
        out = np.zeros(np.broadcast(x, y).shape)
        for k, (cx, cy, r, deep) in enumerate(self.dents):
            d = np.hypot(x - cx, y - cy) / r
            # Sheet metal creases: a dent is a cone with a soft tip.
            a = np.arctan2(y - cy, x - cx)
            d = d * (1 + 0.16 * np.cos(2 * a + k) + 0.10 * np.cos(3 * a + 2.1 * k))
            out += deep * (0.55 * np.exp(-3.2 * d * d) + 0.45 * np.clip(1 - d, 0, 1))
        return out

    def finish(self):
        for p in self.parts:
            v = p.verts
            if p.grid:
                # No sheet is flat: it buckles a little between its welds.
                x, y = v[:, 0], v[:, 1]
                wave = np.sin(x * 23.0 + 2.0 * np.sin(y * 9.0 + self.seed)) * np.sin(y * 17.0 + 2.0 * np.sin(x * 7.0))
                v[:, 2] -= 0.0006 * (1 + wave)
            if p.bends:
                v[:, 2] -= np.where(v[:, 2] > BACK + 1e-6, self.bend(v[:, 0], v[:, 1]), 0)
            else:
                v[:, 2] -= self.bend(v[:, 0].mean(), v[:, 1].mean())
            np.minimum(v[:, 2], 0.004, out=v[:, 2])
        return self


def both(xs):
    return [s * x for x in xs for s in (-1, 1)]


# ---------------------------------------------------------------- fittings


def data_plate(f, cx, cy, w, h, z, lines, head=None, rivet=0.0035):
    """A riveted aluminium plate with printed lines."""
    f.add(plate(PLATE, cx, cy, w, h, 0.006, z - 0.01, z, 0.0006))
    f.rivets([(cx + sx * (w / 2 - 0.008), cy + sy * (h / 2 - 0.008)) for sx in (-1, 1) for sy in (-1, 1)],
             rivet, z, 0.0016, leaks=0.25)
    f.print("frame", PLATE, cx, cy, w - 0.026, h - 0.012, 0.0011, INK)
    top = cy + h / 2 - 0.006
    if head:
        f.print("bar", PLATE, cx, top - 0.0135, w - 0.026, 0.027, head[1])
        f.print("text", PLATE, head[0], cx, top - 0.0135, 0.0145, IVORY if head[1] == INK else INK, weight=0.19)
        top -= 0.027
    pitch = (top - (cy - h / 2 + 0.006)) / len(lines)
    for i, line in enumerate(lines):
        y = top - (i + 0.5) * pitch
        if "|" in line:
            left, right = line.split("|")
            size = min(0.0115, 0.62 * pitch)
            f.print("text", PLATE, left, cx - w / 2 + 0.020 + text_width(left, size) / 2, y, size, INK, weight=0.17)
            f.print("text", PLATE, right, cx + w / 2 - 0.020 - text_width(right, size) / 2, y, size, INK, weight=0.17)
        else:
            f.print("text", PLATE, line, cx, y, min(0.0125, 0.62 * pitch), INK, weight=0.17)
        if i:
            f.print("bar", PLATE, cx, y + pitch / 2, w - 0.026, 0.0008, INK)


def butterfly(f, cx, cy, z, wide=0.146, high=0.196):
    """A recessed butterfly latch over the parting line at cy: a dish with a
    turning wing on the lower part, a hook, and a strike plate on the lid."""
    f.pocket(cx, cy, wide - 0.012, high - 0.012)
    split = cy + 0.030
    low, top = cy - high / 2, cy + high / 2
    h1, h2 = split - 0.0015 - low, top - split - 0.0015
    c1, c2 = low + h1 / 2, top - h2 / 2
    f.add(plate(ZINC, cx, c1, wide, h1, 0.010, z - 0.012, z, 0.0022,
                dish=(wide - 0.036, h1 - 0.030, 0.020, 0.0135, 0.0045), leaks=0.8))
    f.add(plate(ZINC, cx, c2, wide, h2, 0.010, z - 0.012, z, 0.0022,
                dish=(0.056, h2 - 0.020, 0.008, 0.0095, 0.0035), leaks=0.3))
    floor = z - 0.0135
    f.add(disc(ZINC, cx, c1 - 0.004, 0.0235, floor - 0.002, floor + 0.0058, 0.0014),
          disc(CAST, cx, c1 - 0.004, 0.0120, floor, floor + 0.0088, 0.0012),
          socket(cx, c1 - 0.004, 0.0062, floor + 0.0088, f.rng))
    lean = f.rng.uniform(-0.05, 0.05)
    for s in (-1, 1):
        # Each wing is a thumb plate with a rolled rim, on a neck.
        wx, wy = cx + s * 0.0345, c1 - 0.004 + s * lean * 0.03
        f.add(plate(ZINC, wx, wy, 0.030, 0.054, 0.012, floor, floor + 0.0098, 0.0020,
                    dish=(0.018, 0.038, 0.008, 0.0035, 0.0014)),
              plate(ZINC, cx + s * 0.019, wy, 0.020, 0.016, 0.003, floor, floor + 0.0072, 0.0015))
    # The hook's arm reaches over the split into the strike.
    f.add(plate(ZINC, cx, split + 0.002, 0.026, 0.064, 0.005, floor, z - 0.0020, 0.0022,
                dish=(0.010, 0.040, 0.004, 0.0028, 0.0012)),
          plate(CAST, cx, split + 0.0335, 0.040, 0.0095, 0.003, floor, z - 0.0008, 0.0022))
    f.rivets([(cx + sx * (wide / 2 - 0.0095), y) for sx in (-1, 1) for y in (low + 0.0105, split - 0.0115, top - 0.0105)],
             0.0046, z, 0.0022, leaks=0.7)


def bail_handle(f, cx, cy, z, wide=0.225, high=0.120):
    """A spring handle that lies in its dish, with a rubber grip."""
    f.pocket(cx, cy, wide - 0.012, high - 0.012)
    f.add(plate(BLACK, cx, cy, wide, high, 0.012, z - 0.012, z, 0.0020,
                dish=(wide - 0.034, high - 0.034, 0.016, 0.0145, 0.0048), leaks=0.5))
    floor = z - 0.0145
    a, top, low, zb = wide / 2 - 0.036, cy + high / 2 - 0.036, cy - high / 2 + 0.034, floor + 0.0072
    path = rounded_path([(cx - a, top, zb), (cx - a, low, zb), (cx + a, low, zb), (cx + a, top, zb)], 0.020)
    f.add(tube(ZINC, path, 0.0045))
    grip = np.linspace(-1, 1, 160)
    # Moulded rings on the grip.
    r = 0.0085 - 0.0012 * smooth(0.55, 0.95, np.cos(grip * math.pi * 11)) - 0.004 * smooth(0.965, 1.0, np.abs(grip))
    f.add(tube(RUBBER, np.stack([cx + grip * 0.062, np.full(160, low), np.full(160, zb)], 1), r, 24))
    for s in (-1, 1):
        f.add(rail(ZINC, round_profile([(cx + s * a - 0.012, floor), (cx + s * a - 0.012, floor + 0.010),
                                        (cx + s * a + 0.012, floor + 0.010), (cx + s * a + 0.012, floor)], 0.004),
                   top - 0.010, top + 0.010, axis="y", bends=False))
    f.rivets([(cx + sx * (wide / 2 - 0.009), cy + sy * (high / 2 - 0.009)) for sx in (-1, 1) for sy in (-1, 1)], 0.0044, z)


def toggle(f, cx, cy, z, lid):
    """An over-centre clamp: base, bent lever, two rods and the catch on the
    lid. z is the sheet it stands on, `lid` that of its catch."""
    f.add(plate(ZINC, cx, cy - 0.052, 0.078, 0.120, 0.006, z - 0.01, z + 0.0032, 0.0012, leaks=0.8))
    for s in (-1, 1):
        # Cheeks that hold the pivot.
        f.add(plate(ZINC, cx + s * 0.029, cy - 0.030, 0.0065, 0.056, 0.003, z, z + 0.0155, 0.0012))
        f.add(tube(ZINC, [(cx + s * 0.0195, cy - 0.036, z + 0.0095), (cx + s * 0.0195, cy + 0.030, z + 0.0108),
                          (cx + s * 0.0195, cy + 0.066, max(lid + 0.004, z + 0.0108))], 0.0033, 14))
    f.add(tube(CAST, [(cx - 0.034, cy - 0.030, z + 0.0105), (cx + 0.034, cy - 0.030, z + 0.0105)], 0.0048))
    lever = round_profile([(cy - 0.112, z), (cy - 0.112, z + 0.0175), (cy - 0.096, z + 0.0120), (cy - 0.040, z + 0.0105),
                           (cy - 0.018, z + 0.0165), (cy - 0.018, z)], (0, 0.004, 0.012, 0.02, 0.005, 0), 8)
    f.add(rail(ZINC, lever, cx - 0.0145, cx + 0.0145, bends=False))
    top = cy + 0.066
    f.add(plate(ZINC, cx, top + 0.012, 0.078, 0.046, 0.005, min(lid, z) - 0.01, lid + 0.003, 0.0012, leaks=0.4))
    hook = round_profile([(top - 0.010, lid), (top - 0.010, lid + 0.0120), (top + 0.006, lid + 0.0145), (top + 0.012, lid)], 0.005)
    f.add(rail(CAST, hook, cx - 0.027, cx + 0.027, bends=False))
    f.rivets([(cx + s * 0.031, y) for s in (-1, 1) for y in (cy - 0.104, cy + 0.093)], 0.0040, z + 0.0032, leaks=0.7)


def casting(f, cx, cy, w, h, sx, sy, leg=0.010, z=0.0, hole=(0.058, 0.040)):
    """A cast corner with the oblong hole of a lifting hook. (sx, sy) is the
    corner of the box that it sits in: its bevels go around those edges."""
    pts = np.array([(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)])
    outer = {}
    if sx:
        outer[1 if sx > 0 else 3] = leg
    if sy:
        outer[2 if sy > 0 else 0] = leg
    n = 9
    legs = np.full(4, 0.0045)
    for e, d in outer.items():
        legs[e] = d

    def outline(d, r):
        q = inset(pts, d)
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        return rrect((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, r)

    rings = [(outline(np.zeros(4), 0.005), z - 0.05), (outline(np.zeros(4), 0.005), z - leg)]
    for t in np.linspace(0, math.pi / 2, n):
        k = 0.7 * (1 - math.cos(t)) + 0.3 * t / (math.pi / 2)
        rings.append((outline(legs * k, 0.005), z - leg * (1 - (0.7 * math.sin(t) + 0.3 * t / (math.pi / 2)))))
    if hole:
        ox, oy = cx - 0.006 * sx, cy - 0.006 * sy
        f.pocket(ox, oy, hole[0] + 0.008, hole[1] + 0.008, min(hole) / 2)
        rings += [(rrect(ox, oy, hole[0] - 2 * i, hole[1] - 2 * i, min(hole) / 2 - i), zz) for i, zz in
                  [(-0.006, z), (-0.004, z - 0.0005), (-0.001, z - 0.0026), (0.0, z - 0.006), (0.0, z - 0.045)]]
    f.add(loft(CAST, rings, leaks=0.9))


def middle(f, y0, y1, z):
    """The plate welded over the ribs. Its raised rim ends exactly at |x| = .25,
    where the game may set it beside any other column."""
    def form(x, y):
        edge = np.minimum(0.250 - np.abs(x), np.minimum(y - y0, y1 - y))
        return z - 0.0058 * smooth(0.0085, 0.0125, edge) - chamfer(edge, 0.0022, 0.0015)

    f.add(sheet(PAINT, -0.250, y0, 0.250, y1, form, 0.001, leaks=0.3))


def corner(f, points, outer, z=-0.0020):
    """A corner guard folded from thick plate, with a raised middle."""
    points = np.asarray(points, float)
    f.add(slab(ZINC, points, -0.03, z, 0.0022, outer, leaks=0.9))
    legs = np.full(len(points), 0.012)
    for e in outer:
        legs[e] = 0.019
    f.add(slab(ZINC, inset(points, legs), z - 0.004, z + 0.0030, 0.0026))


def shackle(f, cx, cy, z, r=0.034):
    """A lashing ring that hangs from its welded strap."""
    a = np.linspace(-0.40 * math.pi, 1.40 * math.pi, 60) + math.pi
    path = np.stack([cx + r * np.cos(a), cy - 0.018 + r * np.sin(a), np.full(60, z + 0.0085)], 1)
    f.add(plate(PAINT, cx, cy + 0.004, 0.098, 0.044, 0.006, z - 0.01, z + 0.0036, 0.0012),
          tube(ZINC, path, 0.0062, 18, leaks=0.4))
    strap = round_profile([(cy - 0.006, z), (cy - 0.006, z + 0.0150), (cy + 0.022, z + 0.0150), (cy + 0.022, z)], 0.006)
    f.add(rail(ZINC, strap, cx - 0.021, cx + 0.021, bends=False))
    f.rivets([(cx + s * 0.038, cy + 0.004) for s in (-1, 1)], 0.0052, z + 0.0036, leaks=0.6)


def weld(points, z, rng, r=0.0042):
    """A hand-laid bead of weld: overlapping scales along a line."""
    p = np.asarray(points, float)
    length = np.linalg.norm(p[1] - p[0])
    n = max(4, int(length / 0.0011))
    t = np.linspace(0, 1, n)
    along = t * length
    wobble = np.convolve(rng.normal(0, 1, n + 40), np.ones(41) / 41, "valid") * 0.0045
    d = (p[1] - p[0]) / length
    path = p[0] + t[:, None] * (p[1] - p[0]) + wobble[:, None] * np.array([-d[1], d[0]])
    radius = r * (0.90 + 0.10 * np.abs(np.sin(along * math.pi / 0.0085 + wobble * 700)) + 0.5 * wobble / 0.0045 * 0.12)
    return tube(WELD, np.column_stack([path, np.full(n, z - 0.0012)]), radius, 12, leaks=0.35)


def chamfer(e, leg, soft=0.003):
    """Depth of a 45 degree bevel at distance e from the edge of the box."""
    d = leg - e
    return 0.5 * (d + np.sqrt(d * d + soft * soft)) - 0.5 * soft * soft / np.abs(leg + soft)


# ---------------------------------------------------------------- freight cases


def case_long():
    """The side of a transit case: a black frame, a ribbed coloured body and a
    lid that butterfly latches hold down on its gasket."""
    f = Face("case-long")
    X, Y = 1.225, 1.12
    part = 0.880  # the parting line
    f.seams = [0.90]
    f.runs = (1.075, 1.6, 0.25, 0.45)
    f.dent((-0.52, 0.19, 0.16, 0.005), (0.78, 0.70, 0.13, 0.0045), (0.33, 1.03, 0.12, 0.004), (-0.94, 0.42, 0.11, 0.0045),
           (0.62, 0.085, 0.10, 0.004), (-0.30, 1.105, 0.07, 0.0045), (0.86, 1.10, 0.06, 0.004))
    ribs = [0.325 + 0.122 * k for k in range(5)]

    def body(x, y):
        a = np.abs(x)
        z = np.full(x.shape, -0.0200)
        for c in ribs:
            z += swage(segment(a, y, c, 0.235, c, 0.735), 0.034, 0.0125)
        # The sheet is folded up where it meets the frame.
        edge = np.minimum(np.minimum(X - 0.094 - a, y - 0.118), 0.842 - y)
        return z + 0.008 * (1 - smooth(0.0, 0.013, edge))

    def lid(x, y):
        a = np.abs(x)
        z = np.full(x.shape, -0.0200)
        z += swage(segment(a, y, 0.0, 1.000, 0.840, 1.000), 0.036, 0.0130)
        edge = np.minimum(np.minimum(X - 0.094 - a, y - 0.918), 1.078 - y)
        return z + 0.008 * (1 - smooth(0.0, 0.013, edge))

    f.add(sheet(PAINT, -X + 0.090, 0.112, X - 0.090, 0.848, body), sheet(PAINT, -X + 0.090, 0.912, X - 0.090, 1.084, lid))
    for s in (-1, 1):
        # Posts, folded around the upright edge, with a drawn groove.
        def post(x, y, s=s):
            e = X - s * x
            z = -0.0050 - chamfer(np.minimum(e, Y - y), 0.028) - 0.0042 * np.exp(-((e - 0.066) / 0.0055) ** 2)
            return z - 0.010 * smooth(0.0935, 0.0985, e)

        for y0, y1 in ((0.050, part - 0.0085), (part + 0.0085, Y)):
            x0, x1 = sorted((s * (X - 0.098), s * X))
            f.add(sheet(BLACK, x0, y0, x1, y1, post, leaks=0.2))
        for y in (0.275, 0.455, 0.635, 0.765):
            f.add(socket(s * (X - 0.047), y, 0.0078, -0.0052, f.rng, leaks=0.8))
    # Rails. They stop beside the latches, which stand in pockets.
    gap = [(-X + 0.098, -1.082), (-0.922, 0.922), (1.082, X - 0.098)]
    for x0, x1 in gap:
        f.add(rail(BLACK, round_profile([(0.832, -0.03), (0.832, -0.0045), (0.8705, -0.0045), (0.8705, -0.03)], 0.0045), x0, x1),
              rail(BLACK, round_profile([(0.8895, -0.03), (0.8895, -0.0045), (0.928, -0.0045), (0.928, -0.03)], 0.0045), x0, x1))
        f.add(rail(BLACK, round_profile([(0.8445, -0.007), (0.8485, -0.0022), (0.8545, -0.0022), (0.8585, -0.007)], 0.003), x0, x1),
              rail(BLACK, round_profile([(0.9015, -0.007), (0.9055, -0.0022), (0.9115, -0.0022), (0.9155, -0.007)], 0.003), x0, x1))
    f.add(rail(RUBBER, round_profile([(0.8655, -0.05), (0.8655, -0.0095), (0.880, -0.0055), (0.8945, -0.0095), (0.8945, -0.05)], 0.004),
               -X, X))
    # The bottom rail with a groove, and the top rail, bevelled over the edge.
    f.add(rail(BLACK, round_profile([(0.050, -0.06), (0.050, -0.0045), (0.076, -0.0045), (0.080, -0.0085), (0.088, -0.0085),
                                     (0.092, -0.0045), (0.122, -0.0045), (0.122, -0.03)], 0.0032), -X + 0.098, X - 0.098))
    f.add(rail(BLACK, round_profile([(1.072, -0.03), (1.072, -0.0045), (Y - 0.024, -0.0045), (Y, -0.0290), (Y, -0.06)], 0.004),
               -X + 0.098, X - 0.098))
    f.rivets([(x, 0.107) for x in both([0.36 + 0.128 * k for k in range(5)])], 0.0046, -0.0045)
    f.rivets([(x, 1.0815) for x in both([0.064 + 0.128 * k for k in range(8)])], 0.0040, -0.0045, 0.0018)
    # Feet: rubber blocks with a dark gap between them.
    f.add(sheet(VOID, -X, 0.0, X, 0.052, lambda x, y: np.full(x.shape, -0.090), 0.01))
    for x in both([1.095, 0.42]):
        f.add(rail(RUBBER, round_profile([(-0.01, -0.0250), (-0.001, -0.0095), (0.0445, -0.0050), (0.0445, -0.03)], 0.004),
                   x - 0.105, x + 0.105, bends=False))
        f.add(*bolt(x - 0.060, 0.026, 0.0062, -0.0068, f.rng), *bolt(x + 0.060, 0.026, 0.0062, -0.0068, f.rng))
    # Pressed corner guards, one on each corner of the box, with a cut inner corner.
    for s in (-1, 1):
        for top in (0, 1):
            y0, y1 = (0.050, 0.205) if not top else (0.965, Y)
            pts = [(X - 0.150, y0), (X, y0), (X, y1), (X - 0.100, y1), (X - 0.150, y1 - 0.055)] if not top else \
                [(X - 0.150, y0 + 0.055), (X - 0.100, y0), (X, y0), (X, y1), (X - 0.150, y1)]
            outer = {1: 0.010} if not top else {2: 0.010, 3: 0.010}
            if s < 0:
                pts = [(-px, py) for px, py in pts[::-1]]
                k = len(pts)
                outer = {(k - 2 - e) % k: leg for e, leg in outer.items()}
            corner(f, pts, outer)
            for ex, ey in ((0.036, 0.030), (0.036, 0.112), (0.112, 0.030)):
                f.add(dome(ZINC, s * (X - ex), y0 + ey if not top else y1 - ey - 0.006, 0.0068, 0.0009, 0.0030, leaks=0.9))
    for x in both([1.002]):
        butterfly(f, x, part, -0.0035)
    # The middle: a plate over the ribs, its rim exactly at |x| = .25.
    middle(f, 0.140, 0.812, -0.0015)
    f.rivets([(sx * 0.226, 0.476 + dy) for sx in (-1, 1) for dy in (-0.30, -0.15, 0, 0.15, 0.30)], 0.0042, -0.0072, leaks=0.4)
    bail_handle(f, 0, 0.700, -0.0040)
    data_plate(f, 0, 0.545, 0.216, 0.116, -0.0048, ["NET|480 KG", "TARE|62 KG", "CLASS|2"], ("CARGO UNIT", INK))
    f.print("text", PAINT, "THIS SIDE UP", 0, 0.430, 0.030, IVORY, stencil=True)
    f.print("icon", PAINT, "up", -0.115, 0.318, 0.115, IVORY)
    f.print("icon", PAINT, "glass", 0.0, 0.318, 0.115, IVORY)
    f.print("icon", PAINT, "rain", 0.115, 0.318, 0.115, IVORY)
    f.print("text", PAINT, "MAX 480 KG", 0, 0.205, 0.036, IVORY, stencil=True)
    for s in (-1, 1):
        f.print("stripes", PAINT, s * (X - 0.222), 0.176, 0.176, 0.080, 0.078, s, YELLOW, INK)
    f.facts = {"plate_half_width": 0.25, "frame_depth": 0.0045, "depth_of_panels": 0.020,
               "panels": [{"rim_min": 0.098, "y0": 0.122, "y1": 0.832}, {"rim_min": 0.098, "y0": 0.928, "y1": 1.072}],
               "raised_inside_a_panel": [{"what": "latch", "rim": [0.150, 0.296], "y": [0.782, 0.978], "depth": 0.0035},
                                         {"what": "middle plate", "u_max": 0.25, "y": [0.140, 0.812], "depth": 0.0055}],
               "bevel": {"guard_leg": 0.010, "guards": {"y": [[0.050, 0.205], [0.965, 1.12]], "rim_on_top_edge": 0.150},
                         "between_leg": 0.028}}
    return f


def case_heavy():
    """The side of a steel crate: a welded frame, long swages, clamps and the
    pockets of a fork lift."""
    f = Face("case-heavy")
    X, Y = 1.05, 1.12
    f.wear, f.dirt = 1.15, 1.15
    f.runs = (0.90, 1.5, 0.60, 0.50)
    f.dent((-0.93, 0.62, 0.10, 0.005), (0.70, 0.30, 0.13, 0.0055), (-0.62, 0.66, 0.12, 0.004), (0.90, 1.02, 0.07, 0.005),
           (-0.40, 1.06, 0.10, 0.0045), (0.98, 0.33, 0.08, 0.0045), (0.40, 0.09, 0.08, 0.004), (-0.80, 0.10, 0.08, 0.005))
    clamp = X - 0.215

    def body(x, y):
        a = np.abs(x)
        e = X - a
        z = np.full(x.shape, -0.0200)
        for c, stop in ((0.262, 0.0), (0.430, 0.0), (0.598, 0.0)):
            d = segment(a, y, 0.0, c, X - 0.180, c)
            z += 0.0135 * (1 - smooth(0.030, 0.050, d)) - 0.0016 * (1 - smooth(0.0, 0.026, d))
        edge = np.minimum(np.minimum(e - 0.100, y - 0.134), 0.90 - y)
        return z + 0.006 * (1 - smooth(0.0, 0.010, edge))

    f.add(sheet(PAINT, -X + 0.096, 0.130, X - 0.096, 0.904, body))
    for s in (-1, 1):
        def post(x, y, s=s):
            e = X - s * x
            return -0.0050 - chamfer(e, 0.025, 0.006) - chamfer(0.104 - e, 0.006, 0.004)

        x0, x1 = sorted((s * (X - 0.104), s * X))
        f.add(sheet(PAINT, x0, 0.02, x1, 0.904, post, leaks=0.2))
        f.add(weld([(s * (X - 0.105), 0.140), (s * (X - 0.105), 0.892)], -0.0165, f.rng, 0.0050))
        shackle(f, s * (X - 0.345), 0.764, -0.0200)

    def low(x, y):
        a = np.abs(x)
        e = X - a
        z = -0.0050 - chamfer(y - 0.012, 0.010, 0.003) - chamfer(0.134 - y, 0.005, 0.003)
        # Pocket for a fork, with a rolled lip.
        d = box_distance(e, y, 0.360, 0.0640, 0.088, 0.0400, 0.012)
        z += 0.0 - 0.0045 * np.exp(-((d - 0.013) / 0.005) ** 2)
        return np.where(d < 0, -0.115, z)

    f.add(sheet(PAINT, -X + 0.100, 0.012, X - 0.100, 0.136, low, 0.001, leaks=0.2))
    f.add(sheet(VOID, -X, 0.0, X, 0.02, lambda x, y: np.full(x.shape, -0.060), 0.01))
    for x0, x1 in ((-X + 0.105, -0.262), (0.262, X - 0.105)):
        f.add(weld([(x0, 0.1385), (x1, 0.1385)], -0.0160, f.rng, 0.0046))

    # The lid: a skirt that overlaps the body, hemmed below, over a gasket.
    def lid(x, y):
        a = np.abs(x)
        e = X - a
        z = -0.0040 - chamfer(np.minimum(e, Y - y), 0.025, 0.006)
        z -= 0.0032 * np.exp(-((y - 0.957) / 0.0042) ** 2) * (e > 0.0)
        d = box_distance(e, y, 0.215, 0.950, 0.056, 0.092, 0.010)
        z -= 0.0190 * (1 - smooth(-0.002, 0.004, d))
        return z - chamfer(y - 0.925, 0.0045, 0.003)

    f.add(sheet(PAINT, -X, 0.925, X, Y, lid))
    f.add(rail(RUBBER, round_profile([(0.896, -0.05), (0.898, -0.0085), (0.912, -0.0060), (0.930, -0.0085), (0.930, -0.05)], 0.004), -X, X))
    for s in (-1, 1):
        toggle(f, s * clamp, 0.905, -0.0200, -0.0170)
        casting(f, s * (X - 0.066), 0.0600, 0.132, 0.120, s, -1)
        casting(f, s * (X - 0.066), Y - 0.0560, 0.132, 0.112, s, 1)
    f.rivets([(x, 1.040) for x in both([0.05 + 0.10 * k for k in range(4)] + [0.605, 0.705])], 0.0055, -0.0044, 0.0028)
    # The middle plate, rim at |x| = .25, bolted on.
    middle(f, 0.142, 0.882, -0.0012)
    for sx in (-1, 1):
        for y in (0.185, 0.40, 0.62, 0.84):
            f.add(*bolt(sx * 0.219, y, 0.0072, -0.0070, f.rng, leaks=0.7))
    bail_handle(f, 0, 0.765, -0.0038)
    f.print("text", PAINT, "1200", 0, 0.585, 0.130, IVORY, stencil=True, weight=0.20)
    f.print("text", PAINT, "KG MAX GROSS", 0, 0.480, 0.030, IVORY, stencil=True)
    data_plate(f, -0.062, 0.375, 0.180, 0.100, -0.0046, ["GROSS|1200 KG", "TARE|185 KG", "STACK|3"], ("STEEL CRATE", INK))
    f.add(plate(PLATE, 0.116, 0.375, 0.110, 0.100, 0.006, -0.02, -0.0046, 0.0006))
    f.print("sign", PLATE, "lift", 0.116, 0.375, 0.084)
    f.print("text", PAINT, "FORK HERE", 0, 0.255, 0.028, IVORY, stencil=True)
    f.print("icon", PAINT, "fork", -0.150, 0.255, 0.030, IVORY)
    f.print("icon", PAINT, "fork", 0.150, 0.255, 0.030, IVORY)
    for s in (-1, 1):
        f.print("stripes", PAINT, s * (X - 0.183), 0.0755, 0.095, 0.108, 0.078, s, YELLOW, INK)
    f.facts = {"plate_half_width": 0.25, "frame_depth": 0.0050, "depth_of_panels": 0.020,
               "panels": [{"rim_min": 0.104, "y0": 0.136, "y1": 0.898}],
               "raised_inside_a_panel": [{"what": "clamp", "rim": [0.176, 0.254], "y": [0.792, 0.898], "depth": 0.005},
                                         {"what": "middle plate", "u_max": 0.25, "y": [0.142, 0.882], "depth": 0.0055},
                                         {"what": "three swages", "y_mid": [0.262, 0.430, 0.598], "half": 0.040, "depth": 0.0065}],
               "fork_pocket": {"rim": [0.272, 0.448], "y": [0.024, 0.104]},
               "bevel": {"guard_leg": 0.010, "guards": {"y": [[0.0, 0.12], [1.008, 1.12]], "rim_on_top_edge": 0.132},
                         "between_leg": 0.028}}
    return f


# ---------------------------------------------------------------- lids


def top_wide():
    """The lid of a crate or cabinet. Faces of other sizes cut out its middle,
    so that only what lies within .30 m of an edge has a place of its own."""
    f = Face("top-wide")
    X, Y = 1.05, 0.825
    f.floor = False
    f.seams, f.even_y = [0.325, 0.25, 0.05], [0.675, 0.0]
    f.dent((-0.86, 0.30, 0.10, 0.005), (0.90, -0.52, 0.09, 0.005), (0.55, 0.70, 0.10, 0.004), (-0.60, -0.66, 0.09, 0.004))

    def lid(x, y):
        ex, ey = X - np.abs(x), Y - np.abs(y)
        e = np.minimum(ex, ey)
        z = -0.0045 - chamfer(e, 0.025, 0.006)
        # Frame, step down to the panel, then a bead all around it.
        z -= 0.0095 * smooth(0.070, 0.079, e)
        d = box_distance(np.abs(x), np.abs(y), 0, 0, X - 0.150, Y - 0.150, 0.060)
        z += 0.0085 * (1 - smooth(0.007, 0.022, np.abs(d)))
        return z

    def grit(x, y):
        d = box_distance(np.abs(x), np.abs(y), 0, 0, X - 0.215, Y - 0.215, 0.040)
        return -0.0120 - 0.004 * smooth(-0.0025, 0.0, d)

    f.add(sheet(PAINT, -X, -Y, X, Y, lid, 0.00165))
    f.add(sheet(GRIT, -X + 0.21, -Y + 0.21, X - 0.21, Y - 0.21, grit, 0.004))
    for sx in (-1, 1):
        for sy in (-1, 1):
            casting(f, sx * (X - 0.066), sy * (Y - 0.066), 0.132, 0.132, sx, sy, hole=(0.060, 0.060))
            # The cup that a foot of the next box stands in.
            cx, cy = sx * (X - 0.166), sy * (Y - 0.166)
            f.add(disc(PAINT, cx, cy, 0.036, -0.02, -0.0040, 0.004),
                  disc(CAST, cx, cy, 0.022, -0.02, -0.0025, 0.003), socket(cx, cy, 0.0085, -0.0025, f.rng, leaks=0.4))
            for k in range(3):
                f.add(socket(sx * (X - 0.205 - 0.150 * k), sy * (Y - 0.049), 0.0066, -0.0045, f.rng),
                      socket(sx * (X - 0.049), sy * (Y - 0.205 - 0.150 * k), 0.0066, -0.0045, f.rng))
    f.facts = {"frame_depth": 0.0045, "depth_of_panels": 0.014, "panels": [{"rim_min": 0.079}],
               "bevel": {"guard_leg": 0.010, "guards": {"rim": 0.132}, "between_leg": 0.028}}
    return f


def top_long():
    """The lid of the transit case. Only one size uses it: nothing is cut."""
    f = Face("top-long")
    X, Y = 1.225, 0.325
    f.floor = False
    f.dent((-0.55, 0.05, 0.14, 0.004), (0.83, -0.12, 0.11, 0.0045), (0.20, 0.24, 0.09, 0.004), (-0.30, -0.31, 0.07, 0.0045),
           (0.86, 0.31, 0.06, 0.004))

    def lid(x, y):
        a, b = np.abs(x), np.abs(y)
        e = np.minimum(X - a, Y - b)
        z = np.full(x.shape, -0.0140)
        z += swage(segment(a, b, 0.0, 0.196, 0.985, 0.196), 0.030, 0.0115)
        z += 0.007 * (1 - smooth(0.0, 0.012, e - 0.058))
        return z

    def grit(x, y):
        d = np.minimum(box_distance(np.abs(x), y, 0.0, 0.0, 0.985, 0.138, 0.020),
                       box_distance(np.abs(x), y, 5.0, 0.0, 0.1, 0.1))
        return -0.0132 - 0.004 * smooth(-0.0025, 0.0, d)

    f.add(sheet(PAINT, -X + 0.05, -Y + 0.05, X - 0.05, Y - 0.05, lid), sheet(GRIT, -0.99, -0.14, 0.99, 0.14, grit, 0.004))
    bar = [(Y, -0.06), (Y, -0.0290), (Y - 0.024, -0.0045), (Y - 0.060, -0.0045), (Y - 0.060, -0.03)]
    end = [(X, -0.06), (X, -0.0290), (X - 0.024, -0.0045), (X - 0.060, -0.0045), (X - 0.060, -0.03)]
    f.add(rail(BLACK, round_profile(bar, 0.004), -X + 0.02, X - 0.02),
          rail(BLACK, round_profile([(-a, z) for a, z in bar], 0.004), -X + 0.02, X - 0.02),
          rail(BLACK, round_profile(end, 0.004), -Y + 0.02, Y - 0.02, "y"),
          rail(BLACK, round_profile([(-a, z) for a, z in end], 0.004), -Y + 0.02, Y - 0.02, "y"))
    f.rivets([(x, sy * (Y - 0.0445)) for x in both([0.064 + 0.128 * k for k in range(8)]) for sy in (-1, 1)], 0.0044, -0.0045)
    f.rivets([(sx * (X - 0.0445), y) for sx in (-1, 1) for y in (-0.09, 0.0, 0.09)], 0.0044, -0.0045)
    for sx in (-1, 1):
        for sy in (-1, 1):
            q = np.array([(X - 0.150, Y - 0.095), (X - 0.095, Y - 0.150), (X, Y - 0.150), (X, Y), (X - 0.150, Y)])
            outer = {2: 0.010, 3: 0.010}
            q = q * (sx, sy)
            if sx * sy < 0:
                q = q[::-1]
                outer = {(len(q) - 2 - e) % len(q): leg for e, leg in outer.items()}
            corner(f, q, outer)
            for ex, ey in ((0.036, 0.036), (0.036, 0.112), (0.112, 0.036)):
                f.add(dome(ZINC, sx * (X - ex), sy * (Y - ey), 0.0068, 0.0009, 0.0030, leaks=0.5))
    # Cups for the feet of the next case.
    for x in both([1.095]):
        for sy in (-1, 1):
            f.add(plate(PAINT, x, sy * 0.100, 0.064, 0.064, 0.012, -0.03, -0.0030, 0.003, dish=(0.040, 0.040, 0.008, 0.007, 0.002)))
    f.print("text", GRIT, "NO STEP", -0.62, 0.0, 0.085, IVORY, stencil=True, weight=0.19)
    f.print("text", GRIT, "STACK MAX 4", 0.52, 0.0, 0.070, IVORY, stencil=True, weight=0.19)
    f.facts = {"frame_depth": 0.0045, "depth_of_panels": 0.014, "panels": [{"rim_min": 0.060}],
               "bevel": {"guard_leg": 0.010, "guards": {"rim": 0.150}, "between_leg": 0.028}}
    return f


# ---------------------------------------------------------------- tall boxes


def container():
    """The left end of a container's side. From .18 on three folds repeat, and
    the right half of a face shows this mirrored: a fold begins and ends in the
    middle of a hollow, so that any number of them meets its mirror image."""
    f = Face("container")
    P, Y, start = 0.275, 2.65, 0.18
    f.wrap_x = (start, 3 * P)
    f.wear, f.dirt = 1.1, 1.25
    f.runs = (2.522, 0.85, 0.10, 0.34)  # faint: a side shows them five times

    def wall(x, y):
        t = np.abs(((x - start) / P + 0.5) % 1.0 - 0.5) * P  # from the middle of a hollow
        z = -0.0280 + 0.0245 * smooth(0.0440, 0.0905, t)
        # The folds run flat into the rails.
        return z

    f.add(sheet(PAINT, 0.150, 0.130, 1.150 + 0.002, 2.535, wall))

    def post(x, y):
        z = -0.0045 - chamfer(x, 0.025, 0.006)
        z -= 0.0065 * smooth(0.112, 0.120, x)
        return z - chamfer(0.180 - x, 0.006, 0.003)

    f.add(sheet(PAINT, 0.0, 0.02, 0.180, 2.63, post, leaks=0.15))
    f.add(weld([(0.1835, 0.150), (0.1835, 2.515)], -0.0265, f.rng, 0.0052))
    # Bottom and top rails, with the drip edge of the roof.
    f.add(rail(PAINT, round_profile([(0.012, -0.06), (0.012, -0.0040), (0.040, -0.0040), (0.046, -0.0085), (0.108, -0.0085),
                                     (0.114, -0.0040), (0.142, -0.0040), (0.142, -0.05)], 0.0045), 0.172, 1.155, leaks=0.2),
          rail(PAINT, round_profile([(2.522, -0.05), (2.522, -0.0040), (2.590, -0.0040), (2.596, -0.0090), (Y - 0.022, -0.0090),
                                     (Y, -0.0292), (Y, -0.06)], 0.0045), 0.172, 1.155, leaks=1.0))
    f.add(weld([(0.150, 0.1465), (1.155, 0.1465)], -0.0230, f.rng, 0.0052), weld([(0.150, 2.5175), (1.155, 2.5175)], -0.0230, f.rng, 0.0052))
    f.add(sheet(VOID, 0, 0, 1.155, 0.02, lambda x, y: np.full(x.shape, -0.060), 0.01))
    casting(f, 0.089, 0.0590, 0.178, 0.118, -1, -1, hole=(0.086, 0.052))
    casting(f, 0.089, Y - 0.0590, 0.178, 0.118, -1, 1, hole=(0.086, 0.052))
    # A lashing eye on the post. No print: the right half shows it mirrored.
    f.add(tube(CAST, rounded_path([(0.070, 0.62, -0.02), (0.070, 0.62, -0.0068), (0.070, 0.70, -0.0068), (0.070, 0.70, -0.02)], 0.006), 0.0060),
          weld([(0.060, 0.612), (0.080, 0.612)], -0.0045, f.rng, 0.004), weld([(0.060, 0.708), (0.080, 0.708)], -0.0045, f.rng, 0.004))
    f.dent((0.05, 1.05, 0.07, 0.005), (0.10, 2.05, 0.08, 0.004), (0.06, 0.40, 0.06, 0.004))
    f.facts = {"repeat": [start, 3 * P], "fold": P, "post": 0.18, "deepest": 0.028,
               "folds": "z = -.028 + .0245 smoothstep(.044, .0905, t), t = distance from the middle of a hollow",
               "between_rails": [0.142, 2.522],
               "bevel": {"guard_leg": 0.010, "guards": {"y": [[0, 0.118], [2.532, 2.65]], "rim_on_top_edge": 0.178}, "between_leg": 0.028}}
    return f


def cabinet():
    """Switchgear: a plinth, two doors with louvres, meters and lever handles."""
    f = Face("cabinet")
    X, Y = 0.8, 2.65
    f.seams = [0.345]
    f.wear, f.dirt = 0.62, 1.05
    f.scan = 0.0  # a mirror line behind the gap of the doors
    f.runs = (2.50, 1.0, 0.35, 0.28)
    DOOR = -0.0125
    f.dent((-0.55, 0.78, 0.13, 0.004), (0.62, 0.20, 0.10, 0.004), (0.44, 2.42, 0.10, 0.003), (-0.78, 1.70, 0.07, 0.004))

    def frame(x, y):
        e = X - np.abs(x)
        z = -0.0030 - chamfer(np.minimum(e, Y - y), 0.026, 0.006)
        # The opening that the doors close: they stand in it with a 5 mm gap.
        d = box_distance(np.abs(x), y, 0.0, 1.310, 0.739, 1.200, 0.004)
        return z - 0.045 * (1 - smooth(-0.0012, 0.0012, d))

    f.add(sheet(PAINT, -X, 0.098, X, Y, frame, leaks=0.1))

    def door(x, y):
        a = np.abs(x)
        z = np.full(x.shape, DOOR)
        edge = np.minimum(np.minimum(a - 0.0028, 0.734 - a), np.minimum(y - 0.115, 2.505 - y))
        z -= chamfer(edge, 0.003, 0.002)
        # A folded stiffener follows the edge of the leaf.
        d = box_distance(a, y, 0.3685, 1.310, 0.332, 1.158, 0.02)
        z += 0.0052 * (1 - smooth(0.003, 0.011, np.abs(d)))
        for y0, y1, n in ((0.225, 0.640, 11), (1.985, 2.380, 11)):
            high, hole = louvres(a, y, 0.095, 0.665, y0, y1, n, 0.0105, 0.20)
            z = np.where(hole, DOOR - 0.035, z + high)
        return z

    f.add(sheet(PAINT, -0.7345, 0.114, -0.0026, 2.506, door), sheet(PAINT, 0.0026, 0.114, 0.7345, 2.506, door))
    f.add(sheet(VOID, -X, 0.0, X, 0.12, lambda x, y: np.full(x.shape, -0.080), 0.02))
    f.add(rail(BLACK, round_profile([(0.0, -0.09), (0.0, -0.0220), (0.092, -0.0220), (0.092, -0.09)], 0.003), -X + 0.014, X - 0.014, leaks=0.0))
    for x in both([0.13, 0.62]):
        f.add(*bolt(x, 0.046, 0.0085, -0.0220, f.rng))
    for s in (-1, 1):
        for y in (0.42, 1.31, 2.20):
            # Hinge: leaf, knuckles, pin.
            x = s * 0.7435
            f.add(plate(ZINC, x + s * 0.017, y, 0.030, 0.118, 0.003, -0.02, -0.0002, 0.0010, leaks=0.4))
            for k in range(3):
                yy = y + (k - 1) * 0.0405
                f.add(tube(ZINC, [(x, yy - 0.0192, -0.0085), (x, yy + 0.0192, -0.0085)], 0.0080, 24))
            f.rivets([(x + s * 0.021, y - 0.04), (x + s * 0.021, y + 0.04)], 0.0038, -0.0002, 0.0016)
        # Swing handle: escutcheon, lever, lock.
        x, y = s * 0.072, 1.290
        f.pocket(x, y, 0.042, 0.268)
        f.add(plate(BLACK, x, y, 0.052, 0.280, 0.014, DOOR - 0.01, DOOR + 0.0056, 0.0022, dish=(0.034, 0.236, 0.012, 0.0075, 0.0030)))
        f.add(plate(BLACK, x, y - 0.010, 0.025, 0.196, 0.0105, DOOR - 0.002, DOOR + 0.0102, 0.0040),
              disc(ZINC, x, y + 0.104, 0.0105, DOOR - 0.003, DOOR + 0.0042, 0.0012),
              plate(VOID, x, y + 0.104, 0.0024, 0.0105, 0.001, DOOR, DOOR + 0.0044, 0.0001))
    # Meters behind glass on the left, lamps and switches on the right.
    f.pocket(-0.515, 1.690, 0.255, 0.315)
    f.add(plate(BLACK, -0.515, 1.690, 0.270, 0.330, 0.010, DOOR - 0.01, DOOR + 0.0060, 0.0030, dish=(0.238, 0.298, 0.006, 0.0070, 0.0020), leaks=0.4))
    for cx, cy in ((-0.515, 1.762), (-0.515, 1.618)):
        f.add(plate(PLASTIC, cx, cy, 0.200, 0.128, 0.006, DOOR - 0.005, DOOR + 0.0036, 0.0020, dish=(0.182, 0.110, 0.004, 0.0030, 0.0010)))
        f.print("meter", PLASTIC, cx, cy, 0.182, 0.110)
    f.rivets([(-0.515 + sx * 0.126, 1.690 + sy * 0.156) for sx in (-1, 1) for sy in (-1, 1)], 0.0042, DOOR + 0.0060)
    f.add(plate(PLATE, 0.515, 1.690, 0.270, 0.330, 0.006, DOOR - 0.01, DOOR + 0.0026, 0.0010, leaks=0.3))
    f.rivets([(0.515 + sx * 0.124, 1.690 + sy * 0.154) for sx in (-1, 1) for sy in (-1, 1)], 0.0042, DOOR + 0.0026)
    for k, color in enumerate((SIGNAL, (0.60, 0.30, 0.02), (0.03, 0.20, 0.07))):
        cx, cy = 0.515 + (k - 1) * 0.076, 1.775
        f.add(disc(ZINC, cx, cy, 0.0195, DOOR, DOOR + 0.0062, 0.0014), dome(LENS, cx, cy, 0.0145, DOOR + 0.0052, 0.0068))
        f.print("tint", LENS, cx, cy, 0.016, color)
        f.print("text", PLATE, ("TRIP", "WARN", "RUN")[k], cx, cy - 0.036, 0.0110, INK, weight=0.19)
        cy = 1.655
        f.add(disc(BLACK, cx, cy, 0.0240, DOOR, DOOR + 0.0056, 0.0016),
              plate(BLACK, cx + (k - 1) * 0.002, cy, 0.0105, 0.0440, 0.0045, DOOR, DOOR + 0.0122, 0.0024))
        f.print("text", PLATE, "0", cx - 0.021, cy + 0.032, 0.0105, INK, weight=0.19)
        f.print("text", PLATE, "1", cx + 0.021, cy + 0.032, 0.0105, INK, weight=0.19)
        f.print("text", PLATE, ("FEED", "BUS", "TIE")[k], cx, cy - 0.042, 0.0110, INK, weight=0.19)
    f.print("bar", PLATE, 0.515, 1.828, 0.220, 0.022, INK)
    f.print("text", PLATE, "SWITCHGEAR", 0.515, 1.828, 0.0130, IVORY, weight=0.19)
    f.print("bar", PLATE, 0.515, 1.553, 0.220, 0.0012, INK)
    # Warnings.
    f.add(plate(PLASTIC, -0.515, 1.235, 0.200, 0.250, 0.006, DOOR - 0.01, DOOR + 0.0016, 0.0004))
    f.print("sign", PLASTIC, "volt", -0.515, 1.262, 0.166)
    f.print("text", PLASTIC, "DANGER 400 V", -0.515, 1.139, 0.0165, INK, weight=0.20)
    data_plate(f, 0.515, 1.255, 0.190, 0.110, DOOR + 0.0016, ["400 V|50 HZ", "630 A|IP 54", "PHASES|3"], ("MAIN FEEDER", INK))
    f.print("text", PAINT, "KEEP CLEAR", 0.515, 1.130, 0.022, IVORY, stencil=True)
    # Hazard band on the lintel. Its stripes repeat every .125 m, the step that
    # the narrow face makes at the middle, so that they stay whole there.
    f.print("stripes", PAINT, 0.0, 2.571, 1.47, 0.062, 0.125, 0, YELLOW, INK)
    f.facts = {"plate_half_width": 0.22, "door_depth": 0.0125, "doors": {"x": 0.7345, "y": [0.114, 2.506]},
               "plinth": {"y": [0, 0.095], "depth": 0.022},
               "bevel": {"guard_leg": 0.028, "guards": {}, "between_leg": 0.028}}
    return f


# ---------------------------------------------------------------- machines


def housing(f, name):
    """What the two machines share: half a post at each side, two cross rails."""
    H = 0.8725
    f.wrap_x = (-H, 2 * H)
    f.floor = False
    for s in (-1, 1):
        def post(x, y, s=s):
            e = H - s * x
            return -0.0008 - 0.020 * (1 - smooth(0.0014, 0.0032, e)) - chamfer(0.0665 - e, 0.005, 0.003)

        x0, x1 = sorted((s * (H - 0.0665), s * H))
        f.add(sheet(BLACK, x0, 0.09, x1, 1.91, post))
        for y in (0.142, 0.52, 1.00, 1.48, 1.858):
            f.add(*bolt(s * (H - 0.034), y, 0.0088, -0.0008, f.rng, leaks=0.6))
    for y0, y1 in ((0.09, 0.172), (1.826, 1.91)):
        f.add(rail(BLACK, round_profile([(y0, -0.03), (y0, -0.0028), (y1, -0.0028), (y1, -0.03)], 0.005), -H + 0.060, H - 0.060))


def fan():
    """A turbine housing: a rolled lip, a glow ring, swept blades deep in the
    shade behind two wires, a domed hub on its spider."""
    f = Face("fan")
    housing(f, "fan")
    cx, cy = 0.0, 1.0
    f.wear, f.dirt = 0.8, 1.1
    f.dent((-0.70, 0.30, 0.10, 0.004), (0.74, 1.66, 0.09, 0.003))

    def front(x, y):
        r = np.hypot(x - cx, y - cy)
        z = np.full(x.shape, -0.0150)
        # A raised field around the mouth.
        z += 0.0040 * (1 - smooth(0.800, 0.809, r))
        return np.where(r < 0.772, BACK, z)

    f.add(sheet(PAINT, -0.81, 0.165, 0.81, 1.835, front, 0.0015))
    f.add(sheet(VOID, -0.82, 0.15, 0.82, 1.85, lambda x, y: np.full(x.shape, -0.155), 0.05, bends=False))
    # Lip, trough of the glow ring, and the throat behind it.
    a = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    f.add(tube(ZINC, np.stack([cx + 0.7605 * np.cos(a), cy + 0.7605 * np.sin(a), np.full(240, -0.0150)], 1), 0.0145, 24, close=True))
    f.add(ring(BLACK, cx, cy, 0.7400, 0.7520, -0.05, -0.0060, 0.002, 240), ring(LENS, cx, cy, 0.7120, 0.7420, -0.05, -0.0105, 0.004, 240),
          ring(BLACK, cx, cy, 0.7010, 0.7140, -0.05, -0.0060, 0.002, 240))
    throat = [(circle(cx, cy, r, 240), z) for r, z in ((0.7010, -0.020), (0.692, -0.045), (0.686, -0.080), (0.684, -0.150))]
    f.add(loft(GALV, throat, cap=False, smooth=True))
    # Nine blades, swept and twisted; each is a lofted aerofoil.
    for k in range(9):
        r = np.linspace(0.150, 0.676, 40)
        t = (r - 0.150) / 0.526
        base = 2 * math.pi * k / 9 + 0.55 * t ** 1.4
        chord = np.radians(30 - 7 * t)
        c = np.linspace(0, 1, 18)
        ang = base[:, None] + chord[:, None] * (c[None] - 0.5)
        camber = 0.010 * np.sin(math.pi * c)[None]
        z = -0.052 - (0.050 - 0.012 * t[:, None]) * (c[None]) + camber
        x, y = cx + r[:, None] * np.cos(ang), cy + r[:, None] * np.sin(ang)
        verts = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
        i = (np.arange(39)[:, None] * 18 + np.arange(17)[None]).ravel()
        f.add(Part(BLADE, verts, np.stack([i, i + 18, i + 19, i + 1], 1), smooth=True))
        lead = np.stack([x[:, 0], y[:, 0], z[:, 0]], 1)
        f.add(tube(BLADE, lead, 0.0030, 10))
    # Hub: a spun dome with a bolted cap.
    s = np.linspace(0, 1, 26)
    f.add(loft(BLADE, [(circle(cx, cy, 0.172, 120), -0.10)] + [(circle(cx, cy, 0.172 * math.cos(t * math.pi / 2 * 0.985), 120),
                                                                 -0.046 + 0.026 * math.sin(t * math.pi / 2)) for t in s], smooth=True))
    # The guard: rings on eight spokes, with a badge in the middle.
    for rr in np.arange(0.190, 0.70, 0.0565):
        n = max(48, int(rr * 330))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        f.add(tube(ZINC, np.stack([cx + rr * np.cos(t), cy + rr * np.sin(t), np.full(n, -0.0085)], 1), 0.0034, 12, close=True))
    for k in range(8):
        t = math.pi / 8 + k * math.pi / 4
        c, s1 = math.cos(t), math.sin(t)
        f.add(tube(ZINC, [(cx + 0.09 * c, cy + 0.09 * s1, -0.0140), (cx + 0.715 * c, cy + 0.715 * s1, -0.0140),
                          (cx + 0.757 * c, cy + 0.757 * s1, -0.0120)], 0.0048, 12))
        f.add(plate(ZINC, cx + 0.7605 * c, cy + 0.7605 * s1, 0.030, 0.030, 0.010, -0.02, -0.0004, 0.0016))
    f.add(disc(PAINT, cx, cy, 0.118, -0.03, -0.0050, 0.0050, 96), ring(ZINC, cx, cy, 0.103, 0.1105, -0.02, -0.0028, 0.0012, 96))
    f.add(*bolt(cx, cy, 0.0170, -0.0050, f.rng))
    for k in range(6):
        t = k * math.pi / 3 + 0.2
        f.add(socket(cx + 0.070 * math.cos(t), cy + 0.070 * math.sin(t), 0.0066, -0.0050, f.rng))
    for sx in (-1, 1):
        for sy in (-1, 1):
            f.add(*bolt(sx * 0.765, cy + sy * 0.785, 0.0098, -0.0150, f.rng, leaks=0.8))
            f.rivets([(sx * 0.690, cy + sy * 0.790), (sx * 0.790, cy + sy * 0.680), (sx * 0.615, cy + sy * 0.795), (sx * 0.790, cy + sy * 0.600)],
                     0.0048, -0.0150, leaks=0.5)
    # Warning at the lower left, terminal box at the lower right.
    f.add(plate(PLASTIC, -0.714, 0.302, 0.120, 0.132, 0.006, -0.03, -0.0118, 0.0004))
    f.print("sign", PLASTIC, "hand", -0.714, 0.316, 0.094)
    f.print("text", PLASTIC, "KEEP CLEAR", -0.714, 0.250, 0.0115, INK, weight=0.20)
    data_plate(f, 0.705, 1.706, 0.130, 0.098, -0.0118, ["RPM|960", "BLADES|9"], ("TURBINE", INK))
    f.add(plate(BLACK, 0.708, 0.298, 0.118, 0.112, 0.008, -0.03, -0.0030, 0.0030, leaks=0.4),
          *[socket(0.708 + sx * 0.048, 0.298 + sy * 0.045, 0.0050, -0.0030, f.rng) for sx in (-1, 1) for sy in (-1, 1)],
          tube(RUBBER, rounded_path([(0.708, 0.246, -0.0115), (0.708, 0.215, -0.0115), (0.640, 0.198, -0.0115),
                                     (0.540, 0.198, -0.0115), (0.505, 0.180, -0.02)], 0.02), 0.0090))
    f.print("text", BLACK, "FAN", 0.708, 0.310, 0.026, IVORY)
    f.print("text", BLACK, "7.5 KW", 0.708, 0.277, 0.014, IVORY)
    f.print("icon", PAINT, "turn", -0.704, 1.704, 0.105, IVORY)
    f.facts = {"middle": [0.0, 1.0], "glow_ring": {"r0": 0.716, "r1": 0.738, "lens_level": 0.20},
               "throat": 0.70, "lip": 0.775, "housing_depth": 0.015}
    return f


def coolant():
    """Coolant risers before a finned core, between two headers. The game lights
    the sight glass that crosses them at 1.47 m."""
    f = Face("coolant")
    housing(f, "coolant")
    H = 0.8725
    f.wear, f.dirt = 0.62, 1.2
    f.dent((-0.30, 0.34, 0.10, 0.004), (0.55, 0.42, 0.08, 0.003))

    def core(x, y):
        # Fins of the heat exchanger, as pressed waves.
        t = np.abs(((x / 0.0180) % 1.0) - 0.5)
        return -0.044 + 0.016 * smooth(0.18, 0.34, t)

    f.add(sheet(GALV, -0.815, 0.50, 0.815, 1.835, core, 0.0012, bends=False))
    pitch = 2 * 0.8065 / 6
    risers = [-0.8065 + pitch * (k + 0.5) for k in range(6)]
    for k, x in enumerate(risers):
        r = 0.052
        f.add(tube(PAINT if k % 3 else ZINC, np.array([(x, 0.5035, -0.0610), (x, 1.745, -0.0610)]), r, 40))
        for y in (0.665, 1.170, 1.640):
            # Flanges with a gasket between them.
            f.add(rail(CAST, round_profile([(y - 0.019, -0.05), (y - 0.019, -0.0035), (y - 0.0025, -0.0035), (y - 0.0025, -0.05)], 0.002),
                       x - 0.074, x + 0.074, bends=False, leaks=0.9),
                  rail(CAST, round_profile([(y + 0.0025, -0.05), (y + 0.0025, -0.0035), (y + 0.019, -0.0035), (y + 0.019, -0.05)], 0.002),
                       x - 0.074, x + 0.074, bends=False),
                  rail(RUBBER, [(y - 0.004, -0.0075), (y + 0.004, -0.0075)], x - 0.070, x + 0.070, bends=False))
            for s in (-1, 0, 1):
                f.add(*[tube(ZINC, [(x + s * 0.052, y - 0.0275, -0.0095), (x + s * 0.052, y + 0.0275, -0.0095)], 0.0060, 6)])
        band = 0.90 + 0.02 * f.rng.uniform(-1, 1)
        f.add(rail(ZINC, round_profile([(band - 0.011, -0.05), (band - 0.011, -0.0040), (band + 0.011, -0.0040), (band + 0.011, -0.05)], 0.002),
                   x - 0.048, x + 0.048, bends=False))
        f.add(*bolt(x + 0.030, band, 0.0060, -0.0042, f.rng))
        f.print("band", PAINT, x, 1.300, 0.108, 0.050, (0.03, 0.22, 0.30) if k % 2 else (0.42, 0.07, 0.03))
        f.print("icon", PAINT, "flow" if k % 2 else "flowdown", x, 1.050, 0.075, IVORY)
    # Headers above and below.
    f.add(tube(PAINT, [(-H, 1.760, -0.0345), (H, 1.760, -0.0345)], 0.0335, 40))
    for x in (-0.54, 0.0, 0.54):
        f.add(rail(ZINC, round_profile([(x - 0.013, -0.05), (x - 0.013, -0.0008), (x + 0.013, -0.0008), (x + 0.013, -0.05)], 0.002),
                   1.722, 1.798, axis="y", bends=False))
    # Sight glass: a bar with a rubber seal, lit by the shader.
    for a, b in ((1.392, 1.419), (1.521, 1.548)):
        f.add(rail(BLACK, round_profile([(a, -0.05), (a, -0.0020), (b, -0.0020), (b, -0.05)], 0.005), -0.812, 0.812))
    for x in both([0.794]):
        f.add(plate(BLACK, x, 1.470, 0.040, 0.150, 0.004, -0.05, -0.0028, 0.003))
    f.add(plate(RUBBER, 0, 1.470, 1.560, 0.116, 0.020, -0.02, -0.0004, 0.0012, dish=(1.536, 0.100, 0.012, 0.0070, 0.0025)),
          plate(LENS, 0, 1.470, 1.536, 0.102, 0.012, -0.02, -0.0062, 0.0001))
    f.add(*[plate(BLACK, x, 1.470, 0.0090, 0.106, 0.001, -0.02, -0.0022, 0.0020) for x in np.linspace(-0.640, 0.640, 11)])
    f.rivets([(x, 1.470 + s * 0.068) for x in np.linspace(-0.74, 0.74, 9) for s in (-1, 1)], 0.0042, -0.0010, 0.0016)

    # Perforated kick panel.
    def kick(x, y):
        z = np.full(x.shape, -0.0100)
        inner = np.minimum(0.772 - np.abs(x), 0.150 - np.abs(y - 0.335))
        p = 0.024
        row = np.floor((y - 0.2) / (p * 0.866))
        qx = ((x + 0.5 * p * (row % 2)) / p) % 1.0 - 0.5
        qy = ((y - 0.2) / (p * 0.866)) % 1.0 - 0.5
        hole = np.hypot(qx * p, qy * p * 0.866)
        z = np.where((hole < 0.0072) & (inner > 0.045), -0.06, z - 0.0012 * np.exp(-((hole - 0.0085) / 0.0012) ** 2) * (inner > 0.045))
        return z + 0.0060 * (1 - smooth(0.004, 0.011, np.abs(inner - 0.022)))

    f.add(sheet(PAINT, -0.806, 0.172, 0.806, 0.502, kick, 0.0012))
    for x in both([0.785, 0.30]):
        for y in (0.187, 0.488):
            f.add(socket(x, y, 0.0062, -0.0100, f.rng, leaks=0.5))
    # A hand wheel on the third riser.
    x, y = risers[4], 0.900
    a = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    f.add(tube(RED, np.stack([x + 0.086 * np.cos(a), y + 0.086 * np.sin(a), np.full(72, -0.0088)], 1), 0.0082, 20, close=True))
    for k in range(5):
        t = 2 * math.pi * k / 5 + 0.3
        f.add(tube(RED, [(x, y, -0.0115), (x + 0.083 * math.cos(t), y + 0.083 * math.sin(t), -0.0095)], 0.0056, 14))
    f.add(disc(RED, x, y, 0.0200, -0.03, -0.0032, 0.0025), *bolt(x, y, 0.0078, -0.0032, f.rng))
    f.add(*(plate(PLATE, risers[k], 0.790, 0.090, 0.044, 0.004, -0.03, -0.0030, 0.0006) for k in (1, 2)))
    f.print("text", PLATE, "SUPPLY", risers[1], 0.790, 0.0135, INK, weight=0.19)
    f.print("text", PLATE, "RETURN", risers[2], 0.790, 0.0135, INK, weight=0.19)
    f.facts = {"sight_glass": {"y": [1.420, 1.520], "x_max": 0.766, "lens_level": 0.20},
               "risers": [round(float(x), 4) for x in risers], "tile_rows": "409 texels a metre"}
    return f


def locker():
    """One column of the lockers: a door with louvres, a handle, and the frame
    that the game's monitor fits into."""
    f = Face("locker")
    H = 0.5425
    f.wrap_x = (-H, 2 * H)
    f.wear, f.dirt = 0.52, 0.95
    DOOR = -0.0060
    f.dent((0.26, 0.92, 0.12, 0.004), (-0.33, 0.24, 0.09, 0.003), (0.42, 2.28, 0.09, 0.003))

    def leaf(x, y):
        a = np.abs(x)
        z = np.full(x.shape, DOOR)
        edge = np.minimum(np.minimum(0.517 - a, y - 0.3455), 2.5215 - y)
        z -= chamfer(edge, 0.004, 0.003)
        d = box_distance(a, y, 0, 1.4335, 0.492, 1.060, 0.022)
        z -= 0.0042 * (1 - smooth(0.002, 0.007, np.abs(d)))
        for y0, y1, n in ((0.415, 0.785, 10), (2.040, 2.455, 11)):
            high, hole = louvres(a, y, -1.0, 0.362, y0, y1, n, 0.0052, 0.22)
            z = np.where(hole, DOOR - 0.032, z + high)
        # A stiffening panel under the monitor.
        d = box_distance(a, y, 0, 0.965, 0.340, 0.105, 0.03)
        return z - 0.0060 * (1 - smooth(-0.004, 0.006, d))

    f.add(sheet(VOID, -H - 0.002, 0.12, H + 0.002, 2.86, lambda x, y: np.full(x.shape, -0.040), 0.05, bends=False))
    f.add(sheet(PAINT, -0.518, 0.345, 0.518, 2.5225, leaf))
    f.add(rail(BLACK, round_profile([(0.125, -0.06), (0.125, -0.0070), (0.3355, -0.0070), (0.3355, -0.06)], 0.004), -H - 0.002, H + 0.002),
          rail(PAINT, round_profile([(2.5325, -0.06), (2.5325, -0.0045), (2.852, -0.0045), (2.852, -0.06)], 0.004), -H - 0.002, H + 0.002))
    for x in (-0.40, 0.0, 0.40):
        f.add(*bolt(x, 0.232, 0.0080, -0.0070, f.rng, leaks=0.3))
    f.rivets([(x, 2.560) for x in (-0.44, -0.22, 0.0, 0.22, 0.44)], 0.0046, -0.0045, leaks=0.7)
    f.rivets([(x, 2.825) for x in (-0.44, -0.22, 0.0, 0.22, 0.44)], 0.0046, -0.0045, leaks=0.7)
    # The mount of the monitor. Without one it is a blank, smoked window.
    f.pocket(0, 1.510, 0.775, 0.712)
    f.add(plate(BLACK, 0, 1.510, 0.796, 0.732, 0.016, DOOR - 0.01, -0.0008, 0.0030, dish=(0.744, 0.680, 0.008, 0.0140, 0.0030), leaks=0.4),
          plate(GLASS, 0, 1.510, 0.744, 0.680, 0.004, -0.05, -0.0146, 0.0001))
    f.add(*[socket(sx * 0.385, 1.510 + dy, 0.0056, -0.0008, f.rng) for sx in (-1, 1) for dy in (-0.30, 0.0, 0.30)])
    # Handle, lock, hinges.
    x, y = -0.456, 1.230
    f.pocket(x, y, 0.046, 0.318)
    f.add(plate(BLACK, x, y, 0.056, 0.330, 0.010, DOOR - 0.01, -0.0016, 0.0022, dish=(0.036, 0.290, 0.008, 0.0180, 0.0040), leaks=0.4),
          plate(ZINC, x, y - 0.004, 0.018, 0.258, 0.007, -0.03, -0.0052, 0.0040))
    f.add(disc(ZINC, x, 1.452, 0.0125, -0.02, -0.0012, 0.0014), plate(VOID, x, 1.452, 0.0026, 0.0125, 0.001, -0.01, -0.0011, 0.0001))
    for y in (0.62, 1.51, 2.27):
        for k in range(3):
            yy = y + (k - 1) * 0.0365
            f.add(tube(ZINC, [(0.5215, yy - 0.0172, -0.0080), (0.5215, yy + 0.0172, -0.0080)], 0.0072, 20))
    # Card holder and print.
    f.add(plate(ZINC, 0.262, 1.945, 0.150, 0.058, 0.003, -0.02, DOOR + 0.0030, 0.0010, dish=(0.136, 0.044, 0.002, 0.0022, 0.0008)))
    f.print("bar", ZINC, 0.262, 1.945, 0.134, 0.042, (0.52, 0.50, 0.44))
    f.print("text", ZINC, "SERVICE ONLY", 0.262, 1.953, 0.0105, INK, weight=0.18)
    f.print("bar", ZINC, 0.262, 1.938, 0.110, 0.0010, INK)
    f.print("text", PAINT, "PANEL CLOSED IN OPERATION", 0.0, 0.965, 0.0165, INK, stencil=False)
    f.facts = {"opening": {"x": 0.372, "y": [1.170, 1.850], "depth": 0.0146}, "door": {"x": 0.518, "y": [0.345, 2.5225], "depth": 0.006}}
    return f


BUILDERS = {"case-long": case_long, "case-heavy": case_heavy, "top-wide": top_wide, "top-long": top_long, "container": container,
            "cabinet": cabinet, "fan": fan, "coolant": coolant, "locker": locker}


def build(name):
    return BUILDERS[name]().finish()
