"""Shapes that the box kit is built of. Numpy only: boxes_models.py puts them
together and boxes_blender.py hands them to Blender.

A face of a box lies in the plane z = 0. X runs right as seen from the front,
Y up, Z out of the box. The metal lies at z <= 0; only the heads of bolts and
rivets rise a few millimetres over that, for their light and shade. All lengths
are in metres. A shape is a mesh of one part class (the material) and gets a number
of its own, from which boxes_coat.py takes its random choices.
"""

import math

import numpy as np

# Part classes. PAINT takes the colour of the box in the game's shader, the
# others are drawn as they are.
(PAINT, BLACK, ZINC, CAST, RUBBER, PLATE, GRIT, GLASS, PLASTIC, VOID, GALV, LENS, RED, WELD, BLADE) = range(15)

BACK = -0.16


class Part:
    """verts (n, 3); quads (m, 4); caps, a list of vertex loops."""

    def __init__(self, cls, verts, quads, caps=(), smooth=False, bends=False, leaks=0.0, grid=False):
        self.cls = cls
        self.verts = np.asarray(verts, np.float64)
        self.quads = np.asarray(quads, np.int64).reshape(-1, 4)
        self.caps = [np.asarray(c, np.int64) for c in caps]
        self.smooth = smooth
        self.bends = bends  # follows a dent point by point, not as a whole
        self.leaks = leaks  # how much rust and dirt runs down from it
        self.grid = grid  # a pressed sheet, which can have pockets cut into it


def smooth(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- outlines


def rrect(cx, cy, w, h, r, n=8):
    """A rectangle with round corners. The same n always gives the same number
    of points, so that any two can be joined by loft()."""
    r = min(max(r, 1e-5), 0.5 * min(w, h) - 1e-6)
    out = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a = np.linspace(0, math.pi / 2, n + 1) + k * math.pi / 2
        out.append(np.stack([cx + sx * (w / 2 - r) + r * np.cos(a), cy + sy * (h / 2 - r) + r * np.sin(a)], 1))
    return np.concatenate(out)


def circle(cx, cy, r, n=48, turn=0.0):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + turn
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def inset(points, by):
    """Move each edge of a convex outline (counterclockwise) inwards. `by` is
    one distance or one for each edge, edge i from point i to the next."""
    p = np.asarray(points, float)
    n = len(p)
    by = np.broadcast_to(by, (n,))
    d = np.roll(p, -1, 0) - p
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    normal = np.stack([-d[:, 1], d[:, 0]], 1)
    out = np.zeros_like(p)
    for i in range(n):
        j = i - 1
        a = np.array([normal[j], normal[i]])
        b = np.array([normal[j] @ p[i] + by[j], normal[i] @ p[i] + by[i]])
        out[i] = np.linalg.solve(a, b) if abs(np.linalg.det(a)) > 1e-6 else p[i] + normal[i] * by[i]
    return out


# ---------------------------------------------------------------- meshes


def loft(cls, rings, cap=True, smooth=False, **kw):
    """Walls between outlines of equal length, [(outline, z)], and a lid on the last."""
    n = len(rings[0][0])
    verts = np.concatenate([np.column_stack([o, np.broadcast_to(z, (n,))]) for o, z in rings])
    i = np.arange(n)
    j = (i + 1) % n
    quads = [np.stack([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i], 1) for k in range(len(rings) - 1)]
    caps = [(len(rings) - 1) * n + i] if cap else []
    return Part(cls, verts, np.concatenate(quads), caps, smooth, **kw)


def fillet(z0, z1, r, n=6):
    """Profile of an outer edge: up from z0, round with radius r, flat at z1."""
    a = np.linspace(0, math.pi / 2, n + 1)
    return [(0.0, z0)] + [(r - r * math.cos(t), z1 - r + r * math.sin(t)) for t in a]


def hollow(z0, z1, r, n=6):
    """Profile of a dish: from the flat at z0 round down and out to a floor at z1."""
    a = np.linspace(0, math.pi / 2, n + 1)
    lip = [(r * math.sin(t), z0 - r + r * math.cos(t)) for t in a]
    foot = [(r + r - r * math.cos(t), z1 + r - r * math.sin(t)) for t in a]
    return lip + foot


def plate(cls, cx, cy, w, h, r, z0, z1, b=0.0015, dish=None, **kw):
    """A plate with rounded edges. dish = (w, h, r, depth, edge) presses a
    dish of that size into its middle."""
    rings = [(rrect(cx, cy, w - 2 * i, h - 2 * i, max(r - i, 1e-4)), z) for i, z in fillet(z0, z1, b)]
    if dish:
        dw, dh, dr, depth, edge = dish
        rings += [(rrect(cx, cy, dw - 2 * i, dh - 2 * i, max(dr - i, 1e-4)), z)
                  for i, z in hollow(z1, z1 - depth, edge)]
    return loft(cls, rings, **kw)


def slab(cls, points, z0, z1, b=0.0015, outer=None, **kw):
    """A plate of any convex outline. outer = {edge: leg} cuts a wide 45 degree
    bevel along single edges, for guards that go round the edge of the box."""
    n = len(points)
    legs = np.full(n, b)
    for edge, leg in (outer or {}).items():
        legs[edge % n] = leg
    low = z1 - np.maximum(legs, np.roll(legs, 1))
    return loft(cls, [(inset(points, 0), z0), (inset(points, 0), low), (inset(points, legs * 0.93), z1 - 0.0002),
                      (inset(points, legs + 0.0006), z1)], **kw)


def disc(cls, cx, cy, r, z0, z1, b=0.0015, n=48, **kw):
    return loft(cls, [(circle(cx, cy, r - i, n), z) for i, z in fillet(z0, z1, b)], **kw)


def dome(cls, cx, cy, r, z, high, n=28, **kw):
    """The head of a rivet."""
    a = np.linspace(0, math.pi / 2, 9)[:-1]
    rings = [(circle(cx, cy, r, n), z - 0.004)]
    rings += [(circle(cx, cy, r * math.cos(t), n), z + high * math.sin(t)) for t in a]
    return loft(cls, rings, smooth=True, **kw)


def ring(cls, cx, cy, r0, r1, z0, z1, b=0.0015, n=192, **kw):
    """A flat ring from radius r0 to r1."""
    rings = [(circle(cx, cy, r1 - i, n), z) for i, z in fillet(z0, z1, b)]
    rings += [(circle(cx, cy, r0 + i, n), z) for i, z in fillet(z0, z1, b)[::-1]]
    return loft(cls, rings, cap=False, **kw)


def bolt(cx, cy, r, z, rng, cls=ZINC, **kw):
    """A hexagon head on its washer, turned as it happens to be."""
    turn = rng.uniform(0, math.pi / 3)
    hexagon = circle(cx, cy, r, 6, turn)
    top = z + 0.62 * r
    low = z + 0.0012
    return [disc(cls, cx, cy, 1.55 * r, z - 0.004, low, 0.0006, 36, **kw),
            loft(cls, [(hexagon, z), (hexagon, top - 0.12 * r), (inset(hexagon, 0.10 * r), top)])]


def socket(cx, cy, r, z, rng, cls=ZINC, **kw):
    """A button head with a hexagon socket."""
    n = 36
    a = np.linspace(0, 1.15, 7)
    rings = [(circle(cx, cy, r, n), z - 0.003)] + [(circle(cx, cy, r * math.cos(t), n), z + 0.5 * r * math.sin(t)) for t in a]
    turn = rng.uniform(0, 1)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    sector = (t - turn + math.pi / 6) % (math.pi / 3) - math.pi / 6
    key = 0.36 * r / np.cos(sector)
    hole = np.stack([cx + key * np.cos(t), cy + key * np.sin(t)], 1)
    rings += [(hole, z + 0.455 * r), (hole, z)]
    return loft(cls, rings, **kw)


def tube(cls, path, r, n=20, close=False, **kw):
    """A round bar along a path of points. r is one radius or one a point."""
    p = np.asarray(path, float)
    m = len(p)
    r = np.broadcast_to(r, (m,))
    if close:
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    else:
        t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(t, up)
    bad = np.linalg.norm(side, axis=1) < 0.05
    side[bad] = np.array([1.0, 0.0, 0.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    over = np.cross(side, t)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ringed = p[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * over[:, None])
    i = np.arange(n)
    j = (i + 1) % n
    span = range(m if close else m - 1)
    quads = [np.stack([k * n + i, k * n + j, ((k + 1) % m) * n + j, ((k + 1) % m) * n + i], 1) for k in span]
    caps = [] if close else [i, (m - 1) * n + i]
    return Part(cls, ringed.reshape(-1, 3), np.concatenate(quads), caps, smooth=True, **kw)


def rounded_path(points, r, n=10):
    """A path of straight legs with its corners rounded to radius r."""
    p = [np.asarray(q, float) for q in points]
    out = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        u = (a - b) / np.linalg.norm(a - b)
        v = (c - b) / np.linalg.norm(c - b)
        t = np.linspace(0, 1, n + 1)[:, None]
        q0, q1 = b + u * r, b + v * r
        out += list((1 - t) ** 2 * q0 + 2 * t * (1 - t) * b + t * t * q1)
    return np.array(out + [p[-1]])


def round_profile(points, r, n=6):
    """An open outline of straight legs with rounded corners. r: one or one a corner."""
    p = [np.asarray(q, float) for q in points]
    r = np.broadcast_to(r, (len(p),))
    out = [p[0]]
    for k in range(1, len(p) - 1):
        a, b, c = p[k - 1], p[k], p[k + 1]
        la, lc = np.linalg.norm(a - b), np.linalg.norm(c - b)
        s = min(r[k], 0.49 * la, 0.49 * lc)
        t = np.linspace(0, 1, n + 1)[:, None]
        q0, q1 = b + (a - b) / la * s, b + (c - b) / lc * s
        out += list((1 - t) ** 2 * q0 + 2 * t * (1 - t) * b + t * t * q1)
    return np.array(out + [p[-1]])


def rail(cls, profile, start, end, axis="x", step=0.02, **kw):
    """A profile [(across, z)] pulled along X (across is Y) or along Y."""
    prof = np.asarray(profile, float)
    m = max(2, int(math.ceil((end - start) / step)) + 1)
    along = np.linspace(start, end, m)
    n = len(prof)
    a = np.repeat(along, n)
    c = np.tile(prof[:, 0], m)
    z = np.tile(prof[:, 1], m)
    verts = np.stack([a, c, z] if axis == "x" else [c, a, z], 1)
    i = np.arange(n - 1)
    quads = np.concatenate([np.stack([k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i], 1)
                            for k in range(m - 1)])
    kw.setdefault("bends", True)
    return Part(cls, verts, quads, [np.arange(n), (m - 1) * n + np.arange(n)], **kw)


def sheet(cls, x0, y0, x1, y1, height, step=0.00125, **kw):
    """Pressed sheet metal: z = height(x, y) over a rectangle, with side walls."""
    nx = max(2, int(math.ceil((x1 - x0) / step)) + 1)
    ny = max(2, int(math.ceil((y1 - y0) / step)) + 1)
    gx, gy = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    gz = np.minimum(height(gx, gy), 0.0)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
    a = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]).ravel()
    quads = np.stack([a, a + 1, a + nx + 1, a + nx], 1)
    edge = np.concatenate([np.arange(nx), np.arange(1, ny) * nx + nx - 1, (ny - 1) * nx + np.arange(nx - 2, -1, -1),
                           np.arange(ny - 2, 0, -1) * nx])
    low = verts[edge].copy()
    low[:, 2] = BACK
    base = len(verts)
    k = np.arange(len(edge))
    skirt = np.stack([edge, base + k, base + (k + 1) % len(edge), edge[(k + 1) % len(edge)]], 1)
    kw.setdefault("bends", True)
    return Part(cls, np.concatenate([verts, low]), np.concatenate([quads, skirt]), smooth=True, grid=True, **kw)


# ---------------------------------------------------------------- pressed forms


def box_distance(x, y, cx, cy, hw, hh, r=0.0):
    """Signed distance to a rectangle with round corners, negative inside."""
    dx = np.abs(x - cx) - hw + r
    dy = np.abs(y - cy) - hh + r
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r


def segment(x, y, ax, ay, bx, by):
    """Distance to a line segment."""
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(1e-12, dx * dx + dy * dy), 0, 1)
    return np.hypot(x - ax - t * dx, y - ay - t * dy)


def swage(d, half, high):
    """A pressed bead: a nearly flat top, steep walls, and the shallow draw
    that the press leaves around its foot."""
    d = np.abs(d)
    return high * (1 - smooth(0.42 * half, half, d)) + 0.05 * high * (1 - np.clip(d / (0.4 * half), 0, 1) ** 2) \
        - 0.10 * high * np.exp(-((d - 1.12 * half) / (0.16 * half)) ** 2)


def louvres(x, y, x0, x1, y0, y1, count, high, slot):
    """Pressed louvres: a hood that swells downwards over an open slot. Returns
    the height over the sheet and the depth mask of the slots."""
    pitch = (y1 - y0) / count
    v = ((y1 - y) / pitch) % 1.0
    inside = (y > y0) & (y < y1)
    ends = np.minimum(x - x0, x1 - x)
    r = 0.42 * pitch
    # The hood ends in quarter rounds.
    end = np.sqrt(np.clip(1 - np.clip(1 - ends / r, 0, 1) ** 2, 0, 1))
    hood = np.where(v < 0.66, smooth(0.04, 0.52, v), 0.0) * end * inside
    hole = (v >= 0.66) & (v < 0.66 + slot) & (ends > 0.35 * r) & inside
    return high * hood, hole


# ---------------------------------------------------------------- letters

# Strokes on a grid 2 wide and 4 high, with cut corners, as a plate cutter
# draws them. This keeps the kit free of any typeface.
_O = [(0, 0.5), (0, 3.5), (0.5, 4), (1.5, 4), (2, 3.5), (2, 0.5), (1.5, 0), (0.5, 0), (0, 0.5)]
GLYPHS = {
    "A": [[(0, 0), (0, 3.2), (0.7, 4), (1.3, 4), (2, 3.2), (2, 0)], [(0, 1.7), (2, 1.7)]],
    "B": [[(0, 0), (0, 4), (1.5, 4), (2, 3.6), (2, 2.5), (1.6, 2.1), (0, 2.1)], [(1.6, 2.1), (2, 1.7), (2, 0.5), (1.5, 0), (0, 0)]],
    "C": [[(2, 3.3), (1.5, 4), (0.5, 4), (0, 3.5), (0, 0.5), (0.5, 0), (1.5, 0), (2, 0.7)]],
    "D": [[(0, 0), (0, 4), (1.4, 4), (2, 3.4), (2, 0.6), (1.4, 0), (0, 0)]],
    "E": [[(2, 4), (0, 4), (0, 0), (2, 0)], [(0, 2.05), (1.6, 2.05)]],
    "F": [[(2, 4), (0, 4), (0, 0)], [(0, 2.05), (1.6, 2.05)]],
    "G": [[(2, 3.3), (1.5, 4), (0.5, 4), (0, 3.5), (0, 0.5), (0.5, 0), (1.5, 0), (2, 0.5), (2, 1.8), (1.1, 1.8)]],
    "H": [[(0, 0), (0, 4)], [(2, 0), (2, 4)], [(0, 2), (2, 2)]],
    "I": [[(1, 0), (1, 4)]],
    "J": [[(2, 4), (2, 0.5), (1.5, 0), (0.5, 0), (0, 0.6)]],
    "K": [[(0, 0), (0, 4)], [(2, 4), (0.1, 1.9)], [(0.7, 2.5), (2, 0)]],
    "L": [[(0, 4), (0, 0), (2, 0)]],
    "M": [[(0, 0), (0, 4), (1.1, 2.0), (2.2, 4), (2.2, 0)]],
    "N": [[(0, 0), (0, 4), (2, 0), (2, 4)]],
    "O": [_O],
    "P": [[(0, 0), (0, 4), (1.5, 4), (2, 3.5), (2, 2.3), (1.5, 1.8), (0, 1.8)]],
    "Q": [_O, [(1.2, 1), (2.1, -0.2)]],
    "R": [[(0, 0), (0, 4), (1.5, 4), (2, 3.5), (2, 2.4), (1.5, 1.9), (0, 1.9)], [(1.1, 1.9), (2, 0)]],
    "S": [[(2, 3.4), (1.5, 4), (0.5, 4), (0, 3.5), (0, 2.6), (0.5, 2.1), (1.5, 1.9), (2, 1.4), (2, 0.5), (1.5, 0), (0.5, 0), (0, 0.6)]],
    "T": [[(0, 4), (2, 4)], [(1, 4), (1, 0)]],
    "U": [[(0, 4), (0, 0.5), (0.5, 0), (1.5, 0), (2, 0.5), (2, 4)]],
    "V": [[(0, 4), (1, 0), (2, 4)]],
    "W": [[(0, 4), (0.4, 0), (1.2, 2.2), (2.0, 0), (2.4, 4)]],
    "X": [[(0, 0), (2, 4)], [(0, 4), (2, 0)]],
    "Y": [[(0, 4), (1, 2), (2, 4)], [(1, 2), (1, 0)]],
    "Z": [[(0, 4), (2, 4), (0, 0), (2, 0)]],
    "0": [_O],
    "1": [[(0.4, 3.3), (1.1, 4), (1.1, 0)]],
    "2": [[(0, 3.4), (0.5, 4), (1.5, 4), (2, 3.5), (2, 2.5), (0, 0.5), (0, 0), (2, 0)]],
    "3": [[(0, 3.5), (0.5, 4), (1.5, 4), (2, 3.5), (2, 2.5), (1.6, 2.1), (0.8, 2.1)], [(1.6, 2.1), (2, 1.7), (2, 0.5), (1.5, 0), (0.5, 0), (0, 0.5)]],
    "4": [[(1.5, 0), (1.5, 4), (0, 1.2), (2.1, 1.2)]],
    "5": [[(2, 4), (0, 4), (0, 2.3), (1.4, 2.3), (2, 1.8), (2, 0.5), (1.5, 0), (0.5, 0), (0, 0.5)]],
    "6": [[(1.9, 3.6), (1.4, 4), (0.5, 4), (0, 3.4), (0, 0.5), (0.5, 0), (1.5, 0), (2, 0.5), (2, 1.8), (1.5, 2.3), (0, 2.3)]],
    "7": [[(0, 4), (2, 4), (0.8, 0)]],
    "8": [_O, [(0, 2.1), (2, 2.1)]],
    "9": [[(0.1, 0.4), (0.6, 0), (1.5, 0), (2, 0.6), (2, 3.5), (1.5, 4), (0.5, 4), (0, 3.5), (0, 2.2), (0.5, 1.7), (2, 1.7)]],
    "-": [[(0.3, 2), (1.7, 2)]],
    "/": [[(0, 0), (2, 4)]],
    ".": [[(0.5, 0.05), (0.5, 0.1)]],
    ":": [[(0.5, 0.9), (0.5, 0.95)], [(0.5, 2.9), (0.5, 2.95)]],
    "+": [[(0.2, 2), (1.8, 2)], [(1, 1.2), (1, 2.8)]],
}
CLOSED = set("ABDOPQR04689")


def text_width(text, high):
    unit = high / 4
    return sum((1.0 if c in ".:I" else 1.6 if c == " " else 2.0 if c not in "MW" else 2.3) + 0.95 for c in text) * unit - 0.95 * unit


def letters(x, y, text, cx, cy, high, weight=0.17, stencil=False):
    """How far a point is inside the text: distance to the ink's edge in metres,
    negative inside. (cx, cy) is the middle of the line."""
    unit = high / 4
    out = np.full(np.broadcast(x, y).shape, np.inf)
    left = cx - text_width(text, high) / 2
    for c in text:
        wide = 1.0 if c in ".:I" else 1.6 if c == " " else 2.0 if c not in "MW" else 2.3
        shift = 0.5 if c == "I" else 0.0
        u = (x - left) / unit + shift
        v = (y - cy) / unit + 2
        d = np.full_like(out, np.inf)
        for line in GLYPHS.get(c, []):
            for (ax, ay), (bx, by) in zip(line, line[1:]):
                d = np.minimum(d, segment(u, v, ax, ay, bx, by))
        d = d - weight * 2
        if stencil and c in CLOSED:
            # The bridges that hold the middle of a stencil's letter.
            d = np.maximum(d, 0.16 - np.abs(u - 1.0))
        out = np.minimum(out, d)
        left += (wide + 0.95) * unit
    return out * unit
