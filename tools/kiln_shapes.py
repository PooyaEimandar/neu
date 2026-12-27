"""The shapes that the robot is made of. Runs in Blender (numpy, bmesh).

Every call makes one piece three times from the same numbers: `high`, with round
edges and all screws, which only the bake sees; `near`, the mesh of the game,
where one flat face stands for a round edge and its normals hide that; and `far`.
A piece keeps what belongs to it together, so that the bake asks only its own
high shape what a texel shows, and no neighbour can leave a stain.

Millimetres, +Y up, +Z forward. A limb is made on the right, at +X, and
mirrored() turns it into the left one.
"""

import math
from contextlib import contextmanager

import bmesh
import numpy as np

HIGH, NEAR, FAR = 0, 1, 2
# Which way a plate looks: its own X, Y and Z in the world.
FACES = {
    "+z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "-z": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "+x": ((0, 0, -1), (0, 1, 0), (1, 0, 0)), "-x": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "+y": ((1, 0, 0), (0, 0, -1), (0, 1, 0)), "-y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}
# What a face is to the bake.
PLAIN, EDGE = 0, 1


class Mesh:
    """Corners, faces, which faces are round edges and which edges are cut for
    the atlas."""

    def __init__(self, v, f, flag=None, cuts=()):
        self.v = np.asarray(v, np.float64).reshape(-1, 3)
        # The same places in the piece's own frame, for what is painted on it.
        self.local = self.v.copy()
        self.f = f
        self.flag = list(flag) if flag is not None else [PLAIN] * len(f)
        self.cuts = set(cuts)

    def outward(self):
        """Turn the faces of a shape that is closed, or nearly, outward."""
        v, total = self.v - self.v.mean(0), 0.0
        for n in set(map(len, self.f)):
            p = v[np.array([f for f in self.f if len(f) == n])]
            for k in range(1, n - 1):
                total += np.einsum("ij,ij->", np.cross(p[:, k], p[:, k + 1]), p[:, 0])
        if total < 0:
            self.f = [f[::-1] for f in self.f]
        return self


class Piece:
    def __init__(self, part, material, **look):
        self.part, self.material, self.look = part, material, look
        self.mesh = [None, None, None]
        # High shapes that sit on this one: (mesh, material).
        self.details = []


class Robot:
    """What has been made so far, and where the next piece goes."""

    def __init__(self):
        self.pieces = []
        self.part = None
        self.side = 1
        self.detail = False
        self.defaults = {}


robot = Robot()


def part(name, **defaults):
    robot.part, robot.defaults = name, defaults


@contextmanager
def mirrored(side):
    old, robot.side = robot.side, side
    yield
    robot.side = old


@contextmanager
def details():
    """What is made here is only baked onto the piece before it."""
    old, robot.detail = robot.detail, True
    yield
    robot.detail = old


def emit(material, make, levels=(NEAR, FAR), **look):
    def build(level):
        m = make(level)
        if m is None:
            return None
        if robot.side < 0:
            m.v[:, 0] *= -1
        return m.outward()

    if robot.detail:
        robot.pieces[-1].details.append((build(HIGH), material))
        return robot.pieces[-1]
    p = Piece(robot.part, material, **{**robot.defaults, **look})
    p.look["side"] = robot.side
    p.mesh[HIGH] = build(HIGH)
    for level in levels:
        p.mesh[level] = build(level)
    robot.pieces.append(p)
    return p


# ---- Lines ----

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def arcs(turn, radius, level):
    """The number of pieces of a rounded corner."""
    if level == HIGH:
        return max(2, math.ceil(abs(turn) / 0.36))
    reach = radius * abs(turn)
    if level == NEAR:
        return 1 if reach < 11 else 2 if reach < 45 else 3 if reach < 90 else 4
    return 0 if reach < 12 else 1 if reach < 60 else 2


class Line:
    """A line with rounded corners: its places, and whether the way from each to
    the next is part of a tight corner."""

    def __init__(self, places, normals, corners, mitres, radii, tight):
        self.p, self.normals, self.corners, self.mitres, self.radii = map(np.array, (places, normals, corners, mitres, radii))
        self.tight = tight

    def inset(self, a):
        """The same line `a` to the left. A round corner gets sharper by that
        much and then stays sharp."""
        near = self.p - self.normals * a
        return np.where((a <= self.radii)[:, None], near, self.corners - self.mitres * a)


def rounded(points, radius, level, closed=True):
    """The Line through `points`. A point may bring its own radius."""
    pts = [np.array(p[:2], float) for p in points]
    radii = [p[2] if len(p) > 2 and p[2] is not None else radius for p in points]
    n = len(pts)
    out, normals, tight, corners, mitres, kept = [], [], [], [], [], []

    def add(place, normal, corner, mitre, r, is_tight):
        for a, value in zip((out, normals, corners, mitres, kept, tight), (place, normal, corner, mitre, r, is_tight)):
            a.append(value)

    for i in range(n):
        b = pts[i]
        if not closed and i in (0, n - 1):
            d = unit(pts[1] - pts[0] if i == 0 else pts[-1] - pts[-2])
            add(b, np.array([d[1], -d[0]]), b, np.array([d[1], -d[0]]), 0, False)
            continue
        a, c = pts[i - 1], pts[(i + 1) % n]
        d, e = unit(b - a), unit(c - b)
        turn = math.atan2(d[0] * e[1] - d[1] * e[0], d @ e)
        half = math.tan(abs(turn) / 2)
        room = 0.49 * min(np.linalg.norm(b - a), np.linalg.norm(c - b))
        r = min(radii[i], room / half) if half > 1e-6 else 0
        right = np.array([d[1], -d[0]])
        steps = arcs(turn, r, level) if r > 0.05 else 0
        mean = unit(right + np.array([e[1], -e[0]]))
        mitre = mean / max(mean @ right, 0.3)
        if not steps:
            add(b, mitre, b, mitre, 0, False)
            continue
        sign = 1 if turn > 0 else -1
        centre = b - d * r * half - right * r * sign
        for k in range(steps + 1):
            t = turn * k / steps
            w = np.array([right[0] * math.cos(t) - right[1] * math.sin(t), right[0] * math.sin(t) + right[1] * math.cos(t)])
            add(centre + w * r * sign, w, b, mitre, r if sign > 0 else np.inf, k < steps and r < 9 and abs(turn) > 0.3)
    return Line(out, normals, corners, mitres, kept, tight)


def simpler(points, reach):
    """The points of a line without which it would move by more than `reach`."""
    p = np.array([q[:2] for q in points], float)
    keep = {0, len(p) - 1}

    def look(a, b):
        if b - a < 2:
            return
        d = p[b] - p[a]
        long_ = np.linalg.norm(d)
        q = p[a + 1:b] - p[a]
        off = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / long_ if long_ > 1e-6 else np.linalg.norm(q, axis=1)
        k = int(off.argmax())
        if off[k] > reach:
            keep.add(a + 1 + k)
            look(a, a + 1 + k)
            look(a + 1 + k, b)

    look(0, len(p) - 1)
    return [points[i] for i in sorted(keep)]


def smooth(points, steps):
    """A curve through all points, `steps` pieces between two of them."""
    p = np.asarray(points, float)
    if len(p) < 3:
        t = np.linspace(0, 1, steps * (len(p) - 1) + 1)[:, None]
        return p[0] + (p[-1] - p[0]) * t
    q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for k in range(steps):
            t = k / steps
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [p[-1]])


def monotone(x, y, at):
    """Cubic through the rows that never swings past them (y is n x k)."""
    x, y, at = np.asarray(x, float), np.asarray(y, float), np.clip(at, x[0], x[-1])
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    if len(x) > 2:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = d[:-1] * d[1:] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(same, (w1 + w2) / (w1 / d[:-1] + w2 / d[1:]), 0)
    i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    t = ((at - x[i]) / h[i, 0])[:, None]
    hi = h[i]
    return ((1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * hi * m[i] + t * t * (3 - 2 * t) * y[i + 1]
            + t * t * (t - 1) * hi * m[i + 1])


# ---- Solids ----

def stack(rings, band, column=None, caps=(True, True), seam=None, front=False, corners=()):
    """A solid through rings of equally many places. `band` flags the ways from
    ring to ring and `column` those around a ring. The atlas is cut along the
    column `seam`, along `corners`, and around the caps, but for that of a
    plate's `front`."""
    m, n = len(rings), len(rings[0])
    column = column or [False] * n
    v = np.concatenate(rings)
    faces, flags, cuts = [], [], []
    for j in range(m - 1):
        for i in range(n):
            k = (i + 1) % n
            faces.append([j * n + i, j * n + k, (j + 1) * n + k, (j + 1) * n + i])
            flags.append(EDGE if band[j] or column[i] else PLAIN)
        for i in ([seam] if seam is not None else []) + list(corners):
            if not front or j < front:
                cuts.append((j * n + i, (j + 1) * n + i))
    for end, cap in ((0, caps[0]), (m - 1, caps[1])):
        if cap:
            ring = list(range(end * n, end * n + n))
            faces.append(ring[::-1] if end == 0 else ring)
            flags.append(PLAIN)
        if end == 0 or not front:
            cuts += [(end * n + i, end * n + (i + 1) % n) for i in range(n)]
    return Mesh(v, faces, flags, cuts)


def split(mesh, axis, places):
    """Cut the faces along planes, for a shape that is bent afterwards."""
    if not len(places):
        return mesh
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in mesh.v]
    kind = bm.faces.layers.int.new("kind")
    cut = bm.edges.layers.int.new("cut")
    for f, flag in zip(mesh.f, mesh.flag):
        try:
            face = bm.faces.new([vs[i] for i in f])
        except ValueError:
            continue
        face[kind] = flag
    bm.edges.ensure_lookup_table()
    for a, b in mesh.cuts:
        e = bm.edges.get((vs[a], vs[b]))
        if e:
            e[cut] = 1
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=1e-5)
    # A face with a dent is no longer flat when bent, so no big ones.
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4], ngon_method="BEAUTY")
    normal = [0.0, 0.0, 0.0]
    normal[axis] = 1.0

    def cut_at(faces, planes):
        # The middle one first: each of the others then meets only its half.
        if not planes or not faces:
            return
        half = len(planes) // 2
        x = planes[half]
        co = [0.0, 0.0, 0.0]
        co[axis] = x
        # In the order of the faces, so that the same corners always come first.
        geom = dict.fromkeys(faces)
        for f in faces:
            geom.update(dict.fromkeys(f.edges))
            geom.update(dict.fromkeys(f.verts))
        got = bmesh.ops.bisect_plane(bm, geom=list(geom), dist=1e-4, plane_co=co, plane_no=normal)["geom"]
        got = [g for g in got if isinstance(g, bmesh.types.BMFace)]
        left = [sum(v.co[axis] for v in f.verts) / len(f.verts) < x for f in got]
        cut_at([f for f, l in zip(got, left) if l], planes[:half])
        cut_at([f for f, l in zip(got, left) if not l], planes[half + 1:])

    cut_at(bm.faces[:], list(places))
    bm.normal_update()
    bm.verts.index_update()
    out = Mesh([v.co[:] for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces], [f[kind] for f in bm.faces],
               [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e[cut]])
    bm.free()
    return out


class Surface:
    """A body with rounded sections along Y, for armor to lie on. Rows are
    (y, x, z, half width, half depth, power): 2 is an ellipse, 5 nearly a box."""

    def __init__(self, rows, power=3.2):
        rows = [tuple(r) + ((power,) if len(r) == 5 else ()) for r in rows]
        self.y = np.array([r[0] for r in rows], float)
        self.rows = np.array([r[1:] for r in rows], float)
        if self.y[0] > self.y[-1]:
            self.y, self.rows = self.y[::-1], self.rows[::-1]
        self.turns = np.linspace(-np.pi, np.pi, 385)

    def ring(self, y, count=385):
        """Places around at heights `y`, from the back over -X, the front and +X
        to the back, and how far each is from the front along the ring."""
        x, z, w, d, e = monotone(self.y, self.rows, np.asarray(y, float)).T[:, :, None]
        s, c = np.sin(self.turns)[None], np.cos(self.turns)[None]
        q = 2 / e
        px, pz = x + w * np.sign(s) * np.abs(s) ** q, z + d * np.sign(c) * np.abs(c) ** q
        step = np.hypot(np.diff(px, axis=1), np.diff(pz, axis=1))
        along = np.concatenate([np.zeros((len(step), 1)), np.cumsum(step, 1)], 1)
        along -= along[:, 192:193]
        return px, pz, along

    def half(self, y):
        """From the front to the back along the ring at `y`."""
        return float(self.ring([y])[2][0, -1])

    def place(self, u, y):
        """The place `u` millimetres from the front at height `y`."""
        u, y = np.asarray(u, float), np.asarray(y, float)
        low, high = self.y[0], self.y[-1]
        inside = np.clip(y, low, high)
        px, pz, along = self.ring(inside)
        total = along[:, -1:] - along[:, :1]
        u = (u[:, None] + total / 2) % total - total / 2
        i = np.clip((along <= u).sum(1) - 1, 0, along.shape[1] - 2)
        rows = np.arange(len(u))
        a, b = along[rows, i], along[rows, i + 1]
        t = (u[:, 0] - a) / np.maximum(b - a, 1e-9)
        x = px[rows, i] + (px[rows, i + 1] - px[rows, i]) * t
        z = pz[rows, i] + (pz[rows, i + 1] - pz[rows, i]) * t
        return np.stack([x, y, z], 1)

    def __call__(self, u, y):
        """The place, and the direction away from the surface."""
        p = self.place(u, y)
        s = self.place(np.asarray(u) + 0.8, y) - self.place(np.asarray(u) - 0.8, y)
        up = np.clip(np.asarray(y) + 0.8, self.y[0], self.y[-1])
        down = np.clip(np.asarray(y) - 0.8, self.y[0], self.y[-1])
        t = self.place(u, up) - self.place(u, down)
        return p, unit(np.cross(s, t))


def frame(at, face="+z", turn=(0, 0, 0)):
    """Where a plate lies: its middle, which way it looks, and turns about its
    own X, Y and Z in degrees."""
    basis = np.array(FACES[face], float).T if isinstance(face, str) else np.asarray(face, float)
    for axis, degrees in enumerate(turn):
        if degrees:
            a, i, j = math.radians(degrees), (axis + 1) % 3, (axis + 2) % 3
            r = np.eye(3)
            r[i, i] = r[j, j] = math.cos(a)
            r[j, i], r[i, j] = math.sin(a), -math.sin(a)
            basis = basis @ r
    at = np.asarray(at, float)

    def put(p):
        return at + p @ basis.T

    put.at, put.basis = at, basis
    return put


def grid(low, high, step):
    n = int((high - low) // step)
    return [low + (high - low) * (i + 1) / (n + 1) for i in range(n)] if n else []


def plate(material, points, height, where=None, bevel=1.5, r=6, crown=0.0, on=None, step=(24, 60), base=0.0, back=False,
          levels=(NEAR, FAR), **look):
    """A plate with the outline `points`, counterclockwise as one looks at it.
    `height` is its thickness, or its rim as (inset, height, radius) from the
    foot to the middle. `where` is a frame(), or `on` a Surface that it is bent
    around, its outline then being (along the ring, height). `back` rounds the
    foot too, for a plate that is seen from both sides."""
    if sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(points, [*points[1:], points[0]])) < 0:
        raise ValueError(f"The outline of {look.get('name')} runs clockwise")
    end = max(bevel * 1.6, 1.0)
    rim = [(0, 0, 0), (0, height, bevel), (end, height, 0)] if np.isscalar(height) else [(0, 0, 0), *height]
    if back:
        rim = [(end, 0, 0), (0, 0, bevel), *rim[1:]]
    elif on:
        # What it is bent around has fewer faces and may lie a little deeper.
        rim[0] = (0, -10, 0)

    def make(level):
        low = np.array([p[:2] for p in points], float)
        lo, hi = low.min(0), low.max(0)
        # Seen from 6.5 m, a small corner is a point.
        radius = max(r, 0.1) if level != FAR or r >= 14 else 0
        edge = rounded(points, radius, level)
        tight = edge.tight
        side = simpler(rim, 7 if on else 3.2) if level == FAR else rim
        side = [(a, h, b if level == HIGH or b >= (0.7 if level == NEAR else 5) else 0) for a, h, b in side]
        # The rim runs up and then inward: a round convex edge turns right.
        line = rounded(side, 1, level, closed=False)
        line, round_ = line.p, line.tight
        band = []
        for j in range(len(line) - 1):
            a = line[max(j - 1, 0)], line[j], line[j + 1], line[min(j + 2, len(line) - 1)]
            d, e = a[1] - a[0], a[3] - a[2]
            band.append(bool(round_[j]) and d[0] * e[1] - d[1] * e[0] <= 0)
        rings = []
        for a, h in line:
            q = edge.inset(a)
            rings.append(np.concatenate([q, np.full((len(q), 1), base + h)], 1))
        tall = line[:, 1].max() - line[:, 1].min()
        corner = [i for i in range(len(tight)) if tight[i] and not tight[i - 1]] if tall > (14 if level != FAR else 40) else []
        m = stack(rings, band, tight, front=len(rings) if tall <= 14 else len(rings) - 1 - sum(1 for j in band if j) or 1, corners=corner)
        curved = crown or on
        if curved:
            sx = {HIGH: 9, NEAR: step[0] if on else 1e9, FAR: min(max(step[0] * 2.4, 74), 90) if on else 1e9}[level]
            sy = {HIGH: 24, NEAR: step[1] if on else 1e9, FAR: step[1] * 3 if on else 1e9}[level]
            m = split(split(m, 0, grid(lo[0], hi[0], sx)), 1, grid(lo[1], hi[1], sy))
        if crown:
            q = (m.v[:, :2] - (lo + hi) / 2) / ((hi - lo) / 2)
            bulge = np.clip(1 - q[:, 0] ** 2, 0, 1) * np.clip(1 - q[:, 1] ** 2, 0, 1)
            m.v[:, 2] += crown * bulge * np.clip((m.v[:, 2] - base) / max(tall, 1e-6), 0, 1)
        m.local = m.v.copy()
        if on:
            p, n = on(m.v[:, 0], m.v[:, 1])
            m.v = p + n * m.v[:, 2:]
        else:
            m.v = where(m.v)
        return m

    return emit(material, make, levels, outline=[p[:2] for p in points], **look)


def box(w, h, cut=0, dx=0, dy=0):
    """The outline of a rectangle, its corners cut by `cut`."""
    x, y = w / 2, h / 2
    if not cut:
        p = [(-x, -y), (x, -y), (x, y), (-x, y)]
    else:
        k = min(cut, x * 0.95, y * 0.95)
        p = [(-x + k, -y), (x - k, -y), (x, -y + k), (x, y - k), (x - k, y), (-x + k, y), (-x, y - k), (-x, -y + k)]
    return [(a + dx, b + dy) for a, b in p]


def sides_of(radius, level):
    if level == HIGH:
        return 44 if radius > 6 else 18
    steps = ((7, 8), (13, 10), (22, 12), (36, 16), (60, 20), (1e9, 24)) if level == NEAR else ((13, 4), (40, 6), (1e9, 8))
    return next(n for limit, n in steps if radius < limit)


def turned(material, at, axis, rows, sides=None, hexagon=(), levels=(NEAR, FAR), caps=(True, True), **look):
    """A turned part: `rows` are (radius, place along the axis, rounding). The
    rows numbered in `hexagon` have six flats."""
    axis = unit(np.array({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}.get(axis, axis)
                         if isinstance(axis, str) else axis, float))
    side = unit(np.cross(axis, (0, 0, 1) if abs(axis[2]) < 0.9 else (0, 1, 0)))
    up = np.cross(axis, side)
    at = np.asarray(at, float)
    widest = max(r for r, *_ in rows)

    def make(level):
        n = sides_of(widest, level) if sides is None or level != NEAR else sides
        rim = [(t, r, (row[0] if row else 0)) for r, t, *row in rows]
        if level == FAR:
            rim = simpler(rim, 20 if material == "Gasket" else 7)
        rim = [(t, r, b if level == HIGH or b >= (0.7 if level == NEAR else 8) else 0) for t, r, b in rim]
        line = rounded(rim, 0, level, closed=False)
        line, round_ = line.p, line.tight
        band = []
        for j in range(len(line) - 1):
            d, e = line[j] - line[max(j - 1, 0)], line[min(j + 2, len(line) - 1)] - line[j + 1]
            band.append(bool(round_[j]) and d[0] * e[1] - d[1] * e[0] <= 0)
        a = (np.arange(n) + 0.5) * 2 * np.pi / n
        ring = np.cos(a)[:, None] * side + np.sin(a)[:, None] * up
        flats = np.cos(np.pi / 6) / np.cos((a + np.pi / 6) % (np.pi / 3) - np.pi / 6)
        count, rings, local = 0, [], []
        marks = [np.argmin(np.hypot(line[:, 0] - rim[i][0], line[:, 1] - rim[i][1])) for i in hexagon if level != FAR]
        for t, r in line:
            rings.append(at + axis * t + ring * (r * (flats if count in marks else np.ones(n)))[:, None])
            local.append(np.stack([np.cos(a) * r, np.full(n, t), np.sin(a) * r], 1))
            count += 1
        m = stack(rings, band, caps=caps, seam=0)
        m.local = np.concatenate(local)
        return m

    return emit(material, make, levels, **look)


def body(material, surface, y0, y1, bevel=(3, 3), rows=None, sides=16, levels=(NEAR, FAR), grow=0.0, caps=(True, True), **look):
    """A closed body along a Surface from y0 to y1, its ends rounded."""
    def make(level):
        n = {HIGH: 72, NEAR: sides, FAR: max(6, sides // 2)}[level]
        count = rows or max(2, int(abs(y1 - y0) / 55))
        count = {HIGH: count * 4, NEAR: count, FAR: max(1, count // 2)}[level]
        ys, inset, band = [], [], []
        a, b = bevel
        for k, (y, r, sign) in enumerate(((y0, a, 1), (y1, b, -1))):
            steps = {HIGH: 5, NEAR: 1 if r < 12 else 2, FAR: 1 if r > 8 else 0}[level] if r else 0
            arc = [(r * (1 - math.sin(t)), r * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, steps + 1)] if steps else [(0, 0)]
            # From the cap to the side.
            end = [(y + sign * dy, dx) for dx, dy in arc]
            if k:
                end = end[::-1]
                inner = np.linspace(ys[-1], end[0][0], count + 1)[1:-1]
                ys += list(inner)
                inset += [0] * len(inner)
                band += [False] * (len(inner) + 1)
            ys += [e[0] for e in end]
            inset += [e[1] for e in end]
            band += [r < 9] * (len(end) - 1)
        px, pz, along = surface.ring(np.array(ys))
        rings = []
        for j in range(len(ys)):
            # Where the ring bends most gets more places, but some are spread evenly.
            total = along[j, -1] - along[j, 0]
            want = along[j, 0] + total * np.arange(n) / n
            x, z = np.interp(want, along[j], px[j]), np.interp(want, along[j], pz[j])
            c = np.array([px[j].min() + px[j].max(), pz[j].min() + pz[j].max()]) / 2
            q = np.stack([x, z], 1) - c
            size = np.abs(q).max(0)
            q = q * (size - inset[j] + grow) / np.maximum(size, 1e-6)
            rings.append(np.stack([q[:, 0] + c[0], np.full(n, ys[j]), q[:, 1] + c[1]], 1))
        return stack(rings, band, caps=caps, seam=0)

    return emit(material, make, levels, **look)


def section(w, h, r, level):
    """A flat band's section."""
    if level == FAR:
        return np.array(box(w, h, 0.6 * r if w > 40 and r > 5 else 0))
    return rounded(box(w, h), min(r, h * 0.49, w * 0.49), HIGH if level == HIGH else NEAR if r > 2 else FAR).p


def sweep(material, path, size, out=None, sides=None, bend=None, ribs=0, levels=(NEAR, FAR), **look):
    """A hose of `size` across along `path`, or a band of size (width, thickness,
    rounding) whose flat side looks away from the place `out`. `ribs` is the
    pitch of a corrugated hose."""
    flat = not np.isscalar(size)

    def make(level):
        spacing = np.linalg.norm(np.diff(np.asarray(path, float), axis=0), axis=1).max()
        each = {HIGH: 8, NEAR: bend or 3, FAR: 1}[level]
        if ribs and level == HIGH:
            each = max(each, int(spacing / ribs * 6))
        way = path[::2] + ([] if len(path) % 2 else path[-1:]) if level == FAR and len(path) > 4 else path
        p = smooth(way, each) if len(way) > 2 else np.asarray(way, float)
        if len(path) == 2 and level == HIGH:
            p = smooth(path, max(2, int(spacing / (ribs / 6 if ribs else 12))))
        along = unit(np.gradient(p, axis=0))
        rings, local, travelled = [], [], np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        x = np.array([0.0, 0, 1]) if abs(along[0][2]) < 0.9 else np.array([1.0, 0, 0])
        for i, t in enumerate(along):
            if out is not None:
                z = p[i] - np.asarray(out, float)
                z = unit(z - t * (z @ t))
                x = np.cross(t, z)
            else:
                x = unit(x - t * (x @ t))
                z = np.cross(x, t)
            if flat:
                q = section(size[0], size[1], size[2] if len(size) > 2 else 1.0, level)
            else:
                n = sides or (8 if size > 11 else 6)
                n = {HIGH: 20, NEAR: n, FAR: 4}[level]
                a = np.arange(n) * 2 * np.pi / n
                radius = size / 2 * (1 + (0.09 * np.cos(2 * np.pi * travelled[i] / ribs) if ribs and level == HIGH else 0))
                q = np.stack([np.cos(a), np.sin(a)], 1) * radius
            rings.append(p[i] + q[:, :1] * x + q[:, 1:] * z)
            local.append(np.stack([q[:, 0], np.full(len(q), travelled[i]), q[:, 1]], 1))
        m = stack(rings, [False] * (len(rings) - 1), seam=0)
        m.local = np.concatenate(local)
        return m

    return emit(material, make, levels, **look)


def soft(material, at, size, face="+z", turn=(0, 0, 0), round_=0.34, puff=1.0, sag=0.0, seed=0, levels=(NEAR, FAR), **look):
    """A sewn bag: a box whose faces bulge, pinched along the seams where the
    faces meet, with folds that run away from them. Z is its depth, and its
    back is flat."""
    w, h, d = size
    put = frame(at, face, turn)

    def make(level):
        n = {HIGH: 22, NEAR: 3, FAR: 1}[level]
        q = np.linspace(-1, 1, 2 * n + 1) if level != FAR else np.array([-1, 0, 1])
        if level == NEAR:
            q = np.array([-1, -0.84, -0.4, 0.4, 0.84, 1])
        k = len(q)
        index, v, faces, cuts = {}, [], [], []

        for axis in range(3):
            for sign in (-1, 1):
                if axis == 2 and sign < 0 and level != HIGH:
                    continue
                for i in range(k - 1):
                    for j in range(k - 1):
                        quad = []
                        for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                            key = [0, 0, 0]
                            key[axis], key[(axis + 1) % 3], key[(axis + 2) % 3] = 0 if sign < 0 else k - 1, a, b
                            key = tuple(key)
                            if key not in index:
                                index[key] = len(v)
                                v.append([q[m] for m in key])
                            quad.append(index[key])
                        faces.append(quad if sign > 0 else quad[::-1])
        if level != HIGH:
            # One face for the back, which goes where nobody can see it.
            loop = ([(i, 0) for i in range(k - 1)] + [(k - 1, j) for j in range(k - 1)] +
                    [(i, k - 1) for i in range(k - 1, 0, -1)] + [(0, j) for j in range(k - 1, 0, -1)])
            loop = [index[(x, y, 0)] for x, y in loop]
            faces.append(loop[::-1])
            cuts += list(zip(loop, loop[1:] + loop[:1]))
        c = np.array(v)
        # Rounded box: pull the shell towards a ball, then stretch it.
        inner = 1 - round_
        core = np.clip(c, -inner, inner)
        away = c - core
        reach = np.linalg.norm(away, axis=1, keepdims=True)
        flat = np.abs(c).max(1)
        shape = core + np.where(reach > 1e-9, away / np.maximum(reach, 1e-9) * round_, 0)
        half = np.array([w, h, d]) / 2
        p = shape * half
        n_out = unit(away / half + 1e-9 * c)
        # Bulge in the middle of each face.
        a = np.abs(c)
        order = np.sort(a, 1)
        middle = (1 - order[:, 1] ** 4) * (1 - order[:, 0] ** 4)
        p = p + n_out * (puff * 3.0 * middle)[:, None]
        if sag:
            low = np.clip(-c[:, 1] * 0.5 + 0.5, 0, 1)
            p[:, 2] += sag * low * np.clip(c[:, 2] + 1, 0, 1) * middle ** 0.5
        if level == HIGH:
            p = p + n_out * folds(p, c, seed)[:, None]
        # The atlas is cut along the four edges in depth and around the back.
        for x in (0, k - 1):
            for y in (0, k - 1):
                cuts += [(index[(x, y, j)], index[(x, y, j + 1)]) for j in range(k - 1)]
        m = Mesh(put(p), faces, None, cuts)
        m.local = p
        return m

    return emit(material, make, levels, **look)


def folds(p, c, seed):
    """How far cloth stands out from the taut shape: puckers across the seams,
    which die out within 2 cm, and a few long folds that hang."""
    a = np.sort(np.abs(c), 1)
    seam = 1 - a[:, 1]
    x, y, z = (p + np.array([seed * 13.7, seed * 7.1, seed * 3.3])).T
    along = np.where(np.abs(c[:, 0]) > np.abs(c[:, 1]), y, x) + 0.6 * z
    pucker = np.sin(along * 0.62 + 2.1 * np.sin(along * 0.17 + seed)) * np.exp(-seam * 5.5) * np.clip(seam * 14, 0, 1)
    long_ = np.sin(0.085 * (x * 0.8 + y * 0.45) + 1.7 * np.sin(y * 0.031 + seed) + seed) \
        + 0.6 * np.sin(0.13 * (y - 0.35 * x) + 1.3 * np.sin(x * 0.05 + 2 * seed))
    ridge = 1 - np.abs(long_) / 1.6
    middle = np.clip(seam * 3, 0, 1)
    return 0.75 * pucker + 1.15 * (ridge - 0.5) * middle


# ---- Screws and other small things, which only the bake sees ----

def screw(at, normal, r=4, kind="socket", washer=True, material="Titanium"):
    """A screw on the piece that was made last."""
    with details():
        n = unit(np.asarray(normal, float))
        at = np.asarray(at, float) - n * 0.6
        if washer:
            turned("Iron", at, n, [(r * 1.5, 0), (r * 1.5, 1.3, 0.35), (r, 1.3)])
        if kind == "socket":
            turned(material, at, n, [(r, 0), (r, 0.6 + 0.75 * r, 0.22 * r), (0.56 * r, 0.6 + 0.75 * r, 0.06 * r), (0.5 * r, 0.6 + 0.3 * r)],
                   hexagon=(2, 3))
        elif kind == "hex":
            turned(material, at, n, [(r * 1.1, 0), (r * 1.1, 0.6 + 0.6 * r, 0.12 * r), (0.8 * r, 0.6 + 0.72 * r)], hexagon=(0, 1))
        else:
            turned(material, at, n, [(r, 0), (r, 0.6 + 0.12 * r, 0.1 * r), (0.62 * r, 0.6 + 0.45 * r, 0.3 * r), (0.2 * r, 0.6 + 0.5 * r)])


def screws(surface, places, r=4, **more):
    """Screws at (u, y, height) of a Surface."""
    p, n = surface(np.array([q[0] for q in places], float), np.array([q[1] for q in places], float))
    for a, b, q in zip(p, n, places):
        screw(a + b * q[2], b, r, **more)
