"""Solids for the gear that know their own charts. Runs in Blender (numpy).

A model is a list of shapes in millimetres, +Y up, +Z forward, seen from behind
with +X to the right. Each shape is built from a drawing: slab() gives a drawing
thickness, sheet() folds one around a profile, lathe() turns one, hose() draws a
section along a curve. All of them round their edges with one chamfer whose
normals lean on the large faces beside it, so that an edge catches the light as
a real one does, and all of them lay out their charts in millimetres while they
are built. Nothing is unwrapped afterwards, so a chart ends where a real part
has an edge or a seam.

What is smaller than the mesh can show is stamped onto the shapes as signed
distances (gear_paint.py), so the model from which the atlas is baked is exact
at every texel and has no mesh of its own.
"""

import json
import math
import struct
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

import gear_atlas as atlas

TAU = 2 * math.pi


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# --- Frames -----------------------------------------------------------------

class Frame:
    """A place on a face: `u` to the right and `v` up as one reads it, `n` out
    of the surface."""

    def __init__(self, origin, u, v):
        self.o = np.asarray(origin, float)
        self.u, self.v = unit(u), unit(v)
        # The space is left-handed as the player sees it.
        self.n = -np.cross(self.u, self.v)

    def at(self, u, v, w=0.0):
        u, v, w = np.broadcast_arrays(*(np.asarray(x, float) for x in (u, v, w)))
        return self.o + u[..., None] * self.u + v[..., None] * self.v + w[..., None] * self.n

    def to(self, p):
        q = p - self.o
        return q @ self.u, q @ self.v, q @ self.n

    def moved(self, u=0.0, v=0.0, w=0.0):
        return Frame(self.at(u, v, w), self.u, self.v)

    def turned(self, angle):
        c, s = math.cos(angle), math.sin(angle)
        return Frame(self.o, c * self.u + s * self.v, c * self.v - s * self.u)

    def rolled(self, axis, angle, about=None):
        """Turned around a line in space."""
        k = unit(axis)
        about = self.o if about is None else np.asarray(about, float)

        def turn(x):
            return x * math.cos(angle) + np.cross(k, x) * math.sin(angle) + k * (k @ x) * (1 - math.cos(angle))

        return Frame(about + turn(self.o - about), turn(self.u), turn(self.v))


VIEWS = {
    "left": ((0, 0, -1), (0, 1, 0)), "right": ((0, 0, 1), (0, 1, 0)),
    "rear": ((1, 0, 0), (0, 1, 0)), "front": ((-1, 0, 0), (0, 1, 0)),
    "top": ((1, 0, 0), (0, 0, 1)), "bottom": ((1, 0, 0), (0, 0, -1)),
}


def view(side, x=0.0, y=0.0, z=0.0):
    return Frame((x, y, z), *VIEWS[side])


class Drum:
    """The frame of a turned surface: `u` runs around it at radius `r`, `v`
    along the axis, `w` outwards. u = 0 lies at `zero`."""

    def __init__(self, frame, r):
        # The axis of a lathe is the n of its frame.
        self.f, self.r = frame, r

    def to(self, p):
        x, y, z = self.f.to(p)
        return np.arctan2(x, y) * self.r, z, np.hypot(x, y) - self.r

    def normal(self, p):
        x, y, _ = self.f.to(p)
        return unit(x[..., None] * self.f.u + y[..., None] * self.f.v)


# --- Drawings ----------------------------------------------------------------

def signed_area(p):
    p = np.asarray(p, float)
    q = np.roll(p, -1, 0)
    return 0.5 * float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum())


def ccw(p):
    p = np.asarray(p, float)
    return p if signed_area(p) > 0 else p[::-1]


def inset(p, d):
    """The loop moved by `d` to its left, with mitred corners."""
    if d == 0:
        return p.copy()
    e = unit(np.roll(p, -1, 0) - p)
    n = np.stack([-e[:, 1], e[:, 0]], 1)
    m = np.roll(n, 1, 0)
    return p + d * (n + m) / np.maximum(1 + (n * m).sum(1), 0.3)[:, None]


def rounded(points, radius, segments=1):
    """A polygon whose corners are cut by `segments` chords. `radius` may be a
    list, one for each corner."""
    p = np.asarray(points, float)
    radii = np.broadcast_to(radius, len(p))
    out = []
    for i, r in enumerate(radii):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        u, v = unit(a - b), unit(c - b)
        half = math.acos(max(-1, min(1, float(u @ v)))) / 2
        reach = min(r / max(math.tan(half), 1e-6), 0.49 * np.linalg.norm(a - b), 0.49 * np.linalg.norm(c - b))
        if r <= 0 or half > 1.52:
            out.append(b)
            continue
        s, e = b + u * reach, b + v * reach
        if segments == 1:
            out += [s, e]
            continue
        centre = b + unit(u + v) * reach / math.cos(half)
        x, y = s - centre, e - centre
        turn = math.atan2(x[0] * y[1] - x[1] * y[0], x @ y)
        for k in range(segments + 1):
            t = turn * k / segments
            out.append(centre + (x[0] * math.cos(t) - x[1] * math.sin(t), x[0] * math.sin(t) + x[1] * math.cos(t)))
    return np.array(out)


def box(w, h, r=0.0, segments=1, at=(0, 0)):
    x, y = w / 2, h / 2
    p = np.array([(-x, -y), (x, -y), (x, y), (-x, y)], float) + at
    return rounded(p, r, segments) if r else p


def octagon(w, h, cut, r=0.0, segments=1, at=(0, 0)):
    x, y = w / 2, h / 2
    lower, upper = cut if isinstance(cut, tuple) else (cut, cut)
    p = np.array([(-x + lower, -y), (x - lower, -y), (x, -y + lower), (x, y - upper), (x - upper, y),
                  (-x + upper, y), (-x, y - upper), (-x, -y + lower)], float) + at
    return rounded(p, r, segments) if r else p


def disc(r, sides=24, at=(0, 0), turn=0.0):
    a = turn + np.arange(sides) * TAU / sides
    return np.stack([at[0] + r * np.cos(a), at[1] + r * np.sin(a)], 1)


def slot(w, h, at=(0, 0), segments=3):
    return rounded(box(w, h, at=at), min(w, h) / 2 * 0.98, segments)


def split(loop, longest):
    out = []
    for a, b in zip(loop, np.roll(loop, -1, 0)):
        n = max(1, math.ceil(np.linalg.norm(b - a) / longest - 1e-6))
        out += [a + (b - a) * k / n for k in range(n)]
    return np.array(out)


def inside(loops, p):
    odd = np.zeros(len(p), bool)
    for loop in loops:
        for a, b in zip(loop, np.roll(loop, -1, 0)):
            cross = (a[1] > p[:, 1]) != (b[1] > p[:, 1])
            if a[1] != b[1]:
                odd ^= cross & (p[:, 0] < (b[0] - a[0]) * (p[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
    return odd


def triangulate(loops, lines=(), grid=None):
    """Triangles between the loops. Returns the points, the triangles and for
    each point the number that it has among those of all loops, or -1."""
    points = [q for loop in loops for q in loop]
    edges, start = [], 0
    for loop in loops:
        edges += [(start + i, start + (i + 1) % len(loop)) for i in range(len(loop))]
        start += len(loop)
    fixed = len(points)
    for a, b in lines:
        edges.append((len(points), len(points) + 1))
        points += [a, b]
    if grid:
        every = np.concatenate(loops)
        low, high = every.min(0), every.max(0)
        counts = np.maximum(np.ceil((high - low) / grid).astype(int), 1)
        x, y = (np.linspace(low[i], high[i], counts[i] + 1)[1:-1] for i in (0, 1))
        q = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        if len(q):
            near = np.full(len(q), 1e9)
            for loop in loops:
                near = np.minimum(near, loop_distance(loop, q))
            points += list(q[inside(loops, q) & (near > 0.3 * grid)])
    out = delaunay_2d_cdt([Vector(q) for q in points], edges, [], 0, 1e-5, True)
    where = np.array([tuple(q) for q in out[0]])
    faces = np.array([f for f in out[2] if len(f) == 3])
    faces = faces[inside(loops, where[faces].mean(1))]
    p = where[faces]
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    faces = faces[np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) > 1e-7]
    ids = np.array([min((i for i in o if i < fixed), default=-1) for o in out[3]])
    return where, faces, ids


def loop_distance(loop, q):
    best = np.full(len(q), 1e18)
    for a, b in zip(loop, np.roll(loop, -1, 0)):
        d = b - a
        t = np.clip(((q - a) @ d) / max(d @ d, 1e-18), 0, 1)
        best = np.minimum(best, ((q - a - t[:, None] * d) ** 2).sum(1))
    return np.sqrt(best)


# --- Shapes ------------------------------------------------------------------

class Shape:
    """Points, triangles, and for each corner its place in a chart, in mm."""

    def __init__(self, model, material, look, density):
        self.part, self.material, self.look, self.density = model.now, material, look, density
        self.stamps, self.traits = [], {}
        self.points, self.tris, self.uvs, self.charts, self.params = [], [], [], [], []
        self.count, self.surface = 0, None
        model.shapes.append(self)

    def add(self, points):
        points = np.asarray(points, float).reshape(-1, 3)
        self.points.append(points)
        self.count += len(points)
        return self.count - len(points)

    def fill(self, tris, uv, chart, out, params=None):
        """Triangles that face along `out`, one vector for each or for all."""
        tris = np.asarray(tris, int).reshape(-1, 3)
        uv = np.asarray(uv, float).reshape(-1, 3, 2)
        p = np.concatenate(self.points)[tris]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        wrong = (normal * np.broadcast_to(out, normal.shape)).sum(1) < 0
        turn = np.where(wrong[:, None], (0, 2, 1), (0, 1, 2))
        row = np.arange(len(tris))[:, None]
        self.tris.append(tris[row, turn])
        self.uvs.append(uv[row, turn])
        self.charts.append(np.full(len(tris), chart))
        if params is not None:
            self.params.append(np.asarray(params, float).reshape(-1, 3, 2)[row, turn])

    def quads(self, a, b, c, d, uv, chart, out, params=None):
        """Quads with corners a b c d; `uv` holds four arrays for them."""
        def both(x):
            return np.concatenate([np.stack([x[0], x[1], x[2]], 1), np.stack([x[0], x[2], x[3]], 1)])
        out = np.broadcast_to(out, (len(a), 3))
        self.fill(both((a, b, c, d)), both(uv), chart, np.concatenate([out, out]), None if params is None else both(params))

    def stamp(self, *stamps):
        for s in stamps:
            self.stamps += s if isinstance(s, (list, tuple)) else [s]
        return self

    def set(self, **traits):
        """What the painter should know about this one."""
        self.traits.update(traits)
        return self

    def close(self):
        """Weld what lies at one place, and find the normals and the edges."""
        p = np.concatenate(self.points)
        tris, uv, chart = np.concatenate(self.tris), np.concatenate(self.uvs), np.concatenate(self.charts)
        params = np.concatenate(self.params) if self.params else None
        _, first, back = np.unique(np.round(p * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        back = back.reshape(-1)
        order = np.argsort(first, kind="stable")
        rank = np.empty(len(order), int)
        rank[order] = np.arange(len(order))
        p, tris = p[first[order]], rank[back][tris]
        q = p[tris]
        cross = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        size = np.linalg.norm(cross, axis=1) / 2
        good = (size > 1e-7) & (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        self.p, self.t, self.uv, self.chart = p, tris[good], uv[good], chart[good]
        self.param = params[good] if params is not None else None
        self.area, self.face = size[good], unit(cross[good])
        plane = np.round(np.concatenate([self.face * 40, (self.face * self.p[self.t[:, 0]]).sum(1)[:, None] * 2], 1)).astype(np.int64)
        self.region = np.unique(plane, axis=0, return_inverse=True)[1].reshape(-1)
        self.normal = self.normals()
        self.edges, self.round = self.convex()
        return self

    def normals(self):
        """At a corner between large and small faces the large ones win, which
        turns a chamfer into a round."""
        if self.surface is not None:
            return self.surface.vertex_normals(self)
        region = self.region
        weight = np.bincount(region, self.area) ** 1.5
        pair = np.unique(np.stack([self.t.reshape(-1), np.repeat(region, 3)], 1), axis=0)
        mean = np.zeros((region.max() + 1, 3))
        for i in range(3):
            mean[:, i] = np.bincount(region, self.face[:, i] * self.area)
        mean = unit(mean)
        out = np.zeros_like(self.p)
        for i in range(3):
            out[:, i] = np.bincount(pair[:, 0], mean[pair[:, 1], i] * weight[pair[:, 1]], len(self.p))
        return unit(out)

    def convex(self, angle=24.0):
        """The segments along which the shape has an outer edge, and for each
        triangle how wide the chamfer is that it belongs to, or 0."""
        e = np.stack([self.t, np.roll(self.t, -1, 1)], -1).reshape(-1, 2)
        f = np.repeat(np.arange(len(self.t)), 3)
        e = np.sort(e, 1)
        order = np.lexsort(e.T)
        e, f = e[order], f[order]
        same = np.flatnonzero((e[1:] == e[:-1]).all(1))
        a, b = f[same], f[same + 1]
        turn = (self.face[a] * self.face[b]).sum(1)
        middle = self.p[self.t].mean(1)
        outer = ((middle[b] - middle[a]) * self.face[a]).sum(1) < -1e-6
        keep = (turn < math.cos(math.radians(angle))) & outer
        edges = self.p[e[same[keep]]]
        size = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
        count = self.region.max() + 1
        rim = np.bincount(self.region[a[keep]], size, count) + np.bincount(self.region[b[keep]], size, count)
        # A strip between two edges is as wide as its area over half its rim.
        wide = np.bincount(self.region, self.area, count) / np.maximum(rim / 2, 1e-9)
        around = np.bincount(self.region, minlength=count) > 0
        narrow = around & (rim > 0) & (wide < 4.2)
        return edges, np.where(narrow, wide, 0)[self.region]


class Model:
    def __init__(self):
        self.shapes, self.now = [], None

    def part(self, name):
        self.now = name

    # A drawing with thickness. The front lies at w = 0 of the frame, the back
    # at -depth. `draft` narrows the front.
    def slab(self, material, frame, outline, depth, bevel=1.0, holes=(), back=True, grid=42.0, draft=0.0,
             look=None, density=1.0):
        s = Shape(self, material, look or material, density)
        loops = [split(ccw(outline), grid)] + [split(ccw(h)[::-1], grid) for h in holes]
        c = min(bevel, 0.45 * depth)
        steps = max(1, math.ceil((depth - 2 * c) / (1.4 * grid)))
        levels = [(0.0, c + draft)]
        levels += [(c + (depth - 2 * c) * k / steps, draft * (1 - k / steps)) for k in range(steps + 1)]
        levels += [(depth, c)]
        rings = []
        for loop in loops:
            n = len(loop)
            base = [s.add(frame.at(*inset(loop, i).T, -w)) for w, i in levels]
            rings.append(base)
            e = np.roll(loop, -1, 0) - loop
            away = e[:, 1:] * frame.u - e[:, :1] * frame.v
            i, j = np.arange(n), (np.arange(n) + 1) % n
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(e, axis=1))])
            wide = 1.4142 * c
            across = [0.0, wide] + [wide + (depth - 2 * c) * k / steps for k in range(1, steps + 1)] + [2 * wide + depth - 2 * c]
            for k in range(1, len(levels) - 2):
                a, b = base[k], base[k + 1]
                uv = [np.stack([along[i + d], np.full(n, across[k + r])], 1) for d, r in ((0, 0), (1, 0), (1, 1), (0, 1))]
                s.quads(a + i, a + j, b + j, b + i, uv, 2 + len(rings) - 1, away)
            # The chamfers belong to the faces, at their true width.
            for face, near, far, sign in ((0, 0, 1, 1), (1, len(levels) - 1, len(levels) - 2, -1)):
                if face and not back:
                    continue
                shift = inset(loop, levels[near][1]), inset(loop, levels[near][1] - wide)
                a, b = base[near], base[far]
                uv = [shift[0][i], shift[0][j], shift[1][j], shift[1][i]]
                s.quads(a + i, a + j, b + j, b + i, uv, face, away + sign * 0.2 * frame.n * np.linalg.norm(e, axis=1)[:, None])
        for face, level, sign in ((0, 0, 1), (1, len(levels) - 1, -1)):
            if face and not back:
                continue
            flat = [inset(loop, levels[level][1]) for loop in loops]
            where, faces, ids = triangulate(flat, grid=grid)
            place = np.concatenate([np.arange(len(loop)) + base[level] for loop, base in zip(loops, rings)])
            extra = s.add(frame.at(*where.T, -levels[level][0]))
            index = np.where(ids >= 0, place[ids], extra + np.arange(len(where)))
            s.fill(index[faces], where[faces], face, sign * frame.n)
        return s

    def block(self, material, side, centre, size, bevel=1.0, cut=0.0, **more):
        """A box with its front on one side. `size` is in x, y, z."""
        f = view(side, *centre)
        w, h, d = (abs(np.asarray(size, float) @ a) for a in (f.u, f.v, f.n))
        r = more.pop("round", bevel)
        turn = more.pop("turn", None)
        outline = octagon(w, h, cut, 0) if cut else box(w, h, r)
        f = f.moved(w=d / 2)
        if turn:
            f = f.rolled(turn[0], turn[1], centre)
        return self.slab(material, f, outline, d, bevel, **more)

    # A drawing wrapped around a profile, with a true wall. The profile lies in
    # the u, v plane of the frame and the sheet runs from 0 to -length along n.
    # Holes are drawn in (distance along the profile, distance along the sheet).
    def sheet(self, material, frame, profile, length, wall, bevel=1.0, holes=(), grid=45.0, lining=True, look=None, density=1.0,
              core=None):
        s = Shape(self, material, look or material, density)
        outer = ccw(profile)
        # The inside of a round that is smaller than the wall is a sharp corner,
        # which only the caller can draw.
        core = inset(outer, wall) if core is None else ccw(core)
        n = len(outer)
        at = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(outer, -1, 0) - outer, axis=1))])
        c = min(bevel, 0.45 * wall)

        def place(q, depth):
            a = np.clip(q[:, 0], 0, at[-1])
            k = np.clip(np.searchsorted(at, a, "right") - 1, 0, n - 1)
            t = ((a - at[k]) / (at[k + 1] - at[k]))[:, None]
            o = outer[k] * (1 - t) + outer[(k + 1) % n] * t
            i = core[k] * (1 - t) + core[(k + 1) % n] * t
            xy = o + (i - o) * (depth / wall)
            return frame.at(*xy.T, -q[:, 1])

        def away(q):
            k = np.clip(np.searchsorted(at, np.clip(q[:, 0], 0, at[-1] - 1e-6), "right") - 1, 0, n - 1)
            e = unit(outer[(k + 1) % n] - outer[k])
            return e[:, 1:] * frame.u - e[:, :1] * frame.v

        folds = [((a, -1), (a, length + 1)) for a in at[1:-1]]
        steps = max(1, math.ceil(length / grid))
        folds += [((-1, length * k / steps), (at[-1] + 1, length * k / steps)) for k in range(1, steps)]
        for face, depth, edge in ((0, 0.0, c), (1, wall, 0.0)):
            if face and not lining:
                continue
            border = np.array([(0, edge), (at[-1], edge), (at[-1], length - edge), (0, length - edge)], float)
            loops = [border] + [inset(ccw(h)[::-1], edge) for h in holes]
            lines = [(np.clip(a, border.min(0), border.max(0)), np.clip(b, border.min(0), border.max(0))) for a, b in folds]
            where, faces, _ = triangulate(loops, lines)
            base = s.add(place(where, depth))
            uv = where * (1, 1) if not face else where * (-1, 1)
            s.fill(base + faces, uv[faces], face, away(where[faces].mean(1)) * (1 - 2 * face))
        # The rims, at both ends and around the holes.
        cuts = sorted(set(at.tolist()))
        for number, z in enumerate((0.0, length)):
            a = np.array(cuts)
            sign = 1 if number == 0 else -1
            rows = [(z + sign * c, 0.0), (z, c), (z, wall)]
            base = [s.add(place(np.stack([a, np.full(len(a), y)], 1), d)) for y, d in rows]
            i = np.arange(len(a) - 1)
            middle = away(np.stack([(a[1:] + a[:-1]) / 2, a[1:] * 0], 1))
            for k in range(2):
                v = (0, 1.4142 * c, 1.4142 * c + wall - c)
                uv = [np.stack([a[i + d], np.full(len(i), v[k + r])], 1) for d, r in ((0, 0), (1, 0), (1, 1), (0, 1))]
                s.quads(base[k] + i, base[k] + i + 1, base[k + 1] + i + 1, base[k + 1] + i, uv, 2 + number,
                        frame.n * sign + (middle if k == 0 else 0))
        for number, hole in enumerate(holes):
            h = ccw(hole)[::-1]
            # A hole that crosses a fold needs a corner there.
            pieces = []
            for p, q in zip(h, np.roll(h, -1, 0)):
                t = sorted({0.0} | {float((x - p[0]) / (q[0] - p[0])) for x in at if (p[0] - x) * (q[0] - x) < 0})
                pieces += [p + (q - p) * k for k in t]
            h = np.array(pieces)
            m = len(h)
            i, j = np.arange(m), (np.arange(m) + 1) % m
            rows = [(inset(h, c), 0.0), (h, c), (h, wall)]
            base = [s.add(place(q, d)) for q, d in rows]
            e = np.roll(h, -1, 0) - h
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(e, axis=1))])
            # Into the hole: to the right of an edge, in the sheet's own plane.
            to = away((h + np.roll(h, -1, 0)) / 2)
            around = np.cross(to, frame.n)
            if (around[0] @ (place(np.array([[h[0, 0] + 0.01, h[0, 1]]]), 0) - place(h[:1], 0))[0]) < 0:
                around = -around
            into = e[:, 1:] * around + e[:, :1] * frame.n
            for k in range(2):
                v = (0, 1.4142 * c, 1.4142 * c + wall - c)
                uv = [np.stack([along[i + d], np.full(m, v[k + r])], 1) for d, r in ((0, 0), (1, 0), (1, 1), (0, 1))]
                s.quads(base[k] + i, base[k] + j, base[k + 1] + j, base[k + 1] + i, uv, 4 + number, into)
        return s

    # A profile of (place along the axis, radius) turned around the n of the
    # frame. `flutes` is a function of the angle that scales the radius.
    def lathe(self, material, frame, profile, sides=32, flutes=None, turn=0.0, look=None, density=1.0, between=None):
        s = Shape(self, material, look or material, density)
        profile = [(float(z), max(float(r), 0.0)) for z, r in profile]
        angle = turn + np.arange(sides + 1) * TAU / sides
        scale = np.ones(sides + 1) if flutes is None else flutes(angle)
        base = []
        for k, (z, r) in enumerate(profile):
            if r == 0:
                base.append((s.add(frame.at(0, 0, z)), True))
            else:
                use = 1.0 if between and not between[0] <= k <= between[1] else scale[:-1]
                base.append((s.add(frame.at(r * use * np.sin(angle[:-1]), r * use * np.cos(angle[:-1]), z)), False))
        kind = ["side" if abs(b[0] - a[0]) >= abs(b[1] - a[1]) * 0.999 else ("up" if b[1] < a[1] else "down")
                for a, b in zip(profile, profile[1:])]
        chart, start = -1, 0
        i = np.arange(sides)
        for k, name in enumerate(kind):
            if k == 0 or name != kind[k - 1]:
                chart, start = chart + 1, 0.0
                last = k
                while last < len(kind) and kind[last] == name:
                    last += 1
                largest = max(r for _, r in profile[k:last + 1])
            (z0, r0), (z1, r1) = profile[k], profile[k + 1]
            size = math.hypot(z1 - z0, r1 - r0)
            (a, tip), (b, end) = base[k], base[k + 1]
            j = (i + 1) % sides
            slope = np.array([(z1 - z0), -(r1 - r0)]) / size
            mid = angle[:-1] + math.pi / sides
            out = slope[0] * (np.sin(mid)[:, None] * frame.u + np.cos(mid)[:, None] * frame.v) + slope[1] * frame.n
            if name == "side":
                def uv(d, r):
                    return np.stack([(angle[i + d] - turn) * largest, np.full(sides, start + r * size)], 1)
            else:
                def uv(d, r):
                    q = r0 + (r1 - r0) * r
                    return np.stack([q * np.sin(angle[i + d]), q * np.cos(angle[i + d])], 1)
            start += size
            if tip and not end:
                s.fill(np.stack([a + 0 * i, b + i, b + j], 1), np.stack([uv(0, 0), uv(0, 1), uv(1, 1)], 1), chart, out)
            elif end and not tip:
                s.fill(np.stack([a + i, a + j, b + 0 * i], 1), np.stack([uv(0, 0), uv(1, 0), uv(1, 1)], 1), chart, out)
            else:
                s.quads(a + i, a + j, b + j, b + i, [uv(0, 0), uv(1, 0), uv(1, 1), uv(0, 1)], chart, out)
        return s

    def hose(self, look, curve, around, along, materials, density=1.0, seam=0.0, tip=False, start=False):
        """The surface `curve` (a Curve) as a mesh: `around` lists the angles of
        its lines, `along` the places from 0 to 1. `materials` is a function of
        the middles of the quads that names the material of each, and a shape is
        made for every name. The seam of the charts lies at the angle `seam`."""
        around = np.sort(np.mod(np.asarray(around, float) - seam, TAU)) + seam
        around = np.concatenate([around, [around[0] + TAU]])
        along = np.asarray(along, float)
        a, b = np.meshgrid(around, along)
        points = curve.point(a.reshape(-1), b.reshape(-1))
        rows, cols = a.shape
        girth = curve.girth(along)
        middle = (around[0] + around[-1]) / 2
        i, j = np.meshgrid(np.arange(cols - 1), np.arange(rows - 1))
        i, j = i.reshape(-1), j.reshape(-1)
        names = np.asarray(materials((around[i] + around[i + 1]) / 2, (along[j] + along[j + 1]) / 2), dtype=object)
        out = []
        for name in dict.fromkeys(names.tolist()):
            s = Shape(self, name, look, density)
            s.surface = curve
            base = s.add(points)
            q, r = i[names == name], j[names == name]

            def corner(d, e):
                row, col = r + e, q + d
                return (base + row * cols + col,
                        np.stack([(around[col] - middle) * girth[row], curve.length * along[row]], 1),
                        np.stack([around[col], along[row]], 1))

            corners = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)]
            facing = curve.outward((around[q] + around[q + 1]) / 2, (along[r] + along[r + 1]) / 2)
            s.quads(*(c[0] for c in corners), [c[1] for c in corners], 0, facing, [c[2] for c in corners])
            for wanted, row, sign in ((tip, rows - 1, 1), (start, 0, -1)):
                if not wanted or name != names[(row - (sign > 0)) * (cols - 1)]:
                    continue
                centre = s.add(points[row * cols:row * cols + cols - 1].mean(0))
                k = np.arange(cols - 1)
                ring = points[row * cols:row * cols + cols] - points[row * cols:row * cols + cols - 1].mean(0)
                axis = curve.axis(along[row]) * sign
                e = unit(np.cross(axis, (0.3, 0.9, 0.2)))
                flat = np.stack([ring @ e, ring @ np.cross(axis, e)], 1)
                s.fill(np.stack([centre + 0 * k, base + row * cols + k, base + row * cols + k + 1], 1),
                       np.stack([flat[k] * 0, flat[k], flat[k + 1]], 1), 1 if sign > 0 else 2, axis,
                       np.stack([np.stack([around[k], np.full(len(k), along[row])], 1),
                                 np.stack([around[k], np.full(len(k), along[row])], 1),
                                 np.stack([around[k + 1], np.full(len(k), along[row])], 1)], 1))
            out.append(s)
        return out


# --- Curves with a section -----------------------------------------------------

def spline(x, y, t):
    """A natural cubic spline through y(x), at t."""
    x, y = np.asarray(x, float), np.asarray(y, float).reshape(len(x), -1)
    n, h = len(x), np.diff(x)
    a = np.eye(n)
    r = np.zeros_like(y)
    for i in range(1, n - 1):
        a[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m = np.linalg.solve(a, r)
    k = np.clip(np.searchsorted(x, t, "right") - 1, 0, n - 2)
    u, w = (t - x[k])[:, None], h[k][:, None]
    v = w - u
    return (m[k] * v ** 3 + m[k + 1] * u ** 3) / (6 * w) + (y[k] / w - m[k] * w / 6) * v + (y[k + 1] / w - m[k + 1] * w / 6) * u


def monotone(x, y, t):
    """A cubic through y(x) that never overshoots."""
    x, y = np.asarray(x, float), np.asarray(y, float).reshape(len(x), -1)
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    if len(x) > 2:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
        m[1:-1] = np.where(d[:-1] * d[1:] > 0, mean, 0)
    k = np.clip(np.searchsorted(x, t, "right") - 1, 0, len(x) - 2)
    u = ((t - x[k]) / h[k, 0])[:, None]
    return ((1 + 2 * u) * (1 - u) ** 2 * y[k] + u * (1 - u) ** 2 * h[k] * m[k] +
            u * u * (3 - 2 * u) * y[k + 1] + u * u * (u - 1) * h[k] * m[k + 1])


class Curve:
    """A section that travels along a line: a finger, a sleeve, a palm.

    Each row is x, y, z and the half sizes of the section, outwards and across.
    Angle 0 points along `outward`, a direction or a function of the points of
    the line, and the angle grows towards `across`. `power` squares the section
    off. `relief` is a list of functions of (angle, place, self) that push the
    surface out, in mm; those in `fine` are too small for the mesh. `sewn` are
    gear_paint's seams and panels."""

    SAMPLES = 1024

    def __init__(self, rows, outward, power=2.3, relief=(), fine=(), sewn=(), sections=None, neighbours=()):
        rows = np.asarray(rows, float)
        steps = np.concatenate([[0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1)))])
        t = np.linspace(0, steps[-1], self.SAMPLES)
        c = spline(steps, rows[:, :3], t) if len(rows) > 2 else monotone(steps, rows[:, :3], t)
        size = monotone(steps, rows[:, 3:5], t)
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        self.length = float(run[-1])
        self.rows_at = np.interp(steps, t, run) / self.length
        even = np.linspace(0, run[-1], self.SAMPLES)

        def again(x):
            return np.stack([np.interp(even, run, x[:, i]) for i in range(x.shape[1])], 1)

        self.c, self.size = again(c), again(size)
        axis = unit(np.gradient(self.c, axis=0))
        if sections is not None:
            # All sections parallel to one plane.
            u, b = (unit(np.asarray(x, float)) for x in sections)
            self.u, self.b = np.broadcast_to(u, axis.shape), np.broadcast_to(b, axis.shape)
            self.t = np.broadcast_to(unit(np.cross(u, b)), axis.shape)
            self.t = self.t * np.sign((self.t * axis).sum(1).mean())
        else:
            o = outward(self.c) if callable(outward) else np.broadcast_to(np.asarray(outward, float), axis.shape)
            o = o - axis * (o * axis).sum(1)[:, None]
            self.u, self.t = unit(o), axis
            self.b = np.cross(axis, self.u)
        self.power, self.folds, self.sewn = power, tuple(relief), tuple(sewn)
        self.relief = self.folds + tuple(q.height for q in sewn if hasattr(q, "fine_height"))
        self.fine = tuple(fine) + tuple(q.fine_height if hasattr(q, "fine_height") else q.height for q in sewn)
        self.round = self.girth(np.linspace(0, 1, self.SAMPLES))
        # Other curves of the same skin, and how wide the web between them is.
        self.neighbours = tuple(neighbours)

    def frame(self, place):
        x = np.clip(place, 0, 1) * (self.SAMPLES - 1)
        k = np.minimum(x.astype(int), self.SAMPLES - 2)
        f = (x - k)[:, None]
        return [a[k] * (1 - f) + a[k + 1] * f for a in (self.c, self.u, self.b, self.size)]

    def axis(self, place):
        return self.t[int(np.clip(place, 0, 1) * (self.SAMPLES - 1))]

    def section(self, angle):
        """The outline of a section of size one, and its outward normal."""
        p = self.power(angle) if callable(self.power) else self.power
        c, s = np.cos(angle), np.sin(angle)
        r = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p)
        return r * c, r * s

    def bare(self, angle, place):
        c, u, b, size = self.frame(place)
        x, y = self.section(angle)
        d = u * (x * size[:, 0])[:, None] + b * (y * size[:, 1])[:, None]
        n = unit(u * (np.cos(angle) / np.maximum(size[:, 0], 0.2))[:, None] + b * (np.sin(angle) / np.maximum(size[:, 1], 0.2))[:, None])
        return c + d, n

    def outward(self, angle, place):
        return self.bare(angle, place)[1]

    def distance(self, p):
        """Roughly how far points are outside this curve's skin."""
        step = 16
        best = np.full(len(p), 1e9)
        for k in range(0, self.SAMPLES, step):
            q = p - self.c[k]
            size = self.size[k]
            x, y, z = (q @ a[k] for a in (self.u, self.b, self.t))
            e = np.sqrt((x / max(size[0], 0.1)) ** 2 + (y / max(size[1], 0.1)) ** 2 + 1e-9)
            out = np.hypot(x, y) * (1 - 1 / e)
            half = 0.6 * self.length / self.SAMPLES * step
            best = np.minimum(best, np.hypot(np.maximum(np.abs(z) - half, 0), np.maximum(out, 0)) + np.minimum(out, 0))
        return best

    def point(self, angle, place, fine=False):
        p, n = self.bare(angle, place)
        push = np.zeros(len(p))
        for f in self.relief + (self.fine if fine else ()):
            push = push + f(angle, place, self)
        for other, k in self.neighbours:
            h = np.maximum(k - np.abs(other.distance(p)), 0) / k
            push = push + h * h * k / 4
        return p + n * push[:, None]

    def girth(self, place):
        """The radius that gives the section its true way around."""
        size = self.frame(np.asarray(place, float))[3]
        a = np.linspace(0, TAU, 65)
        x, y = self.section(a)
        q = np.stack([x[None] * size[:, :1], y[None] * size[:, 1:]], -1)
        return np.linalg.norm(np.diff(q, axis=1), axis=2).sum(1) / TAU

    def girth_of(self, place):
        return np.interp(place, np.linspace(0, 1, self.SAMPLES), self.round)

    def swell(self, angle, place):
        """How far the folds stand out here, about -1 to 1."""
        return sum((f(angle, place, self) for f in self.folds), np.zeros(len(angle))) / 3.0

    def at(self, axis, value):
        """The place where the line passes `value` on an axis, the last one."""
        x = self.c[:, axis] - value
        k = np.flatnonzero(x[:-1] * x[1:] <= 0)
        return float(k[-1] / (self.SAMPLES - 1)) if len(k) else float(np.abs(x).argmin() / (self.SAMPLES - 1))

    def slopes(self, angle, place, fine=False, step=0.35):
        """The surface along both of its lines, per mm."""
        size = self.frame(place)[3]
        da = step / np.maximum(size.mean(1), 1.0)
        db = step / self.length
        low, high = np.maximum(place - db, 0), np.minimum(place + db, 1)
        a = self.point(angle + da, place, fine) - self.point(angle - da, place, fine)
        b = self.point(angle, high, fine) - self.point(angle, low, fine)
        return a, b

    def normal(self, angle, place, fine=False, step=0.35):
        a, b = self.slopes(angle, place, fine, step)
        n = unit(np.cross(a, b))
        out = self.outward(angle, place)
        n = np.where((n * out).sum(1)[:, None] < 0, -n, n)
        # At the very tip both lines meet.
        weak = np.linalg.norm(np.cross(a, b), axis=1) < 1e-6
        n[weak] = out[weak]
        return n

    def vertex_normals(self, shape):
        out = np.zeros_like(shape.p)
        corner = shape.t.reshape(-1)
        side = np.concatenate([[True], (np.diff(np.sort(corner)) > 0)])
        first = np.argsort(corner, kind="stable")[side]
        param = shape.param.reshape(-1, 2)[first]
        out[corner[first]] = self.normal(param[:, 0], param[:, 1], step=1.5)
        flat = shape.chart > 0
        if flat.any():
            # The middle of a cap looks along the line.
            for t, n in zip(shape.t[flat], shape.face[flat]):
                out[t[(np.bincount(shape.t[flat].reshape(-1), minlength=len(out))[t]) > 3]] = n
        return unit(out)


# --- From shapes to a file -------------------------------------------------------

def dome(rays):
    k = np.arange(rays)
    y = 1 - (k + 0.5) / rays
    r = np.sqrt(1 - y * y)
    return np.stack([r * np.cos(k * 2.39996), r * np.sin(k * 2.39996), y], 1)


def samples(p, spacing):
    """Places spread over a triangle, a little off its corners."""
    size = max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[1] - p[2]), np.linalg.norm(p[0] - p[2]))
    n = int(np.clip(math.ceil(size / spacing), 1, 7))
    out = [((i + 1 / 3) / n, (j + 1 / 3) / n) for i in range(n) for j in range(n - i)]
    out += [((i + 2 / 3) / n, (j + 2 / 3) / n) for i in range(n - 1) for j in range(n - 1 - i)]
    out = np.array(out)
    return p[0] + out[:, :1] * (p[1] - p[0]) + out[:, 1:] * (p[2] - p[0])


def tree_of(shapes):
    points, faces, count = [], [], 0
    for s in shapes:
        points.append(s.p)
        faces.append(s.t + count)
        count += len(s.p)
    return BVHTree.FromPolygons(np.concatenate(points).tolist(), np.concatenate(faces).tolist())


def cull(shapes, groups, eyes, reach=1263.0, rays=26):
    """Which triangles of every shape anybody can see, and the texels per metre
    that a pixel asks for there. Parts of one of `groups` never move against
    each other. `eyes` maps a group to (place, weight) of the camera, in mm."""
    fan = dome(rays)
    seen, wanted = [], []
    for g in groups:
        mine = [s for s in shapes if s.part in g]
        solid = [s for s in mine if s.material != "Glass"]
        if not solid:
            seen += [(s, np.ones(len(s.t), bool)) for s in mine]
            wanted += [(s, np.zeros(len(s.t))) for s in mine]
            continue
        tree = tree_of(solid)
        view_from = eyes[g]
        for s in mine:
            keep = np.zeros(len(s.t), bool)
            dense = np.zeros(len(s.t))
            for t, (corners, n) in enumerate(zip(s.p[s.t], s.face)):
                a = unit(np.cross(n, (1.0, 0, 0) if abs(n[0]) < 0.9 else (0, 1.0, 0)))
                turned = fan @ np.stack([a, np.cross(n, a), n])
                spots = samples(corners, 7.0) + n * 0.03
                for q in spots:
                    o = Vector(q)
                    if any(tree.ray_cast(o, Vector(d))[0] is None for d in turned):
                        keep[t] = True
                        break
                if not keep[t]:
                    continue
                few = spots[:: max(1, len(spots) // 5)]
                for eye, weight in view_from:
                    way = eye - few
                    d = np.linalg.norm(way, axis=1)
                    need = weight * reach / max(d.min() / 1000, 0.36)
                    if need <= dense[t] or (way @ n).max() <= 0:
                        continue
                    for q, w, size in zip(few, way, d):
                        if w @ n > 0 and tree.ray_cast(Vector(q), Vector(w / size), float(size))[0] is None:
                            dense[t] = need
                            break
            if s.surface is not None:
                # Where one skin comes out of another a corner of a triangle can
                # show and no spot of it: its neighbours stay too.
                edge = np.sort(np.stack([s.t, np.roll(s.t, -1, 1)], -1), -1).reshape(-1, 2)
                _, name = np.unique(edge, axis=0, return_inverse=True)
                name = name.reshape(-1, 3)
                most = np.zeros(name.max() + 1)
                np.maximum.at(most, name, np.where(keep, np.maximum(dense, 1e-6), 0)[:, None].repeat(3, 1))
                near = most[name].max(1)
                dense, keep = np.where(keep, dense, 0.7 * near), keep | (near > 0)
            seen.append((s, keep))
            wanted.append((s, dense))
    return {id(s): k for s, k in seen}, {id(s): d for s, d in wanted}


def layout(shapes, keep, wanted, size, margin=5, dull=420.0, steady=None):
    """Give every corner its place in the atlas. A chart gets the texels of what
    is seen most of it; `steady` sets the density of whole materials."""
    uv, island, count = [], [], 0
    for s in shapes:
        k = keep[id(s)]
        t = s.t[k]
        if not len(t):
            s.kept, s.place = k, np.zeros((0, 3, 2), np.float32)
            continue
        local = s.uv[k]
        # Two charts never touch, even where they have a point in common.
        number = atlas.islands(t, np.stack([local[..., 0], local[..., 1] + 1e4 * s.chart[k][:, None]], -1) / 1e3)
        area = s.area[k]
        d = np.maximum(wanted[id(s)][k], dull)
        total = np.bincount(number, area)
        mean = np.sqrt(np.bincount(number, area * d * d) / total)
        if steady and s.material in steady:
            seen = np.bincount(number, area * (d > dull)) / total
            mean = np.where(seen > 0.03, steady[s.material], dull)
        mean = mean * s.density
        uv.append(local * mean[number][:, None, None])
        island.append(number + count)
        count += number.max() + 1
        s.kept = k
    flat, number = np.concatenate(uv), np.concatenate(island)
    flat = atlas.pack(flat, number, size, margin, 0)
    flat = np.rint(np.clip(flat, 0, 1) * 65535) / 65535
    start = 0
    for s in shapes:
        n = int(s.kept.sum())
        s.place = flat[start:start + n]
        start += n
    print(f"layout: {count} charts")


def visibility(shapes, groups, radius=41.0):
    """The old estimate of how open a vertex lies, which the training of the
    light starts from: COLOR_0."""
    turns = np.arange(40)
    y = (turns + 0.5) / 20 - 1
    r = np.sqrt(1 - y * y)
    rays = np.stack([r * np.cos(turns * 2.4), y, r * np.sin(turns * 2.4)], 1)
    for g in groups:
        mine = [s for s in shapes if s.part in g]
        solid = [s for s in mine if s.material != "Glass"]
        tree = tree_of(solid) if solid else None
        for s in mine:
            s.open = np.ones(len(s.p))
            if tree is None:
                continue
            for i in np.unique(s.t[s.kept]):
                n = s.normal[i]
                w = rays @ n
                blocked = 0.0
                o = Vector(s.p[i] + n * 0.32)
                for k in np.flatnonzero(w > 0):
                    d = tree.ray_cast(o, Vector(rays[k]), radius)[3]
                    if d is not None:
                        blocked += (1 - d / radius) * w[k]
                s.open[i] = max(0.17, 1 - blocked * 0.084)


def write_glb(path, shapes, parts, materials):
    """One node for each part, one primitive for each of its materials, metres.
    `materials` maps a name to its mean colour, metallic and roughness."""
    names = list(materials)
    views, accessors, nodes, meshes, binary = [], [], [], [], bytearray()

    def add(array, kind, target, **more):
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes, "target": target})
        types = {"f": 5126, "H": 5123, "I": 5125}
        accessors.append({"bufferView": len(views) - 1, "componentType": types[array.dtype.char],
                          "count": len(array), "type": kind, **more})
        binary.extend(array.tobytes())
        return len(accessors) - 1

    vertices = triangles = 0
    for part in parts:
        primitives = []
        for number, name in enumerate(names):
            mine = [s for s in shapes if s.part == part and s.material == name and s.kept.any()]
            if not mine:
                continue
            position, normal, seen, uv, index, count = [], [], [], [], [], 0
            for s in mine:
                corner = s.t[s.kept].reshape(-1)
                place = np.rint(s.place.reshape(-1, 2) * 65535).astype(np.int64)
                key = np.concatenate([corner[:, None], place], 1)
                _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
                back = back.reshape(-1)
                order = np.argsort(first, kind="stable")
                rank = np.empty(len(order), int)
                rank[order] = np.arange(len(order))
                first = first[order]
                position.append(s.p[corner[first]] / 1000)
                normal.append(s.normal[corner[first]])
                seen.append(s.open[corner[first]])
                uv.append(place[first] / 65535)
                index.append(rank[back] + count)
                count += len(first)
            position = np.concatenate(position).astype(np.float32)
            seen = np.rint(np.concatenate(seen) * 65535).astype(np.uint16)
            index = np.concatenate(index)
            primitives.append({
                "attributes": {
                    "POSITION": add(position, "VEC3", 34962, min=position.min(0).tolist(), max=position.max(0).tolist()),
                    "NORMAL": add(np.concatenate(normal).astype(np.float32), "VEC3", 34962),
                    "COLOR_0": add(np.repeat(seen[:, None], 4, 1), "VEC4", 34962, normalized=True),
                    "TEXCOORD_0": add(np.concatenate(uv).astype(np.float32), "VEC2", 34962),
                },
                "indices": add(index.astype(np.uint16 if count < 65536 else np.uint32), "SCALAR", 34963),
                "material": number,
            })
            vertices += count
            triangles += len(index) // 3
        nodes.append({"mesh": len(meshes), "name": part})
        meshes.append({"name": part, "primitives": primitives})
    gltf = {
        "asset": {"version": "2.0", "generator": "Neu gear"},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes,
        "materials": [{"name": n, "pbrMetallicRoughness": {
            "baseColorFactor": [*map(float, c), 1], "metallicFactor": m, "roughnessFactor": r}} for n, (c, m, r) in materials.items()],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary)) +
                           struct.pack("<I4s", len(text), b"JSON") + text +
                           struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    print(f"{path}: {triangles} triangles, {vertices} vertices")
