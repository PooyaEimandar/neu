"""Paint the atlas of a model made of gear_shape's shapes. Runs in Blender.

The detailed model has no mesh. It is the shapes, whose rounded edges are in
their normals, and what is stamped on them: a Stamp is a drawing on a plane or
a drum given as a signed distance, a Seam or a Panel a drawing on a Curve. Each
can cut or raise the surface and colour it. paint() evaluates them at every
texel, five times for the slope and on two rings for what lies in a hollow, so
an edge is as sharp as a texel is and there are no rays that miss. Only the
occlusion of the last centimetres comes from rays, which Cycles casts.

Everything is in mm, colours are linear.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import gear_atlas as atlas
from gear_shape import TAU, Frame, box, rounded, unit


# --- Noise ----------------------------------------------------------------------

def hashed(x, y, z, seed):
    q = x * np.uint32(1597334677) ^ y * np.uint32(3812015801) ^ z * np.uint32(2798796415) ^ np.uint32(seed * 2246822519 & 0xffffffff)
    q = (q ^ (q >> np.uint32(16))) * np.uint32(0x7feb352d)
    q = (q ^ (q >> np.uint32(15))) * np.uint32(0x846ca68b)
    return ((q ^ (q >> np.uint32(16))) >> np.uint32(8)).astype(np.float32) * np.float32(1 / 16777216)


def noise(p, scale, seed=0):
    """Smooth noise from 0 to 1 with a knot every `scale` mm, one number or one
    for each axis."""
    q = np.asarray(p, np.float32) / np.asarray(scale, np.float32) + np.float32(1000.5)
    i = np.floor(q)
    f = q - i
    f = f * f * (3 - 2 * f)
    x, y, z = (i[:, k].astype(np.uint32) for k in range(3))
    one = np.uint32(1)
    out = 0
    for dz in (0, 1):
        wz = f[:, 2] if dz else 1 - f[:, 2]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            a = hashed(x, y + dy * one, z + dz * one, seed)
            b = hashed(x + one, y + dy * one, z + dz * one, seed)
            out = out + (a + (b - a) * f[:, 0]) * wy * wz
    return out


def layers(p, scale, seed=0, count=3):
    """Noise of `count` octaves, from 0 to 1 with its middle at 1/2."""
    out, weight, total = 0, 1.0, 0.0
    for k in range(count):
        out = out + weight * noise(p, np.asarray(scale, float) / 2 ** k, seed + 17 * k)
        total += weight
        weight *= 0.55
    return out / total


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# --- Drawings as distances ---------------------------------------------------------

def rect(w, h, r=0.0, at=(0, 0)):
    def sd(u, v):
        x, y = np.abs(u - at[0]) - w / 2 + r, np.abs(v - at[1]) - h / 2 + r
        return np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0) - r
    return sd


def ring(radius, half=None, at=(0, 0)):
    """A disc, or with `half` a ring of that half width."""
    def sd(u, v):
        d = np.hypot(u - at[0], v - at[1]) - radius
        return d if half is None else np.abs(d) - half
    return sd


def ngon(radius, sides=6, at=(0, 0), turn=0.0):
    """A regular polygon, `radius` to the middle of a side."""
    def sd(u, v):
        x, y = u - at[0], v - at[1]
        a = np.arctan2(y, x) + turn
        a = np.mod(a + math.pi / sides, TAU / sides) - math.pi / sides
        return np.hypot(x, y) * np.cos(a) - radius
    return sd


def lines(points, half, closed=False):
    """A stroke of half width `half` along points, or along several lists."""
    runs = points if np.ndim(points[0]) == 2 else [points]
    ends = []
    for run in runs:
        run = np.asarray(run, float)
        nxt = np.roll(run, -1, 0)
        ends += list(zip(run, nxt))[: len(run) - (not closed)]

    def sd(u, v):
        best = np.full(np.shape(u), 1e9)
        for a, b in ends:
            d = b - a
            x, y = u - a[0], v - a[1]
            t = np.clip((x * d[0] + y * d[1]) / max(d @ d, 1e-12), 0, 1)
            best = np.minimum(best, (x - t * d[0]) ** 2 + (y - t * d[1]) ** 2)
        return np.sqrt(best) - half
    return sd


# --- Lettering -------------------------------------------------------------------

# Strokes on a body one unit high, as an engraver's cutter runs them. A corner
# is round unless its stroke starts with "!".
STROKES = {
    "A": ("!0,0 .33,1 .66,0", "!.11,.32 .55,.32"),
    "B": ("!0,0 0,1", "0,1 .55,1 .55,.54 0,.54", "0,.54 .62,.54 .62,0 0,0"),
    "C": (".6,.74 .6,1 0,1 0,0 .6,0 .6,.26",),
    "D": ("!0,0 0,1", "0,1 .62,1 .62,0 0,0"),
    "E": ("!.56,1 0,1 0,0 .56,0", "!0,.52 .48,.52"),
    "F": ("!.56,1 0,1 0,0", "!0,.52 .48,.52"),
    "G": (".6,.76 .6,1 0,1 0,0 .6,0 .6,.46", "!.6,.46 .34,.46"),
    "H": ("!0,0 0,1", "!.62,0 .62,1", "!0,.52 .62,.52"),
    "I": ("!.0,0 .0,1",),
    "J": (".5,1 .5,0 0,0 0,.24",),
    "K": ("!0,0 0,1", "!.6,1 0,.42", "!.2,.6 .62,0"),
    "L": ("!0,1 0,0 .54,0",),
    "M": ("!0,0 0,1 .38,.36 .76,1 .76,0",),
    "N": ("!0,0 0,1 .62,0 .62,1",),
    "O": ("@0,0 0,1 .62,1 .62,0",),
    "P": ("!0,0 0,1", "0,1 .6,1 .6,.46 0,.46"),
    "Q": ("@0,0 0,1 .62,1 .62,0", "!.4,.22 .66,-.06"),
    "R": ("!0,0 0,1", "0,1 .6,1 .6,.48 0,.48", "!.3,.48 .62,0"),
    "S": (".58,.76 .58,1 0,1 0,.53 .6,.53 .6,0 0,0 0,.24",),
    "T": ("!0,1 .62,1", "!.31,1 .31,0"),
    "U": ("0,1 0,0 .62,0 .62,1",),
    "V": ("!0,1 .33,0 .66,1",),
    "W": ("!0,1 .22,0 .44,.7 .66,0 .88,1",),
    "X": ("!0,0 .62,1", "!0,1 .62,0"),
    "Y": ("!0,1 .32,.48 .64,1", "!.32,.48 .32,0"),
    "Z": ("!0,1 .6,1 0,0 .6,0",),
    "0": ("@0,0 0,1 .6,1 .6,0",),
    "1": ("!.0,.76 .26,1 .26,0",),
    "2": ("0,.74 0,1 .58,1 .58,.58 0,0", "!0,0 .6,0"),
    "3": ("0,.8 0,1 .56,1 .56,.54 .2,.54", ".2,.54 .6,.54 .6,0 0,0 0,.2"),
    "4": ("!.46,0 .46,1 0,.28 .64,.28",),
    "5": ("!.56,1 .04,1 .02,.56", ".02,.56 .6,.58 .6,0 0,0 0,.2"),
    "6": (".54,1 0,.9 0,0 .6,0 .6,.56 0,.56",),
    "7": ("!0,1 .6,1 .2,0",),
    "8": ("@.03,.54 .03,1 .57,1 .57,.54", "@0,0 0,.54 .6,.54 .6,0"),
    "9": (".06,0 .6,.1 .6,1 0,1 0,.44 .6,.44",),
    "-": ("!.04,.5 .42,.5",), ".": ("!.02,.02 .03,.02",), "/": ("!0,-.08 .46,1.08",), "+": ("!0,.5 .56,.5", "!.28,.78 .28,.22"),
    ">": ("!0,.86 .5,.5 0,.14",), "<": ("!.5,.86 0,.5 .5,.14",), "|": ("!0,0 0,1",), "x": ("!0,.1 .44,.56", "!0,.56 .44,.1"),
}


def glyph(c):
    out = []
    for stroke in STROKES[c]:
        closed, sharp = stroke[0] == "@", stroke[0] == "!"
        p = np.array([[float(x) for x in q.split(",")] for q in stroke.lstrip("@!").split()])
        if not sharp and closed:
            p = rounded(p, 0.24, 5)
            p = np.concatenate([p, p[:1]])
        elif not sharp:
            inner = rounded(p, [0] + [0.24] * (len(p) - 2) + [0], 5)
            p = inner
        out.append(p)
    return out


def text(string, frame, u, v, height, ink=None, depth=0.18, weight=0.13, align=0.5, space=0.24, wall=0.16, **more):
    """Lettering whose lower edge lies at v. `align` is 0 for a text that starts
    at u, 1 for one that ends there."""
    glyphs = [(None, 0.34) if c == " " else (g := glyph(c), max(p[:, 0].max() for p in g)) for c in string]
    wide = sum(w for _, w in glyphs) + space * (len(glyphs) - 1)
    x, out = u - align * wide * height, []
    half = weight * height / 2
    for g, w in glyphs:
        if g:
            out.append(Stamp(frame.moved(x, v) if isinstance(frame, Frame) else Shift(frame, x, v),
                             (-half, -0.1 * height - half, w * height + half, 1.1 * height + half),
                             lines([p * height for p in g], half), depth, wall, ink, **more))
        x += (w + space) * height
    return out


class Shift:
    """A drum whose drawing starts elsewhere."""

    def __init__(self, drum, u, v):
        self.drum, self.du, self.dv = drum, u, v

    def to(self, p):
        u, v, w = self.drum.to(p)
        return u - self.du, v - self.dv, w

    def normal(self, p):
        return self.drum.normal(p)


# --- Stamps ------------------------------------------------------------------------

class Ink:
    """A colour that fills a drawing."""

    def __init__(self, color, rough, metal=0.0, amount=1.0, worn=0.0, grow=0.0, ragged=0.0):
        self.color, self.rough, self.metal, self.amount = np.asarray(color, float), rough, metal, amount
        # How much of it has come off, how far it runs over the edge of the
        # drawing, and how uneven that edge is.
        self.worn, self.grow, self.ragged = worn, grow, ragged


class Stamp:
    """A drawing `sd` inside `box` (u0, v0, u1, v1) of a frame that cuts `depth`
    mm into the surface, or raises it if that is negative, with a slope `wall`
    mm wide, or has a `height` of its own in mm. It reaches surfaces from
    `deep[0]` to `deep[1]` mm off its plane that look within `facing` its way."""

    def __init__(self, frame, box, sd=None, depth=0.0, wall=0.3, ink=None, height=None, deep=(-3.0, 3.0), facing=0.6, dirt=1.0):
        self.frame, self.box, self.sd, self.depth, self.wall = frame, box, sd, depth, wall
        self.ink, self.shape, self.deep, self.facing, self.dirt = ink, height, deep, facing, dirt

    def where(self, p, n):
        """The points it can touch."""
        u, v, w = self.frame.to(p)
        k = 1.5
        out = self.frame.normal(p) if not isinstance(self.frame, Frame) else self.frame.n
        hit = ((u > self.box[0] - k) & (u < self.box[2] + k) & (v > self.box[1] - k) & (v < self.box[3] + k) &
               (w > self.deep[0]) & (w < self.deep[1]) & ((n * out).sum(1) > self.facing))
        return np.flatnonzero(hit)

    def height(self, p):
        u, v, _ = self.frame.to(p)
        if self.shape:
            return self.shape(u, v)
        if not self.depth:
            return np.zeros(len(p))
        return -self.depth * ramp(0, self.wall, -self.sd(u, v))

    def color(self, t, at):
        if self.ink is None or self.sd is None:
            return
        u, v, _ = self.frame.to(t.pos[at])
        ink = self.ink
        d = self.sd(u, v) - ink.grow
        if ink.ragged:
            d = d + ink.ragged * (layers(t.pos[at], 1.4, 91, 2) - 0.5)
        k = ink.amount * (1 - ramp(-0.5 * t.px, 0.5 * t.px, d))
        if ink.worn:
            k = k * (1 - ramp(1 - ink.worn - 0.12, 1 - ink.worn + 0.12, layers(t.pos[at], 5.0, 92, 3)))
        t.blend(k, ink.color, ink.rough, ink.metal, at)


def groove(points, frame, width=0.8, depth=0.4, closed=False, ink=None, **more):
    p = np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in (points if np.ndim(points[0]) == 2 else [points])])
    low, high = p.min(0) - width, p.max(0) + width
    return Stamp(frame, (*low, *high), lines(points, width / 2, closed), depth, width * 0.45, ink, **more)


DARK = (0.010, 0.010, 0.010)
STEEL = (0.075, 0.077, 0.072)
BRIGHT = (0.52, 0.51, 0.49)


def screw(frame, u, v, r=3.0, kind="hex", sunk=0.35, turn=0.3, color=STEEL, rough=0.42):
    """The head of a screw in its counterbore, some way down it."""
    f = frame.moved(u, v)
    b = r * 1.25
    out = [Stamp(f, (-b, -b, b, b), ring(r * 1.13), r * 0.24, 0.25, Ink(DARK, 0.8, amount=0.75)),
           Stamp(f, (-b, -b, b, b), ring(r), -r * (0.24 - 0.12 * sunk), r * 0.22, Ink(color, rough)),
           Stamp(f, (-b, -b, b, b), ring(r * 0.94, r * 0.045), 0, ink=Ink(BRIGHT, 0.30, 1.0, 0.7, worn=0.45))]
    if kind == "hex":
        out += [Stamp(f, (-b, -b, b, b), ngon(r * 0.50, 6, turn=turn), r * 0.42, r * 0.10, Ink(DARK, 0.7, amount=0.85)),
                Stamp(f, (-b, -b, b, b), lambda x, y: np.abs(ngon(r * 0.50, 6, turn=turn)(x, y) - r * 0.05) - r * 0.035, 0,
                      ink=Ink(BRIGHT, 0.32, 1.0, 0.6, worn=0.4))]
    elif kind == "slot":
        g = f.turned(turn)
        out += [Stamp(g, (-b, -b, b, b), rect(1.7 * r, 0.34 * r), r * 0.36, r * 0.08, Ink(DARK, 0.7, amount=0.85))]
    elif kind == "star":
        def sd(x, y):
            a = np.arctan2(y, x) + turn
            return np.hypot(x, y) - r * (0.47 + 0.10 * np.cos(6 * a))
        out += [Stamp(f, (-b, -b, b, b), sd, r * 0.42, r * 0.12, Ink(DARK, 0.7, amount=0.85))]
    return out


def pin(frame, u, v, r=2.5, proud=0.3, color=STEEL, rough=0.45, dimple=True):
    f = frame.moved(u, v)
    b = r * 1.3
    out = [Stamp(f, (-b, -b, b, b), ring(r * 1.1), 0.45, 0.2, Ink(DARK, 0.8, amount=0.7)),
           Stamp(f, (-b, -b, b, b), ring(r), -0.45 - proud, r * 0.3, Ink(color, rough))]
    if dimple:
        out.append(Stamp(f, (-b, -b, b, b), ring(r * 0.42), 0.35, r * 0.3, Ink(BRIGHT, 0.3, 1.0, 0.35, worn=0.4)))
    return out


def ribs(frame, box, pitch, depth, along="v", share=0.55, ink=None):
    """Parallel grooves inside a box, across `along`."""
    u0, v0, u1, v1 = box

    def height(u, v):
        x = v if along == "v" else u
        a, b = (v0, v1) if along == "v" else (u0, u1)
        n = max(1, round((b - a) / pitch))
        q = (x - a) / (b - a) * n
        d = np.abs(q - np.floor(q) - 0.5) * (b - a) / n
        cut = 1 - ramp(share * pitch / 2 - 0.3 * share * pitch, share * pitch / 2, d)
        edge = np.minimum(np.minimum(u - u0, u1 - u), np.minimum(v - v0, v1 - v))
        return -depth * cut * ramp(0, 0.6, edge)
    return Stamp(frame, box, None, height=height, ink=ink)


def knurl(frame, box, pitch=1.6, depth=0.35, angle=0.52, border=0.6):
    """Two sets of cuts that cross and leave points."""
    u0, v0, u1, v1 = box

    def height(u, v):
        c, s = math.cos(angle), math.sin(angle)
        h = 0
        for w in (u * s + v * c, u * s - v * c):
            q = w / pitch
            h = h + np.abs(q - np.floor(q) - 0.5) * 2
        edge = np.minimum(np.minimum(u - u0, u1 - u), np.minimum(v - v0, v1 - v))
        return -depth * np.clip(h - 0.35, 0, 1.4) * ramp(0, border, edge)
    return Stamp(frame, box, None, height=height, deep=(-4, 4), facing=0.5)


def scratches(frame, box, count, seed, angle=0.0, spread=0.35, length=(6, 30), width=0.10, amount=0.55, color=(0.30, 0.30, 0.30),
              rough=0.34, metal=0.0, depth=0.03):
    """A few that one can count, most of them one way."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        a = angle + r.normal() * spread
        n = r.uniform(*length) / 2
        c = r.uniform(box[0], box[2]), r.uniform(box[1], box[3])
        bend = r.normal() * 0.08 * n
        d = np.array([math.cos(a), math.sin(a)])
        m = np.array([-d[1], d[0]])
        p = [np.array(c) + d * n * k + m * bend * (1 - k * k) for k in (-1, -0.3, 0.4, 1)]
        q = np.array(p)
        out.append(Stamp(frame, (*(q.min(0) - 0.5), *(q.max(0) + 0.5)), lines(p, width * r.uniform(0.5, 1.3) / 2), depth, 0.08,
                         Ink(color, rough, metal, amount * r.uniform(0.4, 1.0), worn=0.35), dirt=0))
    return out


# --- Drawings on curves ----------------------------------------------------------------

def turned(angle, zero):
    return np.mod(angle - zero + math.pi, TAU) - math.pi


class Seam:
    """A seam on a Curve: along it at an angle, around it at a place, or through
    a list of (angle, place). `ends` bounds the other coordinate."""

    def __init__(self, angle=None, place=None, path=None, ends=None, groove=0.45, width=0.9, stitch=(1,), off=2.2, pitch=3.3,
                 thread=(0.20, 0.17, 0.12), lift=0.0, dark=0.45):
        self.angle, self.at, self.path, self.ends = angle, place, path, ends
        self.cut, self.width, self.stitch, self.off, self.pitch = groove, width, stitch, off, pitch
        self.thread, self.lift, self.dark = thread, lift, dark

    def field(self, angle, place, curve):
        """The distance across the seam and the way along it."""
        r = curve.girth_of(place)
        if self.path is not None:
            best, run, start = np.full(len(angle), 1e9), np.zeros(len(angle)), 0.0
            for (a0, s0), (a1, s1) in zip(self.path, self.path[1:]):
                x, y = turned(angle, a0) * r, (place - s0) * curve.length
                d = np.array([(a1 - a0) * float(curve.girth_of(np.array([(s0 + s1) / 2]))[0]), (s1 - s0) * curve.length])
                n = math.hypot(*d)
                d = d / n
                t = np.clip(x * d[0] + y * d[1], 0, n)
                ex, ey = x - t * d[0], y - t * d[1]
                e = np.hypot(ex, ey)
                near = e < np.abs(best)
                best = np.where(near, np.where(x * d[1] - y * d[0] < 0, -e, e), best)
                run = np.where(near, start + t, run)
                start += n
            return best, run
        if self.at is not None:
            d, run = (place - self.at) * curve.length, turned(angle, 0) * r
            other = turned(angle, 0)
        else:
            d, run = turned(angle, self.angle) * r, place * curve.length
            other = place
        if self.ends:
            d = np.where((other < self.ends[0]) | (other > self.ends[1]), 1e9, d)
        return d, run

    def threads(self, d, run):
        k = np.zeros(len(d))
        q = run / self.pitch
        q = np.abs(q - np.floor(q) - 0.5) * self.pitch
        for side in self.stitch:
            x, y = np.abs(d - side * self.off), np.maximum(q - 0.36 * self.pitch + 0.35, 0)
            k = np.maximum(k, 1 - ramp(0.22, 0.5, np.hypot(x, y)))
        return k

    def height(self, angle, place, curve):
        d, run = self.field(angle, place, curve)
        near = np.flatnonzero(np.abs(d) < self.off + 4)
        out = np.zeros(len(d))
        if len(near):
            d, run = d[near], run[near]
            h = -self.cut * np.exp(-(d / self.width) ** 2)
            for side in self.stitch:
                # The thread pulls the skin down around itself.
                h -= 0.22 * np.exp(-((d - side * self.off) / 0.9) ** 2)
            out[near] = h + 0.42 * self.threads(d, run)
        return out

    def color(self, t):
        d, run = self.field(t.angle, t.place, t.curve)
        t.shade(1 - self.dark * np.exp(-(d / (0.8 * self.width)) ** 2))
        if self.stitch:
            t.blend(self.threads(d, run), np.asarray(self.thread) * (0.8 + 0.4 * t.noise(9, 71))[:, None], 0.75, 0.0)


class Panel:
    """A piece that is sewn or moulded onto a Curve: `size` in mm around and
    along, `lift` mm high with a soft rim `rim` mm wide. `ribs` cuts it across
    into so many bars."""

    def __init__(self, angle, place, size, lift=1.6, rim=2.2, corner=5.0, ribs=0, gap=2.4, color=None, rough=0.6, stitch=True,
                 thread=(0.16, 0.14, 0.11), turn=0.0, crown=0.35):
        self.angle, self.at, self.size, self.lift, self.rim, self.corner = angle, place, size, lift, rim, corner
        self.ribs, self.gap, self.tint, self.rough, self.stitch, self.thread = ribs, gap, color, rough, stitch, thread
        self.turn, self.crown = turn, crown

    def local(self, angle, place, curve):
        x = turned(angle, self.angle) * curve.girth_of(place)
        y = (place - self.at) * curve.length
        c, s = math.cos(self.turn), math.sin(self.turn)
        return c * x + s * y, c * y - s * x

    def field(self, angle, place, curve):
        x, y = self.local(angle, place, curve)
        return rect(*self.size, self.corner)(x, y), x, y

    def height(self, angle, place, curve):
        d, x, y = self.field(angle, place, curve)
        out = np.zeros(len(d))
        near = np.flatnonzero(d < 0)
        if len(near):
            d, x, y = d[near], x[near], y[near]
            h = np.sqrt(np.clip(1 - (1 - np.clip(-d / self.rim, 0, 1)) ** 2, 0, 1))
            bulge = 1 - self.crown * ((2 * x / self.size[0]) ** 2 + (2 * y / self.size[1]) ** 2) / 2
            if self.ribs:
                q = (y / self.size[1] + 0.5) * self.ribs
                e = np.abs(q - np.rint(q)) * self.size[1] / self.ribs
                e = np.where((np.rint(q) < 1) | (np.rint(q) > self.ribs - 1), 1e9, e)
                h = h * (1 - 0.45 * (1 - ramp(0.12 * self.gap, 0.8 * self.gap, e)))
            out[near] = self.lift * h * bulge
        return out

    def fine_height(self, angle, place, curve):
        d, x, y = self.field(angle, place, curve)
        h = -0.35 * np.exp(-((d - 0.3) / 0.5) ** 2)
        if self.stitch:
            h = h + 0.36 * self.threads(d, x, y) - 0.2 * np.exp(-((d + 2.4) / 0.8) ** 2)
        return h

    def threads(self, d, x, y):
        w, h = self.size[0] / 2, self.size[1] / 2
        # The way around the rim: along the nearer side.
        run = np.where(np.abs(x) / w > np.abs(y) / h, y, x)
        q = run / 3.1
        q = np.abs(q - np.floor(q) - 0.5) * 3.1
        return 1 - ramp(0.2, 0.46, np.hypot(d + 2.4, np.maximum(q - 0.8, 0)))

    def color(self, t):
        d, x, y = self.field(t.angle, t.place, t.curve)
        k = 1 - ramp(-0.3, 0.3, d)
        if self.tint is not None:
            t.blend(k, np.asarray(self.tint) * (0.88 + 0.24 * t.noise(7, 72))[:, None], self.rough, 0.0)
        t.shade(1 - 0.5 * np.exp(-((d - 0.4) / 0.7) ** 2))
        if self.stitch:
            t.blend(self.threads(d, x, y), self.thread, 0.75, 0.0)


# --- Texels -----------------------------------------------------------------------------

class Texels:
    """Some texels of one shape, and the paint on them."""

    def __init__(self, shape, tri, bary, px, occlusion):
        s, k = shape, np.flatnonzero(shape.kept)[tri]
        self.shape, self.px, self.occlusion = s, px, occlusion
        corner = s.t[k]
        self.pos = np.einsum("ij,ijk->ik", bary, s.p[corner])
        self.smooth = unit(np.einsum("ij,ijk->ik", bary, s.normal[corner]))
        e, f = s.p[corner[:, 1]] - s.p[corner[:, 0]], s.p[corner[:, 2]] - s.p[corner[:, 0]]
        c = s.uv[k]
        du, dv = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
        # What a millimetre in the chart is in space.
        self.a = (e * dv[:, 1:] - f * du[:, 1:]) / det
        self.b = (f * du[:, :1] - e * dv[:, :1]) / det
        self.chart = s.chart[k]
        self.curve = s.surface
        n = len(self.pos)
        self.base, self.rough, self.metal = np.zeros((n, 3)), np.full(n, 0.6), np.zeros(n)
        if self.curve is not None:
            q = np.einsum("ij,ijk->ik", bary, s.param[k])
            self.angle, self.place = q[:, 0], q[:, 1]
            self.normal = self.curve.normal(self.angle, self.place)
            self.touched = None
            r = self.curve.girth_of(self.place)
            self.radius = r
            self.edge = np.full(n, 1e3)
        else:
            self.normal = self.smooth
            self.touched = [(stamp, at) for stamp in s.stamps if len(at := stamp.where(self.pos, self.smooth))]
            # A chamfer stands for a round: its middle is the edge.
            d, wide = near_edges(self.pos, s.edges), s.round[k]
            self.edge = np.where(wide > 0, 0.4 * np.maximum(wide / 2 - d, 0), d + 0.35)
        self.relief()

    def noise(self, scale, seed=0):
        return noise(self.pos, scale, seed + self.shape.traits.get("seed", 0))

    def layers(self, scale, seed=0, count=3):
        return layers(self.pos, scale, seed + self.shape.traits.get("seed", 0), count)

    def height(self, da=0.0, db=0.0):
        """What the stamps make of the surface, `da`, `db` mm away in the chart."""
        if self.curve is not None:
            angle, place = self.angle + da / self.radius, np.clip(self.place + db / self.curve.length, 0, 1)
            return sum((f(angle, place, self.curve) for f in self.curve.fine), np.zeros(len(self.pos)))
        out = np.zeros(len(self.pos))
        for stamp, at in self.touched:
            out[at] += stamp.height(self.pos[at] + da * self.a[at] + db * self.b[at])
        return out

    def relief(self):
        n = len(self.pos)
        self.hollow, self.crest = np.zeros(n), np.zeros(n)
        if self.touched == [] or (self.curve is not None and not self.curve.fine):
            return
        e = 0.6 * self.px
        sa = (self.height(e, 0) - self.height(-e, 0)) / (2 * e)
        sb = (self.height(0, e) - self.height(0, -e)) / (2 * e)
        here = self.height()
        self.normal = unit(self.normal - sa[:, None] * self.a - sb[:, None] * self.b)
        # What stands higher around a point hides the light from it.
        for r, share in ((max(0.7, 1.5 * self.px), 0.55), (2.2, 0.45)):
            for k in range(6):
                c, s = math.cos(k * TAU / 6 + r), math.sin(k * TAU / 6 + r)
                d = (self.height(r * c, r * s) - here) / r
                self.hollow += share / 6 * np.clip(d, 0, 1.5)
                self.crest += share / 6 * np.clip(-d, 0, 1.5)

    def blend(self, k, color, rough, metal, at=slice(None)):
        k = np.clip(k, 0, 1)
        color = np.asarray(color)
        self.base[at] += (color - self.base[at]) * np.asarray(k)[:, None]
        self.rough[at] += (rough - self.rough[at]) * k
        self.metal[at] += (metal - self.metal[at]) * k

    def shade(self, k):
        self.base *= np.asarray(k)[:, None] if np.ndim(k) else k


def near_edges(p, edges, limit=6.0):
    """The distance to the nearest edge, up to `limit`."""
    out = np.full(len(p), limit, np.float32)
    if not len(edges):
        return out
    low, high = p.min(0) - limit, p.max(0) + limit
    edges = edges[((edges.max(1) > low) & (edges.min(1) < high)).all(1)].astype(np.float32)
    p = p.astype(np.float32)
    for part in np.array_split(np.arange(len(p)), len(p) // 4096 + 1):
        q = p[part]
        near = ((edges.max(1) > q.min(0) - limit) & (edges.min(1) < q.max(0) + limit)).all(1)
        a, d = edges[near, 0], edges[near, 1] - edges[near, 0]
        for some in np.array_split(np.arange(len(a)), len(a) // 64 + 1):
            if not len(some):
                continue
            w = q[:, None] - a[some][None]
            t = np.clip((w * d[some]).sum(2) / (d[some] ** 2).sum(1), 0, 1)
            e = w - t[..., None] * d[some]
            out[part] = np.minimum(out[part], np.sqrt((e * e).sum(2)).min(1))
    return out


# --- Finishes -----------------------------------------------------------------------------

DUST = np.array([0.30, 0.27, 0.22])
GRIME = np.array([0.020, 0.018, 0.015])
SOOT = np.array([0.012, 0.012, 0.012])
OIL = np.array([0.020, 0.017, 0.012])


def value(trait, t, default=0.0):
    """A trait is a number or a function of the texels."""
    return trait(t) if callable(trait) else default if trait is None else trait


def coat(color, rough, metal=0.0, bare=(0.78, 0.79, 0.80), bare_rough=0.32, width=0.7, wear=0.4, tone=0.12, halo=0.5, dirt=0.75,
         dust=0.25, brush=None, second=None):
    """Hard finishes: anodising, phosphate, paint, plastic, rubber, metal.
    `bare` is what shows at a worn edge `width` mm wide, on a share `wear` of
    the edges. `brush` stretches a fine streak along an axis. `second` is a
    layer between the coat and the metal, for a paint."""
    color, bare = np.asarray(color, float), np.asarray(bare, float)

    def finish(t):
        more = t.shape.traits
        c = np.asarray(more.get("color", color), float)
        slow, fine = t.layers(70, 1, 2), t.layers(6, 2, 2)
        t.base[:] = c * (1 + 2 * tone * (slow - 0.5) + 0.7 * tone * (fine - 0.5))[:, None]
        t.rough[:] = more.get("rough", rough) + 0.13 * (t.layers(38, 3, 2) - 0.5) + 0.07 * (fine - 0.5)
        t.metal[:] = metal
        if brush:
            streak = noise(t.pos, brush, 5)
            t.base *= (1 + 0.10 * (streak - 0.5))[:, None]
            t.rough += 0.10 * (streak - 0.5)
        edge = t.edge
        # Next to an edge the coat is thin and rubbed smooth.
        rim = halo * np.exp(-(edge / 1.7) ** 2) * (0.4 + 1.2 * t.noise(14, 7))
        t.base *= (1 + 0.55 * rim)[:, None]
        t.rough -= 0.10 * rim
        touch = np.broadcast_to(value(more.get("touch"), t), len(edge))
        t.rough -= 0.17 * touch * (0.7 + 0.6 * fine)
        t.base *= (1 - 0.12 * touch)[:, None]
        for stamp, at in t.touched or []:
            stamp.color(t, at)
        # The stamps' own edges wear as well.
        amount = np.clip(wear * value(more.get("wear"), t, 1.0), 0, 1.4)
        patch = ramp(0.80 - 0.62 * amount, 0.90 - 0.62 * amount, 0.72 * t.layers(26, 11, 2) + 0.28 * t.noise(4, 12))
        reach = width * (0.15 + 1.7 * t.layers(2.6, 13, 2)) * (0.4 + 0.6 * patch)
        soft = max(0.5 * t.px, 0.12)
        worn = (1 - ramp(reach - soft, reach + soft, edge)) * patch
        worn = np.maximum(worn, ramp(0.35, 0.8, t.crest) * patch * more.get("crests", 0.6))
        if second is not None:
            ring = (1 - ramp(reach * 1.8, reach * 1.8 + soft, edge)) * patch
            t.blend(ring, second, 0.6, 0.0)
        t.blend(worn, bare * (0.75 + 0.5 * fine)[:, None], bare_rough, more.get("bare_metal", 1.0) if bare.mean() > 0.3 else 0.0)
        soil(t, dirt, dust)

    return finish


def soil(t, dirt, dust):
    """What settles, is spilled or is burnt on."""
    more = t.shape.traits
    n = t.layers(11, 21, 3)
    deep = np.clip(1.5 * t.hollow, 0, 1) + 0.8 * ramp(0.72, 0.30, t.occlusion) * (0.5 + n)
    k = dirt * np.clip(deep, 0, 1) * (0.55 + 0.6 * n)
    t.blend(np.clip(k, 0, 0.92), GRIME, 0.82, 0.0)
    oil = value(more.get("oil"), t)
    if np.ndim(oil) or oil:
        k = np.clip(oil * (0.4 + 1.1 * n), 0, 0.8)
        t.blend(k * 0.8, OIL, 0.27, 0.0)
    amount = np.broadcast_to(value(more.get("dust"), t, 1.0), len(n)) * dust
    if amount.any():
        veil = 0.35 + 0.5 * t.layers(45, 22, 2) + 0.5 * (t.noise(1.3, 23) - 0.5)
        lies = ramp(0.25, 0.95, t.normal[:, 1]) * veil * (0.35 + 1.1 * ramp(0.95, 0.55, t.occlusion))
        lies = lies + 0.45 * np.clip(t.hollow, 0, 1) * ramp(-0.2, 0.6, t.normal[:, 1]) * n
        t.blend(np.clip(amount * lies, 0, 0.45), DUST, 0.90, 0.0)
    soot = value(more.get("soot"), t)
    if np.ndim(soot) or soot:
        t.blend(np.clip(soot * (0.55 + 0.8 * n), 0, 0.93), SOOT, 0.86, 0.0)


def cloth(color, rough, folds=0.5, ripstop=0.0, dirt=0.3, dust=0.5, fade=0.35):
    """Woven stuff. The threads are the business of the grain."""
    color = np.asarray(color, float)

    def finish(t):
        more = t.shape.traits
        slow = t.layers(55, 1, 3)
        t.base[:] = np.asarray(more.get("color", color)) * (0.82 + 0.36 * slow)[:, None]
        t.rough[:] = more.get("rough", rough) + 0.06 * (t.noise(20, 3) - 0.5)
        if t.curve is not None:
            rise = t.curve.swell(t.angle, t.place)
            # Folds fade on their crests and keep the dirt in between.
            t.base *= (1 + folds * np.clip(rise, -1, 1) * np.where(rise > 0, fade, 0.55))[:, None]
            if ripstop:
                u, v = t.angle * t.radius, t.place * t.curve.length
                line = 0
                for x in (u, v):
                    q = x / 6.0
                    line = np.maximum(line, 1 - ramp(0.10, 0.45, np.abs(q - np.rint(q)) * 6.0))
                t.base *= (1 + ripstop * line)[:, None]
            for part in t.curve.sewn:
                part.color(t)
        for stamp, at in t.touched or []:
            stamp.color(t, at)
        t.shade(1 - 0.5 * np.clip(t.hollow, 0, 1))
        soil(t, dirt, dust)

    return finish


def hide(color, rough, dirt=0.35, dust=0.15):
    """Goatskin: creases where it bends, a shine where it holds on."""
    color = np.asarray(color, float)

    def finish(t):
        more = t.shape.traits
        slow, fine = t.layers(26, 1, 3), t.layers(4.5, 2, 2)
        t.base[:] = np.asarray(more.get("color", color)) * (0.72 + 0.44 * slow + 0.12 * fine)[:, None]
        t.rough[:] = more.get("rough", rough) + 0.14 * (slow - 0.5)
        if t.curve is not None:
            rise = t.curve.swell(t.angle, t.place)
            t.base *= (1 + np.where(rise > 0, 0.22, 0.45) * np.clip(rise, -1, 1))[:, None]
            for part in t.curve.sewn:
                part.color(t)
        t.shade(1 - 0.65 * np.clip(t.hollow, 0, 1))
        t.shade(1 + 0.22 * np.clip(t.crest, 0, 1))
        rub = np.broadcast_to(value(more.get("rub"), t), len(slow))
        t.rough -= 0.22 * rub * (0.6 + 0.8 * fine)
        t.base *= (1 - 0.22 * rub)[:, None]
        soil(t, dirt, dust)

    return finish


# --- The bake -----------------------------------------------------------------------------

def paint(shapes, looks, size, occlusion, workers=8, chunk=120000):
    """The maps of all shapes: where there is a chart, and colour, roughness,
    normal X and Y, occlusion, metal in nine less one channels."""
    corners = np.concatenate([s.place for s in shapes]).reshape(-1, 2)
    owner = np.concatenate([np.full(len(s.place), i) for i, s in enumerate(shapes)])
    first = np.concatenate([[0], np.cumsum([len(s.place) for s in shapes])])
    tris = np.arange(len(corners)).reshape(-1, 3)
    ids = atlas.raster(corners, tris, size)
    known = ids >= 0
    where = np.flatnonzero(known.reshape(-1))
    which = ids.reshape(-1)[where]
    order = np.argsort(owner[which], kind="stable")
    where, which = where[order], which[order]
    ends = np.searchsorted(owner[which], np.arange(len(shapes) + 1))
    maps = np.zeros((size * size, 8), np.float32)
    maps[:, 3], maps[:, 6] = 0.6, 1.0
    light = occlusion.reshape(-1)
    jobs = [(i, a, min(a + chunk, ends[i + 1])) for i in range(len(shapes)) for a in range(ends[i], ends[i + 1], chunk)]

    def work(job):
        i, a, b = job
        s = shapes[i]
        at, tri = where[a:b], which[a:b]
        c = corners.reshape(-1, 3, 2)[tri] * size - 0.5
        q = np.stack([at % size, at // size], 1) - c[:, 0]
        e, f = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        x = (q[:, 0] * f[:, 1] - q[:, 1] * f[:, 0]) / det
        y = (e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0]) / det
        bary = np.stack([1 - x - y, x, y], 1)
        local = tri - first[i]
        flat = atlas.areas(s.place.reshape(-1, 2), np.arange(3 * len(s.place)).reshape(-1, 3))
        solid = s.area[s.kept]
        used = np.unique(local)
        px = math.sqrt(solid[used].sum() / max(flat[used].sum(), 1e-15)) / size
        # What lies deep behind a window still has to be seen.
        t = Texels(s, local, bary, px, light[at] ** s.traits.get("open", 1.0))
        looks[s.look](t)
        p = s.p[s.t[s.kept]].reshape(-1, 3)
        xy = atlas.encode_normals(p, s.place.reshape(-1, 2), np.arange(len(p)).reshape(-1, 3), local, t.smooth, t.normal)
        ao = np.clip(t.occlusion, 0, 1) / (1 + 1.1 * t.hollow)
        maps[at] = np.concatenate([np.clip(t.base, 0.004, 1), np.clip(t.rough, 0.14, 0.96)[:, None], xy,
                                   np.clip(ao, 0.05, 1)[:, None], np.clip(t.metal, 0, 1)[:, None]], 1)

    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(work, jobs):
            pass
    return known, maps.reshape(size, size, 8)


def occlude(shapes, groups, size, reach=25.0, samples=64):
    """How much of the sky over each texel is free within `reach` mm, counting
    the parts of the same group alone: Cycles, on the processor, whose result is
    the same each time."""
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.seed = 7
    scene.cycles.use_denoising = False
    material = bpy.data.materials.new("occlusion")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    node = nodes.new("ShaderNodeAmbientOcclusion")
    node.samples = 1
    node.inputs["Distance"].default_value = reach / 1000
    emit, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    links.new(node.outputs["AO"], emit.inputs["Color"])
    links.new(emit.outputs[0], out.inputs["Surface"])
    image = bpy.data.images.new("occlusion", size, size, float_buffer=True, is_data=True)
    image.generated_color = (1, 1, 1, 1)
    target = nodes.new("ShaderNodeTexImage")
    target.image = image
    nodes.active = target
    # One object for all groups, each far away from the next.
    points, normals, uv = [], [], []
    for number, g in enumerate(groups):
        for s in shapes:
            if s.part in g and s.kept.any() and s.material != "Glass":
                corner = s.t[s.kept].reshape(-1)
                points.append(s.p[corner] / 1000 + (0, 4 * number, 0))
                normals.append(s.normal[corner])
                uv.append(s.place.reshape(-1, 2))
    points, normals, uv = np.concatenate(points), np.concatenate(normals), np.concatenate(uv)
    mesh = bpy.data.meshes.new("occlusion")
    mesh.from_pydata(points.tolist(), [], np.arange(len(points)).reshape(-1, 3).tolist())
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).reshape(-1))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.normals_split_custom_set(normals.tolist())
    mesh.materials.append(material)
    thing = bpy.data.objects.new("occlusion", mesh)
    bpy.context.collection.objects.link(thing)
    bpy.context.view_layer.objects.active = thing
    thing.select_set(True)
    bpy.ops.object.bake(type="EMIT", margin=2, use_clear=True)
    flat = np.empty(size * size * 4, np.float32)
    image.pixels.foreach_get(flat)
    bpy.data.objects.remove(thing)
    return flat.reshape(size, size, 4)[..., 0].copy()
