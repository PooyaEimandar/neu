"""The materials of the box kit: paint, chips, rust, dirt and prints, laid over
the geometry that Blender saw. Numpy, and Blender only to read the photos.

finish() works on the fine grid of one face, two points to a texel. What wears
off, what stays dirty and where rust runs follows the shapes: edges that stand
out lose their paint, hollows and corners keep their dirt, and stains begin at
rivets and seams. The look of each layer comes from the scans.
"""

import math
import struct
import zlib

import numpy as np

import boxes_shapes as shapes
from boxes_shapes import (BLACK, BLADE, CAST, GALV, GLASS, GRIT, LENS, PAINT, PLASTIC, PLATE, RED, RUBBER, VOID, WELD, ZINC,
                          letters, segment, smooth)

# What a texel of plain paint holds. The shader divides by it. It is near the
# reflectance of the arena's paints, so that the filtered texel between paint
# and a dark or bright part is between the two: at .50 it would shine.
PAINT_LEVEL = 0.125
# Linear colour, roughness, share of paint, share of metal, for each class.
CLASSES = {
    PAINT: ((PAINT_LEVEL,) * 3, 0.43, 1.0, 0.0),
    BLACK: ((0.027, 0.028, 0.031), 0.46, 0.0, 0.0),
    ZINC: ((0.315, 0.308, 0.294), 0.40, 0.0, 0.86),
    CAST: ((0.125, 0.119, 0.112), 0.58, 0.0, 0.62),
    RUBBER: ((0.018, 0.018, 0.0195), 0.84, 0.0, 0.0),
    PLATE: ((0.40, 0.396, 0.385), 0.36, 0.0, 0.55),
    GRIT: ((0.066, 0.066, 0.066), 0.88, 0.62, 0.0),
    GLASS: ((0.012, 0.014, 0.017), 0.18, 0.0, 0.0),
    PLASTIC: ((0.36, 0.35, 0.315), 0.42, 0.0, 0.0),
    VOID: ((0.006, 0.006, 0.0065), 0.9, 0.0, 0.0),
    GALV: ((0.20, 0.204, 0.208), 0.50, 0.0, 0.70),
    LENS: ((0.20, 0.203, 0.195), 0.30, 0.0, 0.0),
    RED: ((0.23, 0.020, 0.012), 0.36, 0.0, 0.0),
    WELD: ((0.105, 0.105, 0.105), 0.50, 0.85, 0.0),
    BLADE: ((0.080, 0.084, 0.090), 0.42, 0.0, 0.30),
}
METALS = (ZINC, CAST, GALV, BLADE, PLATE)
COATED = (PAINT, BLACK, WELD, RED, GRIT)
STEEL = np.array((0.265, 0.250, 0.232), np.float32)
PRIMER = np.array((0.150, 0.062, 0.038), np.float32)
RUST = np.array((0.098, 0.035, 0.0125), np.float32)
DARK_RUST = np.array((0.030, 0.0125, 0.0065), np.float32)
SOIL = np.array((0.024, 0.0198, 0.0150), np.float32)
DUST = np.array((0.150, 0.130, 0.104), np.float32)


# ---------------------------------------------------------------- files


def decode(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def encode(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def to_byte(a):
    return np.clip(np.round(a * 255), 0, 255).astype(np.uint8)


def write_png(path, a):
    """8 bit RGBA or 16 bit grey, without Blender's colour management."""
    h, w = a.shape[:2]
    if a.dtype == np.uint16:
        kind, depth, rows = 0, 16, a.astype(">u2").reshape(h, -1).view(np.uint8).reshape(h, -1)
    else:
        kind, depth, rows = {3: 2, 4: 6}[a.shape[2]], 8, a.reshape(h, -1)
    # Each row as its difference to the one above: smaller, and still simple.
    up = rows.copy()
    up[1:] = rows[1:] - rows[:-1]
    data = zlib.compress(np.concatenate([np.full((h, 1), 2, np.uint8), up], 1).tobytes(), 6)

    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, kind, 0, 0, 0)) +
                     chunk(b"IDAT", data) + chunk(b"IEND", b""))


class Scans:
    """The photographed surfaces, read when they are first asked for."""

    # The part of a photo without seams (u0, v0, u1, v1), and its width in metres.
    USE = {
        "blue_metal_plate": ((0.335, 0.03, 0.755, 0.97), 2.0),
        "metal_plate_02": ((0.351, 0.168, 0.497, 0.424), 2.0),
        "rusty_painted_metal": ((0.28, 0.0, 0.70, 0.95), 2.0),
        "rubber_tiles": ((0.27, 0.40, 0.48, 0.60), 2.0),
    }

    def __init__(self, folder):
        self.folder = folder
        self.maps = {}

    def load(self, name, kind):
        if (name, kind) not in self.maps:
            import bpy
            img = bpy.data.images.load(str(self.folder / f"{name}_{kind}_2k.jpg"))
            img.colorspace_settings.name = "Non-Color"
            w, h = img.size
            buf = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(buf)
            bpy.data.images.remove(img)
            a = buf.reshape(h, w, 4)[::-1, :, :3].copy()
            (u0, v0, u1, v1), _ = self.USE[name]
            a = a[int(v0 * h):int(v1 * h), int(u0 * w):int(u1 * w)]
            self.maps[name, kind] = decode(a) if kind == "diff" else a
        return self.maps[name, kind]

    def sample(self, name, kind, x, y, turn=False):
        """Values at places in metres. The part without seams repeats mirrored."""
        a = self.load(name, kind)
        h, w = a.shape[:2]
        dense = 2048 / self.USE[name][1]
        if turn:
            x, y = y, x

        def at(v, n):
            v = np.asarray(v * dense, np.float32) % (2 * n)
            v = np.where(v >= n, 2 * n - v, v)
            v = np.clip(v - 0.5, 0, n - 1.001)
            i = v.astype(np.int32)
            return i, (v - i).astype(np.float32)[..., None]

        i, fx = at(x, w)
        j, fy = at(-y, h)
        return ((a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy)


# ---------------------------------------------------------------- fields


def mix(a, b, t):
    """From a to b. Either may be one colour or a picture of colours."""
    if np.ndim(t) == 2 and (np.ndim(a) in (1, 3) or np.ndim(b) in (1, 3)):
        t = t[..., None]
    return a + (b - a) * t


def blur(a, r):
    """Two passes of a box of about radius r points, with the border repeated."""
    r = int(max(1, round(r * 0.75)))
    a = a.astype(np.float32)
    for _ in range(2):
        for axis in (0, 1):
            wide = [(0, 0), (0, 0)]
            wide[axis] = (r + 1, r)
            c = np.cumsum(np.pad(a, wide, mode="edge"), axis=axis, dtype=np.float64)
            n = a.shape[axis]
            lead = np.take(c, np.arange(2 * r + 1, n + 2 * r + 1), axis)
            back = np.take(c, np.arange(0, n), axis)
            a = ((lead - back) / (2 * r + 1)).astype(np.float32)
    return a


class Fields:
    """Random fields over the grid of one face, all from its seed. They meet
    themselves where the game cuts the face or lets it repeat."""

    def __init__(self, face, h, w):
        self.face = face
        self.rng = np.random.RandomState(face.seed + 17)
        x0, y0, x1, y1 = face.box
        self.px = (x1 - x0) / w
        self.x = (x0 + (np.arange(w, dtype=np.float32) + 0.5) * self.px)
        self.y = (y1 - (np.arange(h, dtype=np.float32) + 0.5) * (y1 - y0) / h)
        self.h, self.w = h, w

    def value(self, cx, cy=None):
        """Smooth noise in -1 to 1 with features of cx by cy metres."""
        cy = cy or cx
        n = 97
        table = self.rng.uniform(-1, 1, (n, n)).astype(np.float32)
        ox, oy = self.rng.uniform(0, n, 2)

        def at(v, c, o):
            g = v / c + o
            i = np.floor(g).astype(np.int64)
            f = (g - i).astype(np.float32)
            return i % n, (i + 1) % n, f * f * (3 - 2 * f)

        i0, i1, fx = at(self.x, cx, ox)
        j0, j1, fy = at(self.y, cy, oy)
        fy = fy[:, None]
        a, b = table[j0], table[j1]
        return (a[:, i0] * (1 - fx) + a[:, i1] * fx) * (1 - fy) + (b[:, i0] * (1 - fx) + b[:, i1] * fx) * fy

    def fbm(self, cx, octaves=4, cy=None, rough=0.55):
        total, amp, power = 0.0, 1.0, 0.0
        cy = cy or cx
        for _ in range(octaves):
            total = total + amp * self.value(cx, cy)
            power += amp * amp
            cx, cy, amp = cx * 0.5, cy * 0.5, amp * rough
        # About unit range whatever the octaves: value noise has a deviation of .38.
        return self.tie(total / (2.2 * 0.38 * math.sqrt(power)), fine=cx * 2 ** octaves < 0.05)

    def tie(self, a, fine=False):
        """Make a field meet itself at the face's cuts and at its repeat. The
        eye does not miss fine marks at a cut of a lid, but it sees a mirror:
        there only what changes slowly meets itself."""
        f = self.face
        if fine and f.even_y:
            if a.ndim > 2:
                return a
            slow = blur(a, 0.030 / self.px)
            slow -= slow.mean()
            return a - slow + self.tie(slow)
        x = self.x
        extra = (None,) * (a.ndim - 2)
        if f.name == "cabinet":
            # From .22 the narrow face goes on at .345.
            step = 0.125
            for s in (-1, 1):
                t = np.where((x * s > 0.22) & (x * s < 0.47), 1 - np.abs(x * s - 0.345) / 0.125, 0)
                k = np.clip(np.round((x - s * step - x[0]) / self.px).astype(int), 0, self.w - 1)
                t = smooth(0, 1, t).astype(np.float32)[(None, slice(None)) + extra]
                a = a * (1 - t) + a[:, k] * t
        elif f.seams:
            far = max(f.seams)
            near = min(f.seams) if len(f.seams) > 1 else far
            t = 1 - smooth(0.012, 0.10, np.maximum(np.abs(x) - far, near - np.abs(x) if near == far else -1.0))
            t = np.where(x > 0, t, 0).astype(np.float32)[(None, slice(None)) + extra]
            a = a * (1 - t) + a[:, ::-1] * t
            if f.even_y:
                y = self.y
                t = np.where(y > 0, 1 - smooth(0.17, 0.27, np.abs(y)), 0).astype(np.float32)[(slice(None), None) + extra]
                a = a * (1 - t) + a[::-1] * t
                calm = (1 - smooth(0.24, 0.42, np.abs(x)))[None] * 0.6
                a = (a * (1 - calm.reshape(calm.shape + (1,) * (a.ndim - 2)))).astype(np.float32)
        if f.wrap_x:
            start, period = f.wrap_x
            end = start + period
            t = smooth(end - 0.14, end, x).astype(np.float32)[(None, slice(None)) + extra]
            k = np.clip(np.round((2 * start + period - x - self.x[0]) / self.px).astype(int), 0, self.w - 1)
            a = a * (1 - t) + a[:, k] * t
            past = x > end
            if past.any():
                k = np.round((x[past] - period - self.x[0]) / self.px).astype(int)
                a = a.copy()
                a[:, past] = a[:, np.clip(k, 0, self.w - 1)]
        return a

    def runs(self, source, length, wander=0.004):
        """What flows down from a source, with a trail that thins out unevenly."""
        h, w = source.shape
        # A slow drift to the side, the same for neighbours.
        drift = np.round(self.value(0.4, 0.22)[:, :1] * wander / self.px).astype(int)
        cols = (np.arange(w)[None] + drift) % w
        warped = np.take_along_axis(source, cols, 1)
        thin = 0.35 + 0.65 * np.abs(self.value(0.0045, 9.0)[0]) ** 0.7
        fade = np.exp(-self.px / (length * (0.25 + 1.5 * np.abs(self.value(0.011, 9.0)[0]))))
        pick = smooth(-0.1, 0.55, self.value(0.007, 9.0)[0] + 0.3 * self.value(0.0028, 9.0)[0])
        gain = (thin * pick).astype(np.float32)
        out = np.empty_like(warped)
        flow = np.zeros(w, np.float32)
        for j in range(h):
            flow = np.maximum(flow * fade, warped[j] * gain)
            out[j] = flow
        back = (np.arange(w)[None] - drift) % w
        return self.tie(np.take_along_axis(out, back, 1))


# ---------------------------------------------------------------- prints


class Canvas:
    """Prints as covers and colours over the whole face."""

    def __init__(self, f, cls):
        self.f = f
        self.cls = cls
        self.cover = np.zeros((f.h, f.w), np.float32)
        self.color = np.zeros((f.h, f.w, 3), np.float32)

    def window(self, cx, cy, hw, hh):
        x, y = self.f.x, self.f.y
        i = np.flatnonzero(np.abs(x - cx) <= hw + 0.003)
        j = np.flatnonzero(np.abs(y - cy) <= hh + 0.003)
        if not len(i) or not len(j):
            return None, None, None
        s = (slice(j[0], j[-1] + 1), slice(i[0], i[-1] + 1))
        gx, gy = np.meshgrid(x[s[1]], y[s[0]])
        return s, gx, gy

    def ink(self, s, distance, color, on):
        a = np.clip(0.5 - distance / (1.4 * self.f.px), 0, 1).astype(np.float32) * (self.cls[s] == on)
        old = self.cover[s]
        self.color[s] = mix(self.color[s], np.array(color, np.float32), np.where(old + a > 0, a / np.maximum(a + old * (1 - a), 1e-6), 0))
        self.cover[s] = a + old * (1 - a)

    def draw(self, kind, on, args, kw):
        getattr(self, "draw_" + kind)(on, *args, **kw)

    def draw_text(self, on, text, cx, cy, high, color, **kw):
        s, x, y = self.window(cx, cy, shapes.text_width(text, high) / 2 + high * 0.2, high * 0.65)
        self.ink(s, letters(x, y, text, cx, cy, high, **kw), color, on)

    def draw_bar(self, on, cx, cy, w, h, color):
        s, x, y = self.window(cx, cy, w / 2, h / 2)
        self.ink(s, shapes.box_distance(x, y, cx, cy, w / 2, h / 2), color, on)

    def draw_frame(self, on, cx, cy, w, h, wide, color):
        s, x, y = self.window(cx, cy, w / 2, h / 2)
        self.ink(s, np.abs(shapes.box_distance(x, y, cx, cy, w / 2, h / 2, 0.003) + wide / 2) - wide / 2, color, on)

    def draw_stripes(self, on, cx, cy, w, h, period, lean, one, two):
        s, x, y = self.window(cx, cy, w / 2, h / 2)
        edge = shapes.box_distance(x, y, cx, cy, w / 2, h / 2, 0.002)
        lean = lean or 1
        t = ((x - lean * y) / period) % 1.0
        d = (np.abs(t - 0.5) - 0.25) * period / math.sqrt(2)
        self.ink(s, edge, two, on)
        self.ink(s, np.maximum(edge, d), one, on)

    def draw_tint(self, on, cx, cy, r, color):
        s, x, y = self.window(cx, cy, r, r)
        self.ink(s, np.hypot(x - cx, y - cy) - r, color, on)

    def draw_band(self, on, cx, cy, w, h, color):
        self.draw_bar(on, cx, cy, w, h, color)

    def draw_icon(self, on, name, cx, cy, high, color):
        s, x, y = self.window(cx, cy, high * 0.62, high * 0.62)
        u, v = (x - cx) / high, (y - cy) / high
        t = 0.045

        def stroke(*p, r=t):
            return np.minimum.reduce([segment(u, v, *a, *b) for a, b in zip(p, p[1:])]) - r

        if name == "up":
            d = np.minimum.reduce([np.minimum(stroke((sx, -0.28), (sx, 0.22), r=0.055), np.maximum(np.abs(u - sx) * 0.80 + (v - 0.45) * 0.60, 0.13 - v))
                                   for sx in (-0.24, 0.24)] + [stroke((-0.42, -0.42), (0.42, -0.42))])
        elif name == "glass":
            bowl = np.maximum(np.maximum(np.abs(u) - 0.24, np.hypot(u, (v - 0.32) * 0.72) - 0.27), v - 0.42)
            crack = stroke((0.05, 0.44), (-0.03, 0.31), (0.06, 0.22), (0.0, 0.12), r=0.017)
            d = np.minimum.reduce([np.maximum(bowl, -crack), stroke((0, 0.1), (0, -0.36), r=0.032), stroke((-0.19, -0.41), (0.19, -0.41), r=0.035)])
        elif name == "rain":
            top = np.maximum(np.hypot(u, v - 0.02) - 0.36, 0.02 - v)
            drops = np.minimum.reduce([stroke((a, b), (a - 0.05, b - 0.11), r=0.020) for a, b in ((-0.30, 0.50), (-0.05, 0.56), (0.22, 0.54), (0.42, 0.42))])
            d = np.minimum.reduce([top, stroke((0, 0.03), (0, -0.33), (0.05, -0.40), (0.13, -0.40), (0.17, -0.33), r=0.028), drops])
        elif name == "fork":
            d = np.maximum(np.abs(u) * 0.86 - (v + 0.35) * 0.5, v - 0.45)
        elif name == "turn":
            r, a = np.hypot(u, v), np.arctan2(v, u)
            d = np.where((a > -2.2) & (a < 2.2), np.abs(r - 0.36) - 0.055, 1.0)
            # The head sits on the end of the arc and points along it.
            px, py = 0.36 * math.cos(2.2), 0.36 * math.sin(2.2)
            ahead = (u - px) * -math.sin(2.2) + (v - py) * math.cos(2.2)
            aside = np.abs((u - px) * math.cos(2.2) + (v - py) * math.sin(2.2))
            d = np.minimum(d, np.maximum(-ahead, 0.86 * aside + 0.5 * ahead - 0.125))
        else:
            w = v if name == "flow" else -v
            d = np.minimum(stroke((0, -0.45), (0, 0.45), r=0.0) - 0.085 + 10 * np.maximum(w - 0.10, 0),
                           np.maximum(np.abs(u) * 0.80 + (w - 0.48) * 0.60, 0.02 - w))
        self.ink(s, d * high, color, on)

    def draw_sign(self, on, name, cx, cy, high):
        """A yellow triangle with a black border and what it warns of."""
        s, x, y = self.window(cx, cy, high * 0.62, high * 0.62)
        u, v = (x - cx) / high, (y - cy) / high + 0.16

        def triangle(r):
            return np.maximum(np.abs(u) * 0.866 + v * 0.5, -v) - r

        black, yellow = (0.020, 0.020, 0.022), (0.45, 0.225, 0.012)
        self.ink(s, (triangle(0.30) - 0.02) * high, black, on)
        self.ink(s, (triangle(0.235) - 0.01) * high, yellow, on)
        if name == "volt":
            # Two slanted quads make the bolt.
            up = np.maximum.reduce([v - 0.30, 0.03 - v, -(u * 0.905 - (v - 0.30) * 0.42 - 0.02), u * 0.905 - (v - 0.30) * 0.42 - 0.085])
            low = np.maximum.reduce([v - 0.09, -0.19 - v, -(u * 0.93 - (v + 0.19) * 0.36 + 0.055), u * 0.93 - (v + 0.19) * 0.52 + 0.035])
            d = np.minimum(up, low)
        elif name == "hand":
            # A rotor with three blades.
            r, a = np.hypot(u, v - 0.02), np.arctan2(v - 0.02, u)
            blade = np.abs(((a + 2.2 * r) / (2 * math.pi / 3) + 0.25) % 1.0 - 0.5) * r * 2.1 - 0.052
            d = np.minimum(np.maximum(blade, r - 0.185), r - 0.045)
        else:
            d = np.minimum(np.maximum(np.maximum(np.abs(u) - 0.030 - (v - 0.05) * 0.10, v - 0.23), -0.02 - v), np.hypot(u, v + 0.10) - 0.040)
        self.ink(s, d * high, black, on)

    def draw_meter(self, on, cx, cy, w, h):
        s, x, y = self.window(cx, cy, 0.10, 0.066)
        self.ink(s, np.full(x.shape, -1.0), (0.030, 0.031, 0.034), on)
        self.ink(s, shapes.box_distance(x, y, cx, cy, w / 2 - 0.004, h / 2 - 0.004, 0.003), (0.38, 0.365, 0.32), on)
        ox, oy = cx, cy - 0.036
        r, a = np.hypot(x - ox, y - oy), np.degrees(np.arctan2(y - oy, x - ox))
        arc = np.where((a > 35) & (a < 145), np.abs(r - 0.068) - 0.0006, 1.0)
        tick = np.abs((a - 35) / 11 - np.round((a - 35) / 11)) * np.radians(11) * r - 0.0006
        big = np.where((np.round((a - 35) / 11) % 5) == 0, 0.0095, 0.0055)
        tick = np.where((a > 33) & (a < 147), np.maximum(tick, np.abs(r - 0.068 - big / 2) - big / 2), 1.0)
        dark = (0.022, 0.022, 0.024)
        self.ink(s, np.minimum(arc, tick), dark, on)
        self.ink(s, np.where((a > 35) & (a < 60), np.abs(r - 0.0635) - 0.0014, 1.0), (0.42, 0.03, 0.015), on)
        t = np.radians(112 if (cy * 100) % 2 < 1 else 96)
        self.ink(s, segment(x, y, ox, oy, ox + 0.071 * math.cos(t), oy + 0.071 * math.sin(t)) - 0.0008, dark, on)
        self.ink(s, np.hypot(x - ox, y - oy) - 0.0085, dark, on)
        self.ink(s, letters(x, y, "KV" if cy > 1.7 else "A", cx, cy - 0.004, 0.0105, weight=0.19), dark, on)


# ---------------------------------------------------------------- the coat


def scratches(f, n, longest, rng, flat=0.35):
    """Fine lines left by what brushed past: how deep each point is cut."""
    out = np.zeros((f.h, f.w), np.float32)
    x0, x1, y0, y1 = f.x[0], f.x[-1], f.y[-1], f.y[0]
    left = 0
    for _ in range(n):
        if left:
            # One of a sheaf of parallel lines, from something wide and hard.
            left -= 1
            cx, cy, lean = at[0] + rng.normal(0, 0.030), at[1] + rng.normal(0, 0.012), at[2] + rng.normal(0, 0.02)
        else:
            left = rng.randint(6, 18) if rng.uniform() < 0.09 else 0
            cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
            lean = rng.normal(0, flat) + (math.pi / 2 if rng.uniform() < 0.22 else 0)
            at = cx, cy, lean
        long = longest * rng.uniform(0.1, 1) ** 2.2
        bow = rng.normal(0, 0.06) * long
        wide = rng.uniform(0.00035, 0.0011)
        deep = rng.uniform(0.25, 1.0)
        c, s = math.cos(lean), math.sin(lean)
        hw, hh = abs(c) * long / 2 + 0.004 + abs(bow), abs(s) * long / 2 + 0.004 + abs(bow)
        i = np.flatnonzero(np.abs(f.x - cx) < hw)
        j = np.flatnonzero(np.abs(f.y - cy) < hh)
        if len(i) < 2 or len(j) < 2:
            continue
        w = (slice(j[0], j[-1] + 1), slice(i[0], i[-1] + 1))
        gx, gy = np.meshgrid(f.x[w[1]] - cx, f.y[w[0]] - cy)
        u, v = gx * c + gy * s, -gx * s + gy * c
        t = np.clip(u / (long / 2), -1, 1)
        d = np.hypot(v - bow * (1 - t * t), u - t * long / 2)
        a = deep * np.clip(1 - d / wide, 0, 1) * (1 - 0.6 * np.abs(t))
        out[w] = np.maximum(out[w], a)
    return out


def lut(values, part, empty):
    return np.append(np.asarray(values), empty)[part]


def finish(face, seen, scans):
    """All maps of a face on the fine grid. See boxes_blender.py for what they are."""
    part, z = seen["part"].astype(np.int32), seen["z"]
    h, w = z.shape
    f = Fields(face, h, w)
    rng = np.random.RandomState(face.seed + 91)
    px = f.px
    mm = 0.001 / px
    count = len(face.parts)
    cls = lut([p.cls for p in face.parts], part, VOID)
    leak = lut([p.leaks for p in face.parts], part, 0.0).astype(np.float32)
    tone = lut(rng.normal(0, 1, count), part, 0.0).astype(np.float32)
    shift = np.stack([lut(rng.uniform(0, 3, count), part, 0.0), lut(rng.uniform(0, 3, count), part, 0.0)], -1).astype(np.float32)
    X, Y = np.meshgrid(f.x, f.y)
    X, Y = X.astype(np.float32), Y.astype(np.float32)
    normal = seen["normal"]
    ao = blur(seen["occlusion"], 1)
    ao = ao * np.where(cls == VOID, 0.35, 1.0)  # a tile has no shadows: gaps must be dark by themselves
    zc = np.maximum(z, -0.036)
    is_paint = np.isin(cls, (PAINT, WELD))
    is_coat = np.isin(cls, COATED)
    is_metal = np.isin(cls, METALS)

    # What the shapes say: edges that stand out, hollows, and shelves.
    out3, out9 = zc - blur(zc, 2.6 * mm), zc - blur(zc, 8 * mm)
    edge = np.clip(np.maximum(out3 / 0.0016, out9 / 0.0055), 0, 1)
    hollow = np.clip(-np.minimum(out3 / 0.0022, out9 / 0.0060), 0, 1)
    hollow = np.maximum(hollow, np.clip(-(zc - blur(zc, 26 * mm)) / 0.013, 0, 1) * 0.6)
    shade = 1 - ao
    ledge = smooth(0.22, 0.62, normal[..., 1])
    # The bevel around the box is what everything brushes against.
    x0, y0, x1, y1 = face.box
    if face.name in ("case-long", "case-heavy", "cabinet"):
        rim = np.minimum(np.minimum(X - x0, x1 - X), y1 - Y)
    elif face.name.startswith("top"):
        rim = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y))
    elif face.name == "container":
        rim = np.minimum(X, y1 - Y)
    else:
        rim = np.full(z.shape, 1.0, np.float32)
    edge = np.maximum(edge, 0.72 * (1 - smooth(0.003, 0.027, rim)))

    # ---- the bare classes
    keys = sorted(CLASSES)
    table = lambda k: np.array([CLASSES[c][k] for c in keys], np.float32)  # noqa: E731
    color = table(0)[cls]
    rough, paint, metal = table(1)[cls], table(2)[cls], table(3)[cls]
    color *= (1 + np.where(is_paint, 0.018, 0.10) * np.clip(tone, -1.5, 1.5))[..., None]
    relief = np.zeros(z.shape, np.float32)  # metres, on top of the geometry

    # Coats take the clouds, brush marks and gloss of the blue plate.
    U, V = X + face.scan, Y + 0.19 * (face.seed % 5)
    c = scans.sample("blue_metal_plate", "diff", U, V).mean(-1)
    c = np.clip(c / c.mean(), 0.45, 2.0)
    c = f.tie(c, fine=True)
    gloss = f.tie(scans.sample("blue_metal_plate", "arm", U, V)[..., 1], fine=True)
    gloss = gloss - gloss.mean()
    slow = f.fbm(0.55, 3)
    coated = is_coat.astype(np.float32)
    color *= (1 + coated * ((c ** 0.72 - 1) * 0.95 + 0.075 * slow))[..., None]
    rough += coated * (0.9 * gloss + 0.05 * f.fbm(0.16, 3))
    grain = f.tie(scans.sample("blue_metal_plate", "nor_gl", U, V)[..., :2] * 2 - 1, fine=True) * 0.55
    # Orange peel of a sprayed coat.
    peel = blur(f.rng.normal(0, 1, z.shape).astype(np.float32), 1.3 * mm)
    peel /= peel.std()
    relief += np.where(is_paint | (cls == BLACK), 0.0000085, 0.0) * peel

    # Bare fittings take the scratched plate, each its own piece of it.
    m = is_metal
    sx, sy = X[m] + shift[..., 0][m], Y[m] + shift[..., 1][m]
    steel = scans.sample("metal_plate_02", "diff", sx, sy)
    grey = steel.mean(-1)
    grey = np.clip(grey / grey.mean(), 0.35, 2.2)
    arm = scans.sample("metal_plate_02", "arm", sx, sy)
    color[m] *= (0.62 + 0.38 * grey)[:, None]
    rough[m] += 0.45 * (arm[:, 1] - arm[:, 1].mean())
    n = scans.sample("metal_plate_02", "nor_gl", sx, sy)[:, :2] * 2 - 1
    fine = np.zeros((h, w, 2), np.float32)
    fine[m] = n * 0.8
    fine[is_coat] = grain[is_coat]
    # Zinc has crystals; castings have the skin of their sand mould.
    spangle = f.fbm(0.011, 2)
    color *= (1 + np.where((cls == ZINC) | (cls == GALV), 0.13, 0.0) * spangle)[..., None]
    skin = blur(f.rng.normal(0, 1, z.shape).astype(np.float32), 0.9 * mm)
    skin /= skin.std()
    relief += np.where(cls == CAST, 0.00011, np.where(cls == WELD, 0.00005, 0.0)) * skin

    # Plastic signs yellow and dull unevenly.
    m = (cls == PLASTIC)[..., None]
    color *= (1 + 0.16 * m * f.fbm(0.045, 4)[..., None]) * np.where(m, (0.92, 0.90, 0.84), 1.0).astype(np.float32)

    # Rubber from its scan, grit from grains.
    m = cls == RUBBER
    if m.any():
        rub = scans.sample("rubber_tiles", "diff", X[m] + shift[..., 0][m], Y[m]).mean(-1)
        color[m] *= np.clip(rub / rub.mean(), 0.5, 1.9)[:, None]
        fine[m] = (scans.sample("rubber_tiles", "nor_gl", X[m] + shift[..., 0][m], Y[m])[:, :2] * 2 - 1) * 1.2
    grains = blur(f.rng.normal(0, 1, z.shape).astype(np.float32), 0.8 * mm)
    grains = f.tie(grains / grains.std(), fine=True)
    m = cls == GRIT
    relief += np.where(m, 0.00034 * np.clip(grains, -0.6, 2.2), 0)
    # Shoes polish the grit in patches.
    trodden = smooth(0.15, 1.1, f.fbm(0.24, 4))
    color *= (1 + np.where(m, 0.16 * np.clip(grains, -1.5, 2) + 0.40 * trodden, 0))[..., None]
    rough -= np.where(m, 0.16 * trodden, 0)

    # ---- prints lie on the coat and wear with it
    canvas = Canvas(f, cls)
    for kind, on, args, kw in face.prints:
        canvas.draw(kind, on, args, kw)
    scuff = f.fbm(0.010, 4)
    rub = f.fbm(0.09, 3)
    ink = canvas.cover * np.where(cls == PLATE, 1.0 - 0.30 * smooth(0.3, 1.0, scuff), 1.0)
    ink = np.where(is_coat, ink * (1 - 0.88 * smooth(0.42, 0.95, 0.62 * scuff + 0.55 * rub + 0.30 * edge)), ink)
    shown = canvas.color * np.where(is_coat, 0.75 + 0.25 * c, 1.0)[..., None]
    color = mix(color, shown, ink)
    paint, metal = paint * (1 - ink), metal * (1 - ink)
    rough = mix(rough, np.where(cls == PLASTIC, 0.38, 0.52), ink * np.where(cls == LENS, 0.0, 1.0))
    relief += 0.00004 * ink * is_coat

    # ---- wear: the coat breaks first where the shape stands out
    where = f.fbm(0.42, 3)
    ragged = f.fbm(0.030, 6, rough=0.68)
    small = f.fbm(0.0065, 3)
    worn = face.wear * (1.15 * edge + 0.10 * ledge) + 0.62 * ragged + 0.20 * small + 0.34 * where - 0.30 * hollow
    limit = np.where(is_paint, 1.18, np.where(cls == BLACK, 1.05, np.where(cls == GRIT, 1.62, 1.25)))
    worn = np.where(is_coat, worn - limit, -1)
    # Scratches and knocks away from the edges.
    lines = f.tie(scratches(f, int(190 * face.wear * (x1 - x0) * (y1 - y0)), 0.34, rng), fine=True)
    nicks = smooth(0.0, 0.05, 0.85 * f.fbm(0.016, 4) + 0.62 * f.fbm(0.23, 2) - 1.50 / face.wear ** 0.3) * is_coat
    if face.name == "container":  # a group of nicks in the part that repeats would show as a pattern
        nicks = nicks * (X < face.wrap_x[0])
    chip = np.maximum(smooth(0.0, 0.035, worn), nicks)
    bare = np.maximum(smooth(0.085, 0.125, worn), nicks * smooth(-0.2, 0.3, small))
    cut = lines * is_coat
    scraped = smooth(0.62, 0.80, cut) * smooth(-0.3, 0.3, ragged)
    # Shallow scratches only whiten the coat.
    pale = np.clip(cut * 0.55, 0, 0.4) * (1 - chip)
    color = color * (1 + pale[..., None] * np.where(is_paint, 0.65, 3.0)[..., None]) + pale[..., None] * 0.006
    chip, bare = np.maximum(chip, scraped), np.maximum(bare, scraped)
    color = mix(color, PRIMER * (0.8 + 0.3 * c[..., None]), chip * np.where(is_paint, 1.0, 0.0))
    paint, metal = paint * (1 - np.where(is_paint, chip, 0)), metal * (1 - chip)
    grey = scans.sample("metal_plate_02", "diff", X * 1.0 + 1.3, Y).mean(-1)
    grey = f.tie(np.clip(grey / grey.mean(), 0.4, 2.0), fine=True)
    color = mix(color, STEEL * (0.55 + 0.45 * grey[..., None]), bare)
    paint, metal = paint * (1 - bare), np.maximum(metal * (1 - bare), 0.80 * bare)
    rough = mix(rough, 0.62, chip * (1 - bare))
    rough = mix(rough, np.clip(0.36 + 0.14 * (grey - 1), 0.22, 0.6), bare)
    relief -= 0.00022 * chip * is_coat + 0.00010 * cut + 0.00010 * bare * is_coat

    # Handled metal: bright on its edges, dull in its hollows.
    m = is_metal.astype(np.float32)
    lifted = m * smooth(0.25, 0.9, edge + 0.22 * ragged)
    color = mix(color, np.minimum(color * 1.45 + 0.04, 0.50), lifted * np.where(cls == CAST, 0.9, 0.55))
    rough -= 0.12 * lifted
    metal = np.maximum(metal, 0.8 * lifted)
    line = lines * m
    color = color * (1 + 0.45 * line[..., None])
    relief -= 0.00006 * line

    # ---- rust: old chips turn brown, from their rims and in the hollows
    damp = smooth(0.10, 0.95, 0.55 * f.fbm(0.055, 4) + 0.50 * hollow + 0.42 * where + 0.55 * shade - 0.12)
    ring = np.clip(blur(bare, 2.0 * mm) * 2.2, 0, 1) * (1 - bare * 0.75) * smooth(-0.2, 0.6, small + ragged * 0.4)
    rust = np.clip(ring * damp * 1.1 + bare * damp * 0.65, 0, 1) * is_coat
    rust = np.maximum(rust, m * np.where(cls == CAST, 0.85, 0.55) * damp * smooth(0.05, 0.75, small * 0.6 + ragged * 0.5 + hollow * 0.55))
    rust *= face.dirt ** 0.5 * np.where(cls == PLATE, 0.1, 1.0)
    brown = mix(DARK_RUST, RUST, np.clip(0.55 + 0.5 * small, 0, 1))
    color = mix(color, brown, rust * 0.92)
    paint, metal = paint * (1 - rust), metal * (1 - 0.92 * rust)
    rough = mix(rough, 0.80, rust)
    relief += 0.00006 * rust * (1 + skin * 0.5)

    # ---- leaks: rust and soot run down from rivets, seams and old chips
    flat = (is_coat | (cls == PLATE)) & (normal[..., 2] > 0.4)
    heads = leak * np.where(np.isin(cls, (ZINC, CAST, WELD, BLACK, PAINT)), 1.0, 0.0) * np.clip(1.2 * edge + 0.4, 0, 1)
    wet = f.runs(np.clip(heads * smooth(-0.4, 0.5, f.fbm(0.075, 2)), 0, 1), 0.105)
    old = f.runs(smooth(0.5, 0.9, blur(bare * damp * is_coat, 3 * mm) * 1.8), 0.055)
    shelf = f.runs(np.clip(ledge * 0.8 + hollow * 0.45, 0, 1) * (cls != GRIT), 0.24, 0.010)
    down = 1.0 if not face.name.startswith("top") else 0.12
    streak = 0.55 + 0.45 * np.clip(f.fbm(0.0035, 3, cy=0.25), -1, 1)
    soot = np.clip(shelf * streak * 1.25 * down * face.dirt, 0, 1) * flat
    stain = np.clip((1.75 * wet + 1.40 * old) * (0.55 + 0.45 * streak) * down * face.dirt, 0, 0.92) * flat
    if face.runs:
        # The long runs of a photographed wall hang from the upper rail.
        top, scale, side, much = face.runs
        photo = scans.sample("rusty_painted_metal", "diff", (X + side) * scale, np.minimum((Y - top) * scale, -0.02))
        light = photo.mean(-1)
        run = smooth(0.12, 0.62, 1 - light / np.percentile(light, 62)) * smooth(top - 1.9 / scale, top - 1.1 / scale, Y) * (Y < top)
        run = f.tie(run.astype(np.float32)) * much * is_paint
        color = mix(color, color * 0.32 + RUST * 0.12, run * 0.85)
        stain = np.maximum(stain, 0.55 * run * smooth(-0.3, 0.8, ragged))
        rough += 0.10 * run
    color = color * (1 - 0.58 * soot[..., None])
    rough += 0.14 * soot
    color = mix(color, mix(DARK_RUST, RUST, np.clip(0.45 + 0.35 * streak, 0, 1)) * 0.95, stain * 0.80)
    paint, metal = paint * (1 - 0.80 * stain), metal * (1 - 0.7 * stain)
    rough = mix(rough, 0.72, stain * 0.7)

    # ---- dirt: black in the corners, dust on what faces up and near the floor
    cloud = f.fbm(0.13, 5)
    grime = np.clip((0.95 * shade + 0.75 * hollow + 0.26 * cloud - 0.24 + 0.16 * m) * face.dirt, 0, 1) * np.where(cls == VOID, 0, 1)
    grime *= np.where((cls == GLASS) | (cls == LENS), 0.55, 1.0)
    color = mix(color * (1 - 0.46 * grime[..., None]), SOIL * (0.7 + 0.5 * small[..., None] ** 2), grime * 0.52)
    paint, metal = paint * (1 - 0.30 * grime), metal * (1 - 0.55 * grime)
    rough = mix(rough, 0.80, grime * 0.6)
    dust = np.clip(ledge * (0.45 + 0.35 * cloud), 0, 0.8) * (1.0 if not face.name.startswith("top") else 0.7)
    if face.floor:
        splash = np.exp(-np.maximum(Y - y0, 0) / 0.10) * (0.50 + 0.42 * cloud) + 0.28 * np.exp(-Y / 0.40) * smooth(-0.2, 1.0, cloud)
        dust = np.maximum(dust, np.clip(splash, 0, 0.75) * face.dirt)
    if face.name.startswith("top"):
        dust = np.maximum(dust, 0.30 * smooth(0.0, 1.0, cloud + 0.5 * hollow))
    dust *= np.where(cls == VOID, 0.0, 1.0) * (1 - 0.45 * shade)
    color = mix(color, DUST * (0.85 + 0.2 * c[..., None]), dust * 0.46)
    paint, metal = paint * (1 - 0.34 * dust), metal * (1 - 0.6 * dust)
    rough = mix(rough, 0.86, dust * 0.65)
    # Openings that go deeper than the face can show are dark inside.
    deep = smooth(0.032, 0.040, -z) * np.where(np.isin(cls, (BLADE, GALV, VOID)), 0.0, 1.0)
    color = mix(color, np.array((0.008, 0.0078, 0.0075), np.float32), deep)
    paint, metal = paint * (1 - deep), metal * (1 - deep)
    rough = mix(rough, 0.9, deep)
    # A fan's blades sink into the dark with their depth.
    sunk = np.where(np.isin(cls, (BLADE, GALV)), smooth(0.03, 0.14, -z) * 0.62, 0)
    color *= (1 - sunk)[..., None]

    # ---- normals: the model's slope, plus that of the coat
    slope = normal[..., :2] / np.maximum(normal[..., 2:3], 0.30)
    dy, dx = np.gradient(blur(relief, 1))
    own = np.stack([-dx / px, dy / px], -1) * 1.0
    own += fine * (1 - np.clip(rust + deep, 0, 1))[..., None]
    own[cls == VOID] = 0

    def pack(s):
        n = s / np.sqrt(1 + (s ** 2).sum(-1, keepdims=True))
        size = np.sqrt((n ** 2).sum(-1, keepdims=True))
        return (n * np.minimum(1, 0.70 / np.maximum(size, 1e-6))).astype(np.float32)

    return {"color": np.clip(color, 0.004, 0.95).astype(np.float32), "rough": np.clip(rough, 0.18, 0.95).astype(np.float32),
            "normal": pack(slope + own), "fine": pack(own), "occlusion": np.clip(ao, 0, 1).astype(np.float32),
            "what": np.clip(0.5 * (1 - paint - metal) + metal, 0, 1).astype(np.float32),
            "depth": np.clip(-z, 0, 0.03).astype(np.float32)}
