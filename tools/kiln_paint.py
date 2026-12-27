"""Paint the robot: what every texel of its atlas is made of, and what has
happened to it.

Everything has a cause that the bake knows. Paint chips where an edge is round
and stands free, dust lies on what looks up and comes from the floor, dirt stays
where little light gets in, oil runs down from the joints, soot sits at the
muzzle. Noise only breaks these up. It is taken from the place on the robot, so
that left and right differ and the near and the far mesh agree.

Relief finer than a millimetre or two (panel gaps, stitches, webbing, chips) is a
height here, not a shape. Colours are linear, lengths millimetres. What a piece
wants is in its `look`, from tools/kiln.py.
"""

import gear_atlas as atlas
import numpy as np

STEEL = (0.50, 0.49, 0.47)
ALUMINIUM = (0.70, 0.71, 0.72)
PRIMER = (0.21, 0.205, 0.195)
DUST = (0.25, 0.225, 0.185)
DIRT = (0.030, 0.027, 0.022)
OIL = (0.016, 0.013, 0.010)
INKS = {"white": (0.56, 0.56, 0.52), "ink": (0.018, 0.018, 0.020), "yellow": (0.52, 0.34, 0.035), "etch": (0.33, 0.33, 0.33)}
# Where grease leaves a joint: x (of the right side), y, z, how far it gets.
GREASE = ((186, 980, 0, 75), (190, 548, 0, 75), (170, 124, 0, 52), (310, 1154, 0, 62), (116, 270, -45, 60), (116, 210, 60, 45), (194, 700, -33, 50),
          (258, 1240, 43, 40), (0, 1100, 0, 0))
# What meets the floor, the walls and other gear: x, y, z, reach, how much.
CONTACT = ((116, 552, 135, 75, 0.30), (320, 1150, -10, 60, 0.22), (372, 1470, 0, 80, 0.12), (116, 60, 185, 60, 0.30), (258, 1590, 0, 60, 0.10),
           (0, 1870, 0, 60, 0.06))


# ---- Noise ----

def hashed(x, y, z, seed):
    q = x * np.uint32(1597334677) ^ y * np.uint32(3812015801) ^ z * np.uint32(2798796415) ^ np.uint32(seed * 2654435761 & 0xffffffff)
    q = (q ^ (q >> np.uint32(16))) * np.uint32(0x7feb352d)
    q = (q ^ (q >> np.uint32(15))) * np.uint32(0x846ca68b)
    return (q ^ (q >> np.uint32(16))).astype(np.float32) * np.float32(1 / 4294967296)


def noise(p, scale, seed=0):
    """Smooth noise from 0 to 1, a new value every `scale` millimetres (one
    number, or one for each axis)."""
    q = p / np.asarray(scale, np.float32) + 4096
    i = np.floor(q)
    f = (q - i).astype(np.float32)
    f = f * f * (3 - 2 * f)
    i = i.astype(np.uint32)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * hashed(i[:, 0] + np.uint32(dx), i[:, 1] + np.uint32(dy), i[:, 2] + np.uint32(dz), seed)
    return out


def rough_noise(p, scale, seed=0, octaves=3):
    """Octaves of it, stretched so that it fills 0 to 1."""
    out, w, total = 0, 1.0, 0.0
    for k in range(octaves):
        out = out + w * noise(p, np.asarray(scale, np.float32) / 2.1 ** k, seed + 17 * k)
        total += w
        w *= 0.55
    return np.clip((out / total - 0.5) * 1.5 + 0.5, 0, 1)


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---- Images ----

def soften(image, known, sigma):
    """A blur that takes nothing from outside the charts."""
    r = int(np.ceil(2.5 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()

    def run(a):
        for axis in (0, 1):
            out = np.zeros_like(a)
            for i, w in enumerate(k):
                out += w * np.roll(a, i - r, axis)
            a = out
        return a

    return run(image * known) / np.maximum(run(known.astype(np.float32)), 1e-3)


# ---- Lettering ----

class Letters:
    """Words as images, one for each, from the font that Blender brings along.
    Closed letters get the bridges of a stencil."""

    CLOSED = "0468ABDOPQR9"
    TALL = 72  # texels for a capital

    def __init__(self):
        self.glyphs, self.words = {}, {}
        self.cap = None

    def glyph(self, c):
        import bpy

        if c in self.glyphs:
            return self.glyphs[c]
        curve = bpy.data.curves.new("glyph", "FONT")
        curve.body = c
        curve.offset = 0.012
        thing = bpy.data.objects.new("glyph", curve)
        bpy.context.collection.objects.link(thing)
        mesh = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        mesh.calc_loop_triangles()
        v = np.array([p.co[:2] for p in mesh.vertices], float).reshape(-1, 2)
        t = np.array([p.vertices[:] for p in mesh.loop_triangles], int).reshape(-1, 3)
        thing.to_mesh_clear()
        bpy.data.objects.remove(thing)
        if self.cap is None:
            self.cap = 1.0
            self.cap = np.ptp(self.glyph("H")[0][:, 1])
            self.glyphs.clear()
        self.glyphs[c] = (v / self.cap, t)
        return self.glyphs[c]

    def word(self, text):
        """The image, a capital's height being 1, and its width."""
        if text in self.words:
            return self.words[text]
        x, points, tris, count, bars = 0.12, [], [], 0, []
        for c in text:
            if c == " ":
                x += 0.42
                continue
            v, t = self.glyph(c)
            low, high = v[:, 0].min(), v[:, 0].max()
            points.append(v + (x - low, 0))
            tris.append(t + count)
            count += len(v)
            if c in self.CLOSED:
                bars.append(x + (high - low) / 2)
            x += high - low + 0.17
        wide = x - 0.05
        side = max(wide, 1.4)
        size = int(np.ceil(side * self.TALL))
        uv = (np.concatenate(points) + (0, 0.2)) / side
        image = (atlas.raster(uv, np.concatenate(tris), size) >= 0).astype(np.float32)
        for b in bars:
            image[:, int((b - 0.035) * self.TALL):int((b + 0.035) * self.TALL)] = 0
        for _ in range(2):
            image = (image + np.roll(image, 1, 0) + np.roll(image, -1, 0) + np.roll(image, 1, 1) + np.roll(image, -1, 1)) / 5
        self.words[text] = (image, wide)
        return self.words[text]

    def at(self, text, x, y):
        """How much of the word covers a place, from the word's middle, in
        capital heights."""
        image, wide = self.word(text)
        u, v = (x + wide / 2) * self.TALL, (y + 0.7) * self.TALL
        good = (u > 1) & (v > 1) & (u < image.shape[1] - 2) & (v < 1.4 * self.TALL - 2) & (v < image.shape[0] - 2)
        out = np.zeros(len(x), np.float32)
        u, v = u[good], v[good]
        i, j = u.astype(int), v.astype(int)
        fu, fv = (u - i).astype(np.float32), (v - j).astype(np.float32)
        out[good] = (image[j, i] * (1 - fu) + image[j, i + 1] * fu) * (1 - fv) + (image[j + 1, i] * (1 - fu) + image[j + 1, i + 1] * fu) * fv
        return out


LETTERS = Letters()


# ---- Lines and areas in a piece's own frame ----

def to_segment(q, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((q - a) @ d) / max(d @ d, 1e-9), 0, 1)
    return np.linalg.norm(q - a - t[:, None] * d, axis=1)


def to_outline(q, points):
    """How far inside an outline each place is, and how far along it."""
    p = np.asarray(points, float)
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) < 0:
        p = p[::-1]
    best, along = np.full(len(q), np.inf), np.zeros(len(q))
    run = 0.0
    for a, b in zip(p, np.roll(p, -1, 0)):
        d = b - a
        n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        t = np.clip(((q - a) @ d) / (n * n), 0, 1)
        r = np.linalg.norm(q - a - t[:, None] * d, axis=1)
        here = r < best
        best = np.where(here, r, best)
        along = np.where(here, run + t * n, along)
        run += n
    return best, along


def to_box(q, x, y, w, h, r=2.0):
    """The distance from the edge of a rounded box, inside below 0."""
    r = min(r, w * 0.49, h * 0.49)
    d = np.abs(q - (x, y)) - (w / 2 - r, h / 2 - r)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r


# ---- The coats ----

class Work:
    """The texels of one piece: what they know, and what they become."""

    def __init__(self, x, fields, a, b, item, number):
        self.part, self.material, self.look, level = item
        self.far = level == 2
        self.p, self.l, self.n = x.place[a:b], x.local[a:b], x.normal[a:b]
        self.open, self.texel = x.open[a:b], x.texel[a:b]
        for name, value in fields.items():
            setattr(self, name, value[a:b])
        self.side = self.look.get("side", 1)
        self.number = number
        self.tone = float(hashed(*(np.array([v], np.uint32) for v in (number, 7, 3)), 5)[0])
        n = b - a
        self.base = np.zeros((n, 3), np.float32)
        self.rough = np.full(n, 0.5, np.float32)
        self.metal, self.paint, self.height = (np.zeros(n, np.float32) for _ in range(3))
        self.shade = np.ones(n, np.float32)

    def mix(self, amount, base=None, rough=None, metal=None, paint=None):
        k = np.clip(amount, 0, 1).astype(np.float32)
        if base is not None:
            base = np.asarray(base, np.float32)
            self.base += (base - self.base) * k[:, None]
        for name, value in (("rough", rough), ("metal", metal), ("paint", paint)):
            if value is not None:
                old = getattr(self, name)
                old += (value - old) * k

    def coat(self, base, rough, spread=0.07):
        tone = 1 + 0.26 * (self.tone - 0.5) + spread * 2 * (self.slow - 0.5) + 0.05 * (self.mid - 0.5)
        self.base[:] = np.asarray(base, np.float32) * tone[:, None]
        self.rough[:] = rough + 0.10 * (self.slow2 - 0.5) + 0.06 * (self.mid - 0.5)

    def wear(self, core, limit=0.985, primer=PRIMER, rough=0.32):
        """Chips: first a lighter rim of torn paint, then primer, then metal.
        They come in stretches, a third of an edge or so, and never within a
        face, however the noise falls."""
        f = 0.56 * self.edge + 0.24 * self.wide + 0.42 * (self.mid - 0.5) + 0.40 * (self.fine - 0.5) + 0.75 * (self.slow3 - 0.5) + self.contact
        k = 0.02 + 0.03 * np.clip(self.texel - 0.5, 0, 2)
        torn, bare = step(limit - 0.085 - k, limit - 0.085 + k, f), step(limit - k, limit + k, f)
        if primer is not None:
            self.mix(torn, primer, 0.72, 0, 0)
        else:
            bare = torn
        stained = np.asarray(core, np.float32) * (0.55 + 0.45 * self.fine)[:, None]
        self.mix(bare, stained, rough + 0.16 * (1 - self.fine), 1, 0)
        self.height -= 0.09 * torn + 0.05 * bare
        self.worn = torn
        # The paint around a chip and along edges is rubbed: a little lighter and smoother.
        rub = np.clip(0.5 * self.wide + 0.4 * self.edge, 0, 1) * (1 - torn) * (0.35 + 0.65 * self.mid)
        self.base *= (1 + 0.28 * rub)[:, None]
        self.rough -= 0.07 * rub

    def scuffs(self, amount=1.0):
        """Broad matt marks, along the way that the part moves."""
        s = step(0.60, 0.80, self.streak) * step(0.45, 0.70, self.slow2) * amount
        self.base *= (1 + 0.16 * s)[:, None]
        self.rough += 0.09 * s


def powder(w, base, rough, core=STEEL, limit=0.965):
    w.coat(base, rough)
    team = team_area(w)
    if team is not None:
        # The paint of the team lies on top, a tenth of a millimetre thick.
        # Fresh from far away, where little of it is left to tell the teams by.
        plain = atlas.PAINT * (1.30 if w.far else 1.05) * (1 + 0.16 * (w.slow - 0.5) + 0.10 * (w.mid - 0.5) + 0.05 * (w.tone - 0.5))
        w.mix(team, np.repeat(plain[:, None], 3, 1), 0.47 + 0.10 * (w.slow2 - 0.5), 0, 1)
        w.height += 0.08 * team
    # No pressed or cast plate is quite flat.
    w.height += 0.55 * w.slow2 + 0.16 * w.mid + 0.03 * w.fine
    w.scuffs()
    w.wear(core, limit)
    scratch(w)


def team_area(w):
    """1 where the team's paint is, over about a texel to 0."""
    k = w.look
    grow = 19.0 if w.far else 0.0
    soft = np.maximum(w.texel * 0.6, 0.35)
    if k.get("team") is True:
        d = np.full(len(w.p), -50.0)
    elif "team_y" in k or "team_world" in k:
        low, high = k.get("team_y") or k["team_world"]
        y = w.l[:, 1] if "team_y" in k else w.p[:, 1]
        # Laid along a tape, by hand.
        wave = 0.5 * np.sin(w.p[:, 0] * 0.021 + w.number)
        d = np.maximum(low - grow - y, y - high - grow) + wave
    elif "team_box" in k:
        d = np.min([to_box(w.l[:, :2], (a + c) / 2, (b + e) / 2, c - a + 2 * grow, e - b + 2 * grow, 5) for a, b, c, e in k["team_box"]], 0)
    else:
        return None
    return np.clip(0.5 - d / (2 * soft), 0, 1).astype(np.float32)


def scratch(w):
    """A few that one can count, straight, on the large plates only."""
    if w.far or len(w.p) < 4000 or not w.look.get("outline"):
        return
    rng = np.random.default_rng(1000 + w.number)
    q = w.l[:, :2]
    low, high = q.min(0), q.max(0)
    for _ in range(int(rng.integers(2, 6))):
        a = low + rng.random(2) * (high - low)
        turn = rng.normal(0.9, 0.5) * w.side
        long_ = rng.uniform(12, 55)
        d = to_segment(q, a, a + long_ * np.array([np.cos(turn), np.sin(turn)]))
        line = np.clip(1.15 - d / np.maximum(0.45, 0.8 * w.texel), 0, 1) * step(0.25, 0.5, w.fine)
        w.mix(0.75 * line, np.asarray(PRIMER) * 1.1, 0.5, 0, 0)
        w.height -= 0.05 * line


def anodised(w):
    w.coat((0.030, 0.031, 0.033), 0.42, 0.06)
    # Rings from the lathe, or the fine lines of a mill.
    if not w.look.get("outline"):
        ring = noise(np.stack([w.l[:, 1] * 2.2, 0 * w.l[:, 0], 0 * w.l[:, 0]], 1), 1.0, 3)
        w.rough += 0.10 * (ring - 0.5)
        w.base *= (1 + 0.10 * (ring - 0.5))[:, None]
    w.wear(ALUMINIUM, 0.98, None, 0.30)


def steel(w):
    streak = noise(np.stack([np.arctan2(w.l[:, 0], w.l[:, 2]) * 9, w.l[:, 1] * 0.05, 0 * w.l[:, 0]], 1), 1.0, 9)
    w.base[:] = np.asarray(STEEL, np.float32) * (0.80 + 0.22 * streak + 0.10 * (w.slow - 0.5))[:, None]
    w.rough[:] = 0.24 + 0.12 * streak + 0.08 * w.mid
    w.metal[:] = 1


def polymer(w, base=(0.018, 0.0185, 0.0195)):
    w.coat(base, 0.55, 0.06)
    rub = np.clip(0.75 * w.edge + 0.5 * w.wide + 0.6 * (w.mid - 0.5) + 2 * w.contact, 0, 1)
    w.base += 0.016 * rub[:, None]
    w.rough -= 0.15 * rub


def rubber(w):
    w.coat((0.012, 0.012, 0.0125), 0.80, 0.10)
    # Bends turn grey where it stretches.
    crest = np.clip(w.curve * 6, 0, 1)
    w.base += 0.009 * crest[:, None] * (0.4 + 0.6 * w.mid[:, None])


def ripstop(w):
    w.coat((0.084, 0.093, 0.058), 0.80, 0.10)
    q = w.l[:, :2]
    # A thicker thread every 6 mm, both ways, and cloth that is never flat.
    pull = np.stack([noise(w.p, 23, 41), noise(w.p, 23, 42)], 1) * 2.4
    g = np.abs(((q + pull) / 6.0) % 1 - 0.5) * 6
    seen = np.clip(1.6 - w.texel, 0, 1)
    thread = np.clip(1 - g.min(1) / 0.55, 0, 1) * seen
    w.height += 0.07 * thread
    w.base *= (1 + 0.13 * thread)[:, None]
    crease = 1 - np.abs(2 * rough_noise(w.p, (26, 15, 20), 60 + w.number % 7) - 1)
    w.height += 0.9 * step(0.70, 1.0, crease) + 0.5 * (w.mid - 0.5)
    # Sun and rubbing bleach what stands out.
    out = np.clip(0.8 * w.edge + 0.6 * w.wide + 8 * np.clip(w.curve, 0, 0.1), 0, 1)
    w.base *= (1 + 0.30 * out * (0.4 + 0.6 * w.mid))[:, None]


def webbing(w):
    w.coat((0.108, 0.106, 0.069), 0.82, 0.09)
    # Woven across, with a pair of firm lines beside each edge.
    long_ = w.l[:, 1] if w.look.get("tape") else w.l[:, 0]
    across = w.l[:, 0] if w.look.get("tape") else w.l[:, 1]
    wave = np.sin(long_ * 2 * np.pi / 2.5)
    seen = np.clip(1.5 - w.texel, 0, 1)
    w.height += 0.10 * wave * seen
    w.base *= (1 + 0.08 * wave * seen)[:, None]
    if w.look.get("outline") and not w.look.get("tape"):
        inside, _ = to_outline(w.l[:, :2], w.look["outline"])
        across = None
        rim = np.clip(1 - np.abs(inside - 3.2) / 0.7, 0, 1)
    else:
        rim = np.clip(1 - np.abs(np.abs(across) - (w.look["tape"] / 2 - 4)) / 0.8, 0, 1) if w.look.get("tape") else 0
    w.height -= 0.16 * rim * seen
    w.base *= (1 - 0.16 * rim * seen if np.ndim(rim) else np.ones(len(w.p)))[:, None]
    pitch = w.look.get("molle")
    if pitch:
        # Bars of thread hold the loops down.
        d = np.abs((w.l[:, 0] - pitch[1]) % pitch[0] - pitch[0] / 2)
        bar = np.clip(1.4 - d / 1.4, 0, 1)
        zig = 0.6 + 0.4 * np.sin(w.l[:, 1] * 2 * np.pi / 1.8)
        w.height += -0.45 * np.exp(-(d / 4.0) ** 2) + 0.35 * bar * zig * seen
        w.base *= (1 - 0.30 * bar)[:, None]
        w.shade *= 1 - 0.30 * np.exp(-(d / 3.0) ** 2)
    w.base *= (1 + 0.25 * np.clip(w.edge + 0.5 * w.wide, 0, 1) * (0.3 + 0.7 * w.mid))[:, None]


def leather(w):
    w.coat((0.150, 0.108, 0.071), 0.62, 0.12)
    crease = 0
    if w.look["name"] == "finger":
        # Folds across the joints, and a seam along the side.
        long_ = w.l[:, 1]
        for k, at in enumerate((24, 52, 78)):
            crease = crease + np.exp(-((long_ - at - 1.5 * np.sin(w.l[:, 0] * 0.35 + k)) / 1.1) ** 2) + 0.6 * np.exp(-((long_ - at - 5) / 0.9) ** 2)
        seam = np.abs(w.l[:, 2] + 2)
        w.height -= 0.35 * np.exp(-(seam / 0.9) ** 2) * (w.l[:, 0] > 0)
        w.shade *= 1 - 0.25 * np.exp(-(seam / 1.3) ** 2) * (w.l[:, 0] > 0)
    else:
        crease = step(0.72, 0.95, 1 - np.abs(2 * rough_noise(w.p, (16, 9, 12), 71) - 1))
    w.height -= 0.55 * crease
    w.shade *= 1 - 0.25 * np.clip(crease, 0, 1)
    rub = np.clip(0.5 * w.edge + 0.7 * step(0.45, 0.75, w.slow), 0, 1)
    w.base *= (1 - 0.35 * rub * w.mid)[:, None]
    w.rough -= 0.16 * rub


def lamp(w, base, rough):
    w.base[:] = base
    w.rough[:] = rough


COATS = {
    "Basalt": lambda w: powder(w, (0.067, 0.077, 0.089), 0.48),
    "Parkerized": lambda w: powder(w, (0.027, 0.030, 0.034), 0.50, limit=1.02),
    "Hazard": lambda w: powder(w, (0.126, 0.096, 0.061), 0.58),
    "Iron": anodised, "Titanium": steel, "Polymer": polymer, "Nitride": lambda w: polymer(w, (0.021, 0.0215, 0.023)), "Gasket": rubber,
    "Ripstop": ripstop, "Weave": webbing, "Leather": leather,
    "Copper": lambda w: polymer(w, (0.215, 0.058, 0.028)),
    "Beacon": lambda w: lamp(w, (1.0, 0.132, 0.009), 0.25), "Emitter": lambda w: lamp(w, (1.0, 0.61, 0.19), 0.20),
    "Obsidian": lambda w: lamp(w, (0.012, 0.017, 0.027), 0.17),
}
BRIGHT = ("Beacon", "Emitter", "Obsidian")


# ---- What is cut into a piece, sewn or printed on it ----

def groove(w, d, wide=1.7, deep=1.1):
    """A gap at the distance d: its walls, its shadow, and the dirt in it."""
    wide = np.maximum(wide, 1.5 * w.texel)
    f = np.exp(-(d / (0.55 * wide)) ** 2)
    w.height -= deep * f
    w.shade *= 1 - 0.62 * np.exp(-(d / (0.8 * wide)) ** 2)
    w.mix(0.75 * f, DIRT, 0.8, 0, 0)
    # Its rims are the first to lose their paint.
    rim = np.exp(-((d - 1.05 * wide) / (0.35 * wide)) ** 2) * step(0.62, 0.86, 0.55 * w.mid + 0.55 * w.fine)
    w.mix(0.55 * rim, np.asarray(PRIMER), 0.5, 0, 0)


def slot(w, d):
    """An opening: a rounded rim and nothing but dark behind it."""
    rim = np.clip(1 - np.abs(d) / 1.4, 0, 1)
    inside = np.clip(0.5 - d / np.maximum(1.2 * w.texel, 0.6), 0, 1)
    w.height -= 2.2 * (1 - step(-1.6, 1.0, d))
    w.mix(0.35 * rim * step(0.4, 0.7, w.fine), np.asarray(STEEL) * 0.6, 0.4, 0.6, 0)
    w.mix(inside, (0.006, 0.006, 0.007), 0.85, 0, 0)
    w.shade *= 1 - 0.72 * inside


def stitches(w, d, along, pitch=4.6):
    """A seam at the distance d from its line."""
    seen = np.clip(1.7 - w.texel, 0, 1)
    phase = np.abs((along / pitch) % 1 - 0.5) * pitch
    thread = np.clip(1.3 - np.hypot(d, np.maximum(phase - 1.25, 0)) / 0.62, 0, 1) * seen
    w.height += -0.45 * np.exp(-(d / 1.6) ** 2) + 0.42 * thread
    w.base *= (1 - 0.18 * np.exp(-(d / 1.3) ** 2))[:, None]
    w.mix(0.75 * thread, (0.150, 0.150, 0.118), 0.75, 0, 0)


def mark(w, kind, text, x, y, size, ink, turn=0):
    """A word or a sign, stencilled, rubbed off here and there."""
    if w.far and size < 12:
        return
    # The game's X runs to the left of who looks along Z, so words are written
    # backwards here. A left limb is a mirrored right one, and they are not.
    q = np.stack([(x - w.l[:, 0]) * w.side, w.l[:, 1] - y], 1)
    if turn:
        q = np.stack([q[:, 1], -q[:, 0]], 1)
    q = q / size
    here = (np.abs(q) < (6, 1.2)).all(1) & (w.facing > 0.5)
    if not here.any():
        return
    q = q[here]
    aa = 0.8 * w.texel[here] / size
    if kind == "text":
        a = LETTERS.at(text, q[:, 0], q[:, 1] + 0.5)
    elif kind == "arrow":
        stem = np.maximum(np.abs(q[:, 0]) - 0.13, np.abs(q[:, 1] + 0.2) - 0.3)
        head = np.maximum(np.abs(q[:, 0]) * 0.86 + (q[:, 1] - 0.5) * 0.5, 0.05 - q[:, 1])
        a = np.clip(0.5 - np.minimum(stem, head) / (2 * aa), 0, 1)
    else:
        r = np.maximum(np.abs(q[:, 0]) * 0.866 + (q[:, 1] + 0.12) * 0.5, -(q[:, 1] + 0.12)) - 0.28
        bang = np.minimum(np.maximum(np.abs(q[:, 0]) - 0.045, np.abs(q[:, 1] - 0.06) - 0.16), np.hypot(q[:, 0], q[:, 1] + 0.22) - 0.055)
        ring = np.maximum(r, -(r + 0.10))
        a = np.clip(0.5 - np.minimum(ring, bang) / (2 * aa), 0, 1)
    worn = step(0.22, 0.36, 0.6 * w.mid[here] + 0.4 * w.fine[here]) * step(-0.05, 0.10, 1.0 - w.wide[here] - w.edge[here])
    cover = np.zeros(len(w.p), np.float32)
    cover[here] = a * worn * (0.95 if ink != "etch" else 0.8)
    # Paint has worn through to metal here: the word went with it.
    cover *= 1 - np.clip(w.metal, 0, 1) * (ink != "etch")
    w.mix(cover, np.asarray(INKS[ink]) * (0.9 + 0.2 * w.slow)[:, None], 0.55, 0, 0)


def fittings(w):
    k = w.look
    q = w.l[:, :2]
    for i, line in enumerate(k.get("grooves", ())):
        groove(w, np.where(w.facing > 0.2, to_segment(q, *line), 99))
    if "part_line" in k and k.get("outline"):
        inside, _ = to_outline(q, k["outline"])
        groove(w, np.where(w.facing > 0.4, np.abs(inside - k["part_line"]), 99), 1.2, 0.8)
    for y in [*k.get("grooves_y", ()), *k.get("grooves_t", ())]:
        groove(w, np.abs(w.l[:, 1] - y), 1.4, 1.0)
    for z in k.get("grooves_z", ()):
        groove(w, np.where(w.facing < 0.5, np.abs(w.l[:, 2] - z), 99), 2.0, 1.4)
    for y, wide, deep in k.get("grooves_world", ()):
        up = np.sqrt(np.maximum(1 - w.n[:, 1] ** 2, 0.05))
        groove(w, np.abs(w.p[:, 1] - y) / up, wide, deep)
    for x in k.get("grooves_x", ()):
        groove(w, np.where(w.n[:, 1] > 0.25, np.abs(np.abs(w.p[:, 0]) - x), 99))
    if "grooves_x_at" in k:
        groove(w, np.where(w.n[:, 1] > 0.1, np.abs(np.abs(w.p[:, 0]) - k["grooves_x_at"]), 99))
    for x, y, wide, tall in k.get("slots", ()):
        slot(w, np.where(w.facing > 0.4, to_box(q, x, y, wide, tall, min(wide, tall) / 2.2), 99))
    for z, y in k.get("pins", ()):
        d = np.hypot(q[:, 0] - z, q[:, 1] - y)
        w.mix((d < 4.2) * 0.9, np.asarray(STEEL) * 0.45, 0.42, 1, 0)
        groove(w, np.where(np.abs(w.facing) > 0.6, np.abs(d - 4.6), 99), 0.9, 0.5)
    if "ribs_y" in k:
        pitch, deep = k["ribs_y"]
        wave = np.cos(2 * np.pi * w.p[:, 1] / pitch)
        w.height += deep * 0.5 * np.sign(wave) * np.abs(wave) ** 0.7
        w.shade *= 1 - 0.45 * np.clip(-wave, 0, 1) ** 2
        w.base += 0.006 * np.clip(wave, 0, 1)[:, None]
    if "ribs_plate" in k:
        pitch, deep = k["ribs_plate"]
        d = np.abs((q[:, 1] / pitch) % 1 - 0.5) * pitch
        groove(w, np.where(w.facing > 0.3, d, 99), 1.8, deep)
    if k.get("ribs_grip"):
        d = np.abs((q[:, 1] / 6.5) % 1 - 0.5) * 6.5
        w.height -= 0.6 * np.exp(-(d / 1.0) ** 2) * (np.abs(w.l[:, 2] - 22) > 12)
    if "teeth" in k:
        d = np.abs((q[:, 1] / k["teeth"]) % 1 - 0.5) * k["teeth"]
        cut = np.where(w.l[:, 2] > 9, np.clip((2.7 - d) / np.maximum(w.texel, 0.5) + 0.5, 0, 1), 0)
        w.height -= 2.6 * (1 - step(1.2, 3.0, d)) * (w.l[:, 2] > 9)
        w.mix(0.6 * cut, DIRT, 0.8, 0, 0)
        w.shade *= 1 - 0.55 * cut
    if k.get("lugs"):
        # The tread, seen from the side.
        run = np.where(np.abs(w.n[:, 2]) > np.abs(w.n[:, 0]), w.p[:, 0], w.p[:, 2])
        d = np.abs((run / 24) % 1 - 0.5) * 24
        groove(w, np.where((w.p[:, 1] < 21) & (np.abs(w.n[:, 1]) < 0.7), d, 99), 5.5, 3.0)
        groove(w, np.abs(w.p[:, 1] - 23), 2.2, 1.2)
    if "hem" in k:
        inside, along = to_outline(q, k["outline"])
        on = w.facing > 0.35
        for d in (k["hem"], k["hem"] + 3.6):
            stitches(w, np.where(on, np.abs(inside - d), 99), along)
    if "band_y" in k:
        low, high = k["band_y"]
        a = np.clip((np.minimum(w.l[:, 1] - low, high - w.l[:, 1])) / np.maximum(w.texel, 0.4) + 0.5, 0, 1) * step(0.24, 0.4, w.mid)
        w.mix(0.85 * a, np.asarray(INKS["white"]) * 0.8, 0.5, 0, 0)
        for y in (low + 5, high - 5):
            w.mix(0.8 * (np.abs(w.l[:, 1] - y) < 1.4) * a, INKS["ink"], 0.5, 0, 0)
    for m in k.get("marks", ()):
        if m[0] == "text" and not k.get("outline"):
            continue
        mark(w, *m)


# ---- What the world leaves on it ----

def weather(w):
    soft = w.material in ("Ripstop", "Weave", "Leather")
    shut = np.clip((0.80 - w.open * w.shade) * 1.5, 0, 1)
    # Dirt settles where nothing wipes it off.
    w.mix(shut * (0.35 + 0.55 * w.mid) * (0.45 if soft else 0.75), np.asarray(DIRT) * (1.6 if soft else 1), 0.80, 0, 0)
    # What rain and hands leave: streaks down the plates, thicker towards their foot.
    if w.material in ("Basalt", "Parkerized", "Hazard"):
        run = step(0.50, 0.85, 0.75 * w.streak + 0.35 * w.slow3) * np.clip(1 - np.abs(w.n[:, 1]) * 1.2, 0, 1)
        w.mix(0.34 * run, np.asarray(DIRT) * 1.5, 0.66, 0, None)
        w.paint *= 1 - 0.30 * run
    # Dust from the floor: the feet have most, and it is gone at the knee.
    up = np.clip(w.n[:, 1] * 1.25 - 0.25, 0, 1)
    legs = np.clip(1 - w.p[:, 1] / 520, 0, 1) if w.part[:-1] in ("Shin", "Foot", "Thigh") else 0
    kicked = legs ** 1.6 * (0.10 + 0.80 * step(0.34, 0.80, 0.55 * w.slow3 + 0.5 * w.mid)) * (0.50 + 0.50 * np.maximum(up, 1.4 * shut))
    lying = up * step(0.35, 0.85, 0.7 * w.slow2 + 0.4 * w.mid) * (0.30 if w.part in ("Torso", "ArmL", "ArmR", "Head", "Pelvis") else 0.12)
    dust = np.clip(0.80 * kicked + lying * w.open, 0, 0.60) * (1 - 0.6 * w.edge)
    w.mix(dust, np.asarray(DUST) * (0.85 + 0.3 * w.fine)[:, None], 0.90, 0, None)
    w.paint *= 1 - 0.75 * dust
    # Grease leaves the joints and runs down.
    wet = 0
    p = np.concatenate([np.abs(w.p[:, :1]), w.p[:, 1:]], 1)
    if w.part not in ("Carbine", "Head"):
        for x, y, z, reach in GREASE:
            if reach:
                d = (p - (x, y, z)) / (reach, reach, reach)
                below = np.where(d[:, 1] < 0, d[:, 1] * 0.55, d[:, 1] * 1.3)
                r = np.sqrt(d[:, 0] ** 2 + below ** 2 + d[:, 2] ** 2)
                wet = np.maximum(wet, np.clip(1 - r, 0, 1) * step(0.45, 0.62, w.streak + 0.35 * (w.mid - 0.5) + 0.25 * np.clip(0.6 - r, 0, 1)))
    if w.material == "Titanium":
        wet = np.maximum(wet, 0.35 * step(0.55, 0.75, w.slow))
    if np.ndim(wet):
        wet = np.clip(1.5 * wet, 0, 0.8) * (0.5 if soft else 1)
        w.base *= (1 - 0.72 * wet)[:, None]
        w.base += np.asarray(OIL, np.float32) * wet[:, None]
        w.rough += (0.27 - w.rough) * 0.85 * wet
        w.paint *= 1 - 0.5 * wet
    # Rain and coolant leave tracks under the vents of the back.
    if w.part == "Torso" and w.material in ("Basalt", "Parkerized"):
        behind = (w.p[:, 2] < -200) & (w.p[:, 1] < 1345)
        track = behind * step(0.62, 0.80, w.streak) * np.clip((1345 - w.p[:, 1]) / 20, 0, 1) * 0.5
        w.mix(track, np.asarray(DUST) * 0.55, 0.75, 0, None)
    if w.part == "Carbine":
        z = w.p[:, 2]
        if w.look["name"] == "muzzle":
            heat = step(735, 850, z)
            tint = np.stack([0.30 - 0.10 * heat, 0.24 - 0.02 * heat, 0.20 + 0.10 * heat], 1) * 0.55
            w.mix(0.6 * step(738, 760, z), tint, 0.38, 1, 0)
            soot = np.clip(step(770, 850, z) * (0.35 + 0.75 * w.mid), 0, 0.92)
            w.mix(soot, (0.014, 0.013, 0.012), 0.82, 0, 0)
        elif w.look["name"] == "port":
            w.mix(0.5 * w.mid, (0.014, 0.013, 0.012), 0.7, 0, 0)


def small(w, x, a, b, names):
    """The screws and other small shapes on a piece, over what lies under them."""
    share = x.other[a:b]
    if not (share > 0).any():
        return
    kind = x.material[a:b]
    fixed = np.zeros((len(share), 5), np.float32)
    for i, name in enumerate(names):
        here = kind == i
        if not here.any():
            continue
        if name == "Titanium":
            v = np.concatenate([np.asarray([0.27, 0.262, 0.245]) * (0.7 + 0.6 * w.fine[here, None]), 0.36 + 0.2 * w.mid[here, None], np.ones((here.sum(), 1))], 1)
        elif name == "Iron":
            v = np.concatenate([np.asarray([0.10, 0.102, 0.105]) * (0.8 + 0.4 * w.fine[here, None]), 0.45 + 0.1 * w.mid[here, None], np.zeros((here.sum(), 1))], 1)
        else:
            v = np.concatenate([np.asarray([0.040, 0.041, 0.043]) * (0.8 + 0.4 * w.fine[here, None]), 0.5 + 0.1 * w.mid[here, None], np.zeros((here.sum(), 1))], 1)
        # The recess of a screw holds dirt, its rim is bare.
        dirt = np.clip(-w.curve[here] * 1.2, 0, 0.8)
        v[:, :3] *= (1 - 0.75 * dirt)[:, None]
        fixed[here] = v
    share = np.clip(share * 1.0, 0, 1)
    w.mix(share, fixed[:, :3], fixed[:, 3], fixed[:, 4], 0)
    w.height *= 1 - share


def paint(x, geometry, items, size, folder):
    p = x.place
    print("noise", flush=True)
    fields = {
        "slow": rough_noise(p, 95, 1), "slow2": rough_noise(p, 60, 2), "slow3": rough_noise(p, 38, 8), "mid": rough_noise(p, 15, 3), "fine": rough_noise(p, 3.6, 4, 2),
        "streak": rough_noise(p, (7, 85, 7), 5, 2),
    }
    contact = np.zeros(len(p), np.float32)
    for cx, cy, cz, reach, much in CONTACT:
        d = np.sqrt((np.abs(p[:, 0]) - cx) ** 2 + (p[:, 1] - cy) ** 2 + (p[:, 2] - cz) ** 2) / reach
        contact = np.maximum(contact, much * np.clip(1.4 - d, 0, 1))
    fields["contact"] = contact

    def image(values):
        out = np.zeros(size * size, np.float32)
        out[x.where] = values
        return out.reshape(size, size)

    # How far apart the edges look in texels depends on the density; the blur is
    # of about 1 and 5 mm on the near mesh.
    edge = image(x.edge)
    fields["edge"] = np.clip(1.25 * soften(edge, x.known, 1.0).reshape(-1)[x.where], 0, 1)
    fields["wide"] = np.clip(1.8 * soften(edge, x.known, 5.0).reshape(-1)[x.where], 0, 1)
    fields["curve"] = curvature(x, size)
    v, normal, uv, corner = geometry
    fields["facing"] = facing(x, items)
    print("coats", flush=True)
    n = len(p)
    base, rough, metal, mask, height, shade = np.zeros((n, 3), np.float32), *(np.zeros(n, np.float32) for _ in range(5))
    for i, item in enumerate(items):
        a, b = x.ends[i], x.ends[i + 1]
        if a == b:
            continue
        # The far robot's pieces take their tone from the near one's.
        key = f"{item[0]} {item[2].get('name')} {np.round(p[a:b].mean(0) / 60).astype(int).tolist()[1]}"
        w = Work(x, fields, a, b, item, sum(ord(c) * (k + 3) for k, c in enumerate(key)) % 9973)
        COATS[w.material](w)
        if w.material not in BRIGHT:
            fittings(w)
            weather(w)
            small(w, x, a, b, x.names)
        base[a:b], rough[a:b], metal[a:b], mask[a:b], height[a:b], shade[a:b] = w.base, w.rough, w.metal, w.paint, w.height, w.shade
    on = np.array([i[1] in ("Basalt", "Parkerized", "Hazard") for i in items])[x.owner] & (fields["edge"] > 0.6)
    print(f"on edges {100 * (metal[on] > 0.5).mean():.0f}% bare; relief", flush=True)
    glass = np.zeros(n, bool)
    for i, item in enumerate(items):
        if item[1] in BRIGHT:
            glass[x.ends[i]:x.ends[i + 1]] = True
    wanted = np.where(glass[:, None], x.smooth, x.normal)
    xy = atlas.encode_normals(v.reshape(-1, 3), uv.reshape(-1, 2), corner, x.triangle, x.smooth, wanted)
    slope = xy / np.sqrt(np.maximum(1 - (xy ** 2).sum(1), 0.05))[:, None]
    slope -= np.where(glass[:, None], 0, gradient(x, height, size))
    slope *= np.minimum(1, 2.6 / np.maximum(np.linalg.norm(slope, axis=1), 1e-6))[:, None]
    xy = slope / np.sqrt(1 + (slope ** 2).sum(1))[:, None]
    # Around a screw it is dark.
    other = image(x.other)
    ring = np.clip(2.2 * (soften(other, x.known, 1.8).reshape(-1)[x.where] - x.other), 0, 1)
    open_ = np.clip(1.06 * x.open, 0, 1) ** 0.9 * shade * (1 - 0.45 * ring)
    open_ = np.where(glass, 1, np.clip(open_, 0.10, 1))
    # Never both: a texel is paint, or partly metal.
    metal = np.where(mask > 0.02, np.where(mask > 0.5, 0, metal), metal)
    mask = np.where(metal > 0.02, 0, mask)

    def full(values):
        out = np.zeros((size * size, *values.shape[1:]), np.float32)
        out[x.where] = values
        return out.reshape(size, size, *values.shape[1:])

    atlas.save_maps(folder, "kiln", x.known, full(np.clip(base, 0.003, 1)), full(np.clip(rough, 0.14, 0.96)), full(xy.astype(np.float32)),
                    full(open_.astype(np.float32)), full(np.clip(metal, 0, 1)), full(np.clip(mask, 0, 1)))
    near = np.array([i[3] == 1 for i in items])[x.owner]
    luma = base @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    for name in dict.fromkeys(i[1] for i in items):
        here = np.array([i[1] == name for i in items])[x.owner] & near
        print(f"  {name:11s} base {np.round(base[here].mean(0), 3)} luma {luma[here].mean():.3f} rough {rough[here].mean():.2f} metal {metal[here].mean():.2f} "
              f"paint {mask[here].mean():.2f} open {open_[here].mean():.2f}")


def facing(x, items):
    """How much a texel looks along Z of its piece's own frame: 1 on the face of
    a plate, 0 on its rim."""
    c = x.corners
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    n = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    # A left piece is a mirrored right one, and its triangles turn the other way.
    side = np.array([i[2].get("side", 1) for i in items])[x.owner]
    return n[x.triangle].astype(np.float32) * side


def neighbours(x, size, axis):
    """For each texel the one before and after it along an axis of the atlas, or
    itself where the chart ends."""
    index = np.full(size * size, -1, np.int64)
    index[x.where] = np.arange(len(x.where))
    y, c = np.divmod(x.where, size)
    out = []
    for d in (-1, 1):
        yy, cc = (y, np.clip(c + d, 0, size - 1)) if axis == 0 else (np.clip(y + d, 0, size - 1), c)
        k = index[yy * size + cc]
        here = np.arange(len(k))
        good = (k >= 0)
        good &= x.owner[np.maximum(k, 0)] == x.owner
        good &= np.linalg.norm(x.place[np.maximum(k, 0)] - x.place, axis=1) < 3.5 * x.texel
        out.append(np.where(good, k, here))
    return out


def gradient(x, height, size):
    out = np.zeros((len(height), 2), np.float32)
    for axis in (0, 1):
        a, b = neighbours(x, size, axis)
        here = np.arange(len(a))
        steps = (a != here).astype(np.float32) + (b != here)
        out[:, axis] = (height[b] - height[a]) / np.maximum(steps, 1) / x.texel
    return out


def curvature(x, size):
    """One over the radius, in 1/mm: above 0 on an edge, below in a corner."""
    out = np.zeros(len(x.where), np.float32)
    for axis in (0, 1):
        a, b = neighbours(x, size, axis)
        d = x.place[b] - x.place[a]
        out += np.einsum("ij,ij->i", x.normal[b] - x.normal[a], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-6)
    return np.clip(out, -2, 2)
