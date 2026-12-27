"""Build Kite-12 and the gloved hands that hold it, and bake their atlas.

    Blender -b --factory-startup --python-exit-code 1 --python tools/kite.py [-- <folder for the maps>]

Writes assets/arena/kite.glb and, with a folder, the two maps kite_*.rgba for
`pack_materials gear`. The same command writes the same bytes.

Millimetres, +X right, +Y up, +Z to the muzzle, all parts in one bind space.
The names of the parts are the animation groups of viewmodel.metal, which bends
the fingers by where they lie, so the joints below are where it expects them.
What the drawings are made of is in gear_shape.py, what is stamped, sewn and
painted on them in gear_paint.py.
"""

import math
import sys
import time
from math import pi
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gear_atlas as atlas
import gear_paint as gp
from gear_paint import DARK, Ink, Panel, Seam, Stamp, groove, knurl, pin, ramp, rect, ribs, scratches, screw, text
from gear_shape import (Curve, Drum, Frame, Model, box, cull, layout, octagon, rounded, slot, tree_of, unit, view, visibility,
                        write_glb)
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
SIZE = 4096
PARTS = ["Frame", "Lens", "Bolt", "Magazine", "Trigger", "Support", "Finger0", "Finger1", "Finger2", "Finger3",
         "Thumb", "Grip", "Middle", "Ring", "Little", "Index"]

# What a part has without the atlas: mean colour, metallic, roughness.
MATERIALS = {
    "Anodized": ((0.105, 0.108, 0.112), 0.0, 0.46),
    "AnodizedNear": ((0.072, 0.074, 0.078), 0.0, 0.50),
    "Nitride": ((0.075, 0.077, 0.073), 0.1, 0.55),
    "Cerakote": ((0.240, 0.190, 0.132), 0.0, 0.58),
    "Polymer": ((0.050, 0.051, 0.053), 0.0, 0.55),
    "Gasket": ((0.028, 0.028, 0.028), 0.0, 0.80),
    "Brass": ((0.66, 0.46, 0.21), 1.0, 0.28),
    "Leather": ((0.115, 0.084, 0.056), 0.0, 0.60),
    "Weave": ((0.055, 0.057, 0.054), 0.0, 0.85),
    "Ripstop": ((0.082, 0.090, 0.066), 0.0, 0.81),
    "Counter": ((0.010, 0.030, 0.040), 0.0, 0.15),
    "Glass": ((0.020, 0.180, 0.230), 0.17, 0.13),
}
WHITE = Ink((0.70, 0.69, 0.65), 0.55, worn=0.06)
ETCH = Ink((0.36, 0.36, 0.35), 0.62, amount=0.85)
AMBER = Ink((0.75, 0.20, 0.025), 0.50, worn=0.08)
RED = Ink((0.55, 0.035, 0.02), 0.50, worn=0.10)

bpy.ops.wm.read_factory_settings(use_empty=True)
m = Model()


# --- Where hands rub, where it is hot --------------------------------------------

def ball(x, y, z, r, k=1.0):
    """1 at a place, falling to 0 at `r` mm."""
    return lambda t: k * ramp(r, 0.3 * r, np.sqrt(((t.pos - (x, y, z)) ** 2).sum(1)))


def either(*f):
    return lambda t: np.clip(sum(g(t) for g in f), 0, 1)


def muzzle(t):
    z = t.pos[:, 2]
    return 0.85 * ramp(905, 952, z) + 0.5 * ramp(0.0, -0.9, t.normal[:, 1]) * ramp(880, 940, z)


# --- Receiver ------------------------------------------------------------------------

m.part("Frame")

upper = rounded([(-36, -46), (36, -46), (40, -41), (40, 15), (22, 35), (-22, 35), (-40, 15), (-40, -41)], [2, 2, 2, 4, 4, 4, 4, 2], 2)
s = m.slab("Anodized", view("rear", 0, 0, 192), upper, 308, 1.8, grid=50, look="receiver")
s.set(touch=either(ball(-30, 25, 300, 60, 0.5), ball(-40, -44, 250, 40, 0.6)), wear=0.9)
slope = Frame((-31, 25, 0), (0, 0, -1), unit((20, 20, 0)))
s.stamp(groove([(-496, 0), (-196, 0)], slope.moved(v=9), 0.9, 0.5),
        ribs(slope, (-300, -9, -246, 5), 5.4, 1.5, "u", 0.5),
        scratches(slope, (-460, -10, -210, 10), 9, 3, 0.1, 0.5, (8, 40)))
# The lower half is a casting of its own, a little narrower.
low = [(212, -40), (212, -60), (228, -77), (380, -77), (380, -72), (484, -72), (492, -62), (498, -40)]
s = m.slab("Anodized", view("left", -37.5), rounded([(-z, y) for z, y in low], [1, 5, 6, 1, 1, 4, 4, 1], 2), 75, 1.8, look="receiver")
s.set(color=(0.088, 0.091, 0.096), rough=0.52, touch=ball(-40, -60, 285, 45, 0.8), oil=ball(-38, -46, 356, 26, 0.4))
for side, x in (("left", -37.5), ("right", 37.5)):
    f = view(side, x)
    k = -1 if side == "left" else 1
    s.stamp(pin(f, k * 233, -56, 5.2), pin(f, k * 489, -50, 5.0), pin(f, k * 316, -66, 2.8, 0.2), pin(f, k * 343, -56, 2.8, 0.2),
            groove([(k * 218, -45.5), (k * 494, -45.5)], f, 0.7, 0.35))
f = view("left", -37.5)
s.stamp(text("SAFE", f, -241, -57, 4.6, WHITE), text("FIRE", f, -303, -53.0, 4.6, Ink((0.85, 0.075, 0.04), 0.55, worn=0.06)),
        groove([(-254.5, -56.5), (-251.5, -57)], f, 1.0, 0.25, ink=WHITE), groove([(-275.5, -56.5), (-272.5, -57)], f, 1.0, 0.25, ink=RED),
        scratches(f, (-470, -74, -220, -44), 8, 5, 0.2, 0.7, (6, 26)))
# Selector: a hub and a lever that a thumb pushes.
hub = Frame((-37.5, -56.5, 264), (0, 0, -1), (0, 1, 0))
s = m.lathe("Nitride", hub, [(0, 8.6), (2.2, 8.6), (3.0, 7.8), (3.0, 0)], 24, look="steel").set(touch=0.7, wear=1.5)
s.stamp(screw(hub.moved(w=3), 0, 0, 3.2, "slot", turn=0.9))
lever = rounded([(-26, -3.2), (-24, 3.0), (-6, 6.5), (4, 5), (4, -5), (-6, -5.5)], [2, 2, 2, 3, 3, 2], 2)
m.slab("Nitride", hub.moved(w=5.4).turned(0.16), lever, 3.4, 0.8, draft=0.5, look="steel").set(touch=0.8, wear=1.6).stamp(
    ribs(hub.moved(w=5.4).turned(0.16), (-24, -2.6, -11, 3.6), 2.6, 0.8, "u", 0.5))
# Bolt catch and magazine button.
s = m.slab("Nitride", view("left", -41.5, -51, 356), rounded([(-9, -8), (9, -8), (9, 5), (5, 11), (-5, 11), (-9, 5)], 2, 2), 5, 1.0, draft=0.6, look="steel")
s.set(touch=0.7, wear=1.4).stamp(ribs(view("left", -41.5, -51, 356), (-7, -6, 7, 6), 2.8, 0.9))
s = m.lathe("Nitride", Frame((-37.5, -66, 366), (0, 0, -1), (0, 1, 0)), [(0, 7.2), (3.6, 7.2), (4.6, 6.2), (4.6, 0)], 24, look="steel")
s.set(touch=0.9, wear=1.4).stamp(knurl(view("left", -42.1, -66, 366), (-4.6, -4.6, 4.6, 4.6), 1.5, 0.5))

# Magazine well: a funnel with a wall, bare where magazines strike it.
well = Frame((0, -101, 432), (1, 0, 0), (0, 0, -1))
s = m.sheet("Anodized", well, box(85, 108, 9, 3), 56, 5.0, 1.3, look="receiver")
s.set(color=(0.088, 0.091, 0.096), rough=0.52, wear=1.3)
f = view("left", -42.5)
s.stamp(groove([(-476, -60), (-476, -66), (-388, -66), (-388, -60)], f, 1.0, 0.45),
        text("NEU", f, -432, -81.5, 13, Ink((0.30, 0.30, 0.29), 0.6, amount=0.8, worn=0.2), 0.45, 0.15, wall=0.3), text("NEU 0412-07", f, -432, -89.0, 4.2, ETCH, 0.08),
        scratches(f, (-478, -98, -386, -60), 7, 9, 1.2, 0.5, (6, 30)))
s = m.sheet("Anodized", Frame((0, -102.5, 432), (1, 0, 0), (0, 0, -1)), box(90, 113, 10, 3), 11, 7.4, 1.8, look="receiver")
s.set(color=(0.088, 0.091, 0.096), rough=0.50, wear=2.3)

# Trigger guard.
guard = [(298, -72), (300, -109), (312, -124), (361, -124), (373, -111), (377, -72), (370, -72), (366.5, -108), (357, -117.5), (316, -117.5),
         (307, -106), (305, -72)]
s = m.slab("Anodized", view("left", -9.5), rounded([(-z, y) for z, y in guard], [0, 6, 8, 8, 6, 0, 0, 5, 5, 5, 5, 0], 3), 19, 1.5, look="receiver")
s.set(color=(0.088, 0.091, 0.096), touch=0.4, wear=1.2)


# --- Side plates, bolt, charging handle -------------------------------------------------

def plate_outline(k):
    p = [(246, -24), (258, -38), (470, -38), (492, -24), (492, 7), (480, 17), (262, 17), (246, 3)]
    return rounded([(k * z, y) for z, y in p], 2.5, 2)


for k, side in ((-1, "left"), (1, "right")):
    f = view(side, k * 46)
    port = slot(134, 19, (k * 411, -4.5), 3) if k < 0 else rounded(box(96, 25, at=(k * 410, -3.5)), 4, 2)
    s = m.slab("Cerakote", f, plate_outline(k), 8, 1.4, [port], look="tan").set(wear=1.0)
    s.stamp(screw(f, k * 259, -25, 5.0, "star"), screw(f, k * 326, -28, 5.0, "star"), screw(f, k * 480, -26, 5.0, "star"),
            groove([(k * 252, 11.5), (k * 486, 11.5)], f, 0.9, 0.5), scratches(f, (min(k * 250, k * 488), -36, max(k * 250, k * 488), 15), 8, 21 + k, 0.1, 0.6, (6, 34),
                                                                             color=(0.36, 0.31, 0.24), rough=0.5))
    if k < 0:
        s.stamp(text("KITE-12", f, -266, -10.5, 11.5, Ink((0.028, 0.026, 0.023), 0.66, worn=0.06), 0.35, 0.145, align=1.0),
                text("CAL 6.2 x 38", f, -266, -18.5, 4.2, Ink((0.028, 0.026, 0.023), 0.66), 0.12, align=1.0),
                text("MOD 2", f, -404, -31.5, 4.2, Ink((0.028, 0.026, 0.023), 0.66), 0.12),
                groove([[(-448, -29.5), (-428, -29.5)], [(-428, -29.5), (-432, -27.0)], [(-428, -29.5), (-432, -32.0)]], f, 0.8, 0.12, ink=Ink((0.03, 0.028, 0.025), 0.66)))
        # Where the handle has slid for two years.
        s.set(touch=ball(-46, -5, 440, 60, 0.4), soot=ball(-46, 2, 476, 34, 0.35))
    else:
        s.set(soot=ball(46, -2, 440, 60, 0.7))
        m.slab("Nitride", view("right", 47.5), rounded([(338, -22), (354, -22), (354, 14), (346, 14)], 2, 2), 4, 0.8, draft=0.5, look="steel").set(wear=1.6)
    # A liner of steel around the slot, and the carrier that runs behind it.
    rim = rounded(box(143, 27, at=(k * 411, -4.5)), 7, 3) if k < 0 else rounded(box(105, 33, at=(k * 410, -3.5)), 6, 2)
    m.slab("Nitride", view(side, k * 47.6), rim, 4, 0.8, [port], back=False, look="steel").set(wear=1.5, oil=0.35)
    s = m.slab("Nitride", view(side, k * 41.2), box(140, 26, at=(k * 411, -4.5)), 1.0, 0.3, back=False, look="bare")
    s.set(color=(0.20, 0.20, 0.19), oil=0.8, rough=0.38, dust=0)
    s.stamp(groove([(k * 345, 2.4), (k * 476, 2.4)], view(side, k * 41.2), 1.2, 0.8), groove([(k * 345, -11), (k * 476, -11)], view(side, k * 41.2), 1.2, 0.8),
            scratches(view(side, k * 41.2), (min(k * 345, k * 476), -12, max(k * 345, k * 476), 3), 26, 31 + k, 0, 0.02, (20, 70), 0.16, 0.7, (0.5, 0.5, 0.48), 0.28, 1.0))
# Rear corners: cups for a sling.
for k, side in ((-1, "left"), (1, "right")):
    f = Frame((k * 53, 1, 224), *((0, 0, k), (0, 1, 0)))
    s = m.slab("Anodized", f, rounded([(-17, -13), (17, -13), (17, 12), (12, 17), (-12, 17), (-17, 12)], 3, 2), 15, 2.0, look="receiver", back=False).set(wear=1.3)
    s.stamp(text("QD", f, 0, -10.6, 3.0, ETCH, 0.08) if k < 0 else [])
    s = m.lathe("Nitride", f.moved(v=1.5), [(1.4, 11.2), (2.2, 10.4), (2.2, 8.2), (1.2, 7.2), (-6, 7.0), (-6, 0)], 28, look="steel").set(wear=2.0)

# --- Behind the receiver: end plate, castle nut, tube, stock ----------------------------------

axis = view("front", 0, 0, 0)
m.slab("Nitride", view("rear", 0, 0, 184), rounded([(-34, -44), (34, -44), (37.5, -39), (37.5, 13), (20, 33), (-20, 33), (-37.5, 13), (-37.5, -39)], 3, 2),
       8.5, 1.2, back=False, look="steel").set(wear=1.3)


def notches(a):
    q = np.abs(np.mod(a / (2 * pi) * 8, 1) - 0.5)
    return np.where(q < 0.13, 0.925, 1.0)


s = m.lathe("Nitride", axis, [(164, 29), (164, 34.6), (165.4, 36), (176, 36), (177.2, 34.8), (178.6, 34.8), (179.6, 36), (184, 36)], 64,
            flutes=notches, between=(1, 3), look="steel").set(wear=1.4)
s = m.lathe("Anodized", axis, [(47, 29), (100, 29), (135, 29), (165, 29)], 40, look="receiver").set(color=(0.092, 0.095, 0.100), rough=0.42, wear=0.5)
for i in range(4):
    # Seen from the left the figures stand along the tube.
    f = Frame((-29, -3, 150 - 14 * i), (0, 0, -1), (0, 1, 0))
    s.stamp(text(str(i + 1), f, 0, 0, 5.0, WHITE, 0.10, deep=(-6, 3), facing=0.7),
            groove([(5.4, -3), (5.4, 9)], f, 0.6, 0.12, ink=ETCH, deep=(-8, 3)))
s.stamp(scratches(view("left", -29), (-160, -14, -112, 14), 9, 41, 0.0, 0.06, (12, 46), 0.2, 0.5, (0.45, 0.46, 0.47), 0.3, 1.0))
stock = rounded([(-30, -52), (30, -52), (34, -44), (34, 12), (21, 34), (-21, 34), (-34, 12), (-34, -44)], [6, 6, 8, 12, 12, 12, 12, 8], 3)
s = m.slab("Polymer", view("rear", 0, 0, 47), stock, 71, 2.4, look="polymer").set(wear=0.8, touch=0.3)
f = view("left", -34)
s.stamp(groove([(-112, -46), (-112, 22)], f, 1.6, 0.8, deep=(-14, 3), facing=0.3), groove([(-107, -46), (-107, 22)], f, 1.6, 0.8, deep=(-14, 3), facing=0.3),
        text("NEU", f, -80, -24, 9, None, 0.5, 0.17, wall=0.35), ribs(f, (-100, -14, -52, 6), 5, 0.9, "u"))

# --- Rail ---------------------------------------------------------------------------------------

m.slab("Anodized", view("rear", 0, 0, 194), [(-19, 33), (19, 33), (19, 42.2), (-19, 42.2)], 584, 0.8, grid=60, look="rail").set(dust=1.6, dirt=0.9)
tooth = [(-19, 41.5), (19, 41.5), (24.4, 46.6), (24.4, 48.2), (19.6, 52.4), (-19.6, 52.4), (-24.4, 48.2), (-24.4, 46.6)]
for i in range(39):
    z = 203 + 15 * i
    if z < 307 or z > 442:
        s = m.slab("Anodized", view("rear", 0, 0, z - 4.9), tooth, 9.8, 0.95, look="rail").set(seed=i)
        n = i // 2 + 1
        if i % 2 == 0:
            s.stamp(text(f"{n:02d}", view("top", -13.5, 52.4, z), 0, -2.0, 4.0, WHITE, 0.12, 0.15))

# --- Fore-end ----------------------------------------------------------------------------------------

def lined(w, h, cut, r, segments, wall, at=(0, 0)):
    """An octagon with round corners, and the inside of a wall along it."""
    return (octagon(w, h, cut, r, segments, at),
            octagon(w - 2 * wall, h - 2 * wall, cut - wall * (2 - math.sqrt(2)), max(r - wall, 0.5), segments, at))


fore, fore_core = lined(73, 80, 18, 3.0, 2, 4.6)
start = Frame((0, 0, 508), (1, 0, 0), (0, 1, 0))


def around(profile, x, y):
    """Where on the way around a profile a point lies."""
    best, run, out = 1e9, 0.0, 0.0
    for a, b in zip(profile, np.roll(profile, -1, 0)):
        d = b - a
        n = math.hypot(*d)
        t = min(max((np.array((x, y)) - a) @ d / (n * n), 0), 1)
        e = np.linalg.norm(a + t * d - (x, y))
        if e < best:
            best, out = e, run + t * n
        run += n
    return out


holes = []
for x in (-36.5, 36.5):
    a = around(fore, x, 5)
    holes += [slot(12, 27, (a, 29 + 34.5 * i), 3) for i in range(7)]
for x, y in ((-27.5, 31), (27.5, 31)):
    a = around(fore, x, y)
    holes += [slot(7.5, 16, (a, 34 + 24.5 * i), 2) for i in range(9)]
for x, y in ((-27.5, -31), (27.5, -31)):
    a = around(fore, x, y)
    holes += [slot(8.5, 32, (a, 46 + 44 * i), 3) for i in range(5)]
s = m.sheet("Cerakote", start, fore, 266, 4.6, 1.3, holes, grid=66, look="tan", core=fore_core).set(wear=0.9, soot=lambda t: 0.4 * ramp(740, 776, t.pos[:, 2]))
f = view("left", -36.5)
s.stamp(groove([(-770, -10.5), (-514, -10.5)], f, 0.9, 0.5), groove([(-770, 16.5), (-514, 16.5)], f, 0.9, 0.5),
        screw(f, -516.5, 4.5, 4.0, "star"), screw(f, -765.5, 4.5, 3.4, "star"),
        text("NEU FORE-END 266", f, -640, -18.2, 4.2, Ink((0.028, 0.026, 0.023), 0.66), 0.1),
        scratches(f, (-770, -20, -514, 20), 10, 51, 0.05, 0.5, (8, 40), color=(0.36, 0.31, 0.24), rough=0.5))
m.lathe("Nitride", axis, [(495, 34), (495, 37.6), (496.4, 39), (506, 39), (507.4, 37.6), (507.4, 30)], 48, flutes=lambda a: np.where(np.mod(a / (2 * pi) * 12, 1) < 0.3, 0.95, 1.0),
        between=(1, 4), look="steel").set(wear=1.2)
# What shows through the slots: barrel, gas tube, and their hanger.
m.lathe("Nitride", axis, [(510, 17), (640, 17), (775, 17), (833, 17)], 24, look="steel").set(rough=0.5, dust=0.4)
m.lathe("Nitride", view("front", 0, 25, 0), [(510, 5.2), (640, 5.2), (790, 5.2)], 12, look="bare").set(color=(0.24, 0.235, 0.22))
s = m.slab("Nitride", view("rear", 0, 0, 784), rounded([(-14, -23), (14, -23), (23, -13), (23, 12), (13, 32), (-13, 32), (-23, 12), (-23, -13)], 3, 2), 23, 1.4, look="steel")
s.set(wear=1.2, soot=0.35).stamp(screw(view("left", -23, 0, 0), -790, -2, 2.6), screw(view("left", -23, 0, 0), -801, -2, 2.6))

# --- Suppressor ----------------------------------------------------------------------------------------

grooves = []
for i in range(7):
    z = 868 + 9.5 * i
    grooves += [(z, 28), (z + 1.2, 26.7), (z + 3.0, 26.7), (z + 4.2, 28)]
s = m.lathe("Nitride", axis, [(810, 17), (810, 23), (812, 25), (828, 25), (830, 23.5), (832.5, 23.5), (833.5, 27), (835, 28.4), (855, 28.4), (856.4, 27.2), (858, 25.8), (860, 25.8),
                              (861.2, 28)] + grooves + [(937, 28), (938.4, 26.9), (940, 26.9), (941.2, 28), (948.5, 28), (951.5, 25)], 40, look="can")
s.set(wear=1.1, soot=muzzle)
s.stamp(knurl(Drum(axis, 28.4), (-89, 837, 89, 853.5), 2.4, 0.6))
s = m.lathe("Nitride", axis, [(951.5, 25), (951.5, 12), (948, 9.2), (936, 8.6), (936, 0)], 40, look="can").set(soot=1.0)
# Front sight, folded up. It stands below the reticle in the optic's picture, so
# it is matt black and not worn: nothing there may catch the eye.
matt = {"color": (0.030, 0.030, 0.029), "rough": 0.80, "wear": 0.12, "dust": 0.0}
s = m.slab("Anodized", view("rear", 0, 0, 727), rounded([(-26, 45), (26, 45), (26, 50), (20, 58.5), (-20, 58.5), (-26, 50)], 1.5, 1), 32, 1.2, look="rail").set(wear=1.3)
s.stamp(screw(view("left", -26, 0, 0), -743, 47.6, 2.4, "slot"))
for k, side in ((-1, "left"), (1, "right")):
    f = view(side, k * 24.8, 58, 743).rolled((0, 0, 1), k * 0.24)
    s = m.slab("Anodized", f, rounded([(-13, -5), (13, -5), (6.5, 28.5), (-6.5, 28.5)], [1, 1, 4, 4], 3), 5.5, 1.1,
               [rounded([(-6.5, 3), (6.5, 3), (3, 20), (-3, 20)], 2, 2)], look="rail").set(seed=k, **matt)
s = m.lathe("Nitride", Frame((0, 58, 743), (1, 0, 0), (0, 0, 1)), [(0, 7), (4.5, 7), (5.4, 6), (5.4, 2.6), (23, 2.3), (25.6, 2.1), (25.6, 0)], 16, look="steel").set(**matt)
s.stamp(Stamp(view("rear", 0, 80.2, 740.6), (-3, -3, 3, 3), gp.ring(1.7), 0.1, 0.1, Ink((0.75, 0.75, 0.68), 0.4), deep=(-4, 4), facing=0.3))

# --- Optic -------------------------------------------------------------------------------------------------

clamp = rounded([(-46, 44.6), (46, 44.6), (52.4, 50), (52.4, 56), (48, 60), (-48, 60), (-52.4, 56), (-52.4, 50)], 1.5, 1)
s = m.slab("AnodizedNear", view("rear", 0, 0, 307.2), clamp, 135, 1.5, look="optic").set(wear=1.2, rough=0.47)
f = view("rear", 0, 0, 307.2)
s.stamp(text("NEU OPT-1", f, 0, 53.2, 4.4, WHITE, 0.2, 0.16, space=0.3), screw(f, -39, 52, 2.6, "star"), screw(f, 39, 52, 2.6, "star"))
s = m.slab("AnodizedNear", view("rear", 0, 0, 318.5), octagon(109, 26, (5, 8), 1.5, 1, (0, 71)), 112.5, 1.9, look="optic").set(wear=1.0, touch=ball(-50, 80, 340, 40, 0.5))
f = view("top", 0, 84)
s.stamp([Stamp(f, (k * 42 - 4, 327, k * 42 + 4, 343), rect(5.4, 13, 0.8, (k * 42, 335)), 0.35, 0.3, AMBER) for k in (-1, 1)],
        [Stamp(f, (-60, 366, 60, 368), rect(108, 0.8, 0.2, (0, 351)), 0.4, 0.3)],
        text("+", f, -48, 352.5, 4, ETCH, 0.1), text("-", f, 47, 352.5, 4, ETCH, 0.1))
# The counter behind its bezel. counter() in viewmodel.metal draws on its face.
f = view("rear", 0, 68.2, 307.9)
s = m.slab("AnodizedNear", f, rounded(box(86, 32.4), 4, 2), 12, 1.3, [rounded(box(75.4, 24.6, at=(0, -0.1)), 1.6, 2)], look="optic").set(wear=0.9, rough=0.46, touch=0.2)
m.slab("Counter", view("rear", 0, 68, 309.5), box(75, 24.4), 3, 0.4, back=False, look="screen", grid=80)
for k in (-1, 1):
    f = view("rear", k * 47.5, 67, 312.4)
    s = m.lathe("Nitride", f, [(-7, 5.4), (0.2, 5.4), (1.3, 4.4), (1.3, 0)], 24, look="steel").set(wear=1.8, seed=3 + k)
    s.stamp(Stamp(f, (-4, -4, 4, 4), gp.ngon(2.5, 6, turn=0.2 * k), 1.5, 0.35, Ink(DARK, 0.7, amount=0.85), deep=(-3, 4)))
# Battery cover, turned with a coin.
f = view("top", 0, 89.7, 345)
s = m.slab("AnodizedNear", f, rounded(box(66, 34), 5, 3), 7, 1.5, back=False, look="optic").set(wear=1.6, rough=0.44, touch=0.35, color=(0.080, 0.082, 0.086))
s.stamp(ribs(f, (-18, -8.6, 18, 8.6), 4.5, 1.3, "u", 0.5), screw(f, -26, 0, 3.7, "slot", turn=0.5), screw(f, 26, 0, 3.7, "slot", turn=2.2),
        text("3V", f, -26, 7.6, 3.4, ETCH, 0.08), text("OPEN", f, 26, 7.8, 3.0, ETCH, 0.08),
        groove([(-31, -14.4), (31, -14.4)], f, 0.7, 0.3))
# Towers beside the window.
for k, side in ((-1, "left"), (1, "right")):
    tower = [(41, 62), (61, 62), (63, 72), (61, 97), (55.5, 106), (50, 106), (44.5, 99), (41.5, 82)]
    s = m.slab("AnodizedNear", view("rear", 0, 0, 352), rounded([(k * x, y) for x, y in tower], [1, 1, 3, 4, 3, 3, 4, 3], 2), 63, 2.0, look="optic").set(wear=1.3)
    f = view(side, k * 63.4)
    s.stamp(ribs(f, (min(k * 362, k * 406), 72, max(k * 362, k * 406), 98), 6, 1.4, "v", 0.5, ))
    guard = [(58, 70), (67.5, 73), (65.8, 97), (61.8, 108), (57.5, 108), (61, 96)]
    s = m.slab("Cerakote", view("rear", 0, 0, 357.5), rounded([(k * x, y) for x, y in guard], [1, 2, 3, 2, 1.5, 2], 2), 51, 1.4, look="tan").set(wear=0.7, seed=7 + k)
    f = view("rear", k * 53.4, 94, 350.4)
    s = m.lathe("Nitride", f, [(-3, 4.6), (0.2, 4.6), (1.2, 3.7), (1.2, 0)], 20, look="steel").set(wear=1.8, seed=9 + k)
    s.stamp(Stamp(f, (-4, -4, 4, 4), gp.ngon(2.1, 6, turn=0.4 * k), 1.3, 0.3, Ink(DARK, 0.7, amount=0.85), deep=(-3, 4)))
    for z in (331, 423):
        f = Frame((k * 45, 58.5, z), (0, 0, k), (0, 1, 0))
        s = m.lathe("Nitride", f, [(0, 8.8), (12, 8.8), (13.2, 8), (13.2, 6.8), (18.0, 6.8), (19.2, 5.8), (19.2, 0)], 24, look="steel").set(wear=1.6, seed=z + k)
        s.stamp(Stamp(f.moved(w=19.2), (-5, -5, 5, 5), rect(12, 1.9), 1.4, 0.35, Ink(DARK, 0.7, amount=0.85), deep=(-3, 4)))
# The hood: one milled ring around the window.
ring, ring_core = lined(124.2, 92.2, 16.9, 4.5, 3, 7.3, (0, 118))
s = m.sheet("AnodizedNear", Frame((0, 0, 365.2), (1, 0, 0), (0, 1, 0)), ring, 51, 8, 1.6, grid=60, look="optic", core=ring_core).set(wear=1.0, touch=0.15)
f = view("rear", 0, 0, 365.2)
s.stamp(text("KITE-12", f, 0, 158.25, 4.1, WHITE, 0.15, 0.17, space=0.3))
f = view("top", 0, 164.5, 390.7)
s.stamp(Stamp(f, (-34, -15, 34, 15), rect(66, 28, 4), 0.8, 0.6), text("NEU OPT-1", f, 0, 1.2, 6.2, WHITE, 0.15), text("S/N 0412-07", f, 0, -7.2, 4.4, ETCH, 0.1),
        screw(f, -40.5, 13, 2.7, "star"), screw(f, 40.5, 13, 2.7, "star"), screw(f, -40.5, -13, 2.7, "star"), screw(f, 40.5, -13, 2.7, "star"),
        scratches(f, (-44, -22, 44, 22), 9, 61, 0.3, 0.9, (5, 26)))
for k, side in ((-1, "left"), (1, "right")):
    s.stamp(ribs(view(side, k * 62.5, 0, 390.7), (-19, 112, 19, 143), 6.2, 1.2, "v", 0.45))
seal, seal_core = lined(110.6, 78.6, 13, 3, 2, 3.5, (0, 118))
m.sheet("Gasket", Frame((0, 0, 374.5), (1, 0, 0), (0, 1, 0)), seal, 35, 4, 1.2, grid=60, look="rubber", core=seal_core).set(dust=0.3)
# The floor of the window: steps that swallow stray light, and the lamp of the reticle.
s = m.slab("Polymer", view("rear", 0, 0, 384), rounded([(-47, 68), (47, 68), (47, 82), (42, 86.4), (-42, 86.4), (-47, 82)], 2, 2), 53, 1.4, look="black").set(wear=0.2)
s.stamp(ribs(view("top", 0, 86.4, 0), (-38, 398, 38, 434), 4, 1.0, "v", 0.6))
s = m.slab("AnodizedNear", view("rear", 0, 0, 380), rounded([(-7, 84), (7, 84), (6, 88.2), (-6, 88.2)], 1.2, 1), 14, 0.8, look="optic")
# Brightness: a knob with flutes, on the left.
knob = Frame((-52, 85, 389), (0, 0, -1), (0, 1, 0))
m.lathe("AnodizedNear", knob, [(8, 16.4), (16, 16.4), (17, 15.4), (17, 12)], 36, look="optic").set(wear=1.0)


def flutes(a):
    q = np.abs(np.mod(a / (2 * pi) * 16, 1) - 0.5) * 2
    return 1 - 0.075 * ramp(0.35, 0.75, q)


s = m.lathe("AnodizedNear", knob, [(17.6, 16.5), (18.8, 17.7), (27, 17.7), (28.4, 16.5)], 96, flutes=flutes, between=(0, 2), look="optic").set(wear=1.2, touch=0.4, rough=0.48)
s = m.lathe("AnodizedNear", knob, [(28.4, 16.5), (28.4, 12.4), (29.0, 11.8), (29.0, 0)], 48, look="optic").set(wear=1.2, touch=0.4)
f = knob.moved(w=29)
s.stamp(screw(f, 0, 0, 4.2, "slot", turn=0.6))
for i, c in enumerate("012345"):
    a = 0.55 - 0.62 * i
    g = f.moved(8.6 * math.sin(a), 8.6 * math.cos(a)).turned(-a)
    s.stamp(text(c, g, 0, -1.8, 3.6, WHITE, 0.12, 0.17))
    g = f.moved(14.6 * math.sin(a), 14.6 * math.cos(a)).turned(-a)
    s.stamp(groove([(0, -1.4), (0, 1.4)], g, 0.7, 0.2, ink=WHITE))
for z, sign in ((369, "+"), (406, "-")):
    f = Frame((-50, 59, z), (0, 0, -1), (0, 1, 0))
    m.lathe("Gasket", f, [(2, 10.2), (8.6, 10.2), (9.8, 9), (9.8, 7)], 28, look="rubber")
    s = m.lathe("Gasket", f, [(8, 7.8), (11, 7.8), (12.2, 6.6), (12.2, 0)], 28, look="rubber").set(touch=0.8, rough=0.7)
    s.stamp(text(sign, f.moved(w=12.2), 0, -2.9, 5.8, WHITE, -0.25, 0.2))

# --- Pistol grip ------------------------------------------------------------------------------------------------

def finger_grooves(angle, place, curve):
    y = np.interp(place, np.linspace(0, 1, curve.SAMPLES), curve.c[:, 1])
    front = ramp(0.25, 0.95, np.cos(angle))
    return front * (-1.6 * sum(np.exp(-((y - c) / 9.5) ** 2) for c in (-119, -143, -167)) + 0.8) + 2.0 * ramp(0.3, 1, -np.cos(angle)) * np.exp(-((y + 95) / 26) ** 2)


def stipple(angle, place, curve):
    """Moulded points on both cheeks, inside a line."""
    y = place * curve.length
    x = np.abs(gp.turned(angle, 0)) * curve.girth_of(place)
    d = rect(34, 84, 6)(x - 47, y - 78)
    u, v = (x + y) / 2.6, (x - y) / 2.6
    dots = 1 - ramp(0.16, 0.42, np.hypot(u - np.rint(u), v - np.rint(v)))
    return 0.55 * dots * ramp(0, -1.5, d) - 0.5 * np.exp(-((d - 0.8) / 0.6) ** 2) - 0.35 * np.exp(-(x / 0.5) ** 2)


grip = Curve([(0, -36, 285.5, 30, 24), (0, -70, 277, 31, 25), (0, -110, 266, 31, 26.5), (0, -150, 256, 31, 26), (0, -176, 249, 32.5, 26.5), (0, -186, 246.5, 33, 27)],
             (0, 0, 1), 3.0, [finger_grooves], [stipple])
ring_angles = np.linspace(0, 2 * pi, 24, endpoint=False) + 0.13
for s in m.hose("polymer", grip, ring_angles, np.linspace(0, 1, 24), lambda a, b: np.full(len(a), "Polymer"), seam=pi, tip=True):
    s.set(touch=0.75, dirt=0.4, rough=0.55)

# --- Glass ----------------------------------------------------------------------------------------------------------

m.part("Lens")
m.slab("Glass", view("rear", 0, 118, 393.95), octagon(109, 76, 13), 0.1, 0.0, look="screen", grid=200)

# --- Moving parts ------------------------------------------------------------------------------------------------------

m.part("Bolt")
s = m.slab("Nitride", view("left", -52, -5, 430), box(54, 10, 2, 2), 10, 1.2, look="steel").set(wear=1.6, oil=0.3)
s.stamp(ribs(view("left", -52, -5, 430), (6, -4, 24, 4), 3.0, 0.8, "u"))
f = Frame((-51, -5.5, 452), (0, 0, -1), (0, 1, 0))
s = m.lathe("Nitride", f, [(0, 6.2), (2.2, 6.2), (3.0, 8.8), (4.0, 9.8), (12.0, 9.8), (13.6, 8.6), (14.4, 6.4), (14.4, 0)], 32, look="steel").set(wear=2.2, touch=0.8)
s.stamp(knurl(Drum(f, 9.8), (-31, 4.6, 31, 11.4), 2.0, 0.55), Stamp(f.moved(w=14.4), (-7, -7, 7, 7), gp.ring(3.6), 0.6, 0.8))

m.part("Magazine")
body = box(69, 90, 9, 3)
top_of = view("top", 0, -87, 432)
depth = 150
windows = [slot(26, 103, (around(body, x, 1), 76), 3) for x in (-34.5, 34.5)]
s = m.sheet("Polymer", top_of, body, depth, 3.4, 1.0, windows, grid=50, lining=False, look="polymer").set(wear=1.0, touch=0.25, seed=2, color=(0.088, 0.089, 0.090), rough=0.52)
for k, side in ((-1, "left"), (1, "right")):
    f = view(side, k * 34.5, 0, 432)
    for a, b in ((-38, -18), (18, 38)):
        s.stamp(ribs(f, (a, -226, b, -112), 9.5, -0.9, "v", 0.62))
    s.stamp(groove([(-40, -105.5), (40, -105.5)], f, 0.9, 0.5), Stamp(f, (-19, -220, 19, -106), lambda u, v: np.abs(rect(30, 107, 15, (0 + 0, -163))(u, v)) - 0.5, 0.45, 0.3))
    for n, row in ((12, 9), (9, 6), (6, 3)):
        s.stamp(text(str(n), f, -21 if k < 0 else 21, -119 - 11 * (n - 4) - 1.6, 4.0, WHITE, 0.1, 0.16, align=1.0 if k < 0 else 0.0) if n > 4 else [])
s = m.slab("Polymer", view("left", -21, -162, 432), box(84, 148, 5, 2), 42, 1.5, look="black").set(wear=0.1, color=(0.06, 0.06, 0.058), open=0.45)
for k, side in ((-1, "left"), (1, "right")):
    # The spring, seen when the rounds above it are gone.
    coils = [[(-11, -112 - 6.2 * i), (11, -115.1 - 6.2 * i)] for i in range(17)]
    s.stamp(Stamp(view(side, k * 21, 0, 432), (-13, -220, 13, -106), gp.lines(coils, 0.95), -0.9, 0.9, Ink((0.32, 0.31, 0.29), 0.34, 1.0, 0.8)))
s = m.slab("Polymer", view("bottom", 0, -254, 432), rounded(box(78, 101), 9, 3), 18.5, 2.4, draft=1.0, look="polymer").set(wear=1.6, touch=0.45, rough=0.58, dust=1.2, color=(0.070, 0.071, 0.072))
f = view("left", -39, -245, 432)
s.stamp(text("12 RDS", f, 27, -2.6, 5.2, WHITE, 0.14, 0.15), Stamp(f, (-24, -3, 14, 4), rect(26, 3.4, 0.6, (-6, 0.2)), 0.3, 0.25, AMBER),
        ribs(f, (-46, -5.5, -27, 5.5), 3.6, 1.0, "u"))
s.stamp(Stamp(view("right", 39, -245, 432), (-24, -3, 24, 4), rect(40, 3.4, 0.6, (0, 0.2)), 0.3, 0.25, AMBER))


def copper(t):
    return np.where((t.pos[:, 2] > 449.2)[:, None], (0.62, 0.27, 0.13), (0.72, 0.50, 0.22)) * (1 - 0.35 * ramp(441, 446, t.pos[:, 2]) * ramp(451, 447, t.pos[:, 2]))[:, None]


for k in (-1, 1):
    for j in range(9):
        f = view("front", k * 27.4, -207 + 11 * j, 416)
        m.lathe("Brass", f, [(0, 0), (0, 4.4), (0.5, 4.9), (1.6, 4.9), (2.0, 4.1), (3.2, 4.1), (4.0, 4.95), (24, 4.75), (28, 3.4), (33, 3.35), (33, 2.95), (36.5, 2.2), (39, 0.9), (39.4, 0)],
                14, look="brass").set(seed=j + 20 * k, paint=copper)

m.part("Trigger")
blade = [(316, -64), (331, -64), (332.5, -78), (331.5, -92), (334.5, -103), (340, -110.5), (336.5, -113), (328.5, -107), (325, -95), (324, -82)]
m.slab("Nitride", view("left", -5.6), rounded([(-z, y) for z, y in blade], [1, 1, 12, 12, 9, 1.5, 1.5, 12, 14, 6], 3), 11.2, 1.7, look="steel").set(touch=0.9, wear=1.4, rough=0.45).stamp(
    ribs(view("front", 0, 0, 334), (-4, -103, 4, -80), 2.6, 0.45))


# --- Hands ---------------------------------------------------------------------------------------------------------------

BLACK_HIDE = (0.060, 0.056, 0.051)
THREAD = (0.26, 0.21, 0.14)


def axis_seed(axis):
    return 7 if axis is None else axis


def joint(axis, at, inner=1.0, outer=0.55, span=9.0, bulge=1.2):
    """What a glove does where a finger bends: creases in the palm side, small
    folds and a knuckle on the back. Returns the part for the mesh and the one
    for the atlas."""
    where = {}

    def place(curve):
        if curve not in where:
            where[curve] = curve.at(axis, at) if axis is not None else at
        return where[curve]

    def coarse(angle, s, curve):
        d = (s - place(curve)) * curve.length
        back, palm = ramp(-0.1, 0.9, np.cos(angle)), ramp(0.0, 0.9, -np.cos(angle))
        return bulge * back * np.exp(-(d / 8.5) ** 2) - 0.8 * inner * palm * np.exp(-(d / 3.6) ** 2)

    r = np.random.default_rng(int(abs(at) * 1000) + axis_seed(axis))
    creases = [(k * 3.9 + r.normal() * 0.9, r.uniform(0.7, 1.3), r.uniform(0.35, 1.0), r.uniform(0, 6)) for k in range(-3, 4)]

    def fine(angle, s, curve):
        d = (s - place(curve)) * curve.length
        back, palm = ramp(-0.35, 0.5, np.cos(angle)), ramp(-0.35, 0.6, -np.cos(angle))
        wave = d + 1.1 * np.sin(2.3 * angle + 7 * place(curve)) + 0.5 * np.sin(5.1 * angle)
        h = -inner * palm * sum(w * np.exp(-((wave - c) / 0.95) ** 2) for c, w in ((-4.6, 0.55), (0, 1.0), (4.2, 0.6)))
        # The back is stretched when the finger bends: a few creases stay.
        for c, w, tall, turn in creases:
            x = d - c + 1.6 * np.sin(1.7 * angle + turn) + 0.5 * np.sin(4.3 * angle + 2 * turn)
            h = h - outer * tall * back * (0.5 + 0.5 * np.sin(2.1 * angle + 3 * turn)) * np.exp(-(x / w) ** 2) * np.exp(-(c / span) ** 2)
        return h

    return coarse, fine


def wrinkles(seed, scale=7.0, height=0.5, lean=0.5):
    """Soft creases all over a skin that is worn, mostly across it."""
    def f(angle, s, curve):
        r = curve.girth_of(s)
        q = np.stack([r * np.sin(angle) * 0.55, r * np.cos(angle) * 0.55, s * curve.length + lean * r * np.sin(angle)], 1)
        warp = gp.noise(q, 2.2 * scale, seed) - 0.5
        q = q + np.stack([warp, -warp, 1.6 * warp], 1) * scale
        n = np.abs(gp.noise(q, (scale * 1.7, scale * 1.7, scale * 0.75), seed + 1) - 0.5) * 2
        return -height * (1 - n) ** 5
    return f


def folds(seed, count, start, end, size=(3.0, 6.0), width=(6, 12), lean=0.6, wide=(0.7, 1.7)):
    """Folds that lie around a sleeve, closer together towards `end`."""
    r = np.random.default_rng(seed)
    items = []
    for i in range(count):
        t = (i + r.uniform(0.2, 0.8)) / count
        items.append((start + (end - start) * t ** 0.75, r.uniform(-pi, pi), r.uniform(*wide), r.uniform(*size) * (0.55 + 0.45 * t), r.uniform(*width), r.normal() * lean))

    def f(angle, s, curve):
        radius = curve.girth_of(s)
        out = np.zeros(len(angle))
        for at, middle, reach, tall, thick, tilt in items:
            a = gp.turned(angle, middle)
            d = ((s - at) * curve.length + tilt * radius * np.sin(a) + 5 * np.cos(2 * a + at * 40)) / thick
            near = ramp(1.6 * reach, 0.35 * reach, np.abs(a))
            out += tall * near * (np.exp(-d * d) - 0.55 * np.exp(-((d - 1.5) / 0.9) ** 2) - 0.25 * np.exp(-((d + 1.6) / 1.1) ** 2))
        return out
    return f


def hum(seed, scale=2.2, height=0.12):
    def f(angle, s, curve):
        r = curve.girth_of(s)
        q = np.stack([r * np.sin(angle), r * np.cos(angle), s * curve.length], 1)
        return height * (gp.layers(q, scale * 2, seed, 2) - 0.5) * 2
    return f


def along(curve, joints, coarse=9.0, fine=3.2, reach=9.0, tip=0.0):
    """Places for the rings of a mesh: close together at `joints`."""
    out, s = [0.0], 0.0
    while s < 1:
        d = min((abs(s - j) * curve.length for j in joints), default=1e9)
        step = fine if d < reach else coarse
        if tip and (1 - s) * curve.length < tip:
            step = min(step, max(1.2, 0.33 * (1 - s) * curve.length + 0.6))
        s += step / curve.length
        out.append(min(s, 1.0))
    if len(out) > 2 and out[-1] - out[-2] < 0.4 * fine / curve.length:
        out.pop(-2)
    return np.array(out)


def closed_tip(rows, r=None):
    """Round the end off: the section shrinks as a ball does."""
    rows = [list(q) for q in rows]
    a, b = np.array(rows[-2][:3]), np.array(rows[-1][:3])
    d = unit(b - a)
    w, h = rows[-1][3:5]
    reach = r or 0.95 * min(w, h)
    for t in (0.35, 0.62, 0.82, 0.94, 0.995):
        k = math.sqrt(1 - t * t)
        rows.append([*(b + d * reach * t), w * k, h * k])
    return rows


def finger(name, rows, outward, joints, sides=14, pads=(), seams=True, neighbours=(), seed=0, density=1.0, rub=1.0, power=2.35, gusset=0.0):
    m.part(name)
    parts = [joint(*j[:2], **(j[2] if len(j) > 2 else {})) for j in joints]
    sewn = list(pads)
    if gusset:
        # Between the back and the palm of a finger runs a strip of its own.
        for a, side in ((1.0, -1), (-1.0, 1), (1.95, 1), (-1.95, -1)):
            sewn.append(Seam(angle=a, stitch=(side,), off=1.7, groove=0.5, thread=THREAD, ends=(0, gusset)))
        sewn.append(Seam(place=gusset, stitch=(1,), off=1.7, groove=0.5, thread=THREAD))
    elif seams:
        sewn += [Seam(angle=1.45, stitch=(1,), off=1.9, groove=0.5, thread=THREAD), Seam(angle=-1.45, stitch=(-1,), off=1.9, groove=0.5, thread=THREAD)]
    curve = Curve(closed_tip(rows), outward, power, [p[0] for p in parts], [p[1] for p in parts] + [wrinkles(seed, 6.5, 0.34), hum(seed + 5)], sewn, neighbours=neighbours)
    places = [curve.at(j[0], j[1]) if j[0] is not None else j[1] for j in joints]
    ring = np.linspace(-pi, pi, sides, endpoint=False) + pi / sides
    if gusset:
        ring = ring_with(sides, 1.0, 1.95, -1.0, -1.95)

    def material(a, b):
        t = np.abs(gp.turned(a, 0))
        return np.where((t > 1.0) & (t < 1.95) & (b < gusset), "Weave", "Leather").astype(object)
    out = m.hose("glove", curve, ring, along(curve, places, 8.5, 3.0, 8.0, tip=14), material, seam=pi, tip=True, density=density)

    def held(t):
        return rub * ramp(0.2, 0.9, -np.cos(t.angle)) * (0.5 + 0.5 * ramp(0.75, 0.97, t.place)) + 0.8 * rub * ramp(0.86, 0.97, t.place)
    for s in out:
        s.set(rub=held, seed=seed, look="hide" if s.material == "Leather" else "knit")
    return curve


def welt(part, curve, skin, seed, radius=1.9):
    """The cord that covers the seam where `curve` comes out of another skin."""
    tree = tree_of(skin_shapes(skin))
    places = np.linspace(0, 0.8, 240)
    found = []
    for a in np.linspace(-pi, pi, 72, endpoint=False):
        p = curve.point(np.full(len(places), a), places)
        hit = None
        for q, r in zip(p, p[1:]):
            d = r - q
            n = float(np.linalg.norm(d))
            where = tree.ray_cast(Vector(q), Vector(d / n), n)[0]
            if where is not None:
                hit = np.array(where)
        found.append(hit)
    # The longest run of angles at which they cross, once around if at all.
    gaps = [i for i, h in enumerate(found) if h is None]
    if gaps:
        turn = found[gaps[-1] + 1:] + found[:gaps[-1] + 1]
        runs, run = [], []
        for h in turn:
            if h is None:
                runs, run = runs + [run], []
            else:
                run.append(h)
        line = max(runs + [run], key=len)
    else:
        line = found + found[:3]
    line = np.array(line)
    for _ in range(3):
        line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    line = line[::2]
    m.part(part)
    middle = line.mean(0)
    cord = Curve([(*q, radius, radius) for q in line], lambda c: c - middle, 2.0, [], [hum(seed, 2, 0.10)])
    for s in m.hose("hide", cord, np.linspace(-pi, pi, 6, endpoint=False), np.linspace(0, 1, 2 * len(line)), lambda a, b: np.full(len(a), "Leather"), seam=pi, tip=True):
        s.set(seed=seed, color=BLACK_HIDE, rough=0.52, look="hide")


def skin_shapes(shapes):
    """What tree_of() needs of shapes that are not closed yet."""
    class Skin:
        def __init__(self, s):
            self.p, self.t = np.concatenate(s.points), np.concatenate(s.tris)
    return [Skin(s) for s in shapes]


# The left hand reaches under the fore-end from behind and below.
UP_LEFT = unit((-0.55, 0.83, 0))
support_rows = [
    (-117, -88, 397, 53, 52), (-109, -81, 421, 53, 54), (-101, -71, 440, 52, 55), (-94, -58, 460, 51, 56), (-87, -48, 480, 50, 55),
    (-82, -38, 502, 48, 53), (-79, -33, 525, 47, 52), (-76, -29, 552, 45, 50), (-71, -26, 580, 42, 46), (-65, -23, 606, 38, 42), (-59, -22, 626, 32, 36)]
KNUCKLES = [(535, -0.10), (563, -0.05), (592, 0.02), (620, 0.06)]


def tendons(angle, s, curve):
    """Four knuckles with valleys between, and the bones that lead to them."""
    z = np.interp(s, np.linspace(0, 1, curve.SAMPLES), curve.c[:, 2])
    out = np.zeros(len(angle))
    for at, a in KNUCKLES:
        x = gp.turned(angle, a) * 50
        out += 4.6 * np.exp(-((z - at) / 9.5) ** 2 - (x / 19) ** 2)
    out -= 1.2 * np.exp(-(gp.turned(angle, 0) * 50 / 26) ** 2) * ramp(515, 530, z) * ramp(638, 625, z)
    # The ball of the thumb, and the hollow behind it.
    out += 3.5 * np.exp(-((z - 478) / 26) ** 2 - ((gp.turned(angle, -1.15)) / 0.5) ** 2)
    out -= 2.2 * np.exp(-((z - 438) / 10) ** 2) * (0.6 + 0.4 * np.cos(angle))
    return out


thumb_rows = [(-101, -46, 452, 27, 24), (-92, -28, 470, 32, 30), (-83, -13, 487, 32, 30), (-75, 0, 505, 29, 28), (-68, 11, 522, 25.5, 26), (-62, 22, 540, 22.5, 24),
              (-57.5, 31, 556, 20.5, 22.5), (-54, 36.5, 571, 19.5, 21.5), (-50.5, 39, 586, 18.5, 20.5), (-47.5, 38.5, 602, 18, 20), (-45, 35.5, 618, 17, 19), (-43, 32.5, 631, 15, 17)]
finger_rows = []
for i, (z, rise, reach) in enumerate([(535, -6, -12), (563, -1, -4), (592, 1, 2), (621, 0, 0)]):
    finger_rows.append([
        (-84, -22 + rise, z, 17, 14.5), (-73, -38 + rise, z, 16.5, 14), (-60, -48 + rise, z, 15.5, 13.6), (-45, -54.5 + rise / 2, z, 14.6, 13.4), (-32, -56.5, z, 14, 13.2),
        (-20, -57, z, 13.8, 13.2), (-4, -56.5, z, 13.4, 13), (12, -53.5, z, 13, 12.8), (25, -48, z, 12.6, 12.5), (35, -40.5, z, 12.4, 12.2), (43, -30 + reach * 0.3, z, 12, 12),
        (46.5, -19 + reach * 0.7, z, 11.6, 11.6), (46.6, -9 + reach, z, 10.8, 11)])


def away_from(x, y):
    return lambda c: np.stack([c[:, 0] - x, c[:, 1] - y, 0 * c[:, 2]], 1)


thumb_line = Curve(closed_tip(thumb_rows), away_from(0, -10), 2.3)
finger_lines = [Curve(q, away_from(-10, -5), 2.3) for q in finger_rows]
m.part("Support")
knuckle_pad = [Panel(a, 0.0, (34, 25), 2.6, 4.5, 8, 2, 4.0, BLACK_HIDE, 0.54) for _, a in KNUCKLES]
palm = Curve(support_rows + [[-56, -21.5, 636, 27, 31], [-53, -21, 645, 19, 23], [-51, -21, 651, 9, 12], [-50, -21, 653, 2, 3]], UP_LEFT, 2.25,
             [tendons, folds(5, 7, 0.02, 0.20, (1.2, 2.4), (4, 7), 0.5)],
             [wrinkles(11, 9, 0.45), hum(12)],
             knuckle_pad + [Seam(angle=1.30, stitch=(1, -1), off=2.0, thread=THREAD), Seam(angle=-1.62, stitch=(-1,), off=2.0, thread=THREAD),
                            Seam(path=[(-0.62, 0.30), (-0.52, 0.52), (-0.60, 0.80)], stitch=(1,), thread=THREAD), Seam(path=[(0.66, 0.28), (0.56, 0.52), (0.62, 0.84)], stitch=(-1,), thread=THREAD)],
             neighbours=[(thumb_line, 8)] + [(q, 7) for q in finger_lines])
for q, (z, _) in zip(knuckle_pad, KNUCKLES):
    q.at = palm.at(2, z)


def glove_materials(lo, hi):
    """Hide in the palm, stretch cloth on the back."""
    def f(a, b):
        t = gp.turned(a, 0)
        return np.where((t > lo) & (t < hi), "Weave", "Leather").astype(object)
    return f


def ring_with(count, *angles):
    """Angles around a section, with lines where a seam wants them."""
    base = np.linspace(-pi, pi, count, endpoint=False)
    for a in angles:
        base[np.abs(gp.turned(base, a)).argmin()] = a
    return base


palm_shapes = m.hose("glove", palm, ring_with(32, 1.30, -1.62), along(palm, [palm.at(2, z) for z, _ in KNUCKLES], 8, 4.2, 14, tip=16), glove_materials(-1.62, 1.30), seam=pi, tip=True)
for s in palm_shapes:
    s.set(look="hide" if s.material == "Leather" else "knit", rub=lambda t: 0.6 * ramp(0.3, 0.9, -np.cos(t.angle)))
for i, q in enumerate(finger_rows):
    finger(f"Finger{i}", q, away_from(-10, -5), [(0, -62, {"bulge": 1.6}), (0, -23), (0, 29)], seed=30 + i, gusset=0.86, neighbours=[(palm, 7)],
           pads=[Panel(0, 0.36, (17, 22), 1.4, 2.4, 5, 2, 2.4, BLACK_HIDE, 0.54), Panel(0, 0.60, (15, 17), 1.0, 2.2, 5, 0, 2.4, BLACK_HIDE, 0.54)])
curve = finger("Thumb", thumb_rows, away_from(0, -10), [(2, 511, {"bulge": 1.0, "outer": 0.6, "span": 12}), (2, 581, {"bulge": 1.6})], sides=16, seed=40, neighbours=[(palm, 8)],
               pads=[Panel(0.1, 0.52, (25, 40), 1.8, 3.0, 8, 3, 3.0, BLACK_HIDE, 0.54), Panel(0.1, 0.83, (21, 24), 1.2, 2.6, 7, 0, 2.4, BLACK_HIDE, 0.54)])

welt("Thumb", curve, palm_shapes, 41)

# Its wrist: the knitted cuff of the glove, a strap that closes it, the sleeve.
m.part("Support")
sleeve_rows = [(-342, -263, 46, 100, 100), (-289, -218, 133, 92, 93), (-246, -185, 190, 86, 88), (-204, -156, 255, 79, 80), (-168, -130, 312, 72, 72), (-141, -107, 354, 67, 66), (-129, -97, 374, 63.5, 63)]
sleeve = Curve(sleeve_rows, UP_LEFT, 2.15, [folds(71, 20, 0.12, 0.97, (3.0, 6.5), (6, 11), 0.55)], [hum(72, 5, 0.35)],
               [Seam(angle=2.2, stitch=(1, -1), off=2.6, thread=(0.10, 0.105, 0.08)), Seam(place=0.972, stitch=(-1,), off=3.4, groove=0.2, thread=(0.10, 0.105, 0.08))])
for s in m.hose("cloth", sleeve, np.linspace(-pi, pi, 26, endpoint=False), along(sleeve, [0.75, 0.9], 15, 6.5, 70), lambda a, b: np.full(len(a), "Ripstop"), seam=pi, tip=True):
    s.set(seed=70)


def rows_of_ribs(pitch, height):
    def f(angle, s, curve):
        return height * (np.abs(np.sin(pi * s * curve.length / pitch)) - 0.6)
    return f


cuff = Curve([(-138, -104, 358, 58, 57.5), (-131, -98.5, 370, 59, 58.5), (-124, -93, 384, 58, 57.5), (-117, -87.5, 398, 56.5, 56.5), (-111, -82.5, 412, 56, 56.5), (-107, -79, 424, 55, 56)],
             UP_LEFT, 2.2, [folds(73, 6, 0.1, 0.9, (0.8, 1.8), (4, 6), 0.3)], [rows_of_ribs(3.4, 0.55), hum(74)], [Seam(place=0.05, stitch=(1,), off=2.6, thread=THREAD)])
m.hose("knit", cuff, np.linspace(-pi, pi, 28, endpoint=False), along(cuff, [], 7), lambda a, b: np.full(len(a), "Weave"), seam=pi)


def strap(x, y, z, r, wide, axis, name_of, tab_at, up, seed):
    """A band around a wrist whose end is pulled through and pressed on itself."""
    axis = unit(axis)
    c = np.array([x, y, z], float)
    rows = [(*(c + axis * d), r + k, r + k) for d, k in ((-wide / 2, -2.4), (-wide / 2 + 0.6, 0.2), (-wide / 4, 0.7), (wide / 4, 0.7), (wide / 2 - 0.6, 0.2), (wide / 2, -2.4))]
    end = Panel(tab_at, 0.5, (64, wide - 3.0), 2.4, 1.6, 4, 0, 2.4, (0.052, 0.050, 0.046), 0.80, crown=0.05)
    band = Curve(rows, up, 2.2, [], [hum(seed, 3, 0.15)], [end, Seam(place=0.20, stitch=(), groove=0.25), Seam(place=0.80, stitch=(), groove=0.25)])
    for s in m.hose("strap", band, np.linspace(-pi, pi, 32, endpoint=False), np.linspace(0, 1, 9), lambda a, b: np.full(len(a), name_of), seam=pi):
        s.set(seed=seed, color=(0.105, 0.098, 0.070))
    return band


line = unit((0.42, 0.33, 0.85))
strap(-120, -90, 391, 60.5, 21, line, "Weave", 0.25, UP_LEFT, 75)
f = Frame((-120, -90, 391), np.cross(line, UP_LEFT), unit(UP_LEFT - line * (line @ UP_LEFT)))
# A moulded pull at the end of the strap.
a = 0.62
n = unit(math.cos(a) * unit(UP_LEFT - line * (line @ UP_LEFT)) + math.sin(a) * np.cross(line, unit(UP_LEFT - line * (line @ UP_LEFT))))
u = unit(np.cross(n, line))
tab = Frame(np.array((-120, -90, 391)) + n * 66.4, u, np.cross(u, n) * -1)
if tab.n @ n < 0:
    tab = Frame(tab.o, -tab.u, tab.v)
s = m.slab("Gasket", tab, rounded(box(24, 22), 5, 3), 5.5, 1.4, draft=0.8, back=False, look="rubber").set(touch=0.5, color=(0.040, 0.040, 0.040))
s.stamp(ribs(tab, (-9, -8, -1, 8), 3.0, 0.9, "v"), text("NEU", tab.turned(0), 5.0, -2.2, 4.6, None, -0.5, 0.18))

# The right hand on the grip.
grip_out = lambda c: np.stack([c[:, 0] - 0, 0 * c[:, 1], c[:, 2] - 268], 1)  # noqa: E731
for i, name in enumerate(("Middle", "Ring", "Little")):
    y, z, k = -119 - 24 * i, 306 - 5 * i, 1 - 0.05 * i
    rows = [(55, y, z - 60, 13.5 * k, 12.4 * k), (50.5, y, z - 44, 13.5 * k, 12.4 * k), (45.5, y, z - 28, 13.2 * k, 12.2 * k), (37, y, z - 13.5, 13 * k, 12 * k), (26, y, z - 5, 12.7 * k, 11.9 * k),
            (12, y, z - 0.5, 12.4 * k, 11.8 * k), (-4, y, z - 1, 12.2 * k, 11.7 * k), (-19, y, z - 5, 12.1 * k, 11.6 * k), (-30, y, z - 12.5, 12 * k, 11.5 * k), (-36.5, y, z - 23, 11.8 * k, 11.4 * k),
            (-38.6, y, z - 36 + 2 * i, 11.4 * k, 11.2 * k), (-38, y, z - 48 + 4 * i, 10.4 * k, 10.4 * k)]
    finger(name, rows, grip_out, gusset=0.84, joints=[(0, 27), (0, -14), (None, 0.80, {"bulge": 0.9})], seed=50 + i, pads=[Panel(0, 0.30, (15, 16), 1.0, 2.2, 5, 0, 2.4, BLACK_HIDE, 0.54)])
index_rows = [(57, -103, 262, 16, 15.5), (52.5, -99.5, 281, 15.6, 15.2), (48.5, -96.5, 297, 14.6, 14.4), (44.5, -93.5, 311, 14.2, 14), (39, -92, 324, 13.8, 13.8), (30, -92, 336, 13.4, 13.4), (18, -93, 342.5, 13, 13),
              (5, -95, 344, 12.6, 12.6), (-8, -97.5, 342.5, 12, 12), (-15.5, -98.8, 339, 10.8, 11)]
finger("Index", index_rows, lambda c: np.stack([c[:, 0] - 8, 0 * c[:, 1], c[:, 2] - 296], 1), gusset=0.86, joints=[(2, 292), (2, 324), (0, 13)], seed=55,
       pads=[Panel(0, 0.33, (17, 20), 1.1, 2.2, 5, 0, 2.4, BLACK_HIDE, 0.54)])
m.part("Grip")
web_rows = [(88, -124, 158, 17, 20), (74, -118, 167, 29, 31), (58, -108, 180, 35.5, 34), (44, -101, 193, 35, 32), (27, -95, 205, 33, 29), (8, -90, 216, 29, 26), (-9, -86, 229, 25, 23.5), (-22, -85, 242, 21.5, 21.5),
            (-30.5, -86, 255, 19, 20), (-35, -87, 268, 17.6, 19), (-37, -88, 282, 16.6, 18), (-37.2, -89.5, 296, 15, 16.5)]
hand_rows = [(98, -127, 143, 56, 52), (89, -121, 160, 53, 53), (76, -113, 180, 50, 56), (62, -110, 201, 46, 58), (52, -113, 222, 40, 58), (47, -119, 243, 33, 56), (45, -123, 262, 26, 50), (45, -125, 276, 19, 42)]
back_of_hand = unit((0.86, 0.35, -0.30))
web_line = Curve(closed_tip(web_rows), lambda c: np.stack([c[:, 0], 0.35 * (c[:, 1] + 110), c[:, 2] - 268], 1), 2.3)


def bones(angle, s, curve):
    x = s * curve.length
    out = np.zeros(len(angle))
    for a in (-0.75, -0.25, 0.25, 0.75):
        out += 2.6 * np.exp(-(gp.turned(angle, a) * 46 / 8.5) ** 2) * ramp(40, 95, x)
    return out - 2.0 * np.exp(-((x - 14) / 9) ** 2)


hand = Curve(closed_tip(hand_rows, 13), back_of_hand, 2.3, [bones, folds(81, 6, 0.02, 0.3, (1.2, 2.6), (4, 7), 0.4)], [wrinkles(82, 9, 0.45), hum(83)],
             [Panel(0.0, 0.70, (72, 26), 2.6, 4.0, 8, 0, 3.0, BLACK_HIDE, 0.54), Seam(angle=1.40, stitch=(1, -1), off=2.0, thread=THREAD), Seam(angle=-1.40, stitch=(-1,), off=2.0, thread=THREAD)],
             neighbours=[(web_line, 5)])
hand_shapes = m.hose("glove", hand, ring_with(28, 1.40, -1.40), along(hand, [0.75], 8, 5, 16, tip=14), glove_materials(-1.40, 1.40), seam=pi, tip=True)
for s in hand_shapes:
    s.set(look="hide" if s.material == "Leather" else "knit", seed=80)
web_parts = [joint(None, 0.44, inner=0.9, outer=0.6, span=13, bulge=1.0), joint(None, 0.755, bulge=1.5)]
web = Curve(closed_tip(web_rows), lambda c: np.stack([c[:, 0], 0.35 * (c[:, 1] + 110), c[:, 2] - 268], 1), 2.3, [p[0] for p in web_parts], [p[1] for p in web_parts] + [wrinkles(85, 8, 0.45), hum(86)],
            [Panel(0.0, 0.53, (27, 30), 1.6, 3.0, 9, 0, 3.0, BLACK_HIDE, 0.54), Panel(0.0, 0.86, (20, 21), 1.2, 2.6, 7, 0, 2.4, BLACK_HIDE, 0.54),
             Seam(angle=1.35, stitch=(1,), off=1.9, thread=THREAD), Seam(angle=-1.35, stitch=(-1,), off=1.9, thread=THREAD)], neighbours=[(hand, 5)])
for s in m.hose("glove", web, ring_with(18, 1.35, -1.35), along(web, [0.44, 0.755], 7.5, 3.4, 12, tip=16), lambda a, b: np.full(len(a), "Leather"), seam=pi, tip=True):
    s.set(look="hide", seed=84, rub=lambda t: 0.7 * ramp(0.2, 0.9, -np.cos(t.angle)) + 0.6 * ramp(0.88, 0.97, t.place))
welt("Grip", web, hand_shapes, 82)
cuff = Curve([(116, -142, 113, 57, 54), (108, -135, 126, 57, 54), (101, -129, 139, 55, 53), (95, -125, 150, 54, 53)], back_of_hand, 2.2, [], [rows_of_ribs(3.4, 0.55), hum(87)],
             [Seam(place=0.06, stitch=(1,), off=2.6, thread=THREAD)])
m.hose("knit", cuff, np.linspace(-pi, pi, 26, endpoint=False), along(cuff, [], 7), lambda a, b: np.full(len(a), "Weave"), seam=pi)
strap(104.5, -132, 132, 58.5, 20, (-0.5, 0.42, 0.75), "Weave", 0.35, back_of_hand, 88)
sleeve = Curve([(265, -206, -58, 93, 92), (221, -189, -10, 88, 88), (177, -172, 37, 82, 83), (150, -158, 70, 74, 75), (128, -147, 98, 66, 67), (116, -141, 113, 62, 62)], back_of_hand, 2.15,
               [folds(91, 13, 0.1, 0.96, (3.0, 6.5), (6, 11), 0.55)], [hum(92, 5, 0.35)],
               [Seam(angle=2.0, stitch=(1, -1), off=2.6, thread=(0.10, 0.105, 0.08)), Seam(place=0.965, stitch=(-1,), off=3.4, groove=0.2, thread=(0.10, 0.105, 0.08))])
for s in m.hose("cloth", sleeve, np.linspace(-pi, pi, 24, endpoint=False), along(sleeve, [0.75, 0.9], 14, 6.5, 60), lambda a, b: np.full(len(a), "Ripstop"), seam=pi, tip=True):
    s.set(seed=90)


# --- The camera, as kitePose() and supportPose() place it ----------------------------------------------------------------------

def step(a, b, x):
    return float(ramp(a, b, x))


def pose(t=1.0, ads=0.0, age=20.0):
    cant = step(0.015, 0.265, t) * (1 - step(0.715, 0.995, t))
    seat = step(0.65, 0.70, t) * (1 - step(0.70, 0.78, t))
    kick = (0.48 + 0.52 * step(0, 1, age)) * (1 - step(1, 6, age))
    hip = 1 - ads
    roll = 0.029 * hip - 0.685 * cant + 0.018 * seat - 0.014 * kick
    yaw = -0.142 * hip - 0.186 * cant + 0.0035 * kick
    pitch = 0.056 * hip + 0.09 * cant + 0.014 * seat + 0.032 * kick * (1 - 0.7 * ads)
    offset = np.array([0.217, -0.216, 0.132]) * hip + np.array([0, -0.118, 0.113]) * ads
    offset += np.array([0.06, 0.138, 0.091]) * cant + np.array([-0.004, 0.009, 0.003]) * seat + np.array([-0.002, 0.003, -0.031]) * kick
    return (roll, pitch, yaw), offset * 1000


def turn2(v, i, j, a):
    c, s = math.cos(a), math.sin(a)
    v = v.copy()
    v[i], v[j] = v[i] * c - v[j] * s, v[i] * s + v[j] * c
    return v


def eye_in(t=1.0, ads=0.0, support=False):
    """Where the camera is, in the bind space of the frame or the left hand."""
    (roll, pitch, yaw), offset = pose(t, ads)
    v = turn2(turn2(turn2(-offset, 2, 0, -yaw), 2, 1, -pitch), 0, 1, -roll)
    if support:
        grip = step(0.072, 0.286, t) * (1 - step(0.735, 0.954, t))
        pull = step(0.30, 0.49, t) * (1 - step(0.53, 0.70, t))
        release = 4 * grip * (1 - grip)
        v = v - pull * np.array([-33, -256, -52])
        pivot = np.array([0, -166, 0.0])
        v = turn2(v - pivot, 0, 1, 0.23 * pull * pull) + pivot
        v = v - np.array([-1, -136, -123.0]) * grip - np.array([-74, -53, 9.0]) * release
        pivot = np.array([0, -30, 580.0])
        v = turn2(v - pivot, 2, 1, -1.39 * grip) + pivot
    return v


GROUPS = (("Frame", "Grip", "Middle", "Ring", "Little"), ("Support", "Thumb", "Finger0", "Finger1", "Finger2", "Finger3"), ("Magazine",), ("Bolt",), ("Trigger",), ("Index",), ("Lens",))


def eyes(group):
    support = group[0] in ("Support", "Magazine")
    out = [(eye_in(), 1.0), (eye_in(ads=1.0), 1.25), (eye_in(t=0.05), 0.9), (eye_in(ads=0.5), 0.9)]
    ts = np.linspace(0.1, 0.95, 12)
    if group[0] == "Magazine":
        out = [(eye_in(), 0.8)] + [(eye_in(t), 0.8) for t in ts]
    return out + [(eye_in(t, support=support and group[0] == "Support"), 0.8) for t in ts]


# --- Finishes ---------------------------------------------------------------------------------------------------------------------

PRIMER = (0.10, 0.10, 0.09)
LOOKS = {
    "receiver": gp.coat((0.104, 0.107, 0.112), 0.47, bare=(0.66, 0.67, 0.68), bare_rough=0.35, width=0.55, wear=0.38, dust=0.22, brush=(1.1, 1.1, 36)),
    "rail": gp.coat((0.076, 0.078, 0.082), 0.56, bare=(0.60, 0.61, 0.62), bare_rough=0.38, width=0.50, wear=0.34, dust=0.30),
    "optic": gp.coat((0.064, 0.066, 0.070), 0.50, bare=(0.58, 0.59, 0.60), bare_rough=0.38, width=0.42, wear=0.30, dust=0.22),
    "steel": gp.coat((0.066, 0.068, 0.064), 0.58, bare=(0.52, 0.51, 0.49), bare_rough=0.30, width=0.55, wear=0.36, dust=0.15),
    "bare": gp.coat((0.42, 0.41, 0.39), 0.34, 1.0, bare=(0.55, 0.54, 0.52), bare_rough=0.25, dust=0.05),
    "tan": gp.coat((0.235, 0.186, 0.128), 0.58, bare=(0.62, 0.62, 0.61), bare_rough=0.36, width=0.55, wear=0.34, second=PRIMER, dust=0.25, tone=0.10),
    "polymer": gp.coat((0.047, 0.048, 0.050), 0.56, bare=(0.082, 0.082, 0.082), bare_rough=0.38, width=1.1, wear=0.55, dust=0.35),
    "black": gp.coat((0.022, 0.022, 0.023), 0.80, bare=(0.04, 0.04, 0.04), bare_rough=0.6, wear=0.1, dust=0.5),
    "rubber": gp.coat((0.024, 0.024, 0.025), 0.80, bare=(0.045, 0.045, 0.044), bare_rough=0.62, width=1.0, wear=0.4, dust=0.7),
    "can": gp.coat((0.062, 0.063, 0.060), 0.60, bare=(0.52, 0.51, 0.49), bare_rough=0.30, width=0.5, wear=0.35, dust=0.1),
    "cloth": gp.cloth((0.082, 0.091, 0.066), 0.81, ripstop=-0.16, folds=0.5),
    "knit": gp.cloth((0.056, 0.058, 0.055), 0.85, folds=0.4),
    "strap": gp.cloth((0.105, 0.098, 0.070), 0.82),
    "hide": gp.hide((0.150, 0.107, 0.068), 0.60),
}
LOOKS["glove"] = LOOKS["hide"]


def screen(t):
    t.base[:], t.rough[:], t.metal[:] = (0.01, 0.03, 0.04), 0.15, 0.0


LOOKS["screen"] = screen
LOOKS["shell"] = gp.coat((0.72, 0.50, 0.22), 0.25, 1.0, bare=(0.80, 0.62, 0.34), bare_rough=0.2, wear=0.1, dust=0.1, dirt=0.3)


def brass(t):
    LOOKS["shell"](t)
    t.base *= t.shape.traits["paint"](t) / (0.72, 0.50, 0.22)


LOOKS["brass"] = brass


def can(t):
    """Steel that has been hot: straw, then blue, towards the muzzle."""
    steel = LOOKS["steel"]
    steel(t)
    z = t.pos[:, 2] + 9 * (t.layers(16, 61, 2) - 0.5)
    for middle, wide, color, much in ((915, 9, (0.30, 0.235, 0.16), 0.55), (927, 7, (0.24, 0.17, 0.20), 0.55), (938, 9, (0.17, 0.20, 0.29), 0.6)):
        t.blend(much * np.exp(-((z - middle) / wide) ** 2) * (0.6 + 0.6 * t.noise(9, 62)), color, 0.38, 1.0)
    gp.soil(t, 0.5, 0.0)


LOOKS["can"] = can


def main():
    more = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    folder = Path(more[0]) if more else None
    # With --draft as well, for a look while the model changes.
    samples = 12 if "--draft" in more else 96
    clock = time.time()

    def lap(what):
        nonlocal clock
        print(f"{what}: {time.time() - clock:.1f} s", flush=True)
        clock = time.time()

    shapes = [s.close() for s in m.shapes]
    for s in shapes:
        s.look = s.traits.get("look", s.look)
        # What lies close to a bent finger here lies elsewhere a moment later,
        # so the parts of a hand darken each other half as much as steel does.
        if s.material in ("Leather", "Weave", "Ripstop"):
            s.traits.setdefault("open", 0.5)
    print(f"{len(shapes)} shapes, {sum(len(s.t) for s in shapes)} triangles")
    lap("build")
    views = {g: eyes(g) for g in GROUPS}
    keep, wanted = cull(shapes, GROUPS, views)
    kept = sum(int(keep[id(s)].sum()) for s in shapes)
    print(f"{kept} triangles can be seen")
    lap("cull")
    layout(shapes, keep, wanted, SIZE, steady={"Leather": 2500.0, "Weave": 2500.0, "Ripstop": 1900.0})
    lap("layout")
    visibility(shapes, GROUPS)
    lap("visibility")
    write_glb(ROOT / "assets/arena/kite.glb", shapes, PARTS, MATERIALS)
    if folder is None:
        return
    painted = [s for s in shapes if s.kept.any()]
    light = gp.occlude(painted, GROUPS, SIZE, samples=samples)
    lap("occlusion")
    known, maps = gp.paint(painted, LOOKS, SIZE, light)
    lap("paint")
    atlas.save_maps(folder, "kite", known, maps[..., :3], maps[..., 3], maps[..., 4:6], maps[..., 6], maps[..., 7], np.zeros((SIZE, SIZE), np.float32))
    lap("save")


main()
