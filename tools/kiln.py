"""Build Kiln-04, the robot of both teams: its meshes near and far, and its atlas.

    Blender -b --factory-startup --python-exit-code 1 -P tools/kiln.py -- <folder for the maps>
        [--draft] [--mesh] [--to <folder>] [--keep <file>]

Writes assets/arena/kiln.glb and kiln-far.glb, and kiln_*.rgba, which the target
`gear` packs. --draft bakes one ray for a texel instead of four, --mesh stops
after the meshes, --to is where these go, and --keep writes all that the painter
reads to a file. This file says what the robot is made of; the shapes are
in kiln_shapes.py, the bake in kiln_bake.py and all paint, wear, dirt and
lettering in kiln_paint.py.

The outline, the joints and the muzzle are the simulation's: what is hit is
decided on simple shapes that fit this body. Keep them.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kiln_shapes import (FAR, NEAR, Surface, body, box, details, frame, mirrored, part, plate, robot, screw, screws, soft,  # noqa: E402
                         sweep, turned)

ONLY_NEAR = (NEAR,)
# The materials of the game's mesh. Their numbers are near the means of the
# atlas: the tracer's bounces read them. Colour, metal, roughness.
MATERIALS = {
    "Basalt": ((0.079, 0.085, 0.092), 0.01, 0.54),  # powder coat, the plates
    "Parkerized": ((0.038, 0.039, 0.040), 0.01, 0.56),  # powder coat, the darker tone
    "Iron": ((0.039, 0.039, 0.039), 0.01, 0.47),  # machined and anodised
    "Polymer": ((0.024, 0.024, 0.023), 0.0, 0.58),
    "Nitride": ((0.028, 0.028, 0.028), 0.0, 0.56),  # plates of the gloves
    "Gasket": ((0.026, 0.025, 0.023), 0.0, 0.80),
    "Titanium": ((0.317, 0.309, 0.294), 0.92, 0.38),  # rods and screws
    "Ripstop": ((0.088, 0.096, 0.061), 0.0, 0.79),
    "Weave": ((0.105, 0.102, 0.068), 0.0, 0.81),
    "Leather": ((0.133, 0.096, 0.064), 0.0, 0.62),
    "Hazard": ((0.134, 0.109, 0.078), 0.01, 0.61),  # tan coat
    "Copper": ((0.187, 0.055, 0.029), 0.0, 0.59),  # red-brown hose
    "Beacon": ((1.0, 0.132, 0.009), 0.0, 0.25),
    "Emitter": ((1.0, 0.61, 0.19), 0.0, 0.20),
    "Obsidian": ((0.012, 0.017, 0.027), 0.0, 0.17),
}


def buckle(x, y, z, w=58, h=34, face="+z", turn=(0, 0, 0)):
    """A ladder lock: a frame with a bar over the band."""
    plate("Polymer", box(w, h, 5), [(0, 6, 1.6), (7, 6, 1.2), (8, 2.6, 0.5)], frame((x, y, z), face, turn), r=4, levels=ONLY_NEAR, name="buckle")
    with details():
        put = frame((x, y, z), face, turn)
        plate("Polymer", box(w - 12, 6), 8, put, bevel=2, r=2)


def pouch(x, y, z, w, h, d, face="+z", turn=(0, 0, 0), seed=0, flap=0.42):
    """A bag with a lid, a strap over it and a buckle. The place is that of the
    middle of the bag."""
    put = frame((x, y, z), face, turn)
    soft("Ripstop", (x, y, z), (w, h, d), face, turn, seed=seed, sag=2.5, name="bag")
    front = d / 2
    top = h / 2
    lid = [(-w / 2 - 1.5, top * (1 - 2 * flap) + 4), (-w / 2 + 9, top * (1 - 2 * flap) - 4), (w / 2 - 9, top * (1 - 2 * flap) - 4),
           (w / 2 + 1.5, top * (1 - 2 * flap) + 4), (w / 2 + 1.5, top + 0.5), (-w / 2 - 1.5, top + 0.5)]
    plate("Ripstop", lid, [(0, 4.5, 1.8), (6, 6, 0)], frame(put(np.array([0, 0, front - 3.0])), put.basis), r=7, crown=2.5, name="lid", hem=4)
    s = frame(put(np.array([0, 0, front])), put.basis)
    plate("Weave", box(min(26, w * 0.34), h * 0.62, dy=top - h * 0.36), 5.5, s, bevel=1.2, r=2, name="tape")
    c = put(np.array([0, top * (1 - 2 * flap) + 2, front + 4.5]))
    plate("Polymer", box(min(32, w * 0.42), 20, 4), [(0, 5, 1.8), (6, 5, 1), (7, 3, 0.5)], frame(c, put.basis), r=3,
          levels=ONLY_NEAR, name="clip")


def actuator(material, at, axis, length, r, stroke, rod, **look):
    """A cylinder from `at` along `axis`, and its rod for the rest of the way."""
    turned(material, at, axis, [(r * 0.55, 0), (r * 0.9, 1, 1), (r, 7, 1.2), (r, stroke - 16, 1), (r * 1.12, stroke - 15, 1),
                                (r * 1.12, stroke - 4, 1.2), (r * 0.8, stroke, 1), (rod * 1.15, stroke)], name="cylinder", **look)
    turned("Titanium", at, axis, [(rod, stroke - 4), (rod, length - 12, 0.8), (rod * 1.5, length - 11, 1), (rod * 1.5, length)], sides=8, name="rod")


def bearing(x, y, z, r, inner, outer, seed=0):
    """A joint across the limb, from x=inner to x=outer, with a cover on the
    outside that eight screws hold."""
    turned("Iron", (inner, y, z), "x",
           [(r * 0.62, 0), (r * 0.80, 3, 1), (r, 9, 2.5), (r, outer - inner - 10, 2.5), (r * 0.86, outer - inner - 3, 1.2)], name="joint")
    turned("Gasket", (outer - 12, y, z), "x", [(r * 0.90, 0), (r * 0.94, 4, 1.5), (r * 0.94, 9, 2), (r * 0.7, 12)], name="seal", levels=ONLY_NEAR)
    turned("Parkerized", (outer - 6, y, z), "x",
           [(r * 0.80, 0), (r * 0.80, 11, 2.2), (r * 0.44, 13, 0.8), (r * 0.40, 9, 0.8), (r * 0.30, 9, 0.6), (r * 0.26, 14, 1.6), (r * 0.1, 14.5)],
           sides=14, name="cap")
    for k in range(6):
        a = np.radians(60 * k + 17 + seed)
        screw((outer + 6.2, y + 0.62 * r * np.cos(a), z + 0.62 * r * np.sin(a)), (1, 0, 0), max(3.0, r * 0.062))


# ---- Pelvis ----

def pelvis():
    part("Pelvis", dense=0.85)
    hull = Surface([(884, 0, 0, 92, 80), (930, 0, 0, 134, 102), (975, 0, 0, 156, 114), (1030, 0, 0, 152, 104)], 3.6)
    body("Parkerized", hull, 886, 1026, (10, 6), rows=3, sides=20, name="hull")
    belt = Surface([(930, 0, 3, 172, 119), (1040, 0, 3, 172, 119)], 5)
    body("Polymer", belt, 940, 1030, (7, 7), rows=1, sides=24, name="carrier")
    around = belt.half(985)
    plate("Weave", box(2 * around - 6, 56, dy=985), 7, on=belt, bevel=1.2, r=1, step=(30, 200), name="belt", molle=(30, 0))
    # The shield in front of the hips.
    plate("Basalt", [(-68, 122), (68, 122), (60, 74), (40, 22), (14, -4), (-14, -4), (-40, 22), (-60, 74)][::-1],
          [(0, 24, 3), (10, 27, 2), (30, 28, 0)], frame((0, 890, 112), "+z", (-3, 0, 0)), r=12, crown=4, name="groin", part_line=11,
          grooves=[((-40, 84), (40, 84))], marks=[("text", "UNIT 7", 0, 98, 13, "ink")])
    for x, y in ((-54, 1000), (54, 1000), (-38, 922), (38, 922)):
        screw((x, y, 139), (0, 0, 1), 4)
    plate("Parkerized", box(64, 30, 8), [(0, 6, 1.5), (4, 6, 1), (5, 4.5, 0.4)], frame((0, 951, 138)), r=3, name="tag",
          marks=[("text", "KILN-04", 0, 3, 10, "white"), ("text", "NEU 0412-07", 0, -8, 5, "white")], levels=ONLY_NEAR)
    for s in (-1, 1):
        with mirrored(s):
            pouch(112, 985, 142, 72, 90, 52, turn=(0, 10, 0), seed=3 + s)
            soft("Ripstop", (181, 984, 2), (150, 106, 50), "+x", seed=8 + s, sag=3, name="bag", handed=s)
            plate("Ripstop", [(-76, 2), (-68, -8), (68, -8), (76, 2), (76, 53), (-76, 53)], [(0, 4.5, 1.8), (6, 6, 0)],
                  frame((204, 984, 2), "+x"), r=8, crown=2.5, name="lid", hem=4)
            for z in (-38, 40):
                plate("Weave", box(24, 98), 4, frame((208, 986, z), "+x"), bevel=1.0, r=1.5, name="tape")
                buckle(210, 972, z, 32, 24, "+x")
            # What turns the waist: two pistons beside the boot.
            actuator("Parkerized", (103, 1020, -24), "y", 140, 18, 78, 9)
            sweep("Gasket", [(132, 1011, 23), (147, 1052, 28), (138, 1110, 48), (130, 1165, 50), (132, 1204, 34)], 20, ribs=9, bend=2, name="hose")
    # The waist: a boot between two rings, the upper of which turns.
    turned("Iron", (0, 1013, 0), "y", [(80, 0), (90, 2, 1.5), (90, 26, 3), (74, 28)], name="ring")
    folds = [(74, 0)]
    for k in range(5):
        folds += [(90, 8 + 15 * k, 3), (72, 15 + 15 * k, 3)]
    turned("Gasket", (0, 1040, 0), "y", folds + [(84, 84)], sides=20, name="boot")
    turned("Iron", (0, 1122, 0), "y", [(84, 0), (106, 3, 2), (108, 14, 3), (108, 34, 3), (96, 40, 1.5), (90, 40)], name="ring", grooves_y=(22,))
    for k in range(12):
        a = np.radians(30 * k + 15)
        screw((107.6 * np.sin(a), 1147, 107.6 * np.cos(a)), (np.sin(a), 0, np.cos(a)), 4)


# ---- Torso ----

TRUNK = Surface([(1127, 0, 0, 112, 92, 2.8), (1190, 0, 0, 136, 108, 3), (1240, 0, 0, 160, 124), (1330, 0, 0, 182, 131, 3.6),
                 (1419, 0, 0, 200, 134, 3.6), (1500, 0, -6, 202, 118, 3.4), (1545, 0, -12, 184, 96), (1580, 0, -7, 122, 70)])
CHEST = Surface([(1262, 0, 80, 128, 44), (1300, 0, 86, 158, 52), (1360, 0, 89, 180, 62), (1424, 0, 91, 199, 68), (1480, 0, 84, 197, 68),
                 (1520, 0, 70, 184, 62), (1560, 0, 40, 132, 56)], 3.6)


def torso():
    part("Torso", dense=1.0)
    body("Gasket", TRUNK, 1129, 1300, (8, 0), rows=4, sides=20, name="belly", ribs_y=(17, 3.0), dense=0.7)
    body("Polymer", TRUNK, 1292, 1578, (4, 10), rows=5, sides=20, name="trunk", dense=0.6)
    body("Parkerized", CHEST, 1282, 1556, (6, 8), rows=5, sides=20, name="chest", dense=0.8)
    # Three plates that slide over each other cover the belly.
    for j in range(3):
        y = 1178 + j * 68
        plate("Basalt", [(-80, 30), (80, 30), (74, -8), (40, -32), (-40, -32), (-74, -8)][::-1], [(0, 30, 3), (9, 33, 2), (20, 34, 0)],
              frame((0, y, 114 + j * 9), turn=(6, 0, 0)), r=9, crown=5, name="scale", slots=[(0, 6, 62, 7)], part_line=8)
        for x in (-58, 58):
            screw((x, y + 16, 146 + j * 9), (0, 0, 1), 3.6)
    # The breastplate in two halves.
    for s in (-1, 1):
        with mirrored(s):
            plate("Basalt", [(4, 1342), (170, 1342), (206, 1372), (216, 1420), (206, 1478), (168, 1520), (96, 1541), (4, 1541)],
                  [(0, 8, 2.2), (6, 9, 0)], on=CHEST, r=14, step=(26, 50), name="breast", team_y=(1346, 1414), handed=s,
                  grooves=[((2, 1419), (222, 1419))], marks=[("text", "NO STEP", 176, 1432, 9, "white")] if s > 0 else
                  [("text", "04", 180, 1445, 30, "white")])
            screws(CHEST, [(24, 1356, 8.6), (160, 1356, 8.6), (200, 1400, 8.6), (196, 1474, 8.6), (150, 1514, 8.6)], 4)
            # Cloth with rows of webbing around the sides.
            plate("Ripstop", box(158, 128, 10), 9, frame((180, 1340, 8), "+x"), r=10, bevel=3, crown=3, name="side", hem=5)
            for j in range(3):
                plate("Weave", box(150, 25), 3.4, frame((191, 1300 + j * 40, 8), "+x"), bevel=1, r=1.5, name="molle", molle=(38, 0), levels=ONLY_NEAR)
            # Bands over the shoulders, from the breast to the pack.
            sweep("Weave", [(112, 1268, 142), (112, 1340, 163), (112, 1420, 174), (113, 1490, 166), (117, 1540, 118), (121, 1566, 60),
                            (119, 1566, -60), (114, 1548, -116), (108, 1500, -166)], (54, 9, 2), out=(112, 1400, -10), bend=2, name="band", tape=54)
            plate("Ripstop", box(66, 176, 8), 11, frame((112, 1396, 173), turn=(1, 0, -3 * 1)), r=9, bevel=3.5, crown=2, name="pad", hem=5)
            for j in range(4):
                plate("Weave", box(62, 23), 3.6, frame((112, 1338 + j * 37, 183.5), turn=(1, 0, -3)), bevel=1, r=1.5, name="molle",
                      molle=(31, 0), levels=ONLY_NEAR)
            buckle(112, 1492, 170, 66, 38, turn=(-14, 0, 0))
            buckle(112, 1300, 161, 60, 32, turn=(10, 0, 0))
            soft("Ripstop", (121, 1548, 112), (64, 70, 28), turn=(-38, 0, 0), seed=21 + s, name="bag")
            pouch(98, 1212, 156, 86, 138, 50, turn=(0, 7, 0), seed=30 + s, flap=0.36)
            pouch(171, 1226, 92, 62, 118, 46, "+z", (0, 52, 0), seed=40 + s, flap=0.4)
            # The shoulder's joint and its boot.
            boot = [(56, 0)]
            for k in range(3):
                boot += [(66, 8 + 14 * k, 3), (56, 15 + 14 * k, 3)]
            turned("Gasket", (176, 1474, 0), "x", boot + [(60, 52)], sides=18, name="boot", dense=0.6)
            turned("Iron", (222, 1474, 0), "x", [(50, 0), (62, 2, 2), (62, 30, 2), (50, 32)], name="ring", dense=0.6)
            # A guard between neck and shoulder.
            plate("Basalt", box(112, 150, 24), [(0, 11, 3), (9, 13, 2), (20, 14, 0)], frame((143, 1564, 2), "+y", (0, 33, 0)), r=8, crown=3,
                  name="guard", part_line=9, handed=s, marks=[("text", "NO STEP", 0, -40, 9, "white")] if s < 0 else [("arrow", "", 0, -36, 20, "white")])
            for x, z in ((102, 60), (102, -56), (180, 60), (180, -56)):
                y = 1564 - (x - 143) * np.tan(np.radians(33)) + 14 * np.cos(np.radians(33)) - 1
                screw((x + 7.5, y, z), (np.sin(np.radians(33)), np.cos(np.radians(33)), 0), 4)
            plate("Parkerized", [(-72, 1544), (72, 1544), (66, 1596), (40, 1606), (-46, 1606), (-70, 1592)], 9, frame((96, 0, 4), "+x"), r=7,
                  bevel=2, back=True, name="collar")
            sweep("Gasket", [(124, 1521, 91), (166, 1553, 85), (205, 1536, 45), (253, 1490, 16)], 20, ribs=8, bend=2, name="hose")
            # Behind: two bottles in clamps, and the hoses that they feed.
            turned("Hazard", (169, 1270, -181), "y",
                   [(14, 0), (27, 3, 4), (36, 14, 8), (36, 188, 9), (22, 208, 5), (15, 214, 1.5), (15, 219)], sides=16, name="bottle", handed=s,
                   band_y=(118, 150))
            turned("Iron", (169, 1486, -181), "y", [(13, 0), (13, 10, 1.2), (17, 11, 1), (17, 24, 1.5), (10, 26, 1), (8, 34, 1), (4, 35)], hexagon=(2, 3),
                   name="valve", levels=ONLY_NEAR)
            for y in (1308, 1424):
                turned("Iron", (169, y, -181), "y", [(37, 0), (41, 1, 1.2), (41, 17, 1.2), (37, 18)], sides=16, name="clamp", levels=ONLY_NEAR)
                plate("Iron", box(24, 18, 3), 9, frame((158, y + 9, -219), "-z"), bevel=1.5, r=2, name="lug", levels=ONLY_NEAR)
                screw((158, y + 9, -228), (0, 0, -1), 4.4, "hex")
            sweep("Gasket", [(128, 1260, -95), (190, 1284, -112), (218, 1340, -112), (224, 1430, -108), (212, 1510, -96), (170, 1553, -72),
                             (128, 1560, -40)], 18, ribs=7, bend=1, name="hose")
    # The instruments between the straps.
    plate("Iron", box(160, 52, 9), [(0, 24, 3), (7, 24, 1.5), (9, 19, 0.8)], frame((0, 1494, 144)), r=5, name="panel")
    plate("Polymer", box(138, 30, 4), 2, frame((0, 1494, 163)), r=2, bevel=0.6, name="readout", levels=ONLY_NEAR,
          marks=[("text", "PWR", -46, 0, 8, "white"), ("text", "COM", -20, 0, 8, "white")])
    for x in (-68, 68):
        screw((x, 1512, 168), (0, 0, 1), 3)
        screw((x, 1476, 168), (0, 0, 1), 3)
    plate("Beacon", box(18, 7), 2.4, frame((16, 1494, 165)), bevel=0.8, r=1.5, name="lamp")
    for x in (38, 54):
        plate("Titanium", box(9, 9), 3, frame((x, 1494, 165)), bevel=1, r=4, name="button", levels=ONLY_NEAR)
    neck()
    pack()


def neck():
    body("Polymer", Surface([(1530, 0, -2, 122, 96), (1586, 0, -2, 112, 84)], 4), 1530, 1582, (0, 7), rows=1, sides=16, name="deck", dense=0.6)
    turned("Iron", (0, 1578, 0), "y", [(60, 0), (68, 1, 1), (68, 26, 3), (58, 31, 1), (54, 31)], name="ring", grooves_y=(14,))
    boot = [(50, 0)]
    for k in range(4):
        boot += [(57, 4 + 9 * k, 2), (47, 8.5 + 9 * k, 2)]
    turned("Gasket", (0, 1606, 0), "y", boot + [(52, 38)], name="boot")
    turned("Iron", (0, 1638, 0), "y", [(56, 0), (62, 1, 1), (62, 16, 2.5), (50, 18)], name="ring")
    for x in (-41, 41):
        turned("Parkerized", (x, 1558, 60), "y", [(8, 0), (13, 1, 1), (13, 44, 1.5), (8, 46)], name="cylinder")
        turned("Titanium", (x, 1600, 60), "y", [(6.5, 0), (6.5, 48)], name="rod")
    turned("Iron", (-121, 1500, -166), "y", [(9, 0), (11, 1, 1), (11, 84, 2), (6, 88)], name="socket")
    turned("Gasket", (-121, 1586, -166), "y", [(7, 0), (7, 18, 2), (4.6, 22), (4.0, 118, 0), (3.2, 124, 0), (3.2, 126)], sides=6, name="antenna")


def pack():
    plate("Parkerized", box(290, 326, 46), [(0, 88, 7), (14, 96, 3), (20, 96, 0)], frame((0, 1388, -100), "-z"), r=12, name="housing",
          grooves_z=(40,), dense=0.8)
    for x in (-126, 126):
        for y in (1290, 1486):
            screw((x, y, -196), (0, 0, -1), 5)
    # Its cover, with a cooler in the middle and the paint of the team beside it.
    plate("Basalt", box(250, 300, 40, dy=0), [(0, 44, 5), (10, 48, 2.5), (22, 49, 0)], frame((0, 1405, -194), "-z"), r=16, crown=3, name="cover",
          part_line=9, team_box=[(-112, -84, -66, 116), (66, -84, 112, 116)],
          grooves=[((-124, -86), (124, -86)), ((-124, 118), (-20, 118)), ((20, 118), (124, 118))],
          marks=[("text", "KILN-04", -64, 133, 8, "white"), ("text", "UNIT 7 C", 64, 133, 7, "white"), ("warn", "", -76, -107, 24, "yellow"),
                 ("text", "HOT", -65, -127, 8, "yellow"), ("text", "24 V", 78, -105, 11, "white"), ("arrow", "", 66, -125, 10, "white")])
    for x in (-112, 112):
        for y in (1330, 1405, 1515):
            screw((x, y, -240.5), (0, 0, -1), 4.4)
    plate("Iron", box(126, 172, 16), [(0, 24, 3), (8, 24, 1.8), (10, 6, 0.6)], frame((0, 1420, -240), "-z"), r=8, name="cooler")
    for j in range(7):
        plate("Parkerized", box(106, 12), 11, frame((0, 1355 + j * 21.5, -250), "-z", (28, 0, 0)), bevel=1.6, r=1.5, name="fin", levels=ONLY_NEAR
              if j % 2 else (NEAR, FAR), dense=0.8)
    plate("Polymer", box(86, 62, 7), [(0, 5, 1.8), (3, 5, 0)], frame((0, 1294, -240), "-z"), r=4, name="number")
    plate("Beacon", box(69, 6.5), 3.5, frame((0, 1524, -240.5), "-z"), bevel=0.9, r=2, name="lamp")
    with details():
        plate("Polymer", box(76, 13, 3), 1.6, frame((0, 1524, -240.5), "-z"), bevel=0.6, r=3)
    # A handle to lift it by.
    sweep("Weave", [(-52, 1536, -206), (-40, 1558, -216), (0, 1563, -219), (40, 1558, -216), (52, 1536, -206)], (26, 6, 2), out=(0, 1480, -200),
          bend=2, name="band", tape=26)


# ---- Head ----

DOME = Surface([(1778, 0, 18, 112, 131, 3.1), (1800, 0, 18, 113, 132, 3.0), (1822, 0, 15, 111, 129, 2.9), (1842, 0, 7, 103, 119, 2.7),
                (1860, 0, -4, 88, 101, 2.6), (1874, 0, -16, 68, 78, 2.4), (1886, 0, -24, 36, 42, 2.2)])
FACE = Surface([(1690, 0, 66, 160, 60, 2), (1730, 0, 72, 160, 60, 2), (1812, 0, 70, 160, 60, 2)])
JAW = Surface([(1632, 0, 60, 34, 60, 2.8), (1650, 0, 60, 54, 66, 2.9), (1682, 0, 55, 70, 69, 3), (1712, 0, 48, 86, 71, 3), (1744, 0, 40, 95, 74, 3)])


def head():
    part("Head", dense=1.45)
    skull = Surface([(1640, 0, 6, 58, 68), (1690, 0, 1, 90, 94), (1740, 0, -3, 97, 99), (1800, 0, -5, 98, 101)], 3.6)
    body("Polymer", skull, 1642, 1796, (6, 0), rows=4, sides=20, name="skull", dense=1.0)
    # What closes the head behind the visor.
    body("Gasket", Surface([(1700, 0, 68, 82, 34), (1740, 0, 66, 93, 38), (1812, 0, 64, 101, 38)], 5), 1706, 1806, (4, 0), rows=1, sides=16, name="mask", dense=0.6)
    body("Basalt", DOME, 1784, 1886, (3, 5), rows=5, sides=26, name="dome", team_world=(1786, 1840),
         grooves_x=(36,), grooves_world=((1841, 1.6, 1.0),))
    # The brim: a second plate over the visor and the temples.
    round_ = DOME.half(1800)
    plate("Basalt", [(-round_ * 0.72, 1790), (-150, 1786), (150, 1786), (round_ * 0.72, 1790), (round_ * 0.72, 1816), (150, 1829), (96, 1836),
                     (-96, 1836), (-150, 1829), (-round_ * 0.72, 1816)], [(0, 6, 1.8), (4, 6.6, 0)], on=DOME, r=9, step=(24, 40),
          name="brim", team=True, grooves=[((-112, 1770), (-112, 1850)), ((112, 1770), (112, 1850))], marks=[("text", "04", 176, 1807, 17, "white"), ("text", "K-04", -178, 1808, 10, "white")])
    screws(DOME, [(-140, 1808, 6.4), (140, 1808, 6.4), (-30, 1827, 6.4), (60, 1827, 6.4), (-232, 1804, 6.4), (232, 1804, 6.4)], 3.6)
    plate("Parkerized", [(-26, -80), (26, -80), (30, -66), (30, 52), (18, 78), (-18, 78), (-30, 52), (-30, -66)], [(0, 17, 3), (7, 20, 1.6), (10, 14, 0.8), (14, 14, 0)],
          frame((0, 1866, -2), "+y", (7, 0, 0)), r=6, name="crest", slots=[(0, -46, 20, 22), (0, -8, 20, 22), (0, 30, 20, 22)])
    # A second camera, on the left of the brow only.
    plate("Iron", box(40, 27, 7), [(0, 17, 3), (5, 19, 1.4), (6.5, 16, 0.6)], frame((-78, 1827, 113), "+z", (0, -33, 0)), r=4, name="camera", handed=-1)
    turned("Obsidian", (-93, 1827, 133), (-0.545, 0, 0.839), [(7.5, 0), (6.5, 2.2, 0.8), (1, 3.6)], sides=12, name="lens", levels=ONLY_NEAR)
    # The visor lies in a frame. A lamp and the camera sit behind its glass.
    rim = [(-111, 1800), (-97, 1736), (-54, 1713), (54, 1713), (97, 1736), (111, 1800)]
    plate("Iron", rim, [(0, 16, 3), (6, 17, 1.6), (9.5, 5, 0.6)], on=FACE, base=-8, r=9, step=(30, 200), name="bezel")
    glass = [(-100, 1795), (-88, 1740), (-50, 1722), (50, 1722), (88, 1740), (100, 1795)]
    plate("Obsidian", glass, 2.0, on=FACE, base=1, r=5, bevel=0.5, step=(30, 200), name="glass")
    plate("Beacon", box(126, 5.4, dy=1763), 1.6, on=FACE, base=2.4, r=2, bevel=0.6, step=(30, 200), name="lamp")
    plate("Polymer", box(48, 30, 8, dx=26, dy=1763), [(0, 6.5, 2), (5, 6.5, 1), (6, 5, 0.5)], on=FACE, base=2, r=4, step=(40, 200), name="mount")
    at = np.array([26.0, 1763, 129])
    turned("Iron", at, "z", [(12, 0), (13, 1, 1), (13, 17, 1.6), (10.4, 17, 0.8), (9, 11, 0.5), (8.2, 11)], name="eye", sides=16)
    turned("Emitter", at + (0, 0, 10), "z", [(8.0, 0), (7.6, 2.4, 1), (5, 3.6, 1), (1, 4)], name="lens", sides=12)
    # The jaw, its guard and what filters the air.
    body("Polymer", JAW, 1636, 1742, (8, 0), rows=3, sides=18, name="jaw")
    plate("Basalt", [(-62, 1712), (-30, 1704), (30, 1704), (62, 1712), (59, 1676), (36, 1645), (-36, 1645), (-59, 1676)][::-1],
          [(0, 7, 2), (7, 8, 0)], on=JAW, r=7, step=(22, 200), name="chin",
          slots=[(0, 1692, 58, 5.5), (0, 1679, 52, 5.5), (0, 1666, 44, 5.5)])
    screws(JAW, [(-50, 1701, 7.6), (50, 1701, 7.6)], 3.4)
    for s in (-1, 1):
        with mirrored(s):
            plate("Parkerized", [(70, 1734), (74, 1668), (102, 1652), (140, 1668), (150, 1734)], [(0, 8, 2), (7, 9, 0)], on=JAW, r=8,
                  step=(24, 200), name="cheek", grooves=[((78, 1712), (150, 1712))])
            screws(JAW, [(88, 1722, 8.4), (132, 1722, 8.4), (112, 1668, 8.4)], 3.2)
            plate("Hazard", [(96, 1782), (89, 1748), (95, 1744), (103, 1778)], 3, on=FACE, base=8.6, r=2, bevel=0.8, name="tab", levels=ONLY_NEAR)
            # The ear: a hub on a rubber ring, with a cover that turns.
            turned("Gasket", (88, 1756, -12), "x", [(44, 0), (46, 2, 1.5), (46, 17, 3), (40, 20)], name="seal")
            turned("Iron", (100, 1756, -12), "x", [(41, 0), (41, 18, 2.4), (33, 19, 1), (31, 15, 0.8), (25, 15, 0.8), (24, 24, 1.8), (13, 24, 1),
                                                  (11, 20, 0.6), (2, 20)], name="hub", grooves_t=(9,))
            for k in range(8):
                a = np.radians(45 * k + 10)
                screw((118.6, 1756 + 37 * np.cos(a), -12 + 37 * np.sin(a)), (1, 0, 0), 2.7, washer=False)
            plate("Basalt", [(-30, -52), (34, -52), (34, 40), (20, 54), (-30, 54)], [(0, 24, 3), (8, 26, 0)], frame((98, 1742, -54), "+x"), r=10, crown=2,
                  name="temple", part_line=8, handed=s, marks=[("text", "KILN", 2, 18, 11, "white"), ("text", "04", 2, -10, 22, "white")])
            for dy, dz in ((-42, 20), (-42, -26), (42, -22)):
                screw((122, 1742 + dy, -54 - dz), (1, 0, 0), 3.4)
            turned("Hazard", (107, 1676, 47), "y", [(7, 0), (10, 2, 1.5), (10, 60, 2), (7, 62)], name="filter", band_y=(22, 44))
            turned("Iron", (107, 1666, 47), "y", [(9, 0), (12, 1, 1.2), (12, 16, 1.5), (9, 17)], name="clamp")
            turned("Iron", (107, 1733, 47), "y", [(9, 0), (12, 1, 1.2), (12, 12, 1.5), (7, 14)], name="clamp", levels=ONLY_NEAR)
            sweep("Copper", [(107, 1668, 47), (104, 1655, 52), (88, 1646, 62), (64, 1656, 74)], 11, name="hose", bend=2, dense=0.8)
    plate("Parkerized", box(140, 106, 22), [(0, 24, 3.5), (9, 25, 1.8), (12, 21, 1.2), (20, 21, 0)], frame((0, 1732, -92), "-z"), r=8, name="nape",
          marks=[("text", "KILN-04", 0, -6, 15, "white"), ("text", "SERVICE 0412", 0, -24, 7, "white")])
    for x in (-56, 56):
        for y in (1690, 1774):
            screw((x, y, -116.6), (0, 0, -1), 3.6)
    plate("Beacon", box(59, 7), 4, frame((0, 1755, -112.5), "-z"), bevel=1, r=2, name="lamp")


# ---- Legs ----

THIGH = Surface([(570, 116, 0, 48, 48), (640, 116, -3, 64, 68), (734, 116, -6, 77, 86), (830, 116, -3, 84, 91), (902, 116, 0, 88, 93),
                 (960, 116, 0, 60, 68)], 3.3)
FRONT = Surface([(596, 116, 50, 48, 40), (640, 116, 50, 62, 50), (741, 116, 48, 73, 63), (850, 116, 49, 77, 60), (912, 116, 50, 68, 50)], 3.4)
STRAP = Surface([(600, 116, 15, 76, 97), (676, 116, 16, 79, 101), (860, 116, 13, 90, 110), (960, 116, 13, 90, 110)], 4.4)
SHIN = Surface([(150, 116, 0, 36, 42), (240, 116, -4, 47, 54), (327, 116, -11, 55, 63), (430, 116, -6, 60, 67), (496, 116, 0, 60, 67)], 3)
GREAVE = Surface([(232, 116, 40, 32, 30), (262, 116, 43, 45, 38), (320, 116, 48, 56, 44), (400, 116, 53, 62, 42), (470, 116, 57, 64, 36)], 3)


def leg(s, label):
    part("Thigh" + label, dense=1.0)
    with mirrored(s):
        bearing(116, 980, 0, 69, 52, 190, seed=20 * s)
        body("Polymer", THIGH, 584, 952, (10, 12), rows=5, sides=18, name="frame", dense=0.8)
        body("Parkerized", FRONT, 604, 902, (8, 8), rows=4, sides=16, name="rail", dense=0.7)
        slots = [(0, 772 + 24 * j, 52, 9) for j in range(4)] if s > 0 else []
        plate("Basalt", [(-62, 640), (-34, 622), (34, 622), (62, 640), (78, 740), (80, 838), (52, 884), (-52, 884), (-80, 838), (-78, 740)],
              [(0, 8, 2.2), (7, 9.5, 0)], on=FRONT, r=11, step=(24, 60), name="cuisse", slots=slots, handed=s,
              grooves=[((-90, 704), (90, 704))], marks=[("text", "R-04", 0, 746, 15, "white")] if s > 0 else [])
        screws(FRONT, [(-56, 722, 8.6), (56, 722, 8.6), (-40, 640, 8.6), (40, 640, 8.6)] + ([(-58, 846, 8.6), (58, 846, 8.6)] if s > 0 else []), 4)
        half = THIGH.half(800)
        plate("Basalt", [(half * 0.36, 716), (half * 0.40, 690), (half * 0.66, 690), (half * 0.70, 720), (half * 0.72, 826), (half * 0.62, 846),
                         (half * 0.40, 846), (half * 0.35, 826)], [(0, 9, 2.2), (7, 10, 0)], on=THIGH, r=9, step=(24, 60), name="tasset", handed=s,
              team_y=(790, 846), grooves=[((0, 786), (400, 786))],
              marks=[("text", "KILN-04", half * 0.53, 760, 13, "white"), ("arrow", "", half * 0.53, 736, 18, "white")])
        screws(THIGH, [(half * 0.41, 834, 9.6), (half * 0.66, 834, 9.6), (half * 0.41, 702, 9.6), (half * 0.66, 702, 9.6)], 3.8)
        for y in (676, 860):
            around = STRAP.half(y)
            plate("Weave", box(2 * around - 4, 36, dy=y), 5, on=STRAP, bevel=1.2, r=1, step=(52, 200), name="strap", tape=36)
            buckle(207, y, 30, 46, 40, "+x")
        if s < 0:
            pouch(116, 772, 131, 128, 150, 44, seed=52, flap=0.38)
        actuator("Parkerized", (194, 858, -33), "-y", 250, 18, 150, 10)
        turned("Iron", (194, 612, -33), "x", [(12, -14), (14, -13, 1), (14, 13, 1), (12, 14)], name="eye", levels=ONLY_NEAR)

    part("Shin" + label, dense=1.0)
    with mirrored(s):
        bearing(116, 548, 0, 69, 40, 202, seed=11 * s)
        body("Polymer", SHIN, 160, 492, (8, 8), rows=5, sides=16, name="frame", dense=0.8)
        body("Parkerized", GREAVE, 240, 466, (6, 6), rows=3, sides=14, name="rail", dense=0.6)
        plate("Basalt", [(-40, 252), (-22, 240), (22, 240), (40, 252), (62, 316), (74, 400), (66, 440), (-66, 440), (-74, 400), (-62, 316)],
              [(0, 9, 2.4), (8, 11, 0)], on=GREAVE, r=11, step=(20, 60), name="greave", handed=s, slots=[(0, 352 + 18 * j, 46, 7) for j in range(3)],
              grooves=[((-80, 330), (80, 330))], marks=[("text", "L-04" if s < 0 else "R-04", 0, 300, 13, "white")])
        screws(GREAVE, [(-54, 420, 10), (54, 420, 10), (-28, 260, 10), (28, 260, 10)], 4)
        # The knee: a shell with a rubber pad that takes the floor.
        plate("Basalt", box(152, 194, 40), [(0, 40, 9), (13, 56, 6), (30, 60, 0)], frame((116, 534, 64)), r=15, crown=5, name="knee",
              team_y=(-52, 30), grooves=[((-80, 31), (80, 31)), ((-80, -53), (80, -53))])
        plate("Gasket", box(96, 112, 26), [(0, 10, 4), (9, 13, 3), (14, 9, 1.5), (18, 9, 0)], frame((116, 552, 124)), r=9, name="kneepad",
              slots=[(0, y, 46, 7) for y in (-22, 0, 22)])
        for x, y in ((-60, 62), (60, 62), (-60, -66), (60, -66)):
            screw((116 + x, 534 + y, 119 if y > 0 else 118), (0.25 * np.sign(x), 0, 1), 4.6)
        for dx in (-41, 41):
            actuator("Parkerized", (116 + dx, 442, -45), "-y", 288, 19, 178, 10)
        actuator("Parkerized", (116, 296, 60), "-y", 150, 20, 64, 11)
        sweep("Gasket", [(116, 487, -40), (116, 432, -86), (116, 330, -102), (116, 215, -74), (116, 172, -24)], 23, ribs=9, bend=2, name="hose")

    part("Foot" + label, dense=0.95)
    with mirrored(s):
        bearing(116, 124, 0, 50, 56, 176, seed=5 * s)
        plate("Gasket", [(-60, -138), (60, -138), (72, -100), (74, 40), (66, 116), (44, 141), (-44, 141), (-66, 116), (-74, 40), (-72, -100)],
              [(0, 20, 2), (4, 24, 1.5), (3, 44, 3), (9, 47, 0)], frame((116, 0.5, 42), "+y", (0, 0, 180)), r=16, back=False, name="sole", lugs=True)
        shoe = Surface([(38, 116, 26, 67, 120, 4), (70, 116, 22, 66, 113, 3.8), (94, 116, 8, 58, 92, 3.4), (116, 116, -2, 46, 62, 3)])
        body("Parkerized", shoe, 40, 112, (2, 10), rows=2, sides=22, name="shoe")
        toe = Surface([(36, 116, 129, 75, 63, 3.8), (66, 116, 128, 75, 62, 3.6), (92, 116, 123, 72, 58, 3.3), (110, 116, 113, 60, 48, 2.9), (120, 116, 104, 44, 36, 2.6)])
        body("Basalt", toe, 42, 118, (3, 7), rows=3, sides=24, name="toe", grooves_world=((84, 1.8, 1.4),))
        for y, z, turn in ((112, 66, 16), (117, 38, 6)):
            plate("Iron", box(126 - (z < 50) * 14, 25, 5), [(0, 9, 2.4), (6, 10, 0)], frame((116, y - 6, z), "+y", (turn, 0, 0)), r=5, name="instep",
                  levels=(NEAR, FAR) if z > 50 else ONLY_NEAR)
        plate("Parkerized", box(104, 58, 14), [(0, 8, 2.2), (7, 9, 0)], frame((116, 72, -87), "-z"), r=8, name="heel",
              marks=[("text", "04", 0, 0, 24, "white")])


# ---- Arms ----

SHOULDER = Surface([(1370, 258, 1, 72, 86, 3), (1400, 258, 1, 90, 98, 3), (1440, 258, 0, 98, 103, 3), (1490, 258, -4, 97, 104, 2.9),
                    (1530, 258, -7, 90, 98, 3), (1556, 258, -9, 80, 91, 3), (1577, 258, -9, 64, 76, 3), (1590, 258, -9, 46, 58, 3),
                    (1597, 258, -9, 26, 38, 3)])
UPPER = Surface([(1150, 258, 0, 40, 45), (1240, 258, 0, 47, 52), (1311, 258, 0, 53, 59), (1420, 258, 0, 48, 54)], 3)
FORE = Surface([(876, 258, 0, 37, 41), (941, 258, 0, 47, 48), (1030, 258, 1, 57, 56), (1096, 258, 0, 62, 58), (1134, 258, 0, 54, 48)], 3)


def arm(s, label):
    part("Arm" + label, dense=1.15)
    with mirrored(s):
        turned("Iron", (192, 1474, 0), "x", [(50, 0), (68, 3, 3), (68, 122, 3), (50, 126)], name="joint", dense=0.5)
        body("Parkerized", SHOULDER, 1378, 1592, (6, 4), rows=5, sides=20, name="liner", dense=0.6)
        half = SHOULDER.half(1460)
        turn = 2 * half
        # The shell goes from the breast over the outside to the back.
        plate("Basalt", [(-88, 1408), (-74, 1396), (turn - 120, 1396), (turn - 106, 1408), (turn - 106, 1500), (turn - 122, 1513), (-72, 1513),
                         (-88, 1500)], [(0, 8, 2.4), (7, 9.5, 0)], on=SHOULDER, r=8, step=(26, 44), name="pauldron", team_y=(1404, 1513), handed=s,
              grooves=[((half * 0.24, 1390), (half * 0.24, 1520)), ((half * 0.78, 1390), (half * 0.78, 1520))])
        screws(SHOULDER, [(-46, 1420, 9.2), (-46, 1492, 9.2), (56, 1420, 9.2), (56, 1492, 9.2), (turn - 146, 1420, 9.2), (turn - 146, 1492, 9.2)], 4.4)
        body("Basalt", SHOULDER, 1520, 1597, (3, 6), rows=3, sides=24, grow=7, name="crown", grooves_x_at=258, grooves_world=((1533, 1.5, 0.9),))
        rim = SHOULDER.half(1527)
        screws(SHOULDER, [(rim * q, 1527, 6.6) for q in (-0.32, 0.12, 0.5, 0.88, 1.3)], 3.6)
        plate("Basalt", [(-34, -58), (34, -58), (42, -44), (42, 40), (28, 58), (-28, 58), (-42, 40), (-42, -44)], [(0, 20, 3), (9, 23, 2), (16, 24, 0)],
              frame((258, 1581, -9), "+y"), r=7, crown=1.5, name="cap", part_line=9, handed=s,
              marks=[("arrow", "", 0, 20, 20, "white")] if s > 0 else [("text", "L", 0, 20, 18, "white")])
        for x, z in ((-29, -40), (29, -40), (-26, 38), (26, 38)):
            screw((258 + x, 1602.5, -9 - z), (0, 1, 0), 4)
        # A plate with the number on the outside.
        plate("Parkerized", box(132, 100, 16), [(0, 13, 2.8), (8, 15, 0)], frame((355, 1462, -2), "+x"), r=8, name="badge")
        plate("Basalt", box(100, 70, 10), [(0, 5, 1.8), (5, 6, 0)], frame((369, 1462, -2), "+x"), r=6, name="number_side", team=True, handed=s,
              marks=[("text", "04", -15, 0, 34, "white"), ("text", "K7", 31, 9, 14, "white"), ("text", "NEU", 31, -9, 9, "white")])
        for dy in (-41, 41):
            for z in (-54, 50):
                screw((369.6, 1462 + dy, z), (1, 0, 0), 4)
        # The pin that the shell hangs on.
        turned("Iron", (258, 1470, 100), "z", [(26, 0), (29, 6, 1), (29, 15, 2.4), (20, 16, 1), (18, 12.5, 0.8), (12, 12.5, 0.8), (11, 19, 1.6), (2, 19.5)],
               sides=14, name="pin")
        for k in range(5):
            a = np.radians(72 * k + 9)
            screw((258 + 24 * np.sin(a), 1470 + 24 * np.cos(a), 115), (0, 0, 1), 2.4, washer=False)
        plate("Hazard", box(70, 14, 3), 8, frame((258, 1414, 104.5), turn=(7, 0, 0)), r=2, bevel=1.2, name="label", levels=ONLY_NEAR,
              marks=[("text", "NO STEP", 0, 0, 7, "ink")])
        # The upper arm: a bone, a boot at its top, two actuators in front and a guard outside.
        body("Polymer", UPPER, 1160, 1412, (6, 0), rows=4, sides=16, name="frame", dense=0.8)
        boot = [(52, 0)]
        for k in range(4):
            boot += [(62, 6 + 11 * k, 2.5), (54, 11.5 + 11 * k, 2.5)]
        turned("Gasket", (258, 1338, 0), "y", boot + [(58, 50)], sides=16, name="boot")
        turned("Iron", (258, 1322, 0), "y", [(56, 0), (62, 1, 1), (62, 16, 1.6), (54, 18)], name="ring")
        for dx in (-29, 29):
            actuator("Parkerized", (258 + dx, 1326, 43), "-y", 158, 15, 84, 7.5)
        arc = UPPER.half(1250)
        plate("Basalt", [(arc * 0.26, 1194), (arc * 0.34, 1182), (arc * 0.72, 1182), (arc * 0.80, 1194), (arc * 0.84, 1296), (arc * 0.76, 1308),
                         (arc * 0.30, 1308), (arc * 0.22, 1296)], [(0, 8, 2), (6, 9, 0)], on=UPPER, r=8, step=(22, 60), name="rerebrace", handed=s,
              slots=[(arc * 0.53, 1212 + 14 * j, 36, 6) for j in range(3)], marks=[("text", "A-04", arc * 0.53, 1278, 13, "white")])
        screws(UPPER, [(arc * 0.32, 1296, 8.6), (arc * 0.74, 1296, 8.6)], 3.4)
        sweep("Gasket", [(258, 1398, -38), (292, 1362, -76), (298, 1290, -78), (292, 1220, -70), (258, 1160, -36)], 18, ribs=7, bend=2, name="hose")

    part("Fore" + label, dense=1.2)
    with mirrored(s):
        bearing(258, 1154, 0, 55, 200, 322, seed=30 * s)
        body("Polymer", FORE, 886, 1122, (4, 8), rows=4, sides=16, name="frame", dense=0.8)
        ring = FORE.half(1040)
        plate("Basalt", [(-ring * 0.14, 960), (ring * 0.02, 914), (ring * 0.72, 914), (ring * 0.90, 960), (ring * 0.96, 1090), (ring * 0.86, 1110),
                         (-ring * 0.12, 1110), (-ring * 0.22, 1090)], [(0, 8, 2.2), (7, 9.5, 0)], on=FORE, r=11, step=(20, 46), name="vambrace", handed=s,
              grooves=[((-300, 1046), (ring * 1.2, 1046)), ((ring * 0.46, 890), (ring * 0.46, 1046))], team_y=(1052, 1084),
              slots=[(ring * 0.70, 958 + 14 * j, 30, 6) for j in range(4)], marks=[("text", "KILN-04", ring * 0.20, 990, 13, "white", 90)])
        screws(FORE, [(-ring * 0.08, 1094, 9), (ring * 0.80, 1094, 9), (ring * 0.08, 928, 9), (ring * 0.66, 928, 9), (ring * 0.40, 1034, 9)], 3.8)
        plate("Parkerized", [(-ring * 0.82, 964), (-ring * 0.70, 934), (-ring * 0.40, 934), (-ring * 0.29, 964), (-ring * 0.29, 1080),
                             (-ring * 0.36, 1096), (-ring * 0.80, 1096), (-ring * 0.88, 1080)], [(0, 6, 1.8), (6, 7, 0)], on=FORE, r=9, step=(22, 60),
              name="inner", part_line=9)
        screws(FORE, [(-ring * 0.40, 1078, 6.6), (-ring * 0.72, 1078, 6.6), (-ring * 0.55, 950, 6.6)], 3.2)
        sweep("Copper", [(222, 1108, -46), (212, 1040, -58), (222, 960, -50), (238, 900, -34), (246, 880, -28)], 10, name="hose", bend=2)
        turned("Hazard", (258, 900, 0), "y", [(46, 0), (50, 1, 1), (50, 12, 1.4), (46, 13)], name="ring")
        turned("Gasket", (258, 858, 0), "y", [(34, 0), (42, 5, 2.5), (35, 12, 2.5), (43, 20, 2.5), (36, 27, 2.5), (44, 35, 2.5), (38, 44)], name="boot")
        turned("Iron", (258, 820, 0), "y", [(31, 0), (35, 2, 1.5), (35, 38, 2), (30, 42)], name="cuff")


# ---- Carbine ----

def slab(material, outline, width, x=92, bevel=2.0, r=5, **look):
    """A plate along the rifle that is seen from both sides. The outline is
    (z, y), clockwise as one looks from the right."""
    return plate(material, [(-z, y) for z, y in outline], width, frame((x - width / 2, 0, 0), "+x"), bevel=bevel, r=r, back=True, **look)


def carbine():
    part("Carbine", dense=1.35)
    x = 92
    slab("Polymer", [(118, 1436), (118, 1536), (210, 1534), (284, 1530), (284, 1454), (214, 1452), (160, 1428)], 58, name="stock", r=9, bevel=4,
         slots=[(-196, 1497, 74, 16)])
    plate("Gasket", box(66, 122, 14), [(0, 20, 5), (8, 23, 0)], frame((x, 1482, 134), "-z"), r=8, name="butt", ribs_plate=(9, 1.6))
    slab("Iron", [(268, 1452), (268, 1532), (284, 1545), (500, 1545), (514, 1534), (514, 1470), (478, 1452), (398, 1446), (330, 1446)], 66, name="receiver", r=6,
         bevel=2.6, grooves=[((-520, 1484), (-262, 1484))], pins=[(-300, 1466), (-476, 1466), (-352, 1462)],
         marks=[("text", "NEU C-7", -330, 1516, 11, "etch"), ("text", "0412-31", -330, 1503, 6, "etch"), ("text", "SAFE", -300, 1476, 5, "etch")],
         slots=[(-416 - 20 * j, 1466, 9, 16) for j in range(3)])
    slab("Hazard", [(498, 1464), (498, 1532), (520, 1539), (672, 1539), (690, 1526), (690, 1466), (672, 1452), (520, 1452)], 64, name="handguard", r=7, bevel=6,
         slots=[(-544 - 34 * j, 1500, 22, 12) for j in range(4)] + [(-560 - 34 * j, 1472, 18, 8) for j in range(3)])
    plate("Iron", box(34, 380), [(0, 7, 1), (-4, 11, 1), (-4, 15, 1), (0, 19, 1.4), (3, 19, 0)], frame((x, 1536, 467), "+y"), r=2, name="rail", teeth=10)
    # The bolt runs in a raised housing on both sides, above where the frame parts.
    for side, face in ((-1, "-x"), (1, "+x")):
        plate("Parkerized", [(-106, -13), (100, -13), (106, -4), (106, 9), (94, 17), (-94, 17), (-106, 6)], [(0, 4, 1.6), (4, 5.5, 0)],
              frame((x + side * 32, 1509, 396), face), r=4, name="housing", slots=[(-side * -72 + 9 * j, 1, 4, 16) for j in range(-2, 3)] if side < 0 else [])
        for z in (302, 490):
            screw((x + side * 37.5, 1503, z), (side, 0, 0), 3.4)
    # Where the cases leave.
    plate("Titanium", box(84, 25, 4), [(0, 4, 1), (4, 4, 0.8), (5, 2, 0.3)], frame((x + 35.5, 1511, 398), "+x"), r=3, name="port", levels=ONLY_NEAR)
    plate("Iron", box(20, 12, 3), 14, frame((x + 32, 1532, 344), "+x"), r=3, bevel=2, name="handle", levels=ONLY_NEAR)
    for side, face in ((-1, "-x"), (1, "+x")):
        plate("Polymer", box(26, 11, 3), 5, frame((x + side * 32, 1478, 316), face), r=4, bevel=1.6, name="lever", levels=ONLY_NEAR)
    slab("Polymer", [(312, 1452), (364, 1452), (360, 1410), (358, 1336), (312, 1328), (310, 1342), (320, 1410)], 44, name="grip", r=10, bevel=7, ribs_grip=True)
    sweep("Iron", [(x, 1449, 362), (x, 1418, 372), (x, 1408, 390), (x, 1416, 408), (x, 1448, 412)], (12, 4, 1), out=(x, 1440, 388), bend=2,
          name="trigger guard", levels=ONLY_NEAR)
    slab("Polymer", [(406, 1450), (492, 1450), (488, 1380), (474, 1300), (464, 1262), (384, 1275), (390, 1310), (403, 1386)], 50, name="magazine", r=6, bevel=4,
         slots=[(-444, 1352 + 26 * j, 48, 6) for j in range(3)], marks=[("text", "30", -434, 1318, 14, "etch")])
    slab("Iron", [(380, 1280), (466, 1264), (470, 1248), (466, 1240), (378, 1254), (374, 1266)], 60, name="base", r=4, bevel=4)
    # The sight.
    slab("Iron", [(334, 1552), (334, 1566), (344, 1574), (408, 1574), (416, 1566), (416, 1552)], 46, name="mount", r=3)
    turned("Iron", (x, 1588, 330), "z", [(24, 0), (27, 1, 1.5), (27, 12, 1.5), (31, 14, 2), (31, 74, 2), (34, 76, 1.5), (34, 92, 2), (28.5, 92, 1), (27, 84, 0.5)],
           name="tube", grooves_t=(18, 24, 30), marks=[("text", "NEU OPT", 0, 44, 6, "etch")])
    turned("Obsidian", (x, 1588, 411), "z", [(27.5, 0), (27.5, 2.5, 0.6), (14, 4.5), (1, 5)], name="glass")
    turned("Beacon", (x, 1589, 413), "z", [(6, 0), (6, 4.0, 1), (1, 4.6)], name="lamp", sides=10)
    turned("Iron", (x, 1612, 372), "y", [(11, 0), (11, 11, 1.5), (1, 11.5)], name="knob", levels=ONLY_NEAR)
    # Barrel and muzzle, whose end stays where the shots begin.
    turned("Parkerized", (x, 1493, 664), "z", [(17, 0), (17, 70, 0), (19, 71, 1), (29, 74, 2.5), (29, 128, 2.5), (22, 131, 1), (22, 136, 1), (27, 138, 1.5),
                                               (27, 144, 1), (24, 146, 1), (24, 151, 1), (27, 153, 1), (27, 159, 1), (24, 161, 1), (24, 166, 1), (27, 168, 1),
                                               (27, 182, 2), (18, 186, 1.2), (12, 186, 1), (11, 178, 0)], sides=14, name="muzzle")
    # The hands, which close around the two places where the arms aim. The game
    # tells them from the carbine by material and place, tag_gloves() in mesh.c.
    for s, y, z in ((1, 1407, 335), (-1, 1448, 571)):
        face = "+x" if s > 0 else "-x"
        soft("Leather", (x + s * 45, y + 2, z), (92, 100, 52), face, round_=0.55, puff=1.6, seed=60 + s, name="palm")
        plate("Nitride", box(72, 76, 14), [(0, 11, 4), (9, 13, 1.5), (12, 11, 1), (18, 11, 0)], frame((x + s * 65, y + 2, z), face), r=8, crown=2, name="back",
              slots=[(0, 0, 34, 5), (0, 12, 34, 5), (0, -12, 34, 5)])
        if s < 0:
            slab("Iron", [(554, 1456), (588, 1456), (584, 1380), (572, 1370), (556, 1376)], 34, name="foregrip", r=6, bevel=5)
        for j in range(4):
            yy = y + 35 - j * 22.5
            k = 1 - 0.07 * abs(j - 1)
            sweep("Leather", [(x + s * 50, yy, z + 18), (x + s * 48, yy - 1, z + 40), (x + s * 30, yy - 2, z + 53), (x + s * 5, yy - 2, z + 54 * k),
                              (x - s * 16, yy - 1, z + 47), (x - s * 29, yy, z + 26)], (21, 21, 8.5), sides=8, out=(x, yy, z + 8), bend=2, name="finger", seed=j)
            plate("Nitride", box(25, 17, 4), [(0, 6, 2.2), (4, 7, 0)], frame((x + s * 62, yy, z + 36), face, (0, 40, 0)) if s > 0 else
                  frame((x + s * 62, yy, z + 36), face, (0, -40, 0)), r=4, name="knuckle", levels=ONLY_NEAR)
        sweep("Leather", [(x + s * 48, y + 24, z - 28), (x + s * 26, y + 42, z - 42), (x + s * 2, y + 42, z - 40), (x - s * 16, y + 34, z - 24)],
              (24, 23, 9), out=(x, y, z), bend=2, name="finger", seed=5)
        sweep("Gasket", [(x + s * 40, y + 3, z + 4), (x + s * 50, y - 10, z - 20), (x + s * 58, y - 23, z - 37)], (70, 62, 26), out=(x - s * 200, y, z), bend=1,
              name="cuff")
        sweep("Leather", [(x + s * 48, y - 7, z - 14), (x + s * 54, y - 16, z - 27)], (74, 66, 27), out=(x - s * 200, y, z), name="wrist strap", tape=22)


def build():
    pelvis()
    torso()
    head()
    for s, label in ((-1, "L"), (1, "R")):
        leg(s, label)
    for s, label in ((-1, "L"), (1, "R")):
        arm(s, label)
    carbine()
    return robot.pieces


if __name__ == "__main__":
    import kiln_bake

    kiln_bake.main(build(), MATERIALS, sys.argv[sys.argv.index("--") + 1:])
