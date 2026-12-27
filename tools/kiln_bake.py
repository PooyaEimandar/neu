"""Turn the pieces of tools/kiln.py into the meshes of the game and their atlas.

The game's mesh leaves out what nobody can see and gets charts. Then every texel
sends rays back along its normal to the high shape of its own piece, and what they
hit goes to kiln_paint.py. Only the last centimetres of occlusion are baked: the
large shadows are in the learned response of the vertices (docs/training.md).
"""

import argparse
import json
import struct
import time
from functools import lru_cache
from pathlib import Path

import bpy
import gear_atlas as atlas
import numpy as np
from kiln_shapes import FAR, HIGH, NEAR, unit
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
SIZE = 4096
# The far robot has the first quarter of the atlas in both directions.
CORNER = SIZE // 4
PARTS = ("Pelvis", "Torso", "Head", "ThighL", "ShinL", "FootL", "ThighR", "ShinR", "FootR", "ArmL", "ForeL", "ArmR", "ForeR", "Carbine")
# The reach of the occlusion, in millimetres.
REACH = 25.0


# ---- Meshes ----

def triangulate(mesh):
    """Triangles, and the face that each comes from."""
    v, tris, of = mesh.v, [], []
    for i, f in enumerate(mesh.f):
        if len(f) == 3:
            tris.append(f)
            of.append(i)
        elif len(f) == 4:
            a, b, c, d = f
            if np.sum((v[a] - v[c]) ** 2) <= np.sum((v[b] - v[d]) ** 2) * 1.0001:
                tris += [[a, b, c], [a, c, d]]
            else:
                tris += [[a, b, d], [b, c, d]]
            of += [i, i]
        else:
            f = [a for a, b in zip(f, f[1:] + f[:1]) if np.abs(v[a] - v[b]).max() > 1e-5]
            if len(f) < 3:
                continue
            p = v[f]
            n = np.zeros(3)
            for k in range(len(f)):
                n += np.cross(p[k], p[(k + 1) % len(f)])
            for t in clip_ears(p, unit(n)):
                tris.append([f[k] for k in t])
                of.append(i)
    return np.array(tris, np.int64), np.array(of, np.int64)


def clip_ears(p, normal):
    """The triangles of a polygon, the best shaped first."""
    a = unit(np.cross(normal, (1, 0, 0) if abs(normal[0]) < 0.9 else (0, 1, 0)))
    q = np.stack([p @ a, p @ np.cross(normal, a)], 1)
    ring, out = list(range(len(p))), []

    def cross(i, j, k):
        d, e = q[j] - q[i], q[k] - q[j]
        return d[0] * e[1] - d[1] * e[0]

    while len(ring) > 3:
        best = None
        for m, j in enumerate(ring):
            i, k = ring[m - 1], ring[(m + 1) % len(ring)]
            area = cross(i, j, k)
            if area <= 1e-9:
                continue
            others = [x for x in ring if x not in (i, j, k)]
            o = q[others]
            inside = np.ones(len(o), bool)
            for s, t in ((i, j), (j, k), (k, i)):
                d = q[t] - q[s]
                inside &= d[0] * (o[:, 1] - q[s][1]) - d[1] * (o[:, 0] - q[s][0]) > 1e-9
            if inside.any():
                continue
            longest = max(np.sum((q[i] - q[j]) ** 2), np.sum((q[j] - q[k]) ** 2), np.sum((q[k] - q[i]) ** 2))
            score = area / longest
            if best is None or score > best[0]:
                best = (score, m, (i, j, k))
        if best is None:
            best = (0, 1, (ring[0], ring[1], ring[2]))
        out.append(best[2])
        ring.pop(best[1])
    out.append(tuple(ring))
    return out


def shade(v, tris, of, limit):
    """A normal for each corner of each triangle: the mean of the faces around
    that lie within `limit` degrees, the large ones first, so that a flat face
    stays flat and its narrow edge looks round."""
    p = v[tris]
    e = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    face = unit(e)
    size = np.linalg.norm(e, axis=1)
    # All triangles of one face count for its corners.
    whole = np.bincount(of, size)[of]
    corners = np.stack([unit(p[:, (k + 1) % 3] - p[:, k]) for k in range(3)], 1)
    back = np.stack([unit(p[:, k - 1] - p[:, k]) for k in range(3)], 1)
    angle = np.arccos(np.clip(np.einsum("ijk,ijk->ij", corners, back), -1, 1))
    weight = (whole[:, None] * angle).reshape(-1)
    at = tris.reshape(-1)
    order = np.argsort(at, kind="stable")
    start = np.searchsorted(at[order], np.arange(len(v) + 1))
    count = np.diff(start)
    out = np.zeros((len(at), 3))
    owner = np.repeat(np.arange(len(tris)), 3)
    least = np.cos(np.radians(limit))
    for n in np.unique(count[count > 0]):
        here = np.flatnonzero(count == n)
        ring = order[start[here][:, None] + np.arange(n)]
        f = face[owner[ring]]
        near = np.einsum("aik,ajk->aij", f, f) > least
        out[ring] = np.einsum("aij,aj,ajk->aik", near.astype(float), weight[ring], f)
    out = np.where(np.linalg.norm(out, axis=1, keepdims=True) > 1e-9, out, face[owner])
    return unit(out).reshape(-1, 3, 3)


def dome(rays):
    k = np.arange(rays)
    z = (k + 0.5) / rays
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(k * 2.39996), r * np.sin(k * 2.39996), z], 1)


def group(piece):
    """What moves as one: a hand lets go of the rifle that it holds."""
    if piece.part != "Carbine" or piece.material not in ("Leather", "Gasket", "Nitride", "Weave") or piece.look["name"] == "butt":
        return piece.part
    return "HandL" if piece.mesh[HIGH].v[:, 2].mean() > 480 else "HandR"


def seen(pieces, meshes, spacing):
    """For every triangle, the share of rays that get away from its group, from
    the first place on it where one does. It is 0 where none does: these can be
    left out: a third of all lies inside or under something else. Looks at
    places `spacing` apart, the corners included, so what is wrongly left out is
    a hole smaller than that."""
    fan = dome(40)
    out = []
    groups = [group(p) for p in pieces]
    trees = {}
    for g in dict.fromkeys(groups):
        v, f, count = [], [], 0
        for i, x in enumerate(groups):
            if x == g:
                v.append(meshes[i][0])
                f.append(meshes[i][1] + count)
                count += len(v[-1])
        trees[g] = BVHTree.FromPolygons(np.concatenate(v).tolist(), np.concatenate(f).tolist()).ray_cast
    for g, (v, tris, _) in zip(groups, meshes):
        cast = trees[g]
        p = v[tris]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area = np.linalg.norm(n, axis=1) / 2
        n = unit(n)
        a = unit(np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, (1.0, 0, 0), (0, 1.0, 0))))
        basis = np.stack([a, np.cross(n, a), n], 1)
        free = np.zeros(len(p))
        for t in np.flatnonzero(area > 1e-6):
            turned_ = [[Vector(d) for d in fan @ rotation @ basis[t]] for rotation in TURNS]
            for j, (s, r) in enumerate(lattice(p[t], spacing)):
                o = Vector(p[t, 0] + (p[t, 1] - p[t, 0]) * s + (p[t, 2] - p[t, 0]) * r + n[t] * 0.03)
                rays = turned_[j % len(TURNS)]
                inside = 0
                for d in rays:
                    _, face, _, far = cast(o, d)
                    if far is None:
                        free[t] = sum(cast(o, d)[0] is None for d in rays) / len(rays)
                        break
                    # Three walls seen from behind: this place is in a solid.
                    inside = inside + 1 if inside >= 0 and face.dot(d) > 0 else -1
                    if inside == 3:
                        break
                if free[t]:
                    break
        out.append(free)
    return out


# The same rays, turned about the normal, so that neighbours look elsewhere.
TURNS = [np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]) for a in np.arange(5) * 0.83]


@lru_cache(None)
def steps(k):
    """Places in a triangle, its middle first, then a grid from corner to corner."""
    grid = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
    # A hair away from the edges, where its neighbours begin.
    return [(1 / 3, 1 / 3)] + [(1 / 3 + (s - 1 / 3) * 0.96, 1 / 3 + (r - 1 / 3) * 0.96) for s, r in grid]


def lattice(p, spacing):
    longest = max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[1] - p[2]), np.linalg.norm(p[2] - p[0]))
    return steps(int(np.clip(np.ceil(longest / spacing), 1, 60)))


def low(pieces, level):
    """The game's mesh of a level, without its places in the atlas."""
    keep = [p for p in pieces if p.mesh[level] is not None]
    meshes = [(p.mesh[level].v, *triangulate(p.mesh[level])) for p in keep]
    open_ = seen(keep, meshes, 3 if level == NEAR else 9)
    out = []
    total = 0
    for p, (v, tris, of), free in zip(keep, meshes, open_):
        normal = shade(v, tris, of, 66 if level == NEAR else 80)
        area = np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1)
        good = free > 0
        total += len(tris)
        if not good.any():
            continue
        out.append({"piece": p, "v": v, "local": p.mesh[level].local, "t": tris[good], "n": normal[good], "free": free[good],
                    "cuts": p.mesh[level].cuts, "level": level})
    print(f"{'near' if level == NEAR else 'far'}: {total} triangles, {sum(len(q['t']) for q in out)} that can be seen", flush=True)
    return out


# ---- Charts ----

def unfold(items):
    """UVs in millimetres for each corner of each triangle, cut where the shapes
    say so, and the number of the chart."""
    v, t, cuts, count = [], [], set(), 0
    for q in items:
        v.append(q["v"] + (0, 0, 0))
        t.append(q["t"] + count)
        cuts |= {(min(a, b) + count, max(a, b) + count) for a, b in q["cuts"]}
        count += len(q["v"])
    v, t = np.concatenate(v), np.concatenate(t)
    mesh = bpy.data.meshes.new("unfold")
    mesh.from_pydata(v.tolist(), [], t.tolist())
    mesh.uv_layers.new(name="UVMap")
    for e in mesh.edges:
        a, b = e.vertices
        e.use_seam = (min(a, b), max(a, b)) in cuts
    thing = bpy.data.objects.new("unfold", mesh)
    bpy.context.collection.objects.link(thing)
    bpy.context.view_layer.objects.active = thing
    thing.select_set(True)

    def layer():
        out = np.empty(len(mesh.loops) * 2, np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", out)
        return out.reshape(-1, 3, 2).astype(np.float64)

    def edit(what, chosen=None):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT" if chosen is None else "DESELECT")
        if chosen is not None:
            bpy.ops.object.mode_set(mode="OBJECT")
            mesh.polygons.foreach_set("select", chosen)
            bpy.ops.object.mode_set(mode="EDIT")
        what()
        bpy.ops.object.mode_set(mode="OBJECT")

    edit(lambda: bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=True, correct_aspect=False, margin=0))
    uv = layer()
    chart = atlas.islands(t, uv)
    uv, worst = to_scale(v, t, uv, chart)
    # What does not lie flat without a crease is laid out face by face.
    bad = worst[chart] > 1.9
    if bad.any():
        edit(lambda: bpy.ops.uv.smart_project(angle_limit=np.radians(60), island_margin=0, area_weight=0, correct_aspect=False,
                                              scale_to_bounds=False), bad)
        again = layer()
        uv = np.where(bad[:, None, None], again, uv / 1e3)
        chart = atlas.islands(np.where(bad[:, None], t + len(v), t), uv)
        uv, worst = to_scale(v, t, uv, chart)
    print(f"{chart.max() + 1} charts, {bad.sum()} of {len(t)} triangles by projection, stretch {np.percentile(worst[chart], 99):.2f} at 99 %")
    bpy.data.objects.remove(thing)
    return uv, chart


def to_scale(v, t, uv, chart):
    """Each chart in millimetres, and how much longer its longest way is than its
    shortest, where it is stretched most (90 %)."""
    p, c = v[t], uv
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d, g = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    solid = np.linalg.norm(np.cross(e, f), axis=1) / 2
    flat = np.abs(d[:, 0] * g[:, 1] - d[:, 1] * g[:, 0]) / 2
    scale = np.sqrt(np.bincount(chart, solid) / np.maximum(np.bincount(chart, flat), 1e-18))
    # The singular values of the way from the plane of the triangle to the atlas.
    x = unit(e)
    y = unit(np.cross(np.cross(e, f), e))
    a = np.stack([np.einsum("ij,ij->i", e, x), np.einsum("ij,ij->i", f, x), np.zeros(len(e)), np.einsum("ij,ij->i", f, y)], 1).reshape(-1, 2, 2)
    b = np.stack([d[:, 0], g[:, 0], d[:, 1], g[:, 1]], 1).reshape(-1, 2, 2)
    det = a[:, 0, 0] * a[:, 1, 1]
    inverse = np.stack([a[:, 1, 1], -a[:, 0, 1], np.zeros(len(e)), a[:, 0, 0]], 1).reshape(-1, 2, 2) / np.maximum(det, 1e-9)[:, None, None]
    s = np.linalg.svd(b @ inverse, compute_uv=False)
    stretch = np.where(solid > 0.5, s[:, 0] / np.maximum(s[:, 1], 1e-12), 1)
    worst = np.ones(len(scale))
    order = np.lexsort((stretch, chart))
    ends = np.searchsorted(chart[order], np.arange(len(scale) + 1))
    total = np.cumsum(np.concatenate([[0], solid[order]]))
    for i in range(len(scale)):
        k = np.searchsorted(total, total[ends[i]] + 0.9 * (total[ends[i + 1]] - total[ends[i]]))
        worst[i] = stretch[order[min(max(k - 1, ends[i]), ends[i + 1] - 1)]]
    return uv * scale[chart][:, None, None], worst


def settle(uv, chart, wanted, size, gutter, hole=0):
    """Lay the charts out like bricks that fall: the tallest first, each turned
    and moved to where the least room is lost under it. All get the texels that
    `wanted` asks for, times the largest number that fits. `hole` keeps a square
    at the origin free."""
    count = chart.max() + 1
    uv = uv * wanted[:, None, None]
    order = np.argsort(chart, kind="stable")
    ends = np.searchsorted(chart[order], np.arange(count + 1))
    shapes = []
    for i in range(count):
        here = order[ends[i]:ends[i + 1]]
        p = uv[here].reshape(-1, 2)
        best = None
        for a in np.radians(np.arange(0, 90, 2.0)):
            r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            span = np.ptp(p @ r, axis=0)
            if best is None or span[0] * span[1] < best[0] * 0.985:
                best = (span[0] * span[1], r)
        q = p @ best[1]
        q -= q.min(0)
        uv[here] = q.reshape(-1, 3, 2)
        shapes.append((here, q.max(0)))
    cell = 4 if size > 2048 else 2

    def outline(here, scale, turn):
        """The lowest and highest cell of a chart in each column, turned by
        quarters."""
        q = uv[here] * scale
        for _ in range(turn):
            q = np.stack([-q[..., 1], q[..., 0]], -1)
        q = q - q.reshape(-1, 2).min(0)
        wide = int(np.ceil((q[..., 0].max() + gutter) / cell)) + 1
        low_, high_ = np.full(wide, np.inf), np.full(wide, -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, r = q[:, a], q[:, b]
            steps = np.maximum(np.ceil(np.abs(r - p).max(1) / cell), 1).astype(int)
            k = np.repeat(np.arange(len(p)), steps + 1)
            s = np.concatenate([np.arange(n + 1) / n for n in steps])
            w = p[k] + (r[k] - p[k]) * s[:, None]
            x0 = ((w[:, 0]) / cell).astype(int)
            x1 = ((w[:, 0] + gutter) / cell).astype(int)
            for x in (x0, x1, (x0 + x1) // 2):
                np.minimum.at(low_, x, w[:, 1])
                np.maximum.at(high_, x, w[:, 1])
        # The gutter reaches over columns, too.
        for _ in range(int(np.ceil(gutter / cell / 2))):
            low_ = np.minimum(low_, np.minimum(np.roll(low_, 1), np.roll(low_, -1)))
            high_ = np.maximum(high_, np.maximum(np.roll(high_, 1), np.roll(high_, -1)))
        return q, low_, high_

    tall = sorted(range(count), key=lambda i: (-max(shapes[i][1]), i))

    def lay(scale):
        columns = size // cell
        sky = np.zeros(columns)
        if hole:
            sky[:hole // cell] = hole
        spots = {}
        for i in tall:
            here, _ = shapes[i]
            best = None
            for turn in range(4):
                q, low_, high_ = outline(here, scale, turn)
                n = len(low_)
                if n > columns:
                    continue
                windows = np.lib.stride_tricks.sliding_window_view(sky, n)
                rest = np.maximum((windows - low_).max(1), 0)
                top = rest + high_.max() + gutter
                lost = (rest[:, None] + low_ - windows).sum(1) if n < 400 else np.zeros(len(rest))
                cost = np.where(top <= size, top + 0.6 * lost / n, np.inf)
                x = int(cost.argmin())
                if np.isfinite(cost[x]) and (best is None or cost[x] < best[0] - 1e-9):
                    best = (cost[x], x, rest[x], q, high_, n)
            if best is None:
                return None
            _, x, y, q, high_, n = best
            sky[x:x + n] = np.maximum(sky[x:x + n], y + high_ + gutter)
            spots[i] = q + (x * cell + gutter / 2, y + gutter / 2)
        return spots

    area = sum(np.abs(np.cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]))) / 2
    # Down until it fits, then five times half way back.
    scale = np.sqrt(0.74 * (size * size - hole * hole) / area)
    while (best := lay(scale)) is None:
        scale *= 0.94
    low_, high_ = scale, scale / 0.94
    for _ in range(4):
        scale = (low_ + high_) / 2
        got = lay(scale)
        if got is None:
            high_ = scale
        else:
            low_, best = scale, got
    out = np.zeros_like(uv)
    for i, q in best.items():
        out[shapes[i][0]] = q
    print(f"{100 * area * low_ ** 2 / (size * size - hole * hole):.0f}% of the texels in use, {1000 * low_:.0f} texels a metre at a density of 1")
    return out


def chart(items, size, gutter, hole=0):
    uv, number = unfold(items)
    wanted = np.concatenate([np.full(len(q["t"]), q["piece"].look.get("dense", 1.0)) * np.where(q["free"] < 0.05, 0.45, np.where(q["free"] < 0.14, 0.75, 1.0))
                             if q["level"] == NEAR else np.where(q["free"] < 0.05, 0.6, 1.0) for q in items])
    area = np.concatenate([np.linalg.norm(np.cross(q["v"][q["t"][:, 1]] - q["v"][q["t"][:, 0]], q["v"][q["t"][:, 2]] - q["v"][q["t"][:, 0]]), axis=1) for q in items])
    wanted = (np.bincount(number, wanted * area) / np.maximum(np.bincount(number, area), 1e-12))[number]
    uv = settle(uv, number, wanted, size, gutter, hole)
    start = 0
    for q in items:
        q["uv"] = uv[start:start + len(q["t"])]
        start += len(q["t"])


def openness(prims):
    """What of the light of the room is not shut out by the robot itself within
    8.8 cm, at every vertex. The learned light of the game started from it, so
    keep the numbers what they are. What lies closer than 6 mm is left out: the
    atlas has it, texel by texel, and a vertex would spread it over a face."""
    at = np.concatenate([p["position"] for p in prims]) * 1000
    normal = np.concatenate([p["normal"] for p in prims])
    tris, count = [], 0
    for p in prims:
        tris.append(p["triangles"] + count)
        count += len(p["position"])
    cast = BVHTree.FromPolygons(at.tolist(), np.concatenate(tris).tolist()).ray_cast
    k = np.arange(40)
    y = (k + 0.5) / 20 - 1
    r = np.sqrt(1 - y * y)
    fan = np.stack([r * np.cos(k * 2.4), y, r * np.sin(k * 2.4)], 1)
    ways = [Vector(d) for d in fan]
    facing = normal @ fan.T
    out = np.zeros(len(at))
    for i, o in enumerate((at + 6 * normal).tolist()):
        o = Vector(o)
        for j in np.flatnonzero(facing[i] > 0):
            far = cast(o, ways[j], 88)[3]
            if far is not None:
                out[i] += (1 - far / 88) * facing[i, j]
    out = np.maximum(0.17, 1 - 0.084 * out)
    for p in prims:
        p["open"], out = out[:len(p["position"])], out[len(p["position"]):]


# ---- Files ----

def primitives(items):
    """One for each part and material, in a fixed order."""
    out = []
    for name in PARTS:
        here = [q for q in items if q["piece"].part == name]
        for material in dict.fromkeys(q["piece"].material for q in here):
            rows, count = {k: [] for k in ("position", "normal", "uv", "triangles")}, 0
            for q in here:
                if q["piece"].material != material:
                    continue
                t = q["t"].reshape(-1)
                normal = np.rint(q["n"].reshape(-1, 3) * 4096).astype(np.int64)
                uv = np.rint(q["uv"].reshape(-1, 2) / SIZE * 65535).astype(np.int64)
                key, first, back = np.unique(np.concatenate([t[:, None], normal, uv], 1), axis=0, return_index=True, return_inverse=True)
                rows["position"].append(q["v"][key[:, 0]] / 1000)
                rows["normal"].append(unit(q["n"].reshape(-1, 3)[first]))
                rows["uv"].append(key[:, 4:] / 65535)
                rows["triangles"].append(back.reshape(-1, 3) + count)
                count += len(key)
            out.append({"node": name, "material": material, **{k: np.concatenate(a) for k, a in rows.items()}})
    return out


def write(path, prims, materials):
    names = list(dict.fromkeys(p["material"] for p in prims))
    views, accessors, binary = [], [], bytearray()

    def add(array, kind, target, **more):
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes, "target": target})
        accessors.append({"bufferView": len(views) - 1, "componentType": {"f": 5126, "H": 5123, "I": 5125}[array.dtype.char], "count": len(array),
                          "type": kind, **more})
        binary.extend(array.tobytes())
        return len(accessors) - 1

    nodes, meshes = [], []
    for name in PARTS:
        rows = []
        for p in prims:
            if p["node"] != name:
                continue
            at = p["position"].astype(np.float32)
            light = np.rint(p["open"] * 65535).astype(np.uint16)
            rows.append({"attributes": {
                "POSITION": add(at, "VEC3", 34962, min=at.min(0).tolist(), max=at.max(0).tolist()),
                "NORMAL": add(p["normal"].astype(np.float32), "VEC3", 34962),
                "COLOR_0": add(np.repeat(light[:, None], 4, 1), "VEC4", 34962, normalized=True),
                "TEXCOORD_0": add(p["uv"].astype(np.float32), "VEC2", 34962)},
                "indices": add(p["triangles"].reshape(-1).astype(np.uint16 if len(at) < 65536 else np.uint32), "SCALAR", 34963),
                "material": names.index(p["material"]), "mode": 4})
        nodes.append({"mesh": len(meshes), "name": name})
        meshes.append({"name": name, "primitives": rows})
    gltf = {"asset": {"generator": "tools/kiln.py", "version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes,
            "materials": [{"name": n, "pbrMetallicRoughness": {"baseColorFactor": [*materials[n][0], 1], "metallicFactor": materials[n][1],
                                                              "roughnessFactor": materials[n][2]}} for n in names],
            "meshes": meshes, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary)) + struct.pack("<I4s", len(text), b"JSON") + text
                           + struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    print(f"{Path(path).name}: {sum(len(p['triangles']) for p in prims)} triangles, {sum(len(p['position']) for p in prims)} vertices")


# ---- The bake ----

class Texels:
    """What the painter knows of every texel that shows something."""


def gather(items, rays):
    """The place in the atlas, on the low mesh and on the high one, of every
    texel."""
    v, local, normal, uv, owner = [], [], [], [], []
    for i, q in enumerate(items):
        v.append(q["v"][q["t"]])
        local.append(q["local"][q["t"]])
        normal.append(q["n"])
        uv.append(np.rint(q["uv"] / SIZE * 65535) / 65535)
        owner.append(np.full(len(q["t"]), i))
    v, local, normal, uv, owner = (np.concatenate(a) for a in (v, local, normal, uv, owner))
    corner = np.arange(3 * len(v)).reshape(-1, 3)
    ids = atlas.raster(uv.reshape(-1, 2), corner, SIZE)
    x = Texels()
    x.corners = local
    x.known = ids >= 0
    x.where = np.flatnonzero(x.known.reshape(-1))
    x.triangle = ids.reshape(-1)[x.where]
    # Texels of one piece lie together.
    order = np.argsort(owner[x.triangle], kind="stable")
    x.where, x.triangle = x.where[order], x.triangle[order]
    x.owner = owner[x.triangle]
    x.ends = np.searchsorted(x.owner, np.arange(len(items) + 1))
    y_, x_ = np.divmod(x.where, SIZE)
    c = uv[x.triangle] * SIZE - 0.5
    e, f = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]

    def bary(dx, dy):
        p = np.stack([x_ + dx, y_ + dy], 1) - c[:, 0]
        s = (p[:, 0] * f[:, 1] - p[:, 1] * f[:, 0]) / det
        r = (e[:, 0] * p[:, 1] - e[:, 1] * p[:, 0]) / det
        return np.stack([1 - s - r, s, r], 1)

    def at(values, w):
        return np.einsum("ij,ijk->ik", w, values[x.triangle])

    middle = bary(0, 0)
    x.place = at(v, middle).astype(np.float32)
    x.local = at(local, middle).astype(np.float32)
    x.smooth = unit(at(normal, middle)).astype(np.float32)
    x.texel = np.sqrt(atlas.areas(v.reshape(-1, 3), corner) / np.maximum(atlas.areas(uv.reshape(-1, 2), corner), 1e-15))[x.triangle].astype(np.float32) / SIZE
    x.normal = np.zeros((len(x.where), 3), np.float32)
    x.edge = np.zeros(len(x.where), np.float32)
    names = list(dict.fromkeys(m for q in items for m in [q["piece"].material] + [d[1] for d in q["piece"].details]))
    x.names = names
    # The share of a texel that is a screw or the like, and of which material.
    x.other = np.zeros(len(x.where), np.float32)
    x.material = np.zeros(len(x.where), np.int16)
    spots = [(0, 0)] if rays == 1 else [(-0.125, -0.375), (0.375, -0.125), (0.125, 0.375), (-0.375, 0.125)]
    weights = [bary(*s) for s in spots]
    missed = 0
    for i, q in enumerate(items):
        a, b = x.ends[i], x.ends[i + 1]
        if a == b:
            continue
        high = highs(q["piece"])
        reach = 9.0 if q["level"] == NEAR else 14.0
        cast = high["tree"].ray_cast
        near = high["tree"].find_nearest
        t = x.triangle[a:b]
        x.material[a:b] = names.index(q["piece"].material)
        for w in weights:
            w = w[a:b]
            o = np.einsum("ij,ijk->ik", w, v[t]) + x.smooth[a:b] * reach
            d = (-x.smooth[a:b]).tolist()
            hits = [cast(p, r, 2.6 * reach) for p, r in zip(o.tolist(), d)]
            face = np.array([-1 if h[2] is None else h[2] for h in hits])
            far = np.array([0 if h[3] is None else h[3] for h in hits])
            lost = np.flatnonzero(face < 0)
            place = o - x.smooth[a:b] * far[:, None]
            for k in lost:
                h = near((o[k] - x.smooth[a + k] * reach).tolist())
                face[k], place[k] = h[2], h[0]
            missed += len(lost)
            tri = high["tri"][face]
            p0, p1, p2 = (high["v"][tri[:, k]] for k in range(3))
            e0, e1, r_ = p1 - p0, p2 - p0, place - p0
            d00, d01, d11 = np.einsum("ij,ij->i", e0, e0), np.einsum("ij,ij->i", e0, e1), np.einsum("ij,ij->i", e1, e1)
            d20, d21 = np.einsum("ij,ij->i", r_, e0), np.einsum("ij,ij->i", r_, e1)
            den = np.maximum(d00 * d11 - d01 * d01, 1e-12)
            s, u = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
            s, u = np.clip(s, 0, 1), np.clip(u, 0, 1)
            n = high["n"][face]
            x.normal[a:b] += n[:, 0] * (1 - s - u)[:, None] + n[:, 1] * s[:, None] + n[:, 2] * u[:, None]
            x.edge[a:b] += high["edge"][face] / len(weights)
            other = high["other"][face]
            x.other[a:b] += (other >= 0) / len(weights)
            x.material[a:b] = np.where(other >= 0, np.array([names.index(m) for m in high["names"]] + [0])[other], x.material[a:b])
    x.normal = unit(x.normal).astype(np.float32)
    print(f"{len(x.where)} texels, {100 * missed / len(x.where) / len(weights):.2f}% of the rays missed", flush=True)
    return x, (v, normal, uv, corner)


def highs(piece):
    """The high shape of a piece with all that sits on it."""
    if hasattr(piece, "high"):
        return piece.high
    v, tri, n, edge, other, count = [], [], [], [], [], 0
    names = list(dict.fromkeys(m for _, m in piece.details))
    for mesh, name in [(piece.mesh[HIGH], None), *piece.details]:
        t, of = triangulate(mesh)
        v.append(mesh.v)
        tri.append(t + count)
        n.append(shade(mesh.v, t, of, 38))
        edge.append(np.array(mesh.flag)[of])
        other.append(np.full(len(t), -1 if name is None else names.index(name)))
        count += len(mesh.v)
    out = {"v": np.concatenate(v), "tri": np.concatenate(tri), "n": np.concatenate(n), "edge": np.concatenate(edge).astype(np.float32),
           "other": np.concatenate(other), "names": names}
    out["tree"] = BVHTree.FromPolygons(out["v"].tolist(), out["tri"].tolist())
    piece.high = out
    return out


def occlusion(items, samples):
    """How open every texel is to light within REACH, by Cycles. What moves on
    its own stands apart from the rest."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    names = []
    v, t, uv, n, count = [], [], [], [], 0
    for q in items:
        key = (q["level"], group(q["piece"]))
        if key not in names:
            names.append(key)
        v.append(q["v"] + (3000.0 * names.index(key), 0, 0))
        t.append(q["t"] + count)
        uv.append(q["uv"].reshape(-1, 2) / SIZE)
        n.append(q["n"].reshape(-1, 3))
        count += len(q["v"])
    mesh = bpy.data.meshes.new("occlusion")
    mesh.from_pydata((np.concatenate(v) / 1000).tolist(), [], np.concatenate(t).tolist())
    layer = mesh.uv_layers.new(name="UVMap")
    flat = np.concatenate(uv)
    # Blender's V runs up.
    layer.data.foreach_set("uv", np.stack([flat[:, 0], flat[:, 1]], 1).astype(np.float32).reshape(-1))
    mesh.normals_split_custom_set(np.concatenate(n).tolist())
    thing = bpy.data.objects.new("occlusion", mesh)
    bpy.context.collection.objects.link(thing)
    bpy.context.view_layer.objects.active = thing
    thing.select_set(True)
    image = bpy.data.images.new("occlusion", SIZE, SIZE, float_buffer=True, is_data=True)
    material = bpy.data.materials.new("occlusion")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    out, emit, open_, target = (nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeEmission", "ShaderNodeAmbientOcclusion", "ShaderNodeTexImage"))
    open_.inputs["Distance"].default_value = REACH / 1000
    open_.samples = 4
    links.new(open_.outputs["AO"], emit.inputs["Color"])
    links.new(emit.outputs[0], out.inputs["Surface"])
    target.image = image
    nodes.active = target
    mesh.materials.append(material)
    scene.render.bake.margin = 0
    scene.render.bake.use_clear = True
    bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True)
    pixels = np.empty(SIZE * SIZE * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.objects.remove(thing)
    return pixels.reshape(-1, 4)[:, 0]


def main(pieces, materials, argv):
    p = argparse.ArgumentParser(prog="kiln.py")
    p.add_argument("maps", type=Path)
    p.add_argument("--draft", action="store_true")
    p.add_argument("--mesh", action="store_true")
    p.add_argument("--to", type=Path, default=ROOT / "assets/arena")
    p.add_argument("--keep", type=Path, help="write what the painter reads to this file")
    a = p.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    clock = time.time()

    def say(what):
        print(f"[{time.time() - clock:6.1f} s] {what}", flush=True)

    say(f"{len(pieces)} pieces")
    near, far = low(pieces, NEAR), low(pieces, FAR)
    say("what can be seen is known")
    chart(near, SIZE, 8, CORNER)
    chart(far, CORNER, 10)
    say("charts are laid out")
    for items, name in ((near, "kiln.glb"), (far, "kiln-far.glb")):
        prims = primitives(items)
        openness(prims)
        write(a.to / name, prims, materials)
        atlas.check(prims, SIZE, name)
    if a.mesh:
        return
    items = near + far
    x, geometry = gather(items, 1 if a.draft else 4)
    say("rays are cast")
    x.open = np.clip(occlusion(items, 4 if a.draft else 32)[x.where], 0, 1)
    say("occlusion is known")
    if a.keep:
        import pickle

        with open(a.keep, "wb") as f:
            pickle.dump((x, geometry, [(q["piece"].part, q["piece"].material, q["piece"].look, q["level"]) for q in items]), f, protocol=4)
        say("kept")
    import kiln_paint

    kiln_paint.paint(x, geometry, [(q["piece"].part, q["piece"].material, q["piece"].look, q["level"]) for q in items], SIZE, a.maps)
    say("painted")
