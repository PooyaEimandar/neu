"""Give the robots and the weapon their atlases. Runs in Blender (numpy).

What an atlas holds, texel by texel, is what shaders/metal/gear.metal reads:

    <asset>_albedo_roughness   base colour, sRGB        | roughness
    <asset>_normal_ao_metal    normal X, Y | occlusion  | kind

Normals are in the frame that the shader derives from the UVs, so bake them in
object space and let encode_normals() turn them. `kind` is 0 for paint that
takes the team's colour, 1/2 for anything else that is no metal and 1 for bare
metal. docs/assets.md has the rules for the UVs.
"""

import json
import struct
from pathlib import Path

import numpy as np

# Plain paint in the atlas, linear. The team's paint is brighter or darker than
# its nominal colour by as much as a texel is brighter or darker than this.
PAINT = 0.18

TYPES = {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    """The primitives in the order in which neu_mesh_load() reads them."""
    data = Path(path).read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + size])

    def values(index):
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        start = 28 + size + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        out = np.frombuffer(data, TYPES[a["componentType"]], a["count"] * WIDTHS[a["type"]], start)
        if a.get("normalized"):
            out = out.astype(np.float32) / np.iinfo(out.dtype).max
        return out.reshape(a["count"], -1)

    out = []
    for node in gltf["nodes"]:
        for p in gltf["meshes"][node["mesh"]]["primitives"]:
            material = gltf["materials"][p["material"]]
            pbr = material["pbrMetallicRoughness"]
            at = p["attributes"]
            out.append({
                "node": node["name"],
                "material": material["name"],
                "color": np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3]),
                "metal": pbr.get("metallicFactor", 1.0),
                "rough": pbr.get("roughnessFactor", 1.0),
                "position": values(at["POSITION"]).astype(np.float32),
                "normal": values(at["NORMAL"]).astype(np.float32),
                "visibility": values(at["COLOR_0"]).astype(np.float32)[:, 0] if "COLOR_0" in at else None,
                "uv": values(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else None,
                "triangles": values(p["indices"]).reshape(-1, 3).astype(np.int64),
            })
    return out


def areas(position, triangles):
    p = position[triangles].astype(np.float64)
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    if p.shape[2] == 2:
        return np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / 2
    return np.linalg.norm(np.cross(e, f), axis=1) / 2


def raster(uv, triangles, size):
    """The triangle at the centre of every texel, or -1. Row 0 is v = 0."""
    out = np.full((size, size), -1, np.int32)
    corners = uv[triangles].astype(np.float64) * size - 0.5
    low = np.maximum(np.ceil(corners.min(1)), 0).astype(int)
    high = np.minimum(np.floor(corners.max(1)), size - 1).astype(int)
    for t in np.flatnonzero((high >= low).all(1)):
        (ax, ay), (bx, by), (cx, cy) = corners[t]
        det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if det == 0:
            continue
        x = np.arange(low[t, 0], high[t, 0] + 1)[None]
        y = np.arange(low[t, 1], high[t, 1] + 1)[:, None]
        s = ((x - ax) * (cy - ay) - (y - ay) * (cx - ax)) / det
        r = ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / det
        view = out[low[t, 1]:high[t, 1] + 1, low[t, 0]:high[t, 0] + 1]
        view[(s >= -1e-9) & (r >= -1e-9) & (s + r <= 1 + 1e-9)] = t
    return out


def weights(uv, triangles, ids, size):
    """The barycentric weights of the texels at `ids` of raster()."""
    y, x = np.nonzero(ids >= 0)
    c = uv[triangles[ids[y, x]]].astype(np.float64) * size - 0.5
    a, e, f = c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    p = np.stack([x, y], 1) - a
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    s = (p[:, 0] * f[:, 1] - p[:, 1] * f[:, 0]) / det
    r = (e[:, 0] * p[:, 1] - e[:, 1] * p[:, 0]) / det
    return np.stack([1 - s - r, s, r], 1)


def blend(values, triangles, which, bary):
    """`values` of the vertices at texels of the triangles `which`."""
    v = values[triangles[which]]
    return np.einsum("ij,ijk->ik", bary, v.reshape(len(which), 3, -1)).astype(np.float32)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def encode_normals(position, uv, triangles, which, smooth, wanted):
    """X and Y of the unit normals `wanted`, in object space, for texels of the
    triangles `which` whose interpolated vertex normals are `smooth`.

    The frame is the one gearMaterial() builds from screen derivatives: the
    gradients of u and v on the triangle, turned into the plane of the vertex
    normal, both by the length of the longer one. A mirrored chart needs nothing
    special."""
    p = position[triangles[which]].astype(np.float64)
    c = uv[triangles[which]].astype(np.float64)
    n = unit(smooth.astype(np.float64))
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    du, dv = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    det = np.einsum("ij,ij->i", np.cross(e, f), n)
    det = np.where(np.abs(det) < 1e-18, 1e-18, det)[:, None]
    a, b = np.cross(f, n) / det, np.cross(n, e) / det
    t = a * du[:, :1] + b * dv[:, :1]
    s = a * du[:, 1:] + b * dv[:, 1:]
    longest = np.maximum(np.linalg.norm(t, axis=1), np.linalg.norm(s, axis=1))[:, None]
    t, s = t / np.maximum(longest, 1e-12), s / np.maximum(longest, 1e-12)
    facing = np.maximum(np.einsum("ij,ij->i", wanted, n), 0.2)[:, None]
    w = wanted / facing - n
    tt, ts, ss = (np.einsum("ij,ij->i", i, j) for i, j in ((t, t), (t, s), (s, s)))
    wt, ws = np.einsum("ij,ij->i", w, t), np.einsum("ij,ij->i", w, s)
    det = np.maximum(tt * ss - ts * ts, 1e-9)
    slope = np.stack([(wt * ss - ws * ts) / det, (ws * tt - wt * ts) / det], 1)
    slope *= np.minimum(1, 3 / np.maximum(np.linalg.norm(slope, axis=1), 1e-9))[:, None]
    return (slope / np.sqrt(1 + (slope ** 2).sum(1))[:, None]).astype(np.float32)


def fill(image, known, reach=8):
    """Fill the texels outside the charts, so that no mip mixes in an empty one:
    the nearest colours close to a chart, their means further away."""
    image, known = image.astype(np.float32).copy(), known.copy()
    for _ in range(reach):
        total, count = np.zeros_like(image), np.zeros(known.shape, np.float32)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            there = np.roll(known, step, axis)
            total += np.roll(image, step, axis) * there[..., None]
            count += there
        new = ~known & (count > 0)
        image[new] = total[new] / count[new][:, None]
        known |= new
    levels = [(image * known[..., None], known.astype(np.float32))]
    while levels[-1][0].shape[0] > 1:
        c, w = levels[-1]
        n = c.shape[0] // 2
        levels.append((c.reshape(n, 2, n, 2, -1).sum((1, 3)), w.reshape(n, 2, n, 2).sum((1, 3))))
    c, w = levels.pop()
    mean = c / np.maximum(w, 1e-9)[..., None]
    while levels:
        c, w = levels.pop()
        mean = mean.repeat(2, 0).repeat(2, 1)
        mean = np.where((w > 0)[..., None], c / np.maximum(w, 1e-9)[..., None], mean)
    return np.where(known[..., None], image, mean)


def srgb(linear):
    x = np.clip(linear, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def linear(encoded):
    x = np.clip(encoded, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def save_maps(folder, asset, known, color, rough, normal, occlusion, metal, paint):
    """Write both images of an asset. Every array is `size` x `size`, `color`
    linear, `normal` the X and Y of encode_normals(), `metal` and `paint` from 0
    to 1 with never both at one place. `known` is where there is a chart."""
    kind = np.where(paint > 0, 0.5 - 0.5 * paint, 0.5 + 0.5 * metal)
    first = fill(np.concatenate([color, rough[..., None]], -1), known)
    second = fill(np.concatenate([normal, occlusion[..., None], kind[..., None]], -1), known)
    first[..., :3] = srgb(first[..., :3])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def quantise(x):
        return np.clip(np.rint(x), 0, 255).astype(np.uint8)

    quantise(first * 255).tofile(folder / f"{asset}_albedo_roughness.rgba")
    second = np.concatenate([128 + 127 * second[..., :2], 255 * second[..., 2:]], -1)
    quantise(second).tofile(folder / f"{asset}_normal_ao_metal.rgba")


def check(prims, size, name=""):
    """Print the texels per metre of every material and what is wrong with the
    UVs, and return the number of texels that two triangles claim."""
    uv, tris, world, tags, count = [], [], [], [], 0
    for p in prims:
        uv.append(p["uv"])
        tris.append(p["triangles"] + count)
        world.append(areas(p["position"], p["triangles"]))
        tags += [p["material"]] * len(p["triangles"])
        count += len(p["uv"])
    uv, tris, world, tags = np.concatenate(uv), np.concatenate(tris), np.concatenate(world), np.array(tags)
    flat = areas(uv, tris)
    if uv.min() < 0 or uv.max() > 1:
        print(f"{name}: UVs leave the atlas: {uv.min():.4f} to {uv.max():.4f}")
    ids = raster(uv, tris, size)
    used = (ids >= 0).mean()
    print(f"{name}: {len(tris)} triangles, {count} vertices, {100 * used:.1f}% of {size}^2 in use")
    for m in dict.fromkeys(tags):
        here = tags == m
        w, f = world[here], flat[here]
        d = np.sqrt(f / np.maximum(w, 1e-12)) * size
        order = np.argsort(d)
        share = np.cumsum(f[order]) / max(f.sum(), 1e-12)
        low, mid, high = (d[order][min(np.searchsorted(share, q), len(d) - 1)] for q in (0.05, 0.5, 0.95))
        print(f"  {m:12s} {w.sum():7.4f} m2  {low:6.0f} {mid:6.0f} {high:6.0f} texels/m (5, 50, 95 % of its texels)")
    overlap = max(0, int(round(flat.sum() * size * size)) - int((ids >= 0).sum()))
    if overlap > 0.02 * size * size:
        print(f"  {overlap} texels are claimed twice")
    return overlap


def openness(prims, rays=48):
    """For each triangle of each of `prims`, how many of the rays from its
    middle leave the part that it belongs to: 0 is a face that nobody can see in
    any pose. Other parts do not count, for they move."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    turns = np.arange(rays)
    y = 1 - (turns + 0.5) / rays
    r = np.sqrt(1 - y * y)
    dome = np.stack([r * np.cos(turns * 2.39996), r * np.sin(turns * 2.39996), y], 1)
    out = [None] * len(prims)
    for node in dict.fromkeys(p["node"] for p in prims):
        mine = [i for i, p in enumerate(prims) if p["node"] == node]
        points, faces, count = [], [], 0
        for i in mine:
            if prims[i]["material"] != "Glass":
                points.append(prims[i]["position"])
                faces.append(prims[i]["triangles"] + count)
                count += len(points[-1])
        tree = BVHTree.FromPolygons(np.concatenate(points).tolist(), np.concatenate(faces).tolist()) if points else None
        for i in mine:
            p = prims[i]["position"][prims[i]["triangles"]].astype(np.float64)
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            n = unit(np.where(np.linalg.norm(n, axis=1, keepdims=True) > 0, n, (0, 0, 1)))
            a = unit(np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, (1.0, 0, 0), (0, 1.0, 0))))
            b = np.cross(n, a)
            start = p.mean(1) + n * 2e-5
            free = np.zeros(len(p))
            for t in range(len(p)):
                o = Vector(start[t])
                for d in dome @ np.stack([a[t], b[t], n[t]]):
                    free[t] += not tree or tree.ray_cast(o, Vector(d))[0] is None
            out[i] = free / rays
    return out


def unwrap(prims, size, density, margin=4, corner=0.0, angle=66.0):
    """UVs for each corner of each triangle of `prims`, a list as long, packed
    into the unit square. `density` holds for each of them the texels per metre
    of its triangles relative to the rest, and an island ends where that
    changes. `margin` is the gutter in texels. `corner` leaves that much of the square's lower
    left free, as a share of its side."""
    import bpy

    points, faces, owner, wanted = [], [], [], []
    count = 0
    for i, p in enumerate(prims):
        dense = np.broadcast_to(density[i], len(p["triangles"])).astype(np.float64)
        place = p["position"][p["triangles"]].reshape(-1, 3)
        keys = np.round(np.concatenate([place, np.repeat(dense, 3)[:, None]], 1) * 1e6).astype(np.int64)
        keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        points.append(keys[:, :3] / 1e6)
        faces.append(inverse.reshape(-1, 3) + count)
        owner.append(np.full(len(p["triangles"]), i))
        wanted.append(dense)
        count += len(keys)
    points, faces = np.concatenate(points), np.concatenate(faces)
    owner, wanted = np.concatenate(owner), np.concatenate(wanted)
    # Blender drops a face that uses a point twice. Such a triangle shows
    # nothing and may lie anywhere.
    real = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    mesh = bpy.data.meshes.new("unwrap")
    mesh.from_pydata(points.tolist(), [], faces[real].tolist())
    mesh.uv_layers.new(name="UVMap")
    object = bpy.data.objects.new("unwrap", mesh)
    bpy.context.collection.objects.link(object)
    bpy.context.view_layer.objects.active = object
    object.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=np.radians(angle), island_margin=0, area_weight=0,
                             correct_aspect=False, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    def layer():
        out = np.empty(len(mesh.loops) * 2, np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", out)
        return out.reshape(-1, 3, 2).astype(np.float64)

    uv = layer()
    solid = areas(points, faces[real])
    island = islands(faces[real], uv)
    total = np.bincount(island, solid)
    flat = np.bincount(island, areas(uv.reshape(-1, 2), np.arange(len(uv) * 3).reshape(-1, 3)))
    want = np.bincount(island, solid * wanted[real]) / np.maximum(total, 1e-12)
    scale = want * np.sqrt(total / np.maximum(flat, 1e-15))
    uv *= scale[island][:, None, None]
    uv = pack(uv, island, size, margin, corner)
    out = np.zeros((len(faces), 3, 2), np.float32)
    out[real] = uv
    bpy.data.objects.remove(object)
    print(f"unwrap: {len(total)} islands")
    return [out[owner == i] for i in range(len(prims))]


def islands(faces, uv):
    """A number for each triangle: the same where they share an edge in the
    atlas."""
    parent = np.arange(len(faces))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    key = np.concatenate([faces.reshape(-1, 1), np.round(uv.reshape(-1, 2) * 1e6).astype(np.int64)], 1)
    corner = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1, 3)
    edges = np.sort(np.stack([corner, np.roll(corner, -1, 1)], -1).reshape(-1, 2), 1)
    order = np.lexsort(edges.T)
    same = (edges[order][1:] == edges[order][:-1]).all(1)
    for a, b in zip(order[1:][same] // 3, order[:-1][same] // 3):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.unique([root(i) for i in range(len(faces))], return_inverse=True)[1]


def pack(uv, island, size, margin, corner):
    """Turn each island to its narrowest box and lay the boxes on a skyline,
    all by the largest common scale that fits. The same islands always land in
    the same places."""
    count = island.max() + 1
    order = np.argsort(island, kind="stable")
    ends = np.searchsorted(island[order], np.arange(count + 1))
    boxes = np.zeros((count, 2))
    for i in range(count):
        here = order[ends[i]:ends[i + 1]]
        p = uv[here].reshape(-1, 2)
        best = None
        for a in np.radians(np.arange(0, 90, 3.0)):
            r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            span = np.ptp(p @ r, axis=0)
            if best is None or span[0] * span[1] < best[0] * 0.98:
                best = (span[0] * span[1], r)
        q = p @ best[1]
        q -= q.min(0)
        if np.ptp(q[:, 0]) < np.ptp(q[:, 1]):
            q = np.stack([q[:, 1].max() - q[:, 1], q[:, 0]], 1)
        uv[here] = q.reshape(-1, 3, 2)
        boxes[i] = q.max(0)
    tall = np.lexsort((-boxes[:, 0], -boxes[:, 1]))

    def lay(scale):
        need = np.ceil(boxes * scale + margin).astype(int)
        if need.max() > size:
            return None
        sky = np.zeros(size, int)
        if corner:
            sky[:int(corner * size)] = int(corner * size)
        at = np.zeros((count, 2), int)
        x = row = 0
        # Shelves over the skyline: the tallest first, each as low as it goes.
        for i in tall:
            w, h = need[i]
            if x + w > size:
                x = 0
            y = sky[x:x + w].max()
            if y + h > size:
                spots = np.lib.stride_tricks.sliding_window_view(sky, w).max(1)
                x = int(spots.argmin())
                y = int(spots[x])
                if y + h > size:
                    return None
            sky[x:x + w] = y + h
            at[i] = x, y
            x += w
        return at

    low, high = 0.0, size / boxes.max()
    best = None
    for _ in range(14):
        mid = (low + high) / 2 if best is not None or low else np.sqrt(0.5 * size * size / max(boxes.prod(1).sum(), 1e-12))
        mid = min(mid, high)
        at = lay(mid)
        if at is None:
            high = mid
        else:
            low, best = mid, at
        if best is None and high < 1e-9:
            raise SystemExit("The islands do not fit")
    return (uv * low + (best[island] + margin / 2)[:, None, :]) / size
