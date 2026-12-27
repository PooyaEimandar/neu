"""Model the arena's boxes in a Blender background process and bake the tiles of
the box kit, layers 8 to 11 of the game's two arrays of surface maps.

    Blender -b --factory-startup --python-exit-code 1 --python research/arena/boxes_blender.py -- \
        --photos DIR --out DIR [--only case-long,fan] [--cache DIR] [--views DIR] [--join]

boxes_models.py builds each face from parts, boxes_shapes.py has their shapes.
Cycles looks at a face straight on, without perspective, and writes for each
texel the normal, the depth, the part and the occlusion of what it sees.
boxes_coat.py then makes the material: paint, chips, rust, dirt and prints,
laid over that geometry with the scans of --photos, the Poly Haven photos that
cmake/materials.cmake names. Every random choice has a fixed seed, so that the
same command bakes the same bytes.

--cache keeps what Cycles saw. A second run then changes only the material.
--views renders each model in perspective under a plain lamp, and beside it a
flat board with the baked tile under the same lamp.

Output, for each layer n of 8 to 11:
    kit-<n>-color.png   2048 x 2048. sRGB colour, neutral where it is paint;
                        alpha, linear: roughness
    kit-<n>-detail.png  linear. Normal X and Y (Y up), occlusion, and what it
                        is: 0 paint, 128 as it is, 255 bare metal
    kit-<n>-height.png  16 bit grey: depth behind the face, 65535 is 30 mm
    kit.json            sizes, places, means, and the measures the shader needs
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boxes_coat as coat  # noqa: E402
import boxes_models as models  # noqa: E402

SUPER = 2  # texels are baked twice as fine and averaged
GUTTER = 44  # texels around a tile that repeat its border
REACH = 0.12  # metres, how far a neighbour can shade


def parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--photos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default="")
    p.add_argument("--join", action="store_true", help="only write the layers, from the tiles in the cache")
    p.add_argument("--cache", type=Path)
    p.add_argument("--views", type=Path)
    p.add_argument("--view-samples", type=int, default=128)
    p.add_argument("--occlusion-samples", type=int, default=64)
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------- scene


def scene_setup(threads):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 0
    scene.cycles.pixel_filter_type = "BOX"
    if threads:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    return scene


def to_mesh(part, number):
    """A Blender object of one part. Its number and class are what the masks show."""
    mesh = bpy.data.meshes.new(f"part{number}")
    mesh.vertices.add(len(part.verts))
    mesh.vertices.foreach_set("co", part.verts.astype(np.float32).ravel())
    quads = part.quads
    sizes = np.concatenate([np.full(len(quads), 4), [len(c) for c in part.caps]]).astype(np.int32)
    loops = np.concatenate([quads.ravel(), *part.caps]).astype(np.int32)
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops)
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    mesh.polygons.foreach_set("loop_total", sizes)
    flags = np.zeros(len(sizes), bool)
    flags[: len(quads)] = part.smooth
    mesh.polygons.foreach_set("use_smooth", flags)
    mesh.update()
    mesh.validate()
    o = bpy.data.objects.new(mesh.name, mesh)
    o.pass_index = number + 1
    bpy.context.scene.collection.objects.link(o)
    return o


def emitter(name, build):
    """A material that shows a value as light. build(nodes, links) returns its socket."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    glow = nodes.new("ShaderNodeEmission")
    links.new(glow.outputs[0], out.inputs[0])
    links.new(build(nodes, links), glow.inputs[0])
    return m


def show_normal(nodes, links):
    """Normals of both signs: moved to 0 to 1."""
    geometry = nodes.new("ShaderNodeNewGeometry")
    half = nodes.new("ShaderNodeVectorMath")
    half.operation = "MULTIPLY_ADD"
    half.inputs[1].default_value = half.inputs[2].default_value = (0.5, 0.5, 0.5)
    links.new(geometry.outputs["Normal"], half.inputs[0])
    return half.outputs[0]


def show_place(nodes, links):
    """Red: depth + 1. Green: the part's number."""
    geometry = nodes.new("ShaderNodeNewGeometry")
    split = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geometry.outputs["Position"], split.inputs[0])
    add = nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    add.inputs[1].default_value = 1.0
    links.new(split.outputs[2], add.inputs[0])
    info = nodes.new("ShaderNodeObjectInfo")
    join = nodes.new("ShaderNodeCombineXYZ")
    links.new(add.outputs[0], join.inputs[0])
    links.new(info.outputs["Object Index"], join.inputs[1])
    return join.outputs[0]


def show_occlusion(nodes, links):
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 1
    ao.inputs["Distance"].default_value = REACH
    return ao.outputs["AO"]


def camera(name, kind):
    data = bpy.data.cameras.new(name)
    data.type = kind
    data.sensor_fit = "HORIZONTAL"
    o = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(o)
    return o


def read_exr(path):
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    buf = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return buf.reshape(h, w, 4)[::-1, :, :3].copy()  # row 0 is the top


def look(face, scene, occlusion_samples, work):
    """What the camera sees straight on: normal, depth, part and occlusion of
    each point of the fine grid."""
    x0, y0, x1, y1 = face.box
    _, _, tw, th = face.rect
    dense = tw / (x1 - x0)
    w = tw * SUPER
    h = int(round((y1 - y0) * dense)) * SUPER
    objects = [to_mesh(p, i) for i, p in enumerate(face.parts)]
    slot = bpy.data.materials.new("Slot")
    for o in objects:
        o.data.materials.append(slot)
    eye = camera("Straight", "ORTHO")
    eye.location = ((x0 + x1) / 2, (y0 + y1) / 2, 1.0)
    eye.data.ortho_scale = x1 - x0
    eye.data.clip_start, eye.data.clip_end = 0.5, 2.0
    scene.camera = eye
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.cycles.max_bounces = 0
    scene.cycles.filter_width = 0.01  # every sample in the middle of its point
    scene.render.use_persistent_data = True
    seen = {}
    for name, build, samples in (("normal", show_normal, 1), ("place", show_place, 1), ("occlusion", show_occlusion, occlusion_samples)):
        m = emitter(name, build)
        for o in objects:
            o.data.materials[0] = m
        scene.cycles.samples = samples
        scene.render.filepath = str(work / f"{face.name}-{name}.exr")
        bpy.ops.render.render(write_still=True)
        seen[name] = read_exr(scene.render.filepath)
        Path(scene.render.filepath).unlink()
    scene.render.use_persistent_data = False
    n = seen["normal"] * 2 - 1
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
    number = np.round(seen["place"][..., 1]).astype(np.int16) - 1
    bpy.data.objects.remove(eye)
    return {"normal": n.astype(np.float32), "z": (seen["place"][..., 0] - 1).astype(np.float32), "part": number,
            "occlusion": seen["occlusion"][..., 0].astype(np.float32)}, objects


def forget(objects):
    for o in objects:
        mesh = o.data
        bpy.data.objects.remove(o)
        bpy.data.meshes.remove(mesh)


# ---------------------------------------------------------------- pictures


def as_image(name, rgba, linear=True):
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True, is_data=True)
    img.alpha_mode = "CHANNEL_PACKED"
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1]).astype(np.float32).ravel())
    img.pack()
    return img


def dressed(face, maps, paint, relief):
    """A material that shows the maps by place, as the game would. `relief`
    takes the normal from the tile, else from the model itself."""
    x0, y0, x1, y1 = face.box
    m = bpy.data.materials.new(f"{face.name}-{relief}")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes["Principled BSDF"]
    place = nodes.new("ShaderNodeNewGeometry")
    local = nodes.new("ShaderNodeMapping")
    local.inputs["Location"].default_value = (-x0 / (x1 - x0), -y0 / (y1 - y0), 0)
    local.inputs["Scale"].default_value = (1 / (x1 - x0), 1 / (y1 - y0), 0)
    links.new(place.outputs["Position"], local.inputs[0])

    def picture(name, rgba):
        node = nodes.new("ShaderNodeTexImage")
        node.image = as_image(f"{face.name}-{name}", rgba)
        node.interpolation = "Linear"
        node.extension = "EXTEND"
        links.new(local.outputs[0], node.inputs[0])
        return node

    what = maps["what"][..., None]
    cover = np.clip(1 - 2 * what, 0, 1)
    metal = np.clip(2 * what - 1, 0, 1)
    # The game darkens a colour by its occlusion. The model shades itself.
    shade = maps["occlusion"][..., None] if relief else 1.0
    color = maps["color"] * shade * (1 - cover + cover / coat.PAINT_LEVEL * np.array(paint))
    one = np.ones(what.shape)
    links.new(picture("color", np.concatenate([color, one], -1)).outputs[0], shader.inputs["Base Color"])
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(picture("finish", np.concatenate([metal, maps["rough"][..., None], one, one], -1)).outputs[0], split.inputs[0])
    links.new(split.outputs[0], shader.inputs["Metallic"])
    links.new(split.outputs[1], shader.inputs["Roughness"])
    xy = maps["normal"] if relief else maps["fine"]
    z = np.sqrt(np.clip(1 - (xy ** 2).sum(-1, keepdims=True), 0.01, 1))
    bump = nodes.new("ShaderNodeNormalMap")
    bump.space = "TANGENT"
    bump.uv_map = "place"
    links.new(picture(f"normal{relief}", np.concatenate([xy * 0.5 + 0.5, z * 0.5 + 0.5, one], -1)).outputs[0], bump.inputs["Color"])
    links.new(bump.outputs[0], shader.inputs["Normal"])
    return m


def give_place(o, face):
    """UVs by place: the normal map needs them for its tangents."""
    mesh = o.data
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    index = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", index)
    x0, y0, x1, y1 = face.box
    uv = (co.reshape(-1, 3)[index, :2] - (x0, y0)) / (x1 - x0, y1 - y0)
    mesh.uv_layers.new(name="place").data.foreach_set("uv", uv.astype(np.float32).ravel())


def views(face, maps, objects, scene, out, samples):
    """The model and the flat board with its tile, side by side."""
    x0, y0, x1, y1 = face.box
    cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    world = scene.world.node_tree.nodes["Background"]
    world.inputs[0].default_value = (0.10, 0.11, 0.13, 1)
    world.inputs[1].default_value = 0.8
    lamp = bpy.data.lights.new("Lamp", "AREA")
    lamp.shape, lamp.size, lamp.size_y = "RECTANGLE", 1.1, 0.12
    lamp.energy = 34 * size
    hung = bpy.data.objects.new("Lamp", lamp)
    scene.collection.objects.link(hung)
    hung.location = (cx - 0.35 * size, y1 + 0.55, 0.75)
    aim(hung, (cx, cy, 0))
    eye = camera("Eye", "PERSP")
    eye.data.lens = 40
    scene.camera = eye
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    scene.cycles.max_bounces = 3
    scene.cycles.filter_width = 1.5
    scene.cycles.samples = samples
    # What the game's shader paints them with.
    paint = {"case-long": (0.045, 0.088, 0.147), "container": (0.16, 0.036, 0.012), "cabinet": (0.022, 0.10, 0.21), "fan": (0.071, 0.107, 0.16),
             "coolant": (0.071, 0.107, 0.16), "locker": (0.155, 0.180, 0.190)}.get(face.name, (0.044, 0.112, 0.124))
    board = bpy.data.meshes.new("Board")
    board.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)])
    flat = bpy.data.objects.new("Board", board)
    scene.collection.objects.link(flat)
    give_place(flat, face)
    flat.data.materials.append(dressed(face, maps, paint, True))
    real = dressed(face, maps, paint, False)
    for o in objects:
        give_place(o, face)
        o.data.materials[0] = real
    shots = (("whole", (cx + 0.55 * size, cy + 0.32 * size, 1.25 * size), (cx, cy, 0), 1280, 40),
             ("near", (cx + 0.10, face.near[1] + 0.12, 0.70), (*face.near, 0), 1280, 32))
    for name, place, at, wide, lens in shots:
        eye.location = place
        eye.data.lens = lens
        aim(eye, at)
        scene.render.resolution_x, scene.render.resolution_y = wide, int(wide * 0.62)
        for kind in ("model", "tile"):
            for o in objects:
                o.hide_render = kind == "tile"
            flat.hide_render = kind == "model"
            scene.render.filepath = str(out / f"{face.name}-{name}-{kind}.png")
            bpy.ops.render.render(write_still=True)
    for o in (hung, eye, flat):
        bpy.data.objects.remove(o)


def aim(o, at):
    """Turn a camera or lamp to a place, with Y up."""
    look = (Vector(at) - Vector(o.location)).normalized()
    side = look.cross(Vector((0, 1, 0))).normalized()
    o.rotation_euler = Matrix((side, side.cross(look), -look)).transposed().to_euler()


# ---------------------------------------------------------------- tiles


def fit(a, h, w):
    """Average the fine grid into texels. The coolant's rows are coarser."""
    sh, sw = a.shape[:2]
    a = a.reshape(sh, w, sw // w, *a.shape[2:]).mean(2, dtype=np.float32)
    if sh % h == 0:
        return a.reshape(h, sh // h, *a.shape[1:]).mean(1, dtype=np.float32)
    total = np.concatenate([np.zeros((1, *a.shape[1:]), np.float64), np.cumsum(a, 0, dtype=np.float64)])
    at = np.linspace(0, sh, h + 1)
    low = np.minimum(at.astype(int), sh - 1)
    part = (at - low).reshape(-1, *([1] * (a.ndim - 1)))
    edge = total[low] * (1 - part) + total[low + 1] * part
    return (np.diff(edge, axis=0) * h / sh).astype(np.float32)


def place(layer, tile, face):
    """Put a tile into its layer, with its border repeated around it. A face
    that repeats goes on where it would begin again."""
    x, y, w, h = face.rect
    top = min(GUTTER, y)
    low = min(GUTTER, layer.shape[0] - y - h)
    left = min(GUTTER, x)
    right = min(GUTTER, layer.shape[1] - x - w)
    rows = np.clip(np.arange(-top, h + low), 0, h - 1)
    cols = np.clip(np.arange(-left, w + right), 0, w - 1)
    if face.wrap_x and face.name != "container":
        cols = np.arange(-left, w + right) % w
    layer[y - top:y + h + low, x - left:x + w + right] = tile[rows][:, cols]


def main():
    args = parse()
    args.out.mkdir(parents=True, exist_ok=True)
    work = args.cache or args.out
    work.mkdir(parents=True, exist_ok=True)
    only = [] if args.join else [n for n in args.only.split(",") if n] or list(models.MODELS)
    scene = scene_setup(args.threads)
    scans = coat.Scans(args.photos)
    tiles, faces = {}, {}
    for name in only:
        start = time.time()
        face = models.build(name)
        faces[name] = face
        cache = args.cache / f"{name}.npz" if args.cache else None
        objects = None
        if cache and cache.exists():
            seen = dict(np.load(cache))
        else:
            seen, objects = look(face, scene, args.occlusion_samples, work)
            if cache:
                np.savez(cache, **seen)
        baked = time.time()
        maps = coat.finish(face, seen, scans)
        _, _, w, h = face.rect
        tiles[name] = {k: fit(v, h, w) for k, v in maps.items()}
        np.savez(work / f"{name}-tile.npz", **tiles[name])
        done = time.time()
        if args.views:
            args.views.mkdir(parents=True, exist_ok=True)
            if objects is None:
                objects = [to_mesh(p, i) for i, p in enumerate(face.parts)]
                for o in objects:
                    o.data.materials.append(None)
            views(face, tiles[name], objects, scene, args.views, args.view_samples)
        if objects:
            forget(objects)
        print(f"{name}: seen {baked - start:.0f}s, finished {done - baked:.0f}s, views {time.time() - done:.0f}s", flush=True)
    write(args.out, work, faces)


def write(out, work, faces):
    """The layers, from the tiles of this run and of earlier ones."""
    facts = {"texels": 2048, "gutter": GUTTER, "paint_level": coat.PAINT_LEVEL, "layers": {}, "faces": {}}
    for number, title in models.LAYERS.items():
        names = [n for n in models.MODELS if models.MODELS[n][0] == number]
        found = {n: dict(np.load(work / f"{n}-tile.npz")) for n in names if (work / f"{n}-tile.npz").exists()}
        if not found:
            continue
        # What no tile covers is plain paint, so that small mips stay calm.
        layer = {"color": np.full((2048, 2048, 3), coat.PAINT_LEVEL, np.float32), "rough": np.full((2048, 2048), 0.45, np.float32),
                 "normal": np.zeros((2048, 2048, 2), np.float32), "occlusion": np.ones((2048, 2048), np.float32),
                 "what": np.zeros((2048, 2048), np.float32), "depth": np.zeros((2048, 2048), np.float32)}
        for n, tile in found.items():
            face = faces.get(n) or models.build(n)
            for k in layer:
                place(layer[k], tile[k], face)
            x, y, w, h = face.rect
            paint = tile["what"] < 0.25
            facts["faces"][n] = {
                "layer": number, "texels": [x, y, w, h], "metres": [round(v, 4) for v in face.box],
                "texels_a_metre": [round(w / (face.box[2] - face.box[0]), 2), round(h / (face.box[3] - face.box[1]), 2)],
                "seed": face.seed, "parts": len(face.parts), "mean_linear": [round(float(v), 4) for v in tile["color"].mean((0, 1))],
                "paint_mean": round(float(tile["color"][paint].mean()), 4) if paint.any() else None,
                "paint_share": round(float(np.clip(1 - 2 * tile["what"], 0, 1).mean()), 3),
                "metal_share": round(float(np.clip(2 * tile["what"] - 1, 0, 1).mean()), 3), "mean_rough": round(float(tile["rough"].mean()), 3),
                **face.facts}
        facts["layers"][str(number)] = {"name": title, "faces": list(found)}
        coat.write_png(out / f"kit-{number}-color.png", np.concatenate(
            [coat.to_byte(coat.encode(layer["color"])), coat.to_byte(layer["rough"])[..., None]], -1))
        coat.write_png(out / f"kit-{number}-detail.png", np.concatenate(
            [coat.to_byte(layer["normal"] * 0.5 + 0.5), coat.to_byte(layer["occlusion"])[..., None], coat.to_byte(layer["what"])[..., None]], -1))
        coat.write_png(out / f"kit-{number}-height.png", np.clip(np.round(layer["depth"] / 0.03 * 65535), 0, 65535).astype(np.uint16))
    (out / "kit.json").write_text(json.dumps(facts, indent=1) + "\n")


main()
