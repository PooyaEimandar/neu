# Box kit

The freight cases, crates, containers, switchgear, machines and lockers of Frontline are drawn from four texture layers, 8 to 11 of the arena's two arrays. Each layer holds the faces of two or three kinds of box. The faces are modelled in Blender from parts (ribs, latches, hinges, rivets, welds) and coated with the scans of `cmake/materials.cmake`.

| File | What it does |
| --- | --- |
| [boxes_models.py](../research/arena/boxes_models.py) | The parts and prints of each face, and its place in the layers |
| [boxes_shapes.py](../research/arena/boxes_shapes.py) | Plates, rails, bars, pressed sheet and letters |
| [boxes_blender.py](../research/arena/boxes_blender.py) | Bakes them with Cycles and writes the layers |
| [boxes_coat.py](../research/arena/boxes_coat.py) | Paint, chips, rust, leaks and dirt |

## Bake

`PHOTOS` is the folder of the 2K photos (`<name>_diff_2k.jpg`, `_nor_gl_2k`, `_arm_2k`). The seeds are fixed and the bake runs on the CPU, so the same Blender (5.0.0) writes the same bytes.

```sh
blender=$(python3 -c "import sys; sys.path.insert(0, 'tools'); import platforms; print(platforms.blender())")
"$blender" -b --factory-startup --python-exit-code 1 --python research/arena/boxes_blender.py -- \
    --photos PHOTOS --out build/boxes --cache build/boxes-cache
```

`--only case-long,fan` bakes those faces and joins them with the tiles the cache already has. `--join` only writes the layers from the cache. With `--cache`, a run after a change of the coat alone skips the geometry; after a change of a model, delete its `<face>.npz`. `--views DIR` renders each model under a lamp, next to a flat board with its tile under the same lamp: the two must look alike but for the parallax.

`pack_materials boxes` reads the four layers as two raw files, one layer after the other:

```sh
for n in 8 9 10 11; do
    magick build/boxes/kit-$n-color.png -depth 8 RGBA:- >> build/boxes/albedo_roughness.rgba
    magick build/boxes/kit-$n-detail.png -depth 8 RGBA:- >> build/boxes/normal_ao_metal.rgba
done
```

## Channels

| File | Channels |
| --- | --- |
| `kit-<n>-color.png` | sRGB colour; alpha, linear: roughness |
| `kit-<n>-detail.png` | Linear. Normal X and Y (Y up, at most 45°), occlusion, and what it is: 0 paint, 128 drawn as it is, 255 bare metal |
| `kit-<n>-height.png` | 16 bit grey: depth behind the face, 65535 is 30 mm. For whoever writes the shader's shape; the game does not load it |
| `kit.json` | Texel rectangles, metres, means, and the measures of the shape: how deep and how wide the panels are, where the guards sit |

With `m` the last channel, the paint's share is `saturate(1-2*m)` and the metal's `saturate(2*m-1)`. Paint is stored as a neutral grey around `paint_level` (0.125), so the shader takes `rgb*mix(1,paint/paint_level,share)`. That level is near the reflectance of the arena's paints on purpose: the colour and the share are filtered apart, and a brighter grey would leave a pale line between paint and black steel.

## Rules for a face

The game cuts a tile to the size of a face and never stretches it. So a model keeps to this:

- What belongs to an edge stays within the reach of the smallest face that shows it, and the plate in the middle ends in a raised rim exactly where it is cut.
- The dirt of a face that repeats (container, fan, coolant, locker) meets itself at its ends, and that of a lid is the same on both sides of its middle.
- The metal lies at or behind the face of the box, at most 30 mm. Only heads of rivets and bolts rise above it, for their light and shade.
- Prints are invented, generic words and numbers.
