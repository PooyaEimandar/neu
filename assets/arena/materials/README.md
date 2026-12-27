# Frontline surface maps

The arena has two texture arrays of twelve layers. Layers 0 to 7 are scans from [Poly Haven](https://polyhaven.com/license), all CC0. Layers 8 to 11 are the tiles of the boxes, which are modelled. The order is that of `enum YardTile` in [the shader](../../../shaders/metal/frontline_materials.metal) and of [the cutter](../../../examples/pack_materials.c).

| Layer | Name | Scan | Artists | Repeat | Use |
| --- | --- | --- | --- | --- | --- |
| 0 | CastWall | [Concrete Wall 007](https://polyhaven.com/a/concrete_wall_007) | Charlotte Baglioni, Dario Barresi and Rico Cilliers | 2.2 m | Bare wall panels |
| 1 | WornFloor | [Hangar Concrete Floor](https://polyhaven.com/a/hangar_concrete_floor) | Dimitrios Savva | 3 m | Ground floor |
| 2 | SheetSteel | [Metal Plate 02](https://polyhaven.com/a/metal_plate_02) | Rob Tuytel | 2 m | Beams, strips and grates |
| 3 | TreadPlate | [Metal Plate](https://polyhaven.com/a/metal_plate) | Rob Tuytel | 1 m | Gallery and ramps |
| 4 | PaintedWall | [Painted Concrete 02](https://polyhaven.com/a/painted_concrete_02) | Rob Tuytel | 2.5 m | Paint on walls, and the floor of the bays in the west |
| 5 | Shutter | [Painted Metal Shutter](https://polyhaven.com/a/painted_metal_shutter) | Charlotte Baglioni, Dario Barresi and Rico Cilliers | 2.5 m | The two gates |
| 6 | Clad | [Box Profile Metal Sheet](https://polyhaven.com/a/box_profile_metal_sheet) | Amal Kumar | 2.5 m | Ceiling, canopy and the walls above 3.2 m |
| 7 | CoatedSteel | [Blue Metal Plate](https://polyhaven.com/a/blue_metal_plate) | Rob Tuytel | 2 m | Painted steel: guards, gantries, parapet and doors |
| 8–11 | CaseSides, CaseTops, TallSides, Machines | | | | Faces of the freight cases, cabinets and machines |

A scan supplies the change around its mean, never the mean itself: the shader divides each sample by the mean colour in `scanLooks` and multiplies the paint of the arena by what is left. So a hall keeps its colour whatever was photographed. `scanLooks` also says how strongly the relief and the roughness of each scan count. No repeat shows, because every wall panel, floor slab and deck plate shows another part of its scan, and the joint between two of them hides the cut.

`colors` holds albedo in RGB, sRGB, and linear roughness in A. `detail` is linear: red and green are the tangent-space normal X and Y in the OpenGL convention, blue is ambient occlusion and alpha is metallic coverage. The shader reconstructs positive Z and maps the tangent plane to the surface.

Four packages hold them, two of each kind, so that the boxes can be made again alone and no file grows too large:

| Package | Content | Size |
| --- | --- | --- |
| [materials-astc.neupk](materials-astc.neupk) | The eight scans at 2048 × 2048, ASTC with every mip level | 40.0 MB |
| [boxes-astc.neupk](boxes-astc.neupk) | The four box tiles, the same way | 20.0 MB |
| [materials-rgba.neupk](materials-rgba.neupk) | The same at 1024 × 1024 for colour and 512 × 512 for detail, lossless ([planes](../../../src/neu/base/planes.h)), without mips | 16.3 MB |
| [boxes-rgba.neupk](boxes-rgba.neupk) | The box tiles, the same way | 4.9 MB |

The player embeds the ASTC pair, or with `-DNEU_TEXTURES=rgba` the lossless one, and joins scans and boxes in one array of twelve layers when Frontline first loads. The arena's blocks are 6 × 6 (3.56 bits a texel) in both arrays. Only the mips that a tier can show are uploaded: at Low, which draws the world 640 pixels wide, the largest one is left out, and at Minimum the largest two. See [docs/assets.md](../../../docs/assets.md) for the memory. The same arrays feed both live lighting modes and the offline path tracer. Normal builds, training and gameplay use the files in this folder and fetch no textures.

## Weapon and robots

`gear-astc.neupk` and `gear-rgba.neupk` hold the atlases of the robots (`kiln`) and the weapon (`kite`) and the fine grain that both share. [The gear shader](../../../shaders/metal/gear.metal) reads them, and so does the offline tracer.

| Entry | Texels | Red, green, blue | Alpha |
| --- | --- | --- | --- |
| `kiln_albedo_roughness`, `kite_albedo_roughness` | 4096 × 4096 | Base colour, sRGB. Team paint is 0.18 (linear) where it is plain | Roughness |
| `kiln_normal_ao_metal`, `kite_normal_ao_metal` | 4096 × 4096 | Normal X and Y in the frame of the UVs, 128 for none; occlusion | 0 team paint, 128 no metal, 255 metal |
| `gear_grain` | 4 × 512 × 512 | Slope X and Y and half the change of roughness, 128 for none | Change of colour, 128 for none |

The first 1024 × 1024 texels of the robots' atlas, where U and V are below 1/4, belong to the distant robot. The layers of the grain are coated and bare metal, moulded plastic and rubber, cloth, and leather; a tile is 12, 9, 4.5 and 6 cm wide. `gear-rgba.neupk` holds the weapon's colours at 2048 texels, the other atlas maps at 1024 and the grain at 256.

[kite.py](../../../tools/kite.py) makes the maps of the weapon and [kiln.py](../../../tools/kiln.py) those of the robots, from nothing but numbers: no picture or scan is in them ([how](../../../docs/assets.md)).

## Gear lighting

`gear_response.neug` holds three learned weights per vertex of the weapon, the close fighter and the distant fighter: how much of the room diffuse, room specular and ceiling lamp terms of the [gear shader](../../../shaders/metal/gear.metal) each point receives. The file is `NEUG`, the three vertex counts as little-endian u32, three code bytes per vertex in mesh order (24 codes per octave, 192 is a weight of one) and the CRC-32 of everything before it. The loader writes the codes into the spare lane of each vertex, so shading reads no extra memory. [train_looks.py](../../../research/arena/train_looks.py) fits it to the offline gear tracer, and [robot_looks.py](../../../research/arena/robot_looks.py) refits the two fighter meshes with each vertex's lamp weight at most twice the robot-wide one (1.50 times the squared occlusion), which `gear_response_robot_lamps_stay_near_robot_wide` checks.

`gear_light.neuh` corrects those weights for the moment. A network of two hidden layers of 32 runs for each of the 16 rigid parts of the weapon and of every robot, once per frame ([gear_light.metal](../../../shaders/metal/gear_light.metal)). Its 36 inputs are the part's pose, the four nearest ceiling banks, the room light around the part and its slope, and the camera's direction; a reload goes in as two waves that are zero at both its ends, so the light never jumps. For each of the three terms it gives three coefficients and a constant, and a vertex adds their product with its own three codes to the logarithm of its weight. The file is `NEUH`; the vertex counts of the three meshes, then 16, 36, 32 and 3, as little-endian u32; the CRC-32 that ends the `gear_response.neug` trained with it; the weights as FP32, the weapon's network and the robots' side by side; three signed bytes per vertex in mesh order; and the CRC-32 of everything before it. [train_gear_light.py](../../../research/arena/train_gear_light.py) fits it together with the weights, so replace the two files together.

The comments in `train_gear_light.py` list the capture and training commands.

## Damage tiles

`damage-astc.neupk` and `damage-rgba.neupk` hold the library every bullet mark and robot scar samples ([marks.h](../../../src/neu/renderer/viewmodel/marks.h)). Each is a NEUP with two texture entries of 96 layers, 256 × 256, nine mip levels, stored level by level and layer by layer within a level: `damage_albedo_coverage` (RGB albedo premultiplied by coverage, sRGB; A coverage) and `damage_normal_ao_metal` (linear: tile-space normal X and Y with 0.5 flat, occlusion, metal). Layer m × 24 + v is variant v of concrete, steel, glass and armor in that order. The ASTC package uses 6 × 6 blocks for both; the RGBA package is the same chain stored losslessly with the planes codec, for `-DNEU_TEXTURES=rgba`. The loader refuses any other extent, layer count, mip count or colour space. [damage_blender.py](../../../research/arena/damage_blender.py) bakes the tiles in Blender from these materials, [damage_library.py](../../../research/arena/damage_library.py) builds the mip chains and `pack_damage` packs them; [docs/assets.md](../../../docs/assets.md#rebuild) has the commands.

## Rebuild the arrays

One CMake target rebuilds both packages of the scans from the pinned photos, on Linux or macOS:

```sh
cmake --preset release -B build/packer -DNEU_BUILD_PACKER=ON
cmake --build build/packer --target materials
cmake --build build/packer --target boxes      # the boxes' two packages, from the tiles in -DNEU_BOX_TILES=<folder>
```

[cmake/materials.cmake](../../../cmake/materials.cmake) downloads the JPEG maps (2K) into `build/_deps/polyhaven` and checks each against its SHA-256; a cached map with the right hash is not downloaded again. [pack_materials](../../../examples/pack_materials.c) cuts the arrays from them. It writes them twice: at full size to `materials-source.neupk` in the build folder, which is too large for the repository, and halved to `materials-rgba.neupk`. On macOS, `pack_textures` then compresses the full ones into `materials-astc.neupk`; on Linux the target stops before that, because the ASTC mip chain is built with Metal.

The cutter decodes with libjpeg-turbo's integer IDCT and halves in linear light with integers, so every platform writes the same bytes. `material_arrays_are_the_cut_photos` pins the CRC-32 of each array, and the `packed_material_channels_*` tests check channel placement.

The tiles of the boxes are two raw RGBA8 files, `albedo_roughness.rgba` and `normal_ao_metal.rgba`, each with the layers 8 to 11 one after the other at 2048 × 2048.

To read the arrays as raw RGBA8 files, run `python3 tools/neu.py release unpack assets/arena/materials/materials-rgba.neupk build/materials`. The research scripts that need them do this themselves.

For a deliberate change to the materials, change the photos in `cmake/materials.cmake` and the cuts in `pack_materials.c`, update the CRC-32s in `tests/render/materials_test.c`, and put the scan's linear mean colour and mean roughness into `scanLooks`. After changing the arena arrays, rebuild the [light field](../../../research/arena/build_frontline_spatial.py) and [train Neural Radiance](../../../docs/training.md) again to capture the new colours. The lighting checkpoint stores the two texture hashes in `run.json` and verification checks them against the active pack.
