# Assets: packages, compression and download size

What a player downloads and what the GPU holds, for the browser and embedded targets as much as for the Mac. Everything here decodes at load time; nothing adds work per pixel.

## What ships

| What | Size or time |
| --- | --- |
| Release ZIP (`research/arena/build_frontline_world.py`) | 107.2 MB |
| Unpacked | 143.1 MB |
| `NeuPlayer` | 121.9 MB (86.1 MB in the ZIP), of which the arena's materials are 59.9 MB, those of the robots and the weapon 41.2 MB and the damage library 7.7 MB |
| Neural Radiance field | `frontline-volume-10/world.neup`: 21.1 MB, which the ZIP stores without deflate |
| Textures of the arena and of the gear, GPU | 67.5 and 42.9 MiB at High and Medium, 19.5 and 12.6 MiB at Low, 6.0 and 8.6 MiB at Minimum (`asset_budget`); 80.9 and 39.1 MiB with `-DNEU_TEXTURES=rgba` at any tier |
| Textures, upload | 35 to 105 ms at High, 12 to 16 ms at Low and Minimum |
| Field, load | read 21.1 MB and decode in 33 ms (`pack_field`'s timing) |
| Field, GPU buffers | 66.4 MiB, of which 20 MiB are the smaller copies of its codes |
| Meshes, GPU | 3.3 MiB |

A release carries one field, because the player loads only the newest.

## Formats

**NEUP** (`src/neu/base/pack.h`) is the one package format: the tag `NEUP`, a version, a directory of named entries and the CRC-32 of the whole file. Each entry records its codec (stored, or planes), its decoded size and CRC-32 and, for a texture, the format (RGBA8, RGBA8 sRGB, ASTC, ASTC sRGB), block footprint, extent, layers and mip levels. Opening a package checks the header, every entry's bounds and the checksum, and accepts only entry names that are plain file names (letters, digits, `_`, `-` and `.`, no leading `.` or `-`), so `unpack` can never write outside its folder. Reading an entry checks its size and CRC-32 again after decoding. A damaged, truncated or crafted file returns an error.

**Planes** (`src/neu/base/planes.h`) is a small lossless codec written for this, with no third-party code. The input is a run of byte images: each sample is predicted from its decoded neighbours with the median edge detector of LOCO-I, or for a later frame of a plane (an LCD animation frame, a second gate state) from the same place in the first frame when that is cheaper. Residuals are coded with static rANS tables chosen by local activity and by the previous channel's residual. Rows are cut into bands that decode in parallel. On the light-transfer field (`NEUVOL05`) it is as good as xz (26.3 MB against 26.2 MB, and 34.4 MB for the ZIP's deflate), on the codebook field (`NEUVOL06`) well behind it (see [Not done](#not-done)), and it beats xz on the textures (16.5 MB against 18.0 MB).

**Material arrays.** The arena has two arrays of twelve layers of 2048 × 2048: eight scans and the four tiles of the boxes. The player embeds `materials-astc.neupk` (the scans) and `boxes-astc.neupk` from `assets/arena/materials`: ASTC with every mip level, made by Metal's own `generateMipmaps`. They use 6×6 blocks (3.56 bits a texel). The GPU samples ASTC in hardware, so the shaders are the same for all packages.

What a tier cannot show it does not load. The world is drawn 1280 or 1024 pixels wide at High and Medium, 640 at Low and 384 at Minimum, so Low leaves out the largest mip level and Minimum the largest two (`spare_levels()` in `materials.c`). The shaders ask an array for its size (`scanLod`), so they need no other value. Scans are read with an anisotropic filter of up to four samples, because one mip level cannot be right both along a flat view and across it. A change of the tier loads the arrays again.

`-DNEU_TEXTURES=rgba` embeds `materials-rgba.neupk` and `boxes-rgba.neupk` instead: the same arrays losslessly packed with the planes codec (21.3 MB), 1024 × 1024 for colour and 512 × 512 for detail, decoded at load and mipmapped on the GPU. Use it for GPUs without ASTC (Intel and AMD Macs); it is the default for any build that can run on an Intel Mac, such as the `x86_64` preset. A build with ASTC on such a GPU fails to load with a message saying so.

**Gear.** The robots and the weapon each have an atlas of 4096 × 4096 texels of their own, two maps in `gear-astc.neupk` (ASTC 6×6, 9.96 MB a map with its mips), and share `gear_grain`, four tiles of 512 texels (4×4). They are packages of their own, so that work on the arena and on the gear never rewrites the same file. `gear-rgba.neupk` has the same maps smaller: the weapon's colours at 2048, all others at 1024 and the grain at 256, for these GPUs have no compression to hold them. Low and Minimum leave out the largest mips. What the maps hold is in [the materials' README](../assets/arena/materials/README.md#weapon-and-robots), and the shader that reads them in `gear.metal`:

- `<asset>_albedo_roughness`: base colour, sRGB, and roughness. Team paint is a grey here, 0.18 where it is plain, and the shader gives it the team's colour, as much brighter or darker as the grey is.
- `<asset>_normal_ao_metal`: normal X and Y in the frame of the UVs, with 128 for none; occlusion over the last few centimetres, since the learned response of the vertices has all that is larger; and the kind of surface, 0 for team paint, 1/2 for any other that is no metal, 1 for bare metal.
- `gear_grain`: slope X and Y, change of roughness and change of colour, 128 for none. Where a texel of the atlas is larger than a pixel, one sample of the tile of the material goes on with what is finer than a millimetre. The mean of each channel is 128, so with the distance its mips fade to nothing.

**Damage library.** Bullet marks and robot scars sample `assets/arena/materials/damage-astc.neupk`: two arrays of 96 baked 256 × 256 tiles with nine mips each, ASTC 6×6 for both (premultiplied albedo with coverage, and normal, occlusion and metal). The player never draws the 24 glass tiles: lamps and monitors break in their own material. It adds 7,698,612 bytes to the player (2.96 MB deflated, as in the ZIP) and 7.34 MiB of GPU textures, uploaded with the gear arrays in about 11 ms. 4×4 blocks would be 16.8 MB and 16 MiB and look the same at the closest wall views. `-DNEU_TEXTURES=rgba` embeds `damage-rgba.neupk` instead (8,091,038 bytes, lossless), which takes 64 MiB on the GPU. See [the format](../assets/arena/materials/README.md#damage-tiles) and [how to rebuild it](#rebuild).

**Meshes.** The weapon and the two fighter meshes load from their GLBs into the loader's 72-byte float vertex, which the CPU readers keep using (the fallen-body armor from `kiln-armor.glb`, the response codes, the test against a second reader). `neu_mesh_pack()` (`src/neu/render/mesh.h`) then writes the 24-byte GPU vertex that `vmVertex` in `viewmodel.metal` decodes: the position as the loader's three floats, the normal as a point on an octahedron in two 14-bit halves, the place in the atlas as two 16-bit unorms, the 4-bit joint and round, a 4-bit material index and the 24-bit learned response code. Materials are constant per glTF primitive, so their colour, metallic, roughness, surface, layer of the fine grain and the metres that the atlas is wide at their density sit once in a 512-byte table at the head of the buffer instead of in every vertex. The decode is two loads of the table and a handful of shifts per vertex.

Positions stay exact, because the optic, the counter, the team number and the stitches of the bind space flip whole pixels at sub-micron changes. A normal is within 0.015 degrees, finer than any step on screen; nothing asks for its largest axis any more, which the scans did. The place in the atlas is within 1/32 of a texel. The vertex occlusion is not read: the response codes carry what is large and the atlas what is small. The training scripts still take it from `COLOR_0`.

**Field.** A release ships the newest field as `world.neup` beside where `world.neuv` would be: a NEUP whose entry `world.neuv` holds the file through the planes codec, charts as four-channel planes (a frame per state), and the transfer layer as eight-channel planes for the share of each lamp group and four-channel planes for the light that falls on walls and ceilings. The loader prefers a plain `world.neuv` when one is there, so a rebuilt field is never shadowed by an old package. It prefers `frontline-volume-10`, then the older ones down to `-01`.

The shipped field is `NEUVOL06`, the [codebook field](../research/arena/build_frontline_world.py): `NEUVOL05` with each sample's four-byte code replaced by a two-byte index into a 256 KB table of 65,536 whole codes, and a decoder fine-tuned on that table. On the GPU the codes take 32.6 MB plus the table, against 65.1 MB for `NEUVOL05`'s, and `latentAt` in `volume.metal` reads four indices and then four table entries per tap. In the package the table is one four-channel plane (113,363 bytes) and the charts two-channel index planes, low byte first (17.9 MB against 20.8 MB for `NEUVOL05`'s codes). At load `levels.c` adds three smaller copies of every image of codes, each half the size of the one before, 21 MB in all. A pixel that covers several samples reads those (`codeSeen`), or the far floor would crawl as the camera moves. The light that falls on walls and ceilings adds 2.2 MB to the file and to GPU memory, and 0.9 MB to the package: three mantissas and a shared exponent for every 4 × 4 samples. Versions 3 and 4 had no such light and are no longer read. The loader checks the entry count (1 to 65,536), the reserved word, the size, the transfer table, the CRC-32 and that every index is inside the table, and refuses the file otherwise.

## Rebuild

```sh
# Field: lossless, verified by decoding again.
build/release/bin/pack_field local/arena/frontline-volume-10/world.neuv out/world.neup
build/release/bin/pack_field --newest local/arena out/world.neup   # the field that the player would load

# Material arrays, from their pinned Poly Haven photos, on Linux or macOS.
# -DNEU_BUILD_PACKER=ON fetches libjpeg-turbo, and on macOS Arm's astcenc (this needs a C++ compiler).
cmake --preset release -B build/packer -DNEU_BUILD_PACKER=ON
cmake --build build/packer --target materials
# The boxes' own packages, from the tiles in the folder that -DNEU_BOX_TILES names.
cmake --build build/packer --target boxes
build/packer/bin/pack_textures assets/arena/materials/materials-rgba.neupk --eval 4x4,5x5,6x6,8x8   # texel PSNR only, macOS

# Damage library: bake the tiles in Blender, then pack them.
python3 research/arena/damage_dataset.py local/arena/damage-library-01
cmake --build build/packer --target pack_damage
build/packer/bin/pack_damage local/arena/damage-library-01 assets/arena/materials/damage-astc.neupk   # 6x6, thorough
build/packer/bin/pack_damage local/arena/damage-library-01 assets/arena/materials/damage-rgba.neupk --raw
```

The `materials` target rebuilds both packages of the scans; with the same photos and cuts they come out byte-identical ([how](../assets/arena/materials/README.md#rebuild-the-arrays)). `research/arena/build_frontline_world.py` runs `pack_field` itself.

**Damage library.** `damage_dataset.py` runs one Blender background process per material (`BLENDER` overrides the path to Blender), then `damage_library.py`, which builds the mip chains and refuses a tile with coverage on its border. Each event has a fixed seed, so the same command bakes the same tiles, in about four and a half minutes. To see the tiles in game, `NEU_DAMAGE_VIEWS=<name> build/release/bin/neu_metal_tests --ignored damage_variety_views damage_pan` writes views to `local/arena/damage-views-03/<name>`.

**Meshes.** `tools/kite.py` builds the weapon with the hands that hold it, `tools/kiln.py` the robot, in Blender 5.0. The robot takes its shapes from `tools/kiln_shapes.py`, the weapon from `tools/gear_shape.py` and `tools/gear_paint.py`. Each run starts from an empty scene and overwrites the GLBs in `assets/arena`. The player embeds the GLBs, so rebuild the app afterwards and refit the [lighting response](../research/arena/train_gear_light.py), whose weights follow the vertex order.

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python tools/kite.py
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python tools/kiln.py -- local/arena/gear-maps
python3 tools/neu.py release neu_render_tests check_kite_bind_pose_and_materials both_fighter_meshes_load_the_same_rig
python3 tools/neu.py release neu_metal_tests rig_shadows --ignored
cmake --build --preset release --target app
```

Keep the meshes in metres with +Y up and +Z forward, the weapon's 16 named nodes in one bind space, and the same node names and bind pose in both robot meshes. Nothing builds or draws `kiln-armor.glb`: it holds the plates that stop a shot at a fallen robot, taken from the first far mesh, and a test pins their bytes, so the drawn meshes can change without changing the game. The loader reads indexed triangles, normals, the place in the atlas from `TEXCOORD_0` (v = 0 is the first row of the map), and base colour, metalness and roughness from each glTF material, which are what a part has without a map: the shadow of the learned light and the training read them. A material's name picks its surface and grain, from the table in `mesh.c`. The GLBs hold no images or animation clips.

**Gear maps.** `tools/gear_atlas.py` has what a bake needs: it reads a GLB, unwraps and packs charts, finds the triangle under each texel, turns object-space normals into the shader's frame, fills the gutters and writes the two maps. `tools/gear_grain.py` writes the grain. The `gear` target packs what lies in `NEU_GEAR_MAPS` and leaves the other maps as they are in both packages, so one asset can change alone:

```sh
python3 tools/gear_grain.py local/arena/gear-maps
cmake --preset release -B build/packer -DNEU_BUILD_PACKER=ON -DNEU_GEAR_MAPS=$PWD/local/arena/gear-maps
cmake --build build/packer --target gear
python3 tools/gear_check.py                   # texels per metre, faults of the UVs, the rows of mesh_test.c
python3 research/arena/gear_codes.py          # carry the lighting response over until a refit
```

**Robot.** `tools/kiln.py` says what Kiln-04 is made of: some 350 plates, turned parts, castings, hoses and bags, all in millimetres. For each, `kiln_shapes.py` makes three meshes from the same numbers: a high one with every rounded edge, screw and fold (1.1 million triangles), the near one with a chamfer for an edge, and the far one, which takes over at 6.5 m. `kiln_bake.py` then

1. leaves out the triangles of the game's meshes that no light can reach from outside, a quarter of them, and smooths the normals by area, so that a chamfer reads as a round edge;
2. cuts and packs the charts, 1,100 texels a metre for the near robot and 200 for the far one, which has the first quarter of both axes to itself;
3. casts rays from every texel to the high mesh of its own piece alone, so that no neighbour leaves a stain, and bakes the occlusion of the last 2.5 cm in Cycles, with all that moves on its own set apart.

`kiln_paint.py` paints from what these found, not by hand and not by even noise: chips where an edge is round and stands free, dust that came from the floor, dirt in the gaps, grease under the joints, soot at the muzzle. What is finer than a millimetre or two is a height there: the gaps between panels, seams and stitches, webbing, lettering. Words are set in the font that Blender brings along, with the bridges of a stencil. Left and right are the same shapes mirrored, but their paint, marks and wear are not. The run takes about five minutes, writes both GLBs and the two maps, and gives the same bytes every time; `--draft` casts one ray for a texel instead of four, `--mesh` stops after the GLBs, and `--to` puts these somewhere else. The outline, joints, bind pose and muzzle belong to the simulation: what is hit is decided on simple shapes that fit this body, so keep the outline within 2 cm. A frame may show six robots: at most 60,000 triangles for the near one and 10,000 for the far one, which `robots_stay_within_their_budget` checks.

**Weapon.** The mesh and maps of Kite-12 come from one command. The same command writes the same bytes; `--draft` traces fewer rays, for a look while the model changes:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 --python tools/kite.py -- local/arena/gear-maps
```

There is no detailed mesh to bake from. `tools/gear_shape.py` makes the solids that the game draws, each with one chamfer whose normals bend as a round would. What is finer is a function of the place on the surface: `tools/gear_paint.py` evaluates screws, knurls, engraved letters, seams, folds and cords at every texel, as heights whose slope becomes the normal, and lays the finish over them, worn where the distance to an edge or a hand says so. Rays trace the occlusion alone, 25 mm far, among parts that never move against each other. The script also leaves out the triangles that nobody can see and gives every other as many texels as the pixels of the nearest view ask for: `kitePose` of the shader is there in Python, with the hip, the sights and the whole reload. So a change of that animation asks for a new bake.

## Checks

```sh
ctest --preset release                                       # pack, planes, embedded package
build/release/bin/neu_metal_tests --ignored asset_budget      # GPU memory and load time
build/release/bin/neu_metal_tests --ignored damage_library    # the damage arrays' GPU memory and upload
build/release/bin/neu_metal_tests --ignored texture_ab        # final frames, raw against packed
build/release/bin/neu_metal_tests --ignored packed_field       # a release folder with only world.neup
build/release/bin/neu_metal_tests --ignored mesh_views         # weapon and robot frames, for mesh_ab.py
build/release/bin/neu_bench frame.frontline+raw               # the small uncompressed arrays, for A/B timing
```

`texture_ab` draws 96 frames of the same scripted turn with the raw arrays, with the package and with the raw arrays again (the control, which must match exactly), at High and Low, in Neural Shading and Neural Radiance, and writes four views of each to `local/arena/comparison/textures`. The raw arrays are those of `materials-rgba.neupk`, a half and a quarter as wide as what the package holds, so the numbers say how much the full size adds and not what the compression loses. For that see below.

## Texel quality

Texel PSNR at level 0, mean of the layers, astcenc `thorough` (`pack_textures --eval` on `materials-rgba.neupk`):

| Array | 4×4 (8 bpp) | 5×5 (5.12) | 6×6 (3.56) | 8×8 (2) |
| --- | --- | --- | --- | --- |
| Arena albedo RGB / roughness | 48.4 / 47.1 | 45.6 / 43.3 | **43.4 / 40.1** | 40.7 / 36.7 |
| Arena normal XY / AO / metal | 42.5 / 42.8 / 44.1 | 40.2 / 40.9 / 41.3 | **38.7 / 39.6 / 39.2** | 36.5 / 37.4 / 36.3 |

## Block compression against learned latent textures

[latent_textures.py](../research/arena/latent_textures.py) fits the arena arrays (all eight channels together) with one 4-bit latent grid per layer at a quarter of the resolution and a 32-32 decoder shared by the layers, in the style of neural texture compression. On four scans of 1024 × 1024, at four bits a texel for both maps, after 20,000 steps, the latents reach 37.9 dB on albedo, 33.6 dB on roughness and 38.4 dB on normals, where ASTC 8×8 at the same rate reaches 39.8, 36.1 and 38.7 dB. The latents also cost 1,856 multiply-adds and 32 bytes of latents for every material sample, and lose hardware filtering. Block compression wins on weak GPUs: it is free to sample, filters in hardware, and both ASTC and BC are optional WebGPU features. A desktop WebGPU build would add a BC7 package (BC5 for two-channel normals) beside the ASTC one; `enum neu_pack_format` has room for it.

## Not done

- **Pre-packed meshes.** The GLBs still ship and are read and packed at load, in about 3 ms. In the ZIP they take 1.7 MB. The packed vertices and indices are 7.1 MB raw and 2.1 MB deflated as interleaved; stored planar with delta indices they would deflate to about 1.2 MB, and the planes codec does worse than deflate on them (an estimated 2.9 MB). Saving 0.5 MB of a 39.2 MB ZIP and 3 ms of load does not pay for a second copy of the meshes that a packer must keep in step with the GLBs and the response file.
- **`frontline.neus`** is already a packed stream that the GPU decodes; the ZIP takes it from 4.3 to 3.2 MB, and xz would reach 2.5 MB. Not worth a second codec yet.
- **Field indices in the package.** The planes codec predicts each byte from its neighbours, which suits codes but not table indices: xz takes the index array of `NEUVOL06` to 13.0 MB where planes takes it to 17.9 MB, and the whole file to 17.1 MB against 21.1 MB. A repeat or match mode in planes (25% of samples repeat the index before them) might close much of that gap; not tried.
