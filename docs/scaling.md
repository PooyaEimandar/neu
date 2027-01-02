# Scaling

Neu chooses its rendering cost per device. `src/neu/scale` is portable, and every GPU backend uses it. It provides:
- four tiers: Minimum 384 × 216, Low 640 × 360, Medium 1024 × 576, and High 1280 × 720, the resolution the networks were trained at;
- a `struct neu_plan` per tier: the render extent, whether the whole frame is drawn at that extent, and the upscaler that brings it to 1080p;
- `neu_scale_starting_tier()`, which picks a tier from what `neu_profile_probe()` reports about the GPU;
- a frame-time governor (`governor.h`), which steps the ladder of tier extents (`neu_scale_worlds`) to stay inside the frame budget.

| Tier | Render extent | Drawn small | Upscaler to 1080p |
| --- | --- | --- | --- |
| High | 1280 × 720 | the world only; meshes at 1080p | MetalFX (bilinear without it); learned, 3/2, on request |
| Medium | 1024 × 576 | the world only; meshes at 1080p | MetalFX (bilinear without it); learned, 15/8, on request |
| Low | 640 × 360 | the whole frame but the weapon; the weapon at 1080p | learned, 3× |
| Minimum | 384 × 216 | the whole frame but the weapon; the weapon at 1080p | learned, 5× |

`neu_renderer_load()` builds the renderer for a plan; `neu_scale_plan()` gives the plan of a tier. A plan is valid only if the shaders can tile its extents (a 16:9 multiple of 128 × 72, never zero); MetalFX is created only for a plan whose upscaler is `NEU_UPSCALER_PLATFORM`, and asking a chain for the platform scaler on any other plan returns an error. The shaders get the world and frame extents from a `#define` prelude that the renderer prepends when it compiles them. Changing tier means loading a new renderer. On the two lower tiers the robots, debris and effects are drawn at the tier's extent too. The tone-mapped frame is then upscaled once, by `struct neu_upscale_chain`. The chain can use bilinear, MetalFX (spatial) or the learned upscaler. The learned path is compute over plain buffers and does not need MetalFX. The first-person weapon is not in that frame: it is drawn at 1080p and laid over the upscaled result (see [Weapon layer](#weapon-layer)). 320 × 180 is not a tier, because world extents must be multiples of 8.

## Weapon layer

On Low and Minimum (`neu_plan_weapon_layer()`), Kite-12 and the gloves, the optic glass and reticle, the ammo counter, and the view weapon's muzzle flash and sparks are drawn at 1920 × 1080 with 4× MSAA, like High, into a premultiplied HDR layer (`neu_viewmodel_weapon_layer()`). The chain upscales the small frame first and writes the upscaler's history. Then `frameWeapon` blends the layer over the 8-bit output: it inverts the display curve of the output pixel, blends in HDR, and applies the same vignette and tone curve as `frameComposite`. A weapon pixel therefore gets exactly the tone curve of the rest of the frame (`weapon_layer_blends_in_hdr`: 0 of 255 off, flash and half-covered edges included).
- **The world stays behind the weapon in the small frame.** The upscaler's history then never holds the weapon, so it cannot ghost when the weapon moves, and nothing dark bleeds past the layer's edges. Drawing the opaque weapon into the small frame as well, so that its footprint is masked, scored 0.1 dB lower over the frame and 0.5 dB lower at the weapon, and left a dark blocky rim at Minimum. It would only save the robots and debris behind the weapon: the world passes shade every pixel either way.
- **No mask.** The upscaler never sees the weapon, and the world under the layer is complete, so it needs no mask. It beats bilinear by 0.5 to 0.7 dB at Low and 0.9 to 1.0 dB at Minimum.
- **Smoke stays small.** The view weapon's first five particles, its soft smoke, stay in the small frame. Near the camera they can cover most of the screen. In the layer, at 1080p with 4× MSAA, they would raise its peak coverage from 35% to 92% of the screen. Keeping them small costs about 0.2 dB over the frame and 1.3 to 1.5 dB at the weapon, because the smoke is blurrier and lies behind the weapon instead of veiling it.
- **What else stays small.** The world passes draw the weapon's and player's shadows and the weapon in reflections. Robots' bursts and impacts are in the small frame too. The inspector's meshes page shows the layer over the small meshes.
- **Memory:** one 1920 × 1080 RGBA16F resolve target, 16.6 MB, allocated at load and only on these two tiers. The multisample colour and depth stay in tile memory on Apple GPUs. A GPU without memoryless targets would need about 100 MB more.
- **Cost that does not shrink with the tier:** the resolve writes 8 bytes per output pixel and `frameWeapon` reads them back, about 33 MB a frame. On top of that come 6 bytes per weapon pixel and the weapon's own shading at 4× MSAA. Over a 120-tick match the weapon covers 16.4% of the 1080p pixels on average (12.7% opaque), and at most 34.7%. Hip and wall views cover 11.9%, the sight 17.6%, and a shot with its flash 19.9% (`weapon_layer_cost`).

## Learned upscaler

NEUU (`src/neu/renderer/upscale.h`, `shaders/metal/super_resolution.metal`) upscales and antialiases in one pass, using history. Low and Minimum use it by default, High and Medium with `--upscaler learned`.
- The first pass runs once per frame pixel. It reads a 3 × 3 neighbourhood, applies two layers, and records the neighbourhood's colour range. At Low and Minimum it reads colour and mesh coverage (36 → 16 → 16, 832 multiply-adds). At High and Medium only the world is small, so it reads colour alone and is narrower (27 → 8 → 8, 280 multiply-adds).
- The second computes each output pixel as bilinear plus a learned residual from one linear head per sub-pixel phase: 9 heads at 3×, 25 at 5×, 9 at 3/2 and 225 at 15/8. It reprojects the previous output with camera motion (`frameMotion`), clamps that history to the colour range, and mixes it in with a learned trust. This costs 68 multiply-adds, or 36 for the narrow network.
- Totals per 1080p output pixel: 160 multiply-adds at 3/2, 116 at 15/8, 160 at 3× and 101 at 5×.
- The weights take 2.5 KB at 3/2, 34 KB at 15/8, 5.9 KB at 3× and 10 KB at 5×.

At High and Medium it upscales the world before the meshes go over it. Mesh pixels get zero motion. A camera cut or a large jump restarts the history. The [upscaler trainer](../research/arena/temporal_upscale.py) uses MLX to fit Neural Shading and Neural Radiance sequences to native 1080p frames. Metal matches MLX within 0.03/255.

Quality is PSNR of the 1080p frame against a native 1080p render at the same tick, over 112 frames of a held-out 3v3 match (`neu_metal_tests --ignored compare_upscalers`). Weapon-corner PSNR is in brackets.

| Input | Bilinear | MetalFX | Learned |
| --- | --- | --- | --- |
| Neural Shading 1280 × 720 | 38.46 (43.74) | 37.18 (42.73) | 39.08 (44.15) |
| Neural Shading 1024 × 576 | 36.34 (41.24) | 35.93 (41.24) | 36.98 (41.66) |
| Neural Shading 640 × 360 | 32.35 (34.97) | 32.31 (35.04) | 33.07 (35.17) |
| Neural Shading 384 × 216 | 29.57 (32.63) | 29.57 (32.71) | 30.57 (33.07) |
| Neural Radiance 1280 × 720 | 38.24 (43.42) | 38.02 (43.24) | 38.94 (44.15) |
| Neural Radiance 1024 × 576 | 34.92 (40.47) | 35.18 (41.08) | 35.42 (41.13) |
| Neural Radiance 640 × 360 | 30.92 (34.14) | 31.07 (34.34) | 31.45 (34.45) |
| Neural Radiance 384 × 216 | 28.31 (31.57) | 28.43 (31.73) | 29.19 (32.10) |

The benchmark can also draw a **world-only** Low (`:world`), which no tier uses: only the world at 640 × 360, upscaled by MetalFX, and all meshes at 1080p, as High and Medium do. It scores 32.78 dB in Neural Shading and 31.44 dB in Neural Radiance (37.42 and 36.40 dB at the weapon). Most of its lead at the weapon comes from the gun smoke, which it draws at 1080p. With the smoke in the weapon layer, Low with the learned upscaler would gain about 0.1 dB over the frame and 1.2 dB at the weapon; see [Weapon layer](#weapon-layer).

PSNR rewards blur, so sharpness was measured too, on three frames per mode. FLIP is a perceptual difference from native, lower is better. Texture is the strength of fine detail relative to native: the mean difference between a pixel's luma and its 3 × 3 average.

| Neural Shading / Neural Radiance | MetalFX FLIP | Learned FLIP | Learned texture |
| --- | --- | --- | --- |
| 1280 × 720 | .0317 / .0375 | .0321 / .0386 | 92% / 90% |
| 1024 × 576 | .0431 / .0542 | .0443 / .0559 | 86% / 86% |
| 640 × 360 | .0723 / .0929 | .0692 / .0896 | 53% / 49% |
| 384 × 216 | .1026 / .1279 | .0912 / .1178 | 42% / 40% |

At High and Medium a still frame from MetalFX is slightly closer to native in FLIP: it sharpens past native, and the network stays a little softer. In motion the network is far steadier. These are the abrupt pixel changes on a slow pan in Neural Radiance (`upscaler_pan_stability`, four views):

| Upscaler | 1280 × 720 | 1024 × 576 | 640 × 360 | 384 × 216 |
| --- | --- | --- | --- | --- |
| Learned | 34,397 | 31,045 | 16,468 | 15,742 |
| Bilinear | 93,821 | 86,538 | 58,497 | 56,404 |
| MetalFX | 231,127 | 180,865 | 103,097 | 83,668 |

Native 1080p has 134,314 abrupt changes on the same pan. The test counts only the top half of the frame, where no first-person mesh is.

GPU time per frame on an idle M2 Max, the lowest median of three `neu_bench` runs in random order:

| Tier | Neural Radiance, MetalFX | learned | Neural Shading, MetalFX | learned |
| --- | --- | --- | --- | --- |
| High | 3.46 ms | 3.44 ms | 3.93 ms | 4.08 ms |
| Medium | 2.52 ms | 2.53 ms | 2.93 ms | 2.94 ms |
| Low | 1.54 ms | 1.61 ms | 1.69 ms | 1.76 ms |
| Minimum | | 1.15 ms | | 1.30 ms |

The [weapon and robot lighting](../research/arena/train_gear_light.py) and [robot shadow](../research/arena/train_caster.py) networks are part of these frames. The pass that fills the shadow tiles has to finish before the world starts.

Run alone, it takes 0.29 ms at 3/2, 0.23 ms at 15/8, 0.24 ms at 3× and 0.24 ms at 5× (`upscaler_cost`). High and Medium keep MetalFX by default because the network is not faster there.

The weapon layer was measured while training jobs shared the GPU, so frames took 3 to 5 times their idle time. Compare within a row only. The values are medians of five interleaved rounds (four for High), with the weapon in the small frame → in the weapon layer. High has no layer and draws the same pixels both times, so its row shows the error of the measurement:

| Plan | Neural Radiance | Neural Shading |
| --- | --- | --- |
| High | 14.51 → 14.83 ms | 14.25 → 14.74 ms |
| Low, learned | 7.17 → 7.92 ms | 7.79 → 8.53 ms |
| Low, bilinear | 6.02 → 6.91 ms | |
| Minimum, learned | 5.13 → 6.60 ms | 5.70 → 7.03 ms |
| Minimum, bilinear | 4.50 → 5.67 ms | |

Measured round by round, the layer adds 13 to 16% to a Low frame and 21 to 27% to a Minimum frame. In the same frames the weapon pass alone took 0.7 to 0.9 ms, about a tenth of the frame, and `frameWeapon` 0.24 ms (`weapon_layer_cost`). The world-only plan (`:world`) is cheaper than the layer, in rounds of its own:
- Low, Neural Radiance: 8.60 against 8.96 ms;
- Low, Neural Shading: 7.64 against 8.67 ms;
- Minimum, Neural Radiance: 6.77 against 7.77 ms.

On the M2 Max a world-only Low is therefore cheaper, and sharper at the weapon (37.4 against 35.2 dB in Neural Shading). Low draws the whole frame small all the same: that scores up to 0.3 dB higher over the frame and does not need MetalFX.

Limitations:
- The weapon layer is a fixed 1080p cost on the weakest tiers: 16 bytes per output pixel to resolve and blend it, plus the weapon's pixels at 4× MSAA (16% of the screen on average, 35% at most).
- Robots, debris, impacts and the gun smoke stay at the tier's extent, so a robot's edges and the smoke are softer than the weapon.
- `capture_super_resolution_data` saves small frames without the weapon, while the native targets have it. It also saves a mask of the weapon's pixels, and `temporal_upscale.py` leaves them out of the loss and the score.
- Training captures need High. Calls that produce training data return an error at lower tiers.
- Blur and filter radii are in world pixels, so they cover twice the screen area at Low.

## Frame generation

`struct neu_generator` (NEUI, `fgInterpolate`) builds the frame halfway between two real frames. It samples both frames halfway along the motion, and a 5 → 8 → 1 network chooses the blend per pixel (48 multiply-adds and about 10 bytes per pixel). Measurement: the Low tier with the learned upscaler, a frame generated from ticks two apart, scored against the real middle tick (`frame_generation_quality`). The table was measured before the arena's light was path traced; with it, a generated frame scores 23.2 dB in Neural Shading and 22.4 dB in Neural Radiance:

| Neural Shading | PSNR | Weapon corner | Weapon drawn small |
| --- | --- | --- | --- |
| generated | 22.7 dB | 19.1 dB | 24.5 (21.9) dB |
| warped average | 22.9 dB | 19.3 dB | 24.4 (21.7) dB |
| 50/50 blend | 21.5 dB | 21.6 dB | 21.7 (22.0) dB |
| previous frame shown again | 19.6 dB | 19.7 dB | 19.7 (20.0) dB |

Generated frames are far below real frames (32.8 dB), and meshes have no motion vectors. The weapon is in a layer of its own and the motion under it is the world's, so generation moves the weapon with the world. That costs 1.8 dB over the frame and 2.8 dB at the weapon against a weapon drawn small. Generating from the frame before `frameWeapon` and laying the newest weapon layer over the result would avoid this; it is not built. Generation also delays every real frame by half a frame interval. Generation is therefore not in the ladder and not wired into the player.

## Player flags

Metal, Vulkan, WebGPU and WebGL2 adapt the world resolution during capped matches. The selected tier sets the upper limit. For example, Low can step from 640 × 360 to 512 × 288 and 384 × 216. The smallest step is at least half the selected width and at least 384 pixels wide. The renderer reconstructs the world at the selected size and resets history on each change. The texture assets, mip chains, weapon and HUD keep their original resolution. Fine detail in the world can look softer while the smaller image is active.

- `--tier minimum|low|medium|high` selects the tier. Mobile browsers start on Low. Other players default to High.
- `--upscaler bilinear|platform|learned` overrides the tier’s upscaler. Without weights, `learned` falls back to the platform upscaler with a message.
- `--frame-budget <ms>` sets the GPU target at 60 FPS. The default is 12.5 ms, leaving about 4.2 ms of the refresh interval for other work. Adaptive world rendering doubles this budget at 30 FPS.
- `--fixed-resolution` pins the world to the selected tier. Use it for pixel comparisons.
- `--governor` opts into switching whole tiers on a worker thread where supported. It replaces adaptive world rendering and cannot be combined with `--fixed-resolution`. The player ignores samples during the load and starts a fresh window when the new renderer takes over.

The controller evaluates 16 samples at a time. A window with a median above budget can drop several steps. Repeated smaller overruns cost one step after three windows. Four consecutive windows with enough predicted headroom restore one step. Pausing, opening the layer inspector or changing mode resets the live world samples. Uncapped play uses the selected resolution.

Without GPU timestamps, the player counts intervals longer than 1.5 refresh periods and tries a higher resolution after five seconds of steady play. Pending WebGL2 queries and disjoint samples are skipped.

`neu_bench frame.<mode>@high`, `@medium`, `@low` and `@minimum` measure the tiers. A further `:bilinear`, `:platform` or `:learned` picks the upscaler. `:world` draws only the world small, upscaled by MetalFX, and all meshes at 1080p, at any tier.
