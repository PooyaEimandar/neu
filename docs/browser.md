# The browser

The `app_browser` target builds Frontline for WebGPU and WebGL2 with [Emscripten](https://emscripten.org). Both versions share the C game simulation, controls, HUD, bot policy and animated weapon and fighter assets. Press **P** during a match to freeze or resume the NPCs.

| URL | Startup behavior |
| --- | --- |
| [Default](http://localhost:8000/) or [`?gpu=auto`](http://localhost:8000/?gpu=auto) | Try WebGPU first. Use WebGL2 if WebGPU or a required feature is unavailable. |
| [`?gpu=webgpu`](http://localhost:8000/?gpu=webgpu) | Require WebGPU and report an error if it cannot start. |
| [`?gpu=webgl2`](http://localhost:8000/?gpu=webgl2) | Start directly with WebGL2 and Neural Radiance. |
| [`?gpu=webgl2&fps=30`](http://localhost:8000/?gpu=webgl2&fps=30) | Target 30 rendered frames per second with a 60 Hz simulation. |

```sh
brew install emscripten
cmake --preset release -DNEU_BUILD_BROWSER=ON
cmake --build --preset release --target app_browser   # writes build/release/site
python3 tools/browser.py --serve 8000                 # then open http://localhost:8000/
```

The option includes [`NEU_BUILD_WEBGPU`](webgpu.md), and needs what that needs besides Emscripten: macOS, whose build writes the shaders in WGSL. The page can run on other systems that meet the requirements below.

`build/release/site` is all that a web server needs, about 123 MB for both renderers. A normal launch downloads only the selected renderer and its models, about 77 MB for WebGPU or 67 MB for WebGL2. At first configuration, CMake looks for [trained models](play.md) in `$NEU_LOCAL/arena`, then `local/arena`, then the bundled `assets/arena/browser` if neither local location is configured. Specify `-DNEU_BROWSER_MODELS="$PWD/assets/arena/browser"` to use the bundled models even if a training run is incomplete. `-DNEU_BROWSER_SITE=<folder>` puts the page elsewhere. Browsers offer WebGPU only to pages from `https://` or from `localhost`.

Use the [material network, map network and Neural Radiance field](training.md#models) for the current arena. The packer skips incompatible fields just as the desktop player does. If the bot policy is missing, the game uses scripted bots. The learned upscaler is optional.

## GitHub Pages

The [Pages workflow](../.github/workflows/pages.yml) builds both browser renderers on macOS, runs the simulation and player checks, validates the Wasm modules and assembles a single site. The loading screen and the menu show the same version. Each deployed channel has a `version.json` with the source commit, version and workflow run number.

| Address | Updates when | Version |
| --- | --- | --- |
| [Stable](https://PooyaEimandar.github.io/neu/) | A valid release tag builds and deploys successfully | The exact tag, for example `v2026.08.24.28696` |
| [Nightly](https://PooyaEimandar.github.io/neu/nightly/) | A push to `main` builds and deploys successfully | The commit timestamp in UTC |

Versions use `vYYYY.MM.DD.S` with a two-digit month and day. `S` is the number of whole seconds since midnight UTC, from 0 to 86399 without leading zeros. The example above represents 07:58:16 UTC. Run `cmake -P cmake/Version.cmake` to print a tag for the current time. Without an override, local builds use the UTC time at configuration. Pass `-DNEU_VERSION=v2026.08.24.28696` to reproduce a release label or `-U NEU_VERSION` to clear the override.

**One-time setup.** The repository must support [Pages with GitHub Actions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages). In **Settings → Pages**, select **GitHub Actions** as the source. Allow `main` and release tags matching `v*` in the `github-pages` environment. Limit tag creation to trusted release maintainers. The workflow needs permission to write the generated `neu-pages` branch. Keep that branch separate from development.

### Publish a release

From a clean `main` branch, save the commit you want to release and push it to nightly.

```sh
commit=$(git rev-parse HEAD)
git push origin main
```

Wait for the [workflow](https://github.com/PooyaEimandar/neu/actions/workflows/pages.yml) to succeed. Check that [nightly’s commit](https://PooyaEimandar.github.io/neu/nightly/version.json) matches `$commit` and play a round. In the same shell, tag that exact commit for stable.

```sh
version=$(SOURCE_DATE_EPOCH=$(git show -s --format=%ct "$commit") cmake -P cmake/Version.cmake)
git tag -a "$version" "$commit" -m "Frontline $version"
git push origin "refs/tags/$version"
```

Check [stable’s version](https://PooyaEimandar.github.io/neu/version.json) after the second deployment. To add a [GitHub Release](https://cli.github.com/manual/gh_release_create) with release notes, run `gh release create "$version" --verify-tag --title "Frontline $version" --generate-notes`.

Before the first stable release the root links to nightly. The workflow queues both channels together and copies the other channel from `neu-pages`. It saves the combined snapshot there after Pages reports success. If saving fails, rerun that deployment before publishing the next update. An older workflow run cannot overwrite a more recent run of the same channel.

**Model files.** The workflow uses the eight exported runtime files under `assets/arena/browser/`. They include the trained material, map, bot policy, four upscalers and a packed lighting field. To update the lighting field, run `build/release/bin/pack_field local/arena/frontline-volume-10/world.neuv assets/arena/browser/frontline-volume-10/world.neup`. Update the other exported files in their corresponding subdirectories. Keep one copy per model, using the current or [legacy filename](training.md#models). The browser downloads these weights as `models.data`. Anyone who can play can download them. Training datasets, checkpoints, logs and the rest of `local/` stay off the site.

## Startup and download size

The Frontline title animates while the program and models load. It stays visible until the first refresh after the GPU completes a frame. Reduced motion keeps the title still. If the game fails to start or stops unexpectedly, the page shows a short reload message. Technical details go to the browser console. Unrelated browser errors leave the game running.

A WebGPU release build with the codebook field has a 55.67 MB WebAssembly module and 21.12 MB of models. The module contains 0.60 MB of executable code. Four embedded texture packs take 35.63 MB, the meshes take 5.15 MB and the light grid takes 4.34 MB. Sizes vary with the build and models.

For a smaller transfer, serve a Brotli-compressed variant of `neu.wasm` with `Content-Encoding: br` and `Content-Type: application/wasm`. Keep an uncompressed variant for clients that need it. At quality 5 the module transfers in 40.95 MB. The packed models shrink by only 0.35 MB.

The biggest opportunity to shrink the module itself is to move the texture packs into cacheable assets. Splitting them out alone leaves the same total download. A smaller browser texture set or deferring the highest mip levels would also reduce initial traffic.

## What it needs

The page checks capabilities before downloading either game. WebGPU also needs the following features.

| Needed | Why |
| --- | --- |
| WebGPU and an adapter | The GPU runs compute and render passes |
| 16-bit floats in shaders (`shader-f16`) | The networks and the light field are stored in them |
| WebAssembly that can be suspended (JSPI) | The frame loop waits for the GPU and for the screen, and the browser has to go on meanwhile |

If WebGPU fails during startup after acquiring the canvas, auto mode retries WebGL2 once on a fresh page with the same URL. It also retries when WebGPU fails to present a first frame within 15 seconds of visible runtime after the downloads finish. A failure after the first frame does not switch a running match. The active backend appears in the tab title and in `document.body.dataset.gpu`.

WebGL2 needs WebAssembly and a WebGL2 context. It runs directly from the browser's refresh callback without JSPI. At load time, a GLSL fragment shader evaluates the trained NEUL material network on a 16 × 16 × 16 grid for each of eight materials. During play, the renderer interpolates this table for the local fill, diffuse and specular light. It rasterizes the arena from the simulation's collision geometry and draws the original meshes with their animation and damage state. **0** toggles neural rendering, **1** selects Neural Shading and **2** selects Neural Radiance. **G** cycles through albedo, normals, roughness, occlusion, depth, specular highlights and lighting.

### Neural Radiance and destruction

WebGL2 Neural Radiance uses the same trained surface codes and 8 → 24 → 24 → 4 decoder as WebGPU. The vertex shader selects the chart for each visible face, including overhead signs, service lines and gantries. The fragment shader filters the codes and evaluates the network using the view angle, distance, contact shadow and muzzle flash. With a transfer field, it also reads the shares of direct, surrounding and strip lighting. If the field or decoder cannot load, the game keeps Neural Shading and disables **2**.

The selected tier controls the arena resolution. WebGL2 draws the robots and weapon at 1920 × 1080. The shared CPU decoder expands the light and visibility grids once. WebGL2 evaluates the trained NEUH lighting network for each rigid part using transform feedback. The mesh shader combines the results with the learned NEUG vertex responses.

Both backends use the same team poses, shot records, impact library and debris events. A broken lamp dims its diffuser and local spill. The first LCD hit freezes the picture and cracks the glass. The second cuts the picture and releases fragments. Turbine hits damage the fixed guard and moving blades. Cases break into 48 pieces. All of these use simulation ticks, independent of the selected FPS.

### Neural Radiance in WebGL2

The nearby surface pass uses the same **NEUM** weights and folded output taps as the WebGPU wall pass. It samples the scanned materials, the concrete and finish maps baked at load, and light transferred to each face. The projected footprint of the pixel sets the transition to the stored field, including on wall ends, corner guards and around lamps. The four coolant faces and the turbine housings keep their material scans at every distance. Color and normal maps select mip levels independently, with up to 4× anisotropic filtering where supported. Signs keep their outlines at a distance. The ground uses the floor scan, active ceiling banks, and the **NEUC** standing fighter shadow atlas.

The two backends enumerate the same wall lamps. WebGL2 builds a list of six nearby lenses for each cell and surface orientation. Circuit changes affect the light transferred to the room, the nearby highlights, and the bounced light sampled by the gear, impacts and debris. The renderer recomputes the affected slices of the light grid when a strip breaks or cover changes. Ceiling banks use the live circuit mask.

| HUD | Active filters |
| --- | --- |
| GL NRM | Temporal filter and scene memory, the default |
| GL NRT | Temporal filter |
| GL NR | Spatial only |

**H** toggles memory and **Y** toggles temporal filtering. The launch flags `--no-memory` and `--spatial-only` also apply. The **NEUT** and **NEUR** passes use the shared camera, damage and view history logic. With half-float color support, WebGL2 keeps the room, reflections and active temporal history in linear RGBA16F. Alpha identifies the surface and a separate texture stores depth. The renderer packs remembered views into RGBA8 as needed to limit memory use. It adds the weapon, characters and impact effects after filtering the world.

### Reflections, shadows and filtering

WebGL2 finds the first visible ground pixel in each 2 × 2 block. The vertex shader bends its reflection ray using the two paving samples and intersects it with the same solids used to draw the room. The floor combines only valid reflected samples. Robots and broken parts share the same lighting and reflection shaders at 1920 × 1080. The floor mask, obstructions, material roughness and viewing angle determine where their reflections appear and how bright they are. The equipment shader uses distance from the reflection cube to correct highlights on polished surfaces.

The weapon and visible robots share WebGPU's shadow projections and visibility tests. Four filtered depth comparisons soften the shadows between parts. Walls and cover clip the standing shadow atlas. A fallen robot casts its posed mesh into a separate depth tile, filtered with six taps.

The renderer resolves straight edges, diagonal coverage and contact shadows at the selected world resolution. The contact filter compares ray distances in eight directions at three radii. Quarter-resolution highlights pass through the same two bloom kernels as WebGPU. With multisampled half-float support the scene and meshes blend in linear HDR before one tone curve. Otherwise the browser composites the meshes directly. The shader uses square-root encoded RGBA8 buffers when floating-point color attachments are unavailable.

WebGL2 rasterizes the room and approximates lamp visibility. Differences from WebGPU can still occur at geometry edges, on devices using RGBA8 and when WebGPU uses its optional learned upscaler.

The **GPU** counter uses `EXT_disjoint_timer_query_webgl2` to measure the WebGL2 draw in milliseconds. The renderer reads completed queries asynchronously and drops samples after a GPU clock change. A dash means no valid result is available, including when the browser disables the extension. FPS uses frame submission intervals. The first submission is logged separately.

### Frame pacing

Use **Options → FPS** in WebGPU or WebGL2 to switch between **30** and **60** before a match or after pressing **Esc**. Browser **V-Sync** stays **On - Locked**. Native players also offer **No Sync** and a separate V-Sync toggle. The URL sets the initial choice. Use `fps=30` to reduce rendering work or `fps=60` for the default. Input, NPCs, recoil and simulation still advance at 60 Hz. The rate is a target and varies with the GPU, browser and load. For lower resolution try [the medium tier](http://localhost:8000/?gpu=webgl2&fps=30&--tier&medium). A repeatable 3v3 run prints ticks, frames and average FPS in the console.

```sh
python3 tools/browser.py --gpu webgl2 --fps 30 -- --neural-radiance --team-soak
```

Both renderers were tested in Chrome and macOS WebKit. WebGPU fragment shaders return 32-bit float colors to avoid a WebKit pipeline creation failure while retaining half precision inside the shaders.

## What is different

| On the desktop | In the page |
| --- | --- |
| `--host`, `--join` | An error: a browser has no UDP |
| `--governor` | An error, as on [NeuPlayerWebGPU](webgpu.md#the-app) |
| Mouse aim | Click to play or resume and lock the mouse. **Esc** releases it. If capture fails, the next gameplay click retries once. After two failures, aim inside the game and hold **Shift** to reposition the cursor without turning. Resuming gives you two fresh attempts. |
| **Esc** opens the menu | With mouse capture, the browser releases the mouse and the game opens the menu. With a free cursor, the game handles **Esc** directly. |
| **Command** with F, M or W | The browser's own keys. **Command** also lets go of every key you hold, because browsers on macOS do not report a key that is released while it is down |
| ASTC textures | The [lossless ones](assets.md), a half or a quarter as wide, because few desktop GPUs besides Apple's read ASTC. Surfaces are softer from close up |
| Several threads load the models | One does |

Combine the GPU selection with [launch options](play.md) using `&`, as in `http://localhost:8000/?gpu=webgl2&--tier&low`. The page consumes `gpu` and `fps` and forwards the remaining arguments in order. Both renderers start in Neural Radiance with no player flags. The FPS option applies to both renderers and survives an automatic fallback. The menu selection lasts until the page reloads.

A hidden page rests, for browsers do not wake those. The match stops where it was.

## How it is built

Two builds read `apps/app_browser/CMakeLists.txt`. The one for macOS has the target. It writes the shaders and runs the second build in `build/release/browser` with `EMSCRIPTEN` set. After compilation, `pack_field` packs the newest valid field and Emscripten bundles the selected models. The WebGPU pair is `neu.js` and `neu.wasm`. WebGL2 uses `neu_gl.js` and `neu_gl.wasm`. Both load the same `models.js` and `models.data` package.

| File in `apps/app_browser` | Contents |
| --- | --- |
| `app.c` | The window, the keys, the mouse and the clock of `app.h`, from the events of the page in place of SDL's |
| `display.c` | The canvas. `apps/app_webgpu/painter.c` draws on it, as on the layer of NeuPlayerWebGPU |
| `webgl/run.c`, `webgl/render.c` and `webgl/relight.c` | WebGL2 frame loop and renderer, with the GLSL programs in `shaders/webgl` |
| `view.js` | The views of the overlay (`apps/player/view.h`), as elements of the page |
| `index.html.in` | The page: the check, the progress of the download, and what the game says when it ends |
| `models.cmake`, `site.cmake` | Gather the models, and put the page together |

`view.js` and the script of the page are all the JavaScript that is written by hand. Dawn's project makes the binding between `webgpu.h` and the browser, Emdawnwebgpu. CMake downloads it from the same release as the library for the Mac, so both have one header.

**WebGPU timing.** A page cannot wait for a chosen time. It wakes once for each refresh of the screen, so the loop takes one turn for each (`PLAYER_WAKES_WITH_SCREEN`). A tick that is due close to a refresh would come now before it and now after it, and one frame would show two ticks and the next none. `player_timing_follow_wakes()` moves the ticks to the middle between two refreshes and keeps them there.

**The time of a WebGPU frame.** No browser tells when a frame was shown. The page takes the first refresh after the GPU was done with it, which is the earliest that can have been. So the input delay in the counters leaves out what the browser and the system need after that.

**Checks.** A browser checks every call and every index. The desktop's release builds leave that out.

## Test it

`tools/browser.py` runs the page in a Chrome of its own, without a window and with an empty profile. It prints what the game says and returns the game's exit status. A missing browser feature or a failed download returns 1. The [scripted benchmarks](benchmarks.md#frame-pacing) work here too.

```sh
python3 tests/tools/test_browser.py build/release/site  # Chrome with both APIs
python3 tools/browser.py --gpu webgl2 -- --team-soak
python3 tools/browser.py --gpu webgpu -- --neural-radiance --team-soak
python3 tools/browser.py --picture build/last.png -- --no-neural --team-soak
```

The browser checks exercise both GPU selections, automatic fallback, menu pacing and player controls. The WebGL2 damage checks fire through the mouse input path and read the arena before and after tone mapping. They check the memory and temporal toggles, filter execution during movement, the loss of illumination and preservation of the wall pattern when a lamp breaks, two hits on one LCD, a shattered case, a stalled turbine next to a running one, grille damage and debris after a direct hub hit, an overhead lamp, the reflected fighter and its transition to a fallen shadow. A separate check disables floating-point color attachments. The low tier uses a 640 × 360 world target and a 1920 × 1080 drawing buffer.

Before the lighting update, a 3v3 match in Chrome 159 on an M2 Max produced these results over 2,400 frames at 1080p and 60 Hz.

| Options | GPU median | GPU p95 | Input to present, median |
| --- | --- | --- | --- |
| `--neural-radiance` | 6.0 ms | 7.7 ms | 15.6 ms |
| `--neural-shading` | 6.6 ms | 9.4 ms | 15.6 ms |
| `--no-neural` | 3.9 ms | 6.2 ms | 15.6 ms |
| `--neural-radiance --tier medium --upscaler learned` | 4.4 ms | 5.8 ms | 15.6 ms |
| `--neural-radiance --tier low` | 3.0 ms | 4.1 ms | 14.6 ms |

All of them showed every tick, with no interval over 16.8 ms. The run asks for that, and any other program that needs the GPU or holds up the browser can make it fail: of nine runs while other programs worked, one had many late frames and two had a single one. Repeat a run that fails before you look for the reason in the game.

The rules of the match give the same result as on the desktop. The preset `wasm` [builds the tests](build.md) of the portable libraries for WebAssembly, and Node runs them.
