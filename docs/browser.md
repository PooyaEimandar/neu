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

`build/release/site` is all that a web server needs, about 123 MB for both renderers. A normal launch downloads only the selected renderer and its models, about 77 MB for WebGPU or 67 MB for WebGL2.

At first configuration, CMake looks for [trained models](play.md) in `$NEU_LOCAL/arena`, then `local/arena`, then the bundled `assets/arena/browser` if neither local location is configured. Specify `-DNEU_BROWSER_MODELS="$PWD/assets/arena/browser"` to use the bundled models even if a training run is incomplete. `-DNEU_BROWSER_SITE=<folder>` puts the page elsewhere. Browsers offer WebGPU only to pages from `https://` or from `localhost`.

Use the [material network, map network and Neural Radiance field](training.md#models) for the current arena. The packer skips incompatible fields just as the desktop player does. If the bot policy is missing, the game uses scripted bots. The learned upscaler is optional.

## Virtual controller

The browser menu has a **Virtual controller** switch before a round and when paused. It defaults to on for phones and tablets and off for other devices. With the controller on, choose a layout. Your browser remembers both settings when local storage is available.

- **Right-handed** (default) puts movement on the left and aiming and all buttons on the right.
- **Left-handed** puts movement on the right and aiming and all buttons on the left.

Drag anywhere on the movement half and lift to stop. Drag on the aiming half to look around. Each finger keeps its role across the middle of the screen. Hold the bullet button to fire and slide it to keep aiming.

Tap the crouching figure beside Fire to toggle crouch. The crosshair toggles zoom and the circular arrow reloads. Pause opens the menu. The gates switch automatically.

The game fills the mobile browser viewport even with the controller off. It scales the 16:9 image uniformly around the crosshair, cropping the top and bottom on wider screens or the sides on narrower ones. Landscape keeps more of the arena in view. The HUD and controls stay inside the safe area. Rotating the device keeps the same rendering resolution.

Mobile browsers start at **30 FPS** on the **Low** tier (up to 640 × 360 world rendering). The simulation still runs at 60 Hz. WebGL2 skips full-resolution multisampling on mobile to save GPU memory. Use the FPS menu or override the defaults in the URL, for example `?fps=60&--tier&medium`. Changing the controller switch leaves those settings alone.

Both browser backends [adapt the world resolution](scaling.md#player-flags) during play. Texture assets and the HUD stay unchanged. Use `?fps=60&--tier&low&--fixed-resolution` for a fixed 640 × 360 world, or add `&--frame-budget&12.5` to a normal launch URL to set the 60 FPS GPU target.

## GitHub Pages

[CI](../.github/workflows/ci.yml) tests Metal and Dawn WebGPU on macOS, and native Vulkan and Dawn WebGPU on Linux. It also builds both browser renderers, validates the WebAssembly modules and tests the game in Chrome. Pull requests run CI without publishing.

After a successful push build on `main`, [CD](../.github/workflows/cd.yml) deploys the browser game to [nightly](https://pooya.ai/neu/nightly/). Before deploying nightly or tagging stable, CD checks that all four native renderer tests passed for the exact commit in the CI run that built nightly. Native executables stay out of the Pages site.

The loading screen and menu show the version as `vYYYY.MM.DD.S`. The month and day use two digits. `S` counts whole seconds since midnight UTC without leading zeros. For example, `v2026.08.24.28696` means 07:58:16 UTC.

Each merge to `main` uses the merge commit’s UTC time. If that time is equal to or earlier than the previous version on `main`, the version advances by one second. Rebuilding the same commit keeps its version. CI and CD read the full first-parent history to apply this rule.

Local builds follow Git when you pull and rebuild. Source archives use configuration time. To pin a version, pass `-DNEU_VERSION=v2026.08.24.28696` to CMake. Clear the override with `-U NEU_VERSION`.

### Publish a release

1. Wait for CI and CD on `main` to pass. Check [nightly’s version and commit](https://pooya.ai/neu/nightly/version.json) and play a round.
2. Open [Actions → CD](https://github.com/PooyaEimandar/neu/actions/workflows/cd.yml), click **Run workflow**, select **main** and click **Run workflow** again.
3. CD checks that nightly matches the selected commit, creates its version tag and copies the tested game to [stable](https://pooya.ai/neu/). After both public URLs pass verification, CD publishes a [GitHub Release](https://github.com/PooyaEimandar/neu/releases) with generated notes for that tag.

CD queues deployments. As soon as Pages accepts a site, CD saves it on `neu-pages`, then checks the public loading pages and version manifests. If only that check fails, the new build is already live and the next nightly keeps it. Each nightly keeps the current stable build. Before the first release the root links to nightly. If a deployment fails, rerun it from Actions. A retry can reuse a tag only for the same commit. Pushing a tag by hand does not start CD.

`neu-pages` holds one commit with the current site. CD replaces it on every deployment so that clones do not download earlier builds. To return to an older release, build it from its tag.

**Repository setup.** Select **Settings → Pages → GitHub Actions** and allow `main` in the `github-pages` environment. Allow the deployment workflow to write the generated `neu-pages` branch and create `v*` tags. Restrict other writes to trusted maintainers.

To rehearse locally, run `python3 tests/tools/test_cd.py build/release/site` after building the game. It uses Ruby’s YAML parser and `jq`, runs the shell steps with a temporary Git remote, checks the combined site over loopback and simulates the GitHub CLI. It requires no GitHub credentials.

**Model files.** The workflow uses the eight exported runtime files under `assets/arena/browser/`. They include the trained material, map, bot policy, four upscalers and a packed lighting field. To update the lighting field, run `build/release/bin/pack_field local/arena/frontline-volume-10/world.neuv assets/arena/browser/frontline-volume-10/world.neup`. Update the other exported files in their corresponding subdirectories. Keep one copy per model, using the current or [legacy filename](training.md#models). The browser downloads these weights as `models.data`. Anyone who can play can download them. Training datasets, checkpoints, logs and the rest of `local/` stay off the site.

## Startup and download size

The Frontline title animates while the program and models load. It stays visible until the first refresh after the GPU completes a frame. Reduced motion keeps the title still. If the game fails to start or stops unexpectedly, the page shows a short reload message. Technical details go to the browser console. Unrelated browser errors leave the game running.

Once the capability check succeeds, the page starts fetching the selected WebAssembly module and both loader scripts together. The model loader starts the shared 21.12 MB model download. With the bundled models, the WebGPU module is about 55.91 MB and the WebGL2 module is 45.64 MB. These sizes are before HTTP compression.

Servers that support Brotli can also compress the modules. Serve them with `Content-Encoding: br` and `Content-Type: application/wasm` and keep the original for clients that need it.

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

WebGL2 Neural Radiance uses the same trained surface codes and 8 → 24 → 24 → 3 decoder as WebGPU. The exporter pads the three RGB outputs to four lanes for the GPU. The vertex shader selects the chart for each visible face, including overhead signs, service lines and gantries. The fragment shader filters the codes and evaluates the network using the view angle, distance, contact shadow and muzzle flash. With a transfer field, it also reads the shares of direct, surrounding and strip lighting. If the field or decoder cannot load, the game keeps Neural Shading and disables **2**.

The selected tier controls the arena resolution. WebGL2 draws the robots and weapon at 1920 × 1080. The shared CPU decoder expands the light and visibility grids once. In both neural modes, WebGL2 evaluates the NEUH lighting network for each rigid part using transform feedback. The mesh shader combines the results with the learned NEUG vertex responses. **No Neural** skips this network and uses the baked vertex responses alone.

Both backends use the same team poses, shot records, impact library and debris events. A broken lamp dims its diffuser and local spill. The first LCD hit freezes the picture and cracks the glass. The second cuts the picture and releases fragments. Turbine hits damage the fixed guard and load a ring of nine moving blades. Up to two of a case’s 48 pieces can break off before the final collapse. Their original launch times survive subsequent shots. All of these use simulation ticks, independent of the selected FPS.

One of a broken case’s 48 pieces can cause secondary damage. The simulation traces a heavy fastener against the gate and cover layout at launch. It follows a ballistic arc for up to 52 ticks (7.8 m horizontally). The first solid stops it. A lamp, LCD or case takes one hit when it lands, unless that case has already broken. A weakened case can collapse and launch its own fastener. Each case can launch only once per round.

The shared GNN predicts the fracture response at each hit. The simulation determines the contact and its tick. The client replays these from the ordered shot log, using the gate flag on case hits for the launch layout. Each renderer reads the endpoint and duration from spare bytes in the existing debris event, so the fragment, reflection and shadow follow the same path.

A cabinet lamp can release a clip that strikes the screen beneath it. The simulation schedules the contact 27 ticks ahead and processes it before shots on the same tick. A replay derives it from the lamp hit. The clip takes one of the lamp’s existing fragment slots.

Armour dents use four contacts in each robot part’s local coordinates. Vertex shaders apply the deepest overlapping displacement and adjust the normal before transforming the part. Both neural modes use a separate network for impact particle speed. Switching modes leaves the damage history intact.

### Bounced light after destruction

The light grid was trained without the six removable cases. Metal, Vulkan, WebGPU and WebGL2 use a [small MLP](training.md#bounced-light-and-contact-shadows) near each visible case. It reads projected area and distances to the edges of the dominant face. Between 1 and 1.5 m, its estimate blends into a projected solid angle approximation that fades out at 3 m. A detached panel on a face visible to the probe reduces that case’s estimated blockage by 8%, up to 16%.

The two central cases can affect the same probe through the open gate. They block different directions, so the renderer adds their contributions and caps the total loss at 40%. The closed gate shields the far case. Each change starts from the original grid. This approximates changes in diffuse light without training every combination of broken objects.

The surface field was baked with intact cases and a second pass for the surfaces they covered. Around a new opening, the renderer increases only the contribution from surrounding ceiling banks that still have power. Direct lighting and strip outages keep their own visibility tests. This is a local approximation and does not retrace the room or require new training data.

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

WebGL2 finds the first visible ground pixel in each 2 × 2 block. The vertex shader bends its reflection ray using the two paving samples and intersects it with the same solids used to draw the room. The floor combines only valid reflected samples. In Neural Radiance a four-unit network estimates the fraction of this light returned by the coating, using the floor finish and view angle. The room, robot and debris shaders use the same weights. Robots and broken parts share the same lighting and reflection shaders at 1920 × 1080. The floor mask, obstructions, material roughness and viewing angle determine where their reflections appear and how bright they are. The equipment shader uses distance from the reflection cube to correct highlights on polished surfaces.

The weapon and visible robots share WebGPU's shadow projections and visibility tests. Four filtered depth comparisons soften the shadows between parts. Walls and cover clip the standing shadow atlas. A fallen robot and its dropped rifle cast into the same depth tile. A small network filters two rings of six samples with six extra depth comparisons to distinguish raised limbs from floor contact. The shadow fades near the edge of the tile, so a rifle knocked beyond it loses that shadow. A separate network estimates contact darkening under debris from each fragment’s footprint and height.

The renderer resolves straight edges, diagonal coverage and contact shadows at the selected world resolution. The contact filter compares ray distances in eight directions at three radii. Quarter-resolution highlights pass through the same two bloom kernels as WebGPU. With multisampled half-float support the scene and meshes blend in linear HDR before one tone curve. Otherwise the browser composites the meshes directly. The shader uses square-root encoded RGBA8 buffers when floating-point color attachments are unavailable.

WebGL2 rasterizes the room and approximates lamp visibility. Differences from WebGPU can still occur at geometry edges, on devices using RGBA8 and when WebGPU uses its optional learned upscaler.

The **GPU** counter uses `EXT_disjoint_timer_query_webgl2` to measure the WebGL2 draw in milliseconds. The renderer reads completed queries asynchronously and drops samples after a GPU clock change. A dash means no valid result is available, including when the browser disables the extension. FPS uses frame submission intervals. The first submission is logged separately.

### Frame pacing

Use **Options → FPS** in WebGPU or WebGL2 to switch between **30** and **60** before a match or after pausing. Browser **V-Sync** stays **On - Locked**. Native players also offer **No Sync** and a separate V-Sync toggle. The URL sets the initial choice. The default is 30 on mobile and 60 elsewhere. Input, NPCs, recoil and simulation still advance at 60 Hz. The rate is a target and varies with the GPU, browser and load. Try [the medium tier](http://localhost:8000/?gpu=webgl2&fps=30&--tier&medium) to change resolution. A repeatable 3v3 run prints ticks, frames and average FPS in the console.

```sh
python3 tools/browser.py --gpu webgl2 --fps 30 -- --neural-radiance --team-soak
```

Both renderers were tested in Chrome and macOS WebKit. WebGPU fragment shaders return 32-bit float colors to avoid a WebKit pipeline creation failure while retaining half precision inside the shaders.

## What is different

| On the desktop | In the page |
| --- | --- |
| `--host`, `--join` | An error: a browser has no UDP |
| `--governor` | An error, as on [NeuPlayerWebGPU](webgpu.md#the-app) |
| WASD and mouse | The [virtual controller](#virtual-controller) lets you move and aim with two thumbs. It leaves the mouse unlocked. |
| Mouse aim | Click to play or resume and lock the mouse. **Esc** releases it. If capture fails, the next gameplay click retries once. After two failures, aim inside the game and hold **Shift** to reposition the cursor without turning. Resuming gives you two fresh attempts. |
| **Esc** opens the menu | With mouse capture, the browser releases the mouse and the game opens the menu. With a free cursor, the game handles **Esc** directly. |
| **Command** with F, M or W | The browser's own keys. **Command** also lets go of every key you hold, because browsers on macOS do not report a key that is released while it is down |
| ASTC textures | The [lossless ones](assets.md), a half or a quarter as wide, because few desktop GPUs besides Apple's read ASTC. Surfaces are softer from close up |
| Several threads load the models | One does |

Combine the GPU selection with [launch options](play.md) using `&`, as in `http://localhost:8000/?gpu=webgl2&--tier&low`. The page consumes `gpu` and `fps` and forwards the remaining arguments in order. Both renderers default to Neural Radiance unless you select a different mode with `--neural-shading` or `--no-neural`. Changing the quality tier keeps that choice. The FPS option applies to both renderers and survives an automatic fallback. The FPS menu selection lasts until the page reloads.

A hidden page rests, for browsers do not wake those. The match stops where it was.

## How it is built

Two builds read `apps/app_browser/CMakeLists.txt`. The one for macOS has the target. It writes the shaders and runs the second build in `build/release/browser` with `EMSCRIPTEN` set. After compilation, `pack_field` packs the newest valid field and Emscripten bundles the selected models. The WebGPU pair is `neu.js` and `neu.wasm`. WebGL2 uses `neu_gl.js` and `neu_gl.wasm`. Both load the same `models.js` and `models.data` package. The two URLs share a hash of both files so the browser refreshes the loader and data together when either changes.

| File in `apps/app_browser` | Contents |
| --- | --- |
| `app.c` | The window, the keys, the mouse and the clock of `app.h`, from the events of the page in place of SDL's |
| `display.c` | The canvas. `apps/app_webgpu/painter.c` draws on it, as on the layer of NeuPlayerWebGPU |
| `webgl/run.c`, `webgl/render.c` and `webgl/relight.c` | WebGL2 frame loop and renderer, with the GLSL programs in `shaders/webgl` |
| `view.js` | The views of the overlay (`apps/player/view.h`), as elements of the page |
| `controller.js`, `controller.css` | Touch controls, device defaults and menu layout. The build embeds both files in the page. |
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
python3 tests/tools/test_browser.py build/release/site --hosted  # Allow automatic fallback on virtual GPUs
python3 tools/browser.py --gpu webgl2 -- --team-soak
python3 tools/browser.py --gpu webgpu -- --neural-radiance --team-soak
python3 tools/browser.py --picture build/last.png -- --no-neural --team-soak
```

The browser checks exercise both GPU selections, automatic fallback, menu pacing and player controls. Chrome emulates phone screens in both orientations and tests simultaneous movement, aiming and firing. The hosted run requires WebGL2 and also checks forced WebGPU when the browser reports the required features.

The WebGL2 damage checks fire through the mouse input path and read the arena before and after tone mapping. They check the memory and temporal toggles, filter execution during movement, the loss of illumination and preservation of the wall pattern when a lamp breaks, two hits on one LCD, the local change in bounced light beside a partially stripped and then shattered case and the unchanged light at a second case, a stalled turbine next to a running one, grille damage and debris after a direct hub hit, an overhead lamp, the reflected fighter and its transition to a fallen shadow. A separate check disables floating-point color attachments. The low tier uses a 640 × 360 world target and a 1920 × 1080 drawing buffer.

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
