# Repository layout

| Path | Contents |
| --- | --- |
| `src/neu/base` | Integer types, the kernel's small macros, errors, [ownership](c-style.md#this-projects-rules), memory for loading, vector types, half floats, asset packages, file I/O, embedded files |
| `src/neu/core` | The rules that are [proven](proofs.md): small functions in headers that the game and the prover both compile. `trig.h` is [tested instead](proofs.md#the-same-match-on-every-machine) |
| `src/neu/world` | The simulation: arenas, movement, shots, scripted and learned bots, 3v3 elimination |
| `src/neu/net` | The arena netcode: host, client, wire format and simulated links |
| `src/neu/render` | What a renderer draws from, on any GPU: the fighters' gait, falls and armor, the weapon's motion, the meshes, the small networks for their light and shadow, and the embedded assets |
| `src/neu/memory` | Readers of the learned spatial fields and the recalled-view index |
| `src/neu/scale` | Quality tiers and the frame-time governor |
| `src/neu/gpu` | What a renderer asks of a GPU: buffers, textures, pipelines, passes and dispatches, declared in `gpu.h`, the hold on its clock in `hold.h`, the list of kernels in `kernels.h`, and the texts of the shaders in `embedded.h`. See [The GPU layer](gpu.md) |
| `src/neu/gpu/metal` | The same on Metal, in Objective-C. `types.h` says what the handles are, `encode.h` holds the calls of a frame, and the rest creates what a session loads |
| `src/neu/gpu/vulkan` | Native Vulkan 1.3 device, resources, pipelines and command buffers. `tools/spirv` compiles the shaders at build time |
| `src/neu/gpu/webgpu` | The same on [WebGPU](webgpu.md), in C, through Google's Dawn. It is built with `NEU_BUILD_WEBGPU` only |
| `src/neu/renderer` | What draws a frame: the world, the weapon and the fighters, the learned upscaler and the inspector. It is C and calls `src/neu/gpu`, and [each backend compiles it](c-style.md): its folder `metal` builds `neu::renderer_metal`, `vulkan` builds `neu::renderer_vulkan`, and `webgpu` builds `neu::renderer_webgpu`. Only `viewmodel/trace.m`, the offline gear tracer, is Objective-C |
| `apps/player` | The macOS player (`NeuPlayer`). SDL3 opens the window and reads the input. `metal/display.m` presents through Metal, and `presents.c` lists the frames until they are shown. `hud.c` has the menu and the counters, made of the views in `view.h`, which `view.m` takes from AppKit. `appkit.m` asks AppKit for what SDL leaves out. `neu_player_app()` in its `CMakeLists.txt` declares an app and its bundle |
| `apps/app_vulkan` | [Linux players](build.md#vulkan-on-linux) for headless rendering (`neu_vulkan`) and the SDL desktop (`neu_player_vulkan`) |
| `apps/app_webgpu` | The same player on [WebGPU](webgpu.md#the-app) (`NeuPlayerWebGPU`): a call of `neu_player_app()`, `display.m`, which presents through Dawn, and `painter.c`, which draws the frame. It is built with `NEU_BUILD_WEBGPU` only |
| `apps/app_browser` | The same player [in a web page](browser.md), with the page in place of SDL and AppKit. It is built with `NEU_BUILD_BROWSER` only, by Emscripten |
| `shaders`, `assets` | Shaders and arena assets; embedded into the libraries at build time. `shaders/metal` is the one source of the shaders. `shaders/webgpu` has what [WebGPU](webgpu.md) needs beside it: two small WGSL files, the header that lets Clang read Metal, and `slots.json` |
| `tests` | One test executable per module: `neu_<module>_tests`; `neu_metal_tests` has those of the renderer and of `src/neu/gpu`, on Metal; the cases in `tests/gpu` run on every backend; `tests/webgpu` has the shaders in WGSL and `webgpu_compare`; the proofs in `tests/proof`; `tests/tools` tests `tools/same_code.py` |
| `examples` | Session, capture, export and packing tools, the bot trainer's match runner, and the route diagram |
| `bench` | CPU and GPU benchmarks (`neu_bench`), and `compare_backends.py` for the pictures of the two GPU backends |
| `research`, `tools` | [Training](training.md) (Python and MLX), Blender asset scripts, `tools/neu.py`, `tools/analyze.py`, `tools/prove.py`, `tools/same_code.py`, `tools/browser.py` and `tools/platforms.py`. `tools/wgsl.py` writes the WGSL, with the modules in `tools/metal_to_wgsl` |
| `cmake` | Compile options, dependencies, embedded files and test registration |

`examples/frontline.c` draws [the Frontline route diagram](frontline.svg) from the simulation's map, starts and routes, filling the template `examples/frontline.svg.in`. Regenerate it after changing the map:

```sh
cmake --build --preset release --target frontline
build/release/bin/frontline > docs/frontline.svg
```

A header and its source share a path: `src/neu/world/arena/battle.h` declares what `src/neu/world/arena/battle.c` defines, and the headers of its parts are in `src/neu/world/arena/battle`. The exceptions are `gpu.h` and `hold.h` in `src/neu/gpu`, and `apps/player/display.h`: the build picks one backend, and its folder holds what the header declares, so a call goes straight to it. Every name a header exports starts with `neu_` or `NEU_`, or with `player_` or `PLAYER_` in `apps/player`. A test case is named after its file: `tests/world/arena/battle_test.c` holds the cases `arena::battle::...` of `neu_world_tests`.
