# Build and test

On macOS, install the Xcode command-line tools, CMake 3.28 or later and Ninja. The compiler must know C23's `constexpr` and `#embed`, as Clang does since version 19. The Mac player runs on macOS 14 or later. Linux builds use [Vulkan](#vulkan-on-linux).

CMake downloads the dependencies itself, pinned to a commit or a release and checked against a SHA-256:

| Library | Licence | Use |
| --- | --- | --- |
| [SDL 3.4.22](https://github.com/libsdl-org/SDL) | zlib | The player's window, input and captured cursor. Linked statically, without its renderers and the devices the game does not read |
| [cgltf 1.15](https://github.com/jkuhlmann/cgltf) | MIT | Reads the three GLB meshes |
| [Dawn v20261222.150506](https://dawn.googlesource.com/dawn) | BSD-3-Clause | Native WebGPU on macOS (Metal) and x86-64 Linux (Vulkan) |
| Emdawnwebgpu, of the same release | BSD-3-Clause and MIT | The same header over the WebGPU of a browser. Only with `-DNEU_BUILD_BROWSER=ON` |
| [libjpeg-turbo 3.2.2](https://github.com/libjpeg-turbo/libjpeg-turbo) | IJG and BSD | Only the offline packers, with `-DNEU_BUILD_PACKER=ON` |
| [astcenc 5.7.1](https://github.com/ARM-software/astc-encoder) | Apache-2.0 | Only the offline packers on macOS, with `-DNEU_BUILD_PACKER=ON` |

A Mac app carries the licences of the libraries in it, in `Contents/Resources/Licenses.txt`. `neu_player_app()` names them.

The portable libraries (`src/neu` without `src/neu/renderer` and the backends in `src/neu/gpu`) need only cgltf. Only the Mac and Linux desktop players need SDL.

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release
```

| Preset | Use |
| --- | --- |
| `release` | Optimized, thin LTO. Executables in `build/release/bin`. |
| `debug` | Unoptimized, for a debugger. |
| `sanitize` | Debug with AddressSanitizer and UndefinedBehaviorSanitizer. Any report stops the test, so it fails. |
| `reference` | Release plus the offline path-traced reference and capture kernels (`NEU_PATH_REFERENCE`). |
| `x86_64` | Release for Intel Macs. Runs under Rosetta and checks the SSE code paths. |
| `wasm` | The portable libraries and their tests for WebAssembly: `emcmake cmake --preset wasm`, then run tests with `node`. |

The following options control the Mac and browser builds. `-DNEU_TEXTURES=rgba` embeds the lossless RGBA8 material arrays in place of ASTC, for GPUs without ASTC; it is the default for any build that can run on an Intel Mac, such as the `x86_64` preset. `-DNEU_BUILD_PACKER=ON` builds the offline packers and the `materials` target. It needs a C++ compiler, because Arm publishes astcenc only as C++. See [Assets](assets.md). `-DNEU_BUILD_WEBGPU=ON` builds the renderer for WebGPU too, with its shaders, tests, benchmark and app (the target `app_webgpu`) on Dawn, which needs a C++ compiler for the linker. See [WebGPU](webgpu.md). `-DNEU_BUILD_BROWSER=ON` includes that and adds the target `app_browser`, which builds the game for web browsers with Emscripten. See [The browser](browser.md).

## Vulkan on Linux

Use x86-64 Linux, CMake 3.28 or later, Ninja, Python 3.9 or later, Clang 19 or later with C23 `#embed` support, and Rust 1.87 or later with Cargo. Install the Vulkan 1.3 headers and loader (`libvulkan-dev` on Ubuntu) and the driver for your GPU. The renderer needs hardware Vulkan 1.3 with dynamic rendering, FP16 shaders, 16-bit buffer storage and queue timestamps. We tested on Ubuntu with Clang 23.1.8. For a Release build with ThinLTO, set `LDFLAGS=-fuse-ld=lld` before configuring if your default linker lacks the LLVM plugin.

The [offline build](../README.md#vulkan-on-linux) links the native Vulkan loader directly. At build time Clang and Python translate the shared shaders to WGSL, then [Naga](../tools/spirv/Cargo.toml) compiles them to SPIR-V. Cargo fetches the locked compiler dependencies on the first build. The executable uses the embedded SPIR-V and runs without Dawn, SDL or a display server.

`neu_vulkan` plays a short scripted sequence and prints a checksum for each 1920 × 1080 frame. Omit `--output` to skip the PPM files. Pass `--light local/arena/frontline-light-01/light.neul` to try a trained material model. To run all tests, build without `--target` and run `ctest --test-dir build/vulkan --output-on-failure`.

For a desktop, install pkg-config, Cairo development headers and SDL's build dependencies for X11 or Wayland. For example, an Ubuntu X11 build uses `libcairo2-dev libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxi-dev libxfixes-dev libxss-dev libxtst-dev`. From the offline build above, run

```sh
cmake -S . -B build/vulkan -DNEU_VULKAN_DESKTOP=ON
cmake --build build/vulkan --target neu_player_vulkan
build/vulkan/bin/neu_player_vulkan
```

The desktop player uses the shared controls, LAN code and menus. SDL creates the surface. Vulkan composites the Cairo HUD and copies the frame to a swapchain image. The display test exercises the compositor without a window. With no local map it reads the models in `assets/arena/browser`. Set `NEU_LOCAL` only to point it at a complete run containing an `arena` directory.

To test [Dawn WebGPU](webgpu.md) on the same machine, add `-DNEU_BUILD_WEBGPU=ON` and set `CXX=clang++` when configuring. The two renderers build independently. Only WebGPU links Dawn.

Linux CI explicitly enables `-DNEU_VULKAN_ALLOW_CPU=ON` for Mesa Lavapipe. It validates SPIR-V and runs the GPU, light decoding and HUD tests without a display. Use hardware for the full match and offline replay tests. Software Vulkan devices are disabled by default in the native player.

## The code

Neu is written in C23 with the GNU extensions, in the [Linux kernel's style](c-style.md). The files that talk to Metal or AppKit are Objective-C (`.m`) without ARC. The renderer (`src/neu/renderer`) is C, and `neu::renderer_metal` compiles it as Objective-C, because its calls of the GPU become messages to Metal. A function that can fail returns 0 or a negative errno and says why in a `struct neu_err`. Neu's own code does not allocate per tick or per frame. SDL, Metal and AppKit still allocate internally.

[`src/neu/base/cleanup.h`](../src/neu/base/cleanup.h) has the macros that say who frees what. Clang's static analyzer checks them, with the flags of a configured build:

```sh
python3 tools/analyze.py                             # every file that build/release compiles
python3 tools/analyze.py src/neu/net                 # only paths that contain this
python3 tools/analyze.py build/reference examples    # as configured in another folder
```

It prints each leak, double free and use after free that it finds, and exits with 1 if there is one. It also lists the files that the build leaves out, and it stops at an argument that fits no file, such as a build folder that is not configured. `-DNEU_PATH_REFERENCE=ON` and `-DNEU_BUILD_PACKER=ON` bring in all but the proofs and WebGPU. That takes a second build with `-DNEU_BUILD_WEBGPU=ON`, which does not go together with the reference.

## Tests

Each test executable takes substring filters, `--exact`, `--skip <filter>` and `--list`. GPU tests that need trained weights or captures are opt-in: add `--ignored`. They read `local/arena`, or `$NEU_LOCAL/arena` when set.

```sh
build/release/bin/neu_world_tests elimination
build/release/bin/neu_metal_tests --ignored volume_
```

`python3 tools/neu.py <preset> <target> [args]` builds one target and runs it, which is what the research scripts use. The scripts use only the standard library to build and run (training needs MLX and NumPy). Steps that differ between operating systems, such as launching and verifying the player app, checking for a locked screen and finding Blender, live in `tools/platforms.py`; on a system without one yet, the step stops and says so.

The release and debug presets also run [the proofs](proofs.md) when [CBMC](https://github.com/diffblue/cbmc) 6.6 or later is installed (`brew install cbmc`). They take about three minutes on an M2 Max, and `-DNEU_BUILD_PROOFS=OFF` leaves them out. Without CBMC the build says so and runs the other tests.

`neu_net_tests` runs a host and up to two clients through a simulated link with delay, jitter and loss, without a socket or a window. It checks that each client ends every tick agreeing with the host; that the host alone decides cover, the gate and every shot; that a snapshot leaves out opponents its client cannot see; that late commands, lost snapshots, silent seats and late joins recover; and that malformed, stale or unknown packets change nothing. The `net::` tests in `neu_player_tests` play a hosted and a joined session against each other over loopback: a host that is started again, keys held through a new round, a full match, and what the menu says. `python3 -m unittest discover -s research/arena -p 'test_net.py'` tests the comparison script of [the two-window check](benchmarks.md#multiplayer-on-one-mac), and that `verify_frontline.py` tells a covered window from a slow run.

On GitHub, [CI](../.github/workflows/ci.yml) runs the release and sanitize tests, all proofs and a browser build for every pull request and every push to `main`. The GPU tests, [browser checks](browser.md#test-it) and local release rehearsal must pass. The Metal probe checks the capabilities reported by the runner’s GPU. Chrome must render WebGL2 and, when the adapter supports it, forced WebGPU. Automatic selection may fall back to WebGL2 on a slow virtual GPU. When CI passes on `main`, [CD](browser.md#github-pages) deploys the browser build to nightly.

Opt-in GPU tests that render views write them under `local/arena/comparison` as raw 1920 × 1080 RGB24 (`.rgb`) or `.ppm` images:

| Filter | Checks | Folder |
| --- | --- | --- |
| `volume_` | Neural Radiance: a full turn, revisits, shutters, mode switches, moving robots, breaking a case and an LCD | `volume` |
| `wall_` | Every exposed wall face, the wall lamps, and shots on fittings, walls and robots | `walls` |
| `monitor_wreck_views` | One monitor after each hit, in both render modes, with the GPU time. `NEU_DAMAGE_VIEWS` names a subfolder | `../damage-views-03` |
| `relight_` | Dead lamps, the fighter shadow, fallen glass and reflected debris. `relight_stays_finite` draws no picture: it looks for light that is infinite or no number after 12 matches with more damage | `relight` |
| `reflect_` | The polished floor. Under the reference preset with `NEU_TRUTH_SPP=256`, `reflect_views` adds the tracer's light and `research/arena/reflect_views.py` scores against it | `reflect` |
| `firing_cycle`, `rig_shadows` | The muzzle flash, sparks and smoke; the weapon and robot shadows | `comparison` |

Set `NEU_VOLUME_CAPTURE` (for `volume_live_combat`) or `NEU_DAMAGE_CAPTURE` (for `damage_views`) to an absolute file path to record 1920 × 1080 RGB24 at 60 ticks a second, about 2 to 3 GB.
