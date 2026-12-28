# The GPU layer

[`src/neu/gpu/gpu.h`](../src/neu/gpu/gpu.h) defines the interface for buffers, textures, pipelines, passes and dispatches. Each executable selects a backend at build time. The shared renderer compiles against that backend's types and inline functions.

| API | GPU implementation | Frontline renderer |
| --- | --- | --- |
| Metal | `neu::gpu_metal` | `neu::renderer_metal` |
| [Vulkan](build.md#vulkan-on-linux) | `neu::gpu_vulkan` | `neu::renderer_vulkan` |
| [WebGPU](webgpu.md) | `neu::gpu_webgpu` | `neu::renderer_webgpu` |

`neu::` is the CMake namespace for target aliases. For example, `neu::gpu_vulkan` names the library `neu_gpu_vulkan`. C symbols use prefixes such as `neu_gpu_` for the common interface and `neu_vk_` for Vulkan helpers. The browser's `neu_gl` player uses WebGL2 directly.

Vulkan links `Vulkan::Vulkan` and loads the SPIR-V compiled into `neu::vulkan_shaders`. One graphics and compute queue serves the renderer and, on the desktop, the presenter. The offline player needs no surface or swapchain.

The comments in `gpu.h` are the contract. This page is the overview.

## What a backend provides

| What | Contents | What WebGPU needed |
| --- | --- | --- |
| `src/neu/gpu/<backend>/types.h` | The handles, `struct neu_gpu`, `NEU_POOL` and the constants that `gpu.h` lists at its top | Small structs behind most handles, for what Dawn's objects do not say, such as the size of a texture and what is bound. Offsets of 256 bytes, 4 bytes for each small value, and 0 for every `NEU_HAS_*` |
| `src/neu/gpu/<backend>/encode.h` | The calls of a frame, all inline, `neu_viewport_t`, `neu_draw_viewport()` and `__free(neu_texture)` | Binding only takes a note. A dispatch or a draw looks up the bind group, and the arguments go into a ring |
| `src/neu/gpu/<backend>/CMakeLists.txt` | `neu::gpu_<backend>`, which creates what a session loads, and publishes the definition by which `gpu.h` finds the backend, as `NEU_GPU_METAL` | One device that all of a program's `struct neu_gpu` share, kernels that make the smaller levels of a texture, and textures of one texel for empty slots |
| The shaders | Those of `shaders/metal`, in the language of the backend | `tools/wgsl.py` translates them and writes a table of what each one binds: `neu::webgpu_shaders` |
| `src/neu/renderer/<backend>/CMakeLists.txt` | `neu::renderer_<backend>`: the one list of the renderer's files, compiled for this backend | Plain C, with `neu::webgpu_shaders` linked |
| A library for the GPU | On Metal the frameworks of the system, `neu::metal_frameworks` | `cmake/Dawn.cmake` fetches Dawn, and the linker takes C++ |
| Tests and a benchmark | The cases in `tests/gpu`, which are the same for every backend, and `neu_bench` over its renderer | `tests/gpu/webgpu_test.c` for what only this backend does, `tests/webgpu` for the shaders, and `bench/compare_backends.py`, which compares the pictures with Metal's |
| A presenter | What [`apps/player/display.h`](../apps/player/display.h) declares. On Metal it is `apps/player/metal/display.m` | `apps/app_webgpu/display.m`: a surface on the same layer, a triangle that copies each frame into it, and the reports of the layer's drawables. [In the browser](browser.md) it is `apps/app_browser/display.c`, on a canvas |

Then name the backend at the top and at the end of `gpu.h`, and add its folders in the `CMakeLists.txt` of `src/neu/gpu`, `src/neu/renderer`, `tests`, `tests/player` and `bench`. The `CMakeLists.txt` of the project gets the option that turns it on, the library and the folder of its app. Nothing else of the renderer changes: it has no line for WebGPU.

The shaders have one source, `shaders/metal`. Every system builds their text as `neu::metal_embedded`, declared in [`src/neu/gpu/embedded.h`](../src/neu/gpu/embedded.h), and `neu::renderer_<backend>` links it on every backend. A backend with another language translates the shaders while it builds.

`neu_player_app()` in [`apps/player/CMakeLists.txt`](../apps/player/CMakeLists.txt) makes an app of these. It takes the backend, the presenter, and the name, identifier and icon of the bundle. `NeuPlayer` is one call of it, and `NeuPlayerWebGPU` in `apps/app_webgpu` another. The parts of the player that no backend changes are compiled once for all apps.

## Rules

- **Offsets.** A pass binds a buffer at a multiple of `NEU_OFFSET_STEP` bytes. Lay out blocks in a shared buffer with that constant, as `NEU_LIGHT_STEP` does, and never with a number that Metal happens to take. A debug build stops at any other offset.
- **NULL textures.** A compute pass may get `NULL` for a texture that its arguments keep the kernel from touching. A backend that needs a texture in every slot binds one of its own, a single texel.
- **Drain waits.** `neu_cmd_drain()` ends a frame: it waits for the GPU and gives the times of the frame. The caller then writes the buffers of the next frame, releases what it used, fills the GPU's idle time to hold its clock up, or destroys the device.
- **Group sizes.** A kernel runs with the same number of threads in a group every time, because some backends need it to build the pipeline. Only `glowSource` and `glowSpread` differ between sessions, with 64 or 128, so a backend can build both while it loads.
- **Small values.** A kernel writes an RGB24 pixel, a surface tag or a 16-bit integer in `NEU_PIXEL_BYTES`, `NEU_TAG_BYTES` or `NEU_SHORT_BYTES`. Size buffers with these, because some backends write only whole words.
- **Uses.** Textures and pipelines say in advance what they are for. Metal ignores some of it, and another backend cannot do without it.
- **A frame allocates nothing.** Everything is created while a session loads. Command buffers and encoders are borrowed, and gone at the end of `NEU_POOL`.

`NEU_GPU_NAME` is the name of the API, which the player shows in the title of its window. What a backend cannot do is a constant, 0 or 1, and the code for it folds away: `NEU_HAS_PRESENT_AT`, `NEU_HAS_CLOCK_HOLD`, `NEU_HAS_SCALER` and `NEU_HAS_SECOND_THREAD`. A GPU without the platform's upscaler gets `NULL` from `neu_scaler_create()`.

## Checking that it costs nothing

A frame on Metal must not gain a call, a retain, a branch or an allocation from the layer. Timing cannot show that, as a busy computer hides more than one message costs. Two checks can, before and after a change:

1. **The same machine code.** Build both without link-time optimization, and compare every function that a frame can reach:

   ```sh
   cmake -B build/same -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
     "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG" "-DCMAKE_OBJC_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"
   cmake --build build/same
   python3 tools/same_code.py <old build> build/same
   ```

   It names each function that differs, with the calls that were added or removed. What a build compiles for another backend is left out, so it can stay on. Do the same with `-DNEU_PATH_REFERENCE=ON`.

2. **The same pictures.** The `frame.*` benchmarks print a checksum of every frame. Compare it between the two builds for all modes, all four tiers and each upscaler, for example:

   ```sh
   build/release/bin/neu_bench frame.frontline-volume@low:bilinear
   ```

   The upscalers are `bilinear`, `platform` and `learned`; without one the tier's own is used. `shader.text` is the checksum of the shaders themselves. See [Benchmarks](benchmarks.md).
