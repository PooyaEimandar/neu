# WebGPU

A build with `-DNEU_BUILD_WEBGPU=ON` has a second backend behind [the GPU layer](gpu.md): WebGPU, through Google's Dawn. `src/neu/gpu/webgpu` is the backend, `neu::gpu_webgpu`, and `neu::renderer_webgpu` is the renderer compiled over it. [NeuPlayerWebGPU](#the-app) is the player on it, a second app beside NeuPlayer, which stays on Metal.

Neu's shaders are written once, in Metal, in `shaders/metal`. The same build also writes them in WGSL, WebGPU's language, into its own folder. Nobody edits that WGSL, and none of it is in the repository. Only two small files in `shaders/webgpu` are written by hand: `mips.wgsl` makes the smaller levels of a texture, because WebGPU has no command for it, and `present.wgsl` copies a finished frame to the screen.

```sh
cmake --preset release -DNEU_BUILD_WEBGPU=ON
cmake --build --preset release
ctest --preset release -R neu_webgpu
```

The option is off by default. Native builds need macOS or x86-64 Linux, Python 3.9 or later, Clang and a C++ linker. CMake downloads [Dawn](https://dawn.googlesource.com/dawn) as a static library, pinned to a release and checked against a SHA-256 like the [other dependencies](build.md). `-DNEU_DAWN_RELEASE=file:///<folder>` takes the archives from a local folder. The path-traced reference (`NEU_PATH_REFERENCE`) requires a separate Metal build.

The native player and benchmarks require a Metal adapter on macOS. If no GPU is available, they stop before rendering. The shader compilation tests can still use Dawn's null backend.

On Linux, set `CC=clang` and `CXX=clang++` before configuring. Dawn uses a Vulkan adapter for headless tests and benchmarks. The [Linux desktop player](build.md#vulkan-on-linux) uses the native Vulkan backend. The app and display sections below describe macOS.

## The app

NeuPlayerWebGPU is the same game with the same menu, controls, tiers, modes and [multiplayer](play.md), also with players on NeuPlayer. It takes the same [launch options](play.md) and reads the same models. Only its display is its own, `apps/app_webgpu/display.m`, with `painter.c` beside it, which draws a frame on the screen. The game [in the browser](browser.md) has that in common with it.

```sh
cmake --build --preset release --target app_webgpu   # builds and signs local/NeuPlayerWebGPU.app
open "local/NeuPlayerWebGPU.app"
```

`-DNEU_APP_WEBGPU=<path>` packages it elsewhere. `Contents/Resources/Licenses.txt` in it has the licences of Dawn and Abseil too. To run the scripts of [Benchmarks](benchmarks.md#frame-pacing) with it, set `NEU_PLAYER_APP` to its absolute path. macOS sees another app than NeuPlayer, so it asks again for the local network.

WebGPU cannot do all that Metal can, and the app says so when it matters:

| On Metal | Here |
| --- | --- |
| Each frame of a match is shown at a chosen time | Each frame waits for the next refresh, as with `--vsync` on Metal, and [the ticks keep in step with it](#frame-pacing). The log says `Presentation \| at the next refresh`. `--immediate` shows it as soon as it is done |
| The GPU's clock is held up during a match in Neural Radiance | In all modes. `--no-gpu-hold` turns it off, and frames then come late |
| `--governor` changes the tier while playing | An error. It loads on a second thread, and all of Dawn's calls come from one. Choose a tier with `--tier` |
| MetalFX upscales at High and Medium, and where `platform` is chosen | Bilinear, with a message. `--upscaler learned` works on every tier |

### Frame pacing

Dawn takes no time to show a frame at, so on a 120 Hz display the first refresh after the GPU is done decides when a frame of the 60 Hz match appears. One that is done a little later than the one before it would be shown a refresh later, which makes one interval of 25 ms and one of 8 ms. Four things keep that from happening:

- **The clock hold** runs in all modes, so that a frame always takes about as long as the last. It is the one of Metal, `src/neu/gpu/metal/hold.m`, with a device and a queue of its own beside Dawn's.
- **The ticks start at a fixed distance before a refresh**: 7.5 ms in Neural Radiance and 9 ms in Neural Shading. A frame is done 4 to 6 ms after its tick, so there is room on both sides. Without the hold the distance is 14.3 ms.
- **`player_timing_follow_refresh()`** keeps that distance. The ticks follow the CPU's clock and the refreshes the display's, and the two drift apart by a millisecond or two in ten minutes. It moves the ticks by a quarter of a millisecond when three frames in a row say so. When frames appear a refresh late or early three times within a few seconds, it makes the distance half a millisecond longer or shorter, as a slower GPU needs.
- **A frame is one submission**, with the light of a lamp that went out in it. Where two submissions of compute work overlap, the driver needs twice the scratch memory for the threads. The first time that happened, the frame waited up to 8 ms while the system set up another 316 MB.

A [scripted run](benchmarks.md#frame-pacing) has the same limits as on Metal, on the times at which frames were really shown. The way through the compositor takes about 17 ms, so in a window a frame of Neural Radiance appears about 24 ms after its tick, 2 ms later than on Metal and just within its limit of 25 ms.

The display draws into the same kind of layer as on Metal, of the same size and format, and the same bytes arrive in it. Dawn lets no kernel write to the layer's textures, so the kernel `display_rgb` writes a texture of the display, and a triangle copies it. Dawn also marks the layer as sRGB whenever it is configured, and the display takes that back, or the system would convert the colors. A drawable that does not come skips the frame, and a lost surface is made again. The reports of Dawn come on other threads and can arrive after the display is gone, so each holds what it writes to.

## From Metal to WGSL

1. `metal_text` is a small program that is linked with the engine. It prints the text that the engine compiles, with all sources joined and the constants of the tier filled in: one text for each tier, and `present` and `hold`, which are compiled by themselves.
2. `tools/wgsl.py` lets Clang read each text as C++, with the header in `shaders/webgpu/shim` in place of Metal's own, and takes its syntax tree. It also lets Clang read the engine's C code, to learn what each dispatch and each draw binds.
3. From both it writes one WGSL module for each entry point, and a C table of the bindings.

| In `build/release/webgpu` | Contents |
| --- | --- |
| `<text>/<entry>.wgsl` | One module, such as `high/frontline.wgsl` |
| `shaders_table.c` | The texts and the bindings of all entry points, compiled into `neu::webgpu_shaders`. `src/neu/gpu/webgpu/shaders.h` declares it |
| `buffers.txt` | Which entry points share each buffer, and how its values are stored |
| `metal/<text>.metal` | What the engine gives Metal's compiler |

The modules use the first version of WGSL and 16-bit floats (`shader-f16`), and nothing that came later. The device needs that feature, ASTC textures whose size is no multiple of a block (`texture-compression-unaligned`), and otherwise WebGPU's default limits.

## The backend

| File in `src/neu/gpu/webgpu` | Contents |
| --- | --- |
| `types.h`, `encode.h` | The handles, and the calls of a frame, which are inline |
| `device.c`, `device.h` | The device, its errors, and the kernels of a `struct neu_gpu` |
| `bindings.c` | Layouts and bind groups |
| `resources.c`, `mips.c` | Buffers, textures, render pipelines and targets |
| `frame.c` | Command lists: arguments, submission, waiting and times |

- **Which modules.** `neu_gpu_compile()` gets the Metal text, as on Metal. The table has the CRC-32 of each text that the tool read, so the backend finds the modules by it. A text that the tool never saw is an error.
- **Pipelines** are built while loading, all at once on Dawn's threads. `neu_gpu_compile()` waits for the kernels, and the first command list for the render pipelines.
- **Bind groups** come from a table of 1,024 that finds one by its contents. A group is made when a combination of resources is bound for the first time. A match needs 70 to 130 of them, and most come with its first frames. The others come when something happens for the first time: a shot, a fifth fighter in view, or one of the 16 places whose light the engine remembers. They come one to four at a time and take a few microseconds each. Two buffers that take turns can meet the other way around in a second match, and after that none is made any more. A full table starts again.
- **Arguments** go into a ring of 1 MiB in the C code's memory. Each commit uploads what is new with one call, and dispatches bind it at dynamic offsets. It starts again whenever no command list is open.
- **Waiting.** `neu_cmd_drain()` waits until the GPU is done with the frame, as on Metal, and has its times. The clock hold needs that: it fills only the time in which no frame is at work.
- **Releasing** a buffer or a texture, or writing to one, is safe while frames are pending: Dawn keeps what they use.
- **Dispatches.** Metal takes the threads of a group at the dispatch, and WGSL has them in the shader. The tool gives a kernel the largest number that divides all that the C code asks for, and the backend dispatches as many more groups.
- **Dispatches that may run at once.** Dawn runs the dispatches of a pass one after the other, and has no switch for it. The pass that lights the weapon and the fighters has up to eleven that do not depend on each other, and Metal runs them together. One after the other they take six times as long, and Metal's own frame then takes 1.05 to 1.3 times as long. So the backend gathers the runs of a kernel in such a pass, lays their arguments beside each other, and makes one dispatch of them. The keys `runs` and `own` in `slots.json` say which kernels can do that, and `[[threadgroup_position_in_grid]].z` is the number of the run, so such a kernel cannot use it for itself.
- **Errors.** What Dawn reports, with its text, fails the next call that has a `struct neu_err`, and is told once. After a lost device every call fails. `neu_gpu_destroy()` cannot fail, so an error that nobody was told of ends the program there.
- **Checks.** Debug builds let Dawn validate each call and check each index. Release builds do neither. The tests set `neu_webgpu_checks`, so they check in release builds too.
- **Metal's leftovers.** Dawn sends work to Metal by itself when it writes a large buffer or a texture, looks for news or waits, and it opens no autorelease pool there. In C there is no other one, so the command buffers would stay, and with them the whole device. `neu_webgpu_pool` in `device.h` is the pool for such a scope: use it wherever a new call of Dawn may do the same.
- **One thread.** A program has one device, and all its calls come from one thread.
- `neu_cmd_seconds()`, which only the inspector and the tests call, waits until the GPU is done.
- There is no scaler of the platform and no chosen time for a frame to be shown at: `NEU_HAS_SCALER` and `NEU_HAS_PRESENT_AT` are 0. Choose the bilinear or the learned upscaler.

## What the shaders need

The table says, for each binding, its group, number and kind, and for a buffer how an element differs from Metal's. Group 0 has the textures under Metal's own numbers and the samplers from 32 on, group 1 the storage buffers, and group 2 the uniforms. The buffers of a fragment stage are numbered from 32 on, because Metal numbers those of each stage from 0.

- **Small values.** WGSL cannot write 8 or 16 bits by themselves, and two threads that write two halves of one word would undo each other's work. So a buffer in which any kernel writes such values has a 32-bit word for each, in every kernel that uses it. The color of an RGB24 pixel shares one word. `neu_wgsl_bytes()`, `neu_wgsl_widen()` and `neu_wgsl_narrow()` convert.
- **Whole elements.** The size of a storage binding must be a whole number of elements. A shader that reads four halves at a time gets something else for the last ones when a buffer ends after two. `neu_wgsl_bytes()` rounds up.
- **Uniforms.** Bind all the bytes that the table names, even where the C code has fewer, and no more than 64 KiB.
- **Offsets.** A binding must start at a multiple of 256 bytes. That is the smallest step that this release of Dawn grants on a Mac, although WebGPU allows devices to offer less. The engine binds at multiples of `NEU_OFFSET_STEP`, which each backend sets: it is 128 on Metal. The lights of the weapon and the fighters share a buffer, `NEU_LIGHT_STEP` bytes apart, so that is 384 on Metal and 512 here. `--define NAME=VALUE` of `tools/wgsl.py` gives a macro of the shaders another value than on Metal, and the build sets this one so.
- **Aliases.** One dispatch may not bind a buffer for writing and, in another place, for reading.

## When the tool stops

Metal has more than the tool knows, and it knows only what the shaders use. On anything else it stops the build and names the place in the shader:

```
yard_trace.metal:93: bakeYard: a choice between pointers into two buffers, or into none
    in yardGrid from frontline.metal:7
    in yardProbe from frontline.metal:38
```

The first line has the place, the entry point and the reason, and the others say which calls lead there.

| It says | Do this |
| --- | --- |
| `the function ...`, `the statement ...`, `the expression ...`, `the sampling option ...`, `the attribute ...`, or `clang: use of undeclared identifier ...` | Write the shader with what is there. If it really needs the new thing, teach the tool: declare it in the shim, translate it in `tools/metal_to_wgsl` (`calls.py` has the functions, `statements.py` the statements, `textures.py` the samplers), and add a small kernel to `tests/webgpu/constructs.metal` and its line to `constructs_test.m` |
| `a choice between pointers into two buffers`, `a null pointer that is read`, `a case that falls through` | WGSL has none of these. Choose between two values instead, or pass the pointer on as an argument |
| `a member with a value of its own`, `a bit-field`, `a union`, `a constructor` or `the Aligned attribute` `in the struct ...` | Write a plain struct: give the members their values where a variable is declared, pack bits by hand, and use `as_type` for another view of the same bits |
| `a cast of buffer ..., whose 8 and 16 bit values take a word each` | A kernel writes small values into this buffer, so on WebGPU they do not lie beside each other as in Metal. Declare the buffer as what is in it, and cast the values with `as_type` |
| `the argument ..., which another one of the same call can change` | WGSL cannot pass one variable twice when the function writes it. Pass a copy |
| `threadgroup memory that a function can write`, `threadgroup memory for a function with a barrier` | WGSL would copy it, so do this in the kernel itself |
| `clamp_to_zero for anything but plain linear filtering`, `a barrier for other memory than ...`, `a case for a range of numbers` | None of these is translated yet, because no shader has one. Write it another way, or teach the tool as above |
| `... writes texture ...: give its WebGPU format in the slot file` | A kernel writes a new texture. Add its format to `shaders/webgpu/slots.json` |
| `nothing in the C code gives ... its buffer ...` | Bind it, or remove the parameter |
| `cannot tell which buffer ... gets`, `cannot tell the kernel of a dispatch`, `the number of a slot` or `the pipeline of this` | The tool lost the value on its way through the C code: it does not follow arithmetic, unions, `memcpy` or functions that it cannot see. Hand on the `neu_buffer_t` itself |
| `... and nothing in the C code makes that` | No call of `neu_gpu_alloc()` or its like fills the member that is bound. Bind the one that is filled. If a new function makes buffers, add it to `MAKES` in `tools/metal_to_wgsl/engine.py` |
| `cannot tell the stages of a pipeline` | Name the entry points in the braces of the `struct neu_pipeline_desc`, as text |
| `cannot tell how many bytes ...` | Give the bytes with `sizeof` or a constant that Clang can work out, not with a number from a variable |
| `... is to be a uniform, but the C code does not give its size` | The key `uniform` in the slot file needs loops with constant ends around every index of that buffer. Write them so, or remove the key |
| `two entry points see one buffer differently at byte ...` | One kernel writes another type than the next one reads. Both places are named, and one of them is wrong |
| `... is widened in two ways` | One kernel writes the buffer as RGB24 pixels, and another as other small values |
| `the slot file names ...` | The line has nothing to describe any more. Remove it |
| `the slot file gives ... runs without ...`, `... has its own buffer ..., which the C code does not pass by value`, `... runs of ... need more of buffer ...` or `... counts in three directions ...` | `runs` and `own` go together, as [above](#the-backend). What a run has for itself must be bytes, 64 KiB for all runs of a dispatch, and the kernel must do without the third number of its group and of its thread |

`shaders/webgpu/slots.json` holds only what neither the Metal text nor the C code can say; its first lines explain each key. Look into `buffers.txt` when it is not clear who shares a buffer.

The tool looks at every entry point of the texts. A kernel that the C code never dispatches stops it as well.

A run that stops changes nothing that the build compiles. The tool writes the modules only when all of them are right, and while it does, there is no `shaders_table.c`, which is what the build compiles. So a run that is cut off leaves nothing to link either.

## Speed

Dawn turns the WGSL into Metal's language again, and Metal's compiler does not treat that text like ours. The tool has general rules against what cost most. Without any one of them, some kernel misses the gate for time below:

- A function that takes a table of constants is written once for each table, because WGSL would copy the table.
- An index of a few known values into vectors is written out: `if (axis == 0) ... else if (axis == 1) ...`.
- `packed_half3` is read as words, not as three halves.
- A loop of a kernel stays a loop when there is much work in each round. Otherwise Metal's compiler writes out more loops of Dawn's text than of ours, and the code grows. A loop that reads a table of constants by its counter is left to the compiler, which turns the table into numbers: held back, the loop over the arena's boxes made `volumeRender` 2.7 times as slow as Metal, and `frontline` 1.24 times. `tools/metal_to_wgsl/loops.py` has the measurements. `#pragma clang loop unroll(disable)` in the Metal text has the same effect for a light loop, and `unroll(full)` writes it out in WGSL.
- A shader ends at `discard_fragment()`, as on Metal. WGSL's `discard` lets it run on for the derivatives of the fragments beside it. So a shader that takes derivatives ends once all four fragments of a quad are thrown away, and any other one at once.
- `constant` buffers of up to 64 KiB are uniforms. Larger ones are storage buffers, and so are the weights of the networks, whose size only their file says. Two keys in `slots.json` decide otherwise where a kernel was measured to be faster so: `storage` for a small buffer, and `uniform` for weights when the kernel's own loops say how much it reads.

A whole frame takes a little longer than on Metal. This is the match of `neu_bench` on an idle M2 Max, the lowest of three runs of each program in random order. The times are medians. The first ratio is theirs, and the second one compares the quickest tenth of the frames.

| Tier and upscaler | Neural Shading: Metal, WebGPU | Neural Radiance: Metal, WebGPU |
| --- | --- | --- |
| High | 3.75, 3.97 ms: 1.06 and 1.07 times | 3.26, 3.23 ms: 0.99 and 1.01 times |
| Medium | 2.71, 2.81 ms: 1.04 and 1.07 times | 2.30, 2.33 ms: 1.01 and 1.01 times |
| Low | 1.58, 1.63 ms: 1.03 and 1.06 times | 1.33, 1.38 ms: 1.04 and 1.06 times |
| Low, learned | 1.76, 1.82 ms: 1.03 and 1.07 times | 1.61, 1.65 ms: 1.03 and 1.03 times |
| Minimum | 1.03, 1.14 ms: 1.10 and 1.08 times | 0.90, 1.06 ms: 1.18 and 1.13 times |
| Minimum, learned | 1.30, 1.33 ms: 1.03 and 1.07 times | 1.15, 1.23 ms: 1.08 and 1.09 times |

To repeat it, run both programs in turn, several times, and compare the smallest `gpu_p10_ms` of each, and `encode_p50_ms` for the CPU:

```sh
build/release/bin/neu_bench frame.frontline@low:bilinear
build/release/bin/neu_bench_webgpu frame.frontline@low:bilinear
```

What is left is in the shaders, and most of it on High: the kernel `frontline` and the fragments of the mesh pass take 1.05 to 1.25 times as long. Dawn has no switch for Metal's fast math, but with it their times stay the same within the noise. The formats, the uses and the storage of the textures are Metal's, but for the wider formats in `slots.json`, and so is what each pass loads and stores.

Encoding a frame takes the CPU 1.7 to 2 times as long, about 0.1 ms more, and 1.5 to 1.8 times the cycles. More than half of that is the commit, because Dawn writes all calls into a list of its own first, and into Metal's command buffer only then. A tenth goes to the copy of the arguments, for which Dawn opens a blit encoder, and another tenth to setting bind groups, where Dawn also notes what each dispatch uses. The table of bind groups itself takes 2%. Dawn also opens an empty blit encoder before a compute pass that only says when it ended, so every pass here says when it began too, although nobody reads that. `encode_p50_ms` has the time. The other times of the CPU in `neu_bench_webgpu` mean nothing, because its render call does not wait for the frame.

## Tests

`ctest -R neu_webgpu` runs these when the option is on:

- `neu_webgpu_gpu_tests` runs the cases of the GPU layer in `tests/gpu`, which Metal runs in `neu_metal_tests`, and those of this backend in `webgpu_test.c`: bind groups, arguments, pending frames, errors, a lost device, and that nothing of a device stays behind. Its shaders are in `tests/gpu/shaders`.
- `neu_webgpu_renderer_tests` decodes the light grid, which must be exact, and draws a short match on each tier in all modes, with the learned upscaler. It needs no trained models: `tests/gpu/models.c` writes small ones of made-up weights. The match begins in front of a case that was just shot to pieces, among fighters who soon fall, so every pass has work. The light that frames leave to the next ones must be numbers, the last frame must be a picture, and the match may not make a bind group when it is played again. Every inspector page must show an image and leave the frame unchanged. GPU timings must be positive on devices with timestamp queries and zero on devices without them.
- `neu_webgpu_player_tests` runs the cases of the player that touch the GPU or the frame loop, which `neu_player_tests` runs on Metal, and those of the display, on a layer in no window: every frame is reported once with the time at which the system showed it, also after the display is gone, no frame is drawn while the GPU reads the last one, and a drawable, a surface or a device may be missing. It reads a drawable back and compares each byte with what Metal's display draws.
- `neu_webgpu_construct_tests` runs a small kernel for each thing the tool translates on Metal and on Dawn, and compares the values.
- `neu_webgpu_tests` compiles every entry point of every tier and makes its pipeline on Dawn's Null device, which has no GPU behind it, with WebGPU's default limits. It also tests the conversion of small values.
- `neu_webgpu.translator` looks at the WGSL itself: that the rules that make it fast still hold, that nothing newer than the first version of WGSL is in it, and that each mistake above stops the tool with its place.

Three more cases take minutes and the trained models. They play 3,600 frames on each tier in each mode, in which neither the heap nor the memory of the GPU may grow, and let renderers come and go one after another:

```sh
build/release/bin/neu_webgpu_renderer_tests --ignored long_matches renderers_come_and_go
```

With `-DNEU_TEST_IGNORED=ON`, `ctest` runs them too, and `neu_webgpu.matches`, which compares whole matches with Metal in every mode and tier, as below.

`webgpu_compare` is for a change of a shader or of the tool. It plays the match of [`neu_bench`](benchmarks.md), takes every dispatch and every draw of some frames out of the renderer with all that they read, and runs them on both sides:

```sh
build/release/bin/webgpu_compare frontline frontline-volume@low:learned
build/release/bin/webgpu_compare --only casterTile --frames 0,300 frontline
build/release/bin/webgpu_compare --rounds 0 frontline@minimum    # only the outputs
```

`bench/compare_backends.py` is for the whole picture. It lets `neu_bench` and `neu_bench_webgpu` draw the same match and compares every n-th frame: at least 45 dB of PSNR, and 99.5% of the pixels within 2 of 255. For each it writes a picture with Metal, WebGPU and their difference beside each other. In the match of `neu_bench` no frame was below 55.9 dB and 99.85%, and none was further from Metal than 1.2 times what Metal's own strict math is.

```sh
python3 bench/compare_backends.py build/release build/pictures frontline@high:bilinear frontline-volume@low:learned
python3 bench/compare_backends.py build/release build/pictures --every 1 frontline@high:bilinear+bare    # only the world
```

Look at the pictures too: a missing shadow hides in a good average. But not every white patch in the difference is a mistake. Metal's fast math moves the edge of a shadow on the weapon or on a fighter by some pixels, or drops a lit triangle between two of them, and a line along the top of the sight. The same patches appear between Metal's fast and its strict math, with `MTLMathModeSafe` or with `MTLMathFloatingPointFunctionsPrecise`, so compare with those before you search in the backend.

`webgpu_compare` has two gates, and exits with 1 when a program misses one:

- **Output.** Metal computes with less strict rules than the standard of floating-point numbers. What changes when it keeps them (`math`) is noise, and Dawn's result may differ from Metal's by twice as much and one step of the number's type more. Both the mean and the difference that 999 of 1000 values stay below must keep to that, or only the mean where a job changed fewer than 1000 values. `score` is how much of the allowance is used, so more than 1 is `OFF`. Dawn runs with its bounds checks here. `none` means that no job wrote anything but one value, so there was nothing to see. A pipeline that writes only depth always says so: the row `(pass)` has its effect.
- **Time.** Dawn without its checks, which is how a release runs, may take 1.25 times as long as Metal over all jobs of a program. The two run one after the other in random order, and the quicker half of the pairs counts, because other programs only ever add time. `worst` is the ratio of the slowest single job. Where a program is slower that no frame after frame 0 ran, or that no match runs at all, it says `rare`, which is no miss. Close everything else that uses the GPU: on a busy one the ratios are worth nothing.

These are known to be slower. Only `volumeShade` can miss, by a little, so a run of `frontline-volume` on Low or Minimum may exit with 1:

| Program | Times as long as Metal | When |
| --- | --- | --- |
| `volumeShade` on Low and Minimum | 1.2 to 1.5 | Each frame of Neural Radiance: about 0.07 ms more. Neither other loops nor a copy of the shading for each of its two callers made it quicker |
| `fieldResolve`, `pyramidRefine`, `bakeFixtures`, `finishMap` | 1.9, 1.8, 1.3 and 1.25 | While a match loads: about 1 ms more, once |
| `rememberLight` | 1.2 to 1.5 | When the engine remembers the light of a place: 10 µs more |
| `mapDecode` | 1.2 to 1.4 | In no match, only where a test turns on the network for the world's light |

The line `name=frame...` in between belongs to `neu_bench`, and its times mean nothing here. The last three numbers of a row are what a backend has to work around, as above: bindings at an offset that is no multiple of 256, buffers bound twice, and slots with nothing bound.
