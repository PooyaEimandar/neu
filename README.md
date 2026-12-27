# Neu

Neu is a C23 rendering engine. Its first game, **Frontline**, is a 3v3 first-person shooter with destructible cover, dynamic lighting and five routes through an industrial arena. Play on macOS with Metal or WebGPU, or run the same game in a browser with WebAssembly and either WebGPU or WebGL2.

[Dev Journey](https://pooya.ai/notes/neu) [Build and test](docs/build.md) · [Play and controls](docs/play.md) · [Browser setup](docs/browser.md) · [Train the models](docs/training.md)

![Frontline gameplay in Neural Radiance as the player advances into Bay 02](docs/images/frontline.gif)

## Three render modes

Press **0**, **1** or **2** during a round to switch modes. These 1920 × 1080 WebGPU captures show the same starting position with the menu overlay hidden. Compare the light around the 01 stencil, the warm doorway and the reflection on the floor.

| 0 · No Neural | 1 · Neural Shading | 2 · Neural Radiance |
| :--- | :--- | :--- |
| [![No Neural at South Start, with the blue wall and 01 stencil](docs/images/webgpu-no-neural.webp)](docs/images/webgpu-no-neural.webp) | [![Neural Shading at South Start, facing the same doorway](docs/images/webgpu-shading.webp)](docs/images/webgpu-shading.webp) | [![Neural Radiance at South Start, with light spreading below the wall lamp](docs/images/webgpu-radiance.webp)](docs/images/webgpu-radiance.webp) |
| The ray tracer uses fixed material responses and baked lighting on the gear. | A small network shades each ray hit as the frame is drawn. | The network decodes surface light. The renderer uses the contribution of each lamp group to relight the room and its reflections. |

## Training

On an Apple silicon Mac, install Python 3.11 or later and the desktop build tools below. Run this from the project root.

```sh
python3 train.py
```

This trains [all Frontline models](docs/training.md), including Neural Radiance, and reuses completed runs. The browser comes with trained models.

## Run Frontline

The desktop build needs macOS 14 or later, the Xcode command-line tools, CMake 3.28 or later and Ninja.

### Metal

```sh
cmake --preset release
cmake --build --preset release
ctest --preset release
cmake --build --preset release --target app
open local/NeuPlayer.app
```

### Desktop WebGPU

```sh
cmake --preset release -DNEU_BUILD_WEBGPU=ON
cmake --build --preset release --target app_webgpu
open local/NeuPlayerWebGPU.app
```

### Browser WebGPU and WebGL2

Install [Emscripten](docs/browser.md) on the build Mac. Open [localhost:8000](http://localhost:8000/) after starting the server. The default, [auto](http://localhost:8000/?gpu=auto), tries WebGPU first and falls back to WebGL2. Both start in Neural Radiance. [WebGL2 at 30 FPS](http://localhost:8000/?gpu=webgl2&fps=30) limits drawing while keeping the simulation at 60 Hz. Use [gpu=webgpu](http://localhost:8000/?gpu=webgpu) or [gpu=webgl2](http://localhost:8000/?gpu=webgl2) to force a renderer.

```sh
cmake --preset release -DNEU_BUILD_BROWSER=ON -DNEU_BROWSER_MODELS="$PWD/assets/arena/browser"
cmake --build --preset release --target app_browser
python3 tools/browser.py --serve 8000
```

Both desktop players support [LAN multiplayer](docs/play.md). The browser version plays locally with bots.

Every successful CI build of `main` goes to [nightly](https://pooya.ai/neu/nightly/). To tag that build and publish it to [stable](https://pooya.ai/neu/), use [Actions → CD → Run workflow](docs/browser.md#publish-a-release).

## Documentation

| Area | Guides |
| :--- | :--- |
| Development | [Build and test](docs/build.md) · [Repository layout](docs/layout.md) · [C style and ownership](docs/c-style.md) · [Formal proofs](docs/proofs.md) |
| Rendering | [GPU layer](docs/gpu.md) · [Metal to WGSL](docs/webgpu.md) · [Quality tiers](docs/scaling.md) · [Benchmarks](docs/benchmarks.md) |
| Game | [Controls and multiplayer](docs/play.md) · [Arena plan](docs/frontline.svg) · [Browser support](docs/browser.md) |
| Data | [Asset packages](docs/assets.md) · [Training and export](docs/training.md) |

## Licence

Copyright 2026 Pooya Eimandar. Neu and Frontline, with their models and assets, are licensed under [Apache-2.0](LICENSE). The surface scans come from [Poly Haven](assets/arena/materials/README.md) under CC0, and the [libraries](docs/build.md) keep their own licences.
