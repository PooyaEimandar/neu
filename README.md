# Neu

Neu is a neural rendering engine. Its first game, **Frontline**, is a 3v3 first-person shooter with destructible cover, dynamic lighting and five routes through an industrial arena. Play on macOS with Metal or WebGPU, on Linux with Vulkan, or in a browser with WebAssembly and either WebGPU or WebGL2.

[Dev journey](https://pooya.ai/notes/neu) · [Build and test](docs/build.md) · [Play and controls](docs/play.md) · [Browser setup](docs/browser.md) · [Train the models](docs/training.md)

![Frontline gameplay in Neural Radiance as the player advances into Bay 02](docs/images/frontline.gif)

## Three render modes

Press **1** for Neural Shading or **2** for Neural Radiance. **0** toggles between No Neural and the last neural mode. These 1920 × 1080 WebGPU captures show the same starting position with the menu overlay hidden. Compare the light around the 01 stencil, the warm doorway and the reflection on the floor.

| 0 · No Neural | 1 · Neural Shading | 2 · Neural Radiance |
| :--- | :--- | :--- |
| [![No Neural at South Start, with the blue wall and 01 stencil](docs/images/webgpu-no-neural.webp)](docs/images/webgpu-no-neural.webp) | [![Neural Shading at South Start, facing the same doorway](docs/images/webgpu-shading.webp)](docs/images/webgpu-shading.webp) | [![Neural Radiance at South Start, with light spreading below the wall lamp](docs/images/webgpu-radiance.webp)](docs/images/webgpu-radiance.webp) |
| The renderer uses fixed material responses and baked lighting on the gear. | A small network predicts how each material responds to light. | A network decodes light stored on surfaces. The renderer uses each lamp group's contribution to relight the room and its reflections. |

## Neural networks in Frontline

The render mode changes how the scene is drawn. Bot decisions, robot animation, local fall physics and debris motion run in all three modes. The links below open the training code. MLP stands for multilayer perceptron.

| Game system | Model or algorithm | What it does |
| --- | --- | --- |
| [Material shading](research/arena/train_light.py) | ReLU MLP | Predicts a material's colour from the light hitting it. Metal, Vulkan and WebGPU evaluate it per hit. WebGL2 builds a lookup table at startup. |
| [Spatial lighting](research/arena/train_pyramid.py) | MLP exported as an interpolation table | Weights neighbouring samples to reconstruct the compressed light grid. |
| [Neural Radiance](research/arena/train_transfer.py) | Autoencoder with a [k-means codebook](research/arena/train_codebook.py) | Encodes the arena's lighting as surface codes. The decoder combines a code with view angle, distance, shadow and muzzle flash to predict RGB. |
| [Wall detail](research/arena/train_map.py) | Convolutional neural network (CNN) | Shades nearby walls using material scans and surface lighting. The shader combines the trained 3 × 3 filter into a single per-pixel calculation. |
| [Temporal filtering and scene memory](research/arena/train_temporal.py) | Two MLPs with sigmoid outputs | One decides how much of the previous frame to keep. The other weighs a stored view when the player revisits a location. |
| [Learned upscaling](research/arena/temporal_upscale.py) | One CNN per scale factor | On Metal, Vulkan and WebGPU, corrects colour and decides how much of the previous frame to reuse after adjusting for motion. |
| [Weapon and robot lighting](research/arena/train_gear_light.py) | Per-part MLP with [learned vertex weights](research/arena/train_looks.py) | Adjusts diffuse light, highlights and lamp contributions as each part moves. No Neural uses only the baked weights. |
| [Robot shadows](research/arena/train_caster.py) | Hypernetwork and per-texel MLP | In Neural Radiance, pose and light direction set the weights for a standing robot's floor shadow. |
| [Bounced light and contact shadows](research/arena/train_transport.py) | Three small ReLU MLPs | Estimate the light blocked by damaged cases, filter the depth of fallen robots and dropped rifles in Neural Radiance, and shade the floor under debris. |
| [Floor reflections](research/arena/train_transport.py) | Four-unit ReLU MLP | In Neural Radiance, weights the reflected room, robots and debris by floor finish and viewing angle. Geometry still determines visibility. |
| [Impact effects](research/arena/train_transport.py) | Four-unit ReLU MLP | In both neural rendering modes, scales the launch speed of sparks, dust and chips using the strike angle, material and particle variation. |
| [Robot armour](research/arena/train_transport.py) | Four-unit ReLU MLP | At a hit, estimates the depth of a dent from the angle, plate type and nearby damage. The dent follows the part as it falls or breaks off. |
| [Robot animation](research/arena/train_gait.py) | Recurrent network trained with differentiable kinematics | Corrects foot placement, balance and body motion during turns, starts and stops. |
| [Cases, lamps, LCDs and turbines](research/arena/train_fracture.py) | Shared graph neural network (GNN) | Uses the hit location, angle and earlier damage to predict how each part flexes. This drives loose panels, glass cracks, turbine imbalance and debris motion. The same GNN processes [secondary hits](docs/play.md) from flying fasteners and falling clips. |
| [Fallen robots](research/arena/train_ragdoll.py) | GNN with max pooling | In [opt-in local matches](docs/benchmarks.md#graph-guided-contacts), predicts when to check for redundant contact updates. The solver verifies each skip and keeps all four passes. |
| [Bot decisions](research/arena/train_bots.py) | Quantised MLP trained by imitation and proximal policy optimisation (PPO) | The default bot policy runs on the CPU and uses integer arithmetic to choose movement, aim, fire and reload actions. |

Frontline trains the Neural Radiance decoder and surface codes together for this arena. A new map needs its own lighting field. When cover breaks, the renderer [updates nearby light samples](docs/browser.md#bounced-light-after-destruction) without retraining.

**Research only.** [Frame generation](research/arena/frame_generation.py) uses an MLP to blend two frames based on motion estimates. [Texture compression](research/arena/latent_textures.py) uses a shared MLP to reconstruct material scans from compressed features.

## Training

Install Python 3.11 or later and the [build tools](docs/build.md) for your platform. Run this from the project root.

```sh
python3 train.py
```

MLX trains every model on Apple silicon and reuses completed runs. On [Linux with NVIDIA CUDA](docs/training.md#linux-with-nvidia-cuda), it trains every stage with available inputs. The browser and Vulkan builds include trained models.

## Run Frontline

The Mac builds need macOS 14 or later, the Xcode command-line tools, CMake 3.28 or later and Ninja.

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

### Vulkan on Linux

On x86-64 Linux, install Clang 19 or newer, CMake, Ninja, Python, Rust with Cargo and the [Vulkan 1.3 development files](docs/build.md#vulkan-on-linux). Render all three modes without a display using a fresh output directory.

```sh
CC=clang cmake -S . -B build/vulkan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNEU_BUILD_VULKAN=ON
cmake --build build/vulkan --target neu_vulkan
build/vulkan/bin/neu_vulkan --output build/vulkan/frames
```

For the [desktop player](docs/build.md#vulkan-on-linux), add `-DNEU_VULKAN_DESKTOP=ON` when configuring and build the `neu_player_vulkan` target.

### Browser WebGPU and WebGL2

Install [Emscripten](docs/browser.md) on the build Mac. Open [localhost:8000](http://localhost:8000/) after starting the server. The default, [auto](http://localhost:8000/?gpu=auto), tries WebGPU first and falls back to WebGL2. Both start in Neural Radiance. [WebGL2 at 30 FPS](http://localhost:8000/?gpu=webgl2&fps=30) limits drawing while keeping the simulation at 60 Hz. Use [gpu=webgpu](http://localhost:8000/?gpu=webgpu) or [gpu=webgl2](http://localhost:8000/?gpu=webgl2) to force a renderer.

```sh
cmake --preset release -DNEU_BUILD_BROWSER=ON -DNEU_BROWSER_MODELS="$PWD/assets/arena/browser"
cmake --build --preset release --target app_browser
python3 tools/browser.py --serve 8000
```

The desktop players support [LAN multiplayer](docs/play.md). The browser version plays locally with bots.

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
