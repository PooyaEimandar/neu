# Training

On an Apple silicon Mac with Python 3.11 or later and the [desktop build tools](../README.md#run-frontline), run this from the project root.

```sh
python3 train.py
```

The [trainer](../train.py) installs dependencies, generates examples and trains every model below, including **Neural Radiance**. A full run can take hours. Allow at least 15 GB for temporary captures, plus space for the build and models.

Run the same command again to reuse completed models in `local/arena`. [Build Frontline](../README.md#run-frontline) after training. The [browser build](browser.md) can also use the bundled models.

## Linux with NVIDIA CUDA

Use x86-64 Linux, Python 3.11 or later with `venv`, the [Linux build tools](build.md#vulkan-on-linux) and an NVIDIA driver compatible with CUDA 13. We tested Python 3.13 and MLX 0.32.0 on an RTX PRO 4500. The launcher installs [MLX for CUDA](https://ml-explore.github.io/mlx/build/html/install.html) and the required CUDA headers in `build/arena-env`. Each trainer checks that a matrix multiplication runs on the GPU.

```sh
python3 train.py
```

A fresh checkout can train materials, spatial lighting, robot movement and bots. Spatial training recovers the original light samples from the bundled field. For a quick check use `python3 train.py --only material`.

The reference tracer still runs on Metal. To train Neural Radiance and the map, temporal filtering, scene memory, shadows, gear lighting or upscaling, set `NEU_CAPTURES` to the directory containing the Metal captures. Keep the relative paths listed in [CAPTURES](../research/arena/train_frontline.py). For example, the temporal trainer reads `temporal-01/train.f16` and `temporal-01/validation.f16`. The default capture directory is `local/captures`, or `$NEU_LOCAL/captures` for a separate run. Missing captures are reported and skipped. Selecting a missing stage with `--only` stops with the list of inputs it needs.

## Models

Each script includes its training instructions. Only the exported weights are needed to play.

| Model | Training script |
| --- | --- |
| Material | [train_light.py](../research/arena/train_light.py) |
| Neural Radiance field | [build_frontline_world.py](../research/arena/build_frontline_world.py) |
| Map network | [build_map.py](../research/arena/build_map.py) |
| Embedded light field | [build_frontline_spatial.py](../research/arena/build_frontline_spatial.py) |
| Temporal filter and scene memory | [train_temporal.py](../research/arena/train_temporal.py) |
| Upscaler | [temporal_upscale.py](../research/arena/temporal_upscale.py) |
| Bots | [train_bots.py](../research/arena/train_bots.py) |
| Robot movement | [train_gait.py](../research/arena/train_gait.py) |
| Robot shadows | [train_caster.py](../research/arena/train_caster.py) |
| Weapon and robot lighting | [train_gear_light.py](../research/arena/train_gear_light.py) |

The player also reads older model names such as `light.nfl` and `map.nfm`. Current filenames take precedence.
