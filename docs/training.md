# Training

On an Apple silicon Mac with Python 3.11 or later and the [desktop build tools](../README.md#run-frontline), run this from the project root.

```sh
python3 train.py
```

The [trainer](../train.py) installs dependencies, generates examples and trains every model below, including **Neural Radiance**. A full run can take hours. Allow at least 15 GB for temporary captures, plus space for the build and models.

Run the same command again to reuse completed models in `local/arena`. [Build Frontline](../README.md#run-frontline) after training. The [browser build](browser.md) can also use the bundled models.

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
