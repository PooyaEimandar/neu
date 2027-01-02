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

A fresh checkout can train materials, spatial lighting, robot movement, the fallen robot network, case, lamp, LCD and turbine debris, and bots. Spatial training recovers the original light samples from the bundled field. For a quick check use `python3 train.py --only material`.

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
| Fallen robot contacts | [train_ragdoll.py](../research/arena/train_ragdoll.py) |
| Freight case, lamp, LCD and turbine debris | [train_fracture.py](../research/arena/train_fracture.py) |
| Robot shadows | [train_caster.py](../research/arena/train_caster.py) |
| Weapon and robot lighting | [train_gear_light.py](../research/arena/train_gear_light.py) |
| Bounced light, contact shadows, armour, reflections and impact effects | [train_transport.py](../research/arena/train_transport.py) |

The player also reads older model names such as `light.nfl` and `map.nfm`. Current filenames take precedence.

## Cases, lamps, LCDs and turbines

Run `python3 train.py --only fracture` to train the shared model. The default training run includes it. Rebuild to use the local export in `fracture-03/fracture_v3.neuf`. A fresh checkout uses the [1,272-byte bundled model](../assets/arena/fracture_v3.neuf).

The trainer applies successive impulses to a damped spring simulation. Eight nodes represent the corners of a case, a row of diffuser sections or two rows of four LCD cells. A turbine uses a ring of nine blade roots. Prior damage weakens springs and mounts. The model reads the direct impulse, four rounds of neighbour averages, the type of structure and the support and wear at each node and its neighbours. The same 24-unit ReLU layer and output weights predict peak deflection for all four shapes.

The bundled model trained on 7,168 examples per shape. Each validation example came from a separate impact sequence. The errors below compare predicted deflection with the spring simulation on a scale of 0 to 1.

| Structure | Validation examples | Mean absolute error | 95th percentile absolute error |
| --- | ---: | ---: | ---: |
| Case | 1,024 | 0.0272 | 0.0671 |
| Lamp | 1,024 | 0.0259 | 0.0769 |
| LCD | 1,024 | 0.0160 | 0.0407 |
| Turbine | 1,024 | 0.0076 | 0.0215 |

Adding the turbine kept the model at 1,272 bytes. Compared with the previous model, mean error went up from 0.0258 for cases and 0.0231 for lamps. It went down from 0.0172 for LCDs. The solver still decides when cover stops blocking shots and when a turbine stalls.

After training and rebuilding, run `build/release/bin/neu_render_tests --ignored fracture_graph_matches_mlx` to compare C inference with the exported MLX predictions.

## Bounced light and contact shadows

Six four-unit ReLU networks ship as inline coefficients. With MLX and NumPy installed, run `python3 research/arena/train_transport.py` to fit and validate them. Use `--only dent reflection ejection` for the three impact and reflection models. Add `--write` to refresh the C header for armour and the Metal and GLSL shader sources, then rebuild. Vulkan and WebGPU use the shaders translated from Metal.

Each fit uses 57,344 synthetic samples and holds out 8,192. For the first three models, absolute errors measure the fraction of light blocked on these reference shapes. They do not measure final image error in the arena.

| Prediction | Reference | Previous mean error | MLP mean error | MLP p95 error |
| --- | --- | ---: | ---: | ---: |
| Case occlusion | Solid angle of a rectangular face | 0.0547 | 0.0041 | 0.0112 |
| Fallen mesh contact | 128 samples around a projected ellipse | 0.0868 | 0.0684 | 0.1687 |
| Debris contact | Solid angle of a fragment above the floor | 0.2078 | 0.0078 | 0.0216 |

### Armour, reflections and particle launch speed

The following errors are relative to synthetic reference calculations. The baselines use a rigid plate, a smooth Fresnel response and a fixed speed multiplier, respectively. The table uses millimetres for the dent and unitless coefficients for the other two outputs.

| Prediction | Reference | Baseline mean error | MLP mean error | MLP p95 error |
| --- | --- | ---: | ---: | ---: |
| Retained dent depth (mm) | 80 integration steps of a yielding spring | 10.84 | 0.73 | 2.57 |
| Reflected light fraction | 128 GGX samples with Smith masking | 0.0320 | 0.0063 | 0.0209 |
| Particle speed multiplier | RMS speed over 64 inclined facets | 0.1632 | 0.0234 | 0.0569 |

The CPU predicts a dent once per armour contact. The shaders use the stored displacement in every mode. The reflection model runs in Neural Radiance. The impact model runs in both neural modes and scales the initial particle velocity. Gravity, bounce and damage timing remain procedural.

## Fallen robot physics

Local matches always run four passes. The [optional GNN](benchmarks.md#graph-guided-contacts) uses a prediction of low one-tick error as a hint to check for unchanged impulses between pieces. Only the benchmark can use that prediction to drop two passes.

Run `python3 train.py --only ragdoll` to train just the graph network. It is also part of the default run. The benchmark generates the examples locally in both arenas. No graphics capture is needed. The build uses the trained `ragdoll-01/ragdoll.neuj` through the usual embedded model link, or the bundled [408-byte model](../assets/arena/ragdoll.neuj) on a fresh checkout.

The 14 rigid pieces are nodes. Each pin and contact between two pieces sends a message in both directions. Each node supplies its speed, rotational speed at its outer edge, change in motion during the second solver pass, fixed contact count and largest correction speed. The same C code sums neighbouring features for training, play and benchmarking. A shared layer with eight ReLU channels combines each piece’s own features with the sums. Max pooling across pieces and a linear output give one score for the robot.

Training captures a fresh graph for each example. During play, the solver only needs the hint when pieces touch one another. It can reuse the hint for up to eight ticks including the first. A hit or a change in nearby support clears it. The solver always checks the current impulse before skipping work.

The trainer compares two and four passes from the same state. Its error estimate combines translation, a bound on corner motion due to rotation and velocity differences over one substep. Training, calibration and testing each get 480 different falls. Only ticks eligible for a shorter solve produce examples. The trainer allows up to 0.75% of the selected calibration ticks to exceed 3 mm, aiming to keep that share below 1% on unseen falls. The [benchmark](benchmarks.md#fallen-robots) measures complete falls, where differences can accumulate.

For comparison, the trainer also fits the same network with all neighbour messages set to zero. It ranks the test ticks with this second network and with a speed-only rule. Each comparison selects as many ticks as the graph did. These comparisons have no effect on the exported weights.

The bundled model selected two passes on 11,406 of 22,746 eligible test ticks across 348 falls. On 61 of the selected ticks (0.53%), the estimated one-tick error exceeded 3 mm. The simpler network did slightly better on this split. The test shows a benefit over the speed rule and leaves the value of neighbour messages open.

| Selection rule | 95th percentile of estimated error |
| --- | ---: |
| Speed only | 5.46 mm |
| Network trained without neighbour messages | 1.19 mm |
| Graph network | 1.29 mm |

The trainer writes held-out results to `run.json` and examples for the C comparison to `check.bin`. After rebuilding with those weights, run `build/release/bin/neu_render_tests --ignored fall_graph_matches_mlx`.
