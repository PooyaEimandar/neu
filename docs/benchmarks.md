# Benchmarks

`neu_bench <name>` runs one benchmark and prints one line of results, with a checksum of what it computed. Lower times are better.

```sh
build/release/bin/neu_bench world.sees        # also world.squad, world.squad.learned, world.view
build/release/bin/neu_bench net.session
build/release/bin/neu_bench frame.frontline   # also frame.frontline-volume, frame.frontline-plain
```

The other names are `memory.anchors`, `render.collapse`, `mesh.load` and `shader.text`, the shaders as the renderer compiles them. The `frame.*` names take `@medium`, `@low` or `@minimum` for the lower tiers. GPU benchmarks read the trained models from `local/arena`; a second argument replaces `local`. With a folder as the third argument they write every 60th frame there as a PPM file, or every n-th with a fourth. [`compare_backends.py`](webgpu.md#tests) uses that. `neu_bench_webgpu` is the same program on WebGPU. There the call does not wait for the GPU, so only `gpu_p50_ms` and `encode_p50_ms` mean something.

A `frame.*` line gives medians over 600 frames, in milliseconds: `gpu_p50_ms` for the GPU (`gpu_p10_ms` is its tenth percentile), `call_p50_ms` for the whole render call, `cpu_p50_ms` for the call without the GPU's time, and `encode_p50_ms` for the CPU's work up to the commit. Its checksum covers every frame, so two builds with the same `check` drew the same pictures. Run the two builds in turn, at least five times, on an idle computer. On a busy one a run can land on the efficiency cores, where `encode_p50_ms` is three times as long with the same program.

`tools/same_code.py` shows without running anything that a change left the code of a frame alone. It compares the machine code of two builds, function by function, and explains itself with `--help`.

GPU tests time single stages without a display: `volume_pass_times` (each Neural Radiance stage in three views) and `mesh_pass_times` (the mesh stage) in `neu_metal_tests`, and `team_simulation_times` (the ten slowest simulation ticks of the 2,400-tick script, without rendering) in `neu_player_tests`. `frontline_render_budget`, `team_render_budget` and `volume_team_render_budget` in `neu_player_tests` replay scripted runs without a window and check the GPU render budget; they cannot show displayed FPS. All are opt-in:

```sh
python3 tools/neu.py release neu_metal_tests volume_pass_times --ignored
python3 tools/neu.py release neu_player_tests team_simulation_times volume_team_render_budget --ignored
```

## Frame pacing

The player's scripted runs measure presentation on a real display. Use the signed release app (`cmake --build --preset release --target app`) with the screen awake and the window visible. Plug in the Mac and leave other apps idle during the run. A build or an automated browser session can connect to the window server and delay a frame by one or two refreshes.

```sh
open -n -W --stderr "$PWD/build/team-soak.log" "local/NeuPlayer.app" --args --neural-radiance --team-soak --floating-benchmark
```

| Flag | Run |
| --- | --- |
| `--smoke-test`, `--practice-test`, `--practice-soak` | Solo, one 2,400-tick lap of the scripted route |
| `--practice-endurance` | Solo, over ten minutes |
| `--team-soak`, `--team-endurance` | 3v3, 2,400 or 7,200 ticks with round changes |
| `--damage-soak` | Neural Radiance 3v3: three 120-tick sequences of case, panel and wall impacts, then a 2,400-tick match |
| `--combined-endurance` | Neural Radiance 3v3 for 38,400 ticks, with damage |
| `--aim-soak` | Neural Radiance 3v3 for 720 ticks with a 500 Hz virtual mouse, fire and reload. `--extra-views` also draws a camera view half a tick later, for a 120 Hz display |
| `--lamp-outage` | Added to a team run: five ceiling banks on the route and the strip above the south start stay dead all match. Not with `--damage-soak`, which needs that strip live |
| `--inspect` | Added to any scripted run: also steps through every inspector page and checks it |

The solo and team runs play Neural Shading unless `--neural-radiance` is added. Three window flags change where a scripted run draws: `--floating-benchmark` opens a floating preview at full size with the normal HUD, `--compact-benchmark` a small floating preview, both with a 1920 × 1080 drawable, and `--fullscreen-benchmark` goes full screen with the HUD hidden. None of them captures the mouse.

Check the log for the final `PASS` line. A 3v3 run must show every tick, average at least 59.9 FPS, keep the p99 frame interval at or below 16.9 ms and have no interval over 25.1 ms. In Neural Radiance it must also keep the p95 from scripted input to presentation under 25 ms and the GPU p95 at or below 13 ms. `--aim-soak` is expected to miss those 25 ms in a window, with a p95 of about 38.5 ms: it counts from the oldest event of a 500 Hz mouse, and the compositor adds its own delay. Only direct display, full screen, is expected to pass. `--practice-endurance` must last 600 s at 59.9 FPS or more with a p95 interval at or below 16.9 ms. Three seconds without a presentation aborts a run. The log line `GPU clock hold | on` confirms the default path; see [Play](play.md) for `--no-gpu-hold`.

Set `NEU_FRAME_LOG` to a file path to save one CSV row per frame: the frame number, then the tick time, input sample, GPU start and end, CPU-observed completion, render budget and presentation time, in milliseconds from the first tick. A late frame whose render finished several milliseconds before due time plus budget was delayed by the window server, not the renderer.

`python3 research/arena/verify_frontline.py [combined|damage|team|aim]` runs `--combined-endurance`, `--damage-soak`, `--team-endurance` or `--aim-soak` in Neural Radiance with the floating preview. So `aim` is expected to end with that error, as above. The script refuses a locked screen, keeps the display awake, retries once if the window was covered, and keeps every attempt's logs under `build/`. Set `NEU_PLAYER_APP` to the absolute path of another copy of the app to test it.

**Full screen.** With `--fullscreen-benchmark`, macOS sends the Metal layer straight to the display, which removes about 11 ms of compositor lead. The run starts two seconds after the transition. Before a run, turn off **True Tone** and **Automatically adjust brightness** in System Settings > Displays: while either adjusts, macOS composites the frame and shows it two refreshes late. Keep notifications, dialogs, screenshots and Mission Control off the screen, and wait about six seconds between runs. This shows whether a brightness change overlapped a run:

```sh
/usr/bin/log show --last 2m --info --style compact --predicate '(process == "corebrightnessd" AND (eventMessage CONTAINS "WP update" OR eventMessage CONTAINS "Calling brightness control")) OR (process == "WindowServer" AND subsystem == "com.apple.coreanimation" AND category == "Brightness" AND eventMessage CONTAINS "commitBrightness")'
```

**Live input.** Play a round in a normal window and press **Esc**. The `Live input to present` line covers up to 10,800 frames since the last menu, from the time of the oldest input event of each frame to its presentation. Neither this nor the scripted input time includes the mouse hardware or the panel. To measure those, film the input and the screen with a high-speed camera.

## Inspector

**G** steps through live 320 × 180 previews of the render passes in the lower right. While it is on, the frame is split into command buffers at pass boundaries, which adds overhead. **GPU** in the caption is the selected command buffer's Metal start-to-end time in milliseconds, and **CPU** the host's encoding time in microseconds. Captions sample different frames, so do not sum them.

## Multiplayer on one Mac

```sh
python3 research/arena/verify_net.py                 # the client on the other team
python3 research/arena/verify_net.py blue            # the client on the host's team
python3 research/arena/verify_net.py red 40 10 2     # 40 ms delay, 10 ms jitter, 2% loss each way
```

The script starts the signed app twice, a host and one joined client, each with its own window, 1920 × 1080 drawable and renderer, and plays the scripted 40-second team match. Each process must pass the 3v3 pacing limits above. With `NEU_NET_LOG` set, each process writes one row per tick it showed, and `research/arena/compare_net.py` matches the client's rows to the host's. It fails on any difference in the gate, the result, damage, who is out, a score or another fighter's pose, and if the client's own fighter is more than 180 mm from where the host had it. The check uses scripted players on one Mac, compares match state rather than pixels, and never switches the gate; the simulated tests in [Build and test](build.md#tests) cover the gate.
