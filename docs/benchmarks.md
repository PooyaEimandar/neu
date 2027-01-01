# Benchmarks

`neu_bench <name>` runs one benchmark and prints one line of results, with a checksum of what it computed. Lower times are better.

```sh
build/release/bin/neu_bench world.sees        # also world.squad, world.squad.learned, world.view
build/release/bin/neu_bench net.session
build/release/bin/neu_bench frame.frontline   # also frame.frontline-volume, frame.frontline-plain
```

The other names are `memory.anchors`, `render.collapse`, [`render.ragdoll`](#fallen-robots), [`render.fracture`](#breaking-scenery), `mesh.load` and `shader.text`, the shaders as the renderer compiles them. The `frame.*` names take `@medium`, `@low` or `@minimum` for the lower tiers. GPU benchmarks read the trained models from `local/arena`; a second argument replaces `local`. With a folder as the third argument they write every 60th frame there as a PPM file, or every n-th with a fourth. [`compare_backends.py`](webgpu.md#tests) uses that. `neu_bench_webgpu` is the same program on WebGPU. There the call does not wait for the GPU, so only `gpu_p50_ms` and `encode_p50_ms` mean something.

A `frame.*` line gives medians over 600 frames, in milliseconds: `gpu_p50_ms` for the GPU (`gpu_p10_ms` is its tenth percentile), `call_p50_ms` for the whole render call, `cpu_p50_ms` for the call without the GPU's time, and `encode_p50_ms` for the CPU's work up to the commit. Its checksum covers every frame, so two builds with the same `check` drew the same pictures. Run the two builds in turn, at least five times, on an idle computer. On a busy one a run can land on the efficiency cores, where `encode_p50_ms` is three times as long with the same program.

`tools/same_code.py` shows without running anything that a change left the code of a frame alone. It compares the machine code of two builds, function by function, and explains itself with `--help`.

GPU tests time single stages without a display: `volume_pass_times` (each Neural Radiance stage in three views) and `mesh_pass_times` (the mesh stage) in `neu_metal_tests`, and `team_simulation_times` (the ten slowest simulation ticks of the 2,400-tick script, without rendering) in `neu_player_tests`. `frontline_render_budget`, `team_render_budget` and `volume_team_render_budget` in `neu_player_tests` replay scripted runs without a window and check the GPU render budget; they cannot show displayed FPS. All are opt-in:

```sh
python3 tools/neu.py release neu_metal_tests volume_pass_times --ignored
python3 tools/neu.py release neu_player_tests team_simulation_times volume_team_render_budget --ignored
```

## Fallen robots

Compare the live solver with the original four-pass reference. Each run covers the same 600 starting poses for 360 ticks, reversing the order every four falls. The default fires six shots starting at tick 60, at 20-tick intervals. The delayed test fires at ticks 150 and 270. Both runs target the same parts with the same offsets and impulses relative to their current positions.

```sh
build/release/bin/neu_bench render.ragdoll-compare --no-shots
build/release/bin/neu_bench render.ragdoll-compare
build/release/bin/neu_bench render.ragdoll-compare --delayed
```

Each tick has eight substeps. Each substep solves velocity and displacement separately, with four passes each. The solver groups consecutive contacts for the same pieces once per tick and reuses those groups for all 64 sweeps. It updates poses between substeps and computes the lowest corner on level ground directly from the box axes. Near ramps it still checks all eight corners. The live solver also skips friction for unloaded contacts, skips unchanged joint stops and handles flat ground with a simpler friction calculation.

`steps` counts active ticks and `short` counts ticks using two passes. `scores` counts GNN evaluations and `skipped` counts verified zero-change contact updates. `total_ms` includes initialisation, shots and sleeping ticks. `check` and `full_check` cover final poses and surviving joints. `different_joints` counts falls whose final joint masks differ. Both four-pass comparisons fail on any shortened tick or difference in joint masks, pose checksums or active tick counts.

These CPU times are from a paired release run with the optional GNN enabled on an Apple M2 Max, excluding rendering. Both columns include the shared solver optimisations.

| Scenario | Reference | Live solver | Time saved | Different joint masks |
| --- | ---: | ---: | ---: | ---: |
| Ordinary falls | 3.67 s | 3.28 s | 10.7% | 0/600 |
| Six rapid follow-up shots | 8.84 s | 7.69 s | 13.0% | 0/600 |
| Two delayed follow-up shots | 7.88 s | 6.99 s | 11.3% | 0/600 |

Use `render.ragdoll` or `render.ragdoll-plain` to run just the live solver or reference. `render.ragdoll-short` forces two passes even during impacts. `render.collapse` exercises the separate multiplayer fall.

### Graph-guided contacts

Configure with `-DNEU_RAGDOLL_GNN=ON` to use the [GNN](training.md#fallen-robot-physics) in local matches, including the browser. Multiplayer keeps its existing fall simulation. Both comparisons are available in a normal release build.

```sh
build/release/bin/neu_bench render.ragdoll-graph-compare --delayed
build/release/bin/neu_bench render.ragdoll-approx-compare --delayed
```

After one second without impacts or nearby support changes, the graph can suggest checking for redundant work if no weakened joint remains attached. The solver still computes each contact impulse in order. When its change is exactly zero on all three axes, the solver can skip updating the two pieces' velocities and spins. Every contact is checked again on the next pass. A wrong prediction can only affect how much work the solver does.

The solver now evaluates the graph only when two pieces touch and reuses its hint for up to eight ticks. Hits and nearby support changes clear the hint. On the delayed test, evaluations fell from 48,418 to 5,920. The solver skipped 2,543,037 redundant updates and all 600 final poses and joint masks matched the reference.

To isolate the cost of the graph, a separate paired benchmark alternated the previous and current live solvers on the same falls. Median CPU time over three delayed-shot runs on the M2 Max fell from 7.461 s to 6.918 s with the graph enabled, a 7.3% reduction. With the graph disabled it fell from 7.439 s to 6.914 s. The shared physics changes account for the gain. The difference between the two current modes is within run-to-run variation, so the graph remains off by default.

The approximate benchmark alone lets the graph shorten a tick to two passes. It shortened 25,152 ticks and changed the surviving joints in 58 of 600 falls. Small differences in how the parts land can change the leverage of the next hit. Returning to four passes on impact cannot undo the earlier drift.

## Breaking scenery

One [shared GNN](training.md#freight-cases-lamps-and-lcds) runs on the CPU when a hit damages a case, lamp or LCD. Each object retains four bits of wear per node after its impact marks expire. A release stores eight response bytes, so later impacts cannot redirect airborne pieces. Metal, Vulkan, WebGPU and WebGL2 read the same launch data for debris, shadows and reflections.

`build/release/bin/neu_bench render.fracture` cycles through 524,288 predictions across the three shapes with varying prior wear. The median of five release runs on an Apple M2 Max was 142 ns per prediction. This measures inference only. Impact handling, packing and drawing cost extra.

| Object | What breaks | Rendered pieces |
| --- | --- | ---: |
| Freight case | Earlier hits weaken corners and open seams. The fourth removes cover and releases the panels. | 48 |
| Lamp | The first breach cuts power and releases a hanging strip. Direct hits and accumulated wear can tear other sections. | 12 initially, then 6 per hit that opens more sections |
| LCD | Cracks spread across the glass on the first hit. The second blacks out the display and releases 12 shards. Hits three through eight each release six more. | 48 total |

The counts exclude sparks and dust. Permanent damage follows the ordered impacts. The model influences the appearance of the damage and how pieces move. The existing hit counts and circuit rules determine collision and power, and the network protocol is unchanged.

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
