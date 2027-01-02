# Benchmarks

`neu_bench <name>` runs one benchmark and prints one line of results, with a checksum of what it computed. Lower times are better.

```sh
build/release/bin/neu_bench world.sees        # also world.squad, world.squad.learned, world.view
build/release/bin/neu_bench net.session
build/release/bin/neu_bench frame.frontline   # also frame.frontline-volume, frame.frontline-plain
```

The other names are `memory.anchors`, `render.collapse`, [`render.ragdoll`](#fallen-robots), [`render.fracture` and `render.turbine`](#breaking-scenery), `mesh.load` and `shader.text`, the shaders as the renderer compiles them. The `frame.*` names take `@medium`, `@low` or `@minimum` for the lower tiers. GPU benchmarks read the trained models from `local/arena`; a second argument replaces `local`. With a folder as the third argument they write every 60th frame there as a PPM file, or every n-th with a fourth. [`compare_backends.py`](webgpu.md#tests) uses that. `neu_bench_webgpu` is the same program on WebGPU. There the call does not wait for the GPU, so only `gpu_p50_ms` and `encode_p50_ms` mean something.

A `frame.*` line gives medians over 600 frames, in milliseconds: `gpu_p50_ms` for the GPU (`gpu_p10_ms` and `gpu_p95_ms` give the tenth and 95th percentiles), `call_p50_ms` for the whole render call, `cpu_p50_ms` for the call without the GPU's time, and `encode_p50_ms` for the CPU's work up to the commit. Its checksum covers every frame, so two builds with the same `check` drew the same pictures. Run the two builds in turn, at least five times, on an idle computer. On a busy one a run can land on the efficiency cores, where `encode_p50_ms` is three times as long with the same program.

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

One [shared GNN](training.md#cases-lamps-lcds-and-turbines) runs on the CPU when a hit damages a case, lamp, LCD or turbine. Each object retains four bits of wear per node after its impact marks expire. Each detached panel keeps its own launch time and strain. Each rotor keeps nine blade loads and the indices of the struck blades. Metal, Vulkan, WebGPU and WebGL2 read the same launch data for debris, shadows and reflections.

`build/release/bin/neu_bench render.fracture` cycles through 524,288 predictions across cases, lamps and LCDs with varying prior wear. On an Apple M2 Max, five release runs gave a median of 141 ns per prediction before adding turbine support and 143 ns afterwards. The new `render.turbine` benchmark measured 232 ns for a nine-blade prediction. This measures inference only. Impact handling, packing and drawing cost extra.

| Object | What breaks | Rendered pieces |
| --- | --- | ---: |
| Freight case | Hits two and three can free one outer plate each. Hit four removes cover and releases the remaining pieces. | 48 total |
| Lamp | The first breach cuts power and releases a hanging strip. Direct hits and accumulated wear can tear other sections. | 12 initially, then 6 per hit that opens more sections |
| LCD | Cracks spread across the glass on the first hit. The second blacks out the display and releases 12 shards. Hits three through eight each release six more. | 48 total |
| Turbine | An off-centre strike shears a blade and bends neighbouring roots. A second strike or a hub hit stalls the rotor. | 48 per strike until stalled |

The counts exclude sparks and dust. Permanent damage follows the ordered impacts. The model influences the appearance of the damage and how pieces move. The existing hit counts and circuit rules determine collision and power, and the network protocol is unchanged.

### Damage replay

Run these from the repository root after building the corresponding targets.

```sh
build/release/bin/neu_bench frame.frontline-volume@low:bilinear+damage
build/release/bin/neu_bench_vulkan frame.frontline-volume@low:bilinear+damage
python3 tests/tools/test_browser.py build/release/site --benchmark-damage webgpu
python3 tests/tools/test_browser.py build/release/site --benchmark-damage webgl2
```

The comparison used release builds on one Apple M2 Max. The baseline includes the same robot and rifle physics. Both builds used Low Neural Radiance. Native runs used bilinear upscaling. Each run warmed up for 30 frames and timed 600 frames over two cycles of a case breaking, turbines spinning down and a robot falling. The table reports the median of five runs per build, alternating the order. The timer covers rendering and excludes the simulation.

| Native GPU time in ms | Before p50 | After p50 | Before p95 | After p95 |
| --- | ---: | ---: | ---: | ---: |
| Metal | 1.628 | 1.668 | 3.627 | 3.597 |
| Vulkan via MoltenVK | 2.671 | 2.970 | 6.122 | 6.074 |

Individual Metal medians ranged from 1.57 to 1.77 ms before and 1.61 to 1.84 ms after. Vulkan varied more, from 2.19 to 3.51 ms before and 2.20 to 3.70 ms after. Those ranges overlap. Vulkan ran through MoltenVK on macOS, so the results do not establish performance on a Linux GPU.

In separate captures of 32 matching frames per build, the mean absolute difference between Metal and Vulkan was 0.012 per colour channel on a 0–255 scale in both builds. Small differences persisted across Metal runs even on the original build.

In Chrome on the same Mac, both builds drew a 640 × 360 world into a 1920 × 1080 buffer at a 60 FPS target. A script froze the bots and used mouse input to strip a case, break it, hit a blade, stall the turbine and shoot a robot. It let recoil settle for 24 ticks before measuring at least 120 canvas submissions per scene. These windows measure the effects after impact and exclude the initial hit. The table reports the median across five scenes in each of two runs with opposite build orders.

| Chrome, before → after | FPS | Frame p50 (ms) | Frame p95 (ms) | GPU query p50 (ms) | GPU query p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| WebGPU | 59.99 → 60.00 | 16.70 → 16.70 | 17.45 → 17.70 | 3.21 → 3.34 | 5.96 → 5.90 |
| WebGL2 | 60.00 → 60.00 | 16.70 → 16.70 | 17.25 → 17.65 | 16.67 → 14.46 | 18.94 → 15.70 |

Frame intervals measure time between canvas submissions. GPU queries use the HUD’s WebGPU timestamps or WebGL2 elapsed-time queries. Their scopes differ and the latter can include pipeline waits. Compare each backend with its own baseline. The WebGL2 median query dropped by 2.55 ms in the first run and only 0.36 ms in the reverse run. WebGPU’s change switched sign. Neither result establishes a browser speedup. These desktop runs do not measure phone performance.

### Armour, secondary damage and reflection changes

The next comparison used the build above as the baseline on the same M2 Max. The new build adds armour displacement, falling lamp clips, learned floor reflectance and particle speed. Native timings cover five paired runs of the same 600-frame replay. Chrome ran the five scenes once per build in a headless profile with simulated pointer lock. Both browser builds stayed near 60 FPS.

| Renderer | Measurement | Median (ms), before → after | p95 (ms), before → after |
| --- | --- | ---: | ---: |
| Metal | GPU time | 1.563 → 1.677 | 3.419 → 3.654 |
| Vulkan via MoltenVK | GPU time | 1.926 → 1.935 | 2.543 → 5.054 |
| WebGPU | Canvas interval | 16.70 → 16.70 | 17.50 → 17.60 |
| WebGL2 | Canvas interval | 16.70 → 16.70 | 17.60 → 17.40 |

Vulkan p95 ranged from 2.20 to 6.04 ms before and 2.19 to 6.10 ms after. One pair rose by 2.73 ms. The median change within pairs was −0.01 ms. The data cannot establish a repeatable slowdown. Across 63 matching frames, Metal and Vulkan differed by a mean of 0.012 per colour channel on a 0–255 scale.

The replay covers cases, turbines and robots. A separate browser check shoots a cabinet lamp and verifies that the clip cracks the screen underneath. The table excludes that sequence and does not isolate inference cost or predict phone performance.

### Chain reactions and overlapping bounce

Append `+chain` in place of `+damage` to replay the workshop sequence four times. Within each 150-frame cycle, the fourth shot breaks the case at frame 50, the fastener hits the lamp at 76 and the retaining clip cracks the LCD at 103. Set `NEU_FRAME_TRACE=1` to print each timed frame’s GPU, render-call and encoding times after the replay. The browser benchmark includes the chain as its sixth scene and checks that the LCD took damage.

The comparison below uses the preceding armour build as the baseline. Both builds ran on the same M2 Max. Native figures are the medians of five paired 600-frame `+damage` runs. Browser figures use the five shared scenes in headless Chrome with simulated pointer lock, twice per build on WebGPU and three times on WebGL2. Each browser column gives the median across scene runs. Browser intervals measure canvas submissions, including the frame cap.

| Backend | Time in ms | p50 before → after | p95 before → after |
| --- | --- | ---: | ---: |
| Metal | GPU | 4.29 → 4.38 | 8.87 → 8.83 |
| Vulkan via MoltenVK | GPU | 5.91 → 5.86 | 10.66 → 10.65 |
| WebGPU | Canvas interval | 16.70 → 16.65 | 17.45 → 17.55 |
| WebGL2 | Canvas interval | 16.70 → 16.70 | 17.50 → 17.40 |

Vulkan p95 ranged from 6.36 to 14.22 ms before and 5.94 to 13.64 ms after. In each build, just 3 of the slowest 150 frames across 3,000 samples coincided with the 80 case and turbine hits. Peaks moved between scenes and runs. These measurements show no repeatable spike on an impact and leave the cause of the wider variation open. WebGL2 GPU queries also varied widely, so use the canvas intervals here to judge pacing.

In a separate `+chain` run the lamp and LCD broke on all four backends. The Metal and Vulkan captures differed by a mean absolute 0.026 per colour channel on a 0–255 scale across 21 matching frames. The original five-scene comparison excludes this new sequence.

### Frame pacing during destruction

These runs compare the chain-reaction build above with a build that warms up the first robot fall before a match, [adjusts world resolution](scaling.md#player-flags) during play and reduces WebGL2 lighting and reflection work. Both used Low Neural Radiance on the same M2 Max. The packaged model data matched byte for byte. The smaller world can look softer under load. Texture dimensions, mip chains and filtering stayed the same.

| Renderer | GPU p50 in ms, before → after | GPU p95 in ms, before → after | Peak GPU in ms, before → after |
| --- | ---: | ---: | ---: |
| Metal | 1.99 → 1.73 | 3.86 → 3.57 | 14.30 → 6.44 |
| Vulkan via MoltenVK | 4.63 → 4.70 | 5.90 → 6.02 | 215.36 → 7.07 |
| WebGPU | 3.57 → 3.65 | 5.90 → 6.03 | 7.34 → 11.73 |
| WebGL2 | 15.45 → 11.96 | 19.14 → 17.09 | 44.19 → 59.67 |

Native results use ten alternating pairs of 600 measured frames per renderer after 30 warm-up frames. Five pairs used a fixed world. In the other five the new build used a 12.5 ms GPU target and stayed at 640 × 360 throughout. The table uses medians of per-run percentiles and the highest single sample. The Vulkan baseline had two outliers over 100 ms in one run. Its p95 changed little. The data does not establish a repeatable Vulkan speedup.

Metal’s first fallen-robot frame took 8.40 → 1.67 ms on the GPU. Vulkan’s took 6.22 → 6.21 ms, with mixed results between batches. Across 6,000 frames, native render calls including queue waits exceeded 16.67 ms on 5 → 0 frames for Metal and 33 → 6 for Vulkan. The longest new calls took 6.73 and 22.62 ms respectively. These timings exclude simulation and the extra practice fall during startup. At fixed resolution, 21 matching captures per backend differed from the baseline by less than 0.002 per colour channel on average on a 0–255 scale.

Headless Chrome ran the six damage scenes twice per build in alternating order with simulated pointer lock and a 60 FPS cap. Each scene recorded at least 120 canvas submissions. The table gives medians across the 12 scene runs and the highest query. Both APIs averaged about 60 FPS. Median canvas p95 was 17.35 → 17.40 ms on WebGPU and 17.10 → 17.30 ms on WebGL2. Neither API had a gap over 25 ms. Canvas submission intervals include the cap and cannot establish when a physical display showed a frame.

WebGPU stayed at 640 × 360. WebGL2 stepped down as far as 384 × 216. In a separate 640 × 360 comparison with adaptive resolution disabled, WebGL2 GPU p50 improved from 16.05 to 13.54 ms while p95 rose from 17.60 to 19.07 ms. The peak query reached 72.61 ms during the lamp and LCD sequence. The fixed-size result shows a median gain with variable tail latency. Asynchronous timer queries and canvas intervals measure different parts of the pipeline.

To repeat the comparison, use the damage replay commands above with the following options.

- Native benchmarks keep the selected resolution by default. Set `NEU_FRAME_BUDGET_MS=12.5` to enable adaptation and `NEU_FRAME_TRACE=1` to record each GPU and render-call time.
- Browser damage benchmarks use live adaptation by default. Append `--fixed-resolution` for the control run. The output includes maximum intervals and counts above 25 ms.
- For a forced transition, use `NEU_FRAME_BUDGET_MS=1` or add `&--frame-budget&1` to a browser game URL. This exercises the smaller world without changing the texture pack.

### Mobile replay

Run `python3 tests/tools/bench_mobile.py build/release/site` to generate local `bench-webgl2.html` and `bench-webgpu.html` beside the game. Serve that directory on a test network. WebGPU requires a secure context. Open either page in landscape and leave it in the foreground. The replay uses the virtual controller, targets 30 FPS on Low and reports canvas intervals across four shots and both secondary contacts. The page reports a missed LCD as a failure.

In a Chrome touch viewport (844 × 390 CSS pixels at 2× on the Mac), both APIs reached 30 FPS, with p95 intervals of 34.0 ms for WebGPU and 34.2 ms for WebGL2. At a 60 FPS target on the same emulated screen, both builds held about 60 FPS. The p95 intervals were 16.8 → 16.8 ms for WebGPU and 17.4 → 17.6 ms for WebGL2. These figures describe desktop emulation. Physical phone timing remains unverified.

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
