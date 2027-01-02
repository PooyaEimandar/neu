# Play

The player needs Metal 3.1 and one trained model, `local/arena/frontline-light-01/light.neul`. Neural Radiance also needs `local/arena/frontline-07/map.neum` and a field, `world.neuv` or the packed `world.neup`, in one of `frontline-volume-10` to `-05`, `-02` or `-01`. It loads the newest valid one: `-10` holds the codebook field and `-09` the light-transfer field it was made from; `-08` to `-05` are two such pairs, learned from earlier surfaces; the older ones were learned from the former light, and those in `-03` and `-04` are no longer read. The menu disables Neural Radiance when they are missing. The player reads models from `$NEU_LOCAL/arena`, else from an `arena` folder beside the app bundle, else from `local/arena` in the source tree. [Training](training.md) links to each model’s training script.

```sh
cmake --build --preset release --target app   # builds and signs local/NeuPlayer.app
open "local/NeuPlayer.app"
```

The `app` target uses `iconutil` and `codesign` from the command-line tools. ImageMagick (`magick`) is optional and only redraws the icon. `-DNEU_APP=<path>.app` packages the player somewhere else.

The game also runs [in a web page](browser.md), with the same modes and models.

**Frame rate and V-Sync.** In Options, click **30** or **60** to change the rendering target before playing or while paused. Native apps also offer **No Sync** to remove the frame limit. Set **V-Sync** independently to **On** for display synchronization or **Off** for immediate presentation. For fully uncapped native rendering choose **No Sync** and **Off**. Browser V-Sync always reads **On - Locked**. The simulation stays at 60 Hz. These settings last for the session, including new rounds.

**Physics time.** **PHYS** beside FPS shows the CPU time spent on falling and fallen robots per simulation tick, in milliseconds. It includes starting falls, testing shots against bodies and settling the pieces. The average covers ten ticks, including idle ticks. It excludes bot decisions, networking and rendering.

**Choosing a mode.** In **Options**, pick a mode with **0**, **1** or **2** and press **Return** to play. **Esc** returns to the menu. Without a mode flag the player starts in Neural Shading.

| Mode | Renderer |
| --- | --- |
| 1 · Neural Shading | A network shades each pixel of the ray-traced 720p arena live; MetalFX upscales it to 1080p |
| 2 · Neural Radiance | A network decodes the arena's light from codes stored on its surfaces, with temporal filtering and scene memory |
| 0 · No Neural | No network draws. The same ray-traced arena, where each material scatters a fixed share of the light, the weapon and the robots keep the light baked into their meshes, the robots cast their meshes, and small frames are stretched |

Neural Radiance uses the light-transfer field to give wall strips more influence than the distant ceiling lights. Switch between **0** and **2** at the South Start doorway to see the light change on the 01 wall, the rifle and the floor. Shooting out a strip removes its contribution. The modes share the same meshes and surface scans.

The keys also work during a match, and the round goes on. **0** turns the networks off and, pressed again, back to the mode that was on, to compare the two. Everything is loaded beforehand, so the frame of a switch takes at most about 0.4 ms longer than the others. Without networks a frame takes about a third less GPU time than Neural Shading's: 2.6 instead of 4.0 ms at High, 1.1 instead of 1.7 ms at Low.

**The arena.** Frontline is a 36 × 42 m indoor arena with protected starts at the north and south ends. Five routes lead to the middle through Workshop, Service, Center, Turbine pit and Gallery. [Repository layout](layout.md) explains how to regenerate the map and its ten solo opening runs.

**Gates.** Center starts open and Service starts closed. After a random 30–180 seconds of play, Center closes and Service opens. After another independently chosen 30–180 seconds, they switch back. The cycle repeats across rounds. If someone stands in the closing doorway, both gates wait until it clears. In LAN matches the host controls the timer.

![Frontline floor plan with the five routes from each start to the middle](frontline.svg)

**Controls.** WASD to move, hold **C** to crouch and move at half speed, mouse to aim, right-click to toggle zoom, left-click to fire in either view, **R** to reload, **N** for a new round, **G** to step through the render-layer inspector. In Neural Radiance, **H** toggles scene memory and **Y** temporal filtering.

Press **P** during play to freeze all NPCs on both teams. Press it again to resume. Human players can still move and shoot, frozen NPCs can take hits, and the round clock continues. Only the LAN host can toggle this. A new round unfreezes everyone.

In local matches, follow-up shots can break more joints on a fallen robot. A dropped rifle can also stop a shot. Hit it near one end to send it spinning, even with NPCs frozen. You can walk through the rifle and loose parts. Multiplayer keeps the previous fall behaviour with one detachable limb.

Hits on robot armour leave dents up to 25 mm deep. The last four contact slots travel with the robot parts as they move. Dents change the visible mesh and lighting. The collision mesh stays the same. Hands and dropped rifles do not dent.

The second and third hits on a freight case can tear off outer panels. The liner still blocks shots and movement until the fourth hit breaks the case. Breaking a case under a fallen robot lets the supported parts drop.

A fastener can fly out along the final shot’s path and hit another case, a lamp or a screen. Try shooting high on the workshop case with a lamp behind it. A lower hit can send the fastener into the LCD instead.

A single hit can shatter a lamp. Where the shot lands and the angle it comes from affect how the panels scatter and how long the broken lamp strip hangs from its clip.

The first hit on an LCD cracks and freezes its picture, the second cuts the picture out, and further hits knock out smaller pieces of glass. Breaking a cabinet lamp can drop a retaining clip onto the LCD below it. If the clip lines up with the glass, it lands 0.45 seconds later and counts as a hit. Shooting the LCD while the clip falls can leave the screen black when it lands.

The two turbines in the east hall can be disabled separately. A shot through the grille tears the wires and shears off a blade. The load spreads to neighbouring blades and the rotor wobbles as it turns. A second hit or a single hit to the hub cuts power, breaks the center plate and exposes the motor. The damaged rotor coasts to a stop as fragments fall to the floor. The housing stays solid.

**Friendly fire** starts on in 3v3. Press **F** in the menu or during a match to toggle it. With friendly fire off, teammates block shots without taking damage. The setting carries over to the next round and has no effect in practice. In LAN games only the host can change it. All players need protocol version 5 to connect.

**Multiplayer.** One player hosts, the others join; bots fill the empty seats. Add `--lan` to accept players from other machines on UDP port 47370.

```sh
open -n "local/NeuPlayer.app" --args --neural-radiance --host
open -n "local/NeuPlayer.app" --args --neural-radiance --join 127.0.0.1
```

The menu says where the match stands: which port a host listens on and how many have joined, or whether a client is still asking for a seat, was turned away or lost its host. A client keeps asking and starts to play as soon as it has a seat, also after the host quits and starts again. Host and clients must run the same protocol version. macOS asks once whether NeuPlayer may use the local network; without that permission (System Settings > Privacy & Security > Local Network) packets to other machines cannot leave. A shared match does not pause: it goes on while a window is in the background, dragged or resized.

For testing, `--blue` joins the host's team instead of the other one, and `--net-delay <ms> --net-jitter <ms> --net-loss <%>` worsen the link for what this side sends. A scripted host run with `--clients <n>` starts once n clients have joined. [Benchmarks](benchmarks.md#multiplayer-on-one-mac) has the two-window check.

**Bots.** The bots play a learned policy, `local/arena/bots-01/policy.neub`, on the host's CPU. A tick of a full match takes 1.5 µs with them and 0.4 µs with the scripted bots, of the 16.7 ms between ticks. They see only what a player in their seat could, react in 200 to 400 ms and take longer to settle on a distant target. Against the scripted bots they win every match, and still win 95% when given the scripted bots' slower reaction, so they may be too hard for some players: `--bots scripted` is the easier game. Without the file, the scripted bots play. Only the host runs bots. See [Learned bots](../research/arena/train_bots.py).

**Launch options.** An unknown `--` option is an error.
- `--neural-shading`, `--neural-radiance` or `--no-neural`: start in that mode; `--frontline-practice` plays Frontline solo.
- `--bots learned` or `--bots scripted`: which bots fill the seats; learned is the default.
- `--smoke-test`, `--team-soak` and the other `*-test` / `*-soak` flags: scripted runs that print a PASS or FAIL line and exit; see [Benchmarks](benchmarks.md#frame-pacing).
- `--tier minimum|low|medium|high` sets the maximum world resolution. `--frame-budget <ms>` adjusts the GPU target and `--fixed-resolution` disables adaptive resolution. See [Scaling](scaling.md#player-flags) for `--upscaler` and `--governor`.
- `--spatial-only` and `--no-memory`: start Neural Radiance without temporal filtering, or without scene memory.
- `--fps 30`, `--fps 60` (default), or `--fps no-sync` (native only) sets the initial frame limit.
- `--vsync` turns on display sync, and `--immediate` submits each frame without the player's own pacing to the 60 Hz simulation clock. NeuPlayerWebGPU has display sync on, and `--immediate` turns it off there.
- `--no-gpu-hold` turns off the GPU clock hold, the short filler work that keeps the GPU clock up during a visible team match. Without it the power governor can stretch a 4 ms Neural Radiance frame to 11 ms and more. `--vsync` and `--immediate` also turn it off. NeuPlayerWebGPU has it in Neural Shading too, and only `--no-gpu-hold` and `--immediate` turn it off there.
