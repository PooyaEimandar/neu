"""Integration checks for a built site, on a machine with WebGPU and WebGL2.

    python3 tests/tools/test_browser.py build/release/site
"""

import argparse
import contextlib
import math
import re
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from browser import Browser, serve

START_ERROR = "Frontline couldn't start. Reload to try again."


def wait(page, condition, timeout=25):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if page.value(condition):
            return
        time.sleep(0.05)
    raise AssertionError((condition, page.value("document.body?.innerText")))


def check(page, url, query, expected, setup="", timeout=45):
    """Wait for a rendered frame, not just the result of the feature probe."""
    script = page.call("Page.addScriptToEvaluateOnNewDocument", source=setup)
    try:
        page.call("Page.navigate", url=url + query)
        wait(page, f"location.search === '{query}' && !!document.getElementById('splash')")
        wait(page, "document.getElementById('splash')?.hidden || document.body?.dataset.status", timeout)
        state = page.value("[document.body.dataset.gpu, document.body.dataset.status]")
        timings = page.value("performance.getEntriesByType('resource').map(e => "
                             "[e.name.split('/').pop(), e.startTime, e.responseEnd])")
        files = sorted(t[0] for t in timings if t[0].partition('?')[0].endswith(('.data', '.wasm')))
        if expected is None:
            assert state == [None, "1"] and not files, (query, state, files)
            assert page.value("document.getElementById('message').textContent") == START_ERROR
        else:
            allowed = ("webgpu", "webgl2") if expected == "auto" else (expected,)
            assert state[0] in allowed and state[1] is None, (query, state, page.value("document.body.innerText"))
            version = page.value("document.getElementById('version').textContent")
            renderer = "neu_gl" if state[0] == "webgl2" else "neu"
            loaders = [name for name, *_ in timings if name.partition('?')[0] == 'models.js']
            assert len(loaders) == 1 and re.fullmatch(r'models\.js\?v=[a-f0-9]{64}', loaders[0]), timings
            names = [loaders[0].replace('models.js', 'models.data'), f"{renderer}.wasm?v={version}"]
            assert files == names, (query, files)
            # Neither loader script should delay the selected Wasm download.
            scripts = [entry for entry in timings if entry[0].partition('?')[0] in ('neu.js', 'neu_gl.js')]
            assert len(scripts) == 1 and scripts[0][0] == f"{renderer}.js?v={version}", timings
            assert next(t[1] for t in timings if t[0] == names[1]) <= scripts[0][2], timings
        print(query or "(default)", "->", state[0] or "error as expected", flush=True)
        return state[0]
    finally:
        page.call("Page.removeScriptToEvaluateOnNewDocument", identifier=script["identifier"])


def error_handling(page, url):
    """Only a game failure should bring back the splash or change the exit status."""
    page.value("""(() => {
        window.dispatchEvent(new ErrorEvent('error', {message: 'Unrelated script error'}));
        window.dispatchEvent(new PromiseRejectionEvent('unhandledrejection', {
            promise: Promise.resolve(), reason: Error('Unrelated extension error')
        }));
        Module.printErr('Error: diagnostic only');
    })()""")
    assert page.value("document.getElementById('splash').hidden && !document.body.dataset.status")
    page.value("Module.onExit(7)")
    assert page.value("document.body.dataset.status") == "7"
    assert page.value("document.getElementById('message').textContent") == "Frontline stopped. Reload to try again."

    # Both the early Wasm fetch and the model loader must report failures.
    for filename, fps in (("neu_gl.wasm", 30), ("models.data", 60)):
        script = page.call("Page.addScriptToEvaluateOnNewDocument", source=f"""
            const originalFetch = window.fetch;
            window.fetch = (file, ...args) => new URL(file, location.href).pathname.endsWith('{filename}')
                ? Promise.resolve(new Response(null, {{status: 503}})) : originalFetch(file, ...args);
        """)
        try:
            query = f"?gpu=webgl2&fps={fps}"
            page.call("Page.navigate", url=url + query)
            wait(page, f"location.search === '{query}' && document.body?.dataset.status === '1'")
            assert page.value("document.getElementById('message').textContent") == START_ERROR
        finally:
            page.call("Page.removeScriptToEvaluateOnNewDocument", identifier=script["identifier"])


def key(page, code):
    for kind in ("keyDown", "keyUp"):
        page.call("Input.dispatchKeyEvent", type=kind, code=code)


def check_separators(page):
    text = page.value("document.title + ' ' + document.getElementById('overlay').innerText")
    assert not any(mark in text for mark in ("--", "–", "—", "·")), text


def controls(page, radiance=False):
    key(page, "Enter")
    if radiance:
        wait(page, "document.body.innerText.includes('GL NR')")
        for code, mode in [("KeyH", "GL NRT"), ("KeyY", "GL NR "), ("KeyH", "GL NRM")]:
            key(page, code)
            wait(page, f"document.body.innerText.includes('{mode}')")
        for number, label in [(1, "GL NN"), (2, "GL NR")]:
            key(page, f"Digit{number}")
            wait(page, f"document.body.innerText.includes('{label}')")
    key(page, "KeyP")
    wait(page, "document.body.innerText.includes('NPCs frozen')")
    assert page.value("!document.body.innerText.includes(document.getElementById('version').textContent)")
    check_separators(page)
    wait(page, r"/\nPHYS\n\d+(?:\.\d{2})? ms\nINPUT\n/.test(document.getElementById('overlay').innerText)")
    # The scoreboard may move to its own row, but must never cover ammo.
    assert page.value("""(() => {
        const labels = [...document.querySelectorAll('#overlay .text')];
        const label = text => labels.find(v => v.textContent.includes(text) && v.offsetWidth);
        const panel = node => node.parentElement.getBoundingClientRect();
        const heading = label('12 / 12');
        const ammo = panel(heading), score = panel(label('BLUE')), metrics = panel(label('FPS'));
        const physics = label('PHYS'), input = label('INPUT');
        if (physics.parentElement !== label('FPS').parentElement ||
            physics.getBoundingClientRect().left < label('FPS').getBoundingClientRect().right ||
            physics.getBoundingClientRect().right > input.getBoundingClientRect().left) return false;
        const range = document.createRange();
        range.selectNodeContents(heading);
        return range.getBoundingClientRect().right < ammo.right && ammo.right <= metrics.left &&
               (score.top >= ammo.bottom ||
               (score.left >= ammo.right && score.right <= metrics.left));
    })()"""), "clipped ammo or overlapping HUD panels"
    for button in ("right", "left"):
        for kind in ("mousePressed", "mouseReleased"):
            page.call("Input.dispatchMouseEvent", type=kind, x=460, y=260, button=button, clickCount=1)
        time.sleep(.2)
    wait(page, "document.body.innerText.includes('11 / 12')")
    key(page, "KeyP")
    wait(page, "document.body.innerText.includes('P Freeze NPCs')")


def click_stage(page):
    for kind in ("mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", type=kind, x=460, y=260, button="left", clickCount=1)


def pointer_capture(page, url, backend, retry):
    """Require the trusted mouse gesture, including on a retry and after Esc."""
    setup = """
        const request = Element.prototype.requestPointerLock;
        window.requests = [];
        Element.prototype.requestPointerLock = function() {
            requests.push(window.event?.type);
            if (window.denyFirst && requests.length === 1)
                return Promise.reject(new DOMException('Denied', 'NotAllowedError'));
            return request.call(this);
        };
    """
    check(page, url, f"?gpu={backend}&fps=30&--tier&high&--neural-radiance", backend,
          setup + f"window.denyFirst = {int(retry)};")
    menu_pacing(page, "30")
    assert page.value("requests.length === 0 && !document.pointerLockElement")
    locked = "document.pointerLockElement === document.getElementById('stage')"
    click_stage(page)
    wait(page, "document.body.innerText.includes('12 / 12')")
    if retry:
        wait(page, "!document.getElementById('mouseHint').hidden")
        assert page.value("requests") == ["mousedown"]
        click_stage(page)
    wait(page, locked)
    key(page, "KeyP")
    wait(page, "document.body.innerText.includes('NPCs frozen')")
    click_stage(page)
    assert page.value(locked)
    assert page.value("requests") == ["mousedown"] * (1 + retry)
    # Esc is normally consumed by the browser. Test the resulting loss of
    # lock independently of the keydown path used by some browsers.
    page.value("document.exitPointerLock()")
    wait(page, "!document.pointerLockElement && document.body.innerText.includes('On - Locked')")
    click_stage(page)
    wait(page, locked)
    key(page, "Escape")
    wait(page, "!document.pointerLockElement && document.body.innerText.includes('On - Locked')")
    assert page.value("requests") == ["mousedown"] * (2 + retry)


def pointer_fallback(page, url, backend, denial):
    """A browser can expose pointer lock and then refuse to grant it."""
    check(page, url, f"?gpu={backend}&fps=30&--tier&high&--neural-radiance", backend, denial + """
        const denied = Element.prototype.requestPointerLock;
        window.requests = 0;
        Element.prototype.requestPointerLock = () => { requests++; return denied(); };
    """)
    key(page, "Enter")
    wait(page, "document.body.innerText.includes('12 / 12') || document.body.dataset.status")
    key(page, "KeyP")
    wait(page, "document.body.innerText.includes('NPCs frozen') || document.body.dataset.status")
    assert page.value("document.getElementById('splash').hidden"), page.value("document.body.innerText")
    wait(page, "document.getElementById('mouseHint')?.hidden === false")
    click_stage(page)
    wait(page, "document.body.innerText.includes('11 / 12')")
    wait(page, "document.body.innerText.includes('Hold Shift')")
    # A slow GPU can leave the simulation inside the eight-tick cooldown
    # after 300 ms of wall time. Two clock changes guarantee a full game
    # second even if the first shot landed just before a second boundary.
    clock = r"""(() => {
        const [, minutes, seconds] = document.body.innerText.match(/\b(\d+):(\d\d)\b/);
        return Number(minutes) * 60 + Number(seconds);
    })()"""
    wait(page, f"{clock} <= {page.value(clock) - 2}")
    click_stage(page)
    wait(page, "document.body.innerText.includes('10 / 12')")
    assert page.value("requests === 2 && !document.pointerLockElement")
    key(page, "Escape")
    wait(page, "document.body.innerText.includes('On - Locked')")
    assert page.value("document.getElementById('mouseHint').hidden && !document.body.dataset.status")
    # Resuming starts a fresh pair of attempts, even after two denials.
    click_stage(page)
    wait(page, "requests === 3 && document.body.innerText.includes('Click to retry')")
    click_stage(page)
    wait(page, "requests === 4 && document.body.innerText.includes('Hold Shift')")


def damage_clock(backend, track=False):
    """Observe the same GPU queries as the HUD, without forcing a readback."""
    common = """
        window.samples = null;
        window.ticksSince = start => (gameTick() - start + 3600) % 3600;
        const frame = () => { if (samples) samples.frames.push(performance.now()); };
    """
    if backend == "webgl2":
        return common + """
            const gl = WebGL2RenderingContext.prototype, draw = gl.drawArraysInstanced;
            gl.drawArraysInstanced = function(...args) {
                if (!window.camera && args[2] === 36) {
                    const program = this.getParameter(this.CURRENT_PROGRAM);
                    const loc = key => this.getUniformLocation(program, key);
                    if (loc('projection')) {
                        const p = loc('p'), pitch = loc('p[3]'), tick = loc('readout');
                        window.camera = () => [...this.getUniform(program, p), this.getUniform(program, pitch)[0]];
                        window.gameTick = () => this.getUniform(program, tick)[0];
                        window.damagedScreens = () => this.getUniform(program, tick)[1];
                    }
                }
                return draw.apply(this, args);
            };
            const triangle = gl.drawArrays, query = gl.getQueryParameter;
            gl.drawArrays = function(...args) {
                if (samples && args[2] === 3 && !this.getParameter(this.FRAMEBUFFER_BINDING)) frame();
                return triangle.apply(this, args);
            };
            gl.getQueryParameter = function(q, key) {
                const ns = query.call(this, q, key);
                if (samples && key === this.QUERY_RESULT && ns > 0) samples.gpu.push(ns / 1e6);
                return ns;
            };
        """
    if track:
        common += "const trackTicks = true;"
    else:
        common += "const trackTicks = false;"
    return common + """
        const write = GPUQueue.prototype.writeBuffer;
        GPUQueue.prototype.writeBuffer = function(buffer, offset, data, ...args) {
            // World argument blocks are aligned to 256 bytes. Check both
            // camera axes and the minute clock before following a block.
            if ((!samples || trackTicks) && data.buffer && data.byteLength >= 4048 && (buffer.usage & GPUBufferUsage.UNIFORM)) {
                const f = new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
                for (let i = 0; i + 1012 <= f.length; i += 64) {
                    const tick = f[i+95];
                    if (Math.abs(f[i+2]**2 + f[i+3]**2 - 1) < .0001 &&
                        Math.abs(f[i+12]**2 + f[i+13]**2 - 1) < .0001 &&
                        Math.abs(f[i]) < 18 && Math.abs(f[i+1]) < 22 &&
                        Number.isInteger(tick) && tick >= 0 && tick < 3600) {
                        const pose = [...f.slice(i, i+4), f[i+12]];
                        window.camera = () => pose;
                        window.gameTick = () => tick;
                        const screens = f[i+94];
                        window.damagedScreens = () => screens;
                        break;
                    }
                }
            }
            return write.call(this, buffer, offset, data, ...args);
        };
        const current = GPUCanvasContext.prototype.getCurrentTexture;
        GPUCanvasContext.prototype.getCurrentTexture = function() {
            frame();
            return current.call(this);
        };
        // end_times in gpu/webgpu/frame.c resolves two 64-bit timestamps.
        const map = GPUBuffer.prototype.getMappedRange;
        GPUBuffer.prototype.getMappedRange = function(...args) {
            const range = map.apply(this, args);
            if (samples && range.byteLength === 16) {
                const pair = new BigUint64Array(range);
                if (pair[1] > pair[0]) samples.gpu.push(Number(pair[1] - pair[0]) / 1e6);
            }
            return range;
        };
    """


def workshop(start, aim, walk, page):
    # Drive a fastener from the workshop case through the lamp above
    # the LCD. Aim through the case from the actual stopping position.
    start()
    aim(0, 0, 1.5)
    for code, target in [("KeyA", "camera()[0] < -4.4"), ("KeyW", "camera()[1] > -13.35"),
                         ("KeyA", "camera()[0] < -6.55"), ("KeyW", "camera()[1] > -8.25")]:
        walk(code, target)
    x, z = page.value("camera().slice(0,2)")
    aim(-8.15, z + (-7.5 / .922 - z) * (-8.15 - x) / (-12.05 - x), 1.09)


def benchmark_damage(page, backend, start, aim, walk, shoot):
    def measure(scene, fire=False):
        page.value("void (window.samples = {frames: [], gpu: []})")
        if fire:
            # Include the fourth shot and both secondary contacts.
            for kind in ("mousePressed", "mouseReleased"):
                page.call("Input.dispatchMouseEvent", type=kind, x=460, y=260, button="left", clickCount=1)
        wait(page, "samples.frames.length >= 120")
        data = page.value("(() => {const d = samples; samples = null; return d;})()")
        frames = data["frames"]
        intervals = [b - a for a, b in zip(frames, frames[1:])]
        print(backend, scene, f"fps={1000/statistics.mean(intervals):.2f}", end="")
        for name, values in (("frame", intervals), ("gpu", data["gpu"])):
            if values:
                p95 = sorted(values)[math.ceil(.95 * len(values)) - 1]
                print(f" {name}_n={len(values)} {name}_p50_ms={statistics.median(values):.3f}"
                      f" {name}_p95_ms={p95:.3f} {name}_max_ms={max(values):.3f}"
                      f" {name}_over_25_ms={sum(t > 25 for t in values)}", end="")
        print(flush=True)

    start()
    aim(0, 0, 1.5)
    walk("KeyA", "camera()[0] < -4.15")
    walk("KeyW", "camera()[1] > -6")
    aim(-2.1, -2.3, .78)
    for ammo in (11, 10, 9):
        shoot(ammo)
    measure("panel")
    shoot(8)
    measure("case")
    start()
    aim(0, 0, 1.5)
    walk("KeyD", "camera()[0] > 4.15")
    walk("KeyW", "camera()[1] > -5.35")
    walk("KeyD", "camera()[0] > 6.09")
    walk("KeyW", "camera()[1] > -.67")
    aim(7.8, -.795, 1.35)
    shoot(11)
    measure("turbine")
    aim(7.8, -.53, .86)
    shoot(10)
    measure("stall")
    start()
    aim(-2.35, -18.75, 1.36)
    shoot(11)
    aim(-2.35, -18.75, .26)
    measure("fallen")
    workshop(start, aim, walk, page)
    for ammo in (11, 10, 9):
        shoot(ammo)
    measure("chain", fire=True)
    wait(page, "damagedScreens() === 1")


def fixture_damage(page, url, benchmark=None, fixed_resolution=False):
    """Fire through the normal input path. Compare the world and final canvas."""
    setup = """
        const gl = WebGL2RenderingContext.prototype, draw = gl.drawArraysInstanced;
        const feedback = gl.beginTransformFeedback;
        window.rigLights = 0;
        gl.beginTransformFeedback = function(mode) {
            if (mode === this.POINTS) window.rigLights++;
            feedback.call(this, mode);
        };
        // Read the active light-loss volume beside the two central cases.
        const layer = gl.framebufferTextureLayer;
        gl.framebufferTextureLayer = function(target, attachment, texture, level, slice) {
            layer.call(this, target, attachment, texture, level, slice);
            window.caseLight = (x,z) => {
                const last = this.getParameter(this.READ_FRAMEBUFFER_BINDING);
                const fb = this.createFramebuffer();
                this.bindFramebuffer(this.READ_FRAMEBUFFER, fb);
                layer.call(this, this.READ_FRAMEBUFFER, attachment, texture, 0, 1);
                const bytes = new Uint8Array(4);
                this.readPixels(x, z, 1, 1, this.RGBA, this.UNSIGNED_BYTE, bytes);
                this.bindFramebuffer(this.READ_FRAMEBUFFER, last);
                this.deleteFramebuffer(fb);
                return [...bytes];
            };
        };
        gl.drawArraysInstanced = function(...args) {
            draw.apply(this, args);
            // A group of six glass shadows also has 36 vertices.
            const room = args[2] === 36 &&
                this.getUniformLocation(this.getParameter(this.CURRENT_PROGRAM), 'projection');
            if (!window.camera && room) {
                const program = this.getParameter(this.CURRENT_PROGRAM);
                const p = this.getUniformLocation(program, 'p');
                const pitch = this.getUniformLocation(program, 'p[3]');
                const readout = this.getUniformLocation(program, 'readout');
                const neural = this.getUniformLocation(program, 'neural');
                window.neuralEnabled = () => this.getUniform(program, neural);
                window.damageWords = (key, count) => Array.from({length: count}, (_, i) =>
                    [...this.getUniform(program, this.getUniformLocation(program, key+'['+i+']'))]).flat();
                window.gameTick = () => this.getUniform(program, readout)[0];
                window.damagedScreens = () => this.getUniform(program, readout)[1];
                // The LCD clock runs at 60 Hz and wraps once a minute.
                window.ticksSince = start => (gameTick() - start + 3600) % 3600;
                window.camera = () => [...this.getUniform(program, p), this.getUniform(program, pitch)[0]];
                const feet = this.getUniformLocation(program, 'feet[0]');
                window.firstActor = () => [...this.getUniform(program, feet)];
            }
            if (room) {
                const program = this.getParameter(this.CURRENT_PROGRAM);
                if (this.getUniform(program, room) === 0) {
                    window.roomSize = Array.from(this.getParameter(this.VIEWPORT)).slice(2);
                    window.solids = args[3];
                    window.debris = 0;
                    window.fragments = 0;
                    window.rotor = i => [...this.getUniform(program, this.getUniformLocation(program, 'rotors['+i+']'))];
                    if (window.probe?.raw) measure(this, ...window.roomSize);
                }
            }
            if (args[1] >= 48 * 6) {
                const program = this.getParameter(this.CURRENT_PROGRAM);
                const mirror = this.getUniform(program, this.getUniformLocation(program, 'mirrored'));
                if (!mirror) {
                    if (args[1] === 48 * 6) window.debris = args[3];
                    window.fragments += args[2] / 36 * args[3];
                }
                if (this.getParameter(this.VIEWPORT).slice(2).join() === '1920,1080' &&
                    this.isEnabled(this.BLEND) && this.getParameter(this.BLEND_SRC_RGB) === this.ONE)
                    window.passes[mirror ? 'debrisMirror' : 'debris'] = true;
            }
        };
        const triangle = gl.drawArrays;
        const locate = gl.getUniformLocation, set = gl.uniform1i;
        const names = new WeakMap();
        window.passes = {};
        gl.getUniformLocation = function(program, name) {
            const loc = locate.call(this, program, name);
            if (loc) names.set(loc, name);
            return loc;
        };
        gl.uniform1i = function(loc, value) {
            if (value === 1 && names.has(loc)) window.passes[names.get(loc)] = true;
            return set.call(this, loc, value);
        };
        // A local shot draws smoke behind the rifle, then the remaining
        // particles against its depth, then the transparent sight.
        const elements = gl.drawElements;
        let phase = 0;
        gl.drawElements = function(...args) {
            elements.apply(this, args);
            if (phase === 1 && args[3] === 0) phase = 2;
            if (args[3] > 0) {
                if (phase === 3) window.passes.burst = true;
                phase = 0;
                if (window.probe?.reload) {
                    const program = this.getParameter(this.CURRENT_PROGRAM);
                    const pose = this.getUniform(program, this.getUniformLocation(program, 'p[3]'));
                    if (pose[3] >= .44 && pose[3] <= .56) window.probe.reload = false;
                }
            }
        };
        window.filtered = 0;
        gl.drawArrays = function(...args) {
            triangle.apply(this, args);
            if (args[0] === this.TRIANGLES && args[2] === 5 * 6) phase = 1;
            if (phase === 2 && args[1] === 5 * 6 && args[2] === 27 * 6 &&
                this.getParameter(this.BLEND_SRC_RGB) === this.ONE &&
                this.getParameter(this.DEPTH_TEST) && !this.getParameter(this.DEPTH_WRITEMASK))
                phase = 3;
            if (args[0] === this.POINTS && args[2] === 320 * 180)
                window.passes.floorRays = true;
            if (args[2] === 3 && !window.filtered) {
                const program = this.getParameter(this.CURRENT_PROGRAM);
                const op = this.getUniformLocation(program, 'operation');
                if (op && this.getUniform(program, op) === 0) window.filtered++;
            }
            if (window.probe && !window.probe.raw && !window.probe.reload &&
                args[2] === 3 && !this.getParameter(this.FRAMEBUFFER_BINDING))
                measure(this, this.drawingBufferWidth, this.drawingBufferHeight);
        };
        function measure(ctx, width, height) {
            const scale = width / 640;
            const size = window.probe.size * scale, dy = window.probe.dy * scale;
            const hdr = window.probe.raw && ctx.getFramebufferAttachmentParameter(ctx.FRAMEBUFFER,
                ctx.COLOR_ATTACHMENT0, ctx.FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE) === ctx.FLOAT;
            const pixels = hdr ? new Float32Array(size * size * 4) : new Uint8Array(size * size * 4);
            const dx = window.probe.dx * scale;
            ctx.readPixels((width-size)/2+dx, (height-size)/2+dy, size, size, ctx.RGBA,
                           hdr ? ctx.FLOAT : ctx.UNSIGNED_BYTE, pixels);
            // Compare either path on the packed light scale used by the original probes.
            if (hdr) for (let i=0; i<pixels.length; i++) pixels[i]=127.5*Math.sqrt(pixels[i]);
            let sum = 0;
            for (let i=0; i<pixels.length; i+=4) sum += pixels[i]+pixels[i+1]+pixels[i+2];
            window.brightness = sum / (3*size*size);
            if (window.probe.raw && size === 40) {
                window.wall = [];
                for (let i=0; i<pixels.length; i+=4)
                    window.wall.push(pixels[i]+pixels[i+1]+pixels[i+2]);
            }
            window.probe = null;
        }
    """

    backend = benchmark or "webgl2"
    if benchmark:
        setup = damage_clock(backend)

    def start(capture=True):
        policy = "" if capture else "Element.prototype.requestPointerLock = undefined;"
        # The raw lamp and LCD probes compare the same pixels before and
        # after impact. Keep their sampling grid constant across shots.
        fixed = "&--fixed-resolution" if fixed_resolution or not benchmark else ""
        check(page, url, f"?gpu={backend}&--tier&low&--neural-radiance{fixed}", backend, setup + policy)
        if benchmark:
            wait(page, "!!window.camera")
        else:
            assert page.value("window.roomSize") == [640, 360]
        # Queue both keys before the first simulation tick. Waiting for pointer
        # lock first can freeze a teammate in the route out of spawn.
        page.value("""
            for (const code of ['Enter', 'KeyP'])
                for (const type of ['keydown', 'keyup'])
                    window.dispatchEvent(new KeyboardEvent(type, {code}));
        """)
        wait(page, "!!document.pointerLockElement" if capture else "!document.getElementById('mouseHint').hidden")
        if backend == "webgl2":
            wait(page, "document.body.innerText.includes('GL NR')")
        wait(page, "document.body.innerText.includes('NPCs frozen')")

    def wait_ticks(ticks):
        wait(page, f"ticksSince({page.value('gameTick()')}) >= {ticks}")

    def walk(code, target):
        # Stop on the first rendered frame past the waypoint. Polling from
        # Python can overshoot the narrow gap beside the spawn wall.
        # The longest leg is under 15 m at 0.09 m/tick. Allow six game seconds.
        page.value(f"""void (async () => {{
            const send = type => window.dispatchEvent(new KeyboardEvent(type, {{code:'{code}'}}));
            const frame = () => new Promise(requestAnimationFrame);
            const reached = () => {target};
            const start = gameTick();
            const state = window.walkState = {{ticks: 0}};
            send('keydown');
            try {{
                while (!reached() && state.ticks < 6 * 60) {{
                    await frame();
                    state.ticks = ticksSince(start);
                }}
            }} finally {{
                send('keyup');
                await frame();
            }}
            state.position = camera();
            state.reached = reached();
        }})()""")
        # A walk can outlast one DevTools command. Use the real-time timeout
        # only if the simulation stops advancing.
        while "reached" not in (result := page.value("window.walkState")):
            wait(page, f"'reached' in walkState || walkState.ticks !== {result['ticks']}")
        assert result["reached"], (code, target, result)

    def brightness(size, dy=0, raw=False, dx=0, reload=False):
        page.value(f"window.probe = {{size:{size},dy:{dy},dx:{dx},raw:{int(raw)},reload:{int(reload)}}}")
        wait(page, "window.probe === null")
        return page.value("window.brightness")

    def aim(x, z, height):
        px, pz, sx, sz, pitch = page.value("camera()")
        bearing = math.atan2(x - px, z - pz) - math.atan2(sx, sz)
        elevation = math.atan2(height - 1.5, math.hypot(x - px, z - pz))
        dx = round(math.degrees(bearing) / .08)
        dy = round(math.degrees(math.asin(pitch) - elevation) / .08)
        page.value("document.getElementById('stage').dispatchEvent(new MouseEvent('mousemove',"
                   f"{{movementX:{dx}, movementY:{dy}, bubbles:true}}))")
        wait(page, f"Math.abs(camera()[4] - ({math.sin(elevation)})) < .002")

    def shoot(remaining):
        for kind in ("mousePressed", "mouseReleased"):
            page.call("Input.dispatchMouseEvent", type=kind, x=460, y=260, button="left", clickCount=1)
        wait(page, f"document.body.innerText.includes('{remaining:02} / 12')")
        wait_ticks(24)  # Let recoil and flash settle for 0.4 game seconds.

    if benchmark:
        return benchmark_damage(page, backend, start, aim, walk, shoot)

    start()
    # Face the blue spawn wall. The support arm used to fill the left
    # half of the view at the bottom of the magazine pull.
    aim(0, -16.4, 1.5)
    clear = brightness(24, dx=-200)
    shoot(11)
    assert page.value("passes.burst"), "missing weapon-depth flash before the optic"
    key(page, "KeyR")
    wait(page, "document.body.innerText.includes('RELOADING')")
    during = brightness(24, dx=-200, reload=True)
    assert abs(clear - during) < 12, ("sleeve obscures the wall during reload", clear, during)
    wait(page, "document.body.innerText.includes('12 / 12')")

    aim(0, -16.4, 2.83)
    wall = brightness(40, -105, raw=True)
    pattern = page.value("window.wall")
    assert brightness(6) > 200
    shoot(11)
    assert brightness(6) < 60
    assert page.value("[window.debris, window.fragments]") == [1, 12]
    assert page.value("passes.debris && passes.debrisMirror"), "missing full-resolution debris pass"
    # The lamp illuminates this wall. Its paint should darken without
    # changing the spatial pattern of the grain and lettering.
    unlit = brightness(40, -105, raw=True)
    correlation = statistics.correlation(pattern, page.value("window.wall"))
    assert unlit < wall - 1, (wall, unlit)
    assert correlation > .95, ("lamp replaced the wall material", correlation)

    # Walk around the south spawn wall and into the workshop.
    aim(0, 0, 1.5)
    for code, target in [("KeyA", "camera()[0] < -4.4"), ("KeyW", "camera()[1] > -13.35"),
                         ("KeyA", "camera()[0] < -10.2"), ("KeyW", "camera()[1] > -7.1")]:
        walk(code, target)
    assert page.value("window.filtered > 0"), "no temporal pass during camera motion"
    aim(-12.05, -6.5 / .922, 1.51)
    assert brightness(8) > 25
    shoot(10)
    cracked = brightness(80)
    assert page.value("damageWords('stress',6).some(Boolean)"), "missing LCD wear on first hit"
    centre = brightness(8)
    assert centre < 20 and cracked > 30, ("first shot should crack a lit LCD", centre, cracked)
    shoot(9)
    # The broken edges still catch light. Compare the same area across hits.
    dark = brightness(80)
    assert dark < .7 * cracked, (cracked, dark)
    assert page.value("window.debris") >= 1, "the second hit should dislodge glass"
    assert page.value("fragments === debris * 12"), "unexpected LCD shard count"
    # Check the same surface before the two modes' different tone curves.
    raw_dark = brightness(80, raw=True)
    key(page, "Digit1")
    wait(page, "document.body.innerText.includes('GL NN')")
    assert brightness(80) < .7 * cracked
    assert abs(brightness(80, raw=True) - raw_dark) < 1, "changing modes lost the LCD damage"
    shoot(8)
    assert page.value("fragments === (debris - 1) * 12 + 6"), "third hit should free six more shards"
    assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0

    # The last hit should leave only teeth of glass at the bezel. Each hit
    # frees one more batch of six, with no duplicates after the eighth.
    for ammo in (7, 6, 5, 4, 3, 2):
        shoot(ammo)
    assert page.value("fragments === 48 && debris === 7")
    assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0

    # No Neural uses only baked vertex weights, even after a lit frame.
    assert page.value("rigLights > 0 && neuralEnabled()")
    key(page, "Digit0")
    wait(page, "!neuralEnabled()")
    page.value("rigLights = 0")
    wait_ticks(4)
    assert page.value("rigLights") == 0, "gear lighting network ran in No Neural"
    key(page, "Digit0")
    wait(page, "neuralEnabled() && rigLights > 0")

    # Shoot the lamp above the next intact LCD. The retaining clip
    # reaches the glass after 27 ticks, with no shot at the screen.
    before = page.value("damagedScreens()")
    aim(-12.05, -7.5 / .922, 2.64)
    shoot(1)
    wait_ticks(8)
    assert page.value("damagedScreens()") == before + 1, "clip missed the LCD below the lamp"

    # The long coolant face has 18 mm fins between the central risers.
    # At this range a 40-pixel patch resolves several fins. Sampling only
    # the distant lighting field used to merge them into one broad stripe.
    key(page, "Digit2")
    wait(page, "document.body.innerText.includes('GL NR')")
    aim(page.value("camera()[0]"), 0, 1.5)
    walk("KeyW", "camera()[1] > -2.85")
    aim(-10.325, -1.6, 1.03)
    brightness(40, raw=True)
    samples = page.value("window.wall")
    columns = [statistics.mean(samples[i::40]) for i in range(40)]
    peaks = sum(a < b > c for a, b, c in zip(columns, columns[1:], columns[2:]))
    assert peaks >= 3, ("coolant fins lost at close range", peaks, columns)

    # Hit opposite ends of the same diffuser. No second strip or electrical failure.
    start()
    aim(-.62, -16.4, 2.83)
    shoot(11)
    assert page.value("fragments === 12 && !damageWords('torn',6).some(Boolean)")
    aim(.62, -16.4, 2.83)
    shoot(10)
    assert page.value("fragments === 18 && damageWords('torn',6).some(Boolean)")
    assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0

    workshop(start, aim, walk, page)
    for ammo in (11, 10, 9, 8):
        shoot(ammo)
    wait_ticks(38)  # Includes the flight and the clip dropping onto the LCD.
    assert page.value("damagedScreens()") == 1, "case missed lamp or clip missed LCD"
    assert page.value("[debris, fragments]") == [2, 60]

    # A shattered case leaves the room mesh and produces 48 pieces.
    start()
    aim(0, 0, 1.5)
    walk("KeyA", "camera()[0] < -4.15")
    walk("KeyW", "camera()[1] > -6")
    aim(-2.1, -2.3, .78)
    before = page.value("solids")
    south, north = page.value("[caseLight(63,73), caseLight(80,94)]")
    assert south[0] == south[2] == 0 and south[1] > 0 and north[1] > 0, (south, north)
    for ammo in (11, 10, 9, 8):
        shoot(ammo)
        if ammo > 8:
            assert page.value("damageWords('caseWear',2)[0] !== 0")
            assert page.value("solids") == before
        if ammo == 9:
            assert page.value("damageWords('caseWear',4)[8] !== 0 && debris === 1")
            partial = page.value("caseLight(63,73)")
            assert 0 < partial[1] < south[1] and partial[2] > 0, (partial, south)
            assert page.value("caseLight(80,94)") == north
    assert page.value("solids") == before - 1
    assert page.value("[debris, fragments]") == [1, 48]
    opened = page.value("caseLight(63,73)")
    assert opened[:2] == [0, 0] and opened[2] > 0, (south, opened)
    assert page.value("caseLight(80,94)") == north, "unrelated cover changed"
    assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0

    # One hit tears the grille and a vane. A second stalls just this impeller.
    start()
    aim(0, 0, 1.5)
    walk("KeyD", "camera()[0] > 4.15")
    walk("KeyW", "camera()[1] > -5.35")
    walk("KeyD", "camera()[0] > 6.09")
    walk("KeyW", "camera()[1] > -.67")
    aim(7.8, -.795, 1.35)
    assert page.value("rotor(0)[1] > 0 && rotor(0)[2] < 0")
    shoot(11)
    assert page.value("rotor(0)[2] >= 0 && rotor(0)[3] === -1 && debris === 1")
    assert page.value("damageWords('caseWear',4)[14] !== 0 && damageWords('caseWear',4)[15] === 0")
    aim(7.8, -.53, .86)
    shoot(10)
    wait(page, "rotor(0)[1] === 0 && rotor(0)[3] !== -1", timeout=4)
    assert page.value("rotor(1)[1] > 0 && rotor(1)[2] < 0 && debris === 2")

    # The gantry's lights have a separate circuit word from the ceiling.
    aim(6.29, -2.26, 3.866)
    lit = brightness(6)
    shoot(9)
    assert brightness(6) < .45 * lit and page.value("debris") == 3
    assert page.value("fragments") == 2 * 48 + 12

    # A direct hub hit breaks the other fan immediately. Test the rendered
    # grille around it too, since the motor could stop behind an intact face.
    aim(7.8, .795, 1.)
    intact = brightness(96)
    shoot(8)
    wait(page, "rotor(1)[1] === 0 && rotor(1)[3] === -2", timeout=4)
    broken = brightness(96)
    assert broken < .85 * intact, ("intact grille after hub shot", intact, broken)
    assert page.value("debris") == 4
    shoot(7)
    assert page.value("debris") == 4
    assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0


    # Without capture, Shift allows repositioning. Ordinary mouse motion
    # must still aim at the first teammate and let us shoot.
    start(capture=False)
    pitch = page.value("camera()[4]")
    page.value("document.getElementById('stage').dispatchEvent(new MouseEvent('mousemove',"
               "{movementY:100,shiftKey:true,bubbles:true}))")
    brightness(4)
    assert abs(page.value("camera()[4]") - pitch) < .002
    x, z = page.value("firstActor()")
    aim(x, z, .32)
    wait(page, "passes.floorRays && passes.mirrored")
    aim(x, z, 1.36)
    shoot(11)
    wait(page, "passes.floorCast && passes.fallen")
    assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0

    # A key that is released with Command down never sends its keyup on macOS.
    aim(0, 0, 1.5)
    side = page.value("camera()[0]")
    page.call("Input.dispatchKeyEvent", type="keyDown", code="KeyA")
    wait_ticks(8)
    assert page.value("camera()[0]") < side - .4, "KeyA did not move the player"
    page.call("Input.dispatchKeyEvent", type="keyDown", code="MetaLeft", key="Meta", modifiers=4)
    page.call("Input.dispatchKeyEvent", type="keyUp", code="MetaLeft", key="Meta")
    wait_ticks(18)
    side = page.value("camera()[0]")
    wait_ticks(30)
    assert abs(page.value("camera()[0]") - side) < .02, "Command left a movement key down"


def menu_pacing(page, initial="60"):
    """Click the actual controls. A settings click must never start a round."""
    def label(title, prop):
        return f"Array.from(document.querySelectorAll('#overlay .text')).find(v=>v.textContent==='{title}').{prop}"

    def selected(title):
        return label(title, "parentElement.style.backgroundColor") + " === 'rgb(120, 255, 207)'"

    def click(title):
        rect = page.value(label(title, "getBoundingClientRect().toJSON()"))
        for kind in ("mousePressed", "mouseReleased"):
            page.call("Input.dispatchMouseEvent", type=kind, x=rect["x"] + 6, y=rect["y"] + 5,
                      button="left", clickCount=1)

    wait(page, "document.body.innerText.includes('V-Sync')")
    check_separators(page)
    version = page.value("document.querySelector('#splash #version').textContent")
    assert version.startswith("v") and version in page.value("document.body.innerText"), version
    assert page.value(selected(initial)), page.value("document.body.innerText")
    assert not page.value("document.body.innerText.includes('No Sync')")
    # Measure the rendered text, including any padding, against the button.
    assert page.value("""(() => {
        const labels = [...document.querySelectorAll('#overlay .text')];
        const range = document.createRange();
        const version = document.getElementById('version').textContent;
        if (labels.some(v => ['E', 'Door'].includes(v.textContent))) return false;
        return [version, '30', '60', 'On - Locked', 'WASD', 'C', 'LMB', 'RMB', 'R', 'Esc'].every(title => {
            const label = labels.find(v => v.textContent === title && v.offsetWidth);
            const box = (title === version ? label : label.parentElement).getBoundingClientRect();
            range.selectNodeContents(label);
            const text = range.getBoundingClientRect();
            return (title !== version || text.width <= box.width) &&
                   Math.abs(text.x + text.width/2 - box.x - box.width/2) < 1.1 &&
                   Math.abs(text.y + text.height/2 - box.y - box.height/2) < 1.1;
        });
    })()"""), "menu label off center"
    click("On - Locked")
    for target in ("60" if initial == "30" else "30", initial):
        click(target)
        wait(page, selected(target))
        assert page.value("document.body.innerText.includes('Locked')")


def compact_menu(page):
    """The title and keys must clear the controls in a small letterboxed window."""
    def resize(width, height):
        page.call("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=1, mobile=False)
        wait(page, f"document.getElementById('overlay').offsetWidth === {width}")

    resize(640, 420)
    # Desktop still shows the entire 16:9 image, centered in the window.
    assert page.value("""(() => {
        const r = document.querySelector('canvas').getBoundingClientRect();
        return r.width === 640 && r.height === 360 && r.top === 30;
    })()""")
    assert page.value("""(() => {
        const labels = [...document.querySelectorAll('#overlay .text')];
        const options = labels.find(v => v.textContent === '30').parentElement.parentElement;
        const title = labels.find(v => v.textContent.startsWith('F R O N T'));
        const last = labels.find(v => v.textContent === 'Pause');
        return title.getBoundingClientRect().top > options.getBoundingClientRect().bottom &&
               last.getBoundingClientRect().right <= document.getElementById('overlay').getBoundingClientRect().right;
    })()"""), "menu overlaps or clips at small sizes"
    menu_pacing(page)
    resize(960, 540)


def virtual_controller(page, url, backend):
    """Move and aim anywhere on the two halves, and shoot with a third finger."""
    def center(selector):
        return page.value(f"""(() => {{
            const r = document.querySelector('{selector}').getBoundingClientRect();
            return [r.x + r.width / 2, r.y + r.height / 2];
        }})()""")

    def touch(kind, *points):
        page.call("Input.dispatchTouchEvent", type="touch" + kind, touchPoints=[
            dict(id=i, x=x, y=y) for i, (x, y) in enumerate(points, 1)])

    def tap(selector):
        touch("Start", center(selector))
        touch("End")

    def resize(width, height):
        page.call("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=1, mobile=True)
        wait(page, f"innerWidth === {width} && innerHeight === {height}")
        # Rotation cancels old pointers. Let the resize event and hit testing
        # catch up with the new viewport before sending a new touch.
        page.value("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")

    def full_screen():
        assert page.value("""(() => {
            const canvas = document.getElementById('frame'), box = canvas.getBoundingClientRect();
            const style = getComputedStyle(canvas);
            return box.left === 0 && box.top === 0 && box.width === innerWidth && box.height === innerHeight &&
                style.objectFit === 'cover' && style.objectPosition === '50% 50%' &&
                canvas.width === 1920 && canvas.height === 1080;
        })()"""), "mobile image must fill the viewport uniformly at the original render resolution"

    def layout(hand="right"):
        full_screen()
        wait(page, """Array.from(document.querySelectorAll('#overlay > div')).some(el => {
            const r = el.getBoundingClientRect();
            return r.width === 6 && r.height === 6 && Math.abs(r.x + 3 - innerWidth/2) < 1 &&
                Math.abs(r.y + 3 - innerHeight/2) < 1;
        })""")
        assert page.value("pad.dataset.hand") == hand
        assert page.value("""(() => {
            const keys = [...document.querySelectorAll('[data-pad]')].map(el => el.getBoundingClientRect());
            return keys.every((b, i) => b.left >= 0 && b.right <= innerWidth && b.top >= 0 &&
                (pad.dataset.hand === 'right' ? b.left >= innerWidth/2 : b.right <= innerWidth/2) &&
                b.bottom <= innerHeight && b.width >= 44 && b.height >= 44 && keys.slice(i+1).every(a =>
                a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top));
        })()"""), "controller buttons must fit on the aiming half without overlap"

    def positions():
        return page.value("""Array.from(document.querySelectorAll('[data-pad]'), button => {
            const b = button.getBoundingClientRect();
            return [b.x + b.width / 2, b.y + b.height / 2];
        })""")

    setup = """
        Object.defineProperty(navigator, 'userAgent', {value: 'Mozilla/5.0 (iPhone) Mobile'});
        window.locks = 0;
        Element.prototype.requestPointerLock = () => { locks++; };
    """
    page.call("Emulation.setTouchEmulationEnabled", enabled=True, maxTouchPoints=5)
    page.call("Emulation.setDeviceMetricsOverride", width=844, height=390, deviceScaleFactor=1, mobile=True)
    check(page, url, "?gpu=" + backend, backend, setup, timeout=150)
    wait(page, "controller.enabled && !padSwitch.hidden && pad.hidden")
    full_screen()
    assert page.value("padHands.offsetWidth && padHands.querySelector('[aria-pressed=true]').dataset.hand === 'right'")
    assert page.value("Module.arguments.slice(-4).join(' ') === '--tier low --fps 30'")
    tap("#padSwitch")
    wait(page, "!controller.enabled && !padSwitch.hidden && !padHands.offsetWidth")
    full_screen()
    tap("#padSwitch")
    wait(page, "controller.enabled && !padSwitch.hidden")
    # Read the transformed FPS control from the actual HUD.
    page.value("""document.querySelectorAll('#settings .text').forEach(el => {
        if (el.textContent === '60') el.id = 'testRate';
    })""")
    tap("#testRate")
    wait(page, "testRate.parentNode.style.backgroundColor === 'rgb(120, 255, 207)'")
    resize(390, 844)
    tap("#menu > div:not(.text)")
    wait(page, "!pad.hidden && document.body.innerText.includes('12 / 12')")
    key(page, "KeyP")
    assert page.value("!locks && !document.pointerLockElement && mouseHint.hidden && padSwitch.hidden && !padHands.offsetWidth")
    layout()
    # The image goes under the cutout, but the HUD must clear it without
    # moving the crosshair off the camera axis.
    page.value("stage.style.setProperty('--safe-left', '44px')")
    resize(812, 375)
    layout()
    assert page.value("document.getElementById('overlay').getBoundingClientRect().left === 44")
    page.value("stage.style.removeProperty('--safe-left')")
    resize(844, 390)
    layout()
    right = positions()
    # Observe the input boundary without replacing the game's response.
    page.value("""(() => {
        const send = Module._page_pad_key, aim = Module._page_pad_aim;
        window.keys = {}; window.aimed = 0;
        Module._page_pad_key = (code, down) => {
            (keys[code] ??= []).push(down);
            send(code, down);
        };
        Module._page_pad_aim = (x,y) => { aimed += x; aim(x,y); };
    })()""")
    tap("[data-pad=crouch]")
    wait(page, "keys[67]?.join() === 'true'")
    tap("[data-pad=crouch]")
    assert page.value("!document.querySelector('[data-pad=gate]')")
    tap("#padZoom")
    wait(page, "padZoom.getAttribute('aria-pressed') === 'true'")
    tap("#padZoom")
    wait(page, "padZoom.getAttribute('aria-pressed') === 'false'")
    # A tap is neutral. Start high on the left and slide across the midpoint,
    # then reverse without having to return to the original contact.
    touch("Start", (85, 100))
    touch("Move", (87, 102))
    assert page.value("!keys[87] && !keys[65] && !keys[83] && !keys[68] && !aimed")
    touch("Move", (510, 100))
    wait(page, "keys[68]?.at(-1) && !aimed")
    touch("Move", (450, 100))
    wait(page, "keys[68]?.at(-1) === false && keys[65]?.at(-1) && !aimed")
    touch("End")
    wait(page, "keys[65]?.at(-1) === false")
    # Crouch shares the aiming half. Swiping from it aims without crouching.
    x, y = center("[data-pad=crouch]")
    touch("Start", (x, y))
    touch("Move", (x + 35, y - 35))
    wait(page, "aimed > 0 && !keys[87] && !keys[68].at(-1)")
    touch("End")
    assert page.value("keys[67].join() === 'true,false'")
    page.value("window.aimed = 0")
    forward = (245, 235)
    fire = center("[data-pad=fire]")
    touch("Start", (245, 280))
    touch("Move", forward)
    touch("Start", forward, (460, 200))
    touch("Move", forward, (409, 210))
    touch("Start", forward, (409, 210), fire)
    wait(page, "aimed < 0 && keys[87]?.at(-1) && keys[0]?.at(-1)")
    wait(page, "!document.body.innerText.includes('12 / 12')")
    touch("Cancel")
    wait(page, "keys[87]?.at(-1) === false && keys[0]?.at(-1) === false")
    # Two thumbs suffice to aim and shoot while moving.
    page.value("window.aimed = 0")
    touch("Start", (175, 205))
    touch("Move", (175, 165))
    touch("Start", (175, 165), fire)
    touch("Move", (175, 165), (fire[0] - 70, fire[1]))
    wait(page, "aimed < 0 && keys[87].at(-1) && keys[0].at(-1)")
    touch("End")
    wait(page, "!keys[87].at(-1) && !keys[0].at(-1)")
    tap("[data-pad=reload]")
    wait(page, "document.body.innerText.includes('12 / 12')")
    assert page.value("[67,82].every(code => keys[code].join() === 'true,false')")
    resize(568, 320)
    layout()
    tap("[data-pad=pause]")
    wait(page, "pad.hidden && !padSwitch.hidden && !locks")
    tap("#padHands [data-hand=left]")
    wait(page, "pad.hidden && padHands.querySelector('[aria-pressed=true]').dataset.hand === 'left'")
    tap("#menu > div:not(.text)")
    wait(page, "!pad.hidden && !locks")
    layout("left")
    resize(320, 568)
    layout("left")
    resize(844, 390)
    layout("left")
    for (x, y), (other_x, other_y) in zip(right, positions()):
        assert abs(x + other_x - 844) < 1 and abs(y - other_y) < 1
    # The zones swap, while movement and aiming still follow the fingers.
    page.value("window.aimed = 0")
    touch("Start", (600, 275))
    touch("Move", (640, 235))
    wait(page, "keys[87].at(-1) && keys[68].at(-1) && !aimed")
    touch("Start", (640, 235), (380, 200))
    touch("Move", (640, 235), (435, 200))
    wait(page, "aimed > 0 && keys[87].at(-1) && keys[68].at(-1)")
    touch("Start", (640, 235), (435, 200), center("[data-pad=fire]"))
    wait(page, "keys[0].at(-1)")
    touch("End")
    wait(page, "!keys[87].at(-1) && !keys[68].at(-1) && !keys[0].at(-1)")
    tap("[data-pad=crouch]")
    wait(page, "keys[67].at(-1)")
    tap("[data-pad=pause]")
    wait(page, "pad.hidden && !padSwitch.hidden && !keys[67].at(-1)")
    tap("#padSwitch")
    wait(page, "!controller.enabled")
    # An explicit preference survives navigation. Rendering overrides are independent.
    check(page, url, "?gpu=" + backend + "&fps=60&--tier&medium", backend, setup, timeout=150)
    wait(page, "!controller.enabled && !padSwitch.hidden && pad.hidden")
    assert page.value("""Module.arguments.includes('--neural-radiance') &&
                         Module.arguments.includes('medium') && !Module.arguments.includes('low') &&
                         Module.arguments.slice(-2).join(' ') === '--fps 60'""")
    tap("#padSwitch")
    wait(page, "controller.enabled && padHands.querySelector('[aria-pressed=true]').dataset.hand === 'left'")
    tap("#padHands [data-hand=right]")
    wait(page, "pad.dataset.hand === 'right' && pad.hidden")
    print(backend, "virtual controller passed", flush=True)


def desktop_controller(page):
    """Enable it with a mouse, fire, pause and restore pointer lock mode."""
    def click(selector):
        x, y = page.value(f"""(() => {{
            const r = document.querySelector('{selector}').getBoundingClientRect();
            return [r.x + r.width / 2, r.y + r.height / 2];
        }})()""")
        for kind in ("mousePressed", "mouseReleased"):
            page.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    assert page.value("!controller.enabled && !padSwitch.hidden && pad.hidden")
    click("#padSwitch")
    wait(page, "controller.enabled && !padSwitch.hidden")
    click("#padHands [data-hand=left]")
    wait(page, "pad.dataset.hand === 'left' && pad.hidden")
    click("#padHands [data-hand=right]")
    wait(page, "pad.dataset.hand === 'right' && pad.hidden")
    click_stage(page)
    wait(page, "!pad.hidden && document.body.innerText.includes('12 / 12')")
    assert page.value("!document.pointerLockElement && mouseHint.hidden")
    click("[data-pad=fire]")
    wait(page, "document.body.innerText.includes('11 / 12')")
    click("[data-pad=pause]")
    wait(page, "pad.hidden && !padSwitch.hidden")
    click("#padSwitch")
    wait(page, "!controller.enabled && !padSwitch.hidden")
    page.value("localStorage.removeItem('frontline.virtualController')")
    page.value("localStorage.removeItem('frontline.controllerHand')")


def main(site, hosted=False, benchmark=None, fixed_resolution=False):
    with contextlib.ExitStack() as stack:
        server = stack.enter_context(serve(site))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stack.callback(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/"
        page = Browser("about:blank", size=(960, 540))
        stack.callback(page.close)
        if benchmark:
            return fixture_damage(page, url, benchmark, fixed_resolution)
        no_gpu = "Object.defineProperty(navigator,'gpu',{value:undefined});"
        # The hosted Mac can take longer than the automatic 15 s fallback.
        # Keep that fallback real. Also require a frame from forced WebGPU
        # when the adapter exposes the features needed to run it.
        auto = check(page, url, "", "auto" if hosted else "webgpu", timeout=90)
        webgpu = auto == "webgpu" or page.value("missingWebGPU()") == ""
        if not webgpu:
            print("::warning::WebGPU unavailable on this runner. Testing WebGL2 and automatic fallback.")
        menu_pacing(page)
        compact_menu(page)
        controls(page)
        error_handling(page, url)
        if webgpu:
            check(page, url, "?gpu=webgpu", "webgpu", timeout=150)
            check(page, url, "?gpu=auto", "auto" if hosted else "webgpu", timeout=90)
        else:
            check(page, url, "?gpu=webgl2", "webgl2")
        desktop_controller(page)
        check(page, url, "?gpu=webgl2&--tier&low", "webgl2",
              "Object.defineProperty(navigator,'gpu',{get(){throw Error('Unexpected WebGPU probe')}});")
        assert page.value("document.querySelector('canvas').width") == 1920
        menu_pacing(page)
        compact_menu(page)
        controls(page, radiance=True)
        assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0
        pointer_capture(page, url, "webgl2", False)
        if webgpu:
            pointer_capture(page, url, "webgpu", True)
        pointer_fallback(page, url, "webgl2", """
            Element.prototype.requestPointerLock = () => Promise.reject(new DOMException(
                "If you see this error we have a bug. Please report this bug to chromium.", "UnknownError"));
        """)
        if webgpu:
            pointer_fallback(page, url, "webgpu", """
                Element.prototype.requestPointerLock = () => { throw new DOMException("Blocked", "SecurityError"); };
            """)
        fixture_damage(page, url)
        check(page, url, "?gpu=webgl2&fps=30&--neural-radiance", "webgl2", """
            const proto = WebGL2RenderingContext.prototype, draw = proto.drawArrays;
            const parameter = proto.getParameter;
            proto.getParameter = function(p) {
                if (p === 0x8fbb && window.disjoint) return true;
                return parameter.call(this, p);
            };
            window.draws = [];
            proto.drawArrays = function(...args) {
                if (args[2] === 3 && !this.getParameter(this.FRAMEBUFFER_BINDING))
                    window.draws.push(performance.now());
                return draw.apply(this, args);
            };
        """)
        menu_pacing(page, "30")
        controls(page, radiance=True)
        gpu_time = r"/\nGPU\n\d+ ms/.test(document.body.innerText)"
        no_time = r"document.body.innerText.includes('\nGPU\n-')"
        if page.value("""!!document.querySelector('canvas').getContext('webgl2')
                          .getExtension('EXT_disjoint_timer_query_webgl2')"""):
            wait(page, gpu_time)
            page.value("window.disjoint = true")
            wait(page, no_time)
            page.value("window.disjoint = false")
            wait(page, gpu_time)
        else:
            assert page.value(no_time)
        # Check the rate ceiling without requiring a particular GPU speed.
        wait(page, "draws.length >= 30")
        assert page.value("draws.at(-1)-draws.at(-20) > 550"), page.value("draws")
        # The RGBA8 path must still render with shadow maps and reflections
        # when half-float framebuffers and anisotropic filtering are unavailable.
        check(page, url, "?gpu=webgl2&--tier&medium&--neural-radiance", "webgl2", """
            const gl = WebGL2RenderingContext.prototype, ext = gl.getExtension;
            gl.getExtension = function(name) {
                return /color_buffer_(half_)?float|disjoint_timer_query|texture_filter_anisotropic/i.test(name) ? null : ext.call(this, name);
            };
        """)
        controls(page, radiance=True)
        assert page.value("document.querySelector('canvas').getContext('webgl2').getError()") == 0
        assert page.value(no_time), "timing should be unavailable without the GPU extension"
        # A driver rejecting the larger shader still has the material network.
        check(page, url, "?gpu=webgl2", "webgl2", """
            const proto = WebGL2RenderingContext.prototype, source = proto.shaderSource;
            proto.shaderSource = function(shader, text) {
                return source.call(this, shader, text.includes('#define RADIANCE') ? 'broken' : text);
            };
        """)
        controls(page)
        assert page.value("document.body.innerText.includes('GL NN')")
        check(page, url, "", "webgl2", no_gpu)
        check(page, url, "?gpu=auto", "webgl2", "delete WebAssembly.Suspending;")
        if webgpu:
            check(page, url, "?gpu=auto&--no-neural", "webgl2", "navigator.gpu.requestAdapter=async()=>null;")
            check(page, url, "?gpu=auto", "webgl2", "navigator.gpu.requestAdapter=async()=>({features:new Set()});")
            check(page, url, "", "webgl2", "navigator.gpu.requestAdapter=async()=>{throw Error('denied')};")
            # A rejection or stall after the probe requires a fresh canvas.
            check(page, url, "?gpu=auto&--tier&low", "webgl2",
                  "GPUAdapter.prototype.requestDevice=async()=>{throw Error('device unavailable')};")
            check(page, url, "?gpu=auto&fps=30", "webgl2",
                  "GPUAdapter.prototype.requestDevice=()=>new Promise(()=>{});")
            menu_pacing(page, "30")
        check(page, url, "?gpu=webgpu", None, no_gpu)
        check(page, url, "?gpu=invalid", None)
        check(page, url, "?gpu=webgl2&fps=invalid", None)
        check(page, url, "?gpu=auto&gpu=webgl2", None)
        check(page, url, "?gpu=auto", None, no_gpu + "HTMLCanvasElement.prototype.getContext=()=>null;")
        # Start mobile emulation before the first navigation in a clean profile.
        # Repeatedly changing device type in one tab can lose touch events.
        for backend in (("webgl2", "webgpu") if webgpu else ("webgl2",)):
            with contextlib.closing(Browser("about:blank", size=(844, 390))) as phone:
                virtual_controller(phone, url, backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--hosted", action="store_true", help="allow automatic fallback on virtual GPUs")
    parser.add_argument("--benchmark-damage", choices=("webgpu", "webgl2"), help="time six damage scenes only")
    parser.add_argument("--fixed-resolution", action="store_true", help="keep the damage benchmark at the selected tier")
    args = parser.parse_args()
    if args.fixed_resolution and not args.benchmark_damage:
        parser.error("--fixed-resolution requires --benchmark-damage")
    main(args.site.resolve(), args.hosted, args.benchmark_damage, args.fixed_resolution)
