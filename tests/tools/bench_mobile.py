"""Write an optional touch replay beside a local Frontline build for device testing."""

import argparse
from pathlib import Path

from test_browser import damage_clock


REPLAY = """
// Drive the same virtual controller as touch input, without pointer capture.
Element.prototype.requestPointerLock = undefined;
async function until(done) {
    const deadline = performance.now() + 60000;
    while (!done()) {
        if (performance.now() > deadline) throw Error('Timed out waiting for ' + done);
        await new Promise(requestAnimationFrame);
    }
}
async function ticks(n) {
    const start = gameTick();
    await until(() => ticksSince(start) >= n);
}
async function walk(key, reached) {
    const code = key.charCodeAt(0);
    Module._page_pad_key(code, 1);
    try { await until(reached); } finally { Module._page_pad_key(code, 0); }
    await ticks(4);
}
async function aim(x, z, h) {
    const [px, pz, sx, sz, pitch] = camera();
    const yaw = Math.atan2(x-px, z-pz) - Math.atan2(sx, sz);
    const elevation = Math.atan2(h-1.5, Math.hypot(x-px, z-pz));
    const scale = 180 / Math.PI / .08;
    Module._page_pad_aim(Math.round(yaw*scale), Math.round((Math.asin(pitch)-elevation)*scale));
    await ticks(8);
}
async function run() {
    await until(() => document.getElementById('splash').hidden && window.camera);
    for (const code of ['Enter', 'KeyP'])
        for (const type of ['keydown', 'keyup'])
            window.dispatchEvent(new KeyboardEvent(type, {code}));
    await ticks(10);
    await aim(0, 0, 1.5);
    await walk('A', () => camera()[0] < -4.4);
    await walk('W', () => camera()[1] > -13.35);
    await walk('A', () => camera()[0] < -6.55);
    await walk('W', () => camera()[1] > -8.25);
    const [x, z] = camera();
    await aim(-8.15, z + (-7.5/.922-z)*(-8.15-x)/(-12.05-x), 1.09);
    await ticks(30);
    window.samples = {frames: [], gpu: []};
    for (let i=0; i<4; i++) {
        Module._page_pad_key(0, 1);
        Module._page_pad_key(0, 0);
        await ticks(30);
    }
    await until(() => samples.frames.length >= 152);
    const {frames} = samples;
    window.samples = null;
    if (damagedScreens() !== 1) throw Error('The secondary contact missed the LCD');
    const deltas = frames.slice(1).map((t,i) => t-frames[i]).sort((a,b) => a-b);
    const fps = 1000*deltas.length/(frames.at(-1)-frames[0]);
    const percentile = p => deltas[Math.ceil(deltas.length*p)-1].toFixed(2);
    return backend + ' · ' + fps.toFixed(2) + ' FPS · p50 ' + percentile(.5)
        + ' ms · p95 ' + percentile(.95) + ' ms · worst ' + percentile(1) + ' ms';
}
function report(message) {
    const result = document.createElement('output');
    result.id = 'replay-result';
    result.style.cssText = 'position:fixed;inset:40% 5% auto;background:#000;color:#fff;padding:1em;z-index:100';
    result.textContent = message;
    document.body.append(result);
}
window.addEventListener('load', () => run().then(report, e => report(String(e))));
"""


def write_page(site, backend):
    # Unlike the desktop replay, the phone advances by simulation ticks
    # while recording. Keep tracking the camera clock during each shot.
    clock = damage_clock(backend, track=True)
    query = f'?gpu={backend}&fps=30&--tier&low&--neural-radiance'
    js = f"const backend = '{backend}'; history.replaceState(null, '', '{query}');"
    script = '<script>(() => {\n' + js + clock + REPLAY + '})();</script>'
    html = (site / 'index.html').read_text()
    page = site / f'bench-{backend}.html'
    page.write_text(html.replace('<head>', '<head>' + script, 1))
    return page


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', type=Path)
    args = parser.parse_args()
    for api in ('webgl2', 'webgpu'):
        print(write_page(args.site, api))
