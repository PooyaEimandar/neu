// Frontline stores one sRGB pixel per word. Cairo supplies premultiplied BGRA.
@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read> preview: array<u32>;
@group(0) @binding(2) var<storage, read> overlay: array<u32>;
@group(0) @binding(3) var<uniform> options: vec4u;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

fn pixel(p: vec2i) -> vec3f {
    let xy = vec2u(clamp(p, vec2i(0), vec2i(1919, 1079)));
    return unpack4x8unorm(frame[xy.y * 1920u + xy.x]).rgb;
}

@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= options.xy) { return; }
    let at = id.y * options.x + id.x;
    let p = vec2f(id.xy) + 0.5;
    let uv = p.xy / vec2f(options.xy);
    let xy = uv * vec2f(1920, 1080) - 0.5;
    let a = vec2i(floor(xy));
    let f = fract(xy);
    var colour = mix(mix(pixel(a), pixel(a + vec2i(1, 0)), f.x),
                     mix(pixel(a + vec2i(0, 1)), pixel(a + vec2i(1)), f.x), f.y);
    if options.z != 0u {
        let fade = smoothstep(0.2, 1.0, uv.y) * (1.0 - 0.44 * uv.x);
        colour = mix(colour, vec3f(0.012, 0.035, 0.049),
                     0.06 + 0.85 * fade + 0.41 * (1.0 - smoothstep(0.0, 0.28, uv.y)));
    }
    let q = (uv - vec2f(0.7875, 7.0 / 9.0)) * 5.0;
    if options.w != 0u && all(q >= vec2f(0)) && all(q < vec2f(1)) {
        let tap = vec2u(q * vec2f(320, 180));
        colour = unpack4x8unorm(preview[tap.y * 320u + tap.x]).rgb;
    }
    let hud = unpack4x8unorm(overlay[at]);
    result[at] = pack4x8unorm(vec4f(colour.bgr * (1.0 - hud.a) + hud.rgb, 1));
}
