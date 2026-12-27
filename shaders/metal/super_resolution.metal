#include <metal_stdlib>
using namespace metal;

// NTU1, the learned temporal upscaler. Plain compute over buffers, so it
// ports to any compute API. srFeatures summarises each frame pixel's 3 x 3
// neighbourhood at the frame extent; srResolve then gives every output pixel
// a linear head on top of a bilinear base, and blends in the reprojected
// history. The output is num / den times the frame: den x den frame pixels
// make a tile of num x num output pixels, and each place in it, a phase, has
// a head of its own. upscale.h repeats the sizes;
// research/arena/temporal_upscale.py is the reference.
//
// Two shapes of one network: a full frame is colour and mesh coverage into 16
// features (C = 4, H = 16); the world alone is colour into 8 (C = 3, H = 8),
// which has nothing to cover it and more pixels to go through.
//
// Weights are halfs in half4 groups: the 3 x 3 x C -> H convolution and its
// bias, the H -> H mix and its bias, one H -> 4 head and bias per phase, then
// the four history-blend coefficients.
struct SrSize {
    int width;    // frame pixels
    int height;
    int num;      // output pixels per den frame pixels along each axis
    int den;
    int history;  // 1 when `prior` holds the previous output
};

// Where the mix and the heads start, in half4s.
constexpr uint srMix(uint C, uint H) { return 9 * C * (H / 4) + H / 4; }
constexpr uint srHeads(uint C, uint H) { return srMix(C, H) + H * (H / 4) + H / 4; }
constant half3 SR_LUMA = half3(.24h, .64h, .12h);

inline half4 srLeaky(half4 x) { return max(x, x * .1h); }

// One thread per frame pixel: H features and the colour box of the
// neighbourhood. Taps outside the frame repeat its edge. The centre tap
// gives its colour; the others give their difference from it.
template <uint C, uint H>
inline void srExtract(device const half4 *frame, constant half4 *w, device half4 *features, device packed_half3 *box,
                      constant SrSize &size, uint i) {
    constexpr uint G = H / 4, MIX = srMix(C, H), HEADS = srHeads(C, H);
    int2 xy = int2(i % uint(size.width), i / uint(size.width));
    if (xy.y >= size.height) return;
    half4 centre = frame[i];
    half4 a[G];
    for (uint o = 0; o < G; o++) a[o] = w[MIX - G + o];
    half3 lo = centre.rgb, hi = centre.rgb;
    for (uint k = 0; k < 9; k++) {
        int2 q = clamp(xy + int2(int(k % 3) - 1, int(k / 3) - 1), int2(0), int2(size.width - 1, size.height - 1));
        half4 v = frame[q.x + q.y * size.width];
        lo = min(lo, v.rgb);
        hi = max(hi, v.rgb);
        if (k != 4) v.rgb -= centre.rgb;
        for (uint j = 0; j < C; j++) {
            constant half4 *row = w + (k * C + j) * G;
            for (uint o = 0; o < G; o++) a[o] += v[j] * row[o];
        }
    }
    half4 b[G];
    for (uint o = 0; o < G; o++) {
        a[o] = srLeaky(a[o]);
        b[o] = w[HEADS - G + o];
    }
    for (uint j = 0; j < H; j++) {
        constant half4 *row = w + MIX + j * G;
        half x = a[j / 4][j % 4];
        for (uint o = 0; o < G; o++) b[o] += x * row[o];
    }
    for (uint o = 0; o < G; o++) features[G * i + o] = srLeaky(b[o]);
    box[2 * i] = lo;
    box[2 * i + 1] = hi;
}
kernel void srFeatures(device const half4 *frame [[buffer(0)]], constant half4 *w [[buffer(1)]],
                       device half4 *features [[buffer(2)]], device packed_half3 *box [[buffer(3)]],
                       constant SrSize &size [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    srExtract<4, 16>(frame, w, features, box, size, i);
}
kernel void srFeaturesWorld(device const half4 *frame [[buffer(0)]], constant half4 *w [[buffer(1)]],
                            device half4 *features [[buffer(2)]], device packed_half3 *box [[buffer(3)]],
                            constant SrSize &size [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    srExtract<3, 8>(frame, w, features, box, size, i);
}

inline half3 srTexel(device const half4 *image, int i) { return image[i].rgb; }
inline half3 srTexel(device const packed_half3 *image, int i) { return half3(image[i]); }
template <typename T>
inline half3 srBilinear(device const T *image, int width, int height, float2 at) {
    at = clamp(at, float2(0), float2(width - 1, height - 1));
    int2 a = int2(at), b = min(a + 1, int2(width - 1, height - 1));
    half2 f = half2(at - float2(a));
    half3 top = mix(srTexel(image, a.x + a.y * width), srTexel(image, b.x + a.y * width), f.x);
    half3 bottom = mix(srTexel(image, a.x + b.y * width), srTexel(image, b.x + b.y * width), f.x);
    return mix(top, bottom, f.y);
}

// Gives output pixel `o` its colour: the reprojected history clamped to the
// box, blended in by the learned trust. `m` is frameMotion's: the offset to
// the same surface in the previous output, the disocclusion and the coverage.
inline void srFinish(half3 color, half trust, int2 o, int width, int height, half4 m, half3 lo, half3 hi, half4 blend,
                     device const packed_half3 *prior, device packed_half3 *next, device packed_uchar3 *rgb, int history) {
    if (history != 0) {
        float2 from = float2(o) + float2(m.xy);
        if (all(from >= -.5f) && all(from <= float2(width, height) - .5f)) {
            half3 old = srBilinear(prior, width, height, from);
            half3 clamped = clamp(old, lo, hi);
            half moved = min(1.h, length(m.xy) * .125h);
            half logit = trust + blend.x * m.z + blend.y * dot(abs(old - clamped), SR_LUMA) + blend.z * moved + blend.w;
            color = mix(color, clamped, 1.h / (1.h + exp(clamp(-logit, -12.h, 12.h))));
        }
    }
    color = saturate(color);
    uint k = uint(o.x + o.y * width);
    next[k] = color;
    rgb[k] = uchar3(rint(float3(color) * 255.f));
}

// A full frame, num times smaller: one thread per frame pixel. Its num x num
// output pixels share its features and the 3 x 3 colours their bilinear bases
// come from, and a SIMD group reads one head at a time.
kernel void srResolve(device const half4 *frame [[buffer(0)]],
                      device const half4 *features [[buffer(1)]],
                      device const packed_half3 *box [[buffer(2)]],
                      device const half4 *motion [[buffer(3)]],
                      constant half4 *w [[buffer(4)]],
                      device const packed_half3 *prior [[buffer(5)]],
                      device packed_half3 *next [[buffer(6)]],
                      device packed_uchar3 *rgb [[buffer(7)]],
                      constant SrSize &size [[buffer(8)]],
                      uint i [[thread_position_in_grid]]) {
    constexpr uint HEADS = srHeads(4, 16);
    int n = size.num;
    int2 c = int2(i % uint(size.width), i / uint(size.width));
    if (c.y >= size.height) return;
    half3 near[3][3];
    for (int k = 0; k < 9; k++) {
        int2 q = clamp(c + int2(k % 3 - 1, k / 3 - 1), int2(0), int2(size.width - 1, size.height - 1));
        near[k / 3][k % 3] = frame[q.x + q.y * size.width].rgb;
    }
    half4 h[4] = {features[4 * i], features[4 * i + 1], features[4 * i + 2], features[4 * i + 3]};
    half4 m = motion[i], blend = w[HEADS + 17 * uint(n * n)];
    half3 lo = half3(box[2 * i]), hi = half3(box[2 * i + 1]);
    for (int py = 0; py < n; py++) {
        // Where this output row falls between frame rows, as srBilinear finds
        // it: the row above or below and the weight of the lower one.
        float ry = (float(py) + .5f) / float(n) - .5f;
        int ya = ry < 0.f ? 0 : 1;
        half fy = half(ry < 0.f ? ry + 1.f : ry);
        for (int px = 0; px < n; px++) {
            constant half4 *head = w + HEADS + 17 * uint(py * n + px);
            half4 r = head[16];
            for (uint j = 0; j < 16; j++) r += h[j / 4][j % 4] * head[j];
            float rx = (float(px) + .5f) / float(n) - .5f;
            int xa = rx < 0.f ? 0 : 1;
            half fx = half(rx < 0.f ? rx + 1.f : rx);
            half3 top = mix(near[ya][xa], near[ya][xa + 1], fx);
            half3 bottom = mix(near[ya + 1][xa], near[ya + 1][xa + 1], fx);
            srFinish(mix(top, bottom, fy) + r.rgb, r.w, c * n + int2(px, py), size.width * n, size.height * n, m, lo, hi,
                     blend, prior, next, rgb, size.history);
        }
    }
}

// The world alone, num / den times smaller: one thread per output pixel. At
// most 2 x 2 of them share a frame pixel, too few to pay for reading and
// writing memory out of order.
kernel void srResolveWorld(device const half4 *frame [[buffer(0)]],
                           device const half4 *features [[buffer(1)]],
                           device const packed_half3 *box [[buffer(2)]],
                           device const half4 *motion [[buffer(3)]],
                           constant half4 *w [[buffer(4)]],
                           device const packed_half3 *prior [[buffer(5)]],
                           device packed_half3 *next [[buffer(6)]],
                           device packed_uchar3 *rgb [[buffer(7)]],
                           constant SrSize &size [[buffer(8)]],
                           uint t [[thread_position_in_grid]]) {
    constexpr uint HEADS = srHeads(3, 8);
    int n = size.num, d = size.den;
    int width = size.width / d * n, height = size.height / d * n;
    int2 o = int2(t % uint(width), t / uint(width));
    if (o.y >= height) return;
    int2 at = (2 * o + 1) * d, c = at / (2 * n);  // the frame pixel under the centre
    int2 phase = o % n;
    constant half4 *head = w + HEADS + 9 * uint(phase.y * n + phase.x);
    uint i = uint(c.x + c.y * size.width);
    half4 a = features[2 * i], b = features[2 * i + 1];
    half4 r = head[8] + a.x * head[0] + a.y * head[1] + a.z * head[2] + a.w * head[3] + b.x * head[4] + b.y * head[5] +
              b.z * head[6] + b.w * head[7];
    half3 base = srBilinear(frame, size.width, size.height, float2(at) / float(2 * n) - .5f);
    srFinish(base + r.rgb, r.w, o, width, height, motion[i], half3(box[2 * i]), half3(box[2 * i + 1]),
             w[HEADS + 9 * uint(n * n)], prior, next, rgb, size.history);
}

// NEUG, one-frame-ahead frame generation: the output frame halfway between
// two presented ones. `motion` is frameMotion's for `next` against `prev`
// (frame extent, offsets in output pixels). Each output pixel takes the
// surface halfway along its motion from both frames, and a five-input
// network chooses between them where they disagree: disocclusions, the
// weapon, and motion that changes across an edge.
// Weights: 5 -> 8 (leaky) -> 1 as half4 groups, 15 in all.
inline half3 fgTap(device const packed_uchar3 *rgb, int2 p, int width) {
    return half3(rgb[p.x + p.y * width]) * (1.h / 255.h);
}

inline half3 fgBilinear(device const packed_uchar3 *rgb, int width, int height, float2 at) {
    at = clamp(at, float2(0), float2(width - 1, height - 1));
    int2 a = int2(at), b = min(a + 1, int2(width - 1, height - 1));
    half2 f = half2(at - float2(a));
    half3 top = mix(fgTap(rgb, a, width), fgTap(rgb, int2(b.x, a.y), width), f.x);
    half3 bottom = mix(fgTap(rgb, int2(a.x, b.y), width), fgTap(rgb, b, width), f.x);
    return mix(top, bottom, f.y);
}

kernel void fgInterpolate(device const packed_uchar3 *prev [[buffer(0)]],
                          device const packed_uchar3 *next [[buffer(1)]],
                          device const half4 *motion [[buffer(2)]],
                          device const half4 *w [[buffer(3)]],
                          device packed_uchar3 *out [[buffer(4)]],
                          constant SrSize &size [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    int f = size.num;  // a whole factor: den is 1
    int width = size.width * f, height = size.height * f;
    int2 o = int2(i % uint(width), i / uint(width));
    if (o.y >= height) return;
    half4 m = motion[o.x / f + o.y / f * size.width];
    float2 half_way = float2(m.xy) * .5f;
    float2 centre = float2(o);
    half3 a = fgBilinear(prev, width, height, centre + half_way);
    half3 b = fgBilinear(next, width, height, centre - half_way);
    int2 there = clamp(int2(centre - half_way) / f, int2(0), int2(size.width - 1, size.height - 1));
    half2 other = motion[there.x + there.y * size.width].xy;
    half speed = length(m.xy);
    half x[5] = {dot(abs(a - b), SR_LUMA) * 4.h, m.z, m.w, min(1.h, speed * (1.h / 64.h)),
                 min(1.h, length(other - m.xy) / (speed + 1.h))};
    half4 h0 = w[10], h1 = w[11];
    for (uint j = 0; j < 5; j++) {
        h0 += x[j] * w[2 * j];
        h1 += x[j] * w[2 * j + 1];
    }
    half logit = dot(srLeaky(h0), w[12]) + dot(srLeaky(h1), w[13]) + w[14].x;
    half3 c = mix(a, b, 1.h / (1.h + exp(clamp(-logit, -12.h, 12.h))));
    out[i] = uchar3(rint(float3(saturate(c)) * 255.f));
}
