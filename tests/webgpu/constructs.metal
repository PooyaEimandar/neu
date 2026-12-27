// One small kernel for each thing that tools/wgsl.py translates. The test
// constructs_test.m runs each on Metal and on Dawn and compares what they wrote.
//
// Every kernel fills its output from i, the number of the thread. A line that
// starts with "//:" says what the C code would say of the slots of the next
// entry point: see constructs.py.
#include <metal_stdlib>
using namespace metal;

struct Args {
    int n[4];
    float x[4];
    uint big, one, zero, last;
};

// -- values in memory

kernel void loads_scalars(device float4 *out [[buffer(0)]], device const uchar *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    device const ushort *words = (device const ushort *)in;
    device const short *shorts = (device const short *)(in + 2);
    device const char *bytes = (device const char *)in;
    device const uint *all = (device const uint *)in;
    out[i] = float4(in[i * 3 + 1], words[i * 3], shorts[i] + bytes[i + 5], float(all[i] >> 12u));
}

kernel void loads_packed_half3(device float3 *out [[buffer(0)]],
                               device const packed_half3 *in [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
    // At an even number, at an odd one, and at one that only the GPU knows.
    half3 a = half3(in[2 * i]), b = half3(in[2 * i + 1]), c = half3(in[(i * 7) & 63]);
    out[i] = float3(a + b * 2.0h) + float3(c);
}

kernel void loads_halves(device float4 *out [[buffer(0)]], device const half *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    device const half4 *fours = (device const half4 *)in;
    device const half2 *twos = (device const half2 *)in;
    out[i] = float4(fours[i]) + float4(float2(twos[i * 2 + 1]), in[i * 3 + 2], in[i]);
}

kernel void loads_packed_float3(device float3 *out [[buffer(0)]],
                                device const packed_float3 *in [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    out[i] = float3(in[i]) + in[i + 1][2];
}

kernel void loads_small_vectors(device uint4 *out [[buffer(0)]],
                                device const uchar4 *in [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    device const ushort2 *pairs = (device const ushort2 *)in;
    device const char2 *bytes = (device const char2 *)in;
    device const short4 *shorts = (device const short4 *)in;
    int2 b = int2(bytes[i]);
    out[i] = uint4(in[i]) + uint4(uint2(pairs[i]), uint(b.x), uint(b.y)) +
             uint4(int4(shorts[i / 2]));
}

struct Plain {
    float4 a;
    uint b;
    float c[3];
    half2 d;
    int e;
    float2 f;
};

kernel void loads_struct(device float4 *out [[buffer(0)]], device const Plain *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    Plain whole = in[i];
    out[i] = whole.a + float4(in[i].c[i % 3], in[i + 1].d.y, whole.f) + float(whole.b & 255u) +
             float(in[i].e >> 24);
}

// WGSL lays out no struct like this one, so it is cut out of words.
struct Mixed {
    float3 a;
    packed_float3 b;
    uchar4 c;
    half d;
    short e;
    ushort f[3];
};

kernel void loads_struct_of_small_values(device float4 *out [[buffer(0)]],
                                         device const Mixed *in [[buffer(1)]],
                                         uint i [[thread_position_in_grid]]) {
    device const Mixed &m = in[i];
    Mixed copy = in[i + 1];
    out[i] = float4(m.a.x + float3(m.b).y, m.c[i & 3], m.d, m.e) +
             float4(copy.f[2], float3(copy.c.zyx));
}

kernel void loads_matrix(device float4 *out [[buffer(0)]], device const float4x4 *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = in[i & 7] * float4(1, 2, 3, 4) + in[i & 7][i & 3] * in[i & 3];
}

//: uniform 2 48
kernel void loads_uniform_struct(device float4 *out [[buffer(0)]],
                                 constant Args &args [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
    out[i] = float4(args.n[i & 3], args.x[(i + 1) & 3], args.last, args.n[2] + args.x[3]);
}

//: uniform 2 256
kernel void loads_uniform_values(device float4 *out [[buffer(0)]], constant float *in [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
    constant half4 *halves = (constant half4 *)in;
    constant uchar *bytes = (constant uchar *)in;
    constant ushort2 *pairs = (constant ushort2 *)in;
    constant packed_float3 *threes = (constant packed_float3 *)in;
    out[i] = float4(in[i & 63], bytes[(i * 5) & 255], float2(pairs[i & 63])) +
             float4(halves[8 + (i & 7)]) + float4(float3(threes[i & 15]), 1);
}

//: uniform 2 0
kernel void loads_weights(device float4 *out [[buffer(0)]], constant half4 *in [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    constexpr uint WIDE = 3;
    half4 sum = in[4 * WIDE + i % 2];
    for (uint k = 0; k < 4; k++) {
        constant half4 *row = in + k * WIDE;
        for (int j = 0; j <= 2; j++) sum += row[j] * half(1 + (i + k) % 5);
    }
    out[i] = float4(sum);
}

//: storage 2
kernel void loads_large_table(device float4 *out [[buffer(0)]], constant float4 *in [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    out[i] = in[i * 5];
}

kernel void stores_halves(device half4 *out [[buffer(0)]], device const float4 *in [[buffer(1)]],
                          device half *ones [[buffer(3)]],
                          device packed_half3 *threes [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = half4(in[i]);
    ones[i] = half(in[i].y * 0.5f);
    threes[i] = packed_half3(half3(in[i].zyx));
}

struct Stored {
    float3 a;
    float2 b[2];
    half4 c;
    int d;
};

kernel void stores_struct(device Stored *out [[buffer(0)]], device const float4 *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    Stored s;
    s.a = in[i].xyz;
    s.b[0] = in[i].xw;
    s.b[1] = in[i].yz;
    s.c = half4(in[i + 1]);
    s.d = int(i) - 100;
    out[2 * i] = s;
    out[2 * i + 1].b[i & 1] = in[i].zw;
    out[2 * i + 1].a.y = 5;
}

kernel void stores_bytes(device uchar *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                         device uchar4 *fours [[buffer(3)]], device short *shorts [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = uchar(in[i] * 3u);
    fours[i] = uchar4(in[i], in[i] >> 8u, i, 7);
    shorts[i] = short(int(i) * -300);
}

// A buffer with small values among others: each of them takes a word.
struct Sample {
    float depth;
    ushort tag;
    uchar kind[2];
    char side;
    uint seed;
};

kernel void stores_small_values(device Sample *out [[buffer(0)]],
                                device const uint *in [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    Sample s;
    s.depth = float(i) * 0.5f;
    s.tag = ushort(in[i]);
    s.kind[0] = uchar(i);
    s.kind[1] = uchar(in[i] >> 9u);
    s.side = char(-int(i & 127));
    s.seed = in[i];
    out[i] = s;
    out[i].tag += 3;
}

//: wide 1 words
kernel void loads_what_was_widened(device float4 *out [[buffer(0)]],
                                   device const Sample *in [[buffer(1)]],
                                   uint i [[thread_position_in_grid]]) {
    Sample s = in[i];
    out[i] = float4(in[i].depth, s.tag, s.kind[i & 1], s.side) + float(s.seed & 15u);
}

kernel void stores_pixels(device packed_uchar3 *out [[buffer(0)]],
                          device const float4 *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    float3 rgb = saturate(in[i].xyz * 0.25f + 0.5f);
    out[i] = packed_uchar3(uchar3(rgb * 255.0f + 0.5f));
}

//: wide 1 rgb24
kernel void loads_pixels(device uint4 *out [[buffer(0)]],
                         device const packed_uchar3 *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = uint4(uint3(uchar3(in[i])), in[i + 1][1]);
}

//: wide 1 rgb24
kernel void loads_a_named_pixel(device uint4 *out [[buffer(0)]],
                                device const uchar *in [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    uint first = i * 3, next = (i + 1) * 3 + 3;
    out[i] = uint4(in[first], in[first + 1], in[first + 2], in[next + 1]) + first;
}

//: wide 1 rgb24
kernel void loads_pixels_as_bytes(device uint4 *out [[buffer(0)]],
                                  device const uchar *in [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
    out[i] = uint4(in[i * 3], in[i * 3 + 1], in[i * 3 + 2], in[(i * 5) & 255]);
}

kernel void stores_elements(device float4 *out [[buffer(0)]], device const float4 *in [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    float4 a = in[i], b = 0;
    a.xz = in[i + 1].yw;
    a.zy += 1.5f;
    a.xyz *= float3(1, 2, 3);
    b[i & 3] = 4;
    b.wx = a.xy;
    out[2 * i].x = a.x;
    out[2 * i].wy = b.zw;
    out[2 * i][2] = b[(i + 1) & 3];
    out[2 * i + 1] = a;
    out[2 * i + 1][i & 3] = -1;
}

// Each thread writes one value of its own beside those of others, and reads four elsewhere.
kernel void stores_ones_beside_fours(device float *b [[buffer(0)]],
                                     device float4 *out [[buffer(3)]],
                                     uint i [[thread_position_in_grid]]) {
    device const float4 *fours = (device const float4 *)b;
    out[i] = fours[i + 512];
    b[i] = float(i + 1);
}

struct Tag {
    float a;
    ushort4 v;
    short4 s;
    uchar k;
};

kernel void stores_parts_of_small_vectors(device Tag *out [[buffer(0)]],
                                          device int4 *back [[buffer(3)]],
                                          uint i [[thread_position_in_grid]]) {
    out[i].v = ushort4(1, 2, 3, 4);
    out[i].v.z = ushort(i + 10);
    out[i].s.w = -5;
    back[i] = int4(out[i].v.y, out[i].v.z, out[i].v.w, out[i].s.w);
}

// -- values

kernel void whole_numbers(device int4 *out [[buffer(0)]], device const int *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    int a = in[i], b = in[i + 1] | 1;
    uint u = uint(a), v = uint(b);
    b = b == -1 ? 3 : b;
    out[i] = int4(a * 7919 + b, a / b, a % b, a >> (i & 31)) ^
             int4(uint4(u * v, u / v, u % v, u << (i & 31))) ^ int4(~a & b, a | b, -a, !a);
}

kernel void small_numbers_wrap(device uint4 *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
    uchar a = uchar(in[i]), b = uchar(in[i] >> 7u);
    ushort c = ushort(in[i] >> 3u);
    short d = short(in[i]);
    char e = char(in[i]);
    a += b;
    b = uchar(a * 3);
    c = ushort(c * 5 + a);
    d = short(d * 3);
    e = char(e - 100);
    a++;
    out[i] = uint4(a, uint(b) | uint(c) << 8u, uint(int(d)), uint(int(e) >> 1));
}

kernel void conversions(device float4 *out [[buffer(0)]], device const float *in [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float x = in[i];
    int n = int(x * 100);
    bool b = n > 5, whole = x;
    half h = half(x);
    out[i] = float4(n, float(uchar(n)), float(b) + float(whole) * 2 + (b + b), h * 0.1h) +
             float4(uint(abs(x)), half(n), short(x), true);
}

constant float GAIN = 0.5f;
constant half LOW_GAIN = 0.25h;

kernel void reals_as_truth(device int4 *out [[buffer(0)]], device const float *in [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    bool a = GAIN, b = in[i] * 0.125f, c = -0.75f;
    out[i] = int4(a ? 1 : 2, b ? 1 : 2, LOW_GAIN && i < 100 ? 1 : 2, c ? 1 : 2);
}

kernel void clamps_reals(device int4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    // Into fewer bits than the number needs, on both sides.
    float x = float(i) * 9.7f - 1000.0f;
    out[i] = int4(uchar(x), char(x), ushort(x * 100), short(x * 100)) +
             1000 * int4(uchar4(x + 700));
}

kernel void small_vectors(device int4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uchar4 a = uchar4(i, i + 100, i * 2, 255);
    ushort2 b = ushort2(i * 300, i * 7);
    char4 c = as_type<char4>(a);
    bool same = all(~a == uchar4(255 - i, 155 - i, 255 - i * 2, 0));
    // The number of a shift counts to the size of the type.
    ushort2 d = b << ushort2(i & 31, 17);
    uchar2 e = a.xy >> uchar2(i & 15, 9);
    out[i] = int4(~a) + 1000 * int4(-a) + 7 * int4(-c) + int4(d.x, d.y, e.x, e.y) * 3 + int(same);
}

kernel void bits_as_other_types(device uint4 *out [[buffer(0)]],
                                device const uint *in [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    uint word = in[i];
    float f = as_type<float>((word & 0x7fffffu) | 0x3f800000u);
    half2 h = as_type<half2>((word & 0x03ff03ffu) | 0x3c003c00u);
    uchar4 bytes = as_type<uchar4>(word);
    ushort2 pair = as_type<ushort2>(word);
    out[i] = uint4(as_type<uint>(f * 2), as_type<uint>(h + 1.0h), as_type<uint>(bytes),
                   uint(bytes.z) + uint(pair.y));
}

enum Kind : uint { FIRST = 3, SECOND, THIRD = FIRST * 5 };
constant float WEIGHTS[4] = {0.5f, 1.5f, -2.25f, 8.0f};
constant int STEPS = 12, HALF_STEPS = STEPS / 2 + 1;
constant float3 AXIS = float3(0.25f, 0.5f, -1.0f);
constexpr int twice(int n) { return n * 2; }

kernel void works_out_arguments_once(device int4 *out [[buffer(0)]],
                                     uint i [[thread_position_in_grid]]) {
    int n = int(i), a = twice(n++), b = twice(21);
    out[i] = int4(a, n, b, 0);
}

kernel void constants(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const float local[3] = {1, 2.5f, -3};
    constexpr float table[2] = {7, 9};
    out[i] = float4(WEIGHTS[i & 3], local[i % 3], table[i & 1], float(THIRD) + float(SECOND)) +
             float4(AXIS * float(twice(HALF_STEPS)), float(sizeof(Mixed)) + 0x1Fu + 1e2f + M_PI_F);
}

// None of these has an end in binary, so each is rounded to the nearest one there is.
constant half SMALL_ONES[] = {.0001h, .001h, .004h, .006h, .009h, .0177h, .04h, .07h};
constant float REALS[] = {.1f, .3f, .44f, .54f, 1e-6f, 1.8f, .64f, 3.3e-3f};
kernel void rounds_numbers(device float4 *out [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
    const half large[] = {.54h, .64h, .85h, 1.48h, -.223h, .7h * 1.1h, .3h + .9h, 1.h / 255.h};
    float again = i < 1000 ? .7f : float(i);
    out[i] = float4(SMALL_ONES[i & 7], REALS[i & 7], large[i & 7], again);
}

kernel void vectors(device float4 *out [[buffer(0)]], device const float4 *in [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    float4 a = in[i], b = in[i + 1].wzyx;
    float3 c = float3(a.xy, 2) * 0.5f + float3(1);
    float4 picked = select(a, b, a > 0.0f);
    out[i] = picked + float4(c, any(a.xyz < b.xyz) ? 1.0f : 2.0f) +
             (all(b.xy >= -3.0f) ? a.rgba : b.bgra) -
             float4(1 - a.x, a.yz / 4, b[1]);
}

kernel void matrices(device float4 *out [[buffer(0)]], device const float3 *in [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    float3x3 m = float3x3(in[i], in[i + 1], in[i + 2]);
    float2x2 r = float2x2(float2(0.6f, 0.8f), float2(-0.8f, 0.6f));
    float3 v = m * float3(1, 2, 3) + float3(1, 0, 2) * m + m[1];
    out[i] = float4(v, 0) + float4(r * in[i].xy, 0, 1);
}

kernel void math_functions(device float4 *out [[buffer(0)]], device const float4 *in [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    float4 a = in[i];
    float x = a.x, y = abs(a.y) + 0.125f;
    out[4 * i] = float4(fabs(x), rsqrt(y), powr(y, 1.5f), exp2(x)) +
                 float4(saturate(a.xyz), sign(x));
    out[4 * i + 1] = float4(fmin(x, y), fmax(x, y), clamp(x, -1.0f, 1.0f), mix(x, y, 0.25f)) +
                     float4(mix(a.xyz, a.wzy, 0.5f), step(0.0f, x));
    out[4 * i + 2] = float4(floor(x), ceil(x), trunc(x), fract(x)) +
                     float4(smoothstep(-1.0f, 2.0f, x), fma(x, y, 1.0f), fmod(x, y),
                            rint(x * 4.0f));
    out[4 * i + 3] = float4(length(a.xyz), dot(a, a.yxwz), length_squared(a.xy),
                            distance(a.xy, a.zw)) +
                     float4(cross(a.xyz, a.zxy + 1.0f), distance_squared(a.xy, a.wz)) +
                     float4(normalize(a.xyz + 9.0f), atan2(y, x)) + sin(x) * cos(y) + log(y);
}

kernel void rounds_near_halves(device float4 *out [[buffer(0)]],
                               uint i [[thread_position_in_grid]]) {
    // The numbers around a half, those with a half, and odd ones without any bit left for it.
    float a = as_type<float>(0x3effffffu + (i & 3) - 1), b = float(i) - 7.5f;
    float c = 8388609.0f + float(i);
    out[i] = float4(round(a), round(b), round(c), round(-a) + round(-b));
}

kernel void rounding(device float4 *out [[buffer(0)]], device const float *in [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    // Halves go away from zero.
    float x = in[i] * 8.0f;
    out[i] = float4(round(x), round(-x + 0.5f), copysign(3.0f, in[i + 1]), copysign(x, in[i + 2]));
}

kernel void bit_functions(device uint4 *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    uint x = in[i] >> (i & 31);
    out[i] = uint4(popcount(x), clz(x), ctz(x | 0x40000000u), max(min(x, 1000u), 10u));
}

kernel void unpacks_norms(device float4 *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = float4(unpack_snorm2x16_to_float(in[i]), 0, 0) + unpack_snorm4x8_to_float(in[i]) +
             unpack_unorm4x8_to_float(in[i + 1]);
}

// -- order: what happens first, and what does not happen

kernel void side_effects(device int4 *out [[buffer(0)]], device const int *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    int n = int(i), calls = 0, a = n++ * 2, b = ++n;
    // The second side of && and || runs only when it must.
    bool c = (i & 1) && ++calls > 0;
    bool d = (i & 2) || calls++ > 5;
    int e = (i & 4) ? (calls += 10) : (calls -= 10);
    int f = (a += 3, a * 2);
    n -= --a;
    out[i] = int4(n + b, calls + c + 2 * d, e + f, in[i & 7] % 5);
    int k = int(i) & 1;
    out[i][k++] += 100;
    out[i][k] *= 2;
}

static bool meets(float x, thread float &at) {
    at = x * 2.0f;
    return x > 8.0f;
}
static int bump(thread int &n) {
    n = n * 3 + 1;
    return n;
}
static int climb(thread int &n, int to) {
    for (; n < to; n += 2) {}
    return n;
}
static int weigh_three(int a, int b, int c) { return a + b * 100 + c * 10000; }

kernel void uses_what_a_test_wrote(device float4 *out [[buffer(0)]],
                                   uint i [[thread_position_in_grid]]) {
    float a = -1, b = 100, c = 100;
    float x = meets(float(i), a) ? a : 1000.0f;
    float y = (meets(float(i), b) && b < 60) ? b : 5.0f;
    if (meets(float(i), c) && c < 60) x += c;
    int n = int(i & 7), d = climb(n, 9) > 9 ? n : -n;
    out[i] = float4(x, y, a + b * 1000, d);
}

kernel void works_in_order(device int4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    int k = int(i & 7), v[4] = {k, bump(k), k, 1};
    int m = k + bump(k) * k;
    float w[2] = {float(k), length_squared(float2(bump(k), k))};
    int3 n = int3(k, bump(k), k);
    int p = weigh_three(k & 7, k++ & 7, bump(k) & 7);
    // What is assigned comes before the place that it goes to.
    v[k & 1] = bump(k) & 63;
    v[bump(k) & 1] += k & 63;
    out[i] = int4(v[0] + v[1] * 100, v[2] + m, int(w[0]) + int(w[1] * 0.001f), n.x + n.y + n.z + p);
}

struct Row {
    float a;
    float b[3];
};
static void step_on(thread float &x, thread int &n) {
    x += 30;
    n -= 2;
}

kernel void keeps_places(device float4 *out [[buffer(0)]], device const Row *in [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    // The index of a place may change once the place has a name.
    float v[4] = {1, 2, 3, 4};
    int j = int(i & 1);
    uint k = i;
    thread float &r = v[j];
    thread float *p = &v[j + 1];
    device const float *b = in[k].b;
    j = 3;
    k += 3;
    r += 10;
    *p += 20;
    step_on(v[j], j);
    out[i] = float4(v[0] + v[1] * 100, v[2] + v[3] * 100, b[0] + b[2], float(j));
}

kernel void picks_only_one_side(device float *out [[buffer(0)]],
                                device const float *in [[buffer(1)]],
                                device const uint *at [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    // The first is worked out always, the second only where it is chosen.
    float a = i & 1 ? 2.0f : 3.0f;
    float b = i & 2 ? in[at[i] & 63] : in[i] * a;
    out[i] = a + b;
}

// -- control flow

kernel void loops(device int4 *out [[buffer(0)]], device const int *in [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    int a = 0, b = 0, c = 0, d = 0;
    for (int k = 0; k < int(i & 15); k++) {
        if (k == 3) continue;
        if (k == 11) break;
        a += k * in[k];
    }
    for (int k = 0, m = 9; k < m; k += 2, m--) b += k * m;
    int left = int(i & 7);
    while (left-- > 0) c = c * 3 + left;
    do {
        d += 5;
        if (d == 20) continue;
        if (d > 40) break;
    } while (d < int(i));
    out[i] = int4(a, b, c, d);
}

kernel void unrolled_loop(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    float sum = 0;
#pragma clang loop unroll(full)
    for (int k = 0; k < 5; k++) {
        float x = in[i + uint(k)];
        if (k == 2) x *= 2;
        sum += x * WEIGHTS[k & 3];
    }
    out[i] = sum;
}

static float bend(float x) {
    float a = x * x + 0.5f, b = a * x - 0.25f, c = a * b + x, d = b * c - a;
    float e = (a + b) * (c - d) * 0.01f, f = (a - c) * (b + d) * 0.02f;
    return saturate(e * f + a * 0.125f) - saturate(d * 0.0625f - c * f) * 0.5f;
}

constant float HEAVY_TABLE[7] = {0.5f, -0.25f, 0.75f, 1.0f, -1.5f, 0.125f, 0.3f};
kernel void heavy_loops(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    // Metal's compiler may write out the light rounds, but not the heavy ones.
    float light = 0, heavy = 0, slow = 0, parts[4] = {0, 0, 0, 0};
    for (uint k = 0; k < 6; k++) light += in[i + k];
    for (int k = -2; k <= 5; k++) {
        if (k == 1) continue;
        heavy += bend(in[i] * 0.1f + float(k)) * bend(float(k) * 0.3f);
        if (heavy > 2.5f) break;
    }
#pragma clang loop unroll(disable)
    for (uint k = 0; k < 3; k++) slow = slow * 0.5f + in[i + k];
    for (int k = 0; k < 4; k++) parts[k] = bend(in[i] * 0.2f - float(k)) + bend(parts[k ^ 1]);
    for (int k = 0; k < 7; k++) slow += bend(in[i] * HEAVY_TABLE[k]) * bend(HEAVY_TABLE[k] - in[i]);
    out[i] = light + heavy * 4 + slow + parts[0] + parts[1] * 2 + parts[2] * 3 + parts[3] * 4;
}

kernel void switches(device int4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    int a = 0, b = 1, c = 0;
    switch (i % 7) {
    case 0:
    case 3: a = 5; break;
    default: a = 6; b = 2; break;
    case 4: {
        for (int k = 0; k < 9; k++) {
            if (k == 5) break;
            b += k;
        }
        break;
    }
    case 5: a = -1; b = 7; break;
    }
    switch (Kind(i & 7)) {
    case FIRST: c = 1; break;
    case SECOND: c = 2; break;
    }
    out[i] = int4(a, b, c, 1);
}

static float early(float x, int n) {
    if (n == 0) return x;
    if (n < 0) {
        if (x > 0.0f) return -x;
        else return x * 2;
    }
    for (int k = 0; k < n; k++)
        if (x > float(k)) return float(k);
    return 99;
}

kernel void early_returns(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = 1;
    if (i % 5 == 0) return;
    out[i] = early(in[i], int(i % 5) - 2);
}

// An axis that is picked from a few is written out for each: a rule for speed.
kernel void picked_axis(device float4 *out [[buffer(0)]], device const float4 *in [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float3 at = in[i].xyz, way = in[i + 1].xyz + 5.0f;
    int axis = at.x < at.y ? (at.x < at.z ? 0 : 2) : (at.y < at.z ? 1 : 2);
    float near = at[axis] / way[axis];
    at[axis] += way[axis];
    way[axis] = -way[axis];
    out[i] = float4(at, near) + way.xyzx;
}

kernel void names_and_scopes(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    // Words that WGSL keeps for itself, and one name for several variables.
    float var = 1, let = 2, fn = 3, target = float(i), loop = 0;
    {
        float var = 10;
        loop += var;
        {
            int var = 20;
            loop += float(var);
        }
    }
    for (int var = 0; var < 3; var++) loop += float(var);
    out[i] = float4(var, let + fn, target, loop);
}

struct Named {
    float a;
    float b[3];
};

kernel void names_that_come_again(device Named *out [[buffer(0)]],
                                  device const int *in [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
    // The place was made with the i of the thread.
    device Named &at = out[i];
    for (uint i = 0; i < 3; i++) at.b[i] = float(i + 1);
    float a = float(i);
    thread float &r = a;
    {
        float a = 5;
        r += a;
    }
    // This n stays the same, and the next one does not.
    {
        int n = in[i] & 63;
        a += float(n);
    }
    {
        int n = in[i + 1] & 63, before = n++;
        a += float(before) * 100 + float(n) * 10000;
    }
    at.a = a;
}

// -- functions

static float sum(device const float *from, int n) {
    float s = 0;
    for (int k = 0; k < n; k++) s += from[k];
    return s;
}
static float weigh(constant float *table, float x, int k) { return table[k & 3] * x; }
static void fill(thread float *to, int n, float x) {
    for (int k = 0; k < n; k++) to[k] = x + float(k);
}
static void swap(thread float &a, thread float &b) {
    float c = a;
    a = b;
    b = c;
}
static void put(device float4 &to, float x) { to = float4(x, x + 1, x + 2, 0); }
static float maybe(device const float *from, uint i) { return from ? from[i] : -5.0f; }
static int over(int x) { return x + 1; }
static float over(float x) { return x * 0.5f; }
template <class T> static T blend(T a, T b, float t) { return a + (b - a) * t; }
constant float OTHER[4] = {4, 3, 2, 1};

kernel void functions(device float4 *out [[buffer(0)]], device const float *in [[buffer(1)]],
                      device const float *more [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    float held[4];
    fill(held, 4, in[i]);
    float a = sum(in + i, 3), b = sum(more + 2 * i, 2);
    swap(a, b);
    float4 v = float4(a, b, held[i & 3], maybe(in, i));
    swap(held[0], held[1]);
    v.y += held[0];
    out[2 * i] = v + weigh(WEIGHTS, 2, int(i)) + weigh(OTHER, 3, int(i)) + maybe(nullptr, i);
    put(out[2 * i + 1], float(over(int(i))) + over(3.0f));
    out[2 * i + 1].w = blend(1.0f, 2.0f, 0.25f) + blend(float2(1), float2(3), 0.5f).y;
}

struct Source {
    device const float *values;
    device const uint *order;
    uint base;
};
static float follow(Source s, uint i) { return s.values[s.order[s.base + i] & 63u]; }

kernel void struct_of_pointers(device float *out [[buffer(0)]],
                               device const float *in [[buffer(1)]],
                               device const uint *order [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    Source source = {in, order, i & 3};
    out[i] = follow(source, i);
}

kernel void moving_pointers(device float *out [[buffer(0)]], device const half *in [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    device const half *at = in + i, *row = in + 400;
    float s = 0;
    for (int k = 0; k < 4; k++, at += 2) {
        s += float(*at) * float(row[1]);
        row += 3;
    }
    device const half *either = i & 1 ? in + 7 : in + i;
    out[i] = s + either[2] + *(in + 1);
}

// -- groups of threads

//: groups 16
kernel void shares_in_groups(device uint2 *out [[buffer(0)]], device const uint *in [[buffer(1)]],
                             uint i [[thread_position_in_grid]],
                             uint group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint shared[16];
    shared[lane] = in[i] >> 8u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = uint2(shared[(lane + 5) & 15] + group, shared[15 - lane]);
}

//: groups 8 4
kernel void threads_in_a_plane(device uint2 *out [[buffer(0)]],
                               uint2 at [[thread_position_in_grid]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    out[at.y * 16 + at.x] = at * 100 + group * 10 + lane;
}

// -- textures

kernel void reads_textures(device float4 *out [[buffer(0)]], texture2d<float> flat [[texture(0)]],
                           texture2d_array<float> layers [[texture(1)]],
                           texture3d<half> solid [[texture(2)]],
                           depth2d<float> depth [[texture(3)]],
                           texture2d<uint> whole [[texture(4)]],
                           uint i [[thread_position_in_grid]]) {
    uint2 at = uint2(i & 15, i >> 4);
    out[i] = flat.read(at) + flat.read(at / 4, 2) + layers.read(at, i & 3) +
             float4(solid.read(uint3(at / 2, i & 7))) + depth.read(at) +
             float4(whole.read(at) & 255u);
}

kernel void samples_textures(device float4 *out [[buffer(0)]], texture2d<float> flat [[texture(0)]],
                             texture2d_array<half> layers [[texture(1)]],
                             texture3d<float> solid [[texture(2)]],
                             texturecube<float> sky [[texture(5)]],
                             uint i [[thread_position_in_grid]]) {
    constexpr sampler near(filter::nearest), smooth(filter::linear, address::repeat);
    constexpr sampler mips(filter::linear, mip_filter::linear, address::mirrored_repeat);
    constexpr sampler dots(coord::pixel, filter::linear);
    // Beside the middle of a texel, where the nearest one is not in doubt.
    float2 at = (float2(i & 15, i >> 4) + 0.375f) / 16.0f;
    float4 a = flat.sample(near, at) + flat.sample(smooth, at * 2 + 0.3f);
    float4 b = flat.sample(mips, at * 3 - 1, level(1.5f)) + flat.sample(dots, at * 16);
    float4 c = float4(layers.sample(smooth, at, i & 3)) + solid.sample(smooth, float3(at, 0.4f));
    out[i] = a + b + c + sky.sample(mips, float3(at - 0.5f, 0.7f), level(1));
}

static float2 step_to(thread float2 &at) {
    at = at.yx + 0.25f;
    return at;
}

kernel void samples_in_order(device float4 *out [[buffer(0)]], texture2d<float> flat [[texture(0)]],
                             uint i [[thread_position_in_grid]]) {
    constexpr sampler smooth(filter::linear, address::repeat);
    float2 at = float2(i & 15, i >> 4) / 16.0f;
    uint k = i & 7;
    float4 a = flat.sample(smooth, at, level(length_squared(step_to(at)) * 0.0f));
    out[i] = a + flat.read(uint2(k, k++), k & 1) * 10 + float4(at, 0, 0);
}

kernel void samples_with_gradients(device float4 *out [[buffer(0)]],
                                   texture2d<float> flat [[texture(0)]],
                                   uint i [[thread_position_in_grid]]) {
    constexpr sampler fine(filter::linear, mip_filter::linear, max_anisotropy(4), address::repeat);
    float2 at = float2(i & 15, i >> 4) / 16.0f;
    gradient2d slope(float2(0.11f, 0), float2(0, 0.1f));
    out[i] = flat.sample(fine, at, slope) +
             flat.sample(fine, at, gradient2d(float2(0.2f), float2(0.1f)));
}

kernel void clamps_to_zero(device float4 *out [[buffer(0)]], texture2d<float> flat [[texture(0)]],
                           uint i [[thread_position_in_grid]]) {
    constexpr sampler edge(filter::linear, address::clamp_to_zero);
    constexpr sampler mips(filter::linear, mip_filter::linear, address::clamp_to_zero);
    float2 at = float2(i & 15, i >> 4) / 10.0f - 0.3f;
    // One level, a mix of two, and a slope of two texels for a level of 1.
    out[i] = flat.sample(edge, at) + flat.sample(mips, at, level(1.4f)) +
             flat.sample(mips, at, gradient2d(float2(0.125f, 0), float2(0, 0.125f)));
}

kernel void compares_depth(device float4 *out [[buffer(0)]], depth2d<float> depth [[texture(3)]],
                           uint i [[thread_position_in_grid]]) {
    constexpr sampler shade(filter::linear, compare_func::less_equal);
    out[i] = depth.sample_compare(shade, (float2(i & 15, i >> 4) + 0.3f) / 16.0f, 0.5f);
}

kernel void sizes_of_textures(device uint4 *out [[buffer(0)]], texture2d<float> flat [[texture(0)]],
                              texture2d_array<float> layers [[texture(1)]],
                              texture3d<float> solid [[texture(2)]],
                              uint i [[thread_position_in_grid]]) {
    out[i] = uint4(flat.get_width(), flat.get_height(1), flat.get_num_mip_levels(),
                   solid.get_depth()) +
             uint4(layers.get_array_size() * i);
}

//: format 0 rgba8unorm 1 rgba16float 2 rgba16float 3 rgba32float
kernel void writes_textures(texture2d<float, access::write> flat [[texture(0)]],
                            texture2d_array<half, access::write> layers [[texture(1)]],
                            texture3d<float, access::write> solid [[texture(2)]],
                            texturecube<float, access::write> sky [[texture(3)]],
                            uint i [[thread_position_in_grid]]) {
    uint2 at = uint2(i & 15, i >> 4);
    float4 color = float4(float2(at) / 16.0f, float(i) / 256.0f, 1);
    flat.write(color, at);
    layers.write(half4(color * 3), at, i & 3);
    solid.write(color - 0.5f, uint3(at / 2, i & 7));
    sky.write(color * 100.0f, at / 2, i % 6);
}

// -- the two stages of a draw

struct Corner {
    float4 at [[position]];
    float2 place;
    half4 tint;
    uint side [[flat]];
};

//: uniform 2 48
vertex Corner corner(device const float4 *in [[buffer(1)]], constant Args &args [[buffer(2)]],
                     uint i [[vertex_id]], uint copy [[instance_id]]) {
    // Three triangles at three depths, which cross in the middle, drawn one by one.
    uint side = copy, turn = i % 3;
    float angle = float(side) + float(turn) * 2.1f;
    Corner c;
    c.at = float4(cos(angle) * 0.9f, sin(angle) * 0.9f, 0.2f + 0.3f * float((side + turn) % 3), 1);
    c.place = float2(turn & 1, turn >> 1) * 4.0f;
    c.tint = half4(half3(in[3 * copy + i].xyz * 0.1f + 0.5f), 0.75h);
    c.side = side + args.one;
    return c;
}

//: uniform 0 48
fragment float4 pixel(Corner c [[stage_in]], constant Args &args [[buffer(0)]],
                      texture2d<float> flat [[texture(0)]]) {
    constexpr sampler smooth(filter::linear, mip_filter::linear, address::repeat);
    if (fract(c.place.x) < 0.2f) discard_fragment();
    float2 slope = dfdx(c.place) + dfdy(c.place);
    c.place += 0.25f;
    constexpr sampler edge(filter::linear, mip_filter::linear, address::clamp_to_zero);
    return flat.sample(smooth, c.place) * float4(c.tint) + float4(slope, fwidth(c.place.x), 0) +
           float(c.side) * args.x[1] + flat.sample(edge, c.place * 0.4f - 0.2f);
}
