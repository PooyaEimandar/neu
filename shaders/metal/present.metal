#include <metal_stdlib>
using namespace metal;

inline float3 pixel(device const uchar *rgb, uint2 xy,uint width) {
    uint p = (xy.y * width + xy.x) * 3;
    return float3(rgb[p], rgb[p+1], rgb[p+2]) / 255.0;
}

// Inspect the neural output directly, with no speculative camera offset.
kernel void display_rgb(device const uchar *rgb [[buffer(0)]],
                        constant uint *options [[buffer(1)]],
                        device const uchar *preview [[buffer(2)]],
                        texture2d<float, access::write> dst [[texture(0)]],
                        uint2 xy [[thread_position_in_grid]]) {
    if (xy.x >= dst.get_width() || xy.y >= dst.get_height()) return;
    float2 uv = (float2(xy)+.5f) / float2(dst.get_width(),dst.get_height());
    // Keep the inset aligned with player_hud_layout() at any window size.
    if(options[2]) {
        float2 q=(uv-float2(.7875f,7.f/9.f))*5.f;
        if(all(q>=0) && all(q<1)) {
            uint2 p=min(uint2(q*float2(320,180)),uint2(319,179));
            float3 c=pixel(preview,p,320);
            if(q.x<.004f || q.x>.996f) c=float3(.087f,.153f,.182f);
            dst.write(float4(c,1),xy);
            return;
        }
    }
    uint2 size=uint2(options[1],options[1]*9/16);
    if (!options[0] && size.x==dst.get_width() && size.y==dst.get_height()) {
        dst.write(float4(pixel(rgb,xy,size.x),1.f),xy);
        return;
    }
    float2 q = clamp(uv*float2(size)-.5f, float2(0), float2(size-1));
    uint2 a = uint2(q), b = min(a + 1, size-1);
    float2 f = fract(q);
    float3 color = mix(mix(pixel(rgb,a,size.x), pixel(rgb,uint2(b.x,a.y),size.x),f.x),
                       mix(pixel(rgb,uint2(a.x,b.y),size.x), pixel(rgb,b,size.x),f.x),f.y);
    if (options[0]) {
        float fade = smoothstep(.2f,1.f,uv.y) * (1.f - .44f*uv.x);
        float edge = 1.f - smoothstep(0.f,.28f,uv.y);
        color = mix(color, float3(.012,.035,.049), .06f + .85f*fade + .41f*edge);
    }
    dst.write(float4(color,1.f),xy);
}
