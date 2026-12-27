// fill writes two triangles that cover the target, at depths 0.5 and 0.25, and
// the indices of the second. scale reads what was drawn.
#include <metal_stdlib>
using namespace metal;

//: uniform 0 8
//: groups 6
kernel void fill(constant float* depths [[buffer(0)]],
                 device float4* corners [[buffer(1)]],
                 device uint* indices [[buffer(2)]],
                 uint id [[thread_position_in_grid]]) {
  float2 at = float2(id % 3 == 1, id % 3 == 2) * 4 - 1;
  corners[id] = float4(at, depths[id / 3], 1);
  if (id >= 3) indices[id] = id;
}

vertex float4 cover(uint id [[vertex_id]],
                    device const float4* corners [[buffer(0)]],
                    constant float4& shift [[buffer(1)]]) {
  return corners[id] + shift;
}

fragment float4 paint(constant float4& color [[buffer(0)]],
                      device const float& gain [[buffer(1)]],
                      texture2d<float> none [[texture(0)]],
                      texture2d<float> one [[texture(1)]]) {
  return color * gain * (one.read(uint2(0)).r - none.read(uint2(0)).r);
}

//: groups 1
kernel void scale(device float4* out [[buffer(0)]],
                  texture2d<float> color [[texture(0)]],
                  depth2d<float> depth [[texture(1)]]) {
  out[0] = color.read(uint2(1, 6));
  out[1] = color.read(uint2(6, 1));
  out[2] = float4(depth.read(uint2(0)), depth.read(uint2(7)), 0, 0);
}
