#include <metal_stdlib>
using namespace metal;

//: groups 1
kernel void scale(device float4* out [[buffer(0)]],
                  constant int& has_blocks [[buffer(1)]],
                  texture2d_array<float> layers [[texture(0)]],
                  texture2d_array<float> view [[texture(1)]],
                  texture2d<float> blocks [[texture(2)]]) {
  for (uint i = 0; i < 4; ++i)
    out[i] = layers.read(uint2(1), i & 1, i >> 1);
  out[4] = layers.read(uint2(0), 1, 2);
  out[5] = view.read(uint2(1), 1, 0);
  if (has_blocks) {
    out[6] = blocks.read(uint2(5));
    out[7] = blocks.read(uint2(9));
  }
}
