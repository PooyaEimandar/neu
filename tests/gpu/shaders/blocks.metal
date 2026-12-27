#include <metal_stdlib>
using namespace metal;

//: groups 1
kernel void scale(device float* out [[buffer(0)]],
                  constant int2& block [[buffer(1)]],
                  texture2d<float> image [[texture(0)]]) {
  for (uint i = 0; i < 4; ++i)
    out[i] = image.read(uint2(block) * uint2(i % 2, i / 2)).x;
  out[4] = image.read(uint2(block) * 2 - 1).x;
}
