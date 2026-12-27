#include <metal_stdlib>
using namespace metal;

//: format 0 rgba16float
kernel void fill(texture2d<float, access::write> image [[texture(0)]],
                 uint id [[thread_position_in_grid]]) {
  uint2 at = uint2(id % 640, id / 640);
  bool inside = at.x < 480 && at.y < 270;
  if (at.y < 360) image.write(inside ? float4(0.5) : float4(0), at);
}

//: groups 1
kernel void scale(device float4* out [[buffer(0)]],
                  texture2d<float> image [[texture(0)]]) {
  out[0] = image.read(uint2(960, 540));
  out[1] = image.read(uint2(1900, 1060));
}
