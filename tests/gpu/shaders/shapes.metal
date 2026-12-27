#include <metal_stdlib>
using namespace metal;

//: format 0 rgba16float 1 rgba16float
//: groups 32
kernel void fill(texturecube<float, access::write> sky [[texture(0)]],
                 texture3d<float, access::write> volume [[texture(1)]],
                 uint id [[thread_position_in_grid]]) {
  uint3 at = uint3(id % 4, id / 4 % 4, id / 16);
  if (at.z < 6) sky.write(float4(at.z), at.xy, at.z);
  if (all(at < uint3(2, 2, 3))) volume.write(float4(at.z + 10), at);
}

//: groups 1
kernel void scale(device float* out [[buffer(0)]],
                  texturecube<float> sky [[texture(0)]],
                  texture3d<float> volume [[texture(1)]]) {
  constexpr sampler nearest(filter::nearest, mip_filter::nearest);
  // WebGPU can only look at a cube along a direction.
  for (uint i = 0; i < 6; ++i) {
    float3 way = float3(i / 2 == 0, i / 2 == 1, i / 2 == 2) * (i % 2 == 1 ? -1.0f : 1.0f);
    out[i] = sky.sample(nearest, way, level(2)).x;
  }
  for (uint i = 0; i < 3; ++i) out[6 + i] = volume.read(uint3(1, 1, i)).x;
}
