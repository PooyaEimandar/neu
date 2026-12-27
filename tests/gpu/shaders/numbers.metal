// For gpu_test.c. The lines with //: are for WebGPU: tests/webgpu/constructs.py
// explains them.
#include <metal_stdlib>
using namespace metal;

kernel void scale(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                  constant int2& args [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  if (id < uint(args.x)) out[id] = in[id] * float(args.y);
}

kernel void fill(device int* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  out[id] = int(id) * 3;
}
