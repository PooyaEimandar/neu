// Kernels that run several times in one pass. Each run writes eight numbers of
// its own and has two arguments: which eight, and what to add.
#include <metal_stdlib>
using namespace metal;

//: uniform 1 16 2 8
//: groups 4
//: runs 3
//: own 2
kernel void fill(device int* out [[buffer(0)]], constant int4& shared [[buffer(1)]],
                 constant int2& args [[buffer(2)]],
                 uint group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_threadgroup]]) {
  out[args.x * 8 + group * 4 + lane] = shared[lane] + args.y;
}

static int twice(constant int2& args) { return 2 * args.y; }

//: uniform 0 8
//: groups 4
//: runs 3
//: own 0
kernel void scale(constant int2& args [[buffer(0)]], device int* out [[buffer(4)]],
                  uint id [[thread_position_in_grid]]) {
  out[args.x * 8 + id] = twice(args) + int(id);
}
