# The same program with the renderer on WebGPU. bench/compare_backends.py holds
# the frames of the two together.
add_executable(neu_bench_webgpu ../neu_bench.c ../frames.c)
target_link_libraries(neu_bench_webgpu PRIVATE neu::renderer_webgpu neu::net neu::options)
target_include_directories(neu_bench_webgpu PRIVATE ..)
