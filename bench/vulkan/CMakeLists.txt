# Keep frames.c in C even when the Metal benchmark uses Objective-C.
add_executable(neu_bench_vulkan ../neu_bench.c ../frames.c)
target_link_libraries(neu_bench_vulkan PRIVATE neu::renderer_vulkan neu::net neu::options)
target_include_directories(neu_bench_vulkan PRIVATE ..)
