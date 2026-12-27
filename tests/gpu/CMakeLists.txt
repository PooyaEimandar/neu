# The GPU layer. gpu_test.c, resources_test.c, levels_test.c and pyramid_test.c
# run on every backend: Metal has them in neu_metal_tests, compiled as
# Objective-C.
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

file(GLOB neu_gpu_test_shaders CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")
file(GLOB neu_gpu_test_tool CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/shaders/webgpu/shim/*" "${PROJECT_SOURCE_DIR}/tools/metal_to_wgsl/*.py")
set(neu_gpu_test_table "${PROJECT_BINARY_DIR}/webgpu/gpu_tests/shaders_table.c")
add_custom_command(
  OUTPUT "${neu_gpu_test_table}"
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/shaders.py"
    "${PROJECT_BINARY_DIR}/webgpu/gpu_tests" "${CMAKE_C_COMPILER}" ${neu_gpu_test_shaders}
  DEPENDS shaders.py "${PROJECT_SOURCE_DIR}/tests/webgpu/constructs.py" ${neu_gpu_test_shaders} ${neu_gpu_test_tool}
  COMMENT "Writing the shaders of the GPU tests in WGSL"
  VERBATIM)

# With a table of shaders of its own.
neu_test_executable(neu_webgpu_gpu_tests LIBS neu::gpu_webgpu SOURCES
  gpu_test.c
  resources_test.c
  webgpu_fixture.c
  webgpu_test.c
  "${PROJECT_SOURCE_DIR}/src/neu/gpu/webgpu/shaders.c"
  "${neu_gpu_test_table}"
)
neu_embed(neu_webgpu_gpu_tests ${neu_gpu_test_shaders})

# With the shaders of the game.
neu_test_executable(neu_webgpu_renderer_tests LIBS neu::renderer_webgpu SOURCES
  levels_test.c
  match_test.c
  models.c
  pyramid_test.c
  webgpu_fixture.c
)
target_include_directories(neu_webgpu_renderer_tests PRIVATE "${PROJECT_SOURCE_DIR}/examples")
