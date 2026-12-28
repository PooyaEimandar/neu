find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
set(gpu "${PROJECT_SOURCE_DIR}/tests/gpu")
set(out "${PROJECT_BINARY_DIR}/vulkan-tests")
file(GLOB shaders CONFIGURE_DEPENDS "${gpu}/shaders/*.metal")
file(GLOB compiler CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tools/metal_to_wgsl/*.py"
  "${PROJECT_SOURCE_DIR}/shaders/webgpu/shim/*")
add_custom_command(OUTPUT "${out}/shaders_table.c"
  COMMAND Python3::Interpreter "${gpu}/shaders.py" "${out}" "${CMAKE_C_COMPILER}" "--vulkan=${NEU_SPIRV}" ${shaders}
  DEPENDS neu_spirv_tool "${NEU_SPIRV}" "${gpu}/shaders.py" "${PROJECT_SOURCE_DIR}/tests/webgpu/constructs.py"
    ${compiler} ${shaders} VERBATIM)
neu_test_executable(neu_vulkan_gpu_tests LIBS neu::gpu_vulkan SOURCES
  "${gpu}/gpu_test.c" "${gpu}/resources_test.c" "${out}/shaders_table.c")
neu_embed(neu_vulkan_gpu_tests ${shaders})
neu_test_executable(neu_vulkan_renderer_tests LIBS neu::renderer_vulkan SOURCES
  "${gpu}/levels_test.c" "${gpu}/match_test.c" "${gpu}/models.c" "${gpu}/pyramid_test.c")
target_include_directories(neu_vulkan_renderer_tests PRIVATE "${PROJECT_SOURCE_DIR}/examples")
add_test(NAME vulkan_offline COMMAND neu_vulkan)
if(NEU_VULKAN_DESKTOP)
  neu_test_executable(neu_vulkan_display_tests LIBS neu_vulkan_display SOURCES "${gpu}/vulkan_display_test.c")
  target_include_directories(neu_vulkan_display_tests PRIVATE "${PROJECT_SOURCE_DIR}/apps/app_vulkan")
endif()
