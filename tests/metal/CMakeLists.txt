# GPU tests. They need a Metal device, so they build on Apple platforms only.
#
#   neu_metal_test_executable(<name> LIBS <lib>... SOURCES <file>...)
#
# is neu_test_executable with every case run inside its own autorelease pool.
function(neu_metal_test_executable name)
  cmake_parse_arguments(ARG "" "" "LIBS;SOURCES" ${ARGN})
  neu_test_executable(${name} LIBS ${ARG_LIBS} SOURCES ${ARG_SOURCES}
    "${PROJECT_SOURCE_DIR}/tests/metal/autorelease_fixture.m")
endfunction()

# The cases of the GPU layer are C for every backend, and on Metal its calls are
# messages: the renderer's files are the same.
set(neu_gpu_cases gpu_test.c levels_test.c pyramid_test.c resources_test.c)
list(TRANSFORM neu_gpu_cases PREPEND "${PROJECT_SOURCE_DIR}/tests/gpu/")
set_source_files_properties(${neu_gpu_cases} PROPERTIES LANGUAGE OBJC)

neu_metal_test_executable(neu_metal_tests LIBS neu::renderer_metal SOURCES
  assets_test.m
  device_test.m
  display_test.m
  fighter/film_test.m
  hold_test.m
  upscale_test.m
  ${neu_gpu_cases}
)
file(GLOB neu_gpu_test_shaders CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tests/gpu/shaders/*.metal")
neu_embed(neu_metal_tests ${neu_gpu_test_shaders})
# pyramid_test.c shares the rules of the export tool.
target_include_directories(neu_metal_tests PRIVATE "${PROJECT_SOURCE_DIR}/examples")

add_subdirectory(practice)
add_subdirectory(viewmodel)
