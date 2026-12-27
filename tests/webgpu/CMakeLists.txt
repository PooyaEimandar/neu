# The shaders on WebGPU, through Dawn. docs/webgpu.md says what each part checks.
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

# neu_wgsl_lanes has no table of shaders: each program brings its own.
add_library(neu_wgsl_lanes STATIC dawn.c dawn_lane.m difference.m job.m metal_lane.m)
target_include_directories(neu_wgsl_lanes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(neu_wgsl_lanes
  PUBLIC neu::base neu::dawn "-framework Foundation" "-framework Metal"
  PRIVATE neu::options)

neu_test_executable(neu_webgpu_tests LIBS neu_wgsl_lanes neu::webgpu_shaders SOURCES
  difference_test.m
  modules_test.c
)

# One kernel for each thing that the tool translates, with a table of its own.
set(neu_constructs "${PROJECT_BINARY_DIR}/webgpu/constructs")
file(GLOB neu_constructs_inputs CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/shaders/webgpu/shim/*" "${PROJECT_SOURCE_DIR}/tools/metal_to_wgsl/*.py")
add_custom_command(
  OUTPUT "${neu_constructs}/constructs_table.c"
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/constructs.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/constructs.metal" "${neu_constructs}" "${CMAKE_C_COMPILER}"
  DEPENDS constructs.py constructs.metal ${neu_constructs_inputs}
  COMMENT "Writing the test kernels in WGSL"
  VERBATIM)
neu_test_executable(neu_webgpu_construct_tests LIBS neu_wgsl_lanes SOURCES
  constructs_test.m
  "${PROJECT_SOURCE_DIR}/src/neu/gpu/webgpu/shaders.c"
  "${neu_constructs}/constructs_table.c"
  "${PROJECT_SOURCE_DIR}/tests/metal/autorelease_fixture.m"
)
set_source_files_properties(constructs_test.m PROPERTIES OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/constructs.metal")

# Both backends on the work of a real match, for a developer: it needs the
# trained models, and the time says little on a busy machine. The match is the
# one of neu_bench, whose render call goes through compare.m.
add_executable(webgpu_compare capture.m compare.m "${PROJECT_SOURCE_DIR}/bench/frames.c")
target_link_libraries(webgpu_compare PRIVATE neu_wgsl_lanes neu::renderer_metal neu::webgpu_shaders
  "-framework MetalFX" neu::options)
target_include_directories(webgpu_compare PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_definitions(webgpu_compare PRIVATE NEU_METAL_TEXTS="${PROJECT_BINARY_DIR}/webgpu/metal")
set_source_files_properties("${PROJECT_SOURCE_DIR}/bench/frames.c" PROPERTIES
  LANGUAGE OBJC COMPILE_DEFINITIONS neu_renderer_render_team_queued=compare_render)

# What the tool writes, and where it stops. The shaders of the build are there
# once neu_webgpu_tests is built.
add_test(NAME neu_webgpu.translator
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_wgsl.py"
    --clang "${CMAKE_C_COMPILER}" --built "${PROJECT_BINARY_DIR}/webgpu")

# Whole matches on both backends, in every mode and tier, with both upscalers
# that the two have. The limits are tighter than the script's own, because no
# frame of this match is below 55 dB.
if(NEU_TEST_IGNORED AND TARGET neu_bench_webgpu)
  set(neu_matches "")
  foreach(mode frontline frontline-volume frontline-plain)
    foreach(tier high medium low minimum)
      list(APPEND neu_matches ${mode}@${tier}:bilinear ${mode}@${tier}:learned)
    endforeach()
  endforeach()
  add_test(NAME neu_webgpu.matches
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/bench/compare_backends.py" --every 45
      --psnr 54 --near 99.8 "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/webgpu/matches" ${neu_matches}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties(neu_webgpu.matches PROPERTIES RUN_SERIAL TRUE)
endif()
