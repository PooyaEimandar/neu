# The shaders for WebGPU. Metal's text in shaders/metal is the only source:
# metal_text prints what the engine compiles, and tools/wgsl.py writes WGSL and
# the table of the bindings from it. docs/webgpu.md explains both.
#
# A build for the browser cannot run metal_text, which links Metal's renderer. It
# gets the table of the build for macOS that started it.
if(EMSCRIPTEN)
  set(neu_wgsl_table "${NEU_WGSL_TABLE}")
else()
  if(NOT CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    message(FATAL_ERROR "NEU_BUILD_WEBGPU needs the compile commands that Ninja and Makefiles write")
  endif()
  if(NEU_PATH_REFERENCE)
    message(FATAL_ERROR "The path-traced reference is Metal only: switch NEU_PATH_REFERENCE or NEU_BUILD_WEBGPU off")
  endif()
  find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

  set(neu_wgsl_texts minimum low medium high)
  set(neu_wgsl_dir "${PROJECT_BINARY_DIR}/webgpu")
  file(MAKE_DIRECTORY "${neu_wgsl_dir}/metal")

  if(APPLE)
    list(APPEND neu_wgsl_texts present hold)
    add_executable(metal_text metal_text.m)
    target_link_libraries(metal_text PRIVATE neu::renderer_metal neu::options)
    target_compile_definitions(metal_text PRIVATE NEU_HOLD_SOURCE="${PROJECT_SOURCE_DIR}/src/neu/gpu/metal/hold.m")
  else()
    neu_shader_text(metal_text NEU_GPU_WEBGPU neu::dawn)
    set(neu_wgsl_args --linux-webgpu)
  endif()

  list(TRANSFORM neu_wgsl_texts REPLACE "(.+)" "${neu_wgsl_dir}/metal/\\1.metal" OUTPUT_VARIABLE neu_metal_texts)
  add_custom_command(
    OUTPUT ${neu_metal_texts}
    COMMAND metal_text "${neu_wgsl_dir}/metal"
    DEPENDS metal_text
    COMMENT "Printing the Metal text of each tier"
    VERBATIM)

  # The tool also reads what the C code binds, so it runs after a change of the
  # renderer too, but not of this folder. It then translates only what that
  # changes, and leaves the table as it is when nothing did.
  file(GLOB_RECURSE neu_wgsl_inputs CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/apps/player/*.[chm]"
    "${PROJECT_SOURCE_DIR}/shaders/webgpu/*"
    "${PROJECT_SOURCE_DIR}/src/neu/*.[chm]"
    "${PROJECT_SOURCE_DIR}/tools/metal_to_wgsl/*.py"
  )
  list(FILTER neu_wgsl_inputs EXCLUDE REGEX "/src/neu/gpu/webgpu/")
  add_custom_command(
    OUTPUT "${neu_wgsl_dir}/shaders_table.c"
    BYPRODUCTS "${neu_wgsl_dir}/buffers.txt"
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/wgsl.py"
      --clang "${CMAKE_C_COMPILER}"
      --commands "${PROJECT_BINARY_DIR}/compile_commands.json"
      --texts "${neu_wgsl_dir}/metal"
      --out "${neu_wgsl_dir}"
      # From one block of lights to the next in their buffer, for shaders that ask. It is 384
      # bytes on Metal, and Dawn binds at multiples of 256.
      ${neu_wgsl_args} --define NEU_LIGHT_STEP=512
      ${neu_wgsl_texts}
    DEPENDS "${PROJECT_SOURCE_DIR}/tools/wgsl.py" ${neu_metal_texts} ${neu_wgsl_inputs}
    COMMENT "Writing the shaders in WGSL"
    VERBATIM)
  set(neu_wgsl_table "${neu_wgsl_dir}/shaders_table.c")
endif()

add_library(neu_webgpu_shaders STATIC shaders.c "${neu_wgsl_table}")
add_library(neu::webgpu_shaders ALIAS neu_webgpu_shaders)
target_include_directories(neu_webgpu_shaders PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(neu_webgpu_shaders PUBLIC neu::base neu::dawn PRIVATE neu::options)
# Link-time optimization would only read the texts once more.
set_source_files_properties("${neu_wgsl_table}" PROPERTIES COMPILE_OPTIONS -fno-lto)

# neu::gpu_webgpu: the WebGPU backend of neu/gpu/gpu.h, in C against Dawn. What
# links it gets NEU_GPU_WEBGPU, by which gpu.h finds its handles. The program
# also needs a table of shaders: neu::webgpu_shaders has the engine's, and the
# tests have their own.
neu_module(gpu_webgpu DEPENDS neu::base neu::scale neu::dawn SOURCES
  bindings.c
  device.c
  frame.c
  mips.c
  resources.c
)
if(APPLE)
  # The clock hold is Metal's: it has a device of its own.
  target_sources(neu_gpu_webgpu PRIVATE ../metal/hold.m)
  target_link_libraries(neu_gpu_webgpu PUBLIC neu::metal_frameworks)
endif()
target_compile_definitions(neu_gpu_webgpu PUBLIC NEU_GPU_WEBGPU=1)
neu_embed(neu_gpu_webgpu "${PROJECT_SOURCE_DIR}/shaders/webgpu/mips.wgsl")
