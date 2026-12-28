# Build the compiler once. Naga is a build tool, not a player dependency.
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
find_program(NEU_CARGO cargo REQUIRED)
set(tool "${PROJECT_SOURCE_DIR}/tools/spirv")
add_custom_command(OUTPUT "${NEU_SPIRV}"
  COMMAND "${NEU_CARGO}" build --locked --manifest-path "${tool}/Cargo.toml"
    --target-dir "${PROJECT_BINARY_DIR}/shader-tools"
  DEPENDS "${tool}/Cargo.toml" "${tool}/Cargo.lock" "${tool}/src/main.rs"
  VERBATIM)
add_custom_target(neu_spirv_tool DEPENDS "${NEU_SPIRV}")

neu_shader_text(vulkan_text NEU_GPU_VULKAN Vulkan::Headers)

option(NEU_VULKAN_ALLOW_CPU "Accept software Vulkan devices for headless testing" OFF)

set(out "${PROJECT_BINARY_DIR}/vulkan-shaders")
file(MAKE_DIRECTORY "${out}/metal")
file(GLOB_RECURSE inputs CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/neu/*.[ch]"
  "${PROJECT_SOURCE_DIR}/shaders/webgpu/*" "${PROJECT_SOURCE_DIR}/tools/metal_to_wgsl/*.py")
add_custom_command(OUTPUT "${out}/shaders_table.c"
  COMMAND vulkan_text "${out}/metal"
  COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/wgsl.py"
    --clang "${CMAKE_C_COMPILER}" --commands "${PROJECT_BINARY_DIR}/compile_commands.json"
    --texts "${out}/metal" --out "${out}" --vulkan "${NEU_SPIRV}"
    --define NEU_LIGHT_STEP=512 minimum low medium high
  DEPENDS vulkan_text neu_spirv_tool "${NEU_SPIRV}" "${PROJECT_SOURCE_DIR}/tools/wgsl.py" ${inputs}
  COMMENT "Compiling the four Frontline tiers to SPIR-V"
  VERBATIM)

neu_module(gpu_vulkan DEPENDS neu::base neu::scale Vulkan::Vulkan
  SOURCES device.c resources.c pipeline.c frame.c)
target_compile_definitions(neu_gpu_vulkan PUBLIC NEU_GPU_VULKAN=1
  PRIVATE NEU_VULKAN_ALLOW_CPU=$<BOOL:${NEU_VULKAN_ALLOW_CPU}>)
neu_module(vulkan_shaders DEPENDS neu::base Vulkan::Headers SOURCES "${out}/shaders_table.c")
target_compile_definitions(neu_vulkan_shaders PRIVATE NEU_GPU_VULKAN=1)
set_source_files_properties("${out}/shaders_table.c" PROPERTIES COMPILE_OPTIONS -fno-lto)
