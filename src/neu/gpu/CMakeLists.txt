# neu::metal_embedded: the text of the shaders in read-only data, declared in
# embedded.h. The renderer joins it on every backend, so every system builds it.
# One object file per shader: a program links only the ones it names.
add_library(neu_metal_embedded STATIC)
add_library(neu::metal_embedded ALIAS neu_metal_embedded)
set_target_properties(neu_metal_embedded PROPERTIES LINKER_LANGUAGE C)
target_include_directories(neu_metal_embedded PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(neu_metal_embedded PUBLIC neu::base)
foreach(shader
    debris
    decals
    fighters
    finish
    fire
    frontline
    frontline_boxes
    frontline_ceiling
    frontline_field
    frontline_lamps
    frontline_map
    frontline_materials
    frontline_reference
    frontline_signs
    caster
    gear
    gear_light
    gear_reference
    lcd
    lighting
    map
    memory
    path_reference
    practice
    present
    pyramid
    reflect
    super_resolution
    temporal
    temporal_capture
    trace
    viewmodel
    volume
    volume_teacher
    yard_trace
  )
  neu_embed(neu_metal_embedded "${PROJECT_SOURCE_DIR}/shaders/metal/${shader}.metal")
endforeach()

# Build the shader source generator before the renderer itself exists. Only
# the C functions that assemble shader text in practice.c are reachable.
function(neu_shader_text target backend headers)
  set(source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/webgpu/metal_text.m")
  set_source_files_properties("${source}" PROPERTIES LANGUAGE C)
  add_executable(${target} "${source}" ../../renderer/practice.c)
  target_compile_definitions(${target} PRIVATE ${backend}=1 NEU_SHADER_BOOTSTRAP=1)
  target_compile_options(${target} PRIVATE -ffunction-sections -fdata-sections)
  if(APPLE)
    target_link_options(${target} PRIVATE "LINKER:-dead_strip")
  else()
    target_link_options(${target} PRIVATE "LINKER:--gc-sections")
  endif()
  target_link_libraries(${target} PRIVATE neu::metal_embedded neu::render neu::world
    neu::scale neu::memory ${headers} neu::options)
endfunction()

if(APPLE)
  add_subdirectory(metal)
endif()
if(NEU_BUILD_WEBGPU)
  add_subdirectory(webgpu)
endif()
if(NEU_BUILD_VULKAN)
  add_subdirectory(vulkan)
endif()
