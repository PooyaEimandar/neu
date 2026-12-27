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

if(APPLE)
  add_subdirectory(metal)
endif()
if(NEU_BUILD_WEBGPU)
  add_subdirectory(webgpu)
endif()
