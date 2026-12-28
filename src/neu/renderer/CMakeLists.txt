# The renderer: the world, the weapon and the fighters over it, the learned
# upscaler and the inspector. It is C and reaches the GPU through neu/gpu/gpu.h
# alone, whose calls of a frame are inline. So it is compiled once for each GPU
# backend, all of them from this list: metal builds neu::renderer_metal, and
# webgpu builds neu::renderer_webgpu.
set(neu_renderer_sources
  inspect.c
  practice.c
  practice/memory.c
  practice/levels.c
  practice/temporal.c
  practice/volume.c
  upscale.c
  viewmodel.c
  viewmodel/debris.c
  viewmodel/events.c
  viewmodel/marks.c
  viewmodel/materials.c
  viewmodel/shadows.c
  viewmodel/spatial.c
)
list(TRANSFORM neu_renderer_sources PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

if(APPLE)
  add_subdirectory(metal)
endif()
if(NEU_BUILD_WEBGPU)
  add_subdirectory(webgpu)
endif()
if(NEU_BUILD_VULKAN)
  add_subdirectory(vulkan)
endif()
