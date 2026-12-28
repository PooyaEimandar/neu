neu_module(renderer_vulkan
  DEPENDS neu::gpu_vulkan neu::vulkan_shaders neu::metal_embedded neu::base neu::world
    neu::memory neu::render neu::scale
  SOURCES ${neu_renderer_sources}
)
