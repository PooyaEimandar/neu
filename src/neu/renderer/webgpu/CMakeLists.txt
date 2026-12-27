# neu::renderer_webgpu: the renderer on WebGPU, as plain C. It joins the Metal text
# of the shaders as on Metal, and the backend finds the modules that belong to it.
neu_module(renderer_webgpu
  DEPENDS neu::gpu_webgpu neu::webgpu_shaders neu::metal_embedded neu::base neu::world neu::memory neu::render
    neu::scale
  SOURCES ${neu_renderer_sources}
)
