# neu::renderer_metal: the renderer on Metal. The inline calls are messages to
# Metal's objects, so the C files are compiled as Objective-C. CMake keeps that
# property to this folder, and another backend compiles the same files as C.
set_source_files_properties(${neu_renderer_sources} PROPERTIES LANGUAGE OBJC)

neu_module(renderer_metal
  DEPENDS neu::gpu_metal neu::metal_embedded neu::base neu::world neu::memory neu::render neu::scale
  SOURCES ${neu_renderer_sources}
)

# The offline gear tracer, the reference for the weapon and fighter shading. It
# calls Metal's ray tracing itself.
if(NEU_PATH_REFERENCE)
  target_sources(neu_renderer_metal PRIVATE ../viewmodel/trace.m)
endif()
