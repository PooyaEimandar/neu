# neu_bench tracks Neu's CPU and GPU performance over time: see docs/benchmarks.md.
add_executable(neu_bench neu_bench.c)
if(APPLE)
  # Metal's calls are messages, so what draws is compiled as Objective-C.
  set_source_files_properties(frames.c PROPERTIES LANGUAGE OBJC)
  target_sources(neu_bench PRIVATE frames.c)
  # neu::renderer_metal brings neu::world and neu::memory.
  target_link_libraries(neu_bench PRIVATE neu::renderer_metal neu::net neu::options)
else()
  target_link_libraries(neu_bench PRIVATE neu::world neu::memory neu::net neu::render neu::options)
endif()
if(NEU_BUILD_WEBGPU)
  add_subdirectory(webgpu)
endif()
if(NEU_BUILD_VULKAN)
  add_subdirectory(vulkan)
endif()
