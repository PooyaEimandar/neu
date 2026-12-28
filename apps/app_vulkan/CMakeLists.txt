# The offline player has no window system or SDL dependency.
add_executable(neu_vulkan offline.c)
target_link_libraries(neu_vulkan PRIVATE neu::renderer_vulkan neu::options)
target_compile_definitions(neu_vulkan PRIVATE NEU_ARENA="${PROJECT_SOURCE_DIR}/assets/arena/browser")

if(NEU_VULKAN_DESKTOP)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(CAIRO REQUIRED IMPORTED_TARGET cairo)
  add_library(neu_vulkan_display STATIC display.c view.c ../player/presents.c)
  target_include_directories(neu_vulkan_display PUBLIC ../player)
  target_link_libraries(neu_vulkan_display PUBLIC neu::net neu::renderer_vulkan
    SDL3::SDL3-static PkgConfig::CAIRO PRIVATE neu::options)
  set(desktop "${CMAKE_CURRENT_BINARY_DIR}/desktop")
  add_custom_command(OUTPUT "${desktop}.spv"
    COMMAND "${CMAKE_COMMAND}" -E copy "${PROJECT_SOURCE_DIR}/shaders/vulkan/desktop.wgsl" "${desktop}.wgsl"
    COMMAND "${NEU_SPIRV}" "${desktop}.wgsl"
    DEPENDS "${PROJECT_SOURCE_DIR}/shaders/vulkan/desktop.wgsl" neu_spirv_tool "${NEU_SPIRV}"
    VERBATIM)
  target_sources(neu_vulkan_display PRIVATE "${desktop}.spv")
  target_compile_definitions(neu_vulkan_display PRIVATE NEU_DESKTOP_SPV="${desktop}.spv")

  add_executable(neu_player_vulkan
    ../player/app.c ../player/args.c ../player/arena.c ../player/arena/aim.c
    ../player/arena/events.c ../player/arena/net.c ../player/arena/options.c
    ../player/arena/recording.c ../player/arena/run.c ../player/arena/team.c
    ../player/controls.c ../player/cursor.c ../player/hud.c ../player/main.c
    ../player/scaling.c)
  target_compile_definitions(neu_player_vulkan PRIVATE NEU_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  target_link_libraries(neu_player_vulkan PRIVATE neu_vulkan_display neu::options)
endif()
