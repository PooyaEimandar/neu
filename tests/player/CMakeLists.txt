# Tests of the player: the arena session, its scripts and frame scheduling, the
# extra camera views, and the display with its list of frames. These run on every
# GPU backend that there is an app for.
set(neu_player_cases
  app_test.c
  arena_test.c
  arena/aim_test.c
  arena/net_test.c
  arena/recording_test.c
  arena/team_test.c
  presents_test.c
  scaling_test.c
)

# The rest is of what all apps share: the command line, the counters, the mouse.
neu_metal_test_executable(neu_player_tests LIBS neu_player_core SOURCES
  ${neu_player_cases}
  args_test.c
  controls_test.c
  cursor_test.c
  metal/display_test.m
)

if(NEU_BUILD_WEBGPU)
  # The display is compiled once more, and asks the test for its drawables and
  # for the end of a frame: Dawn never loses a surface on a Mac, and nobody can
  # tell how long the GPU takes.
  neu_metal_test_executable(neu_webgpu_player_tests LIBS neu_player_webgpu_core SOURCES
    ${neu_player_cases}
    webgpu/display_test.m
    "${PROJECT_SOURCE_DIR}/apps/app_webgpu/display.m"
    "${PROJECT_SOURCE_DIR}/tests/gpu/webgpu_fixture.c"
  )
  set_source_files_properties("${PROJECT_SOURCE_DIR}/apps/app_webgpu/display.m" PROPERTIES
    COMPILE_DEFINITIONS
      "wgpuSurfaceGetCurrentTexture=display_test_next;wgpuQueueOnSubmittedWorkDone=display_test_done")
endif()
