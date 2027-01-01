# Tests of neu::render.
neu_test_executable(neu_render_tests LIBS neu::render SOURCES
  caster_test.c
  collapse_test.c
  fighter_test.c
  fighter/gait_test.c
  fracture_test.c
  light_test.c
  materials_test.c
  mesh_test.c
  ragdoll_test.c
  response_test.c
  weapon_test.c
)
target_include_directories(neu_render_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

# actors_test.c counts the allocations of the per-tick paths: it defines
# malloc() and its companions on top of Apple's.
if(APPLE)
  target_sources(neu_render_tests PRIVATE actors_test.c)
endif()
