neu_test_executable(neu_world_tests LIBS neu::world SOURCES
  pose_test.c
  trig_test.c
  arena_test.c
  arena/patrol_test.c
  arena/battle_test.c
  arena/battle/damage_test.c
  arena/elimination_test.c
  arena/elimination/bots_test.c
  arena/elimination/policy_test.c
  frontline_test.c
)

# frontline_test.c covers the header the diagram tool keeps beside its source.
target_include_directories(neu_world_tests PRIVATE "${PROJECT_SOURCE_DIR}/examples")

# trig_test.c reads the sources of the rules.
target_compile_definitions(neu_world_tests PRIVATE NEU_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
