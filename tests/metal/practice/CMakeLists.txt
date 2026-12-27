# Tests of the practice area. internals.h opens the renderer's private
# state to them and to the tests of the practice submodules.
target_sources(neu_metal_tests PRIVATE
  ../practice_test.m
  combined_test.m
  map_tests_test.m
  memory_test.m
  spatial_test.m
  temporal_test.m
  tiers_test.m
  volume_test.m
  volume/book_test.m
  volume/lamps_test.m
  volume/reflect_test.m
  volume/relight_test.m
  volume/transfer_test.m
  volume/walls_test.m
)

# Offline capture of the temporal and memory training sets.
if(NEU_PATH_REFERENCE)
  target_sources(neu_metal_tests PRIVATE temporal/capture_test.m)
endif()
