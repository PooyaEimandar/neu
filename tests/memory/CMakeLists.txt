neu_test_executable(neu_memory_tests LIBS neu::memory SOURCES
  anchors_test.c
  export_pyramid_test.c
  frontline_test.c
)

# export_pyramid_test.c covers the header the export tool keeps beside its source.
target_include_directories(neu_memory_tests PRIVATE "${PROJECT_SOURCE_DIR}/examples")
