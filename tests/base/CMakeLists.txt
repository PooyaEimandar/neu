neu_test_executable(neu_base_tests SOURCES
  containers_test.c
  crc32_test.c
  embed_test.c
  memory_test.c
  num_test.c
  number_test.c
  once_test.c
  pack_test.c
  result_test.c
  simd_test.c
  tag_test.c
)
neu_embed(neu_base_tests "${CMAKE_CURRENT_SOURCE_DIR}/embed_fixture.txt")
