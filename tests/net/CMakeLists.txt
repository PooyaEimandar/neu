neu_test_executable(neu_net_tests LIBS neu::net SOURCES
  arena_test.c
  arena/wire_test.c
  arena/link_test.c
  arena/fuzz_test.c
)
