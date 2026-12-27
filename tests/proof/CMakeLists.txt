# One CTest entry per proof: tools/prove.py runs CBMC on tests/proof/<name>.c.
# They read the sources and not the build, so the presets that only build the
# same sources another way leave them out.

find_program(NEU_CBMC cbmc)
find_package(Python3 COMPONENTS Interpreter)
if(NEU_CBMC)
  execute_process(COMMAND ${NEU_CBMC} --version OUTPUT_VARIABLE version OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
# "6.11.0 (cbmc-6.11.0)", or nothing. tools/prove.py says why it has to be 6.6.
string(REGEX MATCH "^[0-9]+\\.[0-9]+" version "${version}")
if(NOT Python3_FOUND OR version VERSION_LESS 6.6)
  message(STATUS "The proofs in tests/proof need CBMC 6.6 or later and Python 3; leaving them out of the tests")
  return()
endif()

file(GLOB proofs CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "*.c")
foreach(proof IN LISTS proofs)
  string(REGEX REPLACE "\\.c$" "" proof "${proof}")
  set(prove ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tools/prove.py" ${proof})
  # Each spreads its cases over the processors by itself.
  add_test(NAME "proof.${proof}" COMMAND ${prove})
  set(names "proof.${proof}")
  if(NEU_TEST_IGNORED)
    add_test(NAME "proof.${proof}.check" COMMAND ${prove} --check)
    list(APPEND names "proof.${proof}.check")
  endif()
  set_tests_properties(${names} PROPERTIES RUN_SERIAL TRUE ENVIRONMENT "NEU_CBMC=${NEU_CBMC}")
endforeach()
