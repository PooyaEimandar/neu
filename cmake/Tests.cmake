# Register one CTest entry per NEU_TEST in the given sources, so a failing case
# stops only its own process. Cases declared with NEU_TEST_IGNORED need assets,
# a GPU or minutes of run time; they are registered only with NEU_TEST_IGNORED=ON
# and can always be run by hand:
#
#   build/release/bin/neu_world_tests --ignored <name>

option(NEU_TEST_IGNORED "Also register the slow, asset and GPU test cases with CTest" OFF)

function(neu_add_tests target)
  # Run at the end of configuration, when every directory has added its sources.
  # A deferred call reads its variables when it runs, so fix the name now.
  cmake_language(EVAL CODE
    "cmake_language(DEFER DIRECTORY [[${PROJECT_SOURCE_DIR}]] CALL neu_register_tests [[${target}]])")
endfunction()

function(neu_register_tests target)
  get_target_property(sources ${target} SOURCES)
  get_target_property(source_dir ${target} SOURCE_DIR)
  foreach(source IN LISTS sources)
    if(NOT IS_ABSOLUTE "${source}")
      set(source "${source_dir}/${source}")
    endif()
    if(NOT source MATCHES "\\.(c|m)$" OR NOT EXISTS "${source}")
      continue()
    endif()
    set_property(DIRECTORY "${PROJECT_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    # A case is named <suite>::<function>, as tests/support/test_main.c does:
    # tests/world/arena/battle_test.c is the suite arena::battle.
    file(RELATIVE_PATH suite "${PROJECT_SOURCE_DIR}/tests" "${source}")
    # Match the whole string: CMake repeats a replacement that can match again,
    # so "^[^/]+/" alone would strip every directory, not only the first.
    string(REGEX REPLACE "^[^/]+/(.*)$" "\\1" suite "${suite}")
    string(REGEX REPLACE "\\.[^./]+$" "" suite "${suite}")
    string(REGEX REPLACE "_test$" "" suite "${suite}")
    string(REPLACE "/" "::" suite "${suite}")
    # Cases inside `#if NEU_PATH_REFERENCE` exist only in the reference build.
    # Track conditional blocks: "ref" inside such a block, "plain" in its
    # #else, "other" for any other condition.
    file(STRINGS "${source}" lines
      REGEX "^(NEU_TEST(_IGNORED)?\\([A-Za-z0-9_]+\\)|[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif))")
    set(blocks "")
    set(cases "")
    foreach(line IN LISTS lines)
      if(line MATCHES "^[ \t]*#[ \t]*(if|ifdef|ifndef)[ \t]*(.*)$")
        if(CMAKE_MATCH_1 STREQUAL "ifndef" OR NOT CMAKE_MATCH_2 MATCHES "NEU_PATH_REFERENCE")
          list(APPEND blocks other)
        else()
          list(APPEND blocks ref)
        endif()
      elseif(line MATCHES "^[ \t]*#[ \t]*(elif|else)")
        list(POP_BACK blocks top)
        if(top STREQUAL "ref" AND CMAKE_MATCH_1 STREQUAL "else")
          list(APPEND blocks plain)
        else()
          list(APPEND blocks other)
        endif()
      elseif(line MATCHES "^[ \t]*#[ \t]*endif")
        list(POP_BACK blocks)
      elseif((NEU_PATH_REFERENCE AND NOT "plain" IN_LIST blocks) OR (NOT NEU_PATH_REFERENCE AND NOT "ref" IN_LIST blocks))
        list(APPEND cases "${line}")
      endif()
    endforeach()
    foreach(case IN LISTS cases)
      string(REGEX REPLACE "^NEU_TEST(_IGNORED)?\\(([A-Za-z0-9_]+)\\).*" "\\2" name "${case}")
      set(full "${suite}::${name}")
      if(case MATCHES "^NEU_TEST_IGNORED")
        if(NEU_TEST_IGNORED)
          add_test(NAME "${target}.${full}" COMMAND ${target} --exact --ignored "${full}"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
          set_tests_properties("${target}.${full}" PROPERTIES RUN_SERIAL TRUE)
        endif()
      else()
        add_test(NAME "${target}.${full}" COMMAND ${target} --exact "${full}"
          WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
      endif()
    endforeach()
  endforeach()
endfunction()
