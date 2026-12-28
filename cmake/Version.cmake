cmake_minimum_required(VERSION 3.28)

# Follow the history of the branch receiving the merge. A commit gets its
# UTC second or, if that second was already used, the next available one.
# Reading the same history in CI and CD also makes retries deterministic.
function(neu_commit_stamp out)
  set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
  execute_process(COMMAND git log --first-parent --reverse --format=%ct HEAD --
    WORKING_DIRECTORY "${root}" OUTPUT_VARIABLE times
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  string(REPLACE "\n" ";" times "${times}")
  set(epoch -1)
  foreach(commit IN LISTS times)
    if(commit GREATER epoch)
      set(epoch "${commit}")
    else()
      math(EXPR epoch "${epoch} + 1")
    endif()
  endforeach()

  # A pull can advance the branch without changing any CMake inputs. Watch
  # the active ref as well as HEAD, including packed refs and Git worktrees.
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    execute_process(COMMAND git rev-parse --symbolic-full-name HEAD
      WORKING_DIRECTORY "${root}" OUTPUT_VARIABLE ref
      OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND git rev-parse --path-format=absolute
      --git-path HEAD --git-path "${ref}" --git-path packed-refs --git-path shallow
      WORKING_DIRECTORY "${root}" OUTPUT_VARIABLE paths
      OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    string(REPLACE "\n" ";" paths "${paths}")
    file(GLOB inputs CONFIGURE_DEPENDS ${paths})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${inputs})
  endif()

  set(ENV{SOURCE_DATE_EPOCH} "${epoch}")
  string(TIMESTAMP stamp "%Y.%m.%d.%s" UTC)
  unset(ENV{SOURCE_DATE_EPOCH})
  set(${out} "${stamp}" PARENT_SCOPE)
endfunction()

# One UTC timestamp for the host, the nested Wasm build and the loading page.
if(NOT DEFINED NEU_VERSION)
  if(NOT DEFINED ENV{SOURCE_DATE_EPOCH} AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../.git")
    neu_commit_stamp(stamp)
  else()
    # Explicit reproducible timestamp or the configuration time in an archive.
    string(TIMESTAMP stamp "%Y.%m.%d.%s" UTC)
  endif()
  string(SUBSTRING "${stamp}" 0 10 date)
  string(SUBSTRING "${stamp}" 11 -1 epoch)
  math(EXPR seconds "${epoch} % 86400")
  set(NEU_VERSION "v${date}.${seconds}")
endif()

if(NOT NEU_VERSION MATCHES "^v([1-9][0-9][0-9][0-9])\\.(0[1-9]|1[0-2])\\.(0[1-9]|[12][0-9]|3[01])\\.(0|[1-9][0-9]?[0-9]?[0-9]?[0-9]?)$")
  message(FATAL_ERROR "Expected vYYYY.MM.DD.<seconds since midnight UTC>, got '${NEU_VERSION}'")
endif()
set(year "${CMAKE_MATCH_1}")
set(month "${CMAKE_MATCH_2}")
set(day "${CMAKE_MATCH_3}")
set(seconds "${CMAKE_MATCH_4}")
math(EXPR mod4 "${year} % 4")
math(EXPR mod100 "${year} % 100")
math(EXPR mod400 "${year} % 400")
set(days 31 28 31 30 31 30 31 31 30 31 30 31)
math(EXPR index "${month} - 1")
list(GET days ${index} last)
if(month EQUAL 2 AND mod4 EQUAL 0 AND (mod100 OR NOT mod400))
  set(last 29)
endif()
if(day GREATER last OR seconds GREATER_EQUAL 86400)
  message(FATAL_ERROR "Invalid UTC date or seconds in '${NEU_VERSION}'")
endif()
string(SUBSTRING "${NEU_VERSION}" 1 -1 NEU_VERSION_NUMBER)
if(CMAKE_SCRIPT_MODE_FILE)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E echo "${NEU_VERSION}")
endif()
