cmake_minimum_required(VERSION 3.28)

include(cmake/Version.cmake)
project(neu VERSION ${NEU_VERSION_NUMBER} LANGUAGES C)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
  message(FATAL_ERROR "Build out of tree, for example: cmake --preset release")
endif()

# C23, with the GNU extensions that the Linux kernel's macros also use.
set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_OBJC_STANDARD 23)
set(CMAKE_OBJC_STANDARD_REQUIRED ON)
set(CMAKE_OBJC_EXTENSIONS ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

option(NEU_BUILD_TESTS "Build the unit and GPU test executables" ON)
option(NEU_BUILD_PROOFS "Run the proofs in tests/proof as tests, when CBMC is installed" ON)
option(NEU_BUILD_EXAMPLES "Build the session, capture and export tools" ON)
option(NEU_BUILD_BENCH "Build the benchmarks" ON)
option(NEU_PATH_REFERENCE "Compile the offline path-traced reference and capture kernels" OFF)
option(NEU_BUILD_WEBGPU "Build the renderer for WebGPU too, with its shaders in WGSL, and fetch Dawn" OFF)
option(NEU_BUILD_BROWSER "Build the game for the browser too, on WebGPU, with Emscripten" OFF)
option(NEU_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

# The player for the desktop runs where its overlay is written, which is AppKit's
# so far.
set(NEU_BUILD_PLAYER ${APPLE})

# The game for the browser takes two builds. Only macOS can write its shaders in
# WGSL, so the first one does that and starts the second one with Emscripten:
# apps/app_browser has the target that does. NEU_WGSL_TABLE names what the first
# one wrote.
if(NEU_BUILD_BROWSER)
  set(NEU_BUILD_WEBGPU ON)
  if(EMSCRIPTEN)
    set(NEU_WGSL_TABLE "" CACHE FILEPATH "shaders_table.c, as a build for macOS wrote it")
    if(NOT EXISTS "${NEU_WGSL_TABLE}")
      message(FATAL_ERROR "Build the target app_browser of a build for macOS with -DNEU_BUILD_BROWSER=ON. "
        "It runs this one and gives it the shaders as NEU_WGSL_TABLE")
    endif()
  elseif(NOT APPLE)
    message(FATAL_ERROR "NEU_BUILD_BROWSER needs macOS, which writes the shaders in WGSL")
  endif()
elseif(NEU_BUILD_WEBGPU AND NOT APPLE)
  message(FATAL_ERROR "NEU_BUILD_WEBGPU needs macOS. For the browser there is NEU_BUILD_BROWSER")
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
if(APPLE)
  # Objective-C is for the code that talks to Metal and AppKit, and for the
  # renderer, whose calls of the GPU are messages to Metal once they are inline.
  enable_language(OBJC)
endif()
include(Options)
include(Dependencies)
if(NEU_BUILD_WEBGPU)
  include(Dawn)
endif()
include(Embed)
include(Tests)

add_subdirectory(src/neu)

if(NEU_BUILD_PLAYER)
  add_subdirectory(apps/player)
  if(NEU_BUILD_WEBGPU)
    add_subdirectory(apps/app_webgpu)
  endif()
endif()
if(NEU_BUILD_BROWSER)
  add_subdirectory(apps/app_browser)
endif()

if(NEU_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(NEU_BUILD_BENCH)
  add_subdirectory(bench)
endif()

if(NEU_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
