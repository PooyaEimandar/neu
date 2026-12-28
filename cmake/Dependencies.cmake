# Every third-party download but Dawn's, which is in Dawn.cmake, happens here.
# Each archive is pinned to one commit and verified against its SHA-256 before
# use. The libraries the game links are C: SDL builds with its own CMake
# project, and cgltf's one implementation file is compiled here. Only the
# offline packers' ASTC encoder is C++, which has no official C version.
include(FetchContent)

set(FETCHCONTENT_QUIET OFF)

# Fetch one pinned commit of a GitHub repository without adding its CMakeLists.
# A macro, so that <name>_SOURCE_DIR is set in the caller's scope.
macro(neu_fetch name repository commit sha256)
  FetchContent_Declare(${name}
    URL "https://github.com/${repository}/archive/${commit}.tar.gz"
    URL_HASH "SHA256=${sha256}"
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SOURCE_SUBDIR "neu-no-cmake-project"
  )
  FetchContent_MakeAvailable(${name})
endmacro()

if(APPLE)
  # Apple's own Objective-C frameworks. There is nothing to download.
  add_library(neu_metal_frameworks INTERFACE)
  add_library(neu::metal_frameworks ALIAS neu_metal_frameworks)
  target_link_libraries(neu_metal_frameworks INTERFACE
    "-framework Foundation"
    "-framework QuartzCore"
    "-framework Metal"
    "-framework MetalFX"
    "-framework CoreGraphics"
  )
endif()

# Only the player needs SDL. On Linux SDL does not even configure without the
# headers of a window system, which the portable libraries do not ask for.
if(NEU_BUILD_PLAYER OR NEU_VULKAN_DESKTOP)
  # SDL 3.4.22, from its official repository. The window, the input and later
  # the sound. Its renderers and the devices the game does not read stay out.
  set(SDL_SHARED OFF CACHE BOOL "" FORCE)
  set(SDL_STATIC ON CACHE BOOL "" FORCE)
  set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
  set(SDL_TESTS OFF CACHE BOOL "" FORCE)
  set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
  foreach(part RENDER GPU CAMERA JOYSTICK HAPTIC HIDAPI SENSOR POWER DIALOG TRAY)
    set(SDL_${part} OFF CACHE BOOL "" FORCE)
  endforeach()
  FetchContent_Declare(sdl
    URL "https://github.com/libsdl-org/SDL/archive/4efb4a0d95e8187a77f2574d197e6843e483c5bf.tar.gz"
    URL_HASH "SHA256=712c9ca459f1becf42fd141c5544f0ddb88050187430716049ea0c5d2cfb375e"
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    # The presets share one folder of sources, but each compiles its own SDL.
    BINARY_DIR "${PROJECT_BINARY_DIR}/sdl"
    EXCLUDE_FROM_ALL
  )
  FetchContent_MakeAvailable(sdl)
endif()

# cgltf 1.15. Reads the three GLB meshes. A single-header C library: this
# target compiles its implementation once.
neu_fetch(cgltf jkuhlmann/cgltf
  360db1a95480fe102ae9c69b27c5d101167ff5ba
  445d135cf793232ae6a585ca1404e4ff28d4f4dbca070689034fe780370ac84a)
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/cgltf/cgltf.c"
  CONTENT "#define CGLTF_IMPLEMENTATION\n#include <cgltf.h>\n")
add_library(neu_cgltf STATIC "${PROJECT_BINARY_DIR}/cgltf/cgltf.c")
add_library(neu::cgltf ALIAS neu_cgltf)
target_include_directories(neu_cgltf SYSTEM PUBLIC "${cgltf_SOURCE_DIR}")

# The offline asset packers. Off by default: the player, the tests and the
# portable modules never link these, and builds embed the packed results in
# assets/arena/materials.
option(NEU_BUILD_PACKER "Fetch libjpeg-turbo and astcenc and build the offline asset packers" OFF)

# libjpeg-turbo 3.2.2 (BSD-style licences) decodes the Poly Haven JPEGs that
# examples/pack_materials.c cuts the material arrays from. Its integer IDCT
# gives the same bytes on every platform, and the same bytes the arrays were
# first cut with, so rebuilding them changes nothing. The one dependency
# built by its own CMake project: in its own build tree, C only, static.
if(NEU_BUILD_PACKER)
  neu_fetch(jpeg libjpeg-turbo/libjpeg-turbo
    1c00544ba99ec151c3f4aa3c93c099f9079950cc
    2ce4c8609bf2a17340b0625a1004a14e5051fc8762a64aac6d14e53cb19d3451)
  include(ExternalProject)
  set(neu_jpeg_dir "${PROJECT_BINARY_DIR}/libjpeg-turbo")
  set(neu_jpeg_library "${neu_jpeg_dir}/lib/libjpeg.a")
  ExternalProject_Add(neu_jpeg_build
    SOURCE_DIR "${jpeg_SOURCE_DIR}"
    BINARY_DIR "${neu_jpeg_dir}/build"
    INSTALL_DIR "${neu_jpeg_dir}"
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
      -DCMAKE_INSTALL_LIBDIR=lib
      -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
      -DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}
      -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
      -DENABLE_SHARED=OFF
      -DWITH_SIMD=OFF
      -DWITH_TURBOJPEG=OFF
      -DWITH_TOOLS=OFF
      -DWITH_TESTS=OFF
    BUILD_BYPRODUCTS "${neu_jpeg_library}"
  )
  file(MAKE_DIRECTORY "${neu_jpeg_dir}/include")
  add_library(neu_jpeg STATIC IMPORTED GLOBAL)
  set_target_properties(neu_jpeg PROPERTIES
    IMPORTED_LOCATION "${neu_jpeg_library}"
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${neu_jpeg_dir}/include"
    INTERFACE_INCLUDE_DIRECTORIES "${neu_jpeg_dir}/include")
  add_dependencies(neu_jpeg neu_jpeg_build)
  add_library(neu::jpeg ALIAS neu_jpeg)
endif()

# ARM's ASTC encoder 5.7.1 (Apache-2.0) for examples/pack_textures.m and
# examples/pack_damage.c. Its core sources compile here. Arm publishes the
# encoder only as C++, so this is the one place that compiles C++.
# Built as for its shared library, its interface has C linkage, and
# examples/astc.c calls it from C.
if(APPLE AND NEU_BUILD_PACKER)
  neu_fetch(astcenc ARM-software/astc-encoder
    0affb51aaf0e0de3a8b038fa32487d59754a1eed
    2dab18a2d89609d45b83b0395b5b0865358edcf65dba440ff7ebb2c74909a682)
  file(GLOB neu_astcenc_sources "${astcenc_SOURCE_DIR}/Source/astcenc_*.cpp")
  list(FILTER neu_astcenc_sources EXCLUDE REGEX "astcenccli_")
  enable_language(CXX)
  add_library(neu_astcenc STATIC ${neu_astcenc_sources})
  add_library(neu::astcenc ALIAS neu_astcenc)
  target_compile_features(neu_astcenc PRIVATE cxx_std_17)
  target_compile_definitions(neu_astcenc PRIVATE ASTCENC_DYNAMIC_LIBRARY=1)
  if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    target_compile_definitions(neu_astcenc PRIVATE ASTCENC_NEON=0 ASTCENC_SVE=0 ASTCENC_SSE=20 ASTCENC_AVX=0
      ASTCENC_POPCNT=0 ASTCENC_F16C=0 ASTCENC_X86_GATHERS=0)
  else()
    target_compile_definitions(neu_astcenc PRIVATE ASTCENC_NEON=1 ASTCENC_SVE=0 ASTCENC_SSE=0 ASTCENC_AVX=0
      ASTCENC_POPCNT=0 ASTCENC_F16C=0)
  endif()
  target_compile_options(neu_astcenc PRIVATE -w)
endif()
