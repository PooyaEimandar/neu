# Dawn, Google's WebGPU, as its project releases it: neu::dawn has the header
# webgpu/webgpu.h and what is behind it.
#
# For macOS that is a static library, built for macOS 12, for arm64 and x86-64.
# It is C++ behind a C header. The engine calls it from C, and C++ is enabled
# only so that the linker adds the runtime that Dawn needs.
# On x86-64 Linux, the Ubuntu archive includes the headers, static library
# and CMake package for the same release.
#
# For the browser, which has a WebGPU of its own, it is the package Emdawnwebgpu:
# the same header over the browser's objects. It comes from the same release, so
# both builds have one header.
#
# The archives come without the license of Dawn and of Abseil, which is linked
# into it. They are in cmake/licenses, for the bundle of the app. A new release
# may have other libraries in it.
include(FetchContent)

set(neu_dawn_version v20261222.150506)
set(neu_dawn_commit cb05afecc4626cabe204225664e3f01f70dbf125)
set(NEU_DAWN_RELEASE "https://github.com/google/dawn/releases/download/${neu_dawn_version}"
  CACHE STRING "Where Dawn's archives are: the release, or a folder with a copy as file://...")

if(EMSCRIPTEN)
  FetchContent_Declare(emdawnwebgpu
    URL "${NEU_DAWN_RELEASE}/emdawnwebgpu_pkg-${neu_dawn_version}.zip"
    URL_HASH SHA256=c3053f18de318d3007c91d25653f68d015920b0c466a205b2a5b9eddd29049c2
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SOURCE_SUBDIR "neu-no-cmake-project"
  )
  FetchContent_MakeAvailable(emdawnwebgpu)

  # Emscripten compiles it as a port. It is C++ too, which the linker must know.
  set(neu_dawn_port "--use-port=${emdawnwebgpu_SOURCE_DIR}/emdawnwebgpu.port.py:cpp_bindings=false")
  add_library(neu_dawn INTERFACE)
  add_library(neu::dawn ALIAS neu_dawn)
  target_compile_options(neu_dawn INTERFACE "${neu_dawn_port}")
  target_link_options(neu_dawn INTERFACE "${neu_dawn_port}" -sDEFAULT_TO_CXX=1)
  return()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  enable_language(CXX)
  find_package(Threads REQUIRED)
  FetchContent_Declare(dawn_linux
    URL "${NEU_DAWN_RELEASE}/Dawn-${neu_dawn_commit}-ubuntu-latest-Release.tar.gz"
    URL_HASH SHA256=fe0c435ee5048207911c93fca51df1f095e5312837b129107b51d37c0019c621
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SOURCE_SUBDIR "neu-no-cmake-project")
  FetchContent_MakeAvailable(dawn_linux)
  find_package(Dawn CONFIG REQUIRED PATHS "${dawn_linux_SOURCE_DIR}/lib64/cmake/Dawn" NO_DEFAULT_PATH)
  add_library(neu_dawn INTERFACE)
  add_library(neu::dawn ALIAS neu_dawn)
  target_link_libraries(neu_dawn INTERFACE dawn::webgpu_dawn Threads::Threads ${CMAKE_DL_LIBS})
  return()
endif()

FetchContent_Declare(dawn_library
  URL "${NEU_DAWN_RELEASE}/dawn-apple-${neu_dawn_commit}.xcframework.tar.gz"
  URL_HASH SHA256=c268ccbb9503d56ff3b38cf529f682d89a9b85874d9db8525eec3e73407a6687
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SOURCE_SUBDIR "neu-no-cmake-project"
)
FetchContent_Declare(dawn_headers
  URL "${NEU_DAWN_RELEASE}/dawn-headers-${neu_dawn_commit}.tar.gz"
  URL_HASH SHA256=237b2c724ee340a6c372ec9aa1dfd4e48e5d1ef17d9f74699a60949b6883b6ac
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SOURCE_SUBDIR "neu-no-cmake-project"
)
FetchContent_MakeAvailable(dawn_library dawn_headers)

set(neu_dawn_file "${dawn_library_SOURCE_DIR}/macos-arm64_x86_64/libwebgpu_dawn.a")
foreach(file IN ITEMS "${neu_dawn_file}" "${dawn_headers_SOURCE_DIR}/include/webgpu/webgpu.h")
  if(NOT EXISTS "${file}")
    message(FATAL_ERROR "Dawn's archive has no ${file}")
  endif()
endforeach()

enable_language(CXX)
add_library(neu_dawn STATIC IMPORTED GLOBAL)
add_library(neu::dawn ALIAS neu_dawn)
set_target_properties(neu_dawn PROPERTIES
  IMPORTED_LOCATION "${neu_dawn_file}"
  IMPORTED_LINK_INTERFACE_LANGUAGES CXX
  INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${dawn_headers_SOURCE_DIR}/include"
  INTERFACE_INCLUDE_DIRECTORIES "${dawn_headers_SOURCE_DIR}/include")
target_link_libraries(neu_dawn INTERFACE
  "-framework Cocoa"
  "-framework Foundation"
  "-framework IOKit"
  "-framework IOSurface"
  "-framework Metal"
  "-framework QuartzCore")
# A program keeps what it calls of the 22 MB.
target_link_options(neu_dawn INTERFACE "LINKER:-dead_strip")
