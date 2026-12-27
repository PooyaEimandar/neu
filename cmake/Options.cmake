# Shared compile settings. Link neu::options privately from every first-party target.

if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  # Metal Shading Language 3.1.
  set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version" FORCE)
endif()

add_library(neu_options INTERFACE)
add_library(neu::options ALIAS neu_options)

target_compile_options(neu_options INTERFACE
  -Wall
  -Wextra
  -Wmissing-prototypes
  -Wstrict-prototypes
  -Wold-style-definition
  -Wvla
  -Wimplicit-fallthrough
  -Wno-sign-compare
  # A float that quietly becomes a double, or loses bits as an integer, gives
  # other numbers than the code says.
  -Wfloat-conversion
  -Wdouble-promotion
  $<$<BOOL:${NEU_WARNINGS_AS_ERRORS}>:-Werror>
  # Retain and release are written out, as every other lifetime in C is.
  $<$<COMPILE_LANGUAGE:OBJC>:-fno-objc-arc>
  # The simulation must match its reference bit for bit. Never fuse a multiply
  # and an add unless the source calls fma().
  -ffp-contract=off
)

target_compile_definitions(neu_options INTERFACE
  $<$<BOOL:${NEU_PATH_REFERENCE}>:NEU_PATH_REFERENCE=1>
)

# Use the vector unit of the target. Arm64 always has NEON. WebAssembly needs
# SIMD128 switched on. For x86-64, NEU_CPU picks the instruction-set level.
set(NEU_CPU "" CACHE STRING "CPU to tune for: empty for the toolchain default, or native, x86-64-v3, ...")
if(EMSCRIPTEN)
  target_compile_options(neu_options INTERFACE -msimd128)
elseif(NEU_CPU)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
    target_compile_options(neu_options INTERFACE -mcpu=${NEU_CPU})
  else()
    target_compile_options(neu_options INTERFACE -march=${NEU_CPU})
  endif()
endif()

option(NEU_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(NEU_SANITIZE)
  # Any undefined behaviour stops the program, so a test cannot pass while
  # UBSan reports it.
  target_compile_options(
    neu_options INTERFACE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  target_link_options(neu_options INTERFACE -fsanitize=address,undefined)
endif()

# Thin LTO in release. CMake's own setting covers C and not Objective-C.
include(CheckIPOSupported)
check_ipo_supported(RESULT NEU_IPO_SUPPORTED OUTPUT NEU_IPO_ERROR LANGUAGES C)
if(NEU_IPO_SUPPORTED AND NOT NEU_SANITIZE)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    set(CMAKE_C_COMPILE_OPTIONS_IPO -flto=thin)
    target_compile_options(neu_options INTERFACE $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:OBJC>>:-flto=thin>)
  endif()
endif()
