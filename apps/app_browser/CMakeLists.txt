# The game for the browser: apps/player on WebGPU or WebGL2. docs/browser.md says
# how to build and serve it.
#
# Two builds read this file. The one for macOS has the target app_browser, which
# writes the shaders, gathers the models and runs the other one with Emscripten.
# That one emits separate JS and Wasm pairs for WebGPU and WebGL2.
if(EMSCRIPTEN)
  set(common
    app.c
    ../player/args.c
    ../player/arena.c
    ../player/arena/net.c
    ../player/arena/options.c
    ../player/arena/events.c
    ../player/arena/team.c
    ../player/controls.c
    ../player/hud.c
    ../player/main.c
  )
  add_executable(neu_browser ${common} display.c ../app_webgpu/painter.c
    ../player/arena/aim.c ../player/arena/recording.c ../player/arena/run.c
    ../player/presents.c ../player/scaling.c)
  set_target_properties(neu_browser PROPERTIES OUTPUT_NAME neu)
  neu_embed(neu_browser "${PROJECT_SOURCE_DIR}/shaders/webgpu/present.wgsl")
  target_link_options(neu_browser PRIVATE -sJSPI)

  # WebGL2 has a synchronous draw path and wakes directly on requestAnimationFrame.
  add_executable(neu_gl ${common} ../player/scaling.c webgl/run.c webgl/render.c webgl/relight.c)
  target_compile_definitions(neu_gl PRIVATE NEU_BROWSER_GL=1)
  target_link_options(neu_gl PRIVATE -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2)
  neu_embed(neu_gl
    "${PROJECT_SOURCE_DIR}/shaders/webgl/bake.vert"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/bake.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/history.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/relight.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/caster.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/material.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/surface.glsl"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/arena.vert"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/arena.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/lamps.glsl"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/impact.vert"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/fire.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/particles.glsl"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/noise.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/impact.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/debris.vert"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/debris.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/mesh.glsl"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/gear.vert"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/gear.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/spread.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/resolve.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/finish.frag"
    "${PROJECT_SOURCE_DIR}/shaders/webgl/glow.frag")

  set(library "${CMAKE_CURRENT_SOURCE_DIR}/view.js")
  foreach(target IN ITEMS neu_browser neu_gl)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/apps" "${PROJECT_SOURCE_DIR}/apps/player")
    # Both read model files and compute actor poses with the renderer's CPU routines.
    target_link_libraries(${target} PRIVATE neu::net neu::render neu::world neu::renderer_webgpu neu::options)
    target_compile_definitions(${target} PRIVATE NEU_SOURCE_DIR="")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${library}")
    target_link_options(${target} PRIVATE
      "SHELL:--js-library ${library}"
      -sENVIRONMENT=web
      -sALLOW_MEMORY_GROWTH
      -sINITIAL_MEMORY=256MB
      -sMAXIMUM_MEMORY=4GB
      -sSTACK_SIZE=8MB
      -sFORCE_FILESYSTEM
      -sEXIT_RUNTIME
      $<$<CONFIG:Debug>:-sASSERTIONS=2>
    )
  endforeach()
  return()
endif()

find_program(NEU_EMCMAKE emcmake DOC "Emscripten's wrapper of CMake")
if(NOT NEU_EMCMAKE)
  message(FATAL_ERROR "NEU_BUILD_BROWSER needs Emscripten 6 or newer: https://emscripten.org/docs/getting_started/downloads.html")
endif()
if(NOT NEU_BUILD_EXAMPLES)
  message(FATAL_ERROR "NEU_BUILD_BROWSER needs NEU_BUILD_EXAMPLES, whose pack_field packs the light field")
endif()

if(DEFINED ENV{NEU_LOCAL})
  set(neu_models "$ENV{NEU_LOCAL}/arena")
elseif(IS_DIRECTORY "${PROJECT_SOURCE_DIR}/local/arena")
  set(neu_models "${PROJECT_SOURCE_DIR}/local/arena")
else()
  set(neu_models "${PROJECT_SOURCE_DIR}/assets/arena/browser")
endif()
set(NEU_BROWSER_MODELS "${neu_models}" CACHE PATH "The folder of models that the app_browser target puts in the page")
set(NEU_BROWSER_SITE "${PROJECT_BINARY_DIR}/site" CACHE PATH "Where the app_browser target puts the page and all it loads")

set(licenses
  Dawn "${PROJECT_SOURCE_DIR}/cmake/licenses/dawn.txt"
  cgltf "${cgltf_SOURCE_DIR}/LICENSE"
)
set(build "${PROJECT_BINARY_DIR}/browser")
add_custom_target(app_browser
  COMMAND "${NEU_EMCMAKE}" "${CMAKE_COMMAND}"
    -S "${PROJECT_SOURCE_DIR}" -B "${build}" -G Ninja
    -DCMAKE_BUILD_TYPE=$<IF:$<CONFIG:Debug>,Debug,Release>
    "-DFETCHCONTENT_BASE_DIR=${FETCHCONTENT_BASE_DIR}"
    "-DFETCHCONTENT_FULLY_DISCONNECTED=${FETCHCONTENT_FULLY_DISCONNECTED}"
    "-DFETCHCONTENT_SOURCE_DIR_CGLTF=${cgltf_SOURCE_DIR}"
    "-DNEU_DAWN_RELEASE=${NEU_DAWN_RELEASE}"
    "-DNEU_BROWSER_MODELS=${NEU_BROWSER_MODELS}"
    -DNEU_BUILD_BROWSER=ON
    "-DNEU_RAGDOLL_GNN=${NEU_RAGDOLL_GNN}"
    "-DNEU_VERSION=${NEU_VERSION}"
    "-DNEU_WGSL_TABLE=${PROJECT_BINARY_DIR}/webgpu/shaders_table.c"
    # The GPUs of all browsers read these. ASTC is for Apple's and phones'.
    -DNEU_TEXTURES=rgba
    -DNEU_BUILD_TESTS=OFF
    -DNEU_BUILD_PROOFS=OFF
    -DNEU_BUILD_EXAMPLES=OFF
    -DNEU_BUILD_BENCH=OFF
  COMMAND "${CMAKE_COMMAND}" --build "${build}" --target neu_browser neu_gl
  COMMAND "${CMAKE_COMMAND}"
    "-DBUILD=${build}"
    "-DNEU_VERSION=${NEU_VERSION}"
    "-DMODELS=${NEU_BROWSER_MODELS}"
    "-DPACK_FIELD=$<TARGET_FILE:pack_field>"
    "-DEMCMAKE=${NEU_EMCMAKE}"
    "-DPAGE=${CMAKE_CURRENT_SOURCE_DIR}/index.html.in"
    "-DICON=${PROJECT_SOURCE_DIR}/apps/player/Icon.svg"
    "-DLICENSES=${licenses}"
    "-DSITE=${NEU_BROWSER_SITE}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/site.cmake"
  DEPENDS "${PROJECT_BINARY_DIR}/webgpu/shaders_table.c"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  USES_TERMINAL
  VERBATIM
)
add_dependencies(app_browser neu_webgpu_shaders pack_field)
