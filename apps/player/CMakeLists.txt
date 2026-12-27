# The player. Every app is this folder on one GPU backend.
#
# neu_player_shared is what no backend changes, so it is compiled once: the
# window, the input and the clock from SDL, what appkit.m asks AppKit for
# beside it, the sockets and the command line. It does not link a backend, so a
# file here that comes to include neu/gpu/gpu.h stops the build.
add_library(neu_player_shared STATIC
  app.c
  appkit.m
  args.c
  arena/net.c
  arena/options.c
  controls.c
  cursor.c
)
target_include_directories(neu_player_shared PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(neu_player_shared
  PUBLIC
    neu::net
    neu::render
    neu::world
    SDL3::SDL3-static
    "-framework AppKit"
    "-framework CoreGraphics"
    "-framework QuartzCore"
  PRIVATE neu::options
)

# neu_player_app(<target> BACKEND <backend> NAME <name> IDENTIFIER <id>
#                ICON <svg> PACKAGE <target> OUTPUT <variable> SOURCES <file>...
#                [LICENSES <library> <file> ...])
#
# declares an app: its program <target>, called <name>, and the target PACKAGE,
# which makes a signed bundle of it. IDENTIFIER is how macOS knows the bundle.
# It goes where the cache variable OUTPUT says, by default local/<name>.app next
# to the user's private assets. The model is never copied.
#
# The app draws with neu::renderer_<backend>. SOURCES are its own files: they
# define what display.h declares. <target>_core has them and all that is compiled
# for the backend, and is what the tests link. The bundle carries the licenses of
# the libraries that every app links, and those that LICENSES names.
function(neu_player_app target)
  cmake_parse_arguments(ARG "" "BACKEND;NAME;IDENTIFIER;ICON;PACKAGE;OUTPUT" "SOURCES;LICENSES" ${ARGN})
  foreach(argument BACKEND NAME IDENTIFIER ICON PACKAGE OUTPUT SOURCES)
    if(NOT ARG_${argument})
      message(FATAL_ERROR "neu_player_app(${target}) needs ${argument}")
    endif()
  endforeach()

  set(player "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  set(sources arena.c arena/aim.c arena/events.c arena/recording.c arena/run.c arena/team.c hud.c presents.c scaling.c view.m)
  list(TRANSFORM sources PREPEND "${player}/")
  add_library(${target}_core STATIC ${sources} ${ARG_SOURCES})
  target_link_libraries(${target}_core
    PUBLIC neu_player_shared neu::renderer_${ARG_BACKEND}
    PRIVATE neu::options
  )
  # player_weights() falls back to the source tree's local/ folder.
  target_compile_definitions(${target}_core PRIVATE NEU_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

  add_executable(${target} "${player}/main.c")
  set_target_properties(${target} PROPERTIES OUTPUT_NAME "${ARG_NAME}")
  target_link_libraries(${target} PRIVATE ${target}_core neu::options)

  find_program(NEU_MAGICK magick)
  find_program(NEU_ICONUTIL iconutil)
  find_program(NEU_CODESIGN codesign)
  set(${ARG_OUTPUT} "${PROJECT_SOURCE_DIR}/local/${ARG_NAME}.app"
    CACHE PATH "Where the ${ARG_PACKAGE} target packages ${ARG_NAME}")
  get_filename_component(icon "${ARG_ICON}" ABSOLUTE)
  # SDL has yuv2rgb in it, under its own license.
  set(licenses
    SDL "${sdl_SOURCE_DIR}/LICENSE.txt"
    yuv2rgb "${sdl_SOURCE_DIR}/src/video/yuv2rgb/LICENSE"
    cgltf "${cgltf_SOURCE_DIR}/LICENSE"
    ${ARG_LICENSES}
  )
  add_custom_target(${ARG_PACKAGE}
    COMMAND "${CMAKE_COMMAND}"
      "-DNAME=${ARG_NAME}"
      "-DIDENTIFIER=${ARG_IDENTIFIER}"
      "-DNEU_VERSION=${NEU_VERSION}"
      "-DRELEASE_DATE=${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
      "-DICON=${icon}"
      "-DLICENSES=${licenses}"
      "-DPROGRAM=$<TARGET_FILE:${target}>"
      "-DBUNDLE=${${ARG_OUTPUT}}"
      "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
      "-DBINARY_DIR=${PROJECT_BINARY_DIR}"
      "-DMAGICK=${NEU_MAGICK}"
      "-DICONUTIL=${NEU_ICONUTIL}"
      "-DCODESIGN=${NEU_CODESIGN}"
      -P "${player}/package.cmake"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    VERBATIM
  )
  add_dependencies(${ARG_PACKAGE} ${target})
endfunction()

neu_player_app(neu_player
  BACKEND metal
  NAME NeuPlayer
  IDENTIFIER dev.neu.player
  ICON Icon.svg
  PACKAGE app
  OUTPUT NEU_APP
  SOURCES metal/display.m
)
