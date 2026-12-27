# Package an app next to the user's private assets. Do not copy the model. Run
# by the target that neu_player_app() declares for it:
#
#   cmake -DNAME=<NeuPlayer> -DIDENTIFIER=<dev.neu.player> -DICON=<Icon.svg> \
#     -DNEU_VERSION=<version> -DRELEASE_DATE=<year.month.day> \
#     "-DLICENSES=<library>;<file>;..." \
#     -DPROGRAM=<program> -DBUNDLE=<NeuPlayer.app> -DSOURCE_DIR=... -DBINARY_DIR=... \
#     -DMAGICK=<magick or empty> -DICONUTIL=<iconutil> -DCODESIGN=<codesign> -P package.cmake

cmake_minimum_required(VERSION 3.28)

foreach(variable NAME IDENTIFIER NEU_VERSION RELEASE_DATE ICON LICENSES PROGRAM BUNDLE SOURCE_DIR BINARY_DIR CODESIGN)
  if(NOT ${variable})
    message(FATAL_ERROR "package.cmake needs ${variable}")
  endif()
endforeach()

set(contents "${BUNDLE}/Contents")
file(MAKE_DIRECTORY "${contents}/MacOS" "${contents}/Resources")
configure_file("${CMAKE_CURRENT_LIST_DIR}/Info.plist.in" "${contents}/Info.plist" @ONLY)
# Replace the executable in one step, so a running copy keeps its file.
file(COPY_FILE "${PROGRAM}" "${contents}/MacOS/${NAME}.new")
file(RENAME "${contents}/MacOS/${NAME}.new" "${contents}/MacOS/${NAME}")

# What is linked into the program asks for its notice beside it.
set(notices "The licenses of the libraries in ${NAME}.\n")
while(LICENSES)
  list(POP_FRONT LICENSES library file)
  file(READ "${file}" text)
  string(APPEND notices "\n\n---- ${library} ----\n\n${text}")
endwhile()
file(WRITE "${contents}/Resources/Licenses.txt" "${notices}")

# Redraw the icon when ImageMagick is installed and the drawing is newer than
# the icon, or the icon is missing. Like the shell's -nt, equal times are not
# newer.
set(icns "${contents}/Resources/${NAME}.icns")
set(newer FALSE)
if(NOT EXISTS "${icns}")
  set(newer TRUE)
elseif("${ICON}" IS_NEWER_THAN "${icns}" AND NOT "${icns}" IS_NEWER_THAN "${ICON}")
  set(newer TRUE)
endif()
if(MAGICK AND newer)
  if(NOT ICONUTIL)
    message(FATAL_ERROR "iconutil is needed to build the icon")
  endif()
  set(icons "${BINARY_DIR}/${NAME}.iconset")
  file(MAKE_DIRECTORY "${icons}")
  foreach(side 16 32 128 256 512)
    foreach(scale 1 2)
      math(EXPR size "${side} * ${scale}")
      set(suffix "")
      if(scale EQUAL 2)
        set(suffix "@2x")
      endif()
      execute_process(
        COMMAND "${MAGICK}" -background none "${ICON}" -resize "${size}x${size}" -depth 8
                "PNG32:${icons}/icon_${side}x${side}${suffix}.png"
        COMMAND_ERROR_IS_FATAL ANY)
    endforeach()
  endforeach()
  execute_process(COMMAND "${ICONUTIL}" -c icns "${icons}" -o "${icns}" COMMAND_ERROR_IS_FATAL ANY)
endif()

execute_process(COMMAND "${CODESIGN}" --force --sign - --timestamp=none "${BUNDLE}" COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "${SOURCE_DIR}/" "" shown "${BUNDLE}")
message("Built ${shown}")
