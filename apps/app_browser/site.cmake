# Put the page and all it loads in one folder, which any web server can serve as it
# is. Run by the target app_browser:
#
#   cmake -DBUILD=<build/browser> -DEMCMAKE=<emcmake> -DPAGE=<index.html.in> \
#     -DMODELS=<local/arena> -DPACK_FIELD=<program> -DICON=<Icon.svg> "-DLICENSES=<library>;<file>;..." -DSITE=<folder> -P site.cmake
cmake_minimum_required(VERSION 3.28)

# Emscripten's packager is beside emcmake, also when that is a link to it.
get_filename_component(tools "${EMCMAKE}" REALPATH)
get_filename_component(tools "${tools}" DIRECTORY)
find_program(packager file_packager PATHS "${tools}/tools" "${tools}/../libexec/tools" NO_DEFAULT_PATH REQUIRED)

include("${CMAKE_CURRENT_LIST_DIR}/models.cmake")
file(MAKE_DIRECTORY "${SITE}")
execute_process(
  COMMAND "${packager}" models.data --preload ${preloads} --js-output=models.js --quiet
  WORKING_DIRECTORY "${SITE}"
  COMMAND_ERROR_IS_FATAL ANY)
# The loader contains byte offsets into the data file. Keep the pair in sync
# across deployments while allowing code-only releases to reuse the download.
file(SHA256 "${SITE}/models.js" loader_hash)
file(SHA256 "${SITE}/models.data" data_hash)
string(SHA256 MODEL_REVISION "${loader_hash}${data_hash}")
foreach(file IN ITEMS neu.js neu.wasm neu_gl.js neu_gl.wasm)
  file(COPY_FILE "${BUILD}/bin/${file}" "${SITE}/${file}" ONLY_IF_DIFFERENT)
endforeach()
file(SIZE "${SITE}/neu.wasm" program)
file(SIZE "${SITE}/models.data" models)
math(EXPR MEGABYTES "(${program} + ${models} + 500000) / 1000000")
file(SIZE "${SITE}/neu_gl.wasm" gl_program)
math(EXPR GL_MEGABYTES "(${gl_program} + ${models} + 500000) / 1000000")
# Keep the controller in the page so old and new releases have the same file set.
file(READ "${CMAKE_CURRENT_LIST_DIR}/controller.js" CONTROLLER_JS)
file(READ "${CMAKE_CURRENT_LIST_DIR}/controller.css" CONTROLLER_CSS)
configure_file("${PAGE}" "${SITE}/index.html" @ONLY)
file(COPY_FILE "${ICON}" "${SITE}/icon.svg" ONLY_IF_DIFFERENT)

# What is linked into the program asks for its notice beside it.
get_filename_component(emscripten "${packager}" DIRECTORY)
get_filename_component(emscripten "${emscripten}" DIRECTORY)
# Homebrew keeps it a folder higher.
find_file(license LICENSE PATHS "${emscripten}" "${emscripten}/.." NO_DEFAULT_PATH REQUIRED)
list(APPEND LICENSES
  Emscripten "${license}"
  musl "${emscripten}/system/lib/libc/musl/COPYRIGHT")
set(notices "The licenses of the libraries in this page.\n")
while(LICENSES)
  list(POP_FRONT LICENSES library file)
  file(READ "${file}" text)
  string(APPEND notices "\n\n---- ${library} ----\n\n${text}")
endwhile()
file(WRITE "${SITE}/licenses.txt" "${notices}")
message("Built ${SITE}")
