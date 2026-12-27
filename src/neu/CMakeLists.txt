# The portable libraries: simulation, netcode, learned-field readers and what a
# renderer draws from. They need POSIX and nothing else of a platform, and build
# with any C23 compiler that knows the GNU extensions.
#
#   neu_module(<name> [DEPENDS <target>...] SOURCES <file>...)
#
# declares the static library neu_<name> with the alias neu::<name>.
function(neu_module name)
  cmake_parse_arguments(ARG "" "" "DEPENDS;SOURCES" ${ARGN})
  add_library(neu_${name} STATIC ${ARG_SOURCES})
  add_library(neu::${name} ALIAS neu_${name})
  target_include_directories(neu_${name} PUBLIC "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(neu_${name} PUBLIC ${ARG_DEPENDS} PRIVATE neu::options)
endfunction()

add_subdirectory(base)
add_subdirectory(world)
add_subdirectory(memory)
add_subdirectory(render)
add_subdirectory(net)
add_subdirectory(scale)

# Everything portable behind one name.
add_library(neu INTERFACE)
add_library(neu::neu ALIAS neu)
foreach(module base world memory render net scale)
  target_link_libraries(neu INTERFACE neu::${module})
endforeach()

# What draws. Each adds the folders of the GPU backends that the system has.
add_subdirectory(gpu)
add_subdirectory(renderer)
