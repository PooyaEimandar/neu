# Session, capture, export and packing tools.

# Offline: build Frontline's lighting field from its teacher volume.
find_package(Threads REQUIRED)
add_executable(export_pyramid export_pyramid.c)
target_link_libraries(export_pyramid PRIVATE neu::memory Threads::Threads neu::options)

# The Frontline route diagram: build/<preset>/bin/frontline > docs/frontline.svg
add_executable(frontline frontline.c)
target_link_libraries(frontline PRIVATE neu::world neu::options)
neu_embed(frontline "${CMAKE_CURRENT_SOURCE_DIR}/frontline.svg.in")

# Learned-bot episodes and evaluation, driven by research/arena/train_bots.py.
add_executable(bots bots.c)
target_link_libraries(bots PRIVATE neu::world Threads::Threads neu::options)

# Decode every entry of an NEUP package to its own file. The research scripts
# read the material arrays from the RGBA8 packages with it.
add_executable(unpack unpack.c)
target_link_libraries(unpack PRIVATE neu::base neu::options)

# Prints the version: build/<preset>/bin/host
add_executable(host host.c)
target_link_libraries(host PRIVATE neu::base neu::options)

# Offline, on Linux or macOS, with -DNEU_BUILD_PACKER=ON: rebuild the material
# packages from their Poly Haven photos with
#   cmake --build <build dir> --target materials
# It downloads and checks the photos (cmake/materials.cmake) into the shared
# FetchContent folder and cuts them into materials-rgba.neupk, and on Apple also
# compresses them into materials-astc.neupk. The boxes target does the same with
# the baked tiles in NEU_BOX_TILES (research/arena/boxes_blender.py), and the gear
# target with the baked maps in NEU_GEAR_MAPS (tools/gear_atlas.py), of which it
# packs those that are there.
if(NEU_BUILD_PACKER)
  add_executable(pack_materials pack_materials.c packer.c)
  target_link_libraries(pack_materials PRIVATE neu::base neu::jpeg neu::options)

  set(NEU_BOX_TILES "${PROJECT_SOURCE_DIR}/local/arena/box-tiles-01" CACHE PATH "The baked tiles that the boxes target packs")
  set(NEU_GEAR_MAPS "${PROJECT_SOURCE_DIR}/local/arena/gear-maps" CACHE PATH "The baked maps that the gear target packs")
  set(neu_photos "${FETCHCONTENT_BASE_DIR}/polyhaven")
  set(neu_materials "${PROJECT_SOURCE_DIR}/assets/arena/materials")
  function(neu_pack_target name kind input)
    set(keep "")
    if(kind STREQUAL "gear")
      set(keep --keep)
    endif()
    set(source "${CMAKE_CURRENT_BINARY_DIR}/${name}-source.neupk")
    set(steps COMMAND pack_materials ${kind} "${input}" "${source}" "${neu_materials}/${name}-rgba.neupk")
    if(APPLE)
      list(APPEND steps COMMAND pack_textures "${source}" "${neu_materials}/${name}-astc.neupk" ${keep})
    endif()
    add_custom_target(${name} ${ARGN} ${steps} VERBATIM USES_TERMINAL)
  endfunction()
  neu_pack_target(materials scans "${neu_photos}"
    COMMAND "${CMAKE_COMMAND}" "-DDEST=${neu_photos}" -P "${PROJECT_SOURCE_DIR}/cmake/materials.cmake")
  neu_pack_target(boxes boxes "${NEU_BOX_TILES}")
  neu_pack_target(gear gear "${NEU_GEAR_MAPS}")
endif()

# Metal capture tools. They read local/arena relative to the working directory.
if(APPLE)
  # Path-traced 3v3 Frontline crops. Needs NEU_PATH_REFERENCE.
  add_executable(frontline_sessions frontline_sessions.m)
  target_link_libraries(frontline_sessions PRIVATE neu::renderer_metal neu::options)

  # Offline: compress a Neural Radiance field into the world.neup a release ships.
  add_executable(pack_field pack_field.m)
  target_link_libraries(pack_field PRIVATE neu::renderer_metal neu::options)

  # Offline: compress what pack_materials cut into ASTC with Metal-built mips.
  # Only with -DNEU_BUILD_PACKER=ON, which fetches Arm's encoder and turns C++
  # on for it (cmake/Dependencies.cmake). astc.c calls it from C.
  if(NEU_BUILD_PACKER)
    add_executable(pack_textures pack_textures.m astc.c packer.c)
    target_link_libraries(pack_textures PRIVATE neu::gpu_metal neu::astcenc neu::options)
    # The baked damage library, from research/arena/damage_library.py.
    add_executable(pack_damage pack_damage.c astc.c packer.c)
    target_link_libraries(pack_damage PRIVATE neu::base neu::astcenc neu::options)
  endif()
endif()
