# neu::render: what every renderer draws from, without a GPU. The fighters'
# animation, their falls and armor, the weapon's motion, the meshes, and the
# small networks for the light and the shadow of both.
neu_module(render
  DEPENDS neu::world neu::base
  SOURCES
    caster.c
    collapse.c
    collapse/armor.c
    collapse/limb.c
    collapse/ragdoll.c
    collapse/ragdoll/graph.c
    collapse/ragdoll/solve.c
    collapse/ragdoll/touch.c
    fighter.c
    fighter/gait.c
    light.c
    materials.c
    mesh.c
    response.c
    weapon.c
)
target_link_libraries(neu_render PRIVATE neu::cgltf)

option(NEU_RAGDOLL_GNN "Use graph-guided contact checks in local matches" OFF)
if(NEU_RAGDOLL_GNN)
  target_compile_definitions(neu_render PRIVATE NEU_RAGDOLL_GNN=1)
endif()

# The assets in read-only data, declared in embedded.h. One object file per
# asset, so a program links only the ones it names.
neu_embed(neu_render
  "${PROJECT_SOURCE_DIR}/assets/arena/kite.glb"
  "${PROJECT_SOURCE_DIR}/assets/arena/kiln.glb"
  "${PROJECT_SOURCE_DIR}/assets/arena/kiln-far.glb"
  "${PROJECT_SOURCE_DIR}/assets/arena/kiln-armor.glb"
  "${PROJECT_SOURCE_DIR}/assets/arena/materials/materials-rgba.neupk"
  "${PROJECT_SOURCE_DIR}/assets/arena/materials/boxes-rgba.neupk"
)
neu_embed_models(neu_render
  caster.neuc
  frontline.neur
  frontline.neut
  gait.neuw
  ragdoll.neuj
  materials/gear_light.neuh
  materials/gear_response.neug
)
# The materials the renderer uploads, in three NEUP packages, the scans, the
# boxes and the gear: ASTC with every mip level, or the lossless RGBA8 fallback for GPUs
# without ASTC. The arena's RGBA8 packages above are also embedded under their own
# names, for tests and benchmarks (materials.c).
# Every Apple GPU samples ASTC; the AMD and Intel GPUs of Intel Macs do not,
# so a build that can run on an Intel Mac defaults to RGBA8.
if("x86_64" IN_LIST CMAKE_OSX_ARCHITECTURES OR (NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64"))
  set(neu_default_textures "rgba")
else()
  set(neu_default_textures "astc")
endif()
set(NEU_TEXTURES "${neu_default_textures}" CACHE STRING "Material arrays the player embeds: astc or rgba")
set_property(CACHE NEU_TEXTURES PROPERTY STRINGS astc rgba)
if(NOT NEU_TEXTURES MATCHES "^(astc|rgba)$")
  message(FATAL_ERROR "NEU_TEXTURES must be astc or rgba, not ${NEU_TEXTURES}")
endif()
# The baked damage library comes in the same kind of package.
foreach(name IN ITEMS materials boxes gear damage)
  configure_file("${PROJECT_SOURCE_DIR}/assets/arena/materials/${name}-${NEU_TEXTURES}.neupk"
    "${CMAKE_CURRENT_BINARY_DIR}/${name}.neupk" COPYONLY)
  neu_embed(neu_render "${CMAKE_CURRENT_BINARY_DIR}/${name}.neupk")
endforeach()
