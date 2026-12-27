# Download the Poly Haven photos (CC0) that the arena's material arrays are
# cut from, each pinned to its SHA-256. Script mode, so it runs the same on
# Linux and macOS; the `materials` target calls it:
#
#   cmake -DDEST=<folder> -P cmake/materials.cmake
#
# A file already in DEST with the right hash is kept. examples/pack_materials.c
# names the same files and cuts the arrays from them.
cmake_minimum_required(VERSION 3.28)

if(NOT DEST)
  message(FATAL_ERROR "Pass -DDEST=<folder>")
endif()

# Asset, map, resolution, SHA-256 of the JPEG.
set(sources
  # The arena, in the order of its layers.
  "concrete_wall_007 diff 2k 6399f39d4937d07b41a10f592eef5b4c955810545b889c0ba808fae77e394de4"
  "concrete_wall_007 nor_gl 2k 5ac45b016bcb9bac58c82b5c81bd4b2d49e14cb704795e6cc6b0e82a2db42969"
  "concrete_wall_007 arm 2k e821fb48a8a1f31fbee196ef8c7a6a67957fd71f77422391d59b7ae436660341"
  "hangar_concrete_floor diff 2k 8662d6f8f1c40277a507fa259cd79392346e598de68add790b4102170092e34d"
  "hangar_concrete_floor nor_gl 2k 7fef61132d948d0e6476824289a21f8aa76a7930e2647ece0a0279d6972550f3"
  "hangar_concrete_floor arm 2k a4912ae65c15d2f3a873e66b161bd5b5235cb3429eede8d3f4a4724513188bd1"
  "metal_plate_02 diff 2k 2bf77bbcf18c862bf1e1501d1953ce9d511e80df6305b46e2f38b788bd37b581"
  "metal_plate_02 nor_gl 2k 1da6ddb0f455d53636754b3b629942e6aec2f77fafaf6a53cee102ec107854c1"
  "metal_plate_02 arm 2k 7224eb8f7563ba0822fc882dff8d287049929a5cb17299f08004b1a3c3fe9e55"
  "metal_plate diff 2k 864c9a653acd1f5034c9bbe7f955b18cc9687a81bbdfa805e7a2319939676910"
  "metal_plate nor_gl 2k 146f8c00874a584bcc4a184643e72f160da2a7568d469198e02b26c9ff93cf43"
  "metal_plate arm 2k 3b944444e12815f96c6850b385ba0e8f2f805338d8ad9e750907474b494f1ebe"
  "painted_concrete_02 diff 2k cc75f54f23ae7a02230885278cfdc103efefe453941874cda319c7cec54b30aa"
  "painted_concrete_02 nor_gl 2k 3c6f5701a48c6c164e3b446e26bb355b8f75a1933c8a3ca9dfea580b1b31f995"
  "painted_concrete_02 arm 2k 48b7ef170b2105475ad9be2820caab683a2e0e6200578cbcb2bee0659d7e1775"
  "painted_metal_shutter diff 2k 0aa6835b7da52960dd371897f1777166210ca07386a2872eb162ab8398595997"
  "painted_metal_shutter nor_gl 2k 2757f76146b522c9a0e5c057bd8fcac6600861def33a814c63b8b8e1f6a1d97f"
  "painted_metal_shutter arm 2k 86f1b5e96df17d30114007b17ba272b7c8771fc212223257cb2621aa9ce39ce1"
  "box_profile_metal_sheet diff 2k ac6136f370a9ec7370e2bac2e5467cabd92857693033e1a49fa67a5cafa1303b"
  "box_profile_metal_sheet nor_gl 2k 8f4f34e06aae460b0f0de2b1dd6f76ac2e1e251e5cc929907ff258bd04793e1e"
  "box_profile_metal_sheet arm 2k ce9c722a34df21ce469a9ffa08d9d357340866885647ba5dff48d054fa724313"
  "blue_metal_plate diff 2k 82855f6297ad07ea7ea4d1c501e6b56ed4c9c758653ca126bda9fd0ebba63c59"
  "blue_metal_plate nor_gl 2k 4cd3069a918cf891295b369b26f47c0a0631c634d0fd1006b6b7412a8f2b3550"
  "blue_metal_plate arm 2k 64991aa1059eb36d74fb5973dcc55de9153cf277e8f587a5b7939966737a04e4"
)

file(MAKE_DIRECTORY "${DEST}")
foreach(source IN LISTS sources)
  string(REPLACE " " ";" fields "${source}")
  list(GET fields 0 asset)
  list(GET fields 1 map)
  list(GET fields 2 resolution)
  list(GET fields 3 hash)
  set(name "${asset}_${map}_${resolution}.jpg")
  set(path "${DEST}/${name}")
  if(EXISTS "${path}")
    file(SHA256 "${path}" have)
    if(have STREQUAL hash)
      continue()
    endif()
    file(REMOVE "${path}")
  endif()
  message(STATUS "Downloading ${name}")
  file(DOWNLOAD "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/${resolution}/${asset}/${name}" "${path}.part"
    EXPECTED_HASH "SHA256=${hash}"
    TLS_VERIFY ON
    STATUS status)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    file(REMOVE "${path}.part")
    list(GET status 1 reason)
    message(FATAL_ERROR "Downloading ${name} failed: ${reason}")
  endif()
  file(RENAME "${path}.part" "${path}")
endforeach()
