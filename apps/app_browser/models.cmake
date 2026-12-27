# Files for Emscripten's packager, included by site.cmake. List the inputs
# directly so a model removed between builds cannot survive in a staging tree.
set(preloads "")

# The packager splits <file>@<place> at the @. One in a file's own path is @@.
function(preload file place)
  string(REPLACE "@" "@@" file "${file}")
  set(preloads ${preloads} "${file}@/local/arena/${place}" PARENT_SCOPE)
endfunction()

foreach(name IN ITEMS
    "frontline-light-01/light.neul"
    "frontline-07/map.neum"
    "bots-01/policy.neub")
  string(REPLACE ".neu" ".nf" former "${name}")
  if(EXISTS "${MODELS}/${name}")
    set(found "${name}")
  elseif(EXISTS "${MODELS}/${former}")
    set(found "${former}")
  elseif(name STREQUAL "bots-01/policy.neub")
    message("No learned bot policy. The page will use scripted bots.")
    continue()
  else()
    message(FATAL_ERROR "The page needs ${MODELS}/${name}. docs/training.md says how to make it, and "
      "-DNEU_BROWSER_MODELS=<folder> or NEU_LOCAL names another folder")
  endif()
  preload("${MODELS}/${found}" "${name}")
endforeach()

# One for each ratio of the learned upscaler. The player draws without them too.
file(GLOB upscalers RELATIVE "${MODELS}" "${MODELS}/upscale-02/x*.neuu")
foreach(name IN LISTS upscalers)
  preload("${MODELS}/${name}" "${name}")
endforeach()
if(NOT upscalers)
  message("${MODELS}/upscale-02 has no weights, so the page cannot use --upscaler learned")
endif()

# The player tries the newest valid field first, including legacy file names.
# Cache by content so replacing a file within the same second still repacks it.
set(field "${BUILD}/world.neup")
file(GLOB fields "${MODELS}/frontline-volume-*/world.neu[vp]" "${MODELS}/frontline-volume-*/world.nf[vp]")
set(state "")
foreach(path IN LISTS fields ITEMS "${PACK_FIELD}")
  file(SHA256 "${path}" hash)
  string(APPEND state "${path} ${hash}\n")
endforeach()
set(before "")
if(EXISTS "${field}" AND EXISTS "${BUILD}/field.txt")
  file(READ "${BUILD}/field.txt" before)
endif()
if(NOT before STREQUAL state)
  execute_process(COMMAND "${PACK_FIELD}" --newest "${MODELS}" "${field}.tmp" COMMAND_ERROR_IS_FATAL ANY)
  file(RENAME "${field}.tmp" "${field}")
  file(WRITE "${BUILD}/field.txt" "${state}")
endif()
preload("${field}" "frontline-volume-01/world.neup")
