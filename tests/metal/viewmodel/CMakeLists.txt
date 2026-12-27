# Tests of the viewmodel area.
target_sources(neu_metal_tests PRIVATE
  damage_looks_test.m
  damage_views_test.m
  marks_test.m
  mesh_views_test.m
  shadows_test.m
)

# The weapon and fighters against the offline gear tracer.
if(NEU_PATH_REFERENCE)
  target_sources(neu_metal_tests PRIVATE caster_test.m looks_test.m)
endif()
