# neu::memory. Readers of the learned spatial fields and the index of recalled views.
neu_module(memory
  DEPENDS neu::base
  SOURCES
    anchors.c
    frontline.c
    pyramid.c
)

# Frontline's lighting field ships inside the library as neu_embed_frontline_neus.
neu_embed_models(neu_memory frontline.neus)
