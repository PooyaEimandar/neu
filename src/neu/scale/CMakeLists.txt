# neu::scale. Quality tiers and the frame-time governor, shared by every backend.
neu_module(scale
  DEPENDS neu::base
  SOURCES
    governor.c
    scale.c
)
