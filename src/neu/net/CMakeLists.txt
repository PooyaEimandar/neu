# neu::net. The netcode of the team match: packet layouts, the host's seats
# and snapshots, the client's prediction and display, and a test link.
neu_module(net
  DEPENDS neu::world neu::base
  SOURCES
    arena.c
    arena/wire.c
    arena/link.c
)
