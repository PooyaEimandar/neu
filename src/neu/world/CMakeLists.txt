# neu::world. The deterministic simulation: the lane duel, the Frontline map,
# its damage and the team match with its bots.
neu_module(world
  DEPENDS neu::base
  SOURCES
    arena.c
    arena/battle.c
    arena/battle/damage.c
    arena/battle/damage/fracture.c
    arena/battle/damage/fixtures.c
    arena/elimination.c
    arena/elimination/bots.c
    arena/elimination/pilot.c
    arena/elimination/policy.c
    arena/patrol.c
)
neu_embed_models(neu_world fracture_v2.neuf)
