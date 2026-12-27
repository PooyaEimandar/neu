/*
 * Deterministic practice opponent. It is player 1 of a match of two and uses
 * the same movement and firing rules as the human.
 */
#ifndef NEU_WORLD_ARENA_PATROL_H
#define NEU_WORLD_ARENA_PATROL_H

#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"

/* {} starts the patrol. */
struct neu_patrol {
	/* Where to go in the practice hall, and the way round. */
	u32 waypoint;
	bool reverse;
	bool has_last;
	/*
	 * Ticks the player was under the crosshair, and ticks without a move.
	 */
	u32 tracking;
	u32 stuck;
	/* Where it stood on the tick before. */
	struct neu_place last;
	/* Where to go on Frontline. */
	struct neu_navigator navigator;
};

/* Whether it is aiming at the player. */
static inline bool neu_patrol_tracking(const struct neu_patrol *patrol)
{
	return patrol->tracking > 0;
}

/*
 * What it does on this tick. Practice is passive by default. In a @duel it
 * turns towards a visible player, and needs sustained aim before it fires.
 */
struct neu_command neu_patrol_command(struct neu_patrol *patrol,
				      const struct neu_arena *game, bool duel);

#endif /* NEU_WORLD_ARENA_PATROL_H */
