/*
 * A second camera sample on high refresh displays. This never advances a match,
 * fires a second shot or changes the authoritative aim delta.
 *
 * The view itself is player_session_look_round() of arena.h.
 */
#ifndef PLAYER_ARENA_AIM_H
#define PLAYER_ARENA_AIM_H

#include "arena.h"
#include "neu/base/kernel.h"

/* Where the view is in a tick, in seconds. */
#define PLAYER_HALF_STEP (PLAYER_STEP * 0.5)

/*
 * Fixed 500 Hz virtual mouse independent of polling. A delayed poll sees the
 * timestamps of every intervening event, including the oldest one. {} starts
 * with the first poll.
 */
struct player_replay {
	bool has_start;
	double start;
	/* Events so far. */
	u64 n;
};

/* Every event up to @t. */
void player_replay_drain(struct player_replay *replay, double t,
			 struct player_input *input);

#endif /* PLAYER_ARENA_AIM_H */
