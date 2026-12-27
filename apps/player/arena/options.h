/* What the command line asks of the arena. */
#ifndef PLAYER_ARENA_OPTIONS_H
#define PLAYER_ARENA_OPTIONS_H

#include "arena.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"

/* Start from PLAYER_OPTIONS_INIT or player_options_from_args(). */
struct player_options {
	/* Plays itself, then checks what it showed and quits. */
	bool smoke;
	/* Checks the pace of its frames as well. */
	bool soak;
	/* Ten minutes of them. */
	bool endurance;
	/* Endurance with the damage of --damage-soak. */
	bool combined;
	/* A scripted 3v3 match, and what else it tests. */
	bool team_test;
	bool aim_test;
	bool damage_test;
	bool lamp_outage;
	/* One lap goes through every page of the inspector. */
	bool inspect;
	/* Neural Radiance was asked for by name. */
	bool volume;
	/* No network was asked for. */
	bool plain;
	/* Alone against one patrol instead of a team match. */
	bool solo;
	u32 lap_ticks;
	u32 laps;

	/*
	 * A team match shared with other players. This process runs it, or
	 * plays in the one at @join, which is borrowed from the command line,
	 * or NULL.
	 */
	bool host;
	const char *join;
	/*
	 * Take hosted players from the local network, not from this Mac alone.
	 */
	bool lan;
	/* The side a joining player asks for. */
	bool red;
	/*
	 * An automated hosted run starts once this many clients have joined, so
	 * every process measures the same match.
	 */
	u32 clients;

	/*
	 * The window of a measured run. A floating one should not switch the
	 * foreground application or be grouped with the player's game windows.
	 */
	bool compact;
	bool floating;
	/*
	 * Full screen with the overlay hidden, to measure presentation without
	 * the compositor.
	 */
	bool fullscreen;
	enum player_rate rate;
	bool sync;
	bool timed;
	bool extra_views;
	bool gpu_hold;
	bool temporal;
	bool memory;
	/*
	 * Where to write each frame's timing as CSV after a measured run, or
	 * NULL. Borrowed from the environment.
	 */
	const char *frame_log;
};

#define PLAYER_OPTIONS_INIT                    \
	{                                      \
		.lap_ticks = PLAYER_LAP_TICKS, \
		.laps = 1,                     \
		.red = true,                   \
		.timed = true,                 \
		.gpu_hold = true,              \
		.temporal = true,              \
		.memory = true,                \
	}

/* Read the flags. @smoke_test is a run that plays one scripted lap. */
int __must_check player_options_from_args(struct player_options *out,
					  bool smoke_test, struct neu_err *err);

/* Every tick of a measured run, over all its laps. */
static inline u64 player_options_target_ticks(const struct player_options *o)
{
	return (u64)o->laps * o->lap_ticks;
}

/*
 * The frames a measured run makes room for: its whole length and retries.
 */
static inline size_t player_options_frames(const struct player_options *o)
{
	return (size_t)player_options_target_ticks(o) + 1024;
}

#endif /* PLAYER_ARENA_OPTIONS_H */
