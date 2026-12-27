/* What a measured run saw, and the verdict it ends with. */
#ifndef PLAYER_ARENA_RECORDING_H
#define PLAYER_ARENA_RECORDING_H

#include "arena.h"
#include "arena/options.h"
#include "neu/base/err.h"
#include "neu/base/kernel.h"
#include "neu/gpu/hold.h"
#include "neu/world/arena/elimination.h"

/*
 * Tick time, input sample, CPU completion, budget, then the GPU's span.
 */
struct player_render_time {
	double due;
	double sampled;
	double done;
	double budget;
	double begun;
	double ended;
};

/* A list of numbers. */
struct player_samples {
	/* Owned. */
	double *items;
	size_t count;
	size_t cap;
};

/*
 * Start from player_recording_init(). Every list is sized for a run's whole
 * length when it is made, so that no frame grows one.
 */
struct player_recording {
	/* GPU milliseconds of each rendered tick and of each extra view. */
	struct player_samples gpu_times;
	struct player_samples view_gpu;
	/* Owned. */
	struct player_render_time *render_times;
	size_t nr_render_times;
	size_t cap_render_times;
	/* Extra camera views drawn, and presented. */
	u64 views_drawn;
	u64 views_shown;
	u64 team_ticks;
	u64 outage_ticks;
	/* Frames that queried a view from earlier in the round. */
	size_t recalls;
	/* Waiting for a drawable, and for the window to be seen. */
	struct player_wait blocked;
	struct player_wait hidden;

	/* The rest belongs to recording.c. */
	struct player_options options;
	struct player_samples input_times;
	/* The most of them kept in a match that a person plays. */
	size_t live_limit;
	struct player_samples presentation_times;
	/* Uncapped submissions that did not advance the display clock. */
	size_t redundant;
	/* Between adjacent frames of a full team, in seconds. */
	struct player_samples full_intervals;
	bool has_previous_full;
	double previous_full;
	u64 full_ticks;
	size_t eliminations;
	s32 completed_rounds;
	/*
	 * Ticks with impacts, broken LCDs, destroyed cases, chipped walls or
	 * dented steel, and shot lamps.
	 */
	u64 damage_ticks[5];
};

/* The state of the player when a run ends. */
struct player_recording_end {
	/*
	 * Frames its counters saw presented, and their rate over the last two
	 * seconds.
	 */
	size_t displayed;
	bool has_fps;
	double fps;
	/* What the GPU clock hold filled, when it was on. */
	bool has_filler;
	struct neu_hold_stats filler;
};

void player_recording_init(struct player_recording *recording,
			   const struct player_options *options);
void player_recording_destroy(struct player_recording *recording);

/* A tick was rendered, or an extra camera view. */
void player_recording_gpu(struct player_recording *recording, double ms);
void player_recording_view_gpu(struct player_recording *recording, double ms);
void player_recording_render(struct player_recording *recording,
			     const struct player_render_time *time);

/*
 * A tick appeared at @time. @all_alive when it showed a full team. Fails when
 * the time is not later than the last.
 */
int __must_check player_recording_presented(struct player_recording *recording,
					    double time, bool all_alive,
					    struct neu_err *err);
/*
 * An event reached the display this many milliseconds after it happened. A
 * match that a person plays keeps a round's worth.
 */
void player_recording_input(struct player_recording *recording, double ms);
/* A tick of a scripted team match, just simulated. */
void player_recording_ticked(struct player_recording *recording,
			     const struct neu_round *round);

/* When the newest tick appeared, if any did. */
bool player_recording_last_shown(double *time,
				 const struct player_recording *recording);
/* Seconds and rate of the ticks shown so far. */
double player_recording_seconds(const struct player_recording *recording);
double player_recording_rate(const struct player_recording *recording);

/* Print and forget the latencies of a match that a person played. */
void player_recording_log_live(struct player_recording *recording);
/*
 * Print what the run measured. Fails when it missed a target. Sorts the lists,
 * so a recording reports once.
 */
int __must_check player_recording_report(struct player_recording *recording,
					 const struct player_session *session,
					 const struct player_recording_end *end,
					 struct neu_err *err);

#endif /* PLAYER_ARENA_RECORDING_H */
