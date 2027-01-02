/*
 * Frame-time governor: keeps GPU time per frame inside a budget by moving along
 * a ladder of render extents. The caller decides what a rung means (a tier
 * reload, or the content size handed to an upscaler) and when to apply it; the
 * governor only measures and chooses. No allocation, no clock reads.
 */
#ifndef NEU_SCALE_GOVERNOR_H
#define NEU_SCALE_GOVERNOR_H

#include "neu/base/kernel.h"
#include "neu/scale/scale.h"

enum {
	/* Longest ladder. */
	NEU_GOVERNOR_RUNGS = 16,
	/* Frames per decision. */
	NEU_GOVERNOR_WINDOW = 16,
	/* Calm windows in a row before stepping up. */
	NEU_GOVERNOR_CALM = 4,
	/*
	 * Windows in a row with a few slow frames each before stepping down.
	 * One such window is a hitch from elsewhere on the machine.
	 */
	NEU_GOVERNOR_STRAIN = 3
};

/*
 * A rung is chosen only if its predicted time fits in this share of the budget.
 * The gap to 1.0 is the hysteresis that stops oscillation.
 */
#define NEU_GOVERNOR_FIT 0.85F

/* Start from neu_governor_init(). It has nothing to free. */
struct neu_governor {
	/* GPU time one frame may take, in ms. */
	float budget;
	/* The rung for the next frame. */
	u32 rung;
	u32 n_rungs;
	/* Samples of the current window, and the windows in a row. */
	u32 count;
	u32 calm;
	u32 strain;
	float samples[NEU_GOVERNOR_WINDOW];
	struct neu_extent ladder[NEU_GOVERNOR_RUNGS];
};

/**
 * neu_governor_init() - start on a rung
 * @governor: all of it is set
 * @ladder: copied. Ordered by strictly increasing pixel count.
 * @n_rungs: 1 to NEU_GOVERNOR_RUNGS
 * @start: the first rung
 * @budget_ms: the GPU time one frame may take. Leave headroom below the display
 *	       interval for the CPU and the compositor: 0.8 of it is a good
 *	       start.
 */
void neu_governor_init(struct neu_governor *governor,
		       const struct neu_extent *ladder, u32 n_rungs, u32 start,
		       float budget_ms);

/* A live 16:9 ladder within the loaded tier, down to the minimum tier
 * or half the original width, whichever is larger. */
void neu_governor_world(struct neu_governor *governor, struct neu_extent top,
			float budget_ms);

/*
 * Record one frame's GPU time and return the rung for the next frame.
 * Non-finite or negative times (no timing available) are ignored.
 */
u32 neu_governor_record(struct neu_governor *governor, float gpu_ms);

/* The render extent of the current rung. */
static inline struct neu_extent
neu_governor_extent(const struct neu_governor *governor)
{
	return governor->ladder[governor->rung];
}

/* For a display whose refresh rate changed. */
void neu_governor_set_budget(struct neu_governor *governor, float budget_ms);

/*
 * Drop the samples collected so far, e.g. after a pause or a load whose first
 * frames are not representative.
 */
void neu_governor_restart(struct neu_governor *governor);

#endif /* NEU_SCALE_GOVERNOR_H */
