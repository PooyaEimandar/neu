#include "neu/scale/governor.h"

#include <math.h>

#include "neu/base/bug.h"

void neu_governor_init(struct neu_governor *governor,
		       const struct neu_extent *ladder, u32 n_rungs, u32 start,
		       float budget_ms)
{
	u32 i;

	BUG_ON(n_rungs == 0 || n_rungs > NEU_GOVERNOR_RUNGS);
	BUG_ON(start >= n_rungs);
	*governor = (struct neu_governor){ .rung = start, .n_rungs = n_rungs };
	for (i = 0; i < n_rungs; i++) {
		BUG_ON(neu_extent_pixels(ladder[i]) == 0);
		BUG_ON(i > 0 && neu_extent_pixels(ladder[i]) <=
					neu_extent_pixels(ladder[i - 1]));
		governor->ladder[i] = ladder[i];
	}
	neu_governor_set_budget(governor, budget_ms);
}

void neu_governor_world(struct neu_governor *governor, struct neu_extent top,
			float budget_ms)
{
	struct neu_extent ladder[NEU_GOVERNOR_RUNGS];
	u32 nr = 0;
	/* 128 x 72 is the smallest 16:9 step with whole mirror tiles. */
	BUG_ON(top.width % 128 || top.width * 9 != top.height * 16 ||
	       top.width > NEU_OUTPUT_WIDTH);
	for (u16 w = neu_scale_worlds[NEU_TIER_MINIMUM].width; w < top.width;
	     w += 128) {
		if (2 * w >= top.width)
			ladder[nr++] =
				(struct neu_extent){ w, (u16)(w * 9 / 16) };
	}
	ladder[nr++] = top;
	neu_governor_init(governor, ladder, nr, nr - 1, budget_ms);
}

void neu_governor_set_budget(struct neu_governor *governor, float budget_ms)
{
	BUG_ON(!(isfinite(budget_ms) && budget_ms > 0.0F));
	governor->budget = budget_ms;
	governor->calm = 0;
	governor->strain = 0;
}

void neu_governor_restart(struct neu_governor *governor)
{
	governor->count = 0;
	governor->calm = 0;
	governor->strain = 0;
}

/*
 * The time expected at @rung, from @load measured at the current one. GPU time
 * of these renderers is dominated by per-pixel work. A fixed part makes the
 * prediction optimistic going down (the next window corrects it) and
 * pessimistic going up (so it only delays a step up).
 */
static float predict(const struct neu_governor *governor, float load, u32 rung)
{
	const struct neu_extent *ladder = governor->ladder;

	return load * ((float)neu_extent_pixels(ladder[rung]) /
		       (float)neu_extent_pixels(ladder[governor->rung]));
}

/* What a full window says, each the sample at a place in rising order. */
struct window {
	float median;
	/* Three quarters of the frames took at most this. */
	float most;
	float load;
};

/*
 * A sample is at every place from the number of samples below it up to the
 * number that are not above it. To count those takes the same time for any
 * samples, and less than to sort them. All of them are finite.
 */
static struct window measure(const float samples[NEU_GOVERNOR_WINDOW])
{
	const s32 middle = NEU_GOVERNOR_WINDOW / 2;
	const s32 third_quarter = NEU_GOVERNOR_WINDOW * 3 / 4;
	const s32 late = NEU_GOVERNOR_WINDOW * 9 / 10;
	struct window window = {};
	float sample;
	s32 below;
	s32 up_to;
	u32 i;
	u32 k;

	for (i = 0; i < NEU_GOVERNOR_WINDOW; i++) {
		sample = samples[i];
		below = 0;
		up_to = 0;
		for (k = 0; k < NEU_GOVERNOR_WINDOW; k++) {
			below += samples[k] < sample;
			up_to += samples[k] <= sample;
		}
		if (below <= middle && middle < up_to)
			window.median = sample;
		if (below <= third_quarter && third_quarter < up_to)
			window.most = sample;
		if (below <= late && late < up_to)
			window.load = sample;
	}
	return window;
}

/* Choose a rung for the next window from the one that is full. */
static void decide(struct neu_governor *governor)
{
	const float budget = governor->budget;
	const float fit = budget * NEU_GOVERNOR_FIT;
	const struct window window = measure(governor->samples);

	if (window.median > budget) {
		u32 rung = governor->rung;

		/*
		 * Most frames are late, so the rung is too high. Down as far as
		 * needed in one decision: waiting a window per rung would drop
		 * frames for that long. A few hitches among them say nothing
		 * about the pixels, so the slowest quarter does not choose how
		 * far.
		 */
		while (rung > 0 && predict(governor, window.most, rung) > fit)
			rung--;
		governor->rung = rung;
		governor->calm = 0;
		governor->strain = 0;
		return;
	}
	if (window.load > budget) {
		/*
		 * A few late frames. Fewer pixels may help if they keep coming,
		 * but how many fewer cannot be told from them.
		 */
		governor->calm = 0;
		if (++governor->strain >= NEU_GOVERNOR_STRAIN) {
			if (governor->rung > 0)
				governor->rung--;
			governor->strain = 0;
		}
		return;
	}
	governor->strain = 0;
	/* Up one rung at a time, and only after calm windows predict a fit. */
	if (governor->rung + 1 < governor->n_rungs &&
	    predict(governor, window.load, governor->rung + 1) <= fit) {
		if (++governor->calm >= NEU_GOVERNOR_CALM) {
			governor->rung++;
			governor->calm = 0;
		}
	} else {
		governor->calm = 0;
	}
}

u32 neu_governor_record(struct neu_governor *governor, float gpu_ms)
{
	if (!isfinite(gpu_ms) || gpu_ms < 0.0F)
		return governor->rung;
	governor->samples[governor->count++] = gpu_ms;
	if (governor->count == NEU_GOVERNOR_WINDOW) {
		governor->count = 0;
		decide(governor);
	}
	return governor->rung;
}
