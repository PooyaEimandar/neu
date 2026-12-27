/*
 * Holds the GPU at its top performance state between frames. The power governor
 * lowers the clock while the device is mostly idle, which stretches a 4 ms
 * Neural Radiance frame to 11 ms and more. Short filler dispatches keep the
 * measured load high. The caller says when the GPU is otherwise idle, so filler
 * never queues ahead of a frame.
 *
 * A backend without one has NEU_HAS_CLOCK_HOLD 0. Then starting fails, and
 * everything else does nothing.
 */
#ifndef NEU_GPU_HOLD_H
#define NEU_GPU_HOLD_H

#include <pthread.h>

#include "neu/base/err.h"
#include "neu/base/kernel.h"
#include "neu/gpu/gpu.h"

struct neu_hold_stats {
	/* Number of filler dispatches. */
	u64 slices;
	/* Their total GPU time in seconds. */
	double busy_seconds;
};

/*
 * The worker and what it shares with its owner. Start from neu_hold_start(), or
 * from {} for one that never started, which only neu_hold_stop() takes. It
 * moves by assignment: the worker holds no pointer to this struct. The members
 * belong to the backend.
 */
struct neu_hold {
	/* Freed only after the worker has been joined. */
	struct neu_hold_shared *shared;
	pthread_t thread;
};

#if NEU_HAS_CLOCK_HOLD
/* Start the idle worker. Nothing reaches the GPU before neu_hold_fill_for(). */
int __must_check neu_hold_start(struct neu_hold *hold, struct neu_err *err);
/* Stop the worker, wait for it and free the rest. */
void neu_hold_stop(struct neu_hold *hold);

/*
 * Fill the GPU's idle time for the next @seconds. Call once a frame's commands
 * have completed, with the time left before the next submission. Up to two
 * slices, about half a millisecond, can still be queued at the end.
 */
void neu_hold_fill_for(struct neu_hold *hold, double seconds);
/* Stop submitting filler. */
void neu_hold_pause(struct neu_hold *hold);

struct neu_hold_stats neu_hold_stats(const struct neu_hold *hold);
#else
static inline int __must_check neu_hold_start(struct neu_hold *hold,
					      struct neu_err *err)
{
	*hold = (struct neu_hold){};
	return neu_fail(err, -EOPNOTSUPP, "No GPU clock hold on this backend");
}

static inline void neu_hold_stop(struct neu_hold *hold)
{
	(void)hold;
}

static inline void neu_hold_fill_for(struct neu_hold *hold, double seconds)
{
	(void)hold;
	(void)seconds;
}

static inline void neu_hold_pause(struct neu_hold *hold)
{
	(void)hold;
}

static inline struct neu_hold_stats neu_hold_stats(const struct neu_hold *hold)
{
	(void)hold;
	return (struct neu_hold_stats){};
}
#endif

#endif /* NEU_GPU_HOLD_H */
