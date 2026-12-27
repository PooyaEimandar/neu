/*
 * The frames that were drawn and not yet shown, and the times of those that
 * were shown and that nobody has read yet. The display of every backend keeps
 * one such list, and the frame loop reads it through player_display_pending()
 * and player_display_try_recv() of display.h.
 *
 * The display adds and counts a frame on the main thread before it submits it.
 * Whatever tells the backend that the frame was shown settles it, on any
 * thread. The loop waits for that, so each frame that was added has to be
 * settled once, and one that was shown with its time.
 *
 * These are inline, because every frame goes through them.
 */
#ifndef PLAYER_PRESENTS_H
#define PLAYER_PRESENTS_H

#include <pthread.h>
#include <stdatomic.h>
#include <string.h>

#include "neu/base/bug.h"
#include "neu/base/kernel.h"
#include "neu/base/parallel.h"
#include "neu/core/ring.h"

/* What a frame stands for. It comes back with the frame's presentation. */
struct player_tag {
	/* One of enum player_frame_kind. */
	u64 generation;
	/* The oldest event the frame answers. */
	bool has_event;
	/* When its input was sampled, or for which time it was requested. */
	bool has_view_event;
	double event;
	double view_event;
};

struct player_presented {
	/* When it was shown, on the clock of player_now(). */
	double time;
	struct player_tag tag;
};

enum {
	/*
	 * Frames between their draw and the report that they were shown. Every
	 * draw follows player_display_ready_with_spare(), which requires fewer
	 * than two, so at most two are ever outstanding.
	 */
	PLAYER_DISPLAY_IN_FLIGHT = 4,
	/*
	 * Presentations reported and not yet read. The player reads them all
	 * once per loop and draws at most three frames per loop, each while at
	 * most two others are outstanding, so at most five arrive between
	 * reads.
	 */
	PLAYER_DISPLAY_QUEUE = 8
};

/* A frame between its draw and the report. */
struct player_in_flight {
	/* What the backend knows it by. Only compared. */
	const void *frame;
	struct player_tag tag;
};

/*
 * Start from player_presents_init(). It must stay where it is, as the thread
 * that reports finds it by its address.
 */
struct player_presents {
	/* Guards everything but @pending. */
	pthread_mutex_t mutex;
	u32 nr_in_flight;
	struct player_in_flight in_flight[PLAYER_DISPLAY_IN_FLIGHT];
	/* The presentations reported and not yet read. */
	struct neu_ring ring;
	struct player_presented times[PLAYER_DISPLAY_QUEUE];

	atomic_size_t pending;
};

void player_presents_init(struct player_presents *shared);
/* Once nothing can report any more. */
void player_presents_destroy(struct player_presents *shared);

/*
 * @frame is about to be submitted. No other in flight may have its address.
 * Count it next.
 */
static inline void player_presents_add(struct player_presents *shared,
				       const void *frame,
				       const struct player_tag *tag)
{
	guard(mutex)(&shared->mutex);
	BUG_ON(shared->nr_in_flight == PLAYER_DISPLAY_IN_FLIGHT);
	shared->in_flight[shared->nr_in_flight++] = (struct player_in_flight){
		.frame = frame,
		.tag = *tag,
	};
}

/* Count the frame that was just added, until it is settled. */
static inline void player_presents_count(struct player_presents *shared)
{
	atomic_fetch_add_explicit(&shared->pending, 1, memory_order_relaxed);
}

/* Take @frame off the list, and keep its time if it was shown. */
static inline void __player_presents_settle(struct player_presents *shared,
					    const void *frame, double time)
{
	struct player_in_flight *all = shared->in_flight;
	struct player_tag tag;
	size_t slot;
	u32 i = 0;

	guard(mutex)(&shared->mutex);
	while (i < shared->nr_in_flight && all[i].frame != frame)
		i++;
	BUG_ON(i == shared->nr_in_flight);
	tag = all[i].tag;
	shared->nr_in_flight--;
	memmove(&all[i], &all[i + 1],
		(shared->nr_in_flight - i) * sizeof(*all));
	if (time > 0.0) {
		BUG_ON(shared->ring.size == PLAYER_DISPLAY_QUEUE);
		slot = neu_ring_push_back(&shared->ring, PLAYER_DISPLAY_QUEUE);
		shared->times[slot] = (struct player_presented){
			.time = time,
			.tag = tag,
		};
	}
}

/* @frame was shown at @time, or dropped, for which that is 0. */
static inline void player_presents_settle(struct player_presents *shared,
					  const void *frame, double time)
{
	__player_presents_settle(shared, frame, time);
	/*
	 * Publish the time before releasing the slot, so that a benchmark can
	 * drain the last frame before it returns to the menu. A dropped frame
	 * has no time but still releases its slot.
	 */
	atomic_fetch_sub_explicit(&shared->pending, 1, memory_order_release);
}

/* The frames that were added and not yet settled. */
static inline size_t
player_presents_pending(const struct player_presents *shared)
{
	return atomic_load_explicit(&shared->pending, memory_order_acquire);
}

#endif /* PLAYER_PRESENTS_H */
