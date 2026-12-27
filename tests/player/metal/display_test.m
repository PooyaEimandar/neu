/*
 * The display on Metal, with its layer in no window: every frame is drawn, and
 * the system reports each one, as dropped where nothing is on a screen.
 */
#include "neu/gpu/metal/objc.h"

#include "display.h"

#include <sched.h>

#include "neu/scale/scale.h"
#include "test.h"

/* How long to wait for the system, in seconds. */
#define PATIENCE 5.0

static id<MTLBuffer> new_frame(void)
{
	id<MTLDevice> device __free(objc) = MTLCreateSystemDefaultDevice();
	const size_t len =
		(size_t)NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT * NEU_PIXEL_BYTES;

	return [device newBufferWithLength:len
				   options:MTLResourceStorageModeShared];
}

/* Wait until the display takes a frame and has reported all but @pending. */
static bool wait_ready(struct player_display *display, size_t pending)
{
	const double until = player_now() + PATIENCE;
	struct neu_err err;
	bool ready = false;

	while (player_now() < until) {
		CHECK_OK(player_display_ready_with_spare(&ready, display, &err),
			 &err);
		if (ready && player_display_pending(display) <= pending)
			return true;
		sched_yield();
	}
	return false;
}

NEU_TEST(every_frame_drawn_is_reported_once)
{
	id<MTLBuffer> frame __free(objc) = new_frame();
	struct player_display display;
	struct player_presented shown;
	const double *deadline;
	struct neu_err err;
	bool submitted;
	double soon;
	u64 i;

	CHECK_OK(player_display_create(&display, frame, &err), &err);
	player_display_set_pacing(&display, 3, false);
	for (i = 0; i < 12; i++) {
		const struct player_tag tag = { .generation = i };

		CHECK(wait_ready(&display, 1));
		soon = player_now() + 0.005;
		deadline = i % 4 == 1 ? &soon : NULL;
		if (i % 2 == 0)
			CHECK_OK(player_display_draw_arena(&submitted, &display,
							   frame, i % 4 == 0,
							   &tag, NULL, &err),
				 &err);
		else
			CHECK_OK(player_display_draw_queued(
					 &submitted, &display, display.queue,
					 frame, &tag, deadline, &err),
				 &err);
		CHECK(submitted);
		CHECK_LE(player_display_pending(&display), 2);
		while (player_display_try_recv(&shown, &display)) {
			CHECK_GT(shown.time, 0.0);
			CHECK_LE(shown.tag.generation, i);
		}
	}
	CHECK(wait_ready(&display, 0));
	CHECK_EQ(display.presents->nr_in_flight, 0);
	player_display_destroy(&display);
}

NEU_TEST(report_may_come_after_the_display_is_gone)
{
	id<MTLBuffer> frame __free(objc) = new_frame();
	const struct player_tag tag = {};
	struct player_display display;
	struct neu_err err;
	bool submitted;
	int i;

	for (i = 0; i < 4; i++) {
		CHECK_OK(player_display_create(&display, frame, &err), &err);
		CHECK_OK(player_display_draw_arena(&submitted, &display, frame,
						   false, &tag, NULL, &err),
			 &err);
		CHECK(submitted);
		/* The last one also gives the reports of the others time. */
		if (i == 3)
			CHECK(wait_ready(&display, 0));
		player_display_destroy(&display);
	}
}
