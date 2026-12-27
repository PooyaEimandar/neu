/* The list of frames drawn and not yet shown, which every display keeps. */
#include "presents.h"

#include <sched.h>

#include "display.h"
#include "test.h"

enum { FULL = PLAYER_DISPLAY_QUEUE };

static struct player_tag tag(u64 generation)
{
	return (struct player_tag){
		.generation = generation,
		.has_event = true,
		.event = 0.5 * (double)generation,
	};
}

static void add(struct player_presents *presents, const void *frame,
		u64 generation)
{
	const struct player_tag of = tag(generation);

	player_presents_add(presents, frame, &of);
	player_presents_count(presents);
}

/* The next presentation is that of frame @generation, at @time. */
static void check_next(struct player_presents *presents, u64 generation,
		       double time)
{
	struct player_display display = { .presents = presents };
	struct player_presented shown = {};

	CHECK(player_display_try_recv(&shown, &display));
	CHECK_EQ(shown.time, time);
	CHECK_EQ(shown.tag.generation, generation);
	CHECK(shown.tag.has_event && !shown.tag.has_view_event);
	CHECK_EQ(shown.tag.event, 0.5 * (double)generation);
}

static void check_none(struct player_presents *presents)
{
	struct player_display display = { .presents = presents };
	struct player_presented shown;

	CHECK(!player_display_try_recv(&shown, &display));
}

NEU_TEST(frame_is_pending_until_it_was_shown)
{
	struct player_presents presents;
	const struct player_display display = { .presents = &presents };
	const char frames[2] = {};

	player_presents_init(&presents);
	CHECK_EQ(player_display_pending(&display), 0);
	check_none(&presents);

	add(&presents, &frames[0], 7);
	CHECK_EQ(player_display_pending(&display), 1);
	add(&presents, &frames[1], 8);
	CHECK_EQ(player_display_pending(&display), 2);
	check_none(&presents);

	player_presents_settle(&presents, &frames[0], 1.25);
	CHECK_EQ(player_display_pending(&display), 1);
	check_next(&presents, 7, 1.25);
	check_none(&presents);

	/* The display hands out the same drawable again. */
	add(&presents, &frames[0], 9);
	player_presents_settle(&presents, &frames[1], 1.5);
	player_presents_settle(&presents, &frames[0], 1.75);
	CHECK_EQ(player_display_pending(&display), 0);
	check_next(&presents, 8, 1.5);
	check_next(&presents, 9, 1.75);
	check_none(&presents);
	player_presents_destroy(&presents);
}

NEU_TEST(dropped_frame_makes_room_and_reports_nothing)
{
	struct player_presents presents;
	const struct player_display display = { .presents = &presents };
	const char frames[3] = {};

	player_presents_init(&presents);
	add(&presents, &frames[0], 1);
	add(&presents, &frames[1], 2);
	add(&presents, &frames[2], 3);

	player_presents_settle(&presents, &frames[1], 0.0);
	CHECK_EQ(player_display_pending(&display), 2);
	check_none(&presents);

	/* The tags of the others stay with their frames. */
	player_presents_settle(&presents, &frames[0], 2.0);
	player_presents_settle(&presents, &frames[2], 3.0);
	CHECK_EQ(player_display_pending(&display), 0);
	check_next(&presents, 1, 2.0);
	check_next(&presents, 3, 3.0);
	check_none(&presents);
	player_presents_destroy(&presents);
}

NEU_TEST(presentations_come_in_the_order_they_were_reported)
{
	const u32 order[PLAYER_DISPLAY_IN_FLIGHT] = { 2, 0, 3, 1 };
	const char frames[PLAYER_DISPLAY_IN_FLIGHT] = {};
	struct player_presents presents;
	size_t i;

	player_presents_init(&presents);
	for (i = 0; i < ARRAY_SIZE(frames); i++)
		add(&presents, &frames[i], i);
	for (i = 0; i < ARRAY_SIZE(order); i++)
		player_presents_settle(&presents, &frames[order[i]],
				       1.0 + (double)i);
	for (i = 0; i < ARRAY_SIZE(order); i++)
		check_next(&presents, order[i], 1.0 + (double)i);
	check_none(&presents);
	player_presents_destroy(&presents);
}

NEU_TEST(as_many_presentations_as_fit_wait_to_be_read)
{
	struct player_presents presents;
	const char frame = 0;
	u64 first, i;

	player_presents_init(&presents);
	/* From every place of the ring, so that it also wraps around. */
	for (first = 0; first < FULL; first++) {
		for (i = 0; i < FULL; i++) {
			add(&presents, &frame, first + i);
			player_presents_settle(&presents, &frame,
					       1.0 + (double)i);
		}
		for (i = 0; i < FULL; i++)
			check_next(&presents, first + i, 1.0 + (double)i);
		check_none(&presents);

		add(&presents, &frame, 0);
		player_presents_settle(&presents, &frame, 9.0);
		check_next(&presents, 0, 9.0);
	}
	player_presents_destroy(&presents);
}

/* What the frame loop shares with a thread that shows its frames. */
struct screen {
	struct player_presents presents;
	char frames[PLAYER_DISPLAY_IN_FLIGHT];
	atomic_size_t drawn;
};

enum {
	SHOWN = 100000,
	/* One of so many is dropped. */
	DROPPED = 7
};

static void *show(void *arg)
{
	struct screen *screen = arg;
	size_t i;

	for (i = 0; i < SHOWN; i++) {
		while (atomic_load(&screen->drawn) == i)
			sched_yield();
		player_presents_settle(
			&screen->presents,
			&screen->frames[i % ARRAY_SIZE(screen->frames)],
			i % DROPPED == 0 ? 0.0 : (double)i);
	}
	return NULL;
}

/* Read what arrived. @next is the frame whose presentation is due. */
static void read_all(struct screen *screen, size_t *next)
{
	struct player_display display = { .presents = &screen->presents };
	struct player_presented shown;

	while (player_display_try_recv(&shown, &display)) {
		*next += *next % DROPPED == 0;
		CHECK_EQ(shown.tag.generation, *next);
		CHECK_EQ(shown.time, (double)*next);
		++*next;
	}
}

NEU_TEST(another_thread_reports_while_the_loop_draws)
{
	struct screen screen = {};
	const struct player_display display = { .presents = &screen.presents };
	size_t i, next = 0;
	pthread_t thread;

	player_presents_init(&screen.presents);
	CHECK_EQ(pthread_create(&thread, NULL, show, &screen), 0);
	for (i = 0; i < SHOWN; i++) {
		/* The loop lets one wait, and the end of a match none. */
		while (player_display_pending(&display) > i % 2)
			sched_yield();
		read_all(&screen, &next);
		/* Once none does, every time is there to be read. */
		if (i % 2 == 0)
			CHECK_GE(next + (next % DROPPED == 0), i);
		add(&screen.presents,
		    &screen.frames[i % ARRAY_SIZE(screen.frames)], i);
		atomic_store(&screen.drawn, i + 1);
	}
	while (player_display_pending(&display) > 0)
		sched_yield();
	read_all(&screen, &next);
	CHECK_EQ(next, SHOWN);
	pthread_join(thread, NULL);
	player_presents_destroy(&screen.presents);
}
