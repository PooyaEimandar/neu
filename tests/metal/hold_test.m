/* The GPU clock hold submits filler only inside the window it was given. */
#include "neu/gpu/hold.h"

#include <time.h>

#include "test.h"

static u64 now(void)
{
	return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

static void sleep_ms(long ms)
{
	const struct timespec time = { .tv_sec = ms / 1000,
				       .tv_nsec = ms % 1000 * 1000000 };

	nanosleep(&time, NULL);
}

/*
 * The slice count once it has not changed for 300 ms. A slice queued behind
 * other GPU work, for example tests running in parallel, can finish that long
 * after its window closed; it still counts, but no new slice may follow it.
 */
static u64 settled(const struct neu_hold *hold)
{
	u64 last = neu_hold_stats(hold).slices;
	u64 slices;
	u32 quiet = 0;
	u32 i;

	for (i = 0; i < 200 && quiet < 10; i++) {
		sleep_ms(30);
		slices = neu_hold_stats(hold).slices;
		quiet = slices == last ? quiet + 1 : 0;
		last = slices;
	}
	return last;
}

/* Keep the window open until a slice has run. When it was last opened. */
static u64 fill(struct neu_hold *hold)
{
	u64 asked = now();
	struct neu_hold_stats stats;
	u32 i;

	neu_hold_fill_for(hold, 0.2);
	for (i = 0; i < 1000; i++) {
		stats = neu_hold_stats(hold);
		if (stats.slices != 0 && stats.busy_seconds > 0.0)
			break;
		sleep_ms(10);
		if (now() - asked > 150000000) {
			asked = now();
			neu_hold_fill_for(hold, 0.2);
		}
	}
	return asked;
}

NEU_TEST(filler_runs_only_while_asked)
{
	struct neu_hold_stats filled;
	struct neu_hold hold;
	struct neu_err err;
	u64 after_window;
	u64 paused;
	u64 asked;

	CHECK_OK(neu_hold_start(&hold, &err), &err);
	sleep_ms(20);
	CHECK_EQ(neu_hold_stats(&hold).slices, 0);

	/*
	 * The filler thread compiles its kernel before it starts, which under
	 * load can outlast a short window.
	 */
	asked = fill(&hold);
	filled = neu_hold_stats(&hold);
	CHECK_GT(filled.slices, 0);
	CHECK_GT(filled.busy_seconds, 0.0);
	/*
	 * Once the window has closed and the queued slices finish, nothing new
	 * starts.
	 */
	while (now() < asked + 250000000)
		sleep_ms(1);
	after_window = settled(&hold);
	sleep_ms(60);
	CHECK_EQ(neu_hold_stats(&hold).slices, after_window);

	neu_hold_fill_for(&hold, 1.0);
	neu_hold_pause(&hold);
	paused = settled(&hold);
	sleep_ms(60);
	CHECK_EQ(neu_hold_stats(&hold).slices, paused);
	neu_hold_stop(&hold);
}
