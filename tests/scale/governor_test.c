#include "neu/scale/governor.h"

#include "test.h"

#define BUDGET 8.0F

/*
 * The three tiers with two content steps each below the top: 62.5% to 100% of
 * each tier's width, as an upscaler's input region would use them.
 */
static const struct neu_extent ladder[5] = {
	{ 640, 360 }, { 768, 432 }, { 1024, 576 }, { 1152, 648 }, { 1280, 720 },
};

static void start_at(struct neu_governor *governor, u32 rung)
{
	neu_governor_init(governor, ladder, ARRAY_SIZE(ladder), rung, BUDGET);
}

/* Feed whole windows of the same time. */
static u32 feed(struct neu_governor *governor, float ms, u32 windows)
{
	u32 i;

	for (i = 0; i < windows * NEU_GOVERNOR_WINDOW; i++)
		neu_governor_record(governor, ms);
	return governor->rung;
}

/* One window with @slow frames of 40 ms among frames of 5 ms. */
static u32 hitch(struct neu_governor *governor, u32 slow)
{
	u32 i;

	for (i = 0; i < NEU_GOVERNOR_WINDOW; i++)
		neu_governor_record(governor, i < slow ? 40.0F : 5.0F);
	return governor->rung;
}

/*
 * A renderer whose GPU time is a fixed part plus a per-pixel part, with
 * deterministic noise of up to +-10%.
 */
struct load {
	float fixed_ms;
	float per_megapixel_ms;
	u32 state;
};

static float load_at(struct load *load, struct neu_extent e)
{
	const float pixels = (float)neu_extent_pixels(e);
	float noise;

	load->state = load->state * 1664525U + 1013904223U;
	noise = (float)(load->state >> 8) / (float)(1U << 24) * 0.2F - 0.1F;
	return (load->fixed_ms + load->per_megapixel_ms * pixels / 1.0e6F) *
	       (1.0F + noise);
}

NEU_TEST(stays_on_the_top_rung_while_it_fits)
{
	struct neu_governor governor;

	start_at(&governor, 4);
	CHECK_EQ(feed(&governor, 5.0F, 100), 4);
	CHECK(neu_extent_equal(neu_governor_extent(&governor),
			       (struct neu_extent){ 1280, 720 }));
}

NEU_TEST(an_overload_drops_straight_to_the_rung_that_fits)
{
	struct neu_governor governor;

	start_at(&governor, 4);
	/*
	 * 16 ms at 1280x720 predicts 10.2 ms at 1024x576 and 5.8 ms at 768x432,
	 * the largest rung that fits in 0.85 * 8 ms.
	 */
	CHECK_EQ(feed(&governor, 16.0F, 1), 1);
}

NEU_TEST(decides_only_on_whole_windows)
{
	struct neu_governor governor;
	u32 i;

	start_at(&governor, 4);
	for (i = 0; i + 1 < NEU_GOVERNOR_WINDOW; i++)
		CHECK_EQ(neu_governor_record(&governor, 30.0F), 4);
	CHECK_LT(neu_governor_record(&governor, 30.0F), 4);
}

NEU_TEST(one_hitch_a_window_is_ignored)
{
	struct neu_governor governor;
	u32 window;
	u32 i;

	start_at(&governor, 4);
	for (window = 0; window < 50; window++) {
		neu_governor_record(&governor, 40.0F);
		for (i = 1; i < NEU_GOVERNOR_WINDOW; i++)
			neu_governor_record(&governor, 5.0F);
	}
	CHECK_EQ(governor.rung, 4);
}

NEU_TEST(a_window_with_a_few_slow_frames_is_a_hitch)
{
	struct neu_governor governor;
	u32 i;

	start_at(&governor, 4);
	for (i = 0; i < 20; i++) {
		/* Two such windows, then a clean one. */
		CHECK_EQ(hitch(&governor, 2), 4);
		CHECK_EQ(hitch(&governor, 7), 4);
		CHECK_EQ(hitch(&governor, 0), 4);
	}
}

NEU_TEST(slow_frames_that_keep_coming_take_one_rung_at_a_time)
{
	struct neu_governor governor;
	u32 rung;
	u32 i;

	start_at(&governor, 4);
	for (rung = 4; rung > 0; rung--) {
		for (i = 0; i + 1 < NEU_GOVERNOR_STRAIN; i++)
			CHECK_EQ(hitch(&governor, 2), rung);
		CHECK_EQ(hitch(&governor, 2), rung - 1);
	}
	CHECK_EQ(hitch(&governor, 2), 0);
}

NEU_TEST(hitches_do_not_deepen_a_real_overload)
{
	struct neu_governor governor;
	u32 i;

	start_at(&governor, 4);
	/*
	 * 9 ms at 1280x720 needs only 1024x576 to fit 0.85 * 8 ms. The two
	 * slowest frames alone would ask for the lowest rung.
	 */
	for (i = 0; i < NEU_GOVERNOR_WINDOW; i++)
		neu_governor_record(&governor, i < 2 ? 60.0F : 9.0F);
	CHECK_EQ(governor.rung, 2);
}

NEU_TEST(restart_forgets_the_strain)
{
	struct neu_governor governor;
	u32 i;
	u32 n;

	start_at(&governor, 4);
	for (i = 0; i < 10; i++) {
		for (n = 0; n + 1 < NEU_GOVERNOR_STRAIN; n++)
			CHECK_EQ(hitch(&governor, 3), 4);
		neu_governor_restart(&governor);
	}
}

NEU_TEST(steps_up_one_rung_after_calm_windows)
{
	struct neu_governor governor;

	start_at(&governor, 0);
	/* 2 ms at 640x360 predicts 2.9 ms at 768x432: a fit. */
	CHECK_EQ(feed(&governor, 2.0F, NEU_GOVERNOR_CALM - 1), 0);
	CHECK_EQ(feed(&governor, 2.0F, 1), 1);
	/* The calm count starts again on the new rung. */
	CHECK_EQ(feed(&governor, 2.0F, NEU_GOVERNOR_CALM - 1), 1);
	CHECK_EQ(feed(&governor, 2.0F, 1), 2);
}

NEU_TEST(a_busy_window_resets_the_calm_count)
{
	struct neu_governor governor;

	start_at(&governor, 0);
	feed(&governor, 2.0F, NEU_GOVERNOR_CALM - 1);
	/*
	 * 6 ms fits the budget but predicts 8.6 ms one rung up: no step, and
	 * the count starts over.
	 */
	feed(&governor, 6.0F, 1);
	CHECK_EQ(feed(&governor, 2.0F, NEU_GOVERNOR_CALM - 1), 0);
	CHECK_EQ(feed(&governor, 2.0F, 1), 1);
}

NEU_TEST(holds_the_rung_just_below_the_budget)
{
	struct neu_governor governor;

	/*
	 * 7 ms at 1024x576 fits; 1152x648 would predict 8.9 ms. Neither
	 * direction moves.
	 */
	start_at(&governor, 2);
	CHECK_EQ(feed(&governor, 7.0F, 200), 2);
}

NEU_TEST(ignores_missing_timings)
{
	struct neu_governor governor;
	u32 i;

	start_at(&governor, 4);
	for (i = 0; i < 10 * NEU_GOVERNOR_WINDOW; i++) {
		neu_governor_record(&governor, NAN);
		neu_governor_record(&governor, INFINITY);
		neu_governor_record(&governor, -1.0F);
	}
	CHECK_EQ(governor.rung, 4);
	CHECK_EQ(feed(&governor, 5.0F, 10), 4);
}

NEU_TEST(restart_forgets_a_partial_window)
{
	struct neu_governor governor;
	u32 i;

	start_at(&governor, 4);
	for (i = 0; i + 1 < NEU_GOVERNOR_WINDOW; i++)
		neu_governor_record(&governor, 30.0F);
	neu_governor_restart(&governor);
	CHECK_EQ(neu_governor_record(&governor, 30.0F), 4);
	CHECK_EQ(feed(&governor, 5.0F, 10), 4);
}

NEU_TEST(a_new_budget_moves_the_rung)
{
	struct neu_governor governor;

	start_at(&governor, 4);
	CHECK_EQ(feed(&governor, 7.0F, 10), 4);
	/* From 120 Hz to a stricter budget: 7 ms no longer fits 5 ms. */
	neu_governor_set_budget(&governor, 5.0F);
	CHECK_LT(feed(&governor, 7.0F, 1), 4);
}

/* Play 20000 frames of @load, and check that the rung settles. */
static void check_settles(struct load load)
{
	const float at_least =
		(load.fixed_ms + load.per_megapixel_ms * 0.2304F) * 1.1F;
	struct neu_governor governor;
	u32 changes = 0;
	u32 over = 0;
	u32 previous;
	u32 frame;
	float ms;

	start_at(&governor, 4);
	previous = governor.rung;
	for (frame = 0; frame < 20000; frame++) {
		ms = load_at(&load, neu_governor_extent(&governor));
		neu_governor_record(&governor, ms);
		changes += governor.rung != previous;
		previous = governor.rung;
		over += frame >= 2000 && ms > BUDGET;
	}
	/*
	 * Settled: at most a handful of moves, and once settled, frames over
	 * the budget only when even the bottom rung cannot fit.
	 */
	CHECK_LE(changes, 4);
	if (at_least <= BUDGET)
		CHECK_EQ(over, 0);
}

NEU_TEST(settles_under_a_noisy_load_without_oscillating)
{
	static const float per_megapixel_ms[] = { 2.0F, 6.0F, 9.0F, 14.0F,
						  30.0F };
	u32 i;

	for (i = 0; i < ARRAY_SIZE(per_megapixel_ms); i++)
		check_settles((struct load){ 1.0F, per_megapixel_ms[i],
					     0x9e3779b9U });
}

NEU_TEST(world_rasters_fit_every_tier_and_mirror_tile)
{
	struct neu_governor g;

	for (u32 i = 0; i < NEU_TIERS; i++) {
		const struct neu_extent top = neu_scale_worlds[i];
		neu_governor_world(&g, top, BUDGET);
		CHECK(neu_extent_equal(top, neu_governor_extent(&g)));
		for (u32 j = 0; j < g.n_rungs; j++) {
			struct neu_extent size = g.ladder[j];
			CHECK_GE(size.width, 384);
			CHECK_GE(size.width * 2, top.width);
			CHECK_EQ(size.width * 9, size.height * 16);
			CHECK_EQ(size.width % 16, 0);
			CHECK_EQ(size.height % 8, 0);
		}
	}
}
