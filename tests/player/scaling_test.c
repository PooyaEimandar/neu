/*
 * The player's scale flags and the tier switch that loads off the frame loop.
 */
#include <time.h>

#include "args.h"
#include "arena.h"
#include "neu/base/file.h"
#include "neu/renderer/practice.h"
#include "neu/scale/governor.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "scaling.h"
#include "test.h"

/* Wait for the load as the frame loop does. */
static int wait_for_tier(struct neu_renderer *renderer,
			 struct player_tier_switch *tiers, long ms,
			 struct neu_err *err)
{
	const struct timespec pause = { .tv_nsec = ms * 1000000L };
	int ret = 0;
	int i;

	for (i = 0; i < 1200 && !ret; i++) {
		ret = player_tier_switch_take(renderer, tiers, err);
		if (!ret)
			nanosleep(&pause, NULL);
	}
	return ret;
}

NEU_TEST(tier_and_upscaler_names_round_trip)
{
	enum neu_upscaler upscaler;
	enum neu_tier tier;
	u32 i;

	for (i = 0; i < NEU_TIERS; i++) {
		CHECK(player_parse_tier(&tier,
					player_tier_name((enum neu_tier)i)) &&
		      tier == i);
	}
	CHECK(!player_parse_tier(&tier, "ultra"));
	CHECK(player_parse_upscaler(&upscaler, "learned") &&
	      upscaler == NEU_UPSCALER_LEARNED);
	CHECK(!player_parse_upscaler(&upscaler, "fsr"));
}

NEU_TEST(a_frame_budget_is_checked_as_the_number_that_is_used)
{
	static const char *const refused[] = {
		"0", "-1",  "1e-50", "1000.5", "1e300", "inf",	 "nan",
		"",  "8ms", "\r8",   "\v8",    "\f8",	"-1e300"
	};
	float ms;
	size_t i;

	CHECK(player_parse_budget(&ms, "13.5") && ms == 13.5F);
	CHECK(player_parse_budget(&ms, "1000") && ms == 1000.0F);
	for (i = 0; i < ARRAY_SIZE(refused); i++)
		CHECK(!player_parse_budget(&ms, refused[i]));
}

NEU_TEST(an_explicit_upscaler_changes_only_the_upscaler)
{
	static const enum neu_upscaler upscalers[] = { NEU_UPSCALER_BILINEAR,
						       NEU_UPSCALER_PLATFORM,
						       NEU_UPSCALER_LEARNED };
	struct player_scaling s = PLAYER_SCALING_INIT;
	struct neu_plan expected;
	size_t i;
	u32 k;

	s.has_upscaler = true;
	for (i = 0; i < ARRAY_SIZE(upscalers); i++) {
		s.upscaler = upscalers[i];
		for (k = 0; k < NEU_TIERS; k++) {
			const enum neu_tier tier = (enum neu_tier)k;

			expected = (struct neu_plan){
				.world = neu_scale_world(tier),
				.full_frame = neu_scale_plan(tier).full_frame,
				.upscaler = upscalers[i],
			};
			CHECK(neu_plan_equal(player_scaling_plan(&s, tier),
					     expected));
			CHECK(neu_scale_valid(expected));
		}
	}
}

NEU_TEST(fixed_resolution_excludes_tier_switches)
{
	static char *flags[] = { "player", "--fixed-resolution", "--governor" };
	struct player_scaling s;
	struct neu_err err;

	player_args_init(ARRAY_SIZE(flags) - 1, flags);
	CHECK_OK(player_scaling_from_args(&s, &err), &err);
	CHECK(s.fixed && !s.governor);
	player_args_init(ARRAY_SIZE(flags), flags);
	CHECK_EQ(player_scaling_from_args(&s, &err), -EINVAL);
	player_args_init(0, NULL);
}

NEU_TEST(the_governor_needs_a_second_thread)
{
	static char *flags[] = { "player", "--tier", "low", "--governor" };
	struct player_scaling s;
	struct neu_err err;
	int ret;

	player_args_init(ARRAY_SIZE(flags) - 1, flags);
	CHECK_OK(player_scaling_from_args(&s, &err), &err);
	CHECK(s.tier == NEU_TIER_LOW && !s.governor);
	player_args_init(ARRAY_SIZE(flags), flags);
	ret = player_scaling_from_args(&s, &err);
	if (NEU_HAS_SECOND_THREAD) {
		CHECK_OK(ret, &err);
		CHECK(s.governor);
	} else {
		CHECK_EQ(ret, -EOPNOTSUPP);
		CHECK(strstr(err.msg, "--governor"));
	}
	player_args_init(0, NULL);
}

NEU_TEST(frames_of_the_old_tier_do_not_count_while_the_next_one_loads)
{
	struct player_scaling s = PLAYER_SCALING_INIT;
	struct player_tier_switch tiers __cleanup(
		player_tier_switch_destroy) = {};
	static struct neu_renderer next;
	struct neu_err err;
	u32 i;

	/*
	 * 10 ms at High against an 8 ms budget fits Medium. Nothing loads from
	 * this folder, so the test needs no GPU, and the failed load stays in
	 * place until it is taken.
	 */
	s.budget_ms = 8.0F;
	CHECK_OK(player_tier_switch_init(&tiers, &s, "no-such-folder", false,
					 false, &err),
		 &err);
	for (i = 0; i < NEU_GOVERNOR_WINDOW; i++)
		player_tier_switch_record(&tiers, 10.0F, PLAYER_SHADING);
	CHECK_EQ(player_tier_switch_tier(&tiers), NEU_TIER_HIGH);
	CHECK_EQ(player_tier_switch_target(&tiers), NEU_TIER_MEDIUM);
	/*
	 * The High renderer keeps drawing while Medium loads. Its frames say
	 * nothing about Medium.
	 */
	for (i = 0; i < 4 * NEU_GOVERNOR_WINDOW; i++)
		player_tier_switch_record(&tiers, 10.0F, PLAYER_SHADING);
	CHECK_EQ(player_tier_switch_target(&tiers), NEU_TIER_MEDIUM);
	CHECK_LT(wait_for_tier(&next, &tiers, 5, &err), 0);
	/* A failed load leaves the governor on the tier still drawing. */
	CHECK_EQ(player_tier_switch_tier(&tiers), NEU_TIER_HIGH);
	CHECK_EQ(player_tier_switch_target(&tiers), NEU_TIER_HIGH);
}

/*
 * An over-budget High run: the governor steps down, the worker thread loads the
 * lower tier while frames go on, and the frame loop takes it over.
 */
NEU_TEST_IGNORED(tier_switch_loads_the_next_tier_off_the_frame_loop)
{
	struct player_scaling s = PLAYER_SCALING_INIT;
	struct player_tier_switch tiers __cleanup(
		player_tier_switch_destroy) = {};
	static struct neu_renderer next;
	static struct neu_arena game;
	char dir[NEU_PATH];
	struct neu_err err;
	double seconds;
	int taken;
	u32 i;

	if (!NEU_HAS_SECOND_THREAD)
		return;
	s.budget_ms = 1.0F;
	CHECK_OK(neu_path_join(dir, neu_test_local_dir(), "arena", &err), &err);
	CHECK_OK(player_tier_switch_init(&tiers, &s, dir, true, false, &err),
		 &err);
	for (i = 0; i < 4 * NEU_GOVERNOR_WINDOW; i++)
		player_tier_switch_record(&tiers, 6.0F, PLAYER_RADIANCE);
	taken = wait_for_tier(&next, &tiers, 50, &err);
	CHECK_EQ(taken, 1);
	if (taken == 1) {
		CHECK_LT(player_tier_switch_tier(&tiers), NEU_TIER_HIGH);
		CHECK(neu_plan_equal(
			next.plan,
			player_scaling_plan(&s,
					    player_tier_switch_tier(&tiers))));
		neu_arena_battle(&game);
		CHECK_OK(neu_renderer_render(&seconds, &next, &game, 0.0F,
					     &err),
			 &err);
		neu_renderer_destroy(&next);
	}
}

NEU_TEST(live_raster_tracks_pressure_only_during_capped_play)
{
	struct player_scaling flags = PLAYER_SCALING_INIT;
	struct player_raster raster;
	struct player_session *s __free(free) = neu_zalloc(sizeof(*s));
	struct neu_extent size = {};
	double now = 1;

	flags.tier = NEU_TIER_LOW;
	s->playing = true;
	player_raster_init(&raster, &flags);
	for (u32 i = 0; i < 65; i++) {
		now += 1.0 / 60;
		size = player_raster_frame(&raster, s, now, i == 1 ? 70 : 5,
					   true);
	}
	CHECK_EQ(size.width, 640);
	for (u32 i = 0; i < 16; i++) {
		now += 1.0 / 60;
		size = player_raster_frame(&raster, s, now, 16, true);
	}
	CHECK_EQ(size.width, 512);
	CHECK_EQ(size.height, 288);
	for (u32 i = 0; i < 64; i++) {
		now += 1.0 / 60;
		size = player_raster_frame(&raster, s, now, 4, true);
	}
	CHECK_EQ(size.width, 640);
	for (u32 i = 0; i < 16; i++) {
		now += 1.0 / 60;
		size = player_raster_frame(&raster, s, now, 40, true);
	}
	CHECK_EQ(size.width, 384);
	s->layer = 1;
	CHECK_EQ(player_raster_frame(&raster, s, now + .01, 40, true).width,
		 640);
	s->layer = 0;
	s->pacing.rate = PLAYER_RATE_30;
	for (u32 i = 0; i < 40; i++) {
		now += 1.0 / 30;
		size = player_raster_frame(&raster, s, now, 20, true);
	}
	CHECK_EQ(size.width, 640);
}

NEU_TEST(live_raster_distinguishes_absent_and_pending_timestamps)
{
	struct player_scaling flags = PLAYER_SCALING_INIT;
	struct player_raster raster;
	struct player_session *s __free(free) = neu_zalloc(sizeof(*s));
	struct neu_extent size = {};
	double now = 1;

	flags.tier = NEU_TIER_LOW;
	s->playing = true;
	player_raster_init(&raster, &flags);
	for (u32 i = 0; i < 40; i++)
		size = player_raster_frame(&raster, s, now += .033, 0, true);
	CHECK_EQ(size.width, 640);
	for (u32 i = 0; i < 32; i++)
		size = player_raster_frame(&raster, s, now += .033, 0, false);
	CHECK_EQ(size.width, 384);
	for (u32 i = 0; i < 320; i++)
		size = player_raster_frame(&raster, s, now += .0167, 0, false);
	CHECK_EQ(size.width, 512);
	flags.fixed = true;
	player_raster_init(&raster, &flags);
	for (u32 i = 0; i < 40; i++)
		size = player_raster_frame(&raster, s, now += .033, 100, true);
	CHECK_EQ(size.width, 640);
}
