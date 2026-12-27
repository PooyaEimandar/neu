#include "neu/scale/scale.h"

#include "neu/scale/governor.h"
#include "test.h"

#define GIB BIT_ULL(30)

static bool is_world(enum neu_tier tier, u16 width, u16 height)
{
	return neu_extent_equal(neu_scale_world(tier),
				(struct neu_extent){ width, height });
}

static bool has_ratio(struct neu_plan plan, u32 num, u32 den)
{
	return neu_ratio_equal(neu_plan_ratio(plan),
			       (struct neu_ratio){ num, den });
}

/* Whether a plan with these fields is valid. */
static bool valid(struct neu_extent world, bool full_frame,
		  enum neu_upscaler upscaler)
{
	return neu_scale_valid((struct neu_plan){
		.world = world,
		.full_frame = full_frame,
		.upscaler = upscaler,
	});
}

NEU_TEST(high_is_the_trained_resolution)
{
	CHECK(is_world(NEU_TIER_HIGH, 1280, 720));
	CHECK_EQ(neu_extent_pixels(neu_scale_world(NEU_TIER_LOW)) * 4,
		 neu_extent_pixels(neu_scale_world(NEU_TIER_HIGH)));
	/* Minimum is a whole 5x below the output, Low a whole 3x. */
	CHECK(is_world(NEU_TIER_MINIMUM, 384, 216));
	CHECK_EQ(neu_plan_factor(neu_scale_plan(NEU_TIER_MINIMUM)), 5);
	CHECK_EQ(neu_plan_factor(neu_scale_plan(NEU_TIER_LOW)), 3);
	/* High and Medium are a fraction below it. */
	CHECK(has_ratio(neu_scale_plan(NEU_TIER_HIGH), 3, 2));
	CHECK(has_ratio(neu_scale_plan(NEU_TIER_MEDIUM), 15, 8));
	CHECK(has_ratio(neu_scale_plan(NEU_TIER_LOW), 3, 1));
	CHECK(has_ratio(neu_plan_native, 1, 1));
}

NEU_TEST(plans_draw_the_whole_frame_small_on_the_low_tiers)
{
	static const enum neu_tier large[] = { NEU_TIER_MEDIUM, NEU_TIER_HIGH };
	static const enum neu_tier small[] = { NEU_TIER_MINIMUM, NEU_TIER_LOW };
	struct neu_plan p;
	u32 i;

	/* High and Medium keep meshes at the output and the platform scaler. */
	for (i = 0; i < ARRAY_SIZE(large); i++) {
		p = neu_scale_plan(large[i]);
		CHECK(!p.full_frame);
		CHECK_EQ(p.upscaler, NEU_UPSCALER_PLATFORM);
		CHECK(neu_extent_equal(neu_plan_frame(p), neu_output));
		CHECK(!neu_plan_weapon_layer(p));
		CHECK(neu_scale_valid(p));
	}
	for (i = 0; i < ARRAY_SIZE(small); i++) {
		p = neu_scale_plan(small[i]);
		CHECK(p.full_frame);
		CHECK_EQ(p.upscaler, NEU_UPSCALER_LEARNED);
		CHECK(neu_extent_equal(neu_plan_frame(p),
				       neu_scale_world(small[i])));
		/*
		 * The weapon alone draws at the output, over the upscaled
		 * frame.
		 */
		CHECK(neu_plan_weapon_layer(p));
		CHECK(neu_scale_valid(p));
	}
	CHECK(neu_scale_valid(neu_plan_native));
	CHECK(neu_extent_equal(neu_plan_frame(neu_plan_native), neu_output));
	CHECK(!neu_plan_weapon_layer(neu_plan_native));
	CHECK_EQ(neu_plan_factor(neu_plan_native), 1);
}

NEU_TEST(invalid_plans_are_refused)
{
	const struct neu_extent uneven = { 320, 180 };
	const struct neu_extent tall = { 640, 400 };
	const struct neu_extent large = { 2560, 1440 };

	/*
	 * The learned upscaler works on a full frame or on the world alone,
	 * below the output.
	 */
	CHECK(valid(neu_scale_world(NEU_TIER_HIGH), false,
		    NEU_UPSCALER_LEARNED));
	CHECK(valid(neu_scale_world(NEU_TIER_LOW), true, NEU_UPSCALER_LEARNED));
	CHECK(!valid(neu_output, true, NEU_UPSCALER_LEARNED));
	CHECK(!valid(neu_output, false, NEU_UPSCALER_LEARNED));
	CHECK(valid(neu_scale_world(NEU_TIER_MEDIUM), true,
		    NEU_UPSCALER_BILINEAR));
	/* Not whole tiles, not 16:9, or larger than the output. */
	CHECK(!valid(uneven, true, NEU_UPSCALER_BILINEAR));
	CHECK(!valid(tall, true, NEU_UPSCALER_BILINEAR));
	CHECK(!valid(large, true, NEU_UPSCALER_BILINEAR));
}

NEU_TEST(only_extents_the_shaders_can_use_are_valid)
{
	const struct neu_extent empty = { 0, 0 };
	struct neu_extent e;
	u32 accepted = 0;
	u32 wrong = 0;
	bool tiles;
	u32 w;
	u32 h;

	/*
	 * Whole 8 x 8 tiles at 16:9 are 128s x 72s. The world prelude and every
	 * dispatch need at least one tile, and the output is s = 15: a zero
	 * extent would divide by zero in the prelude.
	 */
	CHECK(!valid(empty, true, NEU_UPSCALER_BILINEAR));
	CHECK(!valid(empty, false, NEU_UPSCALER_PLATFORM));
	CHECK(!valid(empty, true, NEU_UPSCALER_LEARNED));
	for (w = 0; w <= NEU_OUTPUT_WIDTH + 128; w++) {
		for (h = 0; h <= NEU_OUTPUT_HEIGHT + 72; h++) {
			e = (struct neu_extent){ (u16)w, (u16)h };
			tiles = w >= 128 && w <= NEU_OUTPUT_WIDTH &&
				w % 128 == 0 && h == w / 128 * 72;
			wrong += valid(e, false, NEU_UPSCALER_BILINEAR) !=
				 tiles;
			wrong += valid(e, true, NEU_UPSCALER_BILINEAR) != tiles;
			accepted += tiles;
		}
	}
	CHECK_EQ(accepted, 15);
	CHECK_EQ(wrong, 0);
}

NEU_TEST(the_ladder_is_the_tiers)
{
	struct neu_governor governor;
	u32 i;

	for (i = 0; i < NEU_TIERS; i++)
		CHECK(neu_extent_equal(
			neu_scale_worlds[i],
			neu_scale_world(neu_scale_tier_of_rung(i))));
	CHECK_EQ(neu_scale_tier_of_rung(NEU_TIERS + 3), NEU_TIER_HIGH);
	/* The governor accepts it as is. */
	neu_governor_init(&governor, neu_scale_worlds, NEU_TIERS,
			  NEU_TIER_MEDIUM, 8.0F);
	CHECK_EQ(neu_scale_tier_of_rung(governor.rung), NEU_TIER_MEDIUM);
}

static enum neu_tier starting(u32 generation, u64 memory, bool low_power)
{
	const struct neu_device device = {
		.generation = generation,
		.memory = memory,
		.low_power = low_power,
	};

	return neu_scale_starting_tier(&device);
}

NEU_TEST(starting_tier_follows_generation_and_memory)
{
	const struct neu_device unknown = {};

	/* M2 Max class. */
	CHECK_EQ(starting(8, 48 * GIB, false), NEU_TIER_HIGH);
	/* A14 / M1 with 4 GiB to spare. */
	CHECK_EQ(starting(7, 4 * GIB, false), NEU_TIER_HIGH);
	/* Older or smaller. */
	CHECK_EQ(starting(6, 6 * GIB, false), NEU_TIER_MEDIUM);
	CHECK_EQ(starting(9, 3 * GIB, false), NEU_TIER_MEDIUM);
	/* Browser with a small limit, or integrated. */
	CHECK_EQ(starting(9, 1 * GIB, false), NEU_TIER_LOW);
	CHECK_EQ(starting(9, 16 * GIB, true), NEU_TIER_LOW);
	/* Embedded: under a gibibyte, or nothing reported. */
	CHECK_EQ(starting(9, GIB / 2, false), NEU_TIER_MINIMUM);
	CHECK_EQ(neu_scale_starting_tier(&unknown), NEU_TIER_MINIMUM);
}
