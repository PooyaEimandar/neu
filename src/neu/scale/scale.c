#include "neu/scale/scale.h"

#define GIB BIT_ULL(30)

/*
 * What the kernels need of a world extent: 16:9, whole 8x8 tiles, and a pixel
 * count that divides into dispatch groups of 128. At least one tile, because
 * the world prelude divides by the extent.
 */
#define FITS_KERNELS(width, height)                              \
	((width) > 0 && (width) % 8 == 0 && (height) % 8 == 0 && \
	 (width) * (height) % 128 == 0 && (width) * 9 == (height) * 16)

/* Every tier fits, and has more pixels than the one below it. */
#define CHECK_TIER(tier, width, height)                      \
	static_assert(FITS_KERNELS(width, height),           \
		      #tier " must be 16:9 in whole tiles"); \
	enum { PIXELS_##tier = (width) * (height) };
NEU_TIER_LIST(CHECK_TIER)
#undef CHECK_TIER

static_assert(PIXELS_MINIMUM < PIXELS_LOW && PIXELS_LOW < PIXELS_MEDIUM &&
		      PIXELS_MEDIUM < PIXELS_HIGH,
	      "the governor needs tiers of strictly increasing size");
static_assert(FITS_KERNELS(NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT) &&
		      PIXELS_HIGH < NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT,
	      "every tier is smaller than the output");

struct neu_plan neu_scale_plan(enum neu_tier tier)
{
	/*
	 * The learned upscaler is steadier than the platform's on High and
	 * Medium too, but takes slightly longer there.
	 */
	const bool small = tier < NEU_TIER_MEDIUM;

	return (struct neu_plan){
		.world = neu_scale_world(tier),
		.full_frame = small,
		.upscaler = small ? NEU_UPSCALER_LEARNED :
				    NEU_UPSCALER_PLATFORM,
	};
}

bool neu_scale_valid(struct neu_plan plan)
{
	const u32 width = plan.world.width;
	const u32 height = plan.world.height;

	if (!FITS_KERNELS(width, height) || width > NEU_OUTPUT_WIDTH ||
	    height > NEU_OUTPUT_HEIGHT)
		return false;
	/* The learned upscaler has something to do only below the output. */
	return plan.upscaler != NEU_UPSCALER_LEARNED ||
	       !neu_extent_equal(plan.world, neu_output);
}

enum neu_tier neu_scale_starting_tier(const struct neu_device *device)
{
	if (device->memory < GIB)
		return NEU_TIER_MINIMUM;
	if (device->low_power || device->memory < 2 * GIB)
		return NEU_TIER_LOW;
	if (device->generation >= 7 && device->memory >= 4 * GIB)
		return NEU_TIER_HIGH;
	return NEU_TIER_MEDIUM;
}
