/*
 * Quality scaling, so one renderer serves embedded and browser GPUs as well as
 * desktop ones. A device picks its starting tier at load; the frame-time
 * governor (governor.h) then steps a ladder of render extents at run time.
 */
#ifndef NEU_SCALE_SCALE_H
#define NEU_SCALE_SCALE_H

#include "neu/base/kernel.h"

/* A render-target size in pixels. */
struct neu_extent {
	u16 width;
	u16 height;
};

static inline u32 neu_extent_pixels(struct neu_extent extent)
{
	return (u32)extent.width * extent.height;
}

static inline bool neu_extent_equal(struct neu_extent a, struct neu_extent b)
{
	return a.width == b.width && a.height == b.height;
}

/* The presented image. Every tier ends at this size. */
enum { NEU_OUTPUT_WIDTH = 1920, NEU_OUTPUT_HEIGHT = 1080 };
static const struct neu_extent neu_output = { NEU_OUTPUT_WIDTH,
					      NEU_OUTPUT_HEIGHT };

/*
 * Output pixels per rendered pixel along each axis, as a reduced fraction:
 * 3 / 1 on Low, 3 / 2 on High. NEU_RATIO_INIT is no ratio at all.
 */
struct neu_ratio {
	u32 num;
	u32 den;
};

#define NEU_RATIO_INIT { .num = 0, .den = 1 }

static inline float neu_ratio_value(struct neu_ratio ratio)
{
	return (float)ratio.num / (float)ratio.den;
}

static inline bool neu_ratio_equal(struct neu_ratio a, struct neu_ratio b)
{
	return a.num == b.num && a.den == b.den;
}

/* Render tiers, from least to most GPU work. */
enum neu_tier : u8 {
	NEU_TIER_MINIMUM,
	NEU_TIER_LOW,
	NEU_TIER_MEDIUM,
	NEU_TIER_HIGH
};

enum { NEU_TIERS = 4 };

/*
 * World (network input) extent of each tier, cheapest first: X(tier, width,
 * height). High is the size the networks were trained at. Every tier keeps
 * 16:9, whole 8x8 tiles, and a pixel count that divides into the kernels'
 * 128-pixel dispatch groups. Below 640 x 360 that leaves 512 x 288, 384 x 216
 * and 256 x 144; Minimum takes 384 x 216, a whole 5x below the output.
 */
#define NEU_TIER_LIST(X)     \
	X(MINIMUM, 384, 216) \
	X(LOW, 640, 360)     \
	X(MEDIUM, 1024, 576) \
	X(HIGH, 1280, 720)

/*
 * The same by tier. This is also the governor's ladder, whose rung i is the
 * tier with that index.
 */
static const struct neu_extent neu_scale_worlds[NEU_TIERS] = {
#define NEU_TIER_WORLD(tier, width, height) \
	[NEU_TIER_##tier] = { width, height },
	NEU_TIER_LIST(NEU_TIER_WORLD)
#undef NEU_TIER_WORLD
};

static inline struct neu_extent neu_scale_world(enum neu_tier tier)
{
	return neu_scale_worlds[tier];
}

static inline enum neu_tier neu_scale_tier_of_rung(u32 rung)
{
	return rung < NEU_TIERS ? (enum neu_tier)rung : NEU_TIER_HIGH;
}

/* How a frame reaches the output. */
enum neu_upscaler : u8 {
	/* Bilinear filtering. Portable and free of history. */
	NEU_UPSCALER_BILINEAR,
	/*
	 * The platform's spatial scaler: MetalFX on Apple. Backends without one
	 * use bilinear filtering.
	 */
	NEU_UPSCALER_PLATFORM,
	/*
	 * The learned temporal upscaler and antialiaser, in
	 * neu/renderer/upscale.h. Weights are trained for one ratio of the
	 * output to the world extent.
	 */
	NEU_UPSCALER_LEARNED
};

/*
 * What a renderer draws at which size, and how it reaches the output. Get one
 * from neu_scale_plan(), or start from NEU_PLAN_INIT.
 */
struct neu_plan {
	struct neu_extent world;
	/*
	 * Draw the world, robots, debris and effects at the world extent and
	 * upscale once at the end; the weapon then draws over the result at the
	 * output size (neu_plan_weapon_layer()). When false, only the world
	 * pass is upscaled and the rest draws at the output size, over it.
	 */
	bool full_frame;
	enum neu_upscaler upscaler;
};

#define NEU_PLAN_INIT { .upscaler = NEU_UPSCALER_PLATFORM }

static inline bool neu_plan_equal(struct neu_plan a, struct neu_plan b)
{
	return neu_extent_equal(a.world, b.world) &&
	       a.full_frame == b.full_frame && a.upscaler == b.upscaler;
}

/*
 * Where the robots, debris, effects and the composite draw: the output size, or
 * the world extent for a full frame.
 */
static inline struct neu_extent neu_plan_frame(struct neu_plan plan)
{
	return plan.full_frame ? plan.world : neu_output;
}

/*
 * Whether the first-person weapon draws in a layer of its own at the output
 * size, over the upscaled frame: a full frame smaller than the output.
 * Otherwise it draws with the other meshes, which are at the output size
 * already. Either way the weapon is drawn at the output size.
 */
static inline bool neu_plan_weapon_layer(struct neu_plan plan)
{
	return plan.full_frame && !neu_extent_equal(plan.world, neu_output);
}

/*
 * The whole number of output pixels per frame pixel along each axis, or 0 when
 * the output is not a whole multiple of the frame.
 */
static inline u32 neu_plan_factor(struct neu_plan plan)
{
	const struct neu_extent frame = neu_plan_frame(plan);

	if (frame.width == 0 || frame.height == 0 ||
	    NEU_OUTPUT_WIDTH % frame.width != 0 ||
	    NEU_OUTPUT_HEIGHT % frame.height != 0 ||
	    NEU_OUTPUT_WIDTH / frame.width != NEU_OUTPUT_HEIGHT / frame.height)
		return 0;
	return NEU_OUTPUT_WIDTH / frame.width;
}

/* The output over the world extent. */
static inline struct neu_ratio neu_plan_ratio(struct neu_plan plan)
{
	u32 a = NEU_OUTPUT_WIDTH;
	u32 b = plan.world.width;
	u32 rest;

	while (b != 0) {
		rest = a % b;
		a = b;
		b = rest;
	}
	return (struct neu_ratio){ .num = NEU_OUTPUT_WIDTH / a,
				   .den = plan.world.width / a };
}

/*
 * Whether the chain of neu/renderer/upscale.h finishes the frame: a full frame,
 * or the learned upscaler on the world alone.
 */
static inline bool neu_plan_chained(struct neu_plan plan)
{
	return plan.full_frame || plan.upscaler == NEU_UPSCALER_LEARNED;
}

/*
 * A plan that draws the whole frame at the output size with nothing to upscale:
 * the native reference that upscalers are measured against.
 */
static const struct neu_plan neu_plan_native = {
	.world = { NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT },
	.full_frame = true,
	.upscaler = NEU_UPSCALER_BILINEAR,
};

/*
 * The default plan of each tier. High and Medium upscale the world alone and
 * draw meshes at the output size; Low and Minimum draw the frame small, let the
 * learned upscaler rebuild the output and draw the weapon over it at full size
 * (docs/scaling.md has the numbers).
 */
struct neu_plan neu_scale_plan(enum neu_tier tier);

/*
 * Whether renderers can draw @plan: a world extent that keeps the tier rules,
 * at most the output size, and an upscaler that fits it.
 */
bool neu_scale_valid(struct neu_plan plan);

/* What a platform reports about its GPU: enough to choose a starting tier. */
struct neu_device {
	/*
	 * Feature generation. On Metal this is the highest Apple GPU family the
	 * device supports (7 is A14 and M1); other backends map their own
	 * capability classes onto the same scale.
	 */
	u32 generation;
	/* Memory the GPU can use without paging, in bytes. */
	u64 memory;
	/* Integrated or battery-first GPUs. */
	bool low_power;
};

/*
 * The tier to load first. The governor corrects a wrong guess within a second
 * of play, so this only has to avoid starting far off.
 */
enum neu_tier neu_scale_starting_tier(const struct neu_device *device);

#endif /* NEU_SCALE_SCALE_H */
