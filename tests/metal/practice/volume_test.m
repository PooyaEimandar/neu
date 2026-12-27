/*
 * Phase 14: the sparse grid layout, the field file checks, the offline bake and
 * the learned environment against the spatial CNN.
 */
#include "neu/renderer/practice/volume.h"

#include "neu/base/half.h"
#include "neu/base/le.h"
#include "internals.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/memory/pyramid.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* The bytes of a line and of all of the RGB24 display. */
enum {
	LINE_BYTES = 3 * NEU_OUTPUT_WIDTH,
	RGB_BYTES = LINE_BYTES * NEU_OUTPUT_HEIGHT
};

/* Below the folder of trained models. */
static __printf(2, 3) void local_path(char out[NEU_PATH], const char *fmt, ...)
{
	struct neu_err err;
	char arena[NEU_PATH];
	char name[NEU_PATH];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* A folder there for what a test writes. */
static void local_folder(char out[NEU_PATH], const char *name)
{
	struct neu_err err;

	local_path(out, "%s", name);
	CHECK_OK(neu_create_dirs(out, &err), &err);
}

/* Write a file into such a folder. */
static __printf(3, 4) void write_output(const char *folder,
					struct neu_bytes data, const char *fmt,
					...)
{
	struct neu_err err;
	char path[NEU_PATH];
	char name[256];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_write_file(path, data.data, data.len, &err), &err);
}

/* The light model at the High tier, which the training sets were made with. */
static void load_high(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
}

/* The same with the arena's network. */
static void load_frontline(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_high(renderer);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
}

/* The same with the newest light field, which is not in use yet. */
static void load_field(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_frontline(renderer);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
}

/* A new round in which fighter 0 looks along @pose and @pitch. */
static void stand(struct neu_round *round, struct neu_pose pose, s32 pitch)
{
	neu_round_init(round);
	round->players[0].pose = pose;
	round->players[0].pitch = pitch;
}

/* What fighter 0 sees. NULL for @poses stands everybody still. */
static struct neu_team_view
view_of(const struct neu_round *round,
	const struct neu_fighter_motion poses[NEU_FIGHTERS])
{
	static const struct neu_fighter_motion still[NEU_FIGHTERS];

	return (struct neu_team_view){
		.round = round,
		.poses = poses ? poses : still,
	};
}

/* Draw one frame. Return the GPU's seconds. */
static double draw(struct neu_renderer *renderer,
		   const struct neu_team_view *view)
{
	struct neu_err err;
	double seconds;

	@autoreleasepool {
		CHECK_OK(neu_renderer_render_team_queued(
				 &seconds, renderer, view, NULL, NULL, &err),
			 &err);
	}
	return seconds;
}

/* A copy of what a renderer shows, RGB_BYTES bytes to free with free(). */
static u8 *__ownership_returns(malloc)
	copy_display(const struct neu_renderer *renderer)
{
	const struct neu_bytes rgb = neu_renderer_rgb24(renderer);

	CHECK_EQ(rgb.len, RGB_BYTES);
	return memcpy(neu_alloc(rgb.len), rgb.data, rgb.len);
}

/* The images of a chart: nine lamp states, two gate states or one. */
static u32 sheet_images(const float sheet[NEU_VOLUME_STRIDE])
{
	switch (sat_size(sheet[11])) {
	case 3:
		return 9;
	case 2:
		return 2;
	default:
		return 1;
	}
}

NEU_TEST(volume_layout)
{
	const size_t lattice = (4 + 3 * NEU_VOLUME_AXIS) * 4;
	struct neu_volume_layout layout __cleanup(
		neu_volume_layout_destroy) = {};
	struct neu_blob meta __cleanup(neu_blob_free) = {};
	const float *sheet;
	size_t end = 0;
	size_t area, i;

	neu_volume_layout_init(&layout);
	neu_volume_layout_metadata(&meta, &layout);
	pr_info("%zu samples, %zu lattice bytes, %zu sheets, %08x",
		layout.samples, layout.grid.len, layout.nr_sheets,
		neu_pyramid_checksum(neu_blob_bytes(&meta)));
	for (i = 0; i < layout.nr_sheets; i++) {
		sheet = layout.sheets[i];
		area = sat_size(sheet[4]) * sat_size(sheet[5]);
		CHECK_GT(area, 0);
		if (float_bits(sheet[6]) == layout.samples - 1) {
			CHECK_EQ(area, 1);
			continue;
		}
		CHECK_EQ(float_bits(sheet[6]), end);
		end += area * sheet_images(sheet);
	}
	CHECK_EQ(end + 1, layout.samples);
	CHECK_LT(layout.samples * 4, (size_t)64 * 1024 * 1024);
	for (i = lattice; i < layout.grid.len; i++)
		CHECK_LE((layout.grid.data[i] + (size_t)1) * 6,
			 layout.nr_sheets);
}

static void seal(u8 *file, size_t len)
{
	put_le_u32(neu_pyramid_checksum(neu_bytes(file + 16, len - 16)),
		   file + 12);
}

static bool accepted(const u8 *file, size_t len,
		     const struct neu_volume_layout *layout, u32 signature)
{
	struct neu_bytes body;

	return neu_volume_body(&body, neu_bytes(file, len), layout, signature,
			       NULL) == 0;
}

NEU_TEST(volume_rejects_damaged_or_incompatible_fields)
{
	const struct neu_volume_layout layout = { .samples = 2 };
	u8 file[16 + NEU_VOLUME_WEIGHTS + 8] = {};

	memcpy(file, neu_volume_tag.name, strlen(neu_volume_tag.name));
	put_le_u32(42, file + 8);
	seal(file, sizeof(file));
	CHECK(accepted(file, sizeof(file), &layout, 42));
	CHECK(!accepted(file, sizeof(file), &layout, 43));
	CHECK(!accepted(file, 7, &layout, 42));
	file[16 + NEU_VOLUME_WEIGHTS] ^= 1;
	CHECK(!accepted(file, sizeof(file), &layout, 42));
	file[17] = 0x7c;
	seal(file, sizeof(file));
	CHECK(!accepted(file, sizeof(file), &layout, 42));
}

struct view {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
};

static const struct view views[] = {
	{ "spawn", { 0, -19900, 52200 }, 0 },
	{ "open", { 0, -4700, 0 }, 0 },
	{ "closed", { 0, -4700, 0 }, 0 },
	{ "gallery", { 14000, 2520, 248000 }, -12800 },
	{ "bays", { 0, -7160, 0 }, -6000 },
	{ "pit", { 6320, -4180, 44000 }, 8100 },
	{ "lcd-far", { -17400, -6990, 90000 }, 0 },
	{ "lcd-angle", { -15100, -4700, 132000 }, 0 },
	{ "shop", { -13600, -7048, 90000 }, 0 },
	{ "lcd", { -13240, -6990, 90000 }, 0 },
	{ "case", { -2100, -4740, 0 }, -19500 },
	{ "service", { -6770, -4430, 0 }, 12000 },
	{ "ceiling", { 1700, 2700, 95000 }, 54200 },
	{ "ramp", { 14200, -13500, 0 }, 8500 },
	{ "floor", { 1700, -6110, 160000 }, -55000 },
};

/* The mean absolute difference of two images. */
static double image_error(const u8 *a, const u8 *b)
{
	u64 sum = 0;
	size_t i;

	for (i = 0; i < RGB_BYTES; i++)
		sum += abs_diff_u32(a[i], b[i]);
	return (double)sum / (double)RGB_BYTES;
}

/* The share of world pixels whose depth differs by over 10 cm, in percent. */
static float depth_error(struct neu_bytes now, const u8 *before)
{
	size_t wrong = 0;
	size_t i;
	float a, b;

	for (i = 0; i < now.len / 2; i++) {
		a = half_to_float(get_le_u16(now.data + 2 * i));
		b = half_to_float(get_le_u16(before + 2 * i));
		CHECK(a > 0.0F && a <= 60.0F);
		wrong += fabsf(a - b) > 0.1F;
	}
	return 100.0F * (float)wrong / (float)NEU_TRAINED_PIXELS;
}

/* Draw @view by the light grids, then by the light field, and compare. */
static void compare_view(struct neu_renderer *renderer, const char *folder,
			 const struct view *view)
{
	struct neu_team_view team;
	struct neu_round round;
	struct neu_bytes depth;
	struct neu_err err;
	double seconds, mae;
	float pct;

	stand(&round, view->pose, view->pitch);
	round.open = !neu_streq(view->name, "closed") &&
		     !neu_streq(view->name, "service");
	team = view_of(&round, NULL);
	CHECK_OK(neu_internals_use_light_field(renderer, &err), &err);
	draw(renderer, &team);
	depth = neu_internals_depth(renderer);

	u8 *reference __free(free) = copy_display(renderer);
	u8 *before __free(free) =
		memcpy(neu_alloc(depth.len), depth.data, depth.len);

	write_output(folder, neu_bytes(reference, RGB_BYTES), "spatial-%s.rgb",
		     view->name);
	CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
	seconds = draw(renderer, &team);
	write_output(folder, neu_renderer_rgb24(renderer), "world-%s.rgb",
		     view->name);
	mae = image_error(reference, neu_renderer_rgb24(renderer).data);
	pct = depth_error(neu_internals_depth(renderer), before);
	pr_err("%s: display MAE %.2f, >10cm depth disagreement %.2f%%, GPU %.2fms",
	       view->name, mae, (double)pct, seconds * 1000.0);
	if (!(pct < 2.5F))
		neu_test_fail(__FILE__, __LINE__,
			      "%s depth disagreement %.2f%%", view->name,
			      (double)pct);
	if (!(mae < 24.0))
		neu_test_fail(__FILE__, __LINE__, "%s display error %.2f",
			      view->name, mae);
}

NEU_TEST_IGNORED(volume_views)
{
	/* Requires Apple GPU and the local Frontline neural field */
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	char folder[NEU_PATH];
	char path[NEU_PATH];
	struct neu_err err;
	size_t i;

	local_folder(folder, "comparison/volume");
	load_field(&renderer);
	/* The same field again is already there. Another one is not. */
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(&renderer, path, &err), &err);
	local_path(path, "no-such-field/world.neuv");
	CHECK_NE(neu_renderer_prepare_volume(&renderer, path, &err), 0);
	for (i = 0; i < ARRAY_SIZE(views); i++)
		compare_view(&renderer, folder, &views[i]);
}
