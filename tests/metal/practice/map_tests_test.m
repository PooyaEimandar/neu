/*
 * The Phase 13 network's model file, how a renderer loads it, and its Frontline
 * output against the path-traced teacher.
 */
#import <objc/runtime.h>
#include <unistd.h>

#include "internals.h"
#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* The header of a model file and its half floats. */
enum { MODEL_BYTES = 8 + NEU_PRACTICE_MAP_HALFS * 2 };

static_assert(MODEL_BYTES == 2464, "the network has a fixed shape");

/* Write the FNV-1a hash of what follows the header. */
static void seal(u8 *file, size_t len)
{
	u32 hash = 2166136261U;
	size_t i;

	for (i = 8; i < len; i++)
		hash = (hash ^ file[i]) * 16777619U;
	put_le_u32(hash, file + 4);
}

static bool accepted(const u8 *file, size_t len)
{
	struct neu_bytes out;

	return neu_practice_frontline_payload(&out, neu_bytes(file, len),
					      NULL) == 0;
}

NEU_TEST(map_requires_correct_shape_checksum_and_finite_fp16)
{
	u8 file[MODEL_BYTES] = {};

	memcpy(file, "NEUM", 4);
	seal(file, sizeof(file));
	CHECK(accepted(file, sizeof(file)));
	memcpy(file, "NFF1", 4);
	CHECK(!accepted(file, sizeof(file)));
	memcpy(file, "NEUM", 4);
	CHECK(!accepted(file, 4686));
	file[0] = 'X';
	CHECK(!accepted(file, sizeof(file)));
	file[0] = 'N';
	file[9] = 0x7e;
	CHECK(!accepted(file, sizeof(file)));
	seal(file, sizeof(file));
	CHECK(!accepted(file, sizeof(file)));
}

/* The half floats of a light model, which has another shape. */
enum { LIGHT_HALFS = 17 * 32 + 33 * 32 + 33 * 4 };

/* A model file of @halfs times the half float @value. */
static void write_model(const char *path, const char *tag, size_t halfs,
			u16 value)
{
	const size_t len = 8 + 2 * halfs;
	u8 *file __free(free) = neu_zalloc(len);
	struct neu_err err;
	size_t i;

	memcpy(file, tag, 4);
	for (i = 8; i < len; i += 2)
		put_le_u16(value, file + i);
	seal(file, len);
	CHECK_OK(neu_write_file(path, file, len, &err), &err);
}

/* A device that is out of memory once, after @spare more buffers. */
static size_t spare;
static id (*new_buffer)(id device, SEL name, NSUInteger len,
			MTLResourceOptions options);

static id new_buffer_or_nil(id device, SEL name, NSUInteger len,
			    MTLResourceOptions options)
{
	if (spare-- == 0)
		return nil;
	return new_buffer(device, name, len, options);
}

static int load_short_of_memory(struct neu_renderer *render, const char *path,
				size_t buffers, struct neu_err *err)
{
	const SEL name = @selector(newBufferWithLength:options:);
	const Method method = class_getInstanceMethod(
		object_getClass(render->gpu.device), name);
	int ret;

	spare = buffers;
	new_buffer = (typeof(new_buffer))method_getImplementation(method);
	method_setImplementation(method, (IMP)new_buffer_or_nil);
	ret = neu_renderer_load_frontline(render, path, err);
	method_setImplementation(method, (IMP)new_buffer);
	return ret;
}

/* Fail unless the renderer knows that it has no network to light with. */
static void check_no_map(struct neu_renderer *render)
{
	struct neu_err err;

	CHECK(!render->has_map && !render->has_history && !render->has_memory);
	CHECK_EQ(neu_renderer_set_lighting(render, true, false, false, &err),
		 -EIO);
	CHECK_STREQ(
		err.msg,
		"Load the Phase 13 network before enabling neural lighting");
	CHECK_EQ(neu_renderer_prepare_volume(render, "", &err), -EIO);
	CHECK_STREQ(err.msg,
		    "Load the Phase 13 network before Neural Radiance");
}

/* Fail unless every weight of the network is @value. */
static void check_weights(const struct neu_renderer *render, u16 value)
{
	struct neu_bytes weights;
	size_t i;

	CHECK(render->has_map && render->has_history && render->has_memory);
	weights = neu_gpu_bytes(&render->gpu, render->map.weights);
	CHECK_EQ(weights.len, 2 * NEU_PRACTICE_MAP_HALFS);
	for (i = 0; i < weights.len; i += 2)
		CHECK_EQ(get_le_u16(weights.data + i), value);
}

NEU_TEST(map_loads_as_a_whole_or_not_at_all)
{
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};
	const u16 one = 0x3c00;
	const u16 two = 0x4000;
	char path[NEU_PATH];
	struct neu_err err;
	size_t before, loaded, n;
	int ret;

	neu_scnprintf(path, sizeof(path), "%sneu-map-test-%d.neum",
		      NSTemporaryDirectory().fileSystemRepresentation,
		      getpid());
	write_model(path, "NEUL", LIGHT_HALFS, 0);
	CHECK_OK(neu_renderer_load(&render, path,
				   neu_scale_plan(NEU_TIER_MINIMUM), &err),
		 &err);
	check_no_map(&render);
	write_model(path, "NEUM", NEU_PRACTICE_MAP_HALFS, one);
	before = neu_gpu_mark(&render.gpu);
	/* Refuse each buffer in turn, until a load needs no more of them. */
	for (n = 0;; n++) {
		ret = load_short_of_memory(&render, path, n, &err);
		if (!ret)
			break;
		CHECK_EQ(ret, -EIO);
		CHECK(neu_str_starts(err.msg, "Metal allocation failed for "));
		CHECK_EQ(neu_gpu_mark(&render.gpu), before);
		check_no_map(&render);
	}
	loaded = neu_gpu_mark(&render.gpu);
	CHECK_GT(loaded, before);
	CHECK_GE(n, loaded - before);
	check_weights(&render, one);
	CHECK_OK(neu_renderer_set_lighting(&render, true, false, false, &err),
		 &err);
	/* Other weights take the place of the first, unless they are bad. */
	write_model(path, "NEUM", NEU_PRACTICE_MAP_HALFS, 0x7e00);
	CHECK_EQ(neu_renderer_load_frontline(&render, path, &err), -EBADMSG);
	check_weights(&render, one);
	write_model(path, "NEUM", NEU_PRACTICE_MAP_HALFS, two);
	CHECK_OK(neu_renderer_load_frontline(&render, path, &err), &err);
	check_weights(&render, two);
	CHECK_EQ(neu_gpu_mark(&render.gpu), loaded);
	CHECK_OK(neu_remove_file(path, &err), &err);
}

#if NEU_PATH_REFERENCE
/* The bytes of the RGB24 display. */
enum { RGB_BYTES = 3 * NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT };

/* Below the folder of trained models. */
static void local_path(char out[NEU_PATH], const char *name)
{
	struct neu_err err;
	char arena[NEU_PATH];

	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* The crops of offline capture, as [x, y] world pixels. */
static void crop_origins(u32 out[NEU_PATCHES][2], u32 x, u32 y)
{
	u32 k;

	for (k = 0; k < NEU_PATCHES; k++) {
		out[k][0] = k % 8 * 160 + x;
		out[k][1] = k / 8 * 180 + y;
	}
}

/* Append the 12 world rows of each crop of the HDR light to @file. */
static void write_crops(FILE *file, const u8 *light,
			const u32 crops[NEU_PATCHES][2])
{
	struct neu_err err;
	size_t at;
	u32 k, row;

	for (k = 0; k < NEU_PATCHES; k++) {
		for (row = 0; row < NEU_PATCH; row++) {
			at = (size_t)((crops[k][1] + row) * 1280 + crops[k][0]);
			CHECK_OK(neu_write_all(file, light + at * 8,
					       NEU_PATCH * 8, &err),
				 &err);
		}
	}
}

static FILE *create(const char *folder, const char *name)
{
	struct neu_err err;
	char path[NEU_PATH];
	FILE *file;

	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_create_file(&file, path, &err), &err);
	return file;
}

/* What fighter 0 sees, with everybody at rest. */
static struct neu_team_view view_of(const struct neu_round *round)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];

	return (struct neu_team_view){ .round = round, .poses = poses };
}

static const u8 *draw(struct neu_renderer *render,
		      const struct neu_round *round)
{
	const struct neu_team_view view = view_of(round);
	struct neu_bytes rgb;
	struct neu_err err;

	CHECK_OK(neu_renderer_render_team_queued(NULL, render, &view, NULL,
						 NULL, &err),
		 &err);
	rgb = neu_renderer_rgb24(render);
	CHECK_EQ(rgb.len, RGB_BYTES);
	return rgb.data;
}

/* The same as a copy, to free with free(). */
static u8 *__ownership_returns(malloc)
	copy_draw(struct neu_renderer *render, const struct neu_round *round)
{
	const u8 *rgb = draw(render, round);

	return memcpy(neu_alloc(RGB_BYTES), rgb, RGB_BYTES);
}

static const struct place {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	bool shut;
	/* Fired at the panel or the case ahead before the frame. */
	u32 shots;
} places[] = {
	{ "start", { 0, -19900, 52200 }, 0, false, 0 },
	{ "gallery", { 14000, 2520, 248000 }, -12800, false, 0 },
	{ "bays", { 0, -7160, 0 }, -6000, false, 0 },
	{ "closed", { 0, -4700, 0 }, 0, true, 0 },
	{ "pit", { 6320, -4180, 44000 }, 8100, false, 0 },
	{ "shop", { -13600, -7048, 90000 }, 0, false, 0 },
	{ "lcd", { -13240, -6990, 90000 }, 0, false, 0 },
	{ "broken", { -13240, -6990, 90000 }, 0, false, 1 },
	{ "case", { -2100, -4740, 0 }, -19500, false, 0 },
	{ "breach", { -2100, -4740, 0 }, -19500, false, NEU_CASE_HITS },
	{ "service", { -6770, -4430, 0 }, 12000, true, 0 },
	{ "ceiling", { 1700, 2700, 95000 }, 54200, false, 0 },
	{ "ramp", { 14200, -13500, 0 }, 8500, false, 0 },
	{ "floor", { 1700, -6110, 160000 }, -55000, false, 0 },
};

/* Put fighter 0 at a place and break what stands before it. */
static void stand(struct neu_round *round, const struct place *place)
{
	static const struct neu_command nothing[NEU_FIGHTERS];
	const struct neu_command fire[NEU_FIGHTERS] = { { .fire = true } };
	u32 s, k;

	round->players[0].pose = place->pose;
	round->players[0].pitch = place->pitch;
	round->open = !place->shut;
	round->damage = (struct neu_damage){};
	for (s = 0; s < place->shots; s++) {
		neu_round_step(round, fire);
		for (k = 0; k < 32; k++)
			neu_round_step(round, nothing);
	}
	if (neu_streq(place->name, "broken"))
		CHECK(round->damage.marks[0].glass &&
		      round->damage.marks[0].shattered);
	if (neu_streq(place->name, "breach"))
		CHECK_EQ(round->damage.broken, 1);
}

/* Write the frame of a place with the network or by Neural Shading. */
static void write_mode(struct neu_renderer *render,
		       const struct neu_round *round, bool neural,
		       const char *folder, const char *name, FILE *crops_to,
		       const u32 crops[NEU_PATCHES][2])
{
	struct neu_err err;
	char path[NEU_PATH];
	char file[64];
	const u8 *rgb;

	CHECK_OK(neu_renderer_set_lighting(render, neural, neural, false, &err),
		 &err);
	rgb = draw(render, round);
	neu_scnprintf(file, sizeof(file), "%s-%s.rgb",
		      neural ? "neural" : "hybrid", name);
	CHECK_OK(neu_path_join(path, folder, file, &err), &err);
	CHECK_OK(neu_write_file(path, rgb, RGB_BYTES, &err), &err);
	write_crops(crops_to, neu_gpu_data(&render->gpu, render->light), crops);
}

/*
 * Write the teacher's samples and both renderings of every place. Return the
 * network's frame of the first, to free with free().
 */
static u8 *__ownership_returns(malloc)
	write_places(struct neu_renderer *render, struct neu_round *round,
		     const char *folder)
{
	FILE *samples = create(folder, "map-input.f16");
	FILE *hybrid = create(folder, "previous-output.f16");
	FILE *live = create(folder, "map-output.f16");
	u8 *reference = neu_alloc(RGB_BYTES);
	u32 crops[NEU_PATCHES][2];
	struct neu_team_view view;
	struct neu_bytes pairs;
	struct neu_err err;
	size_t i;

	crop_origins(crops, 72, 71);
	for (i = 0; i < ARRAY_SIZE(places); i++) {
		stand(round, &places[i]);
		view = view_of(round);
		CHECK_OK(neu_renderer_trace_team_patches(&pairs, render, &view,
							 crops, 512, &err),
			 &err);
		CHECK_OK(neu_write_all(samples, pairs.data, pairs.len, &err),
			 &err);
		write_mode(render, round, false, folder, places[i].name, hybrid,
			   crops);
		write_mode(render, round, true, folder, places[i].name, live,
			   crops);
		if (i == 0)
			memcpy(reference, neu_renderer_rgb24(render).data,
			       RGB_BYTES);
	}
	fclose(samples);
	fclose(hybrid);
	fclose(live);
	return reference;
}

/* No page may change the output, and each must name its stage. */
static void check_pages(struct neu_renderer *render,
			const struct neu_round *round, const u8 *reference)
{
	struct neu_preview preview;
	size_t page;

	for (page = 0; page <= NEU_PRACTICE_MEMORY_LAYERS; page++) {
		neu_renderer_inspect(render, page);
		if (memcmp(draw(render, round), reference, RGB_BYTES))
			neu_test_fail(__FILE__, __LINE__,
				      "Revisit mismatch page %zu", page);
		if (page > 0) {
			CHECK(neu_renderer_preview(&preview, render));
			CHECK_STREQ(preview.timing.name,
				    neu_practice_memory_layers[page - 1].name);
		}
	}
	neu_renderer_inspect(render, 0);
}

/* Fail unless the closed gate hides the rigs behind it. */
static void check_gate(struct neu_renderer *render, struct neu_round *round)
{
	u8 *hidden __free(free) = NULL;
	u32 i;

	round->players[0].pose = (struct neu_pose){ 0, -4200, 0 };
	round->open = false;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].pose = (struct neu_pose){
			((s32)i - 1) * 750 - 1500,
			3800,
			180000,
		};
	hidden = copy_draw(render, round);
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
	CHECK_MEMEQ(draw(render, round), hidden, RGB_BYTES);
}

/* Break every case with hits in the middle of its near face. */
static void break_cases(struct neu_damage *damage)
{
	struct neu_impact impact = { .face = 2, .tick = 1 };
	struct neu_box block;
	u32 i, k;

	for (i = 0; i < NEU_CASES; i++) {
		block = neu_battle_blocks[neu_damage_cases[i]];
		impact.at[0] = (s16)((block.x0 + block.x1) / 2);
		impact.at[1] = 610;
		impact.at[2] = (s16)block.z0;
		impact.solid = neu_damage_cases[i];
		for (k = 0; k < NEU_CASE_HITS; k++)
			neu_damage_apply(damage, &impact);
	}
}

/*
 * Hide the loose geometry without restoring the intact wall or the floor
 * underneath it. Verify both depth occlusion and the visible contribution.
 */
static void check_debris(struct neu_renderer *render, struct neu_round *round)
{
	struct neu_impact events[NEU_CASES];
	u8 *settled __free(free) = NULL;
	u8 *occluded __free(free) = NULL;
	const u8 *floor;
	size_t moved = 0;
	size_t i;

	round->tick = 240;
	break_cases(&round->damage);
	round->players[0].pose = (struct neu_pose){ -2100, -4740, 0 };
	round->players[0].pitch = -19500;
	settled = copy_draw(render, round);
	memcpy(events, round->damage.breaks, sizeof(events));
	memset(round->damage.breaks, 0, sizeof(events));
	floor = draw(render, round);
	for (i = 0; i < RGB_BYTES; i++)
		moved += abs(floor[i] - settled[i]) > 8;
	if (moved <= 10000)
		neu_test_fail(__FILE__, __LINE__, "Missing settled debris");
	memcpy(round->damage.breaks, events, sizeof(events));
	memset(round->damage.marks, 0, sizeof(round->damage.marks));
	/* Recycling the decals must not change the settled pieces. */
	CHECK_MEMEQ(draw(render, round), settled, RGB_BYTES);
	round->players[0].pose = (struct neu_pose){ -2100, 2000, 180000 };
	occluded = copy_draw(render, round);
	memset(round->damage.breaks, 0, sizeof(events));
	/* The bay wall must hide the debris. */
	CHECK_MEMEQ(draw(render, round), occluded, RGB_BYTES);
}

NEU_TEST_IGNORED(frontline_map)
{
	/* Requires Metal and trained Frontline model. */
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};
	u8 *reference __free(free) = NULL;
	struct neu_round round;
	struct neu_err err;
	char path[NEU_PATH];
	char out[NEU_PATH];

	local_path(out, "comparison/frontline");
	CHECK_OK(neu_create_dirs(out, &err), &err);
	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(&render, path, neu_scale_plan(NEU_TIER_HIGH),
				   &err),
		 &err);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(&render, path, &err), &err);
	/* The teacher's samples hold the field's light. */
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(&render, path, &err), &err);
	CHECK_OK(neu_internals_use_light_field(&render, &err), &err);
	neu_round_init(&round);
	reference = write_places(&render, &round, out);
	neu_renderer_reset_motion(&render);
	neu_round_init(&round);
	check_pages(&render, &round, reference);
	check_gate(&render, &round);
	check_debris(&render, &round);
}
#endif
