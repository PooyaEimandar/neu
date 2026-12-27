/*
 * Reflections and glossy surfaces in Neural Radiance: the polished floor near
 * and far, metal armour, the weapon and a broken case in the floor. Every view
 * is a single frame without temporal history.
 */
#include "../internals.h"
#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/pose.h"
#include "test.h"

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

/* The same with nobody else alive. */
static void stand_alone(struct neu_round *round, struct neu_pose pose,
			s32 pitch)
{
	u32 i;

	stand(round, pose, pitch);
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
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

/* Draw one frame without temporal history. */
static void draw_still(struct neu_renderer *renderer,
		       const struct neu_round *round)
{
	const struct neu_team_view view = view_of(round, NULL);

	neu_renderer_reset_scene(renderer);
	draw(renderer, &view);
}

static int compare_doubles(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

static void sort_doubles(double *values, size_t n)
{
	qsort(values, n, sizeof(*values), compare_doubles);
}

/* Positions in millimetres, angles in millidegrees. */
struct view {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	/* A fighter facing the camera there, or none when both are zero. */
	s32 x;
	s32 z;
	bool broken;
};

/* The reflection views. */
static const struct view views[] = {
	{ "floor-near", { 2600, -12500, 0 }, -24000, 0, 0, false },
	{ "floor-far", { 0, -19000, 0 }, -2500, 0, 0, false },
	{ "floor-hall", { -16000, -13100, 90000 }, -9000, 0, 0, false },
	{ "armor", { -600, -13500, 0 }, -3000, -600, -9950, false },
	{ "robot-far", { 0, -19000, 0 }, -1500, 1200, 2000, false },
	{ "case", { -2100, -7800, 0 }, -6000, 0, 0, true },
	{ "weapon", { 2600, -12500, 30000 }, -12000, 0, 0, false },
	{ "case-top", { -2100, -5200, 0 }, -38000, 0, 0, true },
	{ "floor-long", { -16000, -13100, 90000 }, -2500, 0, 0, false },
	{ "robot-long", { -16000, -13100, 90000 }, -1500, -4000, -13100, false },
};

static void scene(struct neu_round *round, const struct view *v)
{
	const struct neu_impact hit = {
		.at = { -2100, 610, -2300 },
		.face = 2,
		.solid = 2,
		.tick = 1,
	};
	u32 i;

	stand_alone(round, v->pose, v->pitch);
	if (v->x != 0 || v->z != 0) {
		round->players[3].alive = true;
		round->players[3].pose =
			(struct neu_pose){ v->x, v->z, 180000 };
	}
	if (!v->broken)
		return;
	/* Break the case south of the service gate and let the parts settle. */
	for (i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&round->damage, &hit);
	round->tick = 300;
}

/* Neural Radiance or Neural Shading, without anything kept from a frame. */
static void load(struct neu_renderer *renderer, bool volume)
{
	struct neu_err err;

	load_field(renderer);
	if (volume)
		CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
	renderer->temporal = false;
	renderer->remember = false;
}

#if NEU_PATH_REFERENCE
/* How many paths NEU_TRUTH_SPP asks the path tracer for. */
static size_t traced_paths(size_t unset)
{
	const char *text = getenv("NEU_TRUTH_SPP");

	return text ? (size_t)max(atoi(text), 0) : unset;
}

/*
 * The world light of a view by the path tracer, as half RGBA: patch by patch,
 * NEU_PATCHES of them a call.
 */
static u8 *__ownership_returns(malloc)
	trace_view(struct neu_renderer *renderer,
		   const struct neu_team_view *view, size_t spp)
{
	const u32 across = DIV_ROUND_UP(NEU_TRAINED_WIDTH, NEU_PATCH);
	const u32 down = DIV_ROUND_UP(NEU_TRAINED_HEIGHT, NEU_PATCH);
	u8 *traced = neu_zalloc_array(NEU_TRAINED_PIXELS, 8);
	u32 corners[NEU_PATCHES][2];
	struct neu_bytes pairs;
	struct neu_err err;
	size_t pixel;
	u32 at, i, q;

	for (at = 0; at < across * down; at += NEU_PATCHES) {
		for (i = 0; i < NEU_PATCHES; i++) {
			q = min(at + i, across * down - 1);
			corners[i][0] = min_t(u32, q % across * NEU_PATCH,
					      NEU_TRAINED_WIDTH - NEU_PATCH);
			corners[i][1] = min_t(u32, q / across * NEU_PATCH,
					      NEU_TRAINED_HEIGHT - NEU_PATCH);
		}
		CHECK_OK(neu_renderer_trace_team_patches(
				 &pairs, renderer, view,
				 (const u32(*)[2])corners, spp, &err),
			 &err);
		for (i = 0; i < NEU_PATCHES; i++) {
			for (q = 0; q < NEU_PATCH * NEU_PATCH; q++) {
				pixel = (size_t)(corners[i][1] +
						 q / NEU_PATCH) *
						NEU_TRAINED_WIDTH +
					corners[i][0] + q % NEU_PATCH;
				memcpy(traced + pixel * 8,
				       pairs.data +
					       (i * NEU_PATCH * NEU_PATCH + q) *
						       72 +
					       64,
				       8);
			}
		}
	}
	return traced;
}

/* The path tracer's world light of a view, unless no paths are asked for. */
static void trace(struct neu_renderer *renderer, const char *folder,
		  const struct neu_team_view *view, const char *name)
{
	const size_t spp = traced_paths(256);

	if (spp == 0)
		return;

	u8 *traced __free(free) = trace_view(renderer, view, spp);

	write_output(folder, neu_bytes(traced, (size_t)NEU_TRAINED_PIXELS * 8),
		     "%s-pt.f16", name);
	pr_info("%s traced with %zu paths", name, spp);
}
#endif

/*
 * For each view: the final 1080p RGB24 of Neural Radiance (-nw.rgb) and of
 * Neural Shading (-fl.rgb), and Neural Radiance's 720p world light before any
 * history as half RGBA with the ray distance in alpha (-nw.f16). With the
 * reference preset, also the path tracer's world light (-pt.f16), with
 * NEU_TRUTH_SPP paths, 256 by default; zero skips it. research/arena/
 * reflect_views.py tone maps and compares them.
 */
NEU_TEST_IGNORED(reflect_views)
{
	struct neu_renderer world __cleanup(neu_renderer_destroy) = {};
	struct neu_renderer frontline __cleanup(neu_renderer_destroy) = {};
	const struct view *v;
	struct neu_round round;
	char folder[NEU_PATH];
	size_t i;

	local_folder(folder, "comparison/reflect");
	load(&world, true);
	load(&frontline, false);
	for (i = 0; i < ARRAY_SIZE(views); i++) {
		v = &views[i];
		scene(&round, v);
		draw_still(&world, &round);
		write_output(folder, neu_renderer_rgb24(&world), "%s-nw.rgb",
			     v->name);
		write_output(folder,
			     neu_bytes(neu_gpu_data(&world.gpu, world.light),
				       (size_t)NEU_TRAINED_PIXELS * 8),
			     "%s-nw.f16", v->name);
		draw_still(&frontline, &round);
		write_output(folder, neu_renderer_rgb24(&frontline),
			     "%s-fl.rgb", v->name);
#if NEU_PATH_REFERENCE
		const struct neu_team_view view = view_of(&round, NULL);

		trace(&world, folder, &view, v->name);
#endif
	}
}

/*
 * GPU time of the field stages for each view, one frame at a time without
 * history: the visibility walk, then the shading (volumeShade, which holds the
 * floor reflections and the reflection cube, and volumeWalls). The GPU is
 * shared, so this prints the minimum, the 10th percentile and the median of 60
 * frames; compare minimums between builds.
 */
NEU_TEST_IGNORED(reflect_cost)
{
	/* The pages of the visibility walk and of the shading. */
	static const size_t pages[] = { 3, 2 };
	static const char *const stages[] = { "shading", "visibility" };
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_preview preview;
	struct neu_round round;
	double times[60];
	double sum[2] = {};
	size_t i, j, k;

	load(&renderer, true);
	for (i = 0; i < ARRAY_SIZE(views); i++) {
		scene(&round, &views[i]);
		for (k = 0; k < 4; k++)
			draw_still(&renderer, &round);
		for (j = 0; j < ARRAY_SIZE(pages); j++) {
			neu_renderer_inspect(&renderer, pages[j]);
			for (k = 0; k < ARRAY_SIZE(times); k++) {
				draw_still(&renderer, &round);
				CHECK(neu_renderer_preview(&preview,
							   &renderer));
				times[k] = preview.timing.gpu_ms;
			}
			sort_doubles(times, ARRAY_SIZE(times));
			sum[pages[j] - 2] += times[0];
			pr_err("%-11s %-24s min %.3f p10 %.3f median %.3f ms",
			       views[i].name, preview.timing.name, times[0],
			       times[6], times[30]);
		}
		neu_renderer_inspect(&renderer, 0);
	}
	for (k = 0; k < ARRAY_SIZE(sum); k++)
		pr_err("%s mean of minimums %.3f ms", stages[k],
		       sum[k] / (double)ARRAY_SIZE(views));
}

/* The milliseconds of one command buffer that only shades. */
static double shade(struct neu_renderer *renderer,
		    const float params[NEU_PARAMS],
		    const s32 args[NEU_WORLD_ARGS])
{
	const struct neu_viewmodel_outputs outputs = {
		.light = renderer->light,
		.depth = renderer->map.depth,
		.tags = renderer->map.tags,
		.point_weights = renderer->map.point_weights,
		.lenses = renderer->map.lenses,
		.mirror = renderer->map.latent,
	};
	struct neu_passes passes;
	mtl_compute_encoder_t enc;
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_inspect_start(&passes, &renderer->inspector,
				   &renderer->gpu, &err),
		 &err);
	CHECK_OK(neu_viewmodel_begin_world(&enc, &renderer->weapon,
					   &renderer->gpu, &passes, params,
					   NULL, 0, NULL, &err),
		 &err);
	neu_viewmodel_shade_volume(&renderer->weapon, &renderer->gpu, enc,
				   &outputs, renderer->volume.buffers,
				   renderer->volume.panels, args);
	CHECK_OK(neu_passes_finish(&seconds, &passes, enc, &err), &err);
	return seconds * 1e3;
}

/*
 * The field shading kernels alone (volumeShade, then volumeWalls), one dispatch
 * to a command buffer after each view has been drawn once. The GPU is shared:
 * this prints the minimum, the 10th percentile and the median of 40 buffers per
 * view, in milliseconds. Compare minimums between builds.
 */
NEU_TEST_IGNORED(reflect_kernels)
{
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_team *team __free(free) = neu_alloc(sizeof(*team));
	s32 args[NEU_WORLD_ARGS];
	struct neu_team_view view;
	struct neu_round round;
	double times[40];
	double total = 0;
	size_t i, k;

	load(&renderer, true);
	CHECK(renderer.has_map && renderer.has_volume);
	for (i = 0; i < ARRAY_SIZE(views); i++) {
		scene(&round, &views[i]);
		draw_still(&renderer, &round);
		view = view_of(&round, NULL);
		neu_renderer_team_params(team, &renderer, &view);
		neu_practice_world_args(args, team->params, &round.damage,
					round.tick);
		args[62] = (s32)float_bits(
			renderer.weapon.spatial_active ? 1.0F : 0.0F);
		for (k = 0; k < ARRAY_SIZE(times); k++)
			times[k] = shade(&renderer, team->params, args);
		sort_doubles(times, ARRAY_SIZE(times));
		total += times[0];
		pr_err("%-11s shading min %.3f p10 %.3f median %.3f ms",
		       views[i].name, times[0], times[4], times[20]);
	}
	pr_err("shading mean of minimums %.3f ms",
	       total / (double)ARRAY_SIZE(views));
}

enum { LOWER_HALF = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT / 2 };

/* What a pixel showed on the frame before, and how it was changing. */
struct trend {
	s16 previous[LOWER_HALF];
	s16 slope[LOWER_HALF];
	u64 flashes;
	u64 energy;
	u64 pixels;
};

/* Add the second differences of a frame, unless it is still to @settle. */
static void add_frame(struct trend *trend, const u8 *image, bool settle)
{
	u32 impulse;
	s16 speed;
	size_t i;
	s16 y;

	for (i = 0; i < LOWER_HALF; i++) {
		y = (s16)((image[i * 3] + 2 * image[i * 3 + 1] +
			   image[i * 3 + 2]) /
			  4);
		speed = (s16)(y - trend->previous[i]);
		impulse = abs_diff_s32(speed, trend->slope[i]);
		if (!settle) {
			trend->energy += (u64)impulse * impulse;
			trend->flashes += impulse > 24;
			trend->pixels++;
		}
		trend->slope[i] = speed;
		trend->previous[i] = y;
	}
}

/*
 * combined_frontline_pan's measure over the lower half of the display, where
 * the floor is, for slow pans across the polished floor with the player's
 * temporal filter and memory: the RMS of each pixel's second difference in time
 * and the count of abrupt changes over 24/255.
 */
NEU_TEST_IGNORED(reflect_pan)
{
	static const struct view pans[] = {
		{ "near", { 2600, -12500, 0 }, -24000, 0, 0, false },
		{ "hall", { -16000, -13100, 90000 }, -9000, 0, 0, false },
		{ "long", { -2100, -12000, 0 }, -2500, 0, 0, false },
		{ "down", { -2100, -5200, 0 }, -38000, 0, 0, false },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct trend *trend __free(free) = neu_alloc(sizeof(*trend));
	struct neu_team_view view;
	struct neu_round round;
	struct neu_err err;
	size_t k;
	s32 i;

	load_field(&renderer);
	CHECK_OK(neu_renderer_use_volume(&renderer, true, &err), &err);
	for (k = 0; k < ARRAY_SIZE(pans); k++) {
		neu_renderer_reset_scene(&renderer);
		stand_alone(&round, pans[k].pose, pans[k].pitch);
		view = view_of(&round, NULL);
		memset(trend, 0, sizeof(*trend));
		for (i = 0; i < 36; i++) {
			round.tick = 1 + (u64)i;
			round.players[0].pose.yaw = pans[k].pose.yaw + 11 * i;
			draw(&renderer, &view);
			add_frame(trend,
				  neu_renderer_rgb24(&renderer).data +
					  LOWER_HALF * 3,
				  i < 4);
		}
		pr_err("%s | floor pan second difference RMS %.3f/255, abrupt %llu/%llu",
		       pans[k].name,
		       sqrt((double)trend->energy / (double)trend->pixels),
		       trend->flashes, trend->pixels);
	}
}
