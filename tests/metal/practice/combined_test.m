/*
 * Phase 18. Drive each renderer with the very same round and rig pose. CPU
 * readback is for offline comparisons only.
 */
#include "internals.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "neu/world/arena/elimination.h"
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

/* Neural Radiance, or Neural Shading without the arena's network. */
static void load(struct neu_renderer *renderer, bool volume)
{
	struct neu_err err;

	if (!volume) {
		load_high(renderer);
		return;
	}
	load_field(renderer);
	CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

/* One in four pixels along both axes of the display. */
enum { GRID_WIDTH = NEU_OUTPUT_WIDTH / 4, GRID_HEIGHT = NEU_OUTPUT_HEIGHT / 4 };
enum { GRID = GRID_WIDTH * GRID_HEIGHT * 3 };

/*
 * Sample a regular grid over the final image, including the first-person rig. A
 * change in the residual is a screen-space comparison, including occlusions.
 */
struct comparison {
	s16 previous[GRID];
	u64 error;
	u64 change;
	size_t frames;
	size_t pairs;
};

static void observe(struct comparison *c, struct neu_bytes a,
		    struct neu_bytes b, bool cut)
{
	size_t index = 0;
	size_t x, y, i, k;
	s16 diff;

	for (y = 2; y < NEU_OUTPUT_HEIGHT; y += 4) {
		for (x = 2; x < NEU_OUTPUT_WIDTH; x += 4) {
			i = (y * NEU_OUTPUT_WIDTH + x) * 3;
			for (k = i; k < i + 3; k++) {
				diff = (s16)(a.data[k] - b.data[k]);
				c->error += abs_u32(diff);
				if (!cut)
					c->change += abs_diff_s32(
						diff, c->previous[index]);
				c->previous[index++] = diff;
			}
		}
	}
	c->frames++;
	c->pairs += !cut;
}

static void report(const struct comparison *c, const char *name, double max_rgb,
		   double max_change)
{
	const double mae = (double)c->error / (double)(c->frames * GRID);
	const double delta = (double)c->change / (double)(c->pairs * GRID);

	pr_err("%s | %zu frames, %zu pairs | RGB MAE %.3f/255 | change MAE %.3f/255",
	       name, c->frames, c->pairs, mae, delta);
	CHECK_EQ(c->frames, 648);
	CHECK_EQ(c->pairs, 642);
	if (!(mae > 0.0 && mae < max_rgb && delta < max_change))
		neu_test_fail(__FILE__, __LINE__, "%s regression", name);
}

NEU_TEST(layer_matrices_hold_every_weight)
{
	/* Eight inputs and twelve outputs. A weight is 100 * input + output. */
	u8 rows[9 * 12 * 2];
	u8 packed[9 * 12 * 2];
	size_t at = 0;
	size_t i, k, j;

	for (i = 0; i < 9 * 12; i++)
		put_le_u16((u16)(i / 12 * 100 + i % 12), rows + 2 * i);
	neu_layer_matrices(packed, rows, 8, 12);
	for (i = 0; i < 12; i += 4) {
		for (k = 0; k < 8; k++) {
			for (j = 0; j < 4; j++, at += 2)
				CHECK_EQ(get_le_u16(packed + at),
					 k * 100 + i + j);
		}
	}
	/* The biases, after all of them. */
	CHECK_MEMEQ(packed + at, rows + at, 24);
}

NEU_TEST(point_decoder_preserves_the_sum_of_all_nine_taps)
{
	/* The inputs and outputs of the encoder's layers. */
	static const size_t layers[][2] = { { 32, 16 }, { 16, 16 }, { 16, 8 } };
	u8 model[NEU_PRACTICE_MAP_HALFS * 2];
	u8 packed[NEU_PRACTICE_POINT_BYTES] = {};
	u8 ordered[NEU_PRACTICE_ENCODER_BYTES];
	const u8 *head = packed + NEU_PRACTICE_ENCODER_BYTES;
	size_t first = 0;
	float expected;
	size_t i, len;
	float w;

	for (i = 0; i < NEU_PRACTICE_ENCODER_BYTES / 2; i++)
		put_le_u16((u16)i, model + 2 * i);
	for (i = 0; i < ARRAY_SIZE(layers); i++) {
		neu_layer_matrices(ordered + first, model + first, layers[i][0],
				   layers[i][1]);
		len = 2 * (layers[i][0] + 1) * layers[i][1];
		first += len;
	}
	CHECK_EQ(first, NEU_PRACTICE_ENCODER_BYTES);
	for (i = 0; i < (sizeof(model) - NEU_PRACTICE_ENCODER_BYTES) / 2; i++) {
		w = (float)(i % 32) - (float)(i / 32) * 2.0F;
		put_le_u16(half_from_float(w),
			   model + NEU_PRACTICE_ENCODER_BYTES + 2 * i);
	}
	neu_practice_point_weights(packed, model);
	CHECK_MEMEQ(packed, ordered, NEU_PRACTICE_ENCODER_BYTES);
	for (i = 0; i < (sizeof(packed) - NEU_PRACTICE_ENCODER_BYTES) / 4;
	     i++) {
		/* Sum_{tap=0..8} (channel - 2*tap), then a bias row. */
		expected = i < 32 ? 9.0F * (float)i - 72.0F : (float)i - 50.0F;
		CHECK_EQ(get_le_float(head + 4 * i), expected);
	}
}

struct scene {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
};

static const struct scene scenes[] = {
	{ "robot", { 220, -6650, 0 }, 0 },
	{ "lcd", { -13600, -6990, 90000 }, 0 },
	{ "case", { -2100, -4740, 0 }, -19500 },
	{ "lamp", { 0, -19300, 0 }, 24600 },
	{ "wall", { 0, -18200, 0 }, 0 },
	{ "gallery", { 14200, 3990, 248000 }, 0 },
};

enum { TICKS = 108, FRAMES = ARRAY_SIZE(scenes) * TICKS };

/* The renderers that are compared, in the order of @names below. */
enum { WORLD, STILL, HYBRID, NR };

/* What the filter over time did, and how long each renderer took. */
struct tally {
	struct comparison still;
	struct comparison hybrid;
	double times[NR][FRAMES];
	size_t frames;
	u64 live;
	u64 carried;
	u64 resolved;
	size_t recalls;
};

/* What the player and three of the bots do on tick @t. */
static void command(struct neu_command cmds[NEU_FIGHTERS],
		    const struct scene *scene, s32 t)
{
	const bool burst = neu_streq(scene->name, "case") ||
			   neu_streq(scene->name, "wall");
	s8 sign = 0;

	if ((t >= 12 && t <= 25) || (t >= 48 && t <= 66))
		sign = 1;
	else if ((t >= 26 && t <= 39) || (t >= 67 && t <= 85))
		sign = -1;
	cmds[0].fire = t == 10 || (burst && t >= 11 && t < 42);
	cmds[0].reload = t == 44;
	cmds[0].turn = sign * (neu_streq(scene->name, "gallery") ? 3100 : 520);
	if (t >= 48)
		cmds[0].strafe = sign;
	cmds[1].forward = 1;
	cmds[4].strafe = -1;
	cmds[5].fire = t == 30;
}

static bool hit_fallen(void *poses, const struct neu_shot_ray *ray)
{
	return neu_fighters_hit_fallen(poses, NEU_FIGHTERS, ray);
}

/* One tick of the round and of everybody's pose. */
static void step(struct neu_round *round,
		 struct neu_fighter_motion poses[NEU_FIGHTERS],
		 const struct neu_command cmds[NEU_FIGHTERS])
{
	struct neu_pose old[NEU_FIGHTERS];
	struct neu_arena game;
	u32 id;

	for (id = 0; id < NEU_FIGHTERS; id++)
		old[id] = round->players[id].pose;
	neu_round_step_with_fallen(round, cmds, hit_fallen, poses);
	for (id = 0; id < NEU_FIGHTERS; id++) {
		if (round->eliminated_by[id] != NEU_NOBODY) {
			neu_round_view(&game, round, round->eliminated_by[id],
				       id);
			neu_fighters_hit(&poses[id], old[id], &game);
		} else if (!round->players[id].alive) {
			neu_fighters_settle_with_cover(&poses[id], round->open,
						       round->damage.broken);
		} else {
			neu_round_view(&game, round, 0, id);
			neu_fighters_advance(&poses[id], old[id], &game, false);
		}
	}
}

/*
 * Compare against the raw HDR from this exact draw. Tag zero marks live
 * surfaces (readouts, changing cover, reflections, impacts).
 */
static void count_changes(struct tally *tally, const struct neu_renderer *world)
{
	struct neu_bytes raw, out, tags;
	bool changed;
	size_t i;

	CHECK(world->has_history);
	if (!world->history.has_source)
		return;
	CHECK(world->has_map);
	raw = neu_gpu_bytes(&world->gpu, world->history.raw);
	out = neu_gpu_bytes(&world->gpu, world->light);
	tags = neu_gpu_bytes(&world->gpu, world->map.tags);
	for (i = 0; i < tags.len; i += 17) {
		changed = memcmp(raw.data + i * 8, out.data + i * 8, 6) != 0;
		if (tags.data[i] == 0) {
			tally->live++;
			tally->carried += changed;
		} else {
			tally->resolved += changed;
		}
	}
}

/* Draw one tick with all of them, and compare what they show. */
static void compare(struct tally *tally, struct neu_renderer renderers[NR],
		    const struct neu_team_view *view, const char *scene, s32 t)
{
	struct neu_renderer *world = &renderers[WORLD];
	struct neu_renderer *still = &renderers[STILL];
	struct neu_bytes depth, other;
	size_t slot, index;

	/*
	 * Alternate the first renderer to balance clock ramp and cache effects.
	 * Keep every camera's own history in tick order.
	 */
	for (slot = 0; slot < NR; slot++) {
		index = ((size_t)t + slot) % NR;
		tally->times[index][tally->frames] =
			draw(&renderers[index], view) * 1000.0;
	}
	tally->frames++;
	depth = neu_internals_depth(world);
	other = neu_internals_depth(still);
	if (depth.len != other.len ||
	    memcmp(depth.data, other.data, depth.len) != 0)
		neu_test_fail(__FILE__, __LINE__,
			      "%s, tick %d changed world depth", scene, t);
	observe(&tally->still, neu_renderer_rgb24(world),
		neu_renderer_rgb24(still), t == 0);
	observe(&tally->hybrid, neu_renderer_rgb24(world),
		neu_renderer_rgb24(&renderers[HYBRID]), t == 0);
	count_changes(tally, world);
	tally->recalls += neu_renderer_recalled_view(world);
}

/* Whether any mark left an arc, or was struck again. */
static bool any_mark(const struct neu_damage *damage, bool arc)
{
	u32 i;

	for (i = 0; i < NEU_MARKS; i++) {
		if (arc ? damage->marks[i].arc : damage->marks[i].strikes > 0)
			return true;
	}
	return false;
}

/* The change that a scene was made to show has happened. */
static void check_scene(const char *name, const struct neu_round *round,
			const struct neu_fighter_motion poses[NEU_FIGHTERS])
{
	if (neu_streq(name, "robot")) {
		CHECK(poses[3].has_fall);
		CHECK_NE(neu_collapse_detached_mask(&poses[3].fall), 0);
	} else if (neu_streq(name, "lcd")) {
		CHECK_NE(round->damage.n_wrecks, 0);
	} else if (neu_streq(name, "lamp")) {
		CHECK(any_mark(&round->damage, true));
	} else if (neu_streq(name, "wall")) {
		CHECK(any_mark(&round->damage, false));
	} else if (neu_streq(name, "case")) {
		CHECK_NE(round->damage.broken, 0);
	}
}

static void play(struct tally *tally, struct neu_renderer renderers[NR],
		 const struct scene *scene)
{
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_team_view view;
	struct neu_round round;
	bool reloaded = false;
	s32 t;
	u32 i;

	for (i = 0; i < NR; i++)
		neu_renderer_reset_scene(&renderers[i]);
	stand(&round, scene->pose, scene->pitch);
	if (neu_streq(scene->name, "robot"))
		round.players[3].pose = (struct neu_pose){ 0, -4300, 180000 };
	for (t = 0; t < TICKS; t++) {
		struct neu_command cmds[NEU_FIGHTERS] = {};

		command(cmds, scene, t);
		step(&round, poses, cmds);
		reloaded |= round.players[0].weapon.reload > 0;
		view = (struct neu_team_view){
			.round = &round,
			.poses = poses,
			.walk = (float)t * 0.13F,
		};
		compare(tally, renderers, &view, scene->name, t);
	}
	CHECK(reloaded && round.players[0].weapon.reload == 0);
	check_scene(scene->name, &round, poses);
}

NEU_TEST_IGNORED(combined_frontline)
{
	/* Frontline Metal models and Apple GPU */
	static const char *const names[NR] = {
		[WORLD] = "Neural Radiance",
		[STILL] = "Neural Radiance without temporal",
		[HYBRID] = "hybrid",
	};
	struct neu_renderer renderers[NR] = {};
	struct tally *tally __free(free) = neu_zalloc(sizeof(*tally));
	size_t k;

	load(&renderers[WORLD], true);
	load(&renderers[STILL], true);
	neu_renderer_use_temporal(&renderers[STILL], false);
	load(&renderers[HYBRID], false);
	CHECK(renderers[WORLD].temporal && renderers[WORLD].remember);
	for (k = 0; k < ARRAY_SIZE(scenes); k++)
		play(tally, renderers, &scenes[k]);
	report(&tally->still, "field without temporal", 1.1, 1.3);
	/* Neural Shading estimates the light that the tracer finds. */
	report(&tally->hybrid, "hybrid", 19.0, 5.4);
	for (k = 0; k < NR; k++) {
		sort_doubles(tally->times[k], tally->frames);
		pr_err("%s GPU p95 %.2f ms", names[k],
		       tally->times[k][tally->frames * 95 / 100]);
	}
	pr_err("temporal changes on live surfaces %llu/%llu, static %llu, recalls %zu",
	       tally->carried, tally->live, tally->resolved, tally->recalls);
	/* Moving or changing surfaces reused history. */
	CHECK_EQ(tally->carried, 0);
	CHECK(tally->live > 0 && tally->resolved > 0 && tally->recalls > 0);
	for (k = 0; k < NR; k++)
		neu_renderer_destroy(&renderers[k]);
}

/*
 * The spike limits are the counts before surface tags rotated with the history,
 * but for the last view: its walls were almost black before the light was path
 * traced, and the edges on lit steel have more contrast. Each view must stay at
 * or below its own.
 */
struct pan {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	/* The RMS, rounded up: before the tags rotated, or with traced light. */
	double limit;
	/* Counted separately: a few sharp transitions can escape an average. */
	u64 spikes;
};

static const struct pan pans[] = {
	{ "ceiling", { 1700, 2700, 95000 }, 54200, 1.99, 23439 },
	{ "gallery", { 14000, 2520, 248000 }, 0, 4.87, 176053 },
	{ "bays", { 0, -7160, 0 }, 0, 3.10, 70876 },
	{ "lcd", { -17400, -6990, 90000 }, 0, 3.50, 95300 },
};

enum { TOP_HALF = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT / 2 };

/* What a pixel showed on the frame before, and how it was changing. */
struct trend {
	s16 previous[TOP_HALF];
	s16 slope[TOP_HALF];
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

	for (i = 0; i < TOP_HALF; i++) {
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
 * A slow constant yaw pan moves the center by 0.24 display pixels per frame.
 * Count abrupt second differences on the top half (no first-person mesh). This
 * is a shimmer proxy, not an optical-flow or perceptual score.
 */
NEU_TEST_IGNORED(combined_frontline_pan)
{
	/* Frontline Metal models and Apple GPU */
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct trend *trend __free(free) = neu_alloc(sizeof(*trend));
	const struct pan *pan;
	struct neu_team_view view;
	struct neu_round round;
	u64 total = 0;
	double rms;
	size_t k;
	s32 i;

	load(&renderer, true);
	for (k = 0; k < ARRAY_SIZE(pans); k++) {
		pan = &pans[k];
		neu_renderer_reset_scene(&renderer);
		stand(&round, pan->pose, pan->pitch);
		view = view_of(&round, NULL);
		memset(trend, 0, sizeof(*trend));
		for (i = 0; i < 36; i++) {
			round.tick = 1 + (u64)i;
			round.players[0].pose.yaw = pan->pose.yaw + 11 * i;
			draw(&renderer, &view);
			add_frame(trend, neu_renderer_rgb24(&renderer).data,
				  i < 4);
		}
		rms = sqrt((double)trend->energy / (double)trend->pixels);
		pr_err("%s | pan second difference RMS %.3f/255, abrupt %llu/%llu",
		       pan->name, rms, trend->flashes, trend->pixels);
		if (!(trend->pixels > 0 && rms < pan->limit &&
		      trend->flashes <= pan->spikes))
			neu_test_fail(__FILE__, __LINE__,
				      "pan regression in %s", pan->name);
		total += trend->flashes;
	}
	/* All views together, before the tags rotated and the light was traced. */
	CHECK_LT(total, (u64)(23439 + 176053 + 70876 + 57976));
}
