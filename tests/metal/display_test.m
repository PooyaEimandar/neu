/*
 * The upscaled display paths against native 1080p: training captures for the
 * learned upscaler (NEUU), its comparison with bilinear and MetalFX at each
 * input extent, temporal stability on slow pans, the cost of the weapon layer,
 * and one-frame-ahead frame generation. All opt-in: they need the arena models
 * and minutes of GPU time.
 *
 * NEU_DISPLAY_SHOTS=<dir> makes the comparisons write PPM frames there.
 */
#include "neu/renderer/practice.h"

#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/upscale.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "test.h"

/* The output, RGB24, and a layer of four halfs over it. */
enum {
	WIDTH = NEU_OUTPUT_WIDTH,
	HEIGHT = NEU_OUTPUT_HEIGHT,
	PIXELS = WIDTH * HEIGHT,
	RGB_BYTES = PIXELS * 3,
	LAYER_BYTES = PIXELS * 8,
	MASK_BYTES = PIXELS / 8
};

/* The path of @name in the folder of trained models. */
static void arena_path(char out[NEU_PATH], const char *name)
{
	struct neu_err err;
	char arena[NEU_PATH];

	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/* A new folder there for a capture. It never overwrites one. */
static void new_capture(char out[NEU_PATH], const char *name)
{
	arena_path(out, name);
	if (neu_is_dir(out) || neu_is_file(out))
		neu_test_fail(__FILE__, __LINE__,
			      "%s exists; capture into a new folder", name);
}

/* The folder for the frames of a comparison, or NULL for none. */
static const char *shots(void)
{
	const char *dir = getenv("NEU_DISPLAY_SHOTS");
	struct neu_err err;

	if (dir)
		CHECK_OK(neu_create_dirs(dir, &err), &err);
	return dir;
}

/* Write a file into @dir. */
static __printf(3, 4) void save(const char *dir, struct neu_bytes data,
				const char *fmt, ...)
{
	struct neu_err err;
	char path[NEU_PATH];
	char name[128];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(path, dir, name, &err), &err);
	CHECK_OK(neu_write_file(path, data.data, data.len, &err), &err);
}

/* Write an RGB24 image of the output size into @dir, unless that is NULL. */
static __printf(3, 4) void save_ppm(const char *dir, const u8 *rgb,
				    const char *fmt, ...)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	char header[32];
	char name[128];
	va_list args;

	if (!dir)
		return;
	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	neu_blob_append(&file, header,
			neu_scnprintf(header, sizeof(header),
				      "P6\n%d %d\n255\n", WIDTH, HEIGHT));
	neu_blob_append(&file, rgb, RGB_BYTES);
	save(dir, neu_blob_bytes(&file), "%s", name);
}

static int compare_doubles(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

/* Sorts @values. */
static double median(double *values, size_t n)
{
	qsort(values, n, sizeof(*values), compare_doubles);
	return values[n / 2];
}

/* Xorshift. */
static u32 next(u32 *state, u32 n)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state % n;
}

/*
 * The scripted player of the frame benchmark, with turns @turn_scale times as
 * fast: runs, strafes, turns, looks up and down, fires, reloads, aims and
 * toggles the gate. Its vertical aim is @pitch now.
 */
static struct neu_command script(bool *aim, u32 *rng, u32 t, s32 pitch,
				 s32 turn_scale)
{
	static const s32 pitches[4] = { -4000, -9000, 2000, -6000 };
	static const s8 forward[4] = { 1, 1, 0, -1 };
	static const s8 strafe[3] = { 0, 1, -1 };
	const u32 phase = t % 240;
	const s32 turn = phase < 40  ? 1800 :
			 phase < 80  ? -1800 :
			 phase < 120 ? 0 :
			 phase < 170 ? 2400 :
				       -2400;
	struct neu_command command = {};

	command.forward = forward[t / 50 % 4];
	command.strafe = strafe[t / 30 % 3];
	command.walk = t / 90 % 2 == 1;
	command.turn = turn * turn_scale + (s32)next(rng, 201) - 100;
	command.pitch = clamp(pitches[phase / 60] - pitch, -2500, 2500);
	command.toggle = t % 150 == 75;
	command.fire = t % 23 == 4 || next(rng, 17) == 0;
	command.reload = t % 170 == 120;
	*aim = t / 70 % 2 == 1;
	return command;
}

/* Ticks a fallen player sees its own fall. */
enum { OWN_FALL = 34 };

/*
 * A Frontline 3v3 match on one friendly camera, which follows a teammate once
 * its player is down. Every renderer draws every tick in lockstep.
 */
struct match {
	struct neu_squad squad;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	u32 rng;
	s32 turn_scale;
	/* The fighter that looks. */
	u32 camera;
	float walk;
	float sight;
};

static struct match *__ownership_returns(malloc)
	new_match(u32 seed, s32 turn_scale)
{
	struct match *m = neu_zalloc(sizeof(*m));

	neu_squad_init(&m->squad, seed, NULL);
	m->rng = seed;
	m->turn_scale = turn_scale;
	return m;
}

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	struct match *m = ctx;

	return neu_fighters_hit_fallen(m->poses, NEU_FIGHTERS, ray);
}

/* Pose fighter @i after a tick, which it began at @old. */
static void pose_fighter(struct match *m, u32 i, struct neu_pose old, bool aim)
{
	const struct neu_round *round = &m->squad.round;
	const struct neu_fighter *fighter = &round->players[i];
	struct neu_arena view;
	bool tracking;

	if (round->eliminated_by[i] != NEU_NOBODY) {
		neu_round_view(&view, round, round->eliminated_by[i], i);
		neu_fighters_hit(&m->poses[i], old, &view);
	} else if (!fighter->alive) {
		neu_fighters_settle_with_cover(&m->poses[i], round->open,
					       round->damage.broken);
	}
	if (!fighter->alive)
		return;
	neu_round_view(&view, round, m->camera, i);
	view.fired[1] = fighter->fired;
	tracking = i == 0 ? aim && fighter->weapon.reload == 0 :
			    neu_squad_tracking(&m->squad, i);
	neu_fighters_advance(&m->poses[i], old, &view, tracking);
}

/* Follow a teammate once the player is down. True for another camera. */
static bool follow(struct match *m)
{
	const struct neu_round *round = &m->squad.round;
	u16 down;
	u32 id;

	if (round->players[m->camera].alive || round->result != NEU_PLAYING)
		return false;
	if (neu_fighters_down_ticks(&down, &m->poses[m->camera]) &&
	    down < OWN_FALL)
		return false;
	id = neu_round_follow(round, m->camera);
	if (id == NEU_NOBODY || id == m->camera)
		return false;
	m->camera = id;
	return true;
}

/* One tick of the match, or of its end. True for another camera. */
static bool simulate(struct match *m, struct neu_command command, bool aim)
{
	const struct neu_round *round = &m->squad.round;
	struct neu_fighter old[NEU_FIGHTERS];
	u32 i;

	if (round->result != NEU_PLAYING) {
		for (i = 0; i < NEU_FIGHTERS; i++)
			neu_fighters_settle_with_cover(&m->poses[i],
						       round->open,
						       round->damage.broken);
		return false;
	}
	memcpy(old, round->players, sizeof(old));
	neu_squad_step_with_fallen(&m->squad, command, hit_fallen, m);
	for (i = 0; i < NEU_FIGHTERS; i++)
		pose_fighter(m, i, old[i].pose, aim);
	return follow(m);
}

/* Draw one frame. Return the GPU's seconds. */
static double draw(struct neu_renderer *renderer,
		   const struct neu_team_view *view)
{
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_renderer_render_team_queued(&seconds, renderer, view, NULL,
						 NULL, &err),
		 &err);
	return seconds;
}

/**
 * step() - one tick of the match, drawn
 * @m: the match
 * @renderers: the @nr that draw it
 * @idle: only records the tick's shots, like a skipped frame. May be NULL.
 *
 * Return: true on a camera cut.
 */
static bool step(struct match *m, struct neu_renderer *const *renderers,
		 size_t nr, struct neu_renderer *idle)
{
	const struct neu_round *round = &m->squad.round;
	const struct neu_pose from = round->players[m->camera].pose;
	struct neu_command command;
	struct neu_team_view view;
	struct neu_pose to;
	float target;
	bool changed;
	size_t i;
	bool aim;

	command = script(&aim, &m->rng, (u32)round->tick,
			 round->players[0].pitch, m->turn_scale);
	changed = simulate(m, command, aim);
	target = aim && round->players[m->camera].weapon.reload == 0 ? 1.0F :
								       0.0F;
	m->sight += clamp(target - m->sight, -0.2F, 0.2F);
	to = round->players[m->camera].pose;
	m->walk += hypotf((float)(to.x - from.x), (float)(to.z - from.z)) *
		   0.0028F;
	view = (struct neu_team_view){
		.round = round,
		.camera = m->camera,
		.poses = m->poses,
		.walk = m->walk,
		.aim = m->sight,
	};
	if (idle) {
		if (changed)
			neu_renderer_reset_motion(idle);
		neu_renderer_record_team_shots(idle, &view);
	}
	for (i = 0; i < nr; i++) {
		if (changed)
			neu_renderer_reset_motion(renderers[i]);
		neu_renderer_record_team_shots(renderers[i], &view);
		draw(renderers[i], &view);
	}
	return changed;
}

struct mode {
	const char *name;
	bool volume;
};

static const struct mode modes[] = {
	{ "frontline", false },
	{ "frontline-volume", true },
};

/* A renderer as the player sets up @mode, for @plan. */
static void load(struct neu_renderer *renderer, const struct mode *mode,
		 struct neu_plan plan)
{
	struct neu_err err;
	char path[NEU_PATH];

	arena_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path, plan, &err), &err);
	arena_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
	arena_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
	if (mode->volume)
		CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

/* The finish of a full-frame plan. */
static struct neu_upscale_chain *chain(struct neu_renderer *renderer)
{
	struct neu_upscale_chain *c = neu_renderer_chain(renderer);

	BUG_ON(!c);
	return c;
}

/* The learned upscaler's weights for @tier. */
static void model_path(char out[NEU_PATH], enum neu_tier tier)
{
	char name[NEU_UPSCALE_NAME];

	neu_upscale_weights_file(name, neu_plan_ratio(neu_scale_plan(tier)));
	arena_path(out, name);
}

/*
 * A renderer of @tier that finishes with @upscaler: on the whole frame at Low
 * and Minimum, on the world alone at High and Medium.
 */
static void load_upscaled(struct neu_renderer *renderer,
			  const struct mode *mode, enum neu_tier tier,
			  enum neu_upscaler upscaler)
{
	struct neu_plan plan = neu_scale_plan(tier);
	struct neu_upscale_chain *c;
	struct neu_err err;
	char path[NEU_PATH];

	plan.upscaler = upscaler;
	load(renderer, mode, plan);
	if (upscaler == NEU_UPSCALER_LEARNED) {
		model_path(path, tier);
		CHECK_OK(neu_renderer_load_upscaler(renderer, path, &err),
			 &err);
	}
	c = neu_renderer_chain(renderer);
	if (c)
		CHECK_OK(neu_upscale_chain_use(c, upscaler, &err), &err);
}

static u32 alloc_buffer(struct neu_renderer *renderer, size_t len)
{
	struct neu_err err;
	u32 id;

	CHECK_OK(neu_gpu_alloc(&id, &renderer->gpu, len, &err), &err);
	return id;
}

/*
 * The last frame's world alone, tone mapped as the learned upscaler sees it, as
 * RGB24 at the world extent into @out. @copy holds a half4 per world pixel and
 * is the renderer's own.
 */
static void world_alone(struct neu_blob *out, struct neu_renderer *renderer,
			u32 copy)
{
	const size_t pixels = neu_extent_pixels(renderer->world);
	const struct neu_gpu *gpu = &renderer->gpu;
	const u8 *halfs = neu_gpu_data(gpu, copy);
	struct neu_pass pass;
	struct neu_err err;
	mtl_texture_t world;
	size_t i;
	size_t k;
	float v;

	@autoreleasepool {
		CHECK_OK(neu_gpu_begin(&pass, gpu, &err), &err);
		world = neu_viewmodel_resolved_world(&renderer->weapon);
		[pass.enc setTexture:world atIndex:0];
		neu_gpu_run(gpu, pass.enc, NEU_KERNEL_frameComposite,
			    NEU_BUFFERS(copy), NEU_ARGS(2), 128, pixels / 128,
			    1);
		CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	}
	neu_blob_resize(out, pixels * 3);
	for (i = 0; i < pixels; i++) {
		for (k = 0; k < 3; k++) {
			v = half_to_float(get_le_u16(halfs + (i * 4 + k) * 2));
			v = clamp(v, 0.0F, 1.0F) * 255.0F;
			out->data[i * 3 + k] = (u8)lroundf(v);
		}
	}
}

/* 0 is an exact match. */
static double psnr(double mse)
{
	return mse > 0.0 ? 10.0 * log10(255.0 * 255.0 / mse) : (double)INFINITY;
}

/*
 * The last frame's weapon layer of a Low or Minimum renderer, half4 per output
 * pixel, premultiplied and zero where nothing was drawn. @copy holds it and is
 * the renderer's own.
 */
static const u8 *weapon_texels(struct neu_renderer *renderer, u32 copy)
{
	const mtl_texture_t layer =
		neu_viewmodel_weapon_layer(&renderer->weapon);
	const struct neu_gpu *gpu = &renderer->gpu;
	mtl_blit_encoder_t blit;
	struct neu_err err;
	mtl_commands_t cmd;

	CHECK(layer != nil);
	@autoreleasepool {
		CHECK_OK(neu_gpu_command(&cmd, gpu, &err), &err);
		blit = [cmd blitCommandEncoder];
		[blit copyFromTexture:layer
				     sourceSlice:0
				     sourceLevel:0
				    sourceOrigin:MTLOriginMake(0, 0, 0)
				      sourceSize:MTLSizeMake(WIDTH, HEIGHT, 1)
					toBuffer:neu_gpu_buffer(gpu, copy)
			       destinationOffset:0
			  destinationBytesPerRow:WIDTH * 8
			destinationBytesPerImage:LAYER_BYTES];
		[blit endEncoding];
		[cmd commit];
		CHECK_OK(neu_gpu_wait(NULL, cmd, &err), &err);
	}
	return neu_gpu_data(gpu, copy);
}

/*
 * One bit per output pixel, the first in the lowest bit: set where the weapon
 * layer covers it.
 */
static void weapon_mask(u8 mask[MASK_BYTES], const u8 *texels)
{
	size_t i;

	memset(mask, 0, MASK_BYTES);
	for (i = 0; i < PIXELS; i++) {
		if (get_le_u64(texels + i * 8) != 0)
			mask[i / 8] |= (u8)(1 << (i % 8));
	}
}

static u64 squared_error(const u8 *a, const u8 *b, size_t n)
{
	u64 sum = 0;
	size_t i;
	s32 d;

	for (i = 0; i < n; i++) {
		d = a[i] - b[i];
		sum += (u64)(d * d);
	}
	return sum;
}

static const char *const upscaler_names[] = {
	[NEU_UPSCALER_BILINEAR] = "bilinear",
	[NEU_UPSCALER_PLATFORM] = "metalfx",
	[NEU_UPSCALER_LEARNED] = "learned",
};

/* What the captures were drawn for, and its index text. */
struct capture {
	char dir[NEU_PATH];
	struct neu_blob index;
};

/* Start the folder of one match below @out. */
static void open_capture(struct capture *capture, const char *out,
			 const struct mode *mode, u32 seed)
{
	struct neu_err err;
	char name[64];

	capture->index = (struct neu_blob){};
	neu_scnprintf(name, sizeof(name), "%s-%08x", mode->name, seed);
	CHECK_OK(neu_path_join(capture->dir, out, name, &err), &err);
	CHECK_OK(neu_create_dirs(capture->dir, &err), &err);
}

static __printf(2, 3) void add_index(struct capture *capture, const char *fmt,
				     ...)
{
	char line[64];
	va_list args;
	size_t len;

	va_start(args, fmt);
	len = neu_vscnprintf(line, sizeof(line), fmt, args);
	va_end(args);
	neu_blob_append(&capture->index, line, len);
}

static void close_capture(struct capture *capture)
{
	save(capture->dir, neu_blob_bytes(&capture->index), "index.txt");
	neu_blob_free(&capture->index);
	pr_info("captured %s", capture->dir);
}

/* A match to capture. */
struct route {
	u32 seed;
	s32 turn;
};

/* The renderers of the upscaler's training set, all of one mode. */
struct tiers {
	struct neu_renderer native;
	/* As in tier_order. */
	struct neu_renderer low[NEU_TIERS];
	/* Scratch of the first and of the second. */
	u32 world;
	u32 layer;
	struct neu_blob alone;
	u8 mask[MASK_BYTES];
};

static const enum neu_tier tier_order[NEU_TIERS] = {
	NEU_TIER_LOW,
	NEU_TIER_MINIMUM,
	NEU_TIER_HIGH,
	NEU_TIER_MEDIUM,
};

static struct tiers *load_tiers(const struct mode *mode)
{
	struct tiers *t = neu_zalloc(sizeof(*t));
	struct neu_plan plan;
	size_t i;

	load(&t->native, mode, neu_plan_native);
	/* Without weights these finish bilinear; only their inputs matter. */
	for (i = 0; i < NEU_TIERS; i++) {
		plan = neu_scale_plan(tier_order[i]);
		plan.upscaler = NEU_UPSCALER_LEARNED;
		load(&t->low[i], mode, plan);
		chain(&t->low[i])->track_motion = true;
	}
	t->world = alloc_buffer(&t->native, LAYER_BYTES);
	t->layer = alloc_buffer(&t->low[0], LAYER_BYTES);
	return t;
}

static void free_tiers(struct tiers *t)
{
	size_t i;

	neu_renderer_destroy(&t->native);
	for (i = 0; i < NEU_TIERS; i++)
		neu_renderer_destroy(&t->low[i]);
	neu_blob_free(&t->alone);
	free(t);
}

DEFINE_FREE(tiers, struct tiers *, free_tiers(_T))

/* Save the input and motion of one tier, named as its weights are: "x3-2". */
static void save_input(const char *dir, struct neu_renderer *renderer, u32 t)
{
	const struct neu_upscale_chain *c = chain(renderer);
	const struct neu_gpu *gpu = &renderer->gpu;
	char file[NEU_UPSCALE_NAME];
	const char *name;
	int len;

	neu_upscale_weights_file(file, neu_plan_ratio(c->plan));
	name = strrchr(file, '/') + 1;
	len = (int)strcspn(name, ".");
	save(dir, neu_gpu_bytes(gpu, c->frame), "%u.%.*s.frame", t, len, name);
	save(dir, neu_gpu_bytes(gpu, c->motion), "%u.%.*s.motion", t, len,
	     name);
}

static void save_tiers(const char *dir, struct tiers *tiers, u32 t)
{
	size_t i;

	save(dir, neu_renderer_rgb24(&tiers->native), "%u.rgb", t);
	world_alone(&tiers->alone, &tiers->native, tiers->world);
	save(dir, neu_blob_bytes(&tiers->alone), "%u.world", t);
	weapon_mask(tiers->mask, weapon_texels(&tiers->low[0], tiers->layer));
	save(dir, neu_bytes(tiers->mask, MASK_BYTES), "%u.weapon", t);
	for (i = 0; i < NEU_TIERS; i++)
		save_input(dir, &tiers->low[i], t);
}

/* Play one match, and save the ticks of its chunks. */
static void capture_tiers(const char *out, const struct mode *mode,
			  struct tiers *tiers, struct route route)
{
	enum { TICKS = 230, CHUNK = 12 };
	static const u32 starts[] = { 24, 80, 136, 192 };
	struct match *m __free(free) = new_match(route.seed, route.turn);
	struct neu_renderer *all[1 + NEU_TIERS];
	struct capture capture;
	u32 chunk;
	bool cut;
	size_t i;
	u32 t;

	all[0] = &tiers->native;
	for (i = 0; i < NEU_TIERS; i++)
		all[1 + i] = &tiers->low[i];
	for (i = 0; i < ARRAY_SIZE(all); i++)
		neu_renderer_reset_scene(all[i]);
	open_capture(&capture, out, mode, route.seed);
	for (t = 0; t < TICKS; t++) {
		cut = step(m, all, ARRAY_SIZE(all), NULL);
		for (chunk = 0; chunk < ARRAY_SIZE(starts); chunk++) {
			if (t >= starts[chunk] && t < starts[chunk] + CHUNK)
				break;
		}
		if (chunk == ARRAY_SIZE(starts))
			continue;
		save_tiers(capture.dir, tiers, t);
		add_index(&capture, "%u %u %d %d\n", t, chunk, cut,
			  chain(&tiers->low[0])->had_history);
	}
	close_capture(&capture);
}

/*
 * The training set of the learned upscaler: per mode and match, chunks of
 * consecutive ticks with the native 1080p frame and its world alone, and the
 * input and motion of every tier: the composited frame at 640 x 360 (3x) and
 * 384 x 216 (5x), the world alone at 1280 x 720 (3/2) and 1024 x 576 (15/8).
 * The weapon is in the native frame only, so each tick has a mask of its
 * pixels. Never overwrites.
 */
NEU_TEST_IGNORED(capture_super_resolution_data)
{
	/* Three matches at the benchmark's turn rate, one at three times it. */
	static const struct route routes[] = {
		{ 0x13579bdf, 1 },
		{ 0x2468ace0, 1 },
		{ 0x3579bdf1, 1 },
		{ 0x468ace02, 3 },
	};
	char out[NEU_PATH];
	size_t i;
	size_t k;

	new_capture(out, "upscale-data-02");
	for (i = 0; i < ARRAY_SIZE(modes); i++) {
		struct tiers *tiers __free(tiers) = load_tiers(&modes[i]);

		for (k = 0; k < ARRAY_SIZE(routes); k++)
			capture_tiers(out, &modes[i], tiers, routes[k]);
	}
}

/* The renderers of a comparison, the native one first. */
struct entry {
	char name[32];
	struct neu_renderer renderer;
};

struct entries {
	size_t nr;
	struct entry list[2 + NEU_TIERS * ARRAY_SIZE(upscaler_names)];
};

static void free_entries(struct entries *entries)
{
	size_t i;

	for (i = 0; i < entries->nr; i++)
		neu_renderer_destroy(&entries->list[i].renderer);
	free(entries);
}

DEFINE_FREE(entries, struct entries *, free_entries(_T))

/* The next entry, still to load. */
static __printf(2, 3) struct neu_renderer *add_entry(struct entries *entries,
						     const char *fmt, ...)
{
	struct entry *entry = &entries->list[entries->nr];
	va_list args;

	BUG_ON(entries->nr == ARRAY_SIZE(entries->list));
	entries->nr++;
	va_start(args, fmt);
	neu_vscnprintf(entry->name, sizeof(entry->name), fmt, args);
	va_end(args);
	return &entry->renderer;
}

/*
 * Every upscaler at every tier, from High down. Those without weights are left
 * out when @skip is set, and fail the case otherwise.
 */
static void add_upscalers(struct entries *entries, const struct mode *mode,
			  bool skip)
{
	enum neu_upscaler upscaler;
	struct neu_extent extent;
	char path[NEU_PATH];
	enum neu_tier tier;
	u32 i;
	u32 u;

	for (i = NEU_TIERS; i-- > 0;) {
		tier = neu_scale_tier_of_rung(i);
		extent = neu_scale_world(tier);
		model_path(path, tier);
		for (u = 0; u < ARRAY_SIZE(upscaler_names); u++) {
			upscaler = (enum neu_upscaler)u;
			if (skip && upscaler == NEU_UPSCALER_LEARNED &&
			    !neu_is_file(path))
				continue;
			load_upscaled(add_entry(entries, "%ux%u-%s",
						extent.width, extent.height,
						upscaler_names[u]),
				      mode, tier, upscaler);
		}
	}
}

/* Squared errors over the whole frame and over the weapon's corner. */
struct score {
	u64 frame;
	u64 corner;
};

static void add_score(struct score *score, const u8 *rgb, const u8 *native)
{
	size_t at;
	size_t y;

	score->frame += squared_error(rgb, native, RGB_BYTES);
	/* The weapon's corner: the right half of the bottom half. */
	for (y = HEIGHT / 2; y < HEIGHT; y++) {
		at = (y * WIDTH + WIDTH / 2) * 3;
		score->corner +=
			squared_error(rgb + at, native + at, WIDTH / 2 * 3);
	}
}

static void compare(const struct mode *mode, const char *out)
{
	enum { TICKS = 120, SETTLE = 8 };
	const double bytes = (double)(TICKS - SETTLE) * RGB_BYTES;
	struct entries *entries __free(entries) = neu_zalloc(sizeof(*entries));
	struct match *m __free(free) = new_match(0x5a5a1234, 1);
	struct neu_renderer *all[ARRAY_SIZE(entries->list)];
	struct score scores[ARRAY_SIZE(entries->list)] = {};
	struct neu_plan world_only = NEU_PLAN_INIT;
	const u8 *native;
	const u8 *rgb;
	size_t i;
	u32 t;

	load(add_entry(entries, "native"), mode, neu_plan_native);
	/* Only the world small, the meshes at 1080p; no tier uses this. */
	world_only.world = neu_scale_world(NEU_TIER_LOW);
	load(add_entry(entries, "640x360-world-only"), mode, world_only);
	add_upscalers(entries, mode, true);
	for (i = 0; i < entries->nr; i++)
		all[i] = &entries->list[i].renderer;
	for (t = 0; t < TICKS; t++) {
		step(m, all, entries->nr, NULL);
		native = neu_renderer_rgb24(all[0]).data;
		for (i = 0; i < entries->nr; i++) {
			rgb = neu_renderer_rgb24(all[i]).data;
			if (t >= SETTLE)
				add_score(&scores[i], rgb, native);
			if (t == 60 || (t >= 90 && t < 96))
				save_ppm(out, rgb, "%s-%s-%03u.ppm", mode->name,
					 entries->list[i].name, t);
		}
	}
	for (i = 0; i < entries->nr; i++)
		pr_info("%s %s: PSNR %.2f dB, weapon corner %.2f dB",
			mode->name, entries->list[i].name,
			psnr((double)scores[i].frame / bytes),
			psnr((double)scores[i].corner / (bytes / 4.0)));
}

/*
 * Each upscaler at each input extent against native 1080p on a held-out match:
 * PSNR over the whole frame and over the first-person weapon's corner.
 */
NEU_TEST_IGNORED(compare_upscalers)
{
	const char *out = shots();
	size_t i;

	for (i = 0; i < ARRAY_SIZE(modes); i++)
		compare(&modes[i], out);
}

/* Everybody stands still. */
static const struct neu_fighter_motion still[NEU_FIGHTERS];

/* A place to look at the weapon from. */
struct pose_view {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	float aim;
	bool fired;
	/*
	 * Ticks since the shot, and how far the player walked on since, in mm.
	 */
	u32 age;
	s32 walk;
};

static const struct pose_view pose_views[] = {
	{ "hip", { 2600, -6300, 30000 }, -3000, 0.0F, false, 0, 0 },
	{ "sight", { 2600, -6300, 30000 }, -3000, 1.0F, false, 0, 0 },
	{ "wall", { -1500, -19000, 20000 }, -4000, 0.0F, false, 0, 0 },
	{ "shot", { 2600, -6300, 30000 }, -3000, 0.0F, true, 0, 0 },
	{ "smoke", { 2600, -6300, 30000 }, -3000, 0.0F, true, 6, 450 },
};

/* The player alone in the map, at @pose. */
static void stand_alone(struct neu_round *round, struct neu_pose pose,
			s32 pitch)
{
	u32 i;

	neu_round_init(round);
	round->players[0].pose = pose;
	round->players[0].pitch = pitch;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
}

/* Draw one of the views above. Return the GPU's seconds. */
static double draw_pose(struct neu_renderer *renderer,
			const struct pose_view *v)
{
	struct neu_fighter *player;
	struct neu_team_view view;
	struct neu_round round;
	float yaw;

	stand_alone(&round, v->pose, v->pitch);
	view = (struct neu_team_view){
		.round = &round,
		.poses = still,
		.aim = v->aim,
	};
	player = &round.players[0];
	if (v->fired) {
		round.tick = 5;
		player->fired = true;
	}
	if (v->fired && v->age > 0) {
		neu_renderer_record_team_shots(renderer, &view);
		round.tick += v->age;
		player->fired = false;
		yaw = radians_float((float)v->pose.yaw / 1000.0F);
		player->pose.x += (s32)lroundf((float)v->walk * sinf(yaw));
		player->pose.z += (s32)lroundf((float)v->walk * cosf(yaw));
	}
	return draw(renderer, &view);
}

/* Output pixels the weapon's layer covers at all, and opaquely. */
struct coverage {
	size_t any;
	size_t opaque;
};

static struct coverage covered(struct neu_renderer *renderer, u32 copy)
{
	const u8 *texels = weapon_texels(renderer, copy);
	struct coverage n = {};
	u64 texel;
	size_t i;

	for (i = 0; i < PIXELS; i++) {
		texel = get_le_u64(texels + i * 8);
		n.any += texel != 0;
		n.opaque += half_to_float((u16)(texel >> 48)) >= 1.0F;
	}
	return n;
}

static double percent(size_t pixels)
{
	return 100.0 * (double)pixels / (double)PIXELS;
}

/* The share of the output that the weapon covers in each view. */
static void print_coverage(struct neu_renderer *renderer, const char *name,
			   u32 copy, const char *out)
{
	const struct pose_view *v;
	struct coverage n;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(pose_views); i++) {
		v = &pose_views[i];
		neu_renderer_reset_scene(renderer);
		draw_pose(renderer, v);
		n = covered(renderer, copy);
		CHECK_GT(n.any, 0);
		pr_info("%s %s: weapon covers %.2f%% of 1080p (%.2f%% opaque)",
			name, v->name, percent(n.any), percent(n.opaque));
		save_ppm(out, neu_renderer_rgb24(renderer).data,
			 "weapon-%s-%s.ppm", name, v->name);
	}
}

/* Over the comparison's match: running, firing, reloading, aiming. */
static void print_match_coverage(struct neu_renderer *renderer,
				 const char *name, u32 copy, const char *out)
{
	enum { TICKS = 120 };
	struct match *m __free(free) = new_match(0x5a5a1234, 1);
	struct coverage sum = {};
	struct coverage n;
	size_t most = 0;
	u32 t;

	neu_renderer_reset_scene(renderer);
	for (t = 0; t < TICKS; t++) {
		step(m, &renderer, 1, NULL);
		n = covered(renderer, copy);
		sum.any += n.any;
		sum.opaque += n.opaque;
		most = max(most, n.any);
		/* The turn reverses on tick 40. */
		if (t >= 38 && t < 46)
			save_ppm(out, neu_renderer_rgb24(renderer).data,
				 "weapon-%s-turn-%03u.ppm", name, t);
	}
	pr_info("%s match: weapon covers %.2f%% of 1080p on average (%.2f%% opaque), %.2f%% at most",
		name, percent(sum.any) / TICKS, percent(sum.opaque) / TICKS,
		percent(most));
}

/*
 * The time of the layer's pass: frames that draw it EXTRA more times,
 * interleaved with frames that draw it once.
 */
static void print_pass_time(struct neu_renderer *renderer, const char *name,
			    const struct pose_view *v)
{
	enum { EXTRA = 8, ROUNDS = 120, SETTLE = 20 };
	double frames[2][ROUNDS];
	double seconds;
	double once;
	double more;
	u32 k;

	neu_renderer_reset_scene(renderer);
	for (k = 0; k < 2 * ROUNDS + SETTLE; k++) {
		renderer->weapon.extra_weapon_passes = k % 2 == 0 ? 0 : EXTRA;
		seconds = draw_pose(renderer, v);
		if (k >= SETTLE)
			frames[k % 2][(k - SETTLE) / 2] = seconds * 1e3;
	}
	renderer->weapon.extra_weapon_passes = 0;
	once = median(frames[0], ROUNDS);
	more = median(frames[1], ROUNDS);
	pr_info("%s %s: frame median %.3f ms; weapon pass %.3f ms (%.3f ms with %d more)",
		name, v->name, once, (more - once) / EXTRA, more, EXTRA);
}

/* frameWeapon alone over that layer, ten dispatches per command buffer. */
static void print_blend_time(struct neu_renderer *renderer, const char *name)
{
	enum { ROUNDS = 120, SETTLE = 20, RUNS = 10 };
	const u32 scratch = alloc_buffer(renderer, RGB_BYTES);
	const struct neu_gpu *gpu = &renderer->gpu;
	double blends[ROUNDS - SETTLE];
	struct neu_pass pass;
	struct neu_err err;
	double seconds;
	u32 j;
	u32 k;

	for (k = 0; k < ROUNDS; k++) {
		@autoreleasepool {
			CHECK_OK(neu_gpu_begin(&pass, gpu, &err), &err);
			for (j = 0; j < RUNS; j++)
				neu_upscale_overlay(
					gpu, pass.enc,
					renderer->weapon.weapon_layer, scratch);
			CHECK_OK(neu_gpu_finish(&seconds, pass.cmd, pass.enc,
						&err),
				 &err);
		}
		if (k >= SETTLE)
			blends[k - SETTLE] = seconds * 1e3 / RUNS;
	}
	pr_info("%s: frameWeapon %.3f ms", name,
		median(blends, ARRAY_SIZE(blends)));
}

/*
 * Where the frame's time goes, per inspector stage, at the hip, in Neural
 * Shading or in Neural Radiance.
 */
static void print_stages(struct neu_renderer *renderer, const char *name,
			 bool volume)
{
	enum { FRAMES = 25, SETTLE = 5 };
	const size_t pages = volume ? NEU_PRACTICE_MEMORY_LAYERS :
				      NEU_PRACTICE_LAYERS;
	double stage[FRAMES - SETTLE];
	struct neu_preview preview;
	struct neu_err err;
	size_t page;
	u32 f;

	CHECK_OK(neu_renderer_use_volume(renderer, volume, &err), &err);
	for (page = 1; page <= pages; page++) {
		neu_renderer_inspect(renderer, page);
		for (f = 0; f < FRAMES; f++) {
			draw_pose(renderer, &pose_views[0]);
			CHECK(neu_renderer_preview(&preview, renderer));
			if (f >= SETTLE)
				stage[f - SETTLE] = preview.timing.gpu_ms;
		}
		pr_info("%s %s stage %s: median %.3f ms", name,
			volume ? "volume" : "frontline", preview.timing.name,
			median(stage, ARRAY_SIZE(stage)));
	}
	neu_renderer_inspect(renderer, 0);
}

/* The views at the High tier, where the weapon has no layer of its own. */
static void save_high_views(const struct mode *mode, const char *out)
{
	struct neu_renderer high __cleanup(neu_renderer_destroy) = {};
	size_t i;

	load(&high, mode, neu_scale_plan(NEU_TIER_HIGH));
	for (i = 0; i < ARRAY_SIZE(pose_views); i++) {
		neu_renderer_reset_scene(&high);
		draw_pose(&high, &pose_views[i]);
		save_ppm(out, neu_renderer_rgb24(&high).data,
			 "weapon-high-%s.ppm", pose_views[i].name);
	}
}

static void weigh_layer(const struct mode *mode, enum neu_tier tier,
			const char *name, const char *out)
{
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	u32 copy;

	load_upscaled(&renderer, mode, tier, NEU_UPSCALER_LEARNED);
	copy = alloc_buffer(&renderer, LAYER_BYTES);
	print_coverage(&renderer, name, copy, out);
	print_match_coverage(&renderer, name, copy, out);
	print_pass_time(&renderer, name, &pose_views[0]);
	print_pass_time(&renderer, name, &pose_views[3]);
	print_pass_time(&renderer, name, &pose_views[4]);
	print_blend_time(&renderer, name);
	print_stages(&renderer, name, false);
	print_stages(&renderer, name, true);
}

/*
 * The weapon layer of the Low and Minimum tiers (neu_plan_weapon_layer()): the
 * share of the output it covers in mesh_views' hip, sight and wall views, at
 * the shot and over the comparison's match, and the GPU time of its pass, timed
 * inside real frames by drawing it again, and of frameWeapon alone. Neural
 * Radiance. NEU_DISPLAY_SHOTS also saves the views at High, Low and Minimum.
 */
NEU_TEST_IGNORED(weapon_layer_cost)
{
	const struct mode *mode = &modes[1];
	const char *out = shots();

	if (out)
		save_high_views(mode, out);
	weigh_layer(mode, NEU_TIER_LOW, "low", out);
	weigh_layer(mode, NEU_TIER_MINIMUM, "minimum", out);
}

/*
 * One renderer draws every tick, the other the even ones only, whose motion
 * then spans two ticks. Odd ticks of the first are the true middle frames.
 */
struct pair {
	struct neu_renderer every;
	struct neu_renderer even;
};

static struct pair *load_pair(const struct mode *mode,
			      enum neu_upscaler upscaler)
{
	struct pair *pair = neu_zalloc(sizeof(*pair));

	load_upscaled(&pair->every, mode, NEU_TIER_LOW, upscaler);
	load_upscaled(&pair->even, mode, NEU_TIER_LOW, upscaler);
	chain(&pair->even)->track_motion = true;
	return pair;
}

static void free_pair(struct pair *pair)
{
	neu_renderer_destroy(&pair->every);
	neu_renderer_destroy(&pair->even);
	free(pair);
}

DEFINE_FREE(pair, struct pair *, free_pair(_T))

/* Tick @t of the match. True on a camera cut. */
static bool step_pair(struct match *m, struct pair *pair, u32 t)
{
	struct neu_renderer *const both[] = { &pair->every, &pair->even };

	if (t % 2 == 0)
		return step(m, both, 2, NULL);
	return step(m, both, 1, &pair->even);
}

static void capture_pair(const char *out, const struct mode *mode,
			 struct pair *pair, struct route route)
{
	enum { TICKS = 128, SETTLE = 8 };
	struct match *m __free(free) = new_match(route.seed, route.turn);
	const struct neu_upscale_chain *c = chain(&pair->even);
	struct capture capture;
	bool cut;
	u32 t;

	neu_renderer_reset_scene(&pair->every);
	neu_renderer_reset_scene(&pair->even);
	open_capture(&capture, out, mode, route.seed);
	for (t = 0; t < TICKS; t++) {
		cut = step_pair(m, pair, t);
		if (t < SETTLE)
			continue;
		if (t % 2 != 0) {
			save(capture.dir, neu_renderer_rgb24(&pair->every),
			     "%u.rgb", t);
			add_index(&capture, "%u %d 0\n", t, cut);
			continue;
		}
		save(capture.dir, neu_renderer_rgb24(&pair->even), "%u.rgb", t);
		save(capture.dir, neu_gpu_bytes(&pair->even.gpu, c->motion),
		     "%u.motion", t);
		add_index(&capture, "%u %d %d\n", t, cut, c->had_history);
	}
	close_capture(&capture);
}

/*
 * The training set of frame generation: the Low tier drawn on every tick and,
 * by a second renderer, on even ticks only. Never overwrites.
 */
NEU_TEST_IGNORED(capture_frame_generation_data)
{
	static const struct route routes[] = {
		{ 0x0badcafe, 1 },
		{ 0x0dec0de5, 2 },
	};
	char out[NEU_PATH];
	size_t i;
	size_t k;

	new_capture(out, "framegen-data-01");
	for (i = 0; i < ARRAY_SIZE(modes); i++) {
		struct pair *pair __free(pair) =
			load_pair(&modes[i], NEU_UPSCALER_BILINEAR);

		for (k = 0; k < ARRAY_SIZE(routes); k++)
			capture_pair(out, &modes[i], pair, routes[k]);
	}
}

/* A view to pan over. */
struct pan {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
};

static const struct pan pans[] = {
	{ "ceiling", { 1700, 2700, 95000 }, 54200 },
	{ "gallery", { 14000, 2520, 248000 }, 0 },
	{ "bays", { 0, -7160, 0 }, 0 },
	{ "lcd", { -17400, -6990, 90000 }, 0 },
};

/* What a pixel of the top half showed, and how it was changing. */
struct trend {
	s16 previous[PIXELS / 2];
	s16 slope[PIXELS / 2];
};

/* The second differences of one renderer. */
struct shimmer {
	u64 flashes;
	u64 energy;
	u64 pixels;
};

/* Add those of a frame, unless it is still to @settle. */
static void add_shimmer(struct shimmer *sum, struct trend *trend, const u8 *rgb,
			bool settle)
{
	u32 impulse;
	s16 speed;
	size_t i;
	s16 y;

	for (i = 0; i < ARRAY_SIZE(trend->previous); i++) {
		y = (s16)((rgb[i * 3] + 2 * rgb[i * 3 + 1] + rgb[i * 3 + 2]) /
			  4);
		speed = (s16)(y - trend->previous[i]);
		impulse = abs_diff_s32(speed, trend->slope[i]);
		if (!settle) {
			sum->energy += (u64)impulse * impulse;
			sum->flashes += impulse > 24;
			sum->pixels++;
		}
		trend->slope[i] = speed;
		trend->previous[i] = y;
	}
}

static void pan_over(struct shimmer *sum, struct entry *entry,
		     struct trend *trend, const struct pan *pan)
{
	struct neu_renderer *renderer = &entry->renderer;
	const u64 before = sum->flashes;
	struct neu_team_view view;
	struct neu_round round;
	s32 i;

	neu_renderer_reset_scene(renderer);
	neu_round_init(&round);
	round.players[0].pitch = pan->pitch;
	view = (struct neu_team_view){ .round = &round, .poses = still };
	memset(trend, 0, sizeof(*trend));
	for (i = 0; i < 36; i++) {
		round.tick = 1 + (u64)i;
		round.players[0].pose = pan->pose;
		round.players[0].pose.yaw += 11 * i;
		draw(renderer, &view);
		add_shimmer(sum, trend, neu_renderer_rgb24(renderer).data,
			    i < 4);
	}
	pr_info("%s %s: abrupt %llu", pan->name, entry->name,
		sum->flashes - before);
}

/*
 * The shimmer proxy of combined_frontline_pan for every finish: a slow constant
 * yaw pan, abrupt second differences of luma counted on the top half, where no
 * first-person mesh is. Neural Radiance, four views.
 */
NEU_TEST_IGNORED(upscaler_pan_stability)
{
	struct entries *entries __free(entries) = neu_zalloc(sizeof(*entries));
	struct trend *trend __free(free) = neu_alloc(sizeof(*trend));
	struct shimmer sums[ARRAY_SIZE(entries->list)] = {};
	const struct mode *mode = &modes[1];
	const struct shimmer *s;
	size_t i;
	size_t k;

	load(add_entry(entries, "native"), mode, neu_plan_native);
	add_upscalers(entries, mode, false);
	for (k = 0; k < ARRAY_SIZE(pans); k++) {
		for (i = 0; i < entries->nr; i++)
			pan_over(&sums[i], &entries->list[i], trend, &pans[k]);
	}
	for (i = 0; i < entries->nr; i++) {
		s = &sums[i];
		pr_info("%s: pan second difference RMS %.3f/255, abrupt %llu of %llu",
			entries->list[i].name,
			sqrt((double)s->energy / (double)s->pixels), s->flashes,
			s->pixels);
	}
	/*
	 * The learned upscaler is steadier than bilinear and the platform's at
	 * the same input size.
	 */
	for (k = 0; k < NEU_TIERS; k++) {
		s = &sums[1 + 3 * k];
		CHECK_LT(s[NEU_UPSCALER_LEARNED].flashes,
			 s[NEU_UPSCALER_BILINEAR].flashes);
		CHECK_LT(s[NEU_UPSCALER_LEARNED].flashes,
			 s[NEU_UPSCALER_PLATFORM].flashes);
	}
}

/* Ways to show an odd tick, and where they are measured. */
enum method { GENERATED, WARPED, HELD, BLENDED, METHODS };
enum region { FRAME, CORNER, DISOCCLUDED, REGIONS };

static const char *const method_names[METHODS] = {
	[GENERATED] = "generated",
	[WARPED] = "warped average",
	[HELD] = "hold previous",
	[BLENDED] = "50/50 blend",
};

/* The two generators, and what they read and write. */
struct studio {
	struct neu_generator generator;
	/* The generator with zero weights. */
	struct neu_generator average;
	u32 prev;
	u32 made;
	u32 warped;
};

/* The images of one odd tick. */
struct middle {
	const u8 *truth;
	const u8 *next;
	const u8 *shown[BLENDED];
	const u8 *motion;
	struct neu_plan plan;
};

struct errors {
	u64 squared[METHODS][REGIONS];
	u64 counts[REGIONS];
};

static void open_studio(struct studio *studio, struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	arena_path(path, "framegen-02/generator.neug");
	CHECK_OK(neu_generator_load(&studio->generator, &renderer->gpu, path,
				    &err),
		 &err);
	studio->average.weights =
		alloc_buffer(renderer, NEU_GENERATOR_WEIGHTS * 2);
	studio->prev = alloc_buffer(renderer, RGB_BYTES);
	studio->made = alloc_buffer(renderer, RGB_BYTES);
	studio->warped = alloc_buffer(renderer, RGB_BYTES);
}

/*
 * Write the tick between the one in @studio->prev and the last frame of
 * @renderer into @out. Return the GPU's milliseconds.
 */
static double generate(const struct neu_generator *generator,
		       const struct studio *studio,
		       struct neu_renderer *renderer, u32 out)
{
	const struct neu_plan plan = renderer->plan;
	const struct neu_gpu *gpu = &renderer->gpu;
	struct neu_pass pass;
	struct neu_err err;
	double seconds;

	@autoreleasepool {
		CHECK_OK(neu_gpu_begin(&pass, gpu, &err), &err);
		neu_generator_encode(generator, gpu, pass.enc, studio->prev,
				     renderer->rgb, chain(renderer)->motion,
				     plan.world, neu_plan_factor(plan), out);
		CHECK_OK(neu_gpu_finish(&seconds, pass.cmd, pass.enc, &err),
			 &err);
	}
	return seconds * 1e3;
}

/* The squared error of each method in the three channels of byte @at on. */
static void pixel_errors(u32 out[METHODS], const struct middle *m, size_t at)
{
	const u8 *held = m->shown[HELD];
	s32 got[METHODS];
	size_t i;
	u32 g;
	s32 d;

	memset(out, 0, METHODS * sizeof(*out));
	for (i = at; i < at + 3; i++) {
		for (g = 0; g < BLENDED; g++)
			got[g] = m->shown[g][i];
		/* Halves round up. */
		got[BLENDED] = (held[i] + m->next[i] + 1) / 2;
		for (g = 0; g < METHODS; g++) {
			d = got[g] - m->truth[i];
			out[g] += (u32)(d * d);
		}
	}
}

/*
 * Whether a pixel of the output shows what the previous frame hid: its motion
 * says so. A full frame is a whole number of times smaller than the output.
 */
static bool disoccluded(const struct middle *m, u32 x, u32 y)
{
	const u32 factor = neu_plan_factor(m->plan);
	const u8 *motion;
	size_t at;

	BUG_ON(factor == 0);
	at = (size_t)(y / factor) * m->plan.world.width + x / factor;
	motion = m->motion + at * 8;
	return half_to_float(get_le_u16(motion + 4)) > 0.5F;
}

/* Each method over the frame, the corner and the disoccluded pixels. */
static void add_errors(struct errors *errors, const struct middle *m)
{
	u32 pixel[METHODS];
	bool in[REGIONS];
	u32 g;
	u32 r;
	u32 x;
	u32 y;

	in[FRAME] = true;
	for (y = 0; y < HEIGHT; y++) {
		for (x = 0; x < WIDTH; x++) {
			in[CORNER] = y >= HEIGHT / 2 && x >= WIDTH / 2;
			in[DISOCCLUDED] = disoccluded(m, x, y);
			pixel_errors(pixel, m, ((size_t)y * WIDTH + x) * 3);
			for (r = 0; r < REGIONS; r++) {
				if (!in[r])
					continue;
				for (g = 0; g < METHODS; g++)
					errors->squared[g][r] += pixel[g];
				errors->counts[r] += 3;
			}
		}
	}
}

static double region_psnr(const struct errors *errors, enum method g,
			  enum region r)
{
	return psnr((double)errors->squared[g][r] / (double)errors->counts[r]);
}

static void print_errors(const char *mode, const struct errors *errors,
			 double *times, size_t nr)
{
	u32 g;

	for (g = 0; g < METHODS; g++)
		pr_info("%s %s: PSNR %.2f dB, weapon corner %.2f dB, disoccluded %.2f dB",
			mode, method_names[g], region_psnr(errors, g, FRAME),
			region_psnr(errors, g, CORNER),
			region_psnr(errors, g, DISOCCLUDED));
	pr_info("%s: %zu generated frames, %.2f%% disoccluded, generation median %.3f ms",
		mode, nr,
		100.0 * (double)errors->counts[DISOCCLUDED] /
			(double)errors->counts[FRAME],
		median(times, nr));
	/* Generation beats showing the previous frame again. */
	CHECK_GT(errors->squared[HELD][FRAME],
		 errors->squared[GENERATED][FRAME]);
}

static void judge_generation(const struct mode *mode, const char *out)
{
	enum { TICKS = 96, SETTLE = 8 };
	struct pair *pair __free(pair) = load_pair(mode, NEU_UPSCALER_LEARNED);
	struct match *m __free(free) = new_match(0x5eedf00d, 1);
	u8 *truth __free(free) = neu_zalloc(RGB_BYTES);
	const struct neu_gpu *gpu = &pair->even.gpu;
	struct studio studio = {};
	struct errors errors = {};
	double times[TICKS / 2];
	struct middle middle;
	size_t nr = 0;
	bool cut;
	u32 t;

	open_studio(&studio, &pair->even);
	middle = (struct middle){
		.truth = truth,
		.next = neu_renderer_rgb24(&pair->even).data,
		.shown = { neu_gpu_data(gpu, studio.made),
			   neu_gpu_data(gpu, studio.warped),
			   neu_gpu_data(gpu, studio.prev) },
		.motion = neu_gpu_data(gpu, chain(&pair->even)->motion),
		.plan = pair->even.plan,
	};
	for (t = 0; t < TICKS; t++) {
		cut = step_pair(m, pair, t);
		if (t % 2 == 1) {
			memcpy(truth, neu_renderer_rgb24(&pair->every).data,
			       RGB_BYTES);
			continue;
		}
		if (t >= SETTLE && !cut && chain(&pair->even)->had_history) {
			times[nr++] = generate(&studio.generator, &studio,
					       &pair->even, studio.made);
			generate(&studio.average, &studio, &pair->even,
				 studio.warped);
			add_errors(&errors, &middle);
			if (t >= 60 && t < 68) {
				save_ppm(out, middle.shown[GENERATED],
					 "%s-fg-generated-%03u.ppm", mode->name,
					 t - 1);
				save_ppm(out, truth, "%s-fg-true-%03u.ppm",
					 mode->name, t - 1);
			}
		}
		memcpy(neu_gpu_data(gpu, studio.prev), middle.next, RGB_BYTES);
	}
	print_errors(mode->name, &errors, times, nr);
}

/*
 * One-frame-ahead generation on the Low tier with the learned upscaler: a
 * renderer drawing even ticks only, whose motion spans two ticks, generates
 * each odd tick from its neighbours; another renderer draws the odd ticks for
 * real. PSNR against them over the frame, the weapon's corner and the
 * disoccluded pixels, against the warped average (the generator with zero
 * weights), holding the previous frame and a plain blend.
 */
NEU_TEST_IGNORED(frame_generation_quality)
{
	const char *out = shots();
	size_t i;

	for (i = 0; i < ARRAY_SIZE(modes); i++)
		judge_generation(&modes[i], out);
}
