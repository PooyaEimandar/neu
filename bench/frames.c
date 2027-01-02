/*
 * frame.<config>: the player's renderer over a scripted 3v3 Frontline match.
 * Each config is one player mode: frontline, frontline-volume for Neural
 * Radiance, or frontline-plain without networks. The setup calls mirror the
 * player's mode selection. 30 warm-up frames, then 600 timed ones. For each
 * timed frame:
 *
 *	gpu	the GPU time the renderer reports,
 *	call	the wall time of the render call, which waits for the GPU,
 *	cpu	call - gpu: encoding, submission and the wait's wake-up,
 *	encode	the time from the call until the frame is committed. It is the
 *		CPU's own work: nothing in it waits for the GPU.
 *
 * The check hashes the pixels of every frame, those of the warm-up too, so
 * identical checks mean two builds drew the same images.
 *
 * A config may end in @high, @medium, @low or @minimum: the renderer then draws
 * at that scale tier with the tier's plan (neu_scale_plan()). High and Medium
 * draw the world small and the meshes over it at 1080p; Low and Minimum draw
 * the frame small and the weapon over it. A further :bilinear, :platform or
 * :learned picks the upscaler, whose weights are in local/arena/upscale-02;
 * :world draws only the world small, upscaled by the platform, at any tier.
 * Without a suffix it loads the High tier. A final +raw uploads the
 * uncompressed RGBA8 material arrays in place of the embedded package, to
 * compare the two, and +bare leaves the weapon and the fighters out. Append
 * +damage for two cycles of case, turbine and fallen robot views, or
 * +chain for four cycles of a broken case taking out a lamp and an LCD.
 *
 * It draws with the backend that it is compiled for. The pictures that it can
 * write are the same frames on each: compare_backends.py holds them together.
 */
#include "bench.h"

#include <math.h>
#include <stdlib.h>

#include "neu/base/file.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel/materials.h"
#include "neu/scale/governor.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"

enum { WARMUP = 30, TIMED = 600 };

/* Ticks a round is shown after its end, and a fallen player its own fall. */
enum { AFTER_ROUND = 100, OWN_FALL = 34 };

struct config {
	/* The length of the name without what follows a plus. */
	size_t len;
	bool damage;
	bool chain;
	bool raw;
	bool bare;
	bool volume;
	bool plain;
	bool known;
	enum neu_tier tier;
	bool has_upscaler;
	enum neu_upscaler upscaler;
	bool world_only;
	float budget_ms;
};

struct timings {
	u64 check;
	size_t count;
	/* In milliseconds. */
	double gpu[TIMED];
	double call[TIMED];
	double cpu[TIMED];
	double encode[TIMED];
};

/* Xorshift. */
static u32 next(u32 *state, u32 n)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state % n;
}

/*
 * A scripted player: runs, strafes, turns back and forth through the same
 * headings, looks up and down, fires, reloads, toggles the gate, and aims down
 * the sights every other 70 ticks. Its vertical aim is @pitch now.
 */
static struct neu_command script(bool *aim, u32 *rng, u32 t, s32 pitch)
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
	command.turn = turn + (s32)next(rng, 201) - 100;
	command.pitch = clamp(pitches[phase / 60] - pitch, -2500, 2500);
	command.toggle = t % 150 == 75;
	/* No draw on a scripted shot: that keeps the script fixed. */
	command.fire = t % 23 == 4 || next(rng, 17) == 0;
	command.reload = t % 170 == 120;
	*aim = t / 70 % 2 == 1;
	return command;
}

/*
 * A hash of one frame, in four lanes of eight bytes. By the byte it would take
 * longer than the frame does.
 */
static u64 hash_frame(struct neu_bytes rgb)
{
	enum { LANES = 4 };
	u64 lanes[LANES] = { 0, 1, 2, 3 };
	u64 hash = BENCH_HASH_INIT;
	u64 words[LANES];
	size_t at;
	int i;

	BUG_ON(rgb.len % sizeof(words));
	for (at = 0; at < rgb.len; at += sizeof(words)) {
		memcpy(words, rgb.data + at, sizeof(words));
		for (i = 0; i < LANES; i++) {
			lanes[i] ^= words[i];
			lanes[i] *= UINT64_C(0x00000100000001b3);
			/* A product carries upwards only. */
			lanes[i] ^= lanes[i] >> 32;
		}
	}
	for (i = 0; i < LANES; i++)
		hash = bench_hash_u64(hash, lanes[i]);
	return hash;
}

static void add_timing(struct timings *t, double gpu, double call,
		       double encode)
{
	t->gpu[t->count] = gpu * 1e3;
	t->call[t->count] = call * 1e3;
	t->cpu[t->count] = (call - gpu) * 1e3;
	t->encode[t->count] = encode * 1e3;
	t->count++;
}

static void print_timings(const char *config, struct timings *t)
{
	const double gpu_p50 = bench_percentile(t->gpu, t->count, 0.5);
	const double gpu_p10 = bench_percentile(t->gpu, t->count, 0.1);
	const double call_p50 = bench_percentile(t->call, t->count, 0.5);
	const double cpu_p50 = bench_percentile(t->cpu, t->count, 0.5);
	const double encode_p50 = bench_percentile(t->encode, t->count, 0.5);

	pr_info("name=frame.%s check=%016llx gpu_p50_ms=%.4f gpu_p10_ms=%.4f call_p50_ms=%.4f cpu_p50_ms=%.4f encode_p50_ms=%.4f gpu_p95_ms=%.4f",
		config, (unsigned long long)t->check, gpu_p50, gpu_p10,
		call_p50, cpu_p50, encode_p50,
		bench_percentile(t->gpu, t->count, 0.95));
}

/* The match, and how its fighters are drawn. */
struct session {
	struct neu_squad squad;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	/* The fighter that looks. */
	u32 camera;
	/* Ticks since the round ended. */
	u16 extra;
	float walk;
	float sight;
};

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	struct session *s = ctx;

	return neu_fighters_hit_fallen(s->poses, NEU_FIGHTERS, ray);
}

/* Pose fighter @i after a tick, which it began at @old. */
static void pose_fighter(struct session *s, u32 i, struct neu_pose old,
			 bool aim)
{
	const struct neu_round *round = &s->squad.round;
	const struct neu_fighter *fighter = &round->players[i];
	struct neu_arena view;
	bool tracking;

	if (round->eliminated_by[i] != NEU_NOBODY) {
		neu_round_view(&view, round, round->eliminated_by[i], i);
		neu_fighters_hit_solid(&s->poses[i], old, &view);
	} else if (!fighter->alive) {
		neu_fighters_settle_with_cover(&s->poses[i], round->open,
					       round->damage.broken);
	}
	if (!fighter->alive)
		return;
	neu_round_view(&view, round, s->camera, i);
	view.fired[1] = fighter->fired;
	tracking = i == 0 ? aim && fighter->weapon.reload == 0 :
			    neu_squad_tracking(&s->squad, i);
	neu_fighters_advance(&s->poses[i], old, &view, tracking);
}

/* Follow a teammate once the player is down. True for another camera. */
static bool follow(struct session *s)
{
	const struct neu_round *round = &s->squad.round;
	u16 down;
	u32 id;

	if (round->players[s->camera].alive || round->result != NEU_PLAYING)
		return false;
	if (neu_fighters_down_ticks(&down, &s->poses[s->camera]) &&
	    down < OWN_FALL)
		return false;
	id = neu_round_follow(round, s->camera);
	if (id == NEU_NOBODY || id == s->camera)
		return false;
	s->camera = id;
	return true;
}

/* One tick of the match, or of its end. True for another camera. */
static bool step(struct session *s, struct neu_command command, bool aim)
{
	const struct neu_round *round = &s->squad.round;
	struct neu_fighter old[NEU_FIGHTERS];
	u32 i;

	if (round->result != NEU_PLAYING) {
		s->extra++;
		for (i = 0; i < NEU_FIGHTERS; i++)
			neu_fighters_settle_with_cover(&s->poses[i],
						       round->open,
						       round->damage.broken);
		return false;
	}
	memcpy(old, round->players, sizeof(old));
	neu_squad_step_with_fallen(&s->squad, command, hit_fallen, s);
	for (i = 0; i < NEU_FIGHTERS; i++)
		pose_fighter(s, i, old[i].pose, aim);
	return follow(s);
}

/* Start a new round. The walk and the sights go on. */
static void restart(struct session *s, u32 seed)
{
	neu_squad_init(&s->squad, seed, NULL);
	memset(s->poses, 0, sizeof(s->poses));
	s->camera = 0;
	s->extra = 0;
}

/* The renderer calls it between the commit and the wait. */
static void note_commit(void *ctx, neu_queue_t queue, neu_buffer_t frame)
{
	double *committed = ctx;

	(void)queue;
	(void)frame;
	*committed = bench_now();
}

/* The other fighters of a view, taken out of its round. */
struct empty_field {
	struct neu_round round;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
};

static void leave_out_fighters(struct neu_team_view *view,
			       struct empty_field *empty)
{
	u32 i;

	empty->round = *view->round;
	empty->poses[view->camera] = view->poses[view->camera];
	for (i = 0; i < NEU_FIGHTERS; i++) {
		empty->round.players[i].fired = false;
		if (i == view->camera)
			continue;
		empty->round.players[i].alive = false;
		empty->poses[i].has_fall = false;
	}
	view->round = &empty->round;
	view->poses = empty->poses;
}

/* With one index for all corners, no triangle of the weapon has an area. */
static void leave_out_weapon(const struct neu_renderer *renderer)
{
	const u32 indices = renderer->weapon.gun.indices;
	const size_t len = neu_gpu_len(&renderer->gpu, indices);
	u8 *zeros __free(free) = neu_zalloc(len);

	neu_gpu_write(&renderer->gpu, indices, zeros, len);
}

/* The RGB24 image of the last frame, in @store where the GPU shares nothing. */
static struct neu_bytes picture(const struct neu_renderer *renderer,
				struct neu_blob *store)
{
#if defined(NEU_GPU_METAL)
	(void)store;
	return neu_renderer_rgb24(renderer);
#else
	const size_t pixels = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT;
	struct neu_err err;
	size_t i;

	neu_blob_resize(store, pixels * NEU_PIXEL_BYTES);
	bench_need(neu_gpu_read(store->data, &renderer->gpu, renderer->rgb,
				store->len, &err),
		   &err);
	/* Each pixel has a word, whose last byte is empty. */
	for (i = 1; i < pixels; i++)
		memmove(store->data + 3 * i, store->data + NEU_PIXEL_BYTES * i,
			3);
	return neu_bytes(store->data, 3 * pixels);
#endif
}

/* Write a frame as a PPM file, which is a line of text and the pixels. */
static void write_picture(const char *folder, size_t frame,
			  struct neu_bytes rgb)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	char path[NEU_PATH];
	char text[32];
	struct neu_err err;

	neu_scnprintf(text, sizeof(text), "P6 %d %d 255\n", NEU_OUTPUT_WIDTH,
		      NEU_OUTPUT_HEIGHT);
	neu_blob_append(&file, text, strlen(text));
	neu_blob_append(&file, rgb.data, rgb.len);
	neu_scnprintf(text, sizeof(text), "%04zu.ppm", frame);
	bench_need(neu_path_join(path, folder, text, &err), &err);
	bench_need(neu_write_file(path, file.data, file.len, &err), &err);
}

/* Repeat the same three close views. Include partial and full damage,
 * the spinning and stalled rotor, and the rifle in the fallen mesh. */
static void damage_view(struct session *s, u32 frame, u32 seed, bool chain)
{
	static const struct neu_pose camera[] = { { -2375, -5400, 0 },
						  { 5500, 0, 90000 },
						  { -2700, -4950, 76000 },
						  { -6650, -8134, 270000 } };
	static const s32 pitch[] = { -16000, -12000, -24000, 3000 };
	static const s32 shot[] = { -9000, -3900, 0, -15300 };
	const u32 scene = chain ? 3 : frame / 100 % 3;
	const u32 tick = frame % (chain ? 150 : 100);
	struct neu_round *round = &s->squad.round;
	struct neu_impact hit;
	struct neu_arena game;
	u32 i;

	if (!tick) {
		restart(s, seed);
		for (i = 1; i < NEU_FIGHTERS; i++)
			round->players[i].alive = false;
		round->open = true;
		round->players[0].pose = camera[scene];
		round->players[0].pitch = pitch[scene];
		if (scene == 2) {
			neu_arena_battle(&game);
			game.players[0] = (struct neu_pose){ 0, -6650, 0 };
			game.players[1] = (struct neu_pose){ 0, -4300, 180000 };
			game.open = true;
			neu_fighters_hit_solid(&s->poses[1], game.players[1],
					       &game);
		}
	}
	round->tick = tick;
	neu_damage_advance(&round->damage, tick);
	if (scene == 2) {
		neu_fighters_settle(&s->poses[1], true);
	} else if (tick % 16 == 2 && tick < 64) {
		struct neu_pose at = camera[scene];
		if (scene == 1)
			at.z = tick < 32 ? -795 : 795;
		neu_damage_miss(&hit, at, shot[scene], true,
				round->damage.broken, tick);
		neu_damage_apply(&round->damage, &hit);
	}
	/* A camera or geometry change must not silently benchmark a miss. */
	if (chain && tick == 103)
		BUG_ON(round->damage.n_wrecks != 1);
}

/* Frontline 3v3, the camera following a teammate once its player is down. */
static void play(struct neu_renderer *renderer, u32 seed,
		 const struct config *config, struct timings *t,
		 const char *folder, size_t every)
{
	struct empty_field *empty __free(free) = neu_zalloc(sizeof(*empty));
	struct session *s __free(free) = neu_zalloc(sizeof(*s));
	struct neu_blob store __cleanup(neu_blob_free) = {};
	const struct neu_round *round = &s->squad.round;
	struct neu_command command;
	struct neu_team_view view;
	struct neu_bytes rgb;
	struct neu_pose from;
	struct neu_pose to;
	struct neu_err err;
	u32 rng = seed;
	double committed;
	double start;
	double call;
	double gpu;
	float target;
	size_t frame;
	bool aim;

	struct neu_governor raster;
	if (config->budget_ms > 0)
		neu_governor_world(&raster, renderer->world, config->budget_ms);
	if (config->damage) {
		bench_need(neu_fighters_prepare_armor(&err), &err);
		if (!config->bare)
			bench_need(neu_renderer_warm_fall(renderer, &err),
				   &err);
	}
	restart(s, seed);
	for (frame = 0; frame < WARMUP + TIMED; frame++) {
		if (config->damage) {
			const u32 f = frame < WARMUP ? (u32)frame :
						       (u32)frame - WARMUP;
			if (!(f % (config->chain ? 150 : 100)))
				neu_renderer_reset_scene(renderer);
			damage_view(s, f, seed, config->chain);
		} else {
			if (s->extra == AFTER_ROUND) {
				restart(s, seed + (u32)frame);
				neu_renderer_reset_scene(renderer);
			}
			from = round->players[s->camera].pose;
			command = script(&aim, &rng, (u32)round->tick,
					 round->players[0].pitch);
			if (step(s, command, aim))
				neu_renderer_reset_motion(renderer);
			target = aim && round->players[s->camera].weapon
								 .reload == 0 ?
					 1.0F :
					 0.0F;
			s->sight += clamp(target - s->sight, -0.2F, 0.2F);
			to = round->players[s->camera].pose;
			s->walk += hypotf((float)(to.x - from.x),
					  (float)(to.z - from.z)) *
				   0.0028F;
		}
		view = (struct neu_team_view){
			.round = round,
			.camera = s->camera,
			.poses = s->poses,
			.extra_ticks = s->extra,
			.walk = s->walk,
			.aim = s->sight,
		};
		if (config->bare)
			leave_out_fighters(&view, empty);
		neu_renderer_record_team_shots(renderer, &view);
		start = bench_now();
		bench_need(neu_renderer_render_team_queued(&gpu, renderer,
							   &view, note_commit,
							   &committed, &err),
			   &err);
		call = bench_now() - start;
		if (config->budget_ms > 0 && gpu > 0) {
			const u32 old = raster.rung;
			if (neu_governor_record(&raster, (float)(gpu * 1000)) !=
			    old) {
				struct neu_extent size =
					neu_governor_extent(&raster);
				neu_renderer_raster(renderer, size);
				pr_info("raster=%ux%u after_frame=%zu",
					(u32)size.width, (u32)size.height,
					frame);
			}
		}
		rgb = picture(renderer, &store);
		t->check = bench_hash_u64(t->check, hash_frame(rgb));
		if (frame >= WARMUP)
			add_timing(t, gpu, call, committed - start);
		if (folder && frame % every == 0)
			write_picture(folder, frame, rgb);
	}
}

static bool equals(const char *text, size_t len, const char *with)
{
	return len == strlen(with) && memcmp(text, with, len) == 0;
}

/* What follows the colon: the upscaler, or the world alone. */
static bool parse_choice(struct config *config, const char *text, size_t len)
{
	config->has_upscaler = true;
	if (equals(text, len, "bilinear")) {
		config->upscaler = NEU_UPSCALER_BILINEAR;
	} else if (equals(text, len, "platform")) {
		config->upscaler = NEU_UPSCALER_PLATFORM;
	} else if (equals(text, len, "learned")) {
		config->upscaler = NEU_UPSCALER_LEARNED;
	} else if (equals(text, len, "world")) {
		config->has_upscaler = false;
		config->world_only = true;
	} else {
		pr_err("unknown upscaler: %.*s (use bilinear, platform, learned or world)",
		       (int)len, text);
		return false;
	}
	return true;
}

/* What follows the @: the tier. */
static bool parse_tier(struct config *config, const char *text, size_t len)
{
	if (equals(text, len, "high")) {
		config->tier = NEU_TIER_HIGH;
	} else if (equals(text, len, "medium")) {
		config->tier = NEU_TIER_MEDIUM;
	} else if (equals(text, len, "low")) {
		config->tier = NEU_TIER_LOW;
	} else if (equals(text, len, "minimum")) {
		config->tier = NEU_TIER_MINIMUM;
	} else {
		pr_err("unknown tier: %.*s (use @high, @medium, @low or @minimum)",
		       (int)len, text);
		return false;
	}
	return true;
}

/* Take "+<word>" from the end of a name of @len bytes. */
static bool take_word(const char *name, size_t *len, const char *word)
{
	const size_t own = strlen(word);

	if (*len < own || memcmp(name + *len - own, word, own) != 0)
		return false;
	*len -= own;
	return true;
}

/* Read <mode>[@<tier>[:<choice>]][+raw][+bare]. The mode is checked later. */
static bool parse(struct config *config, const char *name)
{
	size_t len = strlen(name);
	const char *colon;
	const char *tier;
	size_t mode;

	*config = (struct config){ .tier = NEU_TIER_HIGH };
	config->chain = take_word(name, &len, "+chain");
	config->damage = config->chain || take_word(name, &len, "+damage");
	config->bare = take_word(name, &len, "+bare");
	config->raw = take_word(name, &len, "+raw");
	mode = len;
	config->len = len;
	tier = memchr(name, '@', len);
	if (tier) {
		mode = (size_t)(tier - name);
		tier++;
		len -= mode + 1;
		colon = memchr(tier, ':', len);
		if (colon) {
			if (!parse_choice(config, colon + 1,
					  (size_t)(tier + len - colon - 1)))
				return false;
			len = (size_t)(colon - tier);
		}
		if (!parse_tier(config, tier, len))
			return false;
	}
	config->volume = equals(name, mode, "frontline-volume");
	config->plain = equals(name, mode, "frontline-plain");
	config->known = config->volume || config->plain ||
			equals(name, mode, "frontline");
	return true;
}

static struct neu_plan plan_of(const struct config *config)
{
	struct neu_plan plan = neu_scale_plan(config->tier);

	if (config->has_upscaler)
		plan.upscaler = config->upscaler;
	if (config->world_only) {
		plan.full_frame = false;
		plan.upscaler = NEU_UPSCALER_PLATFORM;
	}
	return plan;
}

/* The path of a model below <local>/arena. */
static const char *model(char path[NEU_PATH], const char *local,
			 const char *name)
{
	char arena[NEU_PATH];
	struct neu_err err;

	bench_need(neu_path_join(arena, local, "arena", &err), &err);
	bench_need(neu_path_join(path, arena, name, &err), &err);
	return path;
}

static void load_renderer(struct neu_renderer *renderer,
			  const struct config *config, const char *local)
{
	const struct neu_plan plan = plan_of(config);
	char weights[NEU_UPSCALE_NAME + sizeof("upscale-02/")];
	char path[NEU_PATH];
	struct neu_err err;

	bench_need(neu_renderer_load(renderer,
				     model(path, local,
					   "frontline-light-01/light.neul"),
				     plan, &err),
		   &err);
	if (plan.upscaler == NEU_UPSCALER_LEARNED) {
		neu_upscale_weights_file(weights, neu_plan_ratio(plan));
		bench_need(neu_renderer_load_upscaler(
				   renderer, model(path, local, weights), &err),
			   &err);
	}
	if (config->has_upscaler && neu_renderer_chain(renderer))
		bench_need(neu_upscale_chain_use(neu_renderer_chain(renderer),
						 config->upscaler, &err),
			   &err);
}

/*
 * The player stages Neural Radiance in its menu, then switches the selected
 * mode on.
 */
static void select_mode(struct neu_renderer *renderer,
			const struct config *config, const char *local)
{
	char path[NEU_PATH];
	struct neu_err err;

	bench_need(neu_renderer_load_frontline(
			   renderer,
			   model(path, local, "frontline-07/map.neum"), &err),
		   &err);
	bench_need(neu_renderer_prepare_volume(
			   renderer,
			   model(path, local, "frontline-volume-01/world.neuv"),
			   &err),
		   &err);
	if (config->volume)
		bench_need(neu_renderer_use_volume(renderer, true, &err), &err);
	if (config->plain)
		neu_renderer_use_networks(renderer, false);
}

int bench_frames(const char *name, const char *local, const char *folder,
		 size_t every)
{
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct timings *t __free(free) = neu_zalloc(sizeof(*t));
	struct config config;

	if (!parse(&config, name))
		return 2;
	if (!config.known) {
		pr_err("unknown frame config: %.*s", (int)config.len, name);
		return 2;
	}
	const char *budget = getenv("NEU_FRAME_BUDGET_MS");
	if (budget) {
		char *end;
		config.budget_ms = strtof(budget, &end);
		if (*end ||
		    !(config.budget_ms > 0 && config.budget_ms <= 1000)) {
			pr_err("NEU_FRAME_BUDGET_MS expects milliseconds above 0 and up to 1000");
			return 2;
		}
	}
	t->check = BENCH_HASH_INIT;
	NEU_POOL {
		neu_materials_use_raw(config.raw ? neu_materials_raw() : NULL);
		load_renderer(&renderer, &config, local);
		select_mode(&renderer, &config, local);
		if (config.bare)
			leave_out_weapon(&renderer);
		play(&renderer, config.volume ? 0x6789abcd : 0x3456789a,
		     &config, t, folder, every);
		neu_materials_use_raw(NULL);
	}
	/* Keep logging out of the measured loop and preserve frame order
	 * before the percentile calculations sort the samples. */
	if (getenv("NEU_FRAME_TRACE")) {
		for (size_t i = 0; i < t->count; i++)
			pr_info("frame=%zu gpu_ms=%.4f call_ms=%.4f encode_ms=%.4f",
				i, t->gpu[i], t->call[i], t->encode[i]);
	}
	print_timings(name, t);
	return 0;
}

int bench_shader_text(const char *name)
{
	u64 hash = BENCH_HASH_INIT;
	struct neu_plan plan;
	size_t bytes = 0;
	double start;
	size_t len;
	u32 tier;

	start = bench_now();
	for (tier = 0; tier < NEU_TIERS; tier++) {
		plan = neu_scale_plan((enum neu_tier)tier);
		char *text __free(free) = neu_practice_shader_source(
			plan.world, neu_plan_frame(plan));

		len = strlen(text);
		hash = bench_hash_bytes(hash, neu_bytes(text, len));
		bytes += len;
	}
	pr_info("name=%s check=%016llx bytes=%zu ms=%.3f", name,
		(unsigned long long)hash, bytes, (bench_now() - start) * 1e3);
	return 0;
}
