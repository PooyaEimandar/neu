/*
 * Scale tiers: Neural Shading and Neural Radiance drawn at the Medium, Low and
 * Minimum world extents in lockstep with the High tier, the world prelude of
 * each tier, and the training captures that stay High-only.
 */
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
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
#include "test.h"

enum {
	FRAMES = 120,
	/* The bytes of the RGB24 display. */
	RGB_BYTES = 3 * NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT
};

/*
 * High first: it is the reference of the lower tiers. Low and Minimum draw the
 * whole frame at their extent and upscale it (neu_scale_plan()); without the
 * learned weights loaded they finish bilinear.
 */
static const struct {
	enum neu_tier tier;
	const char *name;
	const char *radiance;
} tiers[] = {
	{ NEU_TIER_HIGH, "High", "Neural Radiance 720p" },
	{ NEU_TIER_MEDIUM, "Medium", "Neural Radiance 576p" },
	{ NEU_TIER_LOW, "Low", "Neural Radiance 360p" },
	{ NEU_TIER_MINIMUM, "Minimum", "Neural Radiance 216p" },
};

enum { TIERS = ARRAY_SIZE(tiers) };

static void check_text(const char *text, const char *expected)
{
	CHECK_STREQ(text, expected);
}

/* Fail unless @text has every one of the @nr lines. */
static void check_lines(const char *text, const char *const *lines, size_t nr)
{
	size_t i;

	for (i = 0; i < nr; i++) {
		if (!strstr(text, lines[i]))
			neu_test_fail(__FILE__, __LINE__, "missing %s",
				      lines[i]);
	}
}

NEU_TEST(world_prelude_per_tier)
{
	/* At High every macro is the literal the kernels were written with. */
	static const char expected[] =
		"// The world extent of this tier. At High each macro is the original literal.\n"
		"#define NEU_WORLD_W 1280\n#define NEU_WORLD_H 720\n"
		"#define NEU_WORLD_LAST_X 1279\n#define NEU_WORLD_LAST_Y 719\n"
		"#define NEU_WORLD_WF 1280.f\n"
		"#define NEU_WORLD_W2 640\n#define NEU_WORLD_H2 360\n"
		"#define NEU_WORLD_CX 639.5f\n#define NEU_WORLD_CY 359.5f\n"
		"#define NEU_WORLD_W4 320\n#define NEU_GLOW_ROW 5120\n"
		"#define NEU_WORLD_W8 160\n#define NEU_WORLD_H8 90\n"
		"#define NEU_FRAME_W 1920\n#define NEU_FRAME_H 1080\n"
		"#define NEU_WORLD_PER_OUTPUT (2.f/3.f)\n"
		"#define NEU_PREVIEW_TAP(v) v*4+2\n";
	static const char *const medium_lines[] = {
		"#define NEU_WORLD_W 1024\n",
		"#define NEU_WORLD_LAST_Y 575\n",
		"#define NEU_WORLD_WF 1024.f\n",
		"#define NEU_WORLD_CX 511.5f\n",
		"#define NEU_WORLD_CY 287.5f\n",
		"#define NEU_GLOW_ROW 4096\n",
		"#define NEU_WORLD_PER_OUTPUT (8.f/15.f)\n",
		"#define NEU_PREVIEW_TAP(v) (v*16+8)/5\n",
	};
	static const char *const low_lines[] = {
		"#define NEU_WORLD_W 640\n",
		"#define NEU_WORLD_H 360\n",
		"#define NEU_WORLD_W4 160\n",
		"#define NEU_WORLD_W8 80\n",
		"#define NEU_WORLD_H8 45\n",
		"#define NEU_WORLD_PER_OUTPUT (1.f/3.f)\n",
		"#define NEU_PREVIEW_TAP(v) v*2+1\n",
	};
	/* A full frame: the meshes draw at the world extent, one pixel each. */
	static const char *const full_lines[] = {
		"#define NEU_WORLD_W 384\n",
		"#define NEU_WORLD_H 216\n",
		"#define NEU_WORLD_H8 27\n",
		"#define NEU_FRAME_W 384\n",
		"#define NEU_FRAME_H 216\n",
		"#define NEU_WORLD_PER_OUTPUT (1.f/1.f)\n",
		"#define NEU_PREVIEW_TAP(v) (v*6+3)/5\n",
	};
	const struct neu_extent low_world = neu_scale_world(NEU_TIER_LOW);
	const struct neu_plan minimum = neu_scale_plan(NEU_TIER_MINIMUM);
	char *high __free(free) = neu_practice_world_prelude(
		neu_scale_world(NEU_TIER_HIGH), neu_output);
	char *medium __free(free) = neu_practice_world_prelude(
		neu_scale_world(NEU_TIER_MEDIUM), neu_output);
	char *low __free(free) =
		neu_practice_world_prelude(low_world, neu_output);
	char *full __free(free) = neu_practice_world_prelude(
		minimum.world, neu_plan_frame(minimum));
	char *a __free(free) =
		neu_practice_shader_source(neu_trained, neu_output);
	char *b __free(free) =
		neu_practice_shader_source(low_world, neu_output);

	check_text(high, expected);
	check_lines(medium, medium_lines, ARRAY_SIZE(medium_lines));
	check_lines(low, low_lines, ARRAY_SIZE(low_lines));
	check_lines(full, full_lines, ARRAY_SIZE(full_lines));
	/*
	 * The preview tap is floor((v + 0.5) * world / 320) and stays inside
	 * the world: the last column of the Medium preview reads world column
	 * 1022.
	 */
	CHECK_EQ((319 * 16 + 8) / 5, 1022);
	CHECK_EQ((179 * 16 + 8) / 5, 574);
	/* Only the prelude differs between tiers. */
	CHECK(neu_str_starts(a, high));
	CHECK(neu_str_starts(b, low));
	CHECK(neu_streq(a + strlen(high), b + strlen(low)));
}

/* Below the folder of trained models. */
static void local_path(char out[NEU_PATH], const char *name)
{
	struct neu_err err;
	char arena[NEU_PATH];

	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

static void load(struct neu_renderer *renderer, enum neu_tier tier)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path, neu_scale_plan(tier), &err),
		 &err);
}

static void load_frontline(struct neu_renderer *renderer, enum neu_tier tier)
{
	struct neu_err err;
	char path[NEU_PATH];

	load(renderer, tier);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
}

/* Stage Neural Radiance as the player does in its menu, and enter it. */
static void load_field(struct neu_renderer *renderer, enum neu_tier tier,
		       bool enter)
{
	struct neu_err err;
	char path[NEU_PATH];

	load_frontline(renderer, tier);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
	if (enter)
		CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

/* What one tier drew over the session. */
struct stats {
	bool temporal[FRAMES];
	bool recall[FRAMES];
	/* World pixels the temporal resolve and the recall changed, summed. */
	size_t blended;
	size_t recalled;
	/* Squared RGB24 error against the High frame of the tick, summed. */
	double squared;
	/* The lowest PSNR of a frame. */
	double worst;
};

/* The renderers of one session, which draw the same frames. */
struct session {
	struct neu_renderer renderers[TIERS];
	struct stats stats[TIERS];
};

static void session_free(struct session **session)
{
	size_t t;

	for (t = 0; *session && t < TIERS; t++)
		neu_renderer_destroy(&(*session)->renderers[t]);
	free(*session);
}

/* Whether no half float of @bytes is an infinity or a NaN. */
static bool all_finite(const u8 *data, size_t len)
{
	size_t i;

	for (i = 1; i < len; i += 2) {
		if ((data[i] & 0x7c) == 0x7c)
			return false;
	}
	return true;
}

/* Pixels whose 8-byte half4 differs. */
static size_t changed(const u8 *a, const u8 *b, size_t pixels)
{
	size_t n = 0;
	size_t i;

	for (i = 0; i < pixels; i++)
		n += get_le_u64(a + 8 * i) != get_le_u64(b + 8 * i);
	return n;
}

static double psnr(double mse)
{
	return mse > 0.0 ? 10.0 * log10(255.0 * 255.0 / mse) : HUGE_VAL;
}

/* A presented frame that is neither black nor flat, against that of High. */
static void observe_display(const u8 *rgb, struct stats *stats, const u8 *high)
{
	double squared = 0.0;
	u64 sum = 0;
	u8 lo = 255;
	u8 hi = 0;
	double d;
	size_t i;

	for (i = 0; i < RGB_BYTES; i++) {
		sum += rgb[i];
		lo = min(lo, rgb[i]);
		hi = max(hi, rgb[i]);
		d = (double)rgb[i] - (double)high[i];
		squared += d * d;
	}
	CHECK_GT((double)sum / RGB_BYTES, 4.0);
	CHECK_GT(hi - lo, 48);
	stats->squared += squared;
	stats->worst = min(stats->worst, psnr(squared / RGB_BYTES));
}

/*
 * The checks of one drawn frame: finite world light, the presented image, which
 * history paths ran and what they changed.
 */
static void observe(const struct neu_renderer *r, struct stats *stats,
		    const u8 *high, size_t frame)
{
	const struct neu_gpu *gpu = &r->gpu;
	const size_t pixels = neu_extent_pixels(r->world);
	const u8 *light = neu_gpu_data(gpu, r->light);
	const u8 *output;

	CHECK_EQ(neu_gpu_len(gpu, r->light), pixels * 8);
	CHECK(all_finite(light, pixels * 8));
	observe_display(neu_renderer_rgb24(r).data, stats, high);
	stats->temporal[frame] = r->has_history && r->history.has_source;
	if (stats->temporal[frame])
		stats->blended += changed(neu_gpu_data(gpu, r->history.raw),
					  light, pixels);
	stats->recall[frame] = neu_renderer_recalled_view(r);
	if (stats->recall[frame]) {
		output = neu_gpu_data(gpu, r->memory.output);
		CHECK(all_finite(output, pixels * 8));
		stats->recalled += changed(light, output, pixels);
	}
}

/* Every tier has drawn the frame. */
static void measure(struct session *s, size_t frame)
{
	const struct neu_bytes high = neu_renderer_rgb24(&s->renderers[0]);
	size_t t;

	CHECK_EQ(high.len, RGB_BYTES);
	for (t = 0; t < TIERS; t++)
		observe(&s->renderers[t], &s->stats[t], high.data, frame);
}

static u32 rng_next(u32 *state, u32 n)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state % n;
}

/*
 * The scripted player of the frame benchmark: runs, strafes, turns back and
 * forth, looks up and down, fires, reloads and toggles the gate.
 */
static struct neu_command script(bool *aim, u32 *rng, u32 t, s32 pitch)
{
	static const s32 pitches[] = { -4000, -9000, 2000, -6000 };
	static const s8 forward[] = { 1, 1, 0, -1 };
	static const s8 strafe[] = { 0, 1, -1 };
	const u32 phase = t % 240;
	struct neu_command cmd = {};
	s32 turn = -2400;

	if (phase < 40)
		turn = 1800;
	else if (phase < 80)
		turn = -1800;
	else if (phase < 120)
		turn = 0;
	else if (phase < 170)
		turn = 2400;
	cmd.forward = forward[t / 50 % 4];
	cmd.strafe = strafe[t / 30 % 3];
	cmd.walk = t / 90 % 2 == 1;
	cmd.turn = turn + (s32)rng_next(rng, 201) - 100;
	cmd.pitch = clamp(pitches[phase / 60] - pitch, -2500, 2500);
	cmd.toggle = t % 150 == 75;
	cmd.fire = t % 23 == 4 || rng_next(rng, 17) == 0;
	cmd.reload = t % 170 == 120;
	*aim = t / 70 % 2 == 1;
	return cmd;
}

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	return neu_fighters_hit_fallen(ctx, NEU_FIGHTERS, ray);
}

/* One tick of the round, seen by @camera. */
static void step_team(struct neu_squad *squad, struct neu_fighter_motion *poses,
		      struct neu_command cmd, bool aim, u32 camera)
{
	const struct neu_round *r = &squad->round;
	struct neu_fighter old[NEU_FIGHTERS];
	struct neu_arena actor;
	bool tracking;
	u32 i;

	memcpy(old, r->players, sizeof(old));
	neu_squad_step_with_fallen(squad, cmd, hit_fallen, poses);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (r->eliminated_by[i] != NEU_NOBODY) {
			neu_round_view(&actor, r, r->eliminated_by[i], i);
			neu_fighters_hit(&poses[i], old[i].pose, &actor);
		} else if (!r->players[i].alive) {
			neu_fighters_settle_with_cover(&poses[i], r->open,
						       r->damage.broken);
		}
		if (!r->players[i].alive)
			continue;
		neu_round_view(&actor, r, camera, i);
		actor.fired[1] = r->players[i].fired;
		tracking = i == 0 ? aim && r->players[0].weapon.reload == 0 :
				    neu_squad_tracking(squad, i);
		neu_fighters_advance(&poses[i], old[i].pose, &actor, tracking);
	}
}

/* The fighter to look through next: a teammate once @camera lies still. */
static u32 follow(const struct neu_round *round,
		  const struct neu_fighter_motion *poses, u32 camera)
{
	u16 down;
	u32 id;

	if (round->players[camera].alive || round->result != NEU_PLAYING)
		return camera;
	if (neu_fighters_down_ticks(&down, &poses[camera]) && down < 34)
		return camera;
	id = neu_round_follow(round, camera);
	return id == NEU_NOBODY ? camera : id;
}

static void draw_team(struct neu_renderer *r, const struct neu_team_view *view)
{
	struct neu_err err;

	CHECK_OK(neu_renderer_render_team_queued(NULL, r, view, NULL, NULL,
						 &err),
		 &err);
}

/* Frontline 3v3, the camera following a teammate once its player is down. */
static void play_team(struct session *s, u32 seed)
{
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	const struct neu_round *round = &squad->round;
	struct neu_team_view view = { .round = round, .poses = poses };
	struct neu_command cmd;
	struct neu_pose next;
	struct neu_pose eye;
	size_t frame, t;
	float target;
	u32 rng = seed;
	u32 camera;
	bool aim;
	u32 i;

	neu_squad_init(squad, seed, NULL);
	for (frame = 0; frame < FRAMES; frame++) {
		camera = view.camera;
		eye = round->players[camera].pose;
		cmd = script(&aim, &rng, (u32)round->tick,
			     round->players[0].pitch);
		if (round->result == NEU_PLAYING) {
			step_team(squad, poses, cmd, aim, camera);
			view.camera = follow(round, poses, camera);
		} else {
			for (i = 0; i < NEU_FIGHTERS; i++)
				neu_fighters_settle_with_cover(
					&poses[i], round->open,
					round->damage.broken);
		}
		target = aim && round->players[view.camera].weapon.reload == 0 ?
				 1.0F :
				 0.0F;
		view.aim += clamp(target - view.aim, -0.2F, 0.2F);
		next = round->players[view.camera].pose;
		view.walk += hypotf((float)(next.x - eye.x),
				    (float)(next.z - eye.z)) *
			     0.0028F;
		for (t = 0; t < TIERS; t++) {
			if (view.camera != camera)
				neu_renderer_reset_motion(&s->renderers[t]);
			neu_renderer_record_team_shots(&s->renderers[t], &view);
			draw_team(&s->renderers[t], &view);
		}
		measure(s, frame);
	}
}

/* Frontline's two-player duel on one camera. */
static void play_duel(struct session *s, u32 seed)
{
	struct neu_fighter_motion fighter = {};
	struct neu_command commands[2];
	struct neu_arena game;
	struct neu_pose old;
	struct neu_err err;
	size_t frame, t;
	u32 rng = seed;
	float sight;
	bool aim;

	neu_arena_battle(&game);
	for (frame = 0; frame < FRAMES; frame++) {
		commands[0] = script(&aim, &rng, (u32)game.tick, game.pitch[0]);
		commands[1] = commands[0];
		commands[1].fire = false;
		commands[1].turn = -commands[0].turn;
		old = game.players[1];
		neu_arena_step(&game, commands);
		neu_fighters_advance(&fighter, old, &game, false);
		sight = aim ? 1.0F : 0.0F;
		for (t = 0; t < TIERS; t++) {
			neu_renderer_record_shots(&s->renderers[t], &game,
						  &fighter, 0.0F, sight);
			CHECK_OK(neu_renderer_render_animated(
					 NULL, &s->renderers[t], &game,
					 &fighter, 0.0F, sight, &err),
				 &err);
		}
		measure(s, frame);
		neu_fighters_settle(&fighter, game.open);
	}
}

static size_t count(const bool engaged[FRAMES])
{
	size_t n = 0;
	size_t i;

	for (i = 0; i < FRAMES; i++)
		n += engaged[i];
	return n;
}

/* Fraction of world pixels changed per engaged frame. */
static double share(size_t pixels_changed, const bool engaged[FRAMES],
		    size_t pixels)
{
	const size_t frames = count(engaged);

	return frames == 0 ? 0.0 :
			     (double)pixels_changed / (double)(frames * pixels);
}

/* Compare one lower tier with High over the whole session. */
static void compare(struct session *session, size_t t, const char *name)
{
	struct neu_renderer *r = &session->renderers[t];
	const struct stats *high = &session->stats[0];
	const struct stats *s = &session->stats[t];
	const size_t high_pixels =
		neu_extent_pixels(session->renderers[0].world);
	const size_t pixels = neu_extent_pixels(r->world);
	const double mse = s->squared / ((double)FRAMES * RGB_BYTES);
	const double blended = share(s->blended, s->temporal, pixels);
	const double recalled = share(s->recalled, s->recall, pixels);
	const double high_blended =
		share(high->blended, high->temporal, high_pixels);
	const double high_recalled =
		share(high->recalled, high->recall, high_pixels);

	pr_info("%s %s: PSNR %.2f dB vs High (worst frame %.2f) | temporal %zu frames, %.1f%% blended (High %.1f%%) | recall %zu frames, %.1f%% recalled (High %.1f%%) | MetalFX %s",
		name, tiers[t].name, psnr(mse), s->worst, count(s->temporal),
		100.0 * blended, 100.0 * high_blended, count(s->recall),
		100.0 * recalled, 100.0 * high_recalled,
		neu_renderer_uses_metal_fx(r) ? "true" : "false");
	/*
	 * MetalFX upscales the world pass of the tiers that draw meshes at the
	 * output; a full frame finishes in its own chain.
	 */
	if (!r->plan.full_frame) {
		CHECK_EQ(neu_renderer_uses_metal_fx(r),
			 neu_renderer_uses_metal_fx(&session->renderers[0]));
	} else {
		CHECK(neu_renderer_chain(r));
		CHECK(!neu_renderer_uses_metal_fx(r));
	}
	/*
	 * History and anchors decide on the camera and the scene alone, so they
	 * engage on the same frames as at High, and still change the image
	 * where they do.
	 */
	CHECK_MEMEQ(s->temporal, high->temporal, sizeof(s->temporal));
	CHECK_MEMEQ(s->recall, high->recall, sizeof(s->recall));
	if (high->blended > 0)
		CHECK_GT(blended, 0.25 * high_blended);
	if (high->recalled > 0)
		CHECK_GT(recalled, 0.25 * high_recalled);
}

/* Draw one mode at all tiers in lockstep for FRAMES frames. */
static void run(const char *name, void (*play)(struct session *s, u32 seed),
		u32 seed, bool volume)
{
	struct session *s __cleanup(session_free) = neu_zalloc(sizeof(*s));
	size_t t;

	for (t = 0; t < TIERS; t++) {
		load_field(&s->renderers[t], tiers[t].tier, volume);
		CHECK(neu_extent_equal(s->renderers[t].world,
				       neu_scale_world(tiers[t].tier)));
		s->stats[t].worst = HUGE_VAL;
	}
	play(s, seed);
	for (t = 1; t < TIERS; t++)
		compare(s, t, name);
}

NEU_TEST_IGNORED(frontline)
{
	run("frontline", play_team, 0x3456789a, false);
}

NEU_TEST_IGNORED(frontline_volume)
{
	run("frontline-volume", play_team, 0x6789abcd, true);
}

NEU_TEST_IGNORED(frontline_duel)
{
	run("frontline-duel", play_duel, 0x789abcde, true);
}

/* Fail unless the page shows a varied image of the right stage. */
static void check_page(const struct neu_renderer *r, size_t page, size_t t,
		       bool volume)
{
	struct neu_preview preview;
	const u8 *rgb;
	u8 lo = 255;
	u8 hi = 0;
	size_t i;

	CHECK(neu_renderer_preview(&preview, r));
	CHECK_EQ(preview.index, page);
	rgb = preview.rgb.contents;
	for (i = 0; i < NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT * 3; i++) {
		lo = min(lo, rgb[i]);
		hi = max(hi, rgb[i]);
	}
	CHECK_GT(hi - lo, 16);
	if (volume && page == 2)
		CHECK_STREQ(preview.timing.name, tiers[t].radiance);
}

/*
 * Every inspector page reads the attachments of the loaded tier and leaves the
 * presented frame alone.
 */
static void inspect_tier(size_t t, bool volume)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	const struct neu_team_view view = { .round = &squad->round,
					    .poses = poses };
	const size_t pages = volume ? NEU_PRACTICE_MEMORY_LAYERS :
				      NEU_PRACTICE_LAYERS;
	u8 *frame __free(free) = neu_alloc(RGB_BYTES);
	struct neu_bytes shown;
	size_t page, k;

	if (volume)
		load_field(&r, tiers[t].tier, true);
	else
		load_frontline(&r, tiers[t].tier);
	neu_squad_init(squad, 0x89abcdef, NULL);
	for (k = 0; k < 4; k++) {
		neu_squad_step(squad, (struct neu_command){ .turn = 900 });
		draw_team(&r, &view);
	}
	shown = neu_renderer_rgb24(&r);
	CHECK_EQ(shown.len, RGB_BYTES);
	memcpy(frame, shown.data, RGB_BYTES);
	for (page = 1; page <= pages; page++) {
		neu_renderer_inspect(&r, page);
		draw_team(&r, &view);
		CHECK_MEMEQ(neu_renderer_rgb24(&r).data, frame, RGB_BYTES);
		check_page(&r, page, t, volume);
	}
	neu_renderer_inspect(&r, 0);
}

NEU_TEST_IGNORED(inspect)
{
	size_t t;

	for (t = 0; t < TIERS; t++) {
		inspect_tier(t, false);
		inspect_tier(t, true);
	}
}

static void check_rejected(int ret, const struct neu_err *err)
{
	CHECK_EQ(ret, -EOPNOTSUPP);
	CHECK(strstr(err->msg, "High tier"));
}

#if NEU_PATH_REFERENCE
/* Changing the fourth crop must not move the rays of any other crop. */
NEU_TEST_IGNORED(training_crops_are_independent_of_live_resolution)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_round round;
	const struct neu_team_view view = { .round = &round, .poses = poses };
	u32 origins[NEU_PATCHES][2] = { { 480, 340 } };
	struct neu_bytes out;
	struct neu_err err;

	load_field(&r, NEU_TIER_HIGH, true);
	neu_round_init(&round);
	CHECK_OK(neu_renderer_trace_team_patches(&out, &r, &view, origins, 32,
						 &err),
		 &err);
	const size_t bytes = out.len / NEU_PATCHES;
	u8 *first __free(free) = neu_alloc(bytes);
	memcpy(first, out.data, bytes);
	origins[3][0] = 640;
	neu_renderer_raster(&r, (struct neu_extent){ 640, 360 });
	CHECK_OK(neu_renderer_trace_team_patches(&out, &r, &view, origins, 32,
						 &err),
		 &err);
	CHECK_EQ(memcmp(first, out.data, bytes), 0);
}

/* Nor does it trace patches. */
static void check_no_patches(struct neu_renderer *r)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	static const u32 origins[NEU_PATCHES][2];
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	const struct neu_team_view view = { .round = &squad->round,
					    .poses = poses };
	struct neu_bytes out;
	struct neu_err err;

	neu_squad_init(squad, 7, NULL);
	check_rejected(neu_renderer_trace_team_patches(&out, r, &view, origins,
						       32, &err),
		       &err);
}
#endif

/* Fail unless the renderer of a lower tier refuses to capture. */
static void check_no_capture(enum neu_tier tier)
{
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_err err;

	load(&r, tier);
	check_rejected(neu_renderer_training_extent(&r, "Test capture", &err),
		       &err);
#if NEU_PATH_REFERENCE
	check_no_patches(&r);
#endif
}

NEU_TEST_IGNORED(training_captures_need_high)
{
	struct neu_renderer high __cleanup(neu_renderer_destroy) = {};
	struct neu_err err;
	size_t t;

	load(&high, NEU_TIER_HIGH);
	CHECK_OK(neu_renderer_training_extent(&high, "Test capture", &err),
		 &err);
	for (t = 1; t < TIERS; t++)
		check_no_capture(tiers[t].tier);
}

/* The smaller ray grid must cover the same scene and must never change
 * weapon resolution, leave warm-up actors behind or retain a stale history. */
NEU_TEST_IGNORED(adaptive_world_preserves_the_view)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_round round;
	const struct neu_team_view view = { .round = &round, .poses = poses };
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_err err;
	u8 *full __free(free) = neu_alloc(RGB_BYTES);

	load_field(&r, NEU_TIER_LOW, true);
	neu_round_init(&round);
	CHECK_OK(neu_renderer_warm_fall(&r, &err), &err);
	CHECK(!r.history.has_last);
	for (u32 mode = 0; mode < 3; mode++) {
		CHECK_OK(neu_renderer_use_volume(&r, mode == 0, &err), &err);
		neu_renderer_use_networks(&r, mode != 2);
		draw_team(&r, &view);
		memcpy(full, neu_renderer_rgb24(&r).data, RGB_BYTES);
		const size_t mark = neu_gpu_mark(&r.gpu);
		for (u16 w = 384; w <= 640; w += 128) {
			u64 delta = 0;
			neu_renderer_raster(&r, (struct neu_extent){
							w, (u16)(w * 9 / 16) });
			CHECK(!r.history.has_last);
			draw_team(&r, &view);
			const struct neu_bytes frame = neu_renderer_rgb24(&r);
			CHECK_EQ(frame.len, RGB_BYTES);
			for (size_t i = 0; i < frame.len; i++)
				delta += (u64)abs((int)frame.data[i] - full[i]);
			CHECK_LT(delta, (u64)RGB_BYTES * (w == 640 ? 1U : 10U));
			CHECK_EQ(neu_gpu_mark(&r.gpu), mark);
		}
	}
}
