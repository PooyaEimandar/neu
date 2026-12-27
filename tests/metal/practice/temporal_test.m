/*
 * The recurrent resolve: cuts and tick wraparound, ping-pong history across
 * repeats and failed submissions, and visibility on Metal.
 */
#include "neu/renderer/practice/temporal.h"

#include "internals.h"
#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/text.h"
#include "neu/render/embedded.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "test.h"

/* A camera that moved a little on each tick. */
static struct neu_temporal_frame frame_at(u64 tick)
{
	static const struct neu_damage intact;
	struct neu_temporal_frame frame;
	float p[NEU_PARAMS] = {};

	p[0] = (float)tick * 0.005F;
	p[3] = 1.0F;
	p[13] = 1.0F;
	neu_temporal_frame_init(&frame, p, tick, 0, &intact);
	return frame;
}

NEU_TEST(temporal_cuts_and_wraparound)
{
	static const u64 ticks[] = { 0, 34, 35, 39 };
	static const struct {
		u32 index;
		float value;
	} jumps[] = {
		{ 0, 1.0F },  { 18, 1.0F }, { 3, -1.0F },
		{ 13, 0.0F }, { 8, 1.0F },  { 10, 1.0F },
		{ 30, 1.0F }, { 31, 0.1F }, { 37, 1.0F },
	};
	const struct neu_temporal_frame prev = frame_at(35);
	struct neu_temporal_frame later = prev;
	struct neu_temporal_frame before = prev;
	struct neu_temporal_frame next;
	size_t i;

	later.tick = 36;
	CHECK(!neu_temporal_continues(&later, &prev));
	for (i = 0; i < ARRAY_SIZE(ticks); i++) {
		next = frame_at(ticks[i]);
		CHECK(!neu_temporal_continues(&next, &prev));
	}
	for (i = 0; i < ARRAY_SIZE(jumps); i++) {
		next = frame_at(36);
		next.params[jumps[i].index] = jumps[i].value;
		CHECK(!neu_temporal_continues(&next, &prev));
	}
	next = frame_at(38);
	next.params[2] = 0.01F;
	next.params[37] = 0.2F;
	before.params[2] = -0.01F;
	CHECK(neu_temporal_continues(&next, &before));
	next.camera = 1;
	CHECK(!neu_temporal_continues(&next, &prev));
	next.camera = NEU_NOBODY;
	CHECK(!neu_temporal_continues(&next, &prev));
	next.camera = 0;
	next.wrecks = 1;
	CHECK(!neu_temporal_continues(&next, &prev));
	next.wrecks = 0;
	next.screens[2] = 1;
	CHECK(!neu_temporal_continues(&next, &prev));
}

/* Prepare the filter for the frame of @tick. */
static bool begin(s32 args[NEU_TEMPORAL_ARGS], struct neu_temporal *history,
		  u64 tick, u32 *out, u32 *tags)
{
	const struct neu_temporal_frame frame = frame_at(tick);

	return neu_temporal_begin(args, history, &frame, out, tags);
}

/* The GPU finished the frame of @tick. */
static void publish(struct neu_temporal *history, u64 tick)
{
	history->last = frame_at(tick);
	history->has_last = true;
}

NEU_TEST(temporal_ping_pong_repeats_and_failed_submissions)
{
	struct neu_temporal history = {
		.raw = 2,
		.previous = 1,
		.previous_tags = 4,
		.weights = 3,
	};
	s32 again[NEU_TEMPORAL_ARGS];
	s32 args[NEU_TEMPORAL_ARGS];
	struct neu_bytes weights;
	struct neu_err err;
	u32 out = 0;
	u32 tags = 5;

	CHECK(!begin(args, &history, 1, &out, &tags));
	publish(&history, 1);
	CHECK(begin(args, &history, 2, &out, &tags));
	CHECK_EQ(out, 1);
	CHECK_EQ(tags, 4);
	publish(&history, 2);
	CHECK(begin(again, &history, 2, &out, &tags));
	CHECK_MEMEQ(again, args, sizeof(args));
	CHECK_EQ(out, 1);
	CHECK_EQ(tags, 4);
	publish(&history, 2);
	CHECK(begin(args, &history, 3, &out, &tags));
	CHECK_EQ(out, 0);
	CHECK_EQ(tags, 5);
	CHECK(!begin(args, &history, 4, &out, &tags));
	CHECK_OK(neu_practice_checked(&weights, neu_embedded_frontline_neut(),
				      &neu_practice_tag_temporal, 81, &err),
		 &err);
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

static void draw(struct neu_renderer *renderer, const struct neu_arena *game)
{
	struct neu_err err;

	CHECK_OK(neu_renderer_render(NULL, renderer, game, 0.0F, &err), &err);
}

/* A copy of a buffer. Free it with free(). */
static u8 *__ownership_returns(malloc)
	keep(const struct neu_renderer *renderer, u32 id)
{
	const struct neu_bytes bytes = neu_gpu_bytes(&renderer->gpu, id);

	return memcpy(neu_alloc(bytes.len), bytes.data, bytes.len);
}

/* Fail unless a buffer still holds what keep() copied. */
static void check_kept(const struct neu_renderer *renderer, u32 id,
		       const u8 *kept)
{
	const struct neu_bytes bytes = neu_gpu_bytes(&renderer->gpu, id);

	CHECK_MEMEQ(bytes.data, kept, bytes.len);
}

/* The pixels the filter changed, which must keep their depth. */
static size_t count_filtered(const u8 *raw, const u8 *filtered, size_t pixels)
{
	size_t changed = 0;
	size_t i;

	for (i = 0; i < pixels; i++) {
		if (get_le_u16(raw + 8 * i + 6) !=
		    get_le_u16(filtered + 8 * i + 6))
			neu_test_fail(__FILE__, __LINE__, "Depth changed");
		changed += get_le_u64(raw + 8 * i) !=
			   get_le_u64(filtered + 8 * i);
	}
	return changed;
}

/* No page may change the output, and each must name its stage. */
static void check_pages(struct neu_renderer *renderer,
			const struct neu_arena *game, size_t changed)
{
	u8 *output __free(free) = keep(renderer, renderer->rgb);
	struct neu_preview preview;
	const char *name;
	size_t j;

	for (j = 0; j < NEU_PRACTICE_TEMPORAL_LAYERS; j++) {
		name = neu_practice_temporal_layers[j].name;
		neu_renderer_inspect(renderer, j + 1);
		draw(renderer, game);
		check_kept(renderer, renderer->rgb, output);
		CHECK(neu_renderer_preview(&preview, renderer));
		CHECK_STREQ(name, preview.timing.name);
		if (neu_streq(name, "Temporal HDR"))
			pr_info("Temporal HDR | %.3f ms GPU | %zu changed pixels",
				preview.timing.gpu_ms, changed);
	}
	neu_renderer_inspect(renderer, 0);
}

NEU_TEST_IGNORED(temporal_visibility_and_repeated_draws)
{
	/* Requires Frontline models and Apple GPU. */
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	u8 *raw __free(free) = NULL;
	u8 *filtered __free(free) = NULL;
	u8 *gate __free(free) = NULL;
	struct neu_arena game;
	struct neu_err err;
	char path[NEU_PATH];
	size_t pixels, changed;

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(&renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(&renderer, path, &err), &err);
	CHECK_OK(neu_internals_use_light_field(&renderer, &err), &err);
	neu_renderer_use_memory(&renderer, false);
	neu_arena_battle(&game);
	draw(&renderer, &game);
	game.tick = 1;
	game.players[0].yaw += 418;
	draw(&renderer, &game);
	CHECK(renderer.has_history && renderer.history.has_source);
	raw = keep(&renderer, renderer.history.raw);
	filtered = keep(&renderer, renderer.light);
	pixels = neu_extent_pixels(renderer.world);
	changed = count_filtered(raw, filtered, pixels);
	CHECK_GT(changed, pixels / 10);
	check_pages(&renderer, &game, changed);
	/*
	 * Simulate an entirely disoccluded frame. No history with zero ray
	 * length can be accepted, even over a high-contrast edge.
	 */
	memset(neu_gpu_data(&renderer.gpu, renderer.history.previous), 0,
	       neu_gpu_len(&renderer.gpu, renderer.history.previous));
	draw(&renderer, &game);
	check_kept(&renderer, renderer.light, raw);
	neu_renderer_use_temporal(&renderer, false);
	draw(&renderer, &game);
	check_kept(&renderer, renderer.light, raw);
	neu_renderer_use_temporal(&renderer, true);
	draw(&renderer, &game);
	check_kept(&renderer, renderer.light, raw);
	game.tick++;
	game.players[0].yaw += 533;
	game.open = !game.open;
	draw(&renderer, &game);
	CHECK(!renderer.history.has_source);
	gate = keep(&renderer, renderer.rgb);
	neu_renderer_use_temporal(&renderer, false);
	draw(&renderer, &game);
	check_kept(&renderer, renderer.rgb, gate);
}
