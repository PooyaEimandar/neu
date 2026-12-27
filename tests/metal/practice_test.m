/*
 * The practice renderer: the light model check, inspection, lighting, the
 * first-person and fighter rigs, visibility through cover and gates, team play
 * and the magazine exchange. Most cases need a Metal device and the local
 * weights under local/arena, and write their frames for inspection.
 */
#include "neu/renderer/practice.h"

#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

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

/* A folder there for what a test writes. */
static void local_folder(char out[NEU_PATH], const char *name)
{
	struct neu_err err;

	local_path(out, name);
	CHECK_OK(neu_create_dirs(out, &err), &err);
}

/* Write a file into such a folder. */
static __printf(4, 5) void write_output(const char *folder, const void *data,
					size_t len, const char *fmt, ...)
{
	struct neu_err err;
	char path[NEU_PATH];
	char name[256];
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_write_file(path, data, len, &err), &err);
}

static void load(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path,
				   neu_scale_plan(NEU_TIER_HIGH), &err),
		 &err);
}

/* The same in Neural Radiance. */
static void load_volume(struct neu_renderer *renderer)
{
	struct neu_err err;
	char path[NEU_PATH];

	load(renderer);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
	CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

/* Bytes that differ by more than @threshold. */
static size_t changed(const u8 *a, const u8 *b, s32 threshold)
{
	size_t n = 0;
	size_t i;

	for (i = 0; i < RGB_BYTES; i++)
		n += abs(a[i] - b[i]) > threshold;
	return n;
}

static bool same(const u8 *a, const u8 *b)
{
	return memcmp(a, b, RGB_BYTES) == 0;
}

/* What a renderer shows, until its next frame. */
static const u8 *display(const struct neu_renderer *renderer)
{
	const struct neu_bytes rgb = neu_renderer_rgb24(renderer);

	CHECK_EQ(rgb.len, RGB_BYTES);
	return rgb.data;
}

/* A copy of that, to free with free(). */
static u8 *__ownership_returns(malloc)
	copy_display(const struct neu_renderer *renderer)
{
	return memcpy(neu_alloc(RGB_BYTES), display(renderer), RGB_BYTES);
}

static int compare_doubles(const void *a, const void *b)
{
	const double x = *(const double *)a;
	const double y = *(const double *)b;

	return (x > y) - (x < y);
}

static void sort(double *times, size_t n)
{
	qsort(times, n, sizeof(*times), compare_doubles);
}

/* Everybody stands still. */
static const struct neu_fighter_motion still[NEU_FIGHTERS];

/* What fighter 0 sees. */
static struct neu_team_view view_of(const struct neu_round *round,
				    const struct neu_fighter_motion *poses,
				    u16 extra_ticks)
{
	return (struct neu_team_view){
		.round = round,
		.poses = poses,
		.extra_ticks = extra_ticks,
	};
}

/* Draw one frame. Return the GPU's milliseconds. */
static double draw_team(struct neu_renderer *renderer,
			struct neu_team_view view)
{
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_renderer_render_team_queued(&seconds, renderer, &view,
						 NULL, NULL, &err),
		 &err);
	return seconds * 1000.0;
}

/* The same for a match of two. */
static double draw(struct neu_renderer *renderer, const struct neu_arena *game,
		   float stride)
{
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_renderer_render(&seconds, renderer, game, stride, &err),
		 &err);
	return seconds * 1000.0;
}

NEU_TEST(reject_corrupt_or_truncated_light_model)
{
	static const u8 tag[] = { 'N', 'E', 'U', 'L' };
	u8 data[3472] = {};
	struct neu_bytes out;

	CHECK(neu_practice_payload(&out, neu_bytes(tag, sizeof(tag)), NULL));
	memcpy(data, tag, sizeof(tag));
	CHECK(neu_practice_payload(&out, neu_bytes(data, sizeof(data)), NULL));
}

/* The inspector's image. */
enum { THUMB_BYTES = NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT * 3 };

/* Whether an image shows more than one value. */
static bool varies(const u8 *data, size_t len)
{
	size_t i;

	for (i = 1; i < len; i++) {
		if (data[i] != data[0])
			return true;
	}
	return false;
}

/* Fail unless page @i shows a stage that ran, and not the page before. */
static void check_page(const struct neu_renderer *renderer, size_t i,
		       const char *folder, u8 *previous)
{
	const u8 *thumb = neu_gpu_data(&renderer->gpu, renderer->inspector.rgb);
	struct neu_stage_timing t;
	struct neu_preview preview;

	CHECK(neu_renderer_preview(&preview, renderer));
	CHECK_EQ(preview.index, i);
	CHECK_EQ(preview.count, NEU_PRACTICE_LAYERS);
	t = preview.timing;
	pr_info("frontline page %zu %s GPU %.3f ms CPU %.1f µs", i, t.name,
		t.gpu_ms, t.cpu_ms * 1000.0);
	CHECK(isfinite(t.gpu_ms) && t.gpu_ms >= 0.0 && t.cpu_ms > 0.0);
	CHECK(varies(thumb, THUMB_BYTES));
	if (i == 5 && !neu_renderer_uses_metal_fx(renderer))
		return;
	if (i > 1 && !memcmp(thumb, previous, THUMB_BYTES))
		neu_test_fail(__FILE__, __LINE__, "Stale preview for %s",
			      t.name);
	write_output(folder, thumb, THUMB_BYTES, "debug-frontline-%zu.rgb", i);
	memcpy(previous, thumb, THUMB_BYTES);
}

NEU_TEST_IGNORED(inspect_layers)
{
	/* Requires Apple GPU and the Hybrid checkpoint. */
	struct neu_renderer hybrid __cleanup(neu_renderer_destroy) = {};
	u8 *previous __free(free) = neu_zalloc(THUMB_BYTES);
	u8 *baseline __free(free) = NULL;
	struct neu_preview preview;
	struct neu_arena game;
	char out[NEU_PATH];
	size_t i;

	local_folder(out, "comparison");
	load(&hybrid);
	neu_arena_battle(&game);
	draw(&hybrid, &game, 0.0F);
	baseline = copy_display(&hybrid);
	for (i = 0; i <= NEU_PRACTICE_LAYERS + 1; i++) {
		neu_renderer_inspect(&hybrid, i);
		draw(&hybrid, &game, 0.0F);
		if (!same(display(&hybrid), baseline))
			neu_test_fail(
				__FILE__, __LINE__,
				"Inspection changed the output on page %zu", i);
		if (i == 0 || i > NEU_PRACTICE_LAYERS)
			CHECK(!neu_renderer_preview(&preview, &hybrid));
		else
			check_page(&hybrid, i, out, previous);
	}
}

/* One frame of a shot, for fighter 1 at rest. */
static void draw_shot(struct neu_renderer *renderer, struct neu_arena *game,
		      u64 tick, float aim)
{
	struct neu_err err;

	game->tick = tick;
	CHECK_OK(neu_renderer_render_animated(NULL, renderer, game, still, 0.0F,
					      aim, &err),
		 &err);
}

/* Fire once at @aim, and check that the burst shows and that it expires. */
static void fire_once(struct neu_renderer *renderer, float aim,
		      const char *folder)
{
	u8 *flash __free(free) = NULL;
	u8 *sparks __free(free) = NULL;
	u8 *smoke __free(free) = NULL;
	u8 *late __free(free) = NULL;
	struct neu_arena game;

	neu_arena_battle(&game);
	game.tick = 1;
	game.fired[0] = true;
	neu_renderer_record_shots(renderer, &game, still, 0.0F, aim);
	draw_shot(renderer, &game, 1, aim);
	flash = copy_display(renderer);
	draw_shot(renderer, &game, 1, aim);
	/* A repeated frame must not change. */
	CHECK(same(flash, display(renderer)));
	if (aim == 1.0F)
		write_output(folder, flash, RGB_BYTES, "sight-fire.rgb");
	/* Recoil has settled by tick 12, leaving only the world-space smoke. */
	game.fired[0] = false;
	draw_shot(renderer, &game, 3, aim);
	sparks = copy_display(renderer);
	draw_shot(renderer, &game, 12, aim);
	smoke = copy_display(renderer);
	draw_shot(renderer, &game, 31, aim);
	late = copy_display(renderer);
	/* Rewind to clear the burst and generate matching control frames. */
	draw_shot(renderer, &game, 3, aim);
	if (changed(sparks, display(renderer), 2) <= 500)
		neu_test_fail(__FILE__, __LINE__,
			      "Missing shot effect at tick %d", 3);
	draw_shot(renderer, &game, 12, aim);
	if (changed(smoke, display(renderer), 2) <= 500)
		neu_test_fail(__FILE__, __LINE__,
			      "Missing shot effect at tick %d", 12);
	draw_shot(renderer, &game, 31, aim);
	/* The particles must expire. */
	CHECK(same(late, display(renderer)));
	if (aim == 0.0F) {
		write_output(folder, sparks, RGB_BYTES, "sparks.rgb");
		write_output(folder, smoke, RGB_BYTES, "smoke.rgb");
	}
}

NEU_TEST_IGNORED(firing_cycle)
{
	/* Requires Apple GPU and the Hybrid checkpoint. */
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	char out[NEU_PATH];

	load(&renderer);
	local_folder(out, "comparison");
	fire_once(&renderer, 0.0F, out);
	fire_once(&renderer, 1.0F, out);
}

/* One byte for each display pixel. */
enum { MASK_BYTES = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT };

/*
 * The shadow of the rigs at one tick of the reload: @mask is 1 where it takes
 * more than 3 from the green of a pixel.
 */
static void rig_shadow(struct neu_renderer *renderer,
		       const struct neu_arena *game, u32 tick, u8 *mask,
		       const char *folder)
{
	const size_t len = neu_gpu_len(&renderer->gpu, renderer->light);
	u8 *world __free(free) = neu_alloc(len);
	u8 *unshadowed __free(free) = NULL;
	const u8 *shadowed;
	size_t count = 0;
	size_t left = 0;
	size_t i;

	renderer->weapon.rigs.skip_casters = true;
	draw(renderer, game, 0.0F);
	unshadowed = copy_display(renderer);
	memcpy(world, neu_gpu_data(&renderer->gpu, renderer->light), len);
	renderer->weapon.rigs.skip_casters = false;
	draw(renderer, game, 0.0F);
	shadowed = display(renderer);
	/* A rig shadow must not change the world or its depth. */
	CHECK_MEMEQ(neu_gpu_data(&renderer->gpu, renderer->light), world, len);
	for (i = 0; i < MASK_BYTES; i++) {
		mask[i] = unshadowed[3 * i + 1] - shadowed[3 * i + 1] > 3;
		count += mask[i];
		if (i % NEU_OUTPUT_WIDTH < 900)
			left += mask[i];
	}
	if (count <= 1000)
		neu_test_fail(__FILE__, __LINE__,
			      "Missing rig shadow at tick %u, %zu pixels", tick,
			      count);
	/*
	 * The fighter is on the left and the player's rig is on the right. Both
	 * rigs shadow themselves.
	 */
	if (tick == 0)
		CHECK(left > 400 && count - left > 400);
	if (tick == 0 || tick == 42) {
		write_output(folder, unshadowed, RGB_BYTES, "rig-%u-off.rgb",
			     tick);
		write_output(folder, shadowed, RGB_BYTES, "rig-%u-on.rgb",
			     tick);
	}
}

NEU_TEST_IGNORED(rig_shadows_follow_the_reload_and_leave_the_world_alone)
{
	/* Requires Metal and local Hybrid weights. */
	static const u8 ticks[] = { 0, 18, 30, 42, 60 };
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	u8 *masks __free(free) = neu_alloc_array(ARRAY_SIZE(ticks), MASK_BYTES);
	struct neu_arena game;
	char out[NEU_PATH];
	const u8 *before;
	const u8 *mask;
	size_t moved;
	size_t k, i;

	load(&renderer);
	local_folder(out, "comparison");
	neu_arena_battle(&game);
	game.players[0] = (struct neu_pose){ 0, -7950, 12600 };
	game.pitch[0] = -10800;
	game.players[1] = (struct neu_pose){ 0, -4180, 180000 };
	game.weapons[0].ammo = 5;
	for (k = 0; k < ARRAY_SIZE(ticks); k++) {
		game.weapons[0].reload = (u8)(60 - ticks[k]);
		rig_shadow(&renderer, &game, ticks[k], masks + k * MASK_BYTES,
			   out);
	}
	/* The shadow returns to rest. */
	CHECK_MEMEQ(masks, masks + (ARRAY_SIZE(ticks) - 1) * MASK_BYTES,
		    MASK_BYTES);
	for (k = 1; k < ARRAY_SIZE(ticks); k++) {
		before = masks + (k - 1) * MASK_BYTES;
		mask = masks + k * MASK_BYTES;
		moved = 0;
		for (i = 0; i < MASK_BYTES; i++)
			moved += before[i] != mask[i];
		/* No frozen shadow during magazine travel. */
		CHECK_GT(moved, 500);
	}
}

static const struct {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
} places[] = {
	{ "south", { 0, -19900, 52200 }, -4800 },
	{ "north", { 0, 19900, 232200 }, -4800 },
	{ "coolant", { -10100, -5600, 352000 }, -4800 },
	{ "turbine", { 8400, -6250, 21000 }, -4800 },
	{ "link", { -1700, -5550, 268000 }, -4800 },
	{ "shutter", { 0, -5100, 0 }, -4800 },
	{ "hall", { -5900, -14100, 90000 }, -4800 },
	{ "door", { 4850, -18100, 0 }, -4800 },
	{ "spawn", { 0, -19100, 0 }, -4800 },
	{ "west", { -13900, -6540, 353000 }, -4800 },
	{ "east", { 13000, -3100, 318000 }, -4800 },
	{ "center", { 0, 4100, 180000 }, -4800 },
	{ "gallery", { 14100, -2400, 294000 }, -13700 },
	{ "ramp", { 14200, -13700, 0 }, 10000 },
	{ "pit", { 6100, -3350, 59000 }, 10500 },
	{ "bypass", { -6700, -4350, 0 }, -4800 },
	{ "case", { -2250, -4950, 355000 }, -4800 },
	{ "shop", { -16400, -11000, 5000 }, -4800 },
};

/* An opponent at @bz, behind what blocks the view from @x and @z. */
static const struct {
	s32 x;
	s32 z;
	s32 bz;
	bool open;
} blockers[] = {
	{ 0, -19000, -13000, true },  { 0, -4100, 3900, false },
	{ -8500, -5400, 5400, true }, { -6800, -4100, 3900, true },
	{ 15600, -3500, 3500, true }, { 8500, -5400, 5400, true },
};

/* Verify that blocking geometry masks both the moving and reflected rig. */
static void check_blocker(struct neu_renderer *render, struct neu_arena *game,
			  size_t i)
{
	const s32 x = blockers[i].x;
	const s32 z = blockers[i].z;
	u8 *first __free(free) = NULL;

	game->players[0] = (struct neu_pose){ x, z, 0 };
	game->players[1] = (struct neu_pose){ x, blockers[i].bz, 180000 };
	game->open = blockers[i].open;
	game->fired[0] = false;
	game->fired[1] = false;
	draw(render, game, 0.0F);
	first = copy_display(render);
	game->players[1].x += 250;
	game->fired[1] = true;
	draw(render, game, 0.9F);
	if (!same(first, display(render)))
		neu_test_fail(__FILE__, __LINE__,
			      "Opponent leaked through blocker at %d,%d", x, z);
}

NEU_TEST_IGNORED(frontline_views)
{
	/* Requires the Apple GPU and the Hybrid checkpoint. */
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};
	double times[ARRAY_SIZE(places) * 10];
	struct neu_arena game;
	char out[NEU_PATH];
	size_t n = 0;
	size_t i, f;
	double t;

	local_folder(out, "frontline");
	load(&render);
	neu_arena_battle(&game);
	for (i = 0; i < ARRAY_SIZE(places); i++) {
		game.players[0] = places[i].pose;
		game.players[1] = neu_battle_starts[places[i].pose.z <= 0];
		game.pitch[0] = places[i].pitch;
		for (f = 0; f < 12; f++) {
			t = draw(&render, &game, 0.0F);
			if (f > 1)
				times[n++] = t;
		}
		write_output(out, display(&render), RGB_BYTES, "%s.rgb",
			     places[i].name);
	}
	sort(times, n);
	pr_info("Frontline %zu GPU renders %.2f ms median, %.2f ms p95", n,
		times[n / 2], times[n * 95 / 100]);
	CHECK_LT(times[n * 95 / 100], 13.0);
	for (i = 0; i < ARRAY_SIZE(blockers); i++)
		check_blocker(&render, &game, i);
}

/* Five rigs in view that all fire at once must keep to the frame's budget. */
static void check_stress(struct neu_renderer *render,
			 const struct neu_fighter *player)
{
	enum { FRAMES = 180 };
	struct neu_round round;
	double times[FRAMES];
	u32 tick;
	u32 i;

	neu_round_init(&round);
	round.players[0] = *player;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].pose = (struct neu_pose){
			1050 * ((s32)i - 3),
			-3950,
			180000,
		};
	for (tick = 1; tick <= FRAMES; tick++) {
		round.tick = tick;
		for (i = 0; i < NEU_FIGHTERS; i++)
			round.players[i].fired = tick % 18 == 0;
		times[tick - 1] = draw_team(render, view_of(&round, still, 0));
	}
	sort(times, FRAMES);
	pr_info("Five nearby visible rigs and simultaneous bursts, 180 frames. GPU median %.2f p95 %.2f max %.2f ms",
		times[90], times[171], times[179]);
	CHECK_LT(times[171], 16.67);
}

NEU_TEST_IGNORED(frontline_teams)
{
	/* Requires Apple GPU and Hybrid weights. */
	static const s32 lineup[NEU_FIGHTERS - 1][2] = {
		{ -2200, -3900 }, { -980, -4560 }, { 0, -2850 },
		{ 1150, -4020 },  { 2320, -3750 },
	};
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};
	u8 *hidden __free(free) = NULL;
	u8 *all __free(free) = NULL;
	struct neu_round round;
	char out[NEU_PATH];
	u32 i;

	local_folder(out, "teams");
	load(&render);
	neu_round_init(&round);
	draw_team(&render, view_of(&round, still, 0));
	write_output(out, display(&render), RGB_BYTES, "start.rgb");
	round.players[0].pose = (struct neu_pose){ 0, -7950, 0 };
	round.players[0].pitch = -5800;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].pose = (struct neu_pose){
			lineup[i - 1][0],
			lineup[i - 1][1],
			i < 3 ? 0 : 180000,
		};
	draw_team(&render, view_of(&round, still, 0));
	all = copy_display(&render);
	write_output(out, all, RGB_BYTES, "lineup.rgb");
	for (i = 1; i < NEU_FIGHTERS; i++) {
		round.players[i].alive = false;
		draw_team(&render, view_of(&round, still, 0));
		if (same(display(&render), all))
			neu_test_fail(__FILE__, __LINE__, "missing fighter %u",
				      i);
		round.players[i].alive = true;
	}
	round.open = false;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].pose = (struct neu_pose){
			((s32)i - 1) * 850 - 1700,
			4000,
			180000,
		};
	draw_team(&render, view_of(&round, still, 0));
	hidden = copy_display(&render);
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].alive = false;
	draw_team(&render, view_of(&round, still, 0));
	/* The hidden team must not leak through the closed gate. */
	CHECK(same(hidden, display(&render)));
	check_stress(&render, &round.players[0]);
}

/* Whether the frame of @age is one to look at. */
static bool is_saved(u16 age)
{
	static const u16 saved[] = { 0,	 4,  10, 16, 22, 28,
				     33, 39, 46, 60, 90, 120 };
	size_t i;

	for (i = 0; i < ARRAY_SIZE(saved); i++) {
		if (saved[i] == age)
			return true;
	}
	return false;
}

/* Fighter 0 eliminates fighter 3, which ends the round. */
static void eliminate(struct neu_round *round,
		      struct neu_fighter_motion *fallen)
{
	struct neu_command commands[NEU_FIGHTERS] = {};
	struct neu_arena view;
	struct neu_pose old;
	u32 k;

	neu_round_init(round);
	for (k = 0; k < NEU_FIGHTERS; k++)
		round->players[k].alive = k == 0 || k == 3;
	round->players[0].pose = (struct neu_pose){ 0, -7400, 0 };
	round->players[3].pose = (struct neu_pose){ 0, -3700, 180000 };
	for (k = 0; k < 12; k++) {
		neu_round_view(&view, round, 0, 3);
		neu_fighters_advance(fallen, round->players[3].pose, &view,
				     true);
	}
	commands[0].fire = true;
	old = round->players[3].pose;
	neu_round_step(round, commands);
	CHECK_EQ(round->result, NEU_WON_FIRST);
	neu_round_view(&view, round, 0, 3);
	neu_fighters_hit(fallen, old, &view);
}

NEU_TEST_IGNORED(frontline_impact)
{
	/* Requires Apple GPU and Hybrid weights. */
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	u8 *hidden __free(free) = NULL;
	u8 *down __free(free) = NULL;
	struct neu_round round;
	char out[NEU_PATH];
	double times[121];
	u16 age;

	local_folder(out, "teams/impact");
	load(&renderer);
	eliminate(&round, &poses[3]);
	for (age = 0; age <= 120; age++) {
		times[age] = draw_team(&renderer, view_of(&round, poses, age));
		if (is_saved(age))
			write_output(out, display(&renderer), RGB_BYTES,
				     "fall-%u.rgb", age);
		neu_fighters_settle(&poses[3], true);
	}
	sort(times, ARRAY_SIZE(times));
	pr_info("Final elimination GPU median %.2f p95 %.2f ms", times[60],
		times[114]);
	round.players[0].pitch = -18500;
	draw_team(&renderer, view_of(&round, poses, 120));
	down = copy_display(&renderer);
	write_output(out, down, RGB_BYTES, "floor.rgb");
	draw_team(&renderer, view_of(&round, still, 120));
	CHECK(!same(down, display(&renderer)));
	round.players[0].pose = (struct neu_pose){ 0, 3800, 180000 };
	round.open = false;
	draw_team(&renderer, view_of(&round, poses, 120));
	hidden = copy_display(&renderer);
	draw_team(&renderer, view_of(&round, still, 120));
	/* The closed gate must not expose the fallen fighter. */
	CHECK(same(hidden, display(&renderer)));
}

/*
 * What fighter 1 sees of fighter 0 or 2, whichever lives, from a clean scene.
 * Free it with free().
 */
static u8 *__ownership_returns(malloc)
	copy_teammate(struct neu_renderer *render,
		      const struct neu_round *round)
{
	const bool first = round->players[0].alive;
	struct neu_team_view view = view_of(round, still, 0);
	struct neu_team visible;

	view.camera = 1;
	neu_renderer_reset_scene(render);
	neu_renderer_team_params(&visible, render, &view);
	CHECK_EQ(visible.count, first || round->players[2].alive);
	if (visible.count == 1)
		CHECK_EQ(visible.actors[0].pose[9], first ? 1.0F : 3.0F);
	draw_team(render, view);
	return copy_display(render);
}

NEU_TEST_IGNORED(teammate_sees_local_robot)
{
	/* Requires the Hybrid checkpoint and Metal. */
	static const struct neu_pose subject = { -540, -5250, 145000 };
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};
	u8 *local __free(free) = NULL;
	u8 *empty __free(free) = NULL;
	u8 *bot __free(free) = NULL;
	size_t missing, renumbered;
	struct neu_round round;
	char out[NEU_PATH];
	u32 id;

	load(&render);
	neu_round_init(&round);
	for (id = 2; id < NEU_FIGHTERS; id++)
		round.players[id].alive = false;
	round.players[1].pose = (struct neu_pose){ 0, -7300, 0 };
	round.players[1].pitch = -6800;
	round.players[0].pose = subject;
	local = copy_teammate(&render, &round);
	round.players[0].alive = false;
	empty = copy_teammate(&render, &round);
	round.players[2].pose = subject;
	round.players[2].alive = true;
	bot = copy_teammate(&render, &round);
	/* Same rig and weapon. The chest number changes with the slot. */
	missing = changed(empty, local, 12);
	renumbered = changed(bot, local, 12);
	pr_info("empty %zu bot %zu pixels changed", missing, renumbered);
	CHECK_GT(missing, 100000);
	CHECK_LT(renumbered, missing / 10);
	local_folder(out, "teams");
	write_output(out, local, RGB_BYTES, "local-from-teammate.rgb");
}

/* A frame @tick ticks into a reload with @ammo rounds left, to free. */
static u8 *__ownership_returns(malloc)
	copy_reload(struct neu_renderer *render, struct neu_round *round,
		    u8 ammo, u8 tick)
{
	round->players[0].weapon.ammo = ammo;
	round->players[0].weapon.reload = (u8)(60 - tick);
	neu_renderer_reset_scene(render);
	draw_team(render, view_of(round, still, 0));
	return copy_display(render);
}

/*
 * At identical points before and after the handoff, compare an empty and a
 * partial reload against the same animation with a full magazine.
 */
static void check_reload(struct neu_renderer *render, struct neu_round *round,
			 u8 tick, const char *folder)
{
	u8 *empty __free(free) = copy_reload(render, round, 0, tick);
	u8 *partial __free(free) = copy_reload(render, round, 7, tick);
	u8 *full __free(free) = copy_reload(render, round, NEU_MAGAZINE, tick);
	const size_t partial_change = changed(empty, partial, 10);
	const size_t full_change = changed(empty, full, 10);

	pr_err("Reload tick %u: partial %zu full %zu", tick, partial_change,
	       full_change);
	if (tick <= 18) {
		CHECK_GT(full_change, 100);
		CHECK(partial_change > 0 && partial_change < full_change);
	}
	if (tick >= 30)
		CHECK(same(partial, full) && same(empty, full));
	write_output(folder, empty, RGB_BYTES, "empty-%u.rgb", tick);
	if (tick < 30) {
		write_output(folder, full, RGB_BYTES, "full-%u.rgb", tick);
		write_output(folder, partial, RGB_BYTES, "partial-%u.rgb",
			     tick);
	}
}

static void check_magazine(struct neu_renderer *render, const char *name)
{
	static const u8 ticks[] = { 12, 15, 18, 29, 30, 31, 42, 45, 48 };
	struct neu_round round;
	char out[NEU_PATH];
	size_t i;

	local_folder(out, name);
	neu_round_init(&round);
	for (i = 0; i < ARRAY_SIZE(ticks); i++)
		check_reload(render, &round, ticks[i], out);
}

NEU_TEST_IGNORED(magazine_exchange)
{
	/* Requires Metal and the Hybrid checkpoint. */
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};

	load(&render);
	check_magazine(&render, "teams/reload");
}

NEU_TEST_IGNORED(volume_magazine_exchange)
{
	/* Requires Metal and the Frontline field. */
	struct neu_renderer render __cleanup(neu_renderer_destroy) = {};

	load_volume(&render);
	check_magazine(&render, "teams/reload-world");
}

/*
 * Fighter 0 crosses the view of fighter 1, who keeps beside it, at @step mm a
 * tick. Only a run has frames with both feet off the ground.
 */
static void check_gait(struct neu_renderer *renderer, FILE *out,
		       const char *name, bool walk, s32 step)
{
	const struct neu_command input[NEU_FIGHTERS] = {
		{ .forward = 1, .walk = walk },
	};
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_team_view view;
	struct neu_round round;
	struct neu_arena actor;
	struct neu_team visible;
	struct neu_pose old;
	struct neu_err err;
	u32 airborne = 0;
	const float *p;
	u32 id, t;
	s32 x;

	neu_round_init(&round);
	for (id = 0; id < NEU_FIGHTERS; id++)
		round.players[id].alive = id == 0 || id == 1 || id == 3;
	round.players[0].pose = (struct neu_pose){ -42 * step, -5120, 90000 };
	round.players[1].pose = (struct neu_pose){ 0, -8060, 0 };
	round.players[1].pitch = -10400;
	view = view_of(&round, poses, 0);
	view.camera = 1;
	neu_renderer_reset_scene(renderer);
	for (t = 0; t < 84; t++) {
		old = round.players[0].pose;
		neu_round_step(&round, input);
		x = round.players[0].pose.x;
		CHECK_EQ(x - old.x, step);
		round.players[1].pose.x = x + 480;
		neu_round_view(&actor, &round, 1, 0);
		neu_fighters_advance(&poses[0], old, &actor, false);
		neu_renderer_team_params(&visible, renderer, &view);
		CHECK_GT(visible.count, 0);
		p = visible.actors[0].pose;
		CHECK_EQ(p[9], 1.0F);
		if (t >= 8)
			CHECK_EQ(p[38], walk ? 0.0F : 1.0F);
		airborne += p[45] > 0.001F && p[49] > 0.001F;
		draw_team(renderer, view);
		CHECK_OK(neu_write_all(out, display(renderer), RGB_BYTES, &err),
			 &err);
	}
	pr_err("%s: %u of 84 frames in flight", name, airborne);
	CHECK_EQ(airborne > 0, !walk);
}

NEU_TEST_IGNORED(teammate_sees_running_player)
{
	/* Requires Metal and the Frontline player assets. */
	static const struct {
		const char *name;
		bool walk;
		s32 step;
	} gaits[] = {
		{ "walk", true, 45 },
		{ "run", false, 90 },
	};
	struct neu_renderer renderer __cleanup(neu_renderer_destroy) = {};
	struct neu_err err;
	char path[NEU_PATH];
	char dir[NEU_PATH];
	char name[16];
	FILE *out;
	size_t i;

	local_folder(dir, "teams/gaits");
	load(&renderer);
	for (i = 0; i < ARRAY_SIZE(gaits); i++) {
		neu_scnprintf(name, sizeof(name), "%s.rgb", gaits[i].name);
		CHECK_OK(neu_path_join(path, dir, name, &err), &err);
		CHECK_OK(neu_create_file(&out, path, &err), &err);
		check_gait(&renderer, out, gaits[i].name, gaits[i].walk,
			   gaits[i].step);
		CHECK_OK(neu_flush(out, &err), &err);
		fclose(out);
	}
}
