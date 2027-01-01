/*
 * Matches through the whole renderer. The short ones draw every tier in both
 * modes with models that nobody trained. The long ones need the trained models.
 * Dawn checks every call, and what it finds fails the next frame.
 */
#if defined(__APPLE__) && defined(NEU_GPU_WEBGPU)
#include <mach/mach.h>
#include <malloc/malloc.h>
#endif

#include "models.h"
#include "shaders.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/world/arena/elimination/bots.h"
#include "test.h"

/* Ticks that a round is shown after its end. */
enum { AFTER_ROUND = 100 };

static void load(struct neu_renderer *r, enum neu_tier tier, bool trained)
{
	struct neu_test_models models __cleanup(neu_test_models_remove);
	struct neu_plan plan = neu_scale_plan(tier);
	struct neu_err err;

	plan.upscaler = NEU_UPSCALER_LEARNED;
	(trained ? neu_test_models_trained :
		   neu_test_models_write)(&models, neu_plan_ratio(plan));
	CHECK_OK(neu_renderer_load(r, models.light, plan, &err), &err);
	CHECK_OK(neu_renderer_load_upscaler(r, models.upscaler, &err), &err);
	CHECK_OK(neu_upscale_chain_use(neu_renderer_chain(r),
				       NEU_UPSCALER_LEARNED, &err),
		 &err);
	CHECK_OK(neu_renderer_load_frontline(r, models.map, &err), &err);
	CHECK_OK(neu_renderer_prepare_volume(r, models.volume, &err), &err);
}

static bool hit_fallen(void *ctx, const struct neu_shot_ray *ray)
{
	return neu_fighters_hit_fallen(ctx, NEU_FIGHTERS, ray);
}

/* What the camera player does: he turns, fires and opens the gate. */
static struct neu_command script(u32 tick)
{
	return (struct neu_command){
		.forward = tick / 50 % 3 != 2,
		.strafe = (s8)(tick / 30 % 3) - 1,
		.turn = tick / 80 % 2 ? 1100 : -900,
		.fire = tick % 11 == 4,
		.toggle = tick % 150 == 75,
		.reload = tick % 170 == 120,
	};
}

/* One tick, and how each fighter moved, was hit or fell in it. */
static void step(struct neu_squad *squad, struct neu_fighter_motion *poses)
{
	const struct neu_round *round = &squad->round;
	struct neu_fighter old[NEU_FIGHTERS];
	struct neu_arena view;
	u32 i;

	memcpy(old, round->players, sizeof(old));
	neu_squad_step_with_fallen(squad, script((u32)round->tick), hit_fallen,
				   poses);
	for (i = 0; i < NEU_FIGHTERS; i++) {
		if (round->eliminated_by[i] != NEU_NOBODY) {
			neu_round_view(&view, round, round->eliminated_by[i],
				       i);
			neu_fighters_hit_solid(&poses[i], old[i].pose, &view);
		} else if (!round->players[i].alive) {
			neu_fighters_settle_with_cover(&poses[i], round->open,
						       round->damage.broken);
		}
		if (!round->players[i].alive)
			continue;
		neu_round_view(&view, round, 0, i);
		view.fired[1] = round->players[i].fired;
		neu_fighters_advance(&poses[i], old[i].pose, &view,
				     neu_squad_tracking(squad, i));
	}
}

/*
 * Put the camera player in front of a freight case that he has just shot to
 * pieces, and the red side around it, so that a short match has all that a
 * frame can draw: marks, debris, fire, and soon somebody who falls.
 */
static void stage(struct neu_round *round)
{
	const struct neu_pose at = { .x = -2375, .z = -5300 };
	struct neu_impact hit;
	u32 i;

	round->players[0].pose = at;
	for (i = 0; i < 3; i++)
		round->players[3 + i].pose = (struct neu_pose){
			.x = at.x + 900 * ((s32)i - 1),
			.z = at.z + 1500 + 300 * (s32)i,
			.yaw = NEU_REVOLUTION / 2,
		};
	while (!round->damage.broken) {
		neu_damage_miss(&hit, at, -9000, round->open, 0, 1);
		neu_damage_apply(&round->damage, &hit);
	}
}

/*
 * Draw @frames ticks: the staged round, and then others from their start.
 * Everything in it follows from @seed. Return how many live at the end.
 */
static int play(struct neu_renderer *r, u32 seed, u32 frames)
{
	struct neu_squad *squad __free(free) = neu_alloc(sizeof(*squad));
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_team_view view = { .round = &squad->round, .poses = poses };
	struct neu_err err;
	u32 i;

	neu_squad_init(squad, seed, NULL);
	stage(&squad->round);
	neu_renderer_reset_scene(r);
	for (i = 0; i < frames; i++) {
		if (squad->round.result == NEU_PLAYING) {
			step(squad, poses);
		} else if (++view.extra_ticks == AFTER_ROUND) {
			neu_squad_init(squad, ++seed, NULL);
			memset(poses, 0, sizeof(poses));
			view.extra_ticks = 0;
			neu_renderer_reset_scene(r);
		}
		view.aim = i / 70 % 2 ? 1.0F : 0.0F;
		neu_renderer_record_team_shots(r, &view);
		CHECK_OK(neu_renderer_render_team_queued(NULL, r, &view, NULL,
							 NULL, &err),
			 &err);
	}
	return hweight32(neu_round_living(&squad->round));
}

/* Fail if one of the half floats in buffer @id is no number. */
static void check_finite(const struct neu_renderer *r, u32 id)
{
	const size_t len = neu_gpu_len(&r->gpu, id) / 4 * 4;
	u8 *halfs __free(free) = neu_alloc(len);
	struct neu_err err;
	size_t i;

	CHECK_OK(neu_gpu_read(halfs, &r->gpu, id, len, &err), &err);
	for (i = 0; i < len; i += 2)
		if (!half_is_finite(get_le_u16(halfs + i)))
			neu_test_fail(__FILE__, __LINE__,
				      "buffer %u has no number at byte %zu", id,
				      i);
}

/*
 * What a frame leaves to the next ones: a value that is no number would never
 * go away again there.
 */
static void check_light(struct neu_renderer *r)
{
	const struct neu_upscale_chain *chain = neu_renderer_chain(r);
	u32 i;

	check_finite(r, r->light);
	check_finite(r, chain->frame);
	check_finite(r, chain->motion);
	check_finite(r, chain->learned.history[0]);
	check_finite(r, chain->learned.history[1]);
	if (!r->use_volume)
		return;
	check_finite(r, r->history.raw);
	check_finite(r, r->history.previous);
	check_finite(r, r->memory.output);
	for (i = 0; i < NEU_ANCHORS; i++)
		check_finite(r, r->memory.light[i]);
}

/* The last frame is a picture: no color fills it. */
static void check_picture(const struct neu_renderer *r)
{
	enum { PIXELS = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT, SHADES = 256 };
	u32 *pixels __free(free) = neu_alloc_array(PIXELS, NEU_PIXEL_BYTES);
	u32 shades[SHADES] = {};
	struct neu_err err;
	u32 i;

	CHECK_OK(neu_gpu_read(pixels, &r->gpu, r->rgb,
			      (size_t)PIXELS * NEU_PIXEL_BYTES, &err),
		 &err);
	for (i = 0; i < PIXELS; i++)
		shades[pixels[i] >> 8 & 255]++;
	for (i = 0; i < SHADES; i++)
		CHECK_LT(shades[i], PIXELS / 2);
}

/* Keep each damaged face in view, including the second diffuser opening
 * and the disjoint groups of LCD fragments. */
static void draw_fractures(struct neu_renderer *r)
{
	const struct neu_pose origin[] = { { -3450, -5300, 0 },
					   { -620, -19300, 0 },
					   { -13240, -7270, 90000 } };
	const s32 pitch[] = { -9000, 24600, 0 };
	const u32 count[] = { NEU_CASE_HITS, 2, 3 };
	struct neu_squad *squad __free(free) = neu_alloc(sizeof(*squad));
	struct neu_round *round = &squad->round;
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_team_view view = { .round = round, .poses = poses };
	struct neu_err err;
	u32 scene, i;

	for (scene = 0; scene < ARRAY_SIZE(origin); scene++) {
		struct neu_pose at = origin[scene];
		neu_squad_init(squad, 9, NULL);
		neu_renderer_reset_scene(r);
		for (i = 1; i < NEU_FIGHTERS; i++)
			round->players[i].alive = false;
		round->players[0].pose = at;
		round->players[0].pitch = pitch[scene];
		if (scene == 2)
			round->players[0].pose.x = -14400;
		for (i = 0; i < count[scene]; i++) {
			struct neu_impact hit;
			if (scene == 0)
				at.x += 450;
			if (scene == 1 && i)
				at.x = 620;
			if (scene == 2)
				at.z += 130;
			neu_damage_miss(&hit, at, pitch[scene], false, 0,
					i * 9 + 1);
			neu_damage_apply(&round->damage, &hit);
			round->tick = hit.tick + 5;
			CHECK_OK(neu_renderer_render_team_queued(
					 NULL, r, &view, NULL, NULL, &err),
				 &err);
		}
		if (scene == 0)
			CHECK_EQ(round->damage.broken, 1);
		if (scene == 1)
			CHECK(round->damage.marks[0].lamp &&
			      round->damage.splinters[0].section);
		if (scene == 2)
			CHECK_EQ(round->damage.marks[0].strikes, 3);
		check_picture(r);
	}
}

/* All modes, one after the other as in a session. */
static void draw_tier(enum neu_tier tier)
{
	enum { SEED = 9, FRAMES = 130 };
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
#ifdef NEU_GPU_WEBGPU
	const struct neu_webgpu_groups *groups;
#endif
	struct neu_err err;
	u32 mode;
#ifdef NEU_GPU_WEBGPU
	u64 made;
#endif

	load(&r, tier, false);
#ifdef NEU_GPU_WEBGPU
	groups = &r.gpu.session->groups;
#endif
	for (mode = 0; mode < 3; mode++) {
		CHECK_OK(neu_renderer_use_volume(&r, mode == 1, &err), &err);
		neu_renderer_use_networks(&r, mode != 2);
		if (tier == NEU_TIER_MINIMUM)
			draw_fractures(&r);
		/* Buffers that take turns may begin the other way around. */
		play(&r, SEED, FRAMES);
		CHECK_LT(play(&r, SEED, FRAMES), NEU_FIGHTERS);
		check_light(&r);
		check_picture(&r);
		/* The same match once more binds nothing new. */
#ifdef NEU_GPU_WEBGPU
		made = groups->made;
#endif
		play(&r, SEED, FRAMES);
#ifdef NEU_GPU_WEBGPU
		CHECK_EQ(groups->made, made);
#endif
	}
}

NEU_TEST(the_high_tier_draws_all_modes)
{
	draw_tier(NEU_TIER_HIGH);
}

NEU_TEST(the_medium_tier_draws_all_modes)
{
	draw_tier(NEU_TIER_MEDIUM);
}

NEU_TEST(the_low_tier_draws_all_modes)
{
	draw_tier(NEU_TIER_LOW);
}

NEU_TEST(the_minimum_tier_draws_all_modes)
{
	draw_tier(NEU_TIER_MINIMUM);
}

/* The first pixels of buffer @id, which are RGB24 in a word each. */
static u32 *read_pixels(const struct neu_renderer *r, u32 id, size_t nr)
{
	u32 *pixels = neu_alloc_array(nr, NEU_PIXEL_BYTES);
	struct neu_err err;

	CHECK_OK(neu_gpu_read(pixels, &r->gpu, id, nr * NEU_PIXEL_BYTES, &err),
		 &err);
	return pixels;
}

/* Page @page of the inspector, and that it leaves the frame as it is. */
static void check_page(struct neu_renderer *r, size_t page, const u32 *frame)
{
	enum { PIXELS = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT };
	enum { INSET = NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT };
	u32 *shown __free(free) = NULL;
	u32 *inset __free(free) = NULL;
	struct neu_preview preview;
	size_t same = 0;
	size_t i;

	neu_renderer_inspect(r, page);
	play(r, 9, 4);
	CHECK(neu_renderer_preview(&preview, r));
	CHECK_EQ(preview.index, page);
	CHECK_EQ(preview.count, NEU_PRACTICE_MEMORY_LAYERS);
	if (has_gpu_times(&r->gpu))
		CHECK_GT(preview.timing.gpu_ms, 0.0);
	else
		CHECK_EQ(preview.timing.gpu_ms, 0.0);
	CHECK_EQ(preview.rgb, neu_gpu_buffer(&r->gpu, r->inspector.rgb));
	shown = read_pixels(r, r->rgb, PIXELS);
	CHECK_MEMEQ(shown, frame, (size_t)PIXELS * NEU_PIXEL_BYTES);
	inset = read_pixels(r, r->inspector.rgb, INSET);
	for (i = 0; i < INSET; i++)
		same += inset[i] == inset[0];
	CHECK_LT(same, (size_t)INSET);
}

NEU_TEST(each_page_of_the_inspector_shows_and_times_its_stage)
{
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	u32 *frame __free(free) = NULL;
	struct neu_err err;
	size_t page;

	load(&r, NEU_TIER_HIGH, false);
	CHECK_OK(neu_renderer_use_volume(&r, true, &err), &err);
	play(&r, 9, 4);
	frame = read_pixels(&r, r.rgb, NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT);
	for (page = 1; page <= NEU_PRACTICE_MEMORY_LAYERS; page++)
		check_page(&r, page, frame);
}

#if defined(__APPLE__) && defined(NEU_GPU_WEBGPU)
/* The memory of this process, with what the GPU has for it. */
static u64 footprint(void)
{
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
	task_vm_info_data_t info;

	CHECK_EQ(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info,
			   &count),
		 KERN_SUCCESS);
	return info.phys_footprint;
}

/* What malloc() has given out, to Dawn and Metal too. */
static u64 heap(void)
{
	malloc_statistics_t stats;

	malloc_zone_statistics(NULL, &stats);
	return stats.size_in_use;
}

static void play_long(enum neu_tier tier, bool volume)
{
	/*
	 * Metal's own share comes and goes by 60 MiB. But whatever somebody
	 * forgets to release has an object, which takes more than 16 bytes.
	 */
	enum { WARMUP = 600, FRAMES = 3000, ROOM = 128 << 20 };
	enum { HEAP_ROOM = FRAMES * 16 };
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	const struct neu_webgpu_groups *groups;
	struct neu_err err;
	u64 before, after;
	u64 heap_before, heap_after;
	u32 i;

	load(&r, tier, true);
	CHECK_OK(neu_renderer_use_volume(&r, volume, &err), &err);
	groups = &r.gpu.session->groups;
	play(&r, 7, WARMUP);
	before = footprint();
	heap_before = heap();
	for (i = 1; i <= FRAMES / WARMUP; i++) {
		play(&r, 7 + i, WARMUP);
		check_light(&r);
	}
	after = footprint();
	heap_after = heap();
	pr_info("tier %d%s: %llu MiB, then %llu MiB, heap %llu KiB, then %llu KiB, %u bind groups",
		tier, volume ? " volume" : "", before >> 20, after >> 20,
		heap_before >> 10, heap_after >> 10, groups->nr);
	CHECK_LT(after, before + ROOM);
	CHECK_LT(heap_after, heap_before + HEAP_ROOM);
	/* The table never starts again. */
	CHECK_EQ(groups->nr, groups->made);
	CHECK_LT(groups->nr, NEU_WEBGPU_BIND_GROUPS / 2);
}

NEU_TEST_IGNORED(long_matches_of_neural_shading_take_no_more_memory)
{
	enum neu_tier tier;

	for (tier = NEU_TIER_MINIMUM; tier < NEU_TIERS; tier++)
		play_long(tier, false);
}

NEU_TEST_IGNORED(long_matches_of_neural_radiance_take_no_more_memory)
{
	enum neu_tier tier;

	for (tier = NEU_TIER_MINIMUM; tier < NEU_TIERS; tier++)
		play_long(tier, true);
}

/*
 * As the player does it when somebody picks another tier: the next renderer is
 * there before the last one goes. After every fourth, none is left.
 */
NEU_TEST_IGNORED(renderers_come_and_go)
{
	/*
	 * Metal gives memory back when it likes, up to 110 MiB later. But a
	 * renderer takes more than ROOM, and Dawn's device 80 KB of the heap.
	 */
	enum { TURNS = 4, FRAMES = 30, ROOM = 256 << 20 };
	enum { HEAP_ROOM = (TURNS - 1) * NEU_TIERS * (32 << 10) };
	struct neu_renderer renderers[2] = {};
	u64 before = 0, heap_before = 0;
	struct neu_renderer *r;
	struct neu_err err;
	u32 turn, i;

	for (turn = 0; turn < TURNS; turn++) {
		for (i = 0; i < NEU_TIERS; i++) {
			r = &renderers[i % 2];
			load(r, (enum neu_tier)i, true);
			CHECK_OK(neu_renderer_use_volume(r, (turn + i) % 2,
							 &err),
				 &err);
			play(r, i + 1, FRAMES);
			check_picture(r);
			neu_renderer_destroy(&renderers[(i + 1) % 2]);
		}
		neu_renderer_destroy(r);
		pr_info("%llu MiB, heap %llu KiB", footprint() >> 20,
			heap() >> 10);
		if (!turn) {
			before = footprint();
			heap_before = heap();
		}
	}
	CHECK_LT(footprint(), before + ROOM);
	CHECK_LT(heap(), heap_before + HEAP_ROOM);
}
#endif
