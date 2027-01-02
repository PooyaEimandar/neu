/*
 * Neural Radiance in play: switching, gates, pass times, damage and live combat
 * against the memory, and the light field it is built from.
 */
#include <unistd.h>

#include "internals.h"
#include "neu/base/file.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/memory/frontline.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"
#include "neu/world/arena/elimination/bots.h"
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

static void load(struct neu_renderer *r)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(r, path, neu_scale_plan(NEU_TIER_HIGH),
				   &err),
		 &err);
}

/* The same in Neural Radiance. */
static void load_volume(struct neu_renderer *r)
{
	struct neu_err err;
	char path[NEU_PATH];

	load(r);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(r, path, &err), &err);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(r, path, &err), &err);
	CHECK_OK(neu_renderer_use_volume(r, true, &err), &err);
}

/* The file that an environment variable names, or NULL. */
static FILE *capture_file(const char *variable)
{
	const char *path = getenv(variable);
	struct neu_err err;
	FILE *file = NULL;

	if (path)
		CHECK_OK(neu_create_file(&file, path, &err), &err);
	return file;
}

static void capture(FILE *file, const struct neu_renderer *r)
{
	const struct neu_bytes rgb = neu_renderer_rgb24(r);
	struct neu_err err;

	if (file)
		CHECK_OK(neu_write_all(file, rgb.data, rgb.len, &err), &err);
}

static void capture_end(FILE *file)
{
	struct neu_err err;

	if (!file)
		return;
	CHECK_OK(neu_flush(file, &err), &err);
	fclose(file);
}

/* Everybody stands still. */
static const struct neu_fighter_motion still[NEU_FIGHTERS];

/* Draw what fighter 0 sees. Return the GPU's milliseconds. */
static double draw(struct neu_renderer *r, const struct neu_round *round,
		   const struct neu_fighter_motion *poses)
{
	const struct neu_team_view view = { .round = round, .poses = poses };
	struct neu_err err;
	double seconds;

	CHECK_OK(neu_renderer_render_team_queued(&seconds, r, &view, NULL, NULL,
						 &err),
		 &err);
	return seconds * 1000.0;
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

/* Whether the display still is what copy_display() kept. */
static bool shows(const struct neu_renderer *r, const u8 *kept)
{
	const struct neu_bytes rgb = neu_renderer_rgb24(r);

	CHECK_EQ(rgb.len, RGB_BYTES);
	return memcmp(rgb.data, kept, RGB_BYTES) == 0;
}

/* Free it with free(). */
static u8 *__ownership_returns(malloc)
	copy_display(const struct neu_renderer *r)
{
	return memcpy(neu_alloc(RGB_BYTES), neu_renderer_rgb24(r).data,
		      RGB_BYTES);
}

static u8 *__ownership_returns(malloc) copy_light(const struct neu_renderer *r)
{
	const struct neu_bytes light = neu_gpu_bytes(&r->gpu, r->light);

	return memcpy(neu_alloc(light.len), light.data, light.len);
}

/* Read the live probes beside the two central cases, for both gates. */
static void case_samples(u8 samples[6][4], struct neu_renderer *r, u32 buffer,
			 u32 broken, u32 peeled)
{
	struct neu_spatial *field = &r->weapon.spatial;
	s32 args[NEU_WORLD_ARGS] = {};
	float room[NEU_PARAMS];
	struct neu_err err;
	neu_cmd_t cmd;
	mtl_blit_encoder_t blit;

	neu_practice_room_params(room);
	neu_practice_yard_params(room);
	room[30] = (float)broken;
	args[NEU_ARG_PEELED] = (s32)peeled;
	memcpy(args, room, sizeof(room));
	CHECK_OK(neu_gpu_command(&cmd, &r->gpu, &err), &err);
	neu_spatial_relight(field, &r->gpu, cmd, args);
	neu_cmd_commit(cmd);
	neu_spatial_submitted(field);
	CHECK_OK(neu_gpu_wait(NULL, cmd, &err), &err);
	CHECK_OK(neu_gpu_command(&cmd, &r->gpu, &err), &err);
	blit = [cmd blitCommandEncoder];
	for (u32 i = 0; i < 6; i++) {
		/* Last two read the recovered fraction in the doorway. */
		const u32 x = i >= 4 ? 72 : (i & 1) ? 80 : 63;
		const u32 z =
			i >= 4 ? 85 + (i - 4) * NEU_FIELD_Z :
				 ((i & 1) ? 94 : 73) + (i / 2) * NEU_FIELD_Z;

		[blit copyFromTexture:(i >= 4 ? field->lost : field->live)
				     sourceSlice:0
				     sourceLevel:0
				    sourceOrigin:MTLOriginMake(x, 1, z)
				      sourceSize:MTLSizeMake(1, 1, 1)
					toBuffer:neu_gpu_buffer(&r->gpu, buffer)
			       destinationOffset:i * 256
			  destinationBytesPerRow:256
			destinationBytesPerImage:256];
	}
	[blit endEncoding];
	neu_cmd_commit(cmd);
	CHECK_OK(neu_gpu_wait(NULL, cmd, &err), &err);
	const u8 *bytes = neu_gpu_data(&r->gpu, buffer);
	for (u32 i = 0; i < 6; i++)
		memcpy(samples[i], bytes + i * 256, 4);
}

NEU_TEST(spatial_cases_relight_with_all_lamps_on)
{
	const enum neu_kernel kernels[] = {
		NEU_KERNEL_pyramidUnpack,
		NEU_KERNEL_pyramidRefine,
		NEU_KERNEL_fieldResolve,
		NEU_KERNEL_fieldRelight,
	};
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	char *source __free(free) =
		neu_practice_shader_source(neu_trained, neu_output);
	u8 intact[6][4], partial[6][4], one[6][4], both[6][4], reset[6][4];
	struct neu_err err;
	u32 buffer;

	CHECK_OK(neu_gpu_compile(&r.gpu, neu_bytes(source, strlen(source)),
				 kernels, ARRAY_SIZE(kernels), &err),
		 &err);
	CHECK_OK(neu_viewmodel_prepare_spatial(&r.weapon, &r.gpu, &err), &err);
	CHECK_OK(neu_gpu_alloc(&buffer, &r.gpu, 6 * 256, &err), &err);
	case_samples(intact, &r, buffer, 0, 0);
	case_samples(partial, &r, buffer, 0, BIT(18) | BIT(19));
	CHECK_MEMEQ(partial, intact, 4 * sizeof(intact[0]));
	case_samples(partial, &r, buffer, 0, BIT(10) | BIT(11));
	case_samples(one, &r, buffer, 1, 0);
	case_samples(both, &r, buffer, 3, 0);
	case_samples(reset, &r, buffer, 0, 0);
	for (u32 i = 0; i < 4; i++) {
		CHECK_GT(both[i][0] + both[i][1] + both[i][2],
			 intact[i][0] + intact[i][1] + intact[i][2]);
		CHECK_MEMEQ(one[i], (i & 1) ? intact[i] : both[i], 4);
		if (i & 1) {
			CHECK_MEMEQ(partial[i], intact[i], 4);
		} else {
			const int sum =
				partial[i][0] + partial[i][1] + partial[i][2];
			CHECK_GT(sum,
				 intact[i][0] + intact[i][1] + intact[i][2]);
			CHECK_LT(sum, both[i][0] + both[i][1] + both[i][2]);
		}
	}
	/* The closed gate hides the south case. With the gate raised,
	 * both removals contribute to this one probe. */
	CHECK_EQ(one[4][2], 0);
	CHECK_GT(one[5][2], 0);
	CHECK_GT(both[5][2], one[5][2]);
	CHECK_GT(both[5][2], both[4][2]);
	CHECK_MEMEQ(reset, intact, sizeof(reset));
}

#if NEU_PATH_REFERENCE
NEU_TEST_IGNORED(spatial_exact_reconstruction)
{
	/* Requires exported Frontline lighting and Apple GPU. */
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_blob teacher __cleanup(neu_blob_free) = {};
	struct neu_blob decoded __cleanup(neu_blob_free) = {};
	struct neu_err err;
	char path[NEU_PATH];
	size_t differ = 0;
	size_t i;

	load(&r);
	local_path(path, "frontline-volume-01/world.neuv");
	CHECK(neu_renderer_prepare_volume(&r, path, &err));
	CHECK_OK(neu_viewmodel_prepare_spatial(&r.weapon, &r.gpu, &err), &err);
	local_path(path, "frontline-spatial-04/teacher.rgba");
	CHECK_OK(neu_read_file(&teacher, path, &err), &err);
	CHECK_OK(neu_viewmodel_read_spatial(&decoded, &r.weapon, &r.gpu, &err),
		 &err);
	CHECK_EQ(decoded.len, teacher.len);
	for (i = 0; i < decoded.len; i++)
		differ += decoded.data[i] != teacher.data[i];
	CHECK_EQ(differ, 0);
}

/* Paths that the light of a cell is the mean of. */
enum { FIELD_PATHS = 1024 };

/*
 * Bake the light of one state of the gate into the teacher's buffer, a few
 * cells a command buffer: a busy GPU stops long ones. Try a stopped one again.
 */
static void bake_field(struct neu_renderer *r, u32 buffer, float open)
{
	enum { CELLS = 128 };
	static const struct neu_damage intact;
	const u32 total = NEU_FIELD_CELLS / 2;
	s32 args[NEU_WORLD_ARGS];
	struct neu_passes passes;
	mtl_compute_encoder_t enc;
	float p[NEU_PARAMS];
	struct neu_err err;
	u32 first, n;
	u32 stopped = 0;
	int ret;

	neu_practice_room_params(p);
	neu_practice_yard_params(p);
	/* Train without removable cargo. No actors, LCDs or weapon. */
	p[30] = 63.0F;
	p[56] = (float)NEU_FIELD_X;
	p[57] = (float)NEU_FIELD_Y;
	p[58] = (float)NEU_FIELD_Z;
	p[8] = open;
	neu_practice_world_args(args, p, &intact, 0);
	args[92] = (s32)float_bits((float)FIELD_PATHS);
	for (first = 0; first < total;) {
		n = min_t(u32, CELLS, total - first);
		/* The first cell of this dispatch, of 32 threads each. */
		args[59] = (s32)first;
		@autoreleasepool {
			CHECK_OK(neu_inspect_start(&passes, &r->inspector,
						   &r->gpu, &err),
				 &err);
			CHECK_OK(neu_viewmodel_begin_world(&enc, &r->weapon,
							   &r->gpu, &passes, p,
							   NULL, 0, NULL, &err),
				 &err);
			neu_gpu_run(&r->gpu, enc, NEU_KERNEL_fieldTeacher,
				    NEU_BUFFERS(buffer), args, NEU_WORLD_ARGS,
				    128, DIV_ROUND_UP(n * 32, 128), 1);
			ret = neu_passes_finish(NULL, &passes, enc, &err);
		}
		if (!ret) {
			first += CELLS;
			continue;
		}
		if (++stopped > 20)
			CHECK_OK(ret, &err);
		sleep(1);
	}
}

NEU_TEST_IGNORED(export_frontline_field)
{
	/* Offline export of the light field's teacher, requires Apple GPU. */
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_bytes data;
	struct neu_err err;
	char path[NEU_PATH];
	char out[NEU_PATH];
	u32 buffer;

	local_path(out, "frontline-spatial-04");
	CHECK_OK(neu_create_dirs(out, &err), &err);
	load(&r);
	CHECK_OK(neu_gpu_alloc(&buffer, &r.gpu, (size_t)NEU_FIELD_SAMPLES * 4,
			       &err),
		 &err);
	bake_field(&r, buffer, 0.0F);
	bake_field(&r, buffer, 1.0F);
	data = neu_gpu_bytes(&r.gpu, buffer);
	CHECK(memcmp(data.data, data.data + NEU_FIELD_SAMPLES,
		     NEU_FIELD_SAMPLES) != 0);
	CHECK_OK(neu_path_join(path, out, "teacher.rgba", &err), &err);
	CHECK_OK(neu_write_file(path, data.data, data.len, &err), &err);
}
#endif

NEU_TEST_IGNORED(volume_switch_and_gate_depth)
{
	/* Requires Phase 14 field and Apple GPU. */
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	u8 *closed __free(free) = NULL;
	u8 *first __free(free) = NULL;
	struct neu_round round;
	struct neu_err err;
	u32 i;

	load_volume(&r);
	neu_round_init(&round);
	round.players[0].pose = (struct neu_pose){ 0, -4200, 0 };
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].pose = (struct neu_pose){
			((s32)i - 1) * 750 - 1500,
			3800,
			180000,
		};
	draw(&r, &round, still);
	first = copy_display(&r);
	for (i = 0; i < 2; i++) {
		CHECK_OK(neu_renderer_use_volume(&r, false, &err), &err);
		draw(&r, &round, still);
		CHECK(!shows(&r, first));
		CHECK_OK(neu_renderer_use_volume(&r, true, &err), &err);
		draw(&r, &round, still);
		/* The switch must not change Neural Radiance's output. */
		CHECK(shows(&r, first));
		CHECK(!neu_renderer_recalled_view(&r));
	}
	round.tick++;
	round.open = false;
	draw(&r, &round, still);
	closed = copy_display(&r);
	CHECK(!shows(&r, first) && !neu_renderer_recalled_view(&r));
	for (i = 1; i < NEU_FIGHTERS; i++)
		round.players[i].alive = false;
	draw(&r, &round, still);
	/* Actors must not leak through the closed gate. */
	CHECK(shows(&r, closed));
	round.open = true;
	draw(&r, &round, still);
	/* Robots must be visible with the gate open. */
	CHECK(!shows(&r, first));
}

/* Print the median time of every page of one view. */
static void time_pages(struct neu_renderer *r, const struct neu_round *round,
		       const char *scene)
{
	struct neu_preview preview;
	double times[15];
	size_t page, k;

	neu_renderer_reset_scene(r);
	for (k = 0; k < 20; k++)
		draw(r, round, still);
	for (page = 1; page <= NEU_PRACTICE_MEMORY_LAYERS; page++) {
		neu_renderer_inspect(r, page);
		for (k = 0; k < ARRAY_SIZE(times); k++) {
			draw(r, round, still);
			CHECK(neu_renderer_preview(&preview, r));
			times[k] = preview.timing.gpu_ms;
		}
		sort(times, ARRAY_SIZE(times));
		pr_err("%s %s median %.3f ms", scene, preview.timing.name,
		       times[7]);
	}
	neu_renderer_inspect(r, 0);
}

NEU_TEST_IGNORED(volume_pass_times)
{
	/* Profile the 720p field on an Apple GPU. */
	static const struct {
		const char *scene;
		struct neu_pose pose;
		/* The others stand in view. */
		bool crowd;
	} views[] = {
		{ "spawn", { 0, -19900, 52200 }, false },
		{ "center", { 0, -7200, 0 }, true },
		{ "lcd", { -13600, -6990, 90000 }, false },
	};
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct neu_round round;
	size_t v;
	u32 i;

	load_volume(&r);
	for (v = 0; v < ARRAY_SIZE(views); v++) {
		neu_round_init(&round);
		round.players[0].pose = views[v].pose;
		for (i = 1; views[v].crowd && i < NEU_FIGHTERS; i++)
			round.players[i].pose = (struct neu_pose){
				((s32)i - 3) * 1100,
				-3150,
				180000,
			};
		time_pages(&r, &round, views[v].scene);
	}
}

/* One tick of the round, and the motion that fighter 0 sees of the others. */
static void step(struct neu_squad *squad, struct neu_fighter_motion *poses,
		 struct neu_command command)
{
	struct neu_fighter old[NEU_FIGHTERS];
	struct neu_arena view;
	u32 id;

	memcpy(old, squad->round.players, sizeof(old));
	neu_squad_step(squad, command);
	for (id = 1; id < NEU_FIGHTERS; id++) {
		neu_round_view(&view, &squad->round, 0, id);
		neu_fighters_advance(&poses[id], old[id].pose, &view,
				     neu_squad_tracking(squad, id));
	}
}

/* What fighter 0 damages: a monitor, a wall lamp or a freight case. */
enum target { TARGET_LCD, TARGET_WALL, TARGET_CASE };

static const struct run {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	enum target target;
	u32 frames;
} damage_runs[] = {
	{ "lcd", { -17400, -6990, 90000 }, 0, TARGET_LCD, 204 },
	{ "wall", { 0, -19900, 180000 }, 0, TARGET_WALL, 114 },
	{ "case", { -2100, -4740, 0 }, -19500, TARGET_CASE, 150 },
};

static struct neu_command damage_command(enum target target, u32 t)
{
	const bool right = t >= 110 && t < 121;
	const bool left = t >= 150 && t < 161;
	struct neu_command command = {};

	switch (target) {
	case TARGET_LCD:
		command.forward = t >= 12 && t < 54;
		command.fire = t == 75;
		command.strafe = (s8)(right - left);
		command.turn = 3600 * (left - right);
		break;
	case TARGET_WALL:
		command.fire = t >= 18 && t < 80;
		command.turn = t >= 22 && t < 81 ? 480 : 0;
		break;
	case TARGET_CASE:
		command.fire = t >= 22 && t < 54;
		break;
	}
	return command;
}

static void check_damage(const struct neu_damage *damage, enum target target)
{
	switch (target) {
	case TARGET_LCD:
		CHECK_EQ(damage->n_wrecks, 1);
		break;
	case TARGET_WALL:
		CHECK_GT(damage->marks[0].tick, 0);
		break;
	case TARGET_CASE:
		CHECK_EQ(damage->broken, 1);
		break;
	}
}

/* Pixels in the middle of the world light, on the monitor, that changed. */
static size_t monitor_changes(const struct neu_renderer *r, const u8 *before)
{
	const u8 *now = neu_gpu_data(&r->gpu, r->light);
	size_t n = 0;
	size_t x, y, i;

	for (y = 260; y < 460; y++) {
		for (x = 540; x < 740; x++) {
			i = (x + y * 1280) * 8;
			n += memcmp(before + i, now + i, 6) != 0;
		}
	}
	return n;
}

/* A cut to @state, without anything from the frames before. */
static void cut(struct neu_renderer *r, const struct neu_round *state,
		const struct neu_fighter_motion *poses)
{
	neu_renderer_reset_motion(r);
	draw(r, state, poses);
}

/*
 * Clear transient decals. The crack follows its own first-hit coordinates and
 * stays frozen while adjacent readouts animate.
 */
static void check_crack(struct neu_renderer *r, struct neu_round *state,
			const struct neu_fighter_motion *poses)
{
	struct neu_wreck *wreck = &state->damage.wrecks[0];
	u8 *original __free(free) = NULL;

	memset(state->damage.marks, 0, sizeof(state->damage.marks));
	cut(r, state, poses);
	original = copy_light(r);
	state->tick += 48;
	cut(r, state, poses);
	CHECK_EQ(monitor_changes(r, original), 0);
	wreck->at[0][0] = (s8)(wreck->at[0][0] + 52);
	cut(r, state, poses);
	CHECK_GT(monitor_changes(r, original), 1000);
}

/*
 * Stop the clock and cut to a second viewpoint and back. Same object, same
 * round. Avoid temporal blending across the cuts.
 */
static void check_cuts(struct neu_renderer *r, struct neu_round *state,
		       const struct neu_fighter_motion *poses,
		       const struct run *run)
{
	struct neu_round second;
	u8 *first __free(free) = NULL;

	state->tick += 140;
	neu_renderer_use_temporal(r, false);
	second = *state;
	second.players[0].pose.yaw += 9000;
	if (run->target == TARGET_LCD)
		second.players[0].pose.z += 320;
	else
		second.players[0].pose.x += 170;
	cut(r, state, poses);
	first = copy_display(r);
	cut(r, &second, poses);
	cut(r, state, poses);
	if (!shows(r, first))
		neu_test_fail(__FILE__, __LINE__, "%s changed on return",
			      run->name);
	if (run->target == TARGET_LCD)
		check_crack(r, state, poses);
	neu_renderer_use_temporal(r, true);
}

NEU_TEST_IGNORED(damage_views)
{
	/* Needs the Frontline field and Apple GPU. */
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	FILE *file = capture_file("NEU_DAMAGE_CAPTURE");
	const struct run *run;
	double times[204];
	size_t i;
	u32 t;

	load_volume(&r);
	for (i = 0; i < ARRAY_SIZE(damage_runs); i++) {
		struct neu_fighter_motion poses[NEU_FIGHTERS] = {};

		run = &damage_runs[i];
		neu_squad_init(squad, 13, NULL);
		squad->round.players[0].pose = run->pose;
		squad->round.players[0].pitch = run->pitch;
		neu_renderer_reset_scene(&r);
		for (t = 0; t < run->frames; t++) {
			step(squad, poses, damage_command(run->target, t));
			times[t] = draw(&r, &squad->round, poses);
			capture(file, &r);
		}
		sort(times, run->frames);
		check_damage(&squad->round.damage, run->target);
		check_cuts(&r, &squad->round, poses, run);
		pr_err("%s: %u frames, GPU p95 %.2f ms, both cuts passed",
		       run->name, run->frames, times[run->frames * 95 / 100]);
	}
	capture_end(file);
}

/* What happens in the last test: somebody runs by, or fighter 0 fires. */
enum fight { FIGHT_RUN, FIGHT_CASE, FIGHT_LCD };

static const struct combat {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	enum fight fight;
	u32 frames;
} combats[] = {
	{ "run", { 0, -8060, 0 }, -10400, FIGHT_RUN, 84 },
	{ "case", { -2100, -4740, 0 }, -19500, FIGHT_CASE, 120 },
	{ "lcd", { -13240, -6990, 90000 }, 0, FIGHT_LCD, 96 },
};

/* Fighter 1 runs through the view alone. */
static void step_run(struct neu_squad *squad, struct neu_fighter_motion *poses)
{
	const struct neu_command commands[NEU_FIGHTERS] = {
		[1] = { .forward = 1 },
	};
	struct neu_round *round = &squad->round;
	struct neu_fighter old[NEU_FIGHTERS];
	struct neu_arena view;
	u32 id;

	memcpy(old, round->players, sizeof(old));
	neu_round_step(round, commands);
	CHECK_EQ(round->players[1].pose.x - old[1].pose.x, 90);
	for (id = 1; id < NEU_FIGHTERS; id++) {
		neu_round_view(&view, round, 0, id);
		neu_fighters_advance(&poses[id], old[id].pose, &view,
				     neu_squad_tracking(squad, id));
	}
}

/*
 * After the damage, compare what the memory recalled with the live frame.
 * Unaffected surfaces still use the original anchor, changed pixels must stay
 * live. @intact is the light before the damage.
 */
static void check_memory(const struct neu_renderer *r, const u8 *intact,
			 const struct combat *combat)
{
	const struct neu_gpu *gpu = &r->gpu;
	const u8 *result = neu_gpu_data(gpu, r->memory.output);
	const u8 *tags = neu_gpu_data(gpu, r->map.tags);
	const u8 *now = neu_gpu_data(gpu, r->light);
	const size_t pixels = neu_extent_pixels(r->world);
	const u8 *a, *n, *m;
	size_t changed = 0;
	bool moved;
	size_t i;

	for (i = 0; i < pixels; i++) {
		a = intact + 8 * i;
		n = now + 8 * i;
		m = result + 8 * i;
		CHECK(get_le_u16(m + 6) == get_le_u16(n + 6));
		if (tags[i] == 0)
			CHECK(get_le_u64(m) == get_le_u64(n));
		if (combat->fight == FIGHT_CASE)
			moved = get_le_u16(a + 6) != get_le_u16(n + 6);
		else
			moved = tags[i] == 0 && memcmp(a, n, 6) != 0;
		if (!moved)
			continue;
		changed++;
		if (get_le_u64(m) != get_le_u64(n))
			neu_test_fail(__FILE__, __LINE__,
				      "Old damage state leaked into %s",
				      combat->name);
	}
	if (changed <= 1000)
		neu_test_fail(__FILE__, __LINE__,
			      "No substantial change after %s impact",
			      combat->name);
	pr_err("%s: %zu changed pixels preserved", combat->name, changed);
}

/* The shots landed, and every bot moved from where it was in @start. */
static void check_fight(const struct neu_round *round,
			const struct neu_fighter *start,
			const struct combat *combat, u32 shots)
{
	const struct neu_impact *mark = &round->damage.marks[0];
	struct neu_pose a;
	struct neu_pose b;
	bool moved = true;
	u32 i;

	for (i = 1; i < NEU_FIGHTERS; i++) {
		a = start[i].pose;
		b = round->players[i].pose;
		moved = moved && (a.x != b.x || a.z != b.z);
	}
	CHECK(moved);
	if (combat->fight == FIGHT_CASE) {
		CHECK_EQ(shots, NEU_CASE_HITS);
		CHECK_EQ(round->damage.broken, 1);
	} else {
		CHECK_EQ(shots, 1);
		CHECK(mark->glass && mark->shattered);
	}
}

static void fight(struct neu_renderer *r, const struct combat *combat,
		  FILE *file)
{
	struct neu_squad *squad __free(free) = neu_zalloc(sizeof(*squad));
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	struct neu_round *round = &squad->round;
	struct neu_fighter start[NEU_FIGHTERS];
	struct neu_command command = {};
	u8 *intact __free(free) = NULL;
	double gpu_ms[120];
	u32 shots = 0;
	u32 t;

	neu_squad_init(squad, 13, NULL);
	round->players[0].pose = combat->pose;
	round->players[0].pitch = combat->pitch;
	if (combat->fight == FIGHT_RUN)
		round->players[1].pose =
			(struct neu_pose){ -3780, -5120, 90000 };
	memcpy(start, round->players, sizeof(start));
	neu_renderer_reset_scene(r);
	for (t = 0; t < combat->frames; t++) {
		if (combat->fight == FIGHT_RUN) {
			step_run(squad, poses);
		} else {
			/*
			 * Fire at a case or panel while all five NPCs move
			 * under the same squad logic as the interactive game.
			 */
			command.fire = combat->fight == FIGHT_CASE ?
					       t >= 18 && t < 50 :
					       t == 18;
			step(squad, poses, command);
		}
		shots += round->players[0].fired;
		gpu_ms[t] = draw(r, round, poses);
		capture(file, r);
		if (t == 0)
			intact = copy_light(r);
	}
	sort(gpu_ms, combat->frames);
	pr_err("%s: %u rendered frames, %u shots, GPU p95 %.2f ms, peak %.2f ms",
	       combat->name, combat->frames, shots,
	       gpu_ms[combat->frames * 95 / 100], gpu_ms[combat->frames - 1]);
	if (combat->fight == FIGHT_RUN)
		return;
	check_fight(round, start, combat, shots);
	/* Revisit the same camera after a cut. */
	for (t = 0; t < 2; t++) {
		round->players[0].pose.yaw =
			(combat->pose.yaw + (t == 0 ? 180000 : 0)) % 360000;
		round->tick++;
		draw(r, round, poses);
	}
	CHECK(neu_renderer_recalled_view(r));
	CHECK(intact);
	check_memory(r, intact, combat);
}

NEU_TEST_IGNORED(volume_live_combat)
{
	/* Requires Phase 14 field and Apple GPU. */
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	/* Optional sequence of actual game frames for visual inspection. */
	FILE *file = capture_file("NEU_VOLUME_CAPTURE");
	size_t i;

	load_volume(&r);
	for (i = 0; i < ARRAY_SIZE(combats); i++)
		fight(&r, &combats[i], file);
	capture_end(file);
}
