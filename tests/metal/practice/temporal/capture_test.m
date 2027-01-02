/*
 * Supervise temporal reconstruction with four subpixel rays at one pose. Only
 * the unshifted, single-sample live renderer advances the recurrence.
 */
#include "../internals.h"

#include "neu/base/file.h"
#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/render/fighter.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/practice/memory.h"
#include "neu/renderer/practice/temporal.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

#if NEU_PATH_REFERENCE

enum {
	/* World pixels of the High tier, and one sample in every 8 x 8 tile. */
	PIXELS = 1280 * 720,
	SAMPLES = PIXELS / 64,
	TICKS = 16,
	RAYS = 4
};

static const float offsets[RAYS][2] = {
	{ -0.375F, -0.125F },
	{ 0.125F, -0.375F },
	{ 0.375F, 0.125F },
	{ -0.125F, 0.375F },
};

/* The arguments of temporalCapture, and the buffers it compares. */
struct pair {
	s32 args[NEU_RECALL_ARGS];
	u32 base;
	u32 prior;
	u32 result;
	u32 stored;
};

/* What the last frame recalled from memory. */
static void recall_pair(struct pair *out, const struct neu_renderer *r)
{
	const struct neu_recall *memory = &r->memory;
	struct neu_recall_hit hit;

	if (!neu_recall_find(&hit, &memory->state, r->history.has_source))
		neu_test_fail(__FILE__, __LINE__, "expected a revisit");
	memcpy(out->args, hit.args, sizeof(out->args));
	out->args[123] = (s32)float_bits(1.0F);
	out->base = r->light;
	out->prior = memory->light[hit.slot];
	out->result = memory->output;
	out->stored = memory->tags[hit.slot];
}

/* What the last frame reused of the one before. */
static void temporal_pair(struct pair *out, const struct neu_renderer *r)
{
	const struct neu_temporal *history = &r->history;

	if (!history->has_source)
		neu_test_fail(__FILE__, __LINE__,
			      "capture route must be continuous");
	neu_temporal_args(out->args, &history->last, &history->source);
	out->base = history->raw;
	out->prior = history->previous;
	out->result = r->light;
	out->stored = r->map.tags;
}

static void draw(struct neu_renderer *r, const struct neu_team_view *view)
{
	struct neu_err err;

	CHECK_OK(neu_renderer_render_team_queued(NULL, r, view, NULL, NULL,
						 &err),
		 &err);
}

/* Draw the frame, then the same pose with shifted rays, into @pairs. */
static void sample(struct neu_renderer *r, const struct neu_team_view *view,
		   const u32 buffers[RAYS], u32 pairs, u32 seed)
{
	const struct neu_practice_map *map = &r->map;
	const struct neu_gpu *gpu = &r->gpu;
	s32 state[NEU_WORLD_ARGS];
	struct neu_passes passes;
	mtl_compute_encoder_t e;
	struct pair pair = {};
	struct neu_team team;
	struct neu_err err;
	u32 k;

	draw(r, view);
	neu_renderer_team_params(&team, r, view);
	CHECK(r->has_history && r->history.has_last);
	CHECK_OK(neu_inspect_start(&passes, &r->inspector, gpu, &err), &err);
	neu_practice_world_args(state, team.params, &view->round->damage,
				view->round->tick);
	neu_practice_mark_fighters(state, team.actors, team.count);
	CHECK_OK(neu_viewmodel_begin_world(&e, &r->weapon, gpu, &passes,
					   team.params, team.actors, team.count,
					   state, &err),
		 &err);
	for (k = 0; k < RAYS; k++) {
		state[60] = (s32)float_bits(offsets[k][0]);
		state[61] = (s32)float_bits(offsets[k][1]);
		/*
		 * The RGB presentation buffer is scratch space offline. Keep
		 * the live surface IDs for recall and ignore the teacher IDs.
		 */
		neu_gpu_run(gpu, e, NEU_KERNEL_frontEncode,
			    NEU_BUFFERS(map->latent, map->depth, map->weights,
					r->rgb, map->lenses),
			    state, ARRAY_SIZE(state), 128, PIXELS / 128, 1);
		neu_gpu_run(gpu, e, NEU_KERNEL_mapDecode,
			    NEU_BUFFERS(buffers[k], map->latent, map->depth,
					map->weights),
			    state, ARRAY_SIZE(state), 128, PIXELS / 128, 1);
	}
	if (r->remember)
		recall_pair(&pair, r);
	else
		temporal_pair(&pair, r);
	pair.args[122] = (s32)float_bits((float)seed);
	neu_gpu_run(gpu, e, NEU_KERNEL_temporalCapture,
		    NEU_BUFFERS(pairs, pair.base, pair.prior, pair.result,
				buffers[0], buffers[1], buffers[2], buffers[3],
				map->tags, pair.stored),
		    pair.args, ARRAY_SIZE(pair.args), 128,
		    DIV_ROUND_UP(SAMPLES, 128), 1);
	CHECK_OK(neu_passes_finish(NULL, &passes, e, &err), &err);
}

/*
 * Where a camera starts and what each tick adds, in mm and millidegrees.
 * Each camera rail belongs to exactly one split.
 */
struct route {
	struct neu_pose start;
	s32 pitch;
	s32 dx;
	s32 dz;
	s32 turn;
	s32 tilt;
	/* It takes aim along the way. */
	bool aim;
};

static const struct route train_routes[] = {
	{ { 0, -19900, 52200 }, 0, 49, 26, -453, 76, false },
	{ { 14600, -12330, 355000 }, -8200, 0, 80, 315, -197, true },
	{ { -13730, -7120, 88000 }, -1820, 0, 68, 654, 300, false },
	{ { 0, -7130, 22000 }, -5100, -47, 20, -1393, -122, false },
	{ { -6920, -4120, 354000 }, 6100, 25, 38, 369, -230, false },
	{ { 6200, -5200, 32000 }, -31500, -36, 60, -765, 1576, false },
	{ { 750, 5870, 198000 }, 8700, 0, -66, 405, -448, true },
	{ { 13900, -2100, 251000 }, -9600, 0, 72, 1114, -211, false },
};
static const struct route validation_routes[] = {
	{ { 0, 19900, 232200 }, 0, -43, -47, 542, 214, false },
	{ { -920, -4560, 43800 }, -12000, 53, 36, -3105, 884, false },
};
static const struct route test_routes[] = {
	{ { 14400, 2800, 265000 }, -13300, -25, 49, -782, 202, false },
	{ { -1680, -3320, 6500 }, -26000, 74, 0, 151, 314, false },
	{ { 1200, 7250, 194000 }, -3200, -31, -53, 985, 338, true },
	{ { -14000, 5790, 107000 }, 2800, 0, 72, -1540, -374, false },
};

static const struct split {
	const char *name;
	const struct route *routes;
	size_t nr;
	bool train;
} splits[] = {
	{ "train", train_routes, ARRAY_SIZE(train_routes), true },
	{ "validation", validation_routes, ARRAY_SIZE(validation_routes),
	  true },
	{ "test", test_routes, ARRAY_SIZE(test_routes), false },
};

/* One capture: what it draws with and what it is for. */
struct recorder {
	struct neu_renderer *renderer;
	u32 buffers[RAYS];
	u32 pairs;
	/* The set of the cross-view memory, not of the temporal filter. */
	bool persistent;
	/* For training, not for evaluation. */
	bool train;
};

/* Store the first view of a route, and turn away from it once. */
static void store_first(struct neu_renderer *r,
			const struct neu_team_view *view, s32 yaw)
{
	struct neu_round away = *view->round;
	struct neu_team_view turned = *view;

	away.tick = 30;
	away.players[0].pose.yaw = (yaw + 180000) % 360000;
	turned.round = &away;
	draw(r, &turned);
}

/* Follow one route and append its samples to @file. */
static void record_route(const struct recorder *rec, const struct route *route,
			 FILE *file)
{
	static const struct neu_fighter_motion poses[NEU_FIGHTERS];
	const s32 turn = rec->persistent ? clamp(route->turn, -1100, 1100) :
					   route->turn;
	struct neu_renderer *r = rec->renderer;
	struct neu_round round;
	const struct neu_pose *start = &route->start;
	struct neu_team_view view = { .round = &round, .poses = poses };
	struct neu_bytes samples;
	struct neu_err err;
	s32 tick;

	neu_round_init(&round);
	neu_renderer_reset_scene(r);
	for (tick = 0; tick <= TICKS; tick++) {
		round.tick = (u64)tick + (rec->persistent && tick > 0 ? 60 : 0);
		round.players[0].pose = (struct neu_pose){
			start->x + route->dx * tick,
			start->z + route->dz * tick,
			rem_euclid_s32(start->yaw + turn * tick, 360000),
		};
		round.players[0].pitch = route->pitch + route->tilt * tick;
		view.walk = (float)tick * 0.1F;
		view.aim = route->aim ? (float)tick / (float)TICKS : 0.0F;
		@autoreleasepool {
			if (tick == 0) {
				draw(r, &view);
				if (rec->persistent)
					store_first(r, &view, start->yaw);
				continue;
			}
			/* Include returns where the short history was lost. */
			if (rec->persistent && rec->train && tick % 4 == 1)
				neu_renderer_reset_motion(r);
			/*
			 * Keep test samples at identical screen positions for
			 * frame deltas.
			 */
			sample(r, &view, rec->buffers, rec->pairs,
			       rec->train ? (u32)tick : 0);
			samples = neu_gpu_bytes(&r->gpu, rec->pairs);
			CHECK_OK(neu_write_all(file, samples.data, samples.len,
					       &err),
				 &err);
		}
	}
}

static void record_split(const struct recorder *rec, const struct split *split,
			 const char *folder)
{
	struct neu_err err;
	char path[NEU_PATH];
	char name[32];
	FILE *file;
	size_t i;

	neu_scnprintf(name, sizeof(name), "%s.f16", split->name);
	CHECK_OK(neu_path_join(path, folder, name, &err), &err);
	CHECK_OK(neu_create_file(&file, path, &err), &err);
	for (i = 0; i < split->nr; i++)
		record_route(rec, &split->routes[i], file);
	CHECK_OK(neu_flush(file, &err), &err);
	fclose(file);
	pr_info("%s: %zu routes x %d frames x %d pixels", split->name,
		split->nr, TICKS, SAMPLES);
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

/* The training sets keep the layout of the trained High-tier world. */
static void load(struct neu_renderer *r, bool persistent)
{
	struct neu_err err;
	char path[NEU_PATH];

	local_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(r, path, neu_scale_plan(NEU_TIER_HIGH),
				   &err),
		 &err);
	CHECK_OK(neu_renderer_training_extent(
			 r, persistent ? "Memory capture" : "Temporal capture",
			 &err),
		 &err);
	local_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(r, path, &err), &err);
	CHECK_OK(neu_internals_use_light_field(r, &err), &err);
	neu_renderer_use_memory(r, persistent);
}

static void capture(bool persistent)
{
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	struct recorder rec = {
		.renderer = &r,
		.persistent = persistent,
		.train = getenv(persistent ? "NEU_MEMORY_TRAIN" :
					     "NEU_TEMPORAL_TRAIN") != NULL,
	};
	struct neu_err err;
	char folder[NEU_PATH];
	size_t i;

	load(&r, persistent);
	/* Fixed sigmoid(0) gate for reproducible bootstrap rollouts. */
	if (rec.train && !persistent)
		memset(neu_gpu_data(&r.gpu, r.history.weights), 0,
		       neu_gpu_len(&r.gpu, r.history.weights));
	local_path(folder, persistent ? "memory-01" : "temporal-01");
	CHECK_OK(neu_create_dirs(folder, &err), &err);
	CHECK_OK(neu_gpu_pool(rec.buffers, RAYS, &r.gpu, PIXELS * 8, &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&rec.pairs, &r.gpu, SAMPLES * 24 * 2, &err),
		 &err);
	for (i = 0; i < ARRAY_SIZE(splits); i++) {
		if (splits[i].train == rec.train)
			record_split(&rec, &splits[i], folder);
	}
}

NEU_TEST_IGNORED(temporal_routes)
{
	/*
	 * Requires Frontline weights and Apple GPU. Writes a temporal training
	 * or evaluation set.
	 */
	capture(false);
}

NEU_TEST_IGNORED(memory_routes)
{
	/*
	 * Requires Frontline weights and Apple GPU. Writes a cross-view
	 * training or evaluation set.
	 */
	capture(true);
}

#endif
