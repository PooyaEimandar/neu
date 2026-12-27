/*
 * The floor under standing fighters against the gear tracer: what
 * research/arena/train_caster.py learns from. Reference preset only.
 */
#include "moments.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/renderer/viewmodel/trace.h"
#include "views.h"

enum {
	/* Per edge of the traced floor, and values per texel and light. */
	TEXELS = 80,
	VALUES = 9,
	LIGHT = 13
};

/* The floor around one fighter, traced. */
struct tracer {
	struct neu_renderer renderer;
	struct neu_trace_gear gear;
	u32 truth;
	u32 light;
};

static void tracer_create(struct tracer *t)
{
	struct neu_gpu *gpu = &t->renderer.gpu;
	struct neu_err err;

	views_load(&t->renderer, NEU_TIER_HIGH);
	CHECK_OK(neu_viewmodel_prepare_trace(&t->gear, &t->renderer.weapon, gpu,
					     t->renderer.weights, &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&t->truth, gpu,
			       (size_t)TEXELS * TEXELS * VALUES * 4, &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&t->light, gpu, (size_t)LIGHT * 4, &err), &err);
}

static void tracer_destroy(struct tracer *t)
{
	neu_trace_destroy(&t->gear);
	neu_renderer_destroy(&t->renderer);
}

/* Trace the floor around the one fighter that @team shows. */
static void trace_floor(struct tracer *t, const struct neu_team_view *view,
			const struct neu_team *team, size_t seed,
			size_t samples)
{
	struct neu_viewmodel *vm = &t->renderer.weapon;
	struct neu_gpu *gpu = &t->renderer.gpu;
	const struct neu_actor *actors = team->actors;
	s32 state[NEU_WORLD_ARGS];
	struct neu_passes passes;
	mtl_compute_encoder_t enc;
	struct neu_err err;

	CHECK_EQ(team->count, 1);
	CHECK_OK(neu_viewmodel_pose_trace(vm, gpu, &t->gear, team->params,
					  actors, 1, &err),
		 &err);
	neu_practice_world_args(state, team->params, &view->round->damage,
				view->round->tick);
	neu_practice_mark_fighters(state, actors, 1);
	CHECK_OK(neu_inspect_start(&passes, &t->renderer.inspector, gpu, &err),
		 &err);
	CHECK_OK(neu_viewmodel_begin_world(&enc, vm, gpu, &passes, team->params,
					   actors, 1, state, &err),
		 &err);
	[enc setBytes:actors length:sizeof(actors[0]) atIndex:8];
	[enc setBytes:state length:sizeof(state) atIndex:9];
	[enc setAccelerationStructure:t->gear.scene atBufferIndex:10];
	neu_gpu_run(gpu, enc, NEU_KERNEL_casterTruth,
		    NEU_BUFFERS(t->truth, t->light, t->gear.weights,
				t->gear.posed, t->gear.triangles),
		    NEU_ARGS((s32)seed, (s32)samples, 0, 0), TEXELS, TEXELS, 1);
	CHECK_OK(neu_passes_finish(NULL, &passes, enc, &err), &err);
}

/*
 * Seeded: a random fighter anywhere on the map, and the only one. The camera
 * stands far away, so its weapon shades nothing. @pose is the fighter's.
 */
static void tracer_run(float pose[NEU_PARAMS], struct tracer *t, size_t seed,
		       size_t samples, bool falls)
{
	struct neu_fighter_motion poses[NEU_FIGHTERS] = {};
	u32 state = moments_seed(seed);
	struct neu_team_view view;
	struct neu_round round;
	struct neu_team team;
	struct neu_pose eye;
	struct neu_pose at;

	views_empty_room(&round, (struct neu_pose){}, 0);
	at = moments_place(&state);
	round.players[1].pose = at;
	round.players[1].alive = true;
	do {
		eye = moments_place(&state);
	} while (hypot((double)(eye.x - at.x), (double)(eye.z - at.z)) <
		 8000.0);
	round.players[0].pose = eye;
	moments_pose(&poses[1], &state, &round, 1, falls);
	view = views_team(&round, poses, 0.0F);
	neu_renderer_team_params(&team, &t->renderer, &view);
	trace_floor(t, &view, &team, seed, samples);
	memcpy(pose, team.actors[0].pose, sizeof(team.actors[0].pose));
}

/* Value @i of a buffer of floats. */
static float value(const struct tracer *t, u32 buffer, size_t i)
{
	return get_le_float(neu_gpu_bytes(&t->renderer.gpu, buffer).data +
			    4 * i);
}

NEU_TEST_IGNORED(caster_records)
{
	/*
	 * Requires the ray tracer and the material network. One fighter a file:
	 * its 60 pose values, casterLight's 13, then casterTruth's nine per
	 * texel, as FP32 and FP16. NEU_CASTER_SCENES files of
	 * NEU_CASTER_SAMPLES, from NEU_CASTER_FIRST, into arena/NEU_CASTER_OUT.
	 */
	enum { FLOATS = NEU_PARAMS + LIGHT, HALFS = TEXELS * TEXELS * VALUES };
	const size_t scenes = views_env("NEU_CASTER_SCENES", 3000);
	const size_t samples = views_env("NEU_CASTER_SAMPLES", 128);
	struct tracer *tracer = malloc(sizeof(*tracer));
	float pose[NEU_PARAMS];
	struct neu_blob file = {};
	char out[NEU_PATH];
	size_t n;
	size_t i;

	CHECK(tracer);
	views_folder(out, ".", "NEU_CASTER_OUT", "caster-train-01");
	tracer_create(tracer);
	neu_blob_resize(&file, FLOATS * 4 + HALFS * 2);
	for (n = views_env("NEU_CASTER_FIRST", 0); n < scenes; n++) {
		@autoreleasepool {
			tracer_run(pose, tracer, n, samples, false);
		}
		for (i = 0; i < NEU_PARAMS; i++)
			put_le_float(pose[i], file.data + 4 * i);
		for (i = 0; i < LIGHT; i++)
			put_le_float(value(tracer, tracer->light, i),
				     file.data + 4 * (NEU_PARAMS + i));
		for (i = 0; i < HALFS; i++)
			put_le_u16(half_from_float(
					   value(tracer, tracer->truth, i)),
				   file.data + FLOATS * 4 + 2 * i);
		views_write(out, neu_blob_bytes(&file), "%05zu.caster", n);
	}
	neu_blob_free(&file);
	tracer_destroy(tracer);
	free(tracer);
}

/* How far the game's shadows, and no shadows at all, are from the trace. */
struct score {
	double off;
	double none;
	size_t count;
};

/* Compare one traced floor. Return the darkest texel. */
static float score_floor(struct score *score, const struct tracer *tracer,
			 bool lies)
{
	float least = 1.0F;
	float v[VALUES];
	size_t texel;
	size_t i;
	float real;
	float x;
	float z;

	for (texel = 0; texel < TEXELS * TEXELS; texel++) {
		for (i = 0; i < VALUES; i++)
			v[i] = value(tracer, tracer->truth, texel * VALUES + i);
		/* Off the fighter's floor, or behind a wall from it. */
		if (v[8] < 0.0F)
			continue;
		CHECK(v[8] <= 1.0F);
		x = ((float)(texel % TEXELS) + 0.5F) / 40.0F * 2.0F - 2.0F;
		z = ((float)(texel / TEXELS) + 0.5F) / 40.0F * 2.0F - 2.0F;
		if (x * x + z * z >= 4.0F) {
			CHECK_EQ(v[8], 1.0F);
			continue;
		}
		least = min(least, v[8]);
		if (lies || !(v[0] >= 0.0F))
			continue;
		real = (v[4] + v[6]) / max(v[5] + v[7], 1.0e-6F);
		score->off += (double)fabsf(v[8] - real);
		score->none += (double)fabsf(1.0F - real);
		score->count++;
	}
	return least;
}

NEU_TEST_IGNORED(caster_shadows_stay_near_the_trace)
{
	/*
	 * Requires the ray tracer and the material network. What the game
	 * leaves of the light around fighters it never trained on, against the
	 * trace.
	 */
	struct tracer *tracer = malloc(sizeof(*tracer));
	float pose[NEU_PARAMS];
	struct score score = {};
	u32 fallen = 0;
	bool lies;
	size_t n;

	CHECK(tracer);
	tracer_create(tracer);
	for (n = 20000; n < 20024; n++) {
		@autoreleasepool {
			tracer_run(pose, tracer, n, 256, true);
		}
		lies = pose[42] < 0.0F;
		CHECK_LT(score_floor(&score, tracer, lies), 0.75F);
		fallen += lies;
	}
	pr_err("off by %.4f, without shadows %.4f, %u fallen",
	       score.off / (double)score.count,
	       score.none / (double)score.count, fallen);
	CHECK(fallen > 0 && fallen < 24);
	CHECK_LT(score.off, 0.5 * score.none);
	tracer_destroy(tracer);
	free(tracer);
}

/* The first free place 3.4 m around @at, from the south, that looks at it. */
static struct neu_pose eye_near(struct neu_pose at)
{
	struct neu_pose from;
	struct neu_pose half;
	double a;
	s32 turn;

	for (turn = 0; turn < 360; turn += 15) {
		a = (double)turn * 3.14159265358979 / 180.0;
		from.x = at.x - (s32)(3400.0 * sin(a));
		from.z = at.z - (s32)(3400.0 * cos(a));
		from.yaw = turn * 1000;
		half = (struct neu_pose){ (from.x + at.x) / 2,
					  (from.z + at.z) / 2, 0 };
		if (moments_free(from) && moments_free(half))
			return from;
	}
	return at;
}

NEU_TEST_IGNORED(caster_views)
{
	/*
	 * Requires the material network. The robots of caster_records from
	 * NEU_CASTER_FIRST on, each seen from above at 3.4 m, as
	 * arena/NEU_CASTER_OUT/<seed>.rgb.
	 */
	const size_t scenes = views_env("NEU_CASTER_SCENES", 10012);
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_renderer renderer;
	struct neu_team_view view;
	struct neu_round round;
	char out[NEU_PATH];
	struct neu_err err;
	u32 state;
	size_t n;

	views_folder(out, ".", "NEU_CASTER_OUT", "caster-views-01");
	views_load(&renderer, NEU_TIER_HIGH);
	for (n = views_env("NEU_CASTER_FIRST", 10000); n < scenes; n++) {
		state = moments_seed(n);
		memset(poses, 0, sizeof(poses));
		views_empty_room(&round, (struct neu_pose){}, -17000);
		round.players[1].pose = moments_place(&state);
		round.players[1].alive = true;
		moments_pose(&poses[1], &state, &round, 1, false);
		round.players[0].pose = eye_near(round.players[1].pose);
		view = views_team(&round, poses, 0.0F);
		CHECK_OK(neu_renderer_render_team_queued(NULL, &renderer, &view,
							 NULL, NULL, &err),
			 &err);
		views_write(out, neu_renderer_rgb24(&renderer), "%zu.rgb", n);
	}
	neu_renderer_destroy(&renderer);
}
