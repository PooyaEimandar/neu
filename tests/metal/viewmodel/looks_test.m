/*
 * The weapon and fighters against the gear tracer. Each scene is drawn once
 * with the native shading and then over many passes with the traced fragments,
 * at the same tick and pose. Writes the layers and the fitting records under
 * local/arena for research/arena/looks_gap.py. Reference preset only; needs an
 * Apple GPU and the Hybrid weights.
 */
#include <time.h>

#include "moments.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/mem.h"
#include "neu/render/embedded.h"
#include "neu/render/light.h"
#include "neu/renderer/viewmodel/trace.h"
#include "views.h"

enum {
	PIXELS = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT,
	/* What gearParts writes for one rig. */
	RIG_BYTES = NEU_GEAR_LIGHT_PARTS * NEU_GEAR_LIGHT_INPUTS * 4
};

/* A renderer and the tracer of its weapon and fighters. */
struct tracer {
	struct neu_renderer renderer;
	struct neu_trace_gear gear;
};

/* A new one, which the caller gives back with tracer_free(). */
static struct tracer *tracer_new(void)
{
	struct tracer *t = malloc(sizeof(*t));
	struct neu_err err;

	CHECK(t);
	views_load(&t->renderer, NEU_TIER_HIGH);
	CHECK_OK(neu_viewmodel_prepare_trace(&t->gear, &t->renderer.weapon,
					     &t->renderer.gpu,
					     t->renderer.weights, &err),
		 &err);
	return t;
}

static void tracer_free(struct tracer *t)
{
	neu_trace_destroy(&t->gear);
	neu_renderer_destroy(&t->renderer);
	free(t);
}

static struct neu_bytes read_buffer(const struct tracer *t, u32 buffer)
{
	return neu_gpu_bytes(&t->renderer.gpu, buffer);
}

static void read_layers(const struct tracer *t)
{
	struct neu_err err;

	CHECK_OK(neu_viewmodel_read_layers(&t->renderer.weapon,
					   &t->renderer.gpu, &t->gear, &err),
		 &err);
}

/* Pose the tracer's meshes as @view draws them, and clear the records. */
static void pose_tracer(struct neu_team *team, struct tracer *t,
			const struct neu_team_view *view)
{
	struct neu_err err;

	neu_renderer_team_params(team, &t->renderer, view);
	CHECK_OK(neu_viewmodel_pose_trace(&t->renderer.weapon, &t->renderer.gpu,
					  &t->gear, team->params, team->actors,
					  team->count, &err),
		 &err);
	memset(neu_gpu_data(&t->renderer.gpu, t->gear.records), 0,
	       neu_gpu_len(&t->renderer.gpu, t->gear.records));
}

static void set_args(struct neu_trace_gear *gear, size_t pass, u32 samples,
		     u32 records, size_t debug)
{
	gear->args[0] = (u32)pass;
	gear->args[1] = samples;
	gear->args[2] = records;
	gear->args[3] = (u32)debug;
}

/* Draw the native frame and write it with its two layers. */
static void write_native(struct tracer *t, const struct neu_team_view *view,
			 const char *out, const char *name)
{
	views_draw(&t->renderer, view, 1);
	views_write(out, neu_renderer_rgb24(&t->renderer), "%s.rgb", name);
	read_layers(t);
	views_write(out, read_buffer(t, t->gear.foreground), "%s.native.f16",
		    name);
	views_write(out, read_buffer(t, t->gear.world), "%s.world.f16", name);
}

/*
 * What gearParts read about the weapon, then about each fighter: the p[2].y its
 * records carry, then the inputs of its parts.
 */
static void write_parts(const struct tracer *t, const struct neu_team *team,
			const char *out, const char *name)
{
	const struct neu_bytes parts = read_buffer(t, t->gear.parts);
	struct neu_blob file __cleanup(neu_blob_free) = {};
	u8 height[4];
	size_t i;

	for (i = 0; i <= team->count; i++) {
		put_le_float(i == 0 ? 0.0F : team->actors[i - 1].pose[9],
			     height);
		neu_blob_append(&file, height, sizeof(height));
		neu_blob_append(&file, parts.data + i * RIG_BYTES, RIG_BYTES);
	}
	views_write(out, neu_blob_bytes(&file), "%s.parts", name);
}

/*
 * Keep the fully covered pixels: their index, then the record. One in @every,
 * in diagonals. Return how many.
 */
static size_t write_records(const struct tracer *t, size_t every,
			    const char *out, const char *name)
{
	const u8 *records = read_buffer(t, t->gear.records).data;
	struct neu_blob kept __cleanup(neu_blob_free) = {};
	struct neu_trace_record record;
	size_t count = 0;
	u8 index[4];
	size_t i;

	for (i = 0; i < PIXELS; i++) {
		memcpy(&record, records + i * sizeof(record), sizeof(record));
		if (record.vertices[3] == 0 ||
		    (i + i / NEU_OUTPUT_WIDTH) % every != 0)
			continue;
		put_le_u32((u32)i, index);
		neu_blob_append(&kept, index, sizeof(index));
		neu_blob_append(&kept, &record, sizeof(record));
		count++;
	}
	views_write(out, neu_blob_bytes(&kept), "%s.records", name);
	return count;
}

static double now(void)
{
	return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

/*
 * Trace @passes passes from sample @first on, and write the mean of the
 * foreground.
 */
static void write_trace(struct tracer *t, const struct neu_team_view *view,
			const char *out, const char *name, size_t passes,
			size_t first)
{
	float *sum = calloc(4 * (size_t)PIXELS, sizeof(*sum));
	struct neu_blob mean __cleanup(neu_blob_free) = {};
	struct neu_viewmodel *vm = &t->renderer.weapon;
	const u8 *halfs;
	double start;
	size_t pass;
	size_t i;

	CHECK(sum);
	neu_viewmodel_use_trace(vm, &t->gear);
	/* Find each pixel's nearest surface before recording, untraced. */
	set_args(&t->gear, 0, 0, 2, 0);
	views_draw(&t->renderer, view, 1);
	for (pass = 0; pass < passes; pass++) {
		set_args(&t->gear, first + pass, 4, 1,
			 views_env("NEU_LOOKS_DEBUG", 0));
		start = now();
		views_draw(&t->renderer, view, 1);
		read_layers(t);
		halfs = read_buffer(t, t->gear.foreground).data;
		for (i = 0; i < 4 * (size_t)PIXELS; i++)
			sum[i] += half_to_float(get_le_u16(halfs + 2 * i));
		if (pass == 0)
			pr_err("%s: %zu triangles, first pass %.2f s", name,
			       t->gear.triangle_count, now() - start);
	}
	neu_viewmodel_use_trace(vm, NULL);
	neu_blob_resize(&mean, 8 * (size_t)PIXELS);
	for (i = 0; i < 4 * (size_t)PIXELS; i++)
		put_le_u16(half_from_float(sum[i] / (float)passes),
			   mean.data + 2 * i);
	views_write(out, neu_blob_bytes(&mean), "%s.trace.f16", name);
	free(sum);
}

/*
 * Draw one scene natively, then trace it over @passes passes from sample @first
 * on. Writes the frame, the layers and the records under @out.
 */
static void trace_scene(struct tracer *t, const char *out, const char *name,
			const struct neu_team_view *view, size_t passes,
			size_t first)
{
	struct neu_team team;
	size_t count;

	write_native(t, view, out, name);
	pose_tracer(&team, t, view);
	write_trace(t, view, out, name, passes, first);
	count = write_records(t, 1, out, name);
	pr_err("%s: %zu records", name, count);
	CHECK_GT(count, 1000);
	write_parts(t, &team, out, name);
}

/* Whether NEU_LOOKS_SCENE leaves the scene @name out. */
static bool skipped(const char *name)
{
	const char *only = getenv("NEU_LOOKS_SCENE");

	return only && only[0] != '\0' && !neu_streq(only, name);
}

/* The folder "<folder>/seed-<NEU_LOOKS_SEED>". */
static void seed_folder(char out[NEU_PATH], const char *folder)
{
	struct neu_err err;

	views_path(out, "%s/seed-%zu", folder, views_env("NEU_LOOKS_SEED", 0));
	CHECK_OK(neu_create_dirs(out, &err), &err);
}

NEU_TEST_IGNORED(gear_reference)
{
	/*
	 * Requires an Apple GPU with ray tracing in render pipelines, and the
	 * Hybrid weights. NEU_LOOKS_PASSES x 4 samples per pixel;
	 * NEU_LOOKS_SEED starts an independent sequence, to measure the
	 * tracer's own noise.
	 */
	const size_t passes = views_env("NEU_LOOKS_PASSES", 64);
	const size_t first = views_env("NEU_LOOKS_SEED", 0) * passes;
	const struct views_scene *scene;
	struct neu_team_view view;
	struct neu_round round;
	struct tracer *tracer;
	char out[NEU_PATH];
	size_t i;

	seed_folder(out, "looks-gap-01");
	tracer = tracer_new();
	for (i = 0; i < ARRAY_SIZE(views_scenes); i++) {
		scene = &views_scenes[i];
		if (skipped(scene->name))
			continue;
		views_round(&round, scene, true);
		view = views_team(&round, NULL, scene->aim);
		trace_scene(tracer, out, scene->name, &view, passes, first);
	}
	tracer_free(tracer);
}

/* @y += @x * @w, then without its negative values. */
static void layer(float y[NEU_GEAR_LIGHT_HIDDEN], const float *x,
		  const float (*w)[NEU_GEAR_LIGHT_HIDDEN], size_t in)
{
	size_t i;
	size_t j;

	for (j = 0; j < NEU_GEAR_LIGHT_HIDDEN; j++) {
		for (i = 0; i < in; i++)
			y[j] += x[i] * w[i][j];
		y[j] = fmaxf(y[j], 0.0F);
	}
}

/* The coefficients of part @row of a frame: 16 of the weapon, then fighters. */
static void light_part(float c[NEU_GEAR_LIGHT_OUTPUTS],
		       const struct neu_gear_light_net *net,
		       const float inputs[NEU_GEAR_LIGHT_INPUTS], size_t row)
{
	const size_t rig = row < NEU_GEAR_LIGHT_PARTS ? 0 : 1;
	float a[NEU_GEAR_LIGHT_HIDDEN];
	float b[NEU_GEAR_LIGHT_HIDDEN];
	size_t i;
	size_t j;

	memcpy(a,
	       net->part[rig * NEU_GEAR_LIGHT_PARTS +
			 row % NEU_GEAR_LIGHT_PARTS],
	       sizeof(a));
	memcpy(b, net->mix_bias[rig], sizeof(b));
	memcpy(c, net->last_bias[rig], sizeof(net->last_bias[rig]));
	layer(a, inputs, net->first[rig], NEU_GEAR_LIGHT_INPUTS);
	layer(b, a, net->mix[rig], NEU_GEAR_LIGHT_HIDDEN);
	for (j = 0; j < NEU_GEAR_LIGHT_OUTPUTS; j++)
		for (i = 0; i < NEU_GEAR_LIGHT_HIDDEN; i++)
			c[j] += b[i] * net->last[rig][i][j];
}

NEU_TEST_IGNORED(gear_light_matches_the_cpu)
{
	/*
	 * Requires the same as gear_reference. The light network of a frame on
	 * the GPU against the same arithmetic here, on the inputs that frame
	 * gave it.
	 */
	struct tracer *tracer = tracer_new();
	struct neu_viewmodel *vm = &tracer->renderer.weapon;
	float inputs[NEU_GEAR_LIGHT_INPUTS];
	float c[NEU_GEAR_LIGHT_OUTPUTS];
	const struct views_scene *scene;
	struct neu_gear_light file;
	struct neu_team_view view;
	struct neu_blob given;
	struct neu_round round;
	struct neu_team team;
	struct neu_err err;
	float largest = 0.0F;
	float worst = 0.0F;
	const u8 *from;
	float on_gpu;
	size_t row;
	size_t i;
	size_t j;

	CHECK_OK(neu_gear_light_load(&file, neu_embedded_gear_light_neuh(),
				     &err),
		 &err);
	for (i = 0; i < ARRAY_SIZE(views_scenes); i++) {
		scene = &views_scenes[i];
		/* A recording pass writes the inputs. It traces nothing. */
		set_args(&tracer->gear, 0, 0, 2, 0);
		views_round(&round, scene, true);
		view = views_team(&round, NULL, scene->aim);
		pose_tracer(&team, tracer, &view);
		neu_viewmodel_use_trace(vm, &tracer->gear);
		views_draw(&tracer->renderer, &view, 1);
		neu_viewmodel_use_trace(vm, NULL);
		CHECK_OK(neu_viewmodel_read_light(&given, vm,
						  &tracer->renderer.gpu, &err),
			 &err);
		for (row = 0; row < (team.count + 1) * NEU_GEAR_LIGHT_PARTS;
		     row++) {
			memcpy(inputs,
			       read_buffer(tracer, tracer->gear.parts).data +
				       row * sizeof(inputs),
			       sizeof(inputs));
			light_part(c, &file.net, inputs, row);
			from = given.data +
			       row / NEU_GEAR_LIGHT_PARTS * NEU_LIGHT_STEP +
			       row % NEU_GEAR_LIGHT_PARTS * 2 *
				       NEU_GEAR_LIGHT_OUTPUTS;
			for (j = 0; j < NEU_GEAR_LIGHT_OUTPUTS; j++) {
				on_gpu =
					half_to_float(get_le_u16(from + 2 * j));
				worst = fmaxf(worst, fabsf(on_gpu - c[j]));
				largest = fmaxf(largest, fabsf(c[j]));
			}
		}
		neu_blob_free(&given);
	}
	pr_err("largest difference %.4f, largest coefficient %.2f",
	       (double)worst, (double)largest);
	CHECK_LT(worst, 0.01F);
	CHECK_GT(largest, 0.1F);
	neu_gear_light_destroy(&file);
	tracer_free(tracer);
}

NEU_TEST_IGNORED(gear_native)
{
	/*
	 * The native frames of the same scenes alone, for scoring a shader or
	 * response change against an earlier trace: looks_gap.py --other.
	 * NEU_LOOKS_NAME names the folder under looks-gap-01.
	 */
	const struct views_scene *scene;
	struct neu_team_view view;
	struct neu_round round;
	struct tracer *tracer;
	char out[NEU_PATH];
	size_t i;

	views_folder(out, "looks-gap-01", "NEU_LOOKS_NAME", "native");
	tracer = tracer_new();
	for (i = 0; i < ARRAY_SIZE(views_scenes); i++) {
		scene = &views_scenes[i];
		views_round(&round, scene, true);
		view = views_team(&round, NULL, scene->aim);
		write_native(tracer, &view, out, scene->name);
	}
	tracer_free(tracer);
}

/* Whether @p is 1.5 to 10 m ahead of @eye, and in its view. */
static bool in_view(struct neu_pose eye, struct neu_pose p)
{
	const double x = (double)(p.x - eye.x);
	const double z = (double)(p.z - eye.z);
	const double heading =
		(double)eye.yaw * 1e-3 * 3.14159265358979 / 180.0;
	const double ahead = x * sin(heading) + z * cos(heading);
	const double side = x * cos(heading) - z * sin(heading);

	return ahead > 1500.0 && ahead < 10000.0 && fabs(side) < 0.7 * ahead;
}

/* Up to five fighters in view of the player. Return how many. */
static u32 gather(struct neu_round *round,
		  struct neu_fighter_motion poses[NEU_FIGHTERS], u32 *state)
{
	const struct neu_pose eye = round->players[0].pose;
	struct neu_fighter *body;
	struct neu_pose p;
	u32 fighters = 0;
	int attempt;
	u32 i;

	for (i = 1; i < NEU_FIGHTERS; i++) {
		body = &round->players[i];
		for (attempt = 0; attempt < 24; attempt++) {
			p = moments_place(state);
			if (!in_view(eye, p))
				continue;
			body->pose = p;
			body->alive = true;
			moments_pose(&poses[i], state, round, i, true);
			fighters++;
			break;
		}
	}
	return fighters;
}

/*
 * A random moment: the player anywhere, mostly level and sometimes looking
 * anywhere up or down, with fighters ahead, a dead bank, or a reload. Return
 * how many fighters there are.
 */
static u32 make_moment(struct neu_round *round,
		       struct neu_fighter_motion poses[NEU_FIGHTERS],
		       float *aim, size_t n)
{
	u32 state = moments_seed(n);
	struct neu_pose at;
	u32 fighters;
	s32 pitch;

	at = moments_place(&state);
	pitch = moments_unit(&state) < 0.7F ?
			moments_range(&state, -15000, 10000) :
			moments_range(&state, -NEU_MAX_PITCH, NEU_MAX_PITCH);
	views_empty_room(round, at, pitch);
	memset(poses, 0, NEU_FIGHTERS * sizeof(*poses));
	fighters = gather(round, poses, &state);
	if (moments_unit(&state) < 0.3F) {
		if (fighters > 0 && moments_unit(&state) < 0.7F)
			at = round->players[1].pose;
		moments_cut_bank(round, at.x, at.z,
				 1 + moments_next(&state) % 3);
	}
	*aim = moments_unit(&state) < 0.3F ? 1.0F : 0.0F;
	if (*aim == 0.0F && moments_unit(&state) < 0.3F)
		round->players[0].weapon.reload =
			(u8)moments_range(&state, 1, NEU_TICK_HZ);
	return fighters;
}

NEU_TEST_IGNORED(gear_records)
{
	/*
	 * Requires the same as gear_reference. Seeded random moments all over
	 * the map for fitting the native lighting: up to five fighters 1.5 to
	 * 10 m ahead, dead banks, the weapon at the hip, in the sight or
	 * reloading. NEU_LOOKS_SCENES views of NEU_LOOKS_PASSES x 4 samples, a
	 * third of the pixels. No passes write the network's inputs (.parts)
	 * alone.
	 */
	const size_t scenes = views_env("NEU_LOOKS_SCENES", 48);
	const size_t passes = views_env("NEU_LOOKS_PASSES", 16);
	const size_t begin = views_env("NEU_LOOKS_FIRST", 0);
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_blob log = {};
	struct neu_team_view view;
	struct neu_round round;
	struct neu_team team;
	struct tracer *tracer;
	struct neu_err err;
	struct neu_pose eye;
	char number[NEU_NUMBER];
	char out[NEU_PATH];
	char line[160];
	char name[32];
	u32 fighters;
	size_t count;
	size_t pass;
	size_t n;
	float aim;

	views_path(out, "looks-train-04");
	CHECK_OK(neu_create_dirs(out, &err), &err);
	tracer = tracer_new();
	for (n = begin; n < scenes; n++) {
		fighters = make_moment(&round, poses, &aim, n);
		view = views_team(&round, poses, aim);
		pose_tracer(&team, tracer, &view);
		neu_viewmodel_use_trace(&tracer->renderer.weapon,
					&tracer->gear);
		set_args(&tracer->gear, 0, 0, 2, 0);
		views_draw(&tracer->renderer, &view, 1);
		for (pass = 0; pass < passes; pass++) {
			set_args(&tracer->gear, pass, 4, 1, 0);
			views_draw(&tracer->renderer, &view, 1);
		}
		neu_viewmodel_use_trace(&tracer->renderer.weapon, NULL);
		neu_scnprintf(name, sizeof(name), "view-%03zu", n);
		write_parts(tracer, &team, out, name);
		if (passes == 0)
			continue;
		count = write_records(tracer, 3, out, name);
		eye = round.players[0].pose;
		neu_fmt_float(number, aim);
		pr_err("view %zu: at %d,%d yaw %d fighters %u aim %s records %zu",
		       n, eye.x, eye.z, eye.yaw, fighters, number, count);
		neu_blob_append(&log, line,
				neu_scnprintf(line, sizeof(line),
					      "%zu,%d,%d,%d,%u,%s,%zu\n", n,
					      eye.x, eye.z, eye.yaw, fighters,
					      number, count));
	}
	views_write(out, neu_blob_bytes(&log), "views-%zu.csv", begin);
	neu_blob_free(&log);
	tracer_free(tracer);
}

/*
 * Robots in gaits, headings and places the scenes above leave out, held out of
 * the robots' response fit (robot_looks.py): walking under the lamp of the near
 * scene and with it dead, turned, from behind, between four banks, a pair and a
 * close-up. @stride is that of neu_fighters_sample().
 */
struct pose_scene {
	const char *name;
	s32 x;
	s32 z;
	s32 pitch;
	bool dark;
	u32 count;
	struct views_fighter fighters[2];
	float stride[2];
};

static const struct pose_scene pose_scenes[] = {
	{ "walk",
	  2600,
	  -9300,
	  -2600,
	  false,
	  1,
	  { { 3, 2400, -6200, 170000 } },
	  { 0.6F } },
	{ "walk-dark",
	  2600,
	  -9300,
	  -2600,
	  true,
	  1,
	  { { 3, 2400, -6200, 170000 } },
	  { 0.6F } },
	{ "turned",
	  2600,
	  -9300,
	  -2600,
	  false,
	  1,
	  { { 4, 3100, -6700, 115000 } },
	  { -0.5F } },
	{ "back",
	  2600,
	  -9300,
	  -2600,
	  false,
	  1,
	  { { 1, 2600, -6100, 10000 } },
	  { 1.0F } },
	{ "between",
	  0,
	  -7950,
	  -3000,
	  false,
	  1,
	  { { 3, 0, -3300, 180000 } },
	  { 0.3F } },
	{ "between-dark",
	  0,
	  -7950,
	  -3000,
	  true,
	  1,
	  { { 3, 0, -3300, 180000 } },
	  { 0.3F } },
	{ "pair",
	  0,
	  -7950,
	  -4000,
	  false,
	  2,
	  { { 2, -1200, -4300, 200000 }, { 5, 1400, -3700, 150000 } },
	  { 0.8F, -0.3F } },
	{ "close",
	  2600,
	  -9300,
	  -1500,
	  false,
	  1,
	  { { 3, 2300, -7300, 200000 } },
	  { -0.9F } },
};

NEU_TEST_IGNORED(gear_poses)
{
	/*
	 * As gear_reference, for pose_scenes: looks-poses-01/seed-N. A dark
	 * scene cuts both tubes of the bank over the first fighter.
	 */
	const size_t passes = views_env("NEU_LOOKS_PASSES", 64);
	const size_t first = views_env("NEU_LOOKS_SEED", 0) * passes;
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	const struct pose_scene *scene;
	struct neu_team_view view;
	struct neu_round round;
	struct tracer *tracer;
	char out[NEU_PATH];
	size_t i;
	u32 k;

	seed_folder(out, "looks-poses-01");
	tracer = tracer_new();
	for (i = 0; i < ARRAY_SIZE(pose_scenes); i++) {
		scene = &pose_scenes[i];
		if (skipped(scene->name))
			continue;
		views_empty_room(&round,
				 (struct neu_pose){ scene->x, scene->z, 0 },
				 scene->pitch);
		memset(poses, 0, sizeof(poses));
		for (k = 0; k < scene->count; k++) {
			views_place(&round, &scene->fighters[k]);
			neu_fighters_sample(&poses[scene->fighters[k].id],
					    scene->stride[k]);
		}
		if (scene->dark)
			moments_cut_bank(&round, scene->fighters[0].x,
					 scene->fighters[0].z, 3);
		view = views_team(&round, poses, 0.0F);
		trace_scene(tracer, out, scene->name, &view, passes, first);
	}
	tracer_free(tracer);
}
