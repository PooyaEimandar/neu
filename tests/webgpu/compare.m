/*
 * webgpu_compare: every kernel and every draw of a match on Metal and on Dawn.
 *
 *	webgpu_compare [--local <dir>] [--frames 0,60,300] [--only <name>]
 *		       [--rounds 16] <config>...
 *
 * It plays the match of neu_bench, whose configs it takes: see bench/frames.c.
 * capture.m takes the work of some frames out of the renderer with all that it
 * reads. Frame 0 has the work at load with it. Then two gates decide:
 *
 * output	What Dawn writes against what Metal writes, with bounds checks.
 *		Metal with safe math, and once more as it is, say how much two
 *		right answers differ. difference.h has the rule.
 * time		Dawn without its checks, which is how a release runs, against
 *		Metal, in pairs of random order. All jobs of a program together
 *		may take 1.25 times as long as on Metal. What no frame after
 *		frame 0 ran, or no match at all, is rare and may take longer.
 *
 * A pass with several draws is one job, and once more one job for each of its
 * pipelines. The exit code is 1 when a gate does not hold. "seen" counts the
 * jobs that wrote more than one value: "none" stands where no job did, so that
 * the output says nothing.
 *
 * What a match may not run comes at its end, with the last frame as the input:
 * the frame between two others, the player's display and the clock hold, and
 * some more frames of the same place.
 *
 * The line that starts with name=frame is neu_bench's. Its times have the work
 * of this command in them and mean nothing.
 */
#include <getopt.h>

#include "bench/bench.h"
#include "capture.h"
#include "dawn_lane.h"
#include "difference.h"
#include "metal_lane.h"
#include "neu/base/file.h"
#include "neu/renderer/practice.h"

#define TIME_GATE 1.25

/* A batch for a time: work of this long, but no more than so many times. */
#define BATCH_US 2000.0
enum { MOST_TIMES = 400 };

enum { MOST_FRAMES = 16, MOST_ROUNDS = 64, TEXTS = 8 };

/* One program in one config: the worst of its jobs. */
struct row {
	char name[2 * JOB_NAME];
	const char *config;
	u32 jobs;
	/* The jobs that wrote more than one value over and over. */
	u32 seen;
	/* A frame after frame 0 ran it, so it is not only work at load. */
	bool played;
	/* The microseconds of all of them, and the worst ratio of one. */
	double metal;
	double dawn;
	double ratio;
	/* Of the outputs. */
	double score;
	struct difference worst;
	struct difference math;
	struct dawn_notes notes;
	/* The largest buffer that it has. */
	size_t binding;
};

static struct {
	/* The texts that the tool has read, for their names. */
	struct {
		const char *name;
		char *text;
		size_t len;
	} texts[TEXTS];
	struct dawn checked;
	struct dawn fast;
	struct row *rows;
	size_t nr_rows;
	size_t cap_rows;
	/* How often each kernel ran in this frame. */
	struct {
		const char *name;
		u32 runs;
	} runs[64];
	u32 nr_runs;
	const char *config;
	const char *only;
	/* The programs that a replay is for, up to a NULL, or NULL for all. */
	const char *const *wanted;
	const char *local;
	u32 frames[MOST_FRAMES];
	u32 nr_frames;
	u32 rounds;
	u32 frame;
	u32 random;
	bool taking;
	/* What is taken runs in no match, only in tests. */
	bool unplayed;
	/* The frame before the last one, for the one between them. */
	struct neu_blob before;
} compare = { .rounds = 16, .random = 0x9e3779b9 };

static void need(int ret, const char *what, const struct neu_err *err)
{
	if (!ret)
		return;
	pr_err("error: %s: %s", what, err->msg);
	exit(2);
}

/* The rows */

static struct row *row_of(const char *name)
{
	struct row *row;
	size_t i;

	for (i = 0; i < compare.nr_rows; i++) {
		row = &compare.rows[i];
		if (row->config == compare.config && neu_streq(row->name, name))
			return row;
	}
	compare.rows = neu_grow(compare.rows, &compare.cap_rows,
				compare.nr_rows + 1, sizeof(*compare.rows));
	row = &compare.rows[compare.nr_rows++];
	*row = (struct row){ .config = compare.config };
	strlcpy(row->name, name, sizeof(row->name));
	return row;
}

/* The outputs */

struct lanes {
	const struct job *job;
	struct metal_lane metal;
	struct metal_lane safe;
	struct dawn_lane checked;
	struct dawn_lane fast;
};

struct results {
	struct job_result metal;
	struct job_result again;
	struct job_result safe;
	struct job_result dawn;
};

static bool memory_or_image(struct difference *d, const struct lanes *lanes,
			    size_t which, const struct job_result *a,
			    const struct job_result *b)
{
	const struct job *job = lanes->job;

	if (which >= job->nr_memories)
		return difference_of_image(
			d, job, (u32)(which - job->nr_memories), a, b);
	if (!job->memories[which].written)
		return false;
	return difference_of_memory(
		d, job, job_entry(job->kernel, 0, lanes->checked.text),
		(u32)which, a, b);
}

/* Whether there is more in it than one pixel or number, over and over. */
static bool varies(const void *data, size_t size)
{
	return size > 16 && memcmp(data, (const u8 *)data + 16, size - 16);
}

/* Two right answers say little when nothing was drawn. */
static bool shows(const struct job *job, const struct job_result *result)
{
	bool any = false;
	size_t i;

	for (i = 0; i < job->nr_memories; i++)
		any |= job->memories[i].written &&
		       varies(result->memories[i], job->memories[i].size);
	for (i = 0; i < job->nr_images; i++)
		any |= job->images[i].written &&
		       varies(result->images[i], job->images[i].size);
	return any;
}

static void compare_outputs(struct row *row, const struct lanes *lanes,
			    const struct results *r)
{
	const size_t nr = lanes->job->nr_memories + lanes->job->nr_images;
	struct difference dawn, safe, again;
	double score;
	size_t i;

	row->seen += shows(lanes->job, &r->metal);
	for (i = 0; i < nr; i++) {
		if (!memory_or_image(&dawn, lanes, i, &r->metal, &r->dawn))
			continue;
		memory_or_image(&safe, lanes, i, &r->metal, &r->safe);
		memory_or_image(&again, lanes, i, &r->metal, &r->again);
		/* Threads that race give another answer each time. */
		if (difference_score(&dawn, &again) <
		    difference_score(&dawn, &safe))
			safe = again;
		score = difference_score(&dawn, &safe);
		if (score < row->score || (row->score == 0.0 && row->worst.nr &&
					   dawn.other <= row->worst.other))
			continue;
		row->score = score;
		row->worst = dawn;
		row->math = safe;
	}
}

static void run_outputs(struct row *row, struct lanes *lanes)
{
	struct results r;
	struct neu_err err;
	double us;

	job_result_init(&r.metal, lanes->job);
	job_result_init(&r.again, lanes->job);
	job_result_init(&r.safe, lanes->job);
	job_result_init(&r.dawn, lanes->job);
	need(metal_lane_run(&us, &lanes->metal, 1, &err), row->name, &err);
	need(metal_lane_read(&r.metal, &lanes->metal, &err), row->name, &err);
	need(metal_lane_run(&us, &lanes->metal, 1, &err), row->name, &err);
	need(metal_lane_read(&r.again, &lanes->metal, &err), row->name, &err);
	need(metal_lane_run(&us, &lanes->safe, 1, &err), row->name, &err);
	need(metal_lane_read(&r.safe, &lanes->safe, &err), row->name, &err);
	need(dawn_lane_run(NULL, &lanes->checked, 1, &err), row->name, &err);
	need(dawn_lane_read(&r.dawn, &lanes->checked, &err), row->name, &err);
	compare_outputs(row, lanes, &r);
	job_result_destroy(&r.metal);
	job_result_destroy(&r.again);
	job_result_destroy(&r.safe);
	job_result_destroy(&r.dawn);
}

/* The times */

static u32 random_bit(void)
{
	compare.random ^= compare.random << 13;
	compare.random ^= compare.random >> 17;
	compare.random ^= compare.random << 5;
	return compare.random >> 31;
}

static double time_lane(struct lanes *lanes, bool dawn, u32 times,
			const char *name)
{
	struct neu_err err;
	double us;

	if (dawn)
		need(dawn_lane_run(&us, &lanes->fast, times, &err), name, &err);
	else
		need(metal_lane_run(&us, &lanes->metal, times, &err), name,
		     &err);
	return us / times;
}

/* The time of one batch on each, one after the other. */
struct pair {
	double metal;
	double dawn;
};

static int by_sum(const void *a, const void *b)
{
	const struct pair *x = a;
	const struct pair *y = b;
	const double by = x->metal + x->dawn - y->metal - y->dawn;

	return (by > 0.0) - (by < 0.0);
}

/*
 * Other programs use the GPU too, and only ever add time. So the pairs that
 * took longest say little: the median comes from the quicker half.
 */
static void add_times(struct row *row, struct pair *pairs, u32 nr)
{
	double ratios[MOST_ROUNDS];
	double metals[MOST_ROUNDS];
	double ratio;
	double metal;
	u32 i;

	qsort(pairs, nr, sizeof(*pairs), by_sum);
	nr = (nr + 1) / 2;
	for (i = 0; i < nr; i++) {
		ratios[i] = pairs[i].dawn / pairs[i].metal;
		metals[i] = pairs[i].metal;
	}
	ratio = bench_percentile(ratios, nr, 0.5);
	metal = bench_percentile(metals, nr, 0.5);
	row->metal += metal;
	row->dawn += metal * ratio;
	row->ratio = max(row->ratio, ratio);
}

static void run_times(struct row *row, struct lanes *lanes)
{
	struct pair pairs[MOST_ROUNDS];
	bool first;
	double us;
	u32 times;
	u32 i;

	/* Warm both up, and learn how long a batch must be. */
	time_lane(lanes, true, 1, row->name);
	time_lane(lanes, false, 1, row->name);
	us = time_lane(lanes, false, 4, row->name);
	times = (u32)clamp(BATCH_US / max(us, 0.01), 1.0, (double)MOST_TIMES);
	for (i = 0; i < compare.rounds; i++) {
		first = random_bit();
		if (first)
			pairs[i].dawn =
				time_lane(lanes, true, times, row->name);
		pairs[i].metal = time_lane(lanes, false, times, row->name);
		if (!first)
			pairs[i].dawn =
				time_lane(lanes, true, times, row->name);
	}
	add_times(row, pairs, compare.rounds);
}

/* A job */

static void note(struct row *row, const struct lanes *lanes)
{
	const struct dawn_notes *notes = &lanes->checked.notes;
	size_t i;

	row->notes.offsets = max(row->notes.offsets, notes->offsets);
	row->notes.aliases = max(row->notes.aliases, notes->aliases);
	row->notes.empty = max(row->notes.empty, notes->empty);
	for (i = 0; i < lanes->checked.nr_copies; i++)
		row->binding = max(row->binding, lanes->checked.copies[i].size);
}

static void run_job(const char *name, const struct job *job, const char *text,
		    mtl_queue_t queue)
{
	struct lanes lanes = { .job = job };
	struct row *row = row_of(name);
	struct neu_err err;

	need(metal_lane_open(&lanes.metal, job, queue, NULL, &err), name, &err);
	need(metal_lane_open(&lanes.safe, job, queue, job_program(job)->safe,
			     &err),
	     name, &err);
	need(dawn_lane_open(&lanes.checked, job, &compare.checked, text, &err),
	     name, &err);
	run_outputs(row, &lanes);
	note(row, &lanes);
	dawn_lane_close(&lanes.checked);
	metal_lane_close(&lanes.safe);
	if (compare.rounds) {
		need(dawn_lane_open(&lanes.fast, job, &compare.fast, text,
				    &err),
		     name, &err);
		run_times(row, &lanes);
		dawn_lane_close(&lanes.fast);
	}
	metal_lane_close(&lanes.metal);
	row->jobs++;
	row->played |= compare.frame > 0 && !compare.unplayed;
}

/* Whether @draw only fills the depth for later ones that must be equal to it. */
static bool prepares(const struct job_draw *draw)
{
	return draw->program->descriptor.colorAttachments[0].writeMask ==
	       MTLColorWriteMaskNone;
}

/*
 * The draws of @job that have @program, and those without which it would draw
 * nothing. They share all else with it.
 */
static void run_draws(const struct job *job, const struct job_program *program,
		      const char *text, mtl_queue_t queue)
{
	struct job_draw *draws __free(free) =
		neu_alloc_array(job->nr_draws, sizeof(*draws));
	char name[2 * JOB_NAME];
	struct job part = *job;
	bool equal = false;
	size_t i;

	for (i = 0; i < job->nr_draws; i++)
		equal |= job->draws[i].program == program &&
			 job->draws[i].compare == MTLCompareFunctionEqual;
	part.draws = draws;
	part.nr_draws = 0;
	for (i = 0; i < job->nr_draws; i++)
		if (job->draws[i].program == program ||
		    (equal && prepares(&job->draws[i])))
			draws[part.nr_draws++] = job->draws[i];
	snprintf(name, sizeof(name), "%s%s%s", program->names[0],
		 program->names[1][0] ? "+" : "", program->names[1]);
	run_job(name, &part, text, queue);
}

static bool has_name(const struct job_program *program, const char *name)
{
	return neu_streq(program->names[0], name) ||
	       neu_streq(program->names[1], name);
}

static bool named(const struct job_program *program)
{
	const char *const *one = compare.wanted;

	while (one && *one && !has_name(program, *one))
		one++;
	return (!one || *one) &&
	       (!compare.only || has_name(program, compare.only));
}

static void run_pass(const struct job *job, const char *text, mtl_queue_t queue)
{
	const struct job_program *program;
	bool several = false;
	size_t i;
	size_t k;

	for (i = 1; i < job->nr_draws; i++)
		several |= job->draws[i].program != job->draws[0].program;
	if (several && !compare.only && !compare.wanted)
		run_job(job->target.has_depth && job->target.samples > 1 ?
				"(pass)" :
				"(pass, no depth)",
			job, text, queue);
	for (i = 0; i < job->nr_draws; i++) {
		program = job->draws[i].program;
		for (k = 0; k < i && job->draws[k].program != program; k++)
			;
		if (k == i && named(program))
			run_draws(job, program, text, queue);
	}
}

/* What capture.m calls */

static const char *text_of(void *ctx __maybe_unused, struct neu_bytes source)
{
	size_t i;

	for (i = 0; i < TEXTS && compare.texts[i].name; i++)
		if (compare.texts[i].len == source.len &&
		    !memcmp(compare.texts[i].text, source.data, source.len))
			return compare.texts[i].name;
	pr_err("error: the engine compiled a text that the tool has not read");
	exit(2);
}

/*
 * A kernel that runs many times in a frame, such as once for each mip level,
 * is taken the 1st, 2nd, 4th, 8th time and so on.
 */
static bool wants(void *ctx __maybe_unused, const struct job_program *program)
{
	u32 i;

	if (!compare.taking)
		return false;
	if (!program)
		return true;
	if (!named(program))
		return false;
	for (i = 0; i < compare.nr_runs; i++)
		if (neu_streq(compare.runs[i].name, program->names[0]))
			break;
	BUG_ON(i == ARRAY_SIZE(compare.runs));
	if (i == compare.nr_runs) {
		compare.nr_runs++;
		compare.runs[i].name = program->names[0];
		compare.runs[i].runs = 0;
	}
	compare.runs[i].runs++;
	return (compare.runs[i].runs & (compare.runs[i].runs - 1)) == 0;
}

/*
 * The light network writes the light of several rigs, NEU_LIGHT_STEP bytes
 * apart. That is more in WGSL, because Dawn binds at larger steps than Metal.
 * What reads the light has one of them bound, so there it is the same.
 */
static void space_lights(struct job *job)
{
	const s32 out = job->binds.buffers[7].memory;

	if (neu_streq(job->kernel->names[0], "gearLights"))
		job->memories[out].step = NEU_LIGHT_STEP;
}

static void work(void *ctx __maybe_unused, struct job *job, mtl_queue_t queue)
{
	const char *const text = job_program(job)->text;

	if (job->kernel) {
		space_lights(job);
		run_job(job->kernel->names[0], job, text, queue);
	} else {
		run_pass(job, text, queue);
	}
}

/* The end of a match */

/* A program of one of the texts that stand alone, made as the engine does. */
static mtl_compute_pipeline_t pipeline_of(mtl_device_t device, const char *text,
					  NSString *name)
{
	NSError *error = nil;
	size_t i;

	for (i = 0; !neu_streq(compare.texts[i].name, text); i++)
		;

	mtl_library_t library __free(objc) = [device
		newLibraryWithSource:@(compare.texts[i].text)
			     options:nil
			       error:&error];
	id<MTLFunction> function __free(objc) =
		[library newFunctionWithName:name];

	return [device newComputePipelineStateWithFunction:function
						     error:&error];
}

/*
 * As encode() in apps/player/metal/display.m does, on a screen of 2560 by 1440.
 */
static void show(mtl_queue_t queue, mtl_buffer_t frame, bool inset)
{
	const u32 options[3] = { !inset, NEU_OUTPUT_WIDTH, inset };
	const mtl_device_t device = frame.device;
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
					     width:2560
					    height:1440
					 mipmapped:NO];
	mtl_compute_pipeline_t pipeline __free(objc) =
		pipeline_of(device, "present", @"display_rgb");
	const mtl_commands_t cmd = [queue commandBuffer];
	const mtl_compute_encoder_t enc = [cmd computeCommandEncoder];

	desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

	mtl_texture_t screen __free(objc) =
		[device newTextureWithDescriptor:desc];

	[enc setComputePipelineState:pipeline];
	[enc setBuffer:frame offset:0 atIndex:0];
	[enc setBytes:options length:sizeof(options) atIndex:1];
	[enc setBuffer:frame offset:0 atIndex:2];
	[enc setTexture:screen atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(160, 90, 1)
		threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];
}

/* As submit() in neu/gpu/metal/hold.m does. */
static void hold(mtl_queue_t queue, mtl_device_t device)
{
	const u32 rounds = 64;
	mtl_compute_pipeline_t pipeline __free(objc) =
		pipeline_of(device, "hold", @"hold");
	mtl_buffer_t out __free(objc) = [device
		newBufferWithLength:4ul << 16
			    options:MTLResourceStorageModeShared];
	const mtl_commands_t cmd = [queue commandBuffer];
	const mtl_compute_encoder_t enc = [cmd computeCommandEncoder];

	[enc setComputePipelineState:pipeline];
	[enc setBuffer:out offset:0 atIndex:0];
	[enc setBytes:&rounds length:sizeof(rounds) atIndex:1];
	[enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
		threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];
}

/* The frame between the last two. Only a small frame has the motion for it. */
static void make_between(struct neu_renderer *renderer)
{
	const struct neu_upscale_chain *chain = neu_renderer_chain(renderer);
	const struct neu_plan plan = renderer->plan;
	struct neu_generator generator = {};
	char path[NEU_PATH];
	struct neu_pass pass;
	struct neu_err err;
	double seconds;
	u32 before;
	u32 made;

	if (!chain || !plan.full_frame || !compare.before.len)
		return;
	snprintf(path, sizeof(path), "%s/arena/framegen-02/generator.neug",
		 compare.local);
	need(neu_generator_load(&generator, &renderer->gpu, path, &err), path,
	     &err);
	need(neu_gpu_alloc(&before, &renderer->gpu, compare.before.len, &err),
	     path, &err);
	need(neu_gpu_alloc(&made, &renderer->gpu, compare.before.len, &err),
	     path, &err);
	memcpy(neu_gpu_data(&renderer->gpu, before), compare.before.data,
	       compare.before.len);
	need(neu_gpu_begin(&pass, &renderer->gpu, &err), path, &err);
	neu_generator_encode(&generator, &renderer->gpu, pass.enc, before,
			     renderer->rgb, chain->motion, plan.world,
			     neu_plan_factor(plan), made);
	need(neu_gpu_finish(&seconds, pass.cmd, pass.enc, &err), path, &err);
}

/* Draw @round one tick later, and take what is @wanted of it, or nothing. */
static void replay(struct neu_renderer *renderer,
		   const struct neu_team_view *view, struct neu_round *round,
		   const char *const *wanted)
{
	struct neu_team_view now = *view;
	struct neu_err err;
	double seconds;

	round->tick++;
	now.round = round;
	compare.taking = wanted;
	compare.wanted = wanted;
	compare.nr_runs = 0;
	need(neu_renderer_render_team_queued(&seconds, renderer, &now, NULL,
					     NULL, &err),
	     "replay", &err);
	compare.taking = false;
	compare.wanted = NULL;
}

/*
 * A freight case that has just burst, three metres from the camera, and one of
 * the other side who stands before it.
 */
static void break_case(struct neu_round *round, u32 camera, u32 other)
{
	const struct neu_impact hit = {
		.at = { -8150, 800, 8250 },
		.eye = { -5000, 1600, 8250 },
		.tick = (u32)round->tick - 20,
		.face = 1,
		.solid = 38,
	};
	u32 i;

	round->damage = (struct neu_damage){};
	for (i = 0; i < NEU_CASE_HITS; i++)
		neu_damage_apply(&round->damage, &hit);
	round->players[camera].alive = true;
	round->players[camera].pose = (struct neu_pose){ -5000, 8250, 270000 };
	round->players[camera].pitch = -10000;
	round->players[other].alive = true;
	round->players[other].pose = (struct neu_pose){ -7000, 7800, 60000 };
}

/*
 * What a match may not reach, from its last frame: a case in pieces, a
 * fighter close by, a view that comes back, and the light network without the
 * light field.
 */
static void replay_the_rest(struct neu_renderer *renderer,
			    const struct neu_team_view *view)
{
	static const char *const near[] = { "debrisVertex", "kilnVertex",
					    NULL };
	static const char *const recall[] = { "recallLight", NULL };
	static const char *const map[] = { "frontEncode", "mapDecode",
					   "temporalResolve", NULL };
	struct neu_round *round __free(free) = neu_zalloc(sizeof(*round));
	struct neu_fighter_motion poses[NEU_FIGHTERS];
	struct neu_team_view close = *view;
	const u32 camera = view->camera;
	struct neu_err err;

	*round = *view->round;
	break_case(round, camera, NEU_SIDE);
	/* Both stand upright, even if they have fallen in the match. */
	memcpy(poses, view->poses, sizeof(poses));
	poses[camera] = (struct neu_fighter_motion){};
	poses[NEU_SIDE] = (struct neu_fighter_motion){};
	close.poses = poses;
	neu_renderer_reset_scene(renderer);
	replay(renderer, &close, round, near);
	need(neu_renderer_set_lighting(renderer, true, false, false, &err),
	     "the light network", &err);
	neu_renderer_reset_scene(renderer);
	*round = *view->round;
	/* The light of a shot would stop both the history and the memory. */
	round->players[camera].fired = false;
	replay(renderer, view, round, NULL);
	/* A small step continues the history. */
	round->players[camera].pose.x += 40;
	round->players[camera].pose.yaw += 1000;
	compare.unplayed = true;
	replay(renderer, view, round, map);
	compare.unplayed = false;
	/* The view behind, and back. */
	round->players[camera].pose.yaw += 180000;
	replay(renderer, view, round, NULL);
	round->players[camera].pose = view->round->players[camera].pose;
	replay(renderer, view, round, recall);
}

static void end_match(struct neu_renderer *renderer,
		      const struct neu_team_view *view)
{
	const mtl_buffer_t frame = neu_renderer_frame(renderer);

	@autoreleasepool {
		mtl_queue_t queue __free(objc) = [frame.device newCommandQueue];

		make_between(renderer);
		show(queue, frame, false);
		show(queue, frame, true);
		hold(queue, frame.device);
	}
	replay_the_rest(renderer, view);
}

/* bench/frames.c calls this in place of neu_renderer_render_team_queued(). */
int compare_render(double *seconds, struct neu_renderer *renderer,
		   const struct neu_team_view *view,
		   void (*queued)(void *ctx, mtl_queue_t queue,
				  mtl_buffer_t frame),
		   void *ctx, struct neu_err *err);

int compare_render(double *seconds, struct neu_renderer *renderer,
		   const struct neu_team_view *view,
		   void (*queued)(void *ctx, mtl_queue_t queue,
				  mtl_buffer_t frame),
		   void *ctx, struct neu_err *err)
{
	const u32 last = compare.frames[compare.nr_frames - 1];
	const struct neu_bytes rgb = neu_renderer_rgb24(renderer);
	size_t page = 0;
	u32 i;
	int ret;

	*seconds = 0.0;
	/* The rest of the match needs no pictures. */
	if (compare.frame > last)
		return 0;
	/* The load belongs to frame 0, which goes on with its count. */
	if (compare.frame) {
		compare.taking = false;
		compare.nr_runs = 0;
	}
	for (i = 0; i < compare.nr_frames; i++) {
		if (compare.frames[i] != compare.frame)
			continue;
		compare.taking = true;
		/* Each wanted frame has another preview, the first has none. */
		page = i;
	}
	if (compare.frame && compare.frame == last) {
		neu_blob_resize(&compare.before, 0);
		neu_blob_append(&compare.before, rgb.data, rgb.len);
	}
	neu_renderer_inspect(renderer, page);
	ret = neu_renderer_render_team_queued(seconds, renderer, view, queued,
					      ctx, err);
	if (!ret && compare.frame == last)
		end_match(renderer, view);
	compare.frame++;
	return ret;
}

/* The report */

static int by_name(const void *a, const void *b)
{
	const struct row *x = a;
	const struct row *y = b;

	return strcmp(x->name, y->name) ?: strcmp(x->config, y->config);
}

static bool print_row(const struct row *row)
{
	const struct difference *d = &row->worst;
	const bool output = row->score <= 1.0;
	const double ratio = row->metal > 0.0 ? row->dawn / row->metal : 0.0;
	/* Frame 0 alone does not tell what is work at load. */
	const bool rare = !row->played && compare.nr_frames > 1;
	const bool time = ratio <= TIME_GATE;
	const double nr = (double)max(d->nr, (size_t)1);

	printf("%-28s %-34s %4u %4u %9.1f %6.3f %6.3f %-4s %6.2f %-4s %7.3f %8.1e %8.1e %8.1e %8.1e %6.0f %u/%u/%u\n",
	       row->name, row->config, row->jobs, row->seen,
	       row->metal / row->jobs, ratio, row->ratio,
	       time ? "ok" :
	       rare ? "rare" :
		      "SLOW",
	       row->score,
	       !output	 ? "OFF" :
	       row->seen ? "ok" :
			   "none",
	       100.0 * (double)d->other / nr, (double)d->wrong / nr, d->mean,
	       row->math.mean, d->max, (double)row->binding / 0x1p20,
	       row->notes.offsets, row->notes.aliases, row->notes.empty);
	return output && (time || rare);
}

static int report(void)
{
	size_t misses = 0;
	size_t i;

	qsort(compare.rows, compare.nr_rows, sizeof(*compare.rows), by_name);
	printf("%-28s %-34s %4s %4s %9s %6s %6s %-4s %6s %-4s %7s %8s %8s %8s %8s %6s %s\n",
	       "program", "config", "jobs", "seen", "metal us", "ratio",
	       "worst", "time", "score", "out", "other %", "wrong", "mean",
	       "math", "max", "MiB", "offsets/aliases/empty");
	for (i = 0; i < compare.nr_rows; i++)
		misses += !print_row(&compare.rows[i]);
	printf("%zu of %zu rows miss a gate\n", misses, compare.nr_rows);
	return misses != 0;
}

/* The start */

static void read_texts(void)
{
	char path[NEU_PATH];
	struct neu_err err;
	size_t i;

	BUG_ON(neu_wgsl_nr_texts > TEXTS);
	for (i = 0; i < neu_wgsl_nr_texts; i++) {
		compare.texts[i].name = neu_wgsl_texts[i].name;
		snprintf(path, sizeof(path), "%s/%s.metal", NEU_METAL_TEXTS,
			 neu_wgsl_texts[i].name);
		need(neu_read_text(&compare.texts[i].text,
				   &compare.texts[i].len, path, &err),
		     path, &err);
	}
}

static void parse_frames(char *text)
{
	char *one;

	compare.nr_frames = 0;
	while ((one = strsep(&text, ",")) && compare.nr_frames < MOST_FRAMES)
		compare.frames[compare.nr_frames++] =
			(u32)strtoul(one, NULL, 10);
}

static int usage(void)
{
	pr_err("usage: webgpu_compare [--local <dir>] [--frames 0,60,300] [--only <name>] [--rounds 16] <config>...");
	return 2;
}

int main(int argc, char **argv)
{
	static const struct option options[] = {
		{ "local", required_argument, NULL, 'l' },
		{ "frames", required_argument, NULL, 'f' },
		{ "only", required_argument, NULL, 'o' },
		{ "rounds", required_argument, NULL, 'r' },
		{},
	};
	static const struct capture_client client = {
		.text = text_of,
		.wants = wants,
		.work = work,
	};
	char frames[] = "0,60,200,420";
	struct neu_err err;
	int option;

	compare.local = getenv("NEU_LOCAL") ?: "local";
	parse_frames(frames);
	while ((option = getopt_long(argc, argv, "", options, NULL)) != -1) {
		if (option == 'l')
			compare.local = optarg;
		else if (option == 'f')
			parse_frames(optarg);
		else if (option == 'o')
			compare.only = optarg;
		else if (option == 'r')
			compare.rounds = min((u32)strtoul(optarg, NULL, 10),
					     (u32)MOST_ROUNDS);
		else
			return usage();
	}
	if (optind == argc)
		return usage();
	setvbuf(stdout, NULL, _IOLBF, 0);
	read_texts();
	need(dawn_open(&compare.checked, DAWN_CHECKED, &err), "Dawn", &err);
	need(dawn_open(&compare.fast, DAWN_FAST, &err), "Dawn", &err);
	capture_start(&client);
	for (; optind < argc; optind++) {
		compare.config = argv[optind];
		compare.frame = 0;
		compare.nr_runs = 0;
		compare.taking = compare.frames[0] == 0;
		option = bench_frames(compare.config, compare.local, NULL, 1);
		if (option)
			return option;
	}
	return report();
}
