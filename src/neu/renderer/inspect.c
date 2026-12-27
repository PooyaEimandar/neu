#include "neu/renderer/inspect.h"

#include <time.h>

static u64 now_ns(void)
{
#if defined(__APPLE__)
	return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
#else
	struct timespec now;

	clock_gettime(CLOCK_MONOTONIC, &now);
	return (u64)now.tv_sec * 1000000000 + (u64)now.tv_nsec;
#endif
}

int neu_inspect_create(struct neu_inspector *inspector, struct neu_gpu *gpu,
		       const struct neu_layer *layers, size_t nr,
		       struct neu_err *err)
{
	*inspector =
		(struct neu_inspector){ .layers = layers, .nr_layers = nr };
	return neu_gpu_alloc(
		&inspector->rgb, gpu,
		NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT * NEU_PIXEL_BYTES, err);
}

void neu_inspect_set_layers(struct neu_inspector *inspector,
			    const struct neu_layer *layers, size_t nr)
{
	inspector->layers = layers;
	inspector->nr_layers = nr;
	neu_inspect_select(inspector, 0);
}

void neu_inspect_select(struct neu_inspector *inspector, size_t selected)
{
	inspector->page = selected % (inspector->nr_layers + 1);
	inspector->has_timing = false;
}

bool neu_inspect_preview(struct neu_preview *out,
			 const struct neu_inspector *inspector,
			 const struct neu_gpu *gpu)
{
	if (!inspector->has_timing)
		return false;
	*out = (struct neu_preview){
		.rgb = neu_gpu_buffer(gpu, inspector->rgb),
		.index = inspector->page,
		.count = inspector->nr_layers,
		.timing = inspector->timing,
	};
	return true;
}

int neu_inspect_start(struct neu_passes *passes,
		      struct neu_inspector *inspector,
		      const struct neu_gpu *gpu, struct neu_err *err)
{
	inspector->has_timing = false;
	inspector->nr_submitted = 0;
	*passes = (struct neu_passes){
		.gpu = gpu,
		.inspector = inspector,
		.timed = inspector->page != 0,
	};
	if (passes->timed)
		passes->start = now_ns();
	return neu_gpu_command(&passes->cmd, gpu, err);
}

int neu_passes_compute(neu_compute_t *enc, const struct neu_passes *passes,
		       struct neu_err *err)
{
	const neu_compute_t encoder = neu_compute_begin(passes->cmd);

	if (!encoder)
		return neu_fail(err, -EIO, "No compute encoder");
	*enc = encoder;
	return 0;
}

bool neu_passes_selected(u32 *rgb, s32 *page, const struct neu_passes *passes)
{
	const struct neu_inspector *inspector = passes->inspector;

	if (inspector->page == 0)
		return false;
	*rgb = inspector->rgb;
	*page = (s32)inspector->page;
	return true;
}

int neu_passes_boundary(struct neu_passes *passes, struct neu_err *err)
{
	struct neu_inspector *inspector = passes->inspector;
	neu_cmd_t next;
	double elapsed;
	int ret;

	if (!passes->timed)
		return 0;
	elapsed = (double)(now_ns() - passes->start) / 1e9 * 1000.0;
	ret = neu_gpu_command(&next, passes->gpu, err);
	if (ret)
		return ret;
	neu_cmd_commit(passes->cmd);
	BUG_ON(inspector->nr_submitted == NEU_STAGES);
	inspector->submitted[inspector->nr_submitted++] = (struct neu_stage){
		.cmd = passes->cmd,
		.cpu_ms = elapsed,
	};
	passes->cmd = next;
	passes->start = now_ns();
	return 0;
}

int neu_passes_split(struct neu_passes *passes, neu_compute_t *enc,
		     struct neu_err *err)
{
	int ret;

	if (!passes->timed)
		return 0;
	neu_compute_end(*enc);
	ret = neu_passes_boundary(passes, err);
	if (ret)
		return ret;
	return neu_passes_compute(enc, passes, err);
}

int neu_passes_finish(double *seconds, struct neu_passes *passes,
		      neu_compute_t enc, struct neu_err *err)
{
	neu_compute_end(enc);
	return neu_passes_submit(seconds, passes, NULL, NULL, err);
}

/* Keep the timing of the stage that made the layer on show. */
static int time_stage(struct neu_inspector *inspector, struct neu_err *err)
{
	const struct neu_layer *layer = &inspector->layers[inspector->page - 1];
	const char *failure;
	neu_cmd_t cmd;
	u32 i;

	for (i = 0; i < inspector->nr_submitted; i++) {
		failure = neu_cmd_failure(inspector->submitted[i].cmd);
		if (failure)
			return neu_fail(err, -EIO, "%s", failure);
	}
	BUG_ON(layer->stage >= inspector->nr_submitted);
	cmd = inspector->submitted[layer->stage].cmd;
	inspector->timing = (struct neu_stage_timing){
		.name = layer->name,
		.cpu_ms = inspector->submitted[layer->stage].cpu_ms,
		.gpu_ms = neu_cmd_seconds(cmd) * 1000.0,
	};
	inspector->has_timing = true;
	return 0;
}

/* Wait for the committed frame and record its timings. */
static int drain(double *seconds, struct neu_passes *passes,
		 struct neu_err *err)
{
	struct neu_inspector *inspector = passes->inspector;
	const bool staged = inspector->nr_submitted != 0;
	const neu_cmd_t first = staged ? inspector->submitted[0].cmd :
					 passes->cmd;
	int ret;

	ret = neu_cmd_drain(inspector->span, first, &passes->cmd, err);
	if (ret)
		return ret;
	if (staged)
		ret = time_stage(inspector, err);
	if (!ret && seconds)
		*seconds = inspector->span[1] - inspector->span[0];
	return ret;
}

int neu_passes_submit(double *seconds, struct neu_passes *passes,
		      void (*queued)(void *ctx, neu_queue_t queue), void *ctx,
		      struct neu_err *err)
{
	neu_cmd_commit(passes->cmd);
	if (queued)
		queued(ctx, neu_cmd_queue(passes->cmd));
	return drain(seconds, passes, err);
}
