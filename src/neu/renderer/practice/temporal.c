/* What the filter over time may reuse of the frame before. */
#include "neu/renderer/practice/temporal.h"

#include <math.h>

#include "neu/base/num.h"
#include "neu/render/embedded.h"
#include "neu/renderer/practice.h"

static_assert(sizeof(float) == sizeof(s32), "a float goes in as its bits");

/* Halfs of the network's weights. */
enum { WEIGHTS = 81 };

static bool floats_equal(const float *a, const float *b, size_t n)
{
	size_t i;

	for (i = 0; i < n; i++) {
		if (a[i] != b[i])
			return false;
	}
	return true;
}

void neu_temporal_frame_init(struct neu_temporal_frame *frame,
			     const float params[NEU_PARAMS], u64 tick,
			     u32 camera, const struct neu_damage *damage)
{
	memcpy(frame->params, params, sizeof(frame->params));
	frame->tick = tick;
	frame->camera = camera;
	frame->wrecks = neu_practice_wreck_key(damage);
	frame->power = neu_practice_power_key(damage);
	memcpy(frame->screens, damage->screens, sizeof(frame->screens));
}

static bool temporal_frame_equal(const struct neu_temporal_frame *a,
				 const struct neu_temporal_frame *b)
{
	return a->tick == b->tick && a->camera == b->camera &&
	       a->wrecks == b->wrecks && a->power == b->power &&
	       !memcmp(a->screens, b->screens, sizeof(a->screens)) &&
	       floats_equal(a->params, b->params, NEU_PARAMS);
}

static float square(float x)
{
	return x * x;
}

bool neu_temporal_continues(const struct neu_temporal_frame *frame,
			    const struct neu_temporal_frame *last)
{
	const float *p = frame->params;
	const float *q = last->params;
	float distance2;
	float pitch;
	float yaw;
	bool moved;
	bool next;

	/*
	 * Stationary rays provide no new subpixel samples. Bypass the GPU
	 * fusion pass so that animated readouts and moving shadows stay live.
	 */
	moved = !floats_equal(p, q, 4) || !floats_equal(p + 12, q + 12, 2) ||
		p[18] != q[18] || p[37] != q[37];
	distance2 = square(p[0] - q[0]) + square(p[1] - q[1]) +
		    square(p[18] - q[18]);
	/* Unit vectors keep a turn through north continuous. */
	yaw = p[2] * q[2] + p[3] * q[3];
	pitch = p[12] * q[12] + p[13] * q[13];
	next = frame->tick > last->tick && frame->tick - last->tick <= 3;
	return next && moved && distance2 < 0.75F * 0.75F && yaw > 0.94F &&
	       pitch > 0.94F && frame->camera == last->camera &&
	       frame->power == last->power && frame->wrecks == last->wrecks &&
	       !memcmp(frame->screens, last->screens, sizeof(last->screens)) &&
	       /* The gates and the cover. */
	       p[8] == q[8] && p[30] == q[30] &&
	       /* The muzzle's light. */
	       p[10] == q[10] &&
	       /* The fall. */
	       (p[31] > 0.0F) == (q[31] > 0.0F) && fabsf(p[37] - q[37]) < 0.5F;
}

void neu_temporal_args(s32 out[NEU_TEMPORAL_ARGS],
		       const struct neu_temporal_frame *frame,
		       const struct neu_temporal_frame *source)
{
	memcpy(out, frame->params, sizeof(frame->params));
	memcpy(out + NEU_PARAMS, source->params, sizeof(source->params));
}

int neu_temporal_create(struct neu_temporal *history, struct neu_gpu *gpu,
			size_t pixels, struct neu_err *err)
{
	struct neu_bytes data;
	int ret;

	*history = (struct neu_temporal){};
	ret = neu_practice_checked(&data, neu_embedded_frontline_neut(),
				   &neu_practice_tag_temporal, WEIGHTS, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&history->weights, gpu, data.len, err);
	if (ret)
		return ret;
	neu_gpu_write(gpu, history->weights, data.data, data.len);
	ret = neu_gpu_alloc(&history->raw, gpu, pixels * 8, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&history->previous, gpu, pixels * 8, err);
	if (ret)
		return ret;
	return neu_gpu_alloc(&history->previous_tags, gpu,
			     pixels * NEU_TAG_BYTES, err);
}

void neu_temporal_reset(struct neu_temporal *history)
{
	history->has_last = false;
	history->has_source = false;
}

bool neu_temporal_begin(s32 args[NEU_TEMPORAL_ARGS],
			struct neu_temporal *history,
			const struct neu_temporal_frame *frame, u32 *light,
			u32 *tags)
{
	const struct neu_temporal_frame *last = &history->last;
	const bool has_last = history->has_last;

	history->has_last = false;
	if (!has_last || !temporal_frame_equal(last, frame)) {
		history->has_source = has_last &&
				      neu_temporal_continues(frame, last);
		if (history->has_source) {
			history->source = *last;
			swap(*light, history->previous);
			swap(*tags, history->previous_tags);
		}
	}
	if (!history->has_source)
		return false;
	neu_temporal_args(args, frame, &history->source);
	return true;
}
