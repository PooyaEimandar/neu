/*
 * History belongs to one camera. Keep the previous tick immutable while the
 * same simulation tick is presented again (pause, inspector, fast display).
 */
#ifndef NEU_RENDERER_PRACTICE_TEMPORAL_H
#define NEU_RENDERER_PRACTICE_TEMPORAL_H

#include "neu/base/err.h"
#include "neu/gpu/gpu.h"
#include "neu/render/params.h"
#include "neu/world/arena/battle/damage.h"
#include "neu/world/arena/elimination.h"

/* This camera and the previous one. */
enum { NEU_TEMPORAL_ARGS = 2 * NEU_PARAMS };

/* What reprojection must know about one frame. */
struct neu_temporal_frame {
	float params[NEU_PARAMS];
	u64 tick;
	/* The fighter that looks, or NEU_NOBODY outside a team view. */
	u32 camera;
	/* neu_practice_wreck_key() and neu_practice_power_key(). */
	u64 wrecks;
	u64 power;
	u32 screens[NEU_LCD_WORDS];
};

void neu_temporal_frame_init(struct neu_temporal_frame *frame,
			     const float params[NEU_PARAMS], u64 tick,
			     u32 camera, const struct neu_damage *damage);
/* Whether @frame may reuse the light of @last. */
bool neu_temporal_continues(const struct neu_temporal_frame *frame,
			    const struct neu_temporal_frame *last);
/* What the filter needs to find @source in @frame. */
void neu_temporal_args(s32 out[NEU_TEMPORAL_ARGS],
		       const struct neu_temporal_frame *frame,
		       const struct neu_temporal_frame *source);

/* It has nothing to free: the buffers belong to the struct neu_gpu. */
struct neu_temporal {
	/* The light before the filter, and the previous frame's after it. */
	u32 raw;
	u32 previous;
	u32 previous_tags;
	u32 weights;
	/* The last frame that was drawn. */
	bool has_last;
	struct neu_temporal_frame last;
	/* The frame that @previous holds. */
	bool has_source;
	struct neu_temporal_frame source;
};

/*
 * Feedback buffers for a world pass of @pixels pixels. A failure leaves those
 * it made in @gpu: take neu_gpu_mark() before, and drop them.
 */
int __must_check neu_temporal_create(struct neu_temporal *history,
				     struct neu_gpu *gpu, size_t pixels,
				     struct neu_err *err);
void neu_temporal_reset(struct neu_temporal *history);

/**
 * neu_temporal_begin() - prepare the filter for one frame
 * @args: the arguments of the filter, unset when this returns false
 * @history: its @last is consumed
 * @frame: what is about to be drawn
 * @light: the buffer of the world light, which trades places with @previous
 *         when the last frame becomes the source
 * @tags: the same for the surface tags
 *
 * The caller publishes @frame as the new last one only after successful GPU
 * completion. A failed draw leaves the next one cold.
 *
 * Return: false when there is nothing to filter with.
 */
bool neu_temporal_begin(s32 args[NEU_TEMPORAL_ARGS],
			struct neu_temporal *history,
			const struct neu_temporal_frame *frame, u32 *light,
			u32 *tags);

#endif /* NEU_RENDERER_PRACTICE_TEMPORAL_H */
