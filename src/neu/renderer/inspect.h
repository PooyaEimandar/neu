/*
 * GPU-resident layer previews. Only inspection splits a frame into command
 * buffers. They remain ordered on one queue with a single wait at frame end.
 */
#ifndef NEU_RENDERER_INSPECT_H
#define NEU_RENDERER_INSPECT_H

#include "neu/base/err.h"
#include "neu/gpu/gpu.h"

/*
 * The thumbnail, RGB24. practicePreview in practice.metal repeats its size.
 */
enum { NEU_PREVIEW_WIDTH = 320, NEU_PREVIEW_HEIGHT = 180 };

/* The most stages a frame is split into. */
enum { NEU_STAGES = 16 };

struct neu_stage_timing {
	/* Static text. */
	const char *name;
	double cpu_ms;
	double gpu_ms;
};

struct neu_preview {
	/* Borrowed. The next frame overwrites it. */
	neu_buffer_t rgb;
	size_t index;
	size_t count;
	struct neu_stage_timing timing;
};

/* A displayed attachment and the index of the stage that produces it. */
struct neu_layer {
	const char *name;
	u32 stage;
};

/* A committed command buffer of this frame, borrowed like all of them. */
struct neu_stage {
	neu_cmd_t cmd;
	double cpu_ms;
};

/*
 * Start from neu_inspect_create(). It has nothing to free: the preview's buffer
 * belongs to the struct neu_gpu. The later members belong to inspect.c.
 */
struct neu_inspector {
	/* The preview, and the page shown there: 0 for none. */
	u32 rgb;
	size_t page;
	/* When the GPU began and ended the last completed frame. */
	double span[2];

	/* Each entry maps the displayed attachment to its producing stage. */
	const struct neu_layer *layers;
	size_t nr_layers;
	/* The last frame timed the stage that is shown. */
	bool has_timing;
	struct neu_stage_timing timing;
	/* Meaningless once the frame's NEU_POOL has ended. */
	struct neu_stage submitted[NEU_STAGES];
	u32 nr_submitted;
};

/*
 * One frame being encoded. It lives on the stack within one NEU_POOL,
 * and points to its gpu and inspector, which must stay where they are.
 */
struct neu_passes {
	/* The command buffer to encode into. A boundary replaces it. */
	neu_cmd_t cmd;

	/* These belong to inspect.c. */
	const struct neu_gpu *gpu;
	struct neu_inspector *inspector;
	/* Stages are timed, since @start on the monotonic clock in ns. */
	bool timed;
	u64 start;
};

/* @layers must outlive the inspector: pass a table with static storage. */
int __must_check neu_inspect_create(struct neu_inspector *inspector,
				    struct neu_gpu *gpu,
				    const struct neu_layer *layers, size_t nr,
				    struct neu_err *err);
/* Show other layers, and none of them at first. */
void neu_inspect_set_layers(struct neu_inspector *inspector,
			    const struct neu_layer *layers, size_t nr);
/* Show a layer by its number, counting from 1, or none for 0. It wraps. */
void neu_inspect_select(struct neu_inspector *inspector, size_t selected);
/* False until a frame has been timed with a layer selected. */
bool neu_inspect_preview(struct neu_preview *out,
			 const struct neu_inspector *inspector,
			 const struct neu_gpu *gpu);
/* Begin a frame. @passes borrows both of the others. */
int __must_check neu_inspect_start(struct neu_passes *passes,
				   struct neu_inspector *inspector,
				   const struct neu_gpu *gpu,
				   struct neu_err *err);

/* Open a compute encoder in the current command buffer. It is borrowed. */
int __must_check neu_passes_compute(neu_compute_t *enc,
				    const struct neu_passes *passes,
				    struct neu_err *err);
/* The preview buffer and page, or false when no layer is selected. */
bool neu_passes_selected(u32 *rgb, s32 *page, const struct neu_passes *passes);
/*
 * Call between encoders. CPU encoding time excludes queue commit, waiting and
 * GPU execution, which the GPU's own timestamps measure.
 */
int __must_check neu_passes_boundary(struct neu_passes *passes,
				     struct neu_err *err);
/*
 * End @enc at a stage boundary and replace it with a fresh encoder, whose
 * textures and buffers must be bound again. When nothing is inspected, @enc
 * simply goes on.
 */
int __must_check neu_passes_split(struct neu_passes *passes, neu_compute_t *enc,
				  struct neu_err *err);
/*
 * End @enc, submit and wait. @seconds is the GPU's time, and may be NULL.
 */
int __must_check neu_passes_finish(double *seconds, struct neu_passes *passes,
				   neu_compute_t enc, struct neu_err *err);
/**
 * neu_passes_submit() - commit the frame and wait for it
 * @seconds: the GPU's time, or NULL
 * @passes: the frame, whose encoders have all ended
 * @queued: called once between the two with the command queue, or NULL. A
 *          dependent display pass can be submitted on this same queue while the
 *          GPU renders. It reports a failure of its own through @ctx.
 * @ctx: passed to it
 *
 * This always drains the render before its CPU resources are reused.
 */
int __must_check neu_passes_submit(double *seconds, struct neu_passes *passes,
				   void (*queued)(void *ctx, neu_queue_t queue),
				   void *ctx, struct neu_err *err);

#endif /* NEU_RENDERER_INSPECT_H */
