/*
 * A job on Dawn, with the shaders and the slots of the table. The job and the
 * device must outlive the lane.
 */
#ifndef NEU_TESTS_WEBGPU_DAWN_LANE_H
#define NEU_TESTS_WEBGPU_DAWN_LANE_H

#include "dawn.h"
#include "job.h"

/* A memory of the job in the form that some slot wants. */
struct dawn_copy {
	s32 memory;
	size_t offset;
	/* NULL for the bytes as they are. */
	const struct neu_wgsl_slot *slot;
	WGPUBuffer buffer;
	size_t size;
	bool written;
	/* For one slot, because another one writes the same memory. */
	bool alone;
};

/* A program with the state that a draw gives it. */
struct dawn_built {
	const struct job_draw *draw;
	struct dawn_program program;
};

/* What a backend has to work around, counted over the slots of the job. */
struct dawn_notes {
	/* Bound at an offset that is no multiple of DAWN_OFFSET_ALIGNMENT. */
	u32 offsets;
	/* A buffer that is also written through another slot. */
	u32 aliases;
	/* Not bound at all, where WebGPU wants something. */
	u32 empty;
};

struct dawn_lane {
	const struct job *job;
	const char *text;
	struct dawn *dawn;
	struct dawn_copy *copies;
	size_t nr_copies;
	size_t cap_copies;
	WGPUTexture *textures;
	struct dawn_built *built;
	size_t nr_built;
	/* The bind groups of the dispatch, or of each draw. */
	WGPUBindGroup (*groups)[NEU_WGSL_GROUPS];
	/* Which of @built each draw has. */
	u32 *programs;
	/* What an empty slot gets. */
	WGPUBuffer nothing;
	WGPUTexture samples;
	WGPUTexture depth;
	struct dawn_notes notes;
};

int dawn_lane_open(struct dawn_lane *lane, const struct job *job,
		   struct dawn *dawn, const char *text, struct neu_err *err);
void dawn_lane_close(struct dawn_lane *lane);

/* As metal_lane_run() and metal_lane_read(). */
int dawn_lane_run(double *us, struct dawn_lane *lane, u32 times,
		  struct neu_err *err);
int dawn_lane_read(struct job_result *result, struct dawn_lane *lane,
		   struct neu_err *err);

#endif /* NEU_TESTS_WEBGPU_DAWN_LANE_H */
