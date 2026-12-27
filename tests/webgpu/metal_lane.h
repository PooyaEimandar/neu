/*
 * A job on Metal. The job must outlive the lane.
 *
 * With a @library the lane builds the job's programs again from it, which is
 * how the comparison learns what other math does to the same shaders.
 */
#ifndef NEU_TESTS_WEBGPU_METAL_LANE_H
#define NEU_TESTS_WEBGPU_METAL_LANE_H

#include "job.h"

struct metal_lane {
	const struct job *job;
	mtl_queue_t queue;
	/* Each memory and image of the job. */
	mtl_buffer_t *buffers;
	mtl_texture_t *textures;
	/* The program of the dispatch, or of each draw. */
	id *programs;
	mtl_render_pass_t pass;
	mtl_texture_t samples;
	mtl_texture_t depth;
};

/* @library is NULL for the programs that the job has. */
int metal_lane_open(struct metal_lane *lane, const struct job *job,
		    mtl_queue_t queue, mtl_library_t library,
		    struct neu_err *err);
void metal_lane_close(struct metal_lane *lane);

/*
 * Do the work @times times from the same start and wait. @us is the time on
 * the GPU of all of them.
 */
int metal_lane_run(double *us, struct metal_lane *lane, u32 times,
		   struct neu_err *err);
int metal_lane_read(struct job_result *result, struct metal_lane *lane,
		    struct neu_err *err);

/* Copy a whole texture of any kind to @to, in the order of struct job_image. */
int metal_read_texture(u8 *to, const struct job_image *image,
		       mtl_texture_t texture, mtl_queue_t queue,
		       struct neu_err *err);

#endif /* NEU_TESTS_WEBGPU_METAL_LANE_H */
