/*
 * What the engine gives the GPU, taken out of it as jobs while it runs.
 *
 * The engine is not changed for this and does not know. Its command queue is
 * replaced by one that hands out its own command buffers and encoders. They
 * pass every call on, and remember what is bound. When a job is wanted, the
 * work so far is submitted and waited for, so that all buffers hold what the
 * dispatch or the pass will read, and a copy of that is the job.
 */
#ifndef NEU_TESTS_WEBGPU_CAPTURE_H
#define NEU_TESTS_WEBGPU_CAPTURE_H

#include "job.h"

struct capture_client {
	void *ctx;
	/* The text of the table for a Metal text, or NULL for none. */
	const char *(*text)(void *ctx, struct neu_bytes source);
	/* Whether to take what @program does next. */
	bool (*wants)(void *ctx, const struct job_program *program);
	/*
	 * The job, which ends with the call. @queue is one of the client's own,
	 * which nobody watches.
	 */
	void (*work)(void *ctx, struct job *job, mtl_queue_t queue);
};

/* Watch every queue that is made from now on. @client must stay. */
void capture_start(const struct capture_client *client);

#endif /* NEU_TESTS_WEBGPU_CAPTURE_H */
