/*
 * Dawn for the WebGPU tests and for webgpu_compare: a device, pipelines made
 * from the table in neu/gpu/webgpu/shaders.h, and a way to wait.
 *
 * The device has the limits that every WebGPU device has, and allows only what
 * the first version of WGSL has, and 16-bit floats. A buffer is bound at a
 * multiple of 256 bytes: on Apple GPUs this Dawn grants nothing smaller.
 */
#ifndef NEU_TESTS_WEBGPU_DAWN_H
#define NEU_TESTS_WEBGPU_DAWN_H

#include "neu/base/err.h"
#include "neu/gpu/webgpu/shaders.h"

enum {
	DAWN_OFFSET_ALIGNMENT = 256,
	DAWN_ROW_ALIGNMENT = 256,
};

enum dawn_kind {
	/* Checks all that WebGPU asks for, and runs nothing. */
	DAWN_NULL,
	/* The GPU, with every check, as debug builds have it. */
	DAWN_CHECKED,
	/* Without bounds checks and validation, as the release has it. */
	DAWN_FAST,
};

struct dawn {
	WGPUInstance instance;
	WGPUAdapter adapter;
	WGPUDevice device;
	WGPUQueue queue;
	/* The two times of a pass, for dawn_time(). None on the Null device. */
	WGPUQuerySet ticks;
	WGPUBuffer resolved;
	WGPUBuffer times;
	/* Since the last dawn_errors(), which returns the first one's text. */
	u32 nr_errors;
	char error[896];
};

int dawn_open(struct dawn *dawn, enum dawn_kind kind, struct neu_err *err);
void dawn_close(struct dawn *dawn);

/* Fail with what Dawn has complained about since the last call. */
int dawn_errors(struct dawn *dawn, const char *what, struct neu_err *err);

/* Wait for all that was submitted. */
int dawn_finish(struct dawn *dawn, struct neu_err *err);

/* One kernel, or the stages of a draw. */
struct dawn_program {
	const struct neu_wgsl_entry *stages[2];
	WGPUBindGroupLayout groups[NEU_WGSL_GROUPS];
	WGPUPipelineLayout layout;
	WGPUComputePipeline compute;
	WGPURenderPipeline render;
};

/* What a draw does to its targets. */
struct dawn_target {
	/* Undefined for depth alone. */
	WGPUTextureFormat color;
	/* NULL to replace. */
	const WGPUBlendState *blend;
	WGPUColorWriteMask mask;
	/* Undefined for none. */
	WGPUTextureFormat depth;
	bool depth_write;
	WGPUCompareFunction compare;
	u32 samples;
	WGPUCullMode cull;
	WGPUFrontFace front;
};

int dawn_build_compute(struct dawn_program *program, struct dawn *dawn,
		       const struct neu_wgsl_entry *kernel,
		       struct neu_err *err);

/* @fragment may be NULL. */
int dawn_build_render(struct dawn_program *program, struct dawn *dawn,
		      const struct neu_wgsl_entry *vertex,
		      const struct neu_wgsl_entry *fragment,
		      const struct dawn_target *target, struct neu_err *err);
void dawn_drop_program(struct dawn_program *program);

WGPUBuffer dawn_buffer(struct dawn *dawn, size_t size, WGPUBufferUsage usage);
WGPUSampler dawn_sampler(struct dawn *dawn,
			 const struct neu_wgsl_sampler *sampler);

/* Copy the first @size bytes of @buffer, which has CopySrc, to @to. */
int dawn_read_buffer(void *to, struct dawn *dawn, WGPUBuffer buffer,
		     size_t size, struct neu_err *err);

/* Submit @encoder, and give the encoder up. */
void dawn_submit(struct dawn *dawn, WGPUCommandEncoder encoder);

/*
 * The time of the pass that wrote @dawn->ticks, in microseconds. It must have
 * been submitted.
 */
int dawn_time(double *us, struct dawn *dawn, struct neu_err *err);

#endif /* NEU_TESTS_WEBGPU_DAWN_H */
