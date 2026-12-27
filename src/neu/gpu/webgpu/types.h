/*
 * What neu/gpu/gpu.h leaves to a backend, on WebGPU: the handles, and what a
 * pass remembers until it draws. A program has one Dawn device, which its
 * structs neu_gpu share, and calls it from one thread. docs/webgpu.md says what
 * Dawn asks for and how this backend works.
 */
#ifndef NEU_GPU_WEBGPU_TYPES_H
#define NEU_GPU_WEBGPU_TYPES_H

#include <webgpu/webgpu.h>

#include "neu/base/mem.h"
#include "neu/gpu/kernels.h"

typedef WGPUBuffer neu_buffer_t;
typedef struct neu_webgpu_texture *neu_texture_t;
typedef struct neu_webgpu_program *neu_pipeline_t;
typedef const struct neu_webgpu_depth *neu_depth_t;
typedef struct neu_webgpu_target *neu_target_t;
typedef const struct neu_webgpu_fence *neu_fence_t;
typedef struct neu_webgpu_scaler *neu_scaler_t;
typedef WGPUQueue neu_queue_t;
typedef struct neu_webgpu_list *neu_cmd_t;
typedef struct neu_webgpu_compute *neu_compute_t;
typedef struct neu_webgpu_draw *neu_draw_t;
typedef struct neu_webgpu_blit *neu_blit_t;

/* The command lists come round in a fixed table, so nothing is to be freed. */
#define NEU_POOL

/* Metal's numbers, which the shaders keep: 31 buffers and as many textures. */
enum { NEU_GPU_BINDINGS = 31, NEU_WEBGPU_TEXTURES = 31 };

/* The smallest step that Dawn grants on a Mac. */
enum { NEU_OFFSET_STEP = 256 };

/* WGSL can only write whole words. */
enum { NEU_PIXEL_BYTES = 4, NEU_TAG_BYTES = 4, NEU_SHORT_BYTES = 4 };

#define NEU_GPU_NAME "WebGPU"

#define NEU_HAS_PRESENT_AT 0
/* The clock hold is Metal's, which a page cannot reach. */
#if defined(__APPLE__)
#define NEU_HAS_CLOCK_HOLD 1
#else
#define NEU_HAS_CLOCK_HOLD 0
#endif
#define NEU_HAS_SCALER 0
#define NEU_HAS_SECOND_THREAD 0

/*
 * Whether Dawn checks every call and every index: true in debug builds. A
 * release skips both, as they cost up to 1.8 times the time of a kernel. A test
 * sets it before it opens the first device. A browser always checks.
 */
extern bool neu_webgpu_checks;

struct neu_gpu_slot {
	neu_buffer_t buffer;
	/* As asked for. Dawn's buffer is a little longer. */
	size_t len;
};

/* Start from neu_gpu_compile() or {}. It moves by assignment. */
struct neu_gpu {
	struct neu_webgpu_session *session;
	struct neu_gpu_slot *slots;
	size_t nr_slots;
	size_t cap_slots;
};

struct neu_webgpu_texture {
	WGPUTexture texture;
	/* All of it, for a shader that reads. */
	WGPUTextureView view;
	WGPUTextureViewDimension dimension;
	/* The largest level, for a kernel that writes and a pass that draws. */
	WGPUTextureView written;
	/* What the smaller levels are made with, once they were asked for. */
	WGPUBindGroup *mips;
	/* The texture that this is another view of. */
	struct neu_webgpu_texture *base;
	/* The handle, and each view and target that uses it. */
	u32 refs;
	u32 width;
	u32 height;
	/* The layers of an array, the depth in 3D, or 6. */
	u32 depth;
	u32 levels;
	/* Whether it decodes sRGB, which its texels hold as plain bytes. */
	bool srgb;
};

struct neu_webgpu_binding {
	WGPUBuffer buffer;
	u32 at;
};

/* What is bound for a stage of the shaders, by Metal's numbers. */
struct neu_webgpu_stage {
	struct neu_webgpu_binding buffers[NEU_GPU_BINDINGS];
	neu_texture_t textures[NEU_WEBGPU_TEXTURES];
};

/* How many kernels gather their runs at a time, and what a run may have. */
enum { NEU_WEBGPU_BATCHES = 2, NEU_WEBGPU_RUNS = 8, NEU_WEBGPU_OWN = 4 };

/*
 * Runs of one kernel that go as one dispatch. Dawn does the dispatches of a
 * pass one after another, also where they need not wait for each other.
 */
struct neu_webgpu_batch {
	/* NULL when there are none. */
	const struct neu_webgpu_program *program;
	/* What the first one bound, and all share but for these arguments. */
	struct neu_webgpu_stage stage;
	u32 own[NEU_WEBGPU_RUNS][NEU_WEBGPU_OWN];
	u32 nr;
	/* The groups of a run. */
	u32 x, y;
};

struct neu_webgpu_compute {
	struct neu_webgpu_list *list;
	WGPUComputePassEncoder pass;
	struct neu_webgpu_stage stage;
	/* Whether the dispatches may run at once, and those that wait. */
	bool parallel;
	struct neu_webgpu_batch batches[NEU_WEBGPU_BATCHES];
};

struct neu_webgpu_draw {
	struct neu_webgpu_list *list;
	WGPURenderPassEncoder pass;
	const struct neu_webgpu_program *program;
	neu_depth_t depth;
	/* Of the vertices, then of the fragments. */
	struct neu_webgpu_stage stages[2];
};

struct neu_webgpu_blit {
	struct neu_webgpu_list *list;
};

/* Six doubles, as gpu.h says. */
typedef struct neu_webgpu_viewport {
	double x, y;
	double width, height;
	double znear, zfar;
} neu_viewport_t;

#endif /* NEU_GPU_WEBGPU_TYPES_H */
