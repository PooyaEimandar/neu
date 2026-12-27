/*
 * What neu/gpu/gpu.h leaves to a backend, on Metal: the handles, which are
 * Metal's own objects, and the device with its pipelines and buffers. Plain C
 * sees each handle as a pointer it can only hand on. objc.h says who releases
 * what.
 */
#ifndef NEU_GPU_METAL_TYPES_H
#define NEU_GPU_METAL_TYPES_H

#include "neu/gpu/metal/objc.h"

#include "neu/base/mem.h"
#include "neu/gpu/kernels.h"

typedef mtl_buffer_t neu_buffer_t;
typedef mtl_texture_t neu_texture_t;
typedef mtl_render_pipeline_t neu_pipeline_t;
typedef mtl_depth_state_t neu_depth_t;
typedef mtl_render_pass_t neu_target_t;
typedef mtl_fence_t neu_fence_t;
typedef mtl_spatial_scaler_t neu_scaler_t;
typedef mtl_queue_t neu_queue_t;
typedef mtl_commands_t neu_cmd_t;
typedef mtl_compute_encoder_t neu_compute_t;
typedef mtl_render_encoder_t neu_draw_t;
typedef mtl_blit_encoder_t neu_blit_t;

#define NEU_POOL @autoreleasepool

/* Metal binds at most 31 buffers to one stage. */
enum { NEU_GPU_BINDINGS = 31 };

/*
 * Apple's GPUs would take 4. A larger step finds offsets that another backend
 * has to refuse, and this is the largest that NEU_GEAR_LIGHT_RIG_BYTES fills
 * without a gap.
 */
enum { NEU_OFFSET_STEP = 128 };

/* A kernel writes each value in the bytes that it has. */
enum { NEU_PIXEL_BYTES = 3, NEU_TAG_BYTES = 1, NEU_SHORT_BYTES = 2 };

#define NEU_GPU_NAME "Metal"

#define NEU_HAS_PRESENT_AT 1
#define NEU_HAS_CLOCK_HOLD 1
#define NEU_HAS_SCALER 1
#define NEU_HAS_SECOND_THREAD 1

struct neu_gpu_slot {
	neu_buffer_t buffer;
	/* Cached: asking the buffer costs a message send for each. */
	u8 *data;
	size_t len;
};

/*
 * Start from neu_gpu_compile() or {}. Nothing in it points into itself, so
 * it moves by assignment. The members belong to the backend alone, except that
 * the offline ray tracer (viewmodel/trace.m) reads device.
 */
struct neu_gpu {
	mtl_device_t device;
	mtl_library_t library;
	mtl_queue_t queue;
	/* nil for a kernel that was not compiled. */
	mtl_compute_pipeline_t pipes[NEU_KERNELS];
	struct neu_gpu_slot *slots;
	size_t nr_slots;
	size_t cap_slots;
};

/*
 * The contents of a buffer, which on Metal the CPU and the GPU share. Write
 * only before submission or after waiting for the previous command to complete,
 * and read once the GPU has finished. Code for every backend has
 * neu_gpu_write() and neu_gpu_read().
 */
static inline u8 *neu_gpu_data(const struct neu_gpu *gpu, u32 id)
{
	DEBUG_BUG_ON(id >= gpu->nr_slots);
	return gpu->slots[id].data;
}

static inline struct neu_bytes neu_gpu_bytes(const struct neu_gpu *gpu, u32 id)
{
	DEBUG_BUG_ON(id >= gpu->nr_slots);
	return neu_bytes(gpu->slots[id].data, gpu->slots[id].len);
}

#endif /* NEU_GPU_METAL_TYPES_H */
