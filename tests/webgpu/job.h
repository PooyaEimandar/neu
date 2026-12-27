/*
 * One dispatch or one render pass with all that it reads, kept apart from the
 * program it came from, so that Metal and Dawn can run it any number of times.
 *
 * A test fills a job by hand. webgpu_compare copies its jobs out of the engine
 * while a match is played. metal_lane.m and dawn_lane.m run them, and
 * difference.m compares what came out.
 */
#ifndef NEU_TESTS_WEBGPU_JOB_H
#define NEU_TESTS_WEBGPU_JOB_H

#include "neu/base/err.h"
#include "neu/gpu/metal/objc.h"
#include "neu/gpu/webgpu/shaders.h"

enum {
	JOB_BUFFERS = 31,
	JOB_TEXTURES = 32,
	JOB_NAME = 48,
	/* For a slot with nothing in it, and a target that a pass lacks. */
	JOB_NONE = -1,
};

/* A pixel format in both APIs. */
struct job_format {
	MTLPixelFormat metal;
	WGPUTextureFormat wgpu;
	/* A block of @block x @block texels takes @bytes. */
	u8 block;
	u8 bytes;
	u8 channels;
	/* What a channel is. NEU_WGSL_U8 is one from 0 to 1. */
	enum neu_wgsl_type type;
};

static inline size_t job_channel_bytes(const struct job_format *format)
{
	return format->channels ? format->bytes / format->channels :
				  format->bytes;
}

/* The format, or NULL for one that no job needed yet. */
const struct job_format *job_format(MTLPixelFormat metal);
const struct job_format *job_wgpu_format(WGPUTextureFormat wgpu);

/* What a buffer holds before the work, as Metal has it. */
struct job_memory {
	/* The engine's buffer, or NULL for bytes that came with the call. */
	const void *key;
	u8 *data;
	size_t size;
	/*
	 * Not 0 for rows of this many bytes that Dawn has further apart: each
	 * starts at the next offset that it can bind.
	 */
	size_t step;
	bool written;
};

/* A texture, with its content level by level and layer by layer. */
struct job_image {
	const void *key;
	MTLTextureType shape;
	const struct job_format *format;
	/* What Dawn makes it as: a kernel cannot write every format of Metal. */
	const struct job_format *here;
	MTLTextureUsage usage;
	u32 width;
	u32 height;
	u32 depth;
	/* A cube has six. */
	u32 layers;
	u32 levels;
	u8 *data;
	size_t size;
	bool written;
};

struct job_level {
	u32 width;
	u32 height;
	u32 depth;
	/* Of blocks: the bytes of a row, and the rows of a layer. */
	size_t row;
	size_t rows;
	/* The bytes of a layer with its depth, and of all layers. */
	size_t layer;
	size_t size;
};

struct job_level job_level(const struct job_image *image, u32 level,
			   const struct job_format *format);
size_t job_image_size(const struct job_image *image,
		      const struct job_format *format);

/* The content of @image from one of its formats to the other. */
void job_convert(u8 *to, const struct job_format *to_format, const u8 *from,
		 const struct job_format *from_format,
		 const struct job_image *image);

/* What a stage sees at each of Metal's numbers. */
struct job_binds {
	struct {
		s32 memory;
		size_t offset;
	} buffers[JOB_BUFFERS];
	s32 textures[JOB_TEXTURES];
};

/* The program of a dispatch or of a draw. */
struct job_program {
	/* The kernel, or the two stages. The second may be empty. */
	char names[2][JOB_NAME];
	mtl_compute_pipeline_t compute;
	mtl_render_pipeline_t render;
	/* For a draw, to make it again with other math. */
	MTLRenderPipelineDescriptor *descriptor;
	/* Its text in the table, and the library of that with safe math. */
	const char *text;
	mtl_library_t safe;
};

struct job_draw {
	const struct job_program *program;
	/* The vertex stage and the fragment stage. */
	struct job_binds binds[2];
	MTLViewport viewport;
	bool has_scissor;
	MTLScissorRect scissor;
	MTLCompareFunction compare;
	bool depth_write;
	mtl_depth_state_t depth_state;
	MTLCullMode cull;
	MTLWinding front;
	/* Of indices, which are 32 bits wide and start at @start, or none. */
	s32 indices;
	size_t indices_at;
	u32 start;
	u32 count;
	u32 instances;
};

/* What a pass draws into. It clears all of it. */
struct job_target {
	/* Images: the resolved color, and the depth if it is kept. */
	s32 color;
	s32 depth;
	bool has_depth;
	MTLPixelFormat depth_format;
	u32 width;
	u32 height;
	u32 samples;
	MTLClearColor clear;
	double clear_depth;
};

struct job {
	struct job_memory *memories;
	size_t nr_memories;
	size_t cap_memories;
	struct job_image *images;
	size_t nr_images;
	size_t cap_images;
	/* A dispatch. */
	const struct job_program *kernel;
	struct job_binds binds;
	MTLSize groups;
	MTLSize group;
	/* Or a pass. */
	struct job_draw *draws;
	size_t nr_draws;
	size_t cap_draws;
	struct job_target target;
};

void job_init(struct job *job);
void job_destroy(struct job *job);

/* Add memory of @size bytes. Return its number. The bytes are zeros. */
s32 job_add_memory(struct job *job, size_t size);

/* Add @image, whose size it works out. The content is zeros. */
s32 job_add_image(struct job *job, const struct job_image *image);

/* The kernel, or the program of the first draw. */
static inline const struct job_program *job_program(const struct job *job)
{
	return job->kernel ?: job->draws[0].program;
}

/* Add a draw with nothing bound. It stays where it is until the next one. */
struct job_draw *job_add_draw(struct job *job,
			      const struct job_program *program);

/*
 * Note what the work writes, and in which format, from the slots of the text
 * called @text. The lanes need to know.
 */
void job_mark_written(struct job *job, const char *text);

/* What the work left: a copy of each memory and image, all as Metal has it. */
struct job_result {
	u8 **memories;
	u8 **images;
	size_t nr_memories;
	size_t nr_images;
};

/* Start from what was there before. */
void job_result_init(struct job_result *result, const struct job *job);
void job_result_destroy(struct job_result *result);

/*
 * The table's entry of a stage of @program in the text called @text, or in one
 * of the texts that stand alone.
 */
const struct neu_wgsl_entry *job_entry(const struct job_program *program,
				       u32 stage, const char *text);

#endif /* NEU_TESTS_WEBGPU_JOB_H */
